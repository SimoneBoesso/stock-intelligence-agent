"""Download and transform scripts, run from start to end on temporary folders, without network."""

import json
import runpy
import sys
import time
from datetime import datetime
from types import SimpleNamespace

import pandas as pd
import pytest
import requests

from stock_intelligence import config


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    """``pipeline.run("script", *args)`` with every data path under ``tmp_path``."""
    folders = {name: tmp_path / name for name in ("PRICES_RAW_DIR", "NEWS_RAW_DIR")}
    files = {name: tmp_path / "out" / name for name in ("PRICES_FILE", "NEWS_FILE")}
    for folder in (*folders.values(), tmp_path / "out"):
        folder.mkdir()
    for name, path in {**folders, **files, "PROCESSED_DIR": tmp_path / "out"}.items():
        monkeypatch.setattr(config, name, path)
    monkeypatch.setattr(config, "setup_logging", lambda name: None)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    monkeypatch.setattr(requests, "get", lambda *a, **k: pytest.fail("unexpected network call"))
    monkeypatch.setenv("FINNHUB_API_KEY", "test-key")

    def run(script: str, *args: str) -> None:
        monkeypatch.setattr(sys, "argv", [f"{script}.py", *args])
        runpy.run_module(f"scripts.pipeline.{script}", run_name="__main__")

    return SimpleNamespace(run=run, **folders, **files)


def timestamp(day: str) -> int:
    return int(datetime.fromisoformat(f"{day}T12:00:00+00:00").timestamp())


def finnhub(article_id: int, day: str, **fields) -> dict:
    return {"id": article_id, "datetime": timestamp(day), "headline": f"h{article_id}", "summary": "s",
            "source": "Reuters", "url": f"https://x/{article_id}", **fields}


def response(payload, status: int = 200) -> SimpleNamespace:
    def raise_for_status():
        if status >= 400:
            raise requests.HTTPError(str(status))

    return SimpleNamespace(status_code=status, json=lambda: payload, text=json.dumps(payload),
                           raise_for_status=raise_for_status)


# --- transforms ---
def test_prices_are_stacked_with_ticker_and_date(pipeline):
    days = pd.DatetimeIndex(["2026-12-14", "2026-12-15"], name="Date")
    for ticker, closes in {"AAPL": [1.0, 2.0], "SPY": [3.0, None]}.items():
        pd.DataFrame({"Close": closes, "Volume": [10, 20]}, index=days).to_parquet(
            pipeline.PRICES_RAW_DIR / f"{ticker}.parquet")
    pipeline.run("transform_prices")
    out = pd.read_parquet(pipeline.PRICES_FILE).sort_values(["ticker", "date"])
    assert list(out.columns) == ["close", "volume", "date", "ticker", "ingested_at"]
    assert out[["ticker", "close"]].values.tolist() == [["AAPL", 1.0], ["AAPL", 2.0], ["SPY", 3.0]]  # no empty close


def test_news_table_is_sorted_and_clean(pipeline):
    articles = [finnhub(2, "2026-12-11"), finnhub(1, "2026-12-10", summary=""), finnhub(1, "2026-12-10"),
                finnhub(3, "2026-12-12", headline=""), {"headline": "no id or date"}]
    (pipeline.NEWS_RAW_DIR / "AAPL.json").write_text(json.dumps(articles))
    pipeline.run("transform_news")
    news = pd.read_parquet(pipeline.NEWS_FILE)
    assert news["article_id"].tolist() == [1, 2]  # sorted by time, no duplicates, no empty headline
    assert pd.isna(news.loc[0, "summary"])
    assert news.loc[0, "published_at"] == pd.Timestamp("2026-12-10T12:00:00Z")


# --- downloads ---
def test_finnhub_download_adds_to_the_archive(pipeline, monkeypatch):
    path = pipeline.NEWS_RAW_DIR / "AAPL.json"
    path.write_text(json.dumps([finnhub(1, "2026-12-01"), finnhub(2, "2026-12-09")]))
    calls = []

    def get(url, params, **kwargs):
        calls.append((params["symbol"], params["from"], params["to"], params["token"]))
        if len(calls) == 1:
            return response([], status=429)  # rate limit: the same day is asked again
        return response([finnhub(2, "2026-12-09", headline="updated"), finnhub(3, "2026-12-10")])

    monkeypatch.setattr(requests, "get", get)
    pipeline.run("download_news", "--tickers", "AAPL", "--start", "2026-12-09", "--end", "2026-12-10")
    assert calls == [("AAPL", day, day, "test-key") for day in ("2026-12-09", "2026-12-09", "2026-12-10")]
    archive = json.loads(path.read_text())
    assert [(a["id"], a["headline"]) for a in archive] == [(1, "h1"), (2, "updated"), (3, "h3")]


def test_failed_finnhub_download_leaves_the_archive_alone(pipeline, monkeypatch):
    path = pipeline.NEWS_RAW_DIR / "AAPL.json"
    path.write_text(json.dumps([finnhub(1, "2026-12-01")]))
    before = path.read_text()
    monkeypatch.setattr(requests, "get", lambda *a, **k: response({}, status=500))
    with pytest.raises(SystemExit) as stop:
        pipeline.run("download_news", "--tickers", "AAPL", "--days", "1")
    assert stop.value.code == 1 and path.read_text() == before


def test_prices_are_downloaded_for_the_universe_and_spy(pipeline, monkeypatch):
    import yfinance

    days = pd.DatetimeIndex(["2026-12-14", "2026-12-15"], name="Date")
    asked = []

    def download(ticker, **kwargs):
        asked.append(ticker)
        columns = pd.MultiIndex.from_product([["Close", "Volume"], [ticker]])
        return pd.DataFrame([[1.0, 1], [2.0, 2]], index=days, columns=columns)

    monkeypatch.setattr(yfinance, "download", download)
    pipeline.run("download_prices")
    assert asked == ["SPY", *config.load_universe()["tickers"]]
    assert list(pd.read_parquet(pipeline.PRICES_RAW_DIR / "SPY.parquet").columns) == ["Close", "Volume"]


def test_an_archive_that_cannot_be_read_is_not_replaced(tmp_path):
    from stock_intelligence.data.archive import load_archive

    assert load_archive(tmp_path / "missing.json", "id") == {}
    (tmp_path / "folder.json").mkdir()  # reading it raises OSError
    with pytest.raises(OSError):
        load_archive(tmp_path / "folder.json", "id")


def test_sec_requests(monkeypatch):
    from stock_intelligence.data.edgar import fetch_submissions, fetch_ticker_ciks

    asked = []

    def get(url, headers, **kwargs):
        asked.append((url, headers["User-Agent"]))
        return response({"0": {"ticker": "AAPL", "cik_str": 320193}})

    monkeypatch.setattr(requests, "get", get)
    assert fetch_ticker_ciks(["AAPL"], "agent") == {"AAPL": "0000320193"}
    with pytest.raises(KeyError, match="NOPE"):
        fetch_ticker_ciks(["AAPL", "NOPE"], "agent")
    fetch_submissions("0000320193", "agent")
    assert asked[-1] == ("https://data.sec.gov/submissions/CIK0000320193.json", "agent")
