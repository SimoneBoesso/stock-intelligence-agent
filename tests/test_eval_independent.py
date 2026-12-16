from types import SimpleNamespace

import pandas as pd
import pytest

from scripts import eval_independent as ev

DAYS = pd.bdate_range("2026-01-05", periods=4)


@pytest.fixture
def offline(monkeypatch, tmp_path):
    """run() without models, network or local data; every forecast costs two LLM requests."""
    prices = pd.DataFrame({"ticker": "SPY", "date": DAYS})
    labels = pd.DataFrame({"ticker": "AAPL", "date": DAYS, "label": "up"})
    monkeypatch.setattr(ev.pd, "read_parquet", lambda p: {ev.PRICES_FILE: prices, ev.LABELS_FILE: labels}.get(p))
    monkeypatch.setattr(ev, "build_features", lambda prices: None)
    monkeypatch.setattr(ev, "fit_logreg", lambda features, labels: None)
    monkeypatch.setattr(ev, "SentenceTransformer", lambda name: None)
    monkeypatch.setattr(ev.llm_call, "requests_sent", 0)
    store = {}
    monkeypatch.setattr(ev, "load_done", lambda path: store.get("rows", pd.DataFrame()))

    def save(path, done, new_rows):
        store["rows"] = pd.concat([done, pd.DataFrame(new_rows)], ignore_index=True)
        return store["rows"]

    monkeypatch.setattr(ev, "save", save)

    def forecast_one(ticker, date, *_):
        ev.llm_call.requests_sent += 2
        return {"ticker": ticker, "date": date}

    monkeypatch.setattr(ev, "forecast_one", forecast_one)
    return store


def make_args(max_calls):
    return SimpleNamespace(tickers="AAPL,MSFT", start="2026-01-01", end=None, step=1, k=5, sleep=0, max_calls=max_calls)


def test_call_cap_stops_and_rerun_resumes_without_duplicates(offline, monkeypatch, tmp_path):
    finished, n_new = ev.run(make_args(max_calls=9), tmp_path / "x")
    assert not finished
    assert ev.llm_call.requests_sent <= 9
    assert n_new == len(offline["rows"]) == 3  # stopped mid-date: partial date is saved

    monkeypatch.setattr(ev.llm_call, "requests_sent", 0)  # next day, new process
    finished, n_new = ev.run(make_args(max_calls=None), tmp_path / "x")
    assert finished and n_new == 5
    assert len(offline["rows"]) == 8
    assert not offline["rows"].duplicated(["ticker", "date"]).any()
