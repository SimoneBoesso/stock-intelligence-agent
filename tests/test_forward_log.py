import sys

import pandas as pd
import pytest

from scripts.forward import forward_log
from stock_intelligence.llm.call import DailyLimitError
from stock_intelligence.schemas.forecast import Forecast

KEY = ["ticker", "forecast_date", "variant"]
DAY = "2026-12-10"


@pytest.fixture
def job(tmp_path, monkeypatch):
    """The real script with a fake LLM, retriever and features, on a registry in ``tmp_path``.

    ``job.fail`` maps (ticker, with_metrics) to the exception the LLM raises.
    """
    registry = tmp_path / "forward_forecasts.parquet"
    empty = tmp_path / "empty.parquet"
    pd.DataFrame().to_parquet(empty)
    monkeypatch.setattr(forward_log, "FORECASTS_FILE", registry)
    monkeypatch.setattr(forward_log, "PRICES_FILE", empty)
    monkeypatch.setattr(forward_log, "LABELS_FILE", empty)
    monkeypatch.setattr(forward_log, "setup_logging", lambda name: None)
    monkeypatch.setattr(forward_log, "load_universe", lambda: {"tickers": ["AAPL", "MSFT"]})
    monkeypatch.setattr(forward_log, "SentenceTransformer", lambda name: None)
    monkeypatch.setattr(forward_log, "build_features", lambda prices: None)
    monkeypatch.setattr(forward_log, "fit_logreg", lambda features, labels: None)
    monkeypatch.setattr(forward_log, "retrieve_for_forecast", lambda **kwargs: pd.DataFrame({"url": ["u1", "u2"]}))
    monkeypatch.setattr(forward_log, "predict_logreg", lambda model, metrics: ("up", 0.55))
    monkeypatch.setattr(forward_log, "format_metrics", lambda metrics: {"1-day return": "+1%"})

    def metrics_asof(features, ticker, day):
        if ticker in run.without_metrics:
            raise ValueError(f"Stale metrics for {ticker}")
        return {"metrics_asof": "2026-12-09", "ret_1d": 0.01}

    def run_forecast(ticker, day, news, metrics, filings_df=None):
        if error := run.fail.get((ticker, metrics is not None)):
            raise error
        return Forecast(ticker=ticker, forecast_date=day, direction=run.answer, confidence=0.7, rationale="r",
                        sources=["u1"])

    monkeypatch.setattr(forward_log, "metrics_asof", metrics_asof)
    monkeypatch.setattr(forward_log, "run_forecast", run_forecast)

    def run(*args: str) -> pd.DataFrame:
        monkeypatch.setattr(sys, "argv", ["forward_log.py", "--date", DAY, "--sleep", "0", *args])
        try:
            forward_log.main()
        except SystemExit as stop:
            if stop.code != run.exit_code:
                raise
        else:
            assert run.exit_code == 0
        return pd.read_parquet(registry)

    run.registry, run.fail, run.without_metrics, run.answer = registry, {}, set(), "up"
    run.exit_code = 0
    return run


def keys(registry: pd.DataFrame) -> list[tuple]:
    return list(registry[KEY].itertuples(index=False, name=None))


def test_logs_both_variants_for_every_ticker_still_open(job):
    out = job()
    assert keys(out) == [(t, DAY, v) for t in ("AAPL", "MSFT") for v in ("news", "news_metrics")]
    assert out[["label", "correct", "resolved_at_utc"]].isna().all().all()
    assert set(out["mode"]) == {"forward"} and set(out["logreg_pred"]) == {"up"}


def test_rerun_never_touches_logged_forecasts(job):
    first = job()
    job.answer = "down"
    pd.testing.assert_frame_equal(job(), first)


def test_rerun_adds_only_the_missing_forecast(job):
    job.fail, job.exit_code = {("MSFT", True): RuntimeError("bad reply")}, 1  # a missing forecast is never silent
    first = job()
    assert len(first) == 3
    job.fail, job.exit_code, job.answer = {}, 0, "down"
    out = job()
    assert keys(out)[-1] == ("MSFT", DAY, "news_metrics") and len(out) == 4
    assert out["pred"].tolist() == ["up", "up", "up", "down"]


def test_force_replaces_only_the_forecasts_made_again(job):
    job()
    job.answer = "down"
    out = job("--force", "--ticker", "AAPL")
    assert len(out) == 4 and not out.duplicated(KEY).any()
    assert out.set_index("ticker")["pred"].groupby(level=0).agg(set).to_dict() == {"AAPL": {"down"}, "MSFT": {"up"}}


def test_quota_saves_what_is_done_and_exits_75(job):
    job.fail = {("MSFT", False): DailyLimitError("daily limit")}
    with pytest.raises(SystemExit) as stop:
        job()
    assert stop.value.code == 75
    assert keys(pd.read_parquet(job.registry)) == [("AAPL", DAY, "news"), ("AAPL", DAY, "news_metrics")]


def test_missing_metrics_do_not_stop_the_news_series(job):
    job.without_metrics, job.exit_code = {"AAPL"}, 1
    out = job("--ticker", "AAPL")
    assert keys(out) == [("AAPL", DAY, "news")]


def test_rows_older_than_the_variant_column_count_as_news(job):
    job("--ticker", "AAPL", "--variants", "news").drop(columns=["variant"]).to_parquet(job.registry)
    out = job("--ticker", "AAPL")
    assert keys(out) == [("AAPL", DAY, "news"), ("AAPL", DAY, "news_metrics")]
