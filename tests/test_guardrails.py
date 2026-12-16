import pandas as pd

from stock_intelligence.agent.guardrails import run_guardrails
from stock_intelligence.schemas.forecast import Forecast

DATE = "2026-03-04"
NEWS = pd.DataFrame({
    "url": ["https://a", "https://b", "https://c"],
    "published_at": ["2026-03-01", "2026-03-02", "2026-03-03"],
})


def make_forecast(**changes) -> Forecast:
    fields = {"ticker": "AAPL", "forecast_date": DATE, "direction": "up",
              "confidence": 0.6, "rationale": "x", "sources": ["https://a"]}
    return Forecast(**{**fields, **changes})


def check(forecast, news=NEWS, has_metrics=False):
    return run_guardrails(forecast, "AAPL", DATE, news, has_metrics)


def test_good_forecast_has_no_problems():
    assert check(make_forecast()) == []


def test_invented_source_is_reported():
    forecast = make_forecast(sources=["https://a", "https://invented"])
    assert check(forecast) == ["unknown_source: https://invented"]


def test_metrics_is_a_source_only_if_the_llm_saw_them():
    forecast = make_forecast(sources=["METRICS"])
    assert check(forecast, has_metrics=True) == []
    assert check(forecast, has_metrics=False) == ["unknown_source: METRICS"]


def test_wrong_ticker_and_date_are_reported():
    forecast = make_forecast(ticker="MSFT", forecast_date="2026-03-05")
    assert check(forecast) == ["wrong_ticker: MSFT", "wrong_date: 2026-03-05"]


def test_few_and_old_news_are_reported():
    old = pd.DataFrame({"url": ["https://a"], "published_at": ["2026-02-10"]})
    assert check(make_forecast(), news=old) == ["few_news: 1", "old_news: 22 days"]


def test_no_news_is_reported():
    assert "no_news" in check(make_forecast(), news=pd.DataFrame())
