"""Deterministic checks on a Forecast: they report problems, they do not fix or hide them."""

from __future__ import annotations

import pandas as pd

from stock_intelligence.schemas.forecast import Forecast

MIN_NEWS = 3
MAX_NEWS_AGE_DAYS = 7


def check_request(forecast: Forecast, ticker: str, forecast_date: str) -> list[str]:
    problems = []
    if forecast.ticker != ticker:
        problems.append(f"wrong_ticker: {forecast.ticker}")
    if forecast.forecast_date != forecast_date:
        problems.append(f"wrong_date: {forecast.forecast_date}")
    return problems


def check_sources(
    forecast: Forecast, news: pd.DataFrame, has_metrics: bool, filings: pd.DataFrame | None = None
) -> list[str]:
    allowed = set() if news.empty else set(news["url"])
    if filings is not None and not filings.empty:
        allowed |= set(filings["url"])
    if has_metrics:
        allowed.add("METRICS")
    return [f"unknown_source: {s}" for s in forecast.sources if s not in allowed]


def check_news(news: pd.DataFrame, forecast_date: str) -> list[str]:
    if news.empty:
        return ["no_news"]
    problems = []
    if len(news) < MIN_NEWS:
        problems.append(f"few_news: {len(news)}")
    newest = pd.to_datetime(news["published_at"], utc=True).max()
    age_days = (pd.Timestamp(forecast_date, tz="UTC") - newest).days
    if age_days > MAX_NEWS_AGE_DAYS:
        problems.append(f"old_news: {age_days} days")
    return problems


def run_guardrails(
    forecast: Forecast, ticker: str, forecast_date: str, news: pd.DataFrame, has_metrics: bool
) -> list[str]:
    """All problems found; an empty list means the forecast passed."""
    return [
        *check_request(forecast, ticker, forecast_date),
        *check_sources(forecast, news, has_metrics),
        *check_news(news, forecast_date),
    ]
