"""The trading calendar: next session after a date, and evenly spaced evaluation dates."""

from __future__ import annotations

import pandas as pd

from stock_intelligence.config import BENCHMARK


def next_trading_day(day: str, trading_days: pd.DatetimeIndex) -> str | None:
    """First trading day >= ``day`` (ISO string), or None if not in the data yet.

    A forecast made on a weekend/holiday uses news up to that day, so it is
    scored from the NEXT session's close: never from an earlier one (no look-ahead).
    """
    days = pd.DatetimeIndex(trading_days).normalize().unique().sort_values()
    pos = days.searchsorted(pd.Timestamp(day).normalize())
    if pos >= len(days):
        return None
    return days[pos].strftime("%Y-%m-%d")


def spaced_dates(prices: pd.DataFrame, start: str, end: str | None, step: int) -> list[str]:
    """Every ``step``-th trading day (SPY calendar) from ``start`` to ``end`` (None = last price)."""
    days = pd.DatetimeIndex(pd.to_datetime(prices.loc[prices["ticker"] == BENCHMARK, "date"])).sort_values()
    days = days[days >= pd.Timestamp(start)]
    if end:
        days = days[days <= pd.Timestamp(end)]
    return [d.strftime("%Y-%m-%d") for d in days[::step]]
