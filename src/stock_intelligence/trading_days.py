"""Map calendar dates to trading days (for resolving forecasts)."""

from __future__ import annotations

import pandas as pd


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
