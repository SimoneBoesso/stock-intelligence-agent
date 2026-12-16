"""Daily prices from Yahoo Finance."""

from __future__ import annotations

from datetime import datetime, time
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf
from dateutil.relativedelta import relativedelta

MARKET_TZ = ZoneInfo("America/New_York")
SESSION_FINAL = time(16, 15)  # 16:00 close plus a margin for the final print


def download_prices(ticker: str, years: int = 10, interval: str = "1d") -> pd.DataFrame:
    """Adjusted bars of completed sessions, indexed by date."""
    end = datetime.now()
    start = end - relativedelta(years=years)
    df = yf.download(ticker, start=start, end=end, interval=interval, auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"No data found for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return drop_open_session(df)


def drop_open_session(df: pd.DataFrame, now: datetime | None = None) -> pd.DataFrame:
    """Remove today's bar while the US session is not over: its "close" is only the last trade.

    The daily job runs while the market is open. A partial bar would become the end
    price of a 30-day label, and resolved forecasts are never recomputed.
    ``now`` must be timezone-aware (default: current time).
    """
    now = (now or datetime.now(MARKET_TZ)).astimezone(MARKET_TZ)
    days = pd.DatetimeIndex(df.index).date
    if now.time() >= SESSION_FINAL:
        return df[days <= now.date()]
    return df[days < now.date()]


def price_rows(bars: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Rows of the prices table for one ticker: lower-case columns, no bar without a close."""
    df = bars.assign(date=pd.DatetimeIndex(bars.index).date).reset_index(drop=True)
    df["ticker"] = ticker
    df.columns = df.columns.str.lower()
    return df.dropna(subset=["close"])
