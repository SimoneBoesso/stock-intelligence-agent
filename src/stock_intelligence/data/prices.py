"""Prices and market value from Yahoo Finance (yfinance): what the market asks for the company today.

yfinance is not an official API: good enough for a demonstration project, and the only part of
the data that does not come from the SEC. The market value counts every share class
(GOOGL: classes A, B and C), which the SEC cover page does not always do.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

HISTORY = "11y"  # ten fiscal years and the months since the last one


def fetch_prices(ticker: str, period: str = HISTORY) -> pd.DataFrame:
    """Daily prices, adjusted for splits and dividends: index Date, columns Open High Low Close Volume."""
    import yfinance as yf  # imported here: only the download needs it

    prices = yf.download(ticker, period=period, auto_adjust=True, progress=False, multi_level_index=False)
    if prices.empty:
        raise RuntimeError(f"no prices from yfinance for {ticker}")
    return prices[["Open", "High", "Low", "Close", "Volume"]]


def fetch_market(ticker: str) -> dict:
    """Latest price, number of shares (all classes) and market value."""
    import yfinance as yf

    info = yf.Ticker(ticker).fast_info
    market = {"price": float(info["last_price"]), "shares": float(info["shares"]),
              "market_cap": float(info["market_cap"]), "currency": info["currency"],
              "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if not all(market[k] > 0 for k in ("price", "shares", "market_cap")):
        raise RuntimeError(f"incomplete market data from yfinance for {ticker}: {market}")
    return market
