"""Price metrics (returns, volatility) shared by the agent and the logistic baseline.

Point-in-time rule, same as for news: a forecast for day D only sees closes with
``date < D``. Day D's own bar is excluded because the daily job runs while the US
market is open, when that bar is still partial.
"""

from __future__ import annotations

import pandas as pd

FEATURE_COLS = ["ret_1d", "ret_5d", "ret_21d", "vol_21d"]
MAX_STALENESS_DAYS = 7  # calendar days; covers long weekends, not a stopped download


def build_features(prices: pd.DataFrame) -> pd.DataFrame:
    """One row per (ticker, date), computed from closes up to and including ``date``."""
    prices = prices.sort_values(["ticker", "date"]).reset_index(drop=True)
    close = prices.groupby("ticker")["close"]
    for days in (1, 5, 21):
        prices[f"ret_{days}d"] = close.pct_change(days)
    prices["vol_21d"] = (
        prices.groupby("ticker")["ret_1d"].rolling(21).std().reset_index(level=0, drop=True)
    )
    return prices[["ticker", "date", *FEATURE_COLS]].dropna()


def lag_features(features: pd.DataFrame) -> pd.DataFrame:
    """Give each trading day the features of the previous one (what a forecast can see)."""
    out = features.sort_values(["ticker", "date"]).copy()
    out[FEATURE_COLS] = out.groupby("ticker")[FEATURE_COLS].shift(1)
    return out.dropna(subset=FEATURE_COLS)


def metrics_asof(features: pd.DataFrame, ticker: str, forecast_date: str) -> dict:
    """Latest metrics for ``ticker`` strictly before ``forecast_date``.

    Raises ValueError if there are none or they are stale, so that old numbers
    are never passed off as current ones.
    """
    cutoff = pd.Timestamp(forecast_date).normalize()
    dates = pd.to_datetime(features["date"])
    rows = features[(features["ticker"] == ticker) & (dates < cutoff)]
    if rows.empty:
        raise ValueError(f"No metrics for {ticker} before {forecast_date}")
    last = rows.loc[pd.to_datetime(rows["date"]).idxmax()]
    asof = pd.Timestamp(last["date"])
    if (cutoff - asof).days > MAX_STALENESS_DAYS:
        raise ValueError(f"Stale metrics for {ticker}: last close {asof.date()}, forecast {forecast_date}")
    return {"metrics_asof": asof.strftime("%Y-%m-%d"), **{c: float(last[c]) for c in FEATURE_COLS}}


def format_metrics(metrics: dict) -> dict[str, str]:
    """Readable version for the prompt: same numbers the baseline gets, with units."""
    return {
        "as of close": metrics["metrics_asof"],
        "1-day return": f"{metrics['ret_1d']:+.2%}",
        "5-trading-day return": f"{metrics['ret_5d']:+.2%}",
        "21-trading-day return": f"{metrics['ret_21d']:+.2%}",
        "21-trading-day volatility (std dev of daily returns)": f"{metrics['vol_21d']:.2%}",
    }
