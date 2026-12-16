"""The target: does a stock beat SPY over the next 30 trading days?"""

from __future__ import annotations

import logging
from collections.abc import Iterable

import pandas as pd

from stock_intelligence.config import BENCHMARK, HORIZON_DAYS
from stock_intelligence.trading_days import next_trading_day

logger = logging.getLogger(__name__)


def build_labels(prices: pd.DataFrame) -> pd.DataFrame:
    """One row per (stock, date) whose full horizon is in ``prices``; SPY itself gets none.

    ``label`` is "up" if the stock's return over the horizon is above SPY's, else "down".
    """
    prices = prices.sort_values(["ticker", "date"])
    prices["fwd_ret"] = prices.groupby("ticker")["close"].shift(-HORIZON_DAYS) / prices["close"] - 1

    is_benchmark = prices["ticker"] == BENCHMARK
    spy = prices.loc[is_benchmark, ["date", "fwd_ret"]].rename(columns={"fwd_ret": "spy_fwd_ret"})
    out = prices[~is_benchmark].merge(spy, on="date", how="inner")
    out["excess_ret"] = out["fwd_ret"] - out["spy_fwd_ret"]
    out["label"] = (out["excess_ret"] > 0).map({True: "up", False: "down"})

    n_before = len(out)
    out = out.dropna(subset=["fwd_ret", "spy_fwd_ret"])
    logger.info(
        "Labels: %s rows before dropna, dropped %s NaN rows, %s remaining", n_before, n_before - len(out), len(out)
    )
    return out[["ticker", "date", "fwd_ret", "spy_fwd_ret", "excess_ret", "label"]]


def find_outcomes(
    tickers: Iterable[str], dates: Iterable[str], labels: pd.DataFrame, price_dates: pd.Series
) -> list[tuple[str | None, str | None]]:
    """``(label_date, label)`` for each forecast; the label is None while the outcome is unknown.

    ``price_dates`` is the trading calendar (the dates that have prices): a weekend
    forecast is scored from the next session's close, never from the previous one.
    """
    calendar = pd.DatetimeIndex(pd.to_datetime(price_dates))
    days = pd.to_datetime(labels["date"]).dt.strftime("%Y-%m-%d")
    known: dict[tuple[str, str], str] = {}
    for ticker, day, label in zip(labels["ticker"], days, labels["label"]):
        known.setdefault((ticker, day), label)
    label_dates = [next_trading_day(d, calendar) for d in dates]
    return [(day, known.get((ticker, day))) for ticker, day in zip(tickers, label_dates)]
