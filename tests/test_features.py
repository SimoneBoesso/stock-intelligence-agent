"""The agent's metrics must obey the same point-in-time rule as the news."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from stock_intelligence.agent.prompt import build_forecast_prompt
from stock_intelligence.baseline import compare_paired
from stock_intelligence.features import (
    FEATURE_COLS,
    build_features,
    format_metrics,
    lag_features,
    metrics_asof,
)

DAYS = pd.bdate_range("2026-07-01", periods=60)


@pytest.fixture()
def prices() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    frames = []
    for ticker in ["AAPL", "MSFT", "SPY"]:
        close = 100 * np.cumprod(1 + rng.normal(0, 0.01, len(DAYS)))
        frames.append(pd.DataFrame({"ticker": ticker, "date": DAYS.date, "close": close}))
    return pd.concat(frames, ignore_index=True)


def test_metrics_do_not_change_when_forecast_day_and_later_prices_do(prices):
    day = DAYS[40]
    before = metrics_asof(build_features(prices), "AAPL", day.strftime("%Y-%m-%d"))

    tampered = prices.copy()
    tampered.loc[pd.to_datetime(tampered["date"]) >= day, "close"] *= 10
    after = metrics_asof(build_features(tampered), "AAPL", day.strftime("%Y-%m-%d"))

    assert before == after
    assert before["metrics_asof"] == DAYS[39].strftime("%Y-%m-%d")


def test_weekend_forecast_uses_friday_close(prices):
    friday = next(d for d in DAYS[30:] if d.dayofweek == 4)
    sunday = (friday + pd.Timedelta(days=2)).strftime("%Y-%m-%d")
    metrics = metrics_asof(build_features(prices), "AAPL", sunday)
    assert metrics["metrics_asof"] == friday.strftime("%Y-%m-%d")


def test_stale_or_missing_metrics_raise(prices):
    features = build_features(prices)
    with pytest.raises(ValueError, match="Stale"):
        metrics_asof(features, "AAPL", (DAYS[-1] + pd.Timedelta(days=30)).strftime("%Y-%m-%d"))
    with pytest.raises(ValueError, match="No metrics"):
        metrics_asof(features, "AAPL", "2026-07-02")


def test_baseline_trains_on_what_the_agent_would_have_seen(prices):
    features = build_features(prices)
    day = DAYS[40]
    lagged = lag_features(features)
    row = lagged[(lagged["ticker"] == "MSFT") & (pd.to_datetime(lagged["date"]) == day)].iloc[0]
    metrics = metrics_asof(features, "MSFT", day.strftime("%Y-%m-%d"))
    assert [row[c] for c in FEATURE_COLS] == [metrics[c] for c in FEATURE_COLS]


def test_metrics_reach_the_prompt_only_when_given():
    metrics = {
        "metrics_asof": "2026-09-09", "ret_1d": 0.0123, "ret_5d": -0.02, "ret_21d": 0.1, "vol_21d": 0.015,
        "ex_ret_5d": -0.01, "ex_ret_21d": 0.034,
    }
    with_metrics = build_forecast_prompt("AAPL", "2026-09-10", pd.DataFrame(), format_metrics(metrics))
    assert "- 1-day return: +1.23%" in with_metrics
    assert "- as of close: 2026-09-09" in with_metrics
    assert "- 21-trading-day return vs SPY (stock minus SPY): +3.40%" in with_metrics
    assert '"METRICS"' in with_metrics

    news_only = build_forecast_prompt("AAPL", "2026-09-10", pd.DataFrame())
    assert "No metrics provided." in news_only
    assert '"METRICS"' not in news_only


def test_compare_paired_counts_only_disagreements():
    label = pd.Series(["up", "up", "down", "down"])
    llm = pd.Series(["up", "down", "down", "up"])
    logreg = pd.Series(["up", "up", "up", "up"])
    assert compare_paired(label, llm, logreg) == {
        "n": 4, "agree": 2, "only_llm_right": 1, "only_baseline_right": 1,
    }


def test_relative_returns_are_stock_minus_spy(prices):
    features = build_features(prices)
    assert "SPY" not in set(features["ticker"])
    day = DAYS[40]
    closes = prices.assign(date=pd.to_datetime(prices["date"])).pivot(index="date", columns="ticker", values="close")
    window = closes.loc[:day].iloc[[-22, -1]]  # close 21 trading days ago and on `day`
    ret = window.iloc[1] / window.iloc[0] - 1
    row = features[(features["ticker"] == "AAPL") & (pd.to_datetime(features["date"]) == day)].iloc[0]
    assert row["ex_ret_21d"] == pytest.approx(ret["AAPL"] - ret["SPY"])


def test_features_require_the_benchmark(prices):
    with pytest.raises(ValueError, match="SPY"):
        build_features(prices[prices["ticker"] != "SPY"])
