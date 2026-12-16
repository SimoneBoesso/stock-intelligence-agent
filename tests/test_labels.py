import pandas as pd
import pytest

from stock_intelligence.config import HORIZON_DAYS
from stock_intelligence.labels import build_labels

DAYS = pd.bdate_range("2026-01-05", periods=HORIZON_DAYS + 3)


def make_prices(**closes: list[float]) -> pd.DataFrame:
    """One row per (ticker, day); rows are shuffled, because the order must not matter."""
    frames = [pd.DataFrame({"ticker": t, "date": DAYS, "close": c}) for t, c in closes.items()]
    return pd.concat(frames).sample(frac=1, random_state=0)


def path(end: float) -> list[float]:
    """100 on the first three days, ``end`` on the days their 30-day outcome is read."""
    return [100.0] * HORIZON_DAYS + [end] * 3


def test_label_compares_the_30_day_return_with_spy():
    labels = build_labels(make_prices(AAPL=path(110), MSFT=path(104), SPY=path(105))).set_index("ticker")
    assert set(labels.loc["AAPL", "label"]) == {"up"}
    assert set(labels.loc["MSFT", "label"]) == {"down"}  # it rose, but less than SPY
    assert labels.loc["AAPL", "excess_ret"].tolist() == pytest.approx([0.05] * 3)


def test_same_return_as_spy_is_down():
    labels = build_labels(make_prices(AAPL=path(105), SPY=path(105)))
    assert set(labels["label"]) == {"down"}


def test_days_without_a_full_horizon_and_spy_get_no_label():
    labels = build_labels(make_prices(AAPL=path(110), SPY=path(105)))
    assert labels["date"].tolist() == list(DAYS[:3])
    assert set(labels["ticker"]) == {"AAPL"}


def test_returns_never_cross_tickers():
    prices = make_prices(AAPL=path(110), SPY=path(105))
    short = pd.DataFrame({"ticker": "AAA", "date": DAYS[:5], "close": 1.0})  # sorted just before AAPL
    labels = build_labels(pd.concat([prices, short]))
    assert "AAA" not in set(labels["ticker"])


def test_input_prices_are_not_modified():
    prices = make_prices(AAPL=path(110), SPY=path(105))
    before = prices.copy()
    build_labels(prices)
    pd.testing.assert_frame_equal(prices, before)
