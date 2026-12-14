import pandas as pd

from stock_intelligence.trading_days import next_trading_day

DAYS = pd.DatetimeIndex(["2026-12-10", "2026-12-11", "2026-12-14"])  # Thu, Fri, Mon


def test_trading_day_maps_to_itself():
    assert next_trading_day("2026-12-11", DAYS) == "2026-12-11"


def test_weekend_maps_to_next_monday_not_previous_friday():
    assert next_trading_day("2026-12-12", DAYS) == "2026-12-14"
    assert next_trading_day("2026-12-13", DAYS) == "2026-12-14"


def test_future_day_without_prices_is_unresolved():
    assert next_trading_day("2026-12-15", DAYS) is None
