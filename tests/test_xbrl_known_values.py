"""Measure 1 of the plan: annual figures read from the downloaded XBRL against the 10-K, checked by hand.

Values in USD millions as printed in the income statement, cash flow statement or balance sheet of each
10-K. Skipped where the data is not downloaded (CI): run ``scripts/pipeline/update_data.py`` first.
"""

import pandas as pd
import pytest

from stock_intelligence.config import XBRL_RAW_DIR

KNOWN = [  # ticker, fiscal year end, field, value in the 10-K (USD millions)
    ("MSFT", "2024-06-30", "revenue", 245_122), ("MSFT", "2024-06-30", "net_income", 88_136),
    ("MSFT", "2024-06-30", "operating_income", 109_433),
    ("AAPL", "2023-09-30", "revenue", 383_285), ("AAPL", "2023-09-30", "net_income", 96_995),
    ("AAPL", "2023-09-30", "operating_cash_flow", 110_543),
    ("JPM", "2023-12-31", "net_income", 49_552), ("JPM", "2023-12-31", "equity", 327_878),
]


@pytest.mark.parametrize(("ticker", "year_end", "field", "millions"), KNOWN)
def test_figures_match_the_10k(ticker, year_end, field, millions):
    if not (XBRL_RAW_DIR / f"{ticker}.json").exists():
        pytest.skip("XBRL data not downloaded")
    from stock_intelligence.data import xbrl
    from stock_intelligence.data.ensure import load_facts

    table = xbrl.annual_table(load_facts(ticker))
    assert table.loc[pd.Timestamp(year_end), field] / 1e6 == pytest.approx(millions, abs=0.5)
