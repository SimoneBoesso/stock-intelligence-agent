"""Annual figures from SEC XBRL companyfacts (no network)."""

import pandas as pd
import pytest

from stock_intelligence.data import xbrl


def flow(start, end, val, filed, form="10-K"):
    return {"start": start, "end": end, "val": val, "filed": filed, "form": form}


def stock(end, val, filed, form="10-K"):
    return {"end": end, "val": val, "filed": filed, "form": form}


COMPANYFACTS = {"facts": {
    "us-gaap": {
        "Revenues": {"units": {"USD": [  # the old concept, used until 2024
            flow("2024-01-01", "2024-12-31", 90e9, "2025-02-20"),
        ]}},
        "RevenueFromContractWithCustomerExcludingAssessedTax": {"units": {"USD": [
            flow("2025-01-01", "2025-12-31", 100e9, "2026-02-20"),
            flow("2025-01-01", "2025-03-31", 24e9, "2025-05-01", "10-Q"),  # a quarter: not a year
        ]}},
        "NetIncomeLoss": {"units": {"USD": [
            flow("2024-01-01", "2024-12-31", 20e9, "2025-02-20"),
            flow("2024-01-01", "2024-12-31", 19e9, "2026-02-20"),  # restated in the next 10-K: wins
            flow("2025-01-01", "2025-12-31", 25e9, "2026-02-20"),
            flow("2025-01-01", "2025-12-31", 25.1e9, "2026-04-06", "DEF 14A"),  # rounded, in a proxy: ignored
        ]}},
        "StockholdersEquity": {"units": {"USD": [
            stock("2024-12-31", 80e9, "2025-02-20"),
            stock("2025-12-31", 95e9, "2026-02-20"),
            stock("2025-06-30", 88e9, "2025-08-01", "10-Q"),  # not a year end
        ]}},
    },
    "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [
        {"end": "2026-01-15", "val": 100, "filed": "2026-02-20"},
        {"end": "2026-04-20", "val": 60, "filed": "2026-05-01"},  # two classes at the same date
        {"end": "2026-04-20", "val": 30, "filed": "2026-05-01"},
    ]}}},
}}


@pytest.fixture()
def facts():
    return xbrl.facts_table(COMPANYFACTS)


def test_fiscal_years_come_from_annual_flows(facts):
    assert xbrl.fiscal_year_ends(facts) == [pd.Timestamp("2024-12-31"), pd.Timestamp("2025-12-31")]


def test_each_year_takes_the_concept_it_was_reported_with(facts):
    assert xbrl.annual_value(facts, "revenue", pd.Timestamp("2024-12-31")) == (90e9, "Revenues")
    assert xbrl.annual_value(facts, "revenue", pd.Timestamp("2025-12-31"))[0] == 100e9


def test_annual_table_restated_values_stocks_and_gaps(facts):
    table = xbrl.annual_table(facts)
    assert list(table["net_income"]) == [19e9, 25e9]
    assert list(table["equity"]) == [80e9, 95e9]
    assert table["capex"].isna().all()
    assert len(xbrl.annual_table(facts, years=1)) == 1


def test_shares_outstanding_sums_the_classes_of_the_latest_date():
    assert xbrl.shares_outstanding(COMPANYFACTS) == (90, pd.Timestamp("2026-04-20"))
    assert xbrl.shares_outstanding({"facts": {}}) == (None, None)
