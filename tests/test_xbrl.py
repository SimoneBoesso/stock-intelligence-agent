"""Reported figures from SEC XBRL companyfacts (no network)."""

import pandas as pd
import pytest

from stock_intelligence.data import xbrl


def fact(start, end, val, filed, form="10-Q"):
    return {"start": start, "end": end, "val": val, "filed": filed, "form": form}


COMPANYFACTS = {"facts": {"us-gaap": {
    "Revenues": {"units": {"USD": [
        fact("2026-01-01", "2026-03-31", 100e9, "2026-05-01"),
        fact("2025-01-01", "2025-09-30", 270e9, "2025-11-01"),  # 9 months
        fact("2025-01-01", "2025-12-31", 380e9, "2026-02-20", "10-K"),  # full year
    ]}},
    "NetIncomeLoss": {"units": {"USD": [
        fact("2026-01-01", "2026-03-31", 25e9, "2026-05-01"),
        fact("2026-01-01", "2026-03-31", 26e9, "2026-08-01"),  # restated later: the latest filing wins
    ]}},
    "EarningsPerShareDiluted": {"units": {"USD/shares": [
        fact("2026-01-01", "2026-03-31", 2.01, "2026-05-01"),
        fact("2025-01-01", "2025-12-31", 7.5, "2026-02-20", "10-K"),
    ]}},
}}}


@pytest.fixture()
def facts():
    return xbrl.facts_table(COMPANYFACTS)


def test_quarter_end_is_the_last_one_before_the_release(facts):
    assert xbrl.quarter_end_before(facts, "2026-04-30") == pd.Timestamp("2026-03-31")
    assert xbrl.quarter_end_before(facts, "2026-01-29") == pd.Timestamp("2025-12-31")
    assert xbrl.quarter_end_before(facts, "2026-03-31") is None  # same day: quarter not over before
    assert xbrl.quarter_end_before(facts, "2026-09-01") is None  # too long after any quarter


def test_quarter_values_direct_restated_and_derived_q4(facts):
    q1 = pd.Timestamp("2026-03-31")
    assert xbrl.quarter_value(facts, "revenue", q1) == (100e9, "Revenues", "quarter")
    assert xbrl.quarter_value(facts, "net_income", q1)[0] == 26e9
    q4 = pd.Timestamp("2025-12-31")
    assert xbrl.quarter_value(facts, "revenue", q4) == (110e9, "Revenues", "year_minus_9m")
    assert xbrl.quarter_value(facts, "eps_diluted", q4) == (None, "", "none")  # EPS is not additive
