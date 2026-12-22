"""A quote about the year must not explain the quarter. Cases taken from real filings."""

import pytest

from stock_intelligence.brief.period import only_longer, quote_period

QUOTE = "sales increased due to higher volume"


@pytest.mark.parametrize("passage,form,period", [
    ("For the third quarter, sales increased due to higher volume.", "10-Q", "quarter"),
    ("For the nine months ended September 30, sales increased due to higher volume.", "10-Q", "longer"),
    ("In the three and nine months ended September 30, sales increased due to higher volume.", "10-Q", "quarter"),
    ("During 2026 compared to 2025 sales increased due to higher volume.", "10-K", "longer"),
    ("Sales increased due to higher volume.", "10-K", "longer"),  # a 10-K compares full years
    ("Sales increased due to higher volume.", "10-Q", "unknown"),
    ("Year-to-Date Results Discussion • Sales increased due to higher volume.", "8-K", "longer"),
    ("Third quarter results. Costs fell. Sales increased due to higher volume.", "8-K", "quarter"),
    ("[Under: Quarterly results > Year-to-date results] Sales increased due to higher volume.", "10-Q", "longer"),
    ("[Under: PBNA > 36 Weeks] Sales increased due to higher volume.", "10-Q", "longer"),
    ("Three Months Ended June 30, Nine Months Ended June 30. Sales increased due to higher volume.", "10-Q", "quarter"),
])
def test_quote_period(passage, form, period):
    assert quote_period(QUOTE, passage, form) == period


def test_only_longer():
    assert only_longer("Sales rose during 2026.", "10-K")
    assert only_longer("Sales rose in the nine months.", "10-Q")
    assert not only_longer("Sales rose in the fourth quarter of 2026.", "10-K")
    assert not only_longer("Sales rose.", "10-Q")
