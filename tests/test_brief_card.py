"""Earnings card: source lines, year-before values without look-ahead, changes computed by code."""

import pytest

from stock_intelligence.brief import card
from stock_intelligence.data.xbrl import facts_table
from stock_intelligence.extraction.earnings import EarningsFigures

RELEASED = "2026-10-28T20:04:44.000Z"
TEXT = """• Revenue was $92.3 billion and increased 19%
Cloud revenue was $63.9 billion
• Net income was $36.6 billion
Diluted earnings per share was $4.92"""


def fact(start, end, val, filed):
    return {"start": start, "end": end, "val": val, "filed": filed, "form": "10-Q"}


@pytest.fixture()
def facts():
    q = ("2025-07-01", "2025-09-30")
    return facts_table({"facts": {"us-gaap": {
        "Revenues": {"units": {"USD": [
            fact(*q, 77_673e6, "2025-10-29"),
            fact(*q, 99_999e6, "2026-10-28"),  # restated in the filing of the release day: not known before it
            fact("2026-07-01", "2026-09-30", 92_279e6, "2026-10-28")]}},
        "NetIncomeLoss": {"units": {"USD": [fact(*q, -1e9, "2025-10-29")]}},
    }}})


def figures(**changes):
    values = {"period_end": "2026-09-30", "revenue": 92_279e6, "net_income": 36_629e6, "eps_diluted": 4.92}
    return EarningsFigures(**{**values, **changes})


def test_card_has_source_year_before_and_change(facts):
    lines = {x.field: x for x in card.build_card(figures(), TEXT, facts, RELEASED)}
    assert lines["revenue"].source == "Revenue was $92.3 billion and increased 19%"
    assert lines["revenue"].year_before == 77_673e6  # not the value filed on the release day
    assert lines["revenue"].change == pytest.approx(0.188, abs=0.001)


def test_no_change_after_a_loss_or_without_a_year_before(facts):
    lines = {x.field: x for x in card.build_card(figures(), TEXT, facts, RELEASED)}
    assert lines["net_income"].year_before == -1e9 and lines["net_income"].change is None
    assert lines["eps_diluted"].year_before is None and lines["eps_diluted"].change is None


def test_a_number_that_is_not_in_the_release_is_flagged(facts):
    wrong = figures(revenue=95e9, eps_diluted=None)
    lines = card.build_card(wrong, TEXT, facts, RELEASED)
    by_field = {x.field: x for x in lines}
    assert by_field["revenue"].source is None and by_field["revenue"].change is None
    text = card.render("Microsoft", wrong, RELEASED, lines)
    assert "$95.0 billion ⚠ not verified" in text
    assert "Diluted EPS: not found in the release" in text


def test_the_number_must_be_next_to_the_name_of_its_field():
    assert card.source_line("net_income", 63.9e9, TEXT) is None  # written, but it is cloud revenue


def test_table_row_replaces_a_rounded_figure_and_its_definition():
    # P&G, October 2026: "$4.8 billion" against 4,750 looked like +1%; the attributable figure fell
    text = "Net earnings were $4.8 billion\nNET EARNINGS 4,757 4,781 (1)%\n"
    text += "NET EARNINGS ATTRIBUTABLE TO P&G $ 4,731 $ 4,750 —%"
    assert card.table_row("net_income", 4.8e9, 4_750e6, text)[0] == 4_731e6


def test_table_row_ignores_other_columns_and_fields():
    row = "Net income $36,629 $(207) $36,422 $27,747 $3,086 $30,833"
    assert card.table_row("net_income", 36.6e9, 27_747e6, row)[0] == 36_629e6
    assert card.table_row("revenue", 36.6e9, 27_747e6, row) is None  # the row is not about revenue
    assert card.table_row("net_income", 60e9, 27_747e6, row) is None  # nothing close to the LLM's figure


def test_another_row_is_reported_in_the_card(facts):
    text = TEXT + "\nTotal revenue 92,279 77,673\nProduct revenue 88,000"
    lines = card.build_card(figures(revenue=88_000e6), text, facts, RELEASED)
    assert lines[0].value == 92_279e6 and "$88.0 billion" in lines[0].note
    assert "from another row" in card.render("Microsoft", figures(), RELEASED, lines)
