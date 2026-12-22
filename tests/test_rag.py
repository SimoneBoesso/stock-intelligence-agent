"""Search over filing passages and the checks on quotes and numbers (no network, no LLM)."""

import pytest

from stock_intelligence.rag import quotes as q
from stock_intelligence.rag.search import PassageSearch, chunk_with_headings


def record(acc, form, text):
    return {"ticker": "XYZ", "cik": "1", "form": form, "accession_number": acc,
            "accepted_at": "2026-11-10T21:00:00Z", "primary_document": "d.htm", "items": "",
            "sections": [{"name": "MD&A", "text": text}]}


PASSAGE = "Net income increased primarily due to a $4.1 billion loss in the prior year."
QUOTE = "due to a $4.1 billion loss in the prior year"


def test_chunks_keep_the_headings_above_them():
    text = "BEAUTY\n\n" + "word " * 40 + "end.\n\nNet earnings decreased 1% to $868 million."
    chunks = chunk_with_headings(text, max_words=45)
    assert chunks[-1] == "[Under: BEAUTY] Net earnings decreased 1% to $868 million."


def test_headings_are_shown_but_not_ranked():
    text = "Net Sales\n\n" + "Margins fell here. " * 82 + "\n\nCosts rose in this segment."
    search = PassageSearch([record("a", "10-Q", text)])
    assert "[Under: Net Sales] Costs rose" in search.passages["text"].iloc[-1]
    assert "Under" not in search._bodies[-1] and "Costs rose" in search._bodies[-1]


def test_search_finds_the_passage_with_the_query_terms():
    search = PassageSearch([record("a", "10-K", "Our moat is the brand.\n\n" + "Filler text here. " * 300),
                            record("b", "10-K", PASSAGE)])
    assert search.search("prior year loss net income", k=1)["text"].iloc[0].endswith(PASSAGE)


def test_a_traceable_claim_passes():
    assert q.check_claim("Net income rose after a $4.1 billion loss.", QUOTE, PASSAGE) is None


@pytest.mark.parametrize("claim,quote,problem", [
    ("Net income rose.", "due to lower taxes in the current year", "not in the passage"),
    ("Net income rose.", "prior year", "too short"),
    ("Net income rose after a $5.3 billion loss.", QUOTE, "5.3"),
])
def test_untraceable_claims_are_flagged(claim, quote, problem):
    assert problem in q.check_claim(claim, quote, PASSAGE)


def test_a_number_in_another_unit_is_the_same_number():
    passage = "Earnings rose by $7,660 million this year."
    quote = "Earnings rose by $7,660 million"
    assert q.check_claim("It added $7.66 billion.", quote, passage) is None
    assert "7.76" in q.check_claim("It added $7.76 billion.", quote, passage)


def test_numbers_come_from_the_quote_not_the_whole_passage():
    passage = ("Sales at new warehouses drove the rest of the growth. Capital spending was $4,293 million. "
               "Profit was $4.9 billion, against $1.1 billion a year before.")
    assert "4293" in q.check_claim("New warehouses added $4,293 million.",
                                   "Sales at new warehouses drove the rest of the growth", passage)
    assert q.check_claim("Profit rose by $3.8 billion.",
                         "Profit was $4.9 billion, against $1.1 billion a year before", passage) is None
    assert q.check_claim("ROE was 31%.", "Sales at new warehouses drove the rest of the growth",
                         passage, extra_sources="ROE 31%") is None


def test_find_quote_corrects_the_passage_and_inexact_quotes():
    real = "Sales rose 5% driven by the impact of a positive environment, as well as by the acquisition of GMS."
    passages = ["Costs fell.", f"Costs fell. {real} Taxes rose.", PASSAGE]
    assert q.find_quote(QUOTE, passages, hint=0) == (2, QUOTE)
    inexact = "Sales rose 5% driven by a positive environment, by the acquisition of GMS"
    assert q.find_quote(inexact, passages, hint=1) == (1, real)
    assert q.find_quote(inexact.replace("5%", "9%"), passages, hint=1)[0] is None
