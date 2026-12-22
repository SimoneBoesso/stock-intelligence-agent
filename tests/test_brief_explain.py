"""The reasons of the brief: documents of the quarter, fixed searches, checks on quotes and numbers."""

import json

import pytest

from stock_intelligence.brief import explain as ex
from stock_intelligence.brief.card import CardLine
from stock_intelligence.brief.passages import PassageSearch, chunk_with_headings, previous_release, quarter_records
from stock_intelligence.llm.call import strict_schema


def record(acc, form, accepted, text, items=""):
    return {"ticker": "XYZ", "cik": "1", "form": form, "accession_number": acc, "accepted_at": accepted,
            "primary_document": "d.htm", "items": items, "sections": [{"name": "MD&A", "text": text}]}


RECORDS = [
    record("q2-8k", "8-K", "2026-07-29T20:00:00Z", "We expect higher costs next quarter.", "2.02,9.01"),
    record("q2-10k", "10-K", "2026-07-29T21:00:00Z", "Outlook: we expect demand to grow."),
    record("other", "8-K", "2026-10-01T20:00:00Z", "New director.", "5.02"),
    record("q3-8k", "8-K", "2026-10-28T20:00:00Z", "Revenue increased 19% driven by cloud.", "2.02,9.01"),
    record("q3-10q", "10-Q", "2026-11-10T21:00:00Z",
           "Net income increased primarily due to a $4.1 billion loss in the prior year."),
]
CARD = "Net income +32%"
LINES = [CardLine("net_income", 36_629e6, "Net income 36,629", 27_747e6, 0.32)]


@pytest.fixture()
def passages():
    current = PassageSearch(quarter_records(RECORDS, "q3-8k"))
    return ex.fixed_passages(LINES, current, PassageSearch(quarter_records(RECORDS, "q2-8k")))


def test_documents_of_the_quarter_and_of_the_one_before():
    assert [r["accession_number"] for r in quarter_records(RECORDS, "q3-8k")] == ["q3-8k", "q3-10q"]
    assert previous_release(RECORDS, "q3-8k") == "q2-8k"  # not the 8-K about the director
    assert previous_release(RECORDS, "q2-8k") is None


def test_fixed_passages_have_no_repeats_and_respect_the_budget(passages):
    assert not passages.duplicated(["url", "text"]).any()
    assert len(passages) <= 3 * ex.PASSAGES_PER_SEARCH
    assert set(passages["accession_number"]) == {"q3-8k", "q3-10q", "q2-8k", "q2-10k"}


def claim(passages, **changes):
    n = passages.index[passages["accession_number"] == "q3-10q"][0] + 1
    values = {"figure": "net_income", "passage": n,
              "claim": "Net income rose 32% after a $4.1 billion loss a year before.",
              "quote": "primarily due to a $4.1 billion loss in the prior year"}
    return ex.Claim(**{**values, **changes})


def test_a_traceable_claim_passes(passages):
    assert ex.check_claim(claim(passages), passages, CARD) is None


@pytest.mark.parametrize("changes,problem", [
    ({"passage": 99}, "does not exist"),
    ({"quote": "due to lower taxes in the current year"}, "not in the passage"),
    ({"quote": "prior year"}, "too short"),
    ({"claim": "Net income rose after a $5.3 billion loss."}, "5.3"),
])
def test_untraceable_claims_are_flagged(passages, changes, problem):
    assert problem in ex.check_claim(claim(passages, **changes), passages, CARD)


def test_explain_retries(passages, monkeypatch):
    good = json.dumps({"claims": [claim(passages).model_dump()], "not_found": ["revenue"]})
    replies = iter(["not json", good])
    monkeypatch.setattr(ex, "call_llm", lambda prompt, response_format: next(replies))
    result = ex.explain(CARD, passages)
    assert len(result.claims) == 1 and result.not_found == ["revenue"]


def test_a_failure_shows_the_reply(passages, monkeypatch):
    monkeypatch.setattr(ex, "call_llm", lambda prompt, response_format: "Sorry, I cannot")
    with pytest.raises(RuntimeError, match="Sorry, I cannot"):
        ex.explain(CARD, passages)


def test_strict_schema_requires_every_property():
    schema = strict_schema(ex.Explanation)["json_schema"]["schema"]
    assert schema["required"] == ["claims", "not_found"] and schema["additionalProperties"] is False
    claim_schema = schema["$defs"]["Claim"]
    assert set(claim_schema["required"]) == set(claim_schema["properties"])
    assert claim_schema["additionalProperties"] is False
    assert "default" not in schema["properties"]["not_found"]


def test_chunks_keep_the_headings_above_them():
    text = "BEAUTY\n\n" + "word " * 40 + "end.\n\nNet earnings decreased 1% to $868 million."
    chunks = chunk_with_headings(text, max_words=45)
    assert chunks[-1] == "[Under: BEAUTY] Net earnings decreased 1% to $868 million."


def test_a_number_in_another_unit_is_the_same_number(passages):
    text = passages["text"].iloc[0] + " Earnings rose by $7,660 million."
    other = passages.assign(text=[text, *passages["text"].iloc[1:]])
    same = ex.Claim(figure="net_income", claim="It added $7.66 billion.", passage=1,
                    quote="Earnings rose by $7,660 million.")
    assert ex.check_claim(same, other, CARD) is None
    wrong = same.model_copy(update={"claim": "It added $7.76 billion."})
    assert "7.76" in ex.check_claim(wrong, other, CARD)


def test_searches_use_the_checked_figures():
    assert ex.figure_terms(LINES, "net_income") == "$36.6 billion $27.7 billion 32%"
    assert ex.figure_terms(LINES, "revenue") == "" and ex.figure_terms(LINES, None) == ""


def test_headings_are_shown_but_not_ranked():
    text = "Net Sales\n\n" + "Margins fell here. " * 82 + "\n\nCosts rose in this segment."
    search = PassageSearch([record("a", "10-Q", "2026-11-10T21:00:00Z", text)])
    assert "[Under: Net Sales] Costs rose" in search.passages["text"].iloc[-1]
    assert "Under" not in search._bodies[-1] and "Costs rose" in search._bodies[-1]


def test_a_wrong_passage_number_is_corrected(passages):
    right = claim(passages)
    wrong = right.model_copy(update={"passage": right.passage % len(passages) + 1})
    fixed = ex.fix_quotes(ex.Explanation(claims=[wrong]), passages)
    assert fixed.claims[0].passage == right.passage


@pytest.mark.parametrize("effect,quote,share", [
    (207, "an increase in net income of $207 million", 0.023),  # Microsoft: true, but 2% of the change
    (3100, "a decrease in net income of $3.1 billion", 0.349),
    (500, "an increase in net income of $207 million", None),  # not the amount of the quote
    (None, "driven by growth in cloud", None),
])
def test_the_weight_of_a_cause_is_computed_by_code(effect, quote, share):
    c = ex.Claim(figure="net_income", claim="x", passage=1, quote=quote, effect_millions=effect)
    assert ex.effect_share(c, LINES) == (share if share is None else pytest.approx(share, abs=0.001))


def test_a_number_from_another_sentence_of_the_passage_is_flagged(passages):
    text = "Sales at new warehouses drove the rest. Capital spending was $4,293 million. "
    text += "Profit was $4.9 billion, against $1.1 billion."
    other = passages.assign(text=[text, *passages["text"].iloc[1:]])
    c = ex.Claim(figure="revenue", claim="New warehouses added $4,293 million.", passage=1,
                 quote="Sales at new warehouses drove the rest.")
    assert "4293" in ex.check_claim(c, other, CARD)
    difference = ex.Claim(figure="net_income", claim="Profit rose by $3.8 billion.", passage=1,
                          quote="Profit was $4.9 billion, against $1.1 billion.")
    assert ex.check_claim(difference, other, CARD) is None


def test_a_quote_with_skipped_words_becomes_the_real_sentence(passages):
    real = "Sales rose 5% driven by the impact of a positive environment, as well as by the acquisition of GMS."
    other = passages.assign(text=[f"Costs fell. {real} Taxes rose.", *passages["text"].iloc[1:]])
    c = ex.Claim(figure="revenue", claim="The acquisition of GMS raised sales.", passage=1,
                 quote="Sales rose 5% driven by a positive environment, by the acquisition of GMS")
    assert ex.fix_quotes(ex.Explanation(claims=[c]), other).claims[0].quote == real.rstrip(".") + "."
    invented = c.model_copy(update={"quote": c.quote.replace("5%", "9%")})
    assert ex.fix_quotes(ex.Explanation(claims=[invented]), other).claims[0].quote == invented.quote
