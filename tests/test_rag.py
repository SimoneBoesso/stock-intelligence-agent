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


# --- search_filings, with a fake embedding model ---
class FakeModel:
    """Vectors from the presence of a few words: enough to tell passages apart."""
    WORDS = ("moat", "brand", "debt", "risk", "cloud")

    def __init__(self):
        self.calls = 0

    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
        import numpy as np

        single = isinstance(texts, str)
        self.calls += 0 if single else 1
        rows = [[float(w in t.lower()) for w in self.WORDS] + [0.1] for t in ([texts] if single else texts)]
        vectors = np.asarray(rows) / np.linalg.norm(rows, axis=1, keepdims=True)
        return vectors[0] if single else vectors


def tenk(acc, sections):
    rec = record(acc, "10-K", "")
    rec["sections"] = [{"name": name, "text": text} for name, text in sections]
    return rec


REPORTS = [tenk("k", [("Business", "Our brand is our moat. Customers stay for decades."),
                      ("Risk factors", "Debt markets may close and raise our cost of debt."),
                      ("MD&A", "Cloud revenue grew 20% to $4.5 billion in the year.")])]


def test_vectors_are_cached_per_filing(tmp_path):
    model = FakeModel()
    first = PassageSearch(REPORTS, model, cache_dir=tmp_path)
    assert (tmp_path / "k.npy").exists() and model.calls == 1
    again = PassageSearch(REPORTS, model, cache_dir=tmp_path)
    assert model.calls == 1  # read back, not embedded again
    assert (again._vectors == first._vectors).all()


def test_search_can_keep_one_section():
    search = PassageSearch(REPORTS, FakeModel())
    assert set(search.search("debt", k=3, sections=["Risk factors"])["section"]) == {"Risk factors"}
    assert search.search("debt", k=3, forms=["10-Q"]).empty


def test_filing_search_gives_stable_ids_and_verifies_quotes():
    from stock_intelligence.rag.filings_tool import FilingSearch

    tool = FilingSearch(PassageSearch(REPORTS, FakeModel()), k=1)
    out = tool("brand moat", section="Business")
    assert out.startswith("[F1] 10-K filed 2026-11-10, Business\n") and "moat" in out
    assert tool("cloud revenue growth").startswith("[F2]")
    assert tool("our brand moat").startswith("[F1]")  # same passage, same id
    assert "Unknown section" in tool("x", section="Moat")

    assert tool.verify("F2", "Cloud revenue grew 20% to $4.5 billion", "Cloud grew 20%.") == (
        None, "Cloud revenue grew 20% to $4.5 billion")
    problem, _ = tool.verify("F2", "Cloud revenue grew 20% to $4.5 billion", "Cloud grew 30%.")
    assert "30" in problem
    assert "not a passage" in tool.verify("F9", "anything at all here", "x")[0]


def test_a_quote_with_an_ellipsis_must_have_its_fragments_in_order():
    passage = "Revenue grew 12% this year. Cloud demand was strong in every region, and margins improved."
    assert q.quoted("Revenue grew 12% this year... and margins improved", passage)
    assert q.quoted("Revenue grew 12% this year … in every region", passage)
    assert not q.quoted("margins improved... Revenue grew 12%", passage)  # wrong order
    assert not q.quoted("Revenue grew 12%... and ... improved", passage)  # loose words
    assert not q.quoted("Revenue grew 12% this year... margins fell sharply", passage)
