"""Why the figures changed: three fixed searches, one LLM call, and the checks that code can do.

The searches are the same for every company, the LLM only writes. Every claim must copy a quote
from a passage; code checks that quote and numbers are really there and that the quote is about
the quarter. This proves where a claim comes from, not that it reads the passage correctly: that
is the job of the judge (judge.py).
"""

from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from typing import Literal

import pandas as pd
from openai import BadRequestError
from pydantic import BaseModel, ValidationError

from stock_intelligence.agent.forecast import extract_json
from stock_intelligence.brief.card import CardLine
from stock_intelligence.brief.passages import PassageSearch
from stock_intelligence.brief.period import quote_period, sentences
from stock_intelligence.llm.call import call_llm, strict_schema

PASSAGES_PER_SEARCH = 10  # 3 searches × 10 = the 30-passage budget shared with the agent
MIN_QUOTE_WORDS = 5
MAX_SENTENCE_WORDS = 90  # longer "sentences" are tables
MIN_QUOTE_MATCH = 0.75  # share of the words of an inexact quote that its sentence must contain, in order
# (documents, figure, query). The query of a figure also gets its checked values ("$23.3 billion
# $22.4 billion +4%"): they are what tells the passage about the whole company from the segments.
FIXED_SEARCHES = (
    ("current", "revenue",
     "total company net sales revenue for the quarter increased decreased due to volume pricing"),
    ("current", "net_income",
     "consolidated net income earnings for the quarter compared to a year earlier gross margin tax rate due to"),
    ("previous", None, "outlook expect next quarter guidance risks"),
)


class Claim(BaseModel):
    figure: Literal["revenue", "net_income"]
    claim: str
    passage: int
    quote: str
    effect_millions: float | None = None  # as stated in the quote; its weight is computed by code


class Explanation(BaseModel):
    claims: list[Claim]
    not_found: list[Literal["revenue", "net_income"]] = []


def figure_terms(lines: list[CardLine], figure: str | None) -> str:
    """The values of a figure as the filings write them, e.g. "$92.3 billion $77.7 billion 19%"."""
    line = next((x for x in lines if x.field == figure), None)
    if line is None:
        return ""
    amounts = [f"${abs(v) / 1e9:.1f} billion" for v in (line.value, line.year_before) if v is not None]
    change = [] if line.change is None else [f"{abs(line.change):.0%}"]
    return " ".join(amounts + change)


def fixed_passages(lines: list[CardLine], current: PassageSearch, previous: PassageSearch | None) -> pd.DataFrame:
    """Passages of the three fixed searches, without repeats, in search order."""
    found = []
    for i, (where, figure, query) in enumerate(FIXED_SEARCHES, start=1):
        index = current if where == "current" else previous
        if index is not None:
            full_query = f"{query} {figure_terms(lines, figure)}".strip()
            found.append(index.search(full_query, PASSAGES_PER_SEARCH).assign(search=i))
    return pd.concat(found, ignore_index=True).drop_duplicates("article_id").reset_index(drop=True)


def build_prompt(card: str, passages: pd.DataFrame) -> str:
    numbered = "\n\n".join(f"[{i}] {text}" for i, text in enumerate(passages["text"], start=1))
    return f"""You explain why the quarterly figures of a company changed from a year before.

FIGURES (already checked, do not recompute them):
{card}

PASSAGES from the company's SEC filings:
{numbered}

Explain revenue and net income (EPS follows net income). Write at most 3 claims for each,
the largest causes first. Rules:
- use only the passages above, never outside knowledge;
- each claim is one sentence about ONE cause and says which way it moved the figure; a sentence that
  only repeats the figure or its change is not a cause;
- compare the size of a cause with the change to explain: do not present a small effect as the reason.
  The cause can also be in the year before (a loss or a gain that is no longer there);
- if a passage is about one segment or region ("[Under: ...]" shows its headings), name it in the claim;
- quote: copy 5 to 40 consecutive words from the passage, exactly as written, that support the claim;
- passage: the number of the passage the quote comes from;
- effect_millions: how many millions of dollars the cause moved the figure by, if the quote says it
  (3680 for "$3,680 million", 1900 for "$1.9 billion"), otherwise null;
- compare the same quarter of two years, not year-to-date, not guidance;
- if no passage explains a figure, put it in not_found instead of guessing.

Respond with ONLY a JSON object:
{{"claims": [{{"figure": "revenue|net_income", "claim": "...", "passage": 1, "quote": "...",
  "effect_millions": null}}],
 "not_found": []}}
"""


def explain(card: str, passages: pd.DataFrame, max_retries: int = 1) -> Explanation:
    """One LLM call with an enforced schema, plus one retry. Raises RuntimeError if it never validates."""
    prompt = build_prompt(card, passages)
    last_error: Exception | None = None
    raw = ""
    for attempt in range(max_retries + 1):
        retry = "" if attempt == 0 else f"\n\nValidation error: {last_error}. Fix the JSON."
        try:
            raw = call_llm(prompt + retry, response_format=strict_schema(Explanation))
            return fix_quotes(Explanation.model_validate_json(extract_json(raw)), passages)
        except (ValueError, ValidationError, json.JSONDecodeError, BadRequestError) as e:
            last_error = e
    raise RuntimeError(f"Explanation failed after retries: {last_error}. Last reply: {raw[:500]!r}")


def _plain(text: str) -> str:
    """Lower case, straight quotes and hyphens, single spaces: differences that are not a misquote."""
    for old, new in (("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"'), ("\u2011", "-"), ("–", "-"), ("—", "-")):
        text = text.replace(old, new)
    return re.sub(r"\s+", " ", text).strip().lower()


def _numbers(text: str) -> set[str]:
    found = re.findall(r"\d[\d,]*(?:\.\d+)?", text)
    return {n.replace(",", "").rstrip(".") for n in found}


def _differences(numbers: set[str]) -> set[str]:
    """Differences between the numbers of a quote ("$4.9 billion compared with $1.1 billion": 3.8)."""
    values = [float(n) for n in numbers]
    return {f"{abs(a - b):.{d}f}" for a in values for b in values if a != b for d in (0, 1, 2)}


def _known(number: str, sources: set[str]) -> bool:
    """Is ``number`` in the source, also written in another unit ($7.66 billion for 7,660 million)?"""
    if number in sources:
        return True
    decimals = len(number.partition(".")[2])
    return decimals > 0 and any(f"{float(s) / 1000:.{decimals}f}" == number for s in sources)


def _quoted(quote: str, passage: str) -> bool:
    return _plain(quote).strip(" .;,\"'") in _plain(passage)


def closest_sentence(quote: str, passage: str) -> str | None:
    """The sentence an inexact quote was taken from: the LLM sometimes skips a few words of it."""
    words = _plain(quote).split()
    best, best_match = None, MIN_QUOTE_MATCH
    for start, end in sentences(passage):
        sentence = passage[start:end].strip()
        if len(sentence.split()) > MAX_SENTENCE_WORDS:
            continue
        blocks = SequenceMatcher(None, words, _plain(sentence).split(), autojunk=False).get_matching_blocks()
        match = sum(b.size for b in blocks) / max(len(words), 1)
        if match >= best_match and _numbers(quote) <= _numbers(sentence):
            best, best_match = sentence, match
    return best


def fix_quotes(explanation: Explanation, passages: pd.DataFrame) -> Explanation:
    """Point each claim to the passage its quote comes from, and replace an inexact quote with the real sentence.

    The claim is not touched: it is then checked and judged against the real text.
    """
    claims = []
    for claim in explanation.claims:
        found = [i for i, text in enumerate(passages["text"], start=1) if _quoted(claim.quote, text)]
        update = {}
        if found and claim.passage not in found:
            update = {"passage": found[0]}
        elif not found and 1 <= claim.passage <= len(passages):
            sentence = closest_sentence(claim.quote, passages["text"].iloc[claim.passage - 1])
            update = {"quote": sentence} if sentence else {}
        claims.append(claim.model_copy(update=update))
    return explanation.model_copy(update={"claims": claims})


def check_claim(claim: Claim, passages: pd.DataFrame, card: str) -> str | None:
    """None if the claim can be traced to its passage, otherwise what is wrong."""
    if not 1 <= claim.passage <= len(passages):
        return "the passage does not exist"
    passage = passages["text"].iloc[claim.passage - 1]
    if len(claim.quote.split()) < MIN_QUOTE_WORDS:
        return "the quote is too short"
    if not _quoted(claim.quote, passage):
        return "the quote is not in the passage"
    if quote_period(claim.quote, passage, passages["form"].iloc[claim.passage - 1]) == "longer":
        return "the quote is about a longer period than the quarter"
    # the quote, not the whole passage: "$4,293 million" for new Costco warehouses was in the passage,
    # but about something else. A difference between two amounts of the quote is allowed.
    quoted = _numbers(claim.quote)
    sources = quoted | _numbers(card) | _differences(quoted)
    unknown = {n for n in _numbers(claim.claim) if not _known(n, sources)}
    if unknown:
        return f"numbers not in the source: {', '.join(sorted(unknown))}"
    return None


def effect_share(claim: Claim, lines: list[CardLine]) -> float | None:
    """Size of the cause next to the whole change of its figure (0.02 = 2%).

    None if the amount is not in the quote or the change is unknown.
    """
    line = next((x for x in lines if x.field == claim.figure), None)
    if claim.effect_millions is None or line is None or line.change is None or line.value == line.year_before:
        return None
    effect = abs(claim.effect_millions)
    written = {f"{effect:.0f}", f"{effect / 1000:.1f}", f"{effect / 1000:.2f}", f"{effect / 1000:.0f}"}
    if not written & _numbers(claim.quote):
        return None
    return effect * 1e6 / abs(line.value - line.year_before)


def weight_text(share: float | None) -> str:
    if share is None:
        return ""
    if share > 1:
        return " (more than the whole change: other causes went the other way)"
    return f" (about {share:.0%} of the change)" if share >= 0.01 else " (less than 1% of the change)"
