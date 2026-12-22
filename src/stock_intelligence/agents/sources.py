"""What agents may cite, and the checks code does before the judge sees anything.

Every fact has an id:
    M3   a metric computed by code (fundamentals.metrics)
    V2   a figure of the valuation computed by code (intrinsic value, market value, margin of safety)
    F12  a passage of the company's 10-K or 10-Q, as ``search_filings`` returned it
    W4   a web page, as ``web_search`` returned it

A claim of the analyst or the researcher cites one F or W id and copies a sentence of it: code
checks that the sentence is there and that the claim's numbers come from it. A point of the bull or
the bear cites ids of metrics and of claims that passed: code checks that they exist and that its
numbers are in them (rounding allowed: 36.9% may be written 37%).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from stock_intelligence.fundamentals.metrics import Metric
from stock_intelligence.rag import quotes

ID = re.compile(r"^[MVFW]\d+$")
INLINE_ID = re.compile(r"\b[MVFW]\d+\b")  # "(F3)" in an argument is a citation, not the number 3


class Claim(BaseModel):
    text: str = Field(description="The claim, one sentence, in your own words")
    source: str = Field(description="Id of the passage or page it comes from, e.g. F3 or W2")
    quote: str = Field(description="One sentence copied exactly from that source, which supports the claim")


class Point(BaseModel):
    argument: str = Field(description="The argument, one or two sentences")
    sources: list[str] = Field(description="Ids of the facts it rests on: metrics (M), filings (F), web (W)")


@dataclass
class Checked:
    """The claims that passed and those that did not, with the reason."""
    kept: list[Claim] = field(default_factory=list)
    rejected: list[tuple[Claim, str]] = field(default_factory=list)


def _decimals(number: str) -> int:
    return len(number.partition(".")[2])


def number_in(number: str, sources: set[str]) -> bool:
    """Is ``number`` one of ``sources``, maybe rounded (37 for 36.9) or in another unit (7.66 for 7,660)?"""
    if quotes.known(number, sources):
        return True
    value, d = float(number), _decimals(number)
    return any(round(float(s), d) == value or round(float(s) / 1000, d) == value for s in sources)


class SourceBook:
    """The facts of one analysis by id, and the checks against them."""

    def __init__(self, metrics: list[Metric], filings=None, web=None) -> None:
        self.metrics = {m.id: m for m in metrics}
        self.filings = filings  # rag.filings_tool.FilingSearch: its ``cited`` passages
        self.web = web  # agents.web.WebSearch: its ``cited`` pages
        self.claims: dict[str, Claim] = {}  # id -> claims that passed, citing it

    def text_of(self, source: str) -> str | None:
        if source in self.metrics:
            return self.metrics[source].text()
        if self.filings is not None and source in self.filings.cited:
            return self.filings.cited[source]["text"]
        if self.web is not None and source in self.web.cited:
            return self.web.cited[source]["content"]
        return None

    def check_claims(self, claims: list[Claim], prefix: str) -> Checked:
        """Keep the claims whose quote is in the cited source (``prefix`` "F" or "W") and whose numbers it holds.

        An inexact quote (a few words skipped) is replaced by the real sentence.
        """
        checked = Checked()
        for claim in claims:
            source = claim.source.strip().strip("[]")
            text = self.text_of(source) if source.startswith(prefix) else None
            if text is None:
                checked.rejected.append((claim, f"{claim.source} is not a {prefix} source that was retrieved"))
                continue
            _, quote = quotes.find_quote(claim.quote, [text], hint=0)
            problem = quotes.check_claim(claim.text, quote, text)
            if problem:
                checked.rejected.append((claim, problem))
                continue
            fixed = claim.model_copy(update={"source": source, "quote": quote})
            checked.kept.append(fixed)
            self.claims.setdefault(source, fixed)
        return checked

    def check_point(self, point: Point) -> str | None:
        """None if the point rests on existing facts and its numbers are in them, otherwise the problem."""
        ids = [s.strip().strip("[]") for s in point.sources]
        if not ids:
            return "no source cited"
        unknown = [s for s in ids if not ID.match(s) or (s not in self.metrics and s not in self.claims)]
        if unknown:
            return f"sources not in the dossier: {', '.join(unknown)}"
        texts = " ".join(self.metrics[s].text() if s in self.metrics
                         else f"{self.claims[s].text} {self.claims[s].quote}" for s in ids)
        sources = quotes.numbers(texts)
        sources |= quotes.differences(sources) if len(sources) < 12 else set()
        missing = sorted(n for n in quotes.numbers(INLINE_ID.sub("", point.argument)) if not number_in(n, sources))
        return f"numbers not in the cited facts: {', '.join(missing)}" if missing else None
