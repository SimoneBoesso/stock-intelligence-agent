"""The judge: does a claim read its source correctly? One LLM call per claim.

``explain.check_claim`` proves that a quote and its numbers exist. The judge looks for what code
cannot see: the wrong part of the company, the wrong period, an effect turned upside down.

The LLM answers separate questions and code draws the verdict: asked for one overall verdict (j1),
it rejected half of the good claims. How much a cause weighs is not its job either: code computes
it (``explain.effect_share``). A reply that cannot be read counts as a rejection.
"""

from __future__ import annotations

import json
from typing import Literal

from openai import BadRequestError
from pydantic import BaseModel, ValidationError

from stock_intelligence.agent.forecast import extract_json
from stock_intelligence.llm.call import call_llm, strict_schema

ACCEPTED = "supported"
UNREADABLE = "unreadable"


class Checks(BaseModel):
    """The answers, in the order the model writes them: what the source is about comes first."""

    source_is_about: str
    period: Literal["same_quarter", "other_period", "not_stated"]
    part: Literal["whole_company", "part_named_in_sentence", "part_not_named_in_sentence"]
    stated_or_follows: bool
    direction_correct: bool
    amounts_correct: bool
    as_large_a_year_before: bool

    @property
    def verdict(self) -> str:
        if not self.stated_or_follows:
            return "not_in_source"
        if self.period == "other_period":
            return "wrong_period"
        if self.part == "part_not_named_in_sentence":
            return "wrong_scope"
        if not self.direction_correct or not self.amounts_correct:
            return "contradicted"
        if self.as_large_a_year_before:
            return "not_a_change"
        return ACCEPTED


def build_prompt(card: str, figure: str, claim: str, quote: str, passage: str) -> str:
    return f"""You check one sentence of a report that explains why a company's quarterly figures changed
from the same quarter of the year before. Compare the sentence with its source, one question at a time.

FIGURES OF THE WHOLE COMPANY (already checked):
{card}

SOURCE PASSAGE ("[Under: ...]" lists the headings above it; one passage can cover several segments and
periods, so look at the text right around the quote):
{passage}

SENTENCE TO CHECK (explains: {figure}): {claim}
QUOTE GIVEN AS PROOF: {quote}

Answer:
- source_is_about: in a few words, the part of the company and the period the quote refers to;
- period: "same_quarter" if the quote is about this quarter against the same quarter a year before;
  "other_period" if it is about six or nine months, a full year, or a comparison with the previous quarter;
- part: "whole_company"; or, if the quote is about a segment, a region or a product,
  "part_named_in_sentence" when the sentence names that part, else "part_not_named_in_sentence";
- stated_or_follows: true if the passage states it or it follows by plain accounting. Higher revenue,
  gross margin or operating income raises net income; higher costs, interest or taxes lower it; higher
  selling prices raise revenue. False only if the cause itself is not in the passage;
- direction_correct: true if the effect goes the way the sentence says (if the source says that
  expenses decreased earnings, the expenses went up, not down);
- amounts_correct: true if every amount in the sentence belongs to what the sentence says it does
  (true if there are no amounts);
- as_large_a_year_before: true only if the passage says that the same item was as large or larger in
  the year-before quarter, so that it cannot explain an increase.

Do not judge whether the cause is important: small and partial causes are fine.
"""


def judge_claim(card: str, claim: dict, passage: str, max_retries: int = 1) -> Checks | None:
    """The answers, or None if no reply can be read: the caller must treat it as a rejection."""
    prompt = build_prompt(card, claim["figure"], claim["claim"], claim["quote"], passage)
    for _ in range(max_retries + 1):
        try:
            return Checks.model_validate_json(extract_json(call_llm(prompt, response_format=strict_schema(Checks))))
        except (ValueError, ValidationError, json.JSONDecodeError, BadRequestError):
            continue
    return None
