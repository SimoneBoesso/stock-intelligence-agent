"""Extract the headline quarterly figures from an earnings press release, and score them.

The LLM reads the press release (EX-99.1 of an 8-K, item 2.02) and returns the GAAP figures of
the quarter just ended. Each field is compared with what the company later tagged in XBRL
(``data/xbrl.py``): a check that does not depend on the LLM or on our judgement.

Statuses of one field:
    correct      within tolerance (1% for amounts, 1 cent for EPS: press releases round)
    scale_error  right digits, wrong unit (×1,000 or ×1,000,000: "in millions" missed)
    sign_error   right size, wrong sign (a loss reported as a profit)
    wrong        any other value
    missing      the LLM returned null but the company reported a value
    no_truth     no XBRL value to compare with (e.g. Q4 EPS): left out of the accuracy
    not_in_text  (protocol v2) the true value does not appear in the press release in any
                 standard format: nothing to extract, left out of the accuracy
"""

from __future__ import annotations

import json
import re
from datetime import date

from pydantic import BaseModel, ValidationError, field_validator

from stock_intelligence.agent.forecast import extract_json
from stock_intelligence.llm.call import call_llm

FIELDS = ("revenue", "net_income", "eps_diluted")
REL_TOLERANCE = 0.01
EPS_TOLERANCE = 0.011
MAX_CHARS = 60_000  # ~15k tokens: whole press release with its tables
STATUSES = ("correct", "scale_error", "sign_error", "wrong", "missing", "no_truth", "not_in_text")


class EarningsFigures(BaseModel):
    period_end: date | None = None
    revenue: float | None = None
    net_income: float | None = None
    eps_diluted: float | None = None

    @field_validator("revenue", "net_income", "eps_diluted", mode="before")
    @classmethod
    def _number(cls, v):
        """Accept "1,234.5" or "$2.01" as well as numbers; anything else becomes a validation error."""
        if isinstance(v, str):
            cleaned = v.replace(",", "").replace("$", "").strip()
            return None if cleaned.lower() in ("", "null", "none", "n/a") else float(cleaned)
        return v


def build_prompt(company: str, text: str) -> str:
    return f"""You extract figures from an earnings press release of {company}.

Return the GAAP figures of the MOST RECENT FISCAL QUARTER reported (not year-to-date, not full
year, not adjusted/non-GAAP, not guidance):
- period_end: last day of that quarter, YYYY-MM-DD
- revenue: total revenue / net sales / total net revenue, in US dollars as a plain number
  (e.g. $111.2 billion -> 111200000000; a table "in millions" showing 1,234 -> 1234000000)
- net_income: GAAP net income (net earnings) attributable to the company, in US dollars
- eps_diluted: GAAP diluted earnings per share, in US dollars per share

Use null for a figure that is not in the text. Do not compute figures that are not stated.
Respond with ONLY a JSON object with the keys period_end, revenue, net_income, eps_diluted.

PRESS RELEASE:
{text[:MAX_CHARS]}
"""


def extract_figures(company: str, text: str, max_retries: int = 1) -> EarningsFigures:
    """LLM extraction with one retry on invalid JSON. Raises RuntimeError if it never validates."""
    prompt = build_prompt(company, text)
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        raw = call_llm(prompt if attempt == 0 else f"{prompt}\n\nValidation error: {last_error}. Fix the JSON.")
        try:
            return EarningsFigures.model_validate_json(extract_json(raw))
        except (ValueError, ValidationError, json.JSONDecodeError) as e:
            last_error = e
    raise RuntimeError(f"Extraction failed after retries: {last_error}")


def value_formats(field: str, value: float) -> list[str]:
    """The ways a figure is usually written in a press release (docs/extraction.md, protocol v2)."""
    v = abs(value)
    if field == "eps_diluted":
        return [f"{v:.2f}"]
    millions, thousands, billions = round(v / 1e6), round(v / 1e3), v / 1e9
    return [f"{millions:,}", str(millions), f"{thousands:,}", f"{billions:.1f} billion", f"{billions:.2f} billion"]


def value_in_text(field: str, value: float, text: str) -> bool:
    """Does the true value appear in the text? Numbers must not be glued to other digits."""
    flat = re.sub(r"\s+", " ", text)
    for written in value_formats(field, value):
        if re.search(rf"(?<![\d.,]){re.escape(written)}(?![\d]|[.,]\d)", flat, flags=re.IGNORECASE):
            return True
    return False


def field_status(field: str, predicted: float | None, truth: float | None, text: str | None = None) -> str:
    """Status of one field. With ``text`` (protocol v2), a value absent from it is "not_in_text"."""
    if truth is None:
        return "no_truth"
    if text is not None and not value_in_text(field, truth, text):
        return "not_in_text"
    if predicted is None:
        return "missing"
    if field == "eps_diluted":
        if abs(predicted - truth) <= EPS_TOLERANCE:
            return "correct"
    elif abs(predicted - truth) <= REL_TOLERANCE * abs(truth):
        return "correct"
    if truth != 0 and predicted != 0:
        ratio = predicted / truth
        if ratio < 0 and abs(abs(ratio) - 1) <= REL_TOLERANCE:
            return "sign_error"
        for scale in (1e3, 1e6, 1e-3, 1e-6):
            if abs(ratio / scale - 1) <= REL_TOLERANCE:
                return "scale_error"
    return "wrong"
