"""Key figures of an earnings release, with their source and the change on a year before.

Who does what (docs/earnings_agent_plan.md, steps 1 and 2):
    this quarter   read by the LLM in the press release (extraction/earnings.py)
    source line    found by code: the line of the release where that number is written
    year before    from SEC XBRL, using only filings made before the release
    change         computed by code, never by the LLM
    cross-check    the table row that shows last year's XBRL value also shows this year's figure,
                   exact and with the same definition. If the LLM picked a rounded figure or
                   another row (net sales instead of total revenue), the row wins, with a note

A figure that is missing, or that is not written in the release, is reported as such.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

from stock_intelligence.data.xbrl import QUARTER_DAYS, YEAR_DAYS, quarter_value
from stock_intelligence.extraction.earnings import FIELDS, EarningsFigures, value_in_text

LABELS = {"revenue": "Revenue", "net_income": "Net income", "eps_diluted": "Diluted EPS"}
FIELD_WORDS = {
    "revenue": re.compile(r"\b(revenues?|net sales)\b", re.IGNORECASE),
    "net_income": re.compile(r"\bnet (income|earnings|loss)\b", re.IGNORECASE),
    "eps_diluted": re.compile(r"\bper (diluted |common )*share\b|\bEPS\b|\bdiluted\b", re.IGNORECASE),
}
YEAR_GAP_DAYS = (350, 380)  # 52- and 53-week fiscal years included
MAX_ROW_GAP = 0.10  # the row figure must be this close to the LLM's: other columns are not candidates
ROUNDING = 0.051e9  # "$4.8 billion" stands for anything between 4.75 and 4.85
_MILLIONS = re.compile(r"(?<![\d.,])\d{1,3}(?:,\d{3})+(?![\d]|[.,]\d)")


@dataclass(frozen=True)
class CardLine:
    field: str
    value: float | None  # as extracted by the LLM
    source: str | None  # line of the release with that number; None = not verified
    year_before: float | None
    change: float | None  # 0.19 = +19%
    note: str = ""


def source_line(field: str, value: float | None, text: str) -> str | None:
    """First line of the release that names the field and contains the number."""
    if value is None:
        return None
    for line in text.splitlines():
        if FIELD_WORDS[field].search(line) and value_in_text(field, value, line):
            return re.sub(r"\s+", " ", line).strip(" •-")
    return None


def year_before_value(facts: pd.DataFrame, field: str, period_end: pd.Timestamp, released: str) -> float | None:
    """Value of the same quarter one year earlier, as known just before the release."""
    released_on = pd.Timestamp(released).tz_localize(None).normalize()
    known = facts[facts["filed"] < released_on]
    periods = known[known["days"].between(*QUARTER_DAYS) | known["days"].between(*YEAR_DAYS)]
    gap = (pd.Timestamp(period_end) - periods["end"]).dt.days
    ends = periods.loc[gap.between(*YEAR_GAP_DAYS), "end"]
    return quarter_value(known, field, ends.max())[0] if not ends.empty else None


def table_row(field: str, value: float | None, before: float | None, text: str) -> tuple[float, str] | None:
    """(this quarter's figure, row) from the row of the release that contains last year's figure."""
    if value is None or not before or field == "eps_diluted":  # EPS is written in full: nothing to refine
        return None
    anchor = f"{abs(before) / 1e6:,.0f}"
    for line in text.splitlines():
        numbers = _MILLIONS.findall(line)
        if anchor not in numbers or not FIELD_WORDS[field].search(line):
            continue
        figures = [int(n.replace(",", "")) * 1e6 for n in numbers if n != anchor]
        close = [f for f in figures if abs(f - abs(value)) <= MAX_ROW_GAP * abs(value)]
        if close:
            best = min(close, key=lambda f: abs(f - abs(value)))
            return (best if value >= 0 else -best), re.sub(r"\s+", " ", line).strip(" •-")
    return None


def relative_change(value: float | None, before: float | None) -> float | None:
    """None when it has no meaning: a missing value, or a loss or zero the year before."""
    if value is None or before is None or before <= 0:
        return None
    return value / before - 1


def build_card(figures: EarningsFigures, text: str, facts: pd.DataFrame, released: str) -> list[CardLine]:
    lines = []
    for field in FIELDS:
        value = getattr(figures, field)
        source = source_line(field, value, text)
        before = None
        if figures.period_end is not None:
            before = year_before_value(facts, field, pd.Timestamp(figures.period_end), released)
        note = ""
        row = table_row(field, value, before, text)
        if row is not None:
            exact, source = row
            if abs(exact - value) > ROUNDING:
                note = f"the LLM had extracted {_amount(field, value)}, from another row"
            value = exact
        # no change on a number that could not be traced back to the release
        change = relative_change(value, before) if source else None
        lines.append(CardLine(field, value, source, before, change, note))
    return lines


def _amount(field: str, value: float | None) -> str:
    if value is None:
        return "not found"
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):.2f}" if field == "eps_diluted" else f"{sign}${abs(value) / 1e9:.1f} billion"


def render(company: str, figures: EarningsFigures, released: str, lines: list[CardLine]) -> str:
    """The card as Markdown."""
    out = [f"# {company}: quarter ended {figures.period_end or 'not found'}", "",
           f"Released {released[:10]}. GAAP figures.", "",
           "| | This quarter | A year before | Change |", "|---|---|---|---|"]
    for line in lines:
        change = "n/a" if line.change is None else f"{line.change:+.0%}"
        if change in ("+0%", "-0%"):
            change = "about 0%"
        mark = " ⚠ not verified" if line.value is not None and line.source is None else ""
        out.append(f"| {LABELS[line.field]} | {_amount(line.field, line.value)}{mark} "
                   f"| {_amount(line.field, line.year_before)} | {change} |")
    out += ["", "**Where the figures come from**", ""]
    for line in lines:
        if line.value is None:
            where = "not found in the release"
        elif line.source is None:
            where = "extracted by the LLM, but this number is not written next to its name in the release"
        else:
            where = f'"{line.source[:200]}"' + (f" ({line.note})" if line.note else "")
        out.append(f"- {LABELS[line.field]}: {where}")
    out += ["", "Year-before figures: SEC XBRL, filings made before the release. Changes are computed by code."]
    return "\n".join(out)
