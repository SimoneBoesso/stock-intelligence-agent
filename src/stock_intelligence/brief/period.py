"""Is a quote about the quarter, or about a longer period (nine months, the full year)?

The most common error of the first test: a true sentence of the filing, but about the year, given
as the reason of the quarter. Filings write the period in the sentence, or once above a group of
sentences ("Year-to-Date Results Discussion", "36 Weeks"), so the closest mention above counts.
"""

from __future__ import annotations

import re

QUARTER = re.compile(
    r"\bthree[- ]months?\b|\bthree (and|or) (six|nine|twelve)[- ]months?\b"
    r"|\bquarter(s|ly)?\b|\bQ[1-4]\b|\b1[2-7] weeks\b",
    re.IGNORECASE,
)
LONGER = re.compile(
    r"\b(six|nine|twelve)[- ]months?\b|\byear[- ]to[- ]date\b|\b(2[4-8]|3[6-9]|40|5[23]) weeks\b"
    r"|\bfull[- ]year\b|\byears? ended\b|\b(during|for|in fiscal|for fiscal|during fiscal)( year)? 20\d\d\b",
    re.IGNORECASE,
)
SIDE_BY_SIDE = 80  # characters: "Three Months Ended ... Nine Months Ended ..." is a table with both
_SENTENCE_END = re.compile(r"(?:[.;•▪◦]|(?<=[A-Za-z])\])\s+(?=[A-Z•▪◦–(\[])")


def sentences(text: str) -> list[tuple[int, int]]:
    """(start, end) of each sentence; the "[Under: ...]" headings are one of their own."""
    cuts = [0, *(m.end() for m in _SENTENCE_END.finditer(text)), len(text)]
    return [(a, b) for a, b in zip(cuts, cuts[1:]) if a < b]


def locate(quote: str, text: str) -> tuple[int, int] | None:
    """Where the quote is in the text, whatever the spaces and the case."""
    words = [re.escape(w) for w in quote.strip(" .;,\"'").split()]
    match = re.search(r"\s+".join(words), text, re.IGNORECASE) if words else None
    return match.span() if match else None


def _last(pattern: re.Pattern, text: str) -> int:
    return max((m.start() for m in pattern.finditer(text)), default=-1)


def only_longer(text: str, form: str) -> bool:
    """A passage that never mentions the quarter: a 10-K compares full years, or it names a longer period."""
    return not QUARTER.search(text) and (form == "10-K" or bool(LONGER.search(text)))


def quote_period(quote: str, passage: str, form: str = "") -> str:
    """"quarter", "longer" or "unknown". A sentence or a table that covers both counts as the quarter."""
    where = locate(quote, passage)
    if where is None:
        around, above = quote, ""
    else:
        start, end = where
        parts = [(a, b) for a, b in sentences(passage) if b > start and a < end]
        around, above = passage[parts[0][0] : parts[-1][1]], passage[: parts[0][0]]
    if QUARTER.search(around):
        return "quarter"
    if LONGER.search(around):
        return "longer"
    quarter, longer = _last(QUARTER, above), _last(LONGER, above)
    if quarter == longer:  # neither is mentioned
        return "longer" if form == "10-K" else "unknown"
    if longer < quarter:
        return "quarter"
    table = quarter >= 0 and longer - quarter <= SIDE_BY_SIDE and ">" not in above[quarter:longer]  # not two headings
    return "quarter" if table else "longer"
