"""Text of SEC filings for retrieval: which sections to keep, how to chunk them, and the index rows.

What is kept (structure-aware chunking, as in the financial-RAG literature):
    8-K   the text of each disclosed item (except 9.01, the list of exhibits)
          and the attached press release (EX-99.1), where the earnings numbers are
    10-Q  Part I, Item 2: Management's Discussion and Analysis (MD&A)
    10-K  Item 7: MD&A

Point in time: a chunk is "published" when the SEC accepted the filing
(``acceptanceDateTime`` of the submissions API, in UTC; e.g. Apple's earnings 8-K
is accepted at 20:30 UTC = 16:30 New York, right after its press release).
The filing date alone would be wrong: an 8-K accepted at 22:00 carries that day's date.

Only ``download_sections`` talks to the SEC (through edgartools); the rest is pure.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable

import pandas as pd

from stock_intelligence.data.edgar import filing_url

FORMS = ("8-K", "10-Q", "10-K")
SKIP_ITEMS = {"9.01"}  # "Financial Statements and Exhibits": only a list of attachments
MAX_WORDS = 250  # chunk size: bge-small reads at most 512 tokens
MAX_PRESS_RELEASE_WORDS = 3_000  # the narrative part; the tail is mostly tables and boilerplate
MDA_SECTION = {"10-Q": "Part I, Item 2", "10-K": "Item 7"}

_ITEM_NUMBER = re.compile(r"(\d+\.\d+)")


def item_number(item: str) -> str:
    """'Item 2.02' or '2.02 Results of...' → '2.02' ('' if there is none)."""
    match = _ITEM_NUMBER.search(item)
    return match.group(1) if match else ""


def chunk_text(text: str, max_words: int = MAX_WORDS) -> list[str]:
    """Split ``text`` into chunks of about ``max_words`` words, cutting between paragraphs.

    A paragraph longer than ``max_words`` is cut between words.
    """
    chunks: list[str] = []
    current: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        words = paragraph.split()
        if not words:
            continue
        if current and len(current) + len(words) > max_words:
            chunks.append(" ".join(current))
            current = []
        while len(words) > max_words:
            chunks.append(" ".join(words[:max_words]))
            words = words[max_words:]
        current.extend(words)
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_id(accession_number: str, section: str, i: int) -> int:
    """Stable int64 id of a chunk (the index key is (ticker, article_id))."""
    digest = hashlib.sha1(f"{accession_number}|{section}|{i}".encode()).digest()
    return int.from_bytes(digest[:8], "big") & (2**62 - 1)


def filing_documents(records: list[dict], chunker: Callable[[str], list[str]] = chunk_text) -> pd.DataFrame:
    """Index rows (text, ticker, published_at, article_id, source, url) for downloaded filings.

    Each chunk starts with a one-line header (company, form, section, date): a chunk
    of an MD&A says "revenue grew 6%" without saying whose, the header keeps that context.
    """
    rows = []
    for rec in records:
        accepted = pd.Timestamp(rec["accepted_at"])
        accepted = accepted.tz_localize("UTC") if accepted.tzinfo is None else accepted.tz_convert("UTC")
        url = filing_url(rec["cik"], rec["accession_number"], rec["primary_document"])
        for section in rec.get("sections", []):
            header = f"{rec['ticker']} {rec['form']} {section['name']} (SEC filing, {accepted.date()})"
            for i, chunk in enumerate(chunker(section["text"])):
                rows.append({
                    "text": f"{header}\n{chunk}",
                    "ticker": rec["ticker"],
                    "published_at": accepted,
                    "article_id": chunk_id(rec["accession_number"], section["name"], i),
                    "source": f"SEC {rec['form']}",
                    "url": url,
                    "form": rec["form"],
                    "section": section["name"],
                    "accession_number": rec["accession_number"],
                })
    columns = ["text", "ticker", "published_at", "article_id", "source", "url", "form", "section", "accession_number"]
    return pd.DataFrame(rows, columns=columns)


def _clip_words(text: str, max_words: int) -> str:
    words = text.split()
    return text if len(words) <= max_words else " ".join(words[:max_words])


def _item_text(report, number: str) -> str | None:
    """Text of an 8-K item, or None if the parser cannot find it.

    The SEC metadata and the document can disagree (an AMZN 8-K listed as item 8.01
    whose text only has "Item 3" and "Item 4"): edgartools then raises instead of
    returning None. A missing item must not cost the whole filing.
    """
    getter = getattr(report, "get", None)
    try:
        return getter(number) if callable(getter) else report[number]
    except (KeyError, LookupError, ValueError):
        return None


def download_sections(meta: dict) -> list[dict]:
    """Sections worth indexing of one filing, as [{"name", "text"}]. Needs network access to sec.gov.

    ``meta`` is a row of the filings table (ticker, cik, form, filed_at, accession_number, items).
    The SEC identity must be set before (``edgar.set_identity``).
    """
    from edgar import Filing  # imported here: only the download needs edgartools

    filing = Filing(form=meta["form"], filing_date=meta["filed_at"], company=meta["ticker"],
                    cik=int(meta["cik"]), accession_no=meta["accession_number"])
    report = filing.obj()
    sections: list[dict] = []
    if meta["form"] == "8-K":
        items = [i for i in str(meta.get("items") or "").split(",") if i] or list(report.items or [])
        for item in items:
            number = item_number(item)
            if not number or number in SKIP_ITEMS:
                continue
            text = _item_text(report, number)
            if text and text.strip():
                sections.append({"name": f"Item {number}", "text": text.strip()})
        releases = report.press_releases
        if releases:
            text = releases[0].text()
            if text and text.strip():
                sections.append({"name": "Press release", "text": _clip_words(text.strip(), MAX_PRESS_RELEASE_WORDS)})
    else:
        text = report[MDA_SECTION[meta["form"]]]
        if text and text.strip():
            sections.append({"name": "MD&A", "text": text.strip()})
    return sections


def download_press_release(meta: dict) -> str | None:
    """Full text of the press release (EX-99.1) of an 8-K, not clipped. Needs network access to sec.gov."""
    from edgar import Filing

    filing = Filing(form=meta["form"], filing_date=meta["filed_at"], company=meta["ticker"],
                    cik=int(meta["cik"]), accession_no=meta["accession_number"])
    releases = filing.obj().press_releases
    if not releases:
        return None
    text = releases[0].text()
    return text.strip() if text and text.strip() else None
