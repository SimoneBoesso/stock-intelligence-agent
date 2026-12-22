"""Text of SEC filings: which sections to keep, how to cut them into passages.

What is kept (structure-aware chunking, as in the financial-RAG literature):
    10-K  Item 1 (Business), Item 1A (Risk Factors), Item 7 (MD&A): what the company does,
          what can go wrong, how management explains the year
    10-Q  Part I, Item 2 (MD&A). Its risk factors are left out: they repeat the 10-K's
          or only say that nothing changed.

Point in time: a chunk is "published" when the SEC accepted the filing
(``acceptanceDateTime`` of the submissions API, in UTC).

Only ``download_sections`` talks to the SEC (through edgartools); the rest is pure.
"""

from __future__ import annotations

import re
from collections.abc import Callable

import pandas as pd

from stock_intelligence.data.edgar import filing_url

FORMS = ("10-Q", "10-K")
SECTIONS = {  # form -> (item, name shown in passages)
    "10-K": (("Item 1", "Business"), ("Item 1A", "Risk factors"), ("Item 7", "MD&A")),
    "10-Q": (("Part I, Item 2", "MD&A"),),
}
SECTIONS_VERSION = 2  # files saved with another version are downloaded again (v1: MD&A only)
MIN_SECTION_WORDS = 100  # less is a heading the parser found without its text (Mastercard's 10-Q MD&A)
MAX_WORDS = 250  # chunk size: bge-small reads at most 512 tokens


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


def filing_documents(records: list[dict], chunker: Callable[[str], list[str]] = chunk_text) -> pd.DataFrame:
    """One row per chunk of the downloaded filings.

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
            for chunk in chunker(section["text"]):
                rows.append({
                    "text": f"{header}\n{chunk}",
                    "ticker": rec["ticker"],
                    "published_at": accepted,
                    "url": url,
                    "form": rec["form"],
                    "section": section["name"],
                    "accession_number": rec["accession_number"],
                })
    columns = ["text", "ticker", "published_at", "url", "form", "section", "accession_number"]
    return pd.DataFrame(rows, columns=columns)


def _section_text(report, item: str) -> str | None:
    """Text of one item, or None if the parser cannot find it (edgartools may raise instead)."""
    getter = getattr(report, "get", None)
    try:
        return getter(item) if callable(getter) else report[item]
    except (KeyError, LookupError, ValueError):
        return None


def download_sections(meta: dict) -> list[dict]:
    """Sections worth keeping of one 10-K or 10-Q, as [{"name", "text"}]. Needs network access to sec.gov.

    ``meta`` is a row of the filings table (ticker, cik, form, filed_at, accession_number).
    The SEC identity must be set before (``edgar.set_identity``).
    """
    from edgar import Filing  # imported here: only the download needs edgartools

    filing = Filing(form=meta["form"], filing_date=meta["filed_at"], company=meta["ticker"],
                    cik=int(meta["cik"]), accession_no=meta["accession_number"])
    report = filing.obj()
    sections = []
    for item, name in SECTIONS[meta["form"]]:
        text = _section_text(report, item)
        if text and len(text.split()) >= MIN_SECTION_WORDS:
            sections.append({"name": name, "text": text.strip()})
    return sections
