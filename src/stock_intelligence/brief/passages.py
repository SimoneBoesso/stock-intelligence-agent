"""Documents of a quarter and hybrid search over their passages.

The documents of a quarter are its earnings release (8-K, item 2.02) and the 10-Q or
10-K of the same period. A brief needs few documents (~50 passages each quarter), so they are
embedded on the fly: no index to keep in sync.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from stock_intelligence.brief.period import only_longer
from stock_intelligence.data.filings import MAX_WORDS, chunk_text, filing_documents
from stock_intelligence.rag.strategies import bm25_scores, rrf

# The 10-Q/10-K comes out with the release or some weeks later (a 10-K can take over a month)
REPORT_WINDOW = (pd.Timedelta(days=-2), pd.Timedelta(days=45))
MIN_QUARTER_GAP = pd.Timedelta(days=60)
MAX_HEADING_WORDS = 12
HEADINGS_KEPT = 3
_PERIOD_HEADING = re.compile(r"\d\d Weeks")  # PepsiCo: "12 Weeks" (quarter), "36 Weeks" (year to date)
_HEADINGS = re.compile(r"^\[Under: .*?\] ", re.MULTILINE)


def _is_heading(paragraph: str) -> bool:
    """A short line with no final punctuation, no figures and no list marker."""
    words = paragraph.split()
    if _PERIOD_HEADING.fullmatch(paragraph):
        return True
    return (0 < len(words) <= MAX_HEADING_WORDS and paragraph[0].isupper() and paragraph[-1] not in ".;:,•"
            and not re.search(r"\d{2,}|[$%]", paragraph))


def chunk_with_headings(text: str, max_words: int = MAX_WORDS) -> list[str]:
    """Like ``chunk_text``, but each chunk starts with the last headings above it.

    Without them "Net earnings decreased 1% to $868 million" reads as the whole company,
    when the heading a page above says it is one segment.
    """
    chunks: list[str] = []
    block: list[str] = []
    headings: list[str] = []
    above: list[str] = []  # headings when the current block started

    def close() -> None:
        prefix = f"[Under: {' > '.join(above)}] " if above else ""
        chunks.extend(prefix + c for c in chunk_text("\n\n".join(block), max_words))

    size = 0
    for paragraph in (p.strip() for p in re.split(r"\n\s*\n", text)):
        if not paragraph:
            continue
        n = len(paragraph.split())
        if block and size + n > max_words:
            close()
            block, size, above = [], 0, list(headings)
        block.append(paragraph)
        size += n
        lines = [re.sub(r"\s+", " ", x).strip() for x in paragraph.splitlines()]
        for line in lines if len(lines) <= 2 else []:
            if line and _is_heading(line):
                headings = [h for h in headings if h != line][-(HEADINGS_KEPT - 1):] + [line]
    if block:
        close()
    return chunks


def _accepted(record: dict) -> pd.Timestamp:
    ts = pd.Timestamp(record["accepted_at"])
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def quarter_records(records: list[dict], accession_number: str) -> list[dict]:
    """The earnings release and the first 10-Q/10-K accepted around it."""
    release = next(r for r in records if r["accession_number"] == accession_number)
    low, high = (_accepted(release) + delta for delta in REPORT_WINDOW)
    reports = [r for r in records if r["form"] in ("10-Q", "10-K") and low <= _accepted(r) <= high]
    return [release] + sorted(reports, key=_accepted)[:1]


def previous_release(records: list[dict], accession_number: str) -> str | None:
    """Accession number of the earnings release of the quarter before."""
    release = next(r for r in records if r["accession_number"] == accession_number)
    earlier = [r for r in records if r["form"] == "8-K" and "2.02" in str(r.get("items") or "")
               and _accepted(release) - _accepted(r) >= MIN_QUARTER_GAP]
    return max(earlier, key=_accepted)["accession_number"] if earlier else None


class PassageSearch:
    """Vector and BM25 rankings over the passages of some documents, fused with RRF.

    The headings are for the reader: ranking ignores them, because "Net Sales > Net Earnings" above
    a segment pushed it over the passage about the whole company.
    """

    def __init__(self, records: list[dict], model=None, *, quarter_only: bool = False) -> None:
        passages = filing_documents(records, chunker=chunk_with_headings)
        if quarter_only:  # leave out what is only about nine months or the full year
            longer = [only_longer(text, form) for text, form in zip(passages["text"], passages["form"])]
            passages = passages[[not x for x in longer]].reset_index(drop=True)
        self.passages = passages
        self._bodies = [_HEADINGS.sub("", text) for text in self.passages["text"]]
        self.model = model  # None: BM25 only (tests, machines without the embedding model)
        self._vectors = None
        if model is not None and not self.passages.empty:
            self._vectors = np.asarray(model.encode(self._bodies, normalize_embeddings=True,
                                                    show_progress_bar=False))

    def search(self, query: str, k: int) -> pd.DataFrame:
        if self.passages.empty:
            return self.passages
        rankings = [np.argsort(-bm25_scores(query, self._bodies), kind="stable").tolist()]
        if self._vectors is not None:
            similarity = self._vectors @ np.asarray(
                self.model.encode(query, normalize_embeddings=True, show_progress_bar=False))
            rankings.insert(0, np.argsort(-similarity, kind="stable").tolist())
        return self.passages.iloc[rrf(rankings)[:k]].reset_index(drop=True)
