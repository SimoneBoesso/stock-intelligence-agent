"""Hybrid search over the passages of SEC filings: embeddings and BM25, fused with RRF.

Passages are cut along paragraphs and start with the headings above them, so that a
sentence about one segment is not read as the whole company.
"""

from __future__ import annotations

import re

import numpy as np

from stock_intelligence.data.filings import MAX_WORDS, chunk_text, filing_documents
from stock_intelligence.rag.ranking import bm25_scores, rrf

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


class PassageSearch:
    """Vector and BM25 rankings over the passages of some documents, fused with RRF.

    The headings are for the reader: ranking ignores them, because "Net Sales > Net Earnings" above
    a segment pushed it over the passage about the whole company.
    """

    def __init__(self, records: list[dict], model=None) -> None:
        self.passages = filing_documents(records, chunker=chunk_with_headings)
        self._bodies = [_HEADINGS.sub("", text) for text in self.passages["text"]]
        self.model = model  # None: BM25 only (tests, machines without the embedding model)
        self._vectors = None
        if model is not None and not self.passages.empty:
            self._vectors = np.asarray(model.encode(self._bodies, normalize_embeddings=True,
                                                    show_progress_bar=False))

    def search(self, query: str, k: int):
        if self.passages.empty:
            return self.passages
        rankings = [np.argsort(-bm25_scores(query, self._bodies), kind="stable").tolist()]
        if self._vectors is not None:
            similarity = self._vectors @ np.asarray(
                self.model.encode(query, normalize_embeddings=True, show_progress_bar=False))
            rankings.insert(0, np.argsort(-similarity, kind="stable").tolist())
        return self.passages.iloc[rrf(rankings)[:k]].reset_index(drop=True)
