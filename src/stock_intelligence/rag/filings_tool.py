"""``search_filings``: the tool agents use to read a company's latest 10-K and 10-Qs.

Every passage an agent sees gets an id (F1, F2, ...), the same if it comes back in a later search.
Claims cite these ids; ``verify`` then checks in code that the quote is really in the cited passage
and that the numbers of the claim come from it.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

import pandas as pd

from stock_intelligence.config import EMBED_MODEL, EMBEDDINGS_CACHE_DIR
from stock_intelligence.data.ensure import load_reports
from stock_intelligence.rag import quotes
from stock_intelligence.rag.search import PassageSearch

Section = Literal["Business", "Risk factors", "MD&A"]
SECTIONS: tuple[str, ...] = Section.__args__
DEFAULT_K = 5
MAX_K = 8


@lru_cache(maxsize=1)
def load_embedder():
    """The embedding model, loaded once per process (a few seconds)."""
    from sentence_transformers import SentenceTransformer  # imported here: heavy, and tests do without

    return SentenceTransformer(EMBED_MODEL)


class FilingSearch:
    name = "search_filings"
    description = (
        "Search the company's latest annual report (10-K) and the quarterly reports (10-Q) filed after it. "
        "Returns passages, each with an id like F3 to cite. Ask one specific question per search, in the "
        "words a filing would use (e.g. 'competition pricing pressure market share'). Sections: "
        "'Business' (what the company does, products, competitors), 'Risk factors', "
        "'MD&A' (management's explanation of results)."
    )

    def __init__(self, search: PassageSearch, k: int = DEFAULT_K) -> None:
        self.search_engine = search
        self.k = k
        self.cited: dict[str, dict] = {}  # id -> passage (text, form, section, url, ...)
        self._ids: dict[int, str] = {}  # row of the passage table -> id

    @classmethod
    def for_company(cls, ticker: str, model=None, k: int = DEFAULT_K) -> FilingSearch:
        """From the reports on disk (run ``ensure_data`` first). ``model=None`` loads the embedding model."""
        reports = load_reports(ticker)
        if not reports:
            raise FileNotFoundError(f"no reports of {ticker} on disk: run ensure_data first")
        model = load_embedder() if model is None else model
        cache = EMBEDDINGS_CACHE_DIR / EMBED_MODEL.replace("/", "__") / ticker
        return cls(PassageSearch(reports, model, cache_dir=cache), k)

    @property
    def schema(self) -> dict:
        """The tool definition in the OpenAI / Groq function-calling format."""
        return {"type": "function", "function": {
            "name": self.name, "description": self.description,
            "parameters": {"type": "object", "properties": {
                "query": {"type": "string", "description": "What to look for, in the words of a filing"},
                "section": {"type": ["string", "null"], "enum": [*SECTIONS, None],
                            "description": "Only this section; null for all"},
            }, "required": ["query", "section"], "additionalProperties": False},
        }}

    def _id(self, row: int, passage: pd.Series) -> str:
        if row not in self._ids:
            self._ids[row] = f"F{len(self._ids) + 1}"
            self.cited[self._ids[row]] = {
                "text": passage["text"], "form": passage["form"], "section": passage["section"],
                "filed": str(passage["published_at"].date()), "url": passage["url"],
            }
        return self._ids[row]

    def __call__(self, query: str, section: str | None = None, k: int | None = None) -> str:
        """The passages found, as text for the LLM: a header line with the id, then the passage."""
        if section is not None and section not in SECTIONS:
            return f"Unknown section {section!r}: use one of {', '.join(SECTIONS)} or none."
        k = min(k or self.k, MAX_K)
        found = self.search_engine.search(query, k, sections=[section] if section else None)
        blocks = []
        for row, passage in found.iterrows():
            fid = self._id(int(row), passage)
            body = passage["text"].split("\n", 1)[-1]
            blocks.append(f"[{fid}] {passage['form']} filed {passage['published_at'].date()}, "
                          f"{passage['section']}\n{body}")
        return "\n\n".join(blocks) if blocks else "No passage found."

    def verify(self, fid: str, quote: str, claim: str) -> tuple[str | None, str]:
        """(problem or None, the quote to keep): is ``quote`` in passage ``fid``, are the claim's numbers in it?

        An inexact quote (a few words skipped) becomes the real sentence of the passage.
        """
        if fid not in self.cited:
            return f"{fid} is not a passage that was retrieved", quote
        passage = self.cited[fid]["text"]
        _, quote = quotes.find_quote(quote, [passage], hint=0)
        return quotes.check_claim(claim, quote, passage), quote
