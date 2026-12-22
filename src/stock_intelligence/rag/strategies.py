"""Building blocks of the hybrid search: keyword scoring (BM25), rank fusion (RRF), near-duplicate removal."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from difflib import SequenceMatcher

import numpy as np
import pandas as pd

DUPLICATE_RATIO = 0.85  # headline similarity above which two items count as the same story

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(str(text).lower())


def bm25_scores(query: str, docs: Sequence[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    """Okapi BM25 score of every document for ``query`` (higher = better lexical match)."""
    tokenized = [tokenize(d) for d in docs]
    n = len(tokenized)
    if n == 0:
        return np.zeros(0)
    lengths = np.array([len(t) for t in tokenized], dtype=float)
    avg_len = lengths.mean() or 1.0
    df = Counter(term for t in tokenized for term in set(t))
    scores = np.zeros(n)
    for term in set(tokenize(query)):
        if term not in df:
            continue
        idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
        tf = np.array([t.count(term) for t in tokenized], dtype=float)
        scores += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lengths / avg_len))
    return scores


def rrf(rankings: Iterable[Sequence], k: int = 60) -> list:
    """Reciprocal Rank Fusion: merge ranked lists of ids into one, best first.

    An id scores sum(1 / (k + rank)) over the lists it appears in; ties keep first-seen order.
    """
    scores: dict = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda item: -scores[item])


def headline(text: str) -> str:
    """First line of an indexed text (headline + newline + summary)."""
    return str(text).split("\n", 1)[0].strip()


def is_duplicate(a: str, b: str, threshold: float = DUPLICATE_RATIO) -> bool:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio() >= threshold


def drop_near_duplicates(ranked: pd.DataFrame, k: int, text_col: str = "text") -> pd.DataFrame:
    """First ``k`` rows of ``ranked`` (best first) whose headlines are not near-copies of an earlier one."""
    kept: list[int] = []
    seen: list[str] = []
    for i, text in enumerate(ranked[text_col]):
        h = headline(text)
        if any(is_duplicate(h, s) for s in seen):
            continue
        kept.append(i)
        seen.append(h)
        if len(kept) == k:
            break
    return ranked.iloc[kept].reset_index(drop=True)
