"""The two halves of the hybrid search written by hand: keyword scoring (BM25) and rank fusion (RRF)."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence

import numpy as np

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
