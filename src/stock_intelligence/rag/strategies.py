"""Building blocks for comparing news-retrieval strategies, without calling the LLM.

Pure functions: lexical scoring (BM25), rank fusion (RRF), near-duplicate removal,
and the measures used to judge a top-k list (age, noise, company mention,
duplicates, NDCG@K against human relevance labels).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from difflib import SequenceMatcher

import numpy as np
import pandas as pd

# Auto-generated holdings/flows items: they name the stock but say nothing about the company.
NOISE_PATTERN = re.compile(
    r"shares (sold|bought|acquired|purchased) by"
    r"|(stake|position|holdings?) (in|boosted|raised|increased|cut|lowered|trimmed|reduced)"
    r"|(acquires|buys|sells|trims|lifts|grows|raises|cuts) (new )?(stake|position|holdings?)"
    r"|net etf (buying|selling)",
    re.IGNORECASE,
)
# Templated daily price recaps ("Why X Fell More Than Broader Market"): they repeat the price
# moves the forecast already gets from the metrics, so they add little.
RECAP_PATTERN = re.compile(
    r"broader market|general market|while (the )?market|key insights|what you should know"
    r"|some information for investors|(dipped|fell|rose|gained|declined|dropped) (more|less) than"
    r"|stock (moves|sinks|rises|falls|climbs|dips|jumps)\b|\b(up|down) [0-9.]+% since last",
    re.IGNORECASE,
)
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


def mention_aliases(ticker: str, name: str) -> list[str]:
    """Words that show a headline is about the company: ticker, full name, distinctive first word."""
    aliases = {ticker.lower(), ticker.replace("-", ".").lower(), name.lower()}
    first = name.split()[0].lower()
    if len(first) > 3 and first not in {"home", "johnson"}:
        aliases.add(first)
    return sorted(aliases)


def mentions(text: str, aliases: Sequence[str]) -> bool:
    words = f" {' '.join(tokenize(headline(text)))} "
    return any(f" {' '.join(tokenize(a))} " in words for a in aliases)


def list_metrics(top: pd.DataFrame, cutoff: pd.Timestamp, aliases: Sequence[str], k: int) -> dict[str, float]:
    """Measures of one top-k list. ``top`` needs ``text``, ``published_at`` (UTC) and ``source``."""
    if top.empty:
        return {"n": 0, "age_days": float("nan"), "noise": float("nan"), "recap": float("nan"), "mention": float("nan"),
                "duplicates": float("nan"), "sources": 0, "short": 1.0}
    heads = [headline(t) for t in top["text"]]
    pairs = [(a, b) for i, a in enumerate(heads) for b in heads[i + 1:]]
    return {
        "n": len(top),
        "age_days": float(((cutoff - pd.to_datetime(top["published_at"], utc=True)).dt.total_seconds() / 86400).mean()),
        "noise": float(np.mean([bool(NOISE_PATTERN.search(h)) for h in heads])),
        "recap": float(np.mean([bool(RECAP_PATTERN.search(h)) for h in heads])),
        "mention": float(np.mean([mentions(t, aliases) for t in top["text"]])),
        "duplicates": float(np.mean([is_duplicate(a, b) for a, b in pairs])) if pairs else 0.0,
        "sources": int(top["source"].nunique()),
        "short": float(len(top) < k),
    }


def ndcg_at_k(ranked_ids: Sequence, relevance: dict, k: int) -> float:
    """NDCG@k of a ranked list given graded labels ({id: 0/1/2}); unlabeled ids count as 0.

    The ideal ordering uses every labeled id of the query, so a strategy that misses
    the relevant items is penalized even if what it returned looks fine.
    """
    gains = [relevance.get(i, 0) for i in ranked_ids[:k]]
    dcg = sum((2**g - 1) / math.log2(r + 2) for r, g in enumerate(gains))
    ideal = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum((2**g - 1) / math.log2(r + 2) for r, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else float("nan")
