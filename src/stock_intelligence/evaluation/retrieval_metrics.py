"""How good is a top-k list of news? Age, noise, company mention, duplicates, NDCG@k against labels."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

import numpy as np
import pandas as pd

from stock_intelligence.rag.strategies import headline, is_duplicate, tokenize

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
