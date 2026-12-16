"""Statistics for small samples of right/wrong forecasts."""

from __future__ import annotations

import math

import pandas as pd


def wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson confidence interval for a hit rate (default 95%)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (centre - half, centre + half)


def mcnemar_p(only_a: int, only_b: int) -> float:
    """Exact two-sided McNemar (binomial) test on the disagreements."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def compare_paired(label: pd.Series, pred: pd.Series, baseline: pd.Series) -> dict[str, int]:
    """Count who is right where the two disagree: the only rows that tell them apart."""
    ok, base_ok = pred == label, baseline == label
    return {
        "n": len(label),
        "agree": int((pred == baseline).sum()),
        "only_llm_right": int((ok & ~base_ok).sum()),
        "only_baseline_right": int((~ok & base_ok).sum()),
    }
