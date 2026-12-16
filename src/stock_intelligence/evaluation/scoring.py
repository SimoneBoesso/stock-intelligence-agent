"""Compare forecasting arms on identical rows.

``preds`` has one row per (ticker, date), with the true ``label`` and, for every arm,
``pred_<arm>`` ("up"/"down"); LLM arms also have ``conf_<arm>``.
"""

from __future__ import annotations

from typing import NamedTuple

import pandas as pd

from stock_intelligence.evaluation.stats import compare_paired, mcnemar_p, wilson


class ArmScore(NamedTuple):
    arm: str
    hit: float
    ci_low: float
    ci_high: float
    balanced_acc: float  # mean of the hit rates on "up" and on "down" rows: 0.5 = no skill
    share_up: float


class PairedScore(NamedTuple):
    arm: str
    baseline: str
    disagree: int
    arm_right: int
    baseline_right: int
    p_value: float


def complete_rows(preds: pd.DataFrame, arms: list[str]) -> pd.DataFrame:
    """Rows with a label and a prediction from every arm, so that all are scored on the same ones."""
    return preds.dropna(subset=["label", *(f"pred_{arm}" for arm in arms)])


def score_arms(rows: pd.DataFrame, arms: list[str]) -> list[ArmScore]:
    label = rows["label"]
    scores = []
    for arm in arms:
        pred = rows[f"pred_{arm}"]
        ok = pred == label
        by_class = pd.Series([(pred[label == c] == c).mean() for c in ("up", "down")])
        ci_low, ci_high = wilson(int(ok.sum()), len(rows))
        scores.append(
            ArmScore(arm, float(ok.mean()), ci_low, ci_high, float(by_class.mean()), float((pred == "up").mean()))
        )
    return scores


def compare_arms(rows: pd.DataFrame, arms: list[str], baselines: list[str]) -> list[PairedScore]:
    """Each arm against each baseline, with the McNemar test on the rows where they disagree."""
    scores = []
    for arm in arms:
        for baseline in baselines:
            c = compare_paired(rows["label"], rows[f"pred_{arm}"], rows[f"pred_{baseline}"])
            arm_right, baseline_right = c["only_llm_right"], c["only_baseline_right"]
            p_value = mcnemar_p(arm_right, baseline_right)
            scores.append(PairedScore(arm, baseline, c["n"] - c["agree"], arm_right, baseline_right, p_value))
    return scores


def calibration(rows: pd.DataFrame, arm: str, buckets: list[float]) -> pd.DataFrame:
    """Number of rows and hit rate per bucket of stated confidence."""
    ok = rows[f"pred_{arm}"] == rows["label"]
    return ok.groupby(pd.cut(rows[f"conf_{arm}"], buckets), observed=False).agg(["count", "mean"])
