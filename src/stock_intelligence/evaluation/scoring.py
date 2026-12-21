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


# --- ranking: can an arm tell the better stocks from the worse ones on the same date? ---
class RankScore(NamedTuple):
    arm: str
    ic_mean: float  # mean over dates of the Spearman correlation between score and excess return
    ic_t: float  # ic_mean / its standard error (Newey-West if dates overlap): |t| >= ~2 = unlikely luck
    share_positive: float  # share of dates with a positive IC
    spread: float  # mean excess return of the top 20% minus the bottom 20% (same date)
    dates: int


def p_up(pred: pd.Series, conf: pd.Series) -> pd.Series:
    """One score per row, higher = better expected: "up" with confidence c → c, "down" → 1 - c."""
    return conf.where(pred == "up", 1 - conf)


def rank_scores(rows: pd.DataFrame, score: pd.Series, *, ret: str = "excess_ret", by: str = "date") -> pd.DataFrame:
    """Per date: Spearman correlation (rank IC) between ``score`` and the realized excess return,
    and the return of the top 20% minus the bottom 20% of the score. Ties get average ranks."""
    df = rows[[by, ret]].assign(score=score.to_numpy()).dropna()
    out = []
    for day, g in df.groupby(by):
        if len(g) < 3 or g["score"].nunique() < 2:
            continue
        rank, k = g["score"].rank(), max(1, round(0.2 * len(g)))  # k = 4 of 20 stocks
        top, bottom = g.loc[rank > len(g) - k, ret], g.loc[rank <= k, ret]
        out.append({by: day, "n": len(g), "ic": g["score"].rank().corr(g[ret].rank()),
                    "spread": top.mean() - bottom.mean() if len(top) and len(bottom) else float("nan")})
    return pd.DataFrame(out, columns=[by, "n", "ic", "spread"])


def newey_west_t(x: pd.Series, lags: int = 0) -> float:
    """t-statistic of the mean of ``x`` (in time order), robust to overlap between neighbours.

    Forecast windows of 30 trading days that start 10 days apart share 20 days, so
    neighbouring ICs move together and the plain t would be too optimistic.
    Newey-West adds the covariance of the first ``lags`` neighbours (Bartlett weights);
    with ``lags=0`` it is the usual t (std with ddof=1).
    """
    e = (x - x.mean()).to_numpy()
    n = len(e)
    if n < 2:
        return float("nan")
    long_run = (e @ e) / n
    for j in range(1, min(lags, n - 1) + 1):
        long_run += 2 * (1 - j / (lags + 1)) * (e[j:] @ e[:-j]) / n
    variance = long_run * n / (n - 1) / n  # small-sample factor: equals std**2 / n when lags=0
    return float(x.mean() / variance**0.5) if variance > 0 else float("nan")


def summarize_ranks(arm: str, per_date: pd.DataFrame, lags: int = 0) -> RankScore:
    """Mean rank IC over dates; ``lags`` = number of neighbouring dates whose windows overlap."""
    ic = per_date["ic"]
    return RankScore(arm, float(ic.mean()), newey_west_t(ic, lags), float((ic > 0).mean()),
                     float(per_date["spread"].mean()), len(per_date))
