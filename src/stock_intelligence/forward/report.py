"""Track record of the logged forecasts, next to the baselines."""

from __future__ import annotations

import pandas as pd

from stock_intelligence.evaluation.stats import compare_paired


def summarize(forecasts: pd.DataFrame) -> dict[str, float | int]:
    """Counts and hit rates; the rates are there only if some row is resolved."""
    n_total = len(forecasts)
    done = forecasts[forecasts["label"].notna()]
    n_resolved = int(len(done))
    n_open = n_total - n_resolved
    out: dict[str, float | int] = {
        "n_total": n_total,
        "n_resolved": n_resolved,
        "n_open": n_open,
    }
    if n_resolved:
        out["hit_rate"] = float(done["correct"].astype(bool).mean())
        # naive baseline on the same rows: always predict "up"
        out["hit_always_up"] = float((done["label"] == "up").mean())
        # logistic baseline, only on rows that stored its prediction
        both = done[done["logreg_pred"].notna()]
        if len(both):
            out["logreg_hit"] = float((both["logreg_pred"] == both["label"]).mean())
            paired = compare_paired(both["label"], both["pred"], both["logreg_pred"])
            out.update({f"vs_logreg_{k}": v for k, v in paired.items()})
    return out


def hit_rate_by_ticker(forecasts: pd.DataFrame) -> pd.DataFrame:
    """``count`` and ``mean`` (hit rate) of the resolved rows, per variant and ticker."""
    done = forecasts[forecasts["label"].notna()]
    done = done.assign(correct=done["correct"].astype(bool))
    return done.groupby(["variant", "ticker"])["correct"].agg(["count", "mean"])
