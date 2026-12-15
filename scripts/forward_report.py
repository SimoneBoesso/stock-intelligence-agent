"""Summarize forward-test track record from forward_forecasts.parquet.

Safe to run daily (e.g. after forward_resolve): read-only on the registry.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from stock_intelligence.baseline import compare_paired

BASE_DIR = Path(__file__).resolve().parent.parent
FORECASTS_FILE = BASE_DIR / "data" / "processed" / "forward_forecasts.parquet"
LOG_DIR = BASE_DIR / "logs"
LOG_FILE = LOG_DIR / "forward_report.log"

LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def with_defaults(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Rows older than the `mode` / `variant` columns are live, news-only forecasts."""
    out = forecasts.copy()
    if "mode" not in out.columns:
        out["mode"] = "forward"
    out["mode"] = out["mode"].fillna("forward")
    if "variant" not in out.columns:
        out["variant"] = "news"
    out["variant"] = out["variant"].fillna("news")
    if "logreg_pred" not in out.columns:
        out["logreg_pred"] = pd.NA
    return out


def summarize(forecasts: pd.DataFrame) -> dict[str, float | int]:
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


def print_block(name: str, metrics: dict[str, float | int]) -> None:
    print(f"[{name}] n_total={metrics['n_total']} n_resolved={metrics['n_resolved']} n_open={metrics['n_open']}")
    if metrics["n_resolved"]:
        print(f"  hit_rate={metrics['hit_rate']:.3f}  always_up={metrics['hit_always_up']:.3f}")
        if "logreg_hit" in metrics:
            print(
                f"  vs logreg on n={metrics['vs_logreg_n']}: logreg_hit={metrics['logreg_hit']:.3f} "
                f"agree={metrics['vs_logreg_agree']} "
                f"only_llm_right={metrics['vs_logreg_only_llm_right']} "
                f"only_logreg_right={metrics['vs_logreg_only_baseline_right']}"
            )
    else:
        print("  hit_rate=n/a (no resolved rows yet)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Forward-test track record summary")
    parser.add_argument(
        "--by-ticker",
        action="store_true",
        help="Print per-ticker hit rate for resolved rows",
    )
    args = parser.parse_args()

    if not FORECASTS_FILE.exists():
        print(f"No registry yet ({FORECASTS_FILE}). Run scripts/forward_log.py first.")
        return

    forecasts = with_defaults(pd.read_parquet(FORECASTS_FILE))
    print(f"Forward track record → {FORECASTS_FILE}")
    for mode in ["forward", "backfill"]:
        for variant, subset in forecasts[forecasts["mode"] == mode].groupby("variant"):
            metrics = summarize(subset)
            logger.info("forward_report mode=%s variant=%s %s", mode, variant, metrics)
            print_block(f"{mode} / {variant}", metrics)

    if args.by_ticker and forecasts["label"].notna().any():
        done = forecasts[forecasts["label"].notna()].copy()
        done["correct"] = done["correct"].astype(bool)
        print()
        print(
            done.groupby(["variant", "ticker"])["correct"]
            .agg(["count", "mean"])
            .rename(columns={"count": "n", "mean": "hit_rate"})
            .to_string()
        )


if __name__ == "__main__":
    main()
