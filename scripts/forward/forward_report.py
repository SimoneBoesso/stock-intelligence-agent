"""Summarize forward-test track record from forward_forecasts.parquet.

Safe to run daily (e.g. after forward_resolve): read-only on the registry.
"""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from stock_intelligence.config import FORECASTS_FILE, setup_logging
from stock_intelligence.forward.registry import with_defaults
from stock_intelligence.forward.report import hit_rate_by_ticker, summarize

logger = logging.getLogger(__name__)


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
    setup_logging("forward_report")
    parser = argparse.ArgumentParser(description="Forward-test track record summary")
    parser.add_argument(
        "--by-ticker",
        action="store_true",
        help="Print per-ticker hit rate for resolved rows",
    )
    args = parser.parse_args()

    if not FORECASTS_FILE.exists():
        print(f"No registry yet ({FORECASTS_FILE}). Run scripts/forward/forward_log.py first.")
        return

    forecasts = with_defaults(pd.read_parquet(FORECASTS_FILE))
    print(f"Forward track record → {FORECASTS_FILE}")
    for mode in ["forward", "backfill"]:
        for variant, subset in forecasts[forecasts["mode"] == mode].groupby("variant"):
            metrics = summarize(subset)
            logger.info("forward_report mode=%s variant=%s %s", mode, variant, metrics)
            print_block(f"{mode} / {variant}", metrics)

    if args.by_ticker and forecasts["label"].notna().any():
        print()
        print(hit_rate_by_ticker(forecasts).rename(columns={"count": "n", "mean": "hit_rate"}).to_string())


if __name__ == "__main__":
    main()
