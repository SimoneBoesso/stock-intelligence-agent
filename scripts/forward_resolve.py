"""Resolve forward-test forecasts once 30d labels exist for forecast_date.

Reads/writes data/processed/forward_forecasts.parquet.
Requires up-to-date labels: download_prices → transform → build_labels.
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime, timezone

import pandas as pd

from stock_intelligence.config import FORECASTS_FILE, LABELS_FILE, PRICES_FILE, setup_logging
from stock_intelligence.forward.resolve import resolve_forecasts

logger = logging.getLogger(__name__)


def main() -> None:
    setup_logging("forward_resolve")
    parser = argparse.ArgumentParser(description="Resolve forward forecasts against labels")
    parser.add_argument(
        "--re-resolve",
        action="store_true",
        help="Also refresh rows that already have a label",
    )
    args = parser.parse_args()

    if not FORECASTS_FILE.exists():
        raise SystemExit(f"Missing {FORECASTS_FILE}. Run scripts/forward_log.py first.")
    if not LABELS_FILE.exists():
        raise SystemExit(f"Missing {LABELS_FILE}. Run scripts/build_labels.py first.")

    forecasts, resolved, still_open = resolve_forecasts(
        pd.read_parquet(FORECASTS_FILE),
        pd.read_parquet(LABELS_FILE),
        pd.read_parquet(PRICES_FILE, columns=["date"])["date"],
        now=datetime.now(timezone.utc).isoformat(),
        re_resolve=args.re_resolve,
    )
    forecasts.to_parquet(FORECASTS_FILE, index=False)

    print(f"Resolved {resolved} rows; still open {still_open} → {FORECASTS_FILE}")
    logger.info("resolved=%s open=%s", resolved, still_open)
    _print_summary(forecasts)


def _print_summary(forecasts: pd.DataFrame) -> None:
    done = forecasts[forecasts["label"].notna()]
    open_n = int(forecasts["label"].isna().sum())
    print(f"Track record: resolved={len(done)} open={open_n}")
    if done.empty:
        return
    variant = done["variant"].fillna("news") if "variant" in done.columns else "news"
    print(
        done.assign(correct=done["correct"].astype(bool), variant=variant)
        .groupby(["variant", "ticker"])["correct"]
        .agg(["count", "mean"])
        .to_string()
    )


if __name__ == "__main__":
    main()
