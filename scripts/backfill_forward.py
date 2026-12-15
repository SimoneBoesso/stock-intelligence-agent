"""Backfill forecasts for trading days missed by the forward job.

Runs forward_log.py with --mode backfill for each (trading day, ticker).
Trading days come from SPY prices; rows already in the registry are skipped
by forward_log itself. Backfilled rows are reported separately from the
live forward test, because they were produced after the fact.

Example:
    .venv/bin/python scripts/backfill_forward.py --start 2026-10-07 --end 2026-12-11 --tickers AAPL,MSFT,PG
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
SCRIPTS = BASE_DIR / "scripts"
SPY_FILE = BASE_DIR / "data" / "raw" / "prices" / "SPY.parquet"
QUOTA_EXIT_CODE = 75  # same code forward_log.py uses when the LLM quota is gone


def trading_days(start: str, end: str) -> list[str]:
    spy = pd.read_parquet(SPY_FILE)
    idx = pd.to_datetime(spy.index)
    days = idx[(idx >= pd.Timestamp(start)) & (idx <= pd.Timestamp(end))]
    return [d.date().isoformat() for d in days]


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill missed forward-test days")
    parser.add_argument("--start", required=True, help="First day YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="Last day YYYY-MM-DD")
    parser.add_argument("--tickers", required=True, help="Comma-separated, e.g. AAPL,MSFT,PG")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--sleep", type=float, default=1.0)
    args = parser.parse_args()

    tickers = [t.strip() for t in args.tickers.split(",") if t.strip()]
    days = trading_days(args.start, args.end)
    print(f"{len(days)} trading days × {len(tickers)} tickers", flush=True)

    py = sys.executable
    failed = 0
    for day in days:
        for ticker in tickers:
            cmd = [
                py, str(SCRIPTS / "forward_log.py"),
                "--date", day, "--ticker", ticker,
                "--mode", "backfill",
                "--k", str(args.k), "--sleep", str(args.sleep),
            ]
            print("+", day, ticker, flush=True)
            rc = subprocess.run(cmd, cwd=BASE_DIR).returncode
            if rc == QUOTA_EXIT_CODE:
                # provider daily quota is gone: stop, rerun later (done rows are skipped)
                print(f"LLM quota exhausted at {day} {ticker}: stopping. Rerun later.", flush=True)
                raise SystemExit(QUOTA_EXIT_CODE)
            if rc != 0:
                failed += 1

    print(f"backfill done. failed_runs={failed}", flush=True)


if __name__ == "__main__":
    main()
