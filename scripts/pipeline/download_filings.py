"""Download the text of recent 8-K, 10-Q and 10-K filings into data/raw/filings_text/<TICKER>/<accession>.json.

Incremental: filings already downloaded are skipped, failed ones are retried on the next run.
Needs SEC_USER_AGENT in .env ("Name email@example.com"): the SEC refuses requests without it
and allows at most 10 requests per second (edgartools keeps below that).

    python scripts/pipeline/download_filings.py                 # all tickers, since 2025-07-01
    python scripts/pipeline/download_filings.py --tickers AAPL  # one ticker
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time

import yaml
from dotenv import load_dotenv

from stock_intelligence.config import (
    BASE_DIR,
    EDGAR_RAW_DIR,
    FILINGS_TEXT_RAW_DIR,
    TICKER_CIK_FILE,
    load_universe,
    setup_logging,
)
from stock_intelligence.data.edgar import fetch_submissions, filing_rows
from stock_intelligence.data.filings import FORMS, download_sections

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the text of SEC filings")
    parser.add_argument("--since", default="2025-07-01", help="First filing date to keep (YYYY-MM-DD)")
    parser.add_argument("--tickers", default=None, help="Comma-separated (default: full universe)")
    parser.add_argument("--sleep", type=float, default=0.2, help="Seconds between filings")
    args = parser.parse_args()

    setup_logging("download_filings")
    load_dotenv(BASE_DIR / ".env")
    user_agent = os.getenv("SEC_USER_AGENT")
    if not user_agent:
        raise SystemExit('Set SEC_USER_AGENT in .env, e.g. SEC_USER_AGENT="Name Surname name@example.com"')

    from edgar import set_identity

    set_identity(user_agent)
    tickers = args.tickers.split(",") if args.tickers else list(load_universe()["tickers"])
    ciks = yaml.safe_load(TICKER_CIK_FILE.read_text())
    EDGAR_RAW_DIR.mkdir(parents=True, exist_ok=True)

    n_new = n_failed = 0
    for ticker in tickers:
        submissions = fetch_submissions(ciks[ticker], user_agent)  # fresh metadata, also for transform_filings
        (EDGAR_RAW_DIR / f"{ticker}.json").write_text(submissions)
        rows = [r for r in filing_rows(ticker, json.loads(submissions))
                if r["form"] in FORMS and r["filed_at"] >= args.since and r["accepted_at"]]
        out_dir = FILINGS_TEXT_RAW_DIR / ticker
        out_dir.mkdir(parents=True, exist_ok=True)
        todo = [r for r in rows if not (out_dir / f"{r['accession_number']}.json").exists()]
        done_here = 0
        for row in todo:
            try:
                sections = download_sections(row)
            except Exception as e:  # one bad filing must not stop the others; retried next run
                logger.exception("FAIL %s %s %s: %s", ticker, row["form"], row["accession_number"], e)
                print(f"FAIL {ticker} {row['form']} {row['filed_at']}: {e}")
                n_failed += 1
                continue
            path = out_dir / f"{row['accession_number']}.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({**row, "sections": sections}))
            tmp.replace(path)  # never leave a half-written file that would be skipped next time
            done_here += 1
            time.sleep(args.sleep)
        n_new += done_here
        print(f"{ticker}: {len(rows)} filings since {args.since}, +{done_here} downloaded")
        logger.info("%s: %s filings, %s new", ticker, len(rows), done_here)

    print(f"Done: +{n_new} filings, {n_failed} failed" + (" (rerun to retry them)" if n_failed else ""))
    if n_failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
