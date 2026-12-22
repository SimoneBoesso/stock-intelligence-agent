"""Download what the extraction evaluation needs: full earnings press releases and XBRL facts.

    data/raw/press_releases/<TICKER>/<accession>.json   full EX-99.1 of every 8-K with item 2.02
    data/raw/xbrl/<TICKER>.json                         SEC companyfacts (figures tagged in 10-Q/10-K)

The 8-Ks are those already in data/raw/filings_text/ (run download_filings.py first).
Incremental for press releases; companyfacts is refreshed every run (one request per company).
Needs SEC_USER_AGENT in .env.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time

import requests
import yaml
from dotenv import load_dotenv

from stock_intelligence.config import (
    BASE_DIR,
    FILINGS_TEXT_RAW_DIR,
    PRESS_RELEASES_RAW_DIR,
    TICKER_CIK_FILE,
    XBRL_RAW_DIR,
    load_universe,
    setup_logging,
)
from stock_intelligence.data.filings import download_press_release
from stock_intelligence.data.xbrl import fetch_companyfacts

logger = logging.getLogger(__name__)


def earnings_8ks(ticker: str) -> list[dict]:
    """Metadata of the downloaded 8-Ks that report results (item 2.02)."""
    out = []
    for path in sorted((FILINGS_TEXT_RAW_DIR / ticker).glob("*.json")):
        meta = json.loads(path.read_text())
        if meta["form"] == "8-K" and "2.02" in str(meta.get("items", "")):
            out.append({k: v for k, v in meta.items() if k != "sections"})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Download earnings press releases and XBRL facts")
    parser.add_argument("--tickers", default=None, help="Comma-separated (default: full universe)")
    parser.add_argument("--sleep", type=float, default=0.2)
    args = parser.parse_args()

    setup_logging("download_earnings_sources")
    load_dotenv(BASE_DIR / ".env")
    user_agent = os.getenv("SEC_USER_AGENT")
    if not user_agent:
        raise SystemExit('Set SEC_USER_AGENT in .env, e.g. SEC_USER_AGENT="Name Surname name@example.com"')
    from edgar import set_identity

    set_identity(user_agent)
    tickers = args.tickers.split(",") if args.tickers else list(load_universe()["tickers"])
    ciks = yaml.safe_load(TICKER_CIK_FILE.read_text())
    XBRL_RAW_DIR.mkdir(parents=True, exist_ok=True)

    n_failed = 0
    for ticker in tickers:
        try:
            (XBRL_RAW_DIR / f"{ticker}.json").write_text(fetch_companyfacts(ciks[ticker], user_agent))
        except requests.RequestException as e:
            logger.error("companyfacts %s: %s", ticker, e)
            print(f"FAIL {ticker} companyfacts: {e}")
            n_failed += 1
        out_dir = PRESS_RELEASES_RAW_DIR / ticker
        out_dir.mkdir(parents=True, exist_ok=True)
        filings = earnings_8ks(ticker)
        new = 0
        for meta in filings:
            path = out_dir / f"{meta['accession_number']}.json"
            if path.exists():
                continue
            try:
                text = download_press_release(meta)
            except Exception as e:  # retried on the next run
                logger.exception("press release %s %s: %s", ticker, meta["accession_number"], e)
                print(f"FAIL {ticker} {meta['filed_at']}: {e}")
                n_failed += 1
                continue
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({**meta, "text": text}))
            tmp.replace(path)
            new += 1
            time.sleep(args.sleep)
        print(f"{ticker}: {len(filings)} earnings 8-Ks, +{new} press releases")

    print(f"Done, {n_failed} failed" + (" (rerun to retry them)" if n_failed else ""))
    if n_failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
