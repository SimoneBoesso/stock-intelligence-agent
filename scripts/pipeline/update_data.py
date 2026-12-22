"""Download what the analyses need and is missing or older than a day.

For each company: the latest 10-K and the 10-Qs after it (text), SEC XBRL figures, prices and
market value; then the vectors of the filing passages, so that the first search is fast
(embedding a large 10-K takes about a minute on a CPU).

Needs SEC_USER_AGENT in .env ("Name email@example.com"): the SEC refuses requests without it.

    python scripts/pipeline/update_data.py                  # the whole universe
    python scripts/pipeline/update_data.py --tickers AAPL   # one company
"""

from __future__ import annotations

import argparse
import logging

from dotenv import load_dotenv

from stock_intelligence.config import BASE_DIR, load_universe, setup_logging
from stock_intelligence.data.ensure import ensure_data
from stock_intelligence.rag.filings_tool import FilingSearch

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Update the data of the analyses")
    parser.add_argument("--tickers", default=None, help="Comma-separated (default: full universe)")
    parser.add_argument("--no-embed", action="store_true", help="Skip computing the passage vectors")
    args = parser.parse_args()

    setup_logging("update_data")
    load_dotenv(BASE_DIR / ".env")
    tickers = args.tickers.split(",") if args.tickers else list(load_universe()["tickers"])
    n_failed = 0
    for ticker in tickers:
        try:
            status = ensure_data(ticker)
        except Exception as e:  # one company must not stop the others
            logger.exception("FAIL %s", ticker)
            print(f"{ticker}: FAILED {e}")
            n_failed += 1
            continue
        if not args.no_embed:
            passages = len(FilingSearch.for_company(ticker).search_engine.passages)
            status.downloaded.append(f"vectors of {passages} passages")
        reports = ", ".join(f"{r['form']} {r['filed_at']}" for r in status.reports)
        print(f"{ticker}: {reports} | downloaded: {', '.join(status.downloaded) or 'nothing'}"
              + (f" | FAILED: {'; '.join(status.failed)}" if status.failed else ""))
        n_failed += bool(status.failed)
    print(f"Done, {n_failed} with failures" + (" (rerun to retry them)" if n_failed else ""))
    if n_failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
