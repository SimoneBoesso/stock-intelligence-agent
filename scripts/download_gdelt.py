"""Download company news from GDELT DOC 2.0 API into data/raw/news_gdelt/.

Free, no API key. Official rolling window ~3 months; max 250 records per call.
Default: one request per ticker (timespan) to stay under rate limits.
Use ``--start``/``--end`` for a calendar window (e.g. August for label overlap).
Optional ``--chunk-days`` splits a lookback/window into chunks for >250 hits/ticker.
Existing per-ticker JSON is merged by URL (idempotent re-runs).
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import date

import requests

from stock_intelligence.config import GDELT_RAW_DIR, load_universe, setup_logging
from stock_intelligence.data.archive import by_key, load_archive
from stock_intelligence.data.gdelt import SLEEP_SECONDS, backoff, fetch_news

LOOKBACK_DAYS = 90

logger = logging.getLogger(__name__)


def main() -> None:
    setup_logging("download_gdelt")
    parser = argparse.ArgumentParser(description="Download GDELT DOC ArtList news")
    parser.add_argument("--ticker", help="Single ticker (default: full universe)")
    parser.add_argument("--days", type=int, default=LOOKBACK_DAYS, help="Lookback days")
    parser.add_argument("--start", help="Window start YYYY-MM-DD (with --end)")
    parser.add_argument("--end", help="Window end YYYY-MM-DD (with --start)")
    parser.add_argument(
        "--chunk-days",
        type=int,
        default=None,
        help="If set, split window/lookback into chunks (more requests)",
    )
    args = parser.parse_args()

    start: date | None = None
    end: date | None = None
    if args.start or args.end:
        if not (args.start and args.end):
            raise SystemExit("Provide both --start and --end (YYYY-MM-DD)")
        start = date.fromisoformat(args.start)
        end = date.fromisoformat(args.end)
        if end < start:
            raise SystemExit("--end must be >= --start")

    universe = load_universe()
    names = universe["names"]
    tickers = [args.ticker] if args.ticker else universe["tickers"]
    missing = [t for t in tickers if t not in names]
    if missing:
        raise SystemExit(f"Missing names in universe.yaml for: {missing}")

    GDELT_RAW_DIR.mkdir(parents=True, exist_ok=True)
    ok = fail = 0
    for i, ticker in enumerate(tickers):
        out_path = GDELT_RAW_DIR / f"{ticker}.json"
        try:
            if i:
                time.sleep(SLEEP_SECONDS)
            articles = fetch_news(names[ticker], days=args.days, start=start, end=end, chunk_days=args.chunk_days)
            archive = load_archive(out_path, "url")
            before = len(archive)
            archive.update(by_key(articles, "url"))
            out_path.write_text(json.dumps(list(archive.values()), indent=2))
            total, added = len(archive), len(archive) - before
            logger.info("OK %s (fetched %d, +%d new, total %d)", ticker, len(articles), added, total)
            print(f"OK {ticker}: fetched {len(articles)}, +{added} new, total {total}")
            ok += 1
        except (requests.RequestException, ValueError, RuntimeError, OSError) as e:
            logger.exception("FAIL %s: %s", ticker, e)
            print(f"FAIL {ticker}: {e}")
            fail += 1
            time.sleep(backoff(3))

    print(f"Done. ok={ok} fail={fail} → {GDELT_RAW_DIR}")
    if fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
