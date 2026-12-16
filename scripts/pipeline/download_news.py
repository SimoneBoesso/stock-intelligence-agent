"""Download company news from Finnhub (free tier) into data/raw/news/.

Finnhub returns at most ~250 articles per request (about one week for busy
tickers), so the range is split into small chunks (default: 1 day).
New articles are MERGED into the existing raw JSON by Finnhub ``id``: the raw
files are the archive and never lose older news.

By default each ticker restarts from its last archived article if that is older
than ``--days``, so a job that was off for weeks leaves no hole. Runs of weekdays
without any article are reported as warnings at the end.

Examples:
    # daily job (default): last 7 days or since the last archived article, all tickers
    python scripts/pipeline/download_news.py
    # recover a past window for some tickers
    python scripts/pipeline/download_news.py --tickers AAPL,MSFT,PG --start 2026-10-01 --end 2026-12-14
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import date, timedelta

import requests
from dotenv import load_dotenv

from stock_intelligence.config import BASE_DIR, NEWS_RAW_DIR, load_universe, setup_logging
from stock_intelligence.data.archive import by_key, load_archive
from stock_intelligence.data.finnhub import GAP_WEEKDAYS, fetch_window, find_gaps, resume_start

DEFAULT_DAYS = 7
DEFAULT_CHUNK_DAYS = 1
GAP_LOOKBACK_DAYS = 60

logger = logging.getLogger(__name__)


def main() -> None:
    setup_logging("download_news")
    parser = argparse.ArgumentParser(description="Download + archive Finnhub company news")
    parser.add_argument("--tickers", help="Comma-separated (default: full universe)")
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS, help="Lookback days (default 7)")
    parser.add_argument("--start", help="Window start YYYY-MM-DD (overrides --days)")
    parser.add_argument("--end", help="Window end YYYY-MM-DD (default: today)")
    parser.add_argument("--chunk-days", type=int, default=DEFAULT_CHUNK_DAYS)
    args = parser.parse_args()
    load_dotenv(BASE_DIR / ".env")
    api_key = os.getenv("FINNHUB_API_KEY")
    if not api_key:
        raise SystemExit("Set FINNHUB_API_KEY in .env")

    if args.tickers:
        tickers = [t.strip() for t in args.tickers.split(",") if t.strip()]
    else:
        tickers = load_universe()["tickers"]  # equity only; skip SPY benchmark

    end = date.fromisoformat(args.end) if args.end else date.today()
    start = date.fromisoformat(args.start) if args.start else end - timedelta(days=args.days)

    NEWS_RAW_DIR.mkdir(parents=True, exist_ok=True)
    ok = fail = 0
    gap_lines: list[str] = []
    for ticker in tickers:
        out_path = NEWS_RAW_DIR / f"{ticker}.json"
        archive = load_archive(out_path, "id")
        before = len(archive)
        ticker_start = start if args.start else resume_start(archive, start)
        try:
            archive.update(by_key(fetch_window(ticker, ticker_start, end, api_key, args.chunk_days), "id"))
            merged = sorted(archive.values(), key=lambda a: a.get("datetime", 0))
            out_path.write_text(json.dumps(merged, indent=2))
            added = len(merged) - before
            logger.info("OK %s +%d (total %d) %s → %s", ticker, added, len(merged), ticker_start, end)
            print(f"OK {ticker}: +{added} new, total {len(merged)}")
            ok += 1
            for g_start, g_end in find_gaps(archive, end - timedelta(days=GAP_LOOKBACK_DAYS), end):
                logger.warning("GAP %s no news %s → %s", ticker, g_start, g_end)
                gap_lines.append(f"  {ticker}: {g_start} → {g_end}")
        except (requests.RequestException, ValueError, RuntimeError, OSError) as e:
            logger.exception("FAIL %s: %s", ticker, e)
            print(f"FAIL {ticker}: {e}")
            fail += 1

    print(f"Done. ok={ok} fail={fail} → {NEWS_RAW_DIR}")
    if gap_lines:
        print(f"WARNING: no news for {GAP_WEEKDAYS}+ weekdays in a row (refill with --tickers/--start/--end):")
        print("\n".join(gap_lines))
    if fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
