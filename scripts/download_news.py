"""Download company news from Finnhub (free tier) into data/raw/news/.

Finnhub returns at most ~250 articles per request (about one week for busy
tickers), so the range is split into small chunks (default: 1 day).
New articles are MERGED into the existing raw JSON by Finnhub ``id``: the raw
files are the archive and never lose older news.

Examples:
    # daily job (default): last 7 days, all tickers
    python scripts/download_news.py
    # recover a past window for some tickers
    python scripts/download_news.py --tickers AAPL,MSFT,PG --start 2026-10-01 --end 2026-12-14
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from datetime import date, timedelta
from pathlib import Path

import requests
import yaml
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
UNIVERSE_FILE = BASE_DIR / "config" / "universe.yaml"
NEWS_DIR = BASE_DIR / "data" / "raw" / "news"
LOG_DIR = BASE_DIR / "logs"
LOG_FILE = LOG_DIR / "download_news.log"
URL = "https://finnhub.io/api/v1/company-news"

DEFAULT_DAYS = 7
DEFAULT_CHUNK_DAYS = 1
SLEEP_SECONDS = 1.0  # free tier: 60 calls/min
MAX_RETRIES = 5

LOG_DIR.mkdir(parents=True, exist_ok=True)
NEWS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("FINNHUB_API_KEY")
if not API_KEY:
    raise SystemExit("Set FINNHUB_API_KEY in .env")


def fetch(ticker: str, start: date, end: date) -> list:
    """One Finnhub request, with backoff on 429 rate limits."""
    for attempt in range(1, MAX_RETRIES + 1):
        response = requests.get(
            URL,
            params={
                "symbol": ticker,
                "from": start.isoformat(),
                "to": end.isoformat(),
                "token": API_KEY,
            },
            timeout=30,
        )
        if response.status_code == 429:
            wait = 10 * attempt
            logger.warning("rate limit %s; sleep %ss (attempt %d)", ticker, wait, attempt)
            print(f"  rate limit → sleep {wait}s")
            time.sleep(wait)
            continue
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list):
            raise ValueError(f"Unexpected response for {ticker}: {payload!r}")
        return payload
    raise RuntimeError(f"Finnhub rate limit for {ticker} after {MAX_RETRIES} retries")


def chunks(start: date, end: date, chunk_days: int):
    cur = start
    while cur <= end:
        chunk_end = min(cur + timedelta(days=chunk_days - 1), end)
        yield cur, chunk_end
        cur = chunk_end + timedelta(days=1)


def load_existing(path: Path) -> dict[int, dict]:
    if not path.exists():
        return {}
    try:
        articles = json.loads(path.read_text())
    except json.JSONDecodeError:
        logger.warning("Corrupt %s, starting empty", path)
        return {}
    if not isinstance(articles, list):
        return {}
    return {a["id"]: a for a in articles if isinstance(a, dict) and a.get("id") is not None}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download + archive Finnhub company news")
    parser.add_argument("--tickers", help="Comma-separated (default: full universe)")
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS, help="Lookback days (default 7)")
    parser.add_argument("--start", help="Window start YYYY-MM-DD (overrides --days)")
    parser.add_argument("--end", help="Window end YYYY-MM-DD (default: today)")
    parser.add_argument("--chunk-days", type=int, default=DEFAULT_CHUNK_DAYS)
    args = parser.parse_args()

    if args.tickers:
        tickers = [t.strip() for t in args.tickers.split(",") if t.strip()]
    else:
        with open(UNIVERSE_FILE) as f:
            tickers = yaml.safe_load(f)["tickers"]  # equity only; skip SPY benchmark

    end = date.fromisoformat(args.end) if args.end else date.today()
    start = date.fromisoformat(args.start) if args.start else end - timedelta(days=args.days)

    ok = 0
    fail = 0
    for ticker in tickers:
        out_path = NEWS_DIR / f"{ticker}.json"
        archive = load_existing(out_path)
        before = len(archive)
        try:
            for c_start, c_end in chunks(start, end, args.chunk_days):
                articles = fetch(ticker, c_start, c_end)
                if len(articles) >= 250:
                    logger.warning("%s %s→%s hit 250 cap; consider smaller chunks", ticker, c_start, c_end)
                for a in articles:
                    if a.get("id") is not None:
                        archive[a["id"]] = a
                time.sleep(SLEEP_SECONDS)
            merged = sorted(archive.values(), key=lambda a: a.get("datetime", 0))
            out_path.write_text(json.dumps(merged, indent=2))
            added = len(merged) - before
            logger.info("OK %s +%d (total %d) %s → %s", ticker, added, len(merged), start, end)
            print(f"OK {ticker}: +{added} new, total {len(merged)}")
            ok += 1
        except (requests.RequestException, ValueError, RuntimeError, OSError) as e:
            logger.exception("FAIL %s: %s", ticker, e)
            print(f"FAIL {ticker}: {e}")
            fail += 1

    print(f"Done. ok={ok} fail={fail} → {NEWS_DIR}")
    if fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
