"""Normalize GDELT raw JSON and append into data/processed/news.parquet.

Keeps existing Finnhub rows. Dedupes on (ticker, url) then (ticker, article_id).
Re-run this after ``transform_news.py`` if Finnhub was rebuilt (that script overwrites).
"""

import logging
from datetime import datetime, timezone

import pandas as pd

from stock_intelligence.config import GDELT_RAW_DIR, NEWS_FILE, setup_logging
from stock_intelligence.data import gdelt
from stock_intelligence.data.news import add_gdelt, build_rows

logger = logging.getLogger(__name__)


def main() -> None:
    setup_logging("transform_gdelt")
    if not GDELT_RAW_DIR.exists():
        raise SystemExit(f"No GDELT raw dir: {GDELT_RAW_DIR} (run download_gdelt.py first)")
    rows = build_rows(GDELT_RAW_DIR, gdelt.news_row, datetime.now(timezone.utc))
    if rows.empty:
        raise SystemExit(f"No GDELT rows built from {GDELT_RAW_DIR}")

    existing = pd.read_parquet(NEWS_FILE) if NEWS_FILE.exists() else None
    news = add_gdelt(existing, rows)
    NEWS_FILE.parent.mkdir(parents=True, exist_ok=True)
    news.to_parquet(NEWS_FILE, index=False)

    added = len(news) - (0 if existing is None else len(existing))
    logger.info("Saved %s articles (+%s GDELT) → %s", len(news), added, NEWS_FILE)
    print(f"Saved {len(news)} articles to {NEWS_FILE} (added ~{max(added, 0)} new)")
    print(rows.groupby("ticker").size().to_string())


if __name__ == "__main__":
    main()
