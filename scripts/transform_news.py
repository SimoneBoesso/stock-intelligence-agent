"""Normalize Finnhub raw news JSON into data/processed/news.parquet (overwritten)."""

import logging
from datetime import datetime, timezone

from stock_intelligence.config import NEWS_FILE, NEWS_RAW_DIR, setup_logging
from stock_intelligence.data import finnhub
from stock_intelligence.data.news import build_rows, finnhub_table

logger = logging.getLogger(__name__)


def main() -> None:
    setup_logging("transform_news")
    rows = build_rows(NEWS_RAW_DIR, finnhub.news_row, datetime.now(timezone.utc))
    if rows.empty:
        raise SystemExit(f"No news rows built from {NEWS_RAW_DIR}")
    news = finnhub_table(rows)
    NEWS_FILE.parent.mkdir(parents=True, exist_ok=True)
    news.to_parquet(NEWS_FILE, index=False)

    logger.info("Saved %s articles to %s", len(news), NEWS_FILE)
    print(f"Saved {len(news)} articles to {NEWS_FILE}")
    print(news.groupby("ticker").size().to_string())


if __name__ == "__main__":
    main()
