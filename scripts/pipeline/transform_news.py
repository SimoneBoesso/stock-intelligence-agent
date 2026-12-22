"""Normalize Finnhub raw news JSON into data/processed/news.parquet (overwritten)."""

import logging
from datetime import datetime, timezone

from stock_intelligence.config import NEWS_FILE, NEWS_RAW_DIR, setup_logging
from stock_intelligence.data.news import news_table

logger = logging.getLogger(__name__)


def main() -> None:
    setup_logging("transform_news")
    news = news_table(NEWS_RAW_DIR, datetime.now(timezone.utc))
    if news.empty:
        raise SystemExit(f"No news rows built from {NEWS_RAW_DIR}")
    NEWS_FILE.parent.mkdir(parents=True, exist_ok=True)
    news.to_parquet(NEWS_FILE, index=False)

    logger.info("Saved %s articles to %s", len(news), NEWS_FILE)
    print(f"Saved {len(news)} articles to {NEWS_FILE}")
    print(news.groupby("ticker").size().to_string())


if __name__ == "__main__":
    main()
