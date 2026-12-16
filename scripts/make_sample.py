"""Build the small, committed sample dataset in data/sample/ from local processed data.

The sample lets anyone run the tests, scripts/demo.py and the dashboard without API keys.
It keeps only what is needed and redistributable in small form:
  prices.parquet             daily closes (+ date/ticker) for a few tickers and SPY
  news.parquet               headline, source, link and timestamp (no article bodies/summaries)
  forward_forecasts.parquet  this project's own forecast registry for the same tickers

Usage:
    python scripts/make_sample.py --tickers AAPL,MSFT,PG --since 2026-01-01 --news-since 2026-11-01
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED = BASE_DIR / "data" / "processed"
SAMPLE = BASE_DIR / "data" / "sample"
BENCHMARK = "SPY"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build data/sample/ from data/processed/")
    parser.add_argument("--tickers", default="AAPL,MSFT,PG")
    parser.add_argument("--since", default="2026-01-01", help="First price date kept")
    parser.add_argument("--news-since", default="2026-11-01", help="First news date kept")
    parser.add_argument("--max-news-per-day", type=int, default=10, help="Cap per ticker and day")
    args = parser.parse_args()

    tickers = [t.strip() for t in args.tickers.split(",") if t.strip()]
    SAMPLE.mkdir(parents=True, exist_ok=True)

    prices = pd.read_parquet(PROCESSED / "prices.parquet")
    prices["date"] = pd.to_datetime(prices["date"])
    prices = prices[prices["ticker"].isin([*tickers, BENCHMARK]) & (prices["date"] >= args.since)]
    prices = prices[["ticker", "date", "close"]].sort_values(["ticker", "date"]).reset_index(drop=True)
    prices["date"] = prices["date"].dt.date
    prices.to_parquet(SAMPLE / "prices.parquet", index=False)

    forecasts = pd.read_parquet(PROCESSED / "forward_forecasts.parquet")
    forecasts = forecasts[forecasts["ticker"].isin(tickers)].reset_index(drop=True)
    forecasts.to_parquet(SAMPLE / "forward_forecasts.parquet", index=False)
    cited_urls = {url for sources in forecasts["sources"] for url in json.loads(sources)}

    news = pd.read_parquet(PROCESSED / "news.parquet")
    cited = news[news["ticker"].isin(tickers) & news["url"].isin(cited_urls)]
    news = news[news["ticker"].isin(tickers) & (news["published_at"] >= pd.Timestamp(args.news_since, tz="UTC"))]
    news = news.drop_duplicates(subset=["ticker", "headline"]).sort_values(["ticker", "published_at"])
    day = news["published_at"].dt.date
    news = news.groupby([news["ticker"], day], group_keys=False).head(args.max_news_per_day)
    # articles cited by a forecast are always kept, so that its sources can be shown
    news = pd.concat([news, cited]).drop_duplicates(["ticker", "url"]).sort_values(["ticker", "published_at"])
    news = news[["ticker", "article_id", "published_at", "headline", "source", "url"]]
    news.reset_index(drop=True).to_parquet(SAMPLE / "news.parquet", index=False)

    for name, df in [("prices", prices), ("news", news), ("forward_forecasts", forecasts)]:
        size_kb = (SAMPLE / f"{name}.parquet").stat().st_size / 1024
        print(f"{name:18s} {len(df):6d} rows  {size_kb:7.1f} KB")


if __name__ == "__main__":
    main()
