"""Build the small, committed sample dataset in data/sample/ from local processed data.

The sample lets anyone run the tests, scripts/tools/demo.py and the dashboard without API keys.
It keeps only what is needed and redistributable in small form:
  prices.parquet             daily closes (+ date/ticker) for a few tickers and SPY
  news.parquet               headline, source, link and timestamp (no article bodies/summaries)
  forward_forecasts.parquet  this project's own forecast registry for the same tickers
  briefs.json                the earnings briefs of a run of eval_briefs.py, with their labels (--briefs)

Usage:
    python scripts/tools/make_sample.py --tickers AAPL,MSFT,PG --since 2026-01-01 --news-since 2026-11-01
    python scripts/tools/make_sample.py --briefs q2      # only the briefs
"""

from __future__ import annotations

import argparse
import json
import re

import pandas as pd

from stock_intelligence.config import BENCHMARK, PROCESSED_DIR, SAMPLE_DIR

FIGURE = re.compile(r"^\| (Revenue|Net income|Diluted EPS) \| (.*?) \| (.*?) \| (.*?) \|$", re.MULTILINE)


def demo_brief(brief: dict, labels: dict[str, str]) -> dict:
    """What the demo shows of a brief: the figures of the card, the reasons, only the passages they cite."""
    company, quarter_end = re.match(r"# (.*): quarter ended (.*)", brief["card"]).groups()
    figures = [{"name": name, "value": value.split(" ⚠")[0], "year_before": before, "change": change,
                "verified": "⚠" not in value}
               for name, value, before, change in FIGURE.findall(brief["card"])]
    claims = [{**{k: c[k] for k in ("figure", "claim", "quote", "effect_share", "problem", "verdict", "accepted")},
               "label": labels[f"{brief['ticker']}#{i}"],
               "source": {k: brief["passages"][c["passage"] - 1][k] for k in ("form", "text", "url")}}
              for i, c in enumerate(brief["claims"])]
    return {"company": company, "quarter_end": quarter_end, "figures": figures, "claims": claims,
            **{k: brief[k] for k in ("ticker", "released", "version", "writer", "judge")}}


def make_briefs(run: str) -> None:
    folder = PROCESSED_DIR / "briefs" / run
    labels = pd.read_csv(folder / "labels.csv").set_index("key")["label"].to_dict()
    briefs = [demo_brief(json.loads(p.read_text()), labels) for p in sorted(folder.glob("*.json"))]
    path = SAMPLE_DIR / "briefs.json"
    path.write_text(json.dumps(briefs, indent=1, ensure_ascii=False))
    print(f"{len(briefs)} briefs  {path.stat().st_size / 1024:.1f} KB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build data/sample/ from data/processed/")
    parser.add_argument("--tickers", default="AAPL,MSFT,PG")
    parser.add_argument("--since", default="2026-01-01", help="First price date kept")
    parser.add_argument("--news-since", default="2026-11-01", help="First news date kept")
    parser.add_argument("--max-news-per-day", type=int, default=10, help="Cap per ticker and day")
    parser.add_argument("--briefs", metavar="RUN", help="Only write briefs.json, from data/processed/briefs/<RUN>/")
    args = parser.parse_args()
    if args.briefs:
        make_briefs(args.briefs)
        return

    tickers = [t.strip() for t in args.tickers.split(",") if t.strip()]
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    prices = pd.read_parquet(PROCESSED_DIR / "prices.parquet")
    prices["date"] = pd.to_datetime(prices["date"])
    prices = prices[prices["ticker"].isin([*tickers, BENCHMARK]) & (prices["date"] >= args.since)]
    prices = prices[["ticker", "date", "close"]].sort_values(["ticker", "date"]).reset_index(drop=True)
    prices["date"] = prices["date"].dt.date
    prices.to_parquet(SAMPLE_DIR / "prices.parquet", index=False)

    forecasts = pd.read_parquet(PROCESSED_DIR / "forward_forecasts.parquet")
    forecasts = forecasts[forecasts["ticker"].isin(tickers)].reset_index(drop=True)
    forecasts.to_parquet(SAMPLE_DIR / "forward_forecasts.parquet", index=False)
    cited_urls = {url for sources in forecasts["sources"] for url in json.loads(sources)}

    news = pd.read_parquet(PROCESSED_DIR / "news.parquet")
    cited = news[news["ticker"].isin(tickers) & news["url"].isin(cited_urls)]
    news = news[news["ticker"].isin(tickers) & (news["published_at"] >= pd.Timestamp(args.news_since, tz="UTC"))]
    news = news.drop_duplicates(subset=["ticker", "headline"]).sort_values(["ticker", "published_at"])
    day = news["published_at"].dt.date
    news = news.groupby([news["ticker"], day], group_keys=False).head(args.max_news_per_day)
    # articles cited by a forecast are always kept, so that its sources can be shown
    news = pd.concat([news, cited]).drop_duplicates(["ticker", "url"]).sort_values(["ticker", "published_at"])
    news = news[["ticker", "article_id", "published_at", "headline", "source", "url"]]
    news.reset_index(drop=True).to_parquet(SAMPLE_DIR / "news.parquet", index=False)

    for name, df in [("prices", prices), ("news", news), ("forward_forecasts", forecasts)]:
        size_kb = (SAMPLE_DIR / f"{name}.parquet").stat().st_size / 1024
        print(f"{name:18s} {len(df):6d} rows  {size_kb:7.1f} KB")


if __name__ == "__main__":
    main()
