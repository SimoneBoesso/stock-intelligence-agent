"""Two-minute demo on the committed sample data: no API keys, no downloads but the embedding model.

Shows, for one ticker and forecast date:
  1. the track record stored in the sample registry vs the "always up" baseline
  2. the price metrics the agent may see (closes strictly before the date)
  3. the news the retriever returns (ticker match, last 30 days, strictly before the date)
  4. the exact prompt sent to the LLM, and the forecast stored for that day (if any)

With --llm it also calls the configured LLM (Groq key, or LLM_PROVIDER=ollama).

Usage:
    python scripts/demo.py
    python scripts/demo.py --ticker MSFT --date 2026-12-08
    LLM_PROVIDER=ollama python scripts/demo.py --llm
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import pandas as pd
from sentence_transformers import SentenceTransformer

from stock_intelligence.agent.prompt import build_forecast_prompt
from stock_intelligence.features import build_features, format_metrics, metrics_asof
from stock_intelligence.rag import retrieve_news as retrieval
from stock_intelligence.rag.index import MODEL_NAME, build_index, news_documents

BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLE = BASE_DIR / "data" / "sample"
QUERY = "{ticker} company news earnings"


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def show_track_record(forecasts: pd.DataFrame) -> None:
    section("1. Track record in the sample registry (resolved forecasts only)")
    df = forecasts.copy()
    df["mode"] = df["mode"].fillna("forward") if "mode" in df else "forward"
    df["variant"] = df["variant"].fillna("news") if "variant" in df else "news"
    done = df[df["label"].notna()]
    if done.empty:
        print("No resolved forecasts yet.")
        return
    rows = []
    for (mode, variant), g in done.groupby(["mode", "variant"]):
        rows.append(
            {
                "mode": mode,
                "variant": variant,
                "resolved": len(g),
                "llm_hit_rate": round(float((g["pred"] == g["label"]).mean()), 3),
                "always_up": round(float((g["label"] == "up").mean()), 3),
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nConsecutive dates share most of their 30-day outcome window: these are far fewer")
    print("independent tests than the row count suggests (see README, 'Reading it honestly').")


def show_metrics(prices: pd.DataFrame, ticker: str, date: str) -> dict[str, str] | None:
    section(f"2. Price metrics for {ticker}, as seen on {date} (closes strictly before it)")
    try:
        metrics = format_metrics(metrics_asof(build_features(prices), ticker, date))
    except ValueError as e:
        print(f"Not available: {e}")
        return None
    for k, v in metrics.items():
        print(f"  {k:55s} {v}")
    return metrics


def show_news(news: pd.DataFrame, ticker: str, date: str, k: int) -> pd.DataFrame:
    section(f"3. Retrieved news for {ticker}: top {k}, published in [{date} - 30 days, {date})")
    model = SentenceTransformer(MODEL_NAME)
    with tempfile.TemporaryDirectory() as tmp:
        n = build_index(news_documents(news), Path(tmp) / "news_lancedb", model)
        print(f"(built a temporary index of {n} sample headlines)")
        retrieval.INDEX_DIR = Path(tmp) / "news_lancedb"
        hits = retrieval.retrieve_news(
            model=model, ticker=ticker, query=QUERY.format(ticker=ticker), current_date=date, top_k=k
        )
    cutoff = pd.Timestamp(date, tz="UTC")
    for _, row in hits.iterrows():
        age_h = (cutoff - row["published_at"]).total_seconds() / 3600
        print(f"  {row['published_at']:%Y-%m-%d %H:%M}  ({age_h:5.0f} h before)  [{row['source']}]")
        print(f"      {row['text'].strip()[:110]}")
    if hits.empty:
        print("  none")
    return hits


def show_stored_forecast(forecasts: pd.DataFrame, ticker: str, date: str) -> None:
    rows = forecasts[(forecasts["ticker"] == ticker) & (forecasts["forecast_date"] == date)]
    if rows.empty:
        print(f"\nNo stored forecast for {ticker} on {date}.")
        return
    print(f"\nStored forecast(s) for {ticker} on {date}:")
    for _, r in rows.iterrows():
        variant = r.get("variant") if pd.notna(r.get("variant")) else "news"
        label = r["label"] if pd.notna(r["label"]) else "not resolved yet"
        print(f"  [{variant}] {r['pred']} (confidence {r['confidence']:.2f}), actual: {label}")
        print(f"      {str(r['rationale'])[:300]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline demo on data/sample/")
    parser.add_argument("--ticker", default="AAPL")
    parser.add_argument("--date", default="2026-12-10", help="Forecast date YYYY-MM-DD")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--llm", action="store_true", help="Also call the configured LLM")
    args = parser.parse_args()

    prices = pd.read_parquet(SAMPLE / "prices.parquet")
    news = pd.read_parquet(SAMPLE / "news.parquet")
    forecasts = pd.read_parquet(SAMPLE / "forward_forecasts.parquet")
    if args.ticker not in set(news["ticker"]):
        raise SystemExit(f"{args.ticker} is not in the sample (available: {sorted(set(news['ticker']))})")

    show_track_record(forecasts)
    metrics = show_metrics(prices, args.ticker, args.date)
    hits = show_news(news, args.ticker, args.date, args.k)

    section("4. Prompt sent to the LLM (variant news_metrics)")
    print(build_forecast_prompt(args.ticker, args.date, hits, metrics))
    show_stored_forecast(forecasts, args.ticker, args.date)

    if args.llm:
        from stock_intelligence.agent.forecast import run_forecast  # needs an LLM provider
        from stock_intelligence.llm.call import MODEL_NAME as LLM_MODEL

        section(f"5. Live forecast from {LLM_MODEL}")
        forecast = run_forecast(args.ticker, args.date, hits, metrics)
        print(json.dumps(forecast.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()
