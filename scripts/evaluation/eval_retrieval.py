"""Compare news-retrieval strategies on a fixed bench, without calling the LLM.

Bench: every ticker of the universe on dates spaced ``--step`` trading days apart
(the same (ticker, date) pairs as the phase B evaluation). Every strategy sees the
same point-in-time window: news published in [date - 30 days, date).

Strategies (top ``--k`` each):
    baseline        current production retrieval: one fixed query, vector top-k
    baseline_dedup  same, with near-duplicate headlines removed
    multi_query     four focused queries (results, analysts, business, risks), fused with RRF
    hybrid          vector ranking + BM25 keyword ranking over the window, fused with RRF
                    (calls the production v2-hybrid, retrieve_news.retrieve_hybrid)
    rerank          vector top-50, re-ordered by a cross-encoder

Automatic measures per strategy (means over the bench): age of the news in days,
share of holdings/flows noise, share of templated daily price recaps, share of headlines naming the company, share of
near-duplicate pairs, number of distinct sources, share of lists shorter than k.

Relevance labels (NDCG@k; the current v1/v3 labels were assigned by an AI, not by people):
    1. --export-labels 30   writes a CSV with the union of every strategy's top-k for 30 pairs
    2. fill the ``relevance`` column: 0 = not useful, 1 = somewhat, 2 = clearly useful
    3. --labels <csv>       scores every strategy with NDCG@k on those labels

Usage:
    python scripts/evaluation/eval_retrieval.py --name v1
    python scripts/evaluation/eval_retrieval.py --name v1 --export-labels 30
    python scripts/evaluation/eval_retrieval.py --name v1 --labels data/processed/experiments/retrieval_v1_labels.csv
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from stock_intelligence.config import (
    BENCHMARK,
    EMBED_MODEL,
    EXPERIMENTS_DIR,
    PRICES_FILE,
    load_universe,
    setup_logging,
)
from stock_intelligence.rag import retrieve_news as retrieval
from stock_intelligence.rag.strategies import (
    drop_near_duplicates,
    list_metrics,
    mention_aliases,
    ndcg_at_k,
    rrf,
)

logger = logging.getLogger(__name__)

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
POOL = 50  # candidates per vector query before fusion / reranking
STRATEGIES = ["baseline", "baseline_dedup", "multi_query", "hybrid", "rerank"]
METRICS = ["n", "age_days", "noise", "recap", "mention", "duplicates", "sources", "short"]


def baseline_query(ticker: str) -> str:
    return retrieval.BASE_QUERY.format(ticker=ticker)  # the production v1-vector query


def focused_queries(ticker: str, name: str) -> list[str]:
    return [
        f"{name} ({ticker}) quarterly results revenue guidance",
        f"{name} analyst rating upgrade downgrade price target",
        f"{name} new product deal lawsuit regulation",
        f"{name} stock outlook risks competition",
    ]


def spaced_dates(prices: pd.DataFrame, start: str, end: str | None, step: int) -> list[str]:
    days = pd.DatetimeIndex(pd.to_datetime(prices.loc[prices["ticker"] == BENCHMARK, "date"])).sort_values()
    days = days[days >= pd.Timestamp(start)]
    if end:
        days = days[days <= pd.Timestamp(end)]
    return [d.strftime("%Y-%m-%d") for d in days[::step]]


def vector(model, ticker: str, date: str, query: str, k: int) -> pd.DataFrame:
    return retrieval.retrieve_news(model=model, ticker=ticker, query=query, current_date=date, top_k=k)


def by_ids(pool: pd.DataFrame, ids: list, k: int, dedup: bool) -> pd.DataFrame:
    ordered = pool.drop_duplicates(subset=["article_id"]).set_index("article_id").loc[ids].reset_index()
    return drop_near_duplicates(ordered, k) if dedup else ordered.head(k)


def run_strategies(model, reranker, ticker: str, name: str, date: str, k: int) -> dict:
    """Top-k of every strategy for one (ticker, date). Each value is a DataFrame best first."""
    out: dict[str, pd.DataFrame] = {}
    base_pool = vector(model, ticker, date, baseline_query(ticker), POOL)
    out["baseline"] = base_pool.head(k)
    out["baseline_dedup"] = drop_near_duplicates(base_pool, k)

    pools = [vector(model, ticker, date, q, POOL) for q in focused_queries(ticker, name)]
    merged = pd.concat(pools, ignore_index=True)
    out["multi_query"] = (
        by_ids(merged, rrf([p["article_id"].tolist() for p in pools]), k, dedup=True) if len(merged) else merged
    )

    out["hybrid"] = retrieval.retrieve_hybrid(model, ticker, name, date, top_k=k)  # the production v2-hybrid

    if reranker is not None and len(base_pool):
        question = f"Recent news about {name} ({ticker}) that could move its stock price"
        scores = reranker.predict([(question, str(t)[:1000]) for t in base_pool["text"]])
        out["rerank"] = drop_near_duplicates(base_pool.iloc[np.argsort(-np.asarray(scores))], k)
    elif reranker is not None:
        out["rerank"] = base_pool.head(0)
    return out


def evaluate(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    universe = load_universe()
    tickers = args.tickers.split(",") if args.tickers else list(universe["tickers"])
    names = universe.get("names", {})
    prices = pd.read_parquet(PRICES_FILE)
    dates = spaced_dates(prices, args.start, args.end, args.step)
    print(f"Bench: {len(tickers)} tickers x {len(dates)} dates: {dates}")

    model = SentenceTransformer(EMBED_MODEL)
    reranker = None
    if not args.no_rerank:
        from sentence_transformers import CrossEncoder

        reranker = CrossEncoder(RERANK_MODEL)

    metric_rows, hit_rows = [], []
    for date in dates:
        cutoff = pd.Timestamp(date, tz="UTC")
        for ticker in tickers:
            name = names.get(ticker, ticker)
            aliases = mention_aliases(ticker, name)
            for strategy, top in run_strategies(model, reranker, ticker, name, date, args.k).items():
                metric_rows.append({"ticker": ticker, "date": date, "strategy": strategy,
                                    **list_metrics(top, cutoff, aliases, args.k)})
                for rank, row in enumerate(top.itertuples(index=False), start=1):
                    hit_rows.append({"ticker": ticker, "date": date, "strategy": strategy, "rank": rank,
                                     "article_id": int(row.article_id), "published_at": str(row.published_at),
                                     "source": row.source, "headline": str(row.text).split("\n", 1)[0]})
        print(f"{date}: done")
    return pd.DataFrame(metric_rows), pd.DataFrame(hit_rows)


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    table = metrics.groupby("strategy")[METRICS].mean().reindex(STRATEGIES)
    return table.dropna(how="all").round(3)


def export_labels(hits: pd.DataFrame, n_pairs: int, path: Path, seed: int = 0) -> None:
    pairs = hits[["ticker", "date"]].drop_duplicates().sample(n=n_pairs, random_state=seed)
    chosen = hits.merge(pairs, on=["ticker", "date"])
    union = (chosen.sort_values("rank").drop_duplicates(subset=["ticker", "date", "article_id"])
             .sort_values(["ticker", "date", "published_at"]))
    union = union[["ticker", "date", "article_id", "published_at", "source", "headline"]].assign(relevance="")
    union.to_csv(path, index=False)
    print(f"Wrote {len(union)} candidates for {n_pairs} pairs → {path}\n"
          "Fill 'relevance': 0 = not useful, 1 = somewhat, 2 = clearly useful for this forecast.")


def score_labels(hits: pd.DataFrame, path: Path, k: int) -> pd.DataFrame:
    """Mean NDCG@k per strategy, plus the share of its top-k that has a label.

    Unlabeled items count as 0 in NDCG, so a strategy with coverage < 1 is underestimated.
    """
    labels = pd.read_csv(path).dropna(subset=["relevance"])
    rel = {(t, d): dict(zip(g["article_id"], g["relevance"].astype(int)))
           for (t, d), g in labels.groupby(["ticker", "date"])}
    rows = []
    for (ticker, date, strategy), g in hits.groupby(["ticker", "date", "strategy"]):
        if (ticker, date) in rel:
            ranked = g.sort_values("rank")["article_id"].tolist()
            rows.append({"strategy": strategy, "ndcg": ndcg_at_k(ranked, rel[(ticker, date)], k),
                         "coverage": np.mean([i in rel[(ticker, date)] for i in ranked[:k]])})
    scores = pd.DataFrame(rows).groupby("strategy").agg(
        mean=("ndcg", "mean"), count=("ndcg", "count"), coverage=("coverage", "mean"))
    return scores.reindex(STRATEGIES).dropna(how="all").round(3)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare retrieval strategies without the LLM")
    parser.add_argument("--name", required=True, help="Run name; outputs retrieval_<name>_*.parquet")
    parser.add_argument("--start", default="2026-01-20")
    parser.add_argument("--end", default=None)
    parser.add_argument("--step", type=int, default=30)
    parser.add_argument("--tickers", default=None, help="Comma-separated (default: full universe)")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--no-rerank", action="store_true", help="Skip the cross-encoder (no model download)")
    parser.add_argument("--export-labels", type=int, default=0, metavar="N", help="Write a labeling CSV for N pairs")
    parser.add_argument("--labels", type=Path, default=None, help="Filled labeling CSV: report NDCG@k")
    args = parser.parse_args()

    setup_logging("eval_retrieval")
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = EXPERIMENTS_DIR / f"retrieval_{args.name}_metrics.parquet"
    hits_path = EXPERIMENTS_DIR / f"retrieval_{args.name}_hits.parquet"

    if hits_path.exists() and (args.labels or args.export_labels):
        metrics, hits = pd.read_parquet(metrics_path), pd.read_parquet(hits_path)
    else:
        metrics, hits = evaluate(args)
        metrics.to_parquet(metrics_path, index=False)
        hits.to_parquet(hits_path, index=False)

    print("\nMeans over the bench (lower is better for age, noise, recap, duplicates, short):")
    print(summarize(metrics).to_string())
    if args.export_labels:
        export_labels(hits, args.export_labels, EXPERIMENTS_DIR / f"retrieval_{args.name}_labels.csv")
    if args.labels:
        print(f"\nNDCG@{args.k} on the relevance labels:")
        scores = score_labels(hits, args.labels, args.k)
        print(scores.to_string())
        partial = scores.index[scores["coverage"] < 1].tolist()
        if partial:
            print(f"WARNING: unlabeled news in the top-{args.k} of {', '.join(partial)} count as 0: "
                  "their NDCG is underestimated. Label the missing items before comparing.")


if __name__ == "__main__":
    main()
