from __future__ import annotations

from datetime import date, datetime

import logging

import lancedb
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from stock_intelligence.config import FILINGS_INDEX_DIR, NEWS_INDEX_DIR, load_universe
from stock_intelligence.rag.index import TABLE_NAME
from stock_intelligence.rag.strategies import bm25_scores, drop_near_duplicates, rrf

logger = logging.getLogger(__name__)

INDEX_DIR = NEWS_INDEX_DIR
FILINGS_DIR = FILINGS_INDEX_DIR
FILINGS_TABLE = "filings"
DEFAULT_MAX_AGE_DAYS = 30
# A 10-Q stays the latest word on the quarter until the next one (~90 days later),
# so filings look further back than news.
FILINGS_MAX_AGE_DAYS = 100
FILINGS_TOP_K = 2

# Retrieval versions. Stored with every forecast (column ``retrieval_version``),
# so numbers from different versions are never mixed. Measured offline with
# scripts/evaluation/eval_retrieval.py (run v1: NDCG@5 0.636 → 0.698).
#   v1-vector  one fixed query, vector top-k (rows without the column are v1)
#   v2-hybrid  vector ranking + BM25 keyword ranking over the same window, fused with RRF
#   v3-hybrid-filings  v2-hybrid news + the 2 best chunks of SEC filings (8-K items and
#              press releases, 10-Q/10-K MD&A) accepted in the last 100 days
RETRIEVAL_VERSIONS = ("v1-vector", "v2-hybrid", "v3-hybrid-filings")
DEFAULT_RETRIEVAL = "v1-vector"
HYBRID_POOL = 50  # candidates taken from each ranking before fusion
BASE_QUERY = "{ticker} company news earnings"

# build_news_index stores published_at as str(pd.Timestamp UTC), e.g.
# "2026-12-14 15:00:00+00:00" (space, not "T"). LanceDB compares these as
# strings, so the bounds MUST use the same format or same-day news slip through.
_TS_FMT = "%Y-%m-%d %H:%M:%S+00:00"


def _to_utc(value: date | datetime | str) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _window(
    ticker: str, current_date: date | datetime | str, max_age_days: int | None
) -> tuple[pd.Timestamp, pd.Timestamp | None, str]:
    """Bounds of the point-in-time window and the LanceDB filter that enforces it."""
    cutoff = _to_utc(current_date)
    start = cutoff - pd.Timedelta(days=max_age_days) if max_age_days is not None else None
    where = f"ticker = '{ticker}' AND published_at < '{cutoff.strftime(_TS_FMT)}'"
    if start is not None:
        where += f" AND published_at >= '{start.strftime(_TS_FMT)}'"
    return cutoff, start, where


def _open(index_dir, table_name: str):
    """The LanceDB table; the module-level INDEX_DIR is read at call time (tests replace it)."""
    path = index_dir if index_dir is not None else INDEX_DIR
    try:
        return lancedb.connect(str(path)).open_table(table_name)
    except (FileNotFoundError, ValueError) as e:
        raise FileNotFoundError(f"No LanceDB table '{table_name}' in {path}: build the index first") from e


def _pit_guard(results: pd.DataFrame, cutoff: pd.Timestamp, start: pd.Timestamp | None) -> pd.DataFrame:
    """Second, type-safe check on real timestamps (belt and braces for PIT)."""
    results["published_at"] = pd.to_datetime(results["published_at"], utc=True)
    mask = results["published_at"] < cutoff
    if start is not None:
        mask &= results["published_at"] >= start
    return results.loc[mask].reset_index(drop=True)


def retrieve_news(
    model: SentenceTransformer,
    ticker: str,
    query: str,
    current_date: date | datetime | str,
    top_k: int = 10,
    max_age_days: int | None = DEFAULT_MAX_AGE_DAYS,
    *,
    index_dir=None,
    table_name: str = TABLE_NAME,
) -> pd.DataFrame:
    """Retrieve top-k news for ticker with point-in-time filter.

    Only documents with ``current_date - max_age_days <= published_at < current_date``
    are returned (``max_age_days=None`` disables the lower bound).
    """
    cutoff, start, where = _window(ticker, current_date, max_age_days)

    table = _open(index_dir, table_name)

    query_vector = model.encode(query, normalize_embeddings=True)

    results = (
        table.search(query_vector)
        .where(where, prefilter=True)  # filter BEFORE taking top_k
        .limit(top_k)
        .to_pandas()
    )

    if results.empty:
        return results

    results = _pit_guard(results, cutoff, start)
    logger.info(
        "retrieve_news ticker=%s window=[%s, %s) hits=%s",
        ticker,
        start.isoformat() if start is not None else "-inf",
        cutoff.isoformat(),
        len(results),
    )
    return results


def window_documents(
    ticker: str,
    current_date: date | datetime | str,
    max_age_days: int | None = DEFAULT_MAX_AGE_DAYS,
    *,
    index_dir=None,
    table_name: str = TABLE_NAME,
) -> pd.DataFrame:
    """Every indexed document of ``ticker`` in the point-in-time window (no vector search)."""
    cutoff, start, where = _window(ticker, current_date, max_age_days)
    table = _open(index_dir, table_name)
    n = table.count_rows()
    if n == 0:
        return pd.DataFrame(columns=["text", "ticker", "published_at", "article_id", "source", "url"])
    docs = (
        table.search()
        .where(where, prefilter=True)
        .select(["text", "ticker", "published_at", "article_id", "source", "url"])
        .limit(n)
        .to_pandas()
    )
    if docs.empty:
        return docs
    return _pit_guard(docs, cutoff, start).drop_duplicates(subset=["article_id"]).reset_index(drop=True)


def hybrid_query(ticker: str, name: str) -> str:
    return f"{ticker} {name} earnings revenue guidance outlook"


def _fuse(vector: pd.DataFrame, docs: pd.DataFrame, bm25_query: str) -> pd.DataFrame:
    """Vector ranking and BM25 ranking (over ``docs``) fused with RRF, best first."""
    scores = bm25_scores(bm25_query, docs["text"].tolist())
    lexical = docs.iloc[np.argsort(-scores, kind="stable")[:HYBRID_POOL]]
    columns = [c for c in vector.columns if c in lexical.columns]
    pool = pd.concat([vector[columns], lexical[columns]], ignore_index=True).drop_duplicates(subset=["article_id"])
    order = rrf([vector["article_id"].tolist(), lexical["article_id"].tolist()])
    return pool.set_index("article_id").loc[order].reset_index()


def retrieve_hybrid(
    model: SentenceTransformer,
    ticker: str,
    name: str,
    current_date: date | datetime | str,
    top_k: int = 5,
    max_age_days: int | None = DEFAULT_MAX_AGE_DAYS,
) -> pd.DataFrame:
    """v2-hybrid: vector top-50 and BM25 top-50 over the same PIT window, fused with RRF.

    Near-duplicate headlines are dropped. BM25 favors articles that literally talk about
    results and guidance; the vector side keeps the semantic matches.
    """
    vector = retrieve_news(model, ticker, BASE_QUERY.format(ticker=ticker), current_date,
                           top_k=HYBRID_POOL, max_age_days=max_age_days)
    if vector.empty:
        return vector
    docs = window_documents(ticker, current_date, max_age_days)
    if docs.empty:
        return drop_near_duplicates(vector, top_k)
    return drop_near_duplicates(_fuse(vector, docs, hybrid_query(ticker, name)), top_k)


def filings_query(ticker: str, name: str) -> str:
    return f"{name} ({ticker}) results revenue guidance outlook risks"


def retrieve_filings(
    model: SentenceTransformer,
    ticker: str,
    name: str,
    current_date: date | datetime | str,
    top_k: int = FILINGS_TOP_K,
    max_age_days: int | None = FILINGS_MAX_AGE_DAYS,
) -> pd.DataFrame:
    """Best chunks of SEC filings accepted in [current_date - max_age_days, current_date).

    Same hybrid ranking as the news. At most one chunk per filing section (chunks of
    one section share their first line), so the top-k covers different filings or items.
    """
    query = filings_query(ticker, name)
    where = {"index_dir": FILINGS_DIR, "table_name": FILINGS_TABLE}
    vector = retrieve_news(model, ticker, query, current_date, top_k=HYBRID_POOL, max_age_days=max_age_days, **where)
    if vector.empty:
        return vector
    docs = window_documents(ticker, current_date, max_age_days, **where)
    ranked = _fuse(vector, docs, query) if not docs.empty else vector
    first_line = ranked["text"].astype(str).str.split("\n", n=1).str[0]
    return ranked[~first_line.duplicated()].head(top_k).reset_index(drop=True)


def _name(ticker: str, name: str | None) -> str:
    return name if name is not None else load_universe().get("names", {}).get(ticker, ticker)


def retrieve_for_forecast(
    model: SentenceTransformer,
    ticker: str,
    current_date: date | datetime | str,
    top_k: int = 5,
    version: str = DEFAULT_RETRIEVAL,
    name: str | None = None,
) -> pd.DataFrame:
    """The news a forecast sees, for a given retrieval version."""
    if version == "v1-vector":
        return retrieve_news(model, ticker, BASE_QUERY.format(ticker=ticker), current_date, top_k=top_k)
    if version in ("v2-hybrid", "v3-hybrid-filings"):
        return retrieve_hybrid(model, ticker, _name(ticker, name), current_date, top_k=top_k)
    raise ValueError(f"unknown retrieval version {version!r}; choose from {RETRIEVAL_VERSIONS}")


def retrieve_filings_for_forecast(
    model: SentenceTransformer,
    ticker: str,
    current_date: date | datetime | str,
    version: str = DEFAULT_RETRIEVAL,
    name: str | None = None,
) -> pd.DataFrame | None:
    """The filing chunks a forecast sees: None for versions without filings (the prompt then
    has no filings section at all, exactly as before), a DataFrame (maybe empty) otherwise."""
    if version not in RETRIEVAL_VERSIONS:
        raise ValueError(f"unknown retrieval version {version!r}; choose from {RETRIEVAL_VERSIONS}")
    if version != "v3-hybrid-filings":
        return None
    return retrieve_filings(model, ticker, _name(ticker, name), current_date)
