from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import lancedb
import logging
import pandas as pd
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

TABLE_NAME = "news"
INDEX_DIR = (
    Path(__file__).resolve().parents[3] / "data" / "indexes" / "news_lancedb"
)
DEFAULT_MAX_AGE_DAYS = 30

# build_news_index stores published_at as str(pd.Timestamp UTC), e.g.
# "2026-12-14 15:00:00+00:00" (space, not "T"). LanceDB compares these as
# strings, so the bounds MUST use the same format or same-day news slip through.
_TS_FMT = "%Y-%m-%d %H:%M:%S+00:00"


def _to_utc(value: date | datetime | str) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def retrieve_news(
    model: SentenceTransformer,
    ticker: str,
    query: str,
    current_date: date | datetime | str,
    top_k: int = 10,
    max_age_days: int | None = DEFAULT_MAX_AGE_DAYS,
) -> pd.DataFrame:
    """Retrieve top-k news for ticker with point-in-time filter.

    Only documents with ``current_date - max_age_days <= published_at < current_date``
    are returned (``max_age_days=None`` disables the lower bound).
    """
    cutoff = _to_utc(current_date)
    start = cutoff - pd.Timedelta(days=max_age_days) if max_age_days is not None else None

    where = f"ticker = '{ticker}' AND published_at < '{cutoff.strftime(_TS_FMT)}'"
    if start is not None:
        where += f" AND published_at >= '{start.strftime(_TS_FMT)}'"

    db = lancedb.connect(INDEX_DIR)
    table = db.open_table(TABLE_NAME)

    query_vector = model.encode(query, normalize_embeddings=True)

    results = (
        table.search(query_vector)
        .where(where, prefilter=True)  # filter BEFORE taking top_k
        .limit(top_k)
        .to_pandas()
    )

    if results.empty:
        return results

    # Second, type-safe guard on real timestamps (belt and braces for PIT).
    results["published_at"] = pd.to_datetime(results["published_at"], utc=True)
    mask = results["published_at"] < cutoff
    if start is not None:
        mask &= results["published_at"] >= start
    results = results.loc[mask].reset_index(drop=True)
    logger.info(
        "retrieve_news ticker=%s window=[%s, %s) hits=%s",
        ticker,
        start.isoformat() if start is not None else "-inf",
        cutoff.isoformat(),
        len(results),
    )
    return results
