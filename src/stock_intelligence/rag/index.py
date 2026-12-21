"""The LanceDB indexes: news (build_news_index.py, the demo) and SEC filings (build_filings_index.py).

The index is updated incrementally: only articles that are not in it yet are
embedded and added. Embedding the whole archive (200k+ articles) takes about an
hour on a CPU; the daily delta is a few hundred articles and takes seconds.
New rows are added in chunks, so an interrupted build keeps what it finished and
the next run continues from there.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import lancedb
import pandas as pd
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

TABLE_NAME = "news"
META_FILE = "index_meta.json"  # which model and text format built the vectors
TEXT_FORMAT = "headline\\nsummary"  # bump if news_documents changes what is embedded
KEY = ["ticker", "article_id"]
CHUNK_SIZE = 5_000  # rows embedded and added per step


def news_documents(news: pd.DataFrame) -> pd.DataFrame:
    """One text per article: headline + summary (summary may be missing, e.g. GDELT or sample data)."""
    df = news.copy()
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
    summary = df["summary"].fillna("") if "summary" in df.columns else ""
    df["text"] = df["headline"].fillna("") + "\n" + summary
    return df[df["text"].str.strip().astype(bool)].copy()


def _rows(docs: pd.DataFrame, model: SentenceTransformer) -> pd.DataFrame:
    """Table rows for ``docs``, with their vectors.

    ``published_at`` is stored as ``str(Timestamp)`` ("YYYY-MM-DD HH:MM:SS+00:00"):
    retrieve_news builds its date filter in exactly this format.
    """
    vectors = model.encode(docs["text"].tolist(), show_progress_bar=len(docs) > 1_000, normalize_embeddings=True)
    return pd.DataFrame(
        {
            "vector": list(vectors),
            "text": docs["text"].to_numpy(),
            "ticker": docs["ticker"].to_numpy(),
            "published_at": docs["published_at"].astype(str).to_numpy(),
            "article_id": docs["article_id"].astype("int64").to_numpy(),
            "source": docs["source"].fillna("").to_numpy(),
            "url": docs["url"].fillna("").to_numpy(),
        }
    )


def _meta(model_name: str) -> dict[str, str]:
    return {"embed_model": model_name, "text_format": TEXT_FORMAT}


def _read_meta(index_dir: Path) -> dict | None:
    path = index_dir / META_FILE
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None


def _table_names(db) -> list[str]:
    try:
        return list(db.list_tables().tables)  # lancedb >= 0.25
    except AttributeError:
        return list(db.table_names())


def _indexed_keys(table) -> set[tuple[str, int]]:
    """(ticker, article_id) of every row already in the table, without loading the vectors."""
    n = table.count_rows()
    if n == 0:
        return set()
    keys = table.search().select(KEY).limit(n).to_pandas()
    return set(zip(keys["ticker"], keys["article_id"].astype("int64")))


def update_index(
    docs: pd.DataFrame,
    index_dir: Path | str,
    model: SentenceTransformer,
    model_name: str,
    *,
    full: bool = False,
    chunk_size: int = CHUNK_SIZE,
    table_name: str = TABLE_NAME,
) -> tuple[int, int]:
    """Add the ``docs`` that are not in the index yet. Returns (rows added, rows in the index).

    The index is rebuilt from scratch when ``full`` is set, when it does not exist,
    or when it was built with another model or text format (vectors must be comparable).
    """
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    db = lancedb.connect(str(index_dir))
    exists = table_name in _table_names(db)
    meta = _read_meta(index_dir)
    if exists and meta is None:
        # built before the meta file existed, always with the default model: keep it
        logger.info("Index without %s: assuming it was built with %s", META_FILE, model_name)
        (index_dir / META_FILE).write_text(json.dumps(_meta(model_name)))
        meta = _meta(model_name)
    rebuild = full or not exists or meta != _meta(model_name)
    if rebuild and exists:
        logger.info("Rebuilding the index from scratch (full=%s, meta=%s)", full, _read_meta(index_dir))
        db.drop_table(table_name)

    docs = docs.drop_duplicates(subset=KEY)
    table = None if rebuild else db.open_table(table_name)
    if table is not None:
        known = _indexed_keys(table)
        is_new = [key not in known for key in zip(docs["ticker"], docs["article_id"].astype("int64"))]
        docs = docs[is_new]
    logger.info("%s articles to embed", len(docs))

    added = 0
    for start in range(0, len(docs), chunk_size):
        rows = _rows(docs.iloc[start : start + chunk_size], model)
        if table is None:
            table = db.create_table(table_name, data=rows, mode="overwrite")
            (index_dir / META_FILE).write_text(json.dumps(_meta(model_name)))
        else:
            table.add(rows)
        added += len(rows)
        logger.info("Indexed %s / %s new articles", added, len(docs))
    return added, (table.count_rows() if table is not None else 0)


def build_index(docs: pd.DataFrame, index_dir: Path | str, model: SentenceTransformer, model_name: str = "") -> int:
    """Embed ``docs`` into a new index (the demo's temporary one). Returns the number of rows."""
    _, total = update_index(docs, index_dir, model, model_name, full=True)
    return total
