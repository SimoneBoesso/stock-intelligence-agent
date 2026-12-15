"""Build the LanceDB news index (shared by build_news_index.py and the demo)."""

from __future__ import annotations

from pathlib import Path

import lancedb
import pandas as pd
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"
TABLE_NAME = "news"


def news_documents(news: pd.DataFrame) -> pd.DataFrame:
    """One text per article: headline + summary (summary may be missing, e.g. GDELT or sample data)."""
    df = news.copy()
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
    summary = df["summary"].fillna("") if "summary" in df.columns else ""
    df["text"] = df["headline"].fillna("") + "\n" + summary
    return df[df["text"].str.strip().astype(bool)].copy()


def build_index(docs: pd.DataFrame, index_dir: Path | str, model: SentenceTransformer) -> int:
    """Embed ``docs`` and (re)write the LanceDB table. Returns the number of rows written.

    ``published_at`` is stored as ``str(Timestamp)`` ("YYYY-MM-DD HH:MM:SS+00:00"):
    retrieve_news builds its date filter in exactly this format.
    """
    Path(index_dir).mkdir(parents=True, exist_ok=True)
    vectors = model.encode(docs["text"].tolist(), show_progress_bar=True, normalize_embeddings=True)
    table_df = pd.DataFrame(
        {
            "vector": list(vectors),
            "text": docs["text"].to_numpy(),
            "ticker": docs["ticker"].to_numpy(),
            "published_at": docs["published_at"].astype(str).to_numpy(),
            "article_id": docs["article_id"].to_numpy(),
            "source": docs["source"].fillna("").to_numpy(),
            "url": docs["url"].fillna("").to_numpy(),
        }
    )
    db = lancedb.connect(str(index_dir))
    db.create_table(TABLE_NAME, data=table_df, mode="overwrite")
    return len(table_df)
