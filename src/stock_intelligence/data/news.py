"""The news table, built from the Finnhub archives on disk."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from stock_intelligence.data.archive import read_articles
from stock_intelligence.data.finnhub import news_row


def news_table(folder: Path, ingested_at: datetime) -> pd.DataFrame:
    """One row per (ticker, article), oldest first; articles without id, time or headline are dropped."""
    rows = [row for ticker, article in read_articles(folder) if (row := news_row(ticker, article)) is not None]
    if not rows:
        return pd.DataFrame()
    news = pd.DataFrame(rows).assign(ingested_at=ingested_at).drop_duplicates(subset=["ticker", "article_id"])
    return news.sort_values(["ticker", "published_at"]).reset_index(drop=True)
