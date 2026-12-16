"""The news table: Finnhub articles, plus the GDELT ones Finnhub does not have."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import pandas as pd

from stock_intelligence.data.archive import read_articles


def build_rows(folder: Path, news_row: Callable[[str, dict], dict | None], ingested_at: datetime) -> pd.DataFrame:
    """Rows of every archive in ``folder``, made by the ``news_row`` of its source."""
    rows = [row for ticker, article in read_articles(folder) if (row := news_row(ticker, article)) is not None]
    df = pd.DataFrame(rows)
    return df if df.empty else df.assign(ingested_at=ingested_at)


def finnhub_table(rows: pd.DataFrame) -> pd.DataFrame:
    return _by_time(rows.drop_duplicates(subset=["ticker", "article_id"]))


def add_gdelt(news: pd.DataFrame | None, gdelt: pd.DataFrame) -> pd.DataFrame:
    """Append GDELT rows; an article already there (same url) keeps its current row."""
    combined = gdelt if news is None else pd.concat([news, gdelt], ignore_index=True)
    combined = combined.drop_duplicates(subset=["ticker", "url"], keep="first")
    return _by_time(combined.drop_duplicates(subset=["ticker", "article_id"], keep="first"))


def _by_time(news: pd.DataFrame) -> pd.DataFrame:
    return news.sort_values(["ticker", "published_at"]).reset_index(drop=True)
