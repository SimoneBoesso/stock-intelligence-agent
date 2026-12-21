"""The forecast registry: one row per (ticker, forecast_date, variant).

Live forecasts cannot be produced again after the fact, so logged rows are never
changed or dropped, except when the same forecast is explicitly made again.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

KEY = ["ticker", "forecast_date", "variant"]


def load_registry(path: Path) -> pd.DataFrame:
    """Registry rows, or an empty frame if none was ever logged."""
    if not path.exists():
        return pd.DataFrame()
    return _fill(pd.read_parquet(path), "variant", "news")  # part of the key


def with_defaults(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Rows older than the ``mode`` / ``variant`` / ``retrieval_version`` columns are live,
    news-only forecasts made with the original vector retrieval."""
    out = _fill(_fill(forecasts.copy(), "mode", "forward"), "variant", "news")
    out = _fill(out, "retrieval_version", "v1-vector")
    if "logreg_pred" not in out.columns:
        out["logreg_pred"] = pd.NA
    return out


def is_logged(registry: pd.DataFrame, ticker: str, forecast_date: str, variant: str) -> bool:
    if registry.empty:
        return False
    same = (
        (registry["ticker"] == ticker)
        & (registry["forecast_date"] == forecast_date)
        & (registry["variant"] == variant)
    )
    return bool(same.any())


def add_forecasts(registry: pd.DataFrame, new: pd.DataFrame, *, replace: bool = False) -> pd.DataFrame:
    """Append ``new`` rows. With ``replace``, they take the place of rows with the same key."""
    if registry.empty:
        return new
    if replace:
        made_again = set(new[KEY].itertuples(index=False, name=None))
        keep = [key not in made_again for key in registry[KEY].itertuples(index=False, name=None)]
        registry = registry[keep]
    return pd.concat([registry, new], ignore_index=True)


def _fill(df: pd.DataFrame, column: str, default: str) -> pd.DataFrame:
    df[column] = df[column].fillna(default) if column in df.columns else default
    return df
