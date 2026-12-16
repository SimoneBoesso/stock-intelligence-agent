"""Score logged forecasts once their 30-trading-day label exists."""

from __future__ import annotations

import pandas as pd

from stock_intelligence.labels import find_outcomes


def resolve_forecasts(
    forecasts: pd.DataFrame, labels: pd.DataFrame, price_dates: pd.Series, *, now: str, re_resolve: bool = False
) -> tuple[pd.DataFrame, int, int]:
    """Fill ``label``, ``correct`` and ``resolved_at_utc``. Returns (forecasts, resolved now, still open).

    Rows that already have a label are left as they are, unless ``re_resolve``: then
    they are scored again, and reopened if their label no longer exists.
    """
    outcomes = find_outcomes(forecasts["ticker"], forecasts["forecast_date"], labels, price_dates)
    resolved = still_open = 0
    filled: list[tuple] = []
    for (_, row), (_, label) in zip(forecasts.iterrows(), outcomes):
        if pd.notna(row.get("label")) and not re_resolve:
            filled.append((row["label"], row["correct"], row.get("resolved_at_utc")))
        elif label is not None:
            filled.append((label, bool(row["pred"] == label), now))
            resolved += 1
        else:
            filled.append((pd.NA, pd.NA, pd.NA))
            still_open += 1

    out = forecasts.copy()
    for i, column in enumerate(("label", "correct", "resolved_at_utc")):
        out[column] = [values[i] for values in filled]
    return out, resolved, still_open
