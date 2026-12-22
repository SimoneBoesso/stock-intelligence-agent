"""Load what a brief starts from: the press release and, if saved, its extracted figures."""

from __future__ import annotations

import json

import pandas as pd

from stock_intelligence.brief.passages import previous_release
from stock_intelligence.config import EXPERIMENTS_DIR, PRESS_RELEASES_RAW_DIR
from stock_intelligence.extraction.earnings import EarningsFigures


def load_release(ticker: str, released: str | None = None, quarters_back: int = 0) -> dict:
    """The latest release with text, an earlier one, or the one published on ``released`` (YYYY-MM-DD, UTC)."""
    records = [json.loads(p.read_text()) for p in (PRESS_RELEASES_RAW_DIR / ticker).glob("*.json")]
    records = [r for r in records if r.get("text") and (released is None or r["accepted_at"][:10] == released)]
    if not records:
        raise SystemExit(f"No press release for {ticker}" + (f" on {released}" if released else ""))
    release = max(records, key=lambda r: r["accepted_at"])
    for _ in range(quarters_back):
        accession = previous_release(records, release["accession_number"])
        if accession is None:
            raise SystemExit(f"No press release for {ticker} {quarters_back} quarters back")
        release = next(r for r in records if r["accession_number"] == accession)
    return release


def saved_figures(run: str, accession_number: str) -> EarningsFigures:
    """Figures already extracted by scripts/evaluation/eval_extraction.py."""
    rows = pd.read_parquet(EXPERIMENTS_DIR / f"extraction_{run}.parquet")
    rows = rows[rows["accession_number"] == accession_number]
    if rows.empty:
        raise SystemExit(f"{accession_number} is not in extraction_{run}.parquet")
    values = {r.field: None if pd.isna(r.predicted) else r.predicted for r in rows.itertuples()}
    return EarningsFigures(period_end=rows["period_end_pred"].iloc[0], **values)
