"""Print the card of a quarterly earnings release: key figures, source lines, change on a year before.

    python scripts/tools/earnings_card.py --ticker MSFT                  # latest release, 1 LLM call
    python scripts/tools/earnings_card.py --ticker MSFT --from-run v1    # saved extraction, no LLM call
    python scripts/tools/earnings_card.py --ticker MSFT --released 2026-04-29

Needs the files of scripts/pipeline/download_earnings_sources.py.
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from stock_intelligence.brief.card import build_card, render
from stock_intelligence.config import EXPERIMENTS_DIR, PRESS_RELEASES_RAW_DIR, XBRL_RAW_DIR, load_universe
from stock_intelligence.data.xbrl import facts_table
from stock_intelligence.extraction.earnings import EarningsFigures, extract_figures


def load_release(ticker: str, released: str | None) -> dict:
    """The latest release with text, or the one published on ``released`` (YYYY-MM-DD, UTC)."""
    records = [json.loads(p.read_text()) for p in (PRESS_RELEASES_RAW_DIR / ticker).glob("*.json")]
    records = [r for r in records if r.get("text") and (released is None or r["accepted_at"][:10] == released)]
    if not records:
        raise SystemExit(f"No press release for {ticker}" + (f" on {released}" if released else ""))
    return max(records, key=lambda r: r["accepted_at"])


def saved_figures(run: str, accession_number: str) -> EarningsFigures:
    """Figures already extracted by scripts/evaluation/eval_extraction.py."""
    rows = pd.read_parquet(EXPERIMENTS_DIR / f"extraction_{run}.parquet")
    rows = rows[rows["accession_number"] == accession_number]
    if rows.empty:
        raise SystemExit(f"{accession_number} is not in extraction_{run}.parquet")
    values = {r.field: None if pd.isna(r.predicted) else r.predicted for r in rows.itertuples()}
    return EarningsFigures(period_end=rows["period_end_pred"].iloc[0], **values)


def main() -> None:
    parser = argparse.ArgumentParser(description="Card of a quarterly earnings release")
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--released", default=None, help="Release date YYYY-MM-DD (default: latest)")
    parser.add_argument("--from-run", default=None, help="Reuse extraction_<run>.parquet instead of calling the LLM")
    args = parser.parse_args()

    company = load_universe().get("names", {}).get(args.ticker, args.ticker)
    release = load_release(args.ticker, args.released)
    facts = facts_table(json.loads((XBRL_RAW_DIR / f"{args.ticker}.json").read_text()))
    if args.from_run:
        figures = saved_figures(args.from_run, release["accession_number"])
    else:
        figures = extract_figures(company, release["text"])
    lines = build_card(figures, release["text"], facts, release["accepted_at"])
    print(render(company, figures, release["accepted_at"], lines))


if __name__ == "__main__":
    main()
