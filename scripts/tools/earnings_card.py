"""Print the card of a quarterly earnings release: key figures, source lines, change on a year before.

    python scripts/tools/earnings_card.py --ticker MSFT                  # latest release, 1 LLM call
    python scripts/tools/earnings_card.py --ticker MSFT --from-run v1    # saved extraction, no LLM call
    python scripts/tools/earnings_card.py --ticker MSFT --released 2026-04-29

Needs the files of scripts/pipeline/download_earnings_sources.py.
"""

from __future__ import annotations

import argparse
import json

from stock_intelligence.brief.card import build_card, render
from stock_intelligence.brief.sources import load_release, saved_figures
from stock_intelligence.config import XBRL_RAW_DIR, load_universe
from stock_intelligence.data.xbrl import facts_table
from stock_intelligence.extraction.earnings import extract_figures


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
