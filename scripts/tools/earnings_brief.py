"""Write the brief of an earnings release: key figures, why they changed, and the source of every reason.

    python scripts/tools/earnings_brief.py --ticker MSFT
    python scripts/tools/earnings_brief.py --ticker MSFT --released 2026-04-29 --from-run v1   # saved figures

Needs the files of scripts/pipeline/download_filings.py and download_earnings_sources.py.
About 8 LLM calls: figures, reasons, then one check per reason.
"""

from __future__ import annotations

import argparse

from sentence_transformers import SentenceTransformer

from stock_intelligence.brief.sources import load_release, saved_figures
from stock_intelligence.brief.write import render_brief, write_brief
from stock_intelligence.config import EMBED_MODEL, load_universe, setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Brief of a quarterly earnings release")
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--released", default=None, help="Release date YYYY-MM-DD (default: latest)")
    parser.add_argument("--from-run", default=None, help="Reuse the figures of extraction_<run>.parquet")
    args = parser.parse_args()

    setup_logging("earnings_brief")
    company = load_universe()["names"].get(args.ticker, args.ticker)
    release = load_release(args.ticker, args.released)
    figures = saved_figures(args.from_run, release["accession_number"]) if args.from_run else None
    print(render_brief(write_brief(company, release, SentenceTransformer(EMBED_MODEL), figures)))


if __name__ == "__main__":
    main()
