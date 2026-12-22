"""Write the brief of an earnings release: the card, plus why the figures changed (version A).

    python scripts/tools/earnings_brief.py --ticker MSFT --from-run v1       # 1 LLM call
    python scripts/tools/earnings_brief.py --ticker MSFT --from-run v1 --dry-run   # searches only, no LLM

Every run is saved in data/processed/briefs/ with the passages the LLM read.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

from sentence_transformers import SentenceTransformer

from stock_intelligence.brief.card import build_card, render
from stock_intelligence.brief.explain import check_claim, effect_share, explain, fixed_passages, render_explanation
from stock_intelligence.brief.passages import PassageSearch, previous_release, quarter_records
from stock_intelligence.brief.sources import load_release, saved_figures
from stock_intelligence.config import (
    EMBED_MODEL,
    FILINGS_TEXT_RAW_DIR,
    PROCESSED_DIR,
    XBRL_RAW_DIR,
    load_universe,
    setup_logging,
)
from stock_intelligence.data.xbrl import facts_table
from stock_intelligence.extraction.earnings import extract_figures
from stock_intelligence.llm.call import MODEL_NAME

BRIEFS_DIR = PROCESSED_DIR / "briefs"
VERSION = "A5"  # what changed from A1: docs/earnings_agent_plan.md, section 8


def main() -> None:
    parser = argparse.ArgumentParser(description="Brief of a quarterly earnings release, version A")
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--released", default=None, help="Release date YYYY-MM-DD (default: latest)")
    parser.add_argument("--from-run", default=None, help="Reuse the figures of extraction_<run>.parquet")
    parser.add_argument("--dry-run", action="store_true", help="Show the passages, do not call the LLM")
    args = parser.parse_args()

    setup_logging("earnings_brief")
    company = load_universe().get("names", {}).get(args.ticker, args.ticker)
    release = load_release(args.ticker, args.released)
    accession = release["accession_number"]
    facts = facts_table(json.loads((XBRL_RAW_DIR / f"{args.ticker}.json").read_text()))
    records = [json.loads(p.read_text()) for p in (FILINGS_TEXT_RAW_DIR / args.ticker).glob("*.json")]

    model = SentenceTransformer(EMBED_MODEL)
    before = previous_release(records, accession)
    current = PassageSearch(quarter_records(records, accession), model)
    previous = PassageSearch(quarter_records(records, before), model) if before else None
    figures = (saved_figures(args.from_run, accession) if args.from_run
               else extract_figures(company, release["text"]))
    lines = build_card(figures, release["text"], facts, release["accepted_at"])
    card = render(company, figures, release["accepted_at"], lines)
    passages = fixed_passages(lines, current, previous)
    if args.dry_run:
        for i, row in enumerate(passages.itertuples(), start=1):
            print(f"\n[{i}] search {row.search}: {row.text[:400]}")
        return

    result = explain(card, passages)
    print(card + "\n\n" + render_explanation(result, passages, card, lines))

    now = datetime.now(timezone.utc)
    BRIEFS_DIR.mkdir(parents=True, exist_ok=True)
    path = BRIEFS_DIR / f"{VERSION}_{args.ticker}_{release['accepted_at'][:10]}_{now:%Y%m%dT%H%M%S}.json"
    path.write_text(json.dumps({
        "version": VERSION, "ticker": args.ticker, "accession_number": accession, "llm_model": MODEL_NAME,
        "created_at": now.isoformat(), "card": card, "not_found": result.not_found,
        "claims": [{**c.model_dump(), "problem": check_claim(c, passages, card),
                    "effect_share": effect_share(c, lines)} for c in result.claims],
        "passages": passages[["search", "text", "url", "form", "section"]].to_dict("records"),
    }, indent=1, ensure_ascii=False))
    print(f"\nSaved in {path}")


if __name__ == "__main__":
    main()
