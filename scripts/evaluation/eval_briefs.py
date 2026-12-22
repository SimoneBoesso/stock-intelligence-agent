"""Write one brief per company and measure how many of its reasons are correct, before and after the checks.

    python scripts/evaluation/eval_briefs.py --name q2 --quarters-back 1 --from-run v1

Output: data/processed/briefs/<name>/<ticker>.json. Resumable: companies already done are skipped.
Labels: data/processed/briefs/<name>/labels.csv (key = <ticker>#<position>, label = good/bad, labeler).
Protocol and results: docs/earnings_agent_plan.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sentence_transformers import SentenceTransformer

from stock_intelligence.brief.sources import load_release, saved_figures
from stock_intelligence.brief.write import write_brief
from stock_intelligence.config import EMBED_MODEL, PROCESSED_DIR, load_universe, setup_logging
from stock_intelligence.evaluation.stats import wilson
from stock_intelligence.llm.call import DailyLimitError


def write_all(folder: Path, tickers: list[str], quarters_back: int, from_run: str | None) -> None:
    names = load_universe()["names"]
    embedder = SentenceTransformer(EMBED_MODEL)
    folder.mkdir(parents=True, exist_ok=True)
    for ticker in tickers:
        path = folder / f"{ticker}.json"
        if path.exists():
            continue
        try:
            release = load_release(ticker, quarters_back=quarters_back)
            figures = saved_figures(from_run, release["accession_number"]) if from_run else None
            brief = write_brief(names.get(ticker, ticker), release, embedder, figures)
        except DailyLimitError as e:
            print(f"QUOTA: {e}. Rerun later: what is done is kept.")
            return
        except (Exception, SystemExit) as e:  # one company must not stop the others
            print(f"FAIL {ticker}: {type(e).__name__} {e}")
            continue
        path.write_text(json.dumps(brief, indent=1, ensure_ascii=False))
        accepted = sum(c["accepted"] for c in brief["claims"])
        print(f"OK {ticker:6s} {brief['released']}: {accepted} of {len(brief['claims'])} reasons accepted")


def load_claims(folder: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(folder.glob("*.json")):
        brief = json.loads(path.read_text())
        rows += [{"key": f"{path.stem}#{i}", "ticker": path.stem, **c} for i, c in enumerate(brief["claims"])]
    return pd.DataFrame(rows)


def score(claims: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Share of correct reasons with no checks, with the code alone, and with code and judge."""
    merged = claims.merge(labels.dropna(subset=["label"]), on="key")
    good = merged["label"] == "good"
    rows = []
    for name, shown in (("no checks", good | ~good), ("code", merged["problem"].isna()),
                        ("code and judge", merged["accepted"])):
        n, ok = int(shown.sum()), int((shown & good).sum())
        low, high = wilson(ok, n)
        rows.append({"checks": name, "shown": n, "correct": ok, "share": ok / n if n else float("nan"),
                     "low": low, "high": high, "correct_rejected": int((~shown & good).sum())})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the earnings briefs")
    parser.add_argument("--name", required=True, help="Folder of the run, in data/processed/briefs/")
    parser.add_argument("--tickers", default=None, help="Comma-separated (default: full universe)")
    parser.add_argument("--quarters-back", type=int, default=0, help="0 = latest release, 1 = the one before")
    parser.add_argument("--from-run", default=None, help="Reuse the figures of extraction_<run>.parquet")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    setup_logging("eval_briefs")
    folder = PROCESSED_DIR / "briefs" / args.name
    if not args.score_only:
        tickers = args.tickers.split(",") if args.tickers else load_universe()["tickers"]
        write_all(folder, tickers, args.quarters_back, args.from_run)

    claims = load_claims(folder)
    if claims.empty:
        raise SystemExit(f"No briefs in {folder}")
    print(f"\n{claims['ticker'].nunique()} companies, {len(claims)} reasons: "
          f"{claims['problem'].notna().sum()} rejected by the code, "
          f"{(claims['problem'].isna() & ~claims['accepted']).sum()} by the judge, {claims['accepted'].sum()} shown")
    if (folder / "labels.csv").exists():
        print("\n" + score(claims, pd.read_csv(folder / "labels.csv")).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
