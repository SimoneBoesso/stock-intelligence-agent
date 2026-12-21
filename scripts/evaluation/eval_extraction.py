"""Evaluate LLM extraction of quarterly figures from earnings press releases against SEC XBRL.

For every earnings 8-K (item 2.02) of the universe:
    1. the LLM reads the full press release and returns period_end, revenue, net_income, eps_diluted;
    2. the true quarter is the last one that ended ≤ 75 days before the release (from XBRL);
    3. each field is compared with the value the company tagged in its 10-Q/10-K.

Protocol (written before the first run): docs/extraction.md.
Output: data/processed/experiments/extraction_<name>.parquet, one row per (filing, field).
Resumable: filings already scored are skipped; failed ones are retried.

    python scripts/evaluation/eval_extraction.py --name v1
    LLM_MODEL=openai/gpt-oss-120b python scripts/evaluation/eval_extraction.py --name v1_120b
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from stock_intelligence.config import (
    EXPERIMENTS_DIR,
    PRESS_RELEASES_RAW_DIR,
    XBRL_RAW_DIR,
    load_universe,
    setup_logging,
)
from stock_intelligence.data.xbrl import facts_table, quarter_end_before, quarter_value
from stock_intelligence.evaluation.stats import wilson
from stock_intelligence.experiments.log import log_experiment, new_run_id
from stock_intelligence.extraction.earnings import FIELDS, STATUSES, extract_figures, field_status
from stock_intelligence.llm import call as llm_call
from stock_intelligence.llm.call import DailyLimitError

NOT_SCORED = ("no_truth", "not_in_text")  # nothing to compare: out of the accuracy
COLUMNS = ["ticker", "accession_number", "released", "field", "predicted", "truth", "concept", "method",
           "status", "status_v1", "period_end_true", "period_end_pred", "period_ok", "llm_model", "error", "scored_at"]


def cases(tickers: list[str]) -> list[dict]:
    """Press releases with text, oldest first."""
    out = []
    for ticker in tickers:
        for path in sorted((PRESS_RELEASES_RAW_DIR / ticker).glob("*.json")):
            rec = json.loads(path.read_text())
            if rec.get("text"):
                out.append(rec)
    return sorted(out, key=lambda r: (r["accepted_at"], r["ticker"]))


def truth_for(facts: pd.DataFrame, released: str) -> tuple[pd.Timestamp | None, dict]:
    period_end = quarter_end_before(facts, released[:10])
    if period_end is None:
        return None, {f: (None, "", "none") for f in FIELDS}
    return period_end, {f: quarter_value(facts, f, period_end) for f in FIELDS}


def score_case(rec: dict, facts: pd.DataFrame, company: str) -> list[dict]:
    period_end, truths = truth_for(facts, rec["accepted_at"])
    base = {"ticker": rec["ticker"], "accession_number": rec["accession_number"], "released": rec["accepted_at"],
            "period_end_true": period_end.date().isoformat() if period_end is not None else None,
            "llm_model": llm_call.MODEL_NAME, "scored_at": datetime.now(timezone.utc).isoformat()}
    try:
        figures = extract_figures(company, rec["text"])
        error = None
    except RuntimeError as e:  # invalid JSON twice: every field counts as missing
        figures, error = None, str(e)[:300]
    pred_end = figures.period_end.isoformat() if figures and figures.period_end else None
    rows = []
    for field in FIELDS:
        value, concept, method = truths[field]
        predicted = getattr(figures, field) if figures else None
        rows.append({**base, "field": field, "predicted": predicted, "truth": value, "concept": concept,
                     "method": method, "status": field_status(field, predicted, value, rec["text"]),
                     "status_v1": field_status(field, predicted, value),
                     "period_end_pred": pred_end, "period_ok": pred_end == base["period_end_true"],
                     "error": error})
    return rows


def rescore(rows: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Recompute the statuses of saved predictions: v1 rules in ``status_v1``, v2 in ``status``.

    Protocol v2 (docs/extraction.md §8) only changes the judgement, so it applies to
    predictions made before it, without new LLM calls.
    """
    texts = {r["accession_number"]: r["text"] for r in cases(tickers)}
    rows = rows.copy()
    truth = rows["truth"].astype(object).where(rows["truth"].notna(), None)
    pred = rows["predicted"].astype(object).where(rows["predicted"].notna(), None)
    rows["status_v1"] = [field_status(f, p, t) for f, p, t in zip(rows["field"], pred, truth)]
    rows["status"] = [field_status(f, p, t, texts.get(a)) for f, p, t, a
                      in zip(rows["field"], pred, truth, rows["accession_number"])]
    return rows


def run(args: argparse.Namespace, out_path: Path) -> pd.DataFrame:
    universe = load_universe()
    tickers = args.tickers.split(",") if args.tickers else list(universe["tickers"])
    names = universe.get("names", {})
    done = pd.read_parquet(out_path) if out_path.exists() else pd.DataFrame(columns=COLUMNS)
    if not done.empty:
        done = done[done["error"].isna()]  # retry the failed ones
    done_ids = set(done["accession_number"])
    todo = [r for r in cases(tickers) if r["accession_number"] not in done_ids]
    print(f"{len(done_ids)} press releases already scored, {len(todo)} to do")
    facts = {t: facts_table(json.loads((XBRL_RAW_DIR / f"{t}.json").read_text()))
             for t in tickers if (XBRL_RAW_DIR / f"{t}.json").exists()}

    new_rows: list[dict] = []
    try:
        for rec in todo:
            if args.max_calls is not None and llm_call.requests_sent + 2 > args.max_calls:
                print(f"CALL CAP reached ({llm_call.requests_sent} requests): saving; rerun to continue.")
                break
            if rec["ticker"] not in facts:
                print(f"SKIP {rec['ticker']}: no XBRL file (run download_earnings_sources.py)")
                continue
            rows = score_case(rec, facts[rec["ticker"]], names.get(rec["ticker"], rec["ticker"]))
            new_rows.extend(rows)
            statuses = " ".join(f"{r['field']}={r['status']}" for r in rows)
            print(f"{rec['accepted_at'][:10]} {rec['ticker']:6s} {statuses}")
            time.sleep(args.sleep)
    except DailyLimitError as e:
        print(f"QUOTA: {e}. Saving what is done; rerun later.")
    out = pd.concat([done, pd.DataFrame(new_rows, columns=COLUMNS)], ignore_index=True) if new_rows else done
    if not out.empty:
        out = rescore(out, tickers)  # one judgement for old and new rows
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    return out


def report(rows: pd.DataFrame) -> dict[str, float]:
    if rows.empty:
        print("Nothing scored yet.")
        return {}
    n_releases = rows["accession_number"].nunique()
    print(f"\n{n_releases} press releases, {rows['ticker'].nunique()} companies, model {rows['llm_model'].iloc[0]}")
    print("Protocol v2: fields whose true value is not in the press release are left out (not_in_text).")
    results: dict[str, float] = {}
    print(f"\n{'field':12s} {'n':>4s} {'accuracy':>9s} {'95% CI':>15s}  " + " ".join(f"{s:>11s}" for s in STATUSES))
    for field in FIELDS:
        g = rows[rows["field"] == field]
        scored = g[~g["status"].isin(NOT_SCORED)]
        n, ok = len(scored), int((scored["status"] == "correct").sum())
        lo, hi = wilson(ok, n) if n else (float("nan"), float("nan"))
        counts = g["status"].value_counts()
        print(f"{field:12s} {n:4d} {ok / n if n else float('nan'):9.1%} [{lo:5.1%}, {hi:5.1%}]  "
              + " ".join(f"{int(counts.get(s, 0)):11d}" for s in STATUSES))
        results[f"{field}_accuracy"] = ok / n if n else float("nan")
        if "status_v1" in g.columns:
            v1 = g[g["status_v1"] != "no_truth"]
            v1_acc = (v1["status_v1"] == "correct").mean() if len(v1) else float("nan")
            print(f"{'':12s} {len(v1):4d} {v1_acc:9.1%}  (protocol v1: every field with a true value)")
            results[f"{field}_accuracy_v1"] = float(v1_acc)
    per_release = rows.drop_duplicates("accession_number")
    period_ok = per_release["period_ok"].mean()
    print(f"\nperiod_end correct: {period_ok:.1%} of {n_releases}")
    results["period_end_accuracy"] = float(period_ok)
    scored = rows[~rows["status"].isin(NOT_SCORED)]
    all_ok = scored.groupby("accession_number")["status"].apply(lambda s: (s == "correct").all())
    print(f"releases with every verifiable field correct: {all_ok.mean():.1%} of {len(all_ok)}")
    results["release_all_correct"] = float(all_ok.mean())

    print("\nAccuracy by company (verifiable fields):")
    print(scored.groupby("ticker")["status"].apply(lambda s: (s == "correct").mean()).round(2).to_string())
    errors = scored[scored["status"] != "correct"]
    if not errors.empty:
        print(f"\nErrors to inspect ({len(errors)}):")
        cols = ["released", "ticker", "field", "status", "predicted", "truth", "concept", "method"]
        print(errors[cols].assign(released=errors["released"].str[:10]).to_string(index=False))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM extraction from earnings press releases vs SEC XBRL")
    parser.add_argument("--name", required=True, help="Run name; output extraction_<name>.parquet")
    parser.add_argument("--tickers", default=None, help="Comma-separated (default: full universe)")
    parser.add_argument("--max-calls", type=int, default=None)
    parser.add_argument("--sleep", type=float, default=0.5)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    setup_logging("eval_extraction")
    out_path = EXPERIMENTS_DIR / f"extraction_{args.name}.parquet"
    if args.score_only:
        tickers = args.tickers.split(",") if args.tickers else list(load_universe()["tickers"])
        rows = rescore(pd.read_parquet(out_path), tickers)
        rows.to_parquet(out_path, index=False)
    else:
        rows = run(args, out_path)
    results = report(rows)
    if results and not args.score_only:
        log_experiment(run_id=new_run_id(), kind="eval_extraction", n=int(rows["accession_number"].nunique()),
                       metrics=results, sample_path=str(out_path), preds_path=str(out_path),
                       notes=f"{args.name}: earnings press releases vs XBRL",
                       extra={"llm_model": llm_call.MODEL_NAME})


if __name__ == "__main__":
    main()
