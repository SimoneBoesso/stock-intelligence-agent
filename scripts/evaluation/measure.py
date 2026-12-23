"""Phase 8: the measurements fixed in advance in docs/buffett_plan.md, section 10.

    python scripts/evaluation/measure.py run --runs 3 [--tickers MSFT,JPM]   # analyses, data frozen
    python scripts/evaluation/measure.py report                               # the numbers
    ... --folder candidates   # the cheaper companies of measurement 7, in their own folder and summary

``run`` saves every analysis in data/processed/runs/<ticker>/run<n>.json (not committed: it holds the
text of web pages). ``report`` writes data/sample/evaluation/summary.json (committed) and prints it.

- Citations: share of claims and debate points with a valid source, before the check in code.
- Stability: across the runs of a company, does the rating change? the quality? the moat?
- Judge's limits: how often the judge proposed a rating the numbers forbid (code then lowered it).
- Rule baseline (added after the first results): the rating against "buy if allowed, otherwise wait".
- Common sense: ratings of the companies Berkshire owns or owned (AAPL, V, MA, CVX) against the others.
  Not a proof of anything; the plan says so.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

from stock_intelligence.config import BASE_DIR, PROCESSED_DIR, SAMPLE_DIR, load_universe, setup_logging

logger = logging.getLogger(__name__)
RUNS_DIR = PROCESSED_DIR / "runs"
SUMMARY = SAMPLE_DIR / "evaluation" / "summary.json"
BERKSHIRE = {"AAPL", "V", "MA", "CVX"}  # in the 2025-2026 13F filings or held for years before


def run(tickers: list[str], runs: int) -> None:
    from stock_intelligence.orchestrator.graph import make_graph, run_analysis
    from stock_intelligence.orchestrator.result import to_dict

    graph = make_graph()
    for n in range(1, runs + 1):  # one round over all companies, then the next: a slow API hits all alike
        for ticker in tickers:
            path = RUNS_DIR / ticker / f"run{n}.json"
            if path.exists():
                continue
            try:
                result = to_dict(run_analysis(ticker, update_data=False, graph=graph))
            except Exception as e:  # noqa: BLE001 - a failed run is counted, not fatal
                logger.exception("FAIL %s run %d", ticker, n)
                result = {"ticker": ticker, "failed": f"{type(e).__name__}: {e}"[:300]}
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result, indent=1, ensure_ascii=False))
            print(f"{ticker} run {n}: {result.get('rating', 'FAILED')}", flush=True)


def load_runs() -> dict[str, list[dict]]:
    return {d.name: [json.loads(p.read_text()) for p in sorted(d.glob("run*.json"))]
            for d in sorted(RUNS_DIR.iterdir()) if d.is_dir()}


def share(part: int, whole: int) -> float | None:
    return round(part / whole, 3) if whole else None


def recheck(every: list[dict]) -> dict:
    """The claims of the saved runs checked again with today's code (the check is code: no LLM call).

    The runs were made before quotes with an ellipsis were accepted; this gives the rate with the fix.
    """
    from stock_intelligence.rag import quotes

    valid, total, why = Counter(), Counter(), Counter()
    for r in every:
        sources = {**r["sources"]["filings"], **r["sources"]["web"]}
        for claim in r["claims"]["kept"]:
            valid[claim["source"][0]] += 1
            total[claim["source"][0]] += 1
        for claim in r["claims"]["rejected"]:
            kind = claim["source"][0]
            total[kind] += 1
            source = sources.get(claim["source"].strip("[] "))
            text = None if source is None else source.get("content" if kind == "W" else "text")
            if text is None:
                why["source not retrieved"] += 1
                continue
            _, quote = quotes.find_quote(claim["quote"], [text], hint=0)
            problem = quotes.check_claim(claim["text"], quote, text)
            if problem:
                why[problem.split(":")[0]] += 1
            else:
                valid[kind] += 1
    return {"claims_valid_before_check": share(sum(valid.values()), sum(total.values())),
            "by_source": {k: share(valid[k], total[k]) for k in sorted(total)},
            "why_rejected": dict(why.most_common())}


def report() -> dict:
    runs = load_runs()
    done = {t: [r for r in rs if "failed" not in r] for t, rs in runs.items()}
    every = [r for rs in done.values() for r in rs]
    failed = sum(len(rs) - len(done[t]) for t, rs in runs.items())
    node_errors = Counter(s["step"] for r in every for s in r["trace"] if s.get("error"))

    kept = sum(len(r["claims"]["kept"]) for r in every)
    rejected = [c for r in every for c in r["claims"]["rejected"]]
    why = Counter(c["problem"].split(":")[0] if not c["problem"].startswith(("F", "W")) else "source not retrieved"
                  for c in rejected)
    by_kind = {kind: {"kept": sum(c["source"].startswith(kind) for r in every for c in r["claims"]["kept"]),
                      "rejected": sum(c["source"].startswith(kind) for c in rejected)} for kind in ("F", "W")}
    points_kept = sum(len(r["bull"]) + len(r["bear"]) for r in every)
    points_rejected = sum(len(r["rejected_points"]) for r in every)

    stability = {}
    for ticker, rs in done.items():
        stability[ticker] = {
            "ratings": [r["rating"] for r in rs],
            "judge_proposed": [r["verdict"]["rating"] for r in rs],
            "quality": [r["verdict"]["quality"] for r in rs],
            "moat": [(r.get("quality") or {}).get("moat") for r in rs],
        }
    complete = {t: s for t, s in stability.items() if len(s["ratings"]) >= 2}

    def stable(key: str) -> int:
        return sum(len(set(s[key])) == 1 for s in complete.values())

    conflicts = [(r["ticker"], r["verdict"]["rating"], r["rating"]) for r in every if r.get("conflict")]
    with_problems = sum(bool(r.get("verdict_problems")) for r in every)

    def tally(group: set[str], inside: bool) -> dict:
        return dict(Counter(r["rating"] for r in every if (r["ticker"] in group) == inside))

    # Added after the first results (not fixed in advance): do the agents change the rating at all?
    rule = [("buy" if "buy" in r["allowed"] else "wait", r["rating"], r["ticker"]) for r in every]
    baseline = {"rule": "buy if the code's limits allow it, otherwise wait",
                "same_rating": sum(a == b for a, b, _ in rule), "of_runs": len(rule),
                "different": [{"ticker": t, "rule": a, "agents": b} for a, b, t in rule if a != b],
                "runs_where_buy_was_allowed": sum("buy" in r["allowed"] for r in every)}

    summary = {
        "runs": len(every), "failed_runs": failed, "companies": len(done),
        "node_errors": dict(node_errors),
        "citations": {
            "claims_total": kept + len(rejected), "claims_valid_before_check": share(kept, kept + len(rejected)),
            "by_source": {k: {**v, "valid": share(v["kept"], v["kept"] + v["rejected"])} for k, v in by_kind.items()},
            "why_rejected": dict(why.most_common()),
            "points_total": points_kept + points_rejected,
            "points_valid_before_check": share(points_kept, points_kept + points_rejected),
            "valid_after_check": 1.0,
            "with_ellipsis_fix": recheck(every),
        },
        "stability": {
            "companies_with_all_runs": len(complete),
            "same_rating": stable("ratings"), "same_judge_proposal": stable("judge_proposed"),
            "same_quality": stable("quality"), "same_moat": stable("moat"),
            "per_company": stability,
        },
        "judge_limits": {"violations": len(conflicts), "of_runs": len(every), "cases": conflicts,
                         "runs_with_unchecked_numbers_in_reasons": with_problems},
        "rule_baseline": baseline,
        "common_sense": {"berkshire": tally(BERKSHIRE, True), "others": tally(BERKSHIRE, False)},
    }
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(summary, indent=1))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["run", "report"])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--tickers", default="")
    parser.add_argument("--folder", default="runs", help="Under data/processed: runs (the 20), candidates")
    args = parser.parse_args()
    setup_logging("measure")
    global RUNS_DIR, SUMMARY
    RUNS_DIR = PROCESSED_DIR / args.folder
    if args.folder != "runs":  # never overwrite the summary of the 20
        SUMMARY = SUMMARY.with_name(f"summary_{args.folder}.json")
    load_dotenv(Path(BASE_DIR) / ".env")
    if args.command == "run":
        run([t for t in args.tickers.split(",") if t] or load_universe()["tickers"], args.runs)
    else:
        print(json.dumps({k: v for k, v in report().items()}, indent=1)[:6000])


if __name__ == "__main__":
    main()
