"""Run the judge on the saved briefs and compare it with labels.

    LLM_MODEL=openai/gpt-oss-120b python scripts/evaluation/judge_briefs.py --name j2    # one call per claim
    python scripts/evaluation/judge_briefs.py --name j2 --score-only                     # no calls

Verdicts:  data/processed/briefs/judge_<name>.csv   (resumable: claims already judged are skipped)
Labels:    data/processed/briefs/claim_labels.csv   (key, label = good/bad, labeler)
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from stock_intelligence.brief.judge import ACCEPTED, UNREADABLE, judge_claim
from stock_intelligence.config import PROCESSED_DIR, setup_logging
from stock_intelligence.llm.call import MODEL_NAME, DailyLimitError

BRIEFS_DIR = PROCESSED_DIR / "briefs"
LABELS_FILE = BRIEFS_DIR / "claim_labels.csv"
COLUMNS = ["key", "version", "ticker", "writer", "figure", "claim", "code_problem", "verdict", "reason", "judge"]


def saved_claims(versions: set[str]) -> list[dict]:
    """Every claim of the saved briefs of these versions, with its card and passage. key = <file name>#<position>."""
    out = []
    for path in sorted(BRIEFS_DIR.glob("*.json")):
        brief = json.loads(path.read_text())
        if brief["version"] not in versions:
            continue
        for i, claim in enumerate(brief["claims"]):
            n = claim["passage"]
            passage = brief["passages"][n - 1]["text"] if 1 <= n <= len(brief["passages"]) else ""
            out.append({"key": f"{path.stem}#{i}", "version": brief["version"], "ticker": brief["ticker"],
                        "writer": brief["llm_model"], "card": brief["card"], "passage_text": passage, **claim})
    return out


def score(verdicts: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Per labeler: errors the judge finds (recall), false alarms, and the same for the code check alone."""
    merged = verdicts.merge(labels, on="key")
    rows = []
    for labeler, g in merged.groupby("labeler"):
        bad = g["label"] == "bad"
        code = g["code_problem"].fillna("").astype(str).str.len() > 0
        for name, flagged in (("code only", code), ("judge", g["verdict"] != ACCEPTED),
                              ("code or judge", code | (g["verdict"] != ACCEPTED))):
            rows.append({"labeler": labeler, "check": name, "claims": len(g), "bad": int(bad.sum()),
                         "bad_found": int((flagged & bad).sum()), "recall": (flagged & bad).sum() / max(bad.sum(), 1),
                         "good_rejected": int((flagged & ~bad).sum()),
                         "bad_share_after": (bad & ~flagged).sum() / max((~flagged).sum(), 1)})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Judge the claims of the saved briefs")
    parser.add_argument("--name", required=True, help="Output judge_<name>.csv")
    parser.add_argument("--versions", default="A5", help="Brief versions to judge")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    setup_logging("judge_briefs")
    path = BRIEFS_DIR / f"judge_{args.name}.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=COLUMNS)
    if not args.score_only:
        if not done.empty and set(done["judge"]) != {MODEL_NAME}:
            raise SystemExit(f"{path.name} was made with {set(done['judge'])}, not {MODEL_NAME}: use another --name")
        rows = done.to_dict("records")
        todo = [c for c in saved_claims(set(args.versions.split(","))) if c["key"] not in set(done["key"])]
        print(f"{len(done)} claims already judged, {len(todo)} to do with {MODEL_NAME}")
        try:
            for c in todo:
                verdict = judge_claim(c["card"], c, c["passage_text"])
                rows.append({**{k: c[k] for k in COLUMNS[:6]}, "code_problem": c["problem"], "judge": MODEL_NAME,
                             "verdict": verdict.verdict if verdict else UNREADABLE,
                             "reason": verdict.source_is_about if verdict else ""})
                print(f"{rows[-1]['verdict']:16s} {c['ticker']:5s} {c['claim'][:90]}")
        except DailyLimitError as e:
            print(f"QUOTA: {e}. Saving what is done; rerun later.")
        done = pd.DataFrame(rows, columns=COLUMNS)
        done.to_csv(path, index=False)
    if LABELS_FILE.exists() and not done.empty:
        labels = pd.read_csv(LABELS_FILE).dropna(subset=["label"])
        print("\n" + score(done, labels).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
