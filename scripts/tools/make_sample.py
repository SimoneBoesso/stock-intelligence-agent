"""Build data/sample/briefs.json, the briefs shown by the demo, from a run of eval_briefs.py and its labels.

    python scripts/tools/make_sample.py q2
"""

from __future__ import annotations

import json
import re
import sys

import pandas as pd

from stock_intelligence.config import PROCESSED_DIR, SAMPLE_DIR

FIGURE = re.compile(r"^\| (Revenue|Net income|Diluted EPS) \| (.*?) \| (.*?) \| (.*?) \|$", re.MULTILINE)


def demo_brief(brief: dict, labels: dict[str, str]) -> dict:
    """What the demo shows of a brief: the figures of the card, the reasons, only the passages they cite."""
    company, quarter_end = re.match(r"# (.*): quarter ended (.*)", brief["card"]).groups()
    figures = [{"name": name, "value": value.split(" ⚠")[0], "year_before": before, "change": change,
                "verified": "⚠" not in value}
               for name, value, before, change in FIGURE.findall(brief["card"])]
    claims = [{**{k: c[k] for k in ("figure", "claim", "quote", "effect_share", "problem", "verdict", "accepted")},
               "label": labels[f"{brief['ticker']}#{i}"],
               "source": {k: brief["passages"][c["passage"] - 1][k] for k in ("form", "text", "url")}}
              for i, c in enumerate(brief["claims"])]
    return {"company": company, "quarter_end": quarter_end, "figures": figures, "claims": claims,
            **{k: brief[k] for k in ("ticker", "released", "version", "writer", "judge")}}


def make_sample(run: str) -> None:
    folder = PROCESSED_DIR / "briefs" / run
    labels = pd.read_csv(folder / "labels.csv").set_index("key")["label"].to_dict()
    briefs = [demo_brief(json.loads(p.read_text()), labels) for p in sorted(folder.glob("*.json"))]
    path = SAMPLE_DIR / "briefs.json"
    path.write_text(json.dumps(briefs, indent=1, ensure_ascii=False))
    print(f"{len(briefs)} briefs  {path.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    make_sample(sys.argv[1])
