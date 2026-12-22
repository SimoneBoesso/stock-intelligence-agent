"""An analysis as JSON: what the dashboard shows and what is saved, with every source it cites."""

from __future__ import annotations

import json
import math
from pathlib import Path

from stock_intelligence.config import PROCESSED_DIR

ANALYSES_DIR = PROCESSED_DIR / "analyses"


def _clean(value):
    """NaN and numpy scalars are not JSON."""
    if hasattr(value, "item") and not isinstance(value, (list, dict)):  # numpy bool_, float64, int64
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value


def to_dict(state: dict) -> dict:
    f = state["fundamentals"]
    verdict = state["verdict"]
    table = f.table.reset_index()
    table["year_end"] = table["year_end"].dt.date.astype(str)
    return _clean({
        "ticker": state["ticker"], "company": state["company"], "finished_at": state.get("finished_at"),
        "models": state.get("models", {}),
        "rating": state["rating"], "conflict": state.get("conflict"),
        "verdict_problems": state.get("verdict_problems", []),
        "allowed": state["allowed"], "limits": state["limits"],
        "verdict": verdict.model_dump(),
        "fundamentals": {"kind": f.kind, "industry": f.industry, "warnings": f.warnings,
                         "metrics": [m.as_dict() for m in f.metrics], "valuation": f.valuation.as_dict(),
                         "table": table.to_dict(orient="records")},
        "quality": state["quality"].model_dump() if state.get("quality") else None,
        "news": state["news"].model_dump() if state.get("news") else None,
        "claims": {
            "kept": [c.model_dump() for c in state["quality_checked"].kept + state["news_checked"].kept],
            "rejected": [{**c.model_dump(), "problem": p}
                         for c, p in state["quality_checked"].rejected + state["news_checked"].rejected],
        },
        "bull": [p.model_dump() for p in state["bull_points"]],
        "bear": [p.model_dump() for p in state["bear_points"]],
        "rejected_points": [{"side": side, **p.model_dump(), "problem": problem}
                            for side, p, problem in state["rejected_points"]],
        "sources": {"filings": state["filings"].cited if state.get("filings") else {},
                    "web": state["web"].cited if state.get("web") else {}},
        "dossier": state["dossier"],
        "trace": state["trace"],
    })


def save(result: dict, folder: Path = ANALYSES_DIR) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{result['ticker']}.json"
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    return path
