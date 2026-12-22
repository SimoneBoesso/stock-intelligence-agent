"""Data behind the Streamlit demo: reads data/sample/briefs.json only (no API keys, no LLM calls)."""

from __future__ import annotations

import json
import re
from pathlib import Path

BRIEFS_FILE = Path(__file__).resolve().parents[1] / "data" / "sample" / "briefs.json"


def load_briefs(path: Path = BRIEFS_FILE) -> dict[str, dict]:
    """The saved briefs by ticker, made by scripts/tools/make_sample.py."""
    return {b["ticker"]: b for b in json.loads(path.read_text())}


def split_quote(text: str, quote: str) -> tuple[str, str, str]:
    """(before, quote, after), whatever the spaces and the case; ("text", "", "") if it is not there."""
    text = re.sub(r"\s+", " ", text).strip()
    match = re.search(r"\s+".join(re.escape(w) for w in quote.split()), text, re.IGNORECASE)
    return (text[: match.start()], match.group(), text[match.end() :]) if match else (text, "", "")


def weight(share: float | None) -> str:
    """How much of the change a reason explains. An amount equal to the whole change is usually the change itself."""
    if share is None or abs(share - 1) < 0.015:
        return ""
    if share > 1:
        return "More than the whole change: other causes went the other way. Some amounts are before tax."
    return f"About {share:.0%} of the change" if share >= 0.01 else "Less than 1% of the change"


def share_correct(claims: list[dict]) -> float:
    return sum(c["label"] == "good" for c in claims) / len(claims)
