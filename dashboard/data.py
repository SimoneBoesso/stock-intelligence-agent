"""Data behind the dashboard: saved analyses (JSON) and the series of the charts.

Only pandas: the online demo runs without the project's package, API keys or downloads.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT / "data" / "sample" / "analyses"  # committed: the online demo
LOCAL_DIR = ROOT / "data" / "processed" / "analyses"  # analyses run on this machine (not committed)
UNIVERSE = ROOT / "config" / "universe.yaml"

RATINGS = {  # label, icon, status color (never the only carrier: label and icon go with it)
    "buy": ("Buy", "✅", "#0aac23"),
    "wait": ("Wait for a better price", "⏳", "#c98a00"),
    "avoid": ("Avoid", "⛔", "#dc3c3d"),
    "outside_circle": ("Outside the circle of competence", "❔", "#666666"),
}
ID = re.compile(r"\b([MVFW]\d+)\b")


def load_analyses(*folders: Path) -> dict[str, dict]:
    """The latest analysis of each ticker found in the folders (by ``finished_at``)."""
    folders = folders or (SAMPLE_DIR, LOCAL_DIR)
    found: dict[str, dict] = {}
    for folder in folders:
        for path in sorted(folder.glob("*.json")) if folder.exists() else []:
            result = json.loads(path.read_text())
            result["origin"] = "this machine" if folder == LOCAL_DIR else "demo"
            old = found.get(result["ticker"])
            if old is None or (result.get("finished_at") or "") > (old.get("finished_at") or ""):
                found[result["ticker"]] = result
    return found


def companies() -> dict[str, str]:
    """Ticker -> name, from config/universe.yaml (read without yaml: two simple blocks)."""
    names, in_names = {}, False
    for line in UNIVERSE.read_text().splitlines():
        if line.startswith("names:"):
            in_names = True
        elif in_names and re.match(r"^\s+[\w-]+:", line):
            ticker, name = line.strip().split(":", 1)
            names[ticker] = name.strip()
        elif in_names and line and not line.startswith(" "):
            in_names = False
    return names


def yearly(result: dict) -> pd.DataFrame:
    """The series of the charts, one row per fiscal year (fractions for ratios, USD billions for amounts)."""
    table = pd.DataFrame(result["fundamentals"]["table"])
    if table.empty:
        return table
    table["year"] = pd.to_datetime(table["year_end"]).dt.year
    equity = table["equity"]
    average = ((equity + equity.shift(1)) / 2).fillna(equity)
    out = pd.DataFrame({"year": table["year"]})
    negative = (equity <= 0) | (equity.shift(1) <= 0)  # buybacks: ROE means nothing there
    out["Return on equity"] = (table["net_income"] / average).mask(negative)
    out["Operating margin"] = table["operating_income"] / table["revenue"]
    out["Owner earnings ($B)"] = (table["operating_cash_flow"] - table["capex"]) / 1e9
    out["Debt ($B)"] = table["debt"] / 1e9
    out["Net income ($B)"] = table["net_income"] / 1e9
    out["Book value ($B)"] = equity / 1e9
    return out


def facts(result: dict) -> dict[str, dict]:
    """Every citable fact of an analysis by id: {"kind", "title", "text", "url", "quote"}."""
    out: dict[str, dict] = {}
    f = result["fundamentals"]
    for m in f["metrics"]:
        out[m["id"]] = {"kind": "metric", "title": m["name"], "text": metric_text(m), "url": None, "quote": None}
    v = f["valuation"]
    valuation = [("Intrinsic value, base scenario", v["base"], "USD"),
                 ("Intrinsic value, prudent scenario", v["prudent"], "USD"),
                 ("Market value today", v["market_cap"], "USD"),
                 ("Margin of safety, base scenario", v["margin_base"], "%"),
                 ("Margin of safety, prudent scenario", v["margin_prudent"], "%")]
    for i, (name, value, unit) in enumerate(valuation, start=1):
        out[f"V{i}"] = {"kind": "valuation", "title": name, "text": fmt(value, unit), "url": None, "quote": None}
    quotes = {c["source"]: c for c in result["claims"]["kept"]}
    for fid, p in result["sources"]["filings"].items():
        out[fid] = {"kind": "filing", "title": f"{p['form']} filed {p['filed']}, {p['section']}",
                    "text": p["text"].split("\n", 1)[-1], "url": p["url"], "quote": quotes.get(fid, {}).get("quote")}
    for wid, p in result["sources"]["web"].items():
        out[wid] = {"kind": "web", "title": f"{p['title']} ({p['published'][:16]})", "text": p.get("content", ""),
                    "url": p["url"], "quote": quotes.get(wid, {}).get("quote")}
    return out


def fmt(value: float | None, unit: str) -> str:
    if value is None:
        return "n/a"
    if unit == "%":
        return f"{value:.1%}"
    if unit == "USD":
        return f"${value / 1e9:,.0f}B"
    if unit == "x":
        return f"{value:.1f}x"
    if unit == "years":
        return f"{value:.1f} years"
    return f"{value:g}"


def metric_text(m: dict) -> str:
    verdict = "" if m["passed"] is None else (" ✓ passes" if m["passed"] else " ✗ fails")
    rule = f" (rule: {m['rule']}{verdict})" if m["rule"] else ""
    return f"{fmt(m['value'], m['unit'])}{rule}"


def split_quote(text: str, quote: str | None) -> tuple[str, str, str]:
    """(before, quote, after), whatever the spaces and the case; (text, "", "") if it is not there."""
    text = re.sub(r"\s+", " ", text).strip()
    if not quote:
        return text, "", ""
    fragments = re.split(r"\.\.\.|…", quote)  # words left out: highlight the longest piece
    words = max(fragments, key=len).strip(" .;,\"'").split()
    match = re.search(r"\s+".join(re.escape(w) for w in words), text, re.IGNORECASE) if words else None
    return (text[: match.start()], match.group(), text[match.end():]) if match else (text, "", "")


def total(trace: list[dict], key: str) -> int:
    return sum(step.get(key, 0) or 0 for step in trace)
