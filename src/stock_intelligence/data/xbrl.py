"""Reported quarterly figures from SEC XBRL (companyfacts): the ground truth for extraction.

``https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json`` holds every value a company
tagged in its 10-Q/10-K filings, with the period it covers (``start``/``end``).

A quarter is a fact whose period lasts about 3 months. Q4 usually has no such fact (the
10-K reports the full year), so for additive figures (revenue, net income) it is derived
as full year minus the first nine months. EPS is not additive (share counts change):
a Q4 EPS without a direct fact has no ground truth.
"""

from __future__ import annotations

from datetime import date

import pandas as pd
import requests

FIELDS = {  # field -> (unit, concepts in order of preference, additive?)
    "revenue": ("USD", [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "RevenuesNetOfInterestExpense",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
    ], True),
    "net_income": ("USD", ["NetIncomeLoss", "ProfitLoss"], True),
    "eps_diluted": ("USD/shares", ["EarningsPerShareDiluted"], False),
}
QUARTER_DAYS = (80, 100)
YEAR_DAYS = (350, 380)
NINE_MONTH_DAYS = (260, 285)
MAX_RELEASE_LAG_DAYS = 75  # an earnings release comes 2-10 weeks after the quarter ends


def fetch_companyfacts(cik: str, user_agent: str) -> str:
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json"
    response = requests.get(url, headers={"User-Agent": user_agent}, timeout=60)
    response.raise_for_status()
    return response.text


def facts_table(companyfacts: dict) -> pd.DataFrame:
    """One row per reported value of the concepts in FIELDS: concept, unit, start, end, val, form, filed."""
    rows = []
    gaap = companyfacts.get("facts", {}).get("us-gaap", {})
    wanted = {c for _, concepts, _ in FIELDS.values() for c in concepts}
    for concept in wanted & set(gaap):
        for unit, values in gaap[concept].get("units", {}).items():
            for v in values:
                rows.append({"concept": concept, "unit": unit, "start": v.get("start"), "end": v.get("end"),
                             "val": v.get("val"), "form": v.get("form"), "filed": v.get("filed")})
    df = pd.DataFrame(rows, columns=["concept", "unit", "start", "end", "val", "form", "filed"])
    for col in ("start", "end", "filed"):
        df[col] = pd.to_datetime(df[col], errors="coerce")
    df["days"] = (df["end"] - df["start"]).dt.days
    return df.dropna(subset=["end", "val"])


def quarter_end_before(facts: pd.DataFrame, released: date | str) -> pd.Timestamp | None:
    """End of the latest fiscal quarter that ended before an earnings release (≤ 75 days before)."""
    released = pd.Timestamp(released)
    quarters = facts[facts["days"].between(*QUARTER_DAYS) | facts["days"].between(*YEAR_DAYS)]
    lag = (released - quarters["end"]).dt.days
    ends = quarters.loc[(lag > 0) & (lag <= MAX_RELEASE_LAG_DAYS), "end"]
    return ends.max() if not ends.empty else None


def _single(values: pd.DataFrame) -> float | None:
    """The value reported for one period; the most recent filing wins (restatements)."""
    if values.empty:
        return None
    return float(values.sort_values("filed")["val"].iloc[-1])


def quarter_value(facts: pd.DataFrame, field: str, period_end: pd.Timestamp) -> tuple[float | None, str, str]:
    """(value, concept, method) of ``field`` for the quarter ending ``period_end``.

    method: "quarter" (a 3-month fact), "year_minus_9m" (derived Q4) or "none".
    """
    unit, concepts, additive = FIELDS[field]
    same_end = facts[(facts["unit"] == unit) & (facts["end"] == period_end)]
    for concept in concepts:
        rows = same_end[same_end["concept"] == concept]
        value = _single(rows[rows["days"].between(*QUARTER_DAYS)])
        if value is not None:
            return value, concept, "quarter"
        if not additive:
            continue
        year = rows[rows["days"].between(*YEAR_DAYS)]
        if year.empty:
            continue
        year_start = year.sort_values("filed")["start"].iloc[-1]
        nine = facts[(facts["unit"] == unit) & (facts["concept"] == concept) & (facts["start"] == year_start)
                     & facts["days"].between(*NINE_MONTH_DAYS)]
        full, first_nine = _single(year), _single(nine)
        if full is not None and first_nine is not None:
            return full - first_nine, concept, "year_minus_9m"
    return None, "", "none"
