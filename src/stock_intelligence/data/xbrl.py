"""Annual figures from SEC XBRL (companyfacts): ten years of the numbers Buffett looks at.

``https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json`` holds every value a company
tagged in its 10-Q/10-K filings. A *flow* (revenue, cash flow) covers a period (``start``/``end``):
a fiscal year is a period of about 12 months (52/53-week years included). A *stock* (equity,
debt) is a value at one date: the fiscal year end.

Companies change concept over time (``Revenues`` until 2017, then
``RevenueFromContractWithCustomerExcludingAssessedTax``): each year takes the first concept of
the list that has a value for it. Restated values: the most recent filing wins.
"""

from __future__ import annotations

import pandas as pd
import requests

FLOW, STOCK = "flow", "stock"
FIELDS = {  # field -> (kind, unit, concepts in order of preference)
    "revenue": (FLOW, "USD", [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "RevenuesNetOfInterestExpense",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
    ]),
    "net_income": (FLOW, "USD", ["NetIncomeLoss", "ProfitLoss",
                                 "NetIncomeLossAvailableToCommonStockholdersBasic"]),  # TGT before 2021
    "operating_income": (FLOW, "USD", [  # pretax income where there is no operating income (JNJ, MRK, XOM)
        "OperatingIncomeLoss",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
    ]),
    "eps_diluted": (FLOW, "USD/shares", ["EarningsPerShareDiluted"]),
    "shares_diluted": (FLOW, "shares", ["WeightedAverageNumberOfDilutedSharesOutstanding"]),
    "operating_cash_flow": (FLOW, "USD", [
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    ]),
    "capex": (FLOW, "USD", ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"]),
    "depreciation": (FLOW, "USD", [
        "DepreciationDepletionAndAmortization",
        "DepreciationAndAmortization",
        "DepreciationAmortizationAndAccretionNet",
        "DepreciationAmortizationAndOther",
        "Depreciation",
    ]),
    "dividends": (FLOW, "USD", ["PaymentsOfDividends", "PaymentsOfDividendsCommonStock"]),
    "buybacks": (FLOW, "USD", ["PaymentsForRepurchaseOfCommonStock"]),
    "interest_expense": (FLOW, "USD", ["InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt"]),
    "equity": (STOCK, "USD", [
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ]),
    "total_assets": (STOCK, "USD", ["Assets"]),
    "debt": (STOCK, "USD", [  # long-term debt, current part included where the company tags it
        "LongTermDebt",
        "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities",
        "DebtAndCapitalLeaseObligations",
        "LongTermDebtNoncurrent",
        "LongTermDebtAndCapitalLeaseObligations",
    ]),
    "cash": (STOCK, "USD", [
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    ]),
}
YEAR_DAYS = (350, 380)
ANNUAL_FORMS = ("10-K", "10-K/A")
YEAR_END_FIELDS = ("net_income", "revenue")  # the flows whose periods define the fiscal years
SHARES_OUTSTANDING = "EntityCommonStockSharesOutstanding"  # dei: on the cover of every 10-Q/10-K


def fetch_companyfacts(cik: str, user_agent: str) -> str:
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json"
    response = requests.get(url, headers={"User-Agent": user_agent}, timeout=60)
    response.raise_for_status()
    return response.text


def facts_table(companyfacts: dict) -> pd.DataFrame:
    """One row per reported value of the concepts in FIELDS: concept, unit, start, end, val, form, filed, days."""
    rows = []
    gaap = companyfacts.get("facts", {}).get("us-gaap", {})
    wanted = {c for _, _, concepts in FIELDS.values() for c in concepts}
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


def fiscal_year_ends(facts: pd.DataFrame) -> list[pd.Timestamp]:
    """Ends of the fiscal years reported in a 10-K, oldest first."""
    concepts = [c for field in YEAR_END_FIELDS for c in FIELDS[field][2]]
    years = facts[facts["concept"].isin(concepts) & facts["form"].isin(ANNUAL_FORMS)
                  & facts["days"].between(*YEAR_DAYS)]
    return sorted(years["end"].unique())


def _latest(values: pd.DataFrame) -> float | None:
    """The value reported for one period; the most recent filing wins (restatements)."""
    return None if values.empty else float(values.sort_values("filed")["val"].iloc[-1])


# Only the financial reports: a proxy statement (DEF 14A) or an 8-K may tag rounded figures, filed later
# (JPM's 2026 proxy: 2023 net income 49,600M against 49,552M in the 10-K).
REPORT_FORMS = ("10-K", "10-K/A", "10-Q", "10-Q/A", "10-KT")


def annual_value(facts: pd.DataFrame, field: str, year_end: pd.Timestamp) -> tuple[float | None, str]:
    """(value, concept) of ``field`` for the fiscal year ending ``year_end``; (None, "") if not reported."""
    kind, unit, concepts = FIELDS[field]
    rows = facts[(facts["unit"] == unit) & (facts["end"] == year_end) & facts["form"].isin(REPORT_FORMS)]
    rows = rows[rows["days"].between(*YEAR_DAYS)] if kind == FLOW else rows[rows["start"].isna()]
    for concept in concepts:
        value = _latest(rows[rows["concept"] == concept])
        if value is not None:
            return value, concept
    return None, ""


def annual_table(facts: pd.DataFrame, years: int = 10) -> pd.DataFrame:
    """The last ``years`` fiscal years: one row per year (index: year end), one column per field.

    A missing value is NaN: a bank has no capex, a company may not tag a concept every year.
    """
    ends = fiscal_year_ends(facts)[-years:]
    table = pd.DataFrame({field: [annual_value(facts, field, end)[0] for end in ends] for field in FIELDS},
                         index=pd.DatetimeIndex(ends, name="year_end"), dtype=float)
    return table


def shares_outstanding(companyfacts: dict) -> tuple[float | None, pd.Timestamp | None]:
    """Latest number of shares outstanding from the cover page, and its date.

    Companies with several classes report one value per class at the same date: they are summed.
    """
    values = (companyfacts.get("facts", {}).get("dei", {}).get(SHARES_OUTSTANDING, {})
              .get("units", {}).get("shares", []))
    if not values:
        return None, None
    df = pd.DataFrame(values)
    df["end"] = pd.to_datetime(df["end"])
    last = df["end"].max()
    at_last = df[df["end"] == last]
    filed = at_last["filed"].max()
    return float(at_last.loc[at_last["filed"] == filed, "val"].sum()), last
