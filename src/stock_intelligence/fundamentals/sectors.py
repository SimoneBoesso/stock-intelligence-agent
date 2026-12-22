"""Which yardstick fits a company: from its SEC industry code (SIC).

Buffett's usual tests (owner earnings, debt against earnings) do not fit everyone:
    bank       deposits are its raw material, not debt; no capex worth the name.
               Judged on return on equity and book value.
    insurer    cash flow swings with premiums and claims (the "float").
               Judged on book value, as Buffett judges Berkshire.
    cyclical   oil, mining: one year says little, averages are taken over the whole cycle.
    standard   everyone else.
"""

from __future__ import annotations

import json

from stock_intelligence.config import EDGAR_RAW_DIR

BANK, INSURER, CYCLICAL, STANDARD = "bank", "insurer", "cyclical", "standard"
_RANGES = (  # (first SIC, last SIC, kind)
    (6020, 6029, BANK),  # commercial banks
    (6035, 6036, BANK),  # savings institutions
    (6311, 6311, INSURER),  # life insurance
    (6330, 6331, INSURER),  # fire, marine and casualty (Berkshire)
    (6351, 6351, INSURER),  # surety
    (1000, 1499, CYCLICAL),  # mining, oil and gas extraction
    (2900, 2999, CYCLICAL),  # petroleum refining
    (3310, 3339, CYCLICAL),  # steel and metals
)
NOTES = {
    BANK: "Bank: deposits are not debt and there is no capex; judged on ROE and book value.",
    INSURER: "Insurer: cash flow moves with premiums and claims; judged on book value.",
    CYCLICAL: "Cyclical: earnings follow commodity prices; averages over ten years, less reliable valuation.",
    STANDARD: "",
}


def kind_of(sic: int | str | None) -> str:
    try:
        code = int(sic)
    except (TypeError, ValueError):
        return STANDARD
    return next((kind for low, high, kind in _RANGES if low <= code <= high), STANDARD)


def company_sector(ticker: str) -> tuple[str, str]:
    """(kind, SIC description) from the saved SEC submissions of the ticker."""
    submissions = json.loads((EDGAR_RAW_DIR / f"{ticker}.json").read_text())
    return kind_of(submissions.get("sic")), submissions.get("sicDescription", "")
