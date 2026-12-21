"""SEC EDGAR: filing metadata and the ticker → CIK map. Requests need a contact in ``user_agent``."""

from __future__ import annotations

import requests

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
ALLOWED_FORMS = {"10-K", "10-Q", "8-K"}


def fetch_submissions(cik: str, user_agent: str | None) -> str:
    """Submission history of a company, as the raw JSON text."""
    url = f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json"
    response = requests.get(url, headers={"User-Agent": user_agent}, timeout=30)
    response.raise_for_status()
    return response.text


def fetch_ticker_ciks(tickers: list[str], user_agent: str) -> dict[str, str]:
    """10-digit CIK of each ticker. KeyError if the SEC does not list one."""
    response = requests.get(TICKERS_URL, headers={"User-Agent": user_agent}, timeout=30)
    response.raise_for_status()
    by_ticker = {row["ticker"].upper(): row["cik_str"] for row in response.json().values()}
    missing = [t for t in tickers if t.upper() not in by_ticker]
    if missing:
        raise KeyError(f"Tickers not found in SEC company_tickers.json: {missing}")
    return {t: f"{int(by_ticker[t.upper()]):010d}" for t in tickers}


def filing_rows(ticker: str, submissions: dict) -> list[dict]:
    """Rows of the filings table: recent 10-K, 10-Q and 8-K.

    ``accepted_at`` is the moment the SEC accepted the filing (UTC): the time from
    which it is public, used for point-in-time retrieval. ``items`` lists the 8-K items.
    """
    recent = submissions["filings"]["recent"]
    cik = f"{int(submissions['cik']):010d}"
    n = len(recent["form"])
    accepted = recent.get("acceptanceDateTime", [None] * n)
    items = recent.get("items", [""] * n)
    columns = zip(recent["form"], recent["filingDate"], recent["accessionNumber"], recent["primaryDocument"],
                  accepted, items)
    return [
        {"ticker": ticker, "cik": cik, "form": form, "filed_at": filed_at,
         "accession_number": accession_number, "primary_document": primary_document,
         "accepted_at": accepted_at, "items": item_list or ""}
        for form, filed_at, accession_number, primary_document, accepted_at, item_list in columns
        if form in ALLOWED_FORMS
    ]


def filing_url(cik: str, accession_number: str, primary_document: str) -> str:
    """Public URL of the filing's main document on sec.gov."""
    return (f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/"
            f"{accession_number.replace('-', '')}/{primary_document}")
