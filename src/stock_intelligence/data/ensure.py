"""Make sure the data of one company is on disk and recent, and read it back.

What an analysis needs:
    the latest 10-K and the 10-Qs filed after it    text of the sections (data/raw/filings_text)
    SEC companyfacts                                ten years of figures (data/raw/xbrl)
    prices and market value                         yfinance (data/raw/prices)

``ensure_data`` downloads only what is missing or older than a day; the ``load_*`` functions
never touch the network. A ticker may have earlier SEC ids (``predecessors`` in
config/universe.yaml): their filings and figures are read as history of the same business.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import yaml

from stock_intelligence.config import (
    EDGAR_RAW_DIR,
    FILINGS_TEXT_RAW_DIR,
    PRICES_RAW_DIR,
    TICKER_CIK_FILE,
    XBRL_RAW_DIR,
    load_universe,
)
from stock_intelligence.data import prices as px
from stock_intelligence.data import xbrl
from stock_intelligence.data.edgar import fetch_submissions, filing_rows
from stock_intelligence.data.filings import SECTIONS_VERSION, download_sections

logger = logging.getLogger(__name__)

MAX_AGE = timedelta(hours=24)
Progress = Callable[[str, float], None]  # (what is happening, share of the work done)


@dataclass
class DataStatus:
    ticker: str
    reports: list[dict]  # metadata of the latest 10-K and the 10-Qs after it, oldest first
    downloaded: list[str] = field(default_factory=list)  # what this call fetched
    failed: list[str] = field(default_factory=list)


# --- which filings ---
def _accepted(row: dict) -> pd.Timestamp:
    ts = pd.Timestamp(row["accepted_at"])
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def latest_reports(rows: list[dict]) -> list[dict]:
    """The latest 10-K and the 10-Qs accepted after it, oldest first ([] if there is no 10-K).

    A filing listed under two SEC ids (XOM, the year it changed id) is kept once.
    """
    rows = list({r["accession_number"]: r for r in rows if r.get("accepted_at")}.values())
    annual = [r for r in rows if r["form"] == "10-K"]
    if not annual:
        return []
    last = max(annual, key=_accepted)
    later = [r for r in rows if r["form"] == "10-Q" and _accepted(r) > _accepted(last)]
    return [last, *sorted(later, key=_accepted)]


# --- where things are ---
def company_ciks(ticker: str) -> list[str]:
    """The SEC ids of a ticker: the current one first, then its predecessors."""
    current = yaml.safe_load(TICKER_CIK_FILE.read_text())[ticker]
    return [current, *load_universe().get("predecessors", {}).get(ticker, [])]


def _per_cik(folder: Path, ticker: str, i: int, cik: str) -> Path:
    """data/raw/<folder>/AAPL.json for the current id, XOM.0000034088.json for a predecessor."""
    return folder / (f"{ticker}.json" if i == 0 else f"{ticker}.{cik}.json")


def _report_path(row: dict) -> Path:
    return FILINGS_TEXT_RAW_DIR / row["ticker"] / f"{row['accession_number']}.json"


def _fresh(path: Path, max_age: timedelta, now: datetime) -> bool:
    return path.exists() and now - datetime.fromtimestamp(path.stat().st_mtime, timezone.utc) < max_age


def _write(path: Path, text: str) -> None:
    """Never leave a half-written file that would look complete next time."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def _complete(path: Path) -> bool:
    if not path.exists():
        return False
    return json.loads(path.read_text()).get("sections_version") == SECTIONS_VERSION


# --- download ---
def ensure_data(ticker: str, *, user_agent: str | None = None, progress: Progress | None = None,
                max_age: timedelta = MAX_AGE) -> DataStatus:
    """Download what one company's analysis needs and is missing or stale. Needs network access."""
    user_agent = user_agent or os.getenv("SEC_USER_AGENT")
    if not user_agent:
        raise RuntimeError('Set SEC_USER_AGENT in .env, e.g. SEC_USER_AGENT="Name Surname name@example.com"')
    progress = progress or (lambda message, done: None)
    now = datetime.now(timezone.utc)
    downloaded, failed = [], []
    ciks = company_ciks(ticker)

    progress("SEC: list of filings", 0.0)
    rows = []
    for i, cik in enumerate(ciks):
        path = _per_cik(EDGAR_RAW_DIR, ticker, i, cik)
        if not _fresh(path, max_age, now):
            _write(path, fetch_submissions(cik, user_agent))
            downloaded.append(f"filing list {cik}")
        rows += filing_rows(ticker, json.loads(path.read_text()))
    reports = latest_reports(rows)
    if not reports:
        raise RuntimeError(f"{ticker}: no 10-K among the recent SEC filings")

    todo = [r for r in reports if not _complete(_report_path(r))]
    if todo:
        from edgar import set_identity  # imported here: only the download needs edgartools

        set_identity(user_agent)
    for n, row in enumerate(todo):
        progress(f"SEC: {row['form']} filed {row['filed_at']}", 0.1 + 0.6 * n / len(todo))
        try:
            sections = download_sections(row)
        except Exception as e:  # one bad filing must not stop the rest; retried next time
            logger.exception("FAIL %s %s %s", ticker, row["form"], row["accession_number"])
            failed.append(f"{row['form']} {row['filed_at']}: {e}")
            continue
        _write(_report_path(row), json.dumps({**row, "sections_version": SECTIONS_VERSION, "sections": sections}))
        downloaded.append(f"{row['form']} {row['filed_at']}")

    progress("SEC: figures (XBRL)", 0.75)
    for i, cik in enumerate(ciks):
        path = _per_cik(XBRL_RAW_DIR, ticker, i, cik)
        if not _fresh(path, max_age, now):
            _write(path, xbrl.fetch_companyfacts(cik, user_agent))
            downloaded.append(f"XBRL {cik}")

    progress("Prices and market value", 0.9)
    prices_path, market_path = PRICES_RAW_DIR / f"{ticker}.parquet", PRICES_RAW_DIR / f"{ticker}.market.json"
    if not (_fresh(prices_path, max_age, now) and _fresh(market_path, max_age, now)):
        try:
            prices = px.fetch_prices(ticker)
            market = px.fetch_market(ticker)
        except Exception as e:
            logger.exception("FAIL prices %s", ticker)
            failed.append(f"prices: {e}")
        else:
            prices_path.parent.mkdir(parents=True, exist_ok=True)
            prices.to_parquet(prices_path)
            _write(market_path, json.dumps(market))
            downloaded.append("prices")

    progress("Done", 1.0)
    return DataStatus(ticker, [{k: v for k, v in r.items() if k != "sections"} for r in reports],
                      downloaded, failed)


# --- read back (no network) ---
def load_reports(ticker: str) -> list[dict]:
    """The latest 10-K and the 10-Qs after it, with their sections, as saved on disk."""
    records = []
    for path in sorted((FILINGS_TEXT_RAW_DIR / ticker).glob("*.json")):
        record = json.loads(path.read_text())
        if record.get("sections_version") == SECTIONS_VERSION:
            records.append(record)
    return latest_reports(records)


def load_facts(ticker: str) -> pd.DataFrame:
    """XBRL facts of the ticker and its predecessors in one table."""
    tables = []
    for i, cik in enumerate(company_ciks(ticker)):
        path = _per_cik(XBRL_RAW_DIR, ticker, i, cik)
        if path.exists():
            tables.append(xbrl.facts_table(json.loads(path.read_text())))
    if not tables:
        raise FileNotFoundError(f"no XBRL figures for {ticker}: run ensure_data first")
    return pd.concat(tables, ignore_index=True)


def load_prices(ticker: str) -> pd.DataFrame:
    return pd.read_parquet(PRICES_RAW_DIR / f"{ticker}.parquet")


def load_market(ticker: str) -> dict:
    return json.loads((PRICES_RAW_DIR / f"{ticker}.market.json").read_text())
