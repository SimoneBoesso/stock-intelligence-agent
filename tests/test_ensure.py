"""Which filings an analysis needs, and downloading only what is missing (SEC and yfinance replaced by fakes)."""

import json
import sys
import types

import pandas as pd
import pytest

from stock_intelligence.data import ensure


def row(acc, form, accepted):
    return {"ticker": "XOM", "cik": "1", "form": form, "filed_at": accepted[:10], "accession_number": acc,
            "primary_document": "d.htm", "accepted_at": accepted}


def submissions(cik, rows):
    recent = {"form": [r[1] for r in rows], "filingDate": [r[2][:10] for r in rows],
              "accessionNumber": [r[0] for r in rows], "primaryDocument": ["d.htm"] * len(rows),
              "acceptanceDateTime": [r[2] for r in rows]}
    return json.dumps({"cik": cik, "filings": {"recent": recent}})


def test_latest_reports_are_the_last_10k_and_the_10qs_after_it():
    rows = [row("k1", "10-K", "2025-02-20T21:00:00Z"), row("q1", "10-Q", "2025-05-01T21:00:00Z"),
            row("k2", "10-K", "2026-02-20T21:00:00Z"), row("q3", "10-Q", "2026-08-01T21:00:00Z"),
            row("q2", "10-Q", "2026-05-01T21:00:00Z"), row("q2", "10-Q", "2026-05-01T21:00:00Z")]
    assert [r["accession_number"] for r in ensure.latest_reports(rows)] == ["k2", "q2", "q3"]
    assert ensure.latest_reports([rows[1]]) == []


@pytest.fixture()
def world(tmp_path, monkeypatch):
    """A ticker that changed SEC id: its last 10-K was filed by the predecessor."""
    for name in ("EDGAR_RAW_DIR", "FILINGS_TEXT_RAW_DIR", "PRICES_RAW_DIR", "XBRL_RAW_DIR"):
        monkeypatch.setattr(ensure, name, tmp_path / name)
    monkeypatch.setattr(ensure, "company_ciks", lambda ticker: ["2", "1"])
    calls = []
    sec = {"2": submissions("2", [("q", "10-Q", "2026-05-01T21:00:00Z")]),
           "1": submissions("1", [("k", "10-K", "2026-02-20T21:00:00Z"), ("old", "10-Q", "2025-11-01T21:00:00Z")])}

    def fetch_submissions(cik, user_agent):
        calls.append(f"submissions {cik}")
        return sec[cik]

    def download_sections(meta):
        calls.append(f"sections {meta['accession_number']}")
        return [{"name": "MD&A", "text": f"text of {meta['accession_number']}"}]

    def fetch_companyfacts(cik, user_agent):
        calls.append(f"xbrl {cik}")
        return json.dumps({"facts": {}})

    monkeypatch.setattr(ensure, "fetch_submissions", fetch_submissions)
    monkeypatch.setattr(ensure, "download_sections", download_sections)
    monkeypatch.setattr(ensure.xbrl, "fetch_companyfacts", fetch_companyfacts)
    monkeypatch.setattr(ensure.px, "fetch_prices", lambda t: pd.DataFrame({"Close": [1.0, 2.0]}))
    monkeypatch.setattr(ensure.px, "fetch_market", lambda t: {"price": 2.0, "shares": 10.0, "market_cap": 20.0})
    monkeypatch.setitem(sys.modules, "edgar", types.SimpleNamespace(set_identity=lambda agent: None))
    return calls


def test_ensure_downloads_once_and_reads_back(world):
    status = ensure.ensure_data("XOM", user_agent="agent")
    assert [r["accession_number"] for r in status.reports] == ["k", "q"]
    assert "sections" not in status.reports[0] and not status.failed
    assert sorted(world) == ["sections k", "sections q", "submissions 1", "submissions 2", "xbrl 1", "xbrl 2"]

    world.clear()
    assert ensure.ensure_data("XOM", user_agent="agent").downloaded == []
    assert world == []  # everything is on disk and recent
    assert [r["sections"][0]["text"] for r in ensure.load_reports("XOM")] == ["text of k", "text of q"]
    assert ensure.load_market("XOM")["market_cap"] == 20.0
    assert list(ensure.load_prices("XOM")["Close"]) == [1.0, 2.0]


def test_files_of_an_older_version_are_downloaded_again(world):
    ensure.ensure_data("XOM", user_agent="agent")
    path = ensure.FILINGS_TEXT_RAW_DIR / "XOM" / "k.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "sections_version": 1}))
    world.clear()
    assert ensure.ensure_data("XOM", user_agent="agent").downloaded == ["10-K 2026-02-20"]


def test_a_failed_filing_is_reported_and_the_rest_continues(world, monkeypatch):
    def broken(meta):
        raise ValueError("parser")

    monkeypatch.setattr(ensure, "download_sections", broken)
    status = ensure.ensure_data("XOM", user_agent="agent")
    assert status.failed == ["10-K 2026-02-20: parser", "10-Q 2026-05-01: parser"]
    assert "prices" in status.downloaded


def test_ensure_needs_the_sec_identity(monkeypatch):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    with pytest.raises(RuntimeError, match="SEC_USER_AGENT"):
        ensure.ensure_data("XOM")
