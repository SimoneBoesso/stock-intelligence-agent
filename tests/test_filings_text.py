"""SEC filings: metadata, sections, chunks."""

import sys
import types

import pandas as pd
import pytest
import requests

from stock_intelligence.data import filings as fl
from stock_intelligence.data.edgar import filing_rows


def record(accession, form, accepted_at, sections, ticker="AAPL"):
    return {"ticker": ticker, "cik": "0000320193", "form": form, "filed_at": accepted_at[:10],
            "accession_number": accession, "primary_document": "doc.htm", "accepted_at": accepted_at,
            "sections": sections}


# --- metadata ---
def test_filing_rows_keep_10k_10q_and_acceptance_time():
    recent = {"form": ["10-K", "8-K", "10-K/A"], "filingDate": ["2026-07-30"] * 3, "accessionNumber": ["a", "b", "c"],
              "primaryDocument": ["a.htm", "b.htm", "c.htm"], "acceptanceDateTime": ["2026-07-30T20:30:28.000Z"] * 3}
    rows = filing_rows("AAPL", {"cik": "320193", "filings": {"recent": recent}})
    assert rows == [{"ticker": "AAPL", "cik": "0000320193", "form": "10-K", "filed_at": "2026-07-30",
                     "accession_number": "a", "primary_document": "a.htm",
                     "accepted_at": "2026-07-30T20:30:28.000Z"}]


# --- chunks ---
def test_chunks_cut_between_paragraphs_and_split_long_ones():
    text = "a " * 10 + "\n\n" + "b " * 7 + "\n\n" + "c " * 25 + "\n\n" + "d " * 3
    assert [len(c.split()) for c in fl.chunk_text(text, 10)] == [10, 7, 10, 10, 8]
    assert fl.chunk_text("   \n\n  ") == []


def test_filing_documents_header_time_and_url():
    rec = record("0000320193-26-000070", "10-K", "2026-07-30T20:30:28.000Z",
                 [{"name": "Business", "text": "We design phones.\n\nServices hit a record."},
                  {"name": "Risk factors", "text": "word " * 600}])
    docs = fl.filing_documents([rec])
    assert len(docs) == 1 + 3  # business in one chunk, risk factors in 3 of 250 words
    assert docs.loc[0, "text"].startswith("AAPL 10-K Business (SEC filing, 2026-07-30)\n")
    assert (docs["published_at"] == pd.Timestamp("2026-07-30 20:30:28", tz="UTC")).all()
    assert docs.loc[0, "url"] == "https://www.sec.gov/Archives/edgar/data/320193/000032019326000070/doc.htm"


# --- download (edgartools replaced by a fake) ---
class FakeReport:
    def __init__(self, texts):
        self.texts = texts

    def get(self, key):  # like edgartools: an absent item may raise
        if key not in self.texts:
            raise KeyError(f"has no {key!r}")
        return self.texts[key]


@pytest.fixture()
def fake_edgar(monkeypatch):
    reports = {}

    class Filing:
        def __init__(self, cik, company, form, filing_date, accession_no):
            self.accession_no = accession_no

        def obj(self):
            return reports[self.accession_no]

    monkeypatch.setitem(sys.modules, "edgar", types.SimpleNamespace(Filing=Filing))
    return reports


def meta(form, accession):
    return {"ticker": "AAPL", "cik": "320193", "form": form, "filed_at": "2026-10-31", "accession_number": accession}


def test_download_sections_10k_keeps_business_risks_and_mda(fake_edgar):
    business, risks, mda = ("We design phones. " * 40, "Competition is intense. " * 40, "Net sales increased. " * 40)
    fake_edgar["k"] = FakeReport({"Item 1": business, "Item 1A": risks, "Item 7": mda, "Item 8": "tables " * 200})
    assert fl.download_sections(meta("10-K", "k")) == [
        {"name": "Business", "text": business.strip()},
        {"name": "Risk factors", "text": risks.strip()},
        {"name": "MD&A", "text": mda.strip()},
    ]


def test_a_missing_or_heading_only_section_does_not_lose_the_filing(fake_edgar):
    fake_edgar["k"] = FakeReport({"Item 7": "Net sales increased. " * 40, "Item 1A": "ITEM 1A. RISK FACTORS"})
    assert [s["name"] for s in fl.download_sections(meta("10-K", "k"))] == ["MD&A"]


def test_download_sections_10q_keeps_mda(fake_edgar):
    mda = "Net sales increased. " * 40
    fake_edgar["q"] = FakeReport({"Part I, Item 2": mda, "Part II, Item 1A": "Same risks. " * 40})
    assert fl.download_sections(meta("10-Q", "q")) == [{"name": "MD&A", "text": mda.strip()}]


# --- requests ---
def test_sec_requests(monkeypatch):
    from stock_intelligence.data.edgar import fetch_submissions, fetch_ticker_ciks

    asked = []

    def get(url, headers, **kwargs):
        asked.append((url, headers["User-Agent"]))
        listed = {"0": {"ticker": "AAPL", "cik_str": 320193}}
        return types.SimpleNamespace(raise_for_status=lambda: None, json=lambda: listed, text="{}")

    monkeypatch.setattr(requests, "get", get)
    assert fetch_ticker_ciks(["AAPL"], "agent") == {"AAPL": "0000320193"}
    with pytest.raises(KeyError, match="NOPE"):
        fetch_ticker_ciks(["AAPL", "NOPE"], "agent")
    fetch_submissions("0000320193", "agent")
    assert asked[-1] == ("https://data.sec.gov/submissions/CIK0000320193.json", "agent")
