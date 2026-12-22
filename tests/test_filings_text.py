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
            "items": "", "sections": sections}


# --- metadata ---
def test_filing_rows_keep_acceptance_time_and_items():
    recent = {"form": ["8-K", "4"], "filingDate": ["2026-07-30", "2026-07-30"], "accessionNumber": ["a", "b"],
              "primaryDocument": ["a.htm", "b.htm"], "acceptanceDateTime": ["2026-07-30T20:30:28.000Z", "x"],
              "items": ["2.02,9.01", ""]}
    rows = filing_rows("AAPL", {"cik": "320193", "filings": {"recent": recent}})
    assert rows == [{"ticker": "AAPL", "cik": "0000320193", "form": "8-K", "filed_at": "2026-07-30",
                     "accession_number": "a", "primary_document": "a.htm",
                     "accepted_at": "2026-07-30T20:30:28.000Z", "items": "2.02,9.01"}]


# --- chunks ---
def test_chunks_cut_between_paragraphs_and_split_long_ones():
    text = "a " * 10 + "\n\n" + "b " * 7 + "\n\n" + "c " * 25 + "\n\n" + "d " * 3
    assert [len(c.split()) for c in fl.chunk_text(text, 10)] == [10, 7, 10, 10, 8]
    assert fl.chunk_text("   \n\n  ") == []


def test_filing_documents_header_time_and_url():
    rec = record("0000320193-26-000070", "8-K", "2026-07-30T20:30:28.000Z",
                 [{"name": "Item 2.02", "text": "Revenue grew 6%.\n\nServices hit a record."},
                  {"name": "Press release", "text": "word " * 600}])
    docs = fl.filing_documents([rec])
    assert len(docs) == 1 + 3  # item in one chunk, press release in 3 of 250 words
    assert docs.loc[0, "text"].startswith("AAPL 8-K Item 2.02 (SEC filing, 2026-07-30)\n")
    assert (docs["published_at"] == pd.Timestamp("2026-07-30 20:30:28", tz="UTC")).all()
    assert docs.loc[0, "url"] == "https://www.sec.gov/Archives/edgar/data/320193/000032019326000070/doc.htm"


# --- download (edgartools replaced by a fake) ---
class FakeReport:
    def __init__(self, texts, releases=()):
        self.texts, self.items = texts, [f"Item {k}" for k in texts]
        self.press_releases = [types.SimpleNamespace(text=lambda t=t: t) for t in releases]

    def __getitem__(self, key):
        return self.texts.get(key)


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


def test_download_sections_8k_skips_exhibit_list_and_clips_press_release(fake_edgar):
    fake_edgar["a"] = FakeReport({"2.02": "Results are in Exhibit 99.1.", "9.01": "Exhibits list"},
                                 releases=["word " * 5000])
    meta = {"ticker": "AAPL", "cik": "320193", "form": "8-K", "filed_at": "2026-07-30",
            "accession_number": "a", "items": "2.02,9.01"}
    sections = fl.download_sections(meta)
    assert [s["name"] for s in sections] == ["Item 2.02", "Press release"]
    assert len(sections[1]["text"].split()) == fl.MAX_PRESS_RELEASE_WORDS


def test_a_missing_8k_item_does_not_lose_the_filing(fake_edgar):
    class Strict(FakeReport):
        def __getitem__(self, key):  # like edgartools: an absent item raises
            if key not in self.texts:
                raise KeyError(f"has no {key!r}")
            return self.texts[key]

    fake_edgar["x"] = Strict({"3.03": "Rights of holders changed."}, releases=["Press text"])
    meta = {"ticker": "AMZN", "cik": "1018724", "form": "8-K", "filed_at": "2026-03-13",
            "accession_number": "x", "items": "8.01,3.03"}
    assert [s["name"] for s in fl.download_sections(meta)] == ["Item 3.03", "Press release"]


def test_download_sections_10q_keeps_mda(fake_edgar):
    fake_edgar["q"] = FakeReport({"Part I, Item 2": "Net sales increased.", "Part I, Item 1": "tables"})
    meta = {"ticker": "AAPL", "cik": "320193", "form": "10-Q", "filed_at": "2026-07-31", "accession_number": "q"}
    assert fl.download_sections(meta) == [{"name": "MD&A", "text": "Net sales increased."}]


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
