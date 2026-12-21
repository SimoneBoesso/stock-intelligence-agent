"""SEC filings for retrieval: sections, chunks, point-in-time on the acceptance time, v3 retrieval."""

import hashlib
import sys
import types

import numpy as np
import pandas as pd
import pytest

from stock_intelligence.agent.prompt import build_forecast_prompt
from stock_intelligence.data import filings as fl
from stock_intelligence.data.edgar import filing_rows
from stock_intelligence.rag import retrieve_news as rn
from stock_intelligence.rag.index import update_index


class FakeEmbedder:
    def encode(self, texts, show_progress_bar=False, normalize_embeddings=True):
        def vec(t):
            v = np.random.default_rng(int(hashlib.md5(t.encode()).hexdigest()[:8], 16)).normal(size=8)
            return (v / np.linalg.norm(v)).astype("float32")

        return np.stack([vec(t) for t in texts]) if isinstance(texts, list) else vec(texts)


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


def test_filing_documents_header_time_and_ids():
    rec = record("0000320193-26-000070", "8-K", "2026-07-30T20:30:28.000Z",
                 [{"name": "Item 2.02", "text": "Revenue grew 6%.\n\nServices hit a record."},
                  {"name": "Press release", "text": "word " * 600}])
    docs = fl.filing_documents([rec])
    assert len(docs) == 1 + 3  # item in one chunk, press release in 3 of 250 words
    assert docs.loc[0, "text"].startswith("AAPL 8-K Item 2.02 (SEC filing, 2026-07-30)\n")
    assert (docs["published_at"] == pd.Timestamp("2026-07-30 20:30:28", tz="UTC")).all()
    assert docs["article_id"].is_unique and docs["source"].eq("SEC 8-K").all()
    assert docs.loc[0, "url"] == "https://www.sec.gov/Archives/edgar/data/320193/000032019326000070/doc.htm"
    assert fl.filing_documents([rec])["article_id"].tolist() == docs["article_id"].tolist()  # stable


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


# --- retrieval ---
@pytest.fixture()
def filings_index(tmp_path, monkeypatch):
    records = [
        record("k-evening", "8-K", "2026-07-30T20:30:28Z",  # earnings 8-K, after the close
               [{"name": "Item 2.02", "text": "Apple results revenue guidance"},
                {"name": "Press release", "text": "Apple revenue record.\n\n" + "growth " * 300}]),
        record("q-may", "10-Q", "2026-05-01T10:01:00Z", [{"name": "MD&A", "text": "Apple outlook risks " * 200}]),
        record("q-old", "10-Q", "2026-01-30T10:00:00Z", [{"name": "MD&A", "text": "Apple old quarter"}]),
        record("m-other", "8-K", "2026-07-15T12:00:00Z", [{"name": "Item 8.01", "text": "Microsoft news"}],
               ticker="MSFT"),
    ]
    update_index(fl.filing_documents(records), tmp_path / "f", FakeEmbedder(), "fake", table_name=rn.FILINGS_TABLE)
    monkeypatch.setattr(rn, "FILINGS_DIR", tmp_path / "f")


def test_filings_are_point_in_time_on_the_acceptance_time(filings_index):
    same_day = rn.retrieve_filings(FakeEmbedder(), "AAPL", "Apple Inc", "2026-07-30", top_k=10)
    assert "k-evening" not in " ".join(same_day["url"]) and len(same_day) == 1  # only the May 10-Q
    next_day = rn.retrieve_filings(FakeEmbedder(), "AAPL", "Apple Inc", "2026-07-31", top_k=10)
    assert set(next_day["source"]) == {"SEC 8-K", "SEC 10-Q"}
    assert (next_day["published_at"] < pd.Timestamp("2026-07-31", tz="UTC")).all()
    assert (next_day["published_at"] >= pd.Timestamp("2026-07-31", tz="UTC") - pd.Timedelta(days=100)).all()


def test_one_chunk_per_filing_section(filings_index):
    out = rn.retrieve_filings(FakeEmbedder(), "AAPL", "Apple Inc", "2026-07-31", top_k=10)
    first_lines = out["text"].str.split("\n").str[0]
    assert first_lines.is_unique and len(out) == 3  # 8-K item, 8-K press release, May 10-Q
    assert len(rn.retrieve_filings(FakeEmbedder(), "AAPL", "Apple Inc", "2026-07-31")) == rn.FILINGS_TOP_K


def test_filings_only_in_v3(filings_index):
    args = (FakeEmbedder(), "AAPL", "2026-07-31")
    assert rn.retrieve_filings_for_forecast(*args, version="v1-vector") is None
    assert rn.retrieve_filings_for_forecast(*args, version="v2-hybrid") is None
    assert len(rn.retrieve_filings_for_forecast(*args, version="v3-hybrid-filings", name="Apple Inc")) == 2
    with pytest.raises(ValueError):
        rn.retrieve_filings_for_forecast(*args, version="v9")


def test_missing_filings_index_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(rn, "FILINGS_DIR", tmp_path / "nothing")
    with pytest.raises(FileNotFoundError):
        rn.retrieve_filings(FakeEmbedder(), "AAPL", "Apple Inc", "2026-07-31")


# --- prompt ---
def test_prompt_has_filings_section_only_when_given():
    news = pd.DataFrame({"published_at": ["2026-07-01"], "text": ["Apple beats"], "source": ["Y"], "url": ["u1"]})
    without = build_forecast_prompt("AAPL", "2026-07-31", news)
    assert "SEC FILINGS" not in without and "news/filings/metrics" not in without
    filings = pd.DataFrame({"published_at": ["2026-05-01"], "text": ["AAPL 10-Q MD&A\nSales grew"],
                            "source": ["SEC 10-Q"], "url": ["https://sec/x"]})
    with_filings = build_forecast_prompt("AAPL", "2026-07-31", news, None, filings)
    assert "SEC FILINGS" in with_filings and "https://sec/x" in with_filings
    assert "No SEC filings" in build_forecast_prompt("AAPL", "2026-07-31", news, None, filings.head(0))
