"""v2-hybrid retrieval on a tiny real LanceDB index, with a deterministic fake embedder."""

import hashlib

import numpy as np
import pandas as pd
import pytest

from stock_intelligence.rag import retrieve_news as rn
from stock_intelligence.rag.index import update_index


class FakeEmbedder:
    def encode(self, texts, show_progress_bar=False, normalize_embeddings=True):
        def vec(t):
            seed = int(hashlib.md5(t.encode()).hexdigest()[:8], 16)
            v = np.random.default_rng(seed).normal(size=8)
            return (v / np.linalg.norm(v)).astype("float32")

        return np.stack([vec(t) for t in texts]) if isinstance(texts, list) else vec(texts)


@pytest.fixture()
def index(tmp_path, monkeypatch):
    words = ["store", "music", "watch", "design", "china", "patent", "chip", "screen", "camera", "retail"]
    heads = [f"{words[i % 10]} {words[(i * 3 + 1) % 10]} note {hashlib.md5(str(i).encode()).hexdigest()[:12]}"
             for i in range(60)]
    heads += ["Apple raises full-year guidance after record earnings and revenue",
              "Apple raises full year guidance after record earnings and revenues",  # near-copy
              "Apple earnings tomorrow: what the outlook means"]
    rows = [{"ticker": "AAPL", "article_id": i, "headline": h, "summary": "",
             "published_at": pd.Timestamp("2026-06-10", tz="UTC") + pd.Timedelta(hours=i),
             "source": "Yahoo", "url": f"u{i}"} for i, h in enumerate(heads)]
    rows.append({"ticker": "AAPL", "article_id": 999, "headline": "Apple earnings guidance revenue outlook beat",
                 "summary": "", "published_at": pd.Timestamp("2026-07-20", tz="UTC"), "source": "Yahoo", "url": "late"})
    docs = pd.DataFrame(rows)
    docs["text"] = docs["headline"] + "\n"
    update_index(docs, tmp_path / "idx", FakeEmbedder(), "fake")
    monkeypatch.setattr(rn, "INDEX_DIR", tmp_path / "idx")


def test_window_documents_is_point_in_time(index):
    docs = rn.window_documents("AAPL", "2026-07-01")
    assert len(docs) == 63 and 999 not in set(docs["article_id"])
    assert (docs["published_at"] < pd.Timestamp("2026-07-01", tz="UTC")).all()


def test_hybrid_brings_in_keyword_matches_and_drops_copies(index):
    out = rn.retrieve_hybrid(FakeEmbedder(), "AAPL", "Apple Inc", "2026-07-01", top_k=5)
    ids = list(out["article_id"])
    assert len(ids) == 5 and len(set(ids)) == 5
    assert 60 in ids and 61 not in ids  # keyword match in, its near-copy out
    assert 999 not in ids  # never after the forecast date
    assert {"text", "published_at", "source", "url"} <= set(out.columns)


def test_retrieve_for_forecast_versions(index):
    v1 = rn.retrieve_for_forecast(FakeEmbedder(), "AAPL", "2026-07-01", top_k=5, version="v1-vector")
    v2 = rn.retrieve_for_forecast(FakeEmbedder(), "AAPL", "2026-07-01", top_k=5, version="v2-hybrid", name="Apple Inc")
    assert len(v1) == 5 and len(v2) == 5
    with pytest.raises(ValueError):
        rn.retrieve_for_forecast(FakeEmbedder(), "AAPL", "2026-07-01", version="v9")


def test_empty_window_returns_empty(index):
    assert rn.retrieve_hybrid(FakeEmbedder(), "AAPL", "Apple Inc", "2026-01-01").empty
