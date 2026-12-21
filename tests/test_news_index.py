"""Incremental news index: only new articles are embedded, the vectors stay comparable."""

from __future__ import annotations

import json

import lancedb
import numpy as np
import pandas as pd
import pytest

from stock_intelligence.rag.index import META_FILE, TABLE_NAME, news_documents, update_index

MODEL = "test-model"


class CountingEmbedder:
    """Deterministic fake embedder that records how many texts it was asked to encode."""

    def __init__(self):
        self.encoded = 0

    def encode(self, texts, show_progress_bar=False, normalize_embeddings=True):
        self.encoded += len(texts)
        rows = [np.full(8, (hash(t) % 997) / 997, dtype="float32") + 0.01 for t in texts]
        return np.stack([r / np.linalg.norm(r) for r in rows])


def news(ids: list[int], ticker: str = "AAPL") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ticker": ticker,
            "article_id": ids,
            "published_at": pd.to_datetime([f"2026-12-{10 + i % 10:02d} 12:00" for i in ids], utc=True),
            "headline": [f"Headline {i}" for i in ids],
            "summary": [f"Summary {i}" for i in ids],
            "source": "test",
            "url": [f"http://example.com/{ticker}/{i}" for i in ids],
        }
    )


def rows_in(index_dir) -> pd.DataFrame:
    table = lancedb.connect(str(index_dir)).open_table(TABLE_NAME)
    return table.to_pandas()


def test_only_new_articles_are_embedded(tmp_path):
    model = CountingEmbedder()
    assert update_index(news_documents(news([1, 2, 3])), tmp_path, model, MODEL) == (3, 3)
    assert update_index(news_documents(news([1, 2, 3, 4, 5])), tmp_path, model, MODEL) == (2, 5)
    assert model.encoded == 5  # 3 + 2, not 3 + 5
    assert update_index(news_documents(news([1, 2, 3, 4, 5])), tmp_path, model, MODEL) == (0, 5)
    assert sorted(rows_in(tmp_path)["article_id"]) == [1, 2, 3, 4, 5]


def test_same_id_on_another_ticker_is_a_new_article(tmp_path):
    model = CountingEmbedder()
    update_index(news_documents(news([1])), tmp_path, model, MODEL)
    added, total = update_index(news_documents(pd.concat([news([1]), news([1], "MSFT")])), tmp_path, model, MODEL)
    assert (added, total) == (1, 2)


def test_stored_date_format_matches_the_retrieval_filter(tmp_path):
    update_index(news_documents(news([1])), tmp_path, CountingEmbedder(), MODEL)
    assert rows_in(tmp_path)["published_at"].iloc[0] == "2026-12-11 12:00:00+00:00"


def test_another_model_rebuilds_the_index(tmp_path):
    first = CountingEmbedder()
    update_index(news_documents(news([1, 2])), tmp_path, first, MODEL)
    second = CountingEmbedder()
    assert update_index(news_documents(news([1, 2])), tmp_path, second, "other-model") == (2, 2)
    assert second.encoded == 2
    assert json.loads((tmp_path / META_FILE).read_text())["embed_model"] == "other-model"


def test_full_rebuild_on_request(tmp_path):
    model = CountingEmbedder()
    update_index(news_documents(news([1, 2])), tmp_path, model, MODEL)
    assert update_index(news_documents(news([1, 2])), tmp_path, model, MODEL, full=True) == (2, 2)


def test_index_built_before_meta_file_is_kept(tmp_path):
    model = CountingEmbedder()
    update_index(news_documents(news([1, 2])), tmp_path, model, MODEL)
    (tmp_path / META_FILE).unlink()  # as an index built by the old code
    assert update_index(news_documents(news([1, 2, 3])), tmp_path, model, MODEL) == (1, 3)


def test_interrupted_build_keeps_finished_chunks(tmp_path):
    class FailingEmbedder(CountingEmbedder):
        def encode(self, texts, **kwargs):
            if self.encoded >= 4:
                raise KeyboardInterrupt
            return super().encode(texts, **kwargs)

    with pytest.raises(KeyboardInterrupt):
        update_index(news_documents(news(list(range(1, 11)))), tmp_path, FailingEmbedder(), MODEL, chunk_size=2)
    resumed = CountingEmbedder()
    assert update_index(news_documents(news(list(range(1, 11)))), tmp_path, resumed, MODEL, chunk_size=2) == (6, 10)
    assert resumed.encoded == 6
