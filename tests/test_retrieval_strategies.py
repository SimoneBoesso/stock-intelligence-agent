import math

import pandas as pd

from stock_intelligence.evaluation.retrieval_metrics import (
    NOISE_PATTERN,
    RECAP_PATTERN,
    list_metrics,
    mention_aliases,
    mentions,
    ndcg_at_k,
)
from stock_intelligence.rag.strategies import bm25_scores, drop_near_duplicates, rrf


def test_bm25_prefers_documents_with_the_query_terms():
    docs = ["Apple raises guidance after record quarter", "Weather is nice today", "Apple store opens"]
    scores = bm25_scores("apple guidance", docs)
    assert scores.argmax() == 0
    assert scores[1] == 0


def test_rrf_rewards_items_ranked_high_in_several_lists():
    assert rrf([["a", "b", "c"], ["b", "a", "d"], ["b"]])[0] == "b"
    assert set(rrf([["a"], ["z"]])) == {"a", "z"}


def test_near_duplicate_headlines_are_dropped_keeping_the_best_ranked():
    ranked = pd.DataFrame({"text": [
        "Apple Short Interest Climbs After Q4 Earnings\nsummary 1",
        "Apple Short Interest Climbs After Fourth-Quarter Earnings\nsummary 2",
        "Apple unveils new glasses\nsummary 3",
    ]})
    out = drop_near_duplicates(ranked, k=5)
    assert list(out["text"].str[:12]) == ["Apple Short ", "Apple unveil"]


def test_noise_pattern_catches_holdings_items_only():
    assert NOISE_PATTERN.search("$AAPL Shares Sold by Klingman & Associates")
    assert NOISE_PATTERN.search("Meeder Advisory Services Boosts Stake in Apple")
    assert NOISE_PATTERN.search("Apple (AAPL) Sees $338.2 Million in Net ETF Buying on Friday")
    assert not NOISE_PATTERN.search("Apple's Q4 earnings results beat estimates")


def test_mentions_uses_ticker_and_name():
    aliases = mention_aliases("AAPL", "Apple Inc")
    assert mentions("Apple unveils new glasses\nbody", aliases)
    assert mentions("$AAPL hits record\nbody", aliases)
    assert not mentions("Nvidia beats estimates\nApple is mentioned only in the summary", aliases)
    assert mentions("Home Depot raises outlook", mention_aliases("HD", "Home Depot"))
    assert not mentions("Home prices fall", mention_aliases("HD", "Home Depot"))


def test_list_metrics():
    cutoff = pd.Timestamp("2026-12-10", tz="UTC")
    top = pd.DataFrame({
        "text": ["Apple beats estimates\nx", "$AAPL Shares Sold by Fund X\ny"],
        "published_at": pd.to_datetime(["2026-12-09", "2026-12-07"], utc=True),
        "source": ["Yahoo", "Yahoo"],
    })
    m = list_metrics(top, cutoff, mention_aliases("AAPL", "Apple Inc"), k=5)
    assert m["n"] == 2 and m["age_days"] == 2.0 and m["noise"] == 0.5 and m["mention"] == 1.0
    assert m["sources"] == 1 and m["short"] == 1.0


def test_ndcg():
    labels = {"a": 2, "b": 1, "c": 0}
    assert ndcg_at_k(["a", "b", "c"], labels, k=3) == 1.0
    assert ndcg_at_k(["c", "x", "y"], labels, k=3) == 0.0
    assert 0 < ndcg_at_k(["b", "a"], labels, k=3) < 1
    assert math.isnan(ndcg_at_k(["a"], {"a": 0}, k=3))


def test_recap_pattern_catches_daily_price_recaps_only():
    assert RECAP_PATTERN.search("Why Procter & Gamble (PG) Dipped More Than Broader Market Today")
    assert RECAP_PATTERN.search("JPMorgan Chase & Co. (JPM) Up 2.4% Since Last Earnings Report")
    assert not RECAP_PATTERN.search("P&G to Webcast Discussion of Fourth Quarter Earnings Results")
    assert not RECAP_PATTERN.search("Visa (V) Surpasses Q3 Earnings and Revenue Estimates")
