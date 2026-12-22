from stock_intelligence.brief.ranking import bm25_scores, rrf


def test_bm25_prefers_documents_with_the_query_terms():
    docs = ["Apple raises guidance after record quarter", "Weather is nice today", "Apple store opens"]
    scores = bm25_scores("apple guidance", docs)
    assert scores.argmax() == 0
    assert scores[1] == 0


def test_rrf_rewards_items_ranked_high_in_several_lists():
    assert rrf([["a", "b", "c"], ["b", "a", "d"], ["b"]])[0] == "b"
    assert set(rrf([["a"], ["z"]])) == {"a", "z"}
