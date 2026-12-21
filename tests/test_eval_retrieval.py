import pandas as pd

from scripts.evaluation import eval_retrieval as er


def test_score_labels_reports_label_coverage(tmp_path):
    hits = pd.DataFrame(
        [("X", "2026-01-20", "baseline", 1, 1), ("X", "2026-01-20", "baseline", 2, 2),
         ("X", "2026-01-20", "rerank", 1, 1), ("X", "2026-01-20", "rerank", 2, 99)],
        columns=["ticker", "date", "strategy", "rank", "article_id"],
    )
    path = tmp_path / "labels.csv"
    pd.DataFrame({"ticker": "X", "date": "2026-01-20", "article_id": [1, 2], "relevance": [2, 1]}).to_csv(
        path, index=False)

    scores = er.score_labels(hits, path, k=2)

    assert scores.loc["baseline", "mean"] == 1.0
    assert scores.loc["baseline", "coverage"] == 1.0
    assert scores.loc["rerank", "coverage"] == 0.5  # article 99 has no label
    assert scores.loc["rerank", "mean"] < 1.0
