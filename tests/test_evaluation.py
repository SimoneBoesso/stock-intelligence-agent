import pandas as pd
import pytest

from scripts.evaluation.eval_independent import score
from stock_intelligence.evaluation.stats import compare_paired, mcnemar_p, wilson


def test_wilson_interval():
    low, high = wilson(8, 10)
    assert (low, high) == pytest.approx((0.4902, 0.9433), abs=1e-4)
    assert wilson(0, 10)[0] == pytest.approx(0)  # stays inside [0, 1], unlike the normal approximation
    assert pd.Series(wilson(0, 0)).isna().all()


def test_mcnemar_uses_only_the_disagreements():
    assert mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(5, 5) == 1.0
    assert mcnemar_p(0, 5) == pytest.approx(2 / 2**5)
    assert mcnemar_p(1, 7) == mcnemar_p(7, 1) == pytest.approx(2 * (1 + 8) / 2**8)


def test_compare_paired_counts_only_disagreements():
    label = pd.Series(["up", "up", "down", "down"])
    llm = pd.Series(["up", "down", "down", "up"])
    logreg = pd.Series(["up", "up", "up", "up"])
    assert compare_paired(label, llm, logreg) == {
        "n": 4, "agree": 2, "only_llm_right": 1, "only_baseline_right": 1,
    }


def make_preds() -> pd.DataFrame:
    """Four scorable rows, one without a label and one where an LLM call failed."""
    return pd.DataFrame({
        "ticker": "AAPL",
        "date": [f"2026-01-0{i}" for i in range(1, 7)],
        "label": ["up", "up", "up", "down", None, "up"],
        "pred_always_up": "up",
        "pred_logreg": ["up", "up", "down", "down", "up", "up"],
        "pred_llm_news": ["up", "down", "down", "down", "up", None],
        "pred_llm_news_metrics": ["up", "up", "up", "down", "up", "up"],
        "conf_llm_news": [0.55, 0.65, 0.65, 0.9, 0.9, None],
        "conf_llm_news_metrics": 0.8,
    })


def test_score_uses_the_same_complete_rows_for_every_arm():
    results = score(make_preds())
    hits = {arm: results[arm] for arm in ("always_up", "logreg", "llm_news", "llm_news_metrics")}
    assert hits == {"always_up": 0.75, "logreg": 0.75, "llm_news": 0.5, "llm_news_metrics": 1.0}
    assert results["always_up_balacc"] == 0.5  # always "up" knows nothing: 100% on up, 0% on down
    assert results["llm_news_balacc"] == pytest.approx((1 / 3 + 1) / 2)
    assert results["llm_news_vs_logreg_p"] == 1.0


def test_score_without_labels_is_empty():
    assert score(make_preds().assign(label=None)) == {}
