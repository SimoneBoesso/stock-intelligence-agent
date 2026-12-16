import pandas as pd
import pytest

from stock_intelligence.forward.registry import with_defaults
from stock_intelligence.forward.report import summarize


def test_old_rows_are_live_news_only_forecasts():
    old = pd.DataFrame({"ticker": ["AAPL"], "pred": ["up"]})
    out = with_defaults(old)
    assert out.loc[0, ["mode", "variant"]].tolist() == ["forward", "news"]
    assert pd.isna(out.loc[0, "logreg_pred"])
    assert list(old.columns) == ["ticker", "pred"]  # the input is not modified

    mixed = pd.DataFrame({"mode": ["backfill", None], "variant": ["news_metrics", None]})
    filled = with_defaults(mixed)
    assert filled["mode"].tolist() == ["backfill", "forward"]
    assert filled["variant"].tolist() == ["news_metrics", "news"]


def test_summary_scores_resolved_rows_only():
    out = summarize(pd.DataFrame({
        "pred": ["up", "down", "up", "up"],
        "label": ["up", "up", "down", None],
        "correct": [True, False, False, None],
        "logreg_pred": ["up", "up", None, "up"],
    }))
    assert (out["n_total"], out["n_resolved"], out["n_open"]) == (4, 3, 1)
    assert out["hit_rate"] == pytest.approx(1 / 3) and out["hit_always_up"] == pytest.approx(2 / 3)
    # the logistic baseline is compared only where its prediction was stored
    assert out["logreg_hit"] == 1.0 and out["vs_logreg_n"] == 2 and out["vs_logreg_only_baseline_right"] == 1


def test_summary_without_resolved_rows_has_no_hit_rate():
    out = summarize(pd.DataFrame({"pred": ["up"], "label": [None], "correct": [None], "logreg_pred": ["up"]}))
    assert out == {"n_total": 1, "n_resolved": 0, "n_open": 1}
