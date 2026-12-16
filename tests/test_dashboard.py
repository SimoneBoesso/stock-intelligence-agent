"""The demo must run on the committed sample and agree with the stored labels."""

from pathlib import Path

import pytest

from dashboard import data

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


def test_chart_window_agrees_with_stored_labels():
    closes, forecasts = data.load_closes(), data.load_forecasts()
    resolved = forecasts[forecasts["label"].notna()]
    assert len(resolved) > 0
    for _, row in resolved.iterrows():
        window = data.forecast_window(closes, row["ticker"], row["forecast_date"])
        assert window.attrs["days_elapsed"] == data.HORIZON_DAYS
        beats_spy = window[row["ticker"]].iloc[-1] > window["SPY"].iloc[-1]
        assert ("up" if beats_spy else "down") == row["label"], (row["ticker"], row["forecast_date"])


def test_almost_every_cited_source_is_in_the_sample():
    forecasts, news = data.load_forecasts(), data.load_news()
    found = [f for _, row in forecasts.iterrows() for f in data.cited_articles(row, news)["found"]]
    assert sum(found) / len(found) > 0.95


def test_app_runs_without_errors():
    testing = pytest.importorskip("streamlit.testing.v1")
    app = testing.AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    for status in ("Open", "All"):
        app.selectbox[2].select(status).run()
        assert not app.exception
