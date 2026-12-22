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


def test_briefs_agree_with_the_reported_result():
    claims = [c for b in data.load_briefs().values() for c in b["claims"]]
    shown = [c for c in claims if c["accepted"]]
    assert (len(claims), len(shown)) == (102, 56)  # docs/results.md, section 4
    assert round(data.share_correct(claims), 2) == 0.74 and data.share_correct(shown) == 49 / 56
    assert all(data.split_quote(c["source"]["text"], c["quote"].strip(" .;,"))[1] for c in shown)


def test_brief_page_runs_for_every_company():
    testing = pytest.importorskip("streamlit.testing.v1")
    app = testing.AppTest.from_file(str(APP), default_timeout=60).run()
    for ticker in data.load_briefs():
        app.selectbox[0].set_value(ticker).run()
        assert not app.exception, ticker


def test_forecast_page_runs_without_errors():
    testing = pytest.importorskip("streamlit.testing.v1")
    app = testing.AppTest.from_file(str(APP), default_timeout=60).run()
    app.switch_page("forecast_page.py").run()
    assert not app.exception
    for status in ("Open", "All"):
        app.selectbox[2].select(status).run()
        assert not app.exception
