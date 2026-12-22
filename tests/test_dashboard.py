"""The demo must run on the committed sample and agree with the reported result."""

from pathlib import Path

import pytest

from dashboard import data

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


def test_briefs_agree_with_the_reported_result():
    claims = [c for b in data.load_briefs().values() for c in b["claims"]]
    shown = [c for c in claims if c["accepted"]]
    assert (len(claims), len(shown)) == (102, 56)  # docs/results.md, section 4
    assert round(data.share_correct(claims), 2) == 0.74 and data.share_correct(shown) == 49 / 56
    assert all(data.split_quote(c["source"]["text"], c["quote"].strip(" .;,"))[1] for c in shown)


def test_app_runs_for_every_company():
    testing = pytest.importorskip("streamlit.testing.v1")
    app = testing.AppTest.from_file(str(APP), default_timeout=60).run()
    for ticker in data.load_briefs():
        app.selectbox[0].set_value(ticker).run()
        assert not app.exception, ticker
