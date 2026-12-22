"""The dashboard must run, without API keys, on every analysis of the demo."""

from pathlib import Path

import pytest

from dashboard import data

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


def test_every_company_has_a_name():
    assert len(data.companies()) == 20 and data.companies()["BRK-B"] == "Berkshire Hathaway"


def test_split_quote_and_formats():
    assert data.split_quote("Sales  rose 5%. Costs fell.", "sales rose 5%") == ("", "Sales rose 5%", ". Costs fell.")
    assert data.split_quote("Text", None) == ("Text", "", "")
    assert data.split_quote("A b c. D e f g.", "a b... d e f g")[1] == "D e f g"
    assert data.fmt(0.123, "%") == "12.3%" and data.fmt(3.4e12, "USD") == "$3,400B" and data.fmt(None, "x") == "n/a"


def test_facts_cover_every_cited_id():
    for ticker, result in data.load_analyses(data.SAMPLE_DIR).items():
        facts = data.facts(result)
        cited = {s for side in ("bull", "bear") for p in result[side] for s in p["sources"]}
        cited |= {c["source"] for c in result["claims"]["kept"]}
        assert cited <= set(facts), ticker


def test_app_runs_for_every_company():
    testing = pytest.importorskip("streamlit.testing.v1")
    app = testing.AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    for ticker in data.companies():
        app.selectbox[0].set_value(ticker).run()
        assert not app.exception, ticker
