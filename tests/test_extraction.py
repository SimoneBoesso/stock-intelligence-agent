"""Extraction of quarterly figures from press releases, scored against XBRL (no network, no LLM)."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from stock_intelligence.data import xbrl
from stock_intelligence.extraction import earnings as ex


def fact(start, end, val, filed, form="10-Q"):
    return {"start": start, "end": end, "val": val, "filed": filed, "form": form}


COMPANYFACTS = {"facts": {"us-gaap": {
    "Revenues": {"units": {"USD": [
        fact("2026-01-01", "2026-03-31", 100e9, "2026-05-01"),
        fact("2025-01-01", "2025-09-30", 270e9, "2025-11-01"),  # 9 months
        fact("2025-01-01", "2025-12-31", 380e9, "2026-02-20", "10-K"),  # full year
    ]}},
    "NetIncomeLoss": {"units": {"USD": [
        fact("2026-01-01", "2026-03-31", 25e9, "2026-05-01"),
        fact("2026-01-01", "2026-03-31", 26e9, "2026-08-01"),  # restated later: the latest filing wins
    ]}},
    "EarningsPerShareDiluted": {"units": {"USD/shares": [
        fact("2026-01-01", "2026-03-31", 2.01, "2026-05-01"),
        fact("2025-01-01", "2025-12-31", 7.5, "2026-02-20", "10-K"),
    ]}},
}}}


@pytest.fixture()
def facts():
    return xbrl.facts_table(COMPANYFACTS)


# --- ground truth ---
def test_quarter_end_is_the_last_one_before_the_release(facts):
    assert xbrl.quarter_end_before(facts, "2026-04-30") == pd.Timestamp("2026-03-31")
    assert xbrl.quarter_end_before(facts, "2026-01-29") == pd.Timestamp("2025-12-31")
    assert xbrl.quarter_end_before(facts, "2026-03-31") is None  # same day: quarter not over before
    assert xbrl.quarter_end_before(facts, "2026-09-01") is None  # too long after any quarter


def test_quarter_values_direct_restated_and_derived_q4(facts):
    q1 = pd.Timestamp("2026-03-31")
    assert xbrl.quarter_value(facts, "revenue", q1) == (100e9, "Revenues", "quarter")
    assert xbrl.quarter_value(facts, "net_income", q1)[0] == 26e9
    q4 = pd.Timestamp("2025-12-31")
    assert xbrl.quarter_value(facts, "revenue", q4) == (110e9, "Revenues", "year_minus_9m")
    assert xbrl.quarter_value(facts, "eps_diluted", q4) == (None, "", "none")  # EPS is not additive


# --- scoring ---
@pytest.mark.parametrize("field,pred,truth,status", [
    ("revenue", 111.2e9, 111_184e6, "correct"),  # rounded to $0.1 billion
    ("revenue", 111_184.0, 111_184e6, "scale_error"),  # "in millions" missed
    ("net_income", -5e9, 5e9, "sign_error"),
    ("net_income", 4e9, 5e9, "wrong"),
    ("eps_diluted", 2.01, 2.0149, "correct"),
    ("eps_diluted", 2.05, 2.01, "wrong"),
    ("eps_diluted", None, 2.01, "missing"),
    ("eps_diluted", 1.9, None, "no_truth"),
])
def test_field_status(field, pred, truth, status):
    assert ex.field_status(field, pred, truth) == status


def test_numbers_written_as_text_are_accepted():
    f = ex.EarningsFigures.model_validate({"period_end": "2026-03-28", "revenue": "111,200,000,000",
                                           "net_income": None, "eps_diluted": "$2.01"})
    assert f.revenue == 111.2e9 and f.eps_diluted == 2.01 and f.net_income is None


def test_extract_retries_once_on_invalid_json(monkeypatch):
    replies = iter(["not json", '```json\n{"period_end": "2026-03-28", "revenue": 1e9, '
                                '"net_income": null, "eps_diluted": 0.5}\n```'])
    monkeypatch.setattr(ex, "call_llm", lambda prompt: next(replies))
    assert ex.extract_figures("Apple Inc", "text").eps_diluted == 0.5
    monkeypatch.setattr(ex, "call_llm", lambda prompt: "never json")
    with pytest.raises(RuntimeError):
        ex.extract_figures("Apple Inc", "text")


# --- evaluation script, end to end ---
def test_eval_extraction_scores_and_resumes(tmp_path, monkeypatch, capsys):
    from scripts.evaluation import eval_extraction as ev

    releases, xbrl_dir = tmp_path / "pr", tmp_path / "xbrl"
    (releases / "AAPL").mkdir(parents=True)
    xbrl_dir.mkdir()
    (xbrl_dir / "AAPL.json").write_text(json.dumps(COMPANYFACTS))
    texts = {"a-q1": "Revenue $100.0 billion. Net income 26,000. Diluted EPS $2.01.",
             "a-q4": "Quarterly revenue of $110.0 billion."}
    for acc, accepted in [("a-q1", "2026-04-30T20:30:00.000Z"), ("a-q4", "2026-01-29T21:30:00.000Z")]:
        (releases / "AAPL" / f"{acc}.json").write_text(json.dumps(
            {"ticker": "AAPL", "accession_number": acc, "accepted_at": accepted, "text": texts[acc]}))
    monkeypatch.setattr(ev, "PRESS_RELEASES_RAW_DIR", releases)
    monkeypatch.setattr(ev, "XBRL_RAW_DIR", xbrl_dir)
    monkeypatch.setattr(ev, "load_universe", lambda: {"tickers": ["AAPL"], "names": {"AAPL": "Apple Inc"}})
    answers = {
        "2026-04": ex.EarningsFigures(period_end="2026-03-31", revenue=100e9, net_income=26e3, eps_diluted=2.01),
        "2026-01": ex.EarningsFigures(period_end="2025-12-31", revenue=110e9, net_income=None, eps_diluted=7.5),
    }
    calls = []

    def fake_extract(company, text):
        calls.append(company)
        return answers["2026-04" if len(calls) == 2 else "2026-01"]  # cases are sorted oldest first

    monkeypatch.setattr(ev, "extract_figures", fake_extract)
    args = SimpleNamespace(tickers=None, max_calls=None, sleep=0)
    rows = ev.run(args, tmp_path / "out.parquet")
    status = rows.set_index(["accession_number", "field"])["status"]
    assert status["a-q1", "revenue"] == "correct" and status["a-q1", "net_income"] == "scale_error"
    assert status["a-q4", "revenue"] == "correct" and status["a-q4", "eps_diluted"] == "no_truth"
    assert status["a-q4", "net_income"] == "no_truth"  # no net income for Q4 in the fixture
    assert rows.drop_duplicates("accession_number")["period_ok"].all()
    results = ev.report(rows)
    assert results["revenue_accuracy"] == 1.0 and results["eps_diluted_accuracy"] == 1.0
    assert ev.run(args, tmp_path / "out.parquet").shape == rows.shape and len(calls) == 2  # resumed: no new calls

    # protocol v2: a value that is not in the press release is left out, v1 kept alongside
    (releases / "AAPL" / "a-q1.json").write_text(json.dumps(
        {"ticker": "AAPL", "accession_number": "a-q1", "accepted_at": "2026-04-30T20:30:00.000Z",
         "text": "Revenue $100.0 billion. Diluted EPS $2.01."}))
    rescored = ev.rescore(rows, ["AAPL"]).set_index(["accession_number", "field"])
    assert rescored.loc[("a-q1", "net_income"), "status"] == "not_in_text"
    assert rescored.loc[("a-q1", "net_income"), "status_v1"] == "scale_error"
    v2 = ev.report(rescored.reset_index())
    assert v2["net_income_accuracy"] != v2["net_income_accuracy"]  # NaN: the only verifiable field left out
    assert v2["revenue_accuracy"] == 1.0
    assert v2["net_income_accuracy_v1"] == 0.0


def test_value_in_text_recognises_the_usual_formats():
    assert ex.value_in_text("revenue", 15_423e6, "Net revenues   $ 15,423   $ 14,000")
    assert ex.value_in_text("revenue", 111_184e6, "quarterly revenue of $111.2 billion")
    assert ex.value_in_text("net_income", -2_150e6, "Net loss (2,150)")
    assert ex.value_in_text("eps_diluted", 0.52, "diluted EPS of $0.52")
    assert not ex.value_in_text("revenue", 15_423e6, "revenue 115,423 and 15,4231")
    assert not ex.value_in_text("eps_diluted", 0.52, "growth of 1.524")


def test_not_in_text_comes_before_the_comparison():
    assert ex.field_status("revenue", None, 61_406e6, "Operating earnings were $11.2 billion") == "not_in_text"
    assert ex.field_status("revenue", None, 61_406e6) == "missing"  # protocol v1: no text, no exclusion
    assert ex.field_status("revenue", 61.4e9, 61_406e6, "Revenues $61.4 billion") == "correct"
