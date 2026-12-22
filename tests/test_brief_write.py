"""The whole brief with fake LLM replies: only the reasons that pass code and judge are shown."""

import json

import pytest

from stock_intelligence.brief import explain, judge, write
from stock_intelligence.extraction.earnings import EarningsFigures

RELEASE = {"ticker": "XYZ", "accession_number": "q3", "accepted_at": "2026-10-28T20:00:00Z",
           "text": "Net revenue $ 1,190 $ 1,000\nNet income $ 200 $ 100"}
FILING = {"ticker": "XYZ", "cik": "1", "form": "8-K", "accession_number": "q3", "primary_document": "d.htm",
          "accepted_at": "2026-10-28T20:00:00Z", "items": "2.02", "sections": [{"name": "Press release", "text": (
              "In the third quarter revenue increased due to higher cloud sales. "
              "For the nine months revenue increased due to lower returns.")}]}
FIGURES = EarningsFigures(period_end="2026-09-30", revenue=1.19e9, net_income=2e8, eps_diluted=None)
CHECKS = {"source_is_about": "cloud", "period": "same_quarter", "part": "whole_company",
          "stated_or_follows": True, "direction_correct": True, "amounts_correct": True}


@pytest.fixture
def data(tmp_path, monkeypatch):
    (tmp_path / "XYZ").mkdir()
    (tmp_path / "XYZ" / "q3.json").write_text(json.dumps(FILING))
    (tmp_path / "XYZ.json").write_text(json.dumps({"facts": {}}))
    monkeypatch.setattr(write, "FILINGS_TEXT_RAW_DIR", tmp_path)
    monkeypatch.setattr(write, "XBRL_RAW_DIR", tmp_path)
    claims = [("Cloud sales raised revenue.", "revenue increased due to higher cloud sales"),
              ("Lower returns raised revenue.", "revenue increased due to lower returns")]
    reply = {"claims": [{"figure": "revenue", "claim": c, "passage": 1, "quote": q, "effect_millions": None}
                        for c, q in claims], "not_found": ["net_income"]}
    monkeypatch.setattr(explain, "call_llm", lambda prompt, response_format: json.dumps(reply))


@pytest.mark.parametrize("answers,shown", [({}, True), ({"direction_correct": False}, False)])
def test_only_reasons_that_pass_every_check_are_shown(data, monkeypatch, answers, shown):
    judged = []

    def reply(prompt, response_format, model):
        judged.append(model)
        return json.dumps({**CHECKS, **answers})

    monkeypatch.setattr(judge, "call_llm", reply)
    brief = write.write_brief("Xyz", RELEASE, None, FIGURES)
    assert judged == [judge.JUDGE_MODEL]  # the reason about nine months was rejected by code, without a call
    assert "longer period" in brief["claims"][1]["problem"]
    text = write.render_brief(brief)
    assert ("Cloud sales raised revenue." in text) == shown
    assert "Lower returns" not in text and "**Net income**: no reason passed the checks" in text
    assert f"{1 if shown else 2} of 2 reasons" in text
