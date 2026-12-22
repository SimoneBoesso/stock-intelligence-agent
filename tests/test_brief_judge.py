"""The judge fails closed, and its score counts missed errors and false alarms."""

import json

import pandas as pd
import pytest

from scripts.evaluation import judge_briefs as jb
from stock_intelligence.brief import judge

CLAIM = {"figure": "net_income", "claim": "Net income rose.", "quote": "Net income increased 1% to $868 million"}


def test_an_unreadable_reply_is_not_an_approval(monkeypatch):
    monkeypatch.setattr(judge, "call_llm", lambda prompt, response_format: "")
    assert judge.judge_claim("card", CLAIM, "passage") is None


GOOD = {"source_is_about": "Beauty, this quarter", "period": "same_quarter", "part": "whole_company",
        "stated_or_follows": True, "direction_correct": True, "amounts_correct": True, "as_large_a_year_before": False}


@pytest.mark.parametrize("answers,verdict", [
    ({}, "supported"),
    ({"part": "part_named_in_sentence"}, "supported"),
    ({"part": "part_not_named_in_sentence"}, "wrong_scope"),
    ({"period": "other_period"}, "wrong_period"),
    ({"direction_correct": False}, "contradicted"),
    ({"amounts_correct": False}, "contradicted"),
    ({"as_large_a_year_before": True}, "not_a_change"),
    ({"stated_or_follows": False}, "not_in_source"),
])
def test_code_draws_the_verdict_from_the_answers(answers, verdict):
    assert judge.Checks(**{**GOOD, **answers}).verdict == verdict


def test_the_judge_sees_card_claim_quote_and_passage(monkeypatch):
    prompts = []

    def reply(prompt, response_format):
        prompts.append(prompt)
        return json.dumps(GOOD)

    monkeypatch.setattr(judge, "call_llm", reply)
    assert judge.judge_claim("THE CARD", CLAIM, "[Under: Beauty] THE PASSAGE").verdict == "supported"
    for text in ("THE CARD", "[Under: Beauty] THE PASSAGE", CLAIM["claim"], CLAIM["quote"]):
        assert text in prompts[0]


def test_score():
    verdicts = pd.DataFrame({"key": list("abcd"), "code_problem": [None, "numbers", None, None],
                             "verdict": ["wrong_scope", "supported", "supported", "minor_cause"]})
    labels = pd.DataFrame({"key": list("abcd"), "label": ["bad", "bad", "good", "good"], "labeler": "ai"})
    table = jb.score(verdicts, labels).set_index("check")
    assert table.loc["code only", "recall"] == 0.5 and table.loc["judge", "recall"] == 0.5
    assert table.loc["code or judge", "recall"] == 1.0 and table.loc["code or judge", "good_rejected"] == 1
    assert table.loc["code or judge", "bad_share_after"] == 0.0
