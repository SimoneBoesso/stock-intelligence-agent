"""The judge fails closed, and its score counts missed errors and false alarms."""

import json

import pandas as pd
import pytest

from scripts.evaluation import eval_briefs
from stock_intelligence.brief import judge

CLAIM = {"figure": "net_income", "claim": "Net income rose.", "quote": "Net income increased 1% to $868 million"}


def test_an_unreadable_reply_is_not_an_approval(monkeypatch):
    monkeypatch.setattr(judge, "call_llm", lambda prompt, response_format, model: "")
    assert judge.judge_claim("card", CLAIM, "passage") is None


GOOD = {"source_is_about": "Beauty, this quarter", "period": "same_quarter", "part": "whole_company",
        "stated_or_follows": True, "direction_correct": True, "amounts_correct": True}


@pytest.mark.parametrize("answers,verdict", [
    ({}, "supported"),
    ({"part": "part_named_in_sentence"}, "supported"),
    ({"part": "part_not_named_in_sentence"}, "wrong_scope"),
    ({"period": "other_period"}, "wrong_period"),
    ({"direction_correct": False}, "contradicted"),
    ({"amounts_correct": False}, "contradicted"),
    ({"stated_or_follows": False}, "not_in_source"),
])
def test_code_draws_the_verdict_from_the_answers(answers, verdict):
    assert judge.Checks(**{**GOOD, **answers}).verdict == verdict


def test_the_judge_sees_card_claim_quote_and_passage(monkeypatch):
    prompts = []

    def reply(prompt, response_format, model):
        prompts.append(prompt)
        return json.dumps(GOOD)

    monkeypatch.setattr(judge, "call_llm", reply)
    assert judge.judge_claim("THE CARD", CLAIM, "[Under: Beauty] THE PASSAGE").verdict == "supported"
    for text in ("THE CARD", "[Under: Beauty] THE PASSAGE", CLAIM["claim"], CLAIM["quote"]):
        assert text in prompts[0]


def test_score_counts_what_is_shown_at_each_step():
    claims = pd.DataFrame({"key": list("abcd"), "problem": [None, "numbers", None, None],
                           "accepted": [False, False, True, False]})
    labels = pd.DataFrame({"key": list("abcd"), "label": ["bad", "bad", "good", "good"]})
    table = eval_briefs.score(claims, labels).set_index("checks")
    assert table["shown"].tolist() == [4, 3, 1]
    assert table["correct"].tolist() == [2, 2, 1]
    assert table["correct_rejected"].tolist() == [0, 0, 1]
