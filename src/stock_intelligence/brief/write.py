"""The whole brief, step by step: figures → passages → reasons → checks → text.

A reason is shown only if it passes the checks of the code and then the judge. The rejected ones stay in
the saved brief with the cause of the rejection, so that the checks can be measured.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

from stock_intelligence.brief.card import build_card, render
from stock_intelligence.brief.explain import check_claim, effect_share, explain, fixed_passages, weight_text
from stock_intelligence.brief.judge import ACCEPTED, JUDGE_MODEL, UNREADABLE, judge_claim
from stock_intelligence.brief.passages import PassageSearch, previous_release, quarter_records
from stock_intelligence.config import FILINGS_TEXT_RAW_DIR, XBRL_RAW_DIR
from stock_intelligence.data.xbrl import facts_table
from stock_intelligence.extraction.earnings import EarningsFigures, extract_figures
from stock_intelligence.llm.call import MODEL_NAME

VERSION = "B1"  # stored with every brief: change it when the searches, the prompts or the checks change


def write_brief(company: str, release: dict, embedder, figures: EarningsFigures | None = None) -> dict:
    """``release`` is a saved press release; ``figures`` skips the extraction if already done."""
    ticker, accession = release["ticker"], release["accession_number"]
    facts = facts_table(json.loads((XBRL_RAW_DIR / f"{ticker}.json").read_text()))
    records = [json.loads(p.read_text()) for p in (FILINGS_TEXT_RAW_DIR / ticker).glob("*.json")]

    figures = figures or extract_figures(company, release["text"])
    lines = build_card(figures, release["text"], facts, release["accepted_at"])
    card = render(company, figures, release["accepted_at"], lines)

    before = previous_release(records, accession)
    passages = fixed_passages(
        lines,
        current=PassageSearch(quarter_records(records, accession), embedder, quarter_only=True),
        previous=PassageSearch(quarter_records(records, before), embedder) if before else None,
    )

    claims = []
    for claim in explain(card, passages).claims:
        problem = check_claim(claim, passages, card)
        verdict, about = None, ""
        if problem is None:  # the judge costs a call: only for what the code cannot reject
            checks = judge_claim(card, claim.model_dump(), passages["text"].iloc[claim.passage - 1])
            verdict, about = (checks.verdict, checks.source_is_about) if checks else (UNREADABLE, "")
        claims.append({**claim.model_dump(), "effect_share": effect_share(claim, lines), "problem": problem,
                       "verdict": verdict, "judge_note": about, "accepted": verdict == ACCEPTED})

    return {
        "version": VERSION, "ticker": ticker, "released": release["accepted_at"][:10], "accession_number": accession,
        "writer": MODEL_NAME, "judge": JUDGE_MODEL, "created_at": datetime.now(timezone.utc).isoformat(),
        "card": card, "claims": claims,
        "passages": passages[["search", "text", "url", "form", "section"]].to_dict("records"),
    }


def render_brief(brief: dict) -> str:
    """The brief as Markdown: the card, then the reasons that passed every check."""
    out = [brief["card"], "", "## Why they changed", ""]
    for figure, name in (("revenue", "Revenue"), ("net_income", "Net income")):
        accepted = [c for c in brief["claims"] if c["figure"] == figure and c["accepted"]]
        out.append(f"**{name}**" + ("" if accepted else ": no reason passed the checks"))
        for c in accepted:
            source = brief["passages"][c["passage"] - 1]
            out.append(f"- {c['claim']}{weight_text(c['effect_share'])}")
            out.append(f'  > "{c["quote"]}" ({source["text"].splitlines()[0]}, {source["url"]})')
        out.append("")
    rejected = sum(not c["accepted"] for c in brief["claims"])
    out.append(f"{rejected} of {len(brief['claims'])} reasons written by the LLM were rejected by the checks. "
               "Weights compare the amount in the filing with the change; some amounts are before tax.")
    return "\n".join(out)
