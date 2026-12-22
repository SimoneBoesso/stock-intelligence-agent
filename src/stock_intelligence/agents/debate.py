"""Bull, bear and judge: they read the same dossier and may not bring new facts.

The bull argues for owning the business at today's price, the bear against. The judge weighs both
and gives the rating, within the ratings code allows (see orchestrator.rules).
"""

from __future__ import annotations

from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from stock_intelligence.agents.sources import Point

Rating = Literal["buy", "wait", "avoid", "outside_circle"]
RATINGS: dict[str, str] = {
    "buy": "Buy: an excellent business with a margin of safety of at least 25%",
    "wait": "Wait for a better price: an excellent or good business, but the price is near or above its value",
    "avoid": "Avoid: the business falls short (weak moat, high debt, unstable earnings)",
    "outside_circle": "Outside the circle of competence: the business is too unpredictable to value",
}

ADVOCATE = """You are the {side} in an investment committee that follows Warren Buffett's method. \
The question is whether to buy {company} ({ticker}) at today's market value, to hold for ten years \
or more. {task}

Rules:
- Use only the facts in the dossier, and cite their ids (M metrics, V valuation, F filings, W web) in every point.
- Copy numbers exactly as the dossier writes them; never compute new ones.
- Make 3-5 points, the strongest first. Be specific to this company, no generic statements.

DOSSIER
{dossier}"""
TASKS = {
    "bull": "Make the strongest honest case FOR buying: quality of the business, durability of the moat, "
            "management, and why the price may be reasonable.",
    "bear": "Make the strongest honest case AGAINST buying now: weaknesses, risks, threats to the moat, "
            "and why the price may be too high.",
}

JUDGE = """You chair an investment committee that follows Warren Buffett's method. Decide on \
{company} ({ticker}) for an investor who would hold it for ten years or more. This is a valuation \
of the business against Buffett's criteria at today's price, not a forecast of the stock price.

The ratings code allows for this company (decided from the numbers: {limits}):
{ratings}

Weigh the bull and the bear: which points rest on the strongest facts? Decide two things: the quality \
of the business (Buffett would call it excellent only with a durable moat, high returns on equity \
over many years, little debt and predictable earnings) and the rating. Cite ids for every reason. \
Copy numbers exactly as the dossier writes them: never compute new ones (no price targets, no \
percentages of your own).

DOSSIER
{dossier}

BULL
{bull}

BEAR
{bear}"""


class Thesis(BaseModel):
    points: list[Point] = Field(description="3-5 points, the strongest first")


class Verdict(BaseModel):
    rating: Rating
    quality: Literal["excellent", "good", "weak"] = Field(description="Quality of the business, price aside")
    summary: str = Field(description="2-3 sentences explaining the rating")
    reasons: list[Point] = Field(description="2-4 decisive reasons, each with the ids it rests on")
    would_change_mind: str = Field(
        description="One sentence: what fact would change the rating, with no number of your own")


def points_text(points: list[Point]) -> str:
    return "\n".join(f"- {p.argument} [{', '.join(p.sources)}]" for p in points) or "(no point survived the checks)"


def run_advocate(llm, side: str, company: str, ticker: str, dossier: str) -> tuple[Thesis, object]:
    """(thesis, raw AI message: for the token count)."""
    prompt = ADVOCATE.format(side=side.upper(), company=company, ticker=ticker, task=TASKS[side], dossier=dossier)
    answer = llm.with_structured_output(Thesis, method="json_schema", strict=True, include_raw=True)
    out = answer.invoke([SystemMessage(prompt), HumanMessage(f"Make the {side} case.")])
    return out["parsed"], out["raw"]


def run_judge(llm, company: str, ticker: str, dossier: str, bull: list[Point], bear: list[Point],
              allowed: list[str], limits: str) -> tuple[Verdict, object]:
    ratings = "\n".join(f"- {key}: {RATINGS[key]}" for key in allowed)
    prompt = JUDGE.format(company=company, ticker=ticker, limits=limits, ratings=ratings, dossier=dossier,
                          bull=points_text(bull), bear=points_text(bear))
    answer = llm.with_structured_output(Verdict, method="json_schema", strict=True, include_raw=True)
    out = answer.invoke([SystemMessage(prompt), HumanMessage("Give your verdict.")])
    return out["parsed"], out["raw"]
