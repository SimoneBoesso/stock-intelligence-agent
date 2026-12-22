"""The analyst: reads the company's filings (RAG) and judges what numbers cannot show.

Buffett's qualitative questions: is the business understandable and predictable, does it have a
durable competitive advantage (a "moat"), does management allocate capital well, what can go wrong.
"""

from __future__ import annotations

from typing import Literal

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from stock_intelligence.agents.react import build_react_agent
from stock_intelligence.agents.sources import Claim
from stock_intelligence.rag.filings_tool import FilingSearch, Section

MAX_SEARCHES = 10

SYSTEM = """You are an equity analyst who applies Warren Buffett's method. You study {company} ({ticker}) \
from its latest SEC filings: the annual report (10-K) and the quarterly reports after it.

Use the search_filings tool to find what the filings say about:
1. the business: what it sells, to whom, how it makes money;
2. the moat: brand, switching costs, network effects, cost advantages, patents or licences, and how \
durable they are against competitors;
3. management and capital allocation: investments, acquisitions, buybacks, dividends, debt;
4. the main risks to the business over the next ten years.

Search several times with specific questions (at most {max_searches} searches). Every claim must cite \
the id of the passage it comes from (F1, F2, ...) and copy one sentence of it exactly. Do not use \
anything you know from outside the passages. If the filings do not answer a question, say so in \
the summary rather than guessing.

The ten-year numbers, computed by code (you may refer to them, do not recompute them):
{metrics}"""


class QualityReport(BaseModel):
    business: list[Claim] = Field(description="2-4 claims: what the company does and how it makes money")
    moat: Literal["wide", "narrow", "none"] = Field(description="Durable competitive advantage")
    moat_claims: list[Claim] = Field(description="2-5 claims supporting the moat rating")
    management: list[Claim] = Field(description="1-4 claims on capital allocation and management")
    risks: list[Claim] = Field(description="2-5 claims on the main long-term risks")
    predictability: Literal["high", "medium", "low"] = Field(
        description="Can its earnings ten years from now be estimated with some confidence?")
    summary: str = Field(description="3-5 sentences: the business as Buffett would see it, and what is unclear")

    def claims(self) -> list[Claim]:
        return [*self.business, *self.moat_claims, *self.management, *self.risks]


def filings_tool(search: FilingSearch):
    @tool("search_filings", description=search.description)
    def search_filings(query: str, section: Section | None = None) -> str:
        return search(query, section)

    return search_filings


def run_analyst(llm, search: FilingSearch, company: str, ticker: str, metrics_text: str) -> dict:
    """{"report": QualityReport, "messages": [...], "tool_calls": n}."""
    system = SYSTEM.format(company=company, ticker=ticker, max_searches=MAX_SEARCHES, metrics=metrics_text)
    agent = build_react_agent(llm, [filings_tool(search)], system, QualityReport, MAX_SEARCHES)
    state = agent.invoke({"messages": [HumanMessage(f"Analyse {company} ({ticker}).")], "tool_calls": 0},
                         {"recursion_limit": 4 * MAX_SEARCHES})
    return {"report": state["result"], "messages": state["messages"], "tool_calls": state["tool_calls"]}
