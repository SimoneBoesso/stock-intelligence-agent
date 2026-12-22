"""The researcher: what happened lately that the last annual report does not tell (web, Tavily)."""

from __future__ import annotations

from datetime import date

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from stock_intelligence.agents.react import build_react_agent
from stock_intelligence.agents.sources import Claim
from stock_intelligence.agents.web import WebSearch

MAX_SEARCHES = 5

SYSTEM = """You research recent news about {company} ({ticker}) for an investor who follows Warren \
Buffett's method. Today is {today}. The investor already has the company's SEC filings; you look \
for what happened in the last twelve months that matters for the business over the next ten years:
competition and market share, lawsuits and regulation, changes of management, large acquisitions or \
investments, problems with products or customers, guidance from the company.

Use the web_search tool with specific questions (at most {max_searches} searches). Prefer recent pages \
and reputable sources (company releases, regulators, major newspapers and news agencies). Ignore \
stock price commentary and price targets: they say what the market thinks, not what the business is. \
Every finding must cite the id of the page (W1, W2, ...) and copy one sentence of it exactly."""


class NewsReport(BaseModel):
    findings: list[Claim] = Field(description="3-8 findings, the most important first")
    summary: str = Field(description="2-4 sentences: what changed lately, and whether it matters for the long term")


def web_tool(search: WebSearch):
    @tool("web_search", description=search.description)
    def web_search(query: str) -> str:
        return search(query)

    return web_search


def run_researcher(llm, search: WebSearch, company: str, ticker: str, today: date | None = None) -> dict:
    """{"report": NewsReport, "messages": [...], "tool_calls": n}."""
    system = SYSTEM.format(company=company, ticker=ticker, today=today or date.today(), max_searches=MAX_SEARCHES)
    agent = build_react_agent(llm, [web_tool(search)], system, NewsReport, MAX_SEARCHES)
    state = agent.invoke({"messages": [HumanMessage(f"Research {company} ({ticker}).")], "tool_calls": 0},
                         {"recursion_limit": 4 * MAX_SEARCHES})
    return {"report": state["result"], "messages": state["messages"], "tool_calls": state["tool_calls"]}
