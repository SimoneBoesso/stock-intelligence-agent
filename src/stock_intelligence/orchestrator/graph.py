"""The analysis as a LangGraph graph: one state, nodes that each add their part.

    data ─► fundamentals ─┬─► analyst (ReAct + search_filings) ──┐
                          └─► researcher (ReAct + web_search) ───┴─► check ─┬─► bull ─┐
                                                                            └─► bear ─┴─► judge ─► END

The analyst and the researcher run in parallel, then the bull and the bear. ``check`` is code, not an
LLM: it drops the claims whose quote or numbers are not in their source, and writes the dossier.
The judge only sees the points of bull and bear that rest on facts of the dossier; code then applies
the limits of orchestrator.rules. Every node appends a step to the trace (time, tool calls, tokens).
"""

from __future__ import annotations

import operator
import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from stock_intelligence.agents.analyst import run_analyst
from stock_intelligence.agents.debate import run_advocate, run_judge
from stock_intelligence.agents.react import usage
from stock_intelligence.agents.researcher import run_researcher
from stock_intelligence.agents.sources import SourceBook, number_in
from stock_intelligence.agents.web import WebSearch
from stock_intelligence.config import load_universe
from stock_intelligence.data.ensure import ensure_data
from stock_intelligence.fundamentals import analyze_fundamentals
from stock_intelligence.fundamentals.valuation import valuation_facts
from stock_intelligence.llm.chat import chat_model, model_name
from stock_intelligence.orchestrator.dossier import build_dossier
from stock_intelligence.orchestrator.rules import allowed_ratings, apply_limits
from stock_intelligence.rag.filings_tool import FilingSearch
from stock_intelligence.rag.quotes import numbers


class AnalysisState(TypedDict, total=False):
    ticker: str
    company: str
    update_data: bool
    data_status: Any
    fundamentals: Any
    filings: Any  # FilingSearch: the passages the analyst saw (F ids)
    web: Any  # WebSearch: the pages the researcher saw (W ids)
    quality: Any
    news: Any
    book: Any  # SourceBook
    quality_checked: Any
    news_checked: Any
    dossier: str
    bull: Any
    bear: Any
    bull_points: list
    bear_points: list
    rejected_points: list
    allowed: list
    limits: str
    verdict: Any
    rating: str
    conflict: str | None
    verdict_problems: list
    trace: Annotated[list, operator.add]


def _step(name: str, started: float, **extra) -> dict:
    return {"trace": [{"step": name, "seconds": round(time.perf_counter() - started, 2), **extra}]}


def traced(name: str) -> Callable:
    """Time a node and record it; the node may return "_trace" with tool calls and tokens."""
    def wrap(node: Callable) -> Callable:
        def run(state: AnalysisState) -> dict:
            started = time.perf_counter()
            update = node(state)
            extra = update.pop("_trace", {})
            return {**update, **_step(name, started, **extra)}
        return run
    return wrap


def make_graph(llm=None, web_client=None, embedder=None):
    """Compiled graph. The arguments replace the real models and services (tests)."""
    large = llm or chat_model("large")

    @traced("data")
    def data(state: AnalysisState) -> dict:
        status = ensure_data(state["ticker"]) if state.get("update_data", True) else None
        return {"data_status": status,
                "company": load_universe()["names"].get(state["ticker"], state["ticker"]),
                "_trace": {"downloaded": status.downloaded if status else []}}

    @traced("fundamentals")
    def fundamentals(state: AnalysisState) -> dict:
        f = analyze_fundamentals(state["ticker"])
        allowed, limits = allowed_ratings(f)
        return {"fundamentals": f, "allowed": allowed, "limits": limits,
                "_trace": {"metrics": len(f.metrics), "allowed": allowed}}

    @traced("analyst")
    def analyst(state: AnalysisState) -> dict:
        filings = FilingSearch.for_company(state["ticker"], model=embedder)
        metrics_text = "\n".join(m.text() for m in state["fundamentals"].metrics)
        out = run_analyst(large, filings, state["company"], state["ticker"], metrics_text)
        return {"quality": out["report"], "filings": filings,
                "_trace": {"tool_calls": out["tool_calls"], **usage(out["messages"])}}

    @traced("researcher")
    def researcher(state: AnalysisState) -> dict:
        web = WebSearch(client=web_client)
        out = run_researcher(large, web, state["company"], state["ticker"])
        return {"news": out["report"], "web": web,
                "_trace": {"tool_calls": out["tool_calls"], **usage(out["messages"])}}

    @traced("check")
    def check(state: AnalysisState) -> dict:
        f = state["fundamentals"]
        book = SourceBook(f.metrics + valuation_facts(f.valuation), state["filings"], state["web"])
        quality_checked = book.check_claims(state["quality"].claims(), "F")
        news_checked = book.check_claims(state["news"].findings, "W")
        dossier = build_dossier(state["company"], state["ticker"], state["fundamentals"], state["quality"],
                                state["filings"].cited, quality_checked.kept, state["news"],
                                state["web"].cited, news_checked.kept)
        kept = len(quality_checked.kept) + len(news_checked.kept)
        rejected = len(quality_checked.rejected) + len(news_checked.rejected)
        return {"book": book, "quality_checked": quality_checked, "news_checked": news_checked,
                "dossier": dossier, "_trace": {"claims_kept": kept, "claims_rejected": rejected}}

    def advocate(side: str) -> Callable:
        @traced(side)
        def node(state: AnalysisState) -> dict:
            thesis, raw = run_advocate(large, side, state["company"], state["ticker"], state["dossier"])
            return {side: thesis, "_trace": usage([raw])}
        return node

    @traced("judge")
    def judge(state: AnalysisState) -> dict:
        book: SourceBook = state["book"]
        kept, rejected = {"bull": [], "bear": []}, []
        for side in ("bull", "bear"):
            for point in state[side].points:
                problem = book.check_point(point)
                (rejected.append((side, point, problem)) if problem else kept[side].append(point))
        verdict, raw = run_judge(large, state["company"], state["ticker"], state["dossier"], kept["bull"],
                                 kept["bear"], state["allowed"], state["limits"])
        rating, conflict = apply_limits(verdict.rating, state["allowed"])
        # the verdict is kept whatever happens, but a reason that does not rest on the dossier is flagged
        verdict_problems = [f"reason {i}: {problem}" for i, reason in enumerate(verdict.reasons, start=1)
                            if (problem := book.check_point(reason))]
        invented = [n for n in numbers(verdict.would_change_mind) if not number_in(n, numbers(state["dossier"]))]
        if invented:
            verdict_problems.append(f"'would change the rating': numbers not in the dossier: {', '.join(invented)}")
        return {"verdict": verdict, "rating": rating, "conflict": conflict, "verdict_problems": verdict_problems,
                "bull_points": kept["bull"],
                "bear_points": kept["bear"], "rejected_points": rejected,
                "_trace": {"points_kept": len(kept["bull"]) + len(kept["bear"]), "points_rejected": len(rejected),
                           "verdict_problems": len(verdict_problems), **usage([raw])}}

    graph = StateGraph(AnalysisState)
    for name, node in [("data", data), ("fundamentals", fundamentals), ("analyst", analyst),
                       ("researcher", researcher), ("check", check), ("bull", advocate("bull")),
                       ("bear", advocate("bear")), ("judge", judge)]:
        graph.add_node(name, node)
    graph.add_edge(START, "data")
    graph.add_edge("data", "fundamentals")
    graph.add_edge("fundamentals", "analyst")
    graph.add_edge("fundamentals", "researcher")
    graph.add_edge(["analyst", "researcher"], "check")  # waits for both
    graph.add_edge("check", "bull")
    graph.add_edge("check", "bear")
    graph.add_edge(["bull", "bear"], "judge")
    graph.add_edge("judge", END)
    return graph.compile()


def run_analysis(ticker: str, update_data: bool = True, graph=None) -> AnalysisState:
    graph = graph or make_graph()
    state = graph.invoke({"ticker": ticker, "update_data": update_data, "trace": []})
    state["models"] = {"large": model_name("large")}
    state["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return state
