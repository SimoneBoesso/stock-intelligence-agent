"""Agents and orchestration with a scripted LLM and a fake web search (no network, no API keys)."""

import numpy as np
import pytest
from langchain_core.messages import AIMessage

from stock_intelligence.agents.debate import Thesis, Verdict
from stock_intelligence.agents.react import build_react_agent, transcript
from stock_intelligence.agents.researcher import NewsReport
from stock_intelligence.agents.analyst import QualityReport
from stock_intelligence.agents.sources import Claim, Point, SourceBook, number_in
from stock_intelligence.agents.web import WebSearch
from stock_intelligence.fundamentals import Fundamentals
from stock_intelligence.fundamentals.metrics import compute_metrics
from stock_intelligence.fundamentals.valuation import value_company
from stock_intelligence.orchestrator import graph as orchestration
from stock_intelligence.orchestrator.result import to_dict
from stock_intelligence.orchestrator.rules import allowed_ratings, apply_limits
from stock_intelligence.rag.filings_tool import FilingSearch
from stock_intelligence.rag.search import PassageSearch
from tests.test_fundamentals import company
from tests.test_rag import REPORTS, FakeModel


class ScriptedLLM:
    """Plays the model: tool calls from a script per tool, structured answers by schema.

    One script per tool, because agents with different tools run in parallel threads.
    """

    def __init__(self, tool_calls=None, answers=None):
        self.tool_calls = tool_calls or {}  # tool name -> list of args, one call per turn
        self.answers = answers or {}  # schema -> instance
        self.prompts = []

    def bind_tools(self, tools):
        llm, name = self, tools[0].name

        class Bound:
            def invoke(self, messages):
                llm.prompts.append(messages)
                script = llm.tool_calls.get(name, [])
                calls = [{"name": name, "args": script.pop(0), "id": f"{name}{len(script)}"}] if script else []
                return AIMessage(content="", tool_calls=calls,
                                 usage_metadata={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12})

        return Bound()

    def with_structured_output(self, schema, include_raw=False, **kwargs):
        llm = self

        class Answer:
            def invoke(self, messages):
                llm.prompts.append(messages)
                parsed = llm.answers[schema]
                raw = AIMessage(content="", usage_metadata={"input_tokens": 5, "output_tokens": 1, "total_tokens": 6})
                return {"parsed": parsed, "raw": raw} if include_raw else parsed

        return Answer()


class FakeTavily:
    def search(self, query, **kwargs):
        return {"results": [{"title": "Rival cuts prices", "url": "https://news.example/a",
                             "published_date": "2026-11-01", "content": "A rival cut cloud prices by 10% in October."}]}


def filings():
    return FilingSearch(PassageSearch(REPORTS, FakeModel()), k=2)


def fundamentals_of(margin_cap=400.0):
    table = company()
    market = {"market_cap": margin_cap}
    return Fundamentals("XYZ", "standard", "Software", table, compute_metrics(table, market, "standard"),
                        value_company(table, market, "standard"))


# --- ReAct sub-graph ---
def test_react_agent_stops_at_its_tool_budget():
    from langchain_core.tools import tool

    seen = []

    @tool
    def lookup(query: str) -> str:
        """Look something up."""
        seen.append(query)
        return f"result for {query}"

    llm = ScriptedLLM(tool_calls={"lookup": [{"query": f"q{i}"} for i in range(10)]},
                      answers={NewsReport: NewsReport(findings=[], summary="done")})
    agent = build_react_agent(llm, [lookup], "system", NewsReport, max_tool_calls=3)
    state = agent.invoke({"messages": [("user", "task")], "tool_calls": 0})
    assert seen == ["q0", "q1", "q2"] and state["tool_calls"] == 3
    assert state["result"].summary == "done"
    final = llm.prompts[-1][-1].content  # the answer is asked from a plain transcript
    assert "lookup(query='q2')\nresult for q2" in final and "copy quotes exactly" in final


def test_transcript_without_searches():
    assert transcript([AIMessage(content="no tools")]) == "(no search was made)"


# --- checks ---
def test_claims_are_kept_only_with_their_quote_and_numbers():
    tool = filings()
    tool("cloud revenue")
    web = WebSearch(client=FakeTavily())
    web("rival prices")
    book = SourceBook(fundamentals_of().metrics, tool, web)
    fid = next(k for k, v in tool.cited.items() if "Cloud" in v["text"])
    good = Claim(text="Cloud revenue grew 20%.", source=fid, quote="Cloud revenue grew 20% to $4.5 billion")
    wrong_number = good.model_copy(update={"text": "Cloud revenue grew 25%."})
    invented = good.model_copy(update={"quote": "Cloud revenue tripled in the year with record margins"})
    web_claim = Claim(text="A rival cut prices by 10%.", source="W1",
                      quote="A rival cut cloud prices by 10% in October.")
    wrong_kind = web_claim.model_copy(update={"source": fid})
    checked = book.check_claims([good, wrong_number, invented, wrong_kind], "F")
    assert checked.kept == [good]
    assert [p for _, p in checked.rejected] == ["numbers not in the source: 25", "the quote is not in the passage",
                                                "the quote is not in the passage"]
    assert book.check_claims([web_claim, good], "W").kept == [web_claim]  # an F id is not a web source


def test_points_must_rest_on_the_dossier():
    book = SourceBook(fundamentals_of().metrics)
    roe = book.metrics["M1"]
    shown = f"{roe.value * 100:.0f}"  # rounded: 19.4% may be written 19%
    assert book.check_point(Point(argument=f"ROE averaged {shown}% over ten years.", sources=["M1"])) is None
    assert "M99" in book.check_point(Point(argument="Great.", sources=["M99"]))
    assert "F3" in book.check_point(Point(argument="Great.", sources=["F3"]))  # not a claim that passed
    assert "88" in book.check_point(Point(argument="ROE was 88%.", sources=["M1"]))
    assert book.check_point(Point(argument="Great.", sources=[])) == "no source cited"


def test_valuation_figures_are_citable_and_inline_ids_are_not_numbers():
    from stock_intelligence.fundamentals.valuation import valuation_facts

    f = fundamentals_of()
    facts = valuation_facts(f.valuation)
    assert [x.id for x in facts] == ["V1", "V2", "V3", "V4", "V5"] and "at least 25% for a buy" in facts[3].text()
    book = SourceBook(f.metrics + facts)
    cap = f"{f.valuation.market_cap / 1e9:,.1f}"
    assert book.check_point(Point(argument=f"The market asks ${cap} billion (V3), see also M1.",
                                  sources=["V3", "M1"])) is None


def test_number_in_allows_rounding_and_units():
    assert number_in("37", {"36.9"}) and number_in("7.66", {"7660"}) and not number_in("38", {"36.9"})


# --- limits ---
def test_no_buy_without_a_margin_of_safety():
    expensive = fundamentals_of(margin_cap=1e6)
    allowed, why = allowed_ratings(expensive)
    assert allowed == ["wait", "avoid", "outside_circle"] and "below the 25%" in why
    cheap = fundamentals_of(margin_cap=1.0)
    assert allowed_ratings(cheap)[0][0] == "buy"
    assert apply_limits("buy", allowed) == ("wait", "the judge chose 'buy', not allowed by the numbers: 'wait'")
    assert apply_limits("avoid", allowed) == ("avoid", None)
    assert apply_limits("wait", ["avoid", "outside_circle"])[0] == "avoid"


# --- the whole graph ---
def test_graph_runs_end_to_end(monkeypatch):
    tool = filings()
    monkeypatch.setattr(orchestration, "analyze_fundamentals", lambda ticker: fundamentals_of())
    monkeypatch.setattr(orchestration.FilingSearch, "for_company", classmethod(lambda cls, t, model=None: tool))

    def report_after_search(state_tool):
        fid = next(k for k, v in state_tool.cited.items() if "Cloud" in v["text"])
        return Claim(text="Cloud revenue grew 20%.", source=fid, quote="Cloud revenue grew 20% to $4.5 billion")

    class Answers(dict):  # the analyst's claim depends on the ids the search gave
        def __getitem__(self, schema):
            if schema is QualityReport:
                claim = report_after_search(tool)
                return QualityReport(business=[claim], moat="wide", moat_claims=[], management=[], risks=[],
                                     predictability="high", summary="A cloud business.")
            return dict.__getitem__(self, schema)

    answers = Answers({
        NewsReport: NewsReport(findings=[Claim(text="A rival cut prices by 10%.", source="W1",
                                               quote="A rival cut cloud prices by 10% in October.")],
                               summary="Price war."),
        Thesis: Thesis(points=[Point(argument="Cloud grew 20%.", sources=["F1", "M1"]),
                               Point(argument="Invented 77% growth.", sources=["M1"])]),
        Verdict: Verdict(rating="buy", quality="excellent", summary="Great business.",
                         reasons=[Point(argument="A rival cut prices by 10%.", sources=["W1"])],
                         would_change_mind="A lasting price war."),
    })
    llm = ScriptedLLM(tool_calls={"search_filings": [{"query": "cloud revenue", "section": None}],
                                  "web_search": [{"query": "rival"}]}, answers=answers)
    graph = orchestration.make_graph(llm=llm, web_client=FakeTavily())
    state = orchestration.run_analysis("MSFT", update_data=False, graph=graph)

    assert [s["step"] for s in state["trace"]][:2] == ["data", "fundamentals"]
    assert {s["step"] for s in state["trace"]} == {"data", "fundamentals", "analyst", "researcher", "check",
                                                    "bull", "bear", "judge"}
    assert state["rating"] == "wait" and "not allowed" in state["conflict"]  # market value 400 > intrinsic value
    assert len(state["bull_points"]) == 1 and len(state["rejected_points"]) == 2  # 77% dropped, for both sides
    assert "[W1] (2026-11-01) A rival cut prices by 10%." in state["dossier"]
    result = to_dict(state)
    assert result["sources"]["web"]["W1"]["url"] == "https://news.example/a"
    assert result["claims"]["kept"][0]["source"].startswith("F")
    assert np.isfinite(result["fundamentals"]["valuation"]["base"])


@pytest.mark.parametrize("side", ["bull", "bear"])
def test_advocates_are_told_to_use_only_the_dossier(side):
    from stock_intelligence.agents.debate import run_advocate

    llm = ScriptedLLM(answers={Thesis: Thesis(points=[])})
    run_advocate(llm, side, "Acme", "ACM", "DOSSIER TEXT")
    prompt = llm.prompts[-1][0].content
    assert "DOSSIER TEXT" in prompt and "Use only the facts in the dossier" in prompt and side.upper() in prompt


def test_a_failing_researcher_does_not_stop_the_analysis(monkeypatch):
    tool = filings()
    monkeypatch.setattr(orchestration, "analyze_fundamentals", lambda ticker: fundamentals_of())
    monkeypatch.setattr(orchestration.FilingSearch, "for_company", classmethod(lambda cls, t, model=None: tool))

    class BrokenTavily:
        def search(self, query, **kwargs):
            raise ConnectionError("no network")

    def broken_researcher(*args, **kwargs):
        raise ConnectionError("Tavily is down")

    monkeypatch.setattr(orchestration, "run_researcher", broken_researcher)
    answers = {QualityReport: QualityReport(business=[], moat="narrow", moat_claims=[], management=[], risks=[],
                                            predictability="medium", summary="s"),
               Thesis: Thesis(points=[]),
               Verdict: Verdict(rating="wait", quality="good", summary="s", reasons=[], would_change_mind="x")}
    graph = orchestration.make_graph(llm=ScriptedLLM(answers=answers), web_client=BrokenTavily())
    steps = []
    for kind, payload in orchestration.stream_analysis("MSFT", update_data=False, graph=graph):
        if kind == "step":
            steps.append(payload)
        else:
            state = payload
    researcher = next(s for s in steps if s["step"] == "researcher")
    assert "Tavily is down" in researcher["error"]
    assert state["rating"] == "wait" and state["news"] is None
    assert to_dict(state)["sources"]["web"] == {}



def test_a_malformed_tool_call_is_asked_again():
    from stock_intelligence.agents import react

    report = QualityReport(business=[], moat="narrow", moat_claims=[], management=[], risks=[],
                           predictability="medium", summary="s")

    class Flaky:
        calls = 0

        def bind_tools(self, tools, **kwargs):
            return self

        def with_structured_output(self, *args, **kwargs):
            return type("Answer", (), {"invoke": lambda _, messages: report})()

        def invoke(self, messages):
            Flaky.calls += 1
            if Flaky.calls == 1:
                raise ValueError("Error code: 400 - tool_use_failed: Failed to parse tool call arguments as JSON")
            return react.AIMessage(content="done")

    agent = react.build_react_agent(Flaky(), [], "system", QualityReport, max_tool_calls=1)
    out = agent.invoke({"messages": [react.HumanMessage("go")], "tool_calls": 0})
    assert Flaky.calls == 2 and out["result"] == report
