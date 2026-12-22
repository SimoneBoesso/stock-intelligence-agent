"""Streamlit dashboard: would Buffett buy this company at today's price, and why.

    streamlit run dashboard/app.py

Shows the saved analyses (the demo: data/sample/analyses, no API keys needed). On a machine with
GROQ_API_KEY, TAVILY_API_KEY and SEC_USER_AGENT in .env, it can also run a new analysis live.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # Streamlit only adds this file's folder
from dashboard import data  # noqa: E402

REPO_URL = "https://github.com/SimoneBoesso/stock-intelligence-agent"
BLUE, GREY = "#257de0", "#9c9c9c"
STEPS = ["data", "fundamentals", "analyst", "researcher", "check", "bull", "bear", "judge"]
STEP_LABELS = {"data": "Data: SEC filings, XBRL, prices", "fundamentals": "Metrics and intrinsic value (code)",
               "analyst": "Analyst reads the filings (RAG)", "researcher": "Researcher searches the web",
               "check": "Code checks every quote", "bull": "Bull argues for", "bear": "Bear argues against",
               "judge": "Judge decides"}


def plain(text: str) -> str:
    """Text shown as it is: Streamlit reads "$...$" as a formula and other signs as formatting."""
    for sign in "\\$*_[]~`#<>":
        text = text.replace(sign, "\\" + sign)
    return text


# --- pieces ---
def show_fact(fid: str, fact: dict | None) -> None:
    if fact is None:
        st.markdown(f"**{fid}**: not in the dossier")
        return
    st.markdown(f"**{fid} · {plain(fact['title'])}**")
    if fact["kind"] in ("metric", "valuation"):
        st.markdown(plain(fact["text"]))
    elif fact["text"]:
        before, quote, after = data.split_quote(fact["text"], fact["quote"])
        st.markdown(f"{plain(before)}**:blue-background[{plain(quote)}]**{plain(after)}" if quote
                    else plain(fact["text"]))
    elif fact["quote"]:
        st.markdown(f"> {plain(fact['quote'])}")
    if fact["url"]:
        st.markdown(f"[Open the source]({fact['url']})")


def sources(ids: list[str], facts: dict) -> None:
    """A small button listing the cited facts: click it to read each metric, passage or page."""
    ids = [i.strip("[] ") for i in ids]
    with st.popover(f"Sources: {' · '.join(ids)}"):
        for i, fid in enumerate(ids):
            if i:
                st.divider()
            show_fact(fid, facts.get(fid))


def rating_badge(result: dict) -> None:
    label, icon, color = data.RATINGS[result["rating"]]
    quality = result["verdict"]["quality"]
    st.markdown(f"<div style='font-size:1.6rem;font-weight:600;color:{color}'>{icon} {label}</div>"
                f"<div style='color:#666'>Quality of the business: <b>{quality}</b></div>", unsafe_allow_html=True)


def valuation_chart(v: dict) -> alt.Chart:
    rows = [("Intrinsic value, prudent", v["prudent"], "estimate"), ("Intrinsic value, base", v["base"], "estimate"),
            ("Market value today", v["market_cap"], "market")]
    frame = pd.DataFrame([(n, (x or 0) / 1e9, k) for n, x, k in rows], columns=["what", "billions", "kind"])
    frame["label"] = frame["billions"].map(lambda x: f"${x:,.0f}B")
    base = alt.Chart(frame).encode(
        y=alt.Y("what:N", sort=None, title=None, axis=alt.Axis(labelLimit=200)),
        x=alt.X("billions:Q", title="USD billions", axis=alt.Axis(grid=False),
                scale=alt.Scale(domainMax=float(frame["billions"].max()) * 1.25)))  # room for the labels
    bars = base.mark_bar(cornerRadiusEnd=4, height=20).encode(
        color=alt.Color("kind:N", scale=alt.Scale(domain=["estimate", "market"], range=[BLUE, GREY]), legend=None),
        tooltip=[alt.Tooltip("what:N", title=" "), alt.Tooltip("label:N", title="Value")])
    labels = base.mark_text(align="left", dx=4, color="#191919").encode(text="label:N")
    return (bars + labels).properties(height=alt.Step(34))


def small_chart(frame: pd.DataFrame, column: str, percent: bool, rule: float | None = None) -> alt.Chart:
    series = frame[["year", column]].dropna()
    fmt = ".0%" if percent else ",.0f"
    base = alt.Chart(series).encode(x=alt.X("year:O", title=None, axis=alt.Axis(labelAngle=0)))
    bars = base.mark_bar(color=BLUE, cornerRadiusEnd=4, size=14).encode(
        y=alt.Y(f"{column}:Q", title=None, axis=alt.Axis(format=fmt, grid=True, gridColor="#eee", tickCount=4)),
        tooltip=[alt.Tooltip("year:O", title="Fiscal year"), alt.Tooltip(f"{column}:Q", title=column, format=fmt)])
    layers = [bars]
    if rule is not None:
        layers.append(alt.Chart(pd.DataFrame({"y": [rule]})).mark_rule(color="#666", strokeDash=[4, 3]).encode(y="y:Q"))
    return alt.layer(*layers).properties(title=column, height=170)


def trace_graph(trace: list[dict]) -> str:
    """The graph of the agents as DOT, each node with its time and work."""
    by_step = {s["step"]: s for s in trace}

    def node(name: str) -> str:
        s = by_step.get(name, {})
        detail = [f"{s['seconds']:.1f}s"] if "seconds" in s else []
        if s.get("tool_calls"):
            detail.append(f"{s['tool_calls']} searches")
        if s.get("claims_kept") is not None:
            detail.append(f"{s['claims_kept']} kept, {s['claims_rejected']} dropped")
        if s.get("points_kept") is not None:
            detail.append(f"{s['points_kept']} points kept")
        color = "#dc3c3d" if s.get("error") else ("#257de0" if name in ("analyst", "researcher", "bull", "bear",
                                                                         "judge") else "#666666")
        label = f"{name}\\n{', '.join(detail)}" + ("\\nFAILED" if s.get("error") else "")
        return f'{name} [label="{label}", color="{color}", fontcolor="{color}"];'

    edges = ["data -> fundamentals", "fundamentals -> analyst", "fundamentals -> researcher", "analyst -> check",
             "researcher -> check", "check -> bull", "check -> bear", "bull -> judge", "bear -> judge"]
    return ("digraph { rankdir=LR; node [shape=box, style=rounded, fontname=Helvetica, fontsize=11];"
            + " ".join(node(n) for n in STEPS) + " " + "; ".join(edges) + "; }")


# --- live analysis (only where the keys are) ---
def can_run_live() -> bool:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return False
    load_dotenv(ROOT / ".env")
    return all(os.getenv(k) for k in ("GROQ_API_KEY", "TAVILY_API_KEY", "SEC_USER_AGENT"))


def run_live(ticker: str) -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from stock_intelligence.orchestrator.graph import stream_analysis
    from stock_intelligence.orchestrator.result import save, to_dict

    with st.status(f"Analysing {ticker}…", expanded=True) as status:
        st.write("Starting: data, then metrics, then the agents (about a minute).")
        for kind, payload in stream_analysis(ticker):
            if kind == "step":
                name = payload["step"]
                note = f" — failed: {payload['error']}" if payload.get("error") else ""
                st.write(f"✓ {STEP_LABELS.get(name, name)} ({payload['seconds']:.1f}s){note}")
            else:
                save(to_dict(payload))
        status.update(label=f"{ticker} analysed", state="complete", expanded=False)


# --- page ---
st.set_page_config(page_title="Would Buffett buy it?", page_icon="📈", layout="wide")
st.title("Would Buffett buy it?")
st.caption("Pick a company: agents read its SEC filings and the news, argue for and against, and a judge rates it "
           "against Warren Buffett's criteria at today's price. A valuation, not a forecast. Not financial advice. "
           f"[Code and method]({REPO_URL})")

analyses = data.load_analyses()
names = data.companies()
live = can_run_live()
options = list(names)
pick = st.selectbox("Company", options, format_func=lambda t: f"{names[t]} ({t})" +
                    ("" if t in analyses else " — not analysed yet"))
if live and st.button(f"Run a new analysis of {names[pick]}", type="secondary"):
    run_live(pick)
    st.rerun()
elif not live:
    st.caption("This online demo shows analyses run on 22 December 2026. Running new ones needs API keys: "
               "see the README to run it on your machine.")

result = analyses.get(pick)
if result is None:
    st.info("No analysis of this company yet." + (" Run one with the button above." if live else ""))
    st.stop()

facts = data.facts(result)
v = result["fundamentals"]["valuation"]
verdict = result["verdict"]

# Verdict
left, right = st.columns([3, 2], gap="large")
with left:
    rating_badge(result)
    st.markdown(plain(verdict["summary"]))
    for problem in [result.get("conflict"), *result.get("verdict_problems", [])]:
        if problem:
            st.warning(f"Checked by code: {problem}", icon="⚠️")
    st.markdown("**Decisive reasons**")
    for reason in verdict["reasons"]:
        st.markdown(f"- {plain(reason['argument'])}")
        sources(reason["sources"], facts)
    st.markdown(f"**What would change the rating:** {plain(verdict['would_change_mind'])}")
with right:
    st.markdown("**Price against value** (whole company)")
    if v["base"]:
        st.altair_chart(valuation_chart(v), use_container_width=True)
        a, b = st.columns(2)
        a.metric("Margin of safety, base", data.fmt(v["margin_base"], "%"))
        b.metric("Margin of safety, prudent", data.fmt(v["margin_prudent"], "%"))
        st.caption("Buffett asks for a margin of at least 25% before buying. "
                   f"Ratings allowed by the numbers: {', '.join(result['allowed'])} ({result['limits']}).")
    else:
        st.info(f"No intrinsic value could be estimated: {', '.join(result['fundamentals']['warnings'])}")
    for warning in result["fundamentals"]["warnings"]:
        st.caption(f"⚠️ {warning}")
    st.caption(f"Analysis of {result.get('finished_at', '')[:10]} ({result['origin']}), "
               f"model {result.get('models', {}).get('large', '?')}.")

numbers, quality, debate, news, trace = st.tabs(["Numbers", "Business and moat", "Bull and bear", "News",
                                                 "How it was made"])

with numbers:
    series = data.yearly(result)
    kind = result["fundamentals"]["kind"]
    charts = ([("Return on equity", True, 0.15 if kind not in ("bank", "insurer") else 0.10),
               ("Net income ($B)", False, None), ("Book value ($B)", False, None)] if kind in ("bank", "insurer")
              else [("Return on equity", True, 0.15), ("Operating margin", True, None),
                    ("Owner earnings ($B)", False, None), ("Debt ($B)", False, None)])
    columns = st.columns(len(charts))
    for column, (name, percent, rule) in zip(columns, charts):
        column.altair_chart(small_chart(series, name, percent, rule), use_container_width=True)
    st.caption("Ten fiscal years from the SEC's XBRL data. Dashed line: Buffett's usual floor. "
               "Owner earnings here: operating cash flow minus all capex.")
    rows = [{"Id": m["id"], "Test": m["name"], "Value": data.fmt(m["value"], m["unit"]), "Rule": m["rule"],
             "Result": "" if m["passed"] is None else ("✓ passes" if m["passed"] else "✗ fails")}
            for m in result["fundamentals"]["metrics"]]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

with quality:
    q = result.get("quality")
    if q is None:
        st.warning("The analyst failed in this run: no reading of the filings.")
    else:
        a, b = st.columns(2)
        a.metric("Moat", q["moat"])
        b.metric("Predictability", q["predictability"])
        st.markdown(f"*Analyst's summary (not checked; the claims below are):* {plain(q['summary'])}")
        kept = {(c["source"], c["text"]) for c in result["claims"]["kept"]}
        for title, key in [("What it does", "business"), ("Moat", "moat_claims"), ("Management", "management"),
                           ("Risks", "risks")]:
            st.markdown(f"**{title}**")
            for claim in q[key]:
                ok = any(src == claim["source"] and claim["text"] == text for src, text in kept)
                if ok:
                    st.markdown(f"- {plain(claim['text'])}")
                    sources([claim["source"]], facts)
                else:
                    st.markdown(f"- :grey[~~{plain(claim['text'])}~~ (dropped by the checks)]")
    rejected = [c for c in result["claims"]["rejected"] if c["source"].startswith("F")]
    if rejected:
        with st.expander(f"{len(rejected)} claims dropped by code, and why"):
            for c in rejected:
                st.markdown(f"- :grey[{plain(c['text'])}] — **{plain(c['problem'])}**")

with debate:
    sides = st.columns(2, gap="large")
    for column, side, title in [(sides[0], "bull", "🐂 Bull: the case for"),
                                (sides[1], "bear", "🐻 Bear: the case against")]:
        with column:
            st.subheader(title)
            for i, point in enumerate(result[side]):
                st.markdown(f"{i + 1}. {plain(point['argument'])}")
                sources(point["sources"], facts)
            dropped = [p for p in result["rejected_points"] if p["side"] == side]
            for p in dropped:
                st.markdown(f":grey[~~{plain(p['argument'])}~~]  \n:grey[Dropped: {plain(p['problem'])}]")
    st.caption("Bull and bear read the same dossier and may not bring new facts: a point whose sources "
               "or numbers are not in it is dropped by code before the judge sees it.")

with news:
    n = result.get("news")
    if n is None:
        st.warning("The web search failed in this run.")
    else:
        st.markdown(f"*Researcher's summary (not checked):* {plain(n['summary'])}")
        for c in result["claims"]["kept"]:
            if c["source"].startswith("W"):
                page = result["sources"]["web"].get(c["source"], {})
                st.markdown(f"- **{plain(c['text'])}**  \n  > {plain(c['quote'])}  \n"
                            f"  [{plain(page.get('title', 'source'))}]({page.get('url', '')}), "
                            f"{page.get('published', '')[:16]} · {c['source']}")
        rejected = [c for c in result["claims"]["rejected"] if c["source"].startswith("W")]
        if rejected:
            with st.expander(f"{len(rejected)} findings dropped by code, and why"):
                for c in rejected:
                    st.markdown(f"- :grey[{plain(c['text'])}] — **{plain(c['problem'])}**")

with trace:
    steps = result["trace"]
    st.graphviz_chart(trace_graph(steps), use_container_width=True)
    a, b, c = st.columns(3)
    a.metric("Searches", data.total(steps, "tool_calls"))
    b.metric("Tokens", f"{data.total(steps, 'input_tokens') + data.total(steps, 'output_tokens'):,}")
    seconds = {s["step"]: s["seconds"] for s in steps}
    wall = (sum(seconds.get(k, 0) for k in ("data", "fundamentals", "check", "judge"))
            + max(seconds.get("analyst", 0), seconds.get("researcher", 0))
            + max(seconds.get("bull", 0), seconds.get("bear", 0)))
    c.metric("Time", f"{wall:.0f}s", help="Analyst and researcher run in parallel, and so do bull and bear")
    table = pd.DataFrame([{"Step": STEP_LABELS.get(s["step"], s["step"]), "Seconds": s["seconds"],
                           "Searches": s.get("tool_calls"), "Tokens in": s.get("input_tokens"),
                           "Tokens out": s.get("output_tokens"), "Error": s.get("error", "")} for s in steps])
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.caption("A LangGraph graph: the analyst and the researcher are ReAct agents with a search budget; "
               "'check' is code, not an LLM. Every number comes from code; every claim cites its source.")
