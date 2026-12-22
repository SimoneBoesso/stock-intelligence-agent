"""Streamlit demo: what a company earned, why it changed, and the source of every reason.

    streamlit run dashboard/app.py

Runs on the committed sample: no API keys and no LLM calls.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # Streamlit only adds this file's folder
from dashboard import data  # noqa: E402

REPO_URL = "https://github.com/SimoneBoesso/stock-intelligence-agent"
NAMES = {"revenue": "Revenue", "net_income": "Net income", "eps_diluted": "Diluted EPS"}

def plain(text: str) -> str:
    """Text shown as it is: Streamlit reads "$...$" as a formula and other signs as formatting."""
    for sign in "\\$*_[]~`#<>:":
        text = text.replace(sign, "\\" + sign)
    return text


def figures_block(brief: dict) -> None:
    for column, f in zip(st.columns(3), brief["figures"]):
        change = None if f["change"] in ("n/a", "about 0%") else f["change"]
        column.metric(f["name"], f["value"], change)
        note = f"A year before: {f['year_before']}"
        if f["change"] == "about 0%":
            note += " (about the same)"
        if not f["verified"]:
            note += " · ⚠ not found next to its name in the release"
        column.caption(plain(note))


def source_block(claim: dict) -> None:
    source = claim["source"]
    with st.expander(f"Source: {source['form']} filed with the SEC"):
        before, quote, after = data.split_quote(source["text"], claim["quote"])
        st.markdown(f"{plain(before)}:blue-background[{plain(quote)}]{plain(after)}" if quote else plain(before))
        st.markdown(f"[Open the document on sec.gov]({source['url']})")


def reasons_block(brief: dict) -> None:
    st.subheader("Why they changed")
    for figure in ("revenue", "net_income"):
        shown = [c for c in brief["claims"] if c["figure"] == figure and c["accepted"]]
        st.markdown(f"**{NAMES[figure]}**")
        if not shown:
            st.info("No reason passed the checks. The brief says so instead of guessing.")
        for claim in shown:
            with st.container(border=True):
                st.markdown(plain(claim["claim"]))
                if weight := data.weight(claim["effect_share"]):
                    st.caption(weight)
                if claim["label"] == "bad":
                    st.warning("This one got through the checks, but it was found wrong when the briefs were reviewed.")
                source_block(claim)


def rejected_block(brief: dict) -> None:
    rejected = [c for c in brief["claims"] if not c["accepted"]]
    if not rejected:
        return
    with st.expander(f"Reasons written by the LLM and rejected by the checks ({len(rejected)})"):
        for claim in rejected:
            by = f"code: {claim['problem']}" if claim["problem"] else f"LLM judge: {claim['verdict'].replace('_', ' ')}"
            review = " · in the review it was found correct" if claim["label"] == "good" else ""
            st.markdown(plain(claim["claim"]))
            st.caption(plain(f"Rejected by the {by}{review}"))


def how_good_block(briefs: dict[str, dict]) -> None:
    st.subheader("How often is it right?")
    all_claims = [c for b in briefs.values() for c in b["claims"]]
    shown = [c for c in all_claims if c["accepted"]]
    c1, c2, c3 = st.columns(3)
    c1.metric("Correct, as written by the LLM", f"{data.share_correct(all_claims):.0%}")
    c2.metric("Correct, after the checks", f"{data.share_correct(shown):.0%}")
    c3.metric("Reasons shown", f"{len(shown)} of {len(all_claims)}")
    st.caption(
        "Measured on these same briefs: 20 companies, a quarter not used to build the system. The reviewer was an AI, "
        "not a person, and with so few reasons the true value can be between 76% and 94%. "
        f"[Method and limits]({REPO_URL}/blob/main/docs/results.md#2-explaining-earnings-december-2026)"
    )


st.set_page_config(page_title="Earnings brief", layout="wide")
st.title("What did the company earn, and why?")
st.caption(
    "An LLM reads the earnings release and the SEC filings. Every reason must quote its source, and is shown "
    "only if it passes the checks. Demonstration project, not financial advice."
)
briefs = st.cache_data(data.load_briefs)()
tickers = sorted(briefs, key=lambda t: briefs[t]["company"])
chosen = st.selectbox("Company", tickers, index=tickers.index("MSFT"), format_func=lambda t: briefs[t]["company"])
brief = briefs[chosen]
st.caption(f"Quarter ended {brief['quarter_end']}, released {brief['released']}")
figures_block(brief)
reasons_block(brief)
rejected_block(brief)
st.divider()
how_good_block(briefs)
st.divider()
st.caption(f"Sources: SEC EDGAR · Models: {brief['writer']} writes, {brief['judge']} judges · [Code]({REPO_URL})")
