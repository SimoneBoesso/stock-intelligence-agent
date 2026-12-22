"""Streamlit dashboard of the Buffett-style analysis (work in progress: docs/buffett_plan.md).

    streamlit run dashboard/app.py
"""

from __future__ import annotations

import streamlit as st

REPO_URL = "https://github.com/SimoneBoesso/stock-intelligence-agent"

st.set_page_config(page_title="Stock Intelligence Agent", layout="wide")
st.title("Buffett-style analysis")
st.info(
    "Work in progress: a multi-agent analysis (SEC filings RAG, web research, bull and bear, judge) "
    f"is being built. The previous project, the verified earnings brief, is in the tag "
    f"[earnings-brief-v1]({REPO_URL}/tree/earnings-brief-v1)."
)
