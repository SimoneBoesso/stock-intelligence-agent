"""Streamlit demo: the earnings brief and the forecasts.

    streamlit run dashboard/app.py

Runs on the committed sample data: no API keys and no LLM calls.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _path in (_ROOT / "src", _ROOT):  # so the hosted demo runs without installing the whole package
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Stock Intelligence Agent", layout="wide")
st.navigation([
    st.Page("brief_page.py", title="Earnings brief", default=True),
    st.Page("forecast_page.py", title="Stock forecasts"),
], position="top").run()
