"""Streamlit demo: price history, one forecast explained, track record.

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

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from dashboard import data  # noqa: E402
from stock_intelligence.config import FIGURES_DIR  # noqa: E402

# A ticker keeps its color in every chart; SPY is the gray reference.
COLORS = {"AAPL": "#257de0", "MSFT": "#f47230", "PG": "#00b894", data.BENCHMARK: "#666666"}
REPO_URL = "https://github.com/SimoneBoesso/stock-intelligence-agent"
PERIODS = {"1 month": 1, "3 months": 3, "6 months": 6, "Since January 2026": None}
MODE_LABELS = {"forward": "Live (logged before the outcome)", "backfill": "Backfill (past dates, recovered later)"}

st.set_page_config(page_title="Stock Intelligence Agent", layout="wide")
st.title("Stock Intelligence Agent")
st.caption(
    "LLM + news forecasts: will a stock beat SPY over the next 30 trading days? · "
    "price history · one forecast explained · track record · Demonstration project, not financial advice."
)

closes = st.cache_data(data.load_closes)()
news = st.cache_data(data.load_news)()
forecasts = st.cache_data(data.load_forecasts)()
TICKERS = [t for t in closes.columns if t != data.BENCHMARK]


def returns_chart(returns: pd.DataFrame, markers: dict[str, pd.Timestamp] | None = None) -> alt.LayerChart:
    """Line chart of returns with a tooltip; ``markers`` draws labelled vertical lines on those days."""
    names = list(returns.columns)
    long = returns.rename_axis("date").reset_index().melt("date", var_name="ticker", value_name="ret")
    long.attrs = {}  # Streamlit cannot serialize the Timestamp kept there
    base = alt.Chart(long).encode(
        x=alt.X("date:T", title=None, axis=alt.Axis(format="%d %b", grid=False, tickCount=8)),
        y=alt.Y("ret:Q", title=None, axis=alt.Axis(format="+.0%", gridColor="#e6e6e6", tickCount=6)),
        color=alt.Color("ticker:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=names, range=[COLORS[n] for n in names])),
    )
    hover = alt.selection_point(fields=["date"], nearest=True, on="pointerover", empty=False, clear="pointerout")
    tooltip = [alt.Tooltip("date:T", format="%d %b %Y"), *(alt.Tooltip(f"{n}:Q", format="+.1%") for n in names)]
    crosshair = (
        alt.Chart(long).transform_pivot("ticker", value="ret", groupby=["date"])
        .mark_rule(color="#999999")
        .encode(x="date:T", tooltip=tooltip, opacity=alt.condition(hover, alt.value(1), alt.value(0)))
        .add_params(hover)
    )
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#999999").encode(y="y:Q")
    layers = [zero, base.mark_line(strokeWidth=2), crosshair]
    for text, day in (markers or {}).items():
        mark = alt.Chart(pd.DataFrame({"date": [day], "text": [text]})).encode(x="date:T")
        at_end = day == returns.index[-1]  # keep the last label inside the plot
        layers += [
            mark.mark_rule(color="#191919", strokeDash=[4, 3]),
            mark.mark_text(align="right" if at_end else "left", dx=-5 if at_end else 5, color="#191919")
            .encode(text="text:N", y=alt.value(8)),
        ]
    return alt.layer(*layers).properties(height=320)


def price_history_block() -> None:
    st.subheader("Price history")
    st.caption("Return since the start of the period, next to SPY: the benchmark every forecast is scored against.")
    c1, c2 = st.columns([2, 1])
    tickers = c1.multiselect("stocks", TICKERS, default=TICKERS)
    period = c2.selectbox("period", list(PERIODS), index=1)
    months = PERIODS[period]
    last = closes.index.max()
    start = closes.index.min() if months is None else last - pd.DateOffset(months=months)

    returns = data.performance(closes, [*tickers, data.BENCHMARK], start)
    st.altair_chart(returns_chart(returns), width="stretch")
    total = returns.iloc[-1]
    summary = pd.DataFrame({
        "stock": tickers,
        "return": [100 * total[t] for t in tickers],
        "SPY": 100 * total[data.BENCHMARK],
        "vs SPY": [100 * (total[t] - total[data.BENCHMARK]) for t in tickers],
    })
    percent = st.column_config.NumberColumn(format="%+.1f%%")
    st.dataframe(summary, hide_index=True, width="stretch",
                 column_config={c: percent for c in ("return", "SPY", "vs SPY")})
    st.caption(f"Adjusted closes from yfinance, up to {last:%d %b %Y}.")


def outcome_text(row: pd.Series, window: pd.DataFrame | None) -> str:
    if pd.notna(row["label"]):
        return "correct" if row["label"] == row["pred"] else "wrong"
    return f"open, day {window.attrs['days_elapsed'] if window is not None else 0} of {data.HORIZON_DAYS}"


def forecast_block() -> None:
    st.subheader("One forecast, explained")
    st.caption("What the LLM answered, the news it cited, and what happened over the next 30 trading days. "
               "Live: answered on the forecast date. Backfill: answered later, with only the news before that date.")
    c1, c2, c3 = st.columns(3)
    ticker = c1.selectbox("stock", TICKERS)
    status = c2.selectbox("outcome", ["All", "Resolved", "Open"], index=1)
    rows = forecasts[forecasts["ticker"] == ticker]
    if status != "All":
        rows = rows[rows["label"].notna() == (status == "Resolved")]
    if rows.empty:
        st.info("No forecast matches this choice.")
        return
    idx = c3.selectbox("forecast date", list(rows.index[::-1]),
                       format_func=lambda i: f"{rows.loc[i, 'forecast_date']} · "
                       f"{'live' if rows.loc[i, 'mode'] == 'forward' else 'backfill'} · {rows.loc[i, 'variant']}")
    row = rows.loc[idx]
    window = data.forecast_window(closes, ticker, row["forecast_date"])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("LLM forecast", "beats SPY" if row["pred"] == "up" else "lags SPY")
    m2.metric("stated confidence", f"{row['confidence']:.0%}")
    if window is None:
        m3.metric("stock vs SPY so far", "—")
    else:
        gap = window[ticker].iloc[-1] - window[data.BENCHMARK].iloc[-1]
        m3.metric("stock vs SPY after 30 days" if pd.notna(row["label"]) else "stock vs SPY so far", f"{gap:+.1%}")
    m4.metric("outcome", outcome_text(row, window))
    st.caption(MODE_LABELS[row["mode"]] + f" · model `{row['llm_model']}`")

    if window is not None:
        markers, elapsed = {"forecast": window.attrs["entry"]}, window.attrs["days_elapsed"]
        if elapsed == data.HORIZON_DAYS:
            markers[f"day {data.HORIZON_DAYS}: scored here"] = window.index[-1]
        elif elapsed > 0:
            markers[f"day {elapsed} of {data.HORIZON_DAYS}"] = window.index[-1]
        st.altair_chart(returns_chart(window, markers), width="stretch")
        st.caption("Return from the close the forecast is scored from; days are trading days. "
                   "The LLM saw nothing from the forecast day on.")

    left, right = st.columns(2)
    with left:
        st.write("**Rationale**")
        st.text(row["rationale"])
    with right:
        st.write("**Cited news**")
        articles = data.cited_articles(row, news)
        known = articles[articles["found"]]
        st.dataframe(
            known[["published_at", "url", "headline"]], hide_index=True, width="stretch",
            column_config={
                "published_at": st.column_config.DatetimeColumn("published", format="D MMM, HH:mm"),
                "url": st.column_config.LinkColumn("link", display_text="open", width="small"),
            },
        )
        missing = articles[~articles["found"]]
        if missing.empty:
            st.caption(f"✓ All {len(articles)} cited sources exist in the news archive.")
        else:
            st.warning(f"{len(missing)} cited source(s) not in the news archive: the LLM got the URL wrong.")
            st.code("\n".join(missing["url"]), language=None)


def track_record_block() -> None:
    st.subheader("Track record")
    st.caption('Resolved forecasts only, next to the simplest baseline: always answering "beats SPY".')
    done = forecasts[forecasts["label"].notna()]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("forecasts", len(forecasts))
    m2.metric("resolved", len(done))
    m3.metric("LLM hit rate", f"{(done['pred'] == done['label']).mean():.0%}")
    m4.metric('"always up" hit rate', f"{(done['label'] == 'up').mean():.0%}")

    table = data.track_record(forecasts, ["mode", "variant", "ticker"]).rename(
        columns={"ticker": "stock", "llm_hit_rate": "LLM hit rate", "always_up": "always up"})
    table[["LLM hit rate", "always up"]] *= 100
    percent = st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100)
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={"LLM hit rate": percent, "always up": percent})
    st.warning(
        "So far the LLM does worse than the baseline. These are not independent tests: forecasts on consecutive "
        "days share almost the same 30-day outcome, so this is close to one bet per stock. "
        "The evaluation below is the one to trust."
    )


def evaluation_block() -> None:
    st.subheader("Evaluation on 20 stocks")
    st.caption("140 forecasts per version and input on 7 dates, 30 trading days apart, so outcomes do not overlap "
               "(the 21-date row overlaps). "
               "No version beats always answering \"beats SPY\", and better retrieval did not mean better forecasts.")
    st.image(str(FIGURES_DIR / "phase_b.png"))
    st.caption(f"Method, tables and limitations: [README]({REPO_URL}#readme)")


price_history_block()
st.divider()
forecast_block()
st.divider()
track_record_block()
st.divider()
evaluation_block()
st.divider()
st.caption(
    "Prices: yfinance · News: Finnhub, GDELT (headlines and links only) · "
    f"Code: [github.com/SimoneBoesso/stock-intelligence-agent]({REPO_URL})"
)
