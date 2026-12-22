"""Data behind the Streamlit demo: reads data/sample/ only (no API keys, no LLM calls)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from stock_intelligence.config import BENCHMARK, HORIZON_DAYS, SAMPLE_DIR
from stock_intelligence.forward.registry import with_defaults
from stock_intelligence.trading_days import next_trading_day


def load_closes(sample_dir: Path = SAMPLE_DIR) -> pd.DataFrame:
    """Daily closes: one row per trading day, one column per ticker (SPY included)."""
    prices = pd.read_parquet(sample_dir / "prices.parquet")
    prices["date"] = pd.to_datetime(prices["date"])
    return prices.pivot(index="date", columns="ticker", values="close").sort_index()


def load_news(sample_dir: Path = SAMPLE_DIR) -> pd.DataFrame:
    return pd.read_parquet(sample_dir / "news.parquet")


def load_forecasts(sample_dir: Path = SAMPLE_DIR) -> pd.DataFrame:
    out = with_defaults(pd.read_parquet(sample_dir / "forward_forecasts.parquet"))
    return out.sort_values(["forecast_date", "ticker"]).reset_index(drop=True)


def performance(closes: pd.DataFrame, tickers: list[str], start: pd.Timestamp) -> pd.DataFrame:
    """Return since the first close on or after ``start``, for each ticker."""
    window = closes.loc[closes.index >= start, tickers]
    return window / window.iloc[0] - 1


def forecast_window(closes: pd.DataFrame, ticker: str, forecast_date: str, before: int = 21) -> pd.DataFrame | None:
    """Stock and SPY returns around a forecast, as % change from the close it is scored from.

    Runs from ``before`` trading days earlier to the end of the 30-day horizon (or the
    last close available). None if the scoring close does not exist yet.
    """
    entry = next_trading_day(forecast_date, closes.index)
    if entry is None:
        return None
    pos = closes.index.get_loc(pd.Timestamp(entry))
    window = closes[[ticker, BENCHMARK]].iloc[max(0, pos - before): pos + HORIZON_DAYS + 1]
    out = window / closes[[ticker, BENCHMARK]].iloc[pos] - 1
    out.attrs["entry"] = pd.Timestamp(entry)
    out.attrs["days_elapsed"] = min(HORIZON_DAYS, len(closes) - 1 - pos)
    return out


def cited_articles(forecast: pd.Series, news: pd.DataFrame) -> pd.DataFrame:
    """One row per cited source; ``found`` is False when the URL matches no archived article."""
    cited = pd.DataFrame({"url": json.loads(forecast["sources"])})
    articles = news.loc[news["ticker"] == forecast["ticker"], ["url", "published_at", "source", "headline"]]
    out = cited.merge(articles.drop_duplicates("url"), on="url", how="left")
    out["found"] = out["headline"].notna()
    return out


def track_record(forecasts: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Forecast counts and hit rates on resolved rows, next to the "always up" baseline."""
    df = forecasts.assign(
        resolved=forecasts["label"].notna(),
        hit=(forecasts["pred"] == forecasts["label"]).where(forecasts["label"].notna()),
        always_up=(forecasts["label"] == "up").where(forecasts["label"].notna()),
    )
    df[["hit", "always_up"]] = df[["hit", "always_up"]].astype(float)
    return df.groupby(by).agg(
        forecasts=("pred", "size"), resolved=("resolved", "sum"),
        llm_hit_rate=("hit", "mean"), always_up=("always_up", "mean"),
    ).reset_index()


# --- earnings briefs ---
def load_briefs(sample_dir: Path = SAMPLE_DIR) -> dict[str, dict]:
    """The saved briefs by ticker, made by scripts/tools/make_sample.py."""
    return {b["ticker"]: b for b in json.loads((sample_dir / "briefs.json").read_text())}


def split_quote(text: str, quote: str) -> tuple[str, str, str]:
    """(before, quote, after), whatever the spaces and the case; ("text", "", "") if it is not there."""
    text = re.sub(r"\s+", " ", text).strip()
    match = re.search(r"\s+".join(re.escape(w) for w in quote.split()), text, re.IGNORECASE)
    return (text[: match.start()], match.group(), text[match.end() :]) if match else (text, "", "")


def weight(share: float | None) -> str:
    """How much of the change a reason explains. An amount equal to the whole change is usually the change itself."""
    if share is None or abs(share - 1) < 0.015:
        return ""
    if share > 1:
        return "More than the whole change: other causes went the other way. Some amounts are before tax."
    return f"About {share:.0%} of the change" if share >= 0.01 else "Less than 1% of the change"


def share_correct(claims: list[dict]) -> float:
    return sum(c["label"] == "good" for c in claims) / len(claims)
