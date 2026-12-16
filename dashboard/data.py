"""Data behind the Streamlit demo: reads data/sample/ only (no API keys, no LLM calls)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from stock_intelligence.trading_days import next_trading_day

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample"
BENCHMARK = "SPY"
HORIZON = 30  # trading days, same as the label


def load_closes(sample_dir: Path = SAMPLE_DIR) -> pd.DataFrame:
    """Daily closes: one row per trading day, one column per ticker (SPY included)."""
    prices = pd.read_parquet(sample_dir / "prices.parquet")
    prices["date"] = pd.to_datetime(prices["date"])
    return prices.pivot(index="date", columns="ticker", values="close").sort_index()


def load_news(sample_dir: Path = SAMPLE_DIR) -> pd.DataFrame:
    return pd.read_parquet(sample_dir / "news.parquet")


def load_forecasts(sample_dir: Path = SAMPLE_DIR) -> pd.DataFrame:
    """Forecast registry. Rows older than ``mode``/``variant`` are live, news-only forecasts."""
    out = pd.read_parquet(sample_dir / "forward_forecasts.parquet")
    for column, default in {"mode": "forward", "variant": "news"}.items():
        out[column] = out[column].fillna(default) if column in out else default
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
    window = closes[[ticker, BENCHMARK]].iloc[max(0, pos - before): pos + HORIZON + 1]
    out = window / closes[[ticker, BENCHMARK]].iloc[pos] - 1
    out.attrs["entry"] = pd.Timestamp(entry)
    out.attrs["days_elapsed"] = min(HORIZON, len(closes) - 1 - pos)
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
