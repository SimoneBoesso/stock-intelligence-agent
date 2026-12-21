"""Finnhub company news (free tier)."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from datetime import date, datetime, timedelta, timezone

import requests

logger = logging.getLogger(__name__)

URL = "https://finnhub.io/api/v1/company-news"
MAX_ARTICLES = 250  # per request, whatever the window
SLEEP_SECONDS = 1.0  # free tier: 60 calls/min
MAX_RETRIES = 5
GAP_WEEKDAYS = 3  # consecutive weekdays without news that count as a hole


def finnhub_symbol(ticker: str) -> str:
    """Finnhub writes share classes with a dot (BRK.B); yfinance and our data use a dash (BRK-B)."""
    return ticker.replace("-", ".")


def fetch(ticker: str, start: date, end: date, api_key: str) -> list[dict]:
    """One request, with backoff on 429 rate limits."""
    params = {"symbol": finnhub_symbol(ticker), "from": start.isoformat(), "to": end.isoformat(), "token": api_key}
    for attempt in range(1, MAX_RETRIES + 1):
        response = requests.get(URL, params=params, timeout=30)
        if response.status_code == 429:
            wait = 10 * attempt
            logger.warning("rate limit %s; sleep %ss (attempt %d)", ticker, wait, attempt)
            print(f"  rate limit → sleep {wait}s")
            time.sleep(wait)
            continue
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list):
            raise ValueError(f"Unexpected response for {ticker}: {payload!r}")
        return payload
    raise RuntimeError(f"Finnhub rate limit for {ticker} after {MAX_RETRIES} retries")


def fetch_window(ticker: str, start: date, end: date, api_key: str, chunk_days: int = 1) -> list[dict]:
    """All articles in [start, end], one request per chunk to stay under the cap of each."""
    out: list[dict] = []
    for chunk_start, chunk_end in chunks(start, end, chunk_days):
        articles = fetch(ticker, chunk_start, chunk_end, api_key)
        if len(articles) >= MAX_ARTICLES:
            logger.warning("%s %s→%s hit %d cap; consider smaller chunks", ticker, chunk_start, chunk_end, MAX_ARTICLES)
        out.extend(articles)
        time.sleep(SLEEP_SECONDS)
    return out


def chunks(start: date, end: date, chunk_days: int) -> Iterator[tuple[date, date]]:
    cur = start
    while cur <= end:
        chunk_end = min(cur + timedelta(days=chunk_days - 1), end)
        yield cur, chunk_end
        cur = chunk_end + timedelta(days=1)


def article_day(article: dict) -> date:
    return datetime.fromtimestamp(article["datetime"], tz=timezone.utc).date()


def resume_start(archive: dict[int, dict], default_start: date) -> date:
    """``default_start``, or the day of the last archived article if that is earlier."""
    days = [article_day(a) for a in archive.values() if a.get("datetime")]
    return min(default_start, max(days)) if days else default_start


def find_gaps(archive: dict[int, dict], start: date, end: date) -> list[tuple[date, date]]:
    """Runs of at least GAP_WEEKDAYS consecutive weekdays in [start, end] without articles."""
    covered = {article_day(a) for a in archive.values() if a.get("datetime")}
    gaps: list[tuple[date, date]] = []
    empty: list[date] = []
    for i in range((end - start).days + 1):
        day = start + timedelta(days=i)
        if day.weekday() >= 5:
            continue
        if day in covered:
            if len(empty) >= GAP_WEEKDAYS:
                gaps.append((empty[0], empty[-1]))
            empty = []
        else:
            empty.append(day)
    if len(empty) >= GAP_WEEKDAYS:
        gaps.append((empty[0], empty[-1]))
    return gaps


def news_row(ticker: str, article: dict) -> dict | None:
    """Row of the news table, or None if the article has no id, time or headline."""
    ts, headline, article_id = article.get("datetime"), article.get("headline"), article.get("id")
    if ts is None or not headline or article_id is None:
        return None
    return {
        "ticker": ticker,
        "article_id": int(article_id),
        "published_at": datetime.fromtimestamp(int(ts), tz=timezone.utc),
        "headline": headline,
        "summary": article.get("summary") or None,
        "source": article.get("source") or None,
        "url": article.get("url") or None,
    }
