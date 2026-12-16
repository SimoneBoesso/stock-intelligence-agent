"""GDELT DOC 2.0 news: free, no key, about 3 months of history, heavily rate limited."""

from __future__ import annotations

import hashlib
import logging
import time
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import requests

from stock_intelligence.data.archive import by_key

logger = logging.getLogger(__name__)

URL = "https://api.gdeltproject.org/api/v2/doc/doc"
MAX_RECORDS = 250
# GDELT asks ~1 req / 5s; after 429 they stay hot for longer.
SLEEP_SECONDS = 15.0
MAX_RETRIES = 8


def backoff(attempt: int) -> float:
    # 15, 30, 60, 120, ... capped at 180s
    return min(SLEEP_SECONDS * (2 ** (attempt - 1)), 180.0)


def fetch(query: str, window: dict[str, str]) -> list[dict]:
    """One request, with backoff on rate limits and errors."""
    params = {
        "query": query,
        "mode": "ArtList",
        "format": "json",
        "maxrecords": MAX_RECORDS,
        "sort": "DateDesc",
        **window,
    }
    headers = {"User-Agent": "stock-intelligence-agent/0.1 (research)"}
    last_error: Exception | None = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(URL, params=params, headers=headers, timeout=60)
            text = response.text.strip()
            if response.status_code == 429 or text.startswith("Please limit requests"):
                last_error = RuntimeError(f"GDELT rate limit (HTTP {response.status_code})")
                wait = backoff(attempt)
                logger.warning("rate limit; sleep %.0fs (attempt %d/%d)", wait, attempt, MAX_RETRIES)
                print(f"  rate limit → sleep {wait:.0f}s (attempt {attempt}/{MAX_RETRIES})")
                time.sleep(wait)
                continue

            response.raise_for_status()
            if not text:
                return []
            payload = response.json()
            articles = payload.get("articles", []) if isinstance(payload, dict) else []
            if not isinstance(articles, list):
                raise ValueError(f"Unexpected GDELT payload: {payload!r}")
            return articles
        except (requests.RequestException, ValueError) as e:
            last_error = e
            wait = backoff(attempt)
            logger.warning("request error %s; sleep %.0fs", e, wait)
            time.sleep(wait)

    raise RuntimeError(f"GDELT fetch failed after {MAX_RETRIES} retries: {last_error}")


def fetch_news(
    company: str, *, days: int, start: date | None = None, end: date | None = None, chunk_days: int | None = None
) -> list[dict]:
    """Articles naming ``company`` in [start, end], or in the last ``days`` days.

    One request, or one per ``chunk_days`` to get past the cap of each.
    """
    query = f'"{company}" sourcelang:english'
    if start is None or end is None:
        if chunk_days is None:
            return list(by_key(fetch(query, {"timespan": f"{days}d"}), "url").values())
        end = date.today()
        start = end - timedelta(days=days)

    window_start = datetime.combine(start, datetime.min.time(), tzinfo=timezone.utc)
    window_end = datetime.combine(end, datetime.max.time(), tzinfo=timezone.utc)
    if chunk_days is None:
        return list(by_key(fetch(query, _window(window_start, window_end)), "url").values())

    found: dict[str, dict] = {}
    while window_start < window_end:
        chunk_end = min(window_start + timedelta(days=chunk_days), window_end)
        articles = fetch(query, _window(window_start, chunk_end))
        found.update(by_key(articles, "url"))
        logger.info("%s chunk %s→%s: %d hits (unique %d)",
                    company, window_start.date(), chunk_end.date(), len(articles), len(found))
        time.sleep(SLEEP_SECONDS)
        window_start = chunk_end
    return list(found.values())


def _window(start: datetime, end: datetime) -> dict[str, str]:
    return {"startdatetime": start.strftime("%Y%m%d%H%M%S"), "enddatetime": end.strftime("%Y%m%d%H%M%S")}


def article_id_from_url(url: str) -> int:
    """Stable positive int64 from URL (GDELT has no numeric id)."""
    return int(hashlib.md5(url.encode("utf-8")).hexdigest()[:15], 16)


def parse_seendate(value: str | None) -> datetime | None:
    if not value:
        return None
    # JSON ArtList: 20261002T104500Z
    try:
        return datetime.strptime(value, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        pass
    # Fallback ISO-ish
    try:
        return pd.to_datetime(value, utc=True).to_pydatetime()
    except (ValueError, TypeError):
        return None


def news_row(ticker: str, article: dict) -> dict | None:
    """Row of the news table, or None if the article has no url, title or valid date."""
    url, title = article.get("url"), article.get("title")
    published_at = parse_seendate(article.get("seendate"))
    if not url or not title or published_at is None:
        return None
    return {
        "ticker": ticker,
        "article_id": article_id_from_url(url),
        "published_at": published_at,
        "headline": title,
        "summary": None,
        "source": article.get("domain") or "gdelt",
        "url": url,
    }
