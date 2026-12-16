"""Raw news archives: one JSON list of articles per ticker, only ever added to."""

from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def load_archive(path: Path, key: str) -> dict:
    """Articles by ``key`` (their unique field). Empty if the file is missing or not valid JSON.

    Other read errors are raised: callers save the archive back, and must not replace one they could not read.
    """
    if not path.exists():
        return {}
    try:
        articles = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        logger.warning("Corrupt %s (%s); starting empty", path, e)
        return {}
    return by_key(articles, key) if isinstance(articles, list) else {}


def by_key(articles: list, key: str) -> dict:
    """Last version of each article; those without ``key`` are dropped."""
    return {a[key]: a for a in articles if isinstance(a, dict) and a.get(key) not in (None, "")}


def read_articles(folder: Path) -> list[tuple[str, dict]]:
    """``(ticker, article)`` for every archive in ``folder``."""
    out: list[tuple[str, dict]] = []
    for path in sorted(folder.glob("*.json")):
        articles = json.loads(path.read_text())
        if not isinstance(articles, list):
            logger.warning("Skip %s: expected list, got %s", path.name, type(articles))
            continue
        out.extend((path.stem, article) for article in articles)
    return out
