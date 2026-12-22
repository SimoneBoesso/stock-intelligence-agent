"""Paths, shared constants and logging setup: the single place where they are defined."""

from __future__ import annotations

import logging
from pathlib import Path

import yaml

# --- Directories ---
BASE_DIR = Path(__file__).resolve().parents[2]
CONFIG_DIR = BASE_DIR / "config"
LOG_DIR = BASE_DIR / "logs"

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SAMPLE_DIR = DATA_DIR / "sample"
EXPERIMENTS_DIR = PROCESSED_DIR / "experiments"

# --- Raw downloads ---
FILINGS_TEXT_RAW_DIR = RAW_DIR / "filings_text"  # one JSON per filing: its sections
PRESS_RELEASES_RAW_DIR = RAW_DIR / "press_releases"  # full EX-99.1 of earnings 8-Ks (item 2.02)
XBRL_RAW_DIR = RAW_DIR / "xbrl"  # SEC companyfacts: reported figures, ground truth for extraction

# --- Versioned files ---
UNIVERSE_FILE = CONFIG_DIR / "universe.yaml"
TICKER_CIK_FILE = CONFIG_DIR / "ticker_cik.yaml"

# --- Constants ---
EMBED_MODEL = "BAAI/bge-small-en-v1.5"


def load_universe() -> dict:
    """Content of config/universe.yaml: ``tickers`` and ``names``."""
    return yaml.safe_load(UNIVERSE_FILE.read_text(encoding="utf-8"))


def setup_logging(name: str) -> None:
    """Send INFO logs to ``logs/<name>.log``.

    Call it from ``main()``, not at import time: only the first call in a process has
    an effect, so an imported script would take over the log of the one that runs.
    """
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=LOG_DIR / f"{name}.log",
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
