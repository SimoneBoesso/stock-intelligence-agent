"""Paths, shared constants and logging setup: the single place where they are defined."""

from __future__ import annotations

import logging
from pathlib import Path

import yaml

# --- Directories ---
BASE_DIR = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = BASE_DIR / "scripts"
CONFIG_DIR = BASE_DIR / "config"
LOG_DIR = BASE_DIR / "logs"
FIGURES_DIR = BASE_DIR / "docs" / "figures"

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SAMPLE_DIR = DATA_DIR / "sample"
EXPERIMENTS_DIR = PROCESSED_DIR / "experiments"
NEWS_INDEX_DIR = DATA_DIR / "indexes" / "news_lancedb"
FILINGS_INDEX_DIR = DATA_DIR / "indexes" / "filings_lancedb"

# --- Raw downloads ---
PRICES_RAW_DIR = RAW_DIR / "prices"
NEWS_RAW_DIR = RAW_DIR / "news"
GDELT_RAW_DIR = RAW_DIR / "news_gdelt"
EDGAR_RAW_DIR = RAW_DIR / "edgar"
FILINGS_TEXT_RAW_DIR = RAW_DIR / "filings_text"  # one JSON per filing: its sections
PRESS_RELEASES_RAW_DIR = RAW_DIR / "press_releases"  # full EX-99.1 of earnings 8-Ks (item 2.02)
XBRL_RAW_DIR = RAW_DIR / "xbrl"  # SEC companyfacts: reported figures, ground truth for extraction

# --- Processed tables ---
PRICES_FILE = PROCESSED_DIR / "prices.parquet"
NEWS_FILE = PROCESSED_DIR / "news.parquet"
FILINGS_FILE = PROCESSED_DIR / "filings.parquet"
LABELS_FILE = PROCESSED_DIR / "labels.parquet"
FORECASTS_FILE = PROCESSED_DIR / "forward_forecasts.parquet"
EVAL_SAMPLE_FILE = PROCESSED_DIR / "eval_sample.parquet"

# --- Versioned files ---
UNIVERSE_FILE = CONFIG_DIR / "universe.yaml"
TICKER_CIK_FILE = CONFIG_DIR / "ticker_cik.yaml"
EXPERIMENTS_FILE = SAMPLE_DIR / "experiments.csv"

# --- Constants ---
BENCHMARK = "SPY"
HORIZON_DAYS = 30  # trading days between a forecast and its outcome
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUOTA_EXIT_CODE = 75  # a job stopped because the LLM daily quota is gone: rerun later


def load_universe() -> dict:
    """Content of config/universe.yaml: ``benchmark``, ``tickers``, ``names``."""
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
