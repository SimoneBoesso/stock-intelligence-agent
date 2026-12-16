"""Build data/processed/labels.parquet (30-trading-day outcome vs SPY) from prices.parquet."""

import logging

import pandas as pd

from stock_intelligence.config import LABELS_FILE, PRICES_FILE, setup_logging
from stock_intelligence.labels import build_labels

logger = logging.getLogger(__name__)


def main() -> None:
    setup_logging("build_labels")
    prices = pd.read_parquet(PRICES_FILE)
    prices["date"] = pd.to_datetime(prices["date"])
    labels = build_labels(prices)
    labels.to_parquet(LABELS_FILE, index=False)
    logger.info("Saved %s rows to %s | %s", len(labels), LABELS_FILE, labels["label"].value_counts().to_dict())


if __name__ == "__main__":
    main()
