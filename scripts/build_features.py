import pandas as pd
import logging

from stock_intelligence.config import FEATURES_FILE, PRICES_FILE, setup_logging
from stock_intelligence.features import build_features


logger = logging.getLogger(__name__)

def main():
    setup_logging("build_features")
    prices = pd.read_parquet(PRICES_FILE)
    features = build_features(prices)
    out = FEATURES_FILE
    features.to_parquet(out, index=False)
    logger.info("Saved %s rows to %s", len(features), out)

if __name__ == "__main__":
    main()
