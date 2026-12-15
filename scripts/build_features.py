import pandas as pd
from pathlib import Path
import logging

from stock_intelligence.features import build_features

BASE_DIR = Path(__file__).resolve().parent.parent
LOG_DIR = BASE_DIR / "logs"
LOG_FILE = LOG_DIR / "build_features.log"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

def main():
    prices = pd.read_parquet(BASE_DIR / "data" / "processed" / "prices.parquet")
    features = build_features(prices)
    out = BASE_DIR / "data" / "processed" / "features.parquet"
    features.to_parquet(out, index=False)
    logger.info("Saved %s rows to %s", len(features), out)

if __name__ == "__main__":
    main()