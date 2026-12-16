"""Stack the raw price files into data/processed/prices.parquet."""

from datetime import datetime, timezone

import pandas as pd

from stock_intelligence.config import PRICES_FILE, PRICES_RAW_DIR, setup_logging
from stock_intelligence.data.prices import price_rows


def main() -> None:
    setup_logging("transform_prices")
    files = sorted(PRICES_RAW_DIR.glob("*.parquet"))
    prices = pd.concat([price_rows(pd.read_parquet(path), path.stem) for path in files])
    prices["ingested_at"] = datetime.now(timezone.utc)
    PRICES_FILE.parent.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(PRICES_FILE)


if __name__ == "__main__":
    main()
