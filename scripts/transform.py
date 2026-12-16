import pandas as pd
from pathlib import Path
import logging
from datetime import datetime, timezone

from stock_intelligence.config import PRICES_FILE, PRICES_RAW_DIR, PROCESSED_DIR, setup_logging

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger(__name__)


def transform_prices():
    future_df = []

    for file in PRICES_RAW_DIR.glob("*.parquet"):
        df = merge_prices(file)
        future_df.append(df)
    
    future_df = pd.concat(future_df)
    future_df["ingested_at"] = datetime.now(timezone.utc)

    future_df.to_parquet(PRICES_FILE)
        

def merge_prices(file: Path) -> pd.DataFrame:
    df = pd.read_parquet(file)
    df["date"] = df.index.date
    df = df.reset_index(drop=True)
    df["ticker"] = file.stem
    
    df.columns = df.columns.str.lower()

    df = df.dropna(subset = ["close"])
    return df


if __name__ == "__main__":
    setup_logging("transform")
    transform_prices()
