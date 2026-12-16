"""Normalize EDGAR submissions into data/processed/filings.parquet."""

import json
import logging
from datetime import datetime, timezone

import pandas as pd

from stock_intelligence.config import EDGAR_RAW_DIR, FILINGS_FILE, setup_logging
from stock_intelligence.data.edgar import filing_rows

logger = logging.getLogger(__name__)


def main() -> None:
    setup_logging("transform_filings")
    rows: list[dict] = []
    for path in sorted(EDGAR_RAW_DIR.glob("*.json")):
        rows.extend(filing_rows(path.stem, json.loads(path.read_text())))
    df = pd.DataFrame(rows).drop_duplicates(subset=["ticker", "accession_number"])
    df["ingested_at"] = datetime.now(timezone.utc)
    FILINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(FILINGS_FILE, index=False)

    logger.info("Saved %s filings to %s", len(df), FILINGS_FILE)
    print(f"Saved {len(df)} filings to {FILINGS_FILE}")


if __name__ == "__main__":
    main()
