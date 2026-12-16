from datetime import datetime, timezone
import json
import logging

import pandas as pd

from stock_intelligence.config import EDGAR_RAW_DIR, FILINGS_FILE, setup_logging

ALLOWED_FORMS = {"10-K", "10-Q", "8-K"}

FILINGS_FILE.parent.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger(__name__)


def main() -> None:
    setup_logging("transform_filings")
    rows: list[dict] = []

    for path in EDGAR_RAW_DIR.glob("*.json"):
        ticker = path.stem
        data = json.loads(path.read_text())
        recent = data["filings"]["recent"]
        cik = f"{int(data['cik']):010d}"

        for i in range(len(recent["form"])):
            form = recent["form"][i]
            if form not in ALLOWED_FORMS:
                continue
            rows.append(
                {
                    "ticker": ticker,
                    "cik": cik,
                    "form": form,
                    "filed_at": recent["filingDate"][i],
                    "accession_number": recent["accessionNumber"][i],
                    "primary_document": recent["primaryDocument"][i],
                }
            )

    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["ticker", "accession_number"])
    df["ingested_at"] = datetime.now(timezone.utc)
    df.to_parquet(FILINGS_FILE, index=False)

    logger.info("Saved %s filings to %s", len(df), FILINGS_FILE)
    print(f"Saved {len(df)} filings to {FILINGS_FILE}")


if __name__ == "__main__":
    main()
