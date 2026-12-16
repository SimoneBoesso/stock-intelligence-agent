"""Download the filing history of every company in config/ticker_cik.yaml into data/raw/edgar/."""

import logging
import os
import time

import requests
import yaml
from dotenv import load_dotenv

from stock_intelligence.config import BASE_DIR, EDGAR_RAW_DIR, TICKER_CIK_FILE, setup_logging
from stock_intelligence.data.edgar import fetch_submissions

logger = logging.getLogger(__name__)


def main() -> None:
    setup_logging("download_edgar_meta")
    load_dotenv(BASE_DIR / ".env")
    user_agent = os.getenv("SEC_USER_AGENT")
    EDGAR_RAW_DIR.mkdir(parents=True, exist_ok=True)
    for ticker, cik in yaml.safe_load(TICKER_CIK_FILE.read_text()).items():
        try:
            (EDGAR_RAW_DIR / f"{ticker}.json").write_text(fetch_submissions(cik, user_agent))
        except requests.RequestException as e:
            logger.error("Error downloading %s: %s", ticker, e)
            continue
        time.sleep(0.2)


if __name__ == "__main__":
    main()
