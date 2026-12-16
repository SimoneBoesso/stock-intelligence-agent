from dotenv import load_dotenv
import os 
import requests
import yaml
import logging
import time

from stock_intelligence.config import EDGAR_RAW_DIR, TICKER_CIK_FILE, setup_logging

logger = logging.getLogger(__name__)

load_dotenv()

EDGAR_RAW_DIR.mkdir(parents=True, exist_ok=True)


SEC_USER_AGENT = os.getenv("SEC_USER_AGENT")
TICKER_CIK_MAP = yaml.safe_load(open(TICKER_CIK_FILE))

def main():
    setup_logging("download_edgar_meta")
    for ticker, cik in TICKER_CIK_MAP.items():
        cik10 = f"{int(cik):010d}"

        url = f"https://data.sec.gov/submissions/CIK{cik10}.json"
        try:
            response = requests.get(url, headers={"User-Agent": SEC_USER_AGENT}, timeout=30)

            response.raise_for_status()
            with open(EDGAR_RAW_DIR / f"{ticker}.json", "w") as f:
                f.write(response.text)
        except requests.exceptions.RequestException as e:
            logger.error(f"Error downloading {url}: {e}")
            continue
        time.sleep(0.2)

if __name__ == "__main__":
    main()
