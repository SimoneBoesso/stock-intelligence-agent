import os
import logging

import requests
import yaml
from dotenv import load_dotenv

from stock_intelligence.config import BASE_DIR, TICKER_CIK_FILE, load_universe, setup_logging

URL = "https://www.sec.gov/files/company_tickers.json"

logger = logging.getLogger(__name__)

load_dotenv(BASE_DIR / ".env")

user_agent = os.getenv("SEC_USER_AGENT")
if not user_agent:
    raise SystemExit("Set SEC_USER_AGENT in .env")
HEADERS = {"User-Agent": user_agent}

universe = load_universe()
tickers = universe["tickers"]  # equity only; SPY stays in benchmark


def main() -> None:
    setup_logging("build_ticker_cik")
    r = requests.get(URL, headers=HEADERS, timeout=30)
    r.raise_for_status()
    data = r.json()

    by_ticker = {
        row["ticker"].upper(): row["cik_str"]
        for row in data.values()
    }

    mapping: dict[str, str] = {}
    for ticker in tickers:
        key = ticker.upper()
        if key not in by_ticker:
            raise KeyError(f"Ticker {ticker} not found in SEC company_tickers.json")
        mapping[ticker] = f"{int(by_ticker[key]):010d}"
        logger.info("Mapped %s -> %s", ticker, mapping[ticker])

    with open(TICKER_CIK_FILE, "w") as f:
        yaml.safe_dump(mapping, f, sort_keys=False)

    logger.info("Wrote %s (%d tickers)", TICKER_CIK_FILE, len(mapping))
    print(f"Wrote {TICKER_CIK_FILE} ({len(mapping)} tickers)")


if __name__ == "__main__":
    main()
