"""Build config/ticker_cik.yaml (ticker → SEC company id) for the universe."""

import logging
import os

import yaml
from dotenv import load_dotenv

from stock_intelligence.config import BASE_DIR, TICKER_CIK_FILE, load_universe, setup_logging
from stock_intelligence.data.edgar import fetch_ticker_ciks

logger = logging.getLogger(__name__)


def main() -> None:
    setup_logging("build_ticker_cik")
    load_dotenv(BASE_DIR / ".env")
    user_agent = os.getenv("SEC_USER_AGENT")
    if not user_agent:
        raise SystemExit("Set SEC_USER_AGENT in .env")
    mapping = fetch_ticker_ciks(load_universe()["tickers"], user_agent)
    with open(TICKER_CIK_FILE, "w") as f:
        yaml.safe_dump(mapping, f, sort_keys=False)
    logger.info("Wrote %s (%d tickers)", TICKER_CIK_FILE, len(mapping))
    print(f"Wrote {TICKER_CIK_FILE} ({len(mapping)} tickers)")


if __name__ == "__main__":
    main()
