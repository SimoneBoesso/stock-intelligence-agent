"""Download 10 years of daily prices for the universe and SPY into data/raw/prices/."""

import logging

from stock_intelligence.config import BENCHMARK, PRICES_RAW_DIR, load_universe, setup_logging
from stock_intelligence.data.prices import download_prices

logger = logging.getLogger(__name__)


def main() -> None:
    setup_logging("download_prices")
    PRICES_RAW_DIR.mkdir(parents=True, exist_ok=True)
    for ticker in [BENCHMARK, *load_universe()["tickers"]]:
        download_prices(ticker).to_parquet(PRICES_RAW_DIR / f"{ticker}.parquet")
        logger.info("Downloaded prices for %s", ticker)


if __name__ == "__main__":
    main()
