import yfinance as yf
import pandas as pd
from datetime import datetime, time
from dateutil.relativedelta import relativedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import logging 
import yaml




BASE_DIR = Path(__file__).resolve().parent.parent
PRICES_DIR = BASE_DIR / "data" / "raw" / "prices"
LOG_DIR = BASE_DIR / "logs"
LOG_FILE = LOG_DIR / "download_prices.log"
PRICES_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

with open(BASE_DIR / "config" / "universe.yaml", "r") as f:
    UNIVERSE = yaml.safe_load(f)

BENCHMARK = UNIVERSE["benchmark"]
TICKERS = UNIVERSE["tickers"]

SYMBOLS = [BENCHMARK] + TICKERS

logging.basicConfig(filename=LOG_FILE, level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

MARKET_TZ = ZoneInfo("America/New_York")
SESSION_FINAL = time(16, 15)  # 16:00 close plus a margin for the final print


def drop_open_session(df: pd.DataFrame, now: datetime | None = None) -> pd.DataFrame:
    """Remove today's bar while the US session is not over: its "close" is only the last trade.

    The daily job runs while the market is open. A partial bar would become the end
    price of a 30-day label, and resolved forecasts are never recomputed.
    ``now`` must be timezone-aware (default: current time).
    """
    now = (now or datetime.now(MARKET_TZ)).astimezone(MARKET_TZ)
    days = pd.DatetimeIndex(df.index).date
    if now.time() >= SESSION_FINAL:
        return df[days <= now.date()]
    return df[days < now.date()]


def download_prices(ticker: str, years: int = 10, interval: str = "1d") -> pd.DataFrame:
    end = datetime.now()
    start = end - relativedelta(years=years)
    df = yf.download(ticker, start=start, end=end, interval=interval, auto_adjust=True, progress=False)
    
    if df.empty:
        raise ValueError(f"No data found for {ticker}")
    
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    
    return drop_open_session(df)

def download_prices_for_universe(universe: list[str], years: int = 10, interval: str = "1d") -> pd.DataFrame:
    for ticker in universe:
        df = download_prices(ticker, years, interval)
        df.to_parquet(PRICES_DIR / f"{ticker}.parquet")
        logger.info(f"Downloaded prices for {ticker}")

if __name__ == "__main__":
    download_prices_for_universe(SYMBOLS, years=10, interval="1d")
