import duckdb
import pandas as pd

from stock_intelligence.config import PRICES_FILE

conn = duckdb.connect()

DEFAULT_QUERY = f"""SELECT
  ticker,
  COUNT(*) AS n_rows,
  MIN(date) AS min_date,
  MAX(date) AS max_date
FROM read_parquet('{PRICES_FILE.as_posix()}')
GROUP BY ticker
ORDER BY ticker;
"""


def query_prices(query: str = DEFAULT_QUERY) -> pd.DataFrame:
    return conn.execute(query).fetch_df()

if __name__ == "__main__":
    print(query_prices())
