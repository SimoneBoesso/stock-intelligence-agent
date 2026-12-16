# Sample data

A small slice of the local pipeline output, committed so that `scripts/tools/demo.py`, the dashboard
and the tests run without API keys. Rebuild it with `python scripts/tools/make_sample.py`.

| File | Content |
|---|---|
| `prices.parquet` | daily closes for AAPL, MSFT, PG and SPY since 2026-01-01 (yfinance, adjusted) |
| `news.parquet` | headline, source, link and timestamp for the same tickers since 2026-11-01, at most 10 per ticker and day, plus every article cited by a forecast; no article bodies or summaries (Finnhub, GDELT) |
| `forward_forecasts.parquet` | this project's own forecast registry for those tickers (forward and backfill) |
| `experiments.csv` | experiment registry of the smoke evaluations |

The news text and prices belong to their original providers; they are included in reduced form for demonstration only.
