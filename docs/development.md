# How it works and how to run it

Back to the [README](../README.md). The step-by-step walk-through of a forecast is in [prediction_pipeline.md](prediction_pipeline.md) (in Italian).

## How a forecast is made

```
                  Finnhub                 yfinance (+ SPY)
                    │                           │
          incremental news archive        daily prices
                    │                           │
     bge-small embeddings → LanceDB     returns, volatility, returns vs SPY
                    │                           │
   top-5 news with ticker = T and          closes < D only
   D − 30 days ≤ published_at < D               │
                    └─────────────┬─────────────┘
                                  ▼
                 prompt → LLM (Groq gpt-oss-20b; Ollama for dev)
                                  ▼
            Pydantic Forecast: direction · confidence · rationale · sources
                                  ▼
     registry ──► resolve after 30 trading days vs SPY ──► report vs baselines
```

- **Target:** `up` if the stock's 30-trading-day return beats SPY's, else `down`.
- **Two variants per (ticker, date)**, on the same retrieved news: `news` and `news_metrics`.
- **Baseline:** a logistic regression on the *same* metrics, with the same one-day lag. Its prediction is stored on every row and compared on identical rows. Disagreements are counted, since only they tell the two apart.
- **Forward test:** a systemd timer runs the job every weekday at 18:30 and catches up missed runs after the PC was off. Forecasts are resolved automatically once their label exists.

## No look-ahead, by construction and by test

| Input | Rule | Test |
|---|---|---|
| News | `D − 30d ≤ published_at < D`, filtered before top-k | `tests/test_point_in_time_retrieve.py` (incl. a same-day article that must not leak) |
| Price metrics | last close strictly before `D`; stale data raises | `tests/test_features.py` (changing prices on/after `D` must not change the metrics) |
| Weekend forecasts | scored from the next session's close, never the previous one | `tests/test_trading_days.py` |
| Live vs recovered | `mode = forward` vs `backfill`, reported separately | `scripts/forward/forward_report.py` |

## Offline demo (no API keys)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python scripts/tools/demo.py                            # AAPL on 2026-12-10
python scripts/tools/demo.py --ticker MSFT --date 2026-12-08
pytest -q
```

The demo runs on the committed sample in [`data/sample/`](../data/sample/README.md). For one ticker and date it prints:
- the track record versus "always up";
- the price metrics the agent may see;
- the news the retriever returns, with each item's age;
- the exact prompt;
- the forecast stored for that day.

Add `--llm` to also call a model, with a Groq key or `LLM_PROVIDER=ollama`.

## Run the full pipeline

```bash
cp .env.example .env          # GROQ_API_KEY, FINNHUB_API_KEY, SEC_USER_AGENT
```

Data pipeline and forecasts (need API keys; data is stored locally under `data/`, not committed):

```bash
python scripts/forward_daily.py --tickers AAPL,MSFT,PG        # news → index → prices/labels → resolve → forecasts → report
python scripts/forward/backfill_forward.py --start 2026-10-07 --end 2026-12-11 --tickers AAPL,MSFT,PG
python scripts/forward/forward_report.py --by-ticker
```

Development without API quotas (local model via [Ollama](https://ollama.com)):

```bash
ollama pull qwen2.5:7b-instruct
LLM_PROVIDER=ollama python scripts/tools/demo.py --llm
```

Daily schedule: [`deploy/systemd/README.md`](../deploy/systemd/README.md).

## Where to start reading

The core is a handful of short files. In this order:

1. **The target and the rule against look-ahead:** `labels.py`, `features.py`
2. **Search:** `rag/strategies.py` (BM25, rank fusion), then `rag/retrieve_news.py` (the date filter, vector and hybrid search)
3. **The forecast:** `agent/prompt.py`, `agent/forecast.py`, `llm/call.py`
4. **Measuring it:** `baseline.py`, `evaluation/stats.py`, `evaluation/scoring.py`
5. **The earnings brief:** `extraction/earnings.py`, `brief/write.py` (the steps in order), then `brief/card.py`, `brief/explain.py`, `brief/period.py`, `brief/judge.py`

Everything else downloads data, runs these pieces on a schedule or prints results.

## Repository layout

```
src/stock_intelligence/   the logic
  config.py               paths, constants, logging
  data/                   download and normalization, one module per source
  features.py labels.py   price metrics and 30-day outcomes
  baseline.py             logistic regression on the same metrics
  extraction/ brief/      figures from earnings releases, and the brief that explains them (in progress)
  rag/ agent/ llm/        news index and retrieval, prompt and forecast, LLM client
  schemas/                the Pydantic Forecast
  forward/                forecast registry, resolution, report
  evaluation/             paired statistics, scoring, retrieval measures
scripts/forward_daily.py  the daily job: launches the steps below in order
scripts/pipeline/         download → transform → news index, labels
scripts/forward/          log forecasts, resolve them, report, backfill missed days
scripts/evaluation/       evaluations on past dates
scripts/tools/            demo, earnings brief, figures, sample data
tests/                    point-in-time, features, labels, data pipeline, forward test, evaluation, data-quality checks
dashboard/                Streamlit demo on the sample data: the briefs and the forecasts
deploy/systemd/           daily forward-test timer
docs/                     results, how it works, extraction protocol, figures
data/sample/              small committed sample used by the demo
```
