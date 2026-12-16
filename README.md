# Stock Intelligence Agent

[![CI](https://github.com/SimoneBoesso/stock-intelligence-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/SimoneBoesso/stock-intelligence-agent/actions/workflows/ci.yml)

**An evaluation framework for LLM + RAG systems on financial data.** An LLM reads point-in-time news and price metrics and forecasts whether a stock will beat the market over the next 30 trading days; the project's focus is measuring that forecast honestly — no look-ahead, real baselines, a live forward test, and negative results reported as such.

> **Disclaimer:** demonstration project, not financial advice.

---

## Results so far

![Hit rate vs baselines](docs/figures/results.png)

| Set | Resolved | LLM hit rate | Always "up" |
|---|---|---|---|
| Forward test (logged live, before the outcome) | 6 | 67% | 100% |
| Backfill (past dates, recovered later) | 51 | 39% | 71% |

*AAPL, MSFT, PG · news-only variant · regenerate with `scripts/tools/make_figures.py`.*

**What happened after 30 trading days** (the same 57 forecasts, 19 per stock)

| Stock | LLM said "beats SPY" | Actually beat SPY | Return vs SPY after 30 days: median (min to max) | LLM correct |
|---|---|---|---|---|
| AAPL | 14 of 19 | 19 of 19 | +8.3% (+4.1% to +13.2%) | 14 of 19 |
| MSFT | 18 of 19 | 4 of 19 | −4.9% (−10.1% to +3.0%) | 5 of 19 |
| PG | 5 of 19 | 19 of 19 | +16.7% (+11.6% to +24.1%) | 5 of 19 |

*Return vs SPY = stock return minus SPY return, in percentage points. The dashboard shows the full path for each forecast.*

**Reading it honestly**

- On the resolved period the LLM does **worse than the simplest baseline** ("always up"). In the backfill it is right on AAPL and wrong on most MSFT and PG forecasts: it follows the tone of the news (enthusiastic on MSFT, cautious on PG), while the outcomes went the other way.
- These are **not 57 independent tests.** Forecasts made on consecutive days share almost the same 30-day outcome window, so the resolved backfill is close to one bet per ticker. The evidence is "no sign it works yet", not "it is proven worse".
- Confidence is **not calibrated**: higher-confidence forecasts were not more accurate.

Next evaluation step (see [roadmap](roadmap_stock_intelligence.md), phase B): metrics relative to SPY, all 20 tickers, dates spaced ≥ 30 trading days apart.

---

## How a forecast is made

```
             Finnhub · GDELT              yfinance (+ SPY)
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

Full walk-through: [`docs/prediction_pipeline.md`](docs/prediction_pipeline.md).

## No look-ahead, by construction and by test

| Input | Rule | Test |
|---|---|---|
| News | `D − 30d ≤ published_at < D`, filtered before top-k | `tests/test_point_in_time_retrieve.py` (incl. a same-day article that must not leak) |
| Price metrics | last close strictly before `D`; stale data raises | `tests/test_features.py` (changing prices on/after `D` must not change the metrics) |
| Weekend forecasts | scored from the next session's close, never the previous one | `tests/test_trading_days.py` |
| Live vs recovered | `mode = forward` vs `backfill`, reported separately | `scripts/forward/forward_report.py` |

## Stack

Python 3.11+ · pandas / Parquet · sentence-transformers (`bge-small-en-v1.5`) · LanceDB · Groq / Ollama via the OpenAI-compatible client · Pydantic · scikit-learn · pytest + ruff (GitHub Actions) · systemd timer.

## Try it in two minutes (no API keys)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python scripts/tools/demo.py                            # AAPL on 2026-12-10
python scripts/tools/demo.py --ticker MSFT --date 2026-12-08
pytest -q
```

The demo runs on the committed sample in [`data/sample/`](data/sample/README.md). For one ticker and date it prints:
- the track record versus "always up";
- the price metrics the agent may see;
- the news the retriever returns, with each item's age;
- the exact prompt;
- the forecast stored for that day.

Add `--llm` to also call a model, with a Groq key or `LLM_PROVIDER=ollama`.

### Dashboard

```bash
pip install -e ".[demo]"
streamlit run dashboard/app.py
```

Price history vs SPY, one forecast explained (answer, cited news, what happened next) and the track record next to the baseline. It runs on the same sample: no API keys, no LLM calls.

![Dashboard: one forecast explained](docs/figures/dashboard.png)

## Run the full pipeline

```bash
cp .env.example .env          # GROQ_API_KEY, FINNHUB_API_KEY, SEC_USER_AGENT
```

Data pipeline and forecasts (need API keys; data is stored locally under `data/`, not committed):

```bash
python scripts/forward_daily.py --tickers AAPL,MSFT,PG        # news → index → prices/labels → resolve → forecasts → report
python scripts/forward/backfill_forward.py --start 2026-10-07 --end 2026-12-11 --tickers AAPL,MSFT,PG
python scripts/forward/forward_report.py --by-ticker
python scripts/tools/make_figures.py
```

Development without API quotas (local model via [Ollama](https://ollama.com)):

```bash
ollama pull qwen2.5:7b-instruct
LLM_PROVIDER=ollama python scripts/tools/run_forecast.py --ticker AAPL --date 2026-12-10
```

Daily schedule: [`deploy/systemd/README.md`](deploy/systemd/README.md).

## Repository layout

```
src/stock_intelligence/   the logic
  config.py               paths, constants, logging
  data/                   download and normalization, one module per source
  features.py labels.py   price metrics and 30-day outcomes
  baseline.py             logistic regression on the same metrics
  rag/ agent/ llm/        news index and retrieval, prompt and forecast, LLM client
  schemas/                the Pydantic Forecast
  forward/                forecast registry, resolution, report
  evaluation/             paired statistics, scoring
  experiments/            experiment log
scripts/forward_daily.py  the daily job: launches the steps below in order
scripts/pipeline/         download → transform → news index, labels
scripts/forward/          log forecasts, resolve them, report, backfill missed days
scripts/evaluation/       evaluations on past dates
scripts/tools/            demo, single forecast, figures, sample data
tests/                    point-in-time, features, labels, data pipeline, forward test, evaluation, data-quality checks
dashboard/                Streamlit demo on the sample data
deploy/systemd/           daily forward-test timer
docs/                     how a forecast is made, figures
data/sample/              small committed sample used by the demo
```

## Limitations

- **Small and correlated sample:** 3 tickers, overlapping 30-day windows.
- **The logistic baseline is close to "always up":** on 2023–2026 data it predicts `up` 99% of the time (probability 0.45–0.58): the price metrics carry almost no signal for this target.
- **Fixed retrieval query** (`"{TICKER} company news earnings"`): many near-duplicate commentary articles.
- **Cited sources are not yet checked** against the retrieved news. This is planned as a code guardrail in the LangGraph agent.
- **Free-tier limits:** Groq allows 100 requests per day per model; Finnhub returns no news for BRK-B.
- **One live news source:** the daily job downloads from Finnhub only. GDELT was dropped after measuring it: 2% of the archive, about 1% of the retrieved news (8 of 765), and up to 15 minutes of rate-limit retries per run. Articles already archived are kept, so the evaluation in progress does not change.
- **Backfill is not a live test:** the news archive was assembled after the fact. Only the forward test is fully clean.

## Roadmap

Showcase → a result that holds up → LangGraph agent (code guardrails + LLM critique, measured against the single call) → Streamlit demo. Infrastructure that adds no evidence (Kafka, Redis, Neo4j, …) is deliberately out of scope. Details: [`roadmap_stock_intelligence.md`](roadmap_stock_intelligence.md).

## License

[GPL-3.0](LICENSE)
