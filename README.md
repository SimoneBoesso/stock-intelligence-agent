# Stock Intelligence Agent

[![CI](https://github.com/SimoneBoesso/stock-intelligence-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/SimoneBoesso/stock-intelligence-agent/actions/workflows/ci.yml)

**[▶ Live demo](https://stock-intelligence-agent.streamlit.app)** (sample data, no sign-up)

**An evaluation framework for LLM + RAG systems on financial data.** An LLM reads point-in-time news and price metrics and forecasts whether a stock will beat the market over the next 30 trading days; the project's focus is measuring that forecast honestly — no look-ahead, real baselines, a live forward test, and negative results reported as such.

> **Disclaimer:** demonstration project, not financial advice.

**Two results, both measured against an independent ground truth:**

| Question | Answer |
|---|---|
| Can the LLM **read** an earnings release? | **Yes.** `gpt-oss-20b` extracts quarterly revenue, net income and diluted EPS from 120 press releases with 96–100% accuracy against the figures filed with the SEC ([below](#result-2-reading-earnings-releases-december-2026)). |
| Can it **forecast** whether a stock beats the market over 30 trading days? | **No.** No version beats "always up", and better retrieval or SEC filings do not help ([below](#results-phase-b-december-2026)). |

---

## Results (phase B, December 2026)

![Hit rate and rank IC per retrieval version](docs/figures/phase_b.png)

**Protocol.** 20 large US stocks, forecast dates 30 trading days apart (no overlapping outcome windows), every input point-in-time, `openai/gpt-oss-20b` on Groq. Target: does the stock beat SPY over the next 30 trading days? Every version is scored on the **same rows** as "always up" and a logistic regression on price metrics, and the arms are compared pairwise.

| Retrieval (what the LLM reads) | Rows | LLM · news | LLM · news + metrics | Always "up" | Rank IC · news (t) |
|---|---|---|---|---|---|
| v1: vector search, 5 news | 140 | 47.1% | 44.3% | 50.7% | −0.12 (−2.1) |
| v2: hybrid (vector + BM25), 5 news | 140 | 40.7% | 44.3% | 50.7% | −0.14 (−1.7) |
| v3: v2 + 2 SEC filing chunks (8-K, 10-Q/10-K MD&A) | 140 | 44.3% | 41.4% | 50.7% | −0.15 (−1.1) |
| v1 on 21 dates, 10 trading days apart | 420 | 48.0% | 44.4% | 50.6% | −0.08 (−1.8)* |

*Overlapping windows: the t uses Newey-West standard errors. Rank IC = Spearman correlation, on each date, between the LLM's score and the realized excess return of the 20 stocks (0 = no skill); see [how it is measured](docs/prediction_pipeline.md#71-come-misuriamo-hit-rate-e-classifica-rank-ic).*

**Reading it honestly**

- **No version beats "always up".** With v1 the gap is not significant (McNemar p = 0.44 news, 0.29 news + metrics); news-only v2 is significantly worse (p = 0.009).
- **Better retrieval did not mean better forecasts.** Hybrid retrieval was measured on its own first: NDCG@5 0.629 → 0.692 on AI-assigned relevance labels ([details](#retrieval-measured-on-its-own)). The forecasts did not improve, and adding SEC filings changed nothing measurable either. More or more relevant information is not the bottleneck for this target.
- **The LLM's ranking leans the wrong way:** the stocks it likes most did slightly worse (rank IC negative on 15 of 21 dates). This is consistent with news being already priced in and reversing, but it is **not significant** (|t| < 2 on 21 dates) and it shrank as dates were added. It is tracked on the live forward test, not used.
- **Confidence is not calibrated:** forecasts stated with confidence > 0.7 were not more accurate.

![Rank IC on each date](docs/figures/phase_b_rank_ic.png)

*Regenerate with `scripts/tools/make_phase_b_figures.py`. A live forward test (AAPL, MSFT, PG, logged daily before the outcome) keeps running alongside; its figure is `scripts/tools/make_figures.py`.*

### Retrieval, measured on its own

Before spending LLM calls, each strategy is scored on the news it returns: NDCG@5 on 30 (ticker, date) pairs, 420 relevance labels (0–2).

| Strategy | NDCG@5 | Price recaps in top 5 | Distinct sources in top 5 |
|---|---|---|---|
| **Hybrid: vector + BM25, fused with RRF (v2)** | **0.692** | 7% | 1.9 |
| Vector search (v1, baseline) | 0.629 | 11% | 1.7 |
| Multi-query: 4 focused queries, RRF | 0.580 | 7% | 2.3 |
| Vector top-50 + cross-encoder rerank | 0.428 | 18% | 1.2 |

- **Hybrid is the best, but the margin is small:** +0.06 over the baseline, Wilcoxon p = 0.09 on 30 pairs.
- **The reranker was dropped.** With this query, `ms-marco-MiniLM-L-6-v2` pushes templated price recaps to the top ("Stock Moves −1.39%: What You Should Know"), which say nothing the price metrics do not.
- **A suspicious number, traced to its cause.** The reranker first scored 0.169: 60% of its results had no label and counted as irrelevant. After labeling them it scores 0.428. The script now reports label coverage and warns when it is incomplete.

*Regenerate with `scripts/evaluation/eval_retrieval.py`. The recap and source columns are measured on all 160 pairs, without labels.*

---

## Result 2: reading earnings releases (December 2026)

**Protocol** ([written before the run](docs/extraction.md)). For every earnings 8-K (item 2.02) of the 20 stocks since July 2025 (120 press releases), the LLM reads the full release (EX-99.1) and returns the GAAP figures of the quarter just ended. Each figure is compared with what the company later tagged in XBRL in its 10-Q/10-K (SEC companyfacts): a ground truth that depends neither on the LLM nor on us. Correct = within 1% (releases round to $0.1 billion) or 1 cent for EPS. Pre-registered threshold: ≥ 95% on revenue and EPS with `gpt-oss-20b`.

| Field | gpt-oss-20b [95% CI] | gpt-oss-120b | gpt-oss-20b, protocol v1 |
|---|---|---|---|
| Revenue | **96.1%** (99/103) [90.4–98.5] | 97.1% | 84.6% (99/117) |
| Net income | **96.4%** (107/111) [91.1–98.6] | 98.2% | 91.5% (107/117) |
| Diluted EPS | **100%** (82/82) [95.5–100] | 100% | 93.2% (82/88) |

**Reading it honestly**

- **The pre-registered protocol (v1) missed the threshold** (84.6% on revenue). Reading every error showed that 26 of the 34 were not extraction errors: six AbbVie "item 2.02" 8-Ks are guidance updates, not earnings releases, and Berkshire and Exxon never state revenue in their releases. The LLM correctly answered `null` in all 26.
- **Protocol v2 was written down and committed before rescoring:** a field whose true value does not appear in the release in any standard format (`15,423`, `15.4 billion`, `0.52`) is left out. The rule is deterministic, uses no LLM and no judgement, and only re-judges the same answers. Both versions are reported.
- **The 8 remaining errors, read one by one:** 4 revenue-definition cases caused by an ambiguous prompt (Costco net sales vs total revenue with membership fees; Chevron "total revenues and other income"), 2 rounded headline figures instead of the exact table value (P&G), 2 wrong lines (Exxon net income including non-controlling interests). No unit ("in millions") or sign errors.
- **The bigger model is not needed:** `gpt-oss-120b` gains 1–2 points, within noise.
- **Next:** the prompt fixes for these cases will be tested only on releases the prompt has never seen (January–February 2027 earnings season).

*Reproduce with `scripts/pipeline/download_earnings_sources.py` and `scripts/evaluation/eval_extraction.py --name v1` (~120 LLM calls, a few cents).*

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

- **Few independent dates:** a year of full news history gives 7 non-overlapping 30-day windows; the 21-date run overlaps and is corrected, not independent.
- **20 mega-caps only:** the most efficiently priced stocks; a ranking signal needs a wider universe to be measured precisely.
- **Gaps in the news archive:** Yahoo articles are nearly missing from 14 to 31 August 2026 (this affects the 25 August evaluation date), BRK-B has few articles before September 2026, and NVDA is at or near Finnhub's cap of 250 articles per request on 24 days, so some articles are probably missing.
- **Relevance labels by an AI:** the NDCG labels for the retrieval comparison were assigned by an LLM, not by people, and have not been checked by hand yet. The 90 labels added later for the reranker were not blind to the strategy.
- **The logistic baseline is close to "always up":** on 2023–2026 data it predicts `up` 99% of the time (probability 0.45–0.58): the price metrics carry almost no signal for this target.
- **Retrieval:** v1 (default) uses one fixed query and returns mostly Yahoo commentary; v2/v3 are measured but off by default because they did not improve the forecasts.
- **Cited sources are not yet checked** against the retrieved news. This is planned as a code guardrail in the LangGraph agent.
- **API limits:** the evaluations ran on Groq's pay-as-you-go tier (cents per run); the free tier allows 100 requests per day per model.
- **One live news source:** the daily job downloads from Finnhub only. GDELT was dropped after measuring it: 2% of the archive, about 1% of the retrieved news (8 of 765), and up to 15 minutes of rate-limit retries per run. Articles already archived are kept, so the evaluation in progress does not change.
- **Backfill is not a live test:** the news archive was assembled after the fact. Only the forward test is fully clean.

## Roadmap

Showcase → a result that holds up → LangGraph agent (code guardrails + LLM critique, measured against the single call) → Streamlit demo. Infrastructure that adds no evidence (Kafka, Redis, Neo4j, …) is deliberately out of scope. Details: [`roadmap_stock_intelligence.md`](roadmap_stock_intelligence.md).

## License

[GPL-3.0](LICENSE)
