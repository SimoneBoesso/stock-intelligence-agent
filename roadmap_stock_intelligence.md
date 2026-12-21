# Stock Intelligence Agent: Roadmap

A system to synthesize and evaluate financial information with LLMs and RAG, backed by a rigorous evaluation framework (point-in-time, baselines, forward test).

> **Disclaimer:** this is a demonstration project, not financial advice.

*Revised 2026-12-15: scope cut to what a junior ML/AI engineer portfolio needs; infrastructure-heavy items moved to "Out of scope".*

---

## 1. Goal

- Collect news and structured data for US companies.
- Combine **metrics** (prices) with **RAG context** (news).
- An **analyst agent** produces a structured forecast (direction, confidence, rationale, sources).
- Evaluate forecast quality honestly against baselines, including negative results.

**Forecast target (locked):** 30-trading-day excess return direction vs SPY — labels: `up` / `down`.

**Framing:** "an evaluation framework for LLM systems on financial data", not "a stock predictor".

---

## 2. Status (done)

| Area | State |
|---|---|
| Data | yfinance prices, EDGAR metadata, Finnhub news (+ archived GDELT); incremental news archive |
| Point-in-time | News `[D−30d, D)` and metrics `< D`, both covered by tests |
| Baselines | Always-up/down, random, logistic regression on the same metrics the agent sees |
| RAG | LanceDB + `bge-small`, prefiltered by ticker and date window; retrieval versions v1 vector / v2 hybrid (BM25 + RRF) / v3 + SEC filings, stored per forecast |
| Filings | 8-K items + press releases, 10-Q/10-K MD&A via edgartools; point-in-time on the SEC acceptance time; separate LanceDB table |
| Evaluation | Hit rate, McNemar, calibration, rank IC with Newey-West t; retrieval scored on its own (NDCG@5) |
| LLM | Single call → Pydantic `Forecast`; Groq (official) / Ollama (dev); quota-aware |
| Variants | `news` vs `news_metrics`, logreg prediction stored on every row |
| Forward test | systemd timer (catches up missed runs), resolve on next trading day, per-mode/variant report |
| Backfill | Past dates recovered and reported separately from the live forward test |
| Docs | `docs/prediction_pipeline.md`, `deploy/systemd/README.md` |
| Extraction | Done (2026-12-21): `gpt-oss-20b` reads revenue / net income / EPS from 120 earnings releases at 96–100% vs SEC XBRL (`docs/extraction.md`) |
| Phase B | Done (2026-12-21): no LLM version beats "always up"; better retrieval and filings did not help (README) |
| Showcase | README with results and chart, sample data, GitHub Actions CI, Streamlit dashboard |

---

## 3. Data sources (free, US market)

| Type | Source | Notes |
|---|---|---|
| Prices | yfinance | Unofficial: store everything locally |
| Filings | SEC EDGAR | Metadata only; not used by the agent yet |
| News | Finnhub (free tier) + GDELT | Finnhub: ~250 items/request, fetched in 1-day chunks and archived; GDELT: noisy, strict rate limit, ~1% of retrieved news; no longer downloaded by the daily job |

Known gaps: BRK-B returns no Finnhub news (symbol format); GDELT covers 7/20 tickers.

---

## 4. Stack

| Layer | Choice |
|---|---|
| Language / data | Python, Parquet (+ DuckDB) |
| Embeddings / vector store | sentence-transformers `bge-small`, LanceDB |
| LLM | Groq `gpt-oss-20b` (official runs), Ollama `qwen2.5:7b-instruct` (development) |
| Structured output | Pydantic |
| Agent orchestration | LangGraph (planned, §5 phase C) |
| Evaluation | pandas, scikit-learn; experiment registry CSV |
| Scheduling | systemd user timer |
| Demo | Streamlit |
| Packaging / CI | GitHub Actions; Docker (single container, planned) |

---

## 5. Remaining roadmap

### Phase A — Showcase (done)
- README rewritten around what exists **today**: architecture, how to run, results table vs baselines, at least one chart, Limitations, disclaimer.
- Small `data/sample/` dataset so the pipeline and tests run without API keys.
- GitHub Actions: `pytest` + `ruff`; badge in the README.
- Clean, descriptive commit messages from now on.

### Phase B — A result that holds up (done, 2026-12-21)
Result: on 7 independent dates × 20 stocks no LLM version beats "always up"; hybrid retrieval
(NDCG@5 0.636 → 0.697) and SEC filings do not improve the forecasts; the LLM's ranking leans
negative (rank IC −0.08 on 21 dates, not significant). Details in the README and `docs/prediction_pipeline.md` §7.
- Metrics **relative to SPY** (stock return − SPY return on the same windows), for both the LLM and the logistic baseline.
- Run on all **20 tickers**.
- Evaluation on dates spaced **≥ 30 trading days apart** (independent outcomes), balanced up/down.
- Report: hit rate, always-up, logreg, paired disagreements, calibration by confidence bucket.
- Negative results are acceptable; weak statistics are not.

### Phase C — LangGraph agent
Graph: `retrieve → analyze → guardrails → critique → decide`, at most one loop back to `analyze`.

- **guardrails (code, deterministic):** cited sources must be among the retrieved news or `METRICS`; ticker/date must match the request; news recency and count checked. Failures are recorded, not hidden.
- **critique (LLM):** semantic checks code cannot do — is the rationale only extrapolating the recent trend? is it consistent with the metrics vs SPY? does it rely on stale or irrelevant news?
- **decide:** final direction and confidence.
- Measured against the single-call version on the same rows (Phase B protocol). Kept only if it helps, reported either way.
- First node available and measured: earnings-release extraction (`extraction/earnings.py`, 96–100% vs XBRL).
- Lesson from phase B: more information did not help the single call. First candidate design: the LLM **extracts** numeric
  scores from news and filings (earnings surprise, guidance change, tone) and a logistic model decides; scored with rank IC.

### Phase D — Demo
- Streamlit page: forward-test track record, per-variant results, one forecast with its sources and rationale.
- `docker run` (or one `make demo` command) starts it on sample data.

### Phase E — Later, only with enough independent resolved forecasts
- Confidence recalibration from forward-test outcomes.
- Wider universe (S&P 100): the cheapest way to measure a ranking signal precisely.
- Check the negative rank IC on the live forward test (new dates) before using it.
- Retrieval (measured in phase B): hybrid helps relevance, not forecasts; the cross-encoder reranker, with the current query, favours price-move recaps.

---

## 6. Out of scope (deliberately cut)

Kafka/RabbitMQ queue, Redis, MongoDB, Neo4j/GraphRAG, PyG GNN, sentiment fine-tuning, FRED macro, MLflow/Langfuse.
They add infrastructure, not evidence. A finished, measurable core is worth more than many half-built services.

---

## 7. Main risks

| Risk | Mitigation |
|---|---|
| Data leakage (incl. LLM already knowing outcomes) | Point-in-time tests; forward test on dates after the model's cutoff; backfill reported separately |
| Overlapping 30-day windows inflate n | Spaced evaluation dates; count independent outcomes |
| No meaningful baseline | Always-up and logreg on identical rows; paired comparison |
| Free-tier LLM quotas (Groq: 100 requests/day/model) | Ollama for development; quota-aware backfill; official runs on one model only |
| Scope creep | Follow phases A → E in order; §6 stays cut |

---

## 8. Final portfolio checklist

- [x] README with real architecture, results table and chart
- [x] Runs on sample data without API keys; CI green
- [x] Point-in-time tests mentioned in README
- [x] Phase B evaluation: 20 tickers, independent dates, relative metrics
- [ ] LangGraph agent with guardrails + critique, compared to single call
- [x] Streamlit demo of the forward-test track record
- [x] Honest "Limitations" section (including negative results)
- [x] Disclaimer: not financial advice
