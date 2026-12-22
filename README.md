# Stock Intelligence Agent

[![CI](https://github.com/SimoneBoesso/stock-intelligence-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/SimoneBoesso/stock-intelligence-agent/actions/workflows/ci.yml)

**[▶ Live demo](https://stock-intelligence-agent.streamlit.app)** (sample data, no sign-up)

**An evaluation framework for LLM + RAG systems on financial data.** An LLM reads news, price metrics and SEC filings available before a given date and forecasts whether a stock will beat the market over the next 30 trading days. The focus is measuring it honestly: no look-ahead, real baselines, a live forward test, negative results reported as such.

> Demonstration project, not financial advice.

## Results

| Question | Answer |
|---|---|
| Can the LLM **read** an earnings release? | **Yes.** 96–100% accuracy on revenue, net income and EPS from 120 press releases, checked against SEC filings† |
| Can it **forecast** which stocks beat the market? | **No.** 41–48% hit rate against 51% for always answering "up" |
| Does **better retrieval** help the forecast? | **No.** Hybrid search finds more relevant news (NDCG@5 0.63 → 0.69), but the forecasts do not improve |

![Hit rate and rank IC per retrieval version](docs/figures/phase_b.png)

*20 large US stocks, `gpt-oss-20b`, 140 forecasts per version on dates 30 trading days apart, plus one run on 21 overlapping dates.*

*† Excluding figures the release does not state, a rule added after the first run. Under the original protocol revenue accuracy was 84.6%, below the 95% target; both are [reported](docs/results.md#3-reading-earnings-releases-december-2026).*

**Main caveats:** few independent dates (7), only mega-caps, gaps in the news archive, and retrieval relevance labels assigned by an AI. Full tables, error analysis and limitations: **[docs/results.md](docs/results.md)**.

## How it works

```
news (Finnhub) → embeddings → LanceDB ─┐
prices (yfinance) → returns, volatility ├─► prompt → LLM → validated JSON → scored after 30 trading days
SEC filings (EDGAR, optional) ─────────┘    only data from before the forecast date
```

- **No look-ahead:** the date filter runs before the search, and tests check that same-day news and later prices cannot leak in.
- **Fair comparison:** every version is scored on the same rows as "always up" and a logistic regression on the same metrics.
- **Live forward test:** a daily job logs forecasts before the outcome is known and scores them automatically.

## Try it (no API keys)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python scripts/tools/demo.py          # one forecast, step by step, on sample data
streamlit run dashboard/app.py        # the dashboard
pytest -q
```

![Dashboard: one forecast explained](docs/figures/dashboard.png)

## Stack

Python · pandas · sentence-transformers · LanceDB · BM25 · Groq / Ollama · Pydantic · scikit-learn · Streamlit · pytest + ruff on GitHub Actions

## Documentation

| | |
|---|---|
| [Results in detail](docs/results.md) | tables, statistics, error analysis, limitations |
| [How it works and how to run it](docs/development.md) | architecture, look-ahead tests, full pipeline, repository layout |
| [Forecast pipeline](docs/prediction_pipeline.md) (Italian) | every step of a forecast and how it is measured |
| [Extraction protocol](docs/extraction.md) (Italian) | written before the first run, with every later change |
| [Earnings brief](docs/earnings_agent_plan.md) (Italian, in progress) | a quarterly brief whose claims are checked against the sources by code and by an LLM judge |

## License

[GPL-3.0](LICENSE)
