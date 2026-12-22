# Stock Intelligence Agent

[![CI](https://github.com/SimoneBoesso/stock-intelligence-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/SimoneBoesso/stock-intelligence-agent/actions/workflows/ci.yml)

**[▶ Live demo](https://stock-intelligence-agent.streamlit.app)** (sample data, no sign-up)

**LLM + RAG on financial documents, built around honest measurement.** It tests two things an LLM could do with company news and SEC filings:

1. **Explain earnings:** a quarterly brief where every reason quotes its source and a second LLM checks it *(in progress)*.
2. **Forecast stocks:** will a stock beat the market over the next 30 trading days?

> Demonstration project, not financial advice.

## Results

| Question | Answer |
|---|---|
| Can the LLM **read** an earnings release? | **Yes.** 96–100% accuracy on revenue, net income and EPS from 120 press releases, checked against SEC filings† |
| Can it **explain** why the figures changed? | **Mostly.** 88% of the reasons shown are correct (49 of 56); without the checks 74%‡ |
| Can it **forecast** which stocks beat the market? | **No.** 41–48% hit rate against 51% for always answering "up" |
| Does **better retrieval** help the forecast? | **No.** Hybrid search finds more relevant news (NDCG@5 0.63 → 0.69), but the forecasts do not improve |

![Hit rate and rank IC per retrieval version](docs/figures/phase_b.png)

*20 large US stocks, `gpt-oss-20b`, 140 forecasts per version on dates 30 trading days apart, plus one run on 21 overlapping dates.*

*† Excluding figures the release does not state, a rule added after the first run. Under the original protocol revenue accuracy was 84.6%, below the 95% target; both are [reported](docs/results.md#3-reading-earnings-releases-december-2026).*

*‡ 20 companies, on a quarter not used to build the brief; 95% interval 76–94%. **The labels come from an AI, not from a person** (assigned before seeing the outcome of the checks). Most of the gain comes from the checks in code: the LLM judge found none of the 7 errors left ([details](docs/results.md#4-explaining-earnings-december-2026)).*

**Main caveats:** few independent dates (7), only mega-caps, gaps in the news archive, and retrieval relevance labels assigned by an AI. Full tables, error analysis and limitations: **[docs/results.md](docs/results.md)**.

## The earnings brief

Alphabet, third quarter of 2026 (excerpt, sentences shortened):

> **Revenue: $127.6 billion, +25% on a year before**
> - Google Cloud revenue increased by $15.6B *(62% of the change)*
> - Google Services revenue rose by $9.3B *(37% of the change)*

```
press release ─► LLM extracts the figures ─► code checks them, computes the changes
SEC filings ─► hybrid search ─► LLM writes the reasons, each with a quote
                                  ├─► code checks quotes and numbers
                                  └─► LLM judge checks period, scope and meaning
```

[![The brief of Microsoft in the demo, with a source open](docs/figures/dashboard.png)](https://stock-intelligence-agent.streamlit.app)

The LLM reads and writes, code does the arithmetic. The demo shows 20 briefs, with the rejected reasons and the known errors too. **Main error found, now checked in code:** explaining the quarter with a sentence about the full year. It caused about 20 of the 34 errors of the first test; in the second, one of the 7 that got through.

## The forecast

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

## Stack

Python · pandas · sentence-transformers · LanceDB · BM25 · Groq / Ollama · Pydantic · scikit-learn · Streamlit · pytest + ruff on GitHub Actions

## Documentation

| | |
|---|---|
| [Results in detail](docs/results.md) | tables, statistics, error analysis, limitations |
| [How it works and how to run it](docs/development.md) | architecture, look-ahead tests, full pipeline, repository layout |
| [Forecast pipeline](docs/prediction_pipeline.md) (Italian) | every step of a forecast and how it is measured |
| [Extraction protocol](docs/extraction.md) (Italian) | written before the first run, with every later change |
| [Earnings brief](docs/earnings_agent_plan.md) (Italian, in progress) | design, rules set before each test, every change |

## License

[GPL-3.0](LICENSE)
