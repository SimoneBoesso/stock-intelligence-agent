# Stock Intelligence Agent

[![CI](https://github.com/SimoneBoesso/stock-intelligence-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/SimoneBoesso/stock-intelligence-agent/actions/workflows/ci.yml)

**[▶ Live demo](https://stock-intelligence-agent.streamlit.app)** (sample data, no sign-up)

**What did a company earn this quarter, and why?** An LLM reads the earnings release and the SEC filings (RAG) and writes a short brief. Every reason quotes its source, and is shown only if it passes the checks.

> Demonstration project, not financial advice.

## Results

| Question | Answer |
|---|---|
| Can the LLM **read** an earnings release? | **Yes.** 96–100% accuracy on revenue, net income and EPS from 120 press releases, checked against SEC filings† |
| Can it **explain** why the figures changed? | **Mostly.** 88% of the reasons shown are correct (49 of 56); without the checks 74%‡ |

*† Excluding figures the release does not state, a rule added after the first run. Under the original protocol revenue accuracy was 84.6%, below the 95% target; both are [reported](docs/results.md#1-reading-earnings-releases-december-2026).*

*‡ 20 companies, on a quarter not used to build the brief; 95% interval 76–94%. **The labels come from an AI, not from a person** (assigned before seeing the outcome of the checks). Most of the gain comes from the checks in code: the LLM judge found none of the 7 errors left ([details](docs/results.md#2-explaining-earnings-december-2026)).*

**Main caveats:** 20 large US companies, few reasons per company, labels by an AI. Full tables, error analysis and limitations: **[docs/results.md](docs/results.md)**.

**Before this:** the project started by asking whether an LLM can forecast which stocks beat the market. It cannot: 41–48% hit rate against 51% for always answering "up", even with better retrieval. That experiment (LanceDB news index, daily live test, baselines) is archived in the tag [`forecast-v1`](https://github.com/SimoneBoesso/stock-intelligence-agent/tree/forecast-v1).

## How it works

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

- **Figures:** the LLM extracts them, code finds them again in the release and compares them with the year before (SEC XBRL data).
- **Search:** embeddings and BM25, fused, over the documents of the quarter only.
- **Tests with rules set first:** protocol and target are committed before each run, on documents the system has not seen.

## Try it (no API keys)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
streamlit run dashboard/app.py        # the demo, on sample data
pytest -q
```

A new brief needs a Groq key and the SEC downloads: see [how to run it](docs/development.md#write-a-new-brief).

## Stack

Python · pandas · sentence-transformers · BM25 · Groq / Ollama · Pydantic · SEC EDGAR + XBRL · Streamlit · pytest + ruff on GitHub Actions

## Documentation

| | |
|---|---|
| [Results in detail](docs/results.md) | tables, statistics, error analysis, limitations |
| [How to run it](docs/development.md) | full pipeline, where to start reading, repository layout |
| [Extraction protocol](docs/extraction.md) (Italian) | written before the first run, with every later change |
| [Earnings brief](docs/earnings_agent_plan.md) (Italian) | design, rules set before each test, every change |

## License

[GPL-3.0](LICENSE)
