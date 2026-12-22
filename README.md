# Stock Intelligence Agent

[![CI](https://github.com/SimoneBoesso/stock-intelligence-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/SimoneBoesso/stock-intelligence-agent/actions/workflows/ci.yml)

**Would Warren Buffett buy this stock, at this price?** Pick one of 20 large US companies: agents read its
latest SEC filings (RAG), research the web, argue for and against, and a judge gives a rating.

> **Work in progress.** Design and phases: [docs/buffett_plan.md](docs/buffett_plan.md) (Italian).
> Demonstration project, not financial advice.

## What it will do

```
SEC filings ─► download if missing ─► XBRL: 10 years of figures ─► code: metrics, intrinsic value
                                    └► 10-K / 10-Q passages ──┐
                                                              ├─► analyst agent (RAG): moat, management, risks
Tavily ───────────────────────────────────────────────────────┴─► research agent: recent news, competition
                                                                       │
                                               bull agent ◄────────────┴────────────► bear agent
                                                     └──────────► judge ◄──────────────┘
                                         rating: Buy · Wait for a better price · Avoid · Outside the circle
```

- **A valuation, not a forecast:** does the company pass Buffett's tests at today's price? Code computes the
  numbers and the intrinsic value; the LLM judges what numbers cannot (moat, management).
- **Every claim has a source:** a metric, a passage of a filing, or a web page. Code drops claims without one.
- **Orchestration with LangGraph:** analyst and researcher run in parallel, then bull and bear; the trace of
  every step is shown.

## Earlier versions

- **Verified earnings brief** (tag [`earnings-brief-v1`](https://github.com/SimoneBoesso/stock-intelligence-agent/tree/earnings-brief-v1)):
  an LLM explains why a company's quarterly figures changed, quoting SEC filings. 96–100% accuracy reading
  the figures, 88% of the reasons shown correct.
- **Forecasting** (tag [`forecast-v1`](https://github.com/SimoneBoesso/stock-intelligence-agent/tree/forecast-v1)):
  can an LLM tell which stocks beat the market? No: 41–48% hit rate against 51% for always answering "up".
  This is why the new project gives a valuation, not a forecast.

## Try it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

More in [docs/development.md](docs/development.md).

## Stack

Python · LangGraph · Groq / Ollama · sentence-transformers + BM25 · Tavily · SEC EDGAR + XBRL · Pydantic ·
Streamlit · pytest + ruff on GitHub Actions

## License

[GPL-3.0](LICENSE)
