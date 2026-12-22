# How to run it

Back to the [README](../README.md). The project is being rebuilt: see [buffett_plan.md](buffett_plan.md).

## Tests (no API keys)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

## Data

```bash
cp .env.example .env                              # GROQ_API_KEY, SEC_USER_AGENT
python scripts/pipeline/update_data.py           # latest 10-K and 10-Qs, XBRL, prices, passage vectors
```

Then `python scripts/tools/fundamentals.py --tickers MSFT` prints the metrics and the intrinsic value,
and `python scripts/analyze.py --ticker MSFT --no-update` runs the agents (about a minute; needs GROQ_API_KEY and
TAVILY_API_KEY) and saves `data/processed/analyses/MSFT.json`.

Data stays under `data/`, not committed. Only what is missing or older than a day is downloaded;
the dashboard calls the same function (`data/ensure.py`) for the company you pick.

For development without API limits, use a local model with [Ollama](https://ollama.com):
`ollama pull qwen2.5:7b-instruct`, then `LLM_PROVIDER=ollama`.

## Repository layout

```
src/stock_intelligence/   the logic
  data/                   SEC filings, XBRL, prices: download, parsing, ensure_data
  fundamentals/           Buffett's metrics, sectors, intrinsic value (code only, no LLM)
  agents/                 analyst (RAG), researcher (web), bull, bear, judge; ReAct sub-graph; source checks
  orchestrator/           the LangGraph graph, rules on the rating, dossier, JSON result
  rag/                    chunking, hybrid search (embeddings + BM25, RRF), search_filings tool, checks on quotes
  llm/                    chat models (Groq, Ollama)
  evaluation/             confidence intervals
  config.py               paths, constants, logging
scripts/pipeline/         data update, ticker → SEC id map
scripts/analyze.py        one full analysis from the command line
scripts/tools/            fundamentals.py: metrics and value of one or all companies
dashboard/                Streamlit app
docs/                     plan
tests/
```
