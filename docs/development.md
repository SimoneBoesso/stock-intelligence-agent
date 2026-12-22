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
python scripts/pipeline/download_filings.py       # text of 8-K, 10-Q and 10-K
```

Data stays under `data/`, not committed. Downloads are incremental.

For development without API limits, use a local model with [Ollama](https://ollama.com):
`ollama pull qwen2.5:7b-instruct`, then `LLM_PROVIDER=ollama`.

## Repository layout

```
src/stock_intelligence/   the logic
  data/                   SEC filings and XBRL: download and parsing
  rag/                    chunking, hybrid search (embeddings + BM25, RRF), checks on quotes
  llm/                    LLM client
  evaluation/             confidence intervals
  config.py               paths, constants, logging
scripts/pipeline/         downloads from the SEC
dashboard/                Streamlit app
docs/                     plan
tests/
```
