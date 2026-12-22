# How to run it

Back to the [README](../README.md).

## Demo and tests (no API keys)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
streamlit run dashboard/app.py
pytest -q
```

The demo reads [`data/sample/briefs.json`](../data/sample/README.md): 20 briefs already written.

## Write a new brief

```bash
cp .env.example .env          # GROQ_API_KEY, SEC_USER_AGENT
python scripts/pipeline/download_filings.py             # text of 8-K, 10-Q and 10-K
python scripts/pipeline/download_earnings_sources.py    # full press releases and XBRL figures
python scripts/tools/earnings_brief.py --ticker MSFT    # about 8 LLM calls
```

Data stays under `data/`, not committed. Downloads are incremental: run them again for new filings.

For development without API limits, use a local model with [Ollama](https://ollama.com):

```bash
ollama pull qwen2.5:7b-instruct
LLM_PROVIDER=ollama python scripts/tools/earnings_brief.py --ticker MSFT
```

## Repeat the evaluations

```bash
python scripts/evaluation/eval_extraction.py --name v1                                # figures against XBRL
python scripts/evaluation/eval_briefs.py --name q2 --quarters-back 1 --from-run v1    # reasons
```

`eval_briefs.py` scores the reasons if the folder of the run has a `labels.csv`.

## Where to start reading

All under `src/stock_intelligence/`, in the order of a brief:

1. `brief/write.py`: the steps, one after the other
2. `extraction/earnings.py`: the LLM reads the figures
3. `brief/card.py`: code checks them and computes the changes
4. `brief/passages.py`, `brief/ranking.py`: the documents of the quarter and the hybrid search
5. `brief/explain.py`, `brief/period.py`: the LLM writes the reasons, code checks quotes, numbers and period
6. `brief/judge.py`: a second LLM checks the meaning
7. `llm/call.py`: how the model is called and forced to answer in JSON

## Repository layout

```
src/stock_intelligence/   the logic
  brief/                  the brief: figures, search, reasons, checks, judge
  extraction/             figures from the earnings release
  data/                   SEC filings and XBRL: download and parsing
  llm/                    LLM client
  evaluation/             confidence intervals
  config.py               paths, constants, logging
scripts/pipeline/         downloads from the SEC
scripts/tools/            write one brief, build the sample
scripts/evaluation/       the two evaluations
dashboard/                Streamlit demo on the sample
data/sample/              the 20 briefs of the demo
docs/                     results, protocols, figures
tests/
```
