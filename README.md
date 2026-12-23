# Stock Intelligence Agent

[![CI](https://github.com/SimoneBoesso/stock-intelligence-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/SimoneBoesso/stock-intelligence-agent/actions/workflows/ci.yml)

**Would Warren Buffett buy this stock, at this price?** Pick one of 20 large US companies: agents read its
latest SEC filings (RAG), research the web, argue for and against, and a judge gives a rating.

> Demonstration project, not financial advice. Design and phases: [docs/buffett_plan.md](docs/buffett_plan.md)
> (Italian).

## What it does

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

## The 20 companies, 22 December 2026

| Rating | Companies |
|---|---|
| ✅ Buy | UNH (margin of safety 34%) |
| ⏳ Wait for a better price | the other 19 |

Most are good businesses at prices above the value code estimates (a 10% discount rate, growth capped at 12%):
"wait" is the expected answer for large US companies at the end of 2026, not a flaw.

## Measured

Five measurements fixed before building it, on 60 analyses (20 companies, 3 runs each). Details and
limits: [docs/results.md](docs/results.md).

| Measurement | Result |
|---|---|
| Figures against the 10-K, checked by hand | 8 of 8 match, after fixing a bug this test found |
| Claims with a valid source, before the check in code | 76% (filings 82%, web 62%); 100% after |
| Same rating in all 3 runs | 18 of 20 companies |
| Judge proposing a rating the numbers forbid | 0 of 60 runs |
| Companies Berkshire owns or owned (AAPL, V, MA, CVX) | no "buy" (10 wait, 2 avoid) |
| Same rating as "buy if code allows it, otherwise wait" | 57 of 60 runs |

- **The rating is decided by code.** At these prices, the margin of safety decides it: the agents changed
  the rating in only 3 of 60 runs.
- **Those are the close calls,** and they are also the ratings that change between runs: for UNH, the only
  company above the 25% margin, the judge gave wait, buy, buy.
- **What the agents add:** the reasons, checked against their sources, not the decision.
- **With cheaper companies the agents do decide** (6 companies, 18 runs, added afterwards): they never
  matched the rule, and never chose "buy", even in the 12 runs where code allowed it.

## Dashboard

```bash
streamlit run dashboard/app.py
```

- The page shows:
  - the rating and the decisive reasons, each with its sources (a click shows the metric, the filing passage
    with the quote highlighted, or the web page);
  - price against intrinsic value;
  - ten years of figures;
  - the analyst's reading of the filings, with the dropped claims and why;
  - bull and bear side by side;
  - the news;
  - the agent graph with times, searches and tokens.
- **Without API keys** it shows the saved analyses in `data/sample/analyses/`. Of the web pages they keep only
  the title, link, date and quoted sentence.
- **With `GROQ_API_KEY`, `TAVILY_API_KEY` and `SEC_USER_AGENT` in `.env`** it can run a new analysis, following
  the steps live (about a minute, about 70k tokens).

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
streamlit run dashboard/app.py                     # the saved analyses, no keys needed
python scripts/pipeline/update_data.py             # SEC filings, XBRL, prices, embeddings (SEC_USER_AGENT)
python scripts/analyze.py --ticker MSFT            # one analysis (GROQ_API_KEY, TAVILY_API_KEY)
python scripts/precompute_demo.py                  # the analyses of the demo
```

More in [docs/development.md](docs/development.md).

## Stack

Python · LangGraph · Groq / Ollama · sentence-transformers + BM25 · Tavily · SEC EDGAR + XBRL · Pydantic ·
Streamlit · pytest + ruff on GitHub Actions

## License

[GPL-3.0](LICENSE)
