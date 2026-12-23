# Stock Intelligence Agent

[![CI](https://github.com/SimoneBoesso/stock-intelligence-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/SimoneBoesso/stock-intelligence-agent/actions/workflows/ci.yml)

**A multi-agent system where code keeps the LLM in check, with measurements of how much the agents
really add.**

Pick one of 20 large US companies and ask: would Warren Buffett buy it, at this price? Agents read its
latest SEC filings (RAG) and the web, argue for and against, and a judge gives a rating. Code computes
every number, checks every quote and decides which ratings the judge may give.

<!-- Live demo: add the Streamlit Community Cloud link here, for example
**[Live demo](https://example.streamlit.app)**: the 20 saved analyses, no keys needed. -->

![The dashboard: UnitedHealth rated "buy", with the reasons, price against value and the margin of safety](docs/img/dashboard-rating.png)

> Demonstration project, not financial advice. Design and phases: [docs/buffett_plan.md](docs/buffett_plan.md)
> (Italian).

## In short

- **The LLM cannot override the numbers.** In 78 analyses the judge never proposed a rating the numbers
  forbid. About a quarter of the agents' claims had no valid source: code dropped them, without asking
  the model.
- **Measured, including the uncomfortable part.** With the 20 large companies, the rating is decided by
  code: the agents give the same rating as a two-line rule in 57 of 60 runs. With cheaper companies the
  agents do decide (0 of 18 the same), but they never choose "buy".
- **What the agents add:** the reasons, each with a checked source; the case for and against; the
  judgment of quality that numbers cannot give.

## How it works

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
- **Every claim has a source:** a metric, a passage of a filing, or a web page. Code drops a claim whose
  quote is not in its source, or whose numbers are not in the quote.
- **Code sets the limits of the rating:** the judge may give only the ratings the margin of safety and
  Buffett's tests allow. A forbidden rating is lowered, and the page says so.
- **Orchestration with LangGraph:** analyst and researcher run in parallel, then bull and bear; the trace of
  every step is shown.

Every source opens on the page, with the quote highlighted in the filing:

![A source of a reason: the passage of the 10-K, with the quoted sentence highlighted](docs/img/dashboard-source.png)

And every analysis shows how it was made: the graph, with time, searches and tokens for each step:

![The agent graph of an analysis: data, fundamentals, analyst and researcher in parallel, check, bull and bear, judge](docs/img/dashboard-agents.png)

## The 20 companies, 22 December 2026

| Rating | Companies |
|---|---|
| ✅ Buy | UNH (margin of safety 34%) |
| ⏳ Wait for a better price | the other 19 |

Most are good businesses at prices above the value code estimates (a 10% discount rate, growth capped at 12%):
"wait" is the expected answer for large US companies at the end of 2026, not a flaw.

## Measured

Five measurements fixed before building it, on 60 analyses (20 companies, 3 runs each), and two added
after the first results. Details and limits: [docs/results.md](docs/results.md).

| Measurement | Result |
|---|---|
| Figures against the 10-K, checked by hand | 8 of 8 match, after fixing a bug this test found |
| Claims with a valid source, before the check in code | 76% (filings 82%, web 62%); 100% after |
| Same rating in all 3 runs | 18 of 20 companies |
| Judge proposing a rating the numbers forbid | 0 of 60 runs |
| Companies Berkshire owns or owned (AAPL, V, MA, CVX) | no "buy" (10 wait, 2 avoid) |
| Same rating as "buy if code allows it, otherwise wait" | 57 of 60 runs |
| Cheaper companies where code allows "buy" (6 companies, 18 runs) | "buy" chosen in 0 of 12 runs; same as the rule in 0 of 18 |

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
