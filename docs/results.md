# Results in detail

Back to the [README](../README.md). Contents: [forecasts](#1-forecasts-phase-b-december-2026) · [retrieval](#2-retrieval-measured-on-its-own) · [reading earnings releases](#3-reading-earnings-releases-december-2026) · [explaining earnings](#4-explaining-earnings-december-2026) · [limitations](#5-limitations)

## 1. Forecasts (phase B, December 2026)

![Hit rate and rank IC per retrieval version](figures/phase_b.png)

**Protocol.** 20 large US stocks, forecast dates 30 trading days apart (no overlapping outcome windows), every input point-in-time, `openai/gpt-oss-20b` on Groq. Target: does the stock beat SPY over the next 30 trading days? Every version is scored on the **same rows** as "always up" and a logistic regression on price metrics, and the arms are compared pairwise.

| Retrieval (what the LLM reads) | Rows | LLM · news | LLM · news + metrics | Always "up" | Rank IC · news (t) |
|---|---|---|---|---|---|
| v1: vector search, 5 news | 140 | 47.1% | 44.3% | 50.7% | −0.12 (−2.1) |
| v2: hybrid (vector + BM25), 5 news | 140 | 40.7% | 44.3% | 50.7% | −0.14 (−1.7) |
| v3: v2 + 2 SEC filing chunks (8-K, 10-Q/10-K MD&A) | 140 | 44.3% | 41.4% | 50.7% | −0.15 (−1.1) |
| v1 on 21 dates, 10 trading days apart | 420 | 48.0% | 44.4% | 50.6% | −0.08 (−1.8)* |

*Overlapping windows: the t uses Newey-West standard errors. Rank IC = Spearman correlation, on each date, between the LLM's score and the realized excess return of the 20 stocks (0 = no skill); see [how it is measured](prediction_pipeline.md#71-come-misuriamo-hit-rate-e-classifica-rank-ic).*

**Reading it honestly**

- **No version beats "always up".** With v1 the gap is not significant (McNemar p = 0.44 news, 0.29 news + metrics); news-only v2 is significantly worse (p = 0.009).
- **Better retrieval did not mean better forecasts.** Hybrid retrieval was measured on its own first: NDCG@5 0.629 → 0.692 on AI-assigned relevance labels ([details](#2-retrieval-measured-on-its-own)). The forecasts did not improve, and adding SEC filings changed nothing measurable either. More or more relevant information is not the bottleneck for this target.
- **The LLM's ranking leans the wrong way:** the stocks it likes most did slightly worse (rank IC negative on 15 of 21 dates). This is consistent with news being already priced in and reversing, but it is **not significant** (|t| < 2 on 21 dates) and it shrank as dates were added. It is tracked on the live forward test, not used.
- **Confidence is not calibrated:** forecasts stated with confidence > 0.7 were not more accurate.

![Rank IC on each date](figures/phase_b_rank_ic.png)

*Regenerate with `scripts/tools/make_phase_b_figures.py`. A live forward test (AAPL, MSFT, PG, logged daily before the outcome) keeps running alongside.*

## 2. Retrieval, measured on its own

Before spending LLM calls, each strategy is scored on the news it returns: NDCG@5 on 30 (ticker, date) pairs, 420 relevance labels (0–2).

| Strategy | NDCG@5 | Price recaps in top 5 | Distinct sources in top 5 |
|---|---|---|---|
| **Hybrid: vector + BM25, fused with RRF (v2)** | **0.692** | 7% | 1.9 |
| Vector search (v1, baseline) | 0.629 | 11% | 1.7 |
| Multi-query: 4 focused queries, RRF | 0.580 | 7% | 2.3 |
| Vector top-50 + cross-encoder rerank | 0.428 | 18% | 1.2 |

- **Hybrid is the best, but the margin is small:** +0.06 over the baseline, Wilcoxon p = 0.09 on 30 pairs.
- **The reranker was dropped.** With this query, `ms-marco-MiniLM-L-6-v2` pushes templated price recaps to the top ("Stock Moves −1.39%: What You Should Know"), which say nothing the price metrics do not.
- **A suspicious number, traced to its cause.** The reranker first scored 0.169: 60% of its results had no label and counted as irrelevant. After labeling them it scores 0.428. The script now reports label coverage and warns when it is incomplete.

*Regenerate with `scripts/evaluation/eval_retrieval.py`. The recap and source columns are measured on all 160 pairs, without labels.*

## 3. Reading earnings releases (December 2026)

**Protocol** ([written before the run](extraction.md)). For every earnings 8-K (item 2.02) of the 20 stocks since July 2025 (120 press releases), the LLM reads the full release (EX-99.1) and returns the GAAP figures of the quarter just ended. Each figure is compared with what the company later tagged in XBRL in its 10-Q/10-K (SEC companyfacts): a ground truth that depends neither on the LLM nor on us. Correct = within 1% (releases round to $0.1 billion) or 1 cent for EPS. Pre-registered threshold: ≥ 95% on revenue and EPS with `gpt-oss-20b`.

| Field | gpt-oss-20b [95% CI] | gpt-oss-120b | gpt-oss-20b, protocol v1 |
|---|---|---|---|
| Revenue | **96.1%** (99/103) [90.4–98.5] | 97.1% | 84.6% (99/117) |
| Net income | **96.4%** (107/111) [91.1–98.6] | 98.2% | 91.5% (107/117) |
| Diluted EPS | **100%** (82/82) [95.5–100] | 100% | 93.2% (82/88) |

**Reading it honestly**

- **The pre-registered protocol (v1) missed the threshold** (84.6% on revenue). Reading every error showed that 26 of the 34 were not extraction errors: six AbbVie "item 2.02" 8-Ks are guidance updates, not earnings releases, and Berkshire and Exxon never state revenue in their releases. The LLM correctly answered `null` in all 26.
- **Protocol v2 was written down and committed before rescoring:** a field whose true value does not appear in the release in any standard format (`15,423`, `15.4 billion`, `0.52`) is left out. The rule is deterministic, uses no LLM and no judgement, and only re-judges the same answers. Both versions are reported.
- **The 8 remaining errors, read one by one:** 4 revenue-definition cases caused by an ambiguous prompt (Costco net sales vs total revenue with membership fees; Chevron "total revenues and other income"), 2 rounded headline figures instead of the exact table value (P&G), 2 wrong lines (Exxon net income including non-controlling interests). No unit ("in millions") or sign errors.
- **The bigger model is not needed:** `gpt-oss-120b` gains 1–2 points, within noise.
- **Next:** the prompt fixes for these cases will be tested only on releases the prompt has never seen (January–February 2027 earnings season).

*Reproduce with `scripts/pipeline/download_earnings_sources.py` and `scripts/evaluation/eval_extraction.py --name v1` (~120 LLM calls, a few cents).*

## 4. Explaining earnings (December 2026)

**What it does.** For one earnings release, `gpt-oss-20b` writes up to three reasons for the change in revenue and in net income, each with a quote. Code checks that quotes and numbers exist in the source and that the quote is about the quarter; `gpt-oss-120b` then judges whether the reason matches its source in period, scope and direction. Only what passes both is shown.

**Two tests, both with the rules committed before the run.** A reason is correct if the source says or clearly implies it, for this quarter, in the right direction, naming the segment when it is about one.

| Correct reasons (95% interval) | First test: latest quarter, 15 companies | Second test: the quarter before, 20 companies |
|---|---|---|
| Version | first version, judge run separately | period check, judge inside the brief |
| With no checks | 49/83, 59% (48–69) | 75/102, 74% (64–81) |
| After the code checks | 40/64, 62% (50–73) | 58/65, 89% (79–95) |
| **After code and judge (what is shown)** | **32/39, 82% (67–91)** | **49/56, 88% (76–94)** |

**Reading it honestly**

- **The target was 85%: the estimate is above it, but the interval starts at 76%.** It is not proven.
- **The labels come from an AI, not from a person.** The same AI helped build the system. In the second test it labelled the reasons before seeing the outcome of the checks on each one (it had seen how many were accepted per company).
- **In the second test the judge did not help:** of the 7 errors left by the code it found none, and it rejected 9 correct reasons. In the first test it had found 17 of the 24 left by a weaker code check. Its value on top of the current code is not shown.
- **The checks are too strict:** 26 of the 75 correct reasons were rejected, 17 by the code. The usual cause is a quote copied with a small change, a correct sum that is not in the quote, or "11%" where the source says "11.0%".
- **The errors left are about meaning:** two overstate a cause ("the main driver", "the largest contributor"), others misread the source (Mastercard's rebates lower revenue, they do not raise it). Only one is about the wrong period.
- **Three briefs of 20 show no reason:** Costco (the 10-K explains the year, not the quarter), UnitedHealth (four reasons, three of them correct and rejected) and Exxon (no figures extracted from the release).
- **The intervals are optimistic:** they treat reasons as independent, but those of one company share sources and errors. The companies of the second test are the same, only the documents are new.

## 5. Limitations

- **Few independent dates:** a year of full news history gives 7 non-overlapping 30-day windows; the 21-date run overlaps and is corrected, not independent.
- **20 mega-caps only:** the most efficiently priced stocks; a ranking signal needs a wider universe to be measured precisely.
- **Gaps in the news archive:** Yahoo articles are nearly missing from 14 to 31 August 2026 (this affects the 25 August evaluation date), BRK-B has few articles before September 2026, and NVDA is at or near Finnhub's cap of 250 articles per request on 24 days, so some articles are probably missing.
- **Relevance labels by an AI:** the NDCG labels for the retrieval comparison were assigned by an LLM, not by people, and have not been checked by hand yet. The 90 labels added later for the reranker were not blind to the strategy.
- **The logistic baseline is close to "always up":** on 2023–2026 data it predicts `up` 99% of the time (probability 0.45–0.58): the price metrics carry almost no signal for this target.
- **Retrieval:** v1 (default) uses one fixed query and returns mostly Yahoo commentary; v2/v3 are measured but off by default because they did not improve the forecasts.
- **Cited sources are not yet checked** against the retrieved news. The dashboard only shows whether each link exists in the archive.
- **API limits:** the evaluations ran on Groq's pay-as-you-go tier (cents per run); the free tier allows 100 requests per day per model.
- **One live news source:** the daily job downloads from Finnhub only. GDELT was dropped after measuring it: 2% of the archive, about 1% of the retrieved news (8 of 765), and up to 15 minutes of rate-limit retries per run. Its download code was then removed; the articles already in the index stay there.
- **Backfill is not a live test:** the news archive was assembled after the fact. Only the forward test is fully clean.
