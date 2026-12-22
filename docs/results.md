# Results in detail

Back to the [README](../README.md). Contents: [reading earnings releases](#1-reading-earnings-releases-december-2026) · [explaining earnings](#2-explaining-earnings-december-2026) · [the archived forecasts](#3-the-archived-forecasts-december-2026) · [limitations](#4-limitations)

## 1. Reading earnings releases (December 2026)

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

## 2. Explaining earnings (December 2026)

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

## 3. The archived forecasts (December 2026)

The first question of the project: given news, price metrics and SEC filings from before a date, can an LLM say whether a stock will beat SPY over the next 30 trading days? 20 stocks, 7 dates without overlapping outcomes, 140 forecasts per version.

| What the LLM reads | LLM · news | LLM · news + metrics | Always "up" |
|---|---|---|---|
| Vector search, 5 news | 47.1% | 44.3% | 50.7% |
| Hybrid search (vector + BM25), 5 news | 40.7% | 44.3% | 50.7% |
| Hybrid search + 2 passages of SEC filings | 44.3% | 41.4% | 50.7% |

- **No version beats "always up".** Neither does a logistic regression on the price metrics, which predicts "up" 99% of the time.
- **Better retrieval did not help:** hybrid search found more relevant news (NDCG@5 0.63 → 0.69, labels by an AI), the forecasts did not improve.
- **So the target changed:** from predicting the market to explaining documents, where an answer can be checked against its source.

Code, full tables, figures and the live forward test are in the tag [`forecast-v1`](https://github.com/SimoneBoesso/stock-intelligence-agent/tree/forecast-v1), in particular its [results](https://github.com/SimoneBoesso/stock-intelligence-agent/blob/forecast-v1/docs/results.md).

## 4. Limitations

- **Labels by an AI:** no person has checked the reasons yet.
- **20 large US companies:** smaller ones may write their filings in a less regular way.
- **Few reasons:** 56 shown in the last test, so the intervals are wide.
- **The figures are extracted, not taken from XBRL:** at release time XBRL is not out yet. Berkshire and Exxon do not state revenue in the releases tested.
- **The fourth quarter is the hardest:** the 10-K explains the year, so the reasons can only come from the press release.
