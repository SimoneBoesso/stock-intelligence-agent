# Results: the measurements of phase 8

The five measurements fixed before building it ([plan](buffett_plan.md), section 10), on
**60 analyses: the 20 companies, 3 runs each**, 22 December 2026.

- **Setup:**
  - data frozen (same filings, XBRL and prices in every run);
  - model `openai/gpt-oss-120b` on Groq, temperature 0;
  - the web searches are live, so the news an analysis sees can differ between runs.
- **Reproduce:** `python scripts/evaluation/measure.py run --runs 3`, then `report`. The numbers are in
  [`data/sample/evaluation/summary.json`](../data/sample/evaluation/summary.json).
- **Cost per analysis (median):** 59k tokens (40k–110k), 33 seconds (22–42), about 5 web searches.

## Summary

| Measurement | Result |
|---|---|
| 1. Figures against the 10-K, checked by hand | 8 of 8 match, after fixing the bug this test found |
| 2. Claims with a valid source, before the check in code | 76% (filings 82%, web 62%); 100% after |
| 3. Same rating in all 3 runs | 18 of 20 companies |
| 4. Judge proposing a rating the numbers forbid | 0 of 60 runs |
| 5. Companies Berkshire owns or owned | no "buy" (10 wait, 2 avoid); others: 46 wait, 2 buy |
| 6. Same rating as a two-line rule (added afterwards) | 57 of 60 runs |
| 7. Cheaper companies where "buy" is allowed (added afterwards) | "buy" chosen in 0 of 12 runs; same as the rule in 0 of 18 |

## 1. Figures

Eight figures checked by hand against the income statement, cash flow statement and balance sheet of the
10-K: MSFT 2024 revenue, net income and operating income; AAPL 2023 revenue, net income and operating
cash flow; JPM 2023 net income and equity ([test](../tests/test_xbrl_known_values.py)).

**The test found a bug.** JPM's 2023 net income read 49,600 million instead of 49,552.

- **Cause:** since 2022, proxy statements (DEF 14A) tag net income in their "pay versus performance"
  tables, rounded. Filed after the 10-K, they counted as the latest restatement.
- **Fix:** only figures from 10-K and 10-Q reports are used now.
- **Impact:** four companies were affected. Three by a few million (JPM, HD, CVX). One materially: MRK's
  2021 net income read 12,345 million instead of 13,049. MRK's analyses were run again.

## 2. Citations

Every claim of the analyst (on the filings) and of the researcher (on the web) carries a source id and a
quote. Code keeps it only if:

- the quote is in the cited source, word for word;
- every number of the claim is in the quote.

| | Filings | Web | All |
|---|---|---|---|
| Valid as the runs checked them | 68% | 56% | 64% |
| Valid with the ellipsis fix (below) | **82%** | **62%** | **76%** |
| After the check (what bull, bear and judge see) | 100% | 100% | 100% |

**The check was too strict.** Of the 266 quotes "not in the passage", 180 were in it: the model had left
out words and marked them with "…".

- **Rule now:** a quote with an ellipsis passes if every piece has at least 3 words and is in the
  source, word for word and in order.
- **Recheck:** the same 1,227 claims were checked again with the new code, with no LLM call (the check is
  code).
- **Why the rest are dropped (with the fix):**
  - numbers in the claim that are not in the quote: 186;
  - the quote is really not in the source: 106;
  - the quote is too short: 5.

**Bull and bear:** 89% of their points cited only facts of the dossier and numbers found in them. The other
11% were dropped before the judge.

**What "valid" does not mean:** code proves the quote exists and holds the numbers, not that it supports
the claim. That was not measured.

## 3. Stability

| | Same in all 3 runs |
|---|---|
| Rating | 18 of 20 |
| Quality of the business (excellent / good / weak) | 16 of 20 |
| Moat (wide / narrow / none) | 18 of 20 |

The two ratings that changed:

- **UNH: wait, buy, buy.** UNH is the only company above the 25% margin of safety (34%), so the only one
  where "buy" is allowed. The judge weighed its regulatory and legal risks differently from run to run.
  The rating is uncertain exactly where the decision is close.
- **CVX: avoid, wait, avoid.** CVX has a margin of safety of −149% and a ten-year ROE of 8%. The
  judge chose between "too expensive, wait" and "not a Buffett business, avoid": both readings are
  defensible.

**A weakness:** the moat came out "wide" in 58 of 60 runs. All 20 are large, dominant companies, but the
analyst barely tells them apart.

## 4. The judge and the limits of code

- **Limits:** code allows "buy" only with a margin of safety of at least 25% and at least half of the
  tests passed. The judge never proposed a rating these limits forbid (0 of 60), so code never had to lower
  one.
- **Numbers of its own:** in 8 of 60 runs, a reason of the judge held a number not in the facts it cited.
  - **What they were:** mostly intrinsic or market values in billions (AAPL 2,672.8 and 4,987.9). The
    values are right, but the reason did not cite the valuation facts they come from.
  - **On the page:** they show as warnings.

## 5. Common sense

Berkshire owns or owned AAPL, V, MA and CVX.

| | Buy | Wait | Avoid |
|---|---|---|---|
| Berkshire's (12 runs) | 0 | 10 | 2 |
| The other 16 (48 runs) | 2 | 46 | 0 |

- **No preference for Berkshire's stocks:** the system shows none. That is expected: Berkshire bought them
  at other prices, and today they trade above the value code estimates.
- **What it does not prove:** this proves nothing about the ratings being right. It only shows they are
  not absurd.

## 6. Do the agents change the rating? (added after the first results)

This measurement was not in the plan: the first results raised the question.

- **The rule:** "buy" if the code's limits allow it, otherwise "wait". It needs no LLM.
- **Result:** the agents gave the same rating in **57 of 60 runs**. The three differences:
  - CVX "avoid" twice: the rule says "wait";
  - UNH "wait" once: the rule says "buy".
- **Why:** "buy" was allowed in only 3 of 60 runs, all UNH's. For every other company, code leaves
  the judge only "wait", "avoid" or "outside the circle", and "wait" is the natural answer for a good
  business at a high price.

**What this means.** For these 20 companies, at these prices, **the rating is decided by code**: by the
margin of safety. The agents decide it only at the margins, and these are the very cases that change
from run to run (measurement 3).

What the agents add is:

- **the reasons and their sources:** why a business is good or fragile, with the passages of the filings
  and the news, checked by code;
- **bull and bear:** the arguments on both sides;
- **the quality judgment:** excellent, good or weak.

This is by design: the plan wanted numbers decided by code and judgment by the LLM. The result says
the judgment changes the rating very little. A universe with cheaper companies would give the judge real
choices; with 20 mega-caps at the end of 2026 it has almost none. Measurement 7 tests this.

## 7. Cheaper companies: does the judge choose when "buy" is allowed? (added after measurement 6)

Measurement 6 left a question: with the 20 companies, "buy" was almost never allowed, so the judge had
almost no choice. This tests the agents where the choice is real.

- **How the companies were picked:** 25 cheaper US companies (`candidates` in
  [`config/universe.yaml`](../config/universe.yaml)). Code alone, with no LLM, allows "buy" for only 4 of
  them: **CI, CMCSA, MO, QCOM**. BMY and KHC are controls: a high margin of safety but too few tests
  passed, so "buy" is not allowed. The other 19 add nothing to the question and were not analysed.
- **Runs:** 6 companies, 3 runs each, 18 analyses, same setup as above, 22–23 December 2026. Not in
  the demo.
- **Reproduce:** `python scripts/evaluation/measure.py run --runs 3 --folder candidates --tickers
  BMY,CI,CMCSA,KHC,MO,QCOM`, then `report --folder candidates`. The numbers are in
  [`data/sample/evaluation/summary_candidates.json`](../data/sample/evaluation/summary_candidates.json).

| Company | Margin of safety | "buy" allowed | Ratings | Quality |
|---|---|---|---|---|
| CMCSA | 69% | yes | avoid, avoid, avoid | good |
| CI | 49% | yes | wait, avoid, wait | good, weak, good |
| QCOM | 44% | yes | wait, wait, wait | good |
| MO | 26% | yes | wait, wait, wait | good |
| BMY | 68% | no | avoid, avoid, avoid | weak |
| KHC | 69% | no | avoid, avoid, avoid | weak |

- **Against the two-line rule:** the same rating in **0 of 18 runs** (with the 20: 57 of 60). Here the
  agents, not code, decide the rating.
- **"buy" was allowed in 12 runs and chosen in none.** The judge gave "wait" or "avoid".
- **The limits of code:** the judge never proposed a forbidden rating (0 of 18). No node failed.
- **Stability:** the same rating in all 3 runs for 5 of 6 companies; CI changes, together with its
  quality.
- **Citations:** 76% of the claims had a valid source before the check in code, as with the 20.

**What this means.** When the choice is real, the agents make it, and consistently. But across all
78 analyses "buy" appears only twice (UNH, measurement 5). That may be prudence: these companies are
cheap for known reasons, and the judge names them. It may also be a judge that leans against "buy".
With 4 companies this cannot be told apart.

## Limits

- **20 companies (and 6 cheaper ones), one moment, one model.** These are rates on 60 (and 18) analyses,
  not a benchmark.
- **The checks are mechanical.** They catch invented quotes and numbers, not a quote used out of context.
- **The analyst's and the researcher's summaries are not checked.** The page labels them as such.
- **The valuation is deliberately simple:** a 10% discount rate, growth capped at 12%, and owner earnings
  estimated from capex. It answers "is the price far from a prudent value?", not "what is it worth?".
