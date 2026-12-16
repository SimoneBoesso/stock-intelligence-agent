"""Phase B evaluation: forecasts on dates spaced so that outcomes do not overlap.

Consecutive daily forecasts share most of their 30-trading-day outcome window, so
they are not independent tests. Here the forecast dates are one every ``--step``
trading days (default 30 = the label horizon): each (ticker, date) outcome window
is disjoint from the next one for the same ticker.

For every (ticker, date) the same retrieved news and the same point-in-time
metrics feed every arm:
    llm_news           LLM, news only
    llm_news_metrics   LLM, news + metrics (incl. returns vs SPY)
    logreg             logistic regression on the same metrics
    always_up          naive baseline

Resumable and quota-aware: rows are saved after every date to
data/processed/experiments/eval_<name>_preds.parquet; a rerun skips what is done
and retries the rows where an LLM call failed (e.g. no connection).
If the LLM daily quota runs out it saves and exits with code 75: rerun later.
``--max-calls`` stops the same way before the quota is gone (default on Groq: 80 of
the 100 daily requests), so the daily forward test still has requests left. The cap
is per run: launch it once a day, after the daily job.

Usage:
    python scripts/eval_independent.py --name phase_b --start 2025-12-15
    python scripts/eval_independent.py --name phase_b --score-only
    LLM_PROVIDER=ollama python scripts/eval_independent.py --name phase_b_qwen --start 2025-12-15
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import pandas as pd
import yaml
from sentence_transformers import SentenceTransformer

from stock_intelligence.agent.forecast import run_forecast
from stock_intelligence.baseline import compare_paired, fit_logreg, predict_logreg
from stock_intelligence.experiments.log import log_experiment, new_run_id
from stock_intelligence.features import BENCHMARK, build_features, format_metrics, metrics_asof
from stock_intelligence.llm import call as llm_call
from stock_intelligence.llm.call import DailyLimitError
from stock_intelligence.rag.retrieve_news import retrieve_news
from stock_intelligence.trading_days import next_trading_day

BASE_DIR = Path(__file__).resolve().parent.parent
UNIVERSE_FILE = BASE_DIR / "config" / "universe.yaml"
PRICES_FILE = BASE_DIR / "data" / "processed" / "prices.parquet"
LABELS_FILE = BASE_DIR / "data" / "processed" / "labels.parquet"
OUT_DIR = BASE_DIR / "data" / "processed" / "experiments"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUOTA_EXIT_CODE = 75
LLM_ARMS = {"llm_news": False, "llm_news_metrics": True}  # arm -> uses metrics
GROQ_MAX_CALLS = 80  # of 100 requests/day
MAX_CALLS_PER_ROW = 2 * len(LLM_ARMS)  # every arm may retry once on invalid JSON
CONF_BUCKETS = [0.0, 0.6, 0.7, 1.0]


# --------------------------------------------------------------------------- dates
def spaced_dates(prices: pd.DataFrame, start: str, end: str, step: int) -> list[str]:
    """Every ``step``-th trading day (SPY calendar) in [start, end]."""
    days = pd.DatetimeIndex(pd.to_datetime(prices.loc[prices["ticker"] == BENCHMARK, "date"])).sort_values()
    days = days[(days >= pd.Timestamp(start)) & (days <= pd.Timestamp(end))]
    return [d.strftime("%Y-%m-%d") for d in days[::step]]


# --------------------------------------------------------------------------- forecasts
def load_done(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def failed_rows(preds: pd.DataFrame) -> pd.Series:
    """True where an LLM arm has no prediction. Rows skipped for missing metrics are not failures."""
    failed = pd.Series(False, index=preds.index)
    for arm in LLM_ARMS:
        if f"pred_{arm}" in preds:
            failed |= preds[f"pred_{arm}"].isna()
    if "skip_reason" in preds:
        failed &= preds["skip_reason"].isna()
    return failed


def forecast_one(
    ticker: str, date: str, features: pd.DataFrame, logreg, embedder, k: int, sleep: float
) -> dict:
    """All arms for one (ticker, date). Raises DailyLimitError if the LLM quota is gone."""
    row: dict = {"ticker": ticker, "date": date, "llm_model": llm_call.MODEL_NAME, "k": k}
    metrics = metrics_asof(features, ticker, date)  # ValueError if missing/stale
    pred, p_up = predict_logreg(logreg, metrics)
    row.update({**metrics, "pred_logreg": pred, "logreg_p_up": p_up, "pred_always_up": "up"})

    news = retrieve_news(model=embedder, ticker=ticker, query=f"{ticker} company news earnings",
                         current_date=date, top_k=k)
    row["n_news"] = len(news)
    if not news.empty:
        row["news_newest"] = str(news["published_at"].max())
        row["news_oldest"] = str(news["published_at"].min())

    for arm, with_metrics in LLM_ARMS.items():
        try:
            forecast = run_forecast(ticker, date, news, format_metrics(metrics) if with_metrics else None)
            row[f"pred_{arm}"] = forecast.direction.value
            row[f"conf_{arm}"] = float(forecast.confidence)
            row[f"rationale_{arm}"] = forecast.rationale
        except DailyLimitError:
            raise
        except Exception as e:  # one bad reply must not stop the run; it is recorded
            row[f"pred_{arm}"] = None
            row[f"error_{arm}"] = str(e)[:300]
        time.sleep(sleep)
    return row


def run(args: argparse.Namespace, out_path: Path) -> tuple[bool, int]:
    """Produce missing forecasts. Returns (finished, number of new rows)."""
    with open(UNIVERSE_FILE) as f:
        universe = yaml.safe_load(f)
    tickers = args.tickers.split(",") if args.tickers else list(universe["tickers"])

    prices = pd.read_parquet(PRICES_FILE)
    labels = pd.read_parquet(LABELS_FILE)
    end = args.end or pd.to_datetime(labels["date"]).max().strftime("%Y-%m-%d")  # last labelled day
    dates = spaced_dates(prices, args.start, end, args.step)
    print(f"{len(dates)} dates x {len(tickers)} tickers, every {args.step} trading days: {dates}")

    features = build_features(prices)
    logreg = fit_logreg(features, labels)
    embedder = SentenceTransformer(EMBED_MODEL)

    done = load_done(out_path)
    failed = failed_rows(done)
    if failed.any():
        print(f"Retrying {failed.sum()} forecasts that failed in an earlier run")
        done = done[~failed].reset_index(drop=True)
    n_new = 0
    done_keys = set(zip(done["ticker"], done["date"])) if not done.empty else set()

    for date in dates:
        new_rows = []
        for ticker in tickers:
            if (ticker, date) in done_keys:
                continue
            if args.max_calls is not None and llm_call.requests_sent + MAX_CALLS_PER_ROW > args.max_calls:
                done = save(out_path, done, new_rows)
                total = len(dates) * len(tickers)
                wanted = {(t, d) for d in dates for t in tickers}
                n_done = len(wanted & set(zip(done["ticker"], done["date"]))) if not done.empty else 0
                print(f"CALL CAP: {llm_call.requests_sent} LLM requests sent (max {args.max_calls}). "
                      f"Saved {n_done}/{total} forecasts; rerun tomorrow, after the daily job, to resume.")
                return False, n_new + len(new_rows)
            try:
                row = forecast_one(ticker, date, features, logreg, embedder, args.k, args.sleep)
            except DailyLimitError as e:
                print(f"QUOTA at {date} {ticker}: {e}. Saving and stopping; rerun later to resume.")
                save(out_path, done, new_rows)
                return False, n_new + len(new_rows)
            except ValueError as e:  # no metrics for this ticker/date
                row = {"ticker": ticker, "date": date, "skip_reason": str(e)}
            new_rows.append(row)
            print(f"{date} {ticker:6s} news={row.get('n_news', '-')} "
                  f"news={row.get('pred_llm_news')} +metrics={row.get('pred_llm_news_metrics')} "
                  f"logreg={row.get('pred_logreg')}")
        done = save(out_path, done, new_rows)
        n_new += len(new_rows)
    n_failed = int(failed_rows(done).sum())
    if n_failed:
        print(f"WARNING: {n_failed} forecasts failed; rerun the same command to retry them.")
    return True, n_new


def save(path: Path, done: pd.DataFrame, new_rows: list[dict]) -> pd.DataFrame:
    if not new_rows:
        return done
    out = pd.concat([done, pd.DataFrame(new_rows)], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    return out


# --------------------------------------------------------------------------- scoring
def wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (centre - half, centre + half)


def mcnemar_p(only_a: int, only_b: int) -> float:
    """Exact two-sided McNemar (binomial) test on the disagreements."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def attach_labels(preds: pd.DataFrame, labels: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    trading = pd.DatetimeIndex(pd.to_datetime(prices["date"]))
    lab = labels.assign(date=pd.to_datetime(labels["date"]).dt.strftime("%Y-%m-%d"))
    lab_map = lab.set_index(["ticker", "date"])["label"]
    out = preds.copy()
    out["label_date"] = [next_trading_day(d, trading) for d in out["date"]]
    out["label"] = [lab_map.get((t, d)) for t, d in zip(out["ticker"], out["label_date"])]
    return out


def score(preds: pd.DataFrame) -> dict:
    arms = ["always_up", "logreg", *LLM_ARMS]
    usable = preds.dropna(subset=["label", *(f"pred_{a}" for a in arms)])
    n = len(usable)
    print(f"\nScored rows: {n} of {len(preds)} (rows need a label and every arm's prediction)")
    if n == 0:
        return {}
    print(f"Base rate up: {(usable['label'] == 'up').mean():.3f}   "
          f"dates: {usable['date'].nunique()}   tickers: {usable['ticker'].nunique()}\n")

    results: dict = {}
    print(f"{'arm':18s} {'hit':>6s} {'95% CI':>15s} {'bal.acc':>8s} {'%up':>6s}")
    for arm in arms:
        pred = usable[f"pred_{arm}"]
        ok = pred == usable["label"]
        lo, hi = wilson(int(ok.sum()), n)
        recall = [(pred[usable["label"] == c] == c).mean() for c in ("up", "down")]
        bal = float(pd.Series(recall).mean())
        results[arm] = float(ok.mean())
        results[f"{arm}_balacc"] = bal
        print(f"{arm:18s} {ok.mean():6.3f} [{lo:5.3f}, {hi:5.3f}] {bal:8.3f} {(pred == 'up').mean():6.2f}")

    print("\nPaired (only rows where the two disagree tell them apart):")
    for arm in LLM_ARMS:
        for base in ("always_up", "logreg"):
            c = compare_paired(usable["label"], usable[f"pred_{arm}"], usable[f"pred_{base}"])
            p = mcnemar_p(c["only_llm_right"], c["only_baseline_right"])
            print(f"  {arm:17s} vs {base:9s}: disagree={c['n'] - c['agree']:3d}  "
                  f"llm_right={c['only_llm_right']:3d}  {base}_right={c['only_baseline_right']:3d}  "
                  f"McNemar p={p:.3f}")
            results[f"{arm}_vs_{base}_p"] = p

    print("\nCalibration (hit rate by stated confidence):")
    for arm in LLM_ARMS:
        conf = usable[f"conf_{arm}"]
        ok = usable[f"pred_{arm}"] == usable["label"]
        table = ok.groupby(pd.cut(conf, CONF_BUCKETS), observed=False).agg(["count", "mean"])
        print(f"  {arm}:\n" + table.to_string().replace("\n", "\n    "))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluation on non-overlapping forecast dates")
    parser.add_argument("--name", required=True, help="Run name; output eval_<name>_preds.parquet")
    parser.add_argument("--start", default="2025-12-15")
    parser.add_argument("--end", default=None, help="Default: last date that has a label")
    parser.add_argument("--step", type=int, default=30, help="Trading days between forecast dates")
    parser.add_argument("--tickers", default=None, help="Comma-separated (default: full universe)")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--sleep", type=float, default=1.0)
    parser.add_argument("--max-calls", type=int, default=GROQ_MAX_CALLS if llm_call.PROVIDER == "groq" else None,
                        help="Stop before sending more LLM requests than this (default: 80 on Groq, no cap on Ollama)")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    if args.max_calls is not None and args.max_calls < MAX_CALLS_PER_ROW:
        parser.error(f"--max-calls must be at least {MAX_CALLS_PER_ROW} (one forecast row)")

    out_path = OUT_DIR / f"eval_{args.name}_preds.parquet"
    n_new = 0
    if not args.score_only:
        finished, n_new = run(args, out_path)
        if not finished:
            raise SystemExit(QUOTA_EXIT_CODE)

    preds = attach_labels(load_done(out_path), pd.read_parquet(LABELS_FILE), pd.read_parquet(PRICES_FILE))
    results = score(preds)
    if results and n_new:  # log once per run that added forecasts
        registry = log_experiment(
            run_id=new_run_id(),
            kind="eval_independent",
            n=int(preds["label"].notna().sum()),
            metrics=results,
            sample_path=str(out_path),
            preds_path=str(out_path),
            notes=f"{args.name}: step={args.step} start={args.start}",
            extra={"llm_model": llm_call.MODEL_NAME, "embed_model": EMBED_MODEL, "k": args.k},
        )
        print(f"\nLogged → {registry}")


if __name__ == "__main__":
    main()
