"""Forward-test job: emit PIT LLM forecasts for today (no labels yet).

Two variants per (ticker, date), on the same retrieved news:
  news          news only (the original series)
  news_metrics  news + returns/volatility
Each row also stores the metrics and the logistic baseline's prediction from
those same metrics, so LLM and baseline are always compared on identical rows.

Appends to data/processed/forward_forecasts.parquet.
Idempotent per (ticker, forecast_date, variant): skips rows that already exist.
Exits 1 if some forecast failed (the others are saved), 75 if the LLM quota is gone.
Resolve outcomes later with scripts/forward/forward_resolve.py (~30 trading days).
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import date, datetime, timezone
from uuid import uuid4

import pandas as pd
from sentence_transformers import SentenceTransformer

from stock_intelligence.agent.forecast import run_forecast
from stock_intelligence.baseline import fit_logreg, predict_logreg
from stock_intelligence.config import (
    EMBED_MODEL,
    FORECASTS_FILE,
    LABELS_FILE,
    PRICES_FILE,
    QUOTA_EXIT_CODE,
    load_universe,
    setup_logging,
)
from stock_intelligence.features import build_features, format_metrics, metrics_asof
from stock_intelligence.forward.registry import add_forecasts, is_logged, load_registry
from stock_intelligence.llm import call as llm_call
from stock_intelligence.llm.call import DailyLimitError
from stock_intelligence.rag.retrieve_news import (
    DEFAULT_RETRIEVAL,
    RETRIEVAL_VERSIONS,
    retrieve_filings_for_forecast,
    retrieve_for_forecast,
)
from stock_intelligence.safe_write import save_with_backup

VARIANTS = ["news", "news_metrics"]
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Log forward-test forecasts (no labels)")
    parser.add_argument("--date", default=None, help="Forecast date YYYY-MM-DD (default: today UTC)")
    parser.add_argument("--ticker", help="Single ticker (default: full universe)")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--sleep", type=float, default=1.0)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run even if (ticker, date, variant) already logged",
    )
    parser.add_argument(
        "--mode",
        choices=["forward", "backfill"],
        default="forward",
        help="forward = logged live before the outcome; backfill = past date recovered later",
    )
    parser.add_argument(
        "--retrieval",
        choices=RETRIEVAL_VERSIONS,
        default=DEFAULT_RETRIEVAL,
        help=f"News retrieval version, stored in the registry (default: {DEFAULT_RETRIEVAL})",
    )
    parser.add_argument(
        "--variants",
        default=",".join(VARIANTS),
        help=f"Comma-separated subset of {VARIANTS} (default: all)",
    )
    args = parser.parse_args()
    args.variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    if not args.variants or set(args.variants) - set(VARIANTS):
        parser.error(f"--variants must be a subset of {VARIANTS}")
    args.date = args.date or date.today().isoformat()
    return args


def read_documents(
    ticker: str, name: str, args: argparse.Namespace, embedder
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """(news, filings) published before the forecast date; filings is None if the version does not use them."""
    where = {"model": embedder, "ticker": ticker, "current_date": args.date, "version": args.retrieval, "name": name}
    return retrieve_for_forecast(**where, top_k=args.k), retrieve_filings_for_forecast(**where)


def read_metrics(ticker: str, day: str, features: pd.DataFrame, logreg) -> tuple[dict | None, dict]:
    """(metrics, columns to store: the metrics and the baseline's prediction). (None, {}) if there are none.

    Missing metrics must not stop the news-only series.
    """
    try:
        metrics = metrics_asof(features, ticker, day)
        pred, p_up = predict_logreg(logreg, metrics)
    except ValueError as e:
        logger.warning("no metrics: %s", e)
        print(f"WARN {ticker}: {e}")
        return None, {}
    return metrics, {**metrics, "logreg_pred": pred, "logreg_p_up": p_up}


def forecast_row(
    ticker: str, variant: str, run_id: str, args: argparse.Namespace,
    news: pd.DataFrame, filings: pd.DataFrame | None, metrics: dict | None, baseline: dict,
) -> dict:
    """One LLM call → one registry row, still without its outcome."""
    if variant == "news_metrics" and metrics is None:
        raise ValueError("metrics not available")
    prompt_metrics = format_metrics(metrics) if variant == "news_metrics" else None
    forecast = run_forecast(ticker, args.date, news, prompt_metrics, filings_df=filings)
    return {
        "run_id": run_id,
        "logged_at_utc": datetime.now(timezone.utc).isoformat(),
        "ticker": ticker,
        "forecast_date": args.date,
        "variant": variant,
        "pred": forecast.direction.value,
        "confidence": float(forecast.confidence),
        "rationale": forecast.rationale,
        "sources": json.dumps(forecast.sources),
        "n_news": len(news),
        "n_filings": len(filings) if filings is not None else pd.NA,
        "embed_model": EMBED_MODEL,
        "llm_model": llm_call.MODEL_NAME,
        "k": args.k,
        "retrieval_version": args.retrieval,
        "mode": args.mode,
        **baseline,
        "label": pd.NA,
        "correct": pd.NA,
        "resolved_at_utc": pd.NA,
    }


def make_forecasts(existing: pd.DataFrame, args: argparse.Namespace) -> tuple[list[dict], int, bool]:
    """Every forecast not logged yet. Returns (rows, number failed, whether the LLM quota ran out)."""
    universe = load_universe()
    names = universe.get("names", {})
    tickers = [args.ticker] if args.ticker else universe["tickers"]
    run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid4().hex[:8]}"
    print(f"run_id={run_id} forecast_date={args.date} tickers={len(tickers)} mode={args.mode} "
          f"retrieval={args.retrieval}")

    embedder = SentenceTransformer(EMBED_MODEL)
    features = build_features(pd.read_parquet(PRICES_FILE))
    logreg = fit_logreg(features, pd.read_parquet(LABELS_FILE))

    rows: list[dict] = []
    n_failed = 0
    for ticker in tickers:
        todo = [v for v in args.variants if args.force or not is_logged(existing, ticker, args.date, v)]
        if not todo:
            print(f"SKIP {ticker}: already logged for {args.date}")
            continue
        try:
            news, filings = read_documents(ticker, names.get(ticker, ticker), args, embedder)
        except Exception as e:  # one ticker must not stop the others
            logger.exception("FAIL %s: %s", ticker, e)
            print(f"FAIL {ticker}: {e}")
            n_failed += len(todo)
            continue
        metrics, baseline = read_metrics(ticker, args.date, features, logreg)

        for variant in todo:
            if rows:
                time.sleep(args.sleep)
            try:
                row = forecast_row(ticker, variant, run_id, args, news, filings, metrics, baseline)
            except DailyLimitError as e:
                logger.error("QUOTA %s %s: %s", ticker, variant, e)
                print(f"QUOTA {ticker} [{variant}]: {e} → stopping, saving what is done")
                return rows, n_failed, True
            except Exception as e:
                logger.exception("FAIL %s %s: %s", ticker, variant, e)
                print(f"FAIL {ticker} [{variant}]: {e}")
                n_failed += 1
                continue
            rows.append(row)
            logger.info("OK %s %s %s pred=%s", ticker, args.date, variant, row["pred"])
            print(f"OK {ticker} [{variant}]: pred={row['pred']} conf={row['confidence']:.2f} "
                  f"n_news={row['n_news']} logreg={row.get('logreg_pred', 'n/a')}")
    return rows, n_failed, False


def main() -> None:
    args = parse_args()
    setup_logging("forward_log")
    FORECASTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    existing = load_registry(FORECASTS_FILE)
    rows, n_failed, quota_hit = make_forecasts(existing, args)

    if rows:
        registry = add_forecasts(existing, pd.DataFrame(rows), replace=args.force)
        save_with_backup(registry, FORECASTS_FILE)
        print(f"Saved {len(rows)} new forecasts (total {len(registry)}) → {FORECASTS_FILE}")
    else:
        print(f"No new rows. Registry → {FORECASTS_FILE}")
    if quota_hit:
        raise SystemExit(QUOTA_EXIT_CODE)
    if n_failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
