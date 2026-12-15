"""Forward-test job: emit PIT LLM forecasts for today (no labels yet).

Two variants per (ticker, date), on the same retrieved news:
  news          news only (the original series)
  news_metrics  news + returns/volatility
Each row also stores the metrics and the logistic baseline's prediction from
those same metrics, so LLM and baseline are always compared on identical rows.

Appends to data/processed/forward_forecasts.parquet.
Idempotent per (ticker, forecast_date, variant): skips rows that already exist.
Resolve outcomes later with scripts/forward_resolve.py (~30 trading days).
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import yaml
from sentence_transformers import SentenceTransformer

from stock_intelligence.agent.forecast import run_forecast
from stock_intelligence.baseline import fit_logreg, predict_logreg
from stock_intelligence.experiments.log import new_run_id
from stock_intelligence.features import build_features, format_metrics, metrics_asof
from stock_intelligence.llm import call as llm_call
from stock_intelligence.llm.call import DailyLimitError
from stock_intelligence.rag.retrieve_news import retrieve_news

BASE_DIR = Path(__file__).resolve().parent.parent
UNIVERSE_FILE = BASE_DIR / "config" / "universe.yaml"
OUT_FILE = BASE_DIR / "data" / "processed" / "forward_forecasts.parquet"
PRICES_FILE = BASE_DIR / "data" / "processed" / "prices.parquet"
LABELS_FILE = BASE_DIR / "data" / "processed" / "labels.parquet"
LOG_DIR = BASE_DIR / "logs"
LOG_FILE = LOG_DIR / "forward_log.log"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
VARIANTS = ["news", "news_metrics"]
LLM_MODEL = getattr(llm_call, "MODEL_NAME", "openai/gpt-oss-20b")
QUOTA_EXIT_CODE = 75  # tells backfill_forward to stop: provider quota exhausted

LOG_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def load_existing() -> pd.DataFrame:
    if not OUT_FILE.exists():
        return pd.DataFrame()
    existing = pd.read_parquet(OUT_FILE)
    # Rows logged before the `variant` column existed are news-only.
    if "variant" not in existing.columns:
        existing["variant"] = "news"
    existing["variant"] = existing["variant"].fillna("news")
    return existing


def already_logged(existing: pd.DataFrame, ticker: str, forecast_date: str, variant: str) -> bool:
    if existing.empty:
        return False
    return (
        (existing["ticker"] == ticker)
        & (existing["forecast_date"] == forecast_date)
        & (existing["variant"] == variant)
    ).any()


def main() -> None:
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
        "--variants",
        default=",".join(VARIANTS),
        help=f"Comma-separated subset of {VARIANTS} (default: all)",
    )
    args = parser.parse_args()
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    if not variants or set(variants) - set(VARIANTS):
        parser.error(f"--variants must be a subset of {VARIANTS}")

    forecast_date = args.date or date.today().isoformat()
    with open(UNIVERSE_FILE) as f:
        universe = yaml.safe_load(f)
    tickers = [args.ticker] if args.ticker else list(universe["tickers"])

    run_id = new_run_id()
    existing = load_existing()
    embedder = SentenceTransformer(EMBED_MODEL)
    features = build_features(pd.read_parquet(PRICES_FILE))
    logreg = fit_logreg(features, pd.read_parquet(LABELS_FILE))
    new_rows: list[dict] = []
    quota_hit = False

    print(f"run_id={run_id} forecast_date={forecast_date} tickers={len(tickers)} mode={args.mode}")

    for ticker in tickers:
        if quota_hit:
            break
        todo = [v for v in variants if args.force or not already_logged(existing, ticker, forecast_date, v)]
        if not todo:
            print(f"SKIP {ticker}: already logged for {forecast_date}")
            continue
        try:
            news_df = retrieve_news(
                model=embedder,
                ticker=ticker,
                query=f"{ticker} company news earnings",
                current_date=forecast_date,
                top_k=args.k,
            )
        except Exception as e:
            logger.exception("FAIL %s: %s", ticker, e)
            print(f"FAIL {ticker}: {e}")
            continue

        # Missing metrics must not stop the news-only series.
        metrics: dict | None = None
        baseline: dict = {}
        try:
            metrics = metrics_asof(features, ticker, forecast_date)
            pred, p_up = predict_logreg(logreg, metrics)
            baseline = {**metrics, "logreg_pred": pred, "logreg_p_up": p_up}
        except ValueError as e:
            logger.warning("no metrics: %s", e)
            print(f"WARN {ticker}: {e}")

        for variant in todo:
            try:
                if variant == "news_metrics" and metrics is None:
                    raise ValueError("metrics not available")
                if new_rows:
                    time.sleep(args.sleep)
                prompt_metrics = format_metrics(metrics) if variant == "news_metrics" else None
                forecast = run_forecast(ticker, forecast_date, news_df, prompt_metrics)
                row = {
                    "run_id": run_id,
                    "logged_at_utc": datetime.now(timezone.utc).isoformat(),
                    "ticker": ticker,
                    "forecast_date": forecast_date,
                    "variant": variant,
                    "pred": forecast.direction.value,
                    "confidence": float(forecast.confidence),
                    "rationale": forecast.rationale,
                    "sources": json.dumps(forecast.sources),
                    "n_news": int(len(news_df)),
                    "embed_model": EMBED_MODEL,
                    "llm_model": LLM_MODEL,
                    "k": args.k,
                    "mode": args.mode,
                    **baseline,
                    "label": pd.NA,
                    "correct": pd.NA,
                    "resolved_at_utc": pd.NA,
                }
                new_rows.append(row)
                print(
                    f"OK {ticker} [{variant}]: pred={row['pred']} conf={row['confidence']:.2f} "
                    f"n_news={row['n_news']} logreg={row.get('logreg_pred', 'n/a')}"
                )
                logger.info("OK %s %s %s pred=%s", ticker, forecast_date, variant, row["pred"])
            except DailyLimitError as e:
                logger.error("QUOTA %s %s: %s", ticker, variant, e)
                print(f"QUOTA {ticker} [{variant}]: {e} → stopping, saving what is done")
                quota_hit = True
                break
            except Exception as e:
                logger.exception("FAIL %s %s: %s", ticker, variant, e)
                print(f"FAIL {ticker} [{variant}]: {e}")

    if not new_rows:
        print(f"No new rows. Registry → {OUT_FILE}")
        if quota_hit:
            raise SystemExit(QUOTA_EXIT_CODE)
        return

    add = pd.DataFrame(new_rows)
    if args.force and not existing.empty:
        # drop prior rows for same (ticker, forecast_date, variant) then append
        keyset = set(zip(add["ticker"], add["forecast_date"], add["variant"]))
        keep = existing[
            ~existing.apply(lambda r: (r["ticker"], r["forecast_date"], r["variant"]) in keyset, axis=1)
        ]
        out = pd.concat([keep, add], ignore_index=True)
    elif existing.empty:
        out = add
    else:
        out = pd.concat([existing, add], ignore_index=True)

    out.to_parquet(OUT_FILE, index=False)
    print(f"Saved {len(add)} new forecasts (total {len(out)}) → {OUT_FILE}")
    print("Resolve later: python scripts/forward_resolve.py")
    if quota_hit:
        raise SystemExit(QUOTA_EXIT_CODE)


if __name__ == "__main__":
    main()
