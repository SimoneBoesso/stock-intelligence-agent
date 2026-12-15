"""Phase 4 smoke eval on eval_sample.parquet (tiny n — not statistically meaningful)."""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from stock_intelligence.agent.forecast import run_forecast
from stock_intelligence.baseline import compare_paired, fit_logreg, predict_logreg
from stock_intelligence.experiments.log import log_experiment, new_run_id
from stock_intelligence.features import build_features, format_metrics, metrics_asof
from stock_intelligence.rag.retrieve_news import retrieve_news
from stock_intelligence.llm import call as llm_call

BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLE_FILE = BASE_DIR / "data" / "processed" / "eval_sample.parquet"
PRICES_FILE = BASE_DIR / "data" / "processed" / "prices.parquet"
LABELS_FILE = BASE_DIR / "data" / "processed" / "labels.parquet"
PREDS_DIR = BASE_DIR / "data" / "processed" / "experiments"
LOG_DIR = BASE_DIR / "logs"
LOG_FILE = LOG_DIR / "eval_smoke.log"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
LLM_ARMS = ["llm_rag", "llm_rag_metrics"]
# Best-effort: read model name from call.py constant if present later
LLM_MODEL = getattr(llm_call, "MODEL_NAME", "openai/gpt-oss-20b")

LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def hit_rate(y_true: pd.Series, y_pred: pd.Series | np.ndarray) -> float:
    return float((np.asarray(y_pred) == y_true.to_numpy()).mean())


def naive_hits(sample: pd.DataFrame) -> dict[str, float]:
    y = sample["label"]
    rng = np.random.default_rng(42)
    random_pred = rng.choice(["up", "down"], size=len(y))
    return {
        "always_up": hit_rate(y, np.array(["up"] * len(y))),
        "always_down": hit_rate(y, np.array(["down"] * len(y))),
        "random": hit_rate(y, random_pred),
    }


def add_baseline(sample: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Attach the point-in-time metrics and the logistic prediction to each row."""
    logreg = fit_logreg(features, pd.read_parquet(LABELS_FILE))
    rows = []
    for _, row in sample.iterrows():
        metrics = metrics_asof(features, row["ticker"], row["date"])
        pred, p_up = predict_logreg(logreg, metrics)
        rows.append({**row, **metrics, "pred_logreg": pred, "logreg_p_up": p_up})
    return pd.DataFrame(rows)


def run_llm(sample: pd.DataFrame, *, k: int, sleep_s: float) -> pd.DataFrame:
    """Forecast each row twice on the same news: without and with the metrics."""
    embedder = SentenceTransformer(EMBED_MODEL)
    rows = []
    for _, row in sample.iterrows():
        ticker = row["ticker"]
        date = pd.Timestamp(row["date"]).strftime("%Y-%m-%d")
        news_df = retrieve_news(
            model=embedder,
            ticker=ticker,
            query=f"{ticker} company news earnings",
            current_date=date,
            top_k=k,
        )
        out = {**row, "n_news": len(news_df)}
        for arm, metrics in zip(LLM_ARMS, [None, format_metrics(row)]):
            try:
                forecast = run_forecast(ticker, date, news_df, metrics)
            except Exception as e:  # one bad reply must not discard the whole run
                logger.exception("FAIL %s %s %s", arm, ticker, date)
                print(f"FAIL {arm} {ticker} {date}: {e}")
                out[f"pred_{arm}"] = None
                continue
            finally:
                time.sleep(sleep_s)
            out[f"pred_{arm}"] = forecast.direction.value
            out[f"confidence_{arm}"] = forecast.confidence
            out[f"rationale_{arm}"] = forecast.rationale
            logger.info("%s %s %s pred=%s label=%s", arm, ticker, date, forecast.direction, row["label"])
        rows.append(out)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke eval on eval_sample.parquet")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--sleep", type=float, default=1.0)
    parser.add_argument("--skip-llm", action="store_true")
    parser.add_argument("--notes", default="", help="Free-text note stored in experiment log")
    args = parser.parse_args()

    if not SAMPLE_FILE.exists():
        raise SystemExit(f"Missing {SAMPLE_FILE}. Run scripts/build_eval_samples.py first.")

    run_id = new_run_id()
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    preds_path: Path | None = None

    sample = pd.read_parquet(SAMPLE_FILE)
    print(f"run_id={run_id}")
    print(f"Sample n={len(sample)} (smoke only — not statistically meaningful)")
    print(sample[["ticker", "date", "label"]].to_string(index=False))
    print()

    sample = add_baseline(sample, build_features(pd.read_parquet(PRICES_FILE)))

    if not args.skip_llm:
        preds = run_llm(sample, k=args.k, sleep_s=args.sleep)
        preds_path = PREDS_DIR / f"{run_id}_preds.parquet"
        preds.to_parquet(preds_path, index=False)
        # Score every arm on the same rows: those where both LLM calls succeeded.
        sample = preds.dropna(subset=[f"pred_{a}" for a in LLM_ARMS]).reset_index(drop=True)
        print(f"Scored rows: {len(sample)} of {len(preds)}")
        if sample.empty:
            raise SystemExit("No row has both LLM forecasts; nothing to score.")
        cols = ["ticker", "date", "label", "pred_logreg", *(f"pred_{a}" for a in LLM_ARMS)]
        print(sample[cols].to_string(index=False))
        print()

    hits = naive_hits(sample)
    hits["metrics_logreg"] = hit_rate(sample["label"], sample["pred_logreg"])
    if not args.skip_llm:
        for arm in LLM_ARMS:
            hits[arm] = hit_rate(sample["label"], sample[f"pred_{arm}"])
            print(f"{arm} vs logreg:", compare_paired(sample["label"], sample[f"pred_{arm}"], sample["pred_logreg"]))
        print()

    print("Hit rates:")
    for name, value in hits.items():
        print(f"  {name:16s} {value:.3f}")

    registry = log_experiment(
        run_id=run_id,
        kind="smoke_eval",
        n=len(sample),
        metrics=hits,
        sample_path=str(SAMPLE_FILE),
        preds_path=str(preds_path) if preds_path else None,
        notes=args.notes or "Phase 4 smoke eval; tiny n",
        extra={
            "embed_model": EMBED_MODEL,
            "llm_model": LLM_MODEL,
            "k": args.k,
            "skip_llm": args.skip_llm,
        },
    )
    print(f"Logged experiment → {registry}")
    logger.info("run_id=%s hits=%s n=%s", run_id, hits, len(sample))


if __name__ == "__main__":
    main()
