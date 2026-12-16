import pandas as pd
import logging

from stock_intelligence.config import BENCHMARK, HORIZON_DAYS, LABELS_FILE, PRICES_FILE, setup_logging

logger = logging.getLogger(__name__)


def build_labels(prices: pd.DataFrame) -> pd.DataFrame:

    prices = prices.sort_values(["ticker", "date"])
    prices["fwd_ret"] = (
        prices.groupby("ticker")["close"].shift(-HORIZON_DAYS) / prices["close"] - 1
    )

    spy = (
        prices.loc[prices["ticker"] == BENCHMARK, ["date", "fwd_ret"]]
        .rename(columns={"fwd_ret": "spy_fwd_ret"})
)

    stocks = prices.loc[prices["ticker"] != BENCHMARK].copy()
    out = stocks.merge(spy, on="date", how="inner")

    out["excess_ret"] = out["fwd_ret"] - out["spy_fwd_ret"]
    out["label"] = (out["excess_ret"] > 0).map({True: "up", False: "down"})

    n_before = len(out)
    out = out.dropna(subset=["fwd_ret", "spy_fwd_ret"])
    n_after = len(out)
    logger.info(
        "Labels: %s rows before dropna, dropped %s NaN rows, %s remaining",
        n_before,
        n_before - n_after,
        n_after,
    )
    return out[["ticker", "date", "fwd_ret", "spy_fwd_ret", "excess_ret", "label"]]


def main():
    setup_logging("build_labels")
    prices = pd.read_parquet(PRICES_FILE)
    prices["date"] = pd.to_datetime(prices["date"])
    labels = build_labels(prices)
    out = LABELS_FILE
    labels.to_parquet(out, index=False)
    logger.info("Saved %s rows to %s | %s", len(labels), out, labels["label"].value_counts().to_dict())

if __name__ == "__main__":
    main()
