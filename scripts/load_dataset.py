import logging

import pandas as pd

from stock_intelligence.config import FEATURES_FILE, LABELS_FILE, PROCESSED_DIR, setup_logging

DEFAULT_SPLIT_DATE = "2023-01-01"

logger = logging.getLogger(__name__)


def load_dataset() -> pd.DataFrame:
    labels = pd.read_parquet(LABELS_FILE)
    features = pd.read_parquet(FEATURES_FILE)

    labels["date"] = pd.to_datetime(labels["date"])
    features["date"] = pd.to_datetime(features["date"])

    out = labels.merge(features, on=["ticker", "date"], how="inner")
    logger.info(
        "Loaded labels=%s features=%s merged=%s",
        len(labels),
        len(features),
        len(out),
    )
    return out


def split_dataset(
    dataset: pd.DataFrame, split_date: str = DEFAULT_SPLIT_DATE
) -> tuple[pd.DataFrame, pd.DataFrame]:
    split = pd.Timestamp(split_date)
    train = dataset[dataset["date"] < split].copy()
    test = dataset[dataset["date"] >= split].copy()
    logger.info(
        "Temporal split at %s: total=%s train=%s test=%s",
        split_date,
        len(dataset),
        len(train),
        len(test),
    )
    return train, test


def main() -> None:
    setup_logging("load_dataset")
    dataset = load_dataset()
    train, test = split_dataset(dataset, DEFAULT_SPLIT_DATE)

    train_path = PROCESSED_DIR / "train.parquet"
    test_path = PROCESSED_DIR / "test.parquet"
    train.to_parquet(train_path, index=False)
    test.to_parquet(test_path, index=False)

    logger.info("Saved train=%s → %s", len(train), train_path)
    logger.info("Saved test=%s → %s", len(test), test_path)
    print(f"train={len(train)} test={len(test)} split={DEFAULT_SPLIT_DATE}")


if __name__ == "__main__":
    main()
