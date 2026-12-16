import pandas as pd
import logging
import numpy as np

from stock_intelligence.config import LABELS_FILE, setup_logging

logger = logging.getLogger(__name__)

def eval_baselines(labels: pd.DataFrame) -> dict:
    metrics = {}
    hit_always_up = labels[labels["label"] == "up"].shape[0]
    hit_always_down = labels[labels["label"] == "down"].shape[0]
    metrics["hit_always_up"] = hit_always_up
    metrics["hit_always_down"] = hit_always_down
    metrics["hit_always_up_percentage"] = hit_always_up / len(labels)
    metrics["hit_always_down_percentage"] = hit_always_down / len(labels)
    
    rng = np.random.default_rng(42)
    predictions = rng.choice(["up", "down"], size=len(labels))
    hit_random = (predictions == labels["label"]).sum()
    metrics["hit_random"] = hit_random
    metrics["hit_random_percentage"] = hit_random / len(labels)

    metrics["n_samples"] = len(labels)
    metrics["n_up"] = labels["label"].value_counts()["up"]
    metrics["n_down"] = labels["label"].value_counts()["down"]
    return metrics

def main():
    setup_logging("eval_baseline")
    labels = pd.read_parquet(LABELS_FILE)
    metrics = eval_baselines(labels)
    logger.info("Metrics: %s", metrics)

if __name__ == "__main__":
    main()
