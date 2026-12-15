"""Metrics-only logistic baseline, on the same point-in-time metrics the agent sees."""

from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from stock_intelligence.features import FEATURE_COLS, lag_features

TRAIN_BEFORE = "2023-01-01"


def fit_logreg(features: pd.DataFrame, labels: pd.DataFrame, train_before: str = TRAIN_BEFORE) -> Pipeline:
    feats = lag_features(features)
    feats["date"] = pd.to_datetime(feats["date"])
    labels = labels.assign(date=pd.to_datetime(labels["date"]))
    train = labels.merge(feats, on=["ticker", "date"])
    train = train[train["date"] < pd.Timestamp(train_before)]
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))])
    return pipe.fit(train[FEATURE_COLS], train["label"])


def predict_logreg(pipe: Pipeline, metrics: dict) -> tuple[str, float]:
    """Return (direction, probability of "up")."""
    x = pd.DataFrame([metrics])[FEATURE_COLS]
    p_up = float(pipe.predict_proba(x)[0, list(pipe.classes_).index("up")])
    return ("up" if p_up > 0.5 else "down"), p_up


def compare_paired(label: pd.Series, pred: pd.Series, baseline: pd.Series) -> dict[str, int]:
    """Count who is right where the two disagree: the only rows that tell them apart."""
    ok, base_ok = pred == label, baseline == label
    return {
        "n": len(label),
        "agree": int((pred == baseline).sum()),
        "only_llm_right": int((ok & ~base_ok).sum()),
        "only_baseline_right": int((~ok & base_ok).sum()),
    }
