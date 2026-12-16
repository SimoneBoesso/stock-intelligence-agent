import sys

import pandas as pd
import pytest

from scripts.forward import forward_resolve

FRIDAY, SATURDAY, MONDAY, TUESDAY = "2026-10-02", "2026-10-03", "2026-10-05", "2026-10-06"


def forecast(ticker: str, day: str, pred: str, **resolved) -> dict:
    empty = {"label": pd.NA, "correct": pd.NA, "resolved_at_utc": pd.NA}
    return {"ticker": ticker, "forecast_date": day, "variant": "news", "pred": pred, **empty, **resolved}


@pytest.fixture
def resolve(tmp_path, monkeypatch):
    """Run the script on small tables. Prices reach Tuesday, labels only Monday."""
    files = {name: tmp_path / f"{name}.parquet" for name in ("FORECASTS_FILE", "LABELS_FILE", "PRICES_FILE")}
    for name, path in files.items():
        monkeypatch.setattr(forward_resolve, name, path)
    monkeypatch.setattr(forward_resolve, "setup_logging", lambda name: None)
    days = pd.to_datetime([FRIDAY, MONDAY, TUESDAY])
    pd.DataFrame({"ticker": "AAPL", "date": days}).to_parquet(files["PRICES_FILE"])
    pd.DataFrame({"ticker": "AAPL", "date": days[:2], "label": ["down", "up"]}).to_parquet(files["LABELS_FILE"])

    def run(rows: list[dict], *args: str) -> pd.DataFrame:
        pd.DataFrame(rows).to_parquet(files["FORECASTS_FILE"], index=False)
        monkeypatch.setattr(sys, "argv", ["forward_resolve.py", *args])
        forward_resolve.main()
        return pd.read_parquet(files["FORECASTS_FILE"])

    return run


def test_forecast_is_scored_against_the_label_of_its_day(resolve):
    out = resolve([forecast("AAPL", MONDAY, "up"), forecast("AAPL", MONDAY, "down")])
    assert out["label"].tolist() == ["up", "up"]
    assert out["correct"].tolist() == [True, False]
    assert out["resolved_at_utc"].notna().all()


def test_weekend_forecast_uses_the_next_session_not_the_previous_one(resolve):
    out = resolve([forecast("AAPL", SATURDAY, "up")])
    assert out.loc[0, "label"] == "up"  # Monday's label; Friday's is "down"


def test_forecast_without_a_label_stays_open(resolve):
    open_rows = [("AAPL", TUESDAY), ("AAPL", "2026-10-07"), ("XYZ", MONDAY)]
    out = resolve([forecast(ticker, day, "up") for ticker, day in open_rows])
    assert out[["label", "correct", "resolved_at_utc"]].isna().all().all()


def test_resolved_rows_change_only_with_re_resolve(resolve):
    rows = [forecast("AAPL", MONDAY, "up", label="down", correct=False, resolved_at_utc="2026-11-20T00:00:00+00:00"),
            forecast("AAPL", MONDAY, "up")]
    kept = resolve(rows)
    assert kept.loc[0, ["label", "correct", "resolved_at_utc"]].tolist() == ["down", False, "2026-11-20T00:00:00+00:00"]
    refreshed = resolve(rows, "--re-resolve")
    assert refreshed.loc[0, ["label", "correct"]].tolist() == ["up", True]
    assert refreshed.loc[0, "resolved_at_utc"] != "2026-11-20T00:00:00+00:00"


def test_re_resolve_reopens_a_row_whose_label_no_longer_exists(resolve):
    row = forecast("AAPL", TUESDAY, "up", label="up", correct=True, resolved_at_utc="2026-11-20T00:00:00+00:00")
    out = resolve([row, forecast("AAPL", MONDAY, "up")], "--re-resolve")
    assert pd.isna(out.loc[0, "label"])
