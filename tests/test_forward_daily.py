import subprocess
import sys
from pathlib import Path

import pytest

from scripts import forward_daily


def run_job(monkeypatch, failing: str | None = None) -> list[str]:
    """Run the daily job with fake steps; ``failing``, if given, exits 1. Returns the steps launched."""
    steps = []

    def fake_run(cmd, **kwargs):
        steps.append(Path(cmd[1]).stem)
        if steps[-1] == failing:
            raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(forward_daily.subprocess, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["forward_daily.py", "--tickers", "AAPL,MSFT"])
    try:
        forward_daily.main()
    finally:
        run_job.steps = steps
    return steps


def test_job_keeps_archived_gdelt_without_downloading_it(monkeypatch):
    steps = run_job(monkeypatch)
    assert "download_gdelt" not in steps
    # transform_news overwrites news.parquet, so the GDELT on disk must be re-appended before indexing
    assert steps[:4] == ["download_news", "transform_news", "transform_gdelt", "build_news_index"]
    assert steps.count("forward_log") == 2
    assert steps[-1] == "forward_report"


def test_failure_of_a_required_step_stops_the_job(monkeypatch):
    with pytest.raises(subprocess.CalledProcessError):
        run_job(monkeypatch, failing="download_prices")
    assert "forward_log" not in run_job.steps
