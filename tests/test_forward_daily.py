import subprocess
import sys
from pathlib import Path

import pytest

from scripts import forward_daily


def run_job(monkeypatch, failing: str) -> list[str]:
    """Run the daily job with fake steps; ``failing`` exits 1. Returns the steps launched."""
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


def test_gdelt_failure_does_not_stop_the_job(monkeypatch, capsys):
    steps = run_job(monkeypatch, failing="download_gdelt")
    assert steps.count("download_gdelt") == 1  # shared rate limit: do not retry for every ticker
    # transform_news overwrote news.parquet, so the GDELT already on disk must be re-appended
    after = steps[steps.index("download_gdelt") + 1:]
    assert after[:2] == ["transform_gdelt", "build_news_index"]
    assert after.count("forward_log") == 2
    assert after[-1] == "forward_report"
    assert "WARNING: GDELT" in capsys.readouterr().out


def test_failure_of_a_required_step_stops_the_job(monkeypatch):
    with pytest.raises(subprocess.CalledProcessError):
        run_job(monkeypatch, failing="download_prices")
    assert "forward_log" not in run_job.steps
