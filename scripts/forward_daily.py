"""Daily forward-test job: refresh news+index → prices/labels → resolve → log forecasts.

Pipeline order matters: ``transform_news`` overwrites news.parquet, then
``transform_gdelt`` re-appends the GDELT articles already on disk; then LanceDB index is rebuilt.

GDELT is no longer downloaded here: it supplied about 1% of the retrieved news, and
its rate limit cost up to 15 minutes per run. ``download_gdelt.py`` still works by hand.
Every step is required: the first failure stops the job. Only the forecasts go on with the
other tickers; if some are missing, the job ends with an error instead of "done".

Example cron (weekdays 18:30 local, from repo root with venv):

    30 18 * * 1-5 cd /path/to/stock-intelligence-agent && \\
      .venv/bin/python scripts/forward_daily.py --tickers AAPL,MSFT,PG >> logs/forward_daily.out 2>&1

Requires GROQ_API_KEY and FINNHUB_API_KEY in .env.
"""

from __future__ import annotations

import argparse
import subprocess
import sys

from stock_intelligence.config import BASE_DIR, QUOTA_EXIT_CODE, SCRIPTS_DIR


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=BASE_DIR, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated forward-test daily job")
    parser.add_argument(
        "--tickers",
        default=None,
        help="Comma-separated tickers for forward_log (default: full universe)",
    )
    parser.add_argument(
        "--skip-news",
        action="store_true",
        help="Skip the news download/transform and index rebuild",
    )
    parser.add_argument(
        "--skip-prices",
        action="store_true",
        help="Skip download_prices / transform_prices / build_labels",
    )
    parser.add_argument(
        "--skip-resolve",
        action="store_true",
        help="Skip forward_resolve",
    )
    parser.add_argument(
        "--skip-log",
        action="store_true",
        help="Skip forward_log",
    )
    parser.add_argument(
        "--skip-report",
        action="store_true",
        help="Skip forward_report (track record summary)",
    )
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--sleep", type=float, default=1.0)
    parser.add_argument("--date", default=None, help="Override forecast date YYYY-MM-DD")
    args = parser.parse_args()

    py = sys.executable
    tickers = [t.strip() for t in args.tickers.split(",") if t.strip()] if args.tickers else None

    if not args.skip_news:
        # Finnhub raw → parquet (overwrite)
        run([py, str(SCRIPTS_DIR / "pipeline" / "download_news.py")])
        run([py, str(SCRIPTS_DIR / "pipeline" / "transform_news.py")])
        # GDELT articles already on disk → append parquet (no download)
        run([py, str(SCRIPTS_DIR / "pipeline" / "transform_gdelt.py")])
        run([py, str(SCRIPTS_DIR / "pipeline" / "build_news_index.py")])

    if not args.skip_prices:
        run([py, str(SCRIPTS_DIR / "pipeline" / "download_prices.py")])
        run([py, str(SCRIPTS_DIR / "pipeline" / "transform_prices.py")])
        run([py, str(SCRIPTS_DIR / "pipeline" / "build_labels.py")])

    if not args.skip_resolve:
        run([py, str(SCRIPTS_DIR / "forward" / "forward_resolve.py")])

    missing: list[str] = []  # tickers without all of today's forecasts
    if not args.skip_log:
        log_cmd = [
            py,
            str(SCRIPTS_DIR / "forward" / "forward_log.py"),
            "--k",
            str(args.k),
            "--sleep",
            str(args.sleep),
        ]
        if args.date:
            log_cmd.extend(["--date", args.date])
        for i, ticker in enumerate(tickers or ["all"]):
            try:
                run([*log_cmd, "--ticker", ticker] if tickers else log_cmd)
            except subprocess.CalledProcessError as e:
                if e.returncode == QUOTA_EXIT_CODE:  # the next tickers would fail too
                    missing += (tickers or ["all"])[i:]
                    break
                missing.append(ticker)

    if not args.skip_report:
        run([py, str(SCRIPTS_DIR / "forward" / "forward_report.py")])

    if missing:
        raise SystemExit(f"ERROR: forecasts missing for {', '.join(missing)}. Rerun today with "
                         "--skip-news --skip-prices --skip-resolve: logged ones are kept.")
    print("forward_daily done.", flush=True)


if __name__ == "__main__":
    main()
