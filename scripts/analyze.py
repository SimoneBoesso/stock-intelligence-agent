"""Run the Buffett analysis of one company and save it in data/processed/analyses/<TICKER>.json.

    python scripts/analyze.py --ticker MSFT
    python scripts/analyze.py --ticker MSFT --no-update     # use the data already on disk

Needs GROQ_API_KEY, TAVILY_API_KEY and SEC_USER_AGENT in .env.
"""

from __future__ import annotations

import argparse
import logging

from dotenv import load_dotenv

from stock_intelligence.config import BASE_DIR, setup_logging
from stock_intelligence.orchestrator.graph import run_analysis
from stock_intelligence.orchestrator.result import save, to_dict

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Buffett-style analysis of one company")
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--no-update", action="store_true", help="Do not download anything")
    args = parser.parse_args()
    setup_logging("analyze")
    load_dotenv(BASE_DIR / ".env")

    result = to_dict(run_analysis(args.ticker, update_data=not args.no_update))
    path = save(result)
    v = result["verdict"]
    print(f"\n{result['company']} ({result['ticker']}): {result['rating'].upper()}  (quality: {v['quality']})")
    for problem in [result["conflict"], *result["verdict_problems"]]:
        if problem:
            print(f"  ! {problem}")
    print(f"  {v['summary']}")
    for reason in v["reasons"]:
        print(f"  - {reason['argument']} [{', '.join(reason['sources'])}]")
    print(f"  Would change the rating: {v['would_change_mind']}")
    claims = result["claims"]
    print(f"\n  Claims: {len(claims['kept'])} kept, {len(claims['rejected'])} rejected;"
          f" points: {len(result['bull']) + len(result['bear'])} kept, {len(result['rejected_points'])} rejected")
    for step in result["trace"]:
        print(f"  {step['step']:12} {step['seconds']:6.1f}s  " +
              ", ".join(f"{k}={v}" for k, v in step.items() if k not in ("step", "seconds")))
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
