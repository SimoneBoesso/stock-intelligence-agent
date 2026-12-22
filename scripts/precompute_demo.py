"""Run the analysis of every company and save it in data/sample/analyses/ for the online demo.

The demo runs without API keys, on these files. They keep what the page shows: of the web pages only
title, link, date and the sentence quoted (not the article text, which belongs to its publisher); of
the SEC filings only the passages that were cited.

    python scripts/precompute_demo.py                 # the companies not done yet
    python scripts/precompute_demo.py --redo MSFT,JPM
"""

from __future__ import annotations

import argparse
import json
import logging

from dotenv import load_dotenv

from stock_intelligence.config import BASE_DIR, SAMPLE_DIR, load_universe, setup_logging
from stock_intelligence.orchestrator.graph import run_analysis
from stock_intelligence.orchestrator.result import save, to_dict

logger = logging.getLogger(__name__)
DEMO_DIR = SAMPLE_DIR / "analyses"


def for_demo(result: dict) -> dict:
    """Only what the page shows, and no third-party article text."""
    cited = {c["source"] for c in result["claims"]["kept"] + result["claims"]["rejected"]}
    web = result["sources"]["web"]
    result["sources"] = {
        "filings": {k: v for k, v in result["sources"]["filings"].items() if k in cited},
        "web": {k: {key: v[key] for key in ("title", "url", "published")} for k, v in web.items() if k in cited},
    }
    result.pop("dossier", None)  # rebuilt from the rest; it repeats the claims
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute the analyses of the demo")
    parser.add_argument("--redo", default="", help="Comma-separated tickers to run again")
    args = parser.parse_args()
    setup_logging("precompute_demo")
    load_dotenv(BASE_DIR / ".env")
    redo = set(filter(None, args.redo.split(",")))
    for ticker in load_universe()["tickers"]:
        path = DEMO_DIR / f"{ticker}.json"
        if path.exists() and ticker not in redo:
            continue
        try:
            result = to_dict(run_analysis(ticker, update_data=False))
        except Exception as e:  # one company must not stop the others
            logger.exception("FAIL %s", ticker)
            print(f"{ticker}: FAILED {e}", flush=True)
            continue
        save(result)  # the full result, locally
        DEMO_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(for_demo(result), indent=1, ensure_ascii=False))
        seconds = sum(s["seconds"] for s in result["trace"])
        print(f"{ticker}: {result['rating']} ({result['verdict']['quality']}), {seconds:.0f}s", flush=True)


if __name__ == "__main__":
    main()
