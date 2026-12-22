"""Print Buffett's metrics and the intrinsic value of one or more companies, from the data on disk.

    python scripts/tools/fundamentals.py --tickers MSFT,JPM
    python scripts/tools/fundamentals.py              # summary of the whole universe
"""

from __future__ import annotations

import argparse

from stock_intelligence.config import load_universe
from stock_intelligence.fundamentals import analyze_fundamentals
from stock_intelligence.fundamentals.metrics import format_value


def main() -> None:
    parser = argparse.ArgumentParser(description="Buffett's metrics and intrinsic value")
    parser.add_argument("--tickers", default=None, help="Comma-separated: full detail (default: summary of all)")
    args = parser.parse_args()
    if args.tickers:
        for ticker in args.tickers.split(","):
            f = analyze_fundamentals(ticker)
            v = f.valuation
            print(f"\n{ticker} ({f.industry}, yardstick: {f.kind})")
            for warning in f.warnings:
                print(f"  ! {warning}")
            print("\n".join(f"  {m.text()}" for m in f.metrics))
            print(f"  Intrinsic value: base {format_value(v.base, 'USD')}, prudent {format_value(v.prudent, 'USD')};"
                  f" market value {format_value(v.market_cap, 'USD')};"
                  f" margin of safety {format_value(v.margin_base, '%')}"
                  f" (prudent {format_value(v.margin_prudent, '%')})")
        return
    print(f"{'ticker':7}{'yardstick':10}{'passed':>8}{'value base':>14}{'market':>12}{'margin':>9}")
    for ticker in load_universe()["tickers"]:
        f = analyze_fundamentals(ticker)
        v = f.valuation
        rated = [m for m in f.metrics if m.passed is not None]
        base = "n/a" if v.base is None else f"{v.base / 1e9:,.0f}B"
        margin = "n/a" if v.margin_base is None else f"{v.margin_base:+.0%}"
        print(f"{ticker:7}{f.kind:10}{sum(m.passed for m in rated):>4}/{len(rated):<3}{base:>14}"
              f"{v.market_cap / 1e9:>11,.0f}B{margin:>9}")


if __name__ == "__main__":
    main()
