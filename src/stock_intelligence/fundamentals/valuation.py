"""Intrinsic value: what the whole business is worth to its owners, against what the market asks.

Two scenarios, as a range rather than a false precision:
    base      growth = the company's own past growth, capped
    prudent   half that growth

Standard and cyclical companies: discounted owner earnings. Base: cash flow minus capex up to
depreciation (the rest is investment for growth). Prudent: minus all capex. Ten years of growth,
then a terminal value growing like the economy. Owner earnings come after interest, so the
result is already the value of the equity. A cyclical company starts from its ten-year average,
not from the last years of the cycle.

Banks and insurers: book value times the multiple their return on equity justifies,
(ROE - g) / (r - g): a bank earning exactly its cost of capital is worth its book value.

Everything is at company level (market value, not price per share): share counts of companies with
several classes are not reliable in XBRL.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

from stock_intelligence.fundamentals.metrics import SMOOTH_YEARS, owner_earnings, returns_on_equity, smoothed_growth
from stock_intelligence.fundamentals.sectors import BANK, CYCLICAL, INSURER

DISCOUNT_RATE = 0.10  # what Buffett asks of a business, about; fixed, not the Treasury yield of the day
TERMINAL_GROWTH = 0.025
MAX_GROWTH = 0.12  # no business compounds faster than this for ten more years, whatever it did before
GROWTH_YEARS = 10
MARGIN_REQUIRED = 0.25  # margin of safety for a "buy"


@dataclass
class Valuation:
    method: str  # "owner_earnings_dcf", "book_value", "none"
    base: float | None  # intrinsic value of the equity, USD
    prudent: float | None
    market_cap: float
    margin_base: float | None  # 1 - market value / intrinsic value
    margin_prudent: float | None
    assumptions: dict
    note: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


def discounted_value(start: float, growth: float, rate: float = DISCOUNT_RATE, years: int = GROWTH_YEARS,
                     terminal: float = TERMINAL_GROWTH) -> float:
    """Present value of ``start`` growing at ``growth`` for ``years``, then at ``terminal`` forever."""
    value, cash = 0.0, start
    for year in range(1, years + 1):
        cash *= 1 + growth
        value += cash / (1 + rate) ** year
    return value + cash * (1 + terminal) / (rate - terminal) / (1 + rate) ** years


def _margin(value: float | None, market_cap: float) -> float | None:
    return None if not value or value <= 0 else 1 - market_cap / value


def value_company(table: pd.DataFrame, market: dict, kind: str) -> Valuation:
    cap = float(market["market_cap"])
    if kind in (BANK, INSURER):
        roe = returns_on_equity(table).dropna()
        equity = float(table["equity"].iloc[-1])
        g = TERMINAL_GROWTH
        roe_base, roe_prudent = float(roe.mean()), float(roe.quantile(0.25))

        def book(r: float) -> float:
            return equity * max(r - g, 0.0) / (DISCOUNT_RATE - g)

        base, prudent = book(roe_base), book(roe_prudent)
        return Valuation("book_value", base, prudent, cap, _margin(base, cap), _margin(prudent, cap),
                         {"equity": equity, "roe_base": roe_base, "roe_prudent": roe_prudent,
                          "growth": g, "discount_rate": DISCOUNT_RATE})

    lean = owner_earnings(table, growth_capex=False).dropna()  # growth capex left out
    full = owner_earnings(table).dropna()  # all capex
    if len(lean) < SMOOTH_YEARS or len(full) < SMOOTH_YEARS:
        return Valuation("none", None, None, cap, None, None, {}, "fewer than 3 years of owner earnings")
    window = len(lean) if kind == CYCLICAL else SMOOTH_YEARS
    start_base, start_prudent = float(lean.iloc[-window:].mean()), float(full.iloc[-window:].mean())
    if start_base <= 0:
        return Valuation("none", None, None, cap, None, None, {"start": start_base},
                         "owner earnings are not positive: no value can be estimated")
    past = smoothed_growth(lean)
    source = "owner earnings"
    if past is None:  # capex not tagged in early years (NVDA): growth of net income
        past, source = smoothed_growth(table["net_income"]), "net income"
    growth = 0.0 if past is None or kind == CYCLICAL else min(max(past, 0.0), MAX_GROWTH)
    base = discounted_value(start_base, growth)
    prudent = discounted_value(max(start_prudent, 0.0), growth / 2)
    note = "cyclical: ten-year average, no growth" if kind == CYCLICAL else ""
    return Valuation("owner_earnings_dcf", base, prudent, cap, _margin(base, cap), _margin(prudent, cap),
                     {"start_owner_earnings_base": start_base, "start_owner_earnings_prudent": start_prudent,
                      "past_growth": past, "growth_source": source, "growth_base": growth,
                      "growth_prudent": growth / 2, "discount_rate": DISCOUNT_RATE,
                      "terminal_growth": TERMINAL_GROWTH, "years": GROWTH_YEARS}, note)


def valuation_facts(v: Valuation) -> list:
    """The valuation as citable facts (V1, V2, ...), like the metrics."""
    from stock_intelligence.fundamentals.metrics import Metric  # here: metrics imports this module

    facts = [
        ("Intrinsic value of the whole company, base scenario", v.base, "USD", ""),
        ("Intrinsic value of the whole company, prudent scenario", v.prudent, "USD", ""),
        ("Market value of the whole company today", v.market_cap, "USD", ""),
        ("Margin of safety, base scenario (1 - market value / intrinsic value)", v.margin_base, "%",
         f"at least {MARGIN_REQUIRED:.0%} for a buy"),
        ("Margin of safety, prudent scenario", v.margin_prudent, "%", ""),
    ]
    out = []
    for i, (name, value, unit, rule) in enumerate(facts, start=1):
        passed = None if not rule or value is None else value >= MARGIN_REQUIRED
        out.append(Metric(f"V{i}", name, value, unit, rule, passed))
    return out
