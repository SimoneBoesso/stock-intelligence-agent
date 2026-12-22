"""Buffett's numbers, computed by code: ten years of metrics and the intrinsic value."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from stock_intelligence.data import xbrl
from stock_intelligence.data.ensure import load_facts, load_market
from stock_intelligence.fundamentals.metrics import Metric, compute_metrics
from stock_intelligence.fundamentals.sectors import NOTES, company_sector
from stock_intelligence.fundamentals.valuation import Valuation, value_company


@dataclass
class Fundamentals:
    ticker: str
    kind: str
    industry: str
    table: pd.DataFrame  # one row per fiscal year
    metrics: list[Metric]
    valuation: Valuation
    warnings: list[str] = field(default_factory=list)


def analyze_fundamentals(ticker: str) -> Fundamentals:
    """Metrics and valuation from the data on disk (run ``ensure_data`` first)."""
    kind, industry = company_sector(ticker)
    table = xbrl.annual_table(load_facts(ticker))
    market = load_market(ticker)
    warnings = [NOTES[kind]] if NOTES[kind] else []
    if len(table) < 10:
        warnings.append(f"only {len(table)} fiscal years of figures")
    valuation = value_company(table, market, kind)
    if valuation.note:
        warnings.append(valuation.note)
    negative = int((table["equity"] <= 0).sum()) if "equity" in table else 0
    if negative:
        warnings.append(f"equity was negative in {negative} of {len(table)} years (buybacks): return on equity "
                        "is left out of those years and means little in the others")
    return Fundamentals(ticker, kind, industry, table, compute_metrics(table, market, kind), valuation, warnings)
