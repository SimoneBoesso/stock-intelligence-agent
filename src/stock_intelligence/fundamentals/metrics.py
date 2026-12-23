"""Buffett's tests on ten years of figures, computed by code: the LLM never does arithmetic.

Each metric has an id (M1, M2, ...) that agents cite, the rule it is held to and whether it
passes. A rule is a rule of thumb from Buffett's letters and the books about his method, not a law:
the agents argue about what a failure means.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from stock_intelligence.fundamentals.sectors import BANK, INSURER

SMOOTH_YEARS = 3  # earnings at the ends of a growth rate: averages of 3 years, not one lucky year


@dataclass
class Metric:
    id: str
    name: str
    value: float | None
    unit: str  # "%", "x", "years", "USD", "count"
    rule: str  # what Buffett would want, in words; "" if only for information
    passed: bool | None  # None: no rule, or no value

    def as_dict(self) -> dict:
        return asdict(self)

    def text(self) -> str:
        """One line for a prompt: "M1 Average ROE, 10 years: 31.2% (rule: at least 15%; passes)"."""
        verdict = "" if self.passed is None else ("; passes" if self.passed else "; fails")
        rule = f" (rule: {self.rule}{verdict})" if self.rule else ""
        return f"{self.id} {self.name}: {format_value(self.value, self.unit)}{rule}"


def format_value(value: float | None, unit: str) -> str:
    if value is None:
        return "not available"
    if unit == "%":
        return f"{value:.1%}"
    if unit == "USD":
        return f"${value / 1e9:,.1f} billion"
    if unit == "x":
        return f"{value:.1f}x"
    if unit == "years":
        return f"{value:.1f} years"
    return f"{value:g}"


# --- helpers: NaN-safe ---
def _num(x) -> float | None:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


def _mean(series: pd.Series) -> float | None:
    series = series.dropna()
    return _num(series.mean()) if not series.empty else None


def _ratio(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None or b == 0 else a / b


def cagr(first: float | None, last: float | None, years: float) -> float | None:
    """Compound annual growth; None if a value is missing or not positive."""
    if first is None or last is None or first <= 0 or last <= 0 or years <= 0:
        return None
    return (last / first) ** (1 / years) - 1


def smoothed_growth(series: pd.Series) -> float | None:
    """Growth between the averages of the first and last SMOOTH_YEARS years."""
    series = series.dropna()
    if len(series) < 2 * SMOOTH_YEARS:
        return None
    return cagr(_mean(series.iloc[:SMOOTH_YEARS]), _mean(series.iloc[-SMOOTH_YEARS:]), len(series) - SMOOTH_YEARS)


def returns_on_equity(table: pd.DataFrame) -> pd.Series:
    """Net income over the average equity of the year (start and end); the first year uses its end.

    Undefined where equity was negative at the start or the end: buybacks larger than retained
    earnings (HD in 2019-2022) make it meaningless, -255% or +1,000%, not a sign of a bad business.
    """
    equity = table["equity"]
    average = ((equity + equity.shift(1)) / 2).fillna(equity)
    negative = (equity <= 0) | (equity.shift(1) <= 0)
    return (table["net_income"] / average).mask(negative)


def owner_earnings(table: pd.DataFrame, growth_capex: bool = True) -> pd.Series:
    """The cash the owners could take out and keep the business where it is.

    Buffett subtracts only the capex that *maintains* the business; nobody reports it. Prudent
    (``growth_capex=True``): all capex. Otherwise: capex up to depreciation, the rest counted as
    investment for growth (MSFT, META, GOOGL in 2024-2026 spend 3-4 times their depreciation).
    """
    capex = table["capex"]
    if not growth_capex:
        capex = capex.where(table["depreciation"].isna(), np.minimum(capex, table["depreciation"]))
    return table["operating_cash_flow"] - capex


def latest(series: pd.Series) -> float | None:
    """The most recent value reported (AAPL stopped tagging interest expense in 2024)."""
    series = series.dropna()
    return _num(series.iloc[-1]) if not series.empty else None


SPLIT_JUMP = 1.6  # a share count that grows this much in a year is a stock split, not an issue of shares


def share_counts(table: pd.DataFrame) -> pd.Series:
    """Diluted shares, adjusted for stock splits; where not tagged, net income / diluted EPS.

    XBRL values of the years before a split are not restated (AAPL 4:1 in 2020, NVDA 4:1 and 10:1,
    GOOGL and AMZN 20:1 in 2022): without the adjustment a split reads as a 4-20x dilution.
    """
    shares = table["shares_diluted"].fillna(table["net_income"] / table["eps_diluted"]).copy()
    values = shares.dropna()
    for i in range(len(values) - 1, 0, -1):
        ratio = values.iloc[i] / values.iloc[i - 1]
        if ratio >= SPLIT_JUMP and abs(ratio - round(ratio)) / ratio < 0.1:
            values.iloc[:i] *= round(ratio)
    shares.loc[values.index] = values
    return shares


# --- the tests ---
def _check(value: float | None, low: float | None = None, high: float | None = None) -> bool | None:
    if value is None:
        return None
    return (low is None or value >= low) and (high is None or value <= high)


def compute_metrics(table: pd.DataFrame, market: dict, kind: str) -> list[Metric]:
    """The metrics of one company: ``table`` from ``xbrl.annual_table``, ``market`` from yfinance."""
    n = len(table)
    roe = returns_on_equity(table)
    net_income = table["net_income"]
    last = table.iloc[-1]
    cap = market.get("market_cap")
    rows: list[tuple[str, float | None, str, str, bool | None]] = []  # name, value, unit, rule, passed

    def add(name, value, unit, rule="", passed=None):
        rows.append((name, _num(value), unit, rule, None if passed is None else bool(passed)))

    roe_mean, roe_min = _mean(roe), _num(roe.min())
    roe_floor = 0.10 if kind in (BANK, INSURER) else 0.15
    good_years = int((roe >= roe_floor).sum())
    loss_years = int((net_income < 0).sum())
    add(f"Average return on equity, {n} years", roe_mean, "%", f"at least {roe_floor:.0%}",
        _check(roe_mean, roe_floor))
    add("Lowest return on equity in a year", roe_min, "%", "at least 10%: good in bad years too",
        _check(roe_min, 0.10))
    add(f"Years with return on equity of {roe_floor:.0%} or more", good_years, "count", f"most of the {n} years",
        good_years >= n * 0.7)
    add("Years with a net loss", loss_years, "count", "none", loss_years == 0)
    add(f"Net income growth per year ({n} years, 3-year averages)", smoothed_growth(net_income), "%",
        "positive", _check(smoothed_growth(net_income), 0.0))

    shares = share_counts(table).dropna()
    share_change = cagr(shares.iloc[0], shares.iloc[-1], len(shares) - 1) if len(shares) >= 2 else None
    add("Change in share count per year", share_change, "%", "zero or negative: buybacks, no dilution",
        _check(share_change, high=0.005))

    on_retained = None
    if n >= 2 * SMOOTH_YEARS:  # earnings kept after the first years, against the earnings they added
        retained = float((net_income - table["dividends"].fillna(0)).iloc[SMOOTH_YEARS - 1:-1].sum())
        late, early = _mean(net_income.iloc[-SMOOTH_YEARS:]), _mean(net_income.iloc[:SMOOTH_YEARS])
        if late is not None and early is not None and retained > 0:
            on_retained = _ratio(late - early, retained)
    add("Return on retained earnings (extra earnings per dollar kept)", on_retained, "%",
        "at least 15%: each dollar kept earns well", _check(on_retained, 0.15))

    if kind in (BANK, INSURER):
        roa = _mean(net_income / table["total_assets"])
        add("Average return on assets", roa, "%", "at least 1% for a bank" if kind == BANK else "",
            _check(roa, 0.01) if kind == BANK else None)
        add(f"Book value growth per year ({n} years)", cagr(table["equity"].iloc[0], last["equity"], n - 1), "%",
            "at least 8%", _check(cagr(table["equity"].iloc[0], last["equity"], n - 1), 0.08))
        add("Equity over total assets", _ratio(_num(last["equity"]), _num(last["total_assets"])), "%",
            "higher is safer", None)
    else:
        oe = owner_earnings(table)
        margin = table["operating_income"] / table["revenue"]
        oe_recent = _mean(oe.iloc[-SMOOTH_YEARS:])
        add(f"Average operating margin (pretax where not reported), {n} years", _mean(margin), "%",
            "high: pricing power", None)
        drops = margin.diff().dropna()
        worst = _num(-drops.min()) if not drops.empty else None  # a rising margin is no risk
        add("Largest fall of the operating margin in one year", max(worst, 0.0) if worst is not None else None,
            "%", "at most 5 points: predictable", _check(worst, high=0.05))
        add(f"Revenue growth per year ({n} years)", cagr(table["revenue"].iloc[0], last["revenue"], n - 1), "%",
            "positive", _check(cagr(table["revenue"].iloc[0], last["revenue"], n - 1), 0.0))
        add("Owner earnings, latest year (cash flow minus all capex)", latest(oe), "USD", "", None)
        add("Capex over depreciation, latest year (above 1: investing for growth)",
            _ratio(latest(table["capex"]), latest(table["depreciation"])), "x", "", None)
        add("Years with positive owner earnings", int((oe > 0).sum()), "count", f"all {n}",
            bool((oe > 0).sum() == n) if oe.notna().all() else None)
        add(f"Owner earnings growth per year ({n} years, 3-year averages)", smoothed_growth(oe), "%",
            "positive", _check(smoothed_growth(oe), 0.0))
        debt = latest(table["debt"]) or 0.0  # no debt tagged: META before 2022 had none
        add("Debt over owner earnings (years to repay)", _ratio(debt, oe_recent), "years", "at most 4",
            _check(_ratio(debt, oe_recent), high=4.0) if oe_recent and oe_recent > 0 else False)
        add("Debt over equity", _ratio(debt, _num(last["equity"])), "x", "at most 0.8",
            _check(_ratio(debt, _num(last["equity"])), high=0.8) if last["equity"] > 0 else None)
        coverage = _ratio(latest(table["operating_income"]), latest(table["interest_expense"]))
        add("Interest coverage (operating income over interest)", coverage, "x", "at least 8", _check(coverage, 8.0))
        add("Owner earnings yield (3-year average over market value)", _ratio(oe_recent, cap), "%",
            "compare with the 10% Buffett asks", None)

    add("Price over earnings (latest year)", _ratio(cap, _num(last["net_income"])), "x", "", None)
    add("Price over book value", _ratio(cap, _num(last["equity"])), "x", "", None)
    return [Metric(f"M{i}", *row) for i, row in enumerate(rows, start=1)]
