"""Buffett's metrics and the intrinsic value, on made-up figures computed by hand (no network)."""

import numpy as np
import pandas as pd
import pytest

from stock_intelligence.data.xbrl import FIELDS
from stock_intelligence.fundamentals import metrics as mt
from stock_intelligence.fundamentals import sectors
from stock_intelligence.fundamentals import valuation as vl

YEARS = 10


def company(**overrides) -> pd.DataFrame:
    """A steady business: revenue 100 growing 5% a year, 20% net margin paid out at 80%, little debt."""
    growth = 1.05 ** np.arange(YEARS)
    data = {field: np.full(YEARS, np.nan) for field in FIELDS}
    data.update(revenue=100 * growth, net_income=20 * growth, operating_income=30 * growth,
                operating_cash_flow=25 * growth, capex=5 * growth, depreciation=4 * growth,
                dividends=16 * growth, equity=np.full(YEARS, 100.0), total_assets=np.full(YEARS, 200.0),
                debt=np.full(YEARS, 30.0), interest_expense=np.full(YEARS, 1.5),
                shares_diluted=np.linspace(10, 9, YEARS))
    data.update(overrides)
    index = pd.date_range("2016-12-31", periods=YEARS, freq="YE", name="year_end")
    return pd.DataFrame(data, index=index)


MARKET = {"market_cap": 400.0}


def by_name(metrics, start):
    return next(m for m in metrics if m.name.startswith(start))


@pytest.mark.parametrize("sic,kind", [(6021, "bank"), (6331, "insurer"), (2911, "cyclical"), (1311, "cyclical"),
                                      (6324, "standard"), (7372, "standard"), (None, "standard")])
def test_sector_from_sic(sic, kind):
    assert sectors.kind_of(sic) == kind


def test_growth_rates():
    assert mt.cagr(100, 200, 10) == pytest.approx(2 ** 0.1 - 1)
    assert mt.cagr(-1, 200, 10) is None and mt.cagr(100, None, 10) is None
    assert mt.smoothed_growth(pd.Series(1.05 ** np.arange(10))) == pytest.approx(0.05)
    assert mt.smoothed_growth(pd.Series([1.0, 2.0])) is None


def test_return_on_equity_uses_average_equity():
    table = company(equity=np.linspace(100, 190, YEARS))
    roe = mt.returns_on_equity(table)
    assert roe.iloc[0] == pytest.approx(20 / 100)
    assert roe.iloc[1] == pytest.approx(21 / 105)


def test_return_on_equity_is_undefined_when_equity_is_negative():
    equity = np.full(YEARS, 50.0)
    equity[3] = -10.0
    roe = mt.returns_on_equity(company(equity=equity))
    assert roe.iloc[3:5].isna().all() and roe.iloc[[2, 5]].notna().all()


def test_missing_early_years_do_not_break_the_metrics():
    income = 20 * 1.05 ** np.arange(YEARS)
    income[:4] = np.nan  # not tagged in the first years (TGT before 2021)
    metrics = {m.name: m for m in mt.compute_metrics(company(net_income=income), MARKET, "standard")}
    assert metrics["Return on retained earnings (extra earnings per dollar kept)"].value is None


def test_stock_splits_are_not_dilution():
    shares = np.array([5.25, 5.1, 20.0, 18.6, 17.5, 0.0, 0.0, 0.0, 0.0, 0.0])  # 4:1 split in year 3
    shares[5:] = [17.0, 16.5, 16.0, 15.5, 15.0]
    counts = mt.share_counts(company(shares_diluted=shares))
    assert counts.iloc[0] == pytest.approx(21.0) and counts.iloc[2] == 20.0
    assert mt.share_counts(company(shares_diluted=np.linspace(10, 11, YEARS))).iloc[0] == 10  # no split


def test_owner_earnings_with_and_without_growth_capex():
    table = company(capex=np.full(YEARS, 12.0), depreciation=np.full(YEARS, 4.0))
    assert mt.owner_earnings(table).iloc[0] == pytest.approx(25 - 12)
    assert mt.owner_earnings(table, growth_capex=False).iloc[0] == pytest.approx(25 - 4)
    no_depreciation = company(capex=np.full(YEARS, 12.0))
    no_depreciation["depreciation"] = np.nan
    assert mt.owner_earnings(no_depreciation, growth_capex=False).iloc[0] == pytest.approx(25 - 12)


def test_a_good_business_passes_the_tests():
    metrics = mt.compute_metrics(company(), MARKET, sectors.STANDARD)
    assert [m.id for m in metrics] == [f"M{i}" for i in range(1, len(metrics) + 1)]
    assert by_name(metrics, "Average return on equity").value == pytest.approx(mt.returns_on_equity(company()).mean())
    assert by_name(metrics, "Average return on equity").passed
    assert by_name(metrics, "Change in share count").passed  # 10 → 9 shares: buybacks
    assert by_name(metrics, "Largest fall of the operating margin").value == pytest.approx(0.0, abs=1e-9)
    assert by_name(metrics, "Debt over owner earnings").passed
    failed = [m.name for m in metrics if m.passed is False]
    assert failed == []


def test_a_weak_business_fails_them():
    margins = np.array([0.30, 0.31, 0.15, 0.30, 0.28, 0.27, 0.29, 0.30, 0.31, 0.30])
    table = company(net_income=np.r_[5.0, -3.0, np.full(YEARS - 2, 6.0)], debt=np.full(YEARS, 300.0),
                    operating_income=100 * 1.05 ** np.arange(YEARS) * margins)
    metrics = mt.compute_metrics(table, MARKET, sectors.STANDARD)
    assert by_name(metrics, "Years with a net loss").value == 1 and not by_name(metrics, "Years with a net loss").passed
    assert not by_name(metrics, "Largest fall of the operating margin").passed  # 31% → 15%
    assert not by_name(metrics, "Debt over owner earnings").passed
    assert "fails" in by_name(metrics, "Average return on equity").text()


def test_banks_get_their_own_yardstick():
    names = [m.name for m in mt.compute_metrics(company(), MARKET, sectors.BANK)]
    assert any(n.startswith("Average return on assets") for n in names)
    assert not any("owner earnings" in n.lower() or "Debt" in n for n in names)


def test_discounted_value_matches_the_formula():
    # no growth for 10 years, then 2.5% forever at 10%: a growing perpetuity started 10 years from now
    annuity = sum(1 / 1.1 ** t for t in range(1, 11))
    terminal = 1.025 / (0.10 - 0.025) / 1.1 ** 10
    assert vl.discounted_value(1.0, 0.0) == pytest.approx(annuity + terminal)
    assert vl.discounted_value(1.0, 0.05) > vl.discounted_value(1.0, 0.0)


def test_valuation_of_a_standard_company():
    v = vl.value_company(company(), MARKET, sectors.STANDARD)
    assert v.method == "owner_earnings_dcf"
    assert v.assumptions["growth_base"] == pytest.approx(0.05)
    lean_start = (25 - 4) * np.mean(1.05 ** np.arange(7, 10))
    assert v.base == pytest.approx(vl.discounted_value(lean_start, 0.05))
    assert v.prudent < v.base
    assert v.margin_base == pytest.approx(1 - 400 / v.base)


def test_growth_is_capped_and_cyclicals_get_none():
    fast = company(operating_cash_flow=25 * 1.4 ** np.arange(YEARS))
    assert vl.value_company(fast, MARKET, sectors.STANDARD).assumptions["growth_base"] == vl.MAX_GROWTH
    cyclical = vl.value_company(fast, MARKET, sectors.CYCLICAL)
    assert cyclical.assumptions["growth_base"] == 0 and "cyclical" in cyclical.note


def test_no_value_without_positive_owner_earnings():
    v = vl.value_company(company(operating_cash_flow=np.full(YEARS, 2.0)), MARKET, sectors.STANDARD)
    assert v.method == "none" and v.base is None and v.margin_base is None


def test_bank_value_is_book_times_justified_multiple():
    v = vl.value_company(company(), MARKET, sectors.BANK)
    roe = mt.returns_on_equity(company()).mean()
    assert v.method == "book_value"
    assert v.base == pytest.approx(100 * (roe - 0.025) / (0.10 - 0.025))
