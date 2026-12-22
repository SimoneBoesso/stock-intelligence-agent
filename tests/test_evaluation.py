import math

import pytest

from stock_intelligence.evaluation.stats import wilson


def test_wilson_interval():
    low, high = wilson(8, 10)
    assert (low, high) == pytest.approx((0.4902, 0.9433), abs=1e-4)
    assert wilson(0, 10)[0] == pytest.approx(0)  # stays inside [0, 1], unlike the normal approximation
    assert all(math.isnan(x) for x in wilson(0, 0))
