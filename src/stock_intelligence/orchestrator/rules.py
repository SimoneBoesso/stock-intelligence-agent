"""The limits code puts on the judge: which ratings the numbers allow.

The judge chooses, but not against the arithmetic: no "buy" without the margin of safety Buffett
asks, none for a business that fails most of his tests. A rating outside the limits is not hidden:
it is recorded as a conflict and replaced by the closest allowed one.
"""

from __future__ import annotations

from stock_intelligence.fundamentals import Fundamentals
from stock_intelligence.fundamentals.valuation import MARGIN_REQUIRED

ORDER = ["buy", "wait", "avoid", "outside_circle"]
FALLBACK = {"buy": "wait", "wait": "avoid", "avoid": "avoid", "outside_circle": "outside_circle"}


def allowed_ratings(f: Fundamentals) -> tuple[list[str], str]:
    """(ratings allowed, why), from the valuation and the share of Buffett's tests passed."""
    rated = [m for m in f.metrics if m.passed is not None]
    passed = sum(m.passed for m in rated)
    margin = f.valuation.margin_base
    reasons = []
    allowed = set(ORDER)
    if margin is None:
        allowed -= {"buy", "wait"}
        reasons.append("no intrinsic value could be estimated")
    elif margin < MARGIN_REQUIRED:
        allowed.discard("buy")
        reasons.append(f"margin of safety {margin:.0%}, below the {MARGIN_REQUIRED:.0%} required")
    else:
        reasons.append(f"margin of safety {margin:.0%}")
    if rated and passed < len(rated) / 2:
        allowed.discard("buy")
        reasons.append(f"only {passed} of {len(rated)} tests passed")
    else:
        reasons.append(f"{passed} of {len(rated)} tests passed")
    return [r for r in ORDER if r in allowed], "; ".join(reasons)


def apply_limits(rating: str, allowed: list[str]) -> tuple[str, str | None]:
    """(final rating, conflict or None)."""
    final = rating
    while final not in allowed:
        final = FALLBACK[final] if FALLBACK[final] != final else allowed[-1]
    return final, None if final == rating else f"the judge chose '{rating}', not allowed by the numbers: '{final}'"
