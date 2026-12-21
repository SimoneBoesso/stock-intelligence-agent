from datetime import date, datetime, timezone

import pandas as pd

from stock_intelligence.data.finnhub import find_gaps, finnhub_symbol, resume_start
from stock_intelligence.data.prices import drop_open_session


def bars() -> pd.DataFrame:
    return pd.DataFrame({"Close": [1.0, 2.0, 3.0]}, index=pd.to_datetime(["2026-12-14", "2026-12-15", "2026-12-16"]))


def archive(*days: str) -> dict[int, dict]:
    return {
        i: {"id": i, "datetime": int(datetime.fromisoformat(f"{d}T12:00:00+00:00").timestamp())}
        for i, d in enumerate(days)
    }


def test_todays_bar_is_dropped_while_the_market_is_open():
    # 17:30 UTC = 12:30 in New York: when the daily job runs
    out = drop_open_session(bars(), now=datetime(2026, 12, 16, 17, 30, tzinfo=timezone.utc))
    assert out.index.max() == pd.Timestamp("2026-12-15")


def test_todays_bar_is_kept_after_the_close():
    out = drop_open_session(bars(), now=datetime(2026, 12, 16, 21, 30, tzinfo=timezone.utc))
    assert out.index.max() == pd.Timestamp("2026-12-16")


def test_the_session_day_is_the_new_york_one():
    # 02:00 UTC on the 17th is still the evening of the 16th in New York, after the close
    out = drop_open_session(bars(), now=datetime(2026, 12, 17, 2, 0, tzinfo=timezone.utc))
    assert len(out) == 3


def test_download_resumes_from_the_last_article_after_a_stop():
    default = date(2026, 12, 9)
    assert resume_start(archive("2026-10-01", "2026-10-30"), default) == date(2026, 10, 30)
    assert resume_start(archive("2026-12-15"), default) == default
    assert resume_start({}, default) == default


def test_gaps_ignore_weekends_and_short_holes():
    # Fri 4 → Tue 8: only Monday is missing. Wed 9 → Fri 11 missing: a hole.
    news = archive("2026-12-04", "2026-12-08", "2026-12-14")
    assert find_gaps(news, date(2026, 12, 4), date(2026, 12, 14)) == [(date(2026, 12, 9), date(2026, 12, 11))]


def test_a_hole_still_open_at_the_end_is_reported():
    assert find_gaps(archive("2026-12-01"), date(2026, 12, 1), date(2026, 12, 4)) == [
        (date(2026, 12, 2), date(2026, 12, 4))
    ]


def test_finnhub_symbol_uses_dot_for_share_classes():
    assert finnhub_symbol("BRK-B") == "BRK.B"
    assert finnhub_symbol("AAPL") == "AAPL"
