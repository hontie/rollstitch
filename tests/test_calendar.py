"""Tests for DST-safe CME session calendars, early closes, and session tagging."""

from __future__ import annotations

from datetime import UTC, date, datetime

import polars as pl
import pytest

from rollstitch import cme_early_close_dates, globex_trade_date, session_bounds, tag_sessions


def test_session_bounds_handles_dst_transitions_and_us_eu_mismatch() -> None:
    # 2026: US DST starts Sun Mar 8; UK/EU starts Sun Mar 29.
    cal = session_bounds("2026-03-06", date(2026, 3, 12))
    assert cal.height == 5
    # Friday 2026-03-06 opens Thu 18:00 EST = 23:00 UTC (no mismatch)
    assert cal["session_open_utc"][0] == datetime(2026, 3, 5, 23, 0, tzinfo=UTC)
    assert cal["is_dst_mismatch"][0] is False
    # Monday 2026-03-09 opens Sun 18:00 EDT = 22:00 UTC (US on DST, UK not -> mismatch True!)
    assert cal["session_open_utc"][1] == datetime(2026, 3, 8, 22, 0, tzinfo=UTC)
    assert cal["is_dst_mismatch"][1] is True

    # Weekend-only window returns empty schema-preserving DataFrame
    empty = session_bounds(
        datetime(2026, 3, 7, 12, 0, tzinfo=UTC), datetime(2026, 3, 8, 12, 0, tzinfo=UTC)
    )
    assert empty.height == 0 and "trade_date" in empty.columns

    # Early close dates include pre-2022 vs post-2022 Juneteenth rule
    assert date(2021, 6, 19) not in cme_early_close_dates(2021)
    assert date(2026, 6, 19) in cme_early_close_dates(2026)

    with pytest.raises(ValueError, match="on or after"):
        session_bounds("2026-03-10", "2026-03-05")
    with pytest.raises(TypeError, match="start must be"):
        session_bounds(123, "2026-03-05")  # type: ignore[arg-type]


def test_globex_trade_date_and_tag_sessions() -> None:
    # 2026-03-09 is EDT (UTC-4): 17:59 NY = 21:59 UTC (same day); 18:00 NY = 22:00 UTC (next day)
    # 10:00 NY = 14:00 UTC (RTH)
    stamps = [
        datetime(2026, 3, 9, 14, 0, tzinfo=UTC),
        datetime(2026, 3, 9, 21, 59, tzinfo=UTC),
        datetime(2026, 3, 9, 22, 0, tzinfo=UTC),
    ]
    s = pl.Series("ts", stamps).cast(pl.Datetime("us", "UTC"))
    td = globex_trade_date(s)
    assert td.to_list() == [date(2026, 3, 9), date(2026, 3, 9), date(2026, 3, 10)]

    df = pl.DataFrame({"ts": s, "close": [100.0, 101.0, 102.0]})
    tagged = tag_sessions(df)
    assert tagged.schema["ts"] == pl.Datetime("ns", "UTC")
    assert tagged["session"].to_list() == ["RTH", "ETH", "ETH"]
    assert tagged["trade_date"].to_list() == td.to_list()

    with pytest.raises(TypeError, match="Datetime Series"):
        globex_trade_date(pl.Series([1, 2, 3]))
    with pytest.raises(ValueError, match="timezone-naive"):
        globex_trade_date(s.dt.replace_time_zone(None))
    with pytest.raises(ValueError, match="missing timestamp"):
        tag_sessions(pl.DataFrame({"x": [1]}))
    with pytest.raises(TypeError, match="Datetime column"):
        tag_sessions(pl.DataFrame({"ts": [1, 2]}))
    with pytest.raises(ValueError, match="timezone-naive"):
        tag_sessions(df.with_columns(pl.col("ts").dt.replace_time_zone(None)))
