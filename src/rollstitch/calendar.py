"""DST-safe futures session calendars, early closes, and US/EU mismatch flags."""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import polars as pl


def _as_date(value: date | datetime | str, name: str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        return date.fromisoformat(value)
    raise TypeError(
        f"{name} must be a date, datetime, or ISO date string, got {type(value).__name__}"
    )


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + (n - 1) * 7)


def _last_weekday(year: int, month: int, weekday: int) -> date:
    nxt = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
    last = nxt - timedelta(days=1)
    offset = (last.weekday() - weekday) % 7
    return last - timedelta(days=offset)


def cme_early_close_dates(year: int) -> set[date]:
    """Return standard CME equity-index early-close trade dates for ``year``.

    Covers MLK Day, Presidents Day, Memorial Day, Juneteenth (since 2022),
    Independence Day / July 3rd, Labor Day, Day After Thanksgiving, and
    Christmas Eve when they fall on weekdays.
    """
    dates: set[date] = {
        _nth_weekday(year, 1, 0, 3),   # MLK Day (3rd Monday Jan)
        _nth_weekday(year, 2, 0, 3),   # Presidents Day (3rd Monday Feb)
        _last_weekday(year, 5, 0),     # Memorial Day (last Monday May)
        _nth_weekday(year, 9, 0, 1),   # Labor Day (1st Monday Sep)
        _nth_weekday(year, 11, 3, 4) + timedelta(days=1),  # Black Friday
    }
    if year >= 2022:
        jun19 = date(year, 6, 19)
        if jun19.weekday() < 5:
            dates.add(jun19)
    for m, d in ((7, 3), (7, 4), (12, 24)):
        dt = date(year, m, d)
        if dt.weekday() < 5:
            dates.add(dt)
    return dates


def _is_us_eu_dst_mismatch(day: date) -> bool:
    """True when America/New_York and Europe/London are in different DST states."""
    noon_utc = datetime(day.year, day.month, day.day, 12, 0, tzinfo=UTC)
    ny_dst = noon_utc.astimezone(ZoneInfo("America/New_York")).dst()
    ldn_dst = noon_utc.astimezone(ZoneInfo("Europe/London")).dst()
    ny_on = bool(ny_dst and ny_dst.total_seconds() > 0)
    ldn_on = bool(ldn_dst and ldn_dst.total_seconds() > 0)
    return ny_on != ldn_on


def session_bounds(
    start: date | datetime | str,
    end: date | datetime | str,
    *,
    tz: str = "America/New_York",
    open_hour: int = 18,
    open_minute: int = 0,
    close_hour: int = 17,
    close_minute: int = 0,
    rth_open: tuple[int, int] = (9, 30),
    rth_close: tuple[int, int] = (16, 0),
) -> pl.DataFrame:
    """Build a DST-safe table of CME Globex trading sessions in UTC.

    Each row corresponds to one weekday trade date (Monday through Friday).
    A Monday trade date opens on Sunday at ``18:00`` local ``tz``; Tuesday
    through Friday trade dates open the prior evening at ``18:00`` local ``tz``.
    DST transitions are resolved via :class:`zoneinfo.ZoneInfo`, and US/EU DST
    mismatch weeks plus standard CME early-close dates are flagged explicitly.
    """
    start_d = _as_date(start, "start")
    end_d = _as_date(end, "end")
    if end_d < start_d:
        raise ValueError(f"end ({end_d}) must be on or after start ({start_d})")

    zone = ZoneInfo(tz)
    early_cache: dict[int, set[date]] = {}
    rows: list[dict[str, object]] = []
    day = start_d
    while day <= end_d:
        if day.weekday() < 5:  # Mon..Fri trade dates
            if day.year not in early_cache:
                early_cache[day.year] = cme_early_close_dates(day.year)
            prev_evening = day - timedelta(days=1)
            s_open = datetime.combine(
                prev_evening, time(open_hour, open_minute), tzinfo=zone
            ).astimezone(UTC)
            s_close = datetime.combine(
                day, time(close_hour, close_minute), tzinfo=zone
            ).astimezone(UTC)
            r_open = datetime.combine(
                day, time(rth_open[0], rth_open[1]), tzinfo=zone
            ).astimezone(UTC)
            r_close = datetime.combine(
                day, time(rth_close[0], rth_close[1]), tzinfo=zone
            ).astimezone(UTC)
            rows.append(
                {
                    "trade_date": day,
                    "session_open_utc": s_open,
                    "session_close_utc": s_close,
                    "rth_open_utc": r_open,
                    "rth_close_utc": r_close,
                    "is_dst_mismatch": _is_us_eu_dst_mismatch(day),
                    "is_early_close": day in early_cache[day.year],
                }
            )
        day += timedelta(days=1)

    schema: dict[str, pl.DataType] = {
        "trade_date": pl.Date(),
        "session_open_utc": pl.Datetime("ns", "UTC"),
        "session_close_utc": pl.Datetime("ns", "UTC"),
        "rth_open_utc": pl.Datetime("ns", "UTC"),
        "rth_close_utc": pl.Datetime("ns", "UTC"),
        "is_dst_mismatch": pl.Boolean(),
        "is_early_close": pl.Boolean(),
    }
    if not rows:
        return pl.DataFrame(schema=schema)
    return pl.DataFrame(rows, schema=schema)


def globex_trade_date(
    ts: pl.Series,
    *,
    tz: str = "America/New_York",
    rollover_hour: int = 18,
    rollover_minute: int = 0,
) -> pl.Series:
    """Map each timezone-aware timestamp to its CME Globex trade date.

    Bars stamped at or after ``18:00`` local ``tz`` belong to the next calendar
    day (Sunday 18:00 maps to Monday; Monday 18:00 maps to Tuesday). Naive
    timestamps are rejected rather than assumed UTC.
    """
    dtype = ts.dtype
    if not isinstance(dtype, pl.Datetime):
        raise TypeError(f"ts must be a Datetime Series, got {dtype}")
    if dtype.time_zone is None:
        raise ValueError("ts is timezone-naive; declare an explicit timezone first")

    local = ts.dt.convert_time_zone(tz)
    mins = local.dt.hour().cast(pl.Int32) * 60 + local.dt.minute().cast(pl.Int32)
    cut = rollover_hour * 60 + rollover_minute
    base_date = local.dt.date()
    frame = pl.DataFrame({"d": base_date, "m": mins})
    out = frame.select(
        pl.when(pl.col("m") >= cut)
        .then(pl.col("d").dt.offset_by("1d"))
        .otherwise(pl.col("d"))
        .alias("trade_date")
    ).to_series()
    return out


def tag_sessions(
    df: pl.DataFrame,
    *,
    ts: str = "ts",
    tz: str = "America/New_York",
    rth_open: tuple[int, int] = (9, 30),
    rth_close: tuple[int, int] = (16, 0),
) -> pl.DataFrame:
    """Normalize ``ts`` to ``Datetime('ns', 'UTC')`` and tag ``trade_date`` and ``session``."""
    if ts not in df.columns:
        raise ValueError(f"frame is missing timestamp column {ts!r}")
    dtype = df.schema[ts]
    if not isinstance(dtype, pl.Datetime):
        raise TypeError(f"{ts!r} must be a Datetime column, got {dtype}")
    if dtype.time_zone is None:
        raise ValueError(f"{ts!r} is timezone-naive; declare an explicit timezone first")

    norm = df.with_columns(pl.col(ts).dt.convert_time_zone("UTC").dt.cast_time_unit("ns"))
    td = globex_trade_date(norm[ts], tz=tz)
    local = norm[ts].dt.convert_time_zone(tz)
    mins = local.dt.hour().cast(pl.Int32) * 60 + local.dt.minute().cast(pl.Int32)
    r_start = rth_open[0] * 60 + rth_open[1]
    r_end = rth_close[0] * 60 + rth_close[1]

    years = sorted({int(y) for y in td.dt.year().drop_nulls().unique().to_list()})
    early_set: set[date] = set()
    for y in years:
        early_set.update(cme_early_close_dates(y))

    return norm.with_columns(
        td.alias("trade_date"),
        pl.when((mins >= r_start) & (mins < r_end))
        .then(pl.lit("RTH"))
        .otherwise(pl.lit("ETH"))
        .alias("session"),
        td.is_in(sorted(early_set)).alias("is_early_close"),
    )
