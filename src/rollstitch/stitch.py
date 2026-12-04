"""Causal continuous futures contract stitching (unadjusted, back-adjusted, ratio-adjusted)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Literal

import polars as pl

from rollstitch.calendar import globex_trade_date

RollRule = Literal["volume", "open_interest"]
AdjustMethod = Literal["unadjusted", "back_adjusted", "ratio_adjusted"]

_OHLC = ("open", "high", "low", "close")
_REQUIRED = ("ts", "contract", "open", "high", "low", "close", "volume")


@dataclass(frozen=True)
class RollEvent:
    """Record of one contract transition inside a stitched series."""

    roll_ts: datetime
    old_contract: str
    new_contract: str
    old_close: float
    new_close: float
    gap: float
    ratio: float


@dataclass(frozen=True)
class StitchResult:
    """Continuous contract bar frame paired with its exact roll audit log."""

    bars: pl.DataFrame
    method: AdjustMethod
    rolls: tuple[RollEvent, ...]
    min_price: float


def _validate_contracts(df: pl.DataFrame) -> pl.DataFrame:
    missing = [c for c in _REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"contracts frame is missing column(s): {', '.join(missing)}")
    if df.height == 0:
        raise ValueError("contracts frame is empty")
    dtype = df.schema["ts"]
    if not isinstance(dtype, pl.Datetime):
        raise TypeError(f"'ts' must be a Datetime column, got {dtype}")
    if dtype.time_zone is None:
        raise ValueError("'ts' is timezone-naive; declare an explicit timezone first")

    return df.with_columns(
        pl.col("ts").dt.convert_time_zone("UTC").dt.cast_time_unit("ns"),
        *(pl.col(c).cast(pl.Float64) for c in (*_OHLC, "volume")),
    ).sort(["ts", "contract"], maintain_order=True)


def select_roll_schedule(
    contracts: pl.DataFrame,
    *,
    contract_order: Sequence[str] | None = None,
    rule: RollRule = "volume",
    confirm_days: int = 1,
    tz: str = "America/New_York",
) -> list[tuple[datetime, str]]:
    """Choose a strictly causal, forward-only contract roll schedule.

    Aggregates daily ``volume`` (or ``open_interest``) by Globex ``trade_date``
    and advances from active contract ``c_k`` to ``c_{k+1}`` on the **next**
    session after ``c_{k+1}`` exceeds ``c_k`` for ``confirm_days`` consecutive
    trade dates. Rolling on the following session prevents intraday lookahead
    from using end-of-day volume to pick that same day's contract.
    """
    if rule not in ("volume", "open_interest"):
        raise ValueError(f"rule must be 'volume' or 'open_interest', got {rule!r}")
    if confirm_days < 1:
        raise ValueError(f"confirm_days must be >= 1, got {confirm_days}")

    df = _validate_contracts(contracts)
    if rule == "open_interest" and "open_interest" not in df.columns:
        raise ValueError("rule='open_interest' requires an 'open_interest' column")

    if contract_order is None:
        # Order contracts chronologically by their first appearance on the tape.
        order = (
            df.group_by("contract")
            .agg(pl.col("ts").min().alias("_first"))
            .sort(["_first", "contract"])["contract"]
            .to_list()
        )
    else:
        order = list(contract_order)
        if not order:
            raise ValueError("contract_order must be non-empty")

    td = globex_trade_date(df["ts"], tz=tz)
    daily = (
        df.with_columns(td.alias("trade_date"))
        .group_by(["trade_date", "contract"])
        .agg(
            pl.col(rule).cast(pl.Float64).sum().alias("_metric"),
            pl.col("ts").min().alias("_session_start"),
        )
        .sort(["trade_date", "contract"])
    )

    # Map (trade_date, contract) -> metric and trade_date -> first UTC timestamp.
    metric_map: dict[tuple[date, str], float] = {}
    session_start: dict[date, datetime] = {}
    for row in daily.iter_rows(named=True):
        d: date = row["trade_date"]
        c = str(row["contract"])
        metric_map[(d, c)] = float(row["_metric"])
        st: datetime = row["_session_start"]
        if d not in session_start or st < session_start[d]:
            session_start[d] = st

    dates = sorted(session_start.keys())
    idx = 0
    streak = 0
    schedule: list[tuple[datetime, str]] = [(session_start[dates[0]], order[0])]

    for i in range(len(dates) - 1):
        if idx + 1 >= len(order):
            break
        d = dates[i]
        cur_m = metric_map.get((d, order[idx]), 0.0)
        nxt_m = metric_map.get((d, order[idx + 1]), 0.0)
        if nxt_m > cur_m:
            streak += 1
        else:
            streak = 0
        if streak >= confirm_days:
            idx += 1
            streak = 0
            # Activate the new contract at the start of the NEXT session (strictly causal).
            schedule.append((session_start[dates[i + 1]], order[idx]))

    return schedule


def stitch_continuous(
    contracts: pl.DataFrame,
    *,
    method: AdjustMethod = "back_adjusted",
    rule: RollRule = "volume",
    confirm_days: int = 1,
    contract_order: Sequence[str] | None = None,
    schedule: Sequence[tuple[datetime, str]] | None = None,
    tz: str = "America/New_York",
) -> StitchResult:
    """Stitch multi-contract futures bars into a continuous series.

    Parameters
    ----------
    contracts
        Multi-contract frame with ``ts``, ``contract``, ``open``, ``high``,
        ``low``, ``close``, ``volume`` (and ``open_interest`` if requested).
    method
        - ``"unadjusted"``: raw contract prices (preserves exact fills, leaves roll gaps).
        - ``"back_adjusted"``: additive Panama shift (preserves tick/USD PnL; newest
          contract stays at live market prices).
        - ``"ratio_adjusted"``: multiplicative shift (preserves percentage returns and
          keeps historical prices strictly positive).
    """
    if method not in ("unadjusted", "back_adjusted", "ratio_adjusted"):
        raise ValueError(
            f"method must be 'unadjusted', 'back_adjusted', or 'ratio_adjusted', got {method!r}"
        )
    df = _validate_contracts(contracts)
    sched = (
        list(schedule)
        if schedule is not None
        else select_roll_schedule(
            df,
            contract_order=contract_order,
            rule=rule,
            confirm_days=confirm_days,
            tz=tz,
        )
    )
    if not sched:
        raise ValueError("roll schedule must be non-empty")

    # Slice each active segment [start_k, start_{k+1}) for its chosen contract.
    segments: list[pl.DataFrame] = []
    roll_events: list[RollEvent] = []

    for k, (start_ts, contract) in enumerate(sched):
        end_ts = sched[k + 1][0] if k + 1 < len(sched) else None
        mask = (pl.col("contract") == contract) & (pl.col("ts") >= start_ts)
        if end_ts is not None:
            mask = mask & (pl.col("ts") < end_ts)
        seg = df.filter(mask).sort("ts")
        if seg.height == 0:
            continue

        gap = 0.0
        if segments:
            prev_seg = segments[-1]
            old_contract = str(prev_seg["contract"][-1])
            prev_last_ts = prev_seg["ts"][-1]
            # Anchor gap using synchronous close of new contract at prev_last_ts if present,
            # else first open/close of new contract at roll bar.
            old_close = float(prev_seg["close"][-1])
            overlap = df.filter(
                (pl.col("contract") == contract) & (pl.col("ts") == prev_last_ts)
            )
            new_ref = float(overlap["close"][-1]) if overlap.height > 0 else float(seg["open"][0])
            gap = new_ref - old_close
            ratio = new_ref / old_close if old_close > 0.0 else 1.0
            roll_events.append(
                RollEvent(
                    roll_ts=seg["ts"][0],
                    old_contract=old_contract,
                    new_contract=contract,
                    old_close=old_close,
                    new_close=new_ref,
                    gap=gap,
                    ratio=ratio,
                )
            )

        is_roll = [bool(segments) and i == 0 for i in range(seg.height)]
        gaps = [gap if (segments and i == 0) else 0.0 for i in range(seg.height)]
        segments.append(
            seg.select(list(_REQUIRED)).with_columns(
                pl.Series("is_roll_bar", is_roll, dtype=pl.Boolean),
                pl.Series("roll_gap", gaps, dtype=pl.Float64),
            )
        )

    if not segments:
        raise ValueError("roll schedule matched zero bars in contracts frame")

    # Apply backward adjustments so the most recent segment stays at exact market prices.
    n_seg = len(segments)
    if method == "back_adjusted":
        cum_shift = 0.0
        adjusted: list[pl.DataFrame] = [segments[-1]]
        for k in range(n_seg - 2, -1, -1):
            cum_shift += roll_events[k].gap
            adjusted.append(
                segments[k].with_columns([(pl.col(c) + cum_shift).alias(c) for c in _OHLC])
            )
        adjusted.reverse()
        bars = pl.concat(adjusted)
    elif method == "ratio_adjusted":
        cum_ratio = 1.0
        adjusted = [segments[-1]]
        for k in range(n_seg - 2, -1, -1):
            cum_ratio *= roll_events[k].ratio
            adjusted.append(
                segments[k].with_columns([(pl.col(c) * cum_ratio).alias(c) for c in _OHLC])
            )
        adjusted.reverse()
        bars = pl.concat(adjusted)
    else:
        bars = pl.concat(segments)

    min_px = float(bars.select(pl.min_horizontal(*[pl.col(c).min() for c in _OHLC])).item())
    return StitchResult(
        bars=bars,
        method=method,
        rolls=tuple(roll_events),
        min_price=min_px,
    )
