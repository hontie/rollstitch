"""Tests for causal roll schedule selection and 3-mode continuous stitching."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from rollstitch import (
    select_roll_schedule,
    stitch_continuous,
    synthetic_futures_chain,
)


def test_select_roll_schedule_is_strictly_causal_and_supports_open_interest() -> None:
    chain = synthetic_futures_chain(n_contracts=4, bars_per_contract=60, overlap_bars=20, seed=7)
    sched_vol = select_roll_schedule(chain, rule="volume", confirm_days=1)
    assert len(sched_vol) == 4
    assert [c for _, c in sched_vol] == ["GCH4", "GCM4", "GCU4", "GCZ4"]

    sched_oi = select_roll_schedule(
        chain, rule="open_interest", confirm_days=2, contract_order=["GCH4", "GCM4", "GCU4", "GCZ4"]
    )
    assert len(sched_oi) == 4

    # Strict causality: mutating future volumes strictly after roll 1's trigger day
    # cannot move roll 1's timestamp.
    roll1_ts = sched_vol[1][0]
    mutated = chain.with_columns(
        pl.when(pl.col("ts") > roll1_ts)
        .then(pl.col("volume") * 100.0)
        .otherwise(pl.col("volume"))
        .alias("volume")
    )
    sched_mut = select_roll_schedule(mutated, rule="volume", confirm_days=1)
    assert sched_mut[1] == sched_vol[1]


def test_stitch_continuous_three_methods_and_exact_math() -> None:
    # Hand-verified 2-contract chain with exact +10.0 gap (100 -> 110, ratio 1.10)
    t0 = datetime(2026, 1, 5, 16, 0, tzinfo=UTC)
    t1 = t0 + timedelta(days=1)
    t2 = t0 + timedelta(days=2)
    df = pl.DataFrame(
        {
            "ts": pl.Series([t0, t1, t1, t2]).cast(pl.Datetime("ns", "UTC")),
            "contract": ["C1", "C1", "C2", "C2"],
            "open": [99.0, 100.0, 109.0, 110.0],
            "high": [101.0, 102.0, 111.0, 115.0],
            "low": [98.0, 99.0, 108.0, 109.0],
            "close": [100.0, 100.0, 110.0, 112.0],
            "volume": [100.0, 50.0, 80.0, 120.0],
        }
    )
    sched = [(t0, "C1"), (t2, "C2")]

    unadj = stitch_continuous(df, method="unadjusted", schedule=sched)
    back = stitch_continuous(df, method="back_adjusted", schedule=sched)
    ratio = stitch_continuous(df, method="ratio_adjusted", schedule=sched)

    assert len(unadj.rolls) == 1
    assert unadj.rolls[0].gap == pytest.approx(10.0)
    assert unadj.rolls[0].ratio == pytest.approx(1.10)

    # Unadjusted keeps raw closes [100, 100, 112]
    assert unadj.bars["close"].to_list() == pytest.approx([100.0, 100.0, 112.0])
    # Back-adjusted shifts C1 by +10 -> [110, 110, 112]
    assert back.bars["close"].to_list() == pytest.approx([110.0, 110.0, 112.0])
    # Ratio-adjusted scales C1 by 1.10 -> [110, 110, 112]
    assert ratio.bars["close"].to_list() == pytest.approx([110.0, 110.0, 112.0])

    # Non-overlapping roll falls back to new contract's open price
    no_ov = df.filter(~((pl.col("contract") == "C2") & (pl.col("ts") == t1)))
    res_no_ov = stitch_continuous(no_ov, method="back_adjusted", schedule=sched)
    assert res_no_ov.rolls[0].new_close == 110.0

    # Schedule entry with empty contract slice is skipped gracefully
    res_skip = stitch_continuous(df, method="unadjusted", schedule=[(t0, "C1"), (t2, "MISSING")])
    assert res_skip.bars.height == 2


def test_stitch_and_schedule_validation() -> None:
    chain = synthetic_futures_chain(n_contracts=2, bars_per_contract=20, overlap_bars=5, seed=1)
    with pytest.raises(ValueError, match="rule"):
        select_roll_schedule(chain, rule="magic")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="confirm_days"):
        select_roll_schedule(chain, confirm_days=0)
    with pytest.raises(ValueError, match="open_interest"):
        select_roll_schedule(chain.drop("open_interest"), rule="open_interest")
    with pytest.raises(ValueError, match="contract_order"):
        select_roll_schedule(chain, contract_order=[])
    with pytest.raises(ValueError, match="method"):
        stitch_continuous(chain, method="magic")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="schedule must be non-empty"):
        stitch_continuous(chain, schedule=[])
    with pytest.raises(ValueError, match="matched zero bars"):
        stitch_continuous(
            chain, schedule=[(datetime(2099, 1, 1, tzinfo=UTC), "GCH4")]
        )
    with pytest.raises(ValueError, match="missing column"):
        stitch_continuous(chain.drop("volume"))
    with pytest.raises(ValueError, match="empty"):
        stitch_continuous(chain.head(0))
    with pytest.raises(TypeError, match="Datetime"):
        stitch_continuous(chain.with_columns(pl.col("ts").cast(pl.Int64)))
    with pytest.raises(ValueError, match="timezone-naive"):
        stitch_continuous(chain.with_columns(pl.col("ts").dt.replace_time_zone(None)))
    # Confirm synthetic generator validation too
    with pytest.raises(ValueError, match="n_contracts"):
        synthetic_futures_chain(n_contracts=1)
    with pytest.raises(ValueError, match="overlap_bars"):
        synthetic_futures_chain(bars_per_contract=20, overlap_bars=20)
    # Multi-contract ratio adjustment keeps prices strictly positive
    big_ratio = stitch_continuous(chain, method="ratio_adjusted")
    assert np.all(big_ratio.bars["close"].to_numpy() > 0.0)
