"""Quantify how unadjusted, back-adjusted, and ratio-adjusted rolls distort backtests."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from rollstitch.stitch import AdjustMethod, RollRule, stitch_continuous


def synthetic_futures_chain(
    *,
    n_contracts: int = 8,
    bars_per_contract: int = 90,
    overlap_bars: int = 25,
    start_price: float = 2_000.0,
    contango_pct: float = 0.012,
    vol: float = 0.009,
    seed: int = 7,
) -> pl.DataFrame:
    """Generate a reproducible multi-contract futures chain with realistic contango and handoffs.

    Contracts trade concurrently during ``overlap_bars`` with smooth volume
    migration from front to next contract, and each successive contract trades
    at ``(1 + contango_pct)`` above the prior maturity.
    """
    if n_contracts < 2 or bars_per_contract < 10:
        raise ValueError("n_contracts must be >= 2 and bars_per_contract >= 10")
    if overlap_bars < 2 or overlap_bars >= bars_per_contract:
        raise ValueError("overlap_bars must satisfy 2 <= overlap_bars < bars_per_contract")

    rng = np.random.default_rng(seed)
    step = bars_per_contract - overlap_bars
    total_days = step * (n_contracts - 1) + bars_per_contract

    # Build weekday daily close timestamps at 16:00 UTC across the timeline.
    stamps: list[datetime] = []
    cur = datetime(2024, 1, 2, 16, 0, tzinfo=UTC)
    while len(stamps) < total_days:
        if cur.weekday() < 5:
            stamps.append(cur)
        cur += timedelta(days=1)

    log_ret = rng.normal(0.0002, vol, size=total_days)
    spot = start_price * np.exp(np.cumsum(log_ret))

    month_codes = ("H", "M", "U", "Z")
    frames: list[pl.DataFrame] = []
    for k in range(n_contracts):
        lo = k * step
        hi = lo + bars_per_contract
        year_digit = (4 + (k // 4)) % 10
        name = f"GC{month_codes[k % 4]}{year_digit}"
        carry_mult = (1.0 + contango_pct) ** k
        close = spot[lo:hi] * carry_mult
        open_px = np.empty_like(close)
        open_px[0] = close[0]
        open_px[1:] = close[:-1]
        spread = np.abs(rng.normal(0.0, vol * 0.4, size=bars_per_contract)) * close
        high = np.maximum(open_px, close) + spread
        low = np.minimum(open_px, close) - spread

        # Volume ramps up during opening overlap and decays during closing overlap.
        vol_curve = np.full(bars_per_contract, 50_000.0)
        ramp = np.linspace(0.15, 1.0, overlap_bars)
        if k > 0:
            vol_curve[:overlap_bars] *= ramp
        if k + 1 < n_contracts:
            vol_curve[-overlap_bars:] *= ramp[::-1]
        vol_curve *= rng.uniform(0.92, 1.08, size=bars_per_contract)

        frames.append(
            pl.DataFrame(
                {
                    "ts": pl.Series(stamps[lo:hi]).cast(pl.Datetime("ns", "UTC")),
                    "contract": [name] * bars_per_contract,
                    "open": open_px,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": np.round(vol_curve, 1),
                    "open_interest": np.round(vol_curve * 2.5, 1),
                }
            )
        )

    return pl.concat(frames).sort(["ts", "contract"])


def measure_roll_distortion(
    contracts: pl.DataFrame,
    *,
    rule: RollRule = "volume",
    confirm_days: int = 1,
    periods_per_year: int = 252,
    breakout_window: int = 20,
) -> pl.DataFrame:
    """Compare unadjusted, back-adjusted, and ratio-adjusted roll distortion side by side.

    Returns one row per adjustment method with realized volatility, max roll-bar
    return, total percentage return, minimum price, and phantom breakout flips
    triggered exclusively on roll bars compared against the ratio-adjusted series.
    """
    methods: tuple[AdjustMethod, ...] = ("unadjusted", "back_adjusted", "ratio_adjusted")
    results = {
        m: stitch_continuous(contracts, method=m, rule=rule, confirm_days=confirm_days)
        for m in methods
    }

    # Reference breakout triggers from ratio-adjusted (return-preserving) series.
    ref_bars = results["ratio_adjusted"].bars
    ref_brk = (
        ref_bars["close"] > ref_bars["high"].shift(1).rolling_max(breakout_window)
    ).fill_null(False)

    rows: list[dict[str, object]] = []
    for m in methods:
        res = results[m]
        bars = res.bars
        close = bars["close"].to_numpy()
        pct_ret = np.diff(close) / close[:-1]
        ann_vol = float(np.std(pct_ret, ddof=1) * math.sqrt(periods_per_year))
        total_ret = float(close[-1] / close[0] - 1.0) if close[0] > 0.0 else float("nan")

        roll_mask = bars["is_roll_bar"].to_numpy()[1:]
        max_roll_ret = (
            float(np.max(np.abs(pct_ret[roll_mask]))) if np.any(roll_mask) else 0.0
        )

        brk = (
            bars["close"] > bars["high"].shift(1).rolling_max(breakout_window)
        ).fill_null(False)
        roll_flags = bars["is_roll_bar"].to_numpy()
        phantom_flips = int(np.sum((brk.to_numpy() != ref_brk.to_numpy()) & roll_flags))

        rows.append(
            {
                "method": m,
                "n_bars": bars.height,
                "n_rolls": len(res.rolls),
                "total_return": total_ret,
                "ann_vol": ann_vol,
                "max_roll_bar_ret": max_roll_ret,
                "min_price": res.min_price,
                "phantom_roll_signals": phantom_flips,
            }
        )
    return pl.DataFrame(rows)
