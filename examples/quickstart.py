"""Compare unadjusted, back-adjusted, and ratio-adjusted continuous futures rolls."""

from __future__ import annotations

from rollstitch import measure_roll_distortion, session_bounds, synthetic_futures_chain


def main() -> int:
    chain = synthetic_futures_chain(n_contracts=8, contango_pct=0.015, seed=7)
    rep = measure_roll_distortion(chain)
    print(
        f"{'method':15s} {'bars':>5s} {'rolls':>5s} "
        f"{'tot_ret':>9s} {'ann_vol':>8s} {'max_roll':>9s}"
    )
    for row in rep.iter_rows(named=True):
        print(
            f"{row['method']:15s} {row['n_bars']:5d} {row['n_rolls']:5d} "
            f"{row['total_return']:9.2%} {row['ann_vol']:8.2%} {row['max_roll_bar_ret']:9.2%}"
        )
    print()
    cal = session_bounds("2026-03-01", "2026-04-05")
    mismatch = cal.filter(cal["is_dst_mismatch"])
    print(f"March 2026 US/EU DST mismatch sessions: {mismatch.height}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
