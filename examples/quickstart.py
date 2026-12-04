"""Compare unadjusted, back-adjusted, and ratio-adjusted continuous futures rolls."""

from __future__ import annotations

from rollstitch import measure_roll_distortion, session_bounds, synthetic_futures_chain


def main() -> int:
    chain = synthetic_futures_chain(n_contracts=8, contango_pct=0.015, seed=7)
    print(measure_roll_distortion(chain))
    print()
    cal = session_bounds("2026-03-01", "2026-04-05")
    mismatch = cal.filter(cal["is_dst_mismatch"])
    print(f"March 2026 US/EU DST mismatch sessions: {mismatch.height}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
