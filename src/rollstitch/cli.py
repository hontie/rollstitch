"""Command-line interface for CME session calendars and continuous futures stitching."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import polars as pl

from rollstitch.calendar import session_bounds
from rollstitch.distortion import measure_roll_distortion
from rollstitch.stitch import stitch_continuous


def _read_table(path: Path) -> pl.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pl.read_parquet(path)
    if suffix == ".csv":
        return pl.read_csv(path, try_parse_dates=True)
    raise ValueError(f"unsupported file format {suffix!r}; expected .parquet or .csv")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rollstitch",
        description="DST-safe futures calendars and causal continuous contract stitching.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    cal_p = sub.add_parser("calendar", help="Print DST-safe CME Globex session boundaries.")
    cal_p.add_argument("start", help="Start date (YYYY-MM-DD).")
    cal_p.add_argument("end", help="End date (YYYY-MM-DD).")

    st_p = sub.add_parser("stitch", help="Stitch multi-contract bars into a continuous series.")
    st_p.add_argument("path", type=Path, help="Input .parquet or .csv multi-contract table.")
    st_p.add_argument(
        "--method",
        choices=("unadjusted", "back_adjusted", "ratio_adjusted"),
        default="back_adjusted",
    )
    st_p.add_argument("--rule", choices=("volume", "open_interest"), default="volume")
    st_p.add_argument("--confirm-days", type=int, default=1)
    st_p.add_argument("--out", type=Path, default=None, help="Optional output .parquet or .csv.")

    aud_p = sub.add_parser("audit", help="Compare roll distortion across all three methods.")
    aud_p.add_argument("path", type=Path, help="Input .parquet or .csv multi-contract table.")
    aud_p.add_argument("--rule", choices=("volume", "open_interest"), default="volume")

    args = parser.parse_args(argv)

    if args.command == "calendar":
        cal = session_bounds(args.start, args.end)
        mismatch = int(cal["is_dst_mismatch"].sum()) if cal.height else 0
        early = int(cal["is_early_close"].sum()) if cal.height else 0
        print(
            f"sessions: {cal.height} | US/EU DST mismatch days: {mismatch} | "
            f"early closes: {early}"
        )
        print(
            f"{'trade_date':10s} {'open_utc':20s} {'rth_open':20s} "
            f"{'mismatch':>8s} {'early':>5s}"
        )
        for row in cal.iter_rows(named=True):
            print(
                f"{row['trade_date']!s:10s} "
                f"{row['session_open_utc'].strftime('%Y-%m-%d %H:%M UTC'):20s} "
                f"{row['rth_open_utc'].strftime('%Y-%m-%d %H:%M UTC'):20s} "
                f"{row['is_dst_mismatch']!s:>8s} {row['is_early_close']!s:>5s}"
            )
        return 0

    df = _read_table(args.path)

    if args.command == "audit":
        report = measure_roll_distortion(df, rule=args.rule)
        print(
            f"{'method':15s} {'bars':>6s} {'rolls':>5s} {'tot_ret':>9s} "
            f"{'ann_vol':>8s} {'max_roll':>9s} {'min_px':>10s} {'flips':>5s}"
        )
        for row in report.iter_rows(named=True):
            print(
                f"{row['method']:15s} {row['n_bars']:6d} {row['n_rolls']:5d} "
                f"{row['total_return']:9.2%} {row['ann_vol']:8.2%} "
                f"{row['max_roll_bar_ret']:9.2%} {row['min_price']:10.2f} "
                f"{row['phantom_roll_signals']:5d}"
            )
        return 0

    res = stitch_continuous(
        df,
        method=args.method,
        rule=args.rule,
        confirm_days=args.confirm_days,
    )
    print(
        f"method={res.method} | bars={res.bars.height} | rolls={len(res.rolls)} | "
        f"min_price={res.min_price:.4f}"
    )
    if args.out is not None:
        if args.out.suffix.lower() == ".parquet":
            res.bars.write_parquet(args.out)
        elif args.out.suffix.lower() == ".csv":
            res.bars.write_csv(args.out)
        else:
            raise ValueError(f"unsupported output format {args.out.suffix!r}")
    return 0
