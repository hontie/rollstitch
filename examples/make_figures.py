#!/usr/bin/env python3
"""Regenerate every Modeus Lab blood-red and black figure in docs/.

    uv run python examples/make_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from rollstitch import (
    measure_roll_distortion,
    session_bounds,
    stitch_continuous,
    synthetic_futures_chain,
)

DOCS = Path(__file__).resolve().parents[1] / "docs"

# Shared Modeus Lab palette, matching clockbars, tradesigns, auditbacktest, and prop-mc.
GROUND = "#0d0b0c"
INK = "#efe6e4"
MUTED = "#8a7f7d"
CRIMSON = "#e63946"
CRIMSON_DEEP = "#891826"
SILVER = "#b8b3b1"
GRID = "#2a2224"


def style_axes(ax: plt.Axes) -> None:
    ax.set_facecolor(GROUND)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_color(MUTED)
    ax.grid(alpha=0.35, linewidth=0.6, color=GRID)
    ax.set_axisbelow(True)


def make_roll_distortion() -> None:
    """Two-panel comparison: price levels across 3 roll methods and roll-bar return spikes."""
    chain = synthetic_futures_chain(
        n_contracts=8, bars_per_contract=90, overlap_bars=25, contango_pct=0.02, seed=7
    )
    report = measure_roll_distortion(chain)
    print(report)

    unadj = stitch_continuous(chain, method="unadjusted").bars
    back = stitch_continuous(chain, method="back_adjusted").bars
    ratio = stitch_continuous(chain, method="ratio_adjusted").bars

    xs = np.arange(unadj.height)
    roll_idx = np.flatnonzero(unadj["is_roll_bar"].to_numpy())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.9), dpi=150, facecolor=GROUND)
    fig.subplots_adjust(bottom=0.22, wspace=0.25, top=0.84)

    ax1.plot(xs, unadj["close"].to_numpy(), color=CRIMSON, linewidth=1.8, label="unadjusted")
    ax1.plot(xs, back["close"].to_numpy(), color=SILVER, linewidth=1.6, label="back-adjusted")
    ax1.plot(
        xs,
        ratio["close"].to_numpy(),
        color=INK,
        linewidth=1.3,
        linestyle="--",
        label="ratio-adjusted",
    )
    for rx in roll_idx:
        ax1.axvline(int(rx), color=CRIMSON_DEEP, linewidth=0.7, alpha=0.55)
    ax1.set_xlabel("trading bar", color=MUTED, fontsize=9)
    ax1.set_ylabel("stitched close price", color=MUTED, fontsize=9)
    ax1.set_title("Same 8 contracts, three continuous price histories", color=INK, fontsize=10.5)
    ax1.legend(loc="upper left", frameon=False, labelcolor=INK, fontsize=8.5)
    style_axes(ax1)

    # Right panel: single-bar percentage returns on roll bars
    u_c = unadj["close"].to_numpy()
    b_c = back["close"].to_numpy()
    r_c = ratio["close"].to_numpy()
    u_ret = (np.diff(u_c) / u_c[:-1])[roll_idx - 1] * 100.0
    b_ret = (np.diff(b_c) / b_c[:-1])[roll_idx - 1] * 100.0
    r_ret = (np.diff(r_c) / r_c[:-1])[roll_idx - 1] * 100.0

    rx_pos = np.arange(roll_idx.size)
    w = 0.26
    ax2.bar(rx_pos - w, u_ret, width=w, color=CRIMSON, alpha=0.92, label="unadjusted")
    ax2.bar(rx_pos, b_ret, width=w, color=SILVER, alpha=0.85, label="back-adjusted")
    ax2.bar(rx_pos + w, r_ret, width=w, color=INK, alpha=0.75, label="ratio-adjusted")
    ax2.axhline(0.0, color=MUTED, linewidth=0.8)
    ax2.set_xticks(rx_pos, [f"R{i + 1}" for i in range(roll_idx.size)])
    ax2.set_xlabel("roll boundary", color=MUTED, fontsize=9)
    ax2.set_ylabel("single-bar return at roll (%)", color=MUTED, fontsize=9)
    ax2.set_title(
        "Unadjusted rolls inject fake +2% gaps at every handoff", color=INK, fontsize=10.5
    )
    ax2.legend(loc="upper right", frameon=False, labelcolor=INK, fontsize=8.5)
    style_axes(ax2)

    fig.suptitle(
        "Roll adjustment is a modeling choice: unadjusted gaps fabricate returns and signals",
        color=INK,
        fontsize=11.5,
        y=0.96,
    )
    fig.text(
        0.5,
        0.04,
        "Seeded 8-contract chain (2.0% contango per roll, causal next-session volume handoff). "
        "Vertical lines mark contract rolls.",
        ha="center",
        fontsize=8,
        color=MUTED,
        style="italic",
    )
    fig.savefig(DOCS / "roll_distortion.png", facecolor=GROUND)
    print(f"wrote {DOCS / 'roll_distortion.png'}")


def make_dst_timeline() -> None:
    """UTC hour of CME Globex open across 2026 showing DST shifts and US/EU mismatch weeks."""
    cal = session_bounds("2026-01-01", "2026-12-31")
    days = np.arange(cal.height)
    open_hour_utc = cal["session_open_utc"].dt.hour().to_numpy()
    rth_open_utc = (
        cal["rth_open_utc"].dt.hour().to_numpy() + cal["rth_open_utc"].dt.minute().to_numpy() / 60.0
    )
    mismatch = cal["is_dst_mismatch"].to_numpy()
    early = cal["is_early_close"].to_numpy()

    fig, ax = plt.subplots(figsize=(10.6, 4.4), dpi=150, facecolor=GROUND)
    fig.subplots_adjust(bottom=0.22, top=0.84)
    style_axes(ax)

    ax.step(
        days, open_hour_utc, where="post", color=CRIMSON, linewidth=2.2, label="Globex open (UTC)"
    )
    ax.step(days, rth_open_utc, where="post", color=SILVER, linewidth=1.8, label="RTH open (UTC)")

    for i in np.flatnonzero(mismatch):
        ax.axvspan(i - 0.5, i + 0.5, color=CRIMSON_DEEP, alpha=0.35)
    ax.scatter(
        np.flatnonzero(early),
        rth_open_utc[early],
        color=INK,
        s=26,
        zorder=5,
        label=f"CME early-close days ({int(early.sum())})",
    )
    ax.set_xlim(0, cal.height - 1)
    ax.set_ylim(12.5, 24.0)
    ax.set_xlabel("2026 trading session index (Jan -> Dec)", color=MUTED, fontsize=9)
    ax.set_ylabel("UTC hour", color=MUTED, fontsize=9)
    ax.set_title(
        f"2026 CME clock in UTC: {int(mismatch.sum())} US/EU DST mismatch sessions shaded crimson",
        color=INK,
        fontsize=10.5,
        pad=10,
    )
    ax.legend(loc="center right", frameon=False, labelcolor=INK, fontsize=8.5)
    fig.text(
        0.5,
        0.04,
        "Hardcoding 14:30 UTC or 23:00 UTC drifts by one hour across March and November DST "
        "transitions and breaks London/NY overlap sessions during the 3 mismatch weeks.",
        ha="center",
        fontsize=8,
        color=MUTED,
        style="italic",
    )
    fig.savefig(DOCS / "dst_mismatch.png", facecolor=GROUND)
    print(
        f"wrote {DOCS / 'dst_mismatch.png'} | mismatch={int(mismatch.sum())}, "
        f"early={int(early.sum())}"
    )


def main() -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    make_roll_distortion()
    make_dst_timeline()


if __name__ == "__main__":
    main()
