"""Tests for roll distortion metrics and CLI subcommands."""

from __future__ import annotations

from pathlib import Path

import pytest

from rollstitch import measure_roll_distortion, synthetic_futures_chain
from rollstitch.cli import main as cli_main


def test_measure_roll_distortion_shows_unadjusted_gap_inflation() -> None:
    chain = synthetic_futures_chain(
        n_contracts=6, bars_per_contract=60, overlap_bars=15, contango_pct=0.025, seed=7
    )
    rep = measure_roll_distortion(chain)
    assert rep["method"].to_list() == ["unadjusted", "back_adjusted", "ratio_adjusted"]
    by_m = {row["method"]: row for row in rep.iter_rows(named=True)}
    assert by_m["unadjusted"]["max_roll_bar_ret"] > by_m["ratio_adjusted"]["max_roll_bar_ret"]
    assert by_m["unadjusted"]["ann_vol"] > by_m["ratio_adjusted"]["ann_vol"]


def test_cli_calendar_stitch_and_audit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli_main(["calendar", "2026-03-05", "2026-03-12"]) == 0
    assert "DST mismatch" in capsys.readouterr().out

    chain = synthetic_futures_chain(n_contracts=3, bars_per_contract=40, overlap_bars=10, seed=3)
    pq = tmp_path / "chain.parquet"
    csv = tmp_path / "chain.csv"
    out_pq = tmp_path / "cont.parquet"
    out_csv = tmp_path / "cont.csv"
    chain.write_parquet(pq)
    chain.write_csv(csv)

    assert cli_main(["audit", str(pq)]) == 0
    assert "ratio_adjusted" in capsys.readouterr().out

    assert cli_main(["stitch", str(pq), "--method", "back_adjusted", "--out", str(out_pq)]) == 0
    assert out_pq.exists()
    assert cli_main(["stitch", str(csv), "--method", "ratio_adjusted", "--out", str(out_csv)]) == 0
    assert out_csv.exists()

    bad = tmp_path / "chain.json"
    bad.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported file format"):
        cli_main(["audit", str(bad)])
    with pytest.raises(ValueError, match="unsupported output format"):
        cli_main(["stitch", str(pq), "--out", str(tmp_path / "out.json")])
