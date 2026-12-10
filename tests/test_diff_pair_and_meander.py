"""Regression tests for obstacle-aware tune_trace_length and diff-pair routing helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path

from tools.pcb_advanced import tune_trace_length


def _write_min_pair_pcb(path: Path, block_both_sides: bool = False) -> None:
    """Create a minimal KiCad 10 PCB with a horizontal USBD+ trace and adjacent USBD- blocker."""
    extra_blocker = ""
    if block_both_sides:
        # Also place a foreign trace on the -normal (bottom) side so neither side fits
        extra_blocker = (
            '\t(segment (start 100 100.45) (end 120 100.45) (width 0.2) (layer "F.Cu") (net 3))\n'
        )
    pcb_text = f"""(kicad_pcb
\t(version 20241229)
\t(generator "test")
\t(general (thickness 1.6))
\t(layers
\t\t(0 "F.Cu" signal)
\t\t(31 "B.Cu" signal)
\t\t(44 "Edge.Cuts" user)
\t)
\t(net 0 "")
\t(net 1 "USBD+")
\t(net 2 "USBD-")
\t(net 3 "BLOCKER")
\t(gr_rect (start 90 90) (end 130 110) (stroke (width 0.1) (type solid)) (fill none) (layer "Edge.Cuts"))
\t(segment (start 100 100) (end 120 100) (width 0.2) (layer "F.Cu") (net 1))
\t(segment (start 100 99.55) (end 120 99.55) (width 0.2) (layer "F.Cu") (net 2))
{extra_blocker})
"""
    path.write_text(pcb_text, encoding="utf-8")


def test_tune_trace_length_picks_clear_normal_away_from_paired_trace(tmp_path: Path, monkeypatch):
    """When USBD- runs parallel on one side of USBD+, tune_trace_length must bulge to the opposite clear side."""
    pcb = tmp_path / "pair.kicad_pcb"
    _write_min_pair_pcb(pcb, block_both_sides=False)
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb))

    res = json.loads(tune_trace_length("USBD+", add_length_mm=1.6, amplitude_mm=0.8, pitch_mm=0.8))
    assert res["status"] == "ok", res
    # Segment runs (100,100)->(120,100) so +normal is (0,+1) (y > 100, away from USBD- at y=99.55)
    assert res["side_chosen"] == "+normal"
    assert res["min_foreign_clearance_mm"] >= 0.22
    assert abs(res["added_length_mm"] - 1.6) <= 0.05


def test_tune_trace_length_aborts_cleanly_when_hemmed_in_both_sides(tmp_path: Path, monkeypatch):
    """When foreign traces hem in both +normal and -normal sides, tune_trace_length refuses instead of shorting."""
    pcb = tmp_path / "hemmed.kicad_pcb"
    _write_min_pair_pcb(pcb, block_both_sides=True)
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb))

    before = pcb.read_text(encoding="utf-8")
    res = json.loads(tune_trace_length("USBD+", add_length_mm=1.6, amplitude_mm=0.8, pitch_mm=0.8))
    assert res["status"] == "error", res
    assert "collision-free" in res["error"]
    assert pcb.read_text(encoding="utf-8") == before
