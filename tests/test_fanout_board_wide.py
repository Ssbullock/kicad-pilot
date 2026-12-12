"""Regression test for board-wide fanout_ic: plane vias next to every SMD pad of a net in one call."""

from __future__ import annotations

import json
from pathlib import Path

from kipy.util.units import to_mm

from tools.headless_board import HeadlessBoard
from tools.pcb_advanced import fanout_ic


def test_fanout_ic_board_wide_drops_vias_next_to_smd_plane_pads(tmp_path: Path, monkeypatch):
    """reference='*' + nets=['GND'] vias each SMD GND pad, skipping THT pads and pads with a GND via nearby."""
    pcb = tmp_path / "fan.kicad_pcb"
    pcb.write_text(
        """(kicad_pcb
\t(version 20241229)
\t(layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
\t(net 0 "")
\t(net 1 "GND")
\t(net 2 "SIG")
\t(gr_rect (start 100 100) (end 140 140) (stroke (width 0.1) (type solid)) (fill none) (layer "Edge.Cuts"))
\t(footprint "Test:R" (layer "F.Cu") (at 110 110)
\t\t(property "Reference" "R1" (at 0 0 0) (layer "F.SilkS"))
\t\t(pad "1" smd rect (at -1 0) (size 0.8 0.8) (layers "F.Cu") (net 2 "SIG"))
\t\t(pad "2" smd rect (at 1 0) (size 0.8 0.8) (layers "F.Cu") (net 1 "GND"))
\t)
\t(footprint "Test:C" (layer "F.Cu") (at 120 120)
\t\t(property "Reference" "C1" (at 0 0 0) (layer "F.SilkS"))
\t\t(pad "1" smd rect (at -1 0) (size 0.8 0.8) (layers "F.Cu") (net 2 "SIG"))
\t\t(pad "2" smd rect (at 1 0) (size 0.8 0.8) (layers "F.Cu") (net 1 "GND"))
\t)
\t(footprint "Test:C" (layer "F.Cu") (at 130 110)
\t\t(property "Reference" "C2" (at 0 0 0) (layer "F.SilkS"))
\t\t(pad "1" smd rect (at -1 0) (size 0.8 0.8) (layers "F.Cu") (net 2 "SIG"))
\t\t(pad "2" smd rect (at 1 0) (size 0.8 0.8) (layers "F.Cu") (net 1 "GND"))
\t)
\t(footprint "Test:J" (layer "F.Cu") (at 110 130)
\t\t(property "Reference" "J1" (at 0 0 0) (layer "F.SilkS"))
\t\t(pad "1" thru_hole circle (at -1.27 0) (size 1.7 1.7) (drill 1) (layers "*.Cu") (net 2 "SIG"))
\t\t(pad "2" thru_hole circle (at 1.27 0) (size 1.7 1.7) (drill 1) (layers "*.Cu") (net 1 "GND"))
\t)
\t(via (at 132 111) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 1))
)
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb))

    assert json.loads(fanout_ic(reference="*"))["status"] == "error"  # '*' needs a net filter

    res = json.loads(fanout_ic(reference="*", nets=["GND"]))
    assert res["status"] == "ok", res
    # R1 and C1 GND pads get a via; C2 already has one nearby, J1 is through-hole, SIG is filtered out
    assert sorted(v["ref"] for v in res["placed_vias"]) == ["C1", "R1"]
    assert all(v["net"] == "GND" for v in res["placed_vias"])

    vias = {(round(to_mm(v.position.x), 2), round(to_mm(v.position.y), 2)) for v in HeadlessBoard(pcb).get_vias()}
    assert (112.2, 110.0) in vias and (122.2, 120.0) in vias

    # A second run is a no-op: every SMD GND pad now has a via within reach
    assert json.loads(fanout_ic(reference=["R1", "C1", "C2"], nets=["GND"]))["status"] == "no_op"
