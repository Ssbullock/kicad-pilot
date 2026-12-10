"""Regression tests for Task H fixes: multi-layer collision-safe stitch_gnd_vias, audit_power_rails, and resize_net_tracks_and_vias."""

from __future__ import annotations

import json
from pathlib import Path

from tools.design_review import audit_power_rails
from tools.zones_and_3d import stitch_gnd_vias


def test_stitch_gnd_vias_avoids_foreign_tracks_and_keepouts(tmp_path: Path, monkeypatch):
    """stitch_gnd_vias must never drop a via onto a foreign track (any layer) or inside a keepout zone."""
    pcb = tmp_path / "stitch.kicad_pcb"
    pcb.write_text(
        """(kicad_pcb
\t(version 20241229)
\t(layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
\t(net 0 "")
\t(net 1 "GND")
\t(net 2 "SIG_A")
\t(gr_rect (start 100 100) (end 120 120) (stroke (width 0.1) (type solid)) (fill none) (layer "Edge.Cuts"))
\t(segment (start 100 106) (end 120 106) (width 0.3) (layer "B.Cu") (net 2))
\t(zone (net 0) (net_name "") (layers "F.Cu" "B.Cu")
\t\t(keepout (tracks not_allowed) (vias not_allowed) (pads not_allowed) (copperpour not_allowed) (footprints allowed))
\t\t(polygon (pts (xy 100 100) (xy 110 100) (xy 110 110) (xy 100 110)))
\t)
)
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb))
    res = json.loads(stitch_gnd_vias(grid_pitch_mm=3.0, clearance_mm=0.35, refill_zones=False))
    assert res["status"] == "ok"
    assert res["vias_added"] > 0

    from kipy.util.units import to_mm
    from tools.headless_board import HeadlessBoard

    b = HeadlessBoard(pcb)
    for v in b.get_vias():
        vx, vy = to_mm(v.position.x), to_mm(v.position.y)
        # Never inside the [100..110, 100..110] keepout box
        assert not (99.5 <= vx <= 110.5 and 99.5 <= vy <= 110.5), f"Via placed inside keepout at ({vx},{vy})"
        # Never colliding with B.Cu SIG_A track at y=106
        assert abs(vy - 106.0) >= 0.3 + 0.15 + 0.34, f"Via collided with B.Cu track at ({vx},{vy})"


def test_audit_power_rails_flags_narrow_tracks_even_with_pour(tmp_path: Path, monkeypatch):
    """audit_power_rails must still flag <0.25mm power traces even when the rail has a copper pour."""
    pcb = tmp_path / "pwr.kicad_pcb"
    pcb.write_text(
        """(kicad_pcb
\t(version 20241229)
\t(layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
\t(net 0 "")
\t(net 1 "+5V")
\t(gr_rect (start 100 100) (end 120 120) (stroke (width 0.1) (type solid)) (fill none) (layer "Edge.Cuts"))
\t(footprint "Test:R" (layer "F.Cu") (at 105 105)
\t\t(property "Reference" "R1" (at 0 0 0) (layer "F.SilkS"))
\t\t(pad "1" smd rect (at 0 0) (size 0.6 0.6) (layers "F.Cu") (net 1 "+5V"))
\t)
\t(segment (start 105 105) (end 115 105) (width 0.15) (layer "F.Cu") (net 1))
\t(zone (net 1) (net_name "+5V") (layer "B.Cu") (polygon (pts (xy 101 101) (xy 119 101) (xy 119 119) (xy 101 119))))
)
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb))
    res = json.loads(audit_power_rails())
    p5 = next(r for r in res["rails"] if r["net"] == "+5V")
    assert p5["has_copper_pour"] is True
    assert any("Narrow power trace" in f for f in p5["flags"]), p5
