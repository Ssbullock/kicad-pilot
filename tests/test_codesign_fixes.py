"""Regression tests for Task G fixes: schematic root scoping, PCB-only MCU constraints, and safe GND via nudging."""

from __future__ import annotations

import json
from pathlib import Path

from tools.codesign import _nudge_blocking_gnd_vias
from tools.datasheets import get_mcu_pin_constraints
from tools.headless_board import HeadlessBoard
from tools.schematic import _find_project_schematics


def test_find_project_schematics_scopes_to_active_board_stem(tmp_path: Path, monkeypatch):
    """When 01_clean.kicad_sch and work.kicad_sch coexist, _find_project_schematics must ONLY return work.kicad_sch."""
    pcb = tmp_path / "work.kicad_pcb"
    pcb.write_text('(kicad_pcb (version 20241229) (layers (0 "F.Cu" signal) (31 "B.Cu" signal)))\n', encoding="utf-8")
    (tmp_path / "01_clean.kicad_sch").write_text("(kicad_sch (version 20231120))\n", encoding="utf-8")
    (tmp_path / "02_tangled.kicad_sch").write_text("(kicad_sch (version 20231120))\n", encoding="utf-8")
    (tmp_path / "work.kicad_sch").write_text("(kicad_sch (version 20231120))\n", encoding="utf-8")

    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb))
    root, sheets = _find_project_schematics()
    assert root is not None and root.name == "work.kicad_sch"
    assert [s.name for s in sheets] == ["work.kicad_sch"]


def test_get_mcu_pin_constraints_pcb_only_locks_hardware_pins_and_allows_gpios(tmp_path: Path, monkeypatch):
    """On PCB-only boards without .kicad_sch, infer hardware locks and allow general signal GPIOs."""
    pcb = tmp_path / "mcu_only.kicad_pcb"
    pcb.write_text(
        """(kicad_pcb
\t(version 20241229)
\t(layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
\t(net 0 "")
\t(net 1 "GND")
\t(net 2 "/NRST")
\t(net 3 "/USB+")
\t(net 4 "/BOOT0")
\t(net 5 "/PB12")
\t(net 6 "/PB13")
\t(footprint "Test:MCU" (layer "F.Cu") (at 100 100)
\t\t(property "Reference" "U1" (at 0 0 0) (layer "F.SilkS"))
\t\t(property "Value" "STM32F401CCUx" (at 0 0 0) (layer "F.Fab"))
\t\t(pad "1" smd rect (at 0 0) (size 0.5 0.5) (layers "F.Cu") (net 1 "GND"))
\t\t(pad "2" smd rect (at 1 0) (size 0.5 0.5) (layers "F.Cu") (net 2 "/NRST"))
\t\t(pad "3" smd rect (at 2 0) (size 0.5 0.5) (layers "F.Cu") (net 3 "/USB+"))
\t\t(pad "4" smd rect (at 3 0) (size 0.5 0.5) (layers "F.Cu") (net 4 "/BOOT0"))
\t\t(pad "5" smd rect (at 4 0) (size 0.5 0.5) (layers "F.Cu") (net 5 "/PB12"))
\t\t(pad "6" smd rect (at 5 0) (size 0.5 0.5) (layers "F.Cu") (net 6 "/PB13"))
\t)
)
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb))
    res = json.loads(get_mcu_pin_constraints("U1"))
    assert res["status"] == "ok"
    assert res["mpn"] == "STM32F401CCUx"
    assert res["datasheet_verified"] is False
    locked_pins = {p["pin"] for p in res["locked_pins"]}
    assert {"1", "2", "3", "4"}.issubset(locked_pins)
    swappable = {p["pin"] for p in res["swappable_groups"].get("general_digital_gpio", [])}
    assert swappable == {"5", "6"}


def test_nudge_blocking_gnd_vias_does_not_short_foreign_tracks(tmp_path: Path):
    """_nudge_blocking_gnd_vias must never move a GND via onto a foreign signal track."""
    pcb = tmp_path / "via_nudge.kicad_pcb"
    # Surround the via with a tight ring of foreign tracks so every nudge direction would collide
    ring_tracks = "\n".join(
        f'\t(segment (start {x0} {y0}) (end {x1} {y1}) (width 0.3) (layer "F.Cu") (net 2))'
        for (x0, y0, x1, y1) in [
            (100.0, 102.5, 105.0, 102.5),
            (100.0, 103.5, 105.0, 103.5),
            (100.0, 104.2, 105.0, 104.2),
            (102.5, 100.0, 102.5, 106.0),
            (103.5, 100.0, 103.5, 106.0),
        ]
    )
    pcb.write_text(
        f"""(kicad_pcb
\t(version 20241229)
\t(layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
\t(net 0 "")
\t(net 1 "GND")
\t(net 2 "EC+")
\t(gr_rect (start 90 90) (end 120 120) (stroke (width 0.1) (type solid)) (fill none) (layer "Edge.Cuts"))
\t(footprint "Test:MCU" (layer "F.Cu") (at 100 100)
\t\t(property "Reference" "U3" (at 0 0 0) (layer "F.SilkS"))
\t\t(pad "19" smd rect (at 0 0) (size 0.5 0.5) (layers "F.Cu") (net 2 "EC+"))
\t)
\t(via (at 101.5 101.5) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 1))
{ring_tracks}
)
""",
        encoding="utf-8",
    )
    board = HeadlessBoard(pcb)
    moved = _nudge_blocking_gnd_vias(board, "U3", {"19"})
    # Either it found a genuinely clear spot or left it untouched; verify final via has >= 0.25mm clearance to EC+
    v = board.get_vias()[0]
    from kipy.util.units import to_mm
    from tools.autoroute import _pt_seg_dist
    vx, vy = to_mm(v.position.x), to_mm(v.position.y)
    if moved > 0:
        for tr in board.get_tracks():
            d = _pt_seg_dist(vx, vy, to_mm(tr.start.x), to_mm(tr.start.y), to_mm(tr.end.x), to_mm(tr.end.y))
            assert d >= 0.3 + 0.15 + 0.24, f"Nudged via collided with EC+ track (dist={d:.3f}mm)"
