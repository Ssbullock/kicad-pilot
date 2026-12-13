"""Regression tests for Task J schematic authoring fixes."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from tools.schematic import inspect_schematic_part
from tools.schematic_edit import (
    add_schematic_symbol,
    add_schematic_wires_batch,
    delete_schematic_items,
    move_schematic_circuit,
)

MIN_SCH = """(kicad_sch
\t(version 20231120)
\t(generator "test")
\t(uuid "00000000-0000-0000-0000-000000000001")
\t(paper "A4")
\t(lib_symbols
\t\t(symbol "Device:R_US"
\t\t\t(symbol "R_US_1_1"
\t\t\t\t(pin passive line (at 0 3.81 270) (length 1.27) (name "~") (number "1"))
\t\t\t\t(pin passive line (at 0 -3.81 90) (length 1.27) (name "~") (number "2"))
\t\t\t)
\t\t)
\t\t(symbol "power:GND" (power)
\t\t\t(symbol "GND_0_1"
\t\t\t\t(pin power_in line (at 0 0 270) (length 0) (name "GND") (number "1"))
\t\t\t)
\t\t)
\t)
\t(symbol (lib_id "Device:R_US") (at 100.33 100.33 90) (unit 1) (uuid "00000000-0000-0000-0000-000000000010")
\t\t(property "Reference" "R1" (at 100.33 97.79 0) (effects (font (size 1.27 1.27))))
\t\t(property "Value" "10k" (at 100.33 102.87 0) (effects (font (size 1.27 1.27))))
\t\t(property "Footprint" "" (at 100.33 100.33 0) (effects (font (size 1.27 1.27)) hide))
\t\t(property "Datasheet" "~" (at 100.33 100.33 0) (effects (font (size 1.27 1.27)) hide))
\t)
\t(symbol (lib_id "Device:R_US") (at 120.65 100.33 90) (unit 1) (uuid "00000000-0000-0000-0000-000000000011")
\t\t(property "Reference" "R2" (at 120.65 97.79 0) (effects (font (size 1.27 1.27))))
\t\t(property "Value" "10k" (at 120.65 102.87 0) (effects (font (size 1.27 1.27))))
\t\t(property "Footprint" "" (at 120.65 100.33 0) (effects (font (size 1.27 1.27)) hide))
\t\t(property "Datasheet" "~" (at 120.65 100.33 0) (effects (font (size 1.27 1.27)) hide))
\t)
\t(symbol (lib_id "power:GND") (at 110.49 110.49 0) (unit 1) (uuid "00000000-0000-0000-0000-000000000012")
\t\t(property "Reference" "#PWR01" (at 110.49 113.03 0) (effects (font (size 1.27 1.27)) hide))
\t\t(property "Value" "GND" (at 110.49 114.3 0) (effects (font (size 1.27 1.27))))
\t\t(property "Footprint" "" (at 110.49 110.49 0) (effects (font (size 1.27 1.27)) hide))
\t\t(property "Datasheet" "" (at 110.49 110.49 0) (effects (font (size 1.27 1.27)) hide))
\t)
\t(wire (pts (xy 104.14 100.33) (xy 110.49 100.33)) (stroke (width 0) (type default)) (uuid "00000000-0000-0000-0000-000000000020"))
\t(wire (pts (xy 110.49 100.33) (xy 116.84 100.33)) (stroke (width 0) (type default)) (uuid "00000000-0000-0000-0000-000000000021"))
\t(wire (pts (xy 110.49 100.33) (xy 110.49 110.49)) (stroke (width 0) (type default)) (uuid "00000000-0000-0000-0000-000000000022"))
\t(sheet_instances (path "/" (page "1")))
)
"""


def _setup_proj(tmp_path: Path, monkeypatch):
    pcb = tmp_path / "work.kicad_pcb"
    pcb.write_text('(kicad_pcb (version 20241229) (layers (0 "F.Cu" signal) (31 "B.Cu" signal)))\n', encoding="utf-8")
    sch = tmp_path / "work.kicad_sch"
    sch.write_text(MIN_SCH, encoding="utf-8")
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb))
    return sch


def test_add_symbol_and_inspect_return_world_pins_and_rotation(tmp_path: Path, monkeypatch):
    _setup_proj(tmp_path, monkeypatch)
    res = json.loads(add_schematic_symbol("R1", 150.0, 120.0, value="1k"))
    assert res["status"] == "ok"
    assert res["rotation_deg"] == 90.0
    pins = {p["number"]: (p["x_mm"], p["y_mm"]) for p in res["pins_xy_mm"]}
    assert set(pins.keys()) == {"1", "2"}
    # Rotated 90 deg -> pins separated horizontally by 7.62 mm
    assert abs(abs(pins["1"][0] - pins["2"][0]) - 7.62) < 0.05
    assert abs(pins["1"][1] - pins["2"][1]) < 0.05

    insp = json.loads(inspect_schematic_part(res["added_reference"]))
    assert insp["rotation_deg"] == 90.0
    assert all("x_mm" in p and "y_mm" in p for p in insp["pins"])


def test_add_schematic_wires_batch_supports_label_at_start_and_end(tmp_path: Path, monkeypatch):
    sch = _setup_proj(tmp_path, monkeypatch)
    res = json.loads(
        add_schematic_wires_batch(
            [
                {"x1_mm": 80.01, "y1_mm": 80.01, "x2_mm": 88.9, "y2_mm": 80.01, "label_name": "SIG_START", "label_at": "start"},
                {"x1_mm": 80.01, "y1_mm": 85.09, "x2_mm": 88.9, "y2_mm": 85.09, "label_name": "SIG_END", "label_at": "end"},
            ]
        )
    )
    assert res["status"] == "ok"
    txt = sch.read_text(encoding="utf-8")
    assert '(label "SIG_START"\n\t\t(at 80.01 80.01 0)' in txt
    assert '(label "SIG_END"\n\t\t(at 88.9 85.09 0)' in txt


def test_delete_preserves_shared_rail_and_allows_pwr_targeting(tmp_path: Path, monkeypatch):
    sch = _setup_proj(tmp_path, monkeypatch)
    # Deleting R1 must NOT delete #PWR01 or the wire feeding surviving R2!
    r_del = json.loads(delete_schematic_items(["R1"], delete_connected_wires=True))
    assert r_del["status"] == "ok"
    txt = sch.read_text(encoding="utf-8")
    assert '"R1"' not in txt
    assert '"R2"' in txt
    assert '"#PWR01"' in txt
    assert "00000000-0000-0000-0000-000000000021" in txt
    assert "00000000-0000-0000-0000-000000000022" in txt

    # Targeting #PWR01 explicitly in move_schematic_circuit must work cleanly
    r_mv = json.loads(move_schematic_circuit(["#PWR01"], dx_mm=0.0, dy_mm=2.54, include_connected_wires=False))
    assert r_mv["status"] == "ok"
