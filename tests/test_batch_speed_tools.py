"""Regression tests for batch speed tools: inspect_subcircuit_context, fix_gnd_islands_and_thermals, route_segments_batch, add_schematic_wires_batch."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools import ALL_TOOLS  # noqa: E402
from tools.routing_and_rules import pt_to_obb_dist, route_segments_batch, seg_to_obb_dist  # noqa: E402
from tools.schematic_edit import add_schematic_wires_batch  # noqa: E402
from tools.snapshots import MUTATING_KICAD_TOOLS, MUTATING_SCHEMATIC_TOOLS  # noqa: E402


def test_new_batch_tools_registered() -> None:
    names = {f.__name__ for f in ALL_TOOLS}
    assert "inspect_subcircuit_context" in names
    assert "fix_gnd_islands_and_thermals" in names
    assert "route_segments_batch" in names
    assert "add_schematic_wires_batch" in names
    assert "route_segments_batch" in MUTATING_KICAD_TOOLS
    assert "fix_gnd_islands_and_thermals" in MUTATING_KICAD_TOOLS
    assert "add_schematic_wires_batch" in MUTATING_KICAD_TOOLS
    assert "add_schematic_wires_batch" in MUTATING_SCHEMATIC_TOOLS


def test_route_segments_batch_commits_tracks_and_vias_atomically(tmp_path: Path) -> None:
    src = ROOT / "evals" / "runs" / "task_c_pilot_v2" / "HydroPCB" / "02_perturbed.kicad_pcb"
    if not src.exists():
        return
    pcb = tmp_path / "work.kicad_pcb"
    shutil.copy2(src, pcb)
    with mock.patch.dict(os.environ, {"KICAD_PILOT_HEADLESS_PCB": str(pcb)}):
        res = json.loads(
            route_segments_batch(
                routes=[
                    {"net_name": "GND", "waypoints_mm": [[240.0, 100.0], [242.0, 100.0]], "layer": "F.Cu", "width_mm": 0.25},
                    {"net_name": "GND", "waypoints_mm": [[240.0, 102.0], [242.0, 102.0]], "layer": "B.Cu", "width_mm": 0.25},
                ],
                vias=[{"net_name": "GND", "positions_mm": [[242.0, 100.0]], "diameter_mm": 0.6, "drill_mm": 0.3}],
                check_collisions=False,
                refill_zones=False,
            )
        )
    assert res["status"] == "ok"
    assert res["segments_created"] == 2
    assert res["vias_created"] == 1


def test_add_schematic_wires_batch_writes_all_wires_and_labels(tmp_path: Path) -> None:
    sch = tmp_path / "test.kicad_sch"
    sch.write_text(
        '(kicad_sch (version 20231120) (generator "test")\n'
        '  (uuid "00000000-0000-0000-0000-000000000001")\n'
        '  (paper "A4")\n'
        '  (sheet_instances (path "/" (page "1")))\n'
        ')\n',
        encoding="utf-8",
    )
    with (
        mock.patch("tools.schematic_edit._find_project_schematics", return_value=(sch, [sch])),
        mock.patch("tools.schematic_edit._run_erc_count", return_value={"errors": 0, "warnings": 0}),
    ):
        res = json.loads(
            add_schematic_wires_batch(
                wires=[
                    {"x1_mm": 10.16, "y1_mm": 10.16, "x2_mm": 20.32, "y2_mm": 10.16, "label_name": "NET_A"},
                    {"x1_mm": 10.16, "y1_mm": 15.24, "x2_mm": 20.32, "y2_mm": 20.32, "label_name": "NET_B"},
                ]
            )
        )
    assert res["status"] == "ok"
    assert res["wire_segments_added"] == 3  # 1 horizontal + 2 L-bend
    assert res["labels_added"] == ["NET_A", "NET_B"]
    txt = sch.read_text(encoding="utf-8")
    assert '"NET_A"' in txt and '"NET_B"' in txt


def test_rotated_pad_obb_avoids_usbc_false_collision() -> None:
    """1.15 x 0.30 mm USB-C pads at 0.50 mm pitch must not false-collide on straight pad exit."""
    # Adjacent pad centered at (0.0, 0.50), size 1.15 (X) x 0.30 (Y) -> hx=0.575, hy=0.15, deg=0
    # Valid 0.20 mm trace (hw=0.10) exiting our pad at y=0.0 -> (0,0) to (2,0):
    gap_valid = seg_to_obb_dist(0.0, 0.0, 2.0, 0.0, 0.0, 0.50, 0.575, 0.15, 0.0) - 0.10
    assert abs(gap_valid - 0.25) < 1e-6  # 0.25 mm clear (old circular approx gave -0.175 mm false collision!)

    # Same geometry rotated 90 deg (pad long axis along Y: hx=0.15, hy=0.575 at deg=0, or hx=0.575, hy=0.15 at deg=90):
    gap_rot90 = seg_to_obb_dist(0.0, 0.0, 0.0, 2.0, 0.50, 0.0, 0.575, 0.15, 90.0) - 0.10
    assert abs(gap_rot90 - 0.25) < 1e-6

    # Real collision: trace passing at y=0.30 (only 0.05 mm edge-to-edge from pad edge at y=0.35):
    gap_bad = seg_to_obb_dist(0.0, 0.30, 2.0, 0.30, 0.0, 0.50, 0.575, 0.15, 0.0) - 0.10
    assert gap_bad < 0.0  # Real collision caught!

    # Point-to-OBB check for via next to elongated pad:
    assert abs(pt_to_obb_dist(0.0, 0.0, 0.0, 0.50, 0.575, 0.15, 0.0) - 0.35) < 1e-6

