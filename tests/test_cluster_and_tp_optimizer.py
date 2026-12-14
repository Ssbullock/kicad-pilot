"""Tests for Upgrade #5: Joint Placement + Rotation + Corridor-Aware Test-Point Solver."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.cluster_optimizer import (  # noqa: E402
    compute_corridor_boxes,
    count_ratsnest_crossings,
    is_test_point,
    solve_cluster_layout,
)
from tools.headless_board import HeadlessBoard, _close_all_headless, has_kicad_pcbnew  # noqa: E402
from tools.placement import optimize_cluster_layout  # noqa: E402


def _part(
    ref: str,
    x: float,
    y: float,
    w: float,
    h: float,
    pads: list[tuple[str, str, float, float]],
    rot: float = 0.0,
    locked: bool = False,
    value: str = "",
    footprint: str = "R_0603",
    side: str = "F.Cu",
) -> dict:
    return {
        "ref": ref,
        "value": value,
        "footprint": footprint,
        "x_mm": x,
        "y_mm": y,
        "rotation_deg": rot,
        "width_mm": w,
        "height_mm": h,
        "locked": locked,
        "side": side,
        "pads": [{"num": num, "net": net, "x_mm": px, "y_mm": py, "radius_mm": 0.45} for num, net, px, py in pads],
    }


def _boxes_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float], gap: float = 0.0) -> bool:
    return (
        a[0] < b[2] + gap - 1e-6
        and a[2] > b[0] - gap + 1e-6
        and a[1] < b[3] + gap - 1e-6
        and a[3] > b[1] - gap + 1e-6
    )


def test_primitives_tp_detection_crossings_and_corridors() -> None:
    assert is_test_point("TP1")
    assert is_test_point("tp_3v3")
    assert is_test_point("P1", value="TestPoint")
    assert is_test_point("J9", footprint="TestPoint:TestPoint_Pad_D1.5mm")
    assert is_test_point("X1", footprint="Custom_Test_Point_1mm")
    assert not is_test_point("U9", value="SHT40", footprint="DFN-4")
    assert not is_test_point("R20", value="4.7k", footprint="R_0603")

    # Crossing counter ignores GND, same-net, and shared-endpoint pairs
    edges = [
        (0.0, 0.0, 10.0, 10.0, "SCL"),
        (0.0, 10.0, 10.0, 0.0, "SDA"),  # crosses SCL
        (0.0, 10.0, 10.0, 0.0, "GND"),  # GND ignored
        (0.0, 5.0, 10.0, 5.0, "SCL"),   # same net as SCL, crosses SDA -> +1
        (10.0, 10.0, 20.0, 0.0, "INT"), # shares endpoint (10, 10) with SCL -> not crossing
    ]
    assert count_ratsnest_crossings(edges) == 2

    # Corridor boxes exclude TP* pads and GND pads
    anchor_pads = [
        {"x": 10.0, "y": 10.0, "net": "SIG1", "ref": "U1"},
        {"x": 10.0, "y": 12.0, "net": "GND", "ref": "U1"},
    ]
    movable_pads = [
        {"x": 16.0, "y": 10.0, "net": "SIG1", "ref": "R1"},
        {"x": 13.0, "y": 10.0, "net": "SIG1", "ref": "TP1"},  # must be excluded!
        {"x": 16.0, "y": 12.0, "net": "GND", "ref": "R1"},
    ]
    boxes = compute_corridor_boxes(anchor_pads, movable_pads, pad_margin_mm=1.0)
    assert boxes == [(9.0, 9.0, 17.0, 11.0)]


def test_1_f1_wrap_around_regression_flips_180_eliminates_backtrack() -> None:
    """Test 1: Backwards fuse F1 between J1.1 (left) and D9.2 (right) flips 180 deg, cutting wirelength & backtrack."""
    j1 = _part(
        "J1",
        10.0,
        11.25,
        2.0,
        4.5,
        [("1", "VIN_RAW", 10.0, 10.0), ("2", "GND", 10.0, 12.5)],
        locked=True,
        footprint="TerminalBlock_1x02",
    )
    # F1 is rotated backwards: pad 1 (VIN_FUSED -> D9) sits on the LEFT, pad 2 (VIN_RAW -> J1) on the RIGHT!
    f1 = _part(
        "F1",
        16.0,
        10.0,
        3.2,
        1.6,
        [("1", "VIN_FUSED", 14.8, 10.0), ("2", "VIN_RAW", 17.2, 10.0)],
        rot=0.0,
        footprint="Fuse_1206",
    )
    d9 = _part(
        "D9",
        22.0,
        10.0,
        3.2,
        1.6,
        [("2", "VIN_FUSED", 20.8, 10.0), ("1", "+12V", 23.2, 10.0)],
        locked=True,
        footprint="D_SMA",
    )

    res = solve_cluster_layout(
        parts=[j1, f1, d9],
        fixed_obstacles=[],
        board_bbox=(0.0, 0.0, 50.0, 40.0),
        allow_translate=False,
    )
    assert res["status"] == "ok"
    moves_by_ref = {m["ref"]: m for m in res["moves"]}
    assert "F1" in moves_by_ref, res
    assert "J1" not in moves_by_ref and "D9" not in moves_by_ref
    assert abs(moves_by_ref["F1"]["rotation_deg"] - 180.0) < 1e-3
    assert res["wirelength_after_mm"] < res["wirelength_before_mm"]
    assert res["backtrack_after"] < res["backtrack_before"]
    assert res["backtrack_after"] == 0.0

    # Also verify with allow_translate=True: still flips 180 deg and keeps clean zero-backtrack layout
    res_tr = solve_cluster_layout(
        parts=[j1, f1, d9],
        fixed_obstacles=[],
        board_bbox=(0.0, 0.0, 50.0, 40.0),
        allow_translate=True,
    )
    mv_tr = {m["ref"]: m for m in res_tr["moves"]}
    assert "F1" in mv_tr
    assert abs(mv_tr["F1"]["rotation_deg"] - 180.0) < 1e-3
    assert res_tr["wirelength_after_mm"] < res_tr["wirelength_before_mm"]
    assert res_tr["backtrack_after"] == 0.0


def test_2_u9_i2c_cluster_untangles_crossings_with_zero_overlap() -> None:
    """Test 2: U9 + crossed pull-ups R20/R21 + misoriented decap C19 -> 2-pass solver untangles crossings cleanly."""
    u9 = _part(
        "U9",
        50.0,
        50.0,
        3.0,
        4.0,
        [
            ("1", "SCL", 49.0, 48.2),
            ("2", "SDA", 51.0, 48.2),
            ("3", "+3.3V", 49.0, 51.8),
            ("4", "GND", 51.0, 51.8),
        ],
        locked=True,
        footprint="Sensirion_DFN-4",
    )
    # R20 (SCL) sits on the RIGHT (above SDA) and R21 (SDA) sits on the LEFT (above SCL) -> crossed!
    # Also upside down (+3.3V facing U9, SCL/SDA facing away!) so joint rotation + swap is required.
    r20 = _part(
        "R20",
        51.6,
        44.2,
        1.4,
        2.6,
        [("1", "SCL", 51.6, 43.3), ("2", "+3.3V", 51.6, 45.1)],
        rot=0.0,
        footprint="R_0603",
    )
    r21 = _part(
        "R21",
        48.4,
        44.2,
        1.4,
        2.6,
        [("1", "SDA", 48.4, 43.3), ("2", "+3.3V", 48.4, 45.1)],
        rot=0.0,
        footprint="R_0603",
    )
    # C19 decoupling cap below U9 with its +3.3V pad facing away (south) instead of facing U9's +3.3V pad
    c19 = _part(
        "C19",
        49.0,
        55.2,
        1.4,
        2.6,
        [("1", "GND", 49.0, 54.3), ("2", "+3.3V", 49.0, 56.1)],
        rot=0.0,
        footprint="C_0603",
    )

    parts = [u9, r20, r21, c19]
    res = solve_cluster_layout(
        parts=parts,
        fixed_obstacles=[],
        board_bbox=(20.0, 20.0, 80.0, 80.0),
        allow_translate=True,
        max_shift_mm=4.0,
    )
    assert res["status"] == "ok"
    assert res["crossings_before"] >= 1, res
    assert res["crossings_after"] < res["crossings_before"], res
    assert res["crossings_after"] == 0, res
    assert res["wirelength_after_mm"] < res["wirelength_before_mm"], res

    # Reconstruct final courtyard bounding boxes and assert strict zero overlap (>= 0.25mm gap)
    by_ref = {p["ref"]: dict(p) for p in parts}
    for m in res["moves"]:
        ref = m["ref"]
        by_ref[ref]["x_mm"] = m["x_mm"]
        by_ref[ref]["y_mm"] = m["y_mm"]
        by_ref[ref]["rotation_deg"] = m["rotation_deg"]

    # R20 (SCL) must now be left of R21 (SDA), and C19's +3.3V pad must face U9's +3.3V pin cleanly
    assert by_ref["R20"]["x_mm"] < by_ref["R21"]["x_mm"], by_ref
    assert res["backtrack_after"] < 1.0, res
    # Verify C19's +3.3V pad is closer to U9's +3.3V pin (49.0, 51.8) than before (was 4.3mm away!)
    c19_m = by_ref["C19"]
    rad = math.radians(c19_m["rotation_deg"])
    # Original C19 +3.3V offset was (0.0, +0.9)
    c19_vcc_x = c19_m["x_mm"] + 0.9 * math.sin(rad)
    c19_vcc_y = c19_m["y_mm"] + 0.9 * math.cos(rad)
    assert math.hypot(c19_vcc_x - 49.0, c19_vcc_y - 51.8) < 2.5, (c19_m, c19_vcc_x, c19_vcc_y)

    final_boxes = {}
    for ref, p in by_ref.items():
        w, h = p["width_mm"], p["height_mm"]
        if abs((p["rotation_deg"] % 180.0) - 90.0) < 1.0:
            w, h = h, w
        final_boxes[ref] = (p["x_mm"] - w / 2.0, p["y_mm"] - h / 2.0, p["x_mm"] + w / 2.0, p["y_mm"] + h / 2.0)
    refs_list = list(final_boxes.keys())
    for i in range(len(refs_list)):
        for j in range(i + 1, len(refs_list)):
            ra, rb = refs_list[i], refs_list[j]
            assert not _boxes_overlap(final_boxes[ra], final_boxes[rb], gap=0.25), (
                f"Courtyard collision between {ra} {final_boxes[ra]} and {rb} {final_boxes[rb]}"
            )


def test_3_tp1_inside_congested_corridor_moves_to_clean_perimeter() -> None:
    """Test 3: TP1 placed between C7 and two active signal airwires is relocated strictly outside the corridor."""
    # Active IC U1 on left, two signal resistors R1/R2 on right -> active signal corridor at y in [28, 32], x in [31, 41]
    u1 = _part(
        "U1",
        29.0,
        30.0,
        4.0,
        6.0,
        [
            ("1", "SIG1", 31.0, 29.0),
            ("2", "SIG2", 31.0, 31.0),
            ("3", "+3.3V", 30.0, 27.2),
            ("4", "GND", 28.0, 32.8),
        ],
        locked=True,
        footprint="SOIC-8",
    )
    r1 = _part(
        "R1",
        42.0,
        29.0,
        2.6,
        1.4,
        [("1", "SIG1", 41.0, 29.0), ("2", "OUT1", 43.0, 29.0)],
        locked=True,
        footprint="R_0603",
    )
    r2 = _part(
        "R2",
        42.0,
        31.0,
        2.6,
        1.4,
        [("1", "SIG2", 41.0, 31.0), ("2", "OUT2", 43.0, 31.0)],
        locked=True,
        footprint="R_0603",
    )
    c7 = _part(
        "C7",
        35.0,
        25.5,
        2.4,
        1.4,
        [("1", "+3.3V", 35.0, 25.5), ("2", "GND", 36.0, 25.5)],
        locked=True,
        footprint="C_0603",
    )
    # Bad placement: TP1 (+3.3V) sits right inside the SIG1/SIG2 corridor between C7 and the traces!
    tp1 = _part(
        "TP1",
        35.5,
        29.0,
        1.5,
        1.5,
        [("1", "+3.3V", 35.5, 29.0)],
        locked=False,
        value="TestPoint",
        footprint="TestPoint_Pad_D1.5mm",
    )

    res = solve_cluster_layout(
        parts=[u1, r1, r2, c7, tp1],
        fixed_obstacles=[],
        board_bbox=(10.0, 10.0, 60.0, 50.0),
        allow_translate=True,
        move_test_points_to_perimeter=True,
    )
    assert res["status"] == "ok"
    assert res["tps_relocated"] == 1, res
    mv_by_ref = {m["ref"]: m for m in res["moves"]}
    assert "TP1" in mv_by_ref, res

    nx, ny = mv_by_ref["TP1"]["x_mm"], mv_by_ref["TP1"]["y_mm"]
    tp_new_box = (nx - 0.75, ny - 0.75, nx + 0.75, ny + 0.75)

    # Must be strictly outside every active signal routing corridor box!
    for cb in res["corridor_boxes"]:
        assert not _boxes_overlap(tp_new_box, tuple(cb), gap=0.0), (
            f"Relocated TP1 {tp_new_box} still intersects corridor box {cb}"
        )
    # Must also have moved cleanly away from the SIG1/SIG2 corridor (y=29..31) onto the north perimeter (y < 25.5)
    assert ny < 25.0, f"Expected TP1 on clean north perimeter above C7, got ({nx}, {ny})"
    # Must not collide with C7 or U1
    c7_box = (35.0 - 1.2, 25.5 - 0.7, 35.0 + 1.2, 25.5 + 0.7)
    assert not _boxes_overlap(tp_new_box, c7_box, gap=0.25)


def test_4_respects_locked_parts_edge_cuts_and_rf_keepout() -> None:
    """Test 4: Locked components, Edge.Cuts boundaries, and RF antenna keepout zones are NEVER violated."""
    board_bbox = (0.0, 0.0, 40.0, 30.0)
    # RF antenna keepout occupies the north strip y in [0, 10], x in [10, 30]
    rf_keepout = {
        "pts": [(10.0, 0.0), (30.0, 0.0), (30.0, 10.0), (10.0, 10.0)],
        "bbox": (10.0, 0.0, 30.0, 10.0),
        "layers": {"F.Cu", "B.Cu"},
    }
    # Locked backwards fuse F_LOCK must NEVER rotate or move despite bad orientation
    j1 = _part("J1", 5.0, 20.0, 2.0, 2.0, [("1", "N1", 5.0, 20.0)], locked=True)
    f_lock = _part(
        "F_LOCK",
        10.0,
        20.0,
        3.0,
        1.5,
        [("1", "N2", 9.0, 20.0), ("2", "N1", 11.0, 20.0)],
        rot=0.0,
        locked=True,
    )
    d1 = _part("D1", 15.0, 20.0, 2.0, 2.0, [("1", "N2", 15.0, 20.0)], locked=True)

    # Unlocked R_EDGE sits near the right board edge (x=38.0, w=2.6 -> x1=39.3); anchor U_EDGE at x=39.0 pulls it right
    # Edge margin 0.5mm caps x1 <= 39.5, so R_EDGE must NEVER leave Edge.Cuts!
    u_edge = _part("U_EDGE", 38.5, 25.0, 1.8, 1.8, [("1", "E1", 38.5, 25.0)], locked=True)
    r_edge = _part(
        "R_EDGE",
        37.5,
        21.0,
        2.6,
        1.4,
        [("1", "E1", 36.5, 21.0), ("2", "GND", 38.5, 21.0)],
        locked=False,
    )

    # Unlocked TP_RF sits in an active corridor near the RF keepout (y=12) -> must relocate south, NEVER into y in [0, 10]!
    u_rf = _part("U_RF", 16.0, 12.0, 3.0, 3.0, [("1", "RF_SIG", 17.5, 12.0), ("2", "VRF", 16.0, 10.8)], locked=True)
    r_rf = _part("R_RF", 25.0, 12.0, 2.4, 1.4, [("1", "RF_SIG", 24.0, 12.0), ("2", "GND", 26.0, 12.0)], locked=True)
    tp_rf = _part(
        "TP_RF",
        20.5,
        12.0,
        1.5,
        1.5,
        [("1", "VRF", 20.5, 12.0)],
        locked=False,
        footprint="TestPoint_Pad_D1.5mm",
    )

    res = solve_cluster_layout(
        parts=[j1, f_lock, d1, u_edge, r_edge, u_rf, r_rf, tp_rf],
        fixed_obstacles=[],
        board_bbox=board_bbox,
        keepouts=[rf_keepout],
        allow_translate=True,
        move_test_points_to_perimeter=True,
        edge_margin_mm=0.5,
    )
    assert res["status"] == "ok"
    mv_by_ref = {m["ref"]: m for m in res["moves"]}

    # 1. Locked component F_LOCK must NEVER be moved or rotated
    assert "F_LOCK" not in mv_by_ref
    assert "J1" not in mv_by_ref and "D1" not in mv_by_ref

    # 2. Every moved component must stay strictly inside Edge.Cuts (with edge_margin_mm = 0.5)
    #    and strictly outside the RF keepout polygon!
    parts_by_ref = {p["ref"]: p for p in [j1, f_lock, d1, u_edge, r_edge, u_rf, r_rf, tp_rf]}
    for ref, m in mv_by_ref.items():
        orig = parts_by_ref[ref]
        w, h = orig["width_mm"], orig["height_mm"]
        if abs((m["rotation_deg"] % 180.0) - 90.0) < 1.0:
            w, h = h, w
        bx0, by0, bx1, by1 = m["x_mm"] - w / 2.0, m["y_mm"] - h / 2.0, m["x_mm"] + w / 2.0, m["y_mm"] + h / 2.0
        assert bx0 >= board_bbox[0] + 0.5 - 1e-4 and bx1 <= board_bbox[2] - 0.5 + 1e-4, (ref, m)
        assert by0 >= board_bbox[1] + 0.5 - 1e-4 and by1 <= board_bbox[3] - 0.5 + 1e-4, (ref, m)
        assert not _boxes_overlap((bx0, by0, bx1, by1), rf_keepout["bbox"], gap=0.0), (
            f"{ref} violated RF keepout: {(bx0, by0, bx1, by1)}"
        )

    # TP_RF must have moved out of the RF_SIG corridor AND stayed strictly outside the RF keepout (y0 >= 10.0)
    assert "TP_RF" in mv_by_ref, res
    assert mv_by_ref["TP_RF"]["y_mm"] - 0.75 >= 10.0, mv_by_ref["TP_RF"]


@pytest.mark.skipif(not has_kicad_pcbnew(), reason="KiCad pcbnew not installed on this host")
def test_5_headless_end_to_end_optimize_cluster_layout_persists_to_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test 5: End-to-end HeadlessBoard test verifying optimize_cluster_layout rotates F1 & moves TP1 on disk."""
    pcb = tmp_path / "cluster_e2e.kicad_pcb"
    pcb.write_text(
        """(kicad_pcb
\t(version 20241229)
\t(generator "pcbnew")
\t(layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user) (46 "F.CrtYd" user) (37 "F.SilkS" user))
\t(net 0 "")
\t(net 1 "GND")
\t(net 2 "VIN_RAW")
\t(net 3 "VIN_FUSED")
\t(net 4 "+12V")
\t(net 5 "SIG1")
\t(net 6 "+3.3V")
\t(gr_rect (start 0 0) (end 60 50) (stroke (width 0.1) (type solid)) (fill none) (layer "Edge.Cuts"))
\t(footprint "Test:J1" (layer "F.Cu") (at 10 20 0) (locked yes)
\t\t(property "Reference" "J1" (at 0 -3 0) (layer "F.SilkS"))
\t\t(property "Value" "CONN_IN" (at 0 3 0) (layer "F.Fab"))
\t\t(fp_rect (start -1.5 -2.5) (end 1.5 2.5) (stroke (width 0.05) (type solid)) (fill none) (layer "F.CrtYd"))
\t\t(pad "1" smd rect (at 0 -1) (size 1.2 1.2) (layers "F.Cu") (net 2 "VIN_RAW"))
\t\t(pad "2" smd rect (at 0 1) (size 1.2 1.2) (layers "F.Cu") (net 1 "GND"))
\t)
\t(footprint "Fuse:Fuse_1206" (layer "F.Cu") (at 18 19 0)
\t\t(property "Reference" "F1" (at 0 -2 0) (layer "F.SilkS"))
\t\t(property "Value" "2A" (at 0 2 0) (layer "F.Fab"))
\t\t(fp_rect (start -2.0 -1.0) (end 2.0 1.0) (stroke (width 0.05) (type solid)) (fill none) (layer "F.CrtYd"))
\t\t(pad "1" smd rect (at -1.4 0) (size 1.0 1.2) (layers "F.Cu") (net 3 "VIN_FUSED"))
\t\t(pad "2" smd rect (at 1.4 0) (size 1.0 1.2) (layers "F.Cu") (net 2 "VIN_RAW"))
\t)
\t(footprint "Diode:D_SMA" (layer "F.Cu") (at 26 19 0) (locked yes)
\t\t(property "Reference" "D9" (at 0 -2 0) (layer "F.SilkS"))
\t\t(property "Value" "SS34" (at 0 2 0) (layer "F.Fab"))
\t\t(fp_rect (start -2.0 -1.0) (end 2.0 1.0) (stroke (width 0.05) (type solid)) (fill none) (layer "F.CrtYd"))
\t\t(pad "2" smd rect (at -1.4 0) (size 1.0 1.2) (layers "F.Cu") (net 3 "VIN_FUSED"))
\t\t(pad "1" smd rect (at 1.4 0) (size 1.0 1.2) (layers "F.Cu") (net 4 "+12V"))
\t)
\t(footprint "TestPoint:TestPoint_Pad_D1.5mm" (layer "F.Cu") (at 22 19 0)
\t\t(property "Reference" "TP1" (at 0 -1.5 0) (layer "F.SilkS"))
\t\t(property "Value" "TP_VIN" (at 0 1.5 0) (layer "F.Fab"))
\t\t(fp_rect (start -0.8 -0.8) (end 0.8 0.8) (stroke (width 0.05) (type solid)) (fill none) (layer "F.CrtYd"))
\t\t(pad "1" smd circle (at 0 0) (size 1.5 1.5) (layers "F.Cu") (net 3 "VIN_FUSED"))
\t)
)
""",
        encoding="utf-8",
    )

    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb))
    try:
        _close_all_headless()

        # Dry run first must NOT mutate disk
        dry = json.loads(
            optimize_cluster_layout(
                refs=["F1", "TP1"],
                allow_translate=False,
                move_test_points_to_perimeter=True,
                dry_run=True,
            )
        )
        assert dry["status"] == "ok", dry
        assert dry["applied"] is False
        assert any(m["ref"] == "F1" and abs(m["rotation_deg"] - 180.0) < 1.0 for m in dry["moves"]), dry

        # Live run applies atomically and persists to disk
        live = json.loads(
            optimize_cluster_layout(
                refs=["F1", "TP1"],
                allow_translate=False,
                move_test_points_to_perimeter=True,
                dry_run=False,
            )
        )
        assert live["status"] == "ok", live
        assert live["applied"] is True
        assert live["wirelength_after_mm"] < live["wirelength_before_mm"], live
        assert live["tps_relocated"] == 1, live
        _close_all_headless()

        # Re-open fresh HeadlessBoard from disk to verify persisted geometry!
        from kipy.util.units import to_mm

        reopened = HeadlessBoard(pcb)
        try:
            fps = {fp.reference_field.text.value: fp for fp in reopened.get_footprints() if fp.reference_field}
            f1_rot = float(fps["F1"].orientation.degrees) % 360.0
            assert abs(f1_rot - 180.0) < 1.0, f"Expected F1 rotated to 180 deg on disk, got {f1_rot}"
            tp_x = to_mm(fps["TP1"].position.x)
            tp_y = to_mm(fps["TP1"].position.y)
            assert math.hypot(tp_x - 22.0, tp_y - 19.0) >= 0.8, f"Expected TP1 moved out of corridor, still at ({tp_x}, {tp_y})"
            # Locked J1 and D9 must remain untouched
            assert abs(to_mm(fps["J1"].position.x) - 10.0) < 1e-3
            assert abs(to_mm(fps["D9"].position.x) - 26.0) < 1e-3
        finally:
            reopened.close()
    finally:
        _close_all_headless()


@pytest.mark.skipif(not has_kicad_pcbnew(), reason="KiCad pcbnew not installed on this host")
def test_6_anchor_ref_auto_gathers_one_hop_neighbors_and_nearby_tp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Passing anchor_ref='U9' with refs=None auto-gathers 1-hop signal passives, nearby decap, and TP."""
    pcb = tmp_path / "anchor_auto.kicad_pcb"
    pcb.write_text(
        """(kicad_pcb
\t(version 20241229)
\t(generator "pcbnew")
\t(layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user) (46 "F.CrtYd" user) (37 "F.SilkS" user))
\t(net 0 "")
\t(net 1 "GND")
\t(net 2 "SCL")
\t(net 3 "SDA")
\t(net 4 "+3.3V")
\t(gr_rect (start 0 0) (end 80 80) (stroke (width 0.1) (type solid)) (fill none) (layer "Edge.Cuts"))
\t(footprint "Sensor:U9" (layer "F.Cu") (at 40 40 0) (locked yes)
\t\t(property "Reference" "U9" (at 0 -3 0) (layer "F.SilkS"))
\t\t(property "Value" "SHT40" (at 0 3 0) (layer "F.Fab"))
\t\t(fp_rect (start -1.5 -2.0) (end 1.5 2.0) (stroke (width 0.05) (type solid)) (fill none) (layer "F.CrtYd"))
\t\t(pad "1" smd rect (at -1.0 -1.5) (size 0.8 0.8) (layers "F.Cu") (net 2 "SCL"))
\t\t(pad "2" smd rect (at 1.0 -1.5) (size 0.8 0.8) (layers "F.Cu") (net 3 "SDA"))
\t\t(pad "3" smd rect (at -1.0 1.5) (size 0.8 0.8) (layers "F.Cu") (net 4 "+3.3V"))
\t\t(pad "4" smd rect (at 1.0 1.5) (size 0.8 0.8) (layers "F.Cu") (net 1 "GND"))
\t)
\t(footprint "Resistor_SMD:R_0603" (layer "F.Cu") (at 42.0 34.5 0)
\t\t(property "Reference" "R20" (at 0 -2 0) (layer "F.SilkS"))
\t\t(property "Value" "4.7k" (at 0 2 0) (layer "F.Fab"))
\t\t(fp_rect (start -0.7 -1.3) (end 0.7 1.3) (stroke (width 0.05) (type solid)) (fill none) (layer "F.CrtYd"))
\t\t(pad "1" smd rect (at 0 -0.9) (size 0.8 0.8) (layers "F.Cu") (net 2 "SCL"))
\t\t(pad "2" smd rect (at 0 0.9) (size 0.8 0.8) (layers "F.Cu") (net 4 "+3.3V"))
\t)
\t(footprint "Resistor_SMD:R_0603" (layer "F.Cu") (at 38.0 34.5 0)
\t\t(property "Reference" "R21" (at 0 -2 0) (layer "F.SilkS"))
\t\t(property "Value" "4.7k" (at 0 2 0) (layer "F.Fab"))
\t\t(fp_rect (start -0.7 -1.3) (end 0.7 1.3) (stroke (width 0.05) (type solid)) (fill none) (layer "F.CrtYd"))
\t\t(pad "1" smd rect (at 0 -0.9) (size 0.8 0.8) (layers "F.Cu") (net 3 "SDA"))
\t\t(pad "2" smd rect (at 0 0.9) (size 0.8 0.8) (layers "F.Cu") (net 4 "+3.3V"))
\t)
\t(footprint "TestPoint:TestPoint_Pad_D1.5mm" (layer "F.Cu") (at 40.0 36.8 0)
\t\t(property "Reference" "TP1" (at 0 -1.5 0) (layer "F.SilkS"))
\t\t(property "Value" "TP_3V3" (at 0 1.5 0) (layer "F.Fab"))
\t\t(fp_rect (start -0.8 -0.8) (end 0.8 0.8) (stroke (width 0.05) (type solid)) (fill none) (layer "F.CrtYd"))
\t\t(pad "1" smd circle (at 0 0) (size 1.5 1.5) (layers "F.Cu") (net 4 "+3.3V"))
\t)
)
""",
        encoding="utf-8",
    )

    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb))
    try:
        _close_all_headless()
        res = json.loads(
            optimize_cluster_layout(
                refs=None,
                anchor_ref="U9",
                allow_translate=True,
                move_test_points_to_perimeter=True,
                dry_run=False,
            )
        )
        assert res["status"] == "ok", res
        assert {"R20", "R21", "TP1"}.issubset(set(res["cluster_refs"])), res
        assert "U9" not in res["cluster_refs"]
        assert res["crossings_after"] < res["crossings_before"], res
        assert res["crossings_after"] == 0, res
        assert res["applied"] is True
    finally:
        _close_all_headless()

