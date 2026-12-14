"""Tests for Upgrade #6: Automatic Split Power-Plane Synthesis (`tools/split_plane.py`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

from tools.split_plane import (
    _is_power_rail_name,
    compute_split_plane_polygons,
    detect_power_rails,
    split_power_plane,
)


# ---------------------------------------------------------------------------
# Pure-Python geometry solver tests (zero KiCad dependency)
# ---------------------------------------------------------------------------


def test_three_rail_split_100x80_board():
    """Test 1: 3-rail split (+12V, +5V, +3.3V) on 100x80mm board -> 3 non-overlapping zones,
    100% pad coverage, min_inter_rail_gap_mm >= 0.38mm, zero overlap, exact outer inset."""
    board_poly = box(0.0, 0.0, 100.0, 80.0)
    rail_points = {
        "+12V": [(12.0, 15.0), (18.0, 40.0), (15.0, 65.0), (25.0, 30.0)],
        "+5V": [(48.0, 15.0), (52.0, 40.0), (47.0, 68.0), (55.0, 55.0)],
        "+3.3V": [(82.0, 18.0), (88.0, 42.0), (84.0, 66.0), (78.0, 50.0)],
    }

    res = compute_split_plane_polygons(
        board_poly=board_poly,
        rail_points=rail_points,
        split_gap_mm=0.4,
        edge_clearance_mm=0.3,
    )

    polys_by_rail = res["polygons_by_rail"]
    assert set(polys_by_rail.keys()) == {"+12V", "+5V", "+3.3V"}
    for rail in ("+12V", "+5V", "+3.3V"):
        assert len(polys_by_rail[rail]) == 1, f"Expected 1 contiguous polygon for {rail}"
        assert res["area_mm2_by_rail"][rail] > 1500.0
        assert res["coverage_pct_by_rail"][rail] == 100.0
        assert res["pads_missed_by_rail"][rail] == 0

    assert res["disconnected_rails"] == []
    assert res["overlap_area_mm2"] == 0.0
    assert res["min_inter_rail_gap_mm"] is not None
    assert res["min_inter_rail_gap_mm"] >= 0.38

    # Verify outer border preserves exact edge_clearance_mm = 0.3 mm (not double-eroded!)
    all_copper = unary_union([p for ps in polys_by_rail.values() for p in ps])
    minx, miny, maxx, maxy = all_copper.bounds
    assert abs(minx - 0.3) < 0.02
    assert abs(miny - 0.3) < 0.02
    assert abs(maxx - 99.7) < 0.02
    assert abs(maxy - 79.7) < 0.02

    # Explicitly cross-check pairwise polygon geometry
    rails = list(polys_by_rail.keys())
    for i in range(len(rails)):
        for j in range(i + 1, len(rails)):
            p1 = polys_by_rail[rails[i]][0]
            p2 = polys_by_rail[rails[j]][0]
            assert p1.intersection(p2).area == 0.0
            assert p1.distance(p2) >= 0.38


def test_single_rail_and_collinear_edge_cases():
    """Test 2: Single-rail (1 pt and multi-pt), 2-rail collinear, and 50+ point dense boards."""
    board_poly = box(0.0, 0.0, 100.0, 80.0)

    # 2a. Single rail with 1 point -> whole inset board polygon
    res_single_1 = compute_split_plane_polygons(
        board_poly=board_poly,
        rail_points={"+3.3V": [(50.0, 40.0)]},
        edge_clearance_mm=0.3,
    )
    assert len(res_single_1["polygons_by_rail"]["+3.3V"]) == 1
    expected_area = (100.0 - 0.6) * (80.0 - 0.6)
    assert abs(res_single_1["area_mm2_by_rail"]["+3.3V"] - expected_area) < 0.5
    assert res_single_1["min_inter_rail_gap_mm"] is None
    assert res_single_1["coverage_pct_by_rail"]["+3.3V"] == 100.0

    # 2b. Single rail with multiple points
    res_single_multi = compute_split_plane_polygons(
        board_poly=board_poly,
        rail_points={"+5V": [(10.0, 10.0), (90.0, 70.0), (50.0, 40.0)]},
        edge_clearance_mm=0.5,
    )
    assert len(res_single_multi["polygons_by_rail"]["+5V"]) == 1
    assert abs(res_single_multi["area_mm2_by_rail"]["+5V"] - (99.0 * 79.0)) < 0.5

    # 2c. 2-rail strictly collinear (only 2 points total)
    res_2col = compute_split_plane_polygons(
        board_poly=board_poly,
        rail_points={"+5V": [(25.0, 40.0)], "+3.3V": [(75.0, 40.0)]},
        split_gap_mm=0.4,
        edge_clearance_mm=0.3,
    )
    assert len(res_2col["polygons_by_rail"]["+5V"]) == 1
    assert len(res_2col["polygons_by_rail"]["+3.3V"]) == 1
    assert res_2col["overlap_area_mm2"] == 0.0
    assert res_2col["min_inter_rail_gap_mm"] is not None
    assert res_2col["min_inter_rail_gap_mm"] >= 0.38
    assert res_2col["coverage_pct_by_rail"]["+5V"] == 100.0
    assert res_2col["coverage_pct_by_rail"]["+3.3V"] == 100.0

    # 2d. 3-rail all collinear on y=40 (with near-duplicate <0.05mm seeds)
    res_3col = compute_split_plane_polygons(
        board_poly=board_poly,
        rail_points={
            "+12V": [(15.0, 40.0), (15.01, 40.01), (25.0, 40.0)],
            "+5V": [(50.0, 40.0), (55.0, 40.0)],
            "+3.3V": [(80.0, 40.0), (85.0, 40.0)],
        },
        split_gap_mm=0.5,
        edge_clearance_mm=0.3,
    )
    assert res_3col["overlap_area_mm2"] == 0.0
    assert res_3col["min_inter_rail_gap_mm"] is not None
    assert res_3col["min_inter_rail_gap_mm"] >= 0.48
    for r in ("+12V", "+5V", "+3.3V"):
        assert res_3col["coverage_pct_by_rail"][r] == 100.0

    # 2e. Dense 60-point board across 4 quadrant rails
    quad_rails = {
        "+24V": [(10.0 + (i % 5) * 6.0, 10.0 + (i // 5) * 8.0) for i in range(15)],
        "+12V": [(60.0 + (i % 5) * 6.0, 10.0 + (i // 5) * 8.0) for i in range(15)],
        "+5V": [(10.0 + (i % 5) * 6.0, 50.0 + (i // 5) * 8.0) for i in range(15)],
        "+3.3V": [(60.0 + (i % 5) * 6.0, 50.0 + (i // 5) * 8.0) for i in range(15)],
    }
    res_dense = compute_split_plane_polygons(
        board_poly=board_poly,
        rail_points=quad_rails,
        split_gap_mm=0.4,
        edge_clearance_mm=0.3,
    )
    assert res_dense["overlap_area_mm2"] == 0.0
    assert res_dense["min_inter_rail_gap_mm"] is not None
    assert res_dense["min_inter_rail_gap_mm"] >= 0.38
    for r in quad_rails:
        assert res_dense["coverage_pct_by_rail"][r] == 100.0


def test_keepout_subtraction_zero_intrusion():
    """Test 3: Keepout subtraction (RF antenna keepout + interior slot) -> zero copper intrusion."""
    board_poly = box(0.0, 0.0, 100.0, 80.0)
    rf_keepout = box(75.0, 0.0, 100.0, 22.0)        # Top-right RF antenna keepout
    interior_cutout = box(42.0, 32.0, 58.0, 48.0)   # Central mechanical cutout

    rail_points = {
        "+12V": [(15.0, 20.0), (20.0, 60.0)],
        "+5V": [(50.0, 15.0), (50.0, 65.0)],
        "+3.3V": [(85.0, 45.0), (85.0, 65.0)],
    }

    res = compute_split_plane_polygons(
        board_poly=board_poly,
        rail_points=rail_points,
        keepout_polys=[rf_keepout, interior_cutout],
        split_gap_mm=0.4,
        edge_clearance_mm=0.3,
    )

    assert res["overlap_area_mm2"] == 0.0
    assert res["min_inter_rail_gap_mm"] is not None
    assert res["min_inter_rail_gap_mm"] >= 0.38

    for rail, polys in res["polygons_by_rail"].items():
        assert len(polys) >= 1
        for poly in polys:
            assert poly.intersection(rf_keepout).area == 0.0, f"{rail} intruded into RF keepout"
            assert poly.intersection(interior_cutout).area == 0.0, f"{rail} intruded into interior cutout"
            assert poly.distance(rf_keepout) >= 0.28, f"{rail} violated RF keepout clearance"
            assert poly.distance(interior_cutout) >= 0.28, f"{rail} violated cutout clearance"

    # Also verify single-rail with interior hole produces zero keepout intrusion
    res_single_hole = compute_split_plane_polygons(
        board_poly=board_poly,
        rail_points={"+3.3V": [(15.0, 15.0), (85.0, 65.0)]},
        keepout_polys=[interior_cutout],
        edge_clearance_mm=0.3,
    )
    p = res_single_hole["polygons_by_rail"]["+3.3V"][0]
    assert p.intersection(interior_cutout).area == 0.0
    assert len(p.interiors) == 1
    assert p.distance(interior_cutout) >= 0.28


def test_disconnected_rail_detection_and_bridge_hint():
    """Test 4: +3.3V pads on left & right separated by +5V band in middle -> reports disconnected_rails
    with bridge corridor hint while covering 100% of pads."""
    board_poly = box(0.0, 0.0, 100.0, 60.0)
    rail_points = {
        "+3.3V": [(12.0, 15.0), (12.0, 45.0), (88.0, 15.0), (88.0, 45.0)],
        "+5V": [(50.0, 10.0), (50.0, 30.0), (50.0, 50.0)],
    }

    res = compute_split_plane_polygons(
        board_poly=board_poly,
        rail_points=rail_points,
        split_gap_mm=0.4,
        edge_clearance_mm=0.3,
    )

    assert len(res["polygons_by_rail"]["+3.3V"]) == 2
    assert len(res["polygons_by_rail"]["+5V"]) == 1
    assert res["coverage_pct_by_rail"]["+3.3V"] == 100.0
    assert res["coverage_pct_by_rail"]["+5V"] == 100.0
    assert res["overlap_area_mm2"] == 0.0
    assert res["min_inter_rail_gap_mm"] is not None
    assert res["min_inter_rail_gap_mm"] >= 0.38

    disc = res["disconnected_rails"]
    assert len(disc) == 1
    entry = disc[0]
    assert entry["rail"] == "+3.3V"
    assert entry["island_count"] == 2
    assert len(entry["bridge_hints"]) == 1
    hint = entry["bridge_hints"][0]
    assert hint["length_mm"] > 20.0
    assert "+5V" in hint["crosses_rails"]
    assert any("disconnected" in w.lower() and "+3.3v" in w.lower() for w in res["warnings"])


def test_power_rail_name_classifier():
    """Verify auto-rail name classification accepts power rails and excludes GND & signal nets."""
    for positive in (
        "+3.3V", "+5V", "+12V", "+24V", "-5V", "-12V",
        "3V3", "5V", "12V", "VCC", "VDD", "VBUS", "VBAT",
        "AVDD", "DVDD", "VIN", "VSYS", "/Power/+3.3V", "+3V3_MCU",
    ):
        assert _is_power_rail_name(positive, exclude_gnd=True), f"Expected power rail: {positive}"

    for negative in (
        "GND", "AGND", "DGND", "PGND", "VSS", "EARTH", "/GND", "GND_PWR",
        "SDA", "SCL", "TX", "RX", "VBUS_DET", "5V_SENSE", "EN_3V3",
        "SW_5V", "Unconnected-(U1-Pad3)", "Net-(R1-Pad1)",
    ):
        assert not _is_power_rail_name(negative, exclude_gnd=True), f"Should NOT be power rail: {negative}"

    # When exclude_gnd=False, GND itself isn't matched by voltage/named supply regex unless explicitly checked;
    # primary requirement is exclude_gnd=True rejects all ground nets.
    assert not _is_power_rail_name("GND", exclude_gnd=True)


# ---------------------------------------------------------------------------
# End-to-end HeadlessBoard tests (4-layer synthesis + 2-layer error guard)
# ---------------------------------------------------------------------------


def _build_synthetic_4layer_pcb(path: Path) -> None:
    """Create a synthetic 4-layer KiCad PCB with +12V, +5V, +3.3V, GND, signal nets,
    an RF keepout on In2.Cu, and an old pour zone on In2.Cu to test replacement."""
    path.write_text(
        """(kicad_pcb
\t(version 20241229)
\t(generator "pcbnew")
\t(layers
\t\t(0 "F.Cu" signal)
\t\t(1 "In1.Cu" power)
\t\t(2 "In2.Cu" power)
\t\t(31 "B.Cu" signal)
\t\t(44 "Edge.Cuts" user)
\t)
\t(net 0 "")
\t(net 1 "GND")
\t(net 2 "+12V")
\t(net 3 "+5V")
\t(net 4 "+3.3V")
\t(net 5 "I2C_SDA")
\t(net 6 "VBUS_DET")
\t(gr_rect (start 0 0) (end 100 80) (stroke (width 0.15) (type solid)) (fill none) (layer "Edge.Cuts"))
\t(footprint "Test:R1" (layer "F.Cu") (at 15 20)
\t\t(property "Reference" "R1" (at 0 0 0) (layer "F.SilkS"))
\t\t(pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 2 "+12V"))
\t\t(pad "2" smd rect (at 2 0) (size 0.8 0.8) (layers "F.Cu") (net 1 "GND"))
\t)
\t(footprint "Test:R2" (layer "F.Cu") (at 18 60)
\t\t(property "Reference" "R2" (at 0 0 0) (layer "F.SilkS"))
\t\t(pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 2 "+12V"))
\t\t(pad "2" smd rect (at 2 0) (size 0.8 0.8) (layers "F.Cu") (net 1 "GND"))
\t)
\t(footprint "Test:U1" (layer "F.Cu") (at 50 25)
\t\t(property "Reference" "U1" (at 0 0 0) (layer "F.SilkS"))
\t\t(pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 3 "+5V"))
\t\t(pad "2" smd rect (at 0 30) (size 0.8 0.8) (layers "F.Cu") (net 3 "+5V"))
\t\t(pad "3" smd rect (at 2 0) (size 0.8 0.8) (layers "F.Cu") (net 5 "I2C_SDA"))
\t\t(pad "4" smd rect (at 2 30) (size 0.8 0.8) (layers "F.Cu") (net 6 "VBUS_DET"))
\t)
\t(footprint "Test:U2" (layer "F.Cu") (at 84 45)
\t\t(property "Reference" "U2" (at 0 0 0) (layer "F.SilkS"))
\t\t(pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 4 "+3.3V"))
\t\t(pad "2" smd rect (at 0 20) (size 0.8 0.8) (layers "F.Cu") (net 4 "+3.3V"))
\t\t(pad "3" smd rect (at 2 0) (size 0.8 0.8) (layers "F.Cu") (net 5 "I2C_SDA"))
\t\t(pad "4" smd rect (at 2 20) (size 0.8 0.8) (layers "F.Cu") (net 6 "VBUS_DET"))
\t)
\t(zone (net 0) (net_name "") (layers "F.Cu" "In1.Cu" "In2.Cu" "B.Cu") (name "RF_Keepout")
\t\t(keepout (tracks not_allowed) (vias not_allowed) (pads not_allowed) (copperpour not_allowed) (footprints allowed))
\t\t(polygon (pts (xy 78 0) (xy 100 0) (xy 100 18) (xy 78 18)))
\t)
\t(zone (net 3) (net_name "+5V") (layer "In2.Cu") (name "Old_In2_Pour")
\t\t(polygon (pts (xy 1 1) (xy 99 1) (xy 99 79) (xy 1 79)))
\t)
)
""",
        encoding="utf-8",
    )


def test_split_power_plane_4layer_headless_e2e(tmp_path: Path, monkeypatch):
    """Test 5a: End-to-end HeadlessBoard test on synthetic 4-layer PCB."""
    pcb = tmp_path / "four_layer.kicad_pcb"
    _build_synthetic_4layer_pcb(pcb)
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb))

    from tools.headless_board import get_headless_board

    board = get_headless_board(pcb)
    detected = detect_power_rails(board, exclude_gnd=True)
    assert set(detected) == {"+12V", "+5V", "+3.3V"}
    assert "GND" not in detected
    assert "I2C_SDA" not in detected
    assert "VBUS_DET" not in detected

    # Dry run first: plans 3 zones, touches nothing on board
    dry = json.loads(
        split_power_plane(
            layer="In2.Cu",
            rail_nets=None,
            split_gap_mm=0.4,
            edge_clearance_mm=0.3,
            refill_zones=False,
            dry_run=True,
        )
    )
    assert dry["status"] == "ok"
    assert dry["dry_run"] is True
    assert dry["zones_created"] == 0
    assert dry["zones_planned"] == 3
    assert set(dry["rails"]) == {"+12V", "+5V", "+3.3V"}
    assert dry["keepouts_subtracted"] == 1
    assert dry["min_inter_rail_gap_mm"] is not None
    assert dry["min_inter_rail_gap_mm"] >= 0.38

    # Live run: replaces old In2.Cu zone, preserves RF_Keepout, creates 3 split zones
    res = json.loads(
        split_power_plane(
            layer="In2.Cu",
            rail_nets=None,
            split_gap_mm=0.4,
            edge_clearance_mm=0.3,
            clearance_mm=0.25,
            replace_existing_on_layer=True,
            refill_zones=False,
            dry_run=False,
        )
    )
    assert res["status"] == "ok"
    assert res["layer"] == "In2.Cu"
    assert res["zones_created"] == 3
    assert res["zones_replaced"] == 1
    assert set(res["rails"]) == {"+12V", "+5V", "+3.3V"}
    assert res["overlap_area_mm2"] == 0.0
    assert res["min_inter_rail_gap_mm"] is not None
    assert res["min_inter_rail_gap_mm"] >= 0.38
    assert res["disconnected_rails"] == []
    for r in ("+12V", "+5V", "+3.3V"):
        assert res["coverage_pct_by_rail"][r] == 100.0
        assert res["area_mm2_by_rail"][r] > 1000.0

    # Inspect real KiCad zones persisted on the HeadlessBoard
    zones = board.get_zones()
    copper_in2 = [
        z for z in zones
        if z.net and z.net.name and any(board.get_layer_name(int(l)) == "In2.Cu" for l in z.layers)
    ]
    keepouts = [z for z in zones if not (z.net and z.net.name)]
    assert len(copper_in2) == 3
    assert {z.net.name for z in copper_in2} == {"+12V", "+5V", "+3.3V"}
    assert len(keepouts) == 1  # RF_Keepout preserved!

    # Re-run with refill_zones=True and verify KiCad's real zone filler fills all 3 rails on In2.Cu
    refilled = json.loads(
        split_power_plane(
            layer="In2.Cu",
            rail_nets=["+12V", "+5V", "+3.3V"],
            split_gap_mm=0.4,
            edge_clearance_mm=0.3,
            clearance_mm=0.25,
            replace_existing_on_layer=True,
            refill_zones=True,
            dry_run=False,
        )
    )
    assert refilled["status"] == "ok"
    assert refilled["refilled"] is True
    assert refilled["zones_replaced"] == 3
    assert refilled["zones_created"] == 3


def test_l_shaped_board_and_rounded_edge_cuts():
    """Verify non-rectangular L-shaped board outlines and gr_line + gr_arc rounded outlines."""
    # L-shaped board polygon
    l_board = Polygon([(0, 0), (100, 0), (100, 40), (50, 40), (50, 80), (0, 80)])
    res = compute_split_plane_polygons(
        board_poly=l_board,
        rail_points={
            "+12V": [(20.0, 60.0), (25.0, 55.0)],
            "+5V": [(25.0, 20.0), (40.0, 20.0)],
            "+3.3V": [(80.0, 20.0), (85.0, 25.0)],
        },
        split_gap_mm=0.4,
        edge_clearance_mm=0.3,
    )
    assert res["overlap_area_mm2"] == 0.0
    assert res["min_inter_rail_gap_mm"] is not None
    assert res["min_inter_rail_gap_mm"] >= 0.38
    cutout_notch = box(50.0, 40.0, 100.0, 80.0)
    for rail, polys in res["polygons_by_rail"].items():
        assert res["coverage_pct_by_rail"][rail] == 100.0
        for p in polys:
            assert p.intersection(cutout_notch).area == 0.0
            assert p.distance(cutout_notch) >= 0.28

    # Rounded Edge.Cuts S-expr extraction (4 lines + 4 arcs + interior cutout)
    from tools.split_plane import _extract_board_outline_and_keepouts

    r = 4.0
    k = r * (1.0 - math.sqrt(0.5))
    pcb_text = f"""(kicad_pcb
\t(gr_line (start {r} 0) (end {100 - r} 0) (layer "Edge.Cuts"))
\t(gr_line (start 100 {r}) (end 100 {80 - r}) (layer "Edge.Cuts"))
\t(gr_line (start {100 - r} 80) (end {r} 80) (layer "Edge.Cuts"))
\t(gr_line (start 0 {80 - r}) (end 0 {r}) (layer "Edge.Cuts"))
\t(gr_arc (start 0 {r}) (mid {k:.4f} {k:.4f}) (end {r} 0) (layer "Edge.Cuts"))
\t(gr_arc (start {100 - r} 0) (mid {100 - k:.4f} {k:.4f}) (end 100 {r}) (layer "Edge.Cuts"))
\t(gr_arc (start 100 {80 - r}) (mid {100 - k:.4f} {80 - k:.4f}) (end {100 - r} 80) (layer "Edge.Cuts"))
\t(gr_arc (start {r} 80) (mid {k:.4f} {80 - k:.4f}) (end 0 {80 - r}) (layer "Edge.Cuts"))
\t(gr_circle (center 50 40) (end 55 40) (layer "Edge.Cuts"))
)"""
    outline, keepouts = _extract_board_outline_and_keepouts(None, "In2.Cu", pcb_text)
    expected_rounded_area = 100.0 * 80.0 - (4.0 - math.pi) * (r * r)
    assert abs(outline.area - expected_rounded_area) < 1.0
    assert len(keepouts) == 1
    assert abs(keepouts[0].area - math.pi * 25.0) < 1.0


def test_split_power_plane_2layer_in2_returns_clean_error(tmp_path: Path, monkeypatch):
    """Test 5b: Calling split_power_plane(layer='In2.Cu') on a 2-layer board returns a clean structured error."""
    pcb = tmp_path / "two_layer.kicad_pcb"
    pcb.write_text(
        """(kicad_pcb
\t(version 20241229)
\t(layers
\t\t(0 "F.Cu" signal)
\t\t(31 "B.Cu" signal)
\t\t(44 "Edge.Cuts" user)
\t)
\t(net 0 "")
\t(net 1 "+5V")
\t(net 2 "+3.3V")
\t(gr_rect (start 0 0) (end 60 40) (stroke (width 0.15) (type solid)) (fill none) (layer "Edge.Cuts"))
\t(footprint "Test:R1" (layer "F.Cu") (at 15 20)
\t\t(property "Reference" "R1" (at 0 0 0) (layer "F.SilkS"))
\t\t(pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 1 "+5V"))
\t\t(pad "2" smd rect (at 30 0) (size 0.8 0.8) (layers "F.Cu") (net 2 "+3.3V"))
\t)
)
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb))

    res = json.loads(split_power_plane(layer="In2.Cu", refill_zones=False))
    assert res["status"] == "error"
    assert res["copper_layer_count"] == 2
    assert res["available_copper_layers"] == ["F.Cu", "B.Cu"]
    assert "In2.Cu" in res["error"]
    assert "4+ layers" in res["error"] or "F.Cu" in res["error"]
