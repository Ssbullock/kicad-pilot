"""Regression tests: pour-island stitching uses real fill polygons, and stitch_gnd_vias keeps one via per island and skips THT bodies."""

from __future__ import annotations

import json
from pathlib import Path

from tools.zones_and_3d import find_unstitched_islands, pick_island_via_site, stitch_gnd_vias


def _sq(x0: float, y0: float, x1: float, y1: float) -> dict:
    return {"bbox_mm": [x0, y0, x1, y1], "pts": [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], "area_mm2": (x1 - x0) * (y1 - y0)}


def test_find_unstitched_islands_joins_by_vias_and_pads():
    f_main, f_small, b_main = _sq(0, 0, 20, 10), _sq(30, 0, 34, 4), _sq(0, 0, 40, 10)
    fills = {"F.Cu": [f_main, f_small], "B.Cu": [b_main]}

    stray, main = find_unstitched_islands(fills, [(5.0, 5.0, 0.3)])
    assert stray == [("F.Cu", f_small)]
    assert {id(i) for _l, i in main} == {id(f_main), id(b_main)}

    # A THT pad sitting in the small island's thermal-relief hole still joins it (probe ring)
    hole_pad = _sq(30, 0, 34, 4)
    hole_pad["pts"] = [(30, 0), (34, 0), (34, 4), (30, 4), (30, 0), (31.5, 1.5), (31.5, 2.5), (32.5, 2.5), (32.5, 1.5), (31.5, 1.5)]
    stray2, _ = find_unstitched_islands({"F.Cu": [f_main, hole_pad], "B.Cu": [b_main]}, [(5.0, 5.0, 0.3), (32.0, 2.0, 0.4)])
    assert stray2 == []


def test_pick_island_via_site_stays_inside_both_fills():
    island = _sq(30, 0, 34, 4)
    site = pick_island_via_site(island, [_sq(0, 0, 40, 10)], lambda x, y: x >= 32.5, 0.3)
    assert site is not None
    x, y = site
    assert 32.5 <= x <= 34 - 0.3 and 0.3 <= y <= 4 - 0.3
    # No other-layer fill under the island -> no site (never a dangling via)
    assert pick_island_via_site(island, [_sq(0, 0, 20, 10)], lambda x, y: True, 0.3) is None


def test_stitch_gnd_vias_one_per_island_and_skips_tht_body(tmp_path: Path, monkeypatch):
    pcb = tmp_path / "isl.kicad_pcb"
    pcb.write_text(
        """(kicad_pcb
\t(version 20241229)
\t(generator "pcbnew")
\t(layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user) (46 "F.CrtYd" user))
\t(net 0 "")
\t(net 1 "GND")
\t(gr_rect (start 100 100) (end 140 120) (stroke (width 0.1) (type solid)) (fill none) (layer "Edge.Cuts"))
\t(footprint "Test:TB" (layer "F.Cu") (at 110 110)
\t\t(property "Reference" "J1" (at 0 -7 0) (layer "F.SilkS"))
\t\t(fp_rect (start -6 -6) (end 6 6) (stroke (width 0.05) (type solid)) (fill none) (layer "F.CrtYd"))
\t\t(pad "1" thru_hole circle (at 0 0) (size 2 2) (drill 1) (layers "*.Cu") (net 1 "GND"))
\t)
\t(zone (net 1) (net_name "GND") (layer "F.Cu") (hatch edge 0.5) (connect_pads (clearance 0.3)) (min_thickness 0.25)
\t\t(fill yes (thermal_gap 0.5) (thermal_bridge_width 0.5))
\t\t(polygon (pts (xy 100.5 100.5) (xy 139.5 100.5) (xy 139.5 119.5) (xy 100.5 119.5)))
\t\t(filled_polygon (layer "F.Cu") (pts (xy 100.5 100.5) (xy 125 100.5) (xy 125 119.5) (xy 100.5 119.5)))
\t\t(filled_polygon (layer "F.Cu") (pts (xy 132 112) (xy 135.5 112) (xy 135.5 115.5) (xy 132 115.5)))
\t)
\t(zone (net 1) (net_name "GND") (layer "B.Cu") (hatch edge 0.5) (connect_pads (clearance 0.3)) (min_thickness 0.25)
\t\t(fill yes (thermal_gap 0.5) (thermal_bridge_width 0.5))
\t\t(polygon (pts (xy 100.5 100.5) (xy 139.5 100.5) (xy 139.5 119.5) (xy 100.5 119.5)))
\t\t(filled_polygon (layer "B.Cu") (pts (xy 100.5 100.5) (xy 139.5 100.5) (xy 139.5 119.5) (xy 100.5 119.5)))
\t)
)
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb))
    res = json.loads(stitch_gnd_vias(refill_zones=False))
    assert res["status"] == "ok", res

    from kipy.util.units import to_mm
    from tools.headless_board import HeadlessBoard

    pts = [(to_mm(v.position.x), to_mm(v.position.y)) for v in HeadlessBoard(pcb).get_vias()]
    # The 6 mm grid misses the small F.Cu island (132..135.5 x 112..115.5); it must still get a via
    assert any(132 <= x <= 135.5 and 112 <= y <= 115.5 for x, y in pts), pts
    # No via under the through-hole part body (courtyard 104..116)
    assert not any(103.5 <= x <= 116.5 and 103.5 <= y <= 116.5 for x, y in pts), pts
