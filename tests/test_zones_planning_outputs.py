"""Tests for no-via-in-pad / no-via-under-part exclusion, batch netclasses, plan-dir caching, routing-order
guidance, compact get_board_plan and compact run_live_drc outputs."""

from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.routing_and_rules import (  # noqa: E402
    find_duplicate_netclasses,
    match_existing_netclass,
    via_site_exclusion_reason,
)
from tools.zones_and_3d import collect_via_exclusions, extract_footprint_courtyards  # noqa: E402

# ---------------------------------------------------------------------------
# Synthetic board shared by headless tests
# ---------------------------------------------------------------------------

SYNTH_PCB = """(kicad_pcb
\t(version 20241229)
\t(layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user) (31 "F.CrtYd" user))
\t(net 0 "")
\t(net 1 "GND")
\t(net 2 "SIG_A")
\t(gr_rect (start 100 100) (end 120 120) (stroke (width 0.1) (type solid)) (fill none) (layer "Edge.Cuts"))
\t(footprint "Test:QFN" (layer "F.Cu") (at 110 110)
\t\t(property "Reference" "U1" (at 0 -3.5 0) (layer "F.SilkS"))
\t\t(fp_rect (start -2.5 -2.5) (end 2.5 2.5) (stroke (width 0.05) (type solid)) (fill no) (layer "F.CrtYd"))
\t\t(pad "1" smd rect (at -2 0) (size 0.8 0.4) (layers "F.Cu") (net 1 "GND"))
\t\t(pad "2" smd rect (at 2 0) (size 0.8 0.4) (layers "F.Cu") (net 2 "SIG_A"))
\t)
\t(footprint "Test:C0603" (layer "F.Cu") (at 104 104)
\t\t(property "Reference" "C1" (at 0 -1.5 0) (layer "F.SilkS"))
\t\t(fp_rect (start -1.48 -0.73) (end 1.48 0.73) (stroke (width 0.05) (type solid)) (fill no) (layer "F.CrtYd"))
\t\t(pad "1" smd rect (at -0.825 0) (size 0.8 0.95) (layers "F.Cu") (net 1 "GND"))
\t\t(pad "2" smd rect (at 0.825 0) (size 0.8 0.95) (layers "F.Cu") (net 2 "SIG_A"))
\t)
)
"""

U1_CRTYD = (107.5, 107.5, 112.5, 112.5)
C1_CRTYD = (102.52, 103.27, 105.48, 104.73)
SMD_PADS = [  # (cx, cy, hx, hy)
    (108.0, 110.0, 0.4, 0.2),
    (112.0, 110.0, 0.4, 0.2),
    (103.175, 104.0, 0.4, 0.475),
    (104.825, 104.0, 0.4, 0.475),
]


def _write_synth(tmp_path: Path, name: str) -> Path:
    p = tmp_path / name
    p.write_text(SYNTH_PCB, encoding="utf-8")
    return p


def _in_box(x: float, y: float, box: tuple[float, float, float, float], pad: float = 0.0) -> bool:
    return box[0] - pad < x < box[2] + pad and box[1] - pad < y < box[3] + pad


def _headless_or_skip():
    try:
        from tools.headless_board import _close_all_headless  # noqa: F401
        from tools.headless_board import _find_kicad_python
    except Exception:
        pytest.skip("headless board support unavailable")
    kp = _find_kicad_python()
    if not kp or not Path(kp).exists():
        pytest.skip("KiCad python not found")


# ---------------------------------------------------------------------------
# A) shared exclusion helper
# ---------------------------------------------------------------------------


def test_via_site_exclusion_rejects_same_net_via_in_pad_and_under_part() -> None:
    pads = [(10.0, 10.0, 0.5, 0.3, 0.0, "C19.2")]
    cys = [{"ref": "U3", "bbox": [20.0, 20.0, 25.0, 25.0]}]
    # Directly on the pad -> via-in-pad
    assert via_site_exclusion_reason(10.0, 10.0, 0.3, 0.2, pads, cys) == "via_in_pad:C19.2"
    # Via pad + clearance overlaps the pad edge (0.5 + 0.3 + 0.2 = 1.0 reach) -> still rejected
    assert via_site_exclusion_reason(10.9, 10.0, 0.3, 0.2, pads, cys) == "via_in_pad:C19.2"
    # Far enough away -> OK
    assert via_site_exclusion_reason(11.2, 10.0, 0.3, 0.2, pads, cys) is None
    # Rotated pad: 90 deg turns the long axis vertical
    rpads = [(10.0, 10.0, 1.0, 0.2, 90.0, "R1.1")]
    assert via_site_exclusion_reason(10.0, 11.0, 0.3, 0.1, rpads, None) == "via_in_pad:R1.1"
    assert via_site_exclusion_reason(11.0, 10.0, 0.3, 0.1, rpads, None) is None
    # Under a part body
    assert via_site_exclusion_reason(22.0, 22.0, 0.3, 0.2, pads, cys) == "under_part:U3"
    # Via copper intruding over the courtyard edge
    assert via_site_exclusion_reason(25.2, 22.0, 0.3, 0.2, pads, cys) == "under_part:U3"
    assert via_site_exclusion_reason(25.5, 22.0, 0.3, 0.2, pads, cys) is None
    # allow_under_parts skips courtyards but never via-in-pad
    assert via_site_exclusion_reason(22.0, 22.0, 0.3, 0.2, pads, cys, allow_under_parts=True) is None
    assert via_site_exclusion_reason(10.0, 10.0, 0.3, 0.2, pads, cys, allow_under_parts=True) == "via_in_pad:C19.2"


def test_extract_footprint_courtyards_handles_rotation_and_refs() -> None:
    txt = """(kicad_pcb
\t(footprint "X:Y" (layer "F.Cu") (uuid "a") (at 50 60 90)
\t\t(property "Reference" "U7" (at 0 0 0) (layer "F.SilkS"))
\t\t(fp_line (start 0 -1) (end 4 -1) (stroke (width 0.05) (type solid)) (layer "F.CrtYd"))
\t\t(fp_line (start 4 -1) (end 4 1) (stroke (width 0.05) (type solid)) (layer "F.CrtYd"))
\t\t(fp_line (start 4 1) (end 0 1) (stroke (width 0.05) (type solid)) (layer "F.CrtYd"))
\t\t(fp_line (start 0 1) (end 0 -1) (stroke (width 0.05) (type solid)) (layer "F.CrtYd"))
\t\t(fp_rect (start -9 -9) (end 9 9) (stroke (width 0.1) (type solid)) (layer "F.Fab"))
\t\t(pad "1" smd rect (at 1 0) (size 1 1) (layers "F.Cu"))
\t)
\t(footprint "X:Z" (layer "B.Cu") (at 10 10)
\t\t(fp_text reference "L2" (at 0 0) (layer "B.SilkS"))
\t\t(fp_circle (center 0 0) (end 1.5 0) (stroke (width 0.05) (type solid)) (layer "B.CrtYd"))
\t)
\t(footprint "X:NoCrt" (layer "F.Cu") (at 0 0)
\t\t(property "Reference" "R9" (at 0 0 0) (layer "F.SilkS"))
\t)
)"""
    cys = {c["ref"]: c for c in extract_footprint_courtyards(txt)}
    assert set(cys) == {"U7", "L2"}
    # Local box x:[0,4] y:[-1,1] rotated +90 deg (KiCad: x'=x*cos+y*sin, y'=-x*sin+y*cos) -> x:[-1,1], y:[-4,0]
    x0, y0, x1, y1 = cys["U7"]["bbox"]
    assert (round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3)) == (49.0, 56.0, 51.0, 60.0)
    assert cys["L2"]["layer"] == "B.CrtYd"
    assert cys["L2"]["bbox"] == [8.5, 8.5, 11.5, 11.5]


def test_collect_via_exclusions_smd_only_and_pad_hull_fallback() -> None:
    from kipy.proto.board.board_types_pb2 import PadType

    def _pad(num, x, y, sx, sy, ptype):
        return SimpleNamespace(
            number=num,
            position=SimpleNamespace(x=int(x * 1e6), y=int(y * 1e6)),
            padstack=SimpleNamespace(copper_layers=[SimpleNamespace(size=SimpleNamespace(x=int(sx * 1e6), y=int(sy * 1e6)))]),
            pad_type=ptype,
        )

    def _fp(ref, pads):
        return SimpleNamespace(
            reference_field=SimpleNamespace(text=SimpleNamespace(value=ref)),
            orientation=SimpleNamespace(degrees=0.0),
            definition=SimpleNamespace(pads=pads),
        )

    fps = [
        _fp("U2", [_pad("1", 10, 10, 0.6, 0.3, PadType.PT_SMD), _pad("2", 14, 12, 0.6, 0.3, PadType.PT_SMD)]),
        _fp("J1", [_pad("1", 30, 30, 1.7, 1.7, PadType.PT_PTH)]),
        _fp("R1", [_pad("1", 40, 40, 0.8, 0.9, PadType.PT_SMD)]),
    ]
    smd, cys = collect_via_exclusions(fps, "")
    labels = {p[5] for p in smd}
    assert labels == {"U2.1", "U2.2", "R1.1"}  # PTH J1.1 excluded (drill clearance handled elsewhere)
    hull = {c["ref"]: c for c in cys}
    assert set(hull) == {"U2"}  # only U/Y/X/L get a pad-hull fallback
    bx0, by0, bx1, by1 = hull["U2"]["bbox"]
    assert bx0 < 10 and by0 < 10 and bx1 > 14 and by1 > 12
    # A via in the middle of U2's body is rejected even though no pad is there
    assert via_site_exclusion_reason(12.0, 11.0, 0.3, 0.2, smd, cys) == "under_part:U2"


def test_stitch_gnd_vias_avoids_pads_and_part_bodies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _headless_or_skip()
    from kipy.util.units import to_mm

    from tools.headless_board import HeadlessBoard, _close_all_headless
    from tools.zones_and_3d import stitch_gnd_vias

    pcb = _write_synth(tmp_path, "stitch_body.kicad_pcb")
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb))
    try:
        _close_all_headless()
        res = json.loads(stitch_gnd_vias(grid_pitch_mm=2.0, clearance_mm=0.35, refill_zones=False, max_vias=200))
        assert res["status"] == "ok", res
        assert res["vias_added"] > 0
        assert res["rejected_sites"]["under_part"] > 0
    finally:
        _close_all_headless()
    b = HeadlessBoard(pcb)
    try:
        vias = [(to_mm(v.position.x), to_mm(v.position.y), to_mm(v.diameter) / 2) for v in b.get_vias()]
    finally:
        b.close()
    assert vias
    for vx, vy, vr in vias:
        assert not _in_box(vx, vy, U1_CRTYD, vr), f"via under U1 body at {vx},{vy}"
        assert not _in_box(vx, vy, C1_CRTYD, vr), f"via under C1 body at {vx},{vy}"
        for cx, cy, hx, hy in SMD_PADS:
            assert not (abs(vx - cx) < hx + vr and abs(vy - cy) < hy + vr), f"via-in-pad at {vx},{vy}"


def test_stitch_gnd_vias_allow_under_parts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _headless_or_skip()
    from kipy.util.units import to_mm

    from tools.headless_board import HeadlessBoard, _close_all_headless
    from tools.zones_and_3d import stitch_gnd_vias

    pcb = _write_synth(tmp_path, "stitch_allow.kicad_pcb")
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb))
    try:
        _close_all_headless()
        res = json.loads(
            stitch_gnd_vias(grid_pitch_mm=2.0, clearance_mm=0.35, refill_zones=False, max_vias=200, allow_under_parts=True)
        )
        assert res["status"] == "ok", res
        assert res["rejected_sites"]["under_part"] == 0
    finally:
        _close_all_headless()
    b = HeadlessBoard(pcb)
    try:
        vias = [(to_mm(v.position.x), to_mm(v.position.y), to_mm(v.diameter) / 2) for v in b.get_vias()]
    finally:
        b.close()
    assert any(_in_box(vx, vy, U1_CRTYD) for vx, vy, _ in vias), "expected at least one via under U1 when allowed"
    for vx, vy, vr in vias:
        for cx, cy, hx, hy in SMD_PADS:
            assert not (abs(vx - cx) < hx + vr and abs(vy - cy) < hy + vr), f"via-in-pad at {vx},{vy}"


def test_fix_gnd_islands_fast_noop_and_no_via_in_pad(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _headless_or_skip()
    from kipy.util.units import to_mm

    import tools.design_rules as dr
    from tools.headless_board import HeadlessBoard, _close_all_headless
    from tools.zones_and_3d import fix_gnd_islands_and_thermals

    pcb = _write_synth(tmp_path, "fixgnd.kicad_pcb")
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb))

    calls = {"n": 0}

    def _clean(_path, timeout=60):
        calls["n"] += 1
        return {"unconnected_items": [], "violations": []}

    try:
        _close_all_headless()
        # 1) Nothing to do -> fast no_op with a single DRC and no commit
        monkeypatch.setattr(dr, "run_drc_cached", _clean)
        res = json.loads(fix_gnd_islands_and_thermals(net_names=["GND"]))
        assert res["status"] == "no_op"
        assert res["vias_added"] == 0
        assert calls["n"] == 1

        # 2) Disconnected GND airwire ending ON C1.1 pad -> via must not land in the pad or under C1/U1
        unconn = {
            "unconnected_items": [
                {
                    "description": "Missing connection between items",
                    "items": [
                        {"description": "Pad 1 [GND] of C1 on F.Cu", "pos": {"x": 103.175, "y": 104.0}},
                        {"description": "Pad 1 [GND] of U1 on F.Cu", "pos": {"x": 108.0, "y": 110.0}},
                    ],
                }
            ],
            "violations": [],
        }
        monkeypatch.setattr(dr, "run_drc_cached", lambda _p, timeout=60: unconn)
        res2 = json.loads(fix_gnd_islands_and_thermals(net_names=["GND"], refill_before=False))
        assert res2["rejected_sites"]["via_in_pad"] >= 1
        assert res2["vias_added"] >= 1, res2
    finally:
        _close_all_headless()
    b = HeadlessBoard(pcb)
    try:
        vias = [(to_mm(v.position.x), to_mm(v.position.y), to_mm(v.diameter) / 2) for v in b.get_vias()]
    finally:
        b.close()
    assert vias
    for vx, vy, vr in vias:
        assert not _in_box(vx, vy, U1_CRTYD, vr)
        assert not _in_box(vx, vy, C1_CRTYD, vr)
        for cx, cy, hx, hy in SMD_PADS:
            assert not (abs(vx - cx) < hx + vr and abs(vy - cy) < hy + vr), f"via-in-pad at {vx},{vy}"


def test_fix_gnd_islands_ignores_zone_corner_and_edge_ties(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _headless_or_skip()
    from kipy.board_types import Track
    from kipy.util.units import to_mm

    import tools.design_rules as dr
    from tools.headless_board import HeadlessBoard, _close_all_headless
    from tools.zones_and_3d import fix_gnd_islands_and_thermals

    pcb = _write_synth(tmp_path, "zonecorner.kicad_pcb")
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb))
    zone_only = {
        "unconnected_items": [
            {
                "description": "Missing connection between items",
                "items": [
                    {"description": "Zone 'GND' [GND] on F.Cu, priority 3", "pos": {"x": 100.0, "y": 100.0}},
                    {"description": "Zone 'GND' [GND] on F.Cu, priority 3", "pos": {"x": 140.0, "y": 100.0}},
                ],
            }
        ],
        "violations": [],
    }
    try:
        _close_all_headless()
        monkeypatch.setattr(dr, "run_drc_cached", lambda _p, timeout=60: zone_only)
        res = json.loads(fix_gnd_islands_and_thermals(net_names=["GND"], refill_before=False))
        assert res["vias_added"] == 0 and res["ties_added"] == 0, res
    finally:
        _close_all_headless()
    b = HeadlessBoard(pcb)
    try:
        tracks = [t for t in b.get_tracks() if isinstance(t, Track)]
        assert len(tracks) == 0, [(to_mm(t.start.x), to_mm(t.start.y)) for t in tracks]
    finally:
        b.close()


def test_fix_gnd_islands_deduplicates_starved_thermal_and_stitches_dual_layer_zone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _headless_or_skip()
    from kipy.board_types import Track
    from kipy.util.units import from_mm, to_mm
    from kipy.geometry import Vector2

    import tools.design_rules as dr
    from tools.headless_board import HeadlessBoard, _close_all_headless
    from tools.zones_and_3d import fix_gnd_islands_and_thermals

    # 1) Dual-layer single-polygon zone pour ("PH+") should receive 1 zone_layer_stitch via
    pcb_zone = tmp_path / "dual_zone.kicad_pcb"
    pcb_zone.write_text(
        SYNTH_PCB.replace(
            '(net 2 "SIG_A")',
            '(net 2 "SIG_A")\n\t(net 3 "PH+")',
        ).replace(
            '\t(footprint "Test:C0603"',
            '\t(zone (net "PH+") (layers "F.Cu" "B.Cu") (uuid "11111111-1111-1111-1111-111111111111") (name "PH+") (hatch edge 0.5) '
            '(connect_pads (clearance 0.2)) (min_thickness 0.2) (fill yes) '
            '(polygon (pts (xy 113 113) (xy 118 113) (xy 118 118) (xy 113 118))) '
            '(filled_polygon (layer "F.Cu") (pts (xy 113 113) (xy 118 113) (xy 118 118) (xy 113 118))) '
            '(filled_polygon (layer "B.Cu") (pts (xy 113 113) (xy 118 113) (xy 118 118) (xy 113 118))))\n'
            '\t(footprint "Test:C0603"',
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb_zone))
    zone_unconn = {
        "unconnected_items": [
            {
                "description": "Missing connection between items",
                "items": [
                    {"description": "Zone 'PH+' [PH+] on F.Cu, priority 0", "pos": {"x": 113.0, "y": 113.0}},
                    {"description": "Zone 'PH+' [PH+] on B.Cu, priority 0", "pos": {"x": 113.0, "y": 113.0}},
                ],
            }
        ],
        "violations": [],
    }
    try:
        _close_all_headless()
        monkeypatch.setattr(dr, "run_drc_cached", lambda _p, timeout=60: zone_unconn)
        rz = json.loads(fix_gnd_islands_and_thermals(net_names=["PH+"], refill_before=False))
        assert rz["vias_added"] == 1, rz
        assert rz["vias"][0].get("reason") == "zone_layer_stitch", rz
    finally:
        _close_all_headless()

    # 2) Starved thermal pad with an existing tie track must NOT get a duplicate track over the same endpoints
    pcb_tie = _write_synth(tmp_path, "dedup_tie.kicad_pcb")
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb_tie))
    _close_all_headless()
    b = HeadlessBoard(pcb_tie)
    try:
        gnd_net = next(n for n in b.get_nets() if n.name == "GND")
        fcu = next(
            fp.definition.pads[0].padstack.copper_layers[0].layer
            for fp in b.get_footprints()
        )
        # Add an existing 0.25mm F.Cu tie track from C1.1 (103.175, 104.0) to U1.1 (108.0, 110.0)
        # Wait: make C1 close or pre-add a second GND pad within 2mm: add a GND via at (102.0, 104.0)
        # and an existing tie from C1.1 (103.175, 104.0) -> (102.0, 104.0)
        tr = Track()
        tr.net = gnd_net
        tr.layer = fcu
        tr.width = from_mm(0.25)
        tr.start = Vector2.from_xy_mm(103.175, 104.0)
        tr.end = Vector2.from_xy_mm(102.0, 104.0)
        from kipy.board_types import Via
        from kipy.proto.board.board_types_pb2 import ViaType
        v = Via()
        v.type = ViaType.VT_THROUGH
        v.net = gnd_net
        v.position = Vector2.from_xy_mm(102.0, 104.0)
        v.diameter = from_mm(0.6)
        v.drill_diameter = from_mm(0.3)
        b.create_items([v, tr])
        b.save()
    finally:
        b.close()
        _close_all_headless()

    starved_drc = {
        "unconnected_items": [],
        "violations": [
            {
                "type": "starved_thermal",
                "severity": "error",
                "description": "Thermal relief connection has < 2 spokes",
                "items": [{"description": "Pad 1 [GND] of C1 on F.Cu", "pos": {"x": 103.175, "y": 104.0}}],
            }
        ],
    }
    try:
        monkeypatch.setattr(dr, "run_drc_cached", lambda _p, timeout=60: starved_drc)
        rt = json.loads(fix_gnd_islands_and_thermals(net_names=["GND"], refill_before=False))
        assert rt["ties_added"] >= 1, rt
        # Must NOT re-tie C1.1 -> (102.0, 104.0) where a track already exists
        for tie in rt["ties"]:
            assert not (
                abs(tie["end_mm"][0] - 102.0) < 0.05 and abs(tie["end_mm"][1] - 104.0) < 0.05
            ), f"duplicate tie emitted: {tie}"
    finally:
        _close_all_headless()


def test_fix_gnd_islands_bcu_sliver_ignores_fcu_only_smd_pads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _headless_or_skip()
    import tools.design_rules as dr
    from tools.headless_board import _close_all_headless
    from tools.zones_and_3d import fix_gnd_islands_and_thermals

    # Tiny (< 0.5 mm^2) B.Cu GND sliver directly underneath U1 (F.Cu-only SMD footprint) at (110.0, 110.0),
    # 0.8 mm south of a B.Cu main GND pour edge. The F.Cu pad U1.2 [SIG_A] sits directly above the bridge path
    # and must NOT block a B.Cu same-layer sliver bridge.
    pcb_bcu = tmp_path / "bcu_sliver.kicad_pcb"
    pcb_bcu.write_text(
        SYNTH_PCB.replace(
            '\t(footprint "Test:C0603"',
            '\t(zone (net "GND") (layers "F.Cu" "B.Cu") (uuid "22222222-2222-2222-2222-222222222222") (name "GND") (hatch edge 0.5) '
            '(connect_pads (clearance 0.2)) (min_thickness 0.2) (fill yes) '
            '(polygon (pts (xy 101 101) (xy 119 101) (xy 119 119) (xy 101 119))) '
            '(filled_polygon (layer "B.Cu") (pts (xy 101 101) (xy 119 101) (xy 119 109.2) (xy 101 109.2))) '
            '(filled_polygon (layer "B.Cu") (pts (xy 111.75 109.75) (xy 112.25 109.75) (xy 112.25 110.25) (xy 111.75 110.25))))\n'
            '\t(footprint "Test:C0603"',
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb_bcu))
    bcu_unconn = {
        "unconnected_items": [
            {
                "description": "Missing connection between items",
                "items": [
                    {"description": "Zone 'GND' [GND] on B.Cu, priority 0", "pos": {"x": 101.0, "y": 101.0}},
                    {"description": "Zone 'GND' [GND] on B.Cu, priority 0", "pos": {"x": 111.75, "y": 109.75}},
                ],
            }
        ],
        "violations": [],
    }
    try:
        _close_all_headless()
        monkeypatch.setattr(dr, "run_drc_cached", lambda _p, timeout=60: bcu_unconn)
        rb = json.loads(fix_gnd_islands_and_thermals(net_names=["GND"], refill_before=False))
        assert rb["ties_added"] >= 1, rb
        assert any(t.get("reason") == "zone_sliver_bridge" for t in rb["ties"]), rb
    finally:
        _close_all_headless()
# ---------------------------------------------------------------------------


def test_add_vias_batch_rejects_via_in_pad_unless_forced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _headless_or_skip()
    from tools.headless_board import HeadlessBoard, _close_all_headless
    from tools.routing_and_rules import add_vias

    pcb = _write_synth(tmp_path, "addvias.kicad_pcb")
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb))
    try:
        _close_all_headless()
        # One call, two positions: C1.1 (same-net GND pad -> via-in-pad) + a clear site
        res = json.loads(add_vias("GND", [[103.175, 104.0], [115.0, 115.0]], diameter_mm=0.6, drill_mm=0.3))
        assert res["status"] == "partial", res
        assert res["vias_created"] == 1
        assert res["rejected_via_in_pad"][0]["reason"] == "via_in_pad:C1.1"
        # All positions in pads -> error, board untouched
        res_all = json.loads(add_vias("GND", [[108.0, 110.0]], diameter_mm=0.6, drill_mm=0.3))
        assert res_all["status"] == "error" and res_all["vias_created"] == 0
        assert res_all["rejected_via_in_pad"][0]["reason"] == "via_in_pad:U1.1"
        # force=True allows deliberate via-in-pad
        res_force = json.loads(add_vias("GND", [[108.0, 110.0]], diameter_mm=0.6, drill_mm=0.3, force=True))
        assert res_force["status"] == "ok" and res_force["vias_created"] == 1
    finally:
        _close_all_headless()
    b = HeadlessBoard(pcb)
    try:
        assert len(b.get_vias()) == 2
    finally:
        b.close()


def test_match_existing_netclass_fuzzy() -> None:
    names = ["Default", "Power_5V", "12V Power", "USB-DIFF"]
    assert match_existing_netclass("Power_5V", names) == ("Power_5V", "exact")
    assert match_existing_netclass("power 5v", names) == ("Power_5V", "normalized")
    assert match_existing_netclass("5V Power", names) == ("Power_5V", "token_set")
    assert match_existing_netclass("usb_diff", names) == ("USB-DIFF", "normalized")
    assert match_existing_netclass("12V_POWER", names) == ("12V Power", "normalized")
    assert match_existing_netclass("Power_12V", names) == ("12V Power", "token_set")
    assert match_existing_netclass("3V3 Power", names) == (None, "none")
    assert find_duplicate_netclasses(["Power_5V", "5V Power", "Default", "default"]) == [
        ["5V Power", "Power_5V"],
        ["Default", "default"],
    ]


class _FakeProject:
    def __init__(self, names: list[str]):
        from kipy.project import NetClass

        self.classes = []
        for n in names:
            nc = NetClass(None)
            nc._proto.name = n
            self.classes.append(nc)
        self.set_calls: list[list] = []

    def get_net_classes(self):
        return list(self.classes)

    def set_net_classes(self, ncs, merge_mode=None):
        self.set_calls.append(list(ncs))


def test_set_net_classes_batch_merges_fuzzy_duplicates(tmp_path: Path) -> None:
    import tools.ipc_client as ipc
    import tools.routing_and_rules as rr
    from kipy.util.units import to_mm

    proj = _FakeProject(["Default", "Power_5V"])
    fake_board = SimpleNamespace(get_project=lambda: proj)
    pcb_path = tmp_path / "b.kicad_pcb"
    with (
        mock.patch.object(rr, "connect", return_value=(None, fake_board)),
        mock.patch.object(ipc, "get_board_file_path", return_value=pcb_path),
    ):
        res = json.loads(
            rr.set_net_classes(
                [
                    {"name": "5V Power", "track_width_mm": 0.8, "clearance_mm": 0.25, "nets": ["+5V"]},
                    {"name": "12V Power", "track_width_mm": 1.5, "via_size_mm": 0.8, "via_drill_mm": 0.4, "patterns": "+12V, VIN*"},
                    {"name": "12v_power", "clearance_mm": 0.3},
                    {"name": "USB", "diff_pair_width_mm": 0.2, "diff_pair_gap_mm": 0.15, "nets": ["USB_D+", "USB_D-"]},
                    {"track_width_mm": 0.3},
                ]
            )
        )
    assert len(proj.set_calls) == 1, "must be a single project write"
    written = {nc.name: nc for nc in proj.set_calls[0]}
    assert set(written) == {"Power_5V", "12V Power", "USB"}
    assert abs(to_mm(written["Power_5V"].track_width) - 0.8) < 1e-6
    assert abs(to_mm(written["12V Power"].via_diameter) - 0.8) < 1e-6
    assert abs(to_mm(written["12V Power"].clearance) - 0.3) < 1e-6  # merged from '12v_power'
    assert res["status"] == "partial"  # one spec without a name
    assert res["updated"] == ["Power_5V"]
    assert set(res["created"]) == {"12V Power", "USB"}
    assert res["merged_in_batch"] == [{"requested": "12v_power", "merged_into": "12V Power"}]
    p5 = next(c for c in res["classes"] if c["name"] == "Power_5V")
    assert p5["matched_existing"] == "Power_5V" and p5["requested"] == "5V Power"
    pro = json.loads(pcb_path.with_suffix(".kicad_pro").read_text())
    ns = pro["net_settings"]
    assert ns["netclass_assignments"]["+5V"] == "Power_5V"
    assert ns["netclass_assignments"]["+12V"] == "12V Power"
    assert {"netclass": "12V Power", "pattern": "VIN*"} in ns["netclass_patterns"]
    assert ns["netclass_assignments"]["USB_D-"] == "USB"
    assert len(json.dumps(res)) < 2500


def test_set_net_class_reports_matched_existing(tmp_path: Path) -> None:
    import tools.ipc_client as ipc
    import tools.routing_and_rules as rr

    proj = _FakeProject(["Default", "Power_5V", "5V Power"])
    fake_board = SimpleNamespace(get_project=lambda: proj)
    with (
        mock.patch.object(rr, "connect", return_value=(None, fake_board)),
        mock.patch.object(ipc, "get_board_file_path", return_value=tmp_path / "b.kicad_pcb"),
    ):
        res = json.loads(rr.set_net_class("power-5v", track_width_mm=0.6))
        res_new = json.loads(rr.set_net_class("Analog", track_width_mm=0.25))
    assert res["matched_existing"] == "Power_5V" and res["net_class"] == "Power_5V" and res["created"] is False
    assert res["existing_duplicate_classes"] == [["5V Power", "Power_5V"]]
    assert res_new["matched_existing"] is None and res_new["created"] is True
    assert [nc.name for nc in proj.set_calls[0]] == ["Power_5V"]


# ---------------------------------------------------------------------------
# C) planning: cache, multi-phase, test points, routing order, compact plan
# ---------------------------------------------------------------------------


def _write_plan(plan_dir: Path, plan: dict) -> None:
    plan_dir.mkdir(parents=True, exist_ok=True)
    (plan_dir / "board_plan.json").write_text(json.dumps(plan), encoding="utf-8")


def test_update_plan_phase_uses_cache_and_accepts_multiple_ids(tmp_path: Path) -> None:
    from tools import planning

    plan_dir = tmp_path / ".kicad-pilot"
    _write_plan(
        plan_dir,
        {
            "board": "b",
            "phases": [
                {"id": "p0_rules", "title": "Rules", "status": "pending"},
                {"id": "p_zone_1", "title": "Z1", "status": "pending"},
                {"id": "p_zone_2", "title": "Z2", "status": "pending"},
                {"id": "p_final_signoff", "title": "Final", "status": "pending"},
            ],
        },
    )
    planning._remember_plan_dir(plan_dir)

    def _boom():
        raise AssertionError("update_plan_phase must not reconnect IPC when the plan dir is cached")

    with mock.patch.object(planning, "connect", side_effect=_boom):
        r1 = json.loads(planning.update_plan_phase("p0_rules", "done", "rules set"))
        assert r1["status"] == "ok" and r1["used_cached_plan_dir"] is True
        r2 = json.loads(planning.update_plan_phase("p_zone_1, p_zone_2", "done"))
        assert r2["phases_updated"] == ["p_zone_1", "p_zone_2"]
        assert r2["completed_phases"] == 3
        r3 = json.loads(planning.update_plan_phase(phase_ids=["p_final_signoff", "nope"], status="in_progress"))
        assert r3["status"] == "partial" and r3["not_found"] == ["nope"]
        r4 = json.loads(planning.update_plan_phase("missing"))
        assert r4["status"] == "error"
    md = (plan_dir / "BOARD_PLAN.md").read_text(encoding="utf-8")
    assert "- [x] **`p_zone_2`" in md and "- [-] **`p_final_signoff`" in md


def test_build_routing_guidance_order_and_isolation_notes() -> None:
    from tools.planning import build_routing_guidance

    fp_info = {
        "U1": {"value": "ESP32-S3", "footprint": "Module"},
        "U5": {"value": "LM2596S-5.0", "footprint": "TO-263-5"},
        "L1": {"value": "33uH", "footprint": "L_12x12"},
        "J3": {"value": "pH_Probe_BNC", "footprint": "BNC"},
        "J4": {"value": "EC_Probe", "footprint": "Conn_01x02"},
        "J5": {"value": "Pump_1", "footprint": "TerminalBlock"},
        "Q1": {"value": "AO3400", "footprint": "SOT-23"},
        "TP1": {"value": "TP", "footprint": "TestPoint"},
        "TP2": {"value": "TP", "footprint": "TestPoint"},
        "R1": {"value": "10k", "footprint": "R_0603"},
    }
    net_to_refs = {
        "+12V": {"U5", "J5", "Q1"},
        "+3V3": {"U1", "R1"},
        "+5V": {"U5", "U1"},
        "GND": {"U1", "U5", "J3"},
        "USB_D+": {"U1"},
        "USB_D-": {"U1"},
        "PH_PROBE": {"J3", "U1"},
        "EC_IN": {"J4", "U1"},
        "SDA": {"U1", "R1"},
        "SCL": {"U1"},
        "PUMP1_EN": {"U1", "Q1"},
        "TP_ONLY": {"TP1"},
    }
    g = build_routing_guidance(fp_info, net_to_refs, {"+3V3": 0.5, "+12V": 1.2, "+5V": 0.8})
    assert g["deferred_test_points"] == ["TP1", "TP2"]
    cats = [s["category"] for s in g["routing_order"]]
    assert cats == ["diff_pairs", "sensitive_analog", "power_trunks", "general_signals"]
    by_cat = {s["category"]: s["nets"] for s in g["routing_order"]}
    power = by_cat["power_trunks"]
    assert power[0] == "+12V" and "GND" not in power and power.index("+5V") < power.index("+3V3")
    assert set(by_cat["diff_pairs"]) == {"USB_D+", "USB_D-"}
    assert set(by_cat["sensitive_analog"]) >= {"PH_PROBE", "EC_IN"}
    assert "TP_ONLY" not in json.dumps(g["routing_order"])
    txt = " ".join(g["routing_guidance"])
    assert "J3" in txt and "J4" in txt and "+12V" in txt and "edge" in txt
    assert "L1" in txt and "U5" in txt and "SDA" in txt
    assert "place_test_points" in txt


def test_default_phases_include_routing_and_deferred_test_points() -> None:
    from tools.planning import _default_phases

    ph = _default_phases({"zones": [{"name": "Z", "refs": ["R1"], "box_mm": [0, 0, 1, 1]}], "deferred_test_points": ["TP1"]})
    ids = [p["id"] for p in ph]
    assert ids.index("p_zone_1") < ids.index("p_route_priority") < ids.index("p_test_points") < ids.index("p_final_signoff")
    assert next(p for p in ph if p["id"] == "p_test_points")["refs"] == ["TP1"]


def test_analyze_board_defers_test_points(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tools import planning

    monkeypatch.setenv("KICAD_PILOT_PLAN_STATE_FILE", str(tmp_path / "state.json"))

    def _fp(ref, val, nets, x):
        pads = [
            SimpleNamespace(number=str(i + 1), net=SimpleNamespace(name=n), position=SimpleNamespace(x=int((x + i) * 1e6), y=0))
            for i, n in enumerate(nets)
        ]
        return SimpleNamespace(
            reference_field=SimpleNamespace(text=SimpleNamespace(value=ref)),
            value_field=SimpleNamespace(text=SimpleNamespace(value=val)),
            definition=SimpleNamespace(pads=pads, id=SimpleNamespace(name=f"Pkg_{ref}")),
            position=SimpleNamespace(x=int(x * 1e6), y=0),
            orientation=SimpleNamespace(degrees=0.0),
            layer=0,
            locked=False,
        )

    fps = [
        _fp("U1", "MCU", ["SIG1", "SIG2", "+3V3", "GND"], 0),
        _fp("R1", "10k", ["SIG1", "SIG2"], 10),
        _fp("TP1", "TestPoint", ["SIG1"], 20),
        _fp("TP2", "TestPoint", ["+12V"], 30),
    ]

    class _B:
        name = "b.kicad_pcb"

        def get_footprints(self):
            return fps

        def get_zones(self):
            return []

        def get_copper_layer_count(self):
            return 2

        def get_layer_name(self, _l):
            return "F.Cu"

    with (
        mock.patch.object(planning, "connect", return_value=(None, _B())),
        mock.patch.object(planning, "_get_board_edge_bbox", return_value=None),
        mock.patch.object(planning, "_fp_bbox_mm", side_effect=lambda _b, fp: (0, 0, 2, 1)),
        mock.patch.object(planning, "get_board_file_path", return_value=tmp_path / "b.kicad_pcb"),
    ):
        an = json.loads(planning.analyze_board_for_planning())
    assert an["deferred_test_points"] == ["TP1", "TP2"]
    for blk in an["functional_blocks"]:
        assert "TP1" not in blk["refs"] and "TP2" not in blk["refs"]
    assert [s["category"] for s in an["recommended_routing_order"]][0] == "diff_pairs"
    assert an["routing_guidance"]
    assert planning._LAST_PLAN_DIR == tmp_path / ".kicad-pilot"


def test_get_board_plan_compact_under_6kb(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tools import planning

    monkeypatch.setenv("KICAD_PILOT_CWD", str(tmp_path))
    refs = [f"R{i}" for i in range(1, 101)]
    zones = [
        {
            "name": f"Zone_{z}",
            "refs": refs[z * 10:(z + 1) * 10],
            "box_mm": [100 + z, 100, 110 + z, 110],
            "side": "F.Cu",
            "edge": "interior",
            "notes": "Very long per-zone note " * 20,
            "ref_notes": {r: f"place {r} close to its pin with short loop " * 3 for r in refs[z * 10:(z + 1) * 10]},
        }
        for z in range(10)
    ]
    phases = [
        {"id": f"p_zone_{i}", "title": f"Place & Route Zone_{i}", "goal": "goal text " * 30, "refs": zones[i]["refs"], "status": "pending"}
        for i in range(10)
    ]
    plan = {
        "version": 3,
        "board": "Big.kicad_pcb",
        "board_size_mm": [100, 80],
        "origin_mm": [100, 100],
        "zones": zones,
        "phases": phases,
        "notes": "n" * 3000,
        "overlay": {"rects": [[i, i, i + 1, i + 1] for i in range(300)]},
        "edge_assignments": [{"ref": f"J{i}", "edge": "N", "notes": "long edge note " * 10} for i in range(8)],
        "feasibility": {
            "status": "warnings",
            "coverage_pct": 98.0,
            "issues": [{"severity": "warn", "message": "m" * 400} for _ in range(30)],
            "zone_utilization": [{"zone": f"Zone_{z}", "density_pct": 40} for z in range(10)],
            "unassigned_refs": refs[:40],
        },
    }
    _write_plan(tmp_path / ".kicad-pilot", plan)
    with mock.patch.object(planning, "connect", side_effect=RuntimeError("no kicad")):
        full_txt = planning.get_board_plan(compact=False)
        compact_txt = planning.get_board_plan()
    assert len(full_txt) > 20000
    assert len(compact_txt) < 6000, len(compact_txt)
    data = json.loads(compact_txt)
    assert data["status"] == "ok" and data["compact"] is True
    cp = data["plan"]
    assert "overlay" in cp["omitted_fields"]
    assert len(cp["zones"]) == 10 and all("ref_notes" not in z for z in cp["zones"])
    assert [p["id"] for p in cp["phases"]] == [f"p_zone_{i}" for i in range(10)]
    assert planning._LAST_PLAN_DIR == tmp_path / ".kicad-pilot"


def test_compact_plan_hard_cap_shrinks_refs() -> None:
    from tools.planning import compact_plan

    big = {"zones": [{"name": f"Z{z}", "refs": [f"C{z}_{i}" for i in range(40)], "box_mm": [0, 0, 1, 1]} for z in range(8)]}
    out = compact_plan(big, max_bytes=3000)
    assert len(json.dumps(out, separators=(",", ":"))) <= 3000
    assert all(("more_refs" in z) or ("ref_count" in z) for z in out["zones"])


# ---------------------------------------------------------------------------
# D) run_live_drc compact
# ---------------------------------------------------------------------------


def test_run_live_drc_compact_and_full(tmp_path: Path) -> None:
    import tools.spatial_and_vision as sv

    viols = [
        {
            "type": "clearance" if i % 2 else "silk_overlap",
            "severity": "error" if i % 2 else "warning",
            "description": "Clearance violation (netclass 'Default' clearance 0.2000 mm; actual 0.1000 mm) " * 3,
            "items": [
                {"description": f"Pad {i} [GND] of U{i} on F.Cu", "pos": {"x": 100 + i, "y": 50}},
                {"description": f"Track [SIG{i}] on F.Cu, length 12.3456 mm with a very long description tail", "pos": {"x": 100 + i, "y": 51}},
            ],
        }
        for i in range(60)
    ]
    unconn = [
        {
            "description": "Missing connection between items",
            "items": [
                {"description": f"Pad 1 [NET{i}] of R{i} on F.Cu", "pos": {"x": 10 + i, "y": 20}},
                {"description": f"Pad 2 [NET{i}] of C{i} on F.Cu", "pos": {"x": 11 + i, "y": 20}},
            ],
        }
        for i in range(40)
    ]
    report = {"violations": viols, "unconnected_items": unconn}

    @contextlib.contextmanager
    def _snap(_board):
        yield tmp_path / "snap.kicad_pcb"

    board = SimpleNamespace(name="b.kicad_pcb")
    with (
        mock.patch.object(sv, "connect", return_value=(None, board)),
        mock.patch.object(sv, "temp_board_snapshot", _snap),
        mock.patch.object(sv, "_run_drc_raw", return_value=report),
        mock.patch.object(sv, "fp_by_ref", return_value={f"U{i}": object() for i in range(60)}),
        mock.patch.object(sv, "mm_to_uv", return_value=(1.0, 2.0)),
    ):
        compact_txt = sv.run_live_drc()
        full_txt = sv.run_live_drc(compact=False)
    c = json.loads(compact_txt)
    f = json.loads(full_txt)
    for key in (
        "board", "error_count", "warning_count", "violation_count", "unconnected_count", "errors_by_type",
        "warnings_by_type", "violations_by_type", "offending_footprints", "sample_violations",
    ):
        assert key in c and key in f
    assert c["violation_count"] == 60 and c["error_count"] == 30 and c["unconnected_count"] == 40
    assert c["violations_by_type"] == {"clearance": 30, "silk_overlap": 30}
    assert len(c["sample_violations"]) == 15
    assert all(v["severity"] == "error" for v in c["sample_violations"])  # errors ranked first
    assert c["sample_violations"][0]["items"][0].endswith("[GND]")
    assert all(len(s) <= 60 for v in c["sample_violations"] for s in v["items"])
    assert len(c["unconnected"]) == 25 and c["unconnected"][0]["items"] == ["R0.1 [NET0]", "C0.2 [NET0]"]
    assert c["unconnected"][0]["net"] == "NET0"
    assert c["truncated"]["violations_omitted"] == 45 and c["truncated"]["unconnected_omitted"] == 15
    assert len(c["offending_footprints"]) == 30
    assert len(compact_txt) < 9000
    assert len(f["sample_violations"]) > 15 and "description" in f["sample_violations"][0]
    assert len(f["unconnected"]) == 40
    assert len(full_txt) > 2 * len(compact_txt)
