"""Regression & unit tests for Sprint A: VLM board renderer, 3D render race fix,
structured spatial collision observability, surgical item-ID addressing,
DRC pos_mm + compact mode, and compact JSON / smart payload caps.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from PIL import Image
from kipy.board_types import ArcTrack, BoardLayer, Net, Track, Via
from kipy.geometry import Angle, Box2, Vector2
from kipy.proto.board.board_types_pb2 import PadStackShape, PadType
from kipy.util.units import from_mm

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# Synthetic board helpers
# ---------------------------------------------------------------------------

def _mk_vec(x_mm: float, y_mm: float) -> Vector2:
    return Vector2.from_xy_mm(x_mm, y_mm)


def _mk_net(name: str) -> Net:
    n = Net()
    n.name = name
    return n


def _mk_pad(
    num: str,
    net_name: str,
    x_mm: float,
    y_mm: float,
    sx_mm: float = 1.0,
    sy_mm: float = 0.5,
    shape: int = PadStackShape.PSS_RECTANGLE,
    deg: float = 0.0,
    drill_mm: float = 0.0,
    is_pth: bool = False,
):
    cl = SimpleNamespace(
        size=_mk_vec(sx_mm, sy_mm),
        shape=shape,
        corner_rounding_ratio=0.25,
    )
    drill = SimpleNamespace(diameter=_mk_vec(drill_mm, drill_mm))
    padstack = SimpleNamespace(
        copper_layers=[cl],
        drill=drill,
        angle=Angle.from_degrees(deg),
    )
    proto = SimpleNamespace(type=PadType.PT_PTH if is_pth else PadType.PT_SMD)
    return SimpleNamespace(
        number=str(num),
        net=_mk_net(net_name) if net_name else None,
        position=_mk_vec(x_mm, y_mm),
        padstack=padstack,
        orientation=Angle.from_degrees(deg),
        _proto=proto,
    )


def _mk_fp(
    ref: str,
    val: str,
    x_mm: float,
    y_mm: float,
    pads: list,
    deg: float = 0.0,
    layer: int = 0,
    w_mm: float = 3.0,
    h_mm: float = 2.0,
):
    fp = SimpleNamespace(
        reference_field=SimpleNamespace(text=SimpleNamespace(value=ref)),
        value_field=SimpleNamespace(text=SimpleNamespace(value=val)),
        position=_mk_vec(x_mm, y_mm),
        orientation=Angle.from_degrees(deg),
        layer=layer,
        locked=False,
        definition=SimpleNamespace(pads=pads),
        _bbox=Box2.from_xywh(
            from_mm(x_mm - w_mm * 0.5),
            from_mm(y_mm - h_mm * 0.5),
            from_mm(w_mm),
            from_mm(h_mm),
        ),
    )
    return fp


def _mk_track(
    tid: str,
    net_name: str,
    sx: float,
    sy: float,
    ex: float,
    ey: float,
    width_mm: float = 0.25,
    layer: int = 0,
) -> Track:
    tr = Track()
    tr._proto.id.value = tid
    tr.net = _mk_net(net_name)
    tr.layer = layer
    tr.width = from_mm(width_mm)
    tr.start = _mk_vec(sx, sy)
    tr.end = _mk_vec(ex, ey)
    return tr


def _mk_arc(
    tid: str,
    net_name: str,
    sx: float,
    sy: float,
    mx: float,
    my: float,
    ex: float,
    ey: float,
    width_mm: float = 0.35,
    layer: int = 0,
) -> ArcTrack:
    arc = ArcTrack()
    arc._proto.id.value = tid
    arc.net = _mk_net(net_name)
    arc.layer = layer
    arc.width = from_mm(width_mm)
    arc.start = _mk_vec(sx, sy)
    arc.mid = _mk_vec(mx, my)
    arc.end = _mk_vec(ex, ey)
    return arc


def _mk_via(
    vid: str,
    net_name: str,
    x_mm: float,
    y_mm: float,
    dia_mm: float = 0.6,
    drill_mm: float = 0.3,
) -> Via:
    v = Via()
    v._proto.id.value = vid
    v.net = _mk_net(net_name)
    v.position = _mk_vec(x_mm, y_mm)
    v.diameter = from_mm(dia_mm)
    v.drill_diameter = from_mm(drill_mm)
    return v


# ---------------------------------------------------------------------------
# 1. Native zoomed viewport + rotated pads + filled zone polygons + ArcTrack + airwires
# ---------------------------------------------------------------------------

def test_render_board_view_native_zoomed_viewport_and_primitives(tmp_path: Path) -> None:
    from tools.spatial_and_vision import render_board_view

    # L-shaped filled GND zone on F.Cu covering [10..20, 10..20] MINUS [15..20, 10..15]
    f_cu = int(BoardLayer.BL_F_Cu)
    b_cu = int(BoardLayer.BL_B_Cu)
    l_zone_outer = [(10.0, 10.0), (15.0, 10.0), (15.0, 15.0), (20.0, 15.0), (20.0, 20.0), (10.0, 20.0)]
    zone_gnd = SimpleNamespace(
        net=_mk_net("GND"),
        layers=[f_cu],
        is_rule_area=False,
        filled_polygons={f_cu: [SimpleNamespace(outline=l_zone_outer, holes=[])]},
        outline=None,
    )

    # Footprint U1 with 45-degree rotated long rectangular pad (3.0 x 0.6 mm) and a circle PTH pad
    pad_rot = _mk_pad(
        "1", "+3.3V", 24.0, 14.0, sx_mm=3.2, sy_mm=0.6,
        shape=PadStackShape.PSS_RECTANGLE, deg=45.0,
    )
    pad_sda1 = _mk_pad(
        "2", "SDA", 22.0, 22.0, sx_mm=1.0, sy_mm=1.0,
        shape=PadStackShape.PSS_CIRCLE, drill_mm=0.5, is_pth=True,
    )
    pad_gnd1 = _mk_pad("3", "GND", 12.0, 18.0, sx_mm=0.8, sy_mm=0.8)
    u1 = _mk_fp("U1", "MCU", 23.0, 18.0, [pad_rot, pad_sda1, pad_gnd1], deg=45.0, layer=f_cu, w_mm=4.0, h_mm=4.0)

    pad_sda2 = _mk_pad("1", "SDA", 28.0, 22.0, sx_mm=0.9, sy_mm=0.9, shape=PadStackShape.PSS_ROUNDRECT)
    pad_gnd2 = _mk_pad("2", "GND", 28.0, 18.0, sx_mm=0.8, sy_mm=0.8)
    r1 = _mk_fp("R1", "10k", 28.0, 20.0, [pad_sda2, pad_gnd2], layer=f_cu, w_mm=2.0, h_mm=2.0)

    # Curved ArcTrack on F.Cu (quarter circle of radius 3 mm centered at (16, 22), passing through (16, 19) -> (18.12, 19.88) -> (19, 22))
    arc = _mk_arc(
        "arc-1", "+3.3V",
        16.0, 19.0,
        16.0 + 3.0 * math.cos(math.radians(-45.0)),
        22.0 + 3.0 * math.sin(math.radians(-45.0)),
        19.0, 22.0,
        width_mm=0.5,
        layer=f_cu,
    )

    class _SynthBoard:
        name = "SynthBoard"
        def get_footprints(self): return [u1, r1]
        def get_tracks(self): return [arc]
        def get_vias(self): return []
        def get_zones(self): return [zone_gnd]
        def get_shapes(self): return []
        def get_item_bounding_box(self, item): return getattr(item, "_bbox", None)
        def get_layer_name(self, lid): return {f_cu: "F.Cu", b_cu: "B.Cu"}.get(int(lid), f"L{lid}")
        def get_layer_by_name(self, name): return {"F.Cu": f_cu, "B.Cu": b_cu}.get(name, f_cu)
        def get_as_string(self): return "(kicad_pcb)"

    b = _SynthBoard()
    dummy_pcb = tmp_path / "synth.kicad_pcb"
    dummy_pcb.write_text("(kicad_pcb)\n", encoding="utf-8")

    @contextlib.contextmanager
    def _fake_snap(_b):
        yield dummy_pcb

    with (
        mock.patch("tools.spatial_and_vision.connect", return_value=(None, b)),
        mock.patch("tools.spatial_and_vision.get_board_bounds_mm", return_value=(0.0, 0.0, 100.0, 80.0)),
        mock.patch("tools.spatial_and_vision.temp_board_snapshot", side_effect=_fake_snap),
        mock.patch("tools.spatial_and_vision.RENDER_DIR", tmp_path),
        mock.patch("tools.spatial_and_vision.VLM_RENDERER_DIR", ""),
    ):
        res = render_board_view(
            mode="routed",
            include_drc_hotspots=False,
            max_size=1200,
            box_mm=[10.0, 10.0, 30.0, 25.0],
            show_airwires=True,
            show_net_labels=True,
        )

    raw_meta = res[0].text
    assert "\n" not in raw_meta, "Metadata should be compact single-line JSON"
    meta = json.loads(raw_meta)
    assert meta["status"] == "ok"
    assert meta["px_per_mm"] >= 12.0
    out_path = Path(meta["image_path"])
    assert out_path.exists()

    im = Image.open(out_path)
    # Native zoomed viewport (20x15 mm aspect) onto max_size=1200 -> full requested width!
    assert im.width == 1200, f"Expected full native width 1200, got {im.size}"
    assert im.height > 800

    # Coordinate helper matching _render_live_board_pillow (margin=48, vx0=10, vy0=10)
    margin = 48
    scale = (1200 - 2 * margin) / 20.0

    def px(xm: float, ym: float) -> tuple[int, int]:
        return (margin + int(round((xm - 10.0) * scale)), margin + int(round((ym - 10.0) * scale)))

    # 1) Real filled L-shaped zone polygon: (12, 12) is inside L-zone (reddish tint), (18, 12) is in concave cutout (dark green substrate)!
    in_zone = im.getpixel(px(12.0, 12.0))
    cutout = im.getpixel(px(18.0, 12.0))
    assert in_zone[0] > cutout[0] + 20, f"Expected F.Cu filled polygon at (12,12)={in_zone} vs cutout (18,12)={cutout}"

    # 2) ArcTrack rendered along its curved midpoint (18.12, 19.88) in bright F.Cu red
    arc_mid_px = im.getpixel(px(16.0 + 3.0 * math.cos(math.radians(-45.0)), 22.0 + 3.0 * math.sin(math.radians(-45.0))))
    assert arc_mid_px[0] > 180 and arc_mid_px[0] > arc_mid_px[1] + 80, f"Expected red ArcTrack pixel, got {arc_mid_px}"

    # 3) 45°-rotated rectangular pad centered at (24, 14) with length 3.2 mm extends diagonally to ~(24.9, 13.1),
    # whereas an unrotated horizontal pad of height 0.6 mm would NOT cover (24.9, 13.1)!
    diag_pt = im.getpixel(px(24.9, 13.1))
    assert diag_pt[0] > 180 and diag_pt[1] > 170, f"Expected yellow rotated pad copper at (24.9, 13.1), got {diag_pt}"

    # 4) Airwire between unrouted SDA pads (22, 22) and (28, 22) has bright yellow dashed pixels along y=22
    aw_hits = 0
    for dx in range(1, 20):
        c = im.getpixel(px(23.5 + dx * 0.15, 22.0))
        if c[0] > 200 and c[1] > 180 and c[2] < 120:
            aw_hits += 1
    assert aw_hits >= 3, "Expected dashed yellow airwire pixels between unrouted SDA pads"


# ---------------------------------------------------------------------------
# 2. render_3d_view unique non-colliding filenames
# ---------------------------------------------------------------------------

def test_render_3d_view_generates_unique_filenames(tmp_path: Path) -> None:
    from tools.spatial_and_vision import render_3d_view

    dummy_pcb = tmp_path / "board.kicad_pcb"
    dummy_pcb.write_text("(kicad_pcb)\n", encoding="utf-8")

    @contextlib.contextmanager
    def _fake_snap(_b):
        yield dummy_pcb

    def _fake_run(cmd, **_kwargs):
        out_idx = cmd.index("-o") + 1
        out_file = Path(cmd[out_idx])
        Image.new("RGB", (16, 16), (20, 40, 60)).save(out_file)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    with (
        mock.patch("tools.spatial_and_vision.connect", return_value=(None, SimpleNamespace(name="B"))),
        mock.patch("tools.spatial_and_vision.temp_board_snapshot", side_effect=_fake_snap),
        mock.patch("tools.spatial_and_vision.subprocess.run", side_effect=_fake_run),
        mock.patch("tools.spatial_and_vision.RENDER_DIR", tmp_path),
    ):
        r1 = render_3d_view(side="top")
        r2 = render_3d_view(side="top")

    m1 = json.loads(r1[0].text)
    m2 = json.loads(r2[0].text)
    assert "\n" not in r1[0].text
    assert m1["status"] == "ok" and m2["status"] == "ok"
    p1, p2 = Path(m1["image_path"]), Path(m2["image_path"])
    assert p1.exists() and p2.exists()
    assert p1 != p2, f"Expected unique filenames across calls, got {p1} == {p2}"
    assert f"live_3d_top_{os.getpid()}_" in p1.name


# ---------------------------------------------------------------------------
# 3. route_segments_batch rich spatial collision observability
# ---------------------------------------------------------------------------

def test_route_segments_batch_returns_rich_collision_geometry() -> None:
    from tools.routing_and_rules import route_segments_batch

    n_sig = _mk_net("SDA")
    n_pwr = _mk_net("+3.3V")
    ex_track = _mk_track("ex-1", "+3.3V", 0.0, 5.0, 10.0, 5.0, width_mm=0.2, layer=0)
    ex_pad = _mk_pad("4", "+3.3V", 20.0, 5.0, sx_mm=1.0, sy_mm=1.0)
    u1 = _mk_fp("U1", "IC", 20.0, 5.0, [ex_pad], layer=0)

    class _FakeBoard:
        def get_tracks(self): return [ex_track]
        def get_vias(self): return []
        def get_footprints(self): return [u1]
        def get_nets(self): return [n_sig, n_pwr]
        def get_layer_name(self, lid): return {0: "F.Cu", 31: "B.Cu"}.get(int(lid), "F.Cu")
        def create_items(self, _items): raise AssertionError("Should abort on collision")

    fake_rules = {
        "rules": {"min_clearance_mm": 0.2, "min_hole_clearance_mm": 0.25, "min_track_width_mm": 0.2, "min_via_diameter_mm": 0.6, "min_via_drill_mm": 0.3, "min_copper_edge_clearance_mm": 0.3},
        "netclasses": {"Default": {"track_width_mm": 0.2, "clearance_mm": 0.2, "via_diameter_mm": 0.6, "via_drill_mm": 0.3, "diff_pair_width_mm": 0.2, "diff_pair_gap_mm": 0.2}},
        "netclass_assignments": {},
        "netclass_patterns": [],
    }

    with (
        mock.patch("tools.routing_and_rules.connect", return_value=(None, _FakeBoard())),
        mock.patch("tools.routing_and_rules.resolve_net", side_effect=lambda _b, nm: n_sig if nm == "SDA" else n_pwr),
        mock.patch("tools.routing_and_rules.resolve_layer", return_value=0),
        mock.patch("tools.design_rules.load_project_rules_dict", return_value=fake_rules),
    ):
        raw = route_segments_batch(
            routes=[
                # route 0: clean segment 0 (well left of ex_track), then segment 1 runs 0.3 mm away center-to-center from ex_track (gap = 0.3 - 0.1 - 0.1 = 0.1 mm < 0.2 mm)
                {"net_name": "SDA", "layer": "F.Cu", "width_mm": 0.2, "waypoints_mm": [[-5.0, 5.3], [-2.0, 5.3], [8.0, 5.3]]},
                # route 1: segment 0 passes 0.65 mm from U1.4 pad center (half=0.5, track hw=0.1 -> gap=0.05 mm < 0.2 mm)
                {"net_name": "SDA", "layer": "F.Cu", "width_mm": 0.2, "waypoints_mm": [[18.0, 5.65], [22.0, 5.65]]},
            ],
            abort_on_collision=True,
        )

    assert "\n" not in raw
    res = json.loads(raw)
    assert res["status"] == "error"
    colls = res["collisions"]

    tr_hit = next(c for c in colls if c["kind"] == "track_vs_track")
    assert tr_hit["route_idx"] == 0
    assert tr_hit["seg_idx"] == 1
    assert tr_hit["net_name"] == "SDA"
    assert tr_hit["layer"] == "F.Cu"
    assert tr_hit["obstacle_type"] == "track"
    assert tr_hit["obstacle_net"] == "+3.3V"
    assert tr_hit["obstacle_ref"] is None
    assert len(tr_hit["obstacle_xy_mm"]) == 2
    assert tr_hit["obstacle_xy_mm"][1] == pytest.approx(5.0, abs=0.01)
    assert tr_hit["gap_mm"] == pytest.approx(0.1, abs=0.005)
    assert tr_hit["required_clearance_mm"] == pytest.approx(0.2, abs=0.001)
    assert tr_hit["clearance_deficit_mm"] == pytest.approx(0.1, abs=0.005)

    pad_hit = next(c for c in colls if c["kind"] == "track_vs_pad")
    assert pad_hit["route_idx"] == 1
    assert pad_hit["seg_idx"] == 0
    assert pad_hit["obstacle_type"] == "pad"
    assert pad_hit["obstacle_ref"] == "U1.4"
    assert pad_hit["obstacle_net"] == "+3.3V"
    assert pad_hit["gap_mm"] == pytest.approx(0.05, abs=0.005)
    assert pad_hit["required_clearance_mm"] == pytest.approx(0.2, abs=0.001)
    assert pad_hit["clearance_deficit_mm"] == pytest.approx(0.15, abs=0.005)


# ---------------------------------------------------------------------------
# 4. get_tracks_and_vias IDs + summary_only + surgical delete/push by item_ids
# ---------------------------------------------------------------------------

def test_tracks_vias_ids_summary_only_and_surgical_item_ids() -> None:
    from tools.routing_and_rules import delete_tracks_and_vias, get_tracks_and_vias, push_tracks_and_vias

    t1 = _mk_track("trk-001", "SDA", 0.0, 0.0, 5.0, 0.0)
    t2 = _mk_track("trk-002", "SDA", 5.0, 0.0, 5.0, 5.0)
    t3 = _mk_track("trk-003", "SCL", 10.0, 10.0, 15.0, 10.0)
    v1 = _mk_via("via-001", "SDA", 5.0, 5.0)
    v2 = _mk_via("via-002", "SCL", 15.0, 10.0)

    removed: list = []
    updated: list = []

    class _FakeBoard:
        def get_tracks(self): return [t1, t2, t3]
        def get_vias(self): return [v1, v2]
        def get_selection(self): return []
        def get_layer_name(self, lid): return "F.Cu"
        def begin_commit(self): return SimpleNamespace()
        def push_commit(self, _c, _m=""): pass
        def drop_commit(self, _c): pass
        def remove_items(self, items): removed.extend(items)
        def update_items(self, items): updated.extend(items)

    b = _FakeBoard()
    with mock.patch("tools.routing_and_rules.connect", return_value=(None, b)):
        full_raw = get_tracks_and_vias()
        assert "\n" not in full_raw
        full = json.loads(full_raw)
        assert [t["id"] for t in full["tracks_sample"]] == ["trk-001", "trk-002", "trk-003"]
        assert [v["id"] for v in full["vias_sample"]] == ["via-001", "via-002"]

        summ_raw = get_tracks_and_vias(summary_only=True)
        summ = json.loads(summ_raw)
        assert summ["summary_only"] is True
        assert summ["track_count"] == 3 and summ["via_count"] == 2
        assert "tracks_sample" not in summ and "vias_sample" not in summ
        assert len(summ_raw) < len(full_raw)

        # Surgical push of trk-001 by ID only (should stretch connected neighbor trk-002, ignore trk-003)
        push_res = json.loads(push_tracks_and_vias(dx_mm=1.0, dy_mm=0.0, item_ids=["trk-001"]))
        assert push_res["status"] == "ok"
        assert push_res["pushed_tracks"] == 1
        assert push_res["neighbor_segments_stretched"] == 1
        assert {it._proto.id.value for it in updated} == {"trk-001", "trk-002"}

        # Surgical delete of ONLY trk-002 and via-001 by item_ids
        del_res = json.loads(delete_tracks_and_vias(item_ids=["trk-002", "via-001"]))
        assert del_res["status"] == "ok"
        assert del_res["tracks_deleted"] == 1
        assert del_res["vias_deleted"] == 1
        assert {it._proto.id.value for it in removed} == {"trk-002", "via-001"}


# ---------------------------------------------------------------------------
# 5. verify_drc_and_erc + compute_drc_delta pos_mm & compact mode
# ---------------------------------------------------------------------------

def test_drc_preserves_pos_mm_and_compact_mode() -> None:
    from tools.design_rules import compute_drc_delta, verify_drc_and_erc

    viol = {
        "type": "clearance",
        "severity": "error",
        "description": "Clearance violation (netclass 'Default' clearance 0.2000 mm; actual 0.1100 mm)",
        "items": [
            {"description": "Pad 2 [GND] of C5 on F.Cu", "pos": {"x": 42.125, "y": 19.875}},
            {"description": "Track [+3.3V] on F.Cu", "pos": {"x": 42.3, "y": 19.9}},
        ],
    }
    unconn = {
        "type": "unconnected_items",
        "severity": "error",
        "description": "Unconnected items",
        "items": [
            {"description": "Pad 1 [SDA] of U1 on F.Cu", "pos": {"x": 55.5, "y": 30.25}},
            {"description": "Pad 2 [SDA] of R4 on F.Cu", "pos": {"x": 60.0, "y": 30.25}},
        ],
    }

    before = {
        "violation_count": 0, "error_count": 0, "warning_count": 0, "unconnected_count": 0,
        "violation_counts": {}, "unconnected_counts": {}, "violation_sigs": {}, "unconnected_sigs": {},
    }
    after = {
        "violation_count": 1, "error_count": 1, "warning_count": 0, "unconnected_count": 1,
        "violation_counts": {"v1": 1}, "unconnected_counts": {"u1": 1},
        "violation_sigs": {"v1": viol}, "unconnected_sigs": {"u1": unconn},
    }

    delta = compute_drc_delta(before, after)
    assert delta["verdict"] == "FAIL"
    assert delta["added_violations"][0]["pos_mm"] == [42.125, 19.875]
    assert delta["added_unconnected"][0]["pos_mm"] == [55.5, 30.25]

    with (
        mock.patch("tools.design_rules.connect", return_value=(None, SimpleNamespace(name="B"))),
        mock.patch("tools.design_rules.snapshot_drc_signatures", return_value=after),
    ):
        raw_compact = verify_drc_and_erc(include_erc=False, compact=True)
        raw_verbose = verify_drc_and_erc(include_erc=False, compact=False)

    assert "\n" not in raw_compact
    comp = json.loads(raw_compact)
    assert comp["overall_verdict"] == "FAIL"
    sv = comp["pcb_drc"]["sample_violations"][0]
    assert sv["type"] == "clearance"
    assert sv["severity"] == "error"
    assert sv["pos_mm"] == [42.125, 19.875]
    assert "desc" in sv and "C5.2 [GND]" in sv["desc"]
    su = comp["pcb_drc"]["sample_unconnected"][0]
    assert su["pos_mm"] == [55.5, 30.25]
    assert "desc" in su
    assert len(raw_compact) < len(raw_verbose)


# ---------------------------------------------------------------------------
# 6. get_net_connections, find_footprints, inspect_region payload caps & compact JSON
# ---------------------------------------------------------------------------

def test_payload_caps_and_compact_json_on_large_board() -> None:
    from tools.placement import find_footprints, get_net_connections
    from tools.spatial_and_vision import inspect_region

    fps = []
    for i in range(75):
        x = 5.0 + (i % 15) * 3.0
        y = 5.0 + (i // 15) * 3.0
        pads = [_mk_pad("1", "GND", x, y)]
        if i < 3:
            pads.append(_mk_pad("2", "SDA", x + 0.5, y))
        fps.append(_mk_fp(f"C{i+1}", "100nF", x, y, pads))

    class _LargeBoard:
        name = "LargeBoard"
        def get_footprints(self): return fps
        def get_zones(self): return []
        def get_item_bounding_box(self, item): return getattr(item, "_bbox", None)
        def get_layer_name(self, _lid): return "F.Cu"

    b = _LargeBoard()
    with (
        mock.patch("tools.placement.connect", return_value=(None, b)),
        mock.patch("tools.spatial_and_vision.connect", return_value=(None, b)),
        mock.patch("tools.spatial_and_vision.get_board_bounds_mm", return_value=(0.0, 0.0, 60.0, 30.0)),
        mock.patch("tools.ipc_client.get_board_bounds_mm", return_value=(0.0, 0.0, 60.0, 30.0)),
    ):
        # get_net_connections with net_query="" caps GND at 25 pads, keeps SDA intact
        nc_all_raw = get_net_connections(net_query="")
        assert "\n" not in nc_all_raw
        nc_all = json.loads(nc_all_raw)
        gnd_entry = nc_all["nets"]["GND"]
        assert isinstance(gnd_entry, dict)
        assert gnd_entry["pad_count"] == 75
        assert gnd_entry["truncated"] is True
        assert len(gnd_entry["pads"]) == 25
        assert isinstance(nc_all["nets"]["SDA"], list) and len(nc_all["nets"]["SDA"]) == 3

        # Querying specific net returns ALL 75 pads
        nc_gnd = json.loads(get_net_connections(net_query="GND"))
        assert isinstance(nc_gnd["nets"]["GND"], list) and len(nc_gnd["nets"]["GND"]) == 75

        # Explicit limit_pads_per_net=0 returns ALL 75 pads even with net_query=""
        nc_unlim = json.loads(get_net_connections(net_query="", limit_pads_per_net=0))
        assert isinstance(nc_unlim["nets"]["GND"], list) and len(nc_unlim["nets"]["GND"]) == 75

        # find_footprints defaults to limit=60
        ff_raw = find_footprints()
        assert "\n" not in ff_raw
        ff = json.loads(ff_raw)
        assert ff["count"] == 75 and ff["truncated"] is True and len(ff["matches"]) == 60

        # inspect_region defaults to include_pads=False and caps parts at 40 sorted by distance to center
        reg_raw = inspect_region(center_uv=[50.0, 50.0], radius_uv=50.0)
        assert "\n" not in reg_raw
        reg = json.loads(reg_raw)
        assert reg["parts_count"] == 75
        assert reg["truncated"] is True
        assert len(reg["parts"]) == 40
        assert "pads" not in reg["parts"][0]
        # Verify sorted ascending by distance to center (30.0, 15.0)
        cx, cy = reg["center_mm"]
        dists = [math.hypot(p["x_mm"] - cx, p["y_mm"] - cy) for p in reg["parts"]]
        assert dists == sorted(dists)
