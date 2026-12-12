"""Tests for optimize_orientations (rotation + pull-up pair swaps) and deferred test-point placement."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from kipy.board_types import Net
from kipy.geometry import Angle, Vector2
from kipy.util.units import from_mm, to_mm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import placement  # noqa: E402


def _fp(ref: str, x: float, y: float, w: float, h: float, pads, fp_name: str = "R_0603", pad_mm: float = 0.8, locked=False):
    pad_objs = []
    for num, net_name, px, py in pads:
        pad_objs.append(
            SimpleNamespace(
                number=num,
                net=SimpleNamespace(name=net_name) if net_name else None,
                position=Vector2.from_xy_mm(px, py),
                padstack=SimpleNamespace(
                    copper_layers=[SimpleNamespace(size=Vector2.from_xy_mm(pad_mm, pad_mm))],
                    drill=SimpleNamespace(diameter=Vector2.from_xy_mm(0.0, 0.0)),
                ),
            )
        )
    return SimpleNamespace(
        reference_field=SimpleNamespace(text=SimpleNamespace(value=ref)),
        value_field=SimpleNamespace(text=SimpleNamespace(value="V")),
        position=Vector2.from_xy_mm(x, y),
        orientation=Angle.from_degrees(0.0),
        layer=0,
        locked=locked,
        definition=SimpleNamespace(id=SimpleNamespace(name=fp_name), pads=pad_objs),
        _bb=SimpleNamespace(pos=Vector2.from_xy_mm(x - w / 2.0, y - h / 2.0), size=Vector2.from_xy_mm(w, h)),
    )


def _track(net: str, sx, sy, ex, ey, w=0.25, layer=0):
    n = Net()
    n.name = net
    return SimpleNamespace(
        net=n, layer=layer, width=from_mm(w), start=Vector2.from_xy_mm(sx, sy), end=Vector2.from_xy_mm(ex, ey)
    )


class _Board:
    def __init__(self, fps, tracks=(), vias=()):
        self.fps = list(fps)
        self.tracks = list(tracks)
        self.vias = list(vias)
        self.updated: list = []
        self.created: list = []

    def get_footprints(self):
        return self.fps

    def get_tracks(self):
        return self.tracks

    def get_vias(self):
        return self.vias

    def get_zones(self):
        return []

    def get_item_bounding_box(self, item):
        return getattr(item, "_bb", None)

    def get_layer_name(self, lid):
        return {0: "F.Cu", 31: "B.Cu", 2: "B.Cu"}.get(int(lid), "F.Cu")

    def update_items(self, items):
        self.updated.extend(items)

    def create_items(self, items):
        self.created.extend(items)


def _run_orient(board, edge=(0.0, 0.0, 100.0, 100.0), **kw):
    with (
        mock.patch("tools.placement.connect", return_value=(None, board)),
        mock.patch("tools.placement._get_board_edge_bbox", return_value=edge),
    ):
        return json.loads(placement.optimize_orientations(**kw))


def test_backwards_two_pin_fuse_is_rotated_180():
    # J1.1 (VIN_RAW) -> F1 -> D9 ; F1 is placed backwards (VIN_RAW pad faces D9).
    j1 = _fp("J1", 10.0, 11.25, 2.0, 4.5, [("1", "VIN_RAW", 10.0, 10.0), ("2", "GND", 10.0, 12.5)], "TerminalBlock", locked=True)
    f1 = _fp("F1", 15.0, 10.0, 3.0, 1.5, [("1", "VIN_FUSED", 14.0, 10.0), ("2", "VIN_RAW", 16.0, 10.0)], "Fuse_1206")
    d9 = _fp("D9", 20.0, 10.0, 3.0, 1.5, [("1", "VIN_FUSED", 19.0, 10.0), ("2", "+12V", 21.0, 10.0)], "D_SMA")
    board = _Board([j1, f1, d9])
    res = _run_orient(board, edge=(0.0, 0.0, 50.0, 50.0))
    assert res["status"] == "ok"
    by_ref = {c["ref"]: c for c in res["changes"]}
    assert "F1" in by_ref, res
    assert by_ref["F1"]["new_rot"] == 180.0
    assert "J1" not in by_ref
    assert res["total_cost_after_mm"] < res["total_cost_before_mm"]
    assert res["applied"] is True and f1 in board.updated
    assert abs(float(f1.orientation.degrees)) == 180.0
    # rotation about its own center: position unchanged for a symmetric 2-pin part
    assert abs(to_mm(f1.position.x) - 15.0) < 1e-6 and abs(to_mm(f1.position.y) - 10.0) < 1e-6


def test_dry_run_does_not_touch_board():
    f1 = _fp("F1", 15.0, 10.0, 3.0, 1.5, [("1", "VIN_FUSED", 14.0, 10.0), ("2", "VIN_RAW", 16.0, 10.0)], "Fuse_1206")
    j1 = _fp("J1", 10.0, 11.25, 2.0, 4.5, [("1", "VIN_RAW", 10.0, 10.0)], "TB", locked=True)
    d9 = _fp("D9", 20.0, 10.0, 3.0, 1.5, [("1", "VIN_FUSED", 19.0, 10.0), ("2", "+12V", 21.0, 10.0)], "D_SMA", locked=True)
    board = _Board([j1, f1, d9])
    res = _run_orient(board, edge=(0.0, 0.0, 50.0, 50.0), dry_run=True)
    assert res["changes"] and res["changes"][0]["ref"] == "F1"
    assert board.updated == [] and float(f1.orientation.degrees) == 0.0


def test_pullup_pair_swap_fixes_crossed_scl_sda():
    u9 = _fp(
        "U9", 50.0, 50.0, 3.0, 5.0,
        [("1", "SCL", 49.0, 48.0), ("2", "SDA", 51.0, 48.0), ("3", "+3.3V", 50.0, 52.0), ("4", "GND", 51.0, 52.0)],
        "SHT40",
    )
    # R20 = SCL pull-up sits on the RIGHT (above SDA pin), R21 = SDA pull-up on the LEFT -> airwires cross.
    r20 = _fp("R20", 51.5, 44.0, 1.5, 3.0, [("1", "+3.3V", 51.5, 43.0), ("2", "SCL", 51.5, 45.0)])
    r21 = _fp("R21", 48.5, 44.0, 1.5, 3.0, [("1", "+3.3V", 48.5, 43.0), ("2", "SDA", 48.5, 45.0)])
    board = _Board([u9, r20, r21])
    res = _run_orient(board)
    by_ref = {c["ref"]: c for c in res["changes"]}
    assert by_ref.get("R20", {}).get("swapped_with") == "R21", res
    assert by_ref.get("R21", {}).get("swapped_with") == "R20", res
    assert res["crossings_before"] >= 1
    assert res["crossings_after"] < res["crossings_before"]
    # R20 now on the left (SCL side), R21 on the right
    assert to_mm(r20.position.x) < 50.0 < to_mm(r21.position.x)


def test_rotation_avoids_foreign_track_under_pad():
    # Rotating R1 by 90 deg would shorten the airwire but drops a pad on a foreign-net track -> must be rejected.
    def _parts():
        r1 = _fp("R1", 20.0, 20.0, 3.0, 1.5, [("1", "A", 19.0, 20.0), ("2", "B", 21.0, 20.0)])
        u1 = _fp("U1", 20.0, 14.0, 2.0, 2.0, [("1", "A", 20.0, 14.0), ("2", "B", 20.0, 26.0)], locked=True)
        return [r1, u1]

    # Without the track the optimizer turns R1 vertical (A up, B down)
    free = _run_orient(_Board(_parts()), dry_run=True)
    assert [c["new_rot"] for c in free["changes"] if c["ref"] == "R1"] in ([90.0], [270.0]), free
    # With a foreign track under the would-be top pad, the rotation is rejected
    blocker = _track("OTHER", 15.0, 19.0, 25.0, 19.0)
    res = _run_orient(_Board(_parts(), tracks=[blocker]), dry_run=True)
    assert not [c for c in res["changes"] if c["ref"] == "R1" and c["new_rot"] in (90.0, 270.0)], res


def test_crossing_counter():
    wires = [
        ("A", (0.0, 0.0), (10.0, 10.0)),
        ("B", (0.0, 10.0), (10.0, 0.0)),  # crosses A
        ("A", (0.0, 10.0), (10.0, 0.5)),  # same net as A-wire -> crossing with A ignored; crosses nothing else (colinear-ish with B? no)
        ("C", (20.0, 0.0), (30.0, 0.0)),  # far away
        ("D", (10.0, 10.0), (20.0, 20.0)),  # shares endpoint with A -> touching is not a crossing
    ]
    n = placement._count_airwire_crossings(wires)
    # A1xB = 1 ; second A wire vs B: both start at (0,10) -> touching, not crossing
    assert n == 1
    assert placement._count_airwire_crossings([("X", (0, 0), (1, 1)), ("Y", (0, 1), (1, 0))]) == 1
    assert placement._count_airwire_crossings([("X", (0, 0), (1, 1)), ("X", (0, 1), (1, 0))]) == 0


def test_optimizer_is_fast_for_100_parts():
    rnd = random.Random(7)
    fps = []
    for i in range(100):
        x, y = 10.0 + (i % 10) * 6.0, 10.0 + (i // 10) * 6.0
        na, nb = f"N{rnd.randint(0, 40)}", f"N{rnd.randint(0, 40)}"
        fps.append(_fp(f"R{i+1}", x, y, 2.6, 1.2, [("1", na, x - 0.8, y), ("2", nb, x + 0.8, y)]))
    tracks = [_track(f"N{rnd.randint(0, 40)}", 5.0, 13.0 + k * 6.0, 70.0, 13.0 + k * 6.0) for k in range(10)]
    board = _Board(fps, tracks=tracks)
    res = _run_orient(board, dry_run=True)
    assert res["status"] == "ok"
    assert res["elapsed_s"] < 3.0, res["elapsed_s"]
    assert res["total_cost_after_mm"] <= res["total_cost_before_mm"]


def test_place_test_point_avoids_foreign_tracks_and_stubs_to_net():
    tp1 = _fp("TP1", 100.0, 100.0, 1.5, 1.5, [("1", "SIG", 100.0, 100.0)], "TestPoint_Pad_1.0x1.0mm", pad_mm=1.0)
    sig = _track("SIG", 10.0, 10.0, 20.0, 10.0)
    other = _track("OTHER", 10.0, 12.0, 20.0, 12.0)
    other2 = _track("OTHER2", 5.0, 7.0, 25.0, 7.0)
    board = _Board([tp1], tracks=[sig, other, other2])
    with (
        mock.patch("tools.placement.connect", return_value=(None, board)),
        mock.patch("tools.placement._get_board_edge_bbox", return_value=(0.0, 0.0, 40.0, 40.0)),
    ):
        res = json.loads(placement.place_test_points(min_clearance_mm=1.0, max_stub_mm=6.0))
    assert res["status"] == "ok" and len(res["placed"]) == 1, res
    rec = res["placed"][0]
    px, py = rec["pad_mm"]
    R = 0.75
    for tr in (other, other2):
        d = placement._pt_seg_dist_mm(px, py, to_mm(tr.start.x), to_mm(tr.start.y), to_mm(tr.end.x), to_mm(tr.end.y))
        assert d >= R + 0.125 + 1.0 - 1e-6, (rec, d)
    assert rec["stub_length_mm"] <= 6.0
    sx, sy = rec["stub_start_mm"]
    assert abs(sy - 10.0) < 1e-6 and 10.0 - 1e-6 <= sx <= 20.0 + 1e-6  # stub starts on the SIG track
    assert tp1 in board.updated
    assert abs(to_mm(tp1.position.x) - px) < 1e-6 and abs(to_mm(tp1.position.y) - py) < 1e-6
    if rec["stub_length_mm"] > 0.01:
        assert rec["stub_routed"] and board.created
        assert all(t.net.name == "SIG" for t in board.created)


def test_place_test_point_dry_run_and_no_copper():
    tp2 = _fp("TP2", 100.0, 100.0, 1.5, 1.5, [("1", "LONELY", 100.0, 100.0)], "TestPoint", pad_mm=1.0)
    board = _Board([tp2])
    with (
        mock.patch("tools.placement.connect", return_value=(None, board)),
        mock.patch("tools.placement._get_board_edge_bbox", return_value=(0.0, 0.0, 40.0, 40.0)),
    ):
        res = json.loads(placement.place_test_points(dry_run=True))
    assert res["placed"] == [] and res["failed"][0]["ref"] == "TP2"
    assert board.updated == []


def test_place_offboard_parts_defers_test_points():
    r1 = _fp("R1", 120.0, 120.0, 2.6, 1.2, [("1", "A", 119.2, 120.0), ("2", "B", 120.8, 120.0)])
    tp1 = _fp("TP1", 130.0, 130.0, 1.5, 1.5, [("1", "A", 130.0, 130.0)], "TestPoint", pad_mm=1.0)
    tp3 = _fp("TP3", 132.0, 130.0, 1.5, 1.5, [("1", "B", 132.0, 130.0)], "TestPoint", pad_mm=1.0)
    board = _Board([r1, tp1, tp3])
    with (
        mock.patch("tools.placement.connect", return_value=(None, board)),
        mock.patch("tools.placement._get_board_edge_bbox", return_value=(0.0, 0.0, 40.0, 40.0)),
    ):
        res = json.loads(placement.place_offboard_parts(refill_zones=False))
    assert res["status"] == "ok"
    assert sorted(res["deferred_test_points"]) == ["TP1", "TP3"]
    assert "place_test_points" in res["deferred_hint"]
    assert [p["ref"] for p in res["placed"]] == ["R1"]
    assert tp1 not in board.updated and tp3 not in board.updated
    assert "orientation_optimization" in res

    # Opt-out places them too
    board2 = _Board([
        _fp("R1", 120.0, 120.0, 2.6, 1.2, [("1", "A", 119.2, 120.0), ("2", "B", 120.8, 120.0)]),
        _fp("TP1", 130.0, 130.0, 1.5, 1.5, [("1", "A", 130.0, 130.0)], "TestPoint", pad_mm=1.0),
    ])
    with (
        mock.patch("tools.placement.connect", return_value=(None, board2)),
        mock.patch("tools.placement._get_board_edge_bbox", return_value=(0.0, 0.0, 40.0, 40.0)),
    ):
        res2 = json.loads(placement.place_offboard_parts(refill_zones=False, defer_test_points=False, optimize_rotation=False))
    assert sorted(p["ref"] for p in res2["placed"]) == ["R1", "TP1"]
    assert res2["deferred_test_points"] == []


def test_pack_cluster_defers_test_points():
    from tools import spatial_solvers

    u1 = _fp("U1", 20.0, 20.0, 4.0, 4.0, [("1", "A", 19.0, 20.0), ("2", "B", 21.0, 20.0), ("3", "C", 20.0, 21.0), ("4", "D", 20.0, 19.0)], "SOIC")
    tp1 = _fp("TP1", 80.0, 80.0, 1.5, 1.5, [("1", "A", 80.0, 80.0)], "TestPoint", pad_mm=1.0)
    board = _Board([u1, tp1])
    with mock.patch("tools.spatial_solvers.connect", return_value=(None, board)):
        res = json.loads(spatial_solvers.pack_cluster("U1", ["TP1"]))
    assert res["status"] == "ok" and res["deferred_test_points"] == ["TP1"]
    assert res["packed_count"] == 0


def test_optimize_orientations_skips_large_magnetic():
    # L1 (12x12 mm = 144 mm^2 >= 25 mm^2) would benefit from 180-deg flip, but must be skipped when refs=None;
    # meanwhile passive R1 in the same call still flips to untangle its airwire.
    l1 = _fp("L1", 50.0, 50.0, 12.0, 12.0, [("1", "SW", 45.0, 50.0), ("2", "+5V", 55.0, 50.0)])
    u1 = _fp("U1", 65.0, 50.0, 4.0, 4.0, [("1", "SW", 65.0, 48.0), ("2", "+5V", 35.0, 50.0)], locked=True)
    r1 = _fp("R1", 50.0, 20.0, 2.6, 1.2, [("1", "B", 49.0, 20.0), ("2", "A", 51.0, 20.0)])
    u2 = _fp("U2", 30.0, 20.0, 2.0, 2.0, [("1", "A", 30.0, 20.0)], locked=True)
    u3 = _fp("U3", 70.0, 20.0, 2.0, 2.0, [("1", "B", 70.0, 20.0)], locked=True)
    res = _run_orient(_Board([l1, u1, r1, u2, u3]), dry_run=True)
    changed_refs = {c["ref"] for c in res["changes"]}
    assert "L1" not in changed_refs, res
    assert "R1" in changed_refs, res


def test_place_test_points_stub_avoids_keepout_zone(tmp_path):
    # Keepout band at y in [10, 13] separates TP spots north of the keepout from sig_blocked at y=14.
    # 1) When ONLY sig_blocked exists and y >= 13 is blocked, place_test_points must refuse to draw a keepout-crossing stub.
    # 2) When sig_clear at y=5 is also reachable (offset past an OTHER blocker at y=5.5), it draws the clean north stub!
    import contextlib

    tp1 = _fp("TP1", 100.0, 100.0, 1.5, 1.5, [("1", "SIG", 100.0, 100.0)], "TestPoint_Pad_1.0x1.0mm", pad_mm=1.0)
    sig_blocked = _track("SIG", 10.0, 14.0, 20.0, 14.0)
    blockers_south = [_track("OTHER", 5.0, yy, 25.0, yy) for yy in (14.2, 16.0, 18.0, 20.0)]
    ko_pcb = tmp_path / "tp_ko.kicad_pcb"
    ko_pcb.write_text(
        '(kicad_pcb (version 20241229)\n'
        '  (zone (net "") (layers "F.Cu" "B.Cu") (hatch edge 0.5)\n'
        '    (keepout (tracks not_allowed) (vias not_allowed) (pads allowed) (copperpour not_allowed) (footprints allowed))\n'
        '    (polygon (pts (xy 0 10) (xy 40 10) (xy 40 13) (xy 0 13)))\n'
        '  )\n'
        ')\n',
        encoding="utf-8",
    )

    @contextlib.contextmanager
    def _snap(_b):
        yield ko_pcb

    board_only_blocked = _Board([tp1], tracks=[sig_blocked, *blockers_south])
    with (
        mock.patch("tools.placement.connect", return_value=(None, board_only_blocked)),
        mock.patch("tools.placement._get_board_edge_bbox", return_value=(0.0, 0.0, 40.0, 40.0)),
        mock.patch("tools.ipc_client.temp_board_snapshot", _snap),
    ):
        r_blk = json.loads(placement.place_test_points(min_clearance_mm=0.5, max_stub_mm=6.0))
    assert r_blk["status"] == "ok" and len(r_blk["placed"]) == 1, r_blk
    assert r_blk["placed"][0]["stub_path_clear"] is False
    assert r_blk["placed"][0]["stub_routed"] is False  # never drew across y=[10, 13]

    # Case 2: add sig_clear at y=5.0 + OTHER blocker at y=4.2 (0.8 mm away: clear of stub at y=5->6.5, blocks TP body on y=5)
    sig_clear = _track("SIG", 10.0, 5.0, 20.0, 5.0)
    other_near = _track("OTHER2", 5.0, 4.2, 25.0, 4.2)
    board_with_clear = _Board([tp1], tracks=[sig_blocked, *blockers_south, sig_clear, other_near])
    with (
        mock.patch("tools.placement.connect", return_value=(None, board_with_clear)),
        mock.patch("tools.placement._get_board_edge_bbox", return_value=(0.0, 0.0, 40.0, 40.0)),
        mock.patch("tools.ipc_client.temp_board_snapshot", _snap),
    ):
        res = json.loads(placement.place_test_points(min_clearance_mm=0.5, max_stub_mm=6.0))
    assert res["status"] == "ok" and len(res["placed"]) == 1, res
    rec = res["placed"][0]
    assert rec["stub_path_clear"] is True and rec["stub_routed"] is True, rec
    assert abs(rec["stub_start_mm"][1] - 5.0) < 1e-3, rec
    assert rec["pad_mm"][1] <= 9.5, rec
