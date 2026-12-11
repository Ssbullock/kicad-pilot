"""Regression tests for full-board placement & routing quality upgrades."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from kipy.board_types import Net, Track, Via
from kipy.geometry import Angle, Vector2
from kipy.util.units import from_mm, to_mm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _fake_fp(ref: str, x: float, y: float, w: float, h: float, pads: list[tuple[str, str, float, float, str]], fp_name: str = "R_0603"):
    pad_objs = []
    for num, net_name, px, py, ptype in pads:
        pad_objs.append(
            SimpleNamespace(
                number=num,
                net=SimpleNamespace(name=net_name) if net_name else None,
                position=Vector2.from_xy_mm(px, py),
                size=Vector2.from_xy_mm(0.8, 0.8),
                pad_type=ptype,
                orientation=Angle.from_degrees(0.0),
                padstack=SimpleNamespace(
                    copper_layers=[SimpleNamespace(size=Vector2.from_xy_mm(0.8, 0.8))],
                    drill=SimpleNamespace(diameter=Vector2.from_xy_mm(1.0 if "TH" in ptype else 0.0, 1.0 if "TH" in ptype else 0.0)),
                ),
            )
        )
    attrs = SimpleNamespace(size=Vector2.from_xy_mm(1.0, 1.0), stroke_width=from_mm(0.15), angle=Angle.from_degrees(0.0))
    rf_text = SimpleNamespace(value=ref, position=Vector2.from_xy_mm(x, y), attributes=attrs)
    vf = SimpleNamespace(visible=True, text=SimpleNamespace(value="VAL"))
    return SimpleNamespace(
        reference_field=SimpleNamespace(text=rf_text),
        value_field=vf,
        position=Vector2.from_xy_mm(x, y),
        orientation=Angle.from_degrees(0.0),
        layer=0,
        locked=False,
        definition=SimpleNamespace(id=SimpleNamespace(name=fp_name), pads=pad_objs),
        _bb=SimpleNamespace(pos=Vector2.from_xy_mm(x - w / 2.0, y - h / 2.0), size=Vector2.from_xy_mm(w, h)),
    )


def test_body_avoidance_keepouts_skip_target_nets_and_guard_unrelated_diode(tmp_path: Path) -> None:
    from tools.autoroute import _build_body_avoidance_pcb_copy

    d3 = _fake_fp("D3", 229.0, 112.9, 7.4, 4.5, [("1", "+5V", 226.5, 112.9, "PT_SMD"), ("2", "Net-(D3-A)", 231.5, 112.9, "PT_SMD")], "D_SMB")
    d4 = _fake_fp("D4", 237.5, 108.8, 4.2, 3.6, [("1", "USBD-", 236.5, 108.0, "PT_SMD"), ("3", "USBD+", 236.5, 109.6, "PT_SMD")], "SOT-23-6")
    board = SimpleNamespace(
        get_footprints=lambda: [d3, d4],
        get_item_bounding_box=lambda fp: fp._bb,
        get_layer_name=lambda l: "F.Cu",
    )
    in_pcb = tmp_path / "in.kicad_pcb"
    out_pcb = tmp_path / "out.kicad_pcb"
    in_pcb.write_text('(kicad_pcb (version 20240108)\n)\n', encoding="utf-8")

    cnt = _build_body_avoidance_pcb_copy(in_pcb, board, {"usbd+", "usbd-"}, out_pcb)
    assert cnt == 1
    out_txt = out_pcb.read_text(encoding="utf-8")
    assert "_kp_body_avoid_D3" in out_txt
    assert "_kp_body_avoid_D4" not in out_txt


def test_tidy_silkscreen_resolves_stacked_neighbor_labels_without_overlap() -> None:
    from tools.pcb_advanced import tidy_silkscreen

    r20 = _fake_fp("R20", 156.2, 118.5, 3.0, 1.5, [("1", "+3.3V", 155.2, 118.5, "PT_SMD"), ("2", "SCL", 157.2, 118.5, "PT_SMD")])
    r21 = _fake_fp("R21", 156.2, 120.5, 3.0, 1.5, [("1", "+3.3V", 155.2, 120.5, "PT_SMD"), ("2", "SDA", 157.2, 120.5, "PT_SMD")])

    class _FakeBoard:
        def get_footprints(self): return [r20, r21]
        def get_vias(self): return []
        def get_zones(self): return []
        def get_item_bounding_box(self, fp): return fp._bb
        def update_items(self, items): pass

    b = _FakeBoard()
    with (
        mock.patch("tools.pcb_advanced.connect", return_value=(None, b)),
        mock.patch("tools.pcb_advanced.live_commit", return_value=mock.MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: None)),
        mock.patch("tools.placement._get_board_edge_bbox", return_value=(150.0, 100.0, 200.0, 150.0)),
    ):
        res = json.loads(tidy_silkscreen())
    assert res["status"] == "ok"
    p20 = (to_mm(r20.reference_field.text.position.x), to_mm(r20.reference_field.text.position.y))
    p21 = (to_mm(r21.reference_field.text.position.x), to_mm(r21.reference_field.text.position.y))
    dist = ((p20[0] - p21[0]) ** 2 + (p20[1] - p21[1]) ** 2) ** 0.5
    assert dist >= 1.5, f"R20 and R21 silkscreen labels still collided: {p20} vs {p21}"


def test_audit_placement_catches_tall_tht_gap_screw_head_and_buck_loop() -> None:
    from tools.placement_audit import audit_placement

    j1 = _fake_fp("J1", 240.0, 137.0, 14.0, 10.0, [("1", "VIN", 237.0, 137.0, "PT_PTH"), ("2", "GND", 243.0, 137.0, "PT_PTH"), ("3", "", 240.0, 133.0, "PT_PTH")], "CUI_PJ-002A")
    f1 = _fake_fp("F1", 238.5, 130.5, 5.0, 3.0, [("1", "D9_A", 236.5, 130.5, "PT_SMD"), ("2", "VIN", 240.5, 130.5, "PT_SMD")], "Fuse_1812")
    h4 = _fake_fp("H4", 245.0, 180.0, 6.0, 6.0, [("", "", 245.0, 180.0, "PT_NPTH")], "MountingHole_3.2mm_M3")
    tp9 = _fake_fp("TP9", 242.5, 180.0, 1.5, 1.5, [("1", "PH+", 242.5, 180.0, "PT_SMD")], "TestPoint_Pad_D1.5mm")
    u1 = _fake_fp("U1", 210.0, 120.0, 10.0, 10.0, [("2", "SW_NODE", 210.0, 120.0, "PT_SMD")], "TO-263-5")
    l1 = _fake_fp("L1", 222.0, 120.0, 12.0, 12.0, [("1", "SW_NODE", 220.0, 120.0, "PT_SMD")], "L_Bourns_SRR1260")
    d2 = _fake_fp("D2", 230.0, 120.0, 5.0, 4.0, [("1", "SW_NODE", 229.0, 120.0, "PT_SMD")], "D_SMB")

    fps = [j1, f1, h4, tp9, u1, l1, d2]
    b = SimpleNamespace(
        get_footprints=lambda: fps,
        get_item_bounding_box=lambda fp, include_text=False: fp._bb,
        get_layer_name=lambda l: "F.Cu",
    )
    with (
        mock.patch("tools.placement_audit.connect", return_value=(None, b)),
        mock.patch("tools.placement_audit.get_board_bounds_mm", return_value=(151.0, 87.0, 251.0, 185.0)),
    ):
        rep = json.loads(audit_placement())
    assert any(w["smt_ref"] == "F1" and w["tall_tht_ref"] == "J1" for w in rep["tall_tht_dfa_warnings"])
    assert any(w["ref"] == "TP9" and w["hole"] == "H4" for w in rep["screw_head_warnings"])
    assert any(w["net"] == "SW_NODE" for w in rep["switch_node_warnings"])


def test_audit_power_rails_flags_mixed_widths_and_short_hop_vias() -> None:
    from tools.design_review import audit_power_rails

    def _mk_net(net_name: str) -> Net:
        n = Net()
        n.name = net_name
        return n

    def _trk(net_name: str, w_mm: float):
        t = Track()
        t.net = _mk_net(net_name)
        t.width = from_mm(w_mm)
        return t

    def _via(net_name: str, x: float, y: float):
        v = Via()
        v.net = _mk_net(net_name)
        v.position = Vector2.from_xy_mm(x, y)
        return v

    u1 = _fake_fp("U1", 10.0, 10.0, 4.0, 4.0, [("1", "+12V", 10.0, 10.0, "PT_SMD"), ("2", "SIG1", 12.0, 10.0, "PT_SMD")])
    tracks = [_trk("+12V", 0.4), _trk("+12V", 0.6), _trk("+12V", 1.0)]
    vias = [_via("SIG1", 20.0, 20.0), _via("SIG1", 21.3, 20.0)]
    b = SimpleNamespace(
        get_tracks=lambda: tracks,
        get_vias=lambda: vias,
        get_zones=lambda: [],
        get_footprints=lambda: [u1],
    )
    fake_rules = {
        "rules": {
            "min_track_width_mm": 0.2,
            "min_clearance_mm": 0.2,
            "min_via_diameter_mm": 0.6,
            "min_via_drill_mm": 0.3,
            "min_copper_edge_clearance_mm": 0.3,
        },
        "netclasses": {
            "Default": {"track_width_mm": 0.2, "clearance_mm": 0.2, "via_diameter_mm": 0.6, "via_drill_mm": 0.3, "diff_pair_width_mm": 0.2, "diff_pair_gap_mm": 0.2},
            "12V Power": {"track_width_mm": 1.5, "clearance_mm": 0.2, "via_diameter_mm": 0.6, "via_drill_mm": 0.3, "diff_pair_width_mm": 0.2, "diff_pair_gap_mm": 0.2},
        },
        "netclass_assignments": {"+12V": "12V Power"},
        "netclass_patterns": [],
    }
    with (
        mock.patch("tools.design_review.connect", return_value=(None, b)),
        mock.patch("tools.design_rules.load_project_rules_dict", return_value=fake_rules),
    ):
        rep = json.loads(audit_power_rails())
    assert rep["verdict"] == "FAIL"
    assert any(m["net"] == "+12V" for m in rep["mixed_width_nets"])
    assert any(s["net"] == "SIG1" for s in rep["short_hop_signal_vias"])
    p12 = next(r for r in rep["rails"] if r["net"] == "+12V")
    assert any("Inconsistent trace widths" in f for f in p12["flags"])
    assert any("Below declared NetClass width" in f for f in p12["flags"])


def test_simplify_traces_collapses_clear_short_hop_via_pair() -> None:
    from tools.spatial_solvers import simplify_traces

    def _mk_net(net_name: str) -> Net:
        n = Net()
        n.name = net_name
        return n

    def _mk_t(tid: str, net_name: str, lyr: int, x0: float, y0: float, x1: float, y1: float):
        t = Track()
        t.id.value = tid
        t.net = _mk_net(net_name)
        t.layer = lyr
        t.width = from_mm(0.2)
        t.start = Vector2.from_xy_mm(x0, y0)
        t.end = Vector2.from_xy_mm(x1, y1)
        return t

    def _mk_v(vid: str, net_name: str, x: float, y: float):
        v = Via()
        v.id.value = vid
        v.net = _mk_net(net_name)
        v.position = Vector2.from_xy_mm(x, y)
        v.diameter = from_mm(0.6)
        v.drill_diameter = from_mm(0.3)
        return v

    # F.Cu(0) -> v1(10,10) -> B.Cu(31) bridge -> v2(11.5,10) -> F.Cu(0) with zero obstacles on F.Cu!
    t_in = _mk_t("t1", "SIG_A", 0, 5.0, 10.0, 10.0, 10.0)
    t_hop = _mk_t("t2", "SIG_A", 31, 10.0, 10.0, 11.5, 10.0)
    t_out = _mk_t("t3", "SIG_A", 0, 11.5, 10.0, 16.0, 10.0)
    v1 = _mk_v("v1", "SIG_A", 10.0, 10.0)
    v2 = _mk_v("v2", "SIG_A", 11.5, 10.0)

    removed_log = []
    created_log = []

    class _FakeBoard:
        def __init__(self):
            self._tracks = [t_in, t_hop, t_out]
            self._vias = [v1, v2]
        def get_tracks(self): return list(self._tracks)
        def get_vias(self): return list(self._vias)
        def get_footprints(self): return []
        def remove_items(self, items): removed_log.extend(items)
        def create_items(self, items): created_log.extend(items)

    b = _FakeBoard()
    with (
        mock.patch("tools.spatial_solvers.connect", return_value=(None, b)),
        mock.patch("tools.spatial_solvers.live_commit", return_value=mock.MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: None)),
        mock.patch("tools.design_rules.load_project_rules_dict", return_value={"rules": {"min_clearance_mm": 0.2}}),
    ):
        res = json.loads(simplify_traces(collapse_short_vias=True, max_via_hop_mm=3.5))
    assert res["short_hop_vias_collapsed"] == 2
    assert len(removed_log) == 3  # bridge + v1 + v2
    assert len(created_log) == 1  # single F.Cu replacement segment


def test_route_segments_batch_catches_intra_batch_cross_net_collision() -> None:
    from tools.routing_and_rules import route_segments_batch

    n_a, n_b = Net(), Net()
    n_a.name, n_b.name = "NET_A", "NET_B"

    class _FakeBoard:
        def get_tracks(self): return []
        def get_vias(self): return []
        def get_footprints(self): return []
        def get_nets(self): return [n_a, n_b]
        def create_items(self, items): raise AssertionError("Should have aborted before creating colliding batch!")

    b = _FakeBoard()
    fake_rules = {
        "rules": {"min_clearance_mm": 0.2, "min_hole_clearance_mm": 0.25, "min_track_width_mm": 0.2, "min_via_diameter_mm": 0.6, "min_via_drill_mm": 0.3, "min_copper_edge_clearance_mm": 0.3},
        "netclasses": {"Default": {"track_width_mm": 0.2, "clearance_mm": 0.2, "via_diameter_mm": 0.6, "via_drill_mm": 0.3, "diff_pair_width_mm": 0.2, "diff_pair_gap_mm": 0.2}},
        "netclass_assignments": {},
        "netclass_patterns": [],
    }
    with (
        mock.patch("tools.routing_and_rules.connect", return_value=(None, b)),
        mock.patch("tools.routing_and_rules.resolve_net", side_effect=lambda _b, nm: n_a if nm == "NET_A" else n_b),
        mock.patch("tools.routing_and_rules.resolve_layer", return_value=0),
        mock.patch("tools.design_rules.load_project_rules_dict", return_value=fake_rules),
    ):
        res = json.loads(
            route_segments_batch(
                routes=[
                    {"net_name": "NET_A", "layer": "F.Cu", "width_mm": 0.2, "waypoints_mm": [[0, 5], [10, 5]]},
                    {"net_name": "NET_B", "layer": "F.Cu", "width_mm": 0.2, "waypoints_mm": [[5, 0], [5, 10]]},
                ],
                abort_on_collision=True,
            )
        )
    assert res["status"] == "error"
    assert any(c["kind"] == "intra_batch_track_vs_track" for c in res["collisions"])


def test_audit_decoupling_groups_internally_shorted_sot223_pin_and_tab() -> None:
    from tools.design_review import audit_decoupling

    # SOT-223 U1 has Pin 2 on both West leg (x=10) and East tab (x=17), while C1 sits at (x=19, y=10) — 2 mm from tab, 9 mm from leg!
    u1 = _fake_fp(
        "U1", 13.5, 10.0, 7.0, 4.0,
        [("1", "GND", 10.0, 8.0, "PT_SMD"), ("2", "+3.3V", 10.0, 10.0, "PT_SMD"), ("2", "+3.3V", 17.0, 10.0, "PT_SMD"), ("3", "+5V", 10.0, 12.0, "PT_SMD")],
        "SOT-223-3_TabPin2",
    )
    c1 = _fake_fp("C1", 19.0, 10.0, 2.0, 1.2, [("1", "+3.3V", 19.0, 9.5, "PT_SMD"), ("2", "GND", 19.0, 10.5, "PT_SMD")])
    c2 = _fake_fp("C2", 8.0, 12.0, 2.0, 1.2, [("1", "+5V", 8.0, 12.0, "PT_SMD"), ("2", "GND", 8.0, 13.0, "PT_SMD")])
    b = SimpleNamespace(get_footprints=lambda: [u1, c1, c2])
    with (
        mock.patch("tools.design_review.connect", return_value=(None, b)),
        mock.patch("tools.design_review._load_schematic_maps", return_value=({}, {})),
    ):
        rep = json.loads(audit_decoupling(max_distance_mm=5.0))
    assert rep["verdict"] == "PASS", f"Expected PASS when SOT-223 tab has cap 2mm away: {rep}"
    assert rep["power_pins_passing"] == 2
    assert rep["power_pins_failing"] == 0


def test_headless_set_net_class_with_patterns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import shutil
    from tools.headless_board import _close_all_headless
    from tools.routing_and_rules import get_net_classes, set_net_class
    from tools.design_rules import load_project_rules_dict, resolve_net_rule
    from tools.ipc_client import connect

    src = ROOT / "evals" / "runs" / "task_i_pilot_v1" / "can_crusher" / "01_clean.kicad_pcb"
    if not src.exists():
        pytest.skip("can_crusher fixture not present")
    work = tmp_path / "nc_test.kicad_pcb"
    shutil.copy2(src, work)
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(work))
    try:
        _close_all_headless()
        res = json.loads(set_net_class(name="12V_Bus", track_width_mm=1.5, clearance_mm=0.25, net_patterns=["+12V", "Net-(F1-*)"]))
        assert res["status"] == "ok"
        assert res["net_patterns"] == ["+12V", "Net-(F1-*)"]
        ncs = json.loads(get_net_classes())["net_classes"]
        assert any(c["name"] == "12V_Bus" and abs(c["track_width_mm"] - 1.5) < 1e-3 for c in ncs)
        _, board = connect()
        rules = load_project_rules_dict(board)
        assert resolve_net_rule(rules, "+12V")["track_width_mm"] == 1.5
        assert resolve_net_rule(rules, "Net-(F1-Pad2)")["track_width_mm"] == 1.5
    finally:
        _close_all_headless()
