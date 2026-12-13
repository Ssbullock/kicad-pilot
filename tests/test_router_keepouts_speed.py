"""Tests for autoroute body keepouts, via-in-pad rejection, speed caches, fail-fast and net ordering.

Pure-Python only: synthetic footprint data, synthetic .kicad_pcb text and a fully monkeypatched
`autoroute_nets` run (fake board, fake route.py subprocess, fake DRC). Never touches a live KiCad.
"""

from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import autoroute as ar  # noqa: E402

PROJ_RULES = {
    "rules": {
        "min_clearance_mm": 0.2,
        "min_track_width_mm": 0.2,
        "min_via_diameter_mm": 0.5,
        "min_via_drill_mm": 0.3,
        "min_via_annular_width_mm": 0.1,
        "min_copper_edge_clearance_mm": 0.3,
    },
    "netclasses": {
        "Default": {
            "clearance_mm": 0.2, "track_width_mm": 0.2, "via_diameter_mm": 0.6, "via_drill_mm": 0.3,
            "diff_pair_width_mm": 0.2, "diff_pair_gap_mm": 0.2,
        },
        "Power": {
            "clearance_mm": 0.2, "track_width_mm": 0.8, "via_diameter_mm": 0.8, "via_drill_mm": 0.4,
            "diff_pair_width_mm": 0.2, "diff_pair_gap_mm": 0.2,
        },
        "Trunk": {
            "clearance_mm": 0.2, "track_width_mm": 1.5, "via_diameter_mm": 0.8, "via_drill_mm": 0.4,
            "diff_pair_width_mm": 0.2, "diff_pair_gap_mm": 0.2,
        },
    },
    "netclass_assignments": {"+5V": "Power", "VIN": "Trunk"},
    "netclass_patterns": [],
}


def _info(ref, bbox, pads, value="", footprint="", layer="F.Cu"):
    return {
        "ref": ref, "value": value, "footprint": footprint, "layer": layer, "bbox": bbox,
        "pads": [
            {"number": str(i + 1), "net": n, "x": x, "y": y, "hw": hw, "hh": hh, "smd": True}
            for i, (n, x, y, hw, hh) in enumerate(pads)
        ],
    }


@pytest.fixture(autouse=True)
def _clean_caches():
    ar.reset_autoroute_caches()
    yield
    ar.reset_autoroute_caches()


# ---------------------------------------------------------------------------
# Body classification + keepout geometry
# ---------------------------------------------------------------------------

def test_classify_body_tiers():
    l1 = _info("L1", (0, 0, 12, 12), [("SW", 1, 6, 1, 2), ("+5V", 11, 6, 1, 2)], footprint="L_12x12")
    u1_buck = _info("U1", (20, 0, 30, 10), [("VIN", 21, 5, 0.5, 0.5)], value="LM2596S-5", footprint="TO-263-5")
    u_big_sw = _info("U7", (40, 0, 48, 8), [("SW", 41, 4, 0.5, 0.5)], value="XYZ123", footprint="SOIC-8")
    u2_ldo = _info("U2", (0, 20, 7, 28), [("+5V", 1, 24, 0.5, 0.5)], value="AMS1117-3.3", footprint="SOT-223-3")
    d3 = _info("D3", (0, 40, 7, 44), [("+5V", 1, 42, 1, 1), ("X", 6, 42, 1, 1)], footprint="D_SMB")
    d9 = _info("D9", (0, 50, 3, 51.5), [("A", 0.5, 50.7, 0.4, 0.4), ("B", 2.5, 50.7, 0.4, 0.4)], footprint="D_SOD-323")
    y1 = _info("Y1", (10, 40, 15, 43), [("XI", 11, 41, 0.5, 0.5)], footprint="Crystal_SMD_3225")
    c16 = _info("C16", (20, 40, 23.5, 42), [("+5V", 20.5, 41, 0.5, 0.6), ("GND", 23, 41, 0.5, 0.6)], footprint="C_0805")
    r_small = _info("R1", (30, 40, 31.8, 40.9), [("A", 30.4, 40.45, 0.3, 0.3), ("B", 31.4, 40.45, 0.3, 0.3)])
    ind_nets = {"sw", "+5v"}
    assert ar._classify_body(l1, ind_nets) == "magnetic"
    assert ar._classify_body(u1_buck, ind_nets) == "magnetic"
    assert ar._classify_body(u_big_sw, ind_nets) == "magnetic"  # 64 mm^2 sharing SW with an inductor
    assert ar._classify_body(u2_ldo, set()) == "ic"
    assert ar._classify_body(d3, ind_nets) == "ic"
    assert ar._classify_body(d9, ind_nets) == "passive"  # 3x1.5=4.5 mm^2 >= 2.5 -> passive
    assert ar._classify_body(y1, ind_nets) == "ic"
    assert ar._classify_body(c16, ind_nets) == "passive"
    assert ar._classify_body(r_small, ind_nets) is None  # 1.62 mm^2 (< 2.5): too small to bother


def test_compute_keepouts_magnetic_all_layers_ic_own_side_passive_vias_only():
    infos = [
        _info("L1", (100, 100, 112, 112), [("SW", 101, 106, 1, 2), ("+5V", 111, 106, 1, 2)]),
        _info("U5", (120, 100, 125, 106), [("PH_IN", 120.5, 101, 0.3, 0.3), ("PH_OUT", 124.5, 101, 0.3, 0.3)],
              value="LMC6081", footprint="SOIC-8", layer="F.Cu"),
        _info("C16", (130, 100, 133.5, 102), [("+3V3", 130.5, 101, 0.5, 0.6), ("GND", 133, 101, 0.5, 0.6)]),
        _info("U9", (140, 100, 142, 102), [("SDA", 140.5, 101, 0.2, 0.2)], value="SHT40", layer="B.Cu"),
    ]
    kos = ar.compute_body_keepouts(infos, {"usbd+", "usbd-"}, copper_layers=["F.Cu", "In1.Cu", "B.Cu"])
    by_ref = {k["ref"]: k for k in kos}
    assert set(by_ref) == {"L1", "U5", "C16", "U9"}
    l1 = by_ref["L1"]
    assert l1["tier"] == "magnetic" and l1["mode"] == "full"
    assert l1["layers"] == ["F.Cu", "In1.Cu", "B.Cu"]
    assert l1["block_tracks"] and l1["block_vias"]
    assert l1["rect"] == (99.5, 99.5, 112.5, 112.5)  # courtyard + 0.5 mm
    assert by_ref["U5"]["layers"] == ["F.Cu"] and by_ref["U5"]["block_tracks"] and by_ref["U5"]["block_vias"]
    assert by_ref["U9"]["layers"] == ["B.Cu"]
    c16 = by_ref["C16"]
    assert c16["tier"] == "passive" and not c16["block_tracks"] and c16["block_vias"]
    assert c16["rect"] == (130.25, 100.25, 133.25, 101.75)


def test_compute_keepouts_related_footprint_keeps_only_pad_free_core():
    # SOT-223 LDO: tab on top row, 3 pins on bottom row. Target +3V3 is on U2 -> core between the rows only.
    u2 = _info(
        "U2", (0.0, 0.0, 7.0, 8.0),
        [("+3V3", 3.5, 1.0, 1.75, 1.0), ("GND", 1.2, 7.0, 0.5, 1.0), ("+3V3", 3.5, 7.0, 0.5, 1.0), ("+5V", 5.8, 7.0, 0.5, 1.0)],
        value="AMS1117-3.3", footprint="SOT-223-3",
    )
    kos = ar.compute_body_keepouts([u2], {"+3v3"}, pad_margin_mm=0.4)
    assert len(kos) == 1
    ko = kos[0]
    assert ko["mode"] == "core" and ko["tier"] == "ic"
    x0, y0, x1, y1 = ko["rect"]
    assert y0 == pytest.approx(2.4) and y1 == pytest.approx(5.6)  # tab bottom + margin .. pin top - margin
    assert x0 == pytest.approx(0.0) and x1 == pytest.approx(7.0)
    # Unrelated net batch (PH_SDA) -> full courtyard is blocked
    kos2 = ar.compute_body_keepouts([u2], {"ph_sda"})
    assert kos2[0]["mode"] == "full" and kos2[0]["rect"] == (0.0, 0.0, 7.0, 8.0)


def test_related_passive_is_skipped_and_neighbor_target_pads_are_cut_out():
    l1 = _info("L1", (10, 10, 20, 20), [("SW", 11, 15, 1, 2), ("+5V", 19, 15, 1, 2)])
    # C2 sits right against L1; its +3V3 pad intrudes into L1 courtyard+margin
    c2 = _info("C2", (20.2, 14, 23.7, 16), [("+3V3", 20.7, 15, 0.5, 0.6), ("GND", 23.2, 15, 0.5, 0.6)])
    kos = ar.compute_body_keepouts([l1, c2], {"+3v3"}, pad_margin_mm=0.4)
    refs = {k["ref"] for k in kos}
    assert "C2" not in refs  # related passive -> no keepout at all
    l1k = next(k for k in kos if k["ref"] == "L1")
    # L1's keepout (courtyard+0.5 = 9.5..20.5) must be cut back left of C2's +3V3 pad (20.2 - 0.4 margin)
    assert l1k["rect"][2] <= 20.2 - 0.4 + 1e-9
    # Target pad can never sit inside any keepout
    pad = (20.2, 14.4, 21.2, 15.6)
    for k in kos:
        x0, y0, x1, y1 = k["rect"]
        assert pad[2] <= x0 or pad[0] >= x1 or pad[3] <= y0 or pad[1] >= y1


def test_existing_target_vias_are_cut_out_of_keepouts():
    u5 = _info("U5", (0, 0, 6, 5), [("A", 0.5, 0.5, 0.3, 0.3)], value="LMC6081")
    kos = ar.compute_body_keepouts([u5], {"sig"}, target_vias=[(3.0, 4.6, 0.3)], pad_margin_mm=0.3)
    x0, y0, x1, y1 = kos[0]["rect"]
    assert y1 <= 4.6 - 0.3 - 0.3 + 1e-9


def test_cut_rect_around_returns_none_when_sealed():
    assert ar._cut_rect_around((0, 0, 2, 2), [(-1, -1, 3, 3)], 0.1) is None
    assert ar._cut_rect_around((0, 0, 4, 4), [], 0.1) == (0, 0, 4, 4)
    r = ar._cut_rect_around((0, 0, 10, 4), [(8, 1, 9, 2)], 0.5)
    assert r == (0, 0, 7.5, 4)


def test_keepout_sexpr_strip_and_inject_roundtrip():
    base = '(kicad_pcb (version 20240108)\n\t(zone (net 1) (net_name "GND") (layer "B.Cu") (name "real"))\n)\n'
    kos = [
        {"ref": "L1", "tier": "magnetic", "mode": "full", "layers": ["F.Cu", "B.Cu"], "block_tracks": True,
         "block_vias": True, "rect": (1.0, 2.0, 3.0, 4.0)},
        {"ref": "C16", "tier": "passive", "mode": "full", "layers": ["F.Cu"], "block_tracks": False,
         "block_vias": True, "rect": (5.0, 5.0, 6.0, 6.0)},
    ]
    txt = ar._inject_keepouts_into_pcb_text(base, kos)
    assert '(layers "F.Cu" "B.Cu")' in txt
    assert "_kp_body_avoid_L1" in txt and "_kp_body_avoid_C16" in txt
    assert "(tracks allowed)" in txt and "(tracks not_allowed)" in txt
    assert txt.count("(vias not_allowed)") == 2
    # Re-injecting replaces (never duplicates) the temporary zones, and the real zone survives
    txt2 = ar._inject_keepouts_into_pcb_text(txt, kos[:1])
    assert txt2.count("_kp_body_") == 1 and 'name "real"' in txt2
    stripped = ar._strip_kp_zones(txt)
    assert "_kp_body_" not in stripped and 'name "real"' in stripped
    assert stripped.count("(") == stripped.count(")")


def test_krt_parser_reads_injected_keepouts(tmp_path):
    if not (ar.KRT_PY_ROUTER / "kicad_parser.py").exists():
        pytest.skip("KiCadRoutingTools not installed")
    if str(ar.KRT_PY_ROUTER) not in sys.path:
        sys.path.insert(0, str(ar.KRT_PY_ROUTER))
    import kicad_parser  # type: ignore

    kos = [
        {"ref": "L1", "tier": "magnetic", "mode": "full", "layers": ["F.Cu", "B.Cu"], "block_tracks": True,
         "block_vias": True, "rect": (1.0, 2.0, 3.0, 4.0)},
        {"ref": "C16", "tier": "passive", "mode": "full", "layers": ["B.Cu"], "block_tracks": False,
         "block_vias": True, "rect": (5.0, 5.0, 6.0, 6.0)},
    ]
    txt = ar._inject_keepouts_into_pcb_text("(kicad_pcb (version 20240108)\n)\n", kos)
    parsed = kicad_parser.extract_keepouts(txt)
    assert len(parsed) == 2
    by_name = {p["name"]: p for p in parsed}
    l1 = by_name["_kp_body_avoid_L1"]
    assert l1["layers"] == {"F.Cu", "B.Cu"} and not l1["tracks_allowed"] and not l1["vias_allowed"]
    c16 = by_name["_kp_body_avoid_C16"]
    assert c16["layers"] == {"B.Cu"} and c16["tracks_allowed"] and not c16["vias_allowed"]


# ---------------------------------------------------------------------------
# Via-in-pad
# ---------------------------------------------------------------------------

def test_find_vias_in_smd_pads():
    pads = [{"ref": "U2", "number": "4", "net": "+3V3", "x": 10.0, "y": 10.0, "hw": 1.75, "hh": 1.0}]
    vias = [
        ("PH_SDA", 10.5, 10.2, 0.6, 0.3),   # drill fully inside pad -> reject
        ("PH_SCL", 11.85, 10.0, 0.6, 0.3),  # drill edge overlaps pad edge (11.75) -> reject
        ("PH_SCL", 12.2, 10.0, 0.6, 0.3),   # clear of pad -> ok
    ]
    hits = ar.find_vias_in_smd_pads(vias, pads)
    assert [h["net"] for h in hits] == ["PH_SDA", "PH_SCL"]
    assert hits[0]["pad"] == "U2.4"


def test_new_vias_for_nets_is_multiset_diff():
    before = [("A", 1.0, 1.0, 0.6, 0.3)]
    after = [("A", 1.0, 1.0, 0.6, 0.3), ("A", 2.0, 2.0, 0.6, 0.3), ("B", 3.0, 3.0, 0.6, 0.3)]
    assert ar._new_vias_for_nets(before, after, {"a"}) == [("A", 2.0, 2.0, 0.6, 0.3)]


# ---------------------------------------------------------------------------
# Ordering
# ---------------------------------------------------------------------------

def test_order_nets_power_trunks_first_then_diff_pairs_then_signals():
    nets = ["PH_SDA", "USBD+", "+5V", "PH_SCL", "VIN", "USBD-", "LED1"]
    ordered = ar.order_nets_for_routing(nets, PROJ_RULES)
    assert ordered[:2] == ["VIN", "+5V"]  # 1.5 mm trunk before 0.8 mm
    assert ordered[2:4] == ["USBD+", "USBD-"]
    assert ordered[4:] == ["PH_SDA", "PH_SCL", "LED1"]  # original relative order kept


def test_order_nets_without_rules_uses_names():
    assert ar.order_nets_for_routing(["SIG", "GND", "CAN_P", "CAN_N"]) == ["GND", "CAN_P", "CAN_N", "SIG"]
    assert ar.order_nets_for_routing([]) == []


# ---------------------------------------------------------------------------
# DRC gate parsing + fingerprint
# ---------------------------------------------------------------------------

def test_gate_from_report_ignores_zone_items_in_fast_mode():
    rep = {
        "violations": [
            {"severity": "error", "type": "shorting_items", "items": [{"description": "Track [SIG] on F.Cu"}, {"description": "Zone [GND] on F.Cu"}]},
            {"severity": "error", "type": "clearance", "items": [{"description": "Track [A] on F.Cu"}, {"description": "Pad 1 [B] of R1"}]},
            {"severity": "warning", "type": "clearance", "items": []},
        ],
        "unconnected_items": [{"items": [{"description": "Pad 1 [SIG] of R1"}, {"description": "Pad 2 [SIG] of R2"}]}],
    }
    s, c, cl, un, _ = ar._gate_from_drc_report(rep)
    assert (s, c, cl) == (1, 0, 1) and un == {"SIG": 1}
    s, c, cl, un, _ = ar._gate_from_drc_report(rep, ignore_zone_items=True)
    assert (s, c, cl) == (0, 0, 1)


class _FakeBoard:
    """Minimal live-board stand-in for fingerprint + autoroute_nets orchestration tests."""

    def __init__(self, with_zone: bool = True):
        from kipy.geometry import Angle, Vector2

        self.name = "fake.kicad_pcb"
        self.tracks: list = []
        self.vias: list = []
        self.refills = 0

        def pad(num, net, x, y, smd=True):
            return SimpleNamespace(
                number=num, net=SimpleNamespace(name=net), position=Vector2.from_xy_mm(x, y),
                pad_type="PT_SMD" if smd else "PT_PTH", orientation=Angle.from_degrees(0.0),
                padstack=SimpleNamespace(
                    copper_layers=[SimpleNamespace(size=Vector2.from_xy_mm(1.0, 1.0))],
                    drill=SimpleNamespace(diameter=Vector2.from_xy_mm(0.0 if smd else 1.0, 0.0 if smd else 1.0)),
                ),
            )

        def fp(ref, x, y, w, h, pads, val="", name="R_0805"):
            return SimpleNamespace(
                reference_field=SimpleNamespace(text=SimpleNamespace(value=ref)),
                value_field=SimpleNamespace(text=SimpleNamespace(value=val)),
                position=Vector2.from_xy_mm(x, y), orientation=Angle.from_degrees(0.0), layer=3,
                definition=SimpleNamespace(id=SimpleNamespace(name=name), pads=pads),
                _bb=SimpleNamespace(pos=Vector2.from_xy_mm(x - w / 2, y - h / 2), size=Vector2.from_xy_mm(w, h)),
            )

        self.fps = [
            fp("L1", 50, 50, 12, 12, [pad("1", "SW", 45, 50), pad("2", "+5V", 55, 50)], name="L_12x12"),
            fp("R1", 70, 50, 3, 1.6, [pad("1", "SIG1", 69, 50), pad("2", "SIG2", 71, 50)]),
            fp("R2", 30, 50, 3, 1.6, [pad("1", "SIG1", 29, 50), pad("2", "SIG2", 31, 50)]),
        ]
        self.zones = [SimpleNamespace(name="gnd", net=SimpleNamespace(name="GND"), layers=[2], outline="o")] if with_zone else []

    def get_tracks(self):
        return list(self.tracks)

    def get_vias(self):
        return list(self.vias)

    def get_footprints(self):
        return list(self.fps)

    def get_zones(self):
        return list(self.zones)

    def get_nets(self):
        return [SimpleNamespace(name=n) for n in ("SIG1", "SIG2", "SW", "+5V", "GND")]

    def refill_zones(self):
        self.refills += 1

    def get_copper_layer_count(self):
        return 2

    def get_layer_name(self, lid):
        return {3: "F.Cu", 34: "B.Cu"}.get(int(lid), "F.Cu")

    def get_item_bounding_box(self, fp):
        return fp._bb

    def add_track(self, net, x0, y0, x1, y1):
        from kipy.board_types import Track
        from kipy.geometry import Vector2

        tr = Track()
        tr._proto.net.name = net
        tr.layer = 3
        tr.width = 200000
        tr.start = Vector2.from_xy_mm(x0, y0)
        tr.end = Vector2.from_xy_mm(x1, y1)
        self.tracks.append(tr)

    def remove_items(self, items):
        ids = {id(it) for it in items}
        self.tracks = [t for t in self.tracks if id(t) not in ids]
        self.vias = [v for v in self.vias if id(v) not in ids]

    def create_items(self, items):
        from kipy.board_types import Track
        for it in items:
            if isinstance(it, Track):
                self.tracks.append(it)
            else:
                self.vias.append(it)

    def begin_commit(self):
        return object()

    def push_commit(self, commit, msg=""):
        return None


def test_fingerprint_changes_on_copper_but_not_on_refill():
    b = _FakeBoard()
    f0 = ar._live_copper_fingerprint(b)
    assert f0 and f0 == ar._live_copper_fingerprint(b)
    b.refill_zones()
    assert ar._live_copper_fingerprint(b) == f0
    b.add_track("SIG1", 29, 50, 69, 50)
    f1 = ar._live_copper_fingerprint(b)
    assert f1 != f0
    from kipy.geometry import Vector2
    b.fps[1].position = Vector2.from_xy_mm(71, 50)
    assert ar._live_copper_fingerprint(b) != f1


def test_gate_cache_and_fail_memo_primitives():
    ar._gate_cache_put("fpA", False, True, 1, 2, 3, {"X": 1}, None)
    assert ar._gate_cache_get("fpA", False, True, need_islands=False)["crossings"] == 2
    assert ar._gate_cache_get("fpA", False, True, need_islands=True) is None  # islands missing
    assert ar._gate_cache_get("fpA", True, True, need_islands=False) is None  # fast-mode counts differ
    assert ar._gate_cache_get("fpA", False, False, need_islands=False) is None  # stale zones differ
    assert ar._gate_cache_get("", False, True, need_islands=False) is None
    for i in range(ar._GATE_CACHE_MAX + 3):
        ar._gate_cache_put(f"fp{i}", False, True, 0, 0, 0, {}, None)
    assert len(ar._ROUTE_CACHE["gate"]) == ar._GATE_CACHE_MAX
    k1 = ar._route_params_key(w=0.2, layers=None)
    k2 = ar._route_params_key(w=0.25, layers=None)
    ar._fail_memo_put("fpX", k1, ["SIG1"])
    assert ar._fail_memo_get("fpX", k1) == {"sig1"}
    assert ar._fail_memo_get("fpX", k2) == set()
    assert ar._fail_memo_get("fpY", k1) == set()


# ---------------------------------------------------------------------------
# autoroute_nets orchestration (fully monkeypatched)
# ---------------------------------------------------------------------------

class _Harness:
    def __init__(self, monkeypatch, tmp_path, board, route_failed=None, add_copper=True, new_vias=None):
        self.board = board
        self.gate_calls: list[bool] = []
        self.island_calls = 0
        self.route_calls: list[list[str]] = []
        self.inject_calls: list[set] = []
        self.route_failed = list(route_failed or [])
        self.add_copper = add_copper
        self.new_vias = list(new_vias or [])
        self.snap_idx = 0
        h = self

        @contextlib.contextmanager
        def fake_snapshot(_board):
            h.snap_idx += 1
            d = tmp_path / f"snap{h.snap_idx}"
            d.mkdir()
            p = d / "fake.kicad_pcb"
            p.write_text("(kicad_pcb (version 20240108)\n)\n", encoding="utf-8")
            yield p

        def fake_parse(path):
            if Path(path).name.startswith(("routed_", "relaxed_routed_")):
                return ([], list(h.new_vias))
            return ([], [])

        def fake_gate(path, ignore_zone_items=False):
            h.gate_calls.append(bool(ignore_zone_items))
            unconn = {n: 1 for n in h.route_failed}
            return (0, 0, 0, unconn, [])

        def fake_run(cmd, **kw):
            h.route_calls.append(list(cmd))
            out = Path(cmd[cmd.index("--output") + 1])
            src = Path(cmd[2])
            out.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
            summary = {"failed": len(h.route_failed), "failed_nets": h.route_failed, "failed_single": h.route_failed}
            return SimpleNamespace(returncode=0, stdout="JSON_SUMMARY: " + json.dumps(summary) + "\n", stderr="")

        def fake_inject(board_, before_segs, before_vias, after_segs, after_vias, rip_set, label, allowed_nets=None):
            h.inject_calls.append(set(allowed_nets or set()))
            nets = sorted(allowed_nets or [])
            if h.add_copper and nets:
                for n in nets:
                    board_.add_track(n, 29, 50 + len(board_.tracks), 69, 50 + len(board_.tracks))
                return (len(nets), 0, 0, [])
            return (0, 0, 0, [])

        def fake_islands(path):
            h.island_calls += 1
            return ({}, [], [])

        import tools.placement as placement
        import tools.zones_and_3d as zones

        monkeypatch.setattr(ar, "connect", lambda: (None, board))
        monkeypatch.setattr(ar, "load_project_rules_dict", lambda b: PROJ_RULES)
        monkeypatch.setattr(ar, "temp_board_snapshot", fake_snapshot)
        monkeypatch.setattr(ar, "_parse_pcb_segments_and_vias", fake_parse)
        monkeypatch.setattr(ar, "_snapshot_copper_gate", fake_gate)
        monkeypatch.setattr(ar, "_inject_routed_diff_into_live_board", fake_inject)
        monkeypatch.setattr(ar, "_auto_signal_layers", lambda b: ["F.Cu", "B.Cu"])
        monkeypatch.setattr(ar, "_detect_poured_plane_layers", lambda b: set())
        monkeypatch.setattr(ar, "_diagnose_unrouted_endpoints", lambda *a, **k: [])
        monkeypatch.setattr(ar, "get_unrouted_nets", lambda: (_ for _ in ()).throw(AssertionError("no 3rd DRC")))
        monkeypatch.setattr(ar.subprocess, "run", fake_run)
        monkeypatch.setattr(placement, "_get_board_edge_bbox", lambda b: None)
        monkeypatch.setattr(zones, "summarize_zone_islands", fake_islands)
        monkeypatch.setattr(ar, "_ensure_krt_available", lambda: None)


def test_pre_gate_reused_and_refill_skipped_when_fingerprint_unchanged(monkeypatch, tmp_path):
    b = _FakeBoard()
    h = _Harness(monkeypatch, tmp_path, b)
    r1 = json.loads(ar.autoroute_nets(["SIG1"]))
    assert r1["status"] == "ok" and r1["gate_cache_hit"] is False
    assert len(h.gate_calls) == 2  # pre + post
    assert b.refills == 1  # post-only (pre-route refill skipped)
    for k in ("snapshot", "drc_pre", "route", "inject", "drc_post", "total"):
        assert k in r1["elapsed_s"]

    r2 = json.loads(ar.autoroute_nets(["SIG2"]))
    assert r2["status"] == "ok"
    assert r2["gate_cache_hit"] is True  # previous post-route gate reused
    assert r2["zone_refill_skipped_unchanged"] is True
    assert len(h.gate_calls) == 3  # only call 2's post gate ran
    assert b.refills == 2  # call 2: post-only refill

    # External copper edit -> fingerprint miss -> pre gate runs again, still post-only refill
    b.add_track("SW", 45, 50, 46, 51)
    r3 = json.loads(ar.autoroute_nets(["SIG1"]))
    assert r3["gate_cache_hit"] is False
    assert len(h.gate_calls) == 5 and b.refills == 3


def test_fast_mode_skips_refill_and_islands_but_keeps_gate(monkeypatch, tmp_path):
    b = _FakeBoard()
    h = _Harness(monkeypatch, tmp_path, b)
    r = json.loads(ar.autoroute_nets(["SIG1", "SIG2"], fast=True))
    assert r["status"] == "ok" and r["fast_mode"] is True
    assert b.refills == 0 and h.island_calls == 0
    assert h.gate_calls == [True, True]  # pre + post, zone-fill items ignored
    assert "next_step" in r


def test_non_fast_runs_zone_island_analysis(monkeypatch, tmp_path):
    b = _FakeBoard()
    h = _Harness(monkeypatch, tmp_path, b)
    json.loads(ar.autoroute_nets(["SIG1"]))
    assert h.island_calls == 2


def test_fail_fast_unchanged_failure(monkeypatch, tmp_path):
    b = _FakeBoard()
    h = _Harness(monkeypatch, tmp_path, b, route_failed=["SIG1"], add_copper=False)
    r1 = json.loads(ar.autoroute_nets(["SIG1"]))
    assert r1["status"] == "ok" and "SIG1" in r1["failed_nets"]
    n_routes = len(h.route_calls)
    r2 = json.loads(ar.autoroute_nets(["SIG1"]))
    assert r2["status"] == "unchanged_failure"
    assert r2["failed_nets"] == ["SIG1"] and "allow_blocker_shove" in r2["hint"]
    assert len(h.route_calls) == n_routes  # no new Rust search
    # Different params -> searched again
    json.loads(ar.autoroute_nets(["SIG1"], via_cost=60))
    assert len(h.route_calls) > n_routes
    # Copper changed -> searched again
    n2 = len(h.route_calls)
    b.add_track("SW", 45, 50, 46, 51)
    json.loads(ar.autoroute_nets(["SIG1"]))
    assert len(h.route_calls) > n2


def test_fail_fast_partial_batch_skips_only_known_failures(monkeypatch, tmp_path):
    b = _FakeBoard()
    h = _Harness(monkeypatch, tmp_path, b, route_failed=["SIG1"], add_copper=False)
    json.loads(ar.autoroute_nets(["SIG1"]))
    h.route_failed = []
    r = json.loads(ar.autoroute_nets(["SIG1", "SIG2"]))
    assert r["skipped_unchanged_failures"] == ["SIG1"]
    last = h.route_calls[-1]
    nets_arg = last[last.index("--nets") + 1: last.index("--track-width")]
    assert nets_arg == ["SIG2"]
    assert "SIG1" in r["failed_nets"]


def test_body_keepouts_written_into_router_input(monkeypatch, tmp_path):
    b = _FakeBoard()
    h = _Harness(monkeypatch, tmp_path, b)
    seen: dict = {}
    orig_run = ar.subprocess.run

    def spy(cmd, **kw):
        seen["src"] = Path(cmd[2]).name
        seen["txt"] = Path(cmd[2]).read_text(encoding="utf-8")
        return orig_run(cmd, **kw)

    monkeypatch.setattr(ar.subprocess, "run", spy)
    r = json.loads(ar.autoroute_nets(["SIG1"]))
    assert seen["src"].startswith("body_guarded_")
    assert "_kp_body_avoid_L1" in seen["txt"]
    assert '(layers "F.Cu" "B.Cu")' in seen["txt"]
    assert r["body_keepouts"]["count"] >= 1
    assert any(x.startswith("L1:magnetic") for x in r["body_keepouts"]["refs"])
    # R1/R2 touch SIG1 -> related passives skipped
    assert not any(x.startswith(("R1:", "R2:")) for x in r["body_keepouts"]["refs"])

    r_off = json.loads(ar.autoroute_nets(["SIG2"], body_keepouts=False))
    assert r_off["body_keepouts"]["count"] == 0
    assert not Path(h.route_calls[-1][2]).name.startswith("body_guarded_")


def test_failed_net_retried_with_magnetics_only_keepouts(monkeypatch, tmp_path):
    b = _FakeBoard()
    h = _Harness(monkeypatch, tmp_path, b, route_failed=["SIG1"])
    calls: list[str] = []
    orig_run = ar.subprocess.run

    def spy(cmd, **kw):
        calls.append(Path(cmd[2]).name)
        res = orig_run(cmd, **kw)
        if Path(cmd[2]).name.startswith("relaxed_"):
            h.route_failed = []  # relaxed keepouts let SIG1 through
            res = SimpleNamespace(returncode=0, stdout='JSON_SUMMARY: {"failed": 0, "failed_nets": [], "failed_single": []}\n', stderr="")
        return res

    monkeypatch.setattr(ar.subprocess, "run", spy)
    r = json.loads(ar.autoroute_nets(["SIG1"]))
    assert any(c.startswith("relaxed_") for c in calls)
    assert r["body_keepouts"]["relaxed_retry_nets"] == ["SIG1"]


def test_via_in_pad_rejected_before_inject(monkeypatch, tmp_path):
    b = _FakeBoard()
    # New SIG1 via dropped onto L1 pad 1 (45, 50) SMD pad
    h = _Harness(monkeypatch, tmp_path, b, new_vias=[("SIG1", 45.1, 50.0, 0.6, 0.3)])
    r = json.loads(ar.autoroute_nets(["SIG1", "SIG2"]))
    assert r["via_in_pad_rejected"] and r["via_in_pad_rejected"][0]["net"] == "SIG1"
    assert r["via_in_pad_rejected"][0]["pad"] == "L1.1"
    assert "SIG1" not in h.inject_calls[-1] and "SIG2" in h.inject_calls[-1]
    assert "SIG1" in r["failed_nets"]


def test_power_trunk_first_ordering_passed_to_router(monkeypatch, tmp_path):
    b = _FakeBoard()
    h = _Harness(monkeypatch, tmp_path, b)
    monkeypatch.setattr(b, "get_nets", lambda: [SimpleNamespace(name=n) for n in ("SIG1", "SIG2", "+5V", "VIN")])
    r = json.loads(ar.autoroute_nets(["SIG1", "+5V", "SIG2", "VIN"]))
    assert r["net_ordering"] == "power_trunks_first"
    cmd = h.route_calls[-1]
    nets_arg = cmd[cmd.index("--nets") + 1: cmd.index("--track-width")]
    assert nets_arg == ["VIN", "+5V", "SIG1", "SIG2"]
    assert cmd[cmd.index("--ordering") + 1] == "original"
    # Signals only -> route.py keeps its MPS ordering
    json.loads(ar.autoroute_nets(["SIG1", "SIG2"], via_cost=99))
    assert "--ordering" not in h.route_calls[-1]


def test_build_body_avoidance_copy_backcompat(tmp_path):
    from kipy.geometry import Vector2

    b = _FakeBoard()
    in_pcb = tmp_path / "in.kicad_pcb"
    out_pcb = tmp_path / "out.kicad_pcb"
    in_pcb.write_text("(kicad_pcb (version 20240108)\n)\n", encoding="utf-8")
    n = ar._build_body_avoidance_pcb_copy(in_pcb, b, {"sig1", "sig2"}, out_pcb)
    assert n == 1 and "_kp_body_avoid_L1" in out_pcb.read_text(encoding="utf-8")
    # When the only magnetic part is related, L1 keeps only its pad-free core while R1/R2 still get passive keepouts
    n2 = ar._build_body_avoidance_pcb_copy(in_pcb, b, {"sw"}, out_pcb)
    txt2 = out_pcb.read_text(encoding="utf-8")
    assert n2 == 3 and "_kp_body_core_L1" in txt2
    n3 = ar._build_body_avoidance_pcb_copy(in_pcb, b, {"sw"}, out_pcb, tiers=("magnetic",))
    assert n3 == 1 and "_kp_body_core_L1" in out_pcb.read_text(encoding="utf-8")
    assert Vector2  # silence unused import linters


def test_strip_footprints_from_pcb_text_removes_only_matching_tps():
    raw = (
        '(kicad_pcb (version 20240108)\n'
        '  (footprint "TestPoint:TestPoint_Pad" (layer "F.Cu")\n'
        '    (property "Reference" "TP1")\n'
        '    (pad "1" smd rect (net 1 "Net-(F1-Pad2)"))\n'
        '  )\n'
        '  (footprint "Resistor_SMD:R_0805" (layer "F.Cu")\n'
        '    (fp_text reference "R1")\n'
        '    (pad "1" smd rect (net 2 "+5V"))\n'
        '  )\n'
        '  (footprint "TestPoint:TestPoint_Pad" (layer "F.Cu")\n'
        '    (property "Reference" "TP2")\n'
        '    (pad "1" smd rect (net 2 "+5V"))\n'
        '  )\n'
        ')\n'
    )
    stripped = ar._strip_footprints_from_pcb_text(raw, {"tp1", "TP2"})
    assert '"TP1"' not in stripped and '"TP2"' not in stripped
    assert '"R1"' in stripped and "Resistor_SMD:R_0805" in stripped
    assert ar._strip_footprints_from_pcb_text(raw, set()) == raw


def test_autoroute_ignores_and_strips_deferred_offboard_tp(monkeypatch, tmp_path):
    from kipy.geometry import Angle, Vector2

    b = _FakeBoard()

    def _make_pad(num, net, x, y):
        return SimpleNamespace(
            number=num, net=SimpleNamespace(name=net), position=Vector2.from_xy_mm(x, y),
            pad_type="PT_SMD", orientation=Angle.from_degrees(0.0),
            padstack=SimpleNamespace(
                copper_layers=[SimpleNamespace(size=Vector2.from_xy_mm(1.0, 1.0))],
                drill=SimpleNamespace(diameter=Vector2.from_xy_mm(0.0, 0.0)),
            ),
        )

    def _make_fp(ref, x, y, pads, name="TestPoint"):
        return SimpleNamespace(
            reference_field=SimpleNamespace(text=SimpleNamespace(value=ref)),
            value_field=SimpleNamespace(text=SimpleNamespace(value="TP")),
            position=Vector2.from_xy_mm(x, y), orientation=Angle.from_degrees(0.0), layer=3,
            definition=SimpleNamespace(id=SimpleNamespace(name=name), pads=pads),
            _bb=SimpleNamespace(pos=Vector2.from_xy_mm(x - 1, y - 1), size=Vector2.from_xy_mm(2, 2)),
        )

    # TP2 sits outside Edge.Cuts on +5V, while R99 is a real off-board resistor on SIG2
    b.fps.append(_make_fp("TP2", 180.0, 50.0, [_make_pad("1", "+5V", 180.0, 50.0)]))
    h = _Harness(monkeypatch, tmp_path, b)
    import tools.placement as placement
    monkeypatch.setattr(placement, "_get_board_edge_bbox", lambda _b: (0.0, 0.0, 100.0, 100.0))

    @contextlib.contextmanager
    def fake_snap_with_tp(_board):
        h.snap_idx += 1
        d = tmp_path / f"snap_tp_{h.snap_idx}"
        d.mkdir()
        p = d / "fake.kicad_pcb"
        p.write_text(
            '(kicad_pcb (version 20240108)\n'
            '  (footprint "TP" (layer "F.Cu") (property "Reference" "TP2") (pad "1" smd rect (net 1 "+5V")))\n'
            '  (footprint "R" (layer "F.Cu") (property "Reference" "R1") (pad "1" smd rect (net 2 "SIG1")))\n'
            ')\n',
            encoding="utf-8",
        )
        yield p

    monkeypatch.setattr(ar, "temp_board_snapshot", fake_snap_with_tp)
    routed_srcs = []
    orig_run = ar.subprocess.run

    def spy_run(cmd, **kw):
        routed_srcs.append(Path(cmd[2]).read_text(encoding="utf-8"))
        return orig_run(cmd, **kw)

    monkeypatch.setattr(ar.subprocess, "run", spy_run)

    r_ok = json.loads(ar.autoroute_nets(["+5V"]))
    assert r_ok["status"] == "ok"
    assert r_ok.get("deferred_offboard_tps_ignored") == ["TP2"]
    assert routed_srcs and '"TP2"' not in routed_srcs[-1] and '"R1"' in routed_srcs[-1]

    # Non-TP off-board footprint still gets rejected fail-fast!
    b.fps.append(_make_fp("R99", 180.0, 60.0, [_make_pad("1", "SIG2", 180.0, 60.0), _make_pad("2", "GND", 181.0, 60.0)], name="R_0805"))
    r_err = json.loads(ar.autoroute_nets(["SIG2"]))
    assert r_err["status"] == "error"
    assert any("R99" in hit for hit in r_err["offboard_pads"])


def test_surgical_partial_rollback_keeps_clean_nets(monkeypatch, tmp_path):
    b = _FakeBoard()
    _Harness(monkeypatch, tmp_path, b)

    # Override gate so initial merged call (SIG1 + SIG2) has 1 clearance regression naming SIG2 only,
    # and after SIG2 is rolled back, re-check sees 0 clearances!
    def fake_parse_with_sigs(path):
        if Path(path).name.startswith(("routed_", "relaxed_routed_")):
            return (
                [
                    ("SIG1", "F.Cu", 0.2, 29.0, 50.0, 69.0, 50.0),
                    ("SIG2", "F.Cu", 0.2, 31.0, 50.0, 71.0, 50.0),
                ],
                [],
            )
        return ([], [])

    gate_iter = {"n": 0}

    # Ensure only SIG2 is blamed in bad_samples (against unrelated net +5V)
    def fake_gate_partial_sig2(path, ignore_zone_items=False):
        gate_iter["n"] += 1
        if gate_iter["n"] == 1:
            return (0, 0, 0, {"SIG1": 1, "SIG2": 1}, [])
        if gate_iter["n"] == 2:
            return (
                0, 0, 1, {},
                [{"type": "clearance", "items": ["Track [SIG2] on F.Cu", "Pad 2 [+5V] of L1"]}],
            )
        return (0, 0, 0, {"SIG2": 1}, [])

    # Track board tracks so partial _restore_net_subset actually deletes SIG2 from b.tracks
    def fake_inject_real(board_, before_segs, before_vias, after_segs, after_vias, rip_set, label, allowed_nets=None):
        for n in sorted(allowed_nets or []):
            board_.add_track(n, 29, 50, 69, 50)
        return (len(allowed_nets or []), 0, 0, [])

    monkeypatch.setattr(ar, "_parse_pcb_segments_and_vias", fake_parse_with_sigs)
    monkeypatch.setattr(ar, "_snapshot_copper_gate", fake_gate_partial_sig2)
    monkeypatch.setattr(ar, "_inject_routed_diff_into_live_board", fake_inject_real)
    monkeypatch.setattr(ar, "live_commit", lambda *_a, **_k: contextlib.nullcontext())

    res = json.loads(ar.autoroute_nets(["SIG1", "SIG2"], fast=True))
    assert res["status"] == "ok", res
    assert res.get("partially_rolled_back_nets") == ["SIG2"]
    assert "SIG2" in res["failed_nets"] and "SIG1" not in res["failed_nets"]
    remaining = {t.net.name for t in b.tracks}
    assert remaining == {"SIG1"}, remaining


def test_gate_from_drc_report_catches_items_not_allowed_even_in_fast_mode():
    rep = {
        "violations": [
            {
                "type": "items_not_allowed",
                "severity": "error",
                "description": "Track inside keepout",
                "items": [
                    {"description": "Track [TEMP_HUMID_SCL] on F.Cu"},
                    {"description": "Zone 'U9_Keepout' rule area"},
                ],
            },
            {
                "type": "shorting_items",
                "severity": "error",
                "description": "Stale zone fill item in fast mode",
                "items": [
                    {"description": "Zone 'GND' on F.Cu"},
                    {"description": "Track [SIG1] on F.Cu"},
                ],
            },
        ],
        "unconnected_items": [],
    }
    shorts, crossings, clearances, _unconn, samples = ar._gate_from_drc_report(rep, ignore_zone_items=True)
    assert shorts == 0  # stale-zone shorting_items ignored in fast mode
    assert crossings == 0
    assert clearances == 1  # items_not_allowed is NEVER ignored even if a Zone item appears
    assert len(samples) == 1 and samples[0]["type"] == "items_not_allowed"


def test_netclass_power_width_preserved_even_when_equal_to_requested_width(monkeypatch, tmp_path):
    # +5V is declared as 0.8 mm in PROJ_RULES ("Power"). Passing track_width_mm=0.8 must STILL register
    # +5V in --power-nets and must NOT let fine-pitch retry shrink --track-width to 0.2 mm.
    from kipy.geometry import Angle, Vector2

    def _make_pad(num, net, x, y):
        return SimpleNamespace(
            number=num, net=SimpleNamespace(name=net), position=Vector2.from_xy_mm(x, y),
            pad_type="PT_SMD", orientation=Angle.from_degrees(0.0),
            padstack=SimpleNamespace(
                copper_layers=[SimpleNamespace(size=Vector2.from_xy_mm(0.4, 0.8))],
                drill=SimpleNamespace(diameter=Vector2.from_xy_mm(0.0, 0.0)),
            ),
        )

    def _make_fp(ref, x, y, pads, name="U_SOIC"):
        return SimpleNamespace(
            reference_field=SimpleNamespace(text=SimpleNamespace(value=ref)),
            value_field=SimpleNamespace(text=SimpleNamespace(value=ref)),
            position=Vector2.from_xy_mm(x, y), orientation=Angle.from_degrees(0.0), layer=3,
            definition=SimpleNamespace(id=SimpleNamespace(name=name), pads=pads),
            _bb=SimpleNamespace(pos=Vector2.from_xy_mm(x - 1, y - 1), size=Vector2.from_xy_mm(2, 2)),
        )

    b = _FakeBoard()
    # Add fine-pitch (0.65 mm) +5V pads so min_pad_pitch <= 0.85 triggers the retry path on failure
    b.fps.append(
        _make_fp("U99", 25.0, 50.0, [_make_pad("1", "+5V", 25.0, 50.0), _make_pad("2", "GND", 25.65, 50.0)])
    )
    h = _Harness(monkeypatch, tmp_path, b, route_failed=["+5V"], add_copper=False)
    ar.autoroute_nets(["+5V"], track_width_mm=0.8, fast=True)
    assert len(h.route_calls) >= 1
    for cmd in h.route_calls:
        assert "--power-nets" in cmd and "+5V" in cmd
        w_val = float(cmd[cmd.index("--track-width") + 1])
        assert w_val >= 0.8, f"power batch shrunk to {w_val} in {cmd}"


def test_fine_pitch_power_net_capped_to_safe_clearance_width(monkeypatch, tmp_path):
    # A 0.50 mm pitch IC pin on NetClass Power (0.80 mm) must be capped to 0.20 mm automatically so it never
    # violates clearance against its adjacent 0.50 mm neighbor pin.
    from kipy.geometry import Angle, Vector2

    def _mp(num, net, x, y):
        return SimpleNamespace(
            number=num, net=SimpleNamespace(name=net), position=Vector2.from_xy_mm(x, y),
            pad_type="PT_SMD", orientation=Angle.from_degrees(0.0),
            padstack=SimpleNamespace(
                copper_layers=[SimpleNamespace(size=Vector2.from_xy_mm(1.45, 0.30))],
                drill=SimpleNamespace(diameter=Vector2.from_xy_mm(0.0, 0.0)),
            ),
        )

    b = _FakeBoard()
    b.fps.append(
        SimpleNamespace(
            reference_field=SimpleNamespace(text=SimpleNamespace(value="U7")),
            value_field=SimpleNamespace(text=SimpleNamespace(value="ADS1115")),
            position=Vector2.from_xy_mm(20.0, 50.0), orientation=Angle.from_degrees(0.0), layer=3,
            definition=SimpleNamespace(
                id=SimpleNamespace(name="VSSOP-10"),
                pads=[_mp("7", "AIN3", 20.0, 50.0), _mp("8", "+5V", 20.0, 50.5), _mp("9", "SDA", 20.0, 51.0)],
            ),
            _bb=SimpleNamespace(pos=Vector2.from_xy_mm(18, 48), size=Vector2.from_xy_mm(4, 5)),
        )
    )
    h = _Harness(monkeypatch, tmp_path, b, add_copper=False)
    ar.autoroute_nets(["+5V", "SDA"], track_width_mm=0.2, fast=True)
    cmd = h.route_calls[-1]
    assert "--power-nets" in cmd and "+5V" in cmd
    pw_nets = cmd[cmd.index("--power-nets") + 1: cmd.index("--power-nets-widths")]
    pw_widths = cmd[cmd.index("--power-nets-widths") + 1:]
    w_5v = float(pw_widths[pw_nets.index("+5V")])
    assert w_5v <= 0.25, f"expected 0.50mm-pitch +5V to be capped <=0.25, got {w_5v}"


def test_collect_body_infos_rotates_pad_by_pad_orientation_before_padstack_angle():
    # L1.1 rotated -90 deg: copper size is 5.4 x 2.9 (hw=2.7, hh=1.45), pad.orientation=-90, padstack.angle=0.
    # After rotation, hw=1.45, hh=2.7, so a via just outside the narrow X edge (+1.95 mm) is NOT via-in-pad,
    # whereas a via inside the long Y span (+2.0 mm) IS via-in-pad.
    from kipy.geometry import Angle, Vector2

    pad = SimpleNamespace(
        number="1", net=SimpleNamespace(name="SW"), position=Vector2.from_xy_mm(208.2, 136.15),
        pad_type="PT_SMD", orientation=Angle.from_degrees(-90.0),
        padstack=SimpleNamespace(
            angle=Angle.from_degrees(0.0),
            copper_layers=[SimpleNamespace(size=Vector2.from_xy_mm(5.4, 2.9))],
        ),
    )
    fp = SimpleNamespace(
        reference_field=SimpleNamespace(text=SimpleNamespace(value="L1")),
        value_field=SimpleNamespace(text=SimpleNamespace(value="10uH")),
        position=Vector2.from_xy_mm(208.2, 141.0), orientation=Angle.from_degrees(-90.0), layer=3,
        definition=SimpleNamespace(id=SimpleNamespace(name="L_12x12"), pads=[pad]),
    )
    b = SimpleNamespace(get_footprints=lambda: [fp], get_layer_name=lambda _i: "F.Cu")
    _infos, smd_pads = ar._collect_body_infos(b)
    assert len(smd_pads) == 1
    assert smd_pads[0]["hw"] == pytest.approx(1.45, abs=1e-4)
    assert smd_pads[0]["hh"] == pytest.approx(2.7, abs=1e-4)
    # Via 2.0 mm right of center clears narrow axis (1.45 + 0.15 = 1.60 < 2.0) -> clean
    assert ar.find_vias_in_smd_pads([("GND", 210.2, 136.15, 0.6, 0.3)], smd_pads) == []
    # Via 2.0 mm south of center lands inside rotated long axis (hh=2.7 > 2.0) -> rejected
    hits = ar.find_vias_in_smd_pads([("GND", 208.2, 138.15, 0.6, 0.3)], smd_pads)
    assert len(hits) == 1 and hits[0]["pad"] == "L1.1"
