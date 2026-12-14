"""Sprint A unit & regression tests for autoroute bugfixes, overrides, compact JSON, and EMI rules."""

from __future__ import annotations

import contextlib
import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import autoroute as ar  # noqa: E402
from tools.emi_rules import (  # noqa: E402
    build_per_net_emi_soft_zones,
    classify_noisy_components,
    classify_sensitive_nets,
)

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
            "clearance_mm": 0.2,
            "track_width_mm": 0.2,
            "via_diameter_mm": 0.6,
            "via_drill_mm": 0.3,
            "diff_pair_width_mm": 0.2,
            "diff_pair_gap_mm": 0.2,
        },
        "Power": {
            "clearance_mm": 0.2,
            "track_width_mm": 0.8,
            "via_diameter_mm": 0.8,
            "via_drill_mm": 0.4,
            "diff_pair_width_mm": 0.2,
            "diff_pair_gap_mm": 0.2,
        },
    },
    "netclass_assignments": {"+5V": "Power"},
    "netclass_patterns": [],
}


MINIMAL_PCB_TEXT = """(kicad_pcb (version 20240108) (generator "test")
  (general (thickness 1.6))
  (layers
    (0 "F.Cu" signal)
    (31 "B.Cu" signal)
    (44 "Edge.Cuts" user)
  )
  (net 0 "")
  (net 1 "SIG_1")
  (net 2 "+12V")
  (gr_rect (start 0 0) (end 40 30) (layer "Edge.Cuts") (stroke (width 0.1)))
  (footprint "Resistor_SMD:R_0603" (layer "F.Cu") (at 5 15)
    (property "Reference" "R1" (at 0 0) (layer "F.SilkS"))
    (pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 1 "SIG_1"))
  )
  (footprint "Resistor_SMD:R_0603" (layer "F.Cu") (at 25 15)
    (property "Reference" "R2" (at 0 0) (layer "F.SilkS"))
    (pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 1 "SIG_1"))
  )
  (footprint "Resistor_SMD:R_0603" (layer "F.Cu") (at 5 6)
    (property "Reference" "R3" (at 0 0) (layer "F.SilkS"))
    (pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 2 "+12V"))
  )
  (footprint "Resistor_SMD:R_0603" (layer "F.Cu") (at 25 6)
    (property "Reference" "R4" (at 0 0) (layer "F.SilkS"))
    (pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 2 "+12V"))
  )
)
"""


@pytest.fixture(autouse=True)
def _clean_caches():
    ar.reset_autoroute_caches()
    yield
    ar.reset_autoroute_caches()


class _FakeBoard:
    def __init__(self, with_zone: bool = True):
        from kipy.geometry import Angle, Vector2

        self.name = "fake.kicad_pcb"
        self.tracks: list = []
        self.vias: list = []
        self.refills = 0
        self.updated_items: list = []
        self.removed_items: list = []

        def pad(num, net, x, y, smd=True):
            return SimpleNamespace(
                number=num,
                net=SimpleNamespace(name=net),
                position=Vector2.from_xy_mm(x, y),
                pad_type="PT_SMD" if smd else "PT_PTH",
                orientation=Angle.from_degrees(0.0),
                padstack=SimpleNamespace(
                    type=0 if smd else 1,
                    copper_layers=[SimpleNamespace(size=Vector2.from_xy_mm(1.0, 1.0))],
                    drill=SimpleNamespace(diameter=Vector2.from_xy_mm(0.0 if smd else 1.0, 0.0 if smd else 1.0)),
                ),
            )

        def fp(ref, x, y, w, h, pads, val="", name="R_0805"):
            return SimpleNamespace(
                reference_field=SimpleNamespace(text=SimpleNamespace(value=ref)),
                value_field=SimpleNamespace(text=SimpleNamespace(value=val)),
                position=Vector2.from_xy_mm(x, y),
                orientation=Angle.from_degrees(0.0),
                layer=3,
                definition=SimpleNamespace(id=SimpleNamespace(name=name), pads=pads),
                _bb=SimpleNamespace(pos=Vector2.from_xy_mm(x - w / 2, y - h / 2), size=Vector2.from_xy_mm(w, h)),
            )

        self.fps = [
            fp("L1", 50, 50, 12, 12, [pad("1", "SW", 45, 50), pad("2", "+5V", 55, 50)], name="L_12x12"),
            fp("R1", 70, 50, 3, 1.6, [pad("1", "SIG1", 69, 50), pad("2", "+5V", 71, 50)]),
            fp("R2", 30, 50, 3, 1.6, [pad("1", "SIG1", 29, 50), pad("2", "+5V", 31, 50)]),
            fp("J1", 10, 20, 4, 4, [pad("1", "USBD+", 10, 19.5), pad("2", "USBD-", 10, 20.5)], name="USB_C"),
            fp("U3", 80, 20, 4, 4, [pad("1", "USBD+", 80, 19.5), pad("2", "USBD-", 80, 20.5)], name="MCU"),
        ]
        self.zones = [SimpleNamespace(name="gnd", net=SimpleNamespace(name="GND"), layers=[34], outline="o")] if with_zone else []

    def get_tracks(self):
        return list(self.tracks)

    def get_vias(self):
        return list(self.vias)

    def get_footprints(self):
        return list(self.fps)

    def get_zones(self):
        return list(self.zones)

    def get_nets(self):
        return [SimpleNamespace(name=n) for n in ("SIG1", "SW", "+5V", "GND", "USBD+", "USBD-")]

    def refill_zones(self):
        self.refills += 1

    def get_copper_layer_count(self):
        return 2

    def get_layer_name(self, lid):
        return {3: "F.Cu", 34: "B.Cu"}.get(int(lid), "F.Cu")

    def get_item_bounding_box(self, fp, include_text=False):
        return fp._bb

    def add_track(self, net, x0, y0, x1, y1, layer=3, width_mm=0.2):
        from kipy.board_types import Track
        from kipy.geometry import Vector2
        from kipy.util.units import from_mm

        tr = Track()
        tr._proto.net.name = net
        tr.layer = layer
        tr.width = from_mm(width_mm)
        tr.start = Vector2.from_xy_mm(x0, y0)
        tr.end = Vector2.from_xy_mm(x1, y1)
        self.tracks.append(tr)
        return tr

    def update_items(self, items):
        self.updated_items.extend(items)

    def remove_items(self, items):
        self.removed_items.extend(items)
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


class _Harness:
    def __init__(self, monkeypatch, tmp_path, board, route_failed=None, add_copper=True, new_vias=None):
        self.board = board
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
            if Path(path).name.startswith(("routed_", "relaxed_routed_", "diff_")):
                segs = [("SIG1", "F.Cu", 0.2, 29.0, 50.0, 69.0, 50.0)] if h.add_copper else []
                return (segs, list(h.new_vias))
            return ([], [])

        def fake_gate(path, ignore_zone_items=False):
            unconn = {n: 1 for n in h.route_failed}
            return (0, 0, 0, unconn, [])

        def fake_run(cmd, **kw):
            h.route_calls.append(list(cmd))
            out = Path(cmd[cmd.index("--output") + 1])
            src = Path(cmd[2])
            out.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
            summary = {
                "failed": len(h.route_failed),
                "failed_nets": h.route_failed,
                "failed_single": h.route_failed,
                "failed_diff_pairs": h.route_failed,
            }
            return SimpleNamespace(returncode=0, stdout="JSON_SUMMARY: " + json.dumps(summary) + "\n", stderr="")

        def fake_inject(board_, before_segs, before_vias, after_segs, after_vias, rip_set, label, allowed_nets=None):
            h.inject_calls.append(set(allowed_nets or set()))
            nets = sorted(allowed_nets or [])
            if h.add_copper and nets:
                for n in nets:
                    board_.add_track(n, 29, 50 + len(board_.tracks), 69, 50 + len(board_.tracks))
                return (len(nets), len(h.new_vias), 0, [])
            return (0, 0, 0, [])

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
        monkeypatch.setattr(ar.subprocess, "run", fake_run)
        monkeypatch.setattr(placement, "_get_board_edge_bbox", lambda b: None)
        monkeypatch.setattr(zones, "summarize_zone_islands", lambda p: ({}, [], []))
        monkeypatch.setattr(ar, "_ensure_krt_available", lambda: None)


# ---------------------------------------------------------------------------
# Bug #1: _ROUTER_SESSION_CACHE keyed on board bytes SHA-256 & zero stale copper
# ---------------------------------------------------------------------------

def test_router_session_cache_hits_across_temp_dirs_and_zero_stale_copper(tmp_path: Path) -> None:
    if not (ar.KRT_PY_ROUTER / "router_session.py").exists():
        pytest.skip("KiCadRoutingTools RouterSession not installed on this host")

    d1 = tmp_path / "snap_dir_1"
    d2 = tmp_path / "snap_dir_2"
    d3 = tmp_path / "snap_dir_3"
    d1.mkdir()
    d2.mkdir()
    d3.mkdir()

    p1 = d1 / "board.kicad_pcb"
    p2 = d2 / "board.kicad_pcb"
    p3 = d3 / "board.kicad_pcb"

    p1.write_text(MINIMAL_PCB_TEXT, encoding="utf-8")
    p2.write_text(MINIMAL_PCB_TEXT, encoding="utf-8")  # Identical bytes, DIFFERENT directory & mtime!
    # Mutated board (extra segment on +12V) -> different SHA-256!
    mutated_txt = MINIMAL_PCB_TEXT.replace(
        "\n)\n",
        '\n  (segment (start 5 6) (end 12 6) (width 0.2) (layer "F.Cu") (net 2))\n)\n',
    )
    p3.write_text(mutated_txt, encoding="utf-8")

    # 1. First call builds session -> cache miss
    r1 = ar.route_nets_via_session(
        p1,
        ["SIG_1"],
        layers=["F.Cu", "B.Cu"],
        track_width_mm=0.2,
        clearance_mm=0.15,
        grid_step_mm=0.2,
    )
    assert r1["ok"] is True and r1["routed"] == ["SIG_1"]
    assert r1["session_cache_hit"] is False
    assert len(r1["segments"]) >= 1

    # 2. Second call on a DIFFERENT temp path with IDENTICAL bytes -> CACHE HIT!
    # AND re-routing SIG_1 must NOT suffer stale-copper leakage (must route SIG_1 fresh, not already_routed=[]).
    r2 = ar.route_nets_via_session(
        p2,
        ["SIG_1"],
        layers=["F.Cu", "B.Cu"],
        track_width_mm=0.2,
        clearance_mm=0.15,
        grid_step_mm=0.2,
    )
    assert r2["ok"] is True and r2["routed"] == ["SIG_1"]
    assert r2["session_cache_hit"] is True
    assert len(r2["segments"]) >= 1, "Stale copper leaked into cached RouterSession!"

    # 3. Third call on a MUTATED board -> CACHE MISS (fresh session built with mutated board)!
    r3 = ar.route_nets_via_session(
        p3,
        ["+12V"],
        layers=["F.Cu", "B.Cu"],
        track_width_mm=0.2,
        clearance_mm=0.15,
        grid_step_mm=0.2,
    )
    assert r3["ok"] is True and r3["routed"] == ["+12V"]
    assert r3["session_cache_hit"] is False


# ---------------------------------------------------------------------------
# Bug #2: move_group_and_reroute init_hits (no NameError!) + auto_nudge / dry_run
# ---------------------------------------------------------------------------

def test_move_group_and_reroute_auto_nudge_no_nameerror_and_overrides(monkeypatch) -> None:
    from kipy.geometry import Angle, Vector2

    b = _FakeBoard(with_zone=True)
    # Add a through-hole connector J3 on F.Cu (layer 3) whose pad will land on a foreign B.Cu (layer 34) track
    j3_pad = SimpleNamespace(
        number="1",
        net=SimpleNamespace(name="PUMP_1"),
        position=Vector2.from_xy_mm(20.0, 30.0),
        pad_type="PT_PTH",
        orientation=Angle.from_degrees(0.0),
        padstack=SimpleNamespace(
            type=1,
            copper_layers=[SimpleNamespace(size=Vector2.from_xy_mm(1.8, 1.8))],
            drill=SimpleNamespace(diameter=Vector2.from_xy_mm(1.0, 1.0)),
        ),
    )
    j3 = SimpleNamespace(
        reference_field=SimpleNamespace(text=SimpleNamespace(value="J3")),
        value_field=SimpleNamespace(text=SimpleNamespace(value="JST")),
        position=Vector2.from_xy_mm(20.0, 30.0),
        orientation=Angle.from_degrees(0.0),
        layer=3,
        definition=SimpleNamespace(id=SimpleNamespace(name="JST_2P"), pads=[j3_pad]),
        _bb=SimpleNamespace(pos=Vector2.from_xy_mm(18.0, 28.0), size=Vector2.from_xy_mm(4.0, 4.0)),
    )
    b.fps.append(j3)
    # Foreign B.Cu track right at y=30, x=24..28 so moving J3 by dx=+5mm lands PTH pad at (25, 30) directly on it!
    b.add_track("FOREIGN_BUS", 24.0, 30.0, 28.0, 30.0, layer=34, width_mm=0.6)

    import tools.placement as placement

    monkeypatch.setattr(ar, "connect", lambda: (None, b))
    monkeypatch.setattr(ar, "load_project_rules_dict", lambda _b: PROJ_RULES)
    monkeypatch.setattr(ar, "auto_drc_enabled", lambda: False)
    monkeypatch.setattr(ar, "live_commit", lambda *_a, **_k: contextlib.nullcontext())
    monkeypatch.setattr(ar, "fp_to_dict", lambda fp, _b: {"ref": fp.reference_field.text.value})
    monkeypatch.setattr(placement, "_get_board_edge_bbox", lambda _b: (0.0, 0.0, 100.0, 100.0))

    # 1. dry_run=True with auto_nudge=True exercises init_hits -> by_ref.items() (was NameError on all_fps!)
    #    and must NOT mutate J3's position!
    res_dry = json.loads(
        ar.move_group_and_reroute(
            ["J3"],
            dx_mm=5.0,
            dy_mm=0.0,
            reroute_external=False,
            auto_nudge=True,
            dry_run=True,
        )
    )
    assert res_dry["status"] == "dry_run"
    assert res_dry["dry_run"] is True and res_dry["board_modified"] is False
    assert res_dry["auto_nudge"] is not None
    assert "FOREIGN_BUS" in res_dry["auto_nudge"]["cleared_foreign_tracks"]
    assert res_dry["delta_mm"] != [5.0, 0.0]  # Nudged off the foreign B.Cu track!
    assert b.updated_items == []  # Board untouched!

    # 2. auto_nudge=False locks exact mechanical coordinates [5.0, 0.0] even when landing on foreign track
    res_locked = json.loads(
        ar.move_group_and_reroute(
            ["J3"],
            dx_mm=5.0,
            dy_mm=0.0,
            reroute_external=False,
            auto_nudge=False,
            refill_zones=False,
            auto_stitch_gnd=False,
            dry_run=False,
        )
    )
    assert res_locked["status"] == "ok"
    assert res_locked["auto_nudge"] is None
    assert res_locked["delta_mm"] == [5.0, 0.0]
    assert res_locked["zones_refilled"] is False
    assert b.refills == 0


# ---------------------------------------------------------------------------
# Bug #3: _fail_memo_get invalidates when toggling new/existing routing params
# ---------------------------------------------------------------------------

def test_fail_memo_invalidates_on_all_override_toggles(monkeypatch, tmp_path: Path) -> None:
    b = _FakeBoard()
    h = _Harness(monkeypatch, tmp_path, b, route_failed=["SIG1"], add_copper=False)

    # Initial failure populates fail memo
    r0 = json.loads(ar.autoroute_nets(["SIG1"], fast=True))
    assert r0["status"] == "ok" and "SIG1" in r0["failed_nets"]
    calls_base = len(h.route_calls)

    # Identical call -> unchanged_failure (0 new route calls)
    r_dup = json.loads(ar.autoroute_nets(["SIG1"], fast=True))
    assert r_dup["status"] == "unchanged_failure"
    assert len(h.route_calls) == calls_base

    # Toggling each parameter MUST bypass fail memo and trigger a fresh search!
    toggles = [
        {"emi_avoidance": False},
        {"bundle_buses": False},
        {"allow_via_in_pad": True},
        {"respect_explicit_width": True},
        {"negotiate": False},
        {"layer_costs": [1.0, 3.0]},
        {"custom_soft_penalty_zones": [{"min_x": 0, "min_y": 0, "max_x": 5, "max_y": 5, "track_cost": 5000}]},
        {"pad_subsets": {"SIG1": ["R1.1", "R2.1"]}},
    ]
    for kwargs in toggles:
        prev = len(h.route_calls)
        r = json.loads(ar.autoroute_nets(["SIG1"], fast=True, **kwargs))
        assert r["status"] != "unchanged_failure", f"Toggle {kwargs} falsely hit unchanged_failure!"
        assert len(h.route_calls) > prev, f"Toggle {kwargs} did not trigger a fresh search!"


# ---------------------------------------------------------------------------
# Bitter-Lesson Overrides, Observability & Compact JSON in autoroute_nets
# ---------------------------------------------------------------------------

def test_autoroute_nets_respect_explicit_width_skips_netclass_promotion(monkeypatch, tmp_path: Path) -> None:
    b = _FakeBoard()
    h = _Harness(monkeypatch, tmp_path, b, add_copper=False)

    # Default (respect_explicit_width=False): +5V inherits 0.8mm from NetClass Power
    ar.autoroute_nets(["+5V"], track_width_mm=0.2, fast=True)
    cmd_default = h.route_calls[-1]
    assert "--power-nets" in cmd_default and "+5V" in cmd_default

    # With respect_explicit_width=True: +5V must stay at 0.2mm (NOT promoted to 0.8mm!)
    ar.autoroute_nets(["+5V"], track_width_mm=0.2, fast=True, respect_explicit_width=True)
    cmd_explicit = h.route_calls[-1]
    assert "--power-nets" not in cmd_explicit
    assert float(cmd_explicit[cmd_explicit.index("--track-width") + 1]) == pytest.approx(0.2)


def test_autoroute_nets_allow_via_in_pad_and_layer_costs_overrides(monkeypatch, tmp_path: Path) -> None:
    b = _FakeBoard()
    # New SIG1 via dropped directly on L1.1 SMD pad (45, 50)
    h = _Harness(monkeypatch, tmp_path, b, new_vias=[("SIG1", 45.0, 50.0, 0.6, 0.3)])

    # With allow_via_in_pad=True, via-in-pad is NOT rejected and SIG1 IS injected!
    res_str = ar.autoroute_nets(["SIG1"], fast=True, allow_via_in_pad=True, layer_costs=[1.0, 4.5])
    res = json.loads(res_str)
    assert res["status"] == "ok"
    assert "via_in_pad_rejected" not in res  # omitted when empty & verbose=False
    assert "SIG1" in h.inject_calls[-1]
    assert res["layer_costs_used"] == [1.0, 4.5]
    cmd = h.route_calls[-1]
    lc_idx = cmd.index("--layer-costs")
    assert cmd[lc_idx + 1 : lc_idx + 3] == ["1.0", "4.5"]


def test_autoroute_nets_surfaces_session_fallback_error_and_compact_json(monkeypatch, tmp_path: Path) -> None:
    b = _FakeBoard()
    _Harness(monkeypatch, tmp_path, b)

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated rust session crash")

    monkeypatch.setattr(ar, "route_nets_via_session", _boom)

    raw_compact = ar.autoroute_nets(["SIG1"], fast=True, in_process=True, verbose=False)
    # Compact JSON: no indentation newlines!
    assert "\n" not in raw_compact
    parsed = json.loads(raw_compact)
    assert parsed["status"] == "ok"
    assert parsed["engine"] == "route_py"
    assert parsed["session_fallback_error"] == "RuntimeError: simulated rust session crash"
    # Empty boilerplate keys MUST be omitted when verbose=False
    for omitted_key in (
        "shoved_blocker_nets",
        "shove_rolled_back",
        "zone_split_warnings",
        "bystander_nets_ignored",
        "unrouted_diagnostics",
        "frontier_diagnostics",
        "net_ordering",
    ):
        assert omitted_key not in parsed, f"Boilerplate key {omitted_key!r} should be omitted in compact mode"
    # Core fields ALWAYS present
    for core_key in ("status", "engine", "nets", "routed_count", "failed_count", "failed_nets", "segments_added", "vias_added"):
        assert core_key in parsed

    # Compare payload size against verbose=True
    raw_verbose = ar.autoroute_nets(["SIG1"], fast=True, in_process=True, verbose=True)
    parsed_v = json.loads(raw_verbose)
    assert "shoved_blocker_nets" in parsed_v and "zone_split_warnings" in parsed_v
    assert len(raw_compact) < len(raw_verbose)


def test_route_nets_via_session_forwards_optional_kwargs_via_signature(monkeypatch, tmp_path: Path) -> None:
    pcb = tmp_path / "sig_test.kicad_pcb"
    pcb.write_text(MINIMAL_PCB_TEXT, encoding="utf-8")

    captured: dict = {}

    class _FakeSession:
        init_ms = 1.23

        def route_nets(
            self,
            net_names,
            *,
            rip_existing=False,
            net_widths=None,
            soft_penalty_zones=None,
            per_net_soft_penalty_zones=None,
            bundle_buses=True,
            via_cost=None,
            cleanup=True,
            neckdown=True,
            layer_costs=None,
            pad_subsets=None,
            negotiate=True,
        ):
            captured.update(
                {
                    "layer_costs": layer_costs,
                    "pad_subsets": pad_subsets,
                    "negotiate": negotiate,
                    "soft_penalty_zones": soft_penalty_zones,
                }
            )
            return {"ok": True, "routed": list(net_names), "failed": [], "segments": [], "vias": []}

    monkeypatch.setattr(ar, "_get_or_create_router_session", lambda *a, **k: (_FakeSession(), False))
    res = ar.route_nets_via_session(
        pcb,
        ["SIG_1"],
        layer_costs=[1.0, 2.5],
        pad_subsets={"SIG_1": ["R1.1", "R2.1"]},
        negotiate=False,
        soft_penalty_zones=[{"min_x": 0, "min_y": 0, "max_x": 2, "max_y": 2, "track_cost": 1000}],
    )
    assert res["ok"] is True
    assert captured["layer_costs"] == [1.0, 2.5]
    assert captured["pad_subsets"] == {"SIG_1": ["R1.1", "R2.1"]}
    assert captured["negotiate"] is False
    assert len(captured["soft_penalty_zones"]) == 1


def test_autoroute_nets_docstring_via_cost_matches_default() -> None:
    default_vc = inspect.signature(ar.autoroute_nets).parameters["via_cost"].default
    assert default_vc == 260
    assert "default 260" in (ar.autoroute_nets.__doc__ or "")


# ---------------------------------------------------------------------------
# autoroute_diff_pairs: fast, refill_zones, unrouted_diagnostics, session_fallback_error
# ---------------------------------------------------------------------------

def test_autoroute_diff_pairs_fast_no_refill_and_failure_diagnostics(monkeypatch, tmp_path: Path) -> None:
    b = _FakeBoard(with_zone=True)
    h = _Harness(monkeypatch, tmp_path, b, route_failed=[], add_copper=True)
    monkeypatch.setattr(ar, "_count_short_cross_drc", lambda p: (0, 0, []))

    # 1. fast=True / refill_zones=False skips board.refill_zones()
    r_fast = json.loads(
        ar.autoroute_diff_pairs(["USBD*"], fast=True, refill_zones=False, in_process=False)
    )
    assert r_fast["status"] == "ok"
    assert r_fast["fast_mode"] is True
    assert r_fast["zones_refilled"] is False
    assert b.refills == 0

    # 2. When RouterSession raises AND diff pair fails, surface BOTH session_fallback_error AND unrouted_diagnostics!
    h.route_failed = ["USBD"]
    h.add_copper = False
    fake_diag = [{"net": "USBD+", "endpoints": [{"pos_mm": [10.0, 19.5], "pad_layer": "F.Cu"}]}]
    monkeypatch.setattr(ar, "_diagnose_unrouted_endpoints", lambda *a, **k: fake_diag)
    monkeypatch.setattr(
        ar,
        "route_diff_pairs_via_session",
        lambda *a, **k: (_ for _ in ()).throw(ValueError("dp session failed")),
    )

    raw_fail = ar.autoroute_diff_pairs(["USBD*"], in_process=True, refill_zones=False)
    assert "\n" not in raw_fail  # compact JSON!
    r_fail = json.loads(raw_fail)
    assert r_fail["status"] == "ok"
    assert r_fail["failed_pairs"] == ["USBD"]
    assert r_fail["session_fallback_error"] == "ValueError: dp session failed"
    assert r_fail["unrouted_diagnostics"] == fake_diag


# ---------------------------------------------------------------------------
# tools/emi_rules.py: explicit override parameters
# ---------------------------------------------------------------------------

def test_emi_rules_explicit_overrides() -> None:
    fps = [
        {
            "ref": "U1",
            "value": "TPS54331",
            "footprint": "SOIC-8",
            "layer": "F.Cu",
            "bbox": (0.0, 0.0, 5.0, 5.0),
            "pads": [{"number": "1", "net": "+12V"}],
        },
        {
            "ref": "U_CUSTOM",
            "value": "MYSTERY_CHIP",
            "footprint": "QFN-16",
            "layer": "F.Cu",
            "bbox": (10.0, 0.0, 15.0, 5.0),
            "pads": [{"number": "1", "net": "MISC_1"}],
        },
    ]

    # Exclude U1, force U_CUSTOM as noisy
    noisy = classify_noisy_components(fps, extra_noisy_refs={"U_CUSTOM"}, exclude_noisy_refs={"U1"})
    refs = {c["ref"]: c["category"] for c in noisy}
    assert "U1" not in refs
    assert refs["U_CUSTOM"] == "custom_noisy"

    # Force a normally non-sensitive net as sensitive
    sens = classify_sensitive_nets(["LED_1", "CUSTOM_SIG"], extra_sensitive_nets={"CUSTOM_SIG"})
    assert sens == ["CUSTOM_SIG"]

    per_net, summary = build_per_net_emi_soft_zones(
        ["LED_1", "CUSTOM_SIG"],
        fps,
        layers=["F.Cu", "B.Cu"],
        extra_noisy_refs={"U_CUSTOM"},
        exclude_noisy_refs={"U1"},
        extra_sensitive_nets={"CUSTOM_SIG"},
    )
    assert summary["sensitive_nets"] == ["CUSTOM_SIG"]
    assert [c["ref"] for c in summary["noisy_components"]] == ["U_CUSTOM"]
    assert "CUSTOM_SIG" in per_net and {z["ref"] for z in per_net["CUSTOM_SIG"]} == {"U_CUSTOM"}
