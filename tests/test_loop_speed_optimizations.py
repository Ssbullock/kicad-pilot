"""Regression & benchmark tests for live agent loop speed optimizations.

Covers:
1. `fix_gnd_islands_and_thermals` (tools/zones_and_3d.py):
   - Skips redundant pre-refill when target copper zones already have filled polygons.
   - Clean no-op (`vias_added == 0`) skips BOTH pre-refill and post-refill (< 0.5s on HydroPCB copy).
   - `force_refill_before=True` or genuinely unfilled pours still trigger pre-refill.
   - Only refills ONCE at the end when `vias_added > 0`.
2. `autoroute_nets` & `tools/consolidated.py`:
   - In-process Stage-2 relaxed retry inside `RouterSession` resolves soft-penalty-blocked nets
     without spawning slow `route.py` subprocess, while preserving magnetic/inductor penalties + `negotiate=True`.
   - `fast=True` tightens fallback subprocess timeout to <= 14s, skips `refill_zones` by default
     (while respecting explicit `refill_zones=True`), and supports `verify_drc=False`.
   - `consolidated.autoroute(..., fast=True)` passes `refill_zones=False` unless forced.
3. `agent_runner.py`:
   - Parallel `asyncio.gather` execution of multi-tool read-only turns (3x 0.15s tools < 0.30s).
   - Sequential execution when any tool in the batch is mutating.
   - `fast_mode=True` and `tool_allowlist` filter LLM schemas to surgical subset (< 2,500 tokens)
     and drop default `max_turns` to 6.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import agent_runner  # noqa: E402
from tools import autoroute as ar  # noqa: E402
from tools import consolidated as ct  # noqa: E402
from tools import design_rules as dr  # noqa: E402
from tools import zones_and_3d as z3d  # noqa: E402

HYDRO_PCB = Path("/Users/simon/Hydropinics/HydroPCB/HydroPCB.kicad_pcb")


@pytest.fixture(autouse=True)
def _reset_ar_caches():
    ar.reset_autoroute_caches()
    yield
    ar.reset_autoroute_caches()


# ---------------------------------------------------------------------------
# 1. fix_gnd_islands_and_thermals: skip redundant pre-refill & fast no-op
# ---------------------------------------------------------------------------


def _copy_hydropcb(tmp_path: Path) -> Path:
    if not HYDRO_PCB.exists():
        pytest.skip("HydroPCB.kicad_pcb fixture not present on this host")
    dst = tmp_path / "HydroPCB.kicad_pcb"
    shutil.copy2(HYDRO_PCB, dst)
    pro = HYDRO_PCB.with_suffix(".kicad_pro")
    if pro.exists():
        shutil.copy2(pro, dst.with_suffix(".kicad_pro"))
    return dst


def test_fix_gnd_islands_hydropcb_noop_skips_redundant_refills_and_is_fast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a temp copy of HydroPCB (already-filled pours), clean no-op does 0 refills in < 0.5s."""
    from tools.headless_board import _close_all_headless
    from tools.ipc_client import connect

    dst = _copy_hydropcb(tmp_path)
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(dst))
    _close_all_headless()
    try:
        _, board = connect()
        refill_calls = {"n": 0}
        orig_refill = board.refill_zones

        def _counting_refill():
            refill_calls["n"] += 1
            return orig_refill()

        board.refill_zones = _counting_refill
        clean_drc = {"unconnected_items": [], "violations": []}

        with (
            mock.patch.object(z3d, "connect", return_value=(None, board)),
            mock.patch.object(dr, "run_drc_cached", return_value=clean_drc),
        ):
            t0 = time.perf_counter()
            res = json.loads(z3d.fix_gnd_islands_and_thermals(refill_before=True))
            elapsed = time.perf_counter() - t0

        assert res["status"] == "no_op", res
        assert res["vias_added"] == 0
        assert res["refill_before_performed"] is False
        assert res["refill_before_skipped_already_filled"] is True
        assert res["refill_after_performed"] is False
        assert refill_calls["n"] == 0, f"Expected 0 refills on already-filled no-op, got {refill_calls['n']}"
        assert elapsed < 0.5, f"Clean no-op took {elapsed:.3f}s (expected < 0.5s)"

        # Explicit force_refill_before=True must still run pre-refill once
        with (
            mock.patch.object(z3d, "connect", return_value=(None, board)),
            mock.patch.object(dr, "run_drc_cached", return_value=clean_drc),
        ):
            res_forced = json.loads(
                z3d.fix_gnd_islands_and_thermals(refill_before=True, force_refill_before=True)
            )
        assert res_forced["refill_before_performed"] is True
        assert res_forced["refill_after_performed"] is False
        assert refill_calls["n"] == 1
    finally:
        _close_all_headless()


def test_fix_gnd_islands_refills_once_when_vias_added_and_prefills_when_unfilled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Already-filled zone + 1 added via -> exactly 1 refill (after only). Unfilled zone -> pre-refill runs."""
    from tools.headless_board import _close_all_headless
    from tools.ipc_client import connect

    filled_line = '\t\t(filled_polygon (layer "F.Cu") (pts (xy 101 101) (xy 129 101) (xy 129 129) (xy 101 129)))\n'
    raw_filled_text = (
        """(kicad_pcb (version 20241229) (generator "test")
\t(layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user) (46 "F.CrtYd" user))
\t(net 0 "")
\t(net 1 "GND")
\t(gr_rect (start 100 100) (end 130 130) (stroke (width 0.1)) (layer "Edge.Cuts"))
\t(footprint "Test:C0603" (layer "F.Cu") (at 108 110)
\t\t(property "Reference" "C1" (at 0 -2) (layer "F.SilkS"))
\t\t(fp_rect (start -1.4 -0.8) (end 1.4 0.8) (stroke (width 0.05)) (layer "F.CrtYd"))
\t\t(pad "1" smd rect (at -0.7 0) (size 0.8 0.8) (layers "F.Cu" "F.Mask") (net 1 "GND"))
\t)
\t(zone (net 1) (net_name "GND") (layer "F.Cu") (hatch edge 0.5) (connect_pads (clearance 0.2)) (min_thickness 0.2)
\t\t(fill yes)
\t\t(polygon (pts (xy 101 101) (xy 129 101) (xy 129 129) (xy 101 129)))
"""
        + filled_line
        + "\t)\n)\n"
    )
    filled_pcb = tmp_path / "filled.kicad_pcb"
    filled_pcb.write_text(raw_filled_text, encoding="utf-8")

    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(filled_pcb))
    _close_all_headless()
    try:
        _, board = connect()
        refill_calls = {"n": 0}
        orig_refill = board.refill_zones
        board.refill_zones = lambda: (refill_calls.__setitem__("n", refill_calls["n"] + 1), orig_refill())[1]

        unconn_drc = {
            "unconnected_items": [
                {
                    "description": "Missing connection",
                    "items": [{"description": "Pad 1 [GND] of C1 on F.Cu", "pos": {"x": 107.3, "y": 110.0}}],
                }
            ],
            "violations": [],
        }
        with (
            mock.patch.object(z3d, "connect", return_value=(None, board)),
            mock.patch.object(dr, "run_drc_cached", return_value=unconn_drc),
        ):
            res = json.loads(z3d.fix_gnd_islands_and_thermals(net_names=["GND"], refill_before=True))

        assert res["status"] == "ok", res
        assert res["vias_added"] >= 1
        assert res["refill_before_performed"] is False
        assert res["refill_before_skipped_already_filled"] is True
        assert res["refill_after_performed"] is True
        assert refill_calls["n"] == 1  # ONLY post-refill ran!
    finally:
        _close_all_headless()

    # Unfilled zone (no filled_polygon) MUST run pre-refill
    unfilled_pcb = tmp_path / "unfilled.kicad_pcb"
    unfilled_pcb.write_text(raw_filled_text.replace(filled_line, ""), encoding="utf-8")
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(unfilled_pcb))
    _close_all_headless()
    try:
        _, board2 = connect()
        refill_calls2 = {"n": 0}
        orig_refill2 = board2.refill_zones
        board2.refill_zones = lambda: (refill_calls2.__setitem__("n", refill_calls2["n"] + 1), orig_refill2())[1]

        with (
            mock.patch.object(z3d, "connect", return_value=(None, board2)),
            mock.patch.object(dr, "run_drc_cached", return_value={"unconnected_items": [], "violations": []}),
        ):
            res2 = json.loads(z3d.fix_gnd_islands_and_thermals(net_names=["GND"], refill_before=True))
        assert res2["refill_before_performed"] is True
        assert res2["refill_before_skipped_already_filled"] is False
        assert refill_calls2["n"] == 1
    finally:
        _close_all_headless()


# ---------------------------------------------------------------------------
# 2. autoroute_nets: in-process Stage-2 retry, fast=True caps & consolidated
# ---------------------------------------------------------------------------


_PROJ_RULES = {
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
        }
    },
    "netclass_assignments": {},
    "netclass_patterns": [],
}


class _MiniBoard:
    def __init__(self, with_zone: bool = True):
        from kipy.geometry import Angle, Vector2

        self.name = "mini.kicad_pcb"
        self.tracks: list = []
        self.vias: list = []
        self.refills = 0

        def pad(num, net, x, y):
            return SimpleNamespace(
                number=num,
                net=SimpleNamespace(name=net),
                position=Vector2.from_xy_mm(x, y),
                pad_type="PT_SMD",
                orientation=Angle.from_degrees(0.0),
                padstack=SimpleNamespace(
                    copper_layers=[SimpleNamespace(size=Vector2.from_xy_mm(0.9, 0.9))],
                    drill=SimpleNamespace(diameter=Vector2.from_xy_mm(0.0, 0.0)),
                ),
            )

        def fp(ref, x, y, w, h, pads, val="", name="SOIC-8"):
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
            fp("L1", 50, 50, 10, 10, [pad("1", "SW", 46, 50), pad("2", "+5V", 54, 50)], name="L_10x10"),
            fp("U1", 30, 50, 8, 8, [pad("1", "SIG_OK", 27, 48), pad("2", "SIG_TIGHT", 27, 52)], val="AMS1117"),
            fp("R1", 70, 50, 3, 2, [pad("1", "SIG_OK", 69, 48), pad("2", "SIG_TIGHT", 69, 52)], name="R_0805"),
        ]
        self.zones = [SimpleNamespace(name="gnd", net=SimpleNamespace(name="GND"), layers=[34])] if with_zone else []

    def get_tracks(self):
        return list(self.tracks)

    def get_vias(self):
        return list(self.vias)

    def get_footprints(self):
        return list(self.fps)

    def get_zones(self):
        return list(self.zones)

    def get_nets(self):
        return [SimpleNamespace(name=n) for n in ("SIG_OK", "SIG_TIGHT", "SW", "+5V", "GND")]

    def refill_zones(self):
        self.refills += 1

    def get_copper_layer_count(self):
        return 2

    def get_layer_name(self, lid):
        return {3: "F.Cu", 34: "B.Cu"}.get(int(lid), "F.Cu")

    def get_item_bounding_box(self, fp, include_text=False):
        return fp._bb

    def add_track(self, net, x0, y0, x1, y1):
        from kipy.board_types import Track
        from kipy.geometry import Vector2
        from kipy.util.units import from_mm

        tr = Track()
        tr._proto.net.name = net
        tr.layer = 3
        tr.width = from_mm(0.2)
        tr.start = Vector2.from_xy_mm(x0, y0)
        tr.end = Vector2.from_xy_mm(x1, y1)
        self.tracks.append(tr)


def test_autoroute_stage2_in_process_retry_avoids_subprocess_and_keeps_magnetics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When RouterSession Stage 1 fails 1 net under IC/passive soft penalties, Stage 2 retries ONLY that net
    in-process with magnetic-only penalties + negotiate=True, resolving it without spawning route.py."""
    b = _MiniBoard(with_zone=True)
    session_calls: list[dict] = []

    class _Stage2FakeSession:
        init_ms = 5.0

        def set_soft_penalty_zones(self, zones):
            self._zones = list(zones)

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
            negotiate=True,
        ):
            session_calls.append(
                {
                    "nets": list(net_names),
                    "soft_zones": list(soft_penalty_zones or []),
                    "negotiate": negotiate,
                    "rip_existing": rip_existing,
                }
            )
            # Stage 1 has IC + passive + magnetic soft zones (track_cost=6000/3000/15000):
            # SIG_OK succeeds, SIG_TIGHT fails because of IC/passive soft penalties.
            has_non_magnetic = any(int(z.get("track_cost", 0)) < 15000 for z in (soft_penalty_zones or []))
            if has_non_magnetic:
                return {
                    "ok": False,
                    "routed": ["SIG_OK"],
                    "failed": ["SIG_TIGHT"],
                    "segments": [
                        {"net": "SIG_OK", "layer": "F.Cu", "width_mm": 0.2, "start_mm": [27.0, 48.0], "end_mm": [69.0, 48.0]}
                    ],
                    "vias": [],
                    "diagnostics": {"SIG_TIGHT": {"reason": "blocked_by_ic_soft_zone"}},
                    "elapsed_ms": 120.0,
                }
            # Stage 2 relaxed soft zones (magnetic L1 kept, IC/passive dropped): SIG_TIGHT routes cleanly!
            return {
                "ok": True,
                "routed": list(net_names),
                "failed": [],
                "segments": [
                    {"net": "SIG_TIGHT", "layer": "F.Cu", "width_mm": 0.2, "start_mm": [27.0, 52.0], "end_mm": [69.0, 52.0]}
                ],
                "vias": [],
                "diagnostics": {},
                "elapsed_ms": 180.0,
            }

    @contextlib.contextmanager
    def _snap(_b):
        p = tmp_path / "snap.kicad_pcb"
        p.write_text("(kicad_pcb (version 20241229)\n)\n", encoding="utf-8")
        yield p

    def _no_subprocess(*a, **k):
        raise AssertionError("route.py subprocess must NOT be spawned when Stage-2 in-process retry succeeds!")

    def _fake_inject(board_, before_s, before_v, after_s, after_v, rip_set, label, allowed_nets=None):
        added = 0
        for seg in after_s:
            if allowed_nets is None or seg[0] in allowed_nets:
                board_.add_track(seg[0], seg[3], seg[4], seg[5], seg[6])
                added += 1
        return (added, 0, 0, [])

    import tools.placement as placement

    monkeypatch.setattr(ar, "connect", lambda: (None, b))
    monkeypatch.setattr(ar, "load_project_rules_dict", lambda _b: _PROJ_RULES)
    monkeypatch.setattr(ar, "temp_board_snapshot", _snap)
    monkeypatch.setattr(ar, "_parse_pcb_segments_and_vias", lambda _p: ([], []))
    monkeypatch.setattr(ar, "_snapshot_copper_gate", lambda _p, ignore_zone_items=False: (0, 0, 0, {}, []))
    monkeypatch.setattr(ar, "_inject_routed_diff_into_live_board", _fake_inject)
    monkeypatch.setattr(ar, "_auto_signal_layers", lambda _b: ["F.Cu", "B.Cu"])
    monkeypatch.setattr(ar, "_detect_poured_plane_layers", lambda _b: set())
    monkeypatch.setattr(ar, "_ensure_krt_available", lambda: None)
    monkeypatch.setattr(ar, "_get_or_create_router_session", lambda *a, **k: (_Stage2FakeSession(), False))
    monkeypatch.setattr(ar.subprocess, "run", _no_subprocess)
    monkeypatch.setattr(placement, "_get_board_edge_bbox", lambda _b: None)

    res = json.loads(
        ar.autoroute_nets(
            ["SIG_OK", "SIG_TIGHT"],
            fast=True,
            in_process=True,
            negotiate=False,  # Stage-2 must still force negotiate=True!
        )
    )

    assert res["status"] == "ok", res
    assert res["engine"] == "router_session"
    assert res["failed_count"] == 0
    assert res["routed_count"] == 2
    assert res["segments_added"] == 2
    assert res["stage2_recovered_nets"] == ["SIG_TIGHT"]
    assert res["body_keepouts"]["relaxed_retry_nets"] == ["SIG_TIGHT"]
    assert b.refills == 0  # fast=True skips refill_zones by default

    assert len(session_calls) == 2
    # Stage 1 saw both nets + all tiers (magnetic + ic + passive)
    assert set(session_calls[0]["nets"]) == {"SIG_OK", "SIG_TIGHT"}
    assert len(session_calls[0]["soft_zones"]) >= 2
    # Stage 2 retried ONLY SIG_TIGHT, forced negotiate=True, and KEPT magnetic L1 penalty!
    assert session_calls[1]["nets"] == ["SIG_TIGHT"]
    assert session_calls[1]["negotiate"] is True
    assert session_calls[1]["rip_existing"] is False
    s2_owners = [o for z in session_calls[1]["soft_zones"] for o in z.get("owner_refs", [])]
    assert "L1" in s2_owners, f"Magnetic inductor L1 penalty must be kept in Stage 2: {session_calls[1]['soft_zones']}"
    assert "U1" not in s2_owners and "R1" not in s2_owners


def test_autoroute_fast_mode_tightens_fallback_cap_skips_refill_and_supports_verify_drc_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """autoroute_nets(..., fast=True) caps fallback subprocess timeout at <= 14s, skips refill_zones unless forced,
    and skips copper DRC gate when verify_drc=False."""
    b = _MiniBoard(with_zone=True)
    seen_timeouts: list[float] = []
    gate_calls: list[bool] = []

    @contextlib.contextmanager
    def _snap(_b):
        p = tmp_path / "snap_fast.kicad_pcb"
        p.write_text("(kicad_pcb (version 20241229)\n)\n", encoding="utf-8")
        yield p

    def _fake_run(cmd, **kw):
        seen_timeouts.append(float(kw.get("timeout", 0.0)))
        out = Path(cmd[cmd.index("--output") + 1])
        out.write_text("(kicad_pcb (version 20241229)\n)\n", encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout='JSON_SUMMARY: {"failed": 0, "failed_nets": [], "failed_single": []}\n', stderr="")

    def _fake_gate(_p, ignore_zone_items=False):
        gate_calls.append(bool(ignore_zone_items))
        return (0, 0, 0, {}, [])

    def _fake_inject(board_, *a, **k):
        board_.add_track("SIG_OK", 27, 48, 69, 48)
        return (1, 0, 0, [])

    import tools.placement as placement
    import tools.zones_and_3d as zones_mod

    monkeypatch.setattr(ar, "connect", lambda: (None, b))
    monkeypatch.setattr(ar, "load_project_rules_dict", lambda _b: _PROJ_RULES)
    monkeypatch.setattr(ar, "temp_board_snapshot", _snap)
    monkeypatch.setattr(ar, "_parse_pcb_segments_and_vias", lambda _p: ([], []))
    monkeypatch.setattr(ar, "_snapshot_copper_gate", _fake_gate)
    monkeypatch.setattr(ar, "_inject_routed_diff_into_live_board", _fake_inject)
    monkeypatch.setattr(ar, "_auto_signal_layers", lambda _b: ["F.Cu", "B.Cu"])
    monkeypatch.setattr(ar, "_detect_poured_plane_layers", lambda _b: set())
    monkeypatch.setattr(ar, "_ensure_krt_available", lambda: None)
    monkeypatch.setattr(ar.subprocess, "run", _fake_run)
    monkeypatch.setattr(placement, "_get_board_edge_bbox", lambda _b: None)
    monkeypatch.setattr(zones_mod, "summarize_zone_islands", lambda _p: ({}, [], []))

    # 1) fast=True, verify_drc=False -> <= 14s timeout, 0 refills, 0 DRC gate calls
    r_fast = json.loads(ar.autoroute_nets(["SIG_OK"], fast=True, in_process=False, verify_drc=False))
    assert r_fast["status"] == "ok"
    assert seen_timeouts and seen_timeouts[-1] <= 14.0, seen_timeouts
    assert b.refills == 0
    assert gate_calls == []

    # 2) fast=True with explicit refill_zones=True -> refills once
    r_force_refill = json.loads(ar.autoroute_nets(["SIG_OK"], fast=True, in_process=False, refill_zones=True, verify_drc=False))
    assert r_force_refill["zones_refilled"] is True
    assert b.refills == 1

    # 3) fast=False -> full 38s budget (NOT capped at 14s)
    r_full = json.loads(ar.autoroute_nets(["SIG_OK"], fast=False, in_process=False, verify_drc=False))
    assert r_full["status"] == "ok"
    assert seen_timeouts[-1] > 20.0


def test_consolidated_autoroute_fast_defaults_refill_zones_false() -> None:
    with mock.patch("tools.autoroute.autoroute_nets", return_value='{"status":"ok"}') as m_net:
        ct.autoroute(net_names=["SIG1"], fast=True)
        assert m_net.call_args.kwargs["refill_zones"] is False

    with mock.patch("tools.autoroute.autoroute_nets", return_value='{"status":"ok"}') as m_net_force:
        ct.autoroute(net_names=["SIG1"], fast=True, refill_zones=True)
        assert m_net_force.call_args.kwargs["refill_zones"] is True

    with mock.patch("tools.autoroute.autoroute_nets", return_value='{"status":"ok"}') as m_net_norm:
        ct.autoroute(net_names=["SIG1"], fast=False)
        assert m_net_norm.call_args.kwargs["refill_zones"] is True

    with mock.patch("tools.autoroute.autoroute_diff_pairs", return_value='{"status":"ok"}') as m_dp:
        ct.autoroute(diff_pairs=["*USB*"], fast=True)
        assert m_dp.call_args.kwargs["refill_zones"] is False


# ---------------------------------------------------------------------------
# 3. AgentRunner: parallel read-only dispatch + fast_mode / tool_allowlist
# ---------------------------------------------------------------------------


def test_agent_runner_parallel_readonly_tool_dispatch_is_concurrent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """3x 0.15s read-only tools in one LLM turn run concurrently via asyncio.gather in < 0.30s (NOT 0.45s+)."""
    data_dir = tmp_path / "kp_par"
    data_dir.mkdir()
    agent_runner.save_provider_config(
        {"provider": "anthropic", "api_key": "sk-ant-test-parallel-1234", "model": "claude-sonnet-4-20250514"},
        data_dir=data_dir,
    )

    def ro_alpha(q: str = "") -> str:
        """Read-only tool alpha."""
        time.sleep(0.15)
        return json.dumps({"tool": "alpha", "q": q})

    def ro_beta(q: str = "") -> str:
        """Read-only tool beta."""
        time.sleep(0.15)
        return json.dumps({"tool": "beta", "q": q})

    def ro_gamma(q: str = "") -> str:
        """Read-only tool gamma."""
        time.sleep(0.15)
        return json.dumps({"tool": "gamma", "q": q})

    turn_idx = {"n": 0}
    seen_tool_results: list[dict] = []

    def _fake_anthropic(*, messages, **_kw):
        turn_idx["n"] += 1
        if turn_idx["n"] == 1:
            return agent_runner.LLMResponse(
                text="",
                tool_calls=[
                    agent_runner.ToolCall(id="tc_1", name="ro_alpha", arguments={"q": "a"}),
                    agent_runner.ToolCall(id="tc_2", name="ro_beta", arguments={"q": "b"}),
                    agent_runner.ToolCall(id="tc_3", name="ro_gamma", arguments={"q": "c"}),
                ],
                raw_assistant_message={"role": "assistant", "content": [{"type": "text", "text": "reading"}]},
            )
        # Capture tool_result ordering sent back to LLM
        last_content = messages[-1]["content"]
        seen_tool_results.extend(last_content)
        return agent_runner.LLMResponse(text="All 3 read in parallel.", tool_calls=[])

    monkeypatch.setattr(agent_runner, "_call_anthropic_sync", _fake_anthropic)
    monkeypatch.setattr(agent_runner, "is_plan_mode_active", lambda: False)

    orig_stdout = sys.stdout
    runner = agent_runner.AgentRunner(data_dir=data_dir, tools=[ro_alpha, ro_beta, ro_gamma])
    convo: dict = {"local_id": "c1", "messages": [], "changes": []}
    amsg: dict = {"id": "m1", "role": "assistant", "text": ""}

    async def _run():
        chunks = []
        async for ch in runner.stream(convo, amsg, "Inspect 3 things"):
            chunks.append(ch)
        return chunks

    t0 = time.perf_counter()
    chunks = asyncio.run(_run())
    elapsed = time.perf_counter() - t0

    assert sys.stdout is orig_stdout, "Concurrent stdout redirection must restore sys.stdout cleanly"
    assert elapsed < 0.30, f"Expected 3x 0.15s read-only tools to run concurrently in <0.30s, took {elapsed:.3f}s"
    assert amsg["text"] == "All 3 read in parallel."
    assert [r["tool_use_id"] for r in seen_tool_results] == ["tc_1", "tc_2", "tc_3"]
    assert [json.loads(r["content"])["tool"] for r in seen_tool_results] == ["alpha", "beta", "gamma"]
    assert len(chunks) >= 6


def test_agent_runner_mixed_mutating_batch_stays_sequential(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """If ANY tool in a multi-tool turn is mutating, AgentRunner executes sequentially in exact order."""
    data_dir = tmp_path / "kp_seq"
    data_dir.mkdir()
    agent_runner.save_provider_config(
        {"provider": "anthropic", "api_key": "sk-ant-test-seq-1234", "model": "claude-sonnet-4-20250514"},
        data_dir=data_dir,
    )

    events: list[str] = []

    def move_footprints(dx_mm: float = 0.0) -> str:
        """Mutating tool."""
        events.append("mut_start")
        time.sleep(0.08)
        events.append("mut_end")
        return json.dumps({"moved": dx_mm})

    def find_footprints(query: str = "") -> str:
        """Read-only tool."""
        events.append("ro_start")
        time.sleep(0.08)
        events.append("ro_end")
        return json.dumps({"query": query})

    turn_idx = {"n": 0}

    def _fake_anthropic(**_kw):
        turn_idx["n"] += 1
        if turn_idx["n"] == 1:
            return agent_runner.LLMResponse(
                tool_calls=[
                    agent_runner.ToolCall(id="tc_m", name="move_footprints", arguments={"dx_mm": 1.0}),
                    agent_runner.ToolCall(id="tc_r", name="find_footprints", arguments={"query": "U1"}),
                ],
                raw_assistant_message={"role": "assistant", "content": []},
            )
        return agent_runner.LLMResponse(text="Done.", tool_calls=[])

    monkeypatch.setattr(agent_runner, "_call_anthropic_sync", _fake_anthropic)
    monkeypatch.setattr(agent_runner, "is_plan_mode_active", lambda: False)
    monkeypatch.setattr(agent_runner, "capture_board_snapshot", lambda: None)

    runner = agent_runner.AgentRunner(data_dir=data_dir, tools=[move_footprints, find_footprints])
    convo: dict = {"local_id": "c2", "messages": [], "changes": []}
    amsg: dict = {"id": "m2", "role": "assistant", "text": ""}

    async def _run():
        return [c async for c in runner.stream(convo, amsg, "Move then inspect")]

    asyncio.run(_run())
    assert events == ["mut_start", "mut_end", "ro_start", "ro_end"], f"Mixed batch overlapped: {events}"


def test_agent_runner_fast_mode_and_tool_allowlist_filter_schemas_and_cap_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """fast_mode=True filters schemas to the 10-tool surgical allowlist (< 2,500 tokens) and caps turns at 6."""
    data_dir = tmp_path / "kp_fast"
    data_dir.mkdir()
    agent_runner.save_provider_config(
        {"provider": "anthropic", "api_key": "sk-ant-test-fast-1234", "model": "claude-sonnet-4-20250514"},
        data_dir=data_dir,
    )

    captured_tools: list[list[dict]] = []
    call_count = {"n": 0}

    def _fake_anthropic_loop(*, tools, **_kw):
        captured_tools.append(list(tools))
        call_count["n"] += 1
        return agent_runner.LLMResponse(
            tool_calls=[agent_runner.ToolCall(id=f"tc_{call_count['n']}", name="find_footprints", arguments={})],
            raw_assistant_message={"role": "assistant", "content": []},
        )

    monkeypatch.setattr(agent_runner, "_call_anthropic_sync", _fake_anthropic_loop)
    monkeypatch.setattr(agent_runner, "is_plan_mode_active", lambda: False)
    monkeypatch.setattr(ct, "find_footprints", lambda **_k: '{"count":0}')

    # 1) stream_direct_api(..., fast_mode=True) -> 10 surgical tools (< 2,500 tokens) & max 6 turns!
    convo: dict = {"local_id": "c3", "messages": [], "changes": []}
    amsg: dict = {"id": "m3", "role": "assistant", "text": ""}

    async def _run_fast():
        return [c async for c in agent_runner.stream_direct_api(convo, amsg, "Quick nudge", data_dir=data_dir, fast_mode=True)]

    chunks = asyncio.run(_run_fast())
    assert call_count["n"] == agent_runner.FAST_MODE_MAX_TURNS == 6
    assert any("Reached maximum tool-calling turns (6)" in c for c in chunks)

    sent_names = {t["name"] for t in captured_tools[0]}
    assert sent_names == set(agent_runner.FAST_MODE_TOOL_ALLOWLIST)
    schema_chars = len(json.dumps(captured_tools[0]))
    assert schema_chars < 10_000, f"fast_mode schema should be < 2,500 tokens (~10k chars), got {schema_chars} chars"

    # 2) Explicit custom tool_allowlist filters schemas to ONLY those 2 tools
    captured_tools.clear()
    call_count["n"] = 0

    def _fake_anthropic_once(*, tools, **_kw):
        captured_tools.append(list(tools))
        return agent_runner.LLMResponse(text="Scoped ok.", tool_calls=[])

    monkeypatch.setattr(agent_runner, "_call_anthropic_sync", _fake_anthropic_once)
    convo2: dict = {"local_id": "c4", "messages": [], "changes": []}
    amsg2: dict = {"id": "m4", "role": "assistant", "text": ""}

    async def _run_custom():
        return [
            c
            async for c in agent_runner.stream_direct_api(
                convo2,
                amsg2,
                "Check context",
                data_dir=data_dir,
                tool_allowlist={"inspect_context", "autoroute"},
            )
        ]

    asyncio.run(_run_custom())
    assert {t["name"] for t in captured_tools[0]} == {"inspect_context", "autoroute"}
