"""Regression tests for Reject All rollback completeness:
1. Turn baseline snapshots persist across server restarts so Reject All performs
   an atomic 1-shot baseline diff (cleaning up traces, vias, zones, and TPs even
   if a turn was interrupted or the server restarted mid-flight).
2. Fallback per-row reverse replay (e.g. when one row was already accepted or no
   baseline snapshot exists) never resurrects batch-created tracks/vias with new
   KiCad UUIDs when a later tool ripped/simplified them.
"""

from __future__ import annotations

import asyncio
import json
import sys
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import server
from tools.snapshots import (
    build_batch_revert_context,
    compute_revert_payload,
    decompose_revert_into_changes,
    filter_change_for_batch_revert,
)


class _FakeRequest:
    def __init__(self, body: dict[str, Any] | None = None) -> None:
        self._body = body

    async def json(self) -> Any:
        if self._body is None:
            raise ValueError("no body")
        return self._body


class _SimBoard:
    """In-memory PCB simulator with realistic KiCad UUID regeneration on recreate."""

    def __init__(
        self,
        fps: dict[str, list[Any]],
        tracks: dict[str, list[Any]] | None = None,
        vias: dict[str, list[Any]] | None = None,
    ) -> None:
        self.fps = {k: list(v) for k, v in fps.items()}
        self.tracks = {k: list(v) for k, v in (tracks or {}).items()}
        self.vias = {k: list(v) for k, v in (vias or {}).items()}
        self.zone_ids: list[str] = []
        self.shape_ids: list[str] = []

    def snap(self) -> dict[str, Any]:
        return {
            "board_path": "/tmp/sim/HydroPCB.kicad_pcb",
            "board_mtime_ns": 1000,
            "fps": {k: list(v) for k, v in self.fps.items()},
            "pad_nets": {},
            "tracks": {k: list(v) for k, v in self.tracks.items()},
            "all_track_ids": list(self.tracks.keys()),
            "vias": {k: list(v) for k, v in self.vias.items()},
            "zone_ids": list(self.zone_ids),
            "shape_ids": list(self.shape_ids),
        }

    def apply_revert(self, change: dict[str, Any], refill_zones: bool = True) -> dict[str, Any]:
        rev = change.get("revert") or {}
        removed = 0
        updated = 0
        recreated = 0

        for ref, pose in (rev.get("fp_restore") or {}).items():
            if ref in self.fps:
                self.fps[ref] = list(pose)
                updated += 1

        created_ids = set(rev.get("created_ids") or [])
        for cid in list(created_ids):
            if cid in self.tracks:
                del self.tracks[cid]
                removed += 1
            if cid in self.vias:
                del self.vias[cid]
                removed += 1
            if cid in self.zone_ids:
                self.zone_ids.remove(cid)
                removed += 1
            if cid in self.shape_ids:
                self.shape_ids.remove(cid)
                removed += 1

        for tid, vals in (rev.get("track_restore") or {}).items():
            if tid in self.tracks:
                self.tracks[tid] = list(vals)
                updated += 1
        for vid, vals in (rev.get("via_restore") or {}).items():
            if vid in self.vias:
                self.vias[vid] = list(vals)
                updated += 1

        # Recreating deleted items in KiCad ALWAYS assigns brand-new UUIDs!
        for dt in rev.get("deleted_tracks") or []:
            self.tracks[f"recreated-trk-{uuid.uuid4().hex[:8]}"] = list(dt)
            recreated += 1
        for dv in rev.get("deleted_vias") or []:
            self.vias[f"recreated-via-{uuid.uuid4().hex[:8]}"] = list(dv)
            recreated += 1

        return {"ok": True, "removed": removed, "updated": updated, "recreated": recreated, "zones_refilled": refill_zones}


def test_turn_baseline_persists_across_restart_and_reverts_unrecorded_tps_and_traces(tmp_path: Path) -> None:
    """Even if server.py restarts mid-turn (losing RAM state and missing late TP/trace steps),
    persisted `.turn_baselines.json` restores the exact pre-turn board atomically on Reject All."""
    sim = _SimBoard(
        fps={
            "C1": [220.0, 100.0, 0.0, False],
            "TP1": [230.0, 110.0, 0.0, False],
            "TP2": [235.0, 110.0, 0.0, False],
        },
        tracks={"pre-trk-1": ["+12V", 0, 0.8, 10.0, 10.0, 20.0, 10.0]},
        vias={"pre-via-1": ["GND", 15.0, 15.0, 0.6, 0.3]},
    )
    pre_snap = sim.snap()

    # Step 1 (recorded): move C1 onto board and route a net
    sim.fps["C1"] = [50.0, 50.0, 90.0, False]
    sim.tracks["trk-1"] = ["EC+", 0, 0.25, 50.0, 50.0, 60.0, 50.0]
    sim.vias["via-1"] = ["EC+", 60.0, 50.0, 0.6, 0.3]
    after_step1 = sim.snap()
    rows = decompose_revert_into_changes("autoroute_nets", compute_revert_payload(pre_snap, after_step1))
    for r in rows:
        r["msg_id"] = "msg-9302"

    # Step 2 (UNRECORDED because SSE dropped / server restarted): rip+reroute + place_test_points!
    del sim.tracks["trk-1"]
    sim.tracks["trk-2"] = ["EC+", 0, 0.25, 50.0, 50.0, 62.0, 52.0]
    sim.fps["TP1"] = [55.0, 48.0, 0.0, False]
    sim.fps["TP2"] = [65.0, 48.0, 0.0, False]
    sim.tracks["tp-stub-1"] = ["+3.3V", 0, 0.4, 55.0, 48.0, 58.0, 48.0]

    orig_base_file = server.TURN_BASELINES_FILE
    orig_snaps = dict(server._turn_baseline_snaps)
    orig_convos = server._conversations
    orig_active = server._active_local_id
    orig_save_hist = server._save_history
    orig_broadcast = server._broadcast_event
    orig_cap = server._capture_board_snapshot
    orig_apply = server._apply_revert_on_board
    orig_refill = server._refill_live_board_zones
    try:
        server.TURN_BASELINES_FILE = tmp_path / ".turn_baselines.json"
        server._turn_baseline_snaps = {"msg-9302": pre_snap}
        server._save_turn_baselines()

        # Simulate server restart: wipe in-memory baselines and reload from disk
        server._turn_baseline_snaps = {}
        server._load_turn_baselines()
        assert "msg-9302" in server._turn_baseline_snaps

        server._conversations = {
            "c1": {"local_id": "c1", "messages": [{"id": "msg-9302", "role": "assistant"}], "changes": rows}
        }
        server._active_local_id = "c1"
        server._save_history = lambda: None
        server._broadcast_event = lambda _ev: None
        server._capture_board_snapshot = sim.snap
        server._apply_revert_on_board = sim.apply_revert
        server._refill_live_board_zones = lambda: True

        # Also test omitting msg_id (global Reject All infers single pending msg_id)
        resp = asyncio.run(server.reject_all_changes(_FakeRequest({})))
        payload = json.loads(resp.body.decode("utf-8"))
        assert payload["ok"] is True
        assert payload.get("atomic_baseline_revert") is True

        # Board MUST match pre-turn state: zero stray traces, zero stray vias, TP1/TP2/C1 all restored!
        assert sim.fps == pre_snap["fps"]
        assert set(sim.tracks.keys()) == {"pre-trk-1"}
        assert set(sim.vias.keys()) == {"pre-via-1"}
        assert "msg-9302" not in server._turn_baseline_snaps
    finally:
        server.TURN_BASELINES_FILE = orig_base_file
        server._turn_baseline_snaps = orig_snaps
        server._conversations = orig_convos
        server._active_local_id = orig_active
        server._save_history = orig_save_hist
        server._broadcast_event = orig_broadcast
        server._capture_board_snapshot = orig_cap
        server._apply_revert_on_board = orig_apply
        server._refill_live_board_zones = orig_refill


def test_fallback_batch_reject_does_not_orphan_ripped_or_simplified_traces() -> None:
    """When Reject All runs without a baseline snapshot (e.g. one row accepted, or legacy history),
    multi-step autoroute -> rip-and-reroute -> simplify_traces -> place_test_points must leave
    ZERO orphaned traces or vias on the board and restore pre-existing tracks accurately."""
    sim = _SimBoard(
        fps={
            "C1": [220.0, 100.0, 0.0, False],
            "TP1": [230.0, 110.0, 0.0, False],
        },
        tracks={"orig-trk-0": ["+12V", 0, 1.0, 5.0, 5.0, 15.0, 5.0]},
        vias={"orig-via-0": ["GND", 8.0, 8.0, 0.6, 0.3]},
    )

    all_rows: list[dict[str, Any]] = []

    # Step 1: move C1 + autoroute EC+ (creates t1, t2, v1) and modify orig-trk-0
    s0 = sim.snap()
    sim.fps["C1"] = [40.0, 40.0, 0.0, False]
    sim.tracks["t1"] = ["EC+", 0, 0.25, 40.0, 40.0, 50.0, 40.0]
    sim.tracks["t2"] = ["EC+", 0, 0.25, 50.0, 40.0, 60.0, 40.0]
    sim.vias["v1"] = ["EC+", 50.0, 40.0, 0.6, 0.3]
    sim.tracks["orig-trk-0"] = ["+12V", 0, 1.0, 5.0, 5.0, 16.0, 5.0]  # shifted
    s1 = sim.snap()
    all_rows.extend(decompose_revert_into_changes("autoroute_nets", compute_revert_payload(s0, s1)))

    # Step 2: rip-and-reroute / simplify_traces deletes t1, t2, v1 AND orig-trk-0, creates t3, v2
    del sim.tracks["t1"]
    del sim.tracks["t2"]
    del sim.vias["v1"]
    del sim.tracks["orig-trk-0"]
    sim.tracks["t3"] = ["EC+", 0, 0.25, 40.0, 40.0, 60.0, 40.0]
    sim.vias["v2"] = ["EC+", 55.0, 40.0, 0.6, 0.3]
    s2 = sim.snap()
    all_rows.extend(decompose_revert_into_changes("simplify_traces", compute_revert_payload(s1, s2)))

    # Step 3: place_test_points moves TP1 and adds stub t4
    sim.fps["TP1"] = [45.0, 42.0, 0.0, False]
    sim.tracks["t4"] = ["EC+", 0, 0.25, 45.0, 42.0, 45.0, 40.0]
    s3 = sim.snap()
    all_rows.extend(decompose_revert_into_changes("place_test_points", compute_revert_payload(s2, s3)))

    for r in all_rows:
        r["msg_id"] = "msg-fallback"

    # Run fallback per-row reverse replay (NO baseline snapshot!)
    orig_snaps = dict(server._turn_baseline_snaps)
    orig_convos = server._conversations
    orig_active = server._active_local_id
    orig_save_hist = server._save_history
    orig_broadcast = server._broadcast_event
    orig_cap = server._capture_board_snapshot
    orig_apply = server._apply_revert_on_board
    orig_refill = server._refill_live_board_zones
    try:
        server._turn_baseline_snaps = {}
        server._conversations = {
            "c1": {"local_id": "c1", "messages": [{"id": "msg-fallback", "role": "assistant"}], "changes": all_rows}
        }
        server._active_local_id = "c1"
        server._save_history = lambda: None
        server._broadcast_event = lambda _ev: None
        server._capture_board_snapshot = sim.snap
        server._apply_revert_on_board = sim.apply_revert
        server._refill_live_board_zones = lambda: True

        resp = asyncio.run(server.reject_all_changes(_FakeRequest({"msg_id": "msg-fallback"})))
        payload = json.loads(resp.body.decode("utf-8"))
        assert payload["ok"] is True
        assert not payload.get("atomic_baseline_revert")

        # Footprints C1 and TP1 must be back off-board
        assert sim.fps == s0["fps"]
        # ZERO EC+ traces or vias left behind (t1, t2, t3, t4, v1, v2 ALL gone!)
        ec_tracks = [v for v in sim.tracks.values() if v[0] == "EC+"]
        ec_vias = [v for v in sim.vias.values() if v[0] == "EC+"]
        assert ec_tracks == [], f"Orphaned EC+ tracks left behind: {ec_tracks}"
        assert ec_vias == [], f"Orphaned EC+ vias left behind: {ec_vias}"
        # Pre-existing +12V track must be restored to its ORIGINAL pre-turn geometry (end_x=15.0, not 16.0!)
        assert list(sim.tracks.values()) == [["+12V", 0, 1.0, 5.0, 5.0, 15.0, 5.0]]
        assert set(sim.vias.keys()) == {"orig-via-0"}
    finally:
        server._turn_baseline_snaps = orig_snaps
        server._conversations = orig_convos
        server._active_local_id = orig_active
        server._save_history = orig_save_hist
        server._broadcast_event = orig_broadcast
        server._capture_board_snapshot = orig_cap
        server._apply_revert_on_board = orig_apply
        server._refill_live_board_zones = orig_refill


def test_filter_change_for_batch_revert_unit() -> None:
    """Direct unit test for build_batch_revert_context + filter_change_for_batch_revert."""
    ch1 = {"id": "1", "revert": {"created_ids": ["u1", "u2"]}}
    ch2 = {
        "id": "2",
        "revert": {
            "deleted_tracks": [
                ["EC+", 0, 0.25, 0, 0, 10, 0],
                ["+12V", 0, 1.0, 0, 5, 10, 5],
            ],
            "deleted_track_ids": ["u1", "pre-0"],
        },
    }
    ctx = build_batch_revert_context([ch1, ch2])
    filtered = filter_change_for_batch_revert(ch2, ctx)
    assert filtered["revert"]["deleted_track_ids"] == ["pre-0"]
    assert len(filtered["revert"]["deleted_tracks"]) == 1
    assert filtered["revert"]["deleted_tracks"][0][0] == "+12V"
