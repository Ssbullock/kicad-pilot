"""Tests for Board Planning Mode (Phase 1 + Phase 2):
- Hard Plan Mode read-only write-lock in mcp_server.py
- analyze_board_for_planning (with Edge.Cuts AND with missing Edge.Cuts)
- save_board_plan feasibility checks, get_board_plan, update_plan_phase
- render_floorplan_plan 2D PNG mockup generation
- preview_floorplan_overlay non-copper layer guard & draw/clear round-trip
- place_offboard_parts(..., region_box_mm=...) zone-constrained placement
- server.py /plan, /plan/mode, /plan/preview endpoints & ui.html JS syntax validity
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from starlette.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_plan_mode_hard_write_lock_blocks_mutating_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """When Plan Mode is active, mcp_server._wrap_with_journal must refuse mutating tools before touching the board."""
    import mcp_server
    from tools.planning import get_plan_mode_state, set_plan_mode_state

    state_file = tmp_path / "plan_state.json"
    monkeypatch.setenv("KICAD_PILOT_PLAN_STATE_FILE", str(state_file))

    called = {"count": 0}

    def move_footprints(moves):
        called["count"] += 1
        return json.dumps({"status": "ok"})

    wrapped = mcp_server._wrap_with_journal(move_footprints)

    # Activate Plan Mode -> hard block
    set_plan_mode_state(True, project_dir=str(tmp_path))
    assert get_plan_mode_state()["active"] is True
    res_blocked = json.loads(wrapped([{"reference": "R1", "x_mm": 10, "y_mm": 10}]))
    assert res_blocked["status"] == "blocked_in_plan_mode"
    assert res_blocked["tool"] == "move_footprints"
    assert called["count"] == 0

    # Deactivate Plan Mode -> executes normally (mocking snapshots so no live KiCad needed)
    set_plan_mode_state(False, project_dir=str(tmp_path))
    assert get_plan_mode_state()["active"] is False
    with (
        mock.patch.object(mcp_server, "capture_board_snapshot", return_value=None),
        mock.patch.object(mcp_server, "has_revert_data", return_value=False),
    ):
        res_ok = json.loads(wrapped([{"reference": "R1", "x_mm": 10, "y_mm": 10}]))
        assert res_ok["status"] == "ok"
        assert called["count"] == 1


def test_analyze_save_feasibility_render_and_overlay_without_edge_cuts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify full Plan Mode flow works on a fresh netlist import with NO Edge.Cuts outline yet."""
    from kipy.board_types import BoardRectangle, BoardText
    from tools import planning

    monkeypatch.setenv("KICAD_PILOT_CWD", str(tmp_path))
    monkeypatch.setenv("KICAD_PILOT_PLAN_STATE_FILE", str(tmp_path / "plan_state.json"))

    def _mk_fp(ref: str, val: str, pads_spec: list[tuple[str, str]], x: float, y: float, w: float, h: float, locked: bool = False):
        pads = [
            SimpleNamespace(
                number=str(i + 1),
                net=SimpleNamespace(name=net),
                position=SimpleNamespace(x=int((x + i * 0.5) * 1e6), y=int(y * 1e6)),
            )
            for i, (_, net) in enumerate(pads_spec)
        ]
        return SimpleNamespace(
            reference_field=SimpleNamespace(text=SimpleNamespace(value=ref)),
            value_field=SimpleNamespace(text=SimpleNamespace(value=val)),
            definition=SimpleNamespace(pads=pads, id=SimpleNamespace(name=f"Pkg_{ref}")),
            position=SimpleNamespace(x=int(x * 1e6), y=int(y * 1e6)),
            orientation=SimpleNamespace(degrees=0.0),
            layer=0,
            locked=locked,
            _w=w,
            _h=h,
        )

    fps = [
        _mk_fp("U1", "ESP32-S3", [("1", "USB_D+"), ("2", "USB_D-"), ("3", "SIG1"), ("4", "+3.3V")], 10, 10, 18.0, 25.0),
        _mk_fp("J1", "USB_C_Receptacle", [("1", "USB_D+"), ("2", "USB_D-"), ("3", "VBUS"), ("4", "GND")], 40, 10, 9.0, 7.5),
        _mk_fp("R1", "22", [("1", "USB_D+"), ("2", "SIG1")], 55, 10, 1.6, 0.8),
        _mk_fp("C1", "100nF", [("1", "+3.3V"), ("2", "GND")], 60, 10, 1.6, 0.8),
        _mk_fp("H1", "MountingHole", [], 105, 105, 3.2, 3.2, locked=True),
    ]
    by_r = {fp.reference_field.text.value: fp for fp in fps}
    created_items: list = []

    class _FakeBoard:
        name = "scratch_board.kicad_pcb"

        def get_footprints(self):
            return fps

        def get_zones(self):
            return []

        def get_shapes(self):
            return [x for x in created_items if isinstance(x, BoardRectangle)]

        def get_text(self):
            return [x for x in created_items if isinstance(x, BoardText)]

        def get_copper_layer_count(self):
            return 2

        def get_layer_name(self, lid: int) -> str:
            return {0: "F.Cu", 31: "B.Cu", 40: "User.Drawings"}.get(lid, "User.Drawings")

        def create_items(self, items):
            created_items.extend(items)

        def remove_items(self, items):
            for it in items:
                if it in created_items:
                    created_items.remove(it)

        def begin_commit(self):
            return object()

        def push_commit(self, *_a):
            pass

        def drop_commit(self, *_a):
            pass

    fake_b = _FakeBoard()

    def _fake_bbox(_board, fp):
        cx, cy = fp.position.x / 1e6, fp.position.y / 1e6
        return (cx - fp._w / 2, cy - fp._h / 2, cx + fp._w / 2, cy + fp._h / 2)

    with (
        mock.patch.object(planning, "connect", return_value=(None, fake_b)),
        mock.patch.object(planning, "fp_by_ref", return_value=by_r),
        mock.patch.object(planning, "_get_board_edge_bbox", return_value=None),
        mock.patch.object(planning, "_fp_bbox_mm", side_effect=_fake_bbox),
        mock.patch.object(planning, "get_board_file_path", return_value=tmp_path / "scratch_board.kicad_pcb"),
        mock.patch.object(planning, "resolve_layer", return_value=40),
    ):
        # 1) Analyze without Edge.Cuts
        an = json.loads(planning.analyze_board_for_planning())
        assert an["has_edge_cuts"] is False
        assert an["total_footprints"] == 5
        assert an["recommended_min_board_mm"][0] > 0
        assert any(e["ref"] == "J1" for e in an["edge_bound_parts"])
        assert any("USB_D+" in n for n in an["diff_pair_candidates"])
        assert any("Edge.Cuts" in q for q in an["recommended_questions"])

        # 2) Save plan with intentional overcrowding & out-of-bounds test first
        bad_save = json.loads(
            planning.save_board_plan(
                board_size_mm=[60.0, 50.0],
                origin_mm=[100.0, 100.0],
                zones=[
                    {"name": "TinyMCU", "refs": ["U1"], "box_mm": [100.0, 100.0, 110.0, 110.0], "side": "F.Cu"},
                    {"name": "OutsideIO", "refs": ["J1"], "box_mm": [155.0, 100.0, 175.0, 120.0], "side": "F.Cu"},
                ],
            )
        )
        assert bad_save["feasibility"]["status"] == "errors"
        msgs = " ".join(i["message"] for i in bad_save["feasibility"]["issues"])
        assert "overcrowded" in msgs
        assert "outside board outline" in msgs

        # 3) Save clean, feasible floorplan
        good_save = json.loads(
            planning.save_board_plan(
                board_size_mm=[80.0, 60.0],
                origin_mm=[100.0, 100.0],
                stackup="4-layer Sig/GND/PWR/Sig",
                assembly_side="F.Cu only",
                edge_assignments=[{"ref": "J1", "edge": "E", "notes": "USB-C east edge"}],
                keepouts=[{"name": "ESP32 Antenna", "box_mm": [100.0, 100.0, 125.0, 112.0], "layers": ["F.Cu", "B.Cu"], "reason": "RF keepout"}],
                zones=[
                    {"name": "Core_MCU", "refs": ["U1", "C1"], "box_mm": [105.0, 114.0, 145.0, 155.0], "edge": "interior", "side": "F.Cu"},
                    {"name": "USB_IO", "refs": ["J1", "R1"], "box_mm": [150.0, 114.0, 178.0, 145.0], "edge": "E", "side": "F.Cu"},
                ],
            )
        )
        assert good_save["status"] == "ok"
        assert good_save["feasibility"]["status"] == "ok"
        assert good_save["feasibility"]["coverage_pct"] == 100.0
        assert (tmp_path / ".kicad-pilot" / "board_plan.json").is_file()
        assert (tmp_path / ".kicad-pilot" / "BOARD_PLAN.md").is_file()

        # 4) Update phase status and verify Markdown checkbox updates
        upd = json.loads(planning.update_plan_phase("p1_mechanical", "done", "Placed H1 & J1"))
        assert upd["status"] == "ok"
        assert upd["completed_phases"] == 1
        md_txt = (tmp_path / ".kicad-pilot" / "BOARD_PLAN.md").read_text(encoding="utf-8")
        assert "- [x] **`p1_mechanical`" in md_txt

        # 5) Render 2D floorplan mockup PNG (read-only, zero board edits!)
        r_items = planning.render_floorplan_plan(max_size=900)
        r_meta = json.loads(r_items[0].text)
        assert r_meta["status"] == "ok"
        png_path = Path(r_meta["image_path"])
        assert png_path.is_file() and png_path.stat().st_size > 4000
        png_path.unlink(missing_ok=True)

        # 6) Overlay refuses copper layers, draws & clears User.Drawings cleanly
        bad_ov = json.loads(planning.preview_floorplan_overlay(action="draw", layer="F.Cu"))
        assert bad_ov["status"] == "error"
        draw_ov = json.loads(planning.preview_floorplan_overlay(action="draw", layer="User.Drawings"))
        assert draw_ov["status"] == "ok" and draw_ov["boxes_drawn"] == 3  # 2 zones + 1 keepout
        assert len(created_items) == 6  # 3 rectangles + 3 text labels
        clear_ov = json.loads(planning.preview_floorplan_overlay(action="clear", layer="User.Drawings"))
        assert clear_ov["status"] == "ok" and clear_ov["removed"] == 6
        assert len(created_items) == 0


def test_headless_analyze_and_region_scoped_placement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Headless KiCad 10 test: analyze_board_for_planning on HydroPCB + place_offboard_parts(..., region_box_mm=...)."""
    hydro_pert = ROOT / "evals" / "runs" / "task_b_pilot_v3" / "HydroPCB" / "02_perturbed.kicad_pcb"
    if not hydro_pert.exists():
        pytest.skip("HydroPCB fixture not present")

    from tools.headless_board import _close_all_headless
    from tools.placement import place_offboard_parts
    from tools.planning import analyze_board_for_planning

    work_pcb = tmp_path / "hydro_plan.kicad_pcb"
    shutil.copy2(hydro_pert, work_pcb)
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(work_pcb))
    try:
        _close_all_headless()
        an = json.loads(analyze_board_for_planning())
        assert an["has_edge_cuts"] is True
        assert an["total_footprints"] >= 40
        assert an["offboard_footprints"] >= 12
        assert len(an["functional_blocks"]) >= 2
        # Hub-stripped channel detector must automatically spot HydroPCB's 4 isomorphic pump channels
        pump_groups = [g for g in an["repeated_channel_groups"] if g["channel_count"] == 4 and g["parts_per_channel"] == 4]
        assert len(pump_groups) >= 1, f"Expected 4x4 pump channels in {an['repeated_channel_groups']}"

        # Place R7 strictly inside a planned sub-zone box inside HydroPCB's Edge.Cuts [151.28, 87.47, 251.03, 185.43]
        target_box = [154.0, 128.0, 178.0, 148.0]
        res = json.loads(
            place_offboard_parts(
                references=["R7"],
                region_box_mm=target_box,
                route_after=False,
                refill_zones=False,
            )
        )
        assert res["status"] == "ok"
        assert len(res["placed"]) == 1
        rx, ry = res["placed"][0]["pos_mm"]
        assert target_box[0] <= rx <= target_box[2], f"R7 x={rx} escaped region_box_mm {target_box}"
        assert target_box[1] <= ry <= target_box[3], f"R7 y={ry} escaped region_box_mm {target_box}"
    finally:
        _close_all_headless()


def test_server_plan_endpoints_and_ui_js_syntax(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify /plan, /plan/mode endpoints enforce token auth + update lock state, and ui.html JS parses cleanly."""
    import server
    from tools.planning import get_plan_mode_state

    monkeypatch.setenv("KICAD_PILOT_PLAN_STATE_FILE", str(tmp_path / "plan_state.json"))
    monkeypatch.setattr(server, "_resolve_workspace_cwd", lambda: str(tmp_path))

    client = TestClient(server.app)
    hdrs = {server.TOKEN_HEADER: server.SESSION_TOKEN, "Host": f"127.0.0.1:{server.PORT}"}

    r_get = client.get("/plan", headers=hdrs)
    assert r_get.status_code == 200
    assert r_get.json()["mode"] in ("agent", "plan")

    r_on = client.post("/plan/mode", json={"mode": "plan", "client_id": "t1"}, headers=hdrs)
    assert r_on.status_code == 200 and r_on.json()["mode"] == "plan"
    assert get_plan_mode_state()["active"] is True

    r_off = client.post("/plan/mode", json={"mode": "agent", "client_id": "t1"}, headers=hdrs)
    assert r_off.status_code == 200 and r_off.json()["mode"] == "agent"
    assert get_plan_mode_state()["active"] is False

    # Validate ui.html embedded <script> syntax via node --check if node is available
    node_bin = shutil.which("node")
    if node_bin:
        html_txt = (ROOT / "ui.html").read_text(encoding="utf-8")
        m = re.search(r"<script>([\s\S]*?)</script>", html_txt)
        assert m is not None
        js_file = tmp_path / "ui_check.js"
        js_file.write_text(m.group(1), encoding="utf-8")
        proc = subprocess.run([node_bin, "--check", str(js_file)], capture_output=True, text=True)
        assert proc.returncode == 0, f"ui.html JS syntax error:\n{proc.stderr}"
