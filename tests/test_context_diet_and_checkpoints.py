"""Tests for Sprint A: MCP schema hygiene, prompt slimming, planning/schematic cleanup, and transactional checkpoints."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BASELINE_LIST_TOOLS_CHARS = 135_103

SYNTH_PCB = """(kicad_pcb
\t(version 20241229)
\t(layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user) (46 "F.CrtYd" user))
\t(net 0 "")
\t(net 1 "GND")
\t(net 2 "SIG_A")
\t(gr_rect (start 100 100) (end 120 120) (stroke (width 0.1) (type solid)) (fill none) (layer "Edge.Cuts"))
\t(footprint "Test:QFN" (layer "F.Cu") (at 110 110)
\t\t(property "Reference" "U1" (at 0 -3.5 0) (layer "F.SilkS"))
\t\t(pad "1" smd rect (at -2 0) (size 0.8 0.4) (layers "F.Cu") (net 1 "GND"))
\t\t(pad "2" smd rect (at 2 0) (size 0.8 0.4) (layers "F.Cu") (net 2 "SIG_A"))
\t)
\t(footprint "Test:C0603" (layer "F.Cu") (at 104 104)
\t\t(property "Reference" "C1" (at 0 -1.5 0) (layer "F.SilkS"))
\t\t(pad "1" smd rect (at -0.825 0) (size 0.8 0.95) (layers "F.Cu") (net 1 "GND"))
\t\t(pad "2" smd rect (at 0.825 0) (size 0.8 0.95) (layers "F.Cu") (net 2 "SIG_A"))
\t)
)
"""


def _headless_or_skip():
    try:
        from tools.headless_board import _find_kicad_python, has_kicad_pcbnew
    except Exception:
        pytest.skip("headless board support unavailable")
    kp = _find_kicad_python()
    if not kp or not Path(kp).exists() or not has_kicad_pcbnew():
        pytest.skip("KiCad pcbnew not available")


# ---------------------------------------------------------------------------
# 1. MCP tool schema hygiene
# ---------------------------------------------------------------------------


def test_mcp_list_tools_schema_diet() -> None:
    """list_tools() JSON must shrink >= 60% vs 135,103 chars with zero outputSchema, titles, or null anyOf wrappers."""
    import mcp_server
    from tools import ALL_TOOLS

    tools = asyncio.run(mcp_server.mcp.list_tools())
    assert 45 <= len(tools) <= 60
    assert len(ALL_TOOLS) >= 107
    dumped_list = [t.model_dump(by_alias=True, exclude_none=True) for t in tools]
    serialized = json.dumps(dumped_list)

    reduction_pct = (1.0 - len(serialized) / BASELINE_LIST_TOOLS_CHARS) * 100.0
    assert reduction_pct >= 60.0, f"Expected >= 60% reduction, got {reduction_pct:.2f}% ({len(serialized)} chars)"

    redundant_titles: list[str] = []
    null_anyofs: list[str] = []
    output_schemas: list[str] = []

    def _walk(node, path: str) -> None:
        if isinstance(node, dict):
            if "title" in node and isinstance(node["title"], str):
                redundant_titles.append(path)
            any_of = node.get("anyOf")
            if isinstance(any_of, list) and {"type": "null"} in any_of:
                null_anyofs.append(path)
            for k, v in node.items():
                if k == "properties" and isinstance(v, dict):
                    for pk, pv in v.items():
                        _walk(pv, f"{path}.properties.{pk}")
                else:
                    _walk(v, f"{path}.{k}")
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                _walk(item, f"{path}[{idx}]")

    for td in dumped_list:
        if "outputSchema" in td:
            output_schemas.append(td["name"])
        _walk(td.get("inputSchema", {}), td["name"])

    assert output_schemas == [], f"Unexpected outputSchema on: {output_schemas[:5]}"
    assert redundant_titles == [], f"Unexpected title keys in inputSchema: {redundant_titles[:5]}"
    assert null_anyofs == [], f"Unexpected anyOf null wrappers: {null_anyofs[:5]}"


def test_slim_input_schema_preserves_title_property_name() -> None:
    """Stripping Pydantic metadata 'title' must never drop a real tool parameter named 'title'."""
    import mcp_server

    raw = {
        "title": "DemoArgs",
        "type": "object",
        "properties": {
            "title": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None, "title": "Title"},
            "items": {
                "anyOf": [{"items": {"type": "number"}, "type": "array"}, {"type": "null"}],
                "default": None,
                "title": "Items",
            },
        },
    }
    slim = mcp_server._slim_input_schema(raw)
    assert "title" not in slim
    assert "title" in slim["properties"]
    assert slim["properties"]["title"] == {"default": None, "type": ["string", "null"]}
    assert slim["properties"]["items"] == {"default": None, "type": ["array", "null"], "items": {"type": "number"}}


# ---------------------------------------------------------------------------
# 2. Prompt slimming, planning generalization, schematic cleanup
# ---------------------------------------------------------------------------


def test_system_prompts_slimming_and_no_stale_counts() -> None:
    import mcp_server
    import server

    combined = len(server.KICAD_SYSTEM_PREAMBLE) + len(mcp_server.HARNESS_INSTRUCTIONS)
    assert combined <= 6000, f"Combined prompt too large: {combined} chars"
    assert "highlight_in_kicad" in server.KICAD_SYSTEM_PREAMBLE
    assert "render_board" in server.KICAD_SYSTEM_PREAMBLE
    assert "autoroute(diff_pairs=" in server.KICAD_SYSTEM_PREAMBLE
    assert "hole_clearance" in server.KICAD_SYSTEM_PREAMBLE
    assert "set_net_classes" in server.KICAD_SYSTEM_PREAMBLE

    mcp_src = (ROOT / "mcp_server.py").read_text(encoding="utf-8")
    srv_src = (ROOT / "server.py").read_text(encoding="utf-8")
    assert "88 tools" not in mcp_src and "88 Live" not in mcp_src
    assert "87 live" not in srv_src


def test_planning_generalized_and_routing_order_consistent() -> None:
    from tools.planning import _default_phases, build_routing_guidance

    planning_src = (ROOT / "tools" / "planning.py").read_text(encoding="utf-8")
    for forbidden in ("Q5/Q6", "R17/R19", "J8->R14->U5", "Q5->R11", "U9->R20/R21", "D5-D8/J3-J6", "EC/pH probes"):
        assert forbidden not in planning_src, f"Hardcoded HydroPCB example remained in planning.py: {forbidden}"

    g = build_routing_guidance({}, {})
    assert [s["category"] for s in g["routing_order"]] == [
        "diff_pairs",
        "sensitive_analog",
        "power_trunks",
        "general_signals",
    ]
    phases = _default_phases({"zones": []})
    route_ph = next(p for p in phases if p["id"] == "p_route_priority")
    goal_l = route_ph["goal"].lower()
    assert goal_l.index("diff pairs") < goal_l.index("power trunks") < goal_l.index("general signals")


def test_schematic_edit_dead_code_removed_and_reload_note_updated() -> None:
    sch_src = (ROOT / "tools" / "schematic_edit.py").read_text(encoding="utf-8")
    assert sch_src.count("def _collect_circuit_block_indices(") == 1
    assert "Click File -> Revert in KiCad Schematic Editor to refresh the canvas." not in sch_src


# ---------------------------------------------------------------------------
# 3. Transactional Checkpoints: Pure-Python Mocked Unit Test
# ---------------------------------------------------------------------------


def test_checkpoints_mocked_board_roundtrip_and_lru(monkeypatch: pytest.MonkeyPatch) -> None:
    from kipy.board_types import LockedState, Track, Via
    from kipy.geometry import Angle, Vector2
    from kipy.util.units import from_mm

    from tools import snapshots

    snapshots._AGENT_CHECKPOINTS.clear()
    assert "rollback_board" in snapshots.MUTATING_KICAD_TOOLS
    assert [fn.__name__ for fn in snapshots.CHECKPOINT_TOOLS] == [
        "checkpoint_board",
        "diff_since_checkpoint",
        "rollback_board",
    ]

    def _mk_fp(ref: str, x_mm: float, y_mm: float, deg: float = 0.0, locked: bool = False):
        return SimpleNamespace(
            reference_field=SimpleNamespace(text=SimpleNamespace(value=ref)),
            position=Vector2.from_xy_mm(x_mm, y_mm),
            orientation=Angle.from_degrees(deg),
            locked=LockedState.LS_LOCKED if locked else LockedState.LS_UNLOCKED,
            definition=SimpleNamespace(pads=[]),
        )

    def _mk_track(tid: str, net_name: str, layer: int, w_mm: float, x1: float, y1: float, x2: float, y2: float) -> Track:
        tr = Track()
        tr._proto.id.value = tid
        tr.net = SimpleNamespace(name=net_name) if net_name else None
        tr.layer = layer
        tr.width = from_mm(w_mm)
        tr.start = Vector2.from_xy_mm(x1, y1)
        tr.end = Vector2.from_xy_mm(x2, y2)
        return tr

    def _mk_via(vid: str, net_name: str, x_mm: float, y_mm: float, d_mm: float = 0.6, dr_mm: float = 0.3) -> Via:
        v = Via()
        v._proto.id.value = vid
        v.net = SimpleNamespace(name=net_name) if net_name else None
        v.position = Vector2.from_xy_mm(x_mm, y_mm)
        v.diameter = from_mm(d_mm)
        v.drill_diameter = from_mm(dr_mm)
        return v

    # Note: Track().net setter requires a real kipy Net; use a lightweight Track subclass for pure mocked unit test.
    class _MockTrack(Track):
        def __init__(self, tid: str, net_name: str, layer: int, w_mm: float, x1: float, y1: float, x2: float, y2: float):
            super().__init__()
            self._proto.id.value = tid
            self._mock_net = SimpleNamespace(name=net_name)
            self._proto.layer = layer
            self.width = from_mm(w_mm)
            self.start = Vector2.from_xy_mm(x1, y1)
            self.end = Vector2.from_xy_mm(x2, y2)

        @property
        def net(self):
            return self._mock_net

        @net.setter
        def net(self, value):
            self._mock_net = value

    class _MockVia(Via):
        def __init__(self, vid: str, net_name: str, x_mm: float, y_mm: float, d_mm: float = 0.6, dr_mm: float = 0.3):
            super().__init__()
            self._proto.id.value = vid
            self._mock_net = SimpleNamespace(name=net_name)
            self.position = Vector2.from_xy_mm(x_mm, y_mm)
            self.diameter = from_mm(d_mm)
            self.drill_diameter = from_mm(dr_mm)

        @property
        def net(self):
            return self._mock_net

        @net.setter
        def net(self, value):
            self._mock_net = value

    fp_r1 = _mk_fp("R1", 10.0, 20.0, 0.0, False)
    tr_orig = _MockTrack("t_orig", "SIG1", 0, 0.25, 10.0, 20.0, 15.0, 20.0)
    next_id = {"n": 1}

    class _FakeBoard:
        name = "mock.kicad_pcb"

        def __init__(self) -> None:
            self.fps = [fp_r1]
            self.tracks: list = [tr_orig]
            self.vias: list = []
            self.zones: list = []
            self.shapes: list = []

        def get_footprints(self):
            return list(self.fps)

        def get_tracks(self):
            return list(self.tracks)

        def get_vias(self):
            return list(self.vias)

        def get_zones(self):
            return list(self.zones)

        def get_shapes(self):
            return list(self.shapes)

        def begin_commit(self):
            return object()

        def push_commit(self, *_a):
            pass

        def drop_commit(self, *_a):
            pass

        def update_items(self, items):
            # Items are mutated in-place before update_items is called
            return list(items)

        def remove_items(self, items):
            rem_ids = {it.id.value for it in items}
            self.tracks = [t for t in self.tracks if t.id.value not in rem_ids]
            self.vias = [v for v in self.vias if v.id.value not in rem_ids]

        def create_items(self, items):
            for it in items:
                nid = f"recreated_{next_id['n']}"
                next_id["n"] += 1
                it._proto.id.value = nid
                if isinstance(it, Track):
                    self.tracks.append(it)
                elif isinstance(it, Via):
                    self.vias.append(it)

    board = _FakeBoard()

    with (
        mock.patch.object(snapshots, "connect", return_value=(None, board)),
        mock.patch.object(snapshots, "get_board_file_path", return_value=Path("/tmp/mock.kicad_pcb")),
        mock.patch.object(snapshots, "resolve_net", return_value=None),
    ):
        # 1) Save checkpoint
        cp_txt = snapshots.checkpoint_board("pre_move")
        assert "\n  " not in cp_txt  # compact JSON
        cp = json.loads(cp_txt)
        assert cp["status"] == "ok"
        assert cp["label"] == "pre_move"
        assert cp["footprints"] == 1 and cp["tracks"] == 1 and cp["vias"] == 0 and cp["zones"] == 0

        # 2) Clean diff before any mutation
        d0 = json.loads(snapshots.diff_since_checkpoint("pre_move"))
        assert d0["status"] == "ok" and d0["changed"] is False
        assert d0["footprints_moved"] == [] and d0["tracks_added"] == 0 and d0["tracks_removed"] == 0

        # 3) Mutate: move R1, remove original track, add a new track & new via
        fp_r1.position = Vector2.from_xy_mm(25.0, 35.0)
        fp_r1.orientation = Angle.from_degrees(90.0)
        board.tracks.remove(tr_orig)
        board.tracks.append(_MockTrack("t_new", "SIG1", 0, 0.25, 25.0, 35.0, 30.0, 35.0))
        board.vias.append(_MockVia("v_new", "SIG1", 30.0, 35.0))

        # 4) Diff detects exact delta without modifying the board
        d1 = json.loads(snapshots.diff_since_checkpoint("pre_move"))
        assert d1["status"] == "ok" and d1["changed"] is True
        assert d1["footprints_moved"] == ["R1"]
        assert d1["tracks_added"] == 1
        assert d1["tracks_removed"] == 1
        assert d1["vias_added"] == 1
        assert d1["vias_removed"] == 0
        assert round(fp_r1.position.x / 1e6, 2) == 25.0  # untouched by diff

        # 5) Rollback restores exact pose & tracks/vias
        rb = json.loads(snapshots.rollback_board("pre_move", keep_checkpoint=True))
        assert rb["status"] == "ok" and rb["restored"] is True
        assert rb["updated"] == 1 and rb["removed"] == 2 and rb["recreated"] == 1
        assert "pre_move" in rb["checkpoints"]
        assert round(fp_r1.position.x / 1e6, 3) == 10.0
        assert round(fp_r1.position.y / 1e6, 3) == 20.0
        assert round(fp_r1.orientation.degrees, 2) == 0.0
        assert len(board.vias) == 0
        assert len(board.tracks) == 1
        assert round(board.tracks[0].start.x / 1e6, 3) == 10.0
        assert round(board.tracks[0].end.x / 1e6, 3) == 15.0

        # 6) Keep_checkpoint=False removes checkpoint; missing checkpoint returns clean error
        rb_drop = json.loads(snapshots.rollback_board("pre_move", keep_checkpoint=False))
        assert rb_drop["status"] == "ok" and "pre_move" not in rb_drop["checkpoints"]
        missing = json.loads(snapshots.diff_since_checkpoint("pre_move"))
        assert missing["status"] == "error"

        # 7) LRU cap at 20 checkpoints
        for i in range(25):
            snapshots.checkpoint_board(f"cp_{i}")
        assert len(snapshots._AGENT_CHECKPOINTS) == 20
        assert "cp_0" not in snapshots._AGENT_CHECKPOINTS
        assert "cp_24" in snapshots._AGENT_CHECKPOINTS

    snapshots._AGENT_CHECKPOINTS.clear()


# ---------------------------------------------------------------------------
# 4. Transactional Checkpoints: HeadlessBoard Integration Test
# ---------------------------------------------------------------------------


def test_checkpoints_headless_board_integration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Real HeadlessBoard test: checkpoint -> move footprint + add track & via -> diff -> rollback restores exact state."""
    _headless_or_skip()
    from kipy.board_types import Track, Via, ViaType
    from kipy.geometry import Angle, Vector2
    from kipy.util.units import from_mm, to_mm

    from tools import snapshots
    from tools.headless_board import _close_all_headless
    from tools.ipc_client import connect, fp_by_ref, live_commit, resolve_layer, resolve_net

    pcb = tmp_path / "checkpoint_test.kicad_pcb"
    pcb.write_text(SYNTH_PCB, encoding="utf-8")
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb))
    snapshots._AGENT_CHECKPOINTS.clear()

    try:
        _close_all_headless()

        # 1) Save checkpoint
        cp = json.loads(snapshots.checkpoint_board("initial"))
        assert cp["status"] == "ok"
        assert cp["footprints"] == 2
        assert cp["tracks"] == 0
        assert cp["vias"] == 0

        # 2) Mutate live HeadlessBoard: move C1 & add a track + via on SIG_A
        _, board = connect()
        c1 = fp_by_ref(board)["C1"]
        orig_x, orig_y, orig_deg = round(to_mm(c1.position.x), 3), round(to_mm(c1.position.y), 3), round(c1.orientation.degrees, 2)
        assert (orig_x, orig_y) == (104.0, 104.0)

        c1.position = Vector2.from_xy_mm(106.5, 114.5)
        c1.orientation = Angle.from_degrees(90.0)
        sig_net = resolve_net(board, "SIG_A")
        tr = Track()
        tr.net = sig_net
        tr.layer = resolve_layer(board, "F.Cu")
        tr.width = from_mm(0.25)
        tr.start = Vector2.from_xy_mm(106.5, 114.5)
        tr.end = Vector2.from_xy_mm(112.0, 110.0)

        v = Via()
        v.type = ViaType.VT_THROUGH
        v.net = sig_net
        v.position = Vector2.from_xy_mm(115.0, 115.0)
        v.diameter = from_mm(0.6)
        v.drill_diameter = from_mm(0.3)

        with live_commit(board, "test mutation"):
            board.update_items([c1])
            board.create_items([tr, v])

        # 3) diff_since_checkpoint detects exact delta
        diff = json.loads(snapshots.diff_since_checkpoint("initial"))
        assert diff["status"] == "ok"
        assert diff["changed"] is True
        assert diff["footprints_moved"] == ["C1"]
        assert diff["tracks_added"] == 1
        assert diff["tracks_removed"] == 0
        assert diff["vias_added"] == 1
        assert diff["vias_removed"] == 0

        # 4) rollback_board restores exact original C1 pose and removes track & via
        rb = json.loads(snapshots.rollback_board("initial"))
        assert rb["status"] == "ok"
        assert rb["restored"] is True
        assert rb["updated"] == 1
        assert rb["removed"] == 2

        _, board_after = connect()
        c1_after = fp_by_ref(board_after)["C1"]
        assert abs(to_mm(c1_after.position.x) - orig_x) < 0.01
        assert abs(to_mm(c1_after.position.y) - orig_y) < 0.01
        assert abs(c1_after.orientation.degrees - orig_deg) < 0.1
        assert len(board_after.get_tracks()) == 0
        assert len(board_after.get_vias()) == 0

        # 5) diff_since_checkpoint now reports clean match
        diff_clean = json.loads(snapshots.diff_since_checkpoint("initial"))
        assert diff_clean["status"] == "ok" and diff_clean["changed"] is False
    finally:
        snapshots._AGENT_CHECKPOINTS.clear()
        _close_all_headless()
