"""Unit & HeadlessBoard end-to-end tests for the Ghost Tab predictive autocomplete engine."""

from __future__ import annotations

import json
import math
import sys
import uuid
from pathlib import Path
from typing import Any, Sequence

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kipy.board_types import (  # noqa: E402
    BoardLayer,
    BoardRectangle,
    BoardSegment,
    BoardShape,
    BoardText,
    FootprintInstance,
    Track,
    Zone,
    ZoneType,
)
from kipy.geometry import Box2, Vector2  # noqa: E402
from kipy.proto.board import board_types_pb2  # noqa: E402
from kipy.util.units import from_mm, to_mm  # noqa: E402

from tools import ghost_tab  # noqa: E402
from tools.cluster_optimizer import _boxes_overlap, rotate_offset_kicad  # noqa: E402
from tools.headless_board import HeadlessBoard, _close_all_headless, has_kicad_pcbnew  # noqa: E402


# ---------------------------------------------------------------------------
# Lightweight pure-Python kipy-compatible MockBoard for sub-ms unit tests
# ---------------------------------------------------------------------------


def _make_fp(
    ref: str,
    val: str,
    x_mm: float,
    y_mm: float,
    pads_local: list[tuple[str, float, float, str]],
    *,
    rot_deg: float = 0.0,
    w_mm: float = 2.0,
    h_mm: float = 1.2,
    locked: bool = False,
    layer: int = BoardLayer.BL_F_Cu,
) -> tuple[FootprintInstance, Box2]:
    pb = board_types_pb2.FootprintInstance()
    uid = uuid.uuid4().hex
    pb.id.value = uid
    pb.position.x_nm = from_mm(x_mm)
    pb.position.y_nm = from_mm(y_mm)
    pb.orientation.value_degrees = float(rot_deg)
    pb.layer = int(layer)

    for pnum, ldx, ldy, net in pads_local:
        rx, ry = rotate_offset_kicad(ldx, ldy, rot_deg)
        pad_pb = board_types_pb2.Pad()
        pad_pb.id.value = uuid.uuid4().hex
        pad_pb.number = str(pnum)
        pad_pb.position.x_nm = from_mm(x_mm + rx)
        pad_pb.position.y_nm = from_mm(y_mm + ry)
        pad_pb.net.name = str(net)
        pad_pb.type = board_types_pb2.PadType.PT_SMD
        cl = pad_pb.pad_stack.copper_layers.add()
        cl.layer = int(layer)
        cl.size.x_nm = from_mm(0.8)
        cl.size.y_nm = from_mm(0.8)
        any_item = pb.definition.items.add()
        any_item.Pack(pad_pb)

    fp = FootprintInstance(pb)
    fp.locked = bool(locked)
    fp.reference_field.text.value = ref
    fp.value_field.text.value = val

    # Compute rotated AABB
    corners = [(-0.5 * w_mm, -0.5 * h_mm), (0.5 * w_mm, -0.5 * h_mm), (0.5 * w_mm, 0.5 * h_mm), (-0.5 * w_mm, 0.5 * h_mm)]
    xs = [x_mm + rotate_offset_kicad(cx, cy, rot_deg)[0] for cx, cy in corners]
    ys = [y_mm + rotate_offset_kicad(cx, cy, rot_deg)[1] for cx, cy in corners]
    bb = Box2.from_xywh(from_mm(min(xs)), from_mm(min(ys)), from_mm(max(xs) - min(xs)), from_mm(max(ys) - min(ys)))
    return fp, bb


def _make_track(x1: float, y1: float, x2: float, y2: float, net: str, width_mm: float = 0.25) -> Track:
    pb = board_types_pb2.Track()
    pb.id.value = uuid.uuid4().hex
    pb.start.x_nm = from_mm(x1)
    pb.start.y_nm = from_mm(y1)
    pb.end.x_nm = from_mm(x2)
    pb.end.y_nm = from_mm(y2)
    pb.width.value_nm = from_mm(width_mm)
    pb.layer = int(BoardLayer.BL_F_Cu)
    pb.net.name = net
    return Track(pb)


def _make_keepout(x0: float, y0: float, x1: float, y1: float) -> tuple[Zone, Box2]:
    pb = board_types_pb2.Zone()
    pb.id.value = uuid.uuid4().hex
    pb.name = "KO1"
    pb.type = board_types_pb2.ZoneType.ZT_RULE_AREA
    pb.layers.append(int(BoardLayer.BL_F_Cu))
    z = Zone(pb)
    bb = Box2.from_xywh(from_mm(x0), from_mm(y0), from_mm(x1 - x0), from_mm(y1 - y0))
    return z, bb


class _MockBoard:
    """In-memory board mock implementing the exact `kipy` interface used by `ghost_tab`."""

    def __init__(self, width_mm: float = 80.0, height_mm: float = 60.0) -> None:
        self._fps: list[FootprintInstance] = []
        self._tracks: list[Track] = []
        self._vias: list[Any] = []
        self._zones: list[Zone] = []
        self._shapes: list[Any] = []
        self._texts: list[BoardText] = []
        self._bboxes: dict[str, Box2] = {}
        self._selection: list[Any] = []
        self._ag_kicad_client = None  # causes live_commit to bypass BeginCommit

        edge = BoardRectangle()
        edge.id.value = uuid.uuid4().hex
        edge.layer = int(BoardLayer.BL_Edge_Cuts)
        edge.top_left = Vector2.from_xy_mm(0.0, 0.0)
        edge.bottom_right = Vector2.from_xy_mm(width_mm, height_mm)
        self._shapes.append(edge)
        self._bboxes[edge.id.value] = Box2.from_xywh(0, 0, from_mm(width_mm), from_mm(height_mm))

    def add_fp(self, fp: FootprintInstance, bb: Box2) -> None:
        self._fps.append(fp)
        self._bboxes[fp.id.value] = bb

    def add_track(self, tr: Track) -> None:
        self._tracks.append(tr)

    def add_zone(self, z: Zone, bb: Box2) -> None:
        self._zones.append(z)
        self._bboxes[z.id.value] = bb

    def get_footprints(self) -> list[FootprintInstance]:
        return list(self._fps)

    def get_tracks(self) -> list[Track]:
        return list(self._tracks)

    def get_vias(self) -> list[Any]:
        return list(self._vias)

    def get_zones(self) -> list[Zone]:
        return list(self._zones)

    def get_shapes(self) -> list[Any]:
        return list(self._shapes)

    def get_text(self) -> list[BoardText]:
        return list(self._texts)

    def get_item_bounding_box(self, item: Any) -> Box2 | None:
        uid = getattr(getattr(item, "id", None), "value", "")
        return self._bboxes.get(uid)

    def get_selection(self) -> list[Any]:
        return list(self._selection)

    def set_selection(self, items: Sequence[Any]) -> None:
        self._selection = list(items)

    def get_nets(self) -> list[Any]:
        from kipy.proto.board import board_types_pb2 as _bt
        names: list[str] = []
        seen: set[str] = set()
        for fp in self._fps:
            for pad in getattr(fp.definition, "pads", []):
                n = getattr(getattr(pad, "net", None), "name", "")
                if n and n not in seen:
                    seen.add(n)
                    names.append(n)
        for tr in self._tracks:
            n = getattr(getattr(tr, "net", None), "name", "")
            if n and n not in seen:
                seen.add(n)
                names.append(n)
        from kipy.board_types import Net as _Net
        out: list[Any] = []
        for idx, name in enumerate(names, 1):
            net_pb = _bt.Net()
            net_pb.name = name
            net_pb.code.value = idx
            out.append(_Net(net_pb))
        return out

    def create_items(self, items: Sequence[Any]) -> list[Any]:
        from kipy.board_types import Via as _Via
        out: list[Any] = []
        for it in items:
            if hasattr(it, "id") and not it.id.value:
                it.id.value = uuid.uuid4().hex
            if isinstance(it, BoardText):
                self._texts.append(it)
            elif isinstance(it, (BoardRectangle, BoardSegment, BoardShape)):
                self._shapes.append(it)
            elif isinstance(it, Track):
                self._tracks.append(it)
            elif isinstance(it, _Via):
                self._vias.append(it)
            out.append(it)
        return out

    def remove_items(self, items: Sequence[Any]) -> None:
        rm_ids = {getattr(getattr(it, "id", None), "value", "") for it in items}
        rm_objs = {id(it) for it in items}
        self._texts = [t for t in self._texts if t.id.value not in rm_ids and id(t) not in rm_objs]
        self._shapes = [s for s in self._shapes if s.id.value not in rm_ids and id(s) not in rm_objs]
        self._tracks = [t for t in self._tracks if t.id.value not in rm_ids and id(t) not in rm_objs]
        self._vias = [v for v in self._vias if v.id.value not in rm_ids and id(v) not in rm_objs]

    def update_items(self, items: Sequence[Any]) -> list[Any]:
        return list(items)

    def flip_items(self, items: Sequence[Any], direction: Any = None) -> list[Any]:
        if not hasattr(self, "_flip_calls"):
            self._flip_calls = 0
        self._flip_calls += 1
        out: list[Any] = []
        for it in items:
            cur = int(getattr(it, "layer", BoardLayer.BL_F_Cu))
            it.layer = int(BoardLayer.BL_B_Cu) if cur == int(BoardLayer.BL_F_Cu) else int(BoardLayer.BL_F_Cu)
            out.append(it)
        return out


@pytest.fixture(autouse=True)
def _clean_ghost_state() -> None:
    ghost_tab.reset_ghost_state()


def _build_ldo_board() -> _MockBoard:
    board = _MockBoard(width_mm=80.0, height_mm=60.0)
    # Anchor LDO U2 at (25, 25)
    u2, u2_bb = _make_fp(
        "U2",
        "AMS1117-3.3",
        25.0,
        25.0,
        [("1", -2.2, -1.5, "GND"), ("2", 2.2, 0.0, "+3.3V"), ("3", -2.2, 1.5, "VIN_5V")],
        w_mm=5.6,
        h_mm=4.4,
        locked=True,
    )
    board.add_fp(u2, u2_bb)

    # Off-board input decoupling cap C5
    c5, c5_bb = _make_fp(
        "C5",
        "10uF",
        95.0,
        15.0,
        [("1", -0.8, 0.0, "VIN_5V"), ("2", 0.8, 0.0, "GND")],
        w_mm=2.2,
        h_mm=1.4,
    )
    board.add_fp(c5, c5_bb)

    # Off-board output decoupling cap C7 (in ratsnest)
    c7, c7_bb = _make_fp(
        "C7",
        "10uF",
        95.0,
        35.0,
        [("1", -0.8, 0.0, "+3.3V"), ("2", 0.8, 0.0, "GND")],
        w_mm=2.2,
        h_mm=1.4,
    )
    board.add_fp(c7, c7_bb)

    # Unrelated obstacle IC U9 nearby on top side + keepout on bottom
    u9, u9_bb = _make_fp(
        "U9",
        "AT24C256",
        25.0,
        17.0,
        [("1", -1.5, 0.0, "SDA"), ("2", 1.5, 0.0, "SCL")],
        w_mm=4.5,
        h_mm=3.5,
        locked=True,
    )
    board.add_fp(u9, u9_bb)

    ko, ko_bb = _make_keepout(22.0, 29.0, 28.0, 34.0)
    board.add_zone(ko, ko_bb)
    return board


# ---------------------------------------------------------------------------
# Pure-Python Unit Tests
# ---------------------------------------------------------------------------


def test_passive_autocomplete_around_ldo_sub_200ms() -> None:
    """Off-board & far decoupling caps around LDO U2 snap pin-facing cleanly in <200ms."""
    board = _build_ldo_board()

    # Add a pre-existing user graphic on Eco1.User that must NEVER be deleted
    user_txt = BoardText()
    user_txt.id.value = uuid.uuid4().hex
    user_txt.layer = int(BoardLayer.BL_Eco1_User)
    user_txt.value = "USER NOTE DO NOT TOUCH"
    user_txt.position = Vector2.from_xy_mm(5.0, 5.0)
    board._texts.append(user_txt)

    res = ghost_tab.predict_ghost_suggestion(selected_refs=["U2"], board=board, draw_overlay=True)

    # Must be JSON-serializable and fast
    encoded = json.dumps(res)
    assert encoded
    assert res["has_suggestion"] is True, res
    assert res["kind"] == "passive_autocomplete"
    assert res["anchor_ref"] == "U2"
    assert res["elapsed_ms"] < 200.0, f"Too slow: {res['elapsed_ms']} ms"
    assert set(res["parts"]) == {"C5", "C7"}
    assert "U2" in res["summary"] and "C5" in res["summary"] and "C7" in res["summary"]
    assert res["routes_count"] >= 2

    # Every move must be strictly inside Edge.Cuts, near U2, and collision/keepout free
    u2_box = (25.0 - 2.8, 25.0 - 2.2, 25.0 + 2.8, 25.0 + 2.2)
    u9_box = (25.0 - 2.25, 17.0 - 1.75, 25.0 + 2.25, 17.0 + 1.75)
    ko_box = (22.0, 29.0, 28.0, 34.0)
    placed_boxes: list[tuple[float, float, float, float]] = []

    for m in res["moves"]:
        x, y, bw, bh = m["x_mm"], m["y_mm"], m["bbox_w"], m["bbox_h"]
        cand_box = (x - 0.5 * bw, y - 0.5 * bh, x + 0.5 * bw, y + 0.5 * bh)
        assert cand_box[0] >= 0.4 and cand_box[1] >= 0.4 and cand_box[2] <= 79.6 and cand_box[3] <= 59.6, cand_box
        assert not _boxes_overlap(cand_box, u2_box, gap=0.2), (m, u2_box)
        assert not _boxes_overlap(cand_box, u9_box, gap=0.2), (m, u9_box)
        assert not _boxes_overlap(cand_box, ko_box, gap=0.0), (m, ko_box)
        for prev in placed_boxes:
            assert not _boxes_overlap(cand_box, prev, gap=0.2), (m, prev)
        placed_boxes.append(cand_box)
        assert math.hypot(x - 25.0, y - 25.0) <= 10.0, f"{m['ref']} not snapped near U2: {m}"

    # Verify pin-facing orientation: each passive's matching-net pad is closer to U2's matching pin than its GND pad
    moves_by_ref = {m["ref"]: m for m in res["moves"]}
    c5m = moves_by_ref["C5"]
    c5_vin_dx, c5_vin_dy = rotate_offset_kicad(-0.8, 0.0, c5m["rotation_deg"])
    c5_gnd_dx, c5_gnd_dy = rotate_offset_kicad(0.8, 0.0, c5m["rotation_deg"])
    assert math.hypot((c5m["x_mm"] + c5_vin_dx) - 22.8, (c5m["y_mm"] + c5_vin_dy) - 26.5) < math.hypot(
        (c5m["x_mm"] + c5_gnd_dx) - 22.8, (c5m["y_mm"] + c5_gnd_dy) - 26.5
    ), f"C5 VIN_5V pad not facing U2 VIN pin: {c5m}"

    c7m = moves_by_ref["C7"]
    c7_v33_dx, c7_v33_dy = rotate_offset_kicad(-0.8, 0.0, c7m["rotation_deg"])
    c7_gnd_dx, c7_gnd_dy = rotate_offset_kicad(0.8, 0.0, c7m["rotation_deg"])
    assert math.hypot((c7m["x_mm"] + c7_v33_dx) - 27.2, (c7m["y_mm"] + c7_v33_dy) - 25.0) < math.hypot(
        (c7m["x_mm"] + c7_gnd_dx) - 27.2, (c7m["y_mm"] + c7_gnd_dy) - 25.0
    ), f"C7 +3.3V pad not facing U2 +3.3V pin: {c7m}"

    # Verify [KP-GHOST] overlay items were drawn on Eco1.User
    eco_texts = [t for t in board.get_text() if int(t.layer) == int(BoardLayer.BL_Eco1_User)]
    ghost_texts = [t for t in eco_texts if t.value.startswith(ghost_tab.GHOST_TAG_PREFIX)]
    assert len(ghost_texts) == 2
    eco_shapes = [s for s in board.get_shapes() if int(s.layer) == int(BoardLayer.BL_Eco1_User)]
    assert any(isinstance(s, BoardRectangle) for s in eco_shapes)
    assert any(isinstance(s, BoardSegment) for s in eco_shapes)

    # Clearing overlay removes ONLY ghost items, preserving user text!
    removed = ghost_tab.clear_ghost_overlay(board=board)
    assert removed >= 6
    remaining_texts = [t.value for t in board.get_text()]
    assert remaining_texts == ["USER NOTE DO NOT TOUCH"]
    remaining_eco_shapes = [s for s in board.get_shapes() if int(s.layer) == int(BoardLayer.BL_Eco1_User)]
    assert remaining_eco_shapes == []


def test_passive_autocomplete_rotates_nearby_backtracked_cap() -> None:
    """A nearby passive (<=6mm) rotated 180 deg backwards triggers an orientation fix."""
    board = _MockBoard(width_mm=80.0, height_mm=60.0)
    u2, u2_bb = _make_fp(
        "U2",
        "LDO",
        25.0,
        25.0,
        [("1", -2.0, 0.0, "VIN_5V"), ("2", 2.0, 0.0, "+3.3V")],
        w_mm=4.8,
        h_mm=3.6,
        locked=True,
    )
    board.add_fp(u2, u2_bb)

    # C5 is close (3.8 mm from U2 pad 2 at x=27) but pad 1 (+3.3V) faces AWAY (+X) while GND faces U2!
    c5, c5_bb = _make_fp(
        "C5",
        "1uF",
        30.8,
        25.0,
        [("1", 0.8, 0.0, "+3.3V"), ("2", -0.8, 0.0, "GND")],
        rot_deg=0.0,
        w_mm=2.2,
        h_mm=1.2,
    )
    board.add_fp(c5, c5_bb)

    res = ghost_tab.predict_ghost_suggestion(selected_refs=["U2"], board=board, draw_overlay=False)
    assert res["has_suggestion"] is True, res
    # Already-placed on-board C5 must NEVER be stolen/previewed by U2's Tab; jumps straight to routing!
    assert res["kind"] == "cluster_route_ready"
    assert res["moves"] == []
    assert "+3.3V" in res["local_nets"]


def _build_three_channel_board(*, route_ch1: bool = True) -> _MockBoard:
    board = _MockBoard(width_mm=100.0, height_mm=80.0)

    # Shared 16-pin MCU hub U1 at top-left
    mcu_pads = [(str(i + 1), -4.0 + (i % 8) * 1.1, -3.0 if i < 8 else 3.0, f"IO_{i}") for i in range(16)]
    mcu_pads[0] = ("1", -4.0, -3.0, "GATE_1")
    mcu_pads[1] = ("2", -2.9, -3.0, "GATE_2")
    mcu_pads[2] = ("3", -1.8, -3.0, "GATE_3")
    u1, u1_bb = _make_fp("U1", "ESP32", 15.0, 12.0, mcu_pads, w_mm=10.0, h_mm=8.0, locked=True)
    board.add_fp(u1, u1_bb)

    # 3 identical pump channels: (J, Q, D, R)
    # Ch 1 placed cleanly inside Edge.Cuts around (20, 35)
    channels_spec = [
        (1, "J3", "Q1", "D5", "R7", 20.0, 35.0),
        (2, "J4", "Q2", "D6", "R8", 115.0, 20.0),  # off-board
        (3, "J5", "Q3", "D7", "R9", 115.0, 40.0),  # off-board
    ]
    for idx, jref, qref, dref, rref, bx, by in channels_spec:
        drain = f"DRAIN_{idx}"
        gate = f"GATE_{idx}"
        gate_r = f"GATE_R_{idx}"

        j_fp, j_bb = _make_fp(
            jref,
            "Screw_Terminal_01x02",
            bx,
            by,
            [("1", -1.2, 0.0, "+12V"), ("2", 1.2, 0.0, drain)],
            w_mm=4.4,
            h_mm=3.0,
        )
        q_fp, q_bb = _make_fp(
            qref,
            "AO3400A",
            bx,
            by + 5.0,
            [("1", -1.0, 0.8, gate_r), ("2", 1.0, 0.8, "GND"), ("3", 0.0, -0.8, drain)],
            w_mm=3.0,
            h_mm=2.6,
        )
        d_fp, d_bb = _make_fp(
            dref,
            "SS34",
            bx + 4.5,
            by,
            [("1", -1.0, 0.0, drain), ("2", 1.0, 0.0, "+12V")],
            w_mm=3.0,
            h_mm=1.8,
        )
        r_fp, r_bb = _make_fp(
            rref,
            "100R",
            bx - 3.5,
            by + 5.0,
            [("1", -0.8, 0.0, gate), ("2", 0.8, 0.0, gate_r)],
            w_mm=2.2,
            h_mm=1.2,
        )
        for fp, bb in ((j_fp, j_bb), (q_fp, q_bb), (d_fp, d_bb), (r_fp, r_bb)):
            board.add_fp(fp, bb)

    if route_ch1:
        # Internal tracks connecting Ch 1 (J3 <-> Q1 <-> D5 on DRAIN_1, R7 <-> Q1 on GATE_R_1)
        board.add_track(_make_track(21.2, 35.0, 20.0, 39.2, "DRAIN_1"))
        board.add_track(_make_track(21.2, 35.0, 23.5, 35.0, "DRAIN_1"))
        board.add_track(_make_track(17.3, 40.0, 19.0, 40.8, "GATE_R_1"))

    return board


def test_channel_replication_detects_routed_channel_and_stacks_siblings_inside_edge_cuts() -> None:
    """1 routed channel + 2 off-board sibling channels -> stacked ghost placements inside Edge.Cuts."""
    board = _build_three_channel_board(route_ch1=True)

    res = ghost_tab.predict_ghost_suggestion(selected_refs=["J3"], board=board, draw_overlay=True)
    assert res["has_suggestion"] is True, res
    assert res["kind"] == "channel_replication"
    assert res["elapsed_ms"] < 200.0, f"Too slow: {res['elapsed_ms']} ms"
    # Duplicates ONE sibling channel at a time (cursor-attached!)
    assert len(res["moves"]) == 4  # 1 sibling channel * 4 parts
    assert set(res["parts"]) == {"J4", "Q2", "D6", "R8"}
    assert res.get("cursor_attach") is True
    assert "Stamp Ch 2/3" in res["summary"]
    assert "4 parts" in res["summary"]
    assert res["remaining_channels"] == 1
    assert res["routes_count"] >= 2

    # All replicated parts must fit strictly inside Edge.Cuts (0..100, 0..80) with zero overlaps
    ch1_boxes = [
        (
            to_mm(board.get_item_bounding_box(fp).pos.x),
            to_mm(board.get_item_bounding_box(fp).pos.y),
            to_mm(board.get_item_bounding_box(fp).pos.x + board.get_item_bounding_box(fp).size.x),
            to_mm(board.get_item_bounding_box(fp).pos.y + board.get_item_bounding_box(fp).size.y),
        )
        for fp in board.get_footprints()
        if fp.reference_field.text.value in {"U1", "J3", "Q1", "D5", "R7"}
    ]
    move_boxes: list[tuple[str, tuple[float, float, float, float]]] = []
    for m in res["moves"]:
        x, y, bw, bh = m["x_mm"], m["y_mm"], m["bbox_w"], m["bbox_h"]
        mb = (x - 0.5 * bw, y - 0.5 * bh, x + 0.5 * bw, y + 0.5 * bh)
        assert mb[0] >= 0.4 and mb[1] >= 0.4 and mb[2] <= 99.6 and mb[3] <= 79.6, (m, mb)
        for ob in ch1_boxes:
            assert not _boxes_overlap(mb, ob, gap=0.2), (m, ob)
        for prev_ref, pb in move_boxes:
            assert not _boxes_overlap(mb, pb, gap=0.2), (m["ref"], prev_ref)
        move_boxes.append((m["ref"], mb))


def test_channel_replication_does_not_trigger_when_source_channel_unrouted() -> None:
    """Unrouted channel must NOT trigger channel replication."""
    board = _build_three_channel_board(route_ch1=False)
    res = ghost_tab.predict_ghost_suggestion(selected_refs=["Q1"], board=board, draw_overlay=False)
    assert res["has_suggestion"] is False or res["kind"] != "channel_replication"


def test_dismissal_suppresses_retrigger_and_resets_on_selection_change() -> None:
    """Dismissing suppresses immediate re-trigger on same selection; changing selection resets it."""
    board = _build_ldo_board()

    # 1) Initial prediction triggers
    r1 = ghost_tab.predict_ghost_suggestion(selected_refs=["U2"], board=board, draw_overlay=True)
    assert r1["has_suggestion"] is True
    sid = r1["suggestion_id"]

    # 2) Dismiss removes overlay and suppresses immediate re-trigger on ["U2"]
    d_res = ghost_tab.dismiss_ghost_suggestion(sid, board=board)
    assert d_res["ok"] is True and d_res["dismissed"] is True
    assert d_res["cleared_overlay_items"] > 0
    assert not any(t.value.startswith(ghost_tab.GHOST_TAG_PREFIX) for t in board.get_text())

    r2 = ghost_tab.predict_ghost_suggestion(selected_refs=["U2"], board=board, draw_overlay=True)
    assert r2["has_suggestion"] is False

    # 3) Selecting something else clears dismissal memory
    r_other = ghost_tab.predict_ghost_suggestion(selected_refs=["U9"], board=board, draw_overlay=True)
    assert r_other["has_suggestion"] is False

    # 4) Re-selecting U2 triggers again cleanly
    r3 = ghost_tab.predict_ghost_suggestion(selected_refs=["U2"], board=board, draw_overlay=True)
    assert r3["has_suggestion"] is True
    assert r3["suggestion_id"] != sid

    # 5) Dismiss again, then move U2 -> new anchor_xy triggers even with same selection ["U2"]!
    ghost_tab.dismiss_ghost_suggestion(r3["suggestion_id"], board=board)
    assert ghost_tab.predict_ghost_suggestion(selected_refs=["U2"], board=board, draw_overlay=False)["has_suggestion"] is False
    u2_fp = next(fp for fp in board.get_footprints() if fp.reference_field.text.value == "U2")
    u2_fp.position = Vector2.from_xy_mm(35.0, 25.0)
    r4 = ghost_tab.predict_ghost_suggestion(selected_refs=["U2"], board=board, draw_overlay=False)
    assert r4["has_suggestion"] is True


def test_accept_ghost_suggestion_on_mock_board_moves_parts_and_clears_overlay() -> None:
    """Accepting a passive suggestion clears overlay, updates footprint poses, and removes active ghost."""
    board = _build_ldo_board()
    res = ghost_tab.predict_ghost_suggestion(selected_refs=["U2"], board=board, draw_overlay=True)
    assert res["has_suggestion"] is True
    sid = res["suggestion_id"]

    acc = ghost_tab.accept_ghost_suggestion(sid, board=board, route=False)
    assert acc["ok"] is True
    assert acc["kind"] == "passive_autocomplete"
    assert acc["moved"] == 2
    assert sid not in ghost_tab._ACTIVE_GHOST
    # Overlay must be cleared
    assert not any(t.value.startswith(ghost_tab.GHOST_TAG_PREFIX) for t in board.get_text())

    # Footprint objects must now sit at the proposed coordinates
    by_ref = {fp.reference_field.text.value: fp for fp in board.get_footprints()}
    for m in res["moves"]:
        fp = by_ref[m["ref"]]
        assert abs(to_mm(fp.position.x) - m["x_mm"]) < 0.01
        assert abs(to_mm(fp.position.y) - m["y_mm"]) < 0.01


def test_accept_passive_routes_never_falls_back_to_shorting_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    """When autoroute_nets fails, Tab Assist must NEVER lay down raw Manhattan segments that short pads."""
    import tools.autoroute as autoroute_mod
    import tools.placement as placement_mod
    import tools.routing_and_rules as rr_mod

    board = _build_ldo_board()
    monkeypatch.setattr(ghost_tab, "connect", lambda: (None, board))

    calls: dict[str, Any] = {"moved": 0, "autoroute": 0, "batch": 0}

    def _fake_move(moves: list[dict[str, Any]], commit_message: str = "") -> str:
        calls["moved"] += len(moves)
        return json.dumps({"status": "ok", "moved": moves})

    def _fail_autoroute(*args: Any, **kwargs: Any) -> str:
        calls["autoroute"] += 1
        raise RuntimeError("KRT router binary not installed")

    def _fake_batch(routes: list[dict[str, Any]], **kwargs: Any) -> str:
        calls["batch"] += len(routes)
        return json.dumps({"status": "ok", "tracks_created": len(routes)})

    monkeypatch.setattr(placement_mod, "move_footprints", _fake_move)
    monkeypatch.setattr(autoroute_mod, "autoroute_nets", _fail_autoroute)
    monkeypatch.setattr(rr_mod, "route_segments_batch", _fake_batch)

    res = ghost_tab.predict_ghost_suggestion(selected_refs=["U2"], board=board, draw_overlay=False)
    assert res["has_suggestion"] is True

    acc = ghost_tab.accept_ghost_suggestion(res["suggestion_id"], board=None, route=True)
    assert acc["ok"] is True
    assert acc["moved"] == 2
    assert acc["routed"] == 0
    assert calls["moved"] == 2 and calls["autoroute"] == 1 and calls["batch"] == 0


def test_accept_channel_replication_calls_replicate_channel(monkeypatch: pytest.MonkeyPatch) -> None:
    """Accepting a channel_replication ghost delegates each sibling channel to replicate_channel."""
    import tools.placement as placement_mod

    board = _build_three_channel_board(route_ch1=True)
    monkeypatch.setattr(ghost_tab, "connect", lambda: (None, board))

    rep_calls: list[dict[str, Any]] = []

    def _fake_replicate(
        source_refs: list[str],
        target_refs: list[str],
        anchor_offset_mm: list[float] | None = None,
        copy_routing: bool = True,
        reroute: bool = True,
    ) -> str:
        rep_calls.append(
            {
                "source_refs": list(source_refs),
                "target_refs": list(target_refs),
                "anchor_offset_mm": list(anchor_offset_mm or []),
            }
        )
        return json.dumps({"status": "ok", "cloned_tracks": 3, "routed_nets": []})

    monkeypatch.setattr(placement_mod, "replicate_channel", _fake_replicate)

    res = ghost_tab.predict_ghost_suggestion(selected_refs=["J3"], board=board, draw_overlay=True)
    assert res["has_suggestion"] is True and res["kind"] == "channel_replication"

    acc = ghost_tab.accept_ghost_suggestion(res["suggestion_id"], board=None, route=True)
    assert acc["ok"] is True
    assert acc["kind"] == "channel_replication"
    assert acc["moved"] == 4
    assert acc["routed"] == 3
    assert len(rep_calls) == 1


def test_active_ghost_store_is_bounded_lru_and_dense_board_stays_sub_200ms() -> None:
    """_ACTIVE_GHOST is bounded LRU, and prediction on a 60-part dense board stays well under 200ms."""
    for i in range(ghost_tab._MAX_ACTIVE_GHOSTS + 5):
        ghost_tab._store_active_ghost(f"sid-{i}", {"kind": "passive_autocomplete", "moves": []})
    assert len(ghost_tab._ACTIVE_GHOST) == ghost_tab._MAX_ACTIVE_GHOSTS
    assert "sid-0" not in ghost_tab._ACTIVE_GHOST
    assert f"sid-{ghost_tab._MAX_ACTIVE_GHOSTS + 4}" in ghost_tab._ACTIVE_GHOST

    ghost_tab.reset_ghost_state()
    board = _build_ldo_board()
    # Add 50 unrelated background components + 80 tracks to simulate a dense board
    for k in range(50):
        bx = 6.0 + (k % 10) * 7.0
        by = 6.0 + (k // 10) * 10.0
        if math.hypot(bx - 25.0, by - 25.0) < 12.0:
            bx += 35.0
        fp, bb = _make_fp(
            f"R{100 + k}",
            "10k",
            bx,
            by,
            [("1", -0.8, 0.0, f"NET_{k}"), ("2", 0.8, 0.0, "GND")],
            w_mm=2.0,
            h_mm=1.2,
            locked=True,
        )
        board.add_fp(fp, bb)
        board.add_track(_make_track(bx - 0.8, by, bx - 0.8, by + 2.0, f"NET_{k}"))
        board.add_track(_make_track(bx + 0.8, by, bx + 0.8, by + 2.0, "GND"))

    res = ghost_tab.predict_ghost_suggestion(selected_refs=["U2"], board=board, draw_overlay=True)
    assert res["has_suggestion"] is True
    assert res["elapsed_ms"] < 200.0, f"Dense board too slow: {res['elapsed_ms']} ms"


# ---------------------------------------------------------------------------
# End-to-End HeadlessBoard Test (auto-skipped on CI without KiCad pcbnew)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not has_kicad_pcbnew(), reason="KiCad pcbnew not installed on this host")
def test_headless_board_e2e_ghost_overlay_dismiss_and_accept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end HeadlessBoard test: Eco1.User [KP-GHOST] overlay -> dismiss -> re-predict -> accept persists on disk."""
    pcb = tmp_path / "ghost_tab_e2e.kicad_pcb"
    pcb.write_text(
        """(kicad_pcb
\t(version 20241229)
\t(generator "pcbnew")
\t(layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user) (42 "Eco1.User" user) (46 "F.CrtYd" user) (37 "F.SilkS" user))
\t(net 0 "")
\t(net 1 "GND")
\t(net 2 "VIN_5V")
\t(net 3 "+3.3V")
\t(gr_rect (start 0 0) (end 60 50) (stroke (width 0.1) (type solid)) (fill none) (layer "Edge.Cuts"))
\t(footprint "Regulator:SOT-223" (layer "F.Cu") (at 25 25 0) (locked yes)
\t\t(property "Reference" "U2" (at 0 -3 0) (layer "F.SilkS"))
\t\t(property "Value" "AMS1117-3.3" (at 0 3 0) (layer "F.Fab"))
\t\t(fp_rect (start -2.8 -2.2) (end 2.8 2.2) (stroke (width 0.05) (type solid)) (fill none) (layer "F.CrtYd"))
\t\t(pad "1" smd rect (at -2.2 -1.2) (size 1.0 1.0) (layers "F.Cu") (net 1 "GND"))
\t\t(pad "2" smd rect (at 2.2 0.0) (size 1.0 1.4) (layers "F.Cu") (net 3 "+3.3V"))
\t\t(pad "3" smd rect (at -2.2 1.2) (size 1.0 1.0) (layers "F.Cu") (net 2 "VIN_5V"))
\t)
\t(footprint "Capacitor_SMD:C_0805" (layer "F.Cu") (at 75 10 0)
\t\t(property "Reference" "C5" (at 0 -1.5 0) (layer "F.SilkS"))
\t\t(property "Value" "10uF" (at 0 1.5 0) (layer "F.Fab"))
\t\t(fp_rect (start -1.2 -0.7) (end 1.2 0.7) (stroke (width 0.05) (type solid)) (fill none) (layer "F.CrtYd"))
\t\t(pad "1" smd rect (at -0.8 0) (size 0.8 1.0) (layers "F.Cu") (net 2 "VIN_5V"))
\t\t(pad "2" smd rect (at 0.8 0) (size 0.8 1.0) (layers "F.Cu") (net 1 "GND"))
\t)
\t(footprint "Capacitor_SMD:C_0805" (layer "F.Cu") (at 75 30 0)
\t\t(property "Reference" "C7" (at 0 -1.5 0) (layer "F.SilkS"))
\t\t(property "Value" "10uF" (at 0 1.5 0) (layer "F.Fab"))
\t\t(fp_rect (start -1.2 -0.7) (end 1.2 0.7) (stroke (width 0.05) (type solid)) (fill none) (layer "F.CrtYd"))
\t\t(pad "1" smd rect (at -0.8 0) (size 0.8 1.0) (layers "F.Cu") (net 3 "+3.3V"))
\t\t(pad "2" smd rect (at 0.8 0) (size 0.8 1.0) (layers "F.Cu") (net 1 "GND"))
\t)
)
""",
        encoding="utf-8",
    )

    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb))
    try:
        _close_all_headless()
        board = HeadlessBoard(pcb)
        created_overlay_items: list[Any] = []
        removed_overlay_items: list[Any] = []
        orig_create = board.create_items
        orig_remove = board.remove_items

        def _spy_create(items: Sequence[Any]) -> list[Any]:
            created_overlay_items.extend(items)
            return orig_create(items)

        def _spy_remove(items: Sequence[Any]) -> None:
            removed_overlay_items.extend(items)
            return orig_remove(items)

        monkeypatch.setattr(board, "create_items", _spy_create)
        monkeypatch.setattr(board, "remove_items", _spy_remove)

        # 1) Predict via live selection on HeadlessBoard
        u2_fp = next(fp for fp in board.get_footprints() if fp.reference_field.text.value == "U2")
        board.clear_selection()
        board.add_to_selection([u2_fp])

        pred = ghost_tab.predict_ghost_suggestion(selected_refs=None, board=board, draw_overlay=True)
        assert pred["has_suggestion"] is True, pred
        assert pred["kind"] == "passive_autocomplete"
        assert set(pred["parts"]) == {"C5", "C7"}
        assert pred["elapsed_ms"] < 300.0, f"Headless predict exceeded 300ms: {pred['elapsed_ms']} ms"

        # Verify [KP-GHOST] items were emitted onto Eco1.User
        ghost_texts = [
            it for it in created_overlay_items
            if isinstance(it, BoardText) and int(it.layer) == int(BoardLayer.BL_Eco1_User)
            and it.value.startswith(ghost_tab.GHOST_TAG_PREFIX)
        ]
        ghost_rects = [
            it for it in created_overlay_items
            if isinstance(it, BoardRectangle) and int(it.layer) == int(BoardLayer.BL_Eco1_User)
        ]
        ghost_segs = [
            it for it in created_overlay_items
            if isinstance(it, BoardSegment) and int(it.layer) == int(BoardLayer.BL_Eco1_User)
        ]
        assert len(ghost_texts) == 2
        assert len(ghost_rects) == 2
        assert len(ghost_segs) >= 2

        # 2) Dismiss removes overlay cleanly and suppresses immediate re-trigger
        dismissed = ghost_tab.dismiss_ghost_suggestion(pred["suggestion_id"], board=board)
        assert dismissed["ok"] is True and dismissed["dismissed"] is True
        assert dismissed["cleared_overlay_items"] == len(created_overlay_items)
        assert len(removed_overlay_items) == len(created_overlay_items)
        assert ghost_tab.predict_ghost_suggestion(selected_refs=["U2"], board=board, draw_overlay=True)["has_suggestion"] is False

        # 3) Reset selection, re-predict, and accept -> moves footprints onto board on disk!
        ghost_tab.predict_ghost_suggestion(selected_refs=[], board=board, draw_overlay=True)
        pred2 = ghost_tab.predict_ghost_suggestion(selected_refs=["U2"], board=board, draw_overlay=True)
        assert pred2["has_suggestion"] is True

        acc = ghost_tab.accept_ghost_suggestion(pred2["suggestion_id"], board=board, route=False)
        assert acc["ok"] is True
        assert acc["moved"] == 2
        board.close()
        _close_all_headless()

        # Re-open fresh HeadlessBoard from disk to confirm persisted on-board positions!
        reopened = HeadlessBoard(pcb)
        try:
            fps = {fp.reference_field.text.value: fp for fp in reopened.get_footprints() if fp.reference_field}
            for ref in ("C5", "C7"):
                px = to_mm(fps[ref].position.x)
                py = to_mm(fps[ref].position.y)
                assert 0.5 <= px <= 59.5 and 0.5 <= py <= 49.5, f"{ref} still off-board: ({px}, {py})"
                assert math.hypot(px - 25.0, py - 25.0) <= 10.0, f"{ref} not snapped near U2: ({px}, {py})"
            # Locked U2 stays untouched
            assert abs(to_mm(fps["U2"].position.x) - 25.0) < 1e-3
            assert abs(to_mm(fps["U2"].position.y) - 25.0) < 1e-3
        finally:
            reopened.close()
    finally:
        _close_all_headless()


def test_passive_autocomplete_ignores_routed_and_global_rail_strays() -> None:
    """Detector B never rips up already-routed passives or pulls unrelated parts across wide global rails."""
    board = _MockBoard(width_mm=100.0, height_mm=80.0)

    # Connector J3 on +12V and local Net-(D5-A)
    j3, j3_bb = _make_fp(
        "J3",
        "PUMP_1_JST",
        20.0,
        30.0,
        [("1", -1.2, 0.0, "+12V"), ("2", 1.2, 0.0, "Net-(D5-A)")],
        w_mm=5.0,
        h_mm=4.0,
        locked=True,
    )
    board.add_fp(j3, j3_bb)

    # Buck U1 on +12V, GND, and local SW_NODE
    u1, u1_bb = _make_fp(
        "U1",
        "LM2596",
        60.0,
        30.0,
        [("1", -2.5, -1.5, "+12V"), ("2", 2.5, 0.0, "SW_NODE"), ("3", -2.5, 1.5, "GND")],
        w_mm=7.0,
        h_mm=5.0,
        locked=True,
    )
    board.add_fp(u1, u1_bb)

    # Off-board flyback diode D5 belonging locally to J3 (shares +12V AND Net-(D5-A))
    d5, d5_bb = _make_fp(
        "D5",
        "SS34",
        115.0,
        20.0,
        [("1", -1.0, 0.0, "+12V"), ("2", 1.0, 0.0, "Net-(D5-A)")],
        w_mm=3.0,
        h_mm=2.0,
    )
    board.add_fp(d5, d5_bb)

    # Off-board decoupling cap C2 (+12V to GND) -> should belong to U1, NOT J3
    c2, c2_bb = _make_fp(
        "C2",
        "10uF",
        115.0,
        30.0,
        [("1", -0.8, 0.0, "+12V"), ("2", 0.8, 0.0, "GND")],
        w_mm=2.2,
        h_mm=1.4,
    )
    board.add_fp(c2, c2_bb)

    # Off-board input reverse-polarity diode D9 (+12V to Net-(D9-A)) -> unrelated to BOTH J3 and U1
    d9, d9_bb = _make_fp(
        "D9",
        "SS34",
        115.0,
        40.0,
        [("1", -1.0, 0.0, "+12V"), ("2", 1.0, 0.0, "Net-(D9-A)")],
        w_mm=3.0,
        h_mm=2.0,
    )
    board.add_fp(d9, d9_bb)

    # Far (>6mm) ALREADY-ROUTED on-board decoupling cap C99 (+12V to GND) -> NEVER ripped up!
    c99, c99_bb = _make_fp(
        "C99",
        "100nF",
        85.0,
        65.0,
        [("1", -0.8, 0.0, "+12V"), ("2", 0.8, 0.0, "GND")],
        w_mm=2.2,
        h_mm=1.4,
    )
    board.add_fp(c99, c99_bb)
    board.add_track(_make_track(84.2, 65.0, 80.0, 65.0, "+12V", 0.5))

    # Selecting J3 must ONLY suggest its local diode D5 (never C2, D9, or routed C99)
    res_j3 = ghost_tab.predict_ghost_suggestion(selected_refs=["J3"], board=board, draw_overlay=False)
    assert res_j3["has_suggestion"] is True
    assert res_j3["parts"] == ["D5"], res_j3

    # Selecting U1 must suggest off-board decap C2, NEVER unrelated diode D9, D5, or already-routed C99
    ghost_tab.reset_ghost_state()
    res_u1 = ghost_tab.predict_ghost_suggestion(selected_refs=["U1"], board=board, draw_overlay=False)
    assert res_u1["has_suggestion"] is True
    assert res_u1["parts"] == ["C2"], res_u1


def test_channel_value_normalization_matches_embedded_numbers() -> None:
    assert ghost_tab._norm_channel_val("PUMP_1_JST") == ghost_tab._norm_channel_val("PUMP_2_JST")
    assert ghost_tab._norm_channel_val("CH1_IN") == ghost_tab._norm_channel_val("CH4_IN")
    assert ghost_tab._norm_channel_val("AO3400A") != ghost_tab._norm_channel_val("SS34")


def test_three_stage_tab_preview_cancel_and_place_lifecycle() -> None:
    """Tab 1 (Preview) moves & highlights real footprints; Esc restores them; Tab 2 (Place) locks them in."""
    board = _build_ldo_board()
    by_ref = {fp.reference_field.text.value: fp for fp in board.get_footprints()}
    c5_orig = (to_mm(by_ref["C5"].position.x), to_mm(by_ref["C5"].position.y))
    c7_orig = (to_mm(by_ref["C7"].position.x), to_mm(by_ref["C7"].position.y))

    # Stage 0: silent prediction (zero Eco1.User overlay clutter!)
    pred = ghost_tab.predict_ghost_suggestion(selected_refs=["U2"], board=board, draw_overlay=False)
    assert pred["has_suggestion"] is True
    assert pred["stage"] == "ready"
    assert len(board._texts) == 0

    # Stage 1 (1st Tab): Preview moves real footprints & highlights them via selection
    prev = ghost_tab.preview_tab_suggestion(pred["suggestion_id"], board=board)
    assert prev["ok"] is True
    assert prev["stage"] == "previewed"
    assert prev["moved"] == 2
    sel_refs = {fp.reference_field.text.value for fp in board.get_selection()}
    assert sel_refs == {"C5", "C7"}
    assert math.hypot(to_mm(by_ref["C5"].position.x) - 25.0, to_mm(by_ref["C5"].position.y) - 25.0) <= 10.0

    # Polling while previewed footprints are selected MUST preserve stage='previewed' (no revert!)
    still = ghost_tab.predict_ghost_suggestion(selected_refs=["C5", "C7"], board=board, draw_overlay=False)
    assert still["has_suggestion"] is True and still["stage"] == "previewed"

    # Esc cancels preview and snaps footprints right back to original poses!
    canc = ghost_tab.dismiss_ghost_suggestion(pred["suggestion_id"], board=board)
    assert canc["ok"] is True and canc["reverted_preview"] == 2
    assert abs(to_mm(by_ref["C5"].position.x) - c5_orig[0]) < 1e-2
    assert abs(to_mm(by_ref["C7"].position.x) - c7_orig[0]) < 1e-2

    # Fresh cycle: Preview (Tab 1) -> Place (Tab 2) -> Esc keeps placed footprints intact
    ghost_tab.reset_ghost_state()
    pred2 = ghost_tab.predict_ghost_suggestion(selected_refs=["U2"], board=board, draw_overlay=False)
    prev2 = ghost_tab.preview_tab_suggestion(pred2["suggestion_id"], board=board)
    assert prev2["stage"] == "previewed"
    pl = ghost_tab.place_tab_suggestion(pred2["suggestion_id"], board=board)
    assert pl["ok"] is True and pl["stage"] == "placed"
    assert set(pl["local_nets"]) == {"VIN_5V", "+3.3V"}
    placed_c5_x = to_mm(by_ref["C5"].position.x)

    # Dismissing after Place must NOT revert already-placed footprints
    done_canc = ghost_tab.dismiss_ghost_suggestion(pred2["suggestion_id"], board=board)
    assert done_canc["ok"] is True and done_canc["reverted_preview"] == 0
    assert abs(to_mm(by_ref["C5"].position.x) - placed_c5_x) < 1e-2


def test_power_input_protection_chain_and_passive_chaining() -> None:
    """Power input J1 chains fuse F1 -> reverse diode D9 -> TVS D1; clicking F1 previews D9."""
    board = _MockBoard(width_mm=100.0, height_mm=80.0)
    j1, j1_bb = _make_fp(
        "J1",
        "PJ-002A",
        85.0,
        40.0,
        [("1", -4.0, 0.0, "Net-(F1-Pad2)"), ("2", 0.0, 0.0, "GND")],
        w_mm=12.0,
        h_mm=8.0,
        locked=True,
    )
    board.add_fp(j1, j1_bb)
    f1, f1_bb = _make_fp(
        "F1",
        "3.0A 16V",
        115.0,
        20.0,
        [("1", -1.8, 0.0, "Net-(D9-A)"), ("2", 1.8, 0.0, "Net-(F1-Pad2)")],
        w_mm=5.0,
        h_mm=3.0,
    )
    board.add_fp(f1, f1_bb)
    d9, d9_bb = _make_fp(
        "D9",
        "SS34",
        115.0,
        30.0,
        [("1", -2.0, 0.0, "+12V"), ("2", 2.0, 0.0, "Net-(D9-A)")],
        w_mm=6.0,
        h_mm=3.2,
    )
    board.add_fp(d9, d9_bb)
    d1, d1_bb = _make_fp(
        "D1",
        "24.4V",
        115.0,
        40.0,
        [("1", -2.0, 0.0, "+12V"), ("2", 2.0, 0.0, "GND")],
        w_mm=6.0,
        h_mm=3.5,
    )
    board.add_fp(d1, d1_bb)
    # Extra +12V parts to make +12V a wide global rail
    for idx in range(3):
        ux, ux_bb = _make_fp(f"U{idx + 10}", "LOAD", 20.0 + idx * 10.0, 20.0, [("1", 0.0, 0.0, "+12V")], locked=True)
        board.add_fp(ux, ux_bb)

    res = ghost_tab.predict_ghost_suggestion(selected_refs=["J1"], board=board, draw_overlay=False)
    assert res["has_suggestion"] is True and res["stage"] == "ready"
    assert set(res["parts"]) == {"F1", "D9", "D1"}, res

    # Move F1 on-board -> clicking passive F1 directly previews next-hop D9 (+ D1 TVS)!
    ghost_tab.reset_ghost_state()
    f1.position = Vector2.from_xy_mm(72.0, 40.0)
    board._bboxes[f1.id.value] = Box2.from_xywh(from_mm(69.5), from_mm(38.5), from_mm(5.0), from_mm(3.0))
    res_f1 = ghost_tab.predict_ghost_suggestion(selected_refs=["F1"], board=board, draw_overlay=False)
    assert res_f1["has_suggestion"] is True
    assert "D9" in res_f1["parts"], res_f1


def test_already_placed_ic_jumps_directly_to_routing() -> None:
    """When an IC's support passives are already placed nearby on-board, Tab jumps straight to Route."""
    board = _MockBoard(width_mm=80.0, height_mm=60.0)
    u2, u2_bb = _make_fp(
        "U2",
        "AMS1117-3.3",
        30.0,
        30.0,
        [("1", -2.2, -1.5, "GND"), ("2", 2.2, 0.0, "+3.3V"), ("3", -2.2, 1.5, "VIN_5V")],
        w_mm=5.6,
        h_mm=4.4,
        locked=True,
    )
    board.add_fp(u2, u2_bb)
    c5, c5_bb = _make_fp(
        "C5",
        "10uF",
        24.0,
        31.5,
        [("1", 0.8, 0.0, "VIN_5V"), ("2", -0.8, 0.0, "GND")],
        w_mm=2.2,
        h_mm=1.4,
    )
    board.add_fp(c5, c5_bb)
    c7, c7_bb = _make_fp(
        "C7",
        "10uF",
        36.0,
        30.0,
        [("1", -0.8, 0.0, "+3.3V"), ("2", 0.8, 0.0, "GND")],
        w_mm=2.2,
        h_mm=1.4,
    )
    board.add_fp(c7, c7_bb)

    res = ghost_tab.predict_ghost_suggestion(selected_refs=["U2"], board=board, draw_overlay=False)
    assert res["has_suggestion"] is True
    assert res["stage"] == "placed", res
    assert res["kind"] == "cluster_route_ready"
    assert set(res["local_nets"]) == {"VIN_5V", "+3.3V"}


def test_smart_tab_validates_llm_moves_and_enters_preview(monkeypatch: pytest.MonkeyPatch) -> None:
    """Smart Tab validates fast-LLM poses against obstacles and stages highlighted footprint preview."""
    from tools import smart_tab

    board = _build_ldo_board()
    # Mock LLM returning one valid pose (C5) and one colliding pose (C7 colliding with U9) -> C7 falls back cleanly!
    fake_llm = {
        "moves": [
            {"ref": "C5", "x_mm": 19.5, "y_mm": 26.5, "rotation_deg": 180.0},
            {"ref": "C7", "x_mm": 25.0, "y_mm": 17.0, "rotation_deg": 0.0},  # overlaps U9!
        ]
    }
    monkeypatch.setattr(smart_tab, "_call_fast_llm_json", lambda prompt, data_dir=None: (fake_llm, "mock:flash"))

    res = smart_tab.smart_preview_tab_suggestion(selected_refs=["U2"], board=board)
    assert res["ok"] is True
    assert res["stage"] == "previewed"
    assert res["mode"] == "smart_llm"
    assert res["moved"] == 2
    by_ref = {fp.reference_field.text.value: fp for fp in board.get_footprints()}
    # C5 accepted the valid LLM pose
    assert abs(to_mm(by_ref["C5"].position.x) - 19.5) < 0.1
    # C7 rejected the U9-overlapping LLM pose and stayed clear of U9 (25, 17)
    assert math.hypot(to_mm(by_ref["C7"].position.x) - 25.0, to_mm(by_ref["C7"].position.y) - 17.0) > 2.5


def test_onboard_wide_rail_caps_are_never_moved_by_tab() -> None:
    """Tab Assist must NEVER steal/move capacitors already placed on-board across a wide power rail."""
    board = _MockBoard(width_mm=100.0, height_mm=80.0)
    u2, u2_bb = _make_fp(
        "U2",
        "AMS1117-3.3",
        30.0,
        30.0,
        [("1", -2.0, 0.0, "GND"), ("2", 2.0, 0.0, "+3.3V"), ("3", 0.0, 2.0, "+5V")],
        w_mm=5.6,
        h_mm=4.4,
        locked=True,
    )
    board.add_fp(u2, u2_bb)
    # Off-board cap C5 -> SHOULD be pulled
    c5, c5_bb = _make_fp("C5", "10uF", 115.0, 20.0, [("1", -0.8, 0.0, "+3.3V"), ("2", 0.8, 0.0, "GND")])
    board.add_fp(c5, c5_bb)
    # Already-placed ON-BOARD unrouted caps C7, C8, C19 elsewhere on the board -> must NEVER be moved!
    for idx, (ref, x, y) in enumerate((("C7", 70.0, 20.0), ("C8", 75.0, 20.0), ("C19", 60.0, 65.0))):
        cfp, cbb = _make_fp(ref, "100nF", x, y, [("1", -0.8, 0.0, "+3.3V"), ("2", 0.8, 0.0, "GND")])
        board.add_fp(cfp, cbb)

    res = ghost_tab.predict_ghost_suggestion(selected_refs=["U2"], board=board, draw_overlay=False)
    assert res["has_suggestion"] is True
    assert res["parts"] == ["C5"], f"Moved already-placed on-board caps: {res['parts']}"


def test_kipy_locked_setter_uses_bool_not_ls_unlocked() -> None:
    """Regression test: passing bool(False) to FootprintInstance.locked unlocks cleanly (LS_UNLOCKED=1 is truthy!)."""
    fp, _ = _make_fp("R1", "10k", 20.0, 20.0, [("1", -0.5, 0.0, "A"), ("2", 0.5, 0.0, "B")], locked=True)
    assert fp.locked is True
    fp.locked = False
    assert fp.locked is False
    fp.locked = True
    assert fp.locked is True


def test_cancel_preview_then_explicit_tab_retriggers_and_long_connector_routes() -> None:
    """Cancelling a Preview via Esc never blocks an explicit Tab re-trigger, and edge connectors route across the board."""
    board = _build_ldo_board()
    pred = ghost_tab.predict_ghost_suggestion(selected_refs=["U2"], board=board, draw_overlay=False)
    prev = ghost_tab.preview_tab_suggestion(pred["suggestion_id"], board=board)
    assert prev["stage"] == "previewed"
    canc = ghost_tab.dismiss_ghost_suggestion(pred["suggestion_id"], board=board)
    assert canc["reverted_preview"] == 2

    # Background auto-poll stays quiet after Esc
    quiet = ghost_tab.predict_ghost_suggestion(selected_refs=["U2"], board=board, draw_overlay=False)
    assert quiet["has_suggestion"] is False
    # Explicit Tab press (ignore_dismissals=True) immediately works again!
    again = ghost_tab.predict_ghost_suggestion(
        selected_refs=["U2"], board=board, draw_overlay=False, ignore_dismissals=True
    )
    assert again["has_suggestion"] is True and again["stage"] == "ready"

    # Edge connector J10 far (>50mm) from MCU U3 on local signal net jumps directly to Route!
    b2 = _MockBoard(width_mm=100.0, height_mm=100.0)
    j10, j10_bb = _make_fp("J10", "CONN", 10.0, 90.0, [("1", 0.0, 0.0, "UART_TX"), ("2", 2.0, 0.0, "GND")], locked=True)
    u3, u3_bb = _make_fp("U3", "ESP32", 80.0, 15.0, [("1", 0.0, 0.0, "UART_TX"), ("2", 2.0, 0.0, "GND")], locked=True)
    b2.add_fp(j10, j10_bb)
    b2.add_fp(u3, u3_bb)
    ghost_tab.reset_ghost_state()
    r_j10 = ghost_tab.predict_ghost_suggestion(selected_refs=["J10"], board=b2, draw_overlay=False)
    assert r_j10["has_suggestion"] is True and r_j10["stage"] == "placed"
    assert r_j10["local_nets"] == ["UART_TX"]


def test_multiselect_routes_selected_components_and_diff_pairs_first(monkeypatch: pytest.MonkeyPatch) -> None:
    """Multi-selecting >= 2 on-board parts routes strictly their shared nets, using autoroute_diff_pairs for diff pairs."""
    import tools.autoroute as autoroute_mod

    pairs, singles = ghost_tab._split_diff_pairs(
        ["/USB+", "/USB-", "USBD+", "USBD-", "CAN_H", "CAN_L", "+5V", "CC1", "Dosing_PH+", "Dosing_PH-", "EC+", "EC-", "G_EC+", "G_EC-"]
    )
    assert len(pairs) == 3
    assert set(singles) == {"+5V", "CC1", "Dosing_PH+", "Dosing_PH-", "EC+", "EC-", "G_EC+", "G_EC-"}

    board = _MockBoard(width_mm=80.0, height_mm=60.0)
    j2, j2_bb = _make_fp(
        "J2",
        "USB-C",
        60.0,
        30.0,
        [("1", -2.0, -1.0, "/USB+"), ("2", -2.0, 1.0, "/USB-"), ("3", -2.0, 2.5, "CC1"), ("4", 0.0, 0.0, "GND")],
        w_mm=6.0,
        h_mm=8.0,
        locked=True,
    )
    d4, d4_bb = _make_fp(
        "D4",
        "USBLC6",
        48.0,
        30.0,
        [("1", 1.5, -1.0, "/USB+"), ("2", 1.5, 1.0, "/USB-"), ("3", -1.5, 0.0, "GND")],
        w_mm=3.6,
        h_mm=4.2,
    )
    r3, r3_bb = _make_fp("R3", "5.1k", 48.0, 40.0, [("1", 0.8, 0.0, "CC1"), ("2", -0.8, 0.0, "GND")])
    board.add_fp(j2, j2_bb)
    board.add_fp(d4, d4_bb)
    board.add_fp(r3, r3_bb)

    # Multi-select ONLY J2 + D4 -> must route ONLY /USB+ and /USB- (NOT CC1 on unselected R3!)
    ghost_tab.reset_ghost_state()
    ms = ghost_tab.predict_ghost_suggestion(selected_refs=["J2", "D4"], board=board, draw_overlay=False)
    assert ms["has_suggestion"] is True
    assert ms["kind"] == "multiselect_route"
    assert ms["stage"] == "placed"
    assert set(ms["local_nets"]) == {"/USB+", "/USB-"}
    assert "diff pair" in ms["summary"]

    dp_calls: list[list[str]] = []
    se_calls: list[list[str]] = []

    def _fake_dp(pats, **kwargs):
        dp_calls.append(list(pats))
        return json.dumps({"status": "ok", "failed_count": 0, "segments_added": 8, "vias_added": 0})

    def _fake_se(nets, **kwargs):
        se_calls.append(list(nets))
        return json.dumps({"status": "ok", "routed_count": len(nets), "failed_nets": [], "segments_added": 2})

    monkeypatch.setattr(ghost_tab, "connect", lambda: (None, board))
    monkeypatch.setattr(autoroute_mod, "autoroute_diff_pairs", _fake_dp)
    monkeypatch.setattr(autoroute_mod, "autoroute_nets", _fake_se)

    rt = ghost_tab.route_tab_suggestion(ms["suggestion_id"], board=None)
    assert rt["ok"] is True
    assert dp_calls == [["/USB*"]]
    assert se_calls == []
    assert set(rt["routed_nets"]) == {"/USB+", "/USB-"}


def test_smart_tab_prevents_overlap_when_llm_moves_big_part_onto_seed_spot() -> None:
    """Regression test: when Smart LLM moves L1 onto C3/C4's old seed position, C3/C4 are cleanly re-seeded with zero overlap."""
    from tools import smart_tab

    board = _MockBoard(width_mm=90.0, height_mm=80.0)
    u1, u1_bb = _make_fp(
        "U1",
        "LM2596",
        45.0,
        28.0,
        [("1", -3.0, 4.0, "+12V"), ("2", -1.0, 4.0, "SW"), ("3", 1.0, 4.0, "GND"), ("4", 3.0, 4.0, "+5V")],
        w_mm=10.0,
        h_mm=10.0,
        locked=True,
    )
    l1, l1_bb = _make_fp("L1", "33uH", 120.0, 20.0, [("1", -4.0, 0.0, "SW"), ("2", 4.0, 0.0, "+5V")], w_mm=10.0, h_mm=10.0)
    c3, c3_bb = _make_fp("C3", "100nF", 120.0, 35.0, [("1", -0.8, 0.0, "+12V"), ("2", 0.8, 0.0, "GND")], w_mm=2.2, h_mm=1.4)
    c4, c4_bb = _make_fp("C4", "100nF", 120.0, 40.0, [("1", -0.8, 0.0, "+12V"), ("2", 0.8, 0.0, "GND")], w_mm=2.2, h_mm=1.4)
    board.add_fp(u1, u1_bb)
    board.add_fp(l1, l1_bb)
    board.add_fp(c3, c3_bb)
    board.add_fp(c4, c4_bb)

    snap = ghost_tab._extract_board_snapshot(board)
    seed_moves = [
        {"ref": "C3", "x_mm": 43.0, "y_mm": 40.0, "rotation_deg": 0.0, "bbox_w": 2.2, "bbox_h": 1.4},
        {"ref": "C4", "x_mm": 43.0, "y_mm": 42.5, "rotation_deg": 0.0, "bbox_w": 2.2, "bbox_h": 1.4},
        {"ref": "L1", "x_mm": 52.0, "y_mm": 46.0, "rotation_deg": 0.0, "bbox_w": 10.0, "bbox_h": 10.0},
    ]
    # Simulate the exact LLM response that caused Screenshot 2: LLM moves L1 right onto (45, 42) overlapping C3 & C4's old seeds,
    # and proposes invalid/colliding spots for C3 & C4!
    llm_raw = [
        {"ref": "L1", "x_mm": 45.0, "y_mm": 42.0, "rotation_deg": 0.0},
        {"ref": "C3", "x_mm": 44.0, "y_mm": 41.0, "rotation_deg": 0.0},
        {"ref": "C4", "x_mm": 44.0, "y_mm": 42.0, "rotation_deg": 0.0},
    ]
    final = smart_tab._validate_and_fix_llm_moves(snap, "U1", seed_moves, llm_raw)
    assert len(final) == 3

    # Verify pairwise ZERO overlap across U1, L1, C3, C4!
    boxes: dict[str, tuple[float, float, float, float]] = {"U1": snap["fp_meta"]["U1"]["bbox"]}
    for m in final:
        pm = snap["fp_meta"][m["ref"]]
        boxes[m["ref"]] = ghost_tab._transform_bbox(
            pm["bbox"], (pm["x_mm"], pm["y_mm"]), pm["rotation_deg"], (m["x_mm"], m["y_mm"]), m["rotation_deg"]
        )
    names = list(boxes.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = boxes[names[i]], boxes[names[j]]
            overlap_x = min(a[2], b[2]) - max(a[0], b[0])
            overlap_y = min(a[3], b[3]) - max(a[1], b[1])
            assert not (overlap_x > 0 and overlap_y > 0), f"Overlap between {names[i]} {a} and {names[j]} {b}!"


def test_smart_tab_polishes_flipped_diode_rotation_to_zero_crossings() -> None:
    """When LLM proposes a 180-deg backwards diode next to a 2-pin connector, Smart Tab flips it to zero crossings."""
    from tools import smart_tab

    board = _MockBoard(width_mm=80.0, height_mm=60.0)
    j4, j4_bb = _make_fp(
        "J4",
        "PUMP_2",
        20.0,
        30.0,
        [("1", 0.0, 2.0, "+12V"), ("2", 0.0, -2.0, "DRAIN_2")],
        w_mm=5.0,
        h_mm=7.0,
        locked=True,
    )
    # D6 at rot=0 has pad 1 (+12V) at y=-1.8 (top) and pad 2 (DRAIN_2) at y=+1.8 (bottom) -> CROSSED relative to J4!
    # At rot=180 pad 1 (+12V) is at y=+1.8 (bottom) and pad 2 (DRAIN_2) is at y=-1.8 (top) -> ZERO CROSSINGS!
    d6, d6_bb = _make_fp(
        "D6",
        "SS34",
        95.0,
        30.0,
        [("1", 0.0, -1.8, "+12V"), ("2", 0.0, 1.8, "DRAIN_2")],
        w_mm=2.8,
        h_mm=5.0,
    )
    board.add_fp(j4, j4_bb)
    board.add_fp(d6, d6_bb)
    snap = ghost_tab._extract_board_snapshot(board)
    seed_moves = [{"ref": "D6", "x_mm": 27.0, "y_mm": 30.0, "rotation_deg": 0.0, "bbox_w": 2.8, "bbox_h": 5.0}]
    llm_raw = [{"ref": "D6", "x_mm": 27.0, "y_mm": 30.0, "rotation_deg": 0.0}]  # backwards!
    final = smart_tab._validate_and_fix_llm_moves(snap, "J4", seed_moves, llm_raw)
    assert final[0]["rotation_deg"] == 180.0


def test_duplicate_tab_suggestion_and_layer_aware_single_part_routing() -> None:
    """Tab+D explicitly previews channel replication; layer-aware connectivity prevents B.Cu track false positives."""
    board = _build_three_channel_board(route_ch1=True)
    ghost_tab.reset_ghost_state()
    dup = ghost_tab.duplicate_tab_suggestion(selected_refs=["J3"], board=board)
    assert dup["ok"] is True
    assert dup["stage"] == "previewed"
    assert dup["kind"] == "channel_replication"
    assert set(dup["parts"]) == {"J4", "Q2", "D6", "R8"}
    assert dup.get("cursor_attach") is True

    # Layer-aware connectivity: B.Cu track passing right under an F.Cu SMD pad does NOT connect it without a via!
    pads_fcu = [(10.0, 10.0, 0.4, False, "F.Cu"), (20.0, 10.0, 0.4, False, "F.Cu")]
    bcu_track = [{"sx": 10.0, "sy": 10.0, "ex": 20.0, "ey": 10.0, "width_mm": 0.25, "layer": "B.Cu"}]
    fcu_track = [{"sx": 10.0, "sy": 10.0, "ex": 20.0, "ey": 10.0, "width_mm": 0.25, "layer": "F.Cu"}]
    assert ghost_tab._cluster_net_is_fully_routed(pads_fcu, bcu_track) is False
    assert ghost_tab._cluster_net_is_fully_routed(pads_fcu, fcu_track) is True
    # With vias at both ends, B.Cu track DOES connect them!
    assert ghost_tab._cluster_net_is_fully_routed(pads_fcu, bcu_track, [(10.0, 10.0, 0.35), (20.0, 10.0, 0.35)]) is True

    # Selecting a single placed decap (C1 on +12V/GND) near U1 detects unrouted +12V!
    b2 = _MockBoard(width_mm=80.0, height_mm=60.0)
    u1, u1_bb = _make_fp("U1", "LM2596", 30.0, 30.0, [("1", -2.0, 0.0, "+12V"), ("2", 2.0, 0.0, "GND")], locked=True)
    c1, c1_bb = _make_fp("C1", "10uF", 22.0, 30.0, [("1", 1.0, 0.0, "+12V"), ("2", -1.0, 0.0, "GND")])
    # Add 3 more +12V parts to make +12V a wide power rail
    for idx in range(2, 5):
        p, pbb = _make_fp(f"C{idx}", "100nF", 50.0 + idx * 4, 20.0, [("1", 0.0, 0.0, "+12V"), ("2", 0.0, 1.5, "GND")])
        b2.add_fp(p, pbb)
    b2.add_fp(u1, u1_bb)
    b2.add_fp(c1, c1_bb)
    ghost_tab.reset_ghost_state()
    r_c1 = ghost_tab.predict_ghost_suggestion(selected_refs=["C1"], board=b2, draw_overlay=False)
    assert r_c1["has_suggestion"] is True
    assert r_c1["stage"] == "placed"
    assert "+12V" in r_c1["local_nets"]


def test_first_principles_diff_pair_topology_pretzel_guard_and_copper_avoidance() -> None:
    """Verify general PCB physics: CAN bus with R+JP termination passes, unrelated edge pins reject,
    pretzel self-loops are caught, and placement avoids shorting pads onto existing routed copper."""
    import tools.autoroute as autoroute_mod

    # 1) CAN bus with 2 common ICs/connectors + R13/JP4 termination passives (different ref prefixes!) -> VALID diff pair
    b_can = _MockBoard(width_mm=80.0, height_mm=60.0)
    u5, u5_bb = _make_fp("U5", "TJA1051", 40.0, 30.0, [("6", -3.0, 1.0, "CAN_N"), ("7", -3.0, -0.27, "CAN_P")], w_mm=6.0, h_mm=5.0, locked=True)
    j2, j2_bb = _make_fp("J2", "CONN", 20.0, 30.0, [("1", 1.0, 0.75, "CAN_N"), ("2", 1.0, -0.75, "CAN_P")], w_mm=4.0, h_mm=5.0, locked=True)
    r13, r13_bb = _make_fp("R13", "120R", 30.0, 34.0, [("1", -0.8, 0.0, "CAN_P"), ("2", 0.8, 0.0, "TERM")])
    jp4, jp4_bb = _make_fp("JP4", "JMPR", 33.0, 34.0, [("1", -0.8, 0.0, "TERM"), ("2", 0.8, 0.0, "CAN_N")])
    for fp, bb in ((u5, u5_bb), (j2, j2_bb), (r13, r13_bb), (jp4, jp4_bb)):
        b_can.add_fp(fp, bb)
    snap_can = ghost_tab._extract_board_snapshot(b_can)
    dps, _ = ghost_tab._split_diff_pairs(["CAN_P", "CAN_N", "TERM"], fp_meta=snap_can["fp_meta"], board=b_can)
    assert len(dps) == 1 and set(dps[0][1:]) == {"CAN_P", "CAN_N"}

    # 2) Geometric pretzel self-loop detector catches figure-8 crossings & tight closed spirals, passes normal routes
    clean_segs = [
        ("USBD+", "F.Cu", 0.25, 10.0, 10.0, 15.0, 10.0),
        ("USBD+", "F.Cu", 0.25, 15.0, 10.0, 18.0, 13.0),
        ("USBD+", "F.Cu", 0.25, 18.0, 13.0, 25.0, 13.0),
    ]
    assert autoroute_mod._find_diff_pair_pretzel_nets([], clean_segs, {"usbd+"}) == []

    pretzel_segs = [
        ("BAD+", "F.Cu", 0.2, 10.0, 10.0, 12.0, 10.0),
        ("BAD+", "F.Cu", 0.2, 12.0, 10.0, 12.0, 12.0),
        ("BAD+", "F.Cu", 0.2, 12.0, 12.0, 10.5, 12.0),
        ("BAD+", "F.Cu", 0.2, 10.5, 12.0, 10.5, 9.0),  # crosses first segment!
    ]
    hits = autoroute_mod._find_diff_pair_pretzel_nets([], pretzel_segs, {"bad+"})
    assert len(hits) == 1 and hits[0]["net"] == "BAD+"

    # 3) Existing-copper pad-clearance penalty catches an F.Cu pad dropped on an unrelated F.Cu track
    local_tracks = [("ADC4", "F.Cu", 0.2, 10.0, 10.0, 20.0, 10.0)]
    pad_on_track = [{"x_mm": 15.0, "y_mm": 10.1, "radius_mm": 0.45, "net": "+3.3V", "is_pth": False}]
    pad_clear = [{"x_mm": 15.0, "y_mm": 12.0, "radius_mm": 0.45, "net": "+3.3V", "is_pth": False}]
    assert ghost_tab._pad_copper_short_penalty(pad_on_track, "F.Cu", local_tracks, []) > 0.0
    assert ghost_tab._pad_copper_short_penalty(pad_clear, "F.Cu", local_tracks, []) == 0.0


def test_smart_route_validator_accepts_clean_planar_and_rejects_shorts() -> None:
    """Smart Tab Routing validator snaps endpoints cleanly and rejects any pad-shorting or out-of-board manual trace."""
    from tools import smart_tab

    board = _MockBoard(width_mm=80.0, height_mm=60.0)
    d4, d4_bb = _make_fp(
        "D4",
        "ESD",
        40.0,
        30.0,
        [("1", -1.5, -1.0, "SIG_A"), ("2", -1.5, 0.0, "GND"), ("3", -1.5, 1.0, "SIG_B")],
        w_mm=3.5,
        h_mm=3.5,
        locked=True,
    )
    r6, r6_bb = _make_fp("R6", "22R", 34.0, 29.0, [("1", 0.8, 0.0, "SIG_A"), ("2", -0.8, 0.0, "OUT_A")])
    r5, r5_bb = _make_fp("R5", "22R", 34.0, 31.0, [("1", 0.8, 0.0, "SIG_B"), ("2", -0.8, 0.0, "OUT_B")])
    board.add_fp(d4, d4_bb)
    board.add_fp(r6, r6_bb)
    board.add_fp(r5, r5_bb)
    snap = ghost_tab._extract_board_snapshot(board)

    raw_traces = [
        # Valid horizontal tie D4.1 (38.5, 29.0) -> R6.1 (34.8, 29.0), slightly off by 0.1 mm -> snapped & accepted!
        {"net": "SIG_A", "layer": "F.Cu", "width_mm": 0.25, "waypoints": [[38.4, 29.0], [34.9, 29.0]]},
        # Invalid trace slicing straight through D4.2 GND pad (38.5, 30.0) -> REJECTED!
        {"net": "SIG_B", "layer": "F.Cu", "width_mm": 0.25, "waypoints": [[38.5, 31.0], [38.5, 30.0], [34.8, 31.0]]},
        # Invalid trace looping outside Edge.Cuts (x=82 > 80) -> REJECTED!
        {"net": "SIG_B", "layer": "F.Cu", "width_mm": 0.25, "waypoints": [[38.5, 31.0], [82.0, 31.0], [34.8, 31.0]]},
    ]
    accepted = smart_tab._validate_manual_traces(snap, {"SIG_A", "SIG_B"}, {"SIG_A": (0.25, 0.2), "SIG_B": (0.25, 0.2)}, raw_traces)
    assert len(accepted) == 1
    assert accepted[0]["net"] == "SIG_A"
    # Endpoints snapped to exact pad centers (38.5, 29.0) and (34.8, 29.0)
    assert accepted[0]["waypoints"][0] == [38.5, 29.0]
    assert accepted[0]["waypoints"][-1] == [34.8, 29.0]


def test_style_profile_presets_sliders_and_implicit_preference_learning(tmp_path, monkeypatch) -> None:
    """Physics Style Profile presets, slider clamping, routing cost params, and implicit Pareto rank learning."""
    from tools import style_profile

    monkeypatch.setenv("KICAD_PILOT_DATA_DIR", str(tmp_path))

    # Default is balanced
    p0 = style_profile.load_style_profile()
    assert p0["preset"] == "balanced"
    assert [m["id"] for m in style_profile.ordered_placement_modes(p0)] == ["electrical", "open_edge", "dfm_grid", "backside"]
    assert [m["id"] for m in style_profile.ordered_routing_modes(p0)] == ["planar", "direct", "aggressive", "smart"]

    # Switching to 2L GND-Pure preset pushes via_aversion high -> planar via_cost >> direct & aggressive via_cost
    p1 = style_profile.save_style_profile({"preset": "gnd_pure"})
    assert p1["preset"] == "gnd_pure"
    assert p1["via_aversion"] >= 85
    rp_planar = style_profile.routing_params_for_mode("planar", p1)
    rp_direct = style_profile.routing_params_for_mode("direct", p1)
    rp_agg = style_profile.routing_params_for_mode("aggressive", p1)
    assert rp_planar["via_cost"] > rp_direct["via_cost"] * 10.0
    assert rp_planar["layers"] == ["F.Cu"]
    assert rp_agg["allow_blocker_shove"] is True
    assert rp_agg["body_keepouts"] is False
    assert rp_agg["fast"] is False

    # Slider clamping to [0, 100]
    p2 = style_profile.save_style_profile({"via_aversion": 500, "spacing_3w": -20, "dfm_margin": 70})
    assert p2["via_aversion"] == 100
    assert p2["spacing_3w"] == 0
    assert p2["dfm_margin"] == 70

    # Implicit preference learning: accepting "dfm_grid" repeatedly promotes it to #1
    style_profile.record_candidate_choice("placement", "dfm_grid")
    style_profile.record_candidate_choice("placement", "dfm_grid")
    p3 = style_profile.load_style_profile()
    assert style_profile.ordered_placement_modes(p3)[0]["id"] == "dfm_grid"

    # Reset preferences restores preset default order
    p4 = style_profile.save_style_profile({"reset_preferences": True})
    assert style_profile.ordered_placement_modes(p4)[0]["id"] == "electrical"


def test_pareto_placement_cycling_enter_commit_and_esc_revert(tmp_path, monkeypatch) -> None:
    """Tab cycles through Pareto placement candidates (1/N -> 2/N -> ...), Esc restores originals, Enter commits."""
    from tools import style_profile

    monkeypatch.setenv("KICAD_PILOT_DATA_DIR", str(tmp_path))
    board = _build_ldo_board()
    fp_c5 = next(f for f in board.get_footprints() if f.reference_field.text.value == "C5")
    fp_c6 = next(f for f in board.get_footprints() if f.reference_field.text.value == "C7")
    orig_c5 = (to_mm(fp_c5.position.x), to_mm(fp_c5.position.y))
    orig_c6 = (to_mm(fp_c6.position.x), to_mm(fp_c6.position.y))

    # Predict should classify U2 as LDO Power and synthesize >= 2 distinct Pareto placement candidates
    pred = ghost_tab.predict_ghost_suggestion(selected_refs=["U2"], board=board, draw_overlay=False)
    assert pred["has_suggestion"] is True
    assert pred["archetype"] == "LDO Power"
    assert pred["candidate_count"] >= 2
    sid = pred["suggestion_id"]

    # 1st Tab: previews Candidate 1 (index 0)
    c1 = ghost_tab.cycle_tab_candidate(suggestion_id=sid, selected_refs=["U2"], board=board)
    assert c1["ok"] is True and c1["stage"] == "previewed"
    assert c1["candidate_index"] == 0
    pos1_c5 = (to_mm(fp_c5.position.x), to_mm(fp_c5.position.y))
    assert pos1_c5 != orig_c5

    # 2nd Tab: cycles to Candidate 2 (index 1) with a distinct layout while keeping original_poses intact
    c2 = ghost_tab.cycle_tab_candidate(suggestion_id=sid, selected_refs=["U2"], board=board)
    assert c2["ok"] is True and c2["stage"] == "previewed"
    assert c2["candidate_index"] == 1
    pos2_c5 = (to_mm(fp_c5.position.x), to_mm(fp_c5.position.y))
    pos2_c6 = (to_mm(fp_c6.position.x), to_mm(fp_c6.position.y))
    assert (pos2_c5, pos2_c6) != (pos1_c5, orig_c6)

    # Esc reverts footprints to exact pre-preview off-board coordinates
    dis = ghost_tab.dismiss_ghost_suggestion(suggestion_id=sid, board=board)
    assert dis["ok"] is True and dis["dismissed"] is True
    assert math.isclose(to_mm(fp_c5.position.x), orig_c5[0], abs_tol=0.05)
    assert math.isclose(to_mm(fp_c6.position.x), orig_c6[0], abs_tol=0.05)

    # Re-predict (fresh board), cycle to Candidate 2, and press Enter (`commit_tab_preview`) -> commits Candidate 2!
    ghost_tab.reset_ghost_state()
    pred2 = ghost_tab.predict_ghost_suggestion(selected_refs=["U2"], board=board, draw_overlay=False)
    sid2 = pred2["suggestion_id"]
    ghost_tab.cycle_tab_candidate(suggestion_id=sid2, selected_refs=["U2"], board=board)
    c2b = ghost_tab.cycle_tab_candidate(suggestion_id=sid2, selected_refs=["U2"], board=board)
    chosen_mode = c2b["candidate_mode"]
    committed = ghost_tab.commit_tab_preview(suggestion_id=sid2, board=board)
    assert committed["ok"] is True
    assert committed["action"] == "commit_place"
    assert committed["stage"] == "placed"
    assert math.isclose(to_mm(fp_c5.position.x), pos2_c5[0], abs_tol=0.05)
    # Implicit preference counter incremented for the accepted Pareto mode
    prof = style_profile.load_style_profile()
    assert prof["preferences"]["placement"].get(chosen_mode, 0) > 0


def test_selecting_two_channels_prioritizes_duplication_on_first_tab() -> None:
    """Selecting parts spanning >= 2 sibling channels makes Channel Replication Candidate #1 on first Tab (even unrouted)."""
    board = _MockBoard(width_mm=100.0, height_mm=80.0)
    # Channel 1: J3 + D5 + R7 placed cleanly on-board (NO tracks routed yet!)
    j3, j3_bb = _make_fp("J3", "PUMP_1", 15.0, 20.0, [("1", 1.0, -1.0, "+12V"), ("2", 1.0, 1.0, "CH1_DRV")], w_mm=4.0, h_mm=4.0, locked=True)
    d5, d5_bb = _make_fp("D5", "SS14", 22.0, 20.0, [("1", -1.0, 0.0, "CH1_DRV"), ("2", 1.0, 0.0, "+12V")], w_mm=2.5, h_mm=1.5)
    r7, r7_bb = _make_fp("R7", "10k", 27.0, 20.0, [("1", -0.8, 0.0, "CH1_DRV"), ("2", 0.8, 0.0, "GND")], w_mm=2.0, h_mm=1.2)

    # Channel 2: J4 placed on-board; D6 + R8 still off-board in ratsnest
    j4, j4_bb = _make_fp("J4", "PUMP_2", 15.0, 45.0, [("1", 1.0, -1.0, "+12V"), ("2", 1.0, 1.0, "CH2_DRV")], w_mm=4.0, h_mm=4.0, locked=True)
    d6, d6_bb = _make_fp("D6", "SS14", 125.0, 20.0, [("1", -1.0, 0.0, "CH2_DRV"), ("2", 1.0, 0.0, "+12V")], w_mm=2.5, h_mm=1.5)
    r8, r8_bb = _make_fp("R8", "10k", 130.0, 20.0, [("1", -0.8, 0.0, "CH2_DRV"), ("2", 0.8, 0.0, "GND")], w_mm=2.0, h_mm=1.2)

    for fp, bb in ((j3, j3_bb), (d5, d5_bb), (r7, r7_bb), (j4, j4_bb), (d6, d6_bb), (r8, r8_bb)):
        board.add_fp(fp, bb)

    # Selecting BOTH channel anchors ["J3", "J4"] immediately triggers channel_replication as Candidate #1!
    pred = ghost_tab.predict_ghost_suggestion(selected_refs=["J3", "J4"], board=board, draw_overlay=False)
    assert pred["has_suggestion"] is True
    assert pred["kind"] == "channel_replication", f"Expected channel_replication, got {pred['kind']} ({pred['summary']})"
    assert {"D6", "R8"}.issubset(set(pred["parts"]))
    assert {m["ref"] for m in pred["moves"]} == {"D6", "R8"}


def test_elastic_move_detects_broken_stubs_heals_reversibly_and_commits(tmp_path, monkeypatch) -> None:
    """Elastic Move: dragging a routed footprint detects broken nets (both stateful & stateless),
    rips local stubs on preview, restores exact ripped stubs on Esc, and commits cleanly on Enter."""
    from tools import style_profile

    monkeypatch.setenv("KICAD_PILOT_DATA_DIR", str(tmp_path))
    board = _MockBoard(width_mm=80.0, height_mm=60.0)
    u1, u1_bb = _make_fp("U1", "MCU", 20.0, 30.0, [("1", 2.0, -1.0, "SIG_A"), ("2", 2.0, 1.0, "SIG_B")], w_mm=5.0, h_mm=5.0, locked=True)
    r1, r1_bb = _make_fp("R1", "10k", 30.0, 30.0, [("1", -0.8, 0.0, "SIG_A"), ("2", 0.8, 0.0, "SIG_B")], w_mm=2.0, h_mm=1.2)
    board.add_fp(u1, u1_bb)
    board.add_fp(r1, r1_bb)

    # Route SIG_A (U1.1 -> R1.1) and SIG_B (U1.2 -> R1.2) while R1 is at (30, 30)
    board.add_track(_make_track(22.0, 29.0, 29.2, 30.0, "SIG_A"))
    board.add_track(_make_track(22.0, 31.0, 30.8, 30.0, "SIG_B"))

    # Seed _LAST_KNOWN_FP_POSES via initial snapshot, then user drags R1 down by 4 mm to (30, 34)
    ghost_tab._extract_board_snapshot(board)
    r1.position = Vector2.from_xy_mm(30.0, 34.0)
    for pad in r1.definition.pads:
        pad.position = Vector2.from_xy_mm(to_mm(pad.position.x), to_mm(pad.position.y) + 4.0)
    board._bboxes[r1.id.value] = Box2.from_xywh(from_mm(29.0), from_mm(33.4), from_mm(2.0), from_mm(1.2))

    # 1) Stateful Elastic Move detection
    pred = ghost_tab.predict_ghost_suggestion(selected_refs=["R1"], board=board, draw_overlay=False)
    assert pred["has_suggestion"] is True
    assert pred["kind"] == "elastic_heal"
    assert set(pred["local_nets"]) == {"SIG_A", "SIG_B"}

    # 2) Stateless Elastic Move detection (even after reset_ghost_state, dangling stub detector catches it!)
    ghost_tab.reset_ghost_state()
    pred_stateless = ghost_tab.predict_ghost_suggestion(selected_refs=["R1"], board=board, draw_overlay=False)
    assert pred_stateless["has_suggestion"] is True
    assert pred_stateless["kind"] == "elastic_heal"
    sid = pred_stateless["suggestion_id"]

    # Mock `_route_local_nets_detailed` so unit test doesn't invoke full Rust autorouter
    def _fake_route(sugg, b, board_was_explicit, *, mode_params=None):
        nets = list(sugg.get("local_nets") or [])
        created = []
        for idx, n in enumerate(nets):
            t = _make_track(22.0, 29.0 + idx * 2.0, 29.2 + idx * 1.6, 34.0, n)
            b.create_items([t])
            created.append(t)
        return {
            "routed_nets": list(nets),
            "failed_nets": [],
            "tracks_created": len(created),
            "vias_created": 0,
            "engine": "mock",
        }

    monkeypatch.setattr(ghost_tab, "_route_local_nets_detailed", _fake_route)

    # Preview Heal (`Shift+Tab` or `Tab`): Tier 1 (`planar`) surgically stitches non-crossing `SIG_B`
    # while safely refusing to short `SIG_A` across `SIG_B` (ripping ONLY `SIG_A`'s 1 stub for A*!)
    orig_tracks_count = len(board.get_tracks())
    assert orig_tracks_count == 2
    rp1 = ghost_tab.preview_route_candidate(suggestion_id=sid, selected_refs=["R1"], board=board)
    assert rp1["ok"] is True
    assert rp1["stage"] == "route_previewed"
    assert rp1["ripped_stubs"] == 1  # SIG_B preserved intact; only crossing SIG_A stub ripped!
    assert rp1["routed"] == 2
    assert rp1["candidate_index"] == 0
    # Verify SIG_B's original segment was preserved AND stitched jogs reach y=34.0
    assert any(t.net.name == "SIG_B" and math.isclose(to_mm(t.end.y), 30.0, abs_tol=0.1) for t in board.get_tracks())
    assert any(math.isclose(to_mm(t.end.y), 34.0, abs_tol=0.1) for t in board.get_tracks())

    # Cycle to Route Candidate #2 (`Direct`): rolls back surgical stitch, rips local stubs & previews fresh A* route!
    rp2 = ghost_tab.preview_route_candidate(suggestion_id=sid, selected_refs=["R1"], board=board)
    assert rp2["ok"] is True
    assert rp2["candidate_index"] == 1
    assert rp2["ripped_stubs"] >= 1
    assert len(board.get_tracks()) == 2

    # Esc (`dismiss_ghost_suggestion`, even with suggestion_id=None!): deletes preview tracks AND restores exact originals!
    dis = ghost_tab.dismiss_ghost_suggestion(suggestion_id=None, board=board)
    assert dis["ok"] is True and dis["dismissed"] is True
    assert len(board.get_tracks()) == 2
    assert all(math.isclose(to_mm(t.end.y), 30.0, abs_tol=0.1) for t in board.get_tracks())

    # Re-predict, preview Surgical Heal, and press Enter (`commit_tab_preview`) -> keeps stitched tracks permanently!
    ghost_tab.reset_ghost_state()
    pred3 = ghost_tab.predict_ghost_suggestion(selected_refs=["R1"], board=board, draw_overlay=False)
    sid3 = pred3["suggestion_id"]
    ghost_tab.preview_route_candidate(suggestion_id=sid3, selected_refs=["R1"], board=board)
    done = ghost_tab.commit_tab_preview(suggestion_id=sid3, board=board)
    assert done["ok"] is True
    assert done["action"] == "commit_route"
    assert done["stage"] == "done"
    assert any(math.isclose(to_mm(t.end.y), 34.0, abs_tol=0.1) for t in board.get_tracks())


def test_ratsnest_drag_to_board_never_false_triggers_elastic_heal() -> None:
    """Dragging an unrouted part from off-board (ratsnest) onto the board MUST NOT false-positive Elastic Heal,
    even when its power/signal nets already have copper tracks elsewhere on the board!"""
    board = _MockBoard(width_mm=80.0, height_mm=60.0)
    u1, u1_bb = _make_fp("U1", "MCU", 15.0, 15.0, [("1", 1.5, 0.0, "+5V"), ("2", -1.5, 0.0, "GND")], w_mm=4.0, h_mm=4.0, locked=True)
    c9, c9_bb = _make_fp("C9", "100nF", 110.0, 20.0, [("1", -0.8, 0.0, "+5V"), ("2", 0.8, 0.0, "GND")], w_mm=2.0, h_mm=1.2)
    board.add_fp(u1, u1_bb)
    board.add_fp(c9, c9_bb)
    # Existing +5V track elsewhere on the board (far from where C9 lands)
    board.add_track(_make_track(16.5, 15.0, 35.0, 15.0, "+5V"))

    # Seed initial snapshot while C9 is off-board in ratsnest
    ghost_tab._extract_board_snapshot(board)

    # User drags C9 from ratsnest (110, 20) onto the board at (50, 40)
    c9.position = Vector2.from_xy_mm(50.0, 40.0)
    for pad in c9.definition.pads:
        pad.position = Vector2.from_xy_mm(to_mm(pad.position.x) - 60.0, to_mm(pad.position.y) + 20.0)
    board._bboxes[c9.id.value] = Box2.from_xywh(from_mm(49.0), from_mm(39.4), from_mm(2.0), from_mm(1.2))

    pred = ghost_tab.predict_ghost_suggestion(selected_refs=["C9"], board=board, draw_overlay=False)
    assert pred.get("kind") != "elastic_heal", f"False-positive Elastic Heal on ratsnest part: {pred}"


def test_bottom_layer_backside_pareto_flips_smd_and_esc_restores_layer(tmp_path, monkeypatch) -> None:
    """One Pareto placement option places small SMD passives on B.Cu (Bottom Layer), and Esc restores F.Cu."""
    from tools import style_profile

    monkeypatch.setenv("KICAD_PILOT_DATA_DIR", str(tmp_path))
    board = _build_ldo_board()
    fp_c5 = next(f for f in board.get_footprints() if f.reference_field.text.value == "C5")
    assert int(fp_c5.layer) == int(BoardLayer.BL_F_Cu)

    pred = ghost_tab.predict_ghost_suggestion(selected_refs=["U2"], board=board, draw_overlay=False)
    assert pred["has_suggestion"] is True
    sid = pred["suggestion_id"]
    sugg = ghost_tab._ACTIVE_GHOST[sid]
    modes = [c["mode"] for c in sugg["candidates"]]
    assert "backside" in modes, f"Expected backside (B.Cu) Pareto mode in {modes}"

    # Cycle Tab until we hit the `backside` candidate
    seen_backside = False
    for _ in range(len(modes)):
        step = ghost_tab.cycle_tab_candidate(suggestion_id=sid, selected_refs=["U2"], board=board)
        if step.get("candidate_mode") == "backside":
            seen_backside = True
            assert int(fp_c5.layer) == int(BoardLayer.BL_B_Cu)
            assert getattr(board, "_flip_calls", 0) >= 1
            break
    assert seen_backside

    # Esc must call flip_items again to restore C5 back to F.Cu & its original off-board position!
    flips_before_esc = getattr(board, "_flip_calls", 0)
    ghost_tab.dismiss_ghost_suggestion(suggestion_id=sid, board=board)
    assert int(fp_c5.layer) == int(BoardLayer.BL_F_Cu)
    assert getattr(board, "_flip_calls", 0) > flips_before_esc


def test_commit_tab_preview_honors_cursor_dragged_final_poses(tmp_path, monkeypatch) -> None:
    """Left-Click / Enter commit with cursor-carried `final_poses` persists the exact cursor-dropped coordinates."""
    from tools import style_profile

    monkeypatch.setenv("KICAD_PILOT_DATA_DIR", str(tmp_path))
    board = _build_ldo_board()
    pred = ghost_tab.predict_ghost_suggestion(selected_refs=["U2"], board=board, draw_overlay=False)
    sid = pred["suggestion_id"]
    ghost_tab.cycle_tab_candidate(suggestion_id=sid, selected_refs=["U2"], board=board)

    custom_poses = [
        {"ref": "C5", "x_mm": 18.5, "y_mm": 27.5, "rotation_deg": 90.0},
        {"ref": "C7", "x_mm": 32.5, "y_mm": 24.0, "rotation_deg": 270.0},
    ]
    res = ghost_tab.commit_tab_preview(suggestion_id=sid, board=board, final_poses=custom_poses)
    assert res["ok"] is True
    assert res["action"] == "commit_place"
    fp_c5 = next(f for f in board.get_footprints() if f.reference_field.text.value == "C5")
    assert math.isclose(to_mm(fp_c5.position.x), 18.5, abs_tol=0.05)
    assert math.isclose(to_mm(fp_c5.position.y), 27.5, abs_tol=0.05)


def test_route_preview_auto_escalates_from_planar_to_aggressive(tmp_path, monkeypatch) -> None:
    """When Planar routes 0 nets, preview_route_candidate automatically escalates to Direct -> Aggressive!"""
    from tools import style_profile

    monkeypatch.setenv("KICAD_PILOT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", "/tmp/dummy_escalation.kicad_pcb")
    board = _MockBoard(width_mm=80.0, height_mm=60.0)
    u1, u1_bb = _make_fp("U1", "MCU", 20.0, 30.0, [("1", 2.0, 0.0, "SIG_X")], w_mm=5.0, h_mm=5.0, locked=True)
    r1, r1_bb = _make_fp("R1", "10k", 30.0, 30.0, [("1", -0.8, 0.0, "SIG_X"), ("2", 0.8, 0.0, "GND")], w_mm=2.0, h_mm=1.2)
    board.add_fp(u1, u1_bb)
    board.add_fp(r1, r1_bb)

    seen_params: list[dict[str, Any]] = []

    def _fake_route(sugg, b, board_was_explicit, *, mode_params=None):
        seen_params.append(dict(mode_params or {}))
        # Fail on Planar & Direct; succeed ONLY on Aggressive (`allow_blocker_shove=True`)!
        if mode_params and mode_params.get("allow_blocker_shove"):
            t = _make_track(22.0, 30.0, 29.2, 30.0, "SIG_X")
            b.create_items([t])
            return {"routed_nets": ["SIG_X"], "failed_nets": [], "tracks_created": 1, "vias_created": 0}
        return {"routed_nets": [], "failed_nets": ["SIG_X"], "tracks_created": 0, "vias_created": 0}

    monkeypatch.setattr(ghost_tab, "_route_local_nets_detailed", _fake_route)

    rp = ghost_tab.preview_route_candidate(selected_refs=["U1"], board=board)
    assert rp["ok"] is True
    assert rp["stage"] == "route_previewed"
    assert rp["candidate_mode"] == "aggressive"
    assert rp["routed"] == 1
    assert len(seen_params) == 3  # tried planar -> direct -> aggressive automatically!


def test_pareto_cycle_wraps_deterministically_and_2hop_route_plus_smart_board_context(tmp_path, monkeypatch) -> None:
    """1) Cycling Tab N times wraps cleanly back to exact Candidate #0 (no progressive outward drift).
    2) 2-hop placed clusters (J2 -> D4 -> R6) discover ALL local unrouted nets.
    3) Smart Placement & Smart Routing prompts include downstream_targets, keepouts, and routed corridors."""
    from tools import smart_tab, style_profile

    monkeypatch.setenv("KICAD_PILOT_DATA_DIR", str(tmp_path))
    board = _build_ldo_board()
    fp_c5 = next(f for f in board.get_footprints() if f.reference_field.text.value == "C5")
    pred = ghost_tab.predict_ghost_suggestion(selected_refs=["U2"], board=board, draw_overlay=False)
    sid = pred["suggestion_id"]
    n_cands = pred["candidate_count"]
    assert n_cands >= 3

    first = ghost_tab.cycle_tab_candidate(suggestion_id=sid, selected_refs=["U2"], board=board)
    pos0 = (round(to_mm(fp_c5.position.x), 2), round(to_mm(fp_c5.position.y), 2), int(fp_c5.layer))
    # Cycle through every remaining candidate and wrap back to index 0!
    for _ in range(n_cands):
        last = ghost_tab.cycle_tab_candidate(suggestion_id=sid, selected_refs=["U2"], board=board)
    assert last["candidate_index"] == 0
    pos_wrap = (round(to_mm(fp_c5.position.x), 2), round(to_mm(fp_c5.position.y), 2), int(fp_c5.layer))
    assert pos_wrap == pos0, f"Candidate #0 drifted after full wrap: {pos0} vs {pos_wrap}"

    # 2-hop route discovery (J2 -> D4 -> R6 -> U3) + Smart board-wide context
    b2 = _MockBoard(width_mm=100.0, height_mm=80.0)
    j2, j2_bb = _make_fp("J2", "USB_C", 85.0, 40.0, [("1", -1.5, -0.8, "USB_P"), ("2", -1.5, 0.8, "USB_N")], w_mm=5.0, h_mm=6.0, locked=True)
    d4, d4_bb = _make_fp("D4", "USBLC6", 76.0, 40.0, [("1", 1.0, -0.8, "USB_P"), ("2", 1.0, 0.8, "USB_N"), ("3", -1.0, -0.8, "D4_R6"), ("4", -1.0, 0.8, "D4_R5")], w_mm=3.0, h_mm=3.0)
    r6, r6_bb = _make_fp("R6", "22R", 70.0, 39.0, [("1", 0.8, 0.0, "D4_R6"), ("2", -0.8, 0.0, "USBD+")], w_mm=2.0, h_mm=1.2)
    r5, r5_bb = _make_fp("R5", "22R", 70.0, 41.0, [("1", 0.8, 0.0, "D4_R5"), ("2", -0.8, 0.0, "USBD-")], w_mm=2.0, h_mm=1.2)
    u3, u3_bb = _make_fp("U3", "ESP32", 30.0, 40.0, [("13", 4.0, -1.0, "USBD+"), ("14", 4.0, 1.0, "USBD-")], w_mm=10.0, h_mm=12.0, locked=True)
    ko, ko_bb = _make_keepout(25.0, 20.0, 40.0, 30.0)
    for fp, bb in ((j2, j2_bb), (d4, d4_bb), (r6, r6_bb), (r5, r5_bb), (u3, u3_bb)):
        b2.add_fp(fp, bb)
    b2.add_zone(ko, ko_bb)
    b2.add_track(_make_track(60.0, 35.0, 60.0, 45.0, "BUSY_BUS"))

    ghost_tab.reset_ghost_state()
    p_route = ghost_tab.predict_ghost_suggestion(selected_refs=["J2"], board=b2, draw_overlay=False)
    assert p_route["has_suggestion"] is True
    assert p_route["kind"] == "cluster_route_ready"
    # Must discover BOTH 1-hop (USB_P/USB_N) AND 2-hop (D4_R6/D4_R5) nets!
    assert {"USB_P", "USB_N", "D4_R6", "D4_R5"}.issubset(set(p_route["local_nets"]))

    # Verify Smart Placement & Smart Routing prompts include downstream_targets (pointing West to U3!), keepouts & corridors
    snap2 = ghost_tab._extract_board_snapshot(b2)
    cl_prompt = smart_tab._build_compact_cluster_prompt(snap2, "J2", ["D4", "R6", "R5"], [])
    cl_json = json.loads(cl_prompt.split("\n", 1)[1])
    assert any(dt["net"] == "USBD+" and dt["to"] == "U3" and dt["dir"] == "W" for dt in cl_json["downstream_targets"])
    assert any(z["kind"] == "keepout" for z in cl_json["keepouts_and_zones"])
    assert any(c["net"] == "BUSY_BUS" for c in cl_json["routed_corridors"])

    rt_prompt = smart_tab._build_compact_route_prompt(snap2, {"J2", "D4", "R6", "R5"}, ["USB_P", "D4_R6", "USBD+"], {"USB_P": (0.25, 0.2), "D4_R6": (0.25, 0.2), "USBD+": (0.25, 0.2)}, {"USB_P", "USBD+"})
    rt_json = json.loads(rt_prompt.split("\n", 1)[1])
    assert any(dt["net"] == "USBD+" and dt["to"] == "U3" for dt in rt_json["downstream_targets"])
    assert any(c["net"] == "BUSY_BUS" for c in rt_json["existing_corridors"])


def test_cross_board_channel_recognition_16pin_ics_shared_bus_and_tier2_structural() -> None:
    """Verify board-agnostic channel detection handles:
    1) Repeated 16-pin IC channels (NOT excluded as major_hubs!) connected to a singleton 24-pin MCU
       AND sharing I2C_SDA/I2C_SCL AND an arbitrarily-named custom bus `MOTOR_EN_BUS`.
    2) Tier-2 structural isomorphism where channels have different tuning resistor values & SI formats
       (33k / 0.1uF vs 51k / 100nF 50V X7R vs 120k / 100n)."""
    # Board A: 3 identical 16-pin gate driver channels sharing I2C + custom MOTOR_EN_BUS + singleton 24-pin MCU
    ba = _MockBoard(width_mm=120.0, height_mm=90.0)
    mcu_pads = [(str(i), -4.0 + (i % 6) * 1.5, -4.0 + (i // 6) * 2.0, f"GPIO_{i}") for i in range(1, 22)]
    mcu_pads += [("22", 4.0, -2.0, "I2C_SDA"), ("23", 4.0, 0.0, "I2C_SCL"), ("24", 4.0, 2.0, "MOTOR_EN_BUS")]
    mcu, mcu_bb = _make_fp("U1", "STM32", 20.0, 45.0, mcu_pads, w_mm=12.0, h_mm=12.0, locked=True)
    ba.add_fp(mcu, mcu_bb)

    for idx, (ux, uy) in enumerate(((50.0, 25.0), (145.0, 25.0), (145.0, 50.0)), start=1):
        drv_pads = [
            ("1", -2.0, -2.0, f"CH{idx}_GH"),
            ("2", -2.0, -1.0, f"CH{idx}_GL"),
            ("3", -2.0, 0.0, "I2C_SDA"),
            ("4", -2.0, 1.0, "I2C_SCL"),
            ("5", -2.0, 2.0, "MOTOR_EN_BUS"),
            ("6", 2.0, -2.0, "GND"),
            ("7", 2.0, -1.0, "+12V"),
            ("8", 2.0, 0.0, f"CH{idx}_CS"),
        ] + [(str(p), 2.0, 1.0 + (p - 9) * 0.2, "GND") for p in range(9, 17)]
        drv, drv_bb = _make_fp(f"U1{idx}", "DRV8701", ux, uy, drv_pads, w_mm=5.0, h_mm=5.0)
        rg, rg_bb = _make_fp(f"R1{idx}", "10R", ux + 5.0, uy - 2.0, [("1", -0.8, 0.0, f"CH{idx}_GH"), ("2", 0.8, 0.0, f"CH{idx}_GATE")], w_mm=2.0, h_mm=1.2)
        q, q_bb = _make_fp(f"Q1{idx}", "NMOS", ux + 9.0, uy - 1.0, [("1", -1.0, 0.0, f"CH{idx}_GATE"), ("2", 1.0, -1.0, f"CH{idx}_OUT"), ("3", 1.0, 1.0, f"CH{idx}_CS")], w_mm=3.5, h_mm=3.0)
        for fp, bb in ((drv, drv_bb), (rg, rg_bb), (q, q_bb)):
            ba.add_fp(fp, bb)

    snap_a = ghost_tab._extract_board_snapshot(ba)
    groups_a = ghost_tab._detect_repeated_channel_groups_fast(snap_a)
    assert len(groups_a) == 1, f"Expected 1 group of 3 16-pin IC channels, got {groups_a}"
    assert len(groups_a[0]) == 3
    assert all(len(ch) == 3 for ch in groups_a[0])

    # Explicit duplicate works even BEFORE routing Ch 1 (placement-only duplication)!
    ghost_tab.reset_ghost_state()
    dup_a = ghost_tab.duplicate_tab_suggestion(selected_refs=["R11"], board=ba)
    assert dup_a["ok"] is True
    assert dup_a["stage"] == "previewed"
    assert dup_a["kind"] == "channel_replication"
    assert dup_a["cursor_attach"] is True
    assert set(dup_a["parts"]) == {"U12", "R12", "Q12"}

    # Board B: Tier-2 structural isomorphism (3 bucks with different tuning R values & SI cap strings)
    bb_b = _MockBoard(width_mm=120.0, height_mm=90.0)
    tuning = [
        (1, 30.0, 25.0, "33k 1%", "0.1uF 50V X7R", "OUT_3V3"),
        (2, 145.0, 25.0, "51k", "100nF", "OUT_5V0"),
        (3, 145.0, 50.0, "120K", "100n", "OUT_12V"),
    ]
    for idx, x0, y0, rval, cval, onet in tuning:
        ic, ic_bb = _make_fp(f"U{idx}", "TPS54302", x0, y0, [("1", -1.5, -1.0, "+24V"), ("2", -1.5, 1.0, "GND"), ("3", 1.5, -1.0, f"SW_{idx}"), ("4", 1.5, 1.0, f"FB_{idx}")], w_mm=4.0, h_mm=4.0)
        ind, ind_bb = _make_fp(f"L{idx}", "10uH", x0 + 6.0, y0 - 1.0, [("1", -1.5, 0.0, f"SW_{idx}"), ("2", 1.5, 0.0, onet)], w_mm=4.0, h_mm=4.0)
        rfb, rfb_bb = _make_fp(f"R{idx}", rval, x0 + 6.0, y0 + 3.0, [("1", -0.8, 0.0, f"FB_{idx}"), ("2", 0.8, 0.0, onet)], w_mm=2.0, h_mm=1.2)
        cb, cb_bb = _make_fp(f"C{idx}", cval, x0 - 4.0, y0, [("1", 0.8, 0.0, f"FB_{idx}"), ("2", -0.8, 0.0, "GND")], w_mm=2.0, h_mm=1.2)
        for fp, bb in ((ic, ic_bb), (ind, ind_bb), (rfb, rfb_bb), (cb, cb_bb)):
            bb_b.add_fp(fp, bb)

    snap_b = ghost_tab._extract_board_snapshot(bb_b)
    groups_b = ghost_tab._detect_repeated_channel_groups_fast(snap_b)
    assert len(groups_b) == 1, f"Expected Tier-2 structural match across 3 differently-tuned bucks, got {groups_b}"
    assert len(groups_b[0]) == 3


def test_channel_stamp_and_chain_magnetic_snap_affine_copper_flip_and_cancel() -> None:
    """End-to-end Stamp-and-Chain UX:
    1) Space+D on any part in Ch 1 loads Ch 2 onto cursor with magnetic snap_anchors for locked J2 (rotated 180°).
    2) Left-Click/Enter stamps Ch 2, clones Ch 1's copper rotated 180° onto Ch 2's nets, and auto-chains Ch 3 onto cursor.
    3) Esc while carrying Ch 3 reverts ONLY Ch 3 (leaving stamped Ch 2 + its cloned copper untouched!).
    4) Re-triggering duplicate and stamping Ch 3 flipped onto B.Cu clones Ch 3's tracks onto B.Cu & completes chain."""
    board = _MockBoard(width_mm=100.0, height_mm=80.0)

    # Channel 1 (placed & routed on F.Cu, left edge x=15, y=20)
    j1, j1_bb = _make_fp("J1", "PUMP_1", 15.0, 20.0, [("1", 1.5, -1.0, "+12V"), ("2", 1.5, 1.0, "DRN_1")], w_mm=4.0, h_mm=5.0, locked=True)
    q1, q1_bb = _make_fp("Q1", "NMOS", 23.0, 20.0, [("1", -1.2, -0.8, "GATE_1"), ("2", -1.2, 0.8, "DRN_1"), ("3", 1.2, 0.0, "GND")], w_mm=3.0, h_mm=3.0)
    r1, r1_bb = _make_fp("R1", "10k", 23.0, 14.0, [("1", 0.0, 0.8, "GATE_1"), ("2", 0.0, -0.8, "GND")], w_mm=1.6, h_mm=2.2)

    # Channel 2 (J2 locked on right edge x=85, y=20, rotated 180°; Q2/R2 off-board!)
    j2, j2_bb = _make_fp("J2", "PUMP_2", 85.0, 20.0, [("1", -1.5, 1.0, "+12V"), ("2", -1.5, -1.0, "DRN_2")], w_mm=4.0, h_mm=5.0, rot_deg=180.0, locked=True)
    q2, q2_bb = _make_fp("Q2", "NMOS", 130.0, 20.0, [("1", -1.2, -0.8, "GATE_2"), ("2", -1.2, 0.8, "DRN_2"), ("3", 1.2, 0.0, "GND")], w_mm=3.0, h_mm=3.0)
    r2, r2_bb = _make_fp("R2", "10k", 136.0, 20.0, [("1", 0.0, 0.8, "GATE_2"), ("2", 0.0, -0.8, "GND")], w_mm=1.6, h_mm=2.2)

    # Channel 3 (completely off-board)
    j3, j3_bb = _make_fp("J3", "PUMP_3", 130.0, 45.0, [("1", 1.5, -1.0, "+12V"), ("2", 1.5, 1.0, "DRN_3")], w_mm=4.0, h_mm=5.0)
    q3, q3_bb = _make_fp("Q3", "NMOS", 138.0, 45.0, [("1", -1.2, -0.8, "GATE_3"), ("2", -1.2, 0.8, "DRN_3"), ("3", 1.2, 0.0, "GND")], w_mm=3.0, h_mm=3.0)
    r3, r3_bb = _make_fp("R3", "10k", 144.0, 45.0, [("1", 0.0, 0.8, "GATE_3"), ("2", 0.0, -0.8, "GND")], w_mm=1.6, h_mm=2.2)

    for fp, bb in ((j1, j1_bb), (q1, q1_bb), (r1, r1_bb), (j2, j2_bb), (q2, q2_bb), (r2, r2_bb), (j3, j3_bb), (q3, q3_bb), (r3, r3_bb)):
        board.add_fp(fp, bb)

    # Route Channel 1 internal nets on F.Cu
    board.add_track(_make_track(16.5, 21.0, 21.8, 20.8, "DRN_1", width_mm=0.4))
    board.add_track(_make_track(21.8, 19.2, 23.0, 14.8, "GATE_1", width_mm=0.25))

    ghost_tab.reset_ghost_state()
    # 1) Trigger Duplicate by clicking just Q1 inside Channel 1
    dup1 = ghost_tab.duplicate_tab_suggestion(selected_refs=["Q1"], board=board)
    assert dup1["ok"] is True
    assert dup1["stage"] == "previewed"
    assert dup1["cursor_attach"] is True
    # J2 is locked on-board -> J2 stays pinned and appears in snap_anchors!
    assert any(sa["ref"] == "J2" and abs(sa["delta_rot_deg"] - 180.0) < 1.0 for sa in dup1.get("snap_anchors") or [])
    assert "J2" not in dup1["parts"]
    assert set(dup1["parts"]) == {"Q2", "R2"}
    # Previewed Q2 should sit 8 mm West of J2 (since J2 is rotated 180°!)
    assert abs(to_mm(q2.position.x) - 77.0) < 0.2
    assert abs(to_mm(r2.position.y) - 26.0) < 0.2

    # 2) Stamp Ch 2 -> clones rotated copper onto DRN_2 & GATE_2 AND auto-chains Ch 3 onto cursor!
    st1 = ghost_tab.commit_tab_preview(suggestion_id=dup1["suggestion_id"], board=board)
    assert st1["ok"] is True
    assert st1["action"] == "stamp_and_chain"
    assert st1["stage"] == "previewed"
    assert st1["cursor_attach"] is True
    assert st1["tracks_created"] == 2
    assert {"DRN_2", "GATE_2"}.issubset(set(st1["routed_nets"]))
    # Verify cloned DRN_2 track was rotated 180° to sit on right side (x ~ 78..84, y ~ 19)
    drn2_tracks = [t for t in board.get_tracks() if t.net.name == "DRN_2"]
    assert len(drn2_tracks) == 1
    assert 76.0 <= to_mm(drn2_tracks[0].start.x) <= 85.0
    assert set(st1["parts"]) == {"J3", "Q3", "R3"}

    # 3) Press Esc while carrying Ch 3 -> reverts ONLY Ch 3 back off-board, Ch 2 stays stamped & routed!
    canc = ghost_tab.dismiss_ghost_suggestion(suggestion_id=st1["suggestion_id"], board=board)
    assert canc["ok"] is True
    assert to_mm(j3.position.x) > 100.0  # Ch 3 reverted off-board
    assert abs(to_mm(q2.position.x) - 77.0) < 0.2  # Ch 2 untouched!
    assert len([t for t in board.get_tracks() if t.net.name == "DRN_2"]) == 1

    # 4) Re-trigger Duplicate -> loads Ch 3; stamp Ch 3 flipped onto B.Cu (`F` key mirror)!
    dup3 = ghost_tab.duplicate_tab_suggestion(selected_refs=["J1"], board=board)
    assert set(dup3["parts"]) == {"J3", "Q3", "R3"}
    flipped_poses = [
        {"ref": "J3", "x_mm": 50.0, "y_mm": 55.0, "rotation_deg": 180.0, "layer": "B.Cu"},
        {"ref": "Q3", "x_mm": 42.0, "y_mm": 55.0, "rotation_deg": 180.0, "layer": "B.Cu"},
        {"ref": "R3", "x_mm": 42.0, "y_mm": 49.0, "rotation_deg": 180.0, "layer": "B.Cu"},
    ]
    st2 = ghost_tab.commit_tab_preview(suggestion_id=dup3["suggestion_id"], board=board, final_poses=flipped_poses)
    assert st2["ok"] is True
    assert st2["action"] == "stamp_complete"
    assert st2["stage"] == "done"
    assert st2["remaining_channels"] == 0
    assert st2["tracks_created"] == 2
    drn3_tracks = [t for t in board.get_tracks() if t.net.name == "DRN_3"]
    assert len(drn3_tracks) == 1
    assert int(drn3_tracks[0].layer) == int(BoardLayer.BL_B_Cu)
    assert int(q3.layer) == int(BoardLayer.BL_B_Cu)


def test_persistent_caches_atomic_route_swap_and_respectful_reroute(tmp_path, monkeypatch) -> None:
    """1) Fixed 3 deterministic placement candidates + cached Smart Placement persist across Esc (zero rerolling).
    2) Atomic Route Swap keeps the old preview visible while Smart Route's LLM runs (never blanks canvas).
    3) Smart Route is cached per unchanged cluster (2nd call hits cache with 0 LLM calls).
    4) Rerouting an already-routed cluster (`cluster_reroute`) cleanly deletes old internal traces (no double tracks)
       and restores the original hand-drawn traces losslessly on Esc."""
    from tools import smart_tab

    monkeypatch.setenv("KICAD_PILOT_DATA_DIR", str(tmp_path))

    # --- Part 1: Fixed 3 deterministic + cached Smart placement ---
    b_place = _build_ldo_board()
    ghost_tab.reset_ghost_state()
    p1 = ghost_tab.predict_ghost_suggestion(selected_refs=["U2"], board=b_place, draw_overlay=False)
    assert p1["candidate_count"] == 3
    sid1 = p1["suggestion_id"]
    cands_before = [dict(c) for c in ghost_tab._ACTIVE_GHOST[sid1]["candidates"]]
    ghost_tab.dismiss_ghost_suggestion(suggestion_id=sid1, board=b_place)

    # Second prediction on unchanged board must return the exact same 3 candidates (no dice rolling!)
    p2 = ghost_tab.predict_ghost_suggestion(selected_refs=["U2"], board=b_place, draw_overlay=False, ignore_dismissals=True)
    cands_after = ghost_tab._ACTIVE_GHOST[p2["suggestion_id"]]["candidates"]
    assert len(cands_after) == 3
    assert [c["moves"] for c in cands_after] == [c["moves"] for c in cands_before]

    llm_place_calls = 0

    def _fake_llm_place(prompt, **kwargs):
        nonlocal llm_place_calls
        llm_place_calls += 1
        return {"moves": [{"ref": "C5", "x_mm": 43.0, "y_mm": 35.0, "rotation_deg": 0.0}]}, "mock_llm"

    monkeypatch.setattr(smart_tab, "_call_fast_llm_json", _fake_llm_place)
    sp1 = smart_tab.smart_preview_tab_suggestion(selected_refs=["U2"], board=b_place, data_dir=tmp_path)
    assert sp1["ok"] is True
    assert sp1["mode"] == "smart_llm"
    assert llm_place_calls == 1
    ghost_tab.dismiss_ghost_suggestion(suggestion_id=sp1["suggestion_id"], board=b_place)

    # Re-trigger Smart Place on unchanged U2 -> served from persistent cache (0 extra LLM calls!)
    sp2 = smart_tab.smart_preview_tab_suggestion(selected_refs=["U2"], board=b_place, data_dir=tmp_path)
    assert sp2["ok"] is True
    assert sp2["mode"] == "smart_llm_cached"
    assert llm_place_calls == 1
    ghost_tab.dismiss_ghost_suggestion(suggestion_id=sp2["suggestion_id"], board=b_place)

    # --- Part 2 & 3: Atomic Route Swap + Persistent Smart Route cache + Respectful Reroute ---
    b_rt = _MockBoard(width_mm=100.0, height_mm=80.0)
    u1, u1_bb = _make_fp("U1", "MCU", 30.0, 40.0, [("1", 2.0, 0.0, "SIG_1")], w_mm=4.0, h_mm=4.0, locked=True)
    r1, r1_bb = _make_fp("R1", "10k", 40.0, 40.0, [("1", -1.0, 0.0, "SIG_1"), ("2", 1.0, 0.0, "GND")], w_mm=2.0, h_mm=1.2)
    b_rt.add_fp(u1, u1_bb)
    b_rt.add_fp(r1, r1_bb)

    def _fake_det_route(sugg, b, b_exp, *, mode_params=None):
        # Planar draws y=40.0; Direct draws y=39.0
        y_line = 40.0 if (mode_params and mode_params.get("via_cost", 0) >= 600) else 39.0
        b.create_items([_make_track(32.0, y_line, 39.0, y_line, "SIG_1")])
        return {"routed_nets": ["SIG_1"], "failed_nets": [], "tracks_created": 1, "vias_created": 0}

    llm_route_calls = 0
    saw_old_preview_during_llm = False

    def _fake_llm_route(prompt, **kwargs):
        nonlocal llm_route_calls, saw_old_preview_during_llm
        llm_route_calls += 1
        # Verify the old `planar` preview track is STILL visible on screen while the LLM is thinking!
        if any(t.net.name == "SIG_1" for t in b_rt.get_tracks()):
            saw_old_preview_during_llm = True
        return {
            "manual_traces": [
                {"net": "SIG_1", "layer": "F.Cu", "width_mm": 0.25, "points": [[32.0, 40.0], [35.5, 42.0], [39.0, 40.0]]}
            ],
            "autoroute_order": ["SIG_1"],
        }, "mock_llm"

    monkeypatch.setattr(ghost_tab, "_route_local_nets_detailed", _fake_det_route)
    monkeypatch.setattr(smart_tab, "_call_fast_llm_json", _fake_llm_route)

    ghost_tab.reset_ghost_state()
    r_p1 = ghost_tab.preview_route_candidate(selected_refs=["U1"], mode_id="planar", board=b_rt, data_dir=tmp_path)
    assert r_p1["ok"] is True
    assert len(b_rt.get_tracks()) == 1
    # Previewed tracks MUST be selected/highlighted in KiCad (just like clicking a chat diff!)
    sel_now = b_rt.get_selection()
    assert len(sel_now) == 1 and sel_now[0].net.name == "SIG_1"

    # Switch to Smart Route -> old preview stays visible during LLM, then atomically swaps to Smart's 2 segments!
    r_sm1 = ghost_tab.preview_route_candidate(selected_refs=["U1"], suggestion_id=r_p1["suggestion_id"], mode_id="smart", board=b_rt, data_dir=tmp_path)
    assert r_sm1["ok"] is True
    assert saw_old_preview_during_llm is True, "Old preview was wiped before Smart Route finished loading!"
    assert llm_route_calls == 1
    assert len(b_rt.get_tracks()) == 2  # 2 segments from Smart Route, 0 stale planar tracks left behind!
    assert len(b_rt.get_selection()) == 2  # Both previewed Smart Route segments highlighted!

    # Cycle 4 more times via cycle_tab_candidate (even with empty footprint selection because tracks are highlighted!)
    # and verify deterministic wrap: 0 (planar) -> 1 (direct) -> 2 (aggressive) -> 3 (smart) with 0 extra LLM calls!
    wrap_modes = []
    cur_sid = r_sm1["suggestion_id"]
    for _ in range(4):
        cw = ghost_tab.cycle_tab_candidate(suggestion_id=cur_sid, selected_refs=[], board=b_rt, data_dir=tmp_path)
        wrap_modes.append(cw["candidate_mode"])
    assert wrap_modes == ["planar", "direct", "aggressive", "smart"], f"Broken wrap order: {wrap_modes}"
    assert llm_route_calls == 1  # Smart served from persistent cache on wrap!

    # Press Esc, then request Smart Route again on unchanged U1 -> instant persistent cache hit (0 LLM calls)!
    ghost_tab.dismiss_ghost_suggestion(suggestion_id=r_sm1["suggestion_id"], board=b_rt)
    assert len(b_rt.get_tracks()) == 0
    r_sm2 = ghost_tab.preview_route_candidate(selected_refs=["U1"], mode_id="smart", board=b_rt, data_dir=tmp_path)
    assert r_sm2["ok"] is True
    assert llm_route_calls == 1, "Smart Route should have been served from persistent cache!"
    assert len(b_rt.get_tracks()) == 2

    # Commit Smart Route so U1/R1 is now 100% routed (2 tracks on board) & track highlight settles back to anchor U1
    cm = ghost_tab.commit_tab_preview(suggestion_id=r_sm2["suggestion_id"], board=b_rt, data_dir=tmp_path)
    assert cm["ok"] is True
    assert len(b_rt.get_tracks()) == 2
    assert [f.reference_field.text.value for f in b_rt.get_selection()] == ["U1"]

    # Explicitly press Shift+Tab on already-routed U1 -> respectful reroute rips old 2 tracks, previews 1 clean new track,
    # and Esc restores the original 2 committed tracks losslessly!
    ghost_tab._PERSISTENT_ROUTE_CACHE.clear()
    rr = ghost_tab.preview_route_candidate(selected_refs=["U1"], mode_id="planar", board=b_rt, data_dir=tmp_path)
    assert rr["ok"] is True
    assert rr["kind"] == "cluster_reroute"
    assert rr["ripped_stubs"] == 2
    assert len(b_rt.get_tracks()) == 1  # old tracks deleted, zero double traces!

    ghost_tab.dismiss_ghost_suggestion(suggestion_id=rr["suggestion_id"], board=b_rt)
    assert len(b_rt.get_tracks()) == 2  # original drawn traces restored intact!


def test_board_route_prewarmer_warms_dirty_skips_warm_and_cancels(tmp_path, monkeypatch):
    """Board-wide event-driven dirty-cluster pre-warmer populates _PERSISTENT_ROUTE_CACHE, skips warm clusters, and cancels cleanly."""
    import threading
    import time as _time
    import tools.autoroute as autoroute_mod

    b = _MockBoard(width_mm=100.0, height_mm=80.0)
    u1, u1_bb = _make_fp("U1", "MCU", 30.0, 40.0, [("1", 2.0, 0.0, "SIG_1"), ("2", -2.0, 0.0, "GND")], w_mm=4.0, h_mm=4.0, locked=True)
    r1, r1_bb = _make_fp("R1", "10k", 40.0, 40.0, [("1", -1.0, 0.0, "SIG_1"), ("2", 1.0, 0.0, "GND")], w_mm=2.0, h_mm=1.2)
    b.add_fp(u1, u1_bb)
    b.add_fp(r1, r1_bb)
    b.get_as_string = lambda: "(kicad_pcb (version 20241229))"  # type: ignore[attr-defined]

    ghost_tab.reset_ghost_state()
    ghost_tab._PERSISTENT_ROUTE_CACHE.clear()

    calls: list[dict] = []
    done_ev = threading.Event()

    def _fake_route_via_session(snap_path, net_names, **kwargs):
        calls.append({"nets": list(net_names), "via_cost": kwargs.get("via_cost"), "layers": kwargs.get("layers")})
        if len(calls) >= 3:
            done_ev.set()
        return {
            "ok": True,
            "routed": list(net_names),
            "failed": [],
            "segments": [
                {"net": net_names[0], "layer": "F.Cu", "width_mm": 0.25, "start_mm": [32.0, 40.0], "end_mm": [39.0, 40.0]}
            ],
            "vias": [],
        }

    monkeypatch.setattr(autoroute_mod, "route_nets_via_session", _fake_route_via_session)

    started = ghost_tab.start_board_route_prewarmer(board=b, focus_refs=["U1"], data_dir=tmp_path, min_interval_s=0.0)
    assert started is True
    assert done_ev.wait(timeout=3.0), f"Pre-warmer did not finish 3 modes (got {len(calls)} calls)"
    # Give worker a moment to finish storing the 3rd cache entry
    deadline = _time.monotonic() + 1.0
    while _time.monotonic() < deadline:
        rkey = ghost_tab._route_cache_key(b, {"U1", "R1"}, ["SIG_1"])
        if len(ghost_tab._PERSISTENT_ROUTE_CACHE.get(rkey) or {}) >= 3:
            break
        _time.sleep(0.01)

    rkey = ghost_tab._route_cache_key(b, {"U1", "R1"}, ["SIG_1"])
    warm_bucket = ghost_tab._PERSISTENT_ROUTE_CACHE.get(rkey) or {}
    assert set(warm_bucket.keys()) >= {"planar", "direct", "aggressive"}
    assert len(calls) == 3

    # Second trigger on unchanged board skips all warm clusters -> returns False with 0 extra calls!
    started2 = ghost_tab.start_board_route_prewarmer(board=b, focus_refs=["U1"], data_dir=tmp_path, min_interval_s=0.0)
    assert started2 is False
    assert len(calls) == 3

    # Generation bump cancels an in-flight pre-warmer immediately after the current call
    ghost_tab._PERSISTENT_ROUTE_CACHE.clear()
    cancel_calls = {"n": 0}
    first_entered = threading.Event()
    release_first = threading.Event()

    def _slow_route(snap_path, net_names, **kwargs):
        cancel_calls["n"] += 1
        first_entered.set()
        release_first.wait(timeout=2.0)
        return {"ok": True, "routed": list(net_names), "failed": [], "segments": [], "vias": []}

    monkeypatch.setattr(autoroute_mod, "route_nets_via_session", _slow_route)
    assert ghost_tab.start_board_route_prewarmer(board=b, focus_refs=["U1"], data_dir=tmp_path, min_interval_s=0.0) is True
    assert first_entered.wait(timeout=2.0)
    ghost_tab.cancel_board_route_prewarmer()
    release_first.set()
    _time.sleep(0.15)
    assert cancel_calls["n"] == 1, f"Cancelled pre-warmer should stop after 1 call, got {cancel_calls['n']}"


def test_autoroute_pcb_data_cache_shares_parse_across_profiles(tmp_path, monkeypatch):
    """Creating two RouterSessions with different layers/clearances parses the .kicad_pcb file ONCE and isolates mutable lists."""
    import sys
    import types
    import tools.autoroute as autoroute_mod

    pcb_file = tmp_path / "board.kicad_pcb"
    pcb_file.write_text("(kicad_pcb (version 20241229))", encoding="utf-8")
    autoroute_mod.reset_autoroute_caches()

    parse_calls = {"n": 0}
    init_calls: list[dict] = []

    class _FakePCBData:
        def __init__(self):
            self.segments = ["s0"]
            self.vias = ["v0"]

    class _FakeRouterSession:
        def __init__(self, pcb_data, **kwargs):
            self.pcb_data = pcb_data
            self.init_ms = 5.0
            init_calls.append(kwargs)

        @classmethod
        def from_pcb_data(cls, pcb_data, **kwargs):
            return cls(pcb_data, **kwargs)

        @classmethod
        def from_pcb_file(cls, path, **kwargs):
            raise AssertionError("Should use cached from_pcb_data instead of from_pcb_file")

    fake_parser = types.SimpleNamespace(
        parse_kicad_pcb=lambda p: (parse_calls.__setitem__("n", parse_calls["n"] + 1) or _FakePCBData())
    )
    fake_rs = types.SimpleNamespace(RouterSession=_FakeRouterSession)
    monkeypatch.setitem(sys.modules, "kicad_parser", fake_parser)
    monkeypatch.setitem(sys.modules, "router_session", fake_rs)

    s1, hit1 = autoroute_mod._get_or_create_router_session(pcb_file, layers=["F.Cu"], clearance_mm=0.2, reuse_session=True)
    s2, hit2 = autoroute_mod._get_or_create_router_session(pcb_file, layers=["F.Cu", "B.Cu"], clearance_mm=0.12, reuse_session=True)
    s3, hit3 = autoroute_mod._get_or_create_router_session(pcb_file, layers=["F.Cu"], clearance_mm=0.2, reuse_session=True)

    assert hit1 is False and hit2 is False and hit3 is True
    assert s3 is s1
    assert parse_calls["n"] == 1, f"Expected exactly 1 parse_kicad_pcb across 2 profiles, got {parse_calls['n']}"
    # Verify isolated mutable segment/via lists across cloned PCBData
    s1.pcb_data.segments.append("s_mut")
    assert s2.pcb_data.segments == ["s0"]
    autoroute_mod.reset_autoroute_caches()

