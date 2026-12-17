"""Sub-second (<300ms) predictive Ghost Tab Passive & Channel Autocomplete engine.

Provides Cursor-Tab-style deterministic layout & routing predictions on the live KiCad board
with zero LLM calls:
- Detector A (`channel_replication`): Detects when the selected footprint(s) belong to a placed &
  routed multi-channel subcircuit while >= 1 isomorphic sibling channel is off-board or unrouted,
  proposing stacked collision-free sibling placements + preview copper inside Edge.Cuts.
- Detector B (`passive_autocomplete`): Detects when a selected anchor IC/regulator/connector
  (`U*`, `J*`, `VR*`, `PS*`, `IC*`) has off-board, far (>6 mm), or backtracked 2/3-pin passives
  (`C*`, `R*`, `D*`, `L*`, `FB*`), snapping & orienting them via `solve_cluster_layout` with
  direct Manhattan preview wires.
- Non-destructive `Eco1.User` ghost overlay (`[KP-GHOST]` tagged graphics) with atomic
  Accept (`Tab`) and Dismiss (`Esc`) lifecycle.
"""

from __future__ import annotations

from collections import defaultdict
import json
import math
import os
import re
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterable

from kipy.board_types import (
    BoardLayer,
    BoardRectangle,
    BoardSegment,
    BoardText,
    FootprintInstance,
    ZoneType,
)
from kipy.geometry import Angle, Vector2
from kipy.util.units import from_mm, to_mm

from tools.cluster_optimizer import (
    _boxes_overlap,
    is_gnd_net,
    is_power_net,
    is_test_point,
    rotate_offset_kicad,
    solve_cluster_layout,
)
from tools.ipc_client import connect, fp_by_ref, live_commit

GHOST_TAG_PREFIX = "[KP-GHOST]"
GHOST_OVERLAY_LAYER = "Eco1.User"

_MAX_ACTIVE_GHOSTS = 16
_ACTIVE_GHOST: dict[str, dict[str, Any]] = {}
_DISMISSED_KEYS: set[str] = set()
_DISMISSED_SELECTION: tuple[str, ...] | None = None
_GHOST_ITEM_IDS: set[str] = set()
_GHOST_ITEMS_BY_BOARD: dict[int, list[Any]] = {}
_GHOST_SHAPE_SIGS_BY_BOARD: dict[int, set[tuple[str, int, int, int, int]]] = {}
# Last-seen footprint poses per board key for Elastic Move ("Drag + Tab to Heal")
_LAST_KNOWN_FP_POSES: dict[str, dict[str, tuple[float, float, float]]] = {}
# Persistent per-component candidate caches (keyed by unchanged cluster+obstacle pose fingerprint)
# so Tab / Shift+Tab / Space+Tab NEVER reroll the dice or re-run Smart Route on an unchanged part!
_MAX_PERSISTENT_CACHE = 64
_PERSISTENT_PLACEMENT_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_PERSISTENT_ROUTE_CACHE: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}
# Singleton generation-guarded event-driven board-wide dirty-cluster route pre-warmer
_BOARD_PREWARM_LOCK = threading.Lock()
_BOARD_PREWARM_GEN: int = 0
_BOARD_PREWARM_LAST_TS: float = 0.0

_OVERLAY_LAYER_MAP: dict[str, int] = {
    "eco1.user": int(BoardLayer.BL_Eco1_User),
    "eco2.user": int(BoardLayer.BL_Eco2_User),
    "user.drawings": int(BoardLayer.BL_Dwgs_User),
    "dwgs.user": int(BoardLayer.BL_Dwgs_User),
    "user.comments": int(BoardLayer.BL_Cmts_User),
    "cmts.user": int(BoardLayer.BL_Cmts_User),
}

_ANCHOR_REF_RE = re.compile(r"^(U|J|VR|PS|IC)(?:\d+|[_\-].*)?$", re.IGNORECASE)
_PASSIVE_REF_RE = re.compile(r"^(C|R|D|L|FB|F|Q|Y|SW|RN)(?:\d+|[_\-].*)?$", re.IGNORECASE)
_PROTECTION_DIODE_VAL_RE = re.compile(
    r"(tvs|esd|smbj|smaj|smcj|pesd|usblc|prtr|tpd|sp\d|zener|clamp|\d+(\.\d+)?\s*v\b)",
    re.IGNORECASE,
)
_SYMMETRIC_2PIN_RE = re.compile(r"^(R|C|L|FB|F)\d+", re.IGNORECASE)
_MECH_REF_RE = re.compile(r"^(H|MH|FID|TP|NT)\d*", re.IGNORECASE)
_GLOBAL_POWER_RE = re.compile(
    r"^([+\-]?\d+(\.\d+)?v.*|vcc.*|vdd.*|vbat.*|vbus.*|vin.*|vout.*|"
    r"gnd.*|agnd.*|dgnd.*|pgnd.*|gnda.*|gndd.*|vss.*|earth.*|3v3.*|5v.*|12v.*|24v.*)$",
    re.IGNORECASE,
)
_SHARED_BUS_RAIL_RE = re.compile(
    r"(^|[/_\-])("
    r"sda|scl|i2c[_\-]?(?:sda|scl)|sck|sclk|mosi|miso|spi[_\-]?(?:clk|sck|mosi|miso)|"
    r"can[_\-]?[hl]|rs485[_\-]?[ab]|swdio|swclk|nrst|nreset|reset|rst|"
    r"vref|avdd|dvdd|pvdd|pvin|vmot|vmotor|vdrv|vgate|vreg|shield|earth|sync|mclk|bclk|lrclk"
    r")([_\-]?\d*)?$",
    re.IGNORECASE,
)


def _is_shared_bus_or_rail_net(net: str) -> bool:
    """Return True for global power rails AND common shared board buses (I2C/SPI/CAN/VREF/RESET)."""
    n = (net or "").strip()
    if not n:
        return False
    # Strip optional leading KiCad hierarchical sheet prefix for base-name check
    base = n.rsplit("/", 1)[-1]
    if _is_global_power_net(n) or _is_global_power_net(base):
        return True
    return bool(_SHARED_BUS_RAIL_RE.search(n) or _SHARED_BUS_RAIL_RE.search(base))


def reset_ghost_state() -> None:
    """Clear all in-memory ghost suggestion, dismissal, persistent caches, and overlay tracking state."""
    global _DISMISSED_SELECTION, _BOARD_PREWARM_GEN
    _ACTIVE_GHOST.clear()
    _DISMISSED_KEYS.clear()
    _DISMISSED_SELECTION = None
    _GHOST_ITEM_IDS.clear()
    _GHOST_ITEMS_BY_BOARD.clear()
    _GHOST_SHAPE_SIGS_BY_BOARD.clear()
    _LAST_KNOWN_FP_POSES.clear()
    _PERSISTENT_PLACEMENT_CACHE.clear()
    _PERSISTENT_ROUTE_CACHE.clear()
    with _BOARD_PREWARM_LOCK:
        _BOARD_PREWARM_GEN += 1


def _placement_cache_key(
    snap: dict[str, Any],
    anchor_ref: str,
    parts_list: list[str],
) -> tuple[Any, ...]:
    """Pose fingerprint for persistent per-component placement candidate caching."""
    fp_meta = snap["fp_meta"]
    am = fp_meta.get(anchor_ref) or {}
    ax, ay = float(am.get("x_mm", 0.0)), float(am.get("y_mm", 0.0))
    arot = round(float(am.get("rotation_deg", 0.0)) % 360.0, 1)
    alayer = str(am.get("layer") or "F.Cu")
    board = snap.get("board")
    bkey = str(getattr(board, "name", "") or id(board))
    parts_set = set(parts_list) | {anchor_ref}
    nearby_obs = tuple(
        sorted(
            (r, round(m["x_mm"], 1), round(m["y_mm"], 1), round(m["rotation_deg"] % 360.0, 0), m["layer"])
            for r, m in fp_meta.items()
            if r not in parts_set
            and not m["is_offboard"]
            and abs(m["x_mm"] - ax) <= 24.0
            and abs(m["y_mm"] - ay) <= 24.0
        )
    )
    return (bkey, anchor_ref, tuple(sorted(parts_list)), round(ax, 1), round(ay, 1), arot, alayer, nearby_obs)


def _route_cache_key(
    board: Any,
    cluster_refs: Iterable[str],
    local_nets: Iterable[str],
) -> tuple[Any, ...]:
    """Pose fingerprint for persistent per-component route & Smart Route caching."""
    bkey = str(getattr(board, "name", "") or id(board))
    crefs = tuple(sorted({str(r) for r in cluster_refs if str(r).strip()}))
    lnets = tuple(sorted({str(n) for n in local_nets if str(n).strip()}))
    by_ref = fp_by_ref(board)
    c_poses: list[tuple[str, float, float, float, int]] = []
    xs: list[float] = []
    ys: list[float] = []
    for r in crefs:
        fp = by_ref.get(r)
        if fp is None:
            continue
        x = round(float(to_mm(fp.position.x)), 1)
        y = round(float(to_mm(fp.position.y)), 1)
        rot = round(float(getattr(getattr(fp, "orientation", None), "degrees", 0.0) or 0.0) % 360.0, 0)
        lyr = int(getattr(fp, "layer", BoardLayer.BL_F_Cu))
        c_poses.append((r, x, y, rot, lyr))
        xs.append(x)
        ys.append(y)
    if xs and ys:
        x0, x1 = min(xs) - 12.0, max(xs) + 12.0
        y0, y1 = min(ys) - 12.0, max(ys) + 12.0
    else:
        x0 = y0 = x1 = y1 = 0.0
    cref_set = set(crefs)
    obs_poses: list[tuple[str, float, float, float]] = []
    for r, fp in by_ref.items():
        if r in cref_set:
            continue
        x = round(float(to_mm(fp.position.x)), 1)
        y = round(float(to_mm(fp.position.y)), 1)
        if x0 <= x <= x1 and y0 <= y <= y1:
            rot = round(float(getattr(getattr(fp, "orientation", None), "degrees", 0.0) or 0.0) % 360.0, 0)
            obs_poses.append((r, x, y, rot))
    obs_poses.sort()
    return (bkey, crefs, lnets, tuple(c_poses), tuple(obs_poses))


def cache_smart_placement_candidate(
    pkey: tuple[Any, ...] | None,
    smart_cand: dict[str, Any],
) -> None:
    """Persist a validated Smart Placement candidate for an unchanged component."""
    if not pkey or not smart_cand or not smart_cand.get("moves"):
        return
    entry = _PERSISTENT_PLACEMENT_CACHE.setdefault(pkey, {"candidates": [], "smart_candidate": None})
    entry["smart_candidate"] = {
        "mode": "smart",
        "label": "Smart",
        "hint": str(smart_cand.get("hint") or "AI-optimized placement"),
        "moves": [dict(m) for m in smart_cand["moves"]],
        "routes": list(smart_cand.get("routes") or []),
    }
    while len(_PERSISTENT_PLACEMENT_CACHE) > _MAX_PERSISTENT_CACHE:
        _PERSISTENT_PLACEMENT_CACHE.pop(next(iter(_PERSISTENT_PLACEMENT_CACHE)), None)


def cache_route_candidate(
    rkey: tuple[Any, ...] | None,
    mode_id: str,
    route_data: dict[str, Any],
) -> None:
    """Persist a solved route candidate (Planar/Direct/Aggressive/Smart) for an unchanged cluster."""
    if not rkey or not mode_id or not route_data:
        return
    bucket = _PERSISTENT_ROUTE_CACHE.setdefault(rkey, {})
    bucket[mode_id] = {
        "mode": mode_id,
        "segments": [dict(s) for s in (route_data.get("segments") or [])],
        "vias": [dict(v) for v in (route_data.get("vias") or [])],
        "routed_nets": list(route_data.get("routed_nets") or []),
        "failed_nets": list(route_data.get("failed_nets") or []),
    }
    while len(_PERSISTENT_ROUTE_CACHE) > _MAX_PERSISTENT_CACHE:
        _PERSISTENT_ROUTE_CACHE.pop(next(iter(_PERSISTENT_ROUTE_CACHE)), None)


def get_cached_route_candidate(
    rkey: tuple[Any, ...] | None,
    mode_id: str,
) -> dict[str, Any] | None:
    if not rkey or not mode_id:
        return None
    bucket = _PERSISTENT_ROUTE_CACHE.get(rkey)
    if not bucket:
        return None
    return bucket.get(mode_id)


def _is_unconnected_net(net: str) -> bool:
    n = (net or "").strip()
    return (not n) or n.lower().startswith("unconnected-")


def _is_global_power_net(net: str) -> bool:
    n = (net or "").strip()
    if not n:
        return False
    return bool(_GLOBAL_POWER_RE.match(n))


def _ref_prefix(ref: str) -> str:
    return re.sub(r"\d+$", "", ref.strip()).upper()


def _ref_sort_key(ref: str) -> tuple[str, int, str]:
    m = re.match(r"^([A-Za-z_]+)(\d+)(.*)$", ref.strip())
    if m:
        return (m.group(1).upper(), int(m.group(2)), m.group(3))
    return (ref.strip().upper(), 0, "")


def _angle_diff_deg(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def _pt_seg_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 <= 1e-12:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _transform_bbox(
    bbox: tuple[float, float, float, float],
    orig_pos: tuple[float, float],
    orig_rot: float,
    new_pos: tuple[float, float],
    new_rot: float,
) -> tuple[float, float, float, float]:
    """Rotate & translate an axis-aligned footprint bbox from `(orig_pos, orig_rot)` to `(new_pos, new_rot)`."""
    ox, oy = orig_pos
    nx, ny = new_pos
    delta = (new_rot - orig_rot) % 360.0
    if abs(delta) < 1e-6:
        dx, dy = nx - ox, ny - oy
        return (bbox[0] + dx, bbox[1] + dy, bbox[2] + dx, bbox[3] + dy)
    corners = (
        (bbox[0] - ox, bbox[1] - oy),
        (bbox[2] - ox, bbox[1] - oy),
        (bbox[2] - ox, bbox[3] - oy),
        (bbox[0] - ox, bbox[3] - oy),
    )
    xs: list[float] = []
    ys: list[float] = []
    for cx, cy in corners:
        rx, ry = rotate_offset_kicad(cx, cy, delta)
        xs.append(nx + rx)
        ys.append(ny + ry)
    return (min(xs), min(ys), max(xs), max(ys))


def _transform_pads(
    pads: list[dict[str, Any]],
    orig_pos: tuple[float, float],
    orig_rot: float,
    new_pos: tuple[float, float],
    new_rot: float,
) -> list[dict[str, Any]]:
    ox, oy = orig_pos
    nx, ny = new_pos
    delta = (new_rot - orig_rot) % 360.0
    out: list[dict[str, Any]] = []
    for p in pads:
        rx, ry = rotate_offset_kicad(p["x_mm"] - ox, p["y_mm"] - oy, delta)
        q = dict(p)
        q["x_mm"] = nx + rx
        q["y_mm"] = ny + ry
        out.append(q)
    return out


def _is_inside_board(
    bbox: tuple[float, float, float, float],
    board_bbox: tuple[float, float, float, float] | None,
    margin_mm: float = 0.5,
) -> bool:
    if board_bbox is None:
        return True
    return (
        bbox[0] >= board_bbox[0] + margin_mm - 1e-6
        and bbox[1] >= board_bbox[1] + margin_mm - 1e-6
        and bbox[2] <= board_bbox[2] - margin_mm + 1e-6
        and bbox[3] <= board_bbox[3] - margin_mm + 1e-6
    )


def _point_inside_board(
    x: float,
    y: float,
    board_bbox: tuple[float, float, float, float] | None,
    tol_mm: float = 0.5,
) -> bool:
    if board_bbox is None:
        return True
    return (
        board_bbox[0] - tol_mm <= x <= board_bbox[2] + tol_mm
        and board_bbox[1] - tol_mm <= y <= board_bbox[3] + tol_mm
    )


def _pose_is_clear(
    cand_bb: tuple[float, float, float, float],
    sides: set[str],
    board_bbox: tuple[float, float, float, float] | None,
    obstacles: list[tuple[float, float, float, float, set[str]]],
    keepouts: list[dict[str, Any]],
    min_gap_mm: float = 0.35,
    edge_margin_mm: float = 0.5,
) -> bool:
    if not _is_inside_board(cand_bb, board_bbox, margin_mm=edge_margin_mm):
        return False
    for ko in keepouts:
        if not (ko["layers"] & sides):
            continue
        if _boxes_overlap(cand_bb, ko["bbox"], gap=0.05):
            return False
    for ox0, oy0, ox1, oy1, osides in obstacles:
        if not (osides & sides):
            continue
        if _boxes_overlap(cand_bb, (ox0, oy0, ox1, oy1), gap=min_gap_mm):
            return False
    return True


def _resolve_overlay_layer_id(board: Any, layer: str = GHOST_OVERLAY_LAYER) -> int:
    key = (layer or GHOST_OVERLAY_LAYER).strip().lower()
    if key in _OVERLAY_LAYER_MAP:
        return _OVERLAY_LAYER_MAP[key]
    try:
        lid = int(board.get_layer_by_name(layer))
        # Safety guard: NEVER allow ghost overlay graphics onto a copper layer!
        if lid not in (
            int(BoardLayer.BL_F_Cu),
            int(BoardLayer.BL_B_Cu),
            int(BoardLayer.BL_In1_Cu),
            int(BoardLayer.BL_In2_Cu),
            int(BoardLayer.BL_In3_Cu),
            int(BoardLayer.BL_In4_Cu),
        ):
            return lid
    except Exception:
        pass
    return int(BoardLayer.BL_Eco1_User)


def _make_dismissal_key(
    kind: str,
    refs: Iterable[str],
    anchor_xy: tuple[float, float],
) -> str:
    sorted_refs = ",".join(sorted({str(r) for r in refs if r}))
    return f"{kind}|{sorted_refs}|{round(float(anchor_xy[0]), 1):.1f},{round(float(anchor_xy[1]), 1):.1f}"


def _shape_signature(item: Any) -> tuple[str, int, int, int, int] | None:
    try:
        if isinstance(item, BoardRectangle):
            return (
                "rect",
                round(to_mm(item.top_left.x) * 100),
                round(to_mm(item.top_left.y) * 100),
                round(to_mm(item.bottom_right.x) * 100),
                round(to_mm(item.bottom_right.y) * 100),
            )
        if isinstance(item, BoardSegment):
            return (
                "seg",
                round(to_mm(item.start.x) * 100),
                round(to_mm(item.start.y) * 100),
                round(to_mm(item.end.x) * 100),
                round(to_mm(item.end.y) * 100),
            )
    except Exception:
        return None
    return None


def _item_uuid(item: Any) -> str:
    try:
        uid = getattr(getattr(item, "id", None), "value", "")
        return str(uid or "")
    except Exception:
        return ""


def _resolve_selected_refs(board: Any, selected_refs: list[str] | None) -> list[str]:
    if selected_refs is not None:
        return [str(r).strip() for r in selected_refs if str(r).strip()]
    refs: list[str] = []
    seen: set[str] = set()
    try:
        sel = board.get_selection() or []
    except Exception:
        sel = []
    for item in sel:
        ref = ""
        rf = getattr(item, "reference_field", None)
        if rf is not None:
            txt = getattr(rf, "text", None)
            ref = str(getattr(txt, "value", "") or "").strip()
        elif isinstance(item, str):
            ref = item.strip()
        if ref and ref not in seen:
            seen.add(ref)
            refs.append(ref)
    return refs


def _extract_board_snapshot(board: Any) -> dict[str, Any]:
    """Single-pass fast extraction of footprints, pads, tracks, keepouts, and Edge.Cuts bbox."""
    # 1) Edge.Cuts bounding box
    ex_xs: list[float] = []
    ex_ys: list[float] = []
    try:
        shapes = list(board.get_shapes() or [])
    except Exception:
        shapes = []
    for sh in shapes:
        try:
            if int(sh.layer) != int(BoardLayer.BL_Edge_Cuts):
                continue
            bb = board.get_item_bounding_box(sh)
            if bb is not None:
                ex_xs.extend([to_mm(bb.pos.x), to_mm(bb.pos.x + bb.size.x)])
                ex_ys.extend([to_mm(bb.pos.y), to_mm(bb.pos.y + bb.size.y)])
            elif hasattr(sh, "top_left") and hasattr(sh, "bottom_right"):
                ex_xs.extend([to_mm(sh.top_left.x), to_mm(sh.bottom_right.x)])
                ex_ys.extend([to_mm(sh.top_left.y), to_mm(sh.bottom_right.y)])
            elif hasattr(sh, "start") and hasattr(sh, "end"):
                ex_xs.extend([to_mm(sh.start.x), to_mm(sh.end.x)])
                ex_ys.extend([to_mm(sh.start.y), to_mm(sh.end.y)])
        except Exception:
            continue
    board_bbox: tuple[float, float, float, float] | None = None
    if ex_xs and ex_ys:
        min_x, max_x = min(ex_xs), max(ex_xs)
        min_y, max_y = min(ex_ys), max(ex_ys)
        if max_x - min_x > 1.0 and max_y - min_y > 1.0:
            board_bbox = (min_x, min_y, max_x, max_y)

    # 2) Keepout zones (rule areas)
    keepouts: list[dict[str, Any]] = []
    try:
        zones = list(board.get_zones() or [])
    except Exception:
        zones = []
    for z in zones:
        try:
            is_rule = False
            if hasattr(z, "type") and getattr(z, "type", None) == ZoneType.ZT_RULE_AREA:
                is_rule = True
            elif hasattr(z, "is_rule_area"):
                val = z.is_rule_area() if callable(z.is_rule_area) else z.is_rule_area
                is_rule = bool(val)
            if not is_rule:
                continue
            bb = board.get_item_bounding_box(z)
            if bb is None:
                continue
            zx0, zy0 = to_mm(bb.pos.x), to_mm(bb.pos.y)
            zw, zh = to_mm(bb.size.x), to_mm(bb.size.y)
            if zw <= 1e-4 or zh <= 1e-4:
                continue
            z_layers: set[str] = set()
            for lid in getattr(z, "layers", []) or []:
                if int(lid) == int(BoardLayer.BL_F_Cu):
                    z_layers.add("F.Cu")
                elif int(lid) == int(BoardLayer.BL_B_Cu):
                    z_layers.add("B.Cu")
            keepouts.append(
                {
                    "bbox": (zx0, zy0, zx0 + zw, zy0 + zh),
                    "layers": z_layers or {"F.Cu", "B.Cu"},
                }
            )
        except Exception:
            continue

    # 3) Footprints & pads
    try:
        footprints = list(board.get_footprints() or [])
    except Exception:
        footprints = []

    fp_meta: dict[str, dict[str, Any]] = {}
    net_to_refs: dict[str, set[str]] = defaultdict(set)

    for fp in footprints:
        rf = getattr(fp, "reference_field", None)
        ref = str(getattr(getattr(rf, "text", None), "value", "") or "").strip()
        if not ref:
            continue
        vf = getattr(fp, "value_field", None)
        val = str(getattr(getattr(vf, "text", None), "value", "") or "").strip()
        fp_name = ""
        try:
            fid = getattr(getattr(fp, "definition", None), "id", None)
            if fid is not None:
                fp_name = str(getattr(fid, "name", "") or fid).strip()
        except Exception:
            fp_name = ""
        fx = float(to_mm(fp.position.x))
        fy = float(to_mm(fp.position.y))
        rot = float(getattr(getattr(fp, "orientation", None), "degrees", 0.0) or 0.0) % 360.0
        fp_layer_id = int(getattr(fp, "layer", BoardLayer.BL_F_Cu))
        layer_name = "B.Cu" if fp_layer_id == int(BoardLayer.BL_B_Cu) else "F.Cu"
        locked = bool(getattr(fp, "locked", False))

        pads_out: list[dict[str, Any]] = []
        nets_set: set[str] = set()
        has_pth = False
        raw_pads = getattr(getattr(fp, "definition", None), "pads", None) or []
        for idx, p in enumerate(raw_pads):
            net_name = str(getattr(getattr(p, "net", None), "name", "") or "").strip()
            px = float(to_mm(p.position.x))
            py = float(to_mm(p.position.y))
            pnum = str(getattr(p, "number", str(idx + 1)) or str(idx + 1))
            pr = 0.45
            try:
                cl = p.padstack.copper_layers
                if cl:
                    pr = max(to_mm(cl[0].size.x), to_mm(cl[0].size.y)) * 0.5
            except Exception:
                pass
            is_pth = False
            try:
                pt_s = str(getattr(p, "pad_type", "") or "").upper()
                if "PTH" in pt_s or "NPTH" in pt_s:
                    is_pth = True
                elif getattr(getattr(p, "padstack", None), "drill", None) is not None:
                    if to_mm(p.padstack.drill.diameter.x) > 0.05:
                        is_pth = True
            except Exception:
                pass
            if is_pth:
                has_pth = True
            pads_out.append(
                {
                    "num": pnum,
                    "x_mm": px,
                    "y_mm": py,
                    "radius_mm": max(pr, 0.2),
                    "net": net_name,
                    "is_pth": is_pth,
                }
            )
            if not _is_unconnected_net(net_name):
                nets_set.add(net_name)
                net_to_refs[net_name].add(ref)

        bbox: tuple[float, float, float, float] | None = None
        try:
            bb = board.get_item_bounding_box(fp)
            if bb is not None:
                bx0, by0 = float(to_mm(bb.pos.x)), float(to_mm(bb.pos.y))
                bw, bh = float(to_mm(bb.size.x)), float(to_mm(bb.size.y))
                if bw > 0.05 and bh > 0.05:
                    bbox = (bx0, by0, bx0 + bw, by0 + bh)
        except Exception:
            bbox = None
        if bbox is None:
            if pads_out:
                px0 = min(p["x_mm"] - p["radius_mm"] for p in pads_out) - 0.25
                py0 = min(p["y_mm"] - p["radius_mm"] for p in pads_out) - 0.25
                px1 = max(p["x_mm"] + p["radius_mm"] for p in pads_out) + 0.25
                py1 = max(p["y_mm"] + p["radius_mm"] for p in pads_out) + 0.25
                bbox = (px0, py0, px1, py1)
            else:
                bbox = (fx - 1.0, fy - 0.6, fx + 1.0, fy + 0.6)

        sides = {"F.Cu", "B.Cu"} if has_pth else {layer_name}
        is_offboard = not _point_inside_board(fx, fy, board_bbox, tol_mm=0.5)
        fp_meta[ref] = {
            "ref": ref,
            "value": val,
            "fp_name": fp_name,
            "x_mm": fx,
            "y_mm": fy,
            "rotation_deg": rot,
            "layer": layer_name,
            "sides": sides,
            "locked": locked,
            "bbox": bbox,
            "bbox_w": round(bbox[2] - bbox[0], 3),
            "bbox_h": round(bbox[3] - bbox[1], 3),
            "pads": pads_out,
            "nets": nets_set,
            "is_offboard": is_offboard,
            "is_mech": bool(_MECH_REF_RE.match(ref)) or is_test_point(ref, val),
            "fp_obj": fp,
        }

    # 4) Tracks, vias & pad-touch index
    tracks_by_net: dict[str, list[dict[str, Any]]] = defaultdict(list)
    vias_by_net: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    vias_by_net_full: dict[str, list[dict[str, float]]] = defaultdict(list)
    try:
        tracks = list(board.get_tracks() or [])
    except Exception:
        tracks = []
    for tr in tracks:
        try:
            net_name = str(getattr(getattr(tr, "net", None), "name", "") or "").strip()
            if not net_name:
                continue
            sx, sy = float(to_mm(tr.start.x)), float(to_mm(tr.start.y))
            ex, ey = float(to_mm(tr.end.x)), float(to_mm(tr.end.y))
            width_mm = float(to_mm(tr.width)) if getattr(tr, "width", None) else 0.25
            lid = int(getattr(tr, "layer", BoardLayer.BL_F_Cu))
            if lid == int(BoardLayer.BL_B_Cu):
                lname = "B.Cu"
            elif lid == int(BoardLayer.BL_F_Cu):
                lname = "F.Cu"
            else:
                lname = f"L{lid}"
            tracks_by_net[net_name].append(
                {
                    "net": net_name,
                    "sx": sx,
                    "sy": sy,
                    "ex": ex,
                    "ey": ey,
                    "width_mm": round(max(width_mm, 0.15), 3),
                    "layer": lname,
                }
            )
        except Exception:
            continue

    try:
        vias = list(board.get_vias() or [])
    except Exception:
        vias = []
    for v in vias:
        try:
            net_name = str(getattr(getattr(v, "net", None), "name", "") or "").strip()
            if not net_name:
                continue
            vx, vy = float(to_mm(v.position.x)), float(to_mm(v.position.y))
            v_diam = float(to_mm(v.diameter)) if getattr(v, "diameter", None) else 0.7
            v_drill = float(to_mm(v.drill_diameter)) if getattr(v, "drill_diameter", None) else 0.3
            vd = v_diam * 0.5
            vias_by_net[net_name].append((vx, vy, max(vd, 0.25)))
            vias_by_net_full[net_name].append(
                {
                    "x_mm": vx,
                    "y_mm": vy,
                    "diameter_mm": round(max(v_diam, 0.45), 3),
                    "drill_mm": round(max(v_drill, 0.2), 3),
                }
            )
        except Exception:
            continue

    routed_pad_count: dict[str, int] = {}
    routed_nets_by_ref: dict[str, frozenset[str]] = {}
    for ref, m in fp_meta.items():
        touched = 0
        touched_nets: set[str] = set()
        fp_layer = m["layer"]
        for p in m["pads"]:
            net = p["net"]
            if not net or net not in tracks_by_net:
                continue
            px, py, pr = p["x_mm"], p["y_mm"], p["radius_mm"]
            is_pth = bool(p.get("is_pth", False))
            for tr in tracks_by_net[net]:
                if not is_pth and tr.get("layer") and tr["layer"] != fp_layer:
                    continue
                tol = pr + 0.15 + 0.5 * float(tr.get("width_mm") or 0.2)
                if _pt_seg_dist(px, py, tr["sx"], tr["sy"], tr["ex"], tr["ey"]) <= tol:
                    touched += 1
                    touched_nets.add(net)
                    break
        routed_pad_count[ref] = touched
        routed_nets_by_ref[ref] = frozenset(touched_nets)

    board_key = str(getattr(board, "name", "") or id(board))
    prev_fp_poses = dict(_LAST_KNOWN_FP_POSES.get(board_key) or {})
    # Snapshot current poses (skip overwriting during an active unconfirmed placement preview!)
    active_preview_refs: set[str] = set()
    for s in _ACTIVE_GHOST.values():
        if s.get("stage") == "previewed":
            active_preview_refs.update(str(r) for r in (s.get("parts") or []))
    updated_poses = dict(prev_fp_poses)
    for ref, m in fp_meta.items():
        if ref not in active_preview_refs:
            updated_poses[ref] = (
                m["x_mm"],
                m["y_mm"],
                m["rotation_deg"],
                bool(m["is_offboard"]),
                routed_nets_by_ref.get(ref, frozenset()),
            )
    _LAST_KNOWN_FP_POSES[board_key] = updated_poses

    return {
        "board": board,
        "board_bbox": board_bbox,
        "keepouts": keepouts,
        "fp_meta": fp_meta,
        "prev_fp_poses": prev_fp_poses,
        "net_to_refs": net_to_refs,
        "tracks_by_net": tracks_by_net,
        "vias_by_net": vias_by_net,
        "vias_by_net_full": vias_by_net_full,
        "routed_pad_count": routed_pad_count,
    }


# ---------------------------------------------------------------------------
# Detector A — Isomorphic Channel Replication
# ---------------------------------------------------------------------------


def _norm_channel_val(val: str) -> str:
    """Canonicalize component values across channels (SI units + channel index stripping)."""
    s = (val or "").strip().upper()
    if not s:
        return ""
    # Strip trailing tolerance / voltage / dielectric / package tokens (e.g. "10k 1% 0603", "100nF 50V X7R")
    s = re.sub(r"\b(\d+(\.\d+)?\s*(%|V|W|MW|MA|A)|X[578][RS]|C0G|NP0|0201|0402|0603|0805|1206|1210)\b", "", s)
    s = re.sub(r"[ΩΩ]", "R", s)
    s = re.sub(r"[µμ]", "U", s)
    s = " ".join(s.split())
    # Canonicalize SI passive shorthand (4k7 -> 4.7K, 0.1uF -> 100NF, 10k -> 10K, 100n -> 100NF)
    m_sh = re.fullmatch(r"(\d+)([RKMGUNPF])(\d+)", s)
    if m_sh:
        num = float(f"{m_sh.group(1)}.{m_sh.group(3)}")
        unit = m_sh.group(2)
    else:
        m_si = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([PFNUMKGRH]{1,2})", s)
        if m_si:
            num = float(m_si.group(1))
            unit = m_si.group(2)
        else:
            num = None
            unit = ""
    if num is not None:
        if unit in ("PF", "P"):
            pf = num
            if pf >= 1_000_000.0:
                return f"{pf / 1_000_000.0:g}UF"
            if pf >= 1000.0:
                return f"{pf / 1000.0:g}NF"
            return f"{pf:g}PF"
        if unit in ("NF", "N"):
            nf = num
            if nf >= 1000.0:
                return f"{nf / 1000.0:g}UF"
            return f"{nf:g}NF"
        if unit in ("UF", "U"):
            uf = num
            if uf < 1.0:
                return f"{uf * 1000.0:g}NF"
            return f"{uf:g}UF"
        if unit in ("K", "KR", "KΩ"):
            return f"{num:g}K"
        if unit in ("M", "MR"):
            return f"{num:g}M"
        if unit in ("R",):
            if num >= 1000.0:
                return f"{num / 1000.0:g}K"
            return f"{num:g}R"
        if unit in ("UH", "NH", "MH", "H"):
            return f"{num:g}{unit}"
    # Strip trailing channel indices: PUMP_1 / PUMP2 / CH_A / OUT_L -> PUMP_# / CH_# / OUT_#
    s = re.sub(r"(?<=[A-Z_\-])\d+(?=[_\-]|$)", "#", s)
    s = re.sub(r"(?<=[_\-])[A-HLR](?=$)", "#", s)
    return s[:20]


def _fp_family_key(m: dict[str, Any]) -> str:
    """Stable footprint package signature for structural isomorphism across boards."""
    fpn = str(m.get("fp_name") or "").strip()
    if fpn:
        if ":" in fpn:
            fpn = fpn.split(":", 1)[1]
        fpn = re.sub(r"(_HandSolder|_Pad[0-9.xX]+mm|_ThermalVias?)$", "", fpn, flags=re.IGNORECASE)
        return fpn.upper()[:28]
    # Fallback when footprint library ID is unavailable (e.g. minimal headless stubs): rounded sorted bbox
    bw = float(m.get("bbox_w") or 0.0)
    bh = float(m.get("bbox_h") or 0.0)
    s0, s1 = sorted((round(bw, 1), round(bh, 1)))
    return f"BB_{s0:.1f}x{s1:.1f}"


def _detect_repeated_channel_groups_fast(snap: dict[str, Any]) -> list[list[list[str]]]:
    """Fast board-agnostic multi-channel isomorphism detector (flat + hierarchical, IC/FET/connector channels).

    Improvements over naive connected components:
    - Singleton central hubs only (never excludes repeated 12+/16+/24+-pin channel ICs!).
    - Automatic cross-channel shared bus/rail filtering (both named buses like I2C/SPI/CAN/VREF
      and pure topological shared nets connecting >= 3 identical-role components).
    - 2-tier edge-verified isomorphism: Tier 1 matches canonical values + graph edges; Tier 2
      matches footprint package + graph edges (catches multi-channel circuits with custom connector
      names or channel-specific tuning resistor values like 3.3V vs 5V bucks).
    """
    fp_meta = snap["fp_meta"]
    net_to_refs = snap["net_to_refs"]

    # Only exclude SINGLETON >= 12-pad central hubs (e.g. MCU/FPGA). Repeated 12+/16+/24+-pin ICs ARE channels!
    hub_sig_counts: dict[tuple[str, int, str], int] = defaultdict(int)
    for r, m in fp_meta.items():
        if m["is_mech"]:
            continue
        k = (_ref_prefix(r), len(m["pads"]), _fp_family_key(m) or _norm_channel_val(m["value"]))
        hub_sig_counts[k] += 1

    central_hubs: set[str] = set()
    for r, m in fp_meta.items():
        if m["is_mech"]:
            continue
        if len(m["pads"]) >= 12:
            k = (_ref_prefix(r), len(m["pads"]), _fp_family_key(m) or _norm_channel_val(m["value"]))
            if hub_sig_counts[k] == 1:
                central_hubs.add(r)

    adj: dict[str, set[str]] = defaultdict(set)
    for net_name, refs_on_net in net_to_refs.items():
        if _is_unconnected_net(net_name) or _is_shared_bus_or_rail_net(net_name):
            continue
        valid_r = [
            r
            for r in refs_on_net
            if r in fp_meta and not fp_meta[r]["is_mech"] and r not in central_hubs
        ]
        if len(valid_r) < 2 or len(valid_r) > 10:
            continue
        # Pure topological cross-channel bus detector: if a single net fans out to >= 3 parts
        # of the exact same (prefix, pad_count) (e.g. 4 identical gate drivers sharing MOTOR_EN),
        # treat it as a shared board bus rather than an intra-channel private net.
        if len(valid_r) >= 3:
            role_counts: dict[tuple[str, int], int] = defaultdict(int)
            for r in valid_r:
                role_counts[(_ref_prefix(r), len(fp_meta[r]["pads"]))] += 1
            if max(role_counts.values()) >= 3:
                continue
        for i, ra in enumerate(valid_r):
            for rb in valid_r[i + 1 :]:
                adj[ra].add(rb)
                adj[rb].add(ra)

    visited: set[str] = set()
    components: list[list[str]] = []
    for r in sorted(adj.keys(), key=_ref_sort_key):
        if r in visited:
            continue
        comp: list[str] = []
        stack = [r]
        visited.add(r)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in sorted(adj.get(cur, ()), key=_ref_sort_key):
                if nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        if 2 <= len(comp) <= 24:
            components.append(sorted(comp, key=_ref_sort_key))

    def _comp_sig(comp: list[str], *, use_fp_family: bool) -> tuple[Any, Any]:
        comp_set = set(comp)
        node_key: dict[str, tuple[str, int, str, int]] = {}
        for r in comp:
            m = fp_meta[r]
            internal_deg = len(adj.get(r, set()) & comp_set)
            tok = _fp_family_key(m) if use_fp_family else _norm_channel_val(m["value"])
            node_key[r] = (_ref_prefix(r), len(m["pads"]), tok, internal_deg)
        edges: list[tuple[tuple[str, int, str, int], tuple[str, int, str, int]]] = []
        for u in comp:
            for v in adj.get(u, ()):
                if v in comp_set and u < v:
                    ku, kv = node_key[u], node_key[v]
                    edges.append((ku, kv) if ku <= kv else (kv, ku))
        return (tuple(sorted(node_key.values())), tuple(sorted(edges)))

    # Tier 1: Exact canonical value + edge-verified graph isomorphism
    sig_groups_t1: dict[Any, list[list[str]]] = defaultdict(list)
    for comp in components:
        sig_groups_t1[_comp_sig(comp, use_fp_family=False)].append(comp)

    groups: list[list[list[str]]] = []
    grouped_comps: set[tuple[str, ...]] = set()
    for ch_list in sig_groups_t1.values():
        if len(ch_list) >= 2:
            groups.append(sorted(ch_list, key=lambda c: _ref_sort_key(c[0])))
            for c in ch_list:
                grouped_comps.add(tuple(c))

    # Tier 2: Structural / footprint-package isomorphism fallback (handles custom connector names
    # or different tuning resistor values like 3.3V vs 5V bucks sharing identical topology!)
    sig_groups_t2: dict[Any, list[list[str]]] = defaultdict(list)
    for comp in components:
        if tuple(comp) in grouped_comps:
            continue
        has_anchor = any(
            len(fp_meta[r]["pads"]) >= 3 or _ref_prefix(r) in ("U", "Q", "J", "K", "T", "D", "VR")
            for r in comp
        )
        if len(comp) < 3 and not has_anchor:
            continue
        sig_groups_t2[_comp_sig(comp, use_fp_family=True)].append(comp)

    for ch_list in sig_groups_t2.values():
        if len(ch_list) >= 2:
            groups.append(sorted(ch_list, key=lambda c: _ref_sort_key(c[0])))

    return groups


def _order_channel_refs(refs: list[str], fp_meta: dict[str, dict[str, Any]]) -> list[str]:
    """Order channel parts with the primary anchor (locked edge connector / highest-pad IC/FET) first."""
    priority = {"J": 0, "U": 1, "Q": 2, "K": 3, "VR": 4, "D": 5, "L": 6, "R": 7, "C": 8}

    def _key(r: str) -> tuple[int, int, int, tuple[str, int, str]]:
        m = fp_meta[r]
        pfx = _ref_prefix(r)
        return (0 if (m.get("locked") and pfx in ("J", "U")) else 1, -len(m["pads"]), priority.get(pfx, 10), _ref_sort_key(r))

    return sorted(refs, key=_key)


def _map_channel_1to1(
    src_ordered: list[str],
    tgt_refs: list[str],
    fp_meta: dict[str, dict[str, Any]],
) -> list[str] | None:
    """Map target channel footprints 1-to-1 onto `src_ordered` by part signature + topology."""
    if len(src_ordered) != len(tgt_refs):
        return None
    src_set = set(src_ordered)
    tgt_set = set(tgt_refs)

    def _internal_neighbors(r: str, members: set[str]) -> list[tuple[str, int]]:
        m = fp_meta[r]
        nbs: set[str] = set()
        for n in m["nets"]:
            if _is_shared_bus_or_rail_net(n):
                continue
            for other in members:
                if other != r and n in fp_meta[other]["nets"]:
                    nbs.add(other)
        return sorted((_ref_prefix(o), len(fp_meta[o]["pads"])) for o in nbs)

    def _role_sig_val(r: str, members: set[str]) -> tuple[str, int, str, tuple[tuple[str, int], ...]]:
        m = fp_meta[r]
        return (
            _ref_prefix(r),
            len(m["pads"]),
            _norm_channel_val(m["value"]),
            tuple(_internal_neighbors(r, members)),
        )

    def _role_sig_fp(r: str, members: set[str]) -> tuple[str, int, str, tuple[tuple[str, int], ...]]:
        m = fp_meta[r]
        return (
            _ref_prefix(r),
            len(m["pads"]),
            _fp_family_key(m),
            tuple(_internal_neighbors(r, members)),
        )

    def _role_sig_topo(r: str, members: set[str]) -> tuple[str, int, tuple[tuple[str, int], ...]]:
        m = fp_meta[r]
        return (
            _ref_prefix(r),
            len(m["pads"]),
            tuple(_internal_neighbors(r, members)),
        )

    remaining = list(sorted(tgt_refs, key=_ref_sort_key))
    mapped: list[str] = []
    for sref in src_ordered:
        sm = fp_meta[sref]
        # 1) Exact value + neighbor roles
        s_sig = _role_sig_val(sref, src_set)
        match = next((t for t in remaining if _role_sig_val(t, tgt_set) == s_sig), None)
        # 2) Footprint family + neighbor roles (Tier 2 structural channels)
        if match is None:
            s_fp = _role_sig_fp(sref, src_set)
            match = next((t for t in remaining if _role_sig_fp(t, tgt_set) == s_fp), None)
        # 3) Exact value (relaxed neighbors)
        if match is None:
            s_basic = (_ref_prefix(sref), len(sm["pads"]), _norm_channel_val(sm["value"]))
            match = next(
                (
                    t
                    for t in remaining
                    if (_ref_prefix(t), len(fp_meta[t]["pads"]), _norm_channel_val(fp_meta[t]["value"])) == s_basic
                ),
                None,
            )
        # 4) Pure prefix + pad count + neighbor roles
        if match is None:
            s_topo = _role_sig_topo(sref, src_set)
            match = next((t for t in remaining if _role_sig_topo(t, tgt_set) == s_topo), None)
        # 5) Last resort: prefix + pad count + footprint family
        if match is None:
            s_fb = (_ref_prefix(sref), len(sm["pads"]), _fp_family_key(sm))
            match = next(
                (
                    t
                    for t in remaining
                    if (_ref_prefix(t), len(fp_meta[t]["pads"]), _fp_family_key(fp_meta[t])) == s_fb
                ),
                None,
            )
        if match is None:
            return None
        mapped.append(match)
        remaining.remove(match)
    return mapped


def _build_channel_net_map_and_swaps(
    src_ordered: list[str],
    tgt_ordered: list[str],
    fp_meta: dict[str, dict[str, Any]],
) -> tuple[dict[str, str], set[str]]:
    """Build 1-to-1 source->target net map and detect 180-deg pin-swapped symmetric 2-pin passives."""
    src_to_tgt_net: dict[str, str] = {}
    swapped_tgt_refs: set[str] = set()

    # Pass 1: multi-pin / polarized parts establish unambiguous net map
    sym2_pairs: list[tuple[str, str]] = []
    for sref, tref in zip(src_ordered, tgt_ordered):
        spads = fp_meta[sref]["pads"]
        tpads = fp_meta[tref]["pads"]
        if len(spads) == 2 and len(tpads) == 2 and _SYMMETRIC_2PIN_RE.match(sref):
            sym2_pairs.append((sref, tref))
            continue
        t_by_num = {p["num"]: p["net"] for p in tpads}
        for sp in spads:
            sn = sp["net"]
            tn = t_by_num.get(sp["num"], "")
            if sn and tn:
                src_to_tgt_net[sn] = tn

    # Pass 2: symmetric 2-pin passives check direct vs swapped orientation
    for sref, tref in sym2_pairs:
        spads = fp_meta[sref]["pads"]
        tpads = fp_meta[tref]["pads"]
        s1, s2 = spads[0]["net"], spads[1]["net"]
        t1, t2 = tpads[0]["net"], tpads[1]["net"]
        direct_hits = int(bool(s1 and src_to_tgt_net.get(s1) == t1)) + int(bool(s2 and src_to_tgt_net.get(s2) == t2))
        swapped_hits = int(bool(s1 and src_to_tgt_net.get(s1) == t2)) + int(bool(s2 and src_to_tgt_net.get(s2) == t1))
        if swapped_hits > direct_hits:
            swapped_tgt_refs.add(tref)
            if s1 and t2 and s1 not in src_to_tgt_net:
                src_to_tgt_net[s1] = t2
            if s2 and t1 and s2 not in src_to_tgt_net:
                src_to_tgt_net[s2] = t1
        else:
            if s1 and t1 and s1 not in src_to_tgt_net:
                src_to_tgt_net[s1] = t1
            if s2 and t2 and s2 not in src_to_tgt_net:
                src_to_tgt_net[s2] = t2

    return src_to_tgt_net, swapped_tgt_refs


def _detect_channel_replication(
    snap: dict[str, Any],
    selected_refs: list[str],
    *,
    explicit_duplicate: bool = False,
    exclude_target_keys: set[tuple[str, ...]] | None = None,
) -> dict[str, Any] | None:
    """Detector A: Board-agnostic isomorphic multi-channel replication (1 channel at a time, cursor-attached).

    When `explicit_duplicate=True` (Space+D / Duplicate button / stamp chaining):
    - Allows duplicating ANY placed channel (routed OR placement-only!).
    - Even if the user selected an unplaced/off-board channel, automatically grabs a placed sibling
      as the template source and loads the selected channel onto the cursor.
    - Respects `exclude_target_keys` so stamp-and-chain cleanly walks Ch 2 -> Ch 3 -> Ch 4.
    """
    fp_meta = snap["fp_meta"]
    board_bbox = snap["board_bbox"]
    keepouts = snap["keepouts"]
    tracks_by_net = snap["tracks_by_net"]
    vias_by_net_full = snap.get("vias_by_net_full") or {}
    routed_pad_count = snap["routed_pad_count"]
    excluded_keys = set(exclude_target_keys or ())

    sel_set = set(selected_refs)
    groups = _detect_repeated_channel_groups_fast(snap)
    if not groups:
        return None

    def _ch_score(item: tuple[int, list[str]]) -> tuple[int, int, int]:
        _i, c = item
        onboard_n = sum(1 for r in c if not fp_meta[r]["is_offboard"])
        routed_n = sum(routed_pad_count.get(r, 0) for r in c)
        return (1 if onboard_n == len(c) else 0, routed_n, onboard_n)

    chosen_group: list[list[str]] | None = None
    source_ch: list[str] | None = None
    source_ch_idx = 1
    multi_channel_selected = False
    selected_target_channels: list[list[str]] = []

    for grp in groups:
        grp_union = {r for ch in grp for r in ch}
        if not (sel_set & grp_union) or not sel_set.issubset(grp_union):
            continue
        touched = [(idx, ch) for idx, ch in enumerate(grp, 1) if sel_set & set(ch)]
        if len(touched) == 1:
            chosen_group = grp
            t_idx, t_ch = touched[0]
            if any(fp_meta[r]["is_offboard"] for r in t_ch):
                # User selected an unplaced sibling channel! If explicit_duplicate, pick the best
                # placed sibling in this group as template source and target the selected channel!
                if not explicit_duplicate:
                    continue
                placed_candidates = [
                    (idx, ch)
                    for idx, ch in enumerate(grp, 1)
                    if ch != t_ch and all(not fp_meta[r]["is_offboard"] for r in ch)
                ]
                if not placed_candidates:
                    continue
                source_ch_idx, source_ch = max(placed_candidates, key=_ch_score)
                selected_target_channels = [t_ch]
            else:
                source_ch_idx, source_ch = t_idx, t_ch
            break
        elif len(touched) >= 2:
            # User explicitly selected >= 2 sibling channels (e.g. Ch 1 + Ch 2) -> FIRST Tab duplicates!
            best_item = max(touched, key=_ch_score)
            chosen_group = grp
            source_ch_idx, source_ch = best_item
            multi_channel_selected = True
            selected_target_channels = [ch for _i, ch in touched if ch != source_ch]
            break

    if chosen_group is None or source_ch is None:
        return None

    # Source channel must be fully placed on-board.
    # Auto-detect (plain Tab on 1 channel) requires >= 1 routed pad so Tab routes before duplicating;
    # explicit Duplicate (Space+D / button) or selecting >= 2 channels works for placement-only too!
    if any(fp_meta[r]["is_offboard"] for r in source_ch):
        return None
    src_routed_pads = sum(routed_pad_count.get(r, 0) for r in source_ch)
    if not explicit_duplicate and not multi_channel_selected and src_routed_pads < 1:
        return None

    # Find sibling channels to replicate onto
    target_channels_raw: list[list[str]] = []

    def _ch_key(ch: list[str]) -> tuple[str, ...]:
        return tuple(sorted(ch))

    def _is_eligible_target(ch: list[str]) -> bool:
        if ch == source_ch or _ch_key(ch) in excluded_keys:
            return False
        has_offboard = any(fp_meta[r]["is_offboard"] for r in ch)
        ch_routed = sum(routed_pad_count.get(r, 0) for r in ch)
        is_unrouted = src_routed_pads > 0 and (ch_routed == 0 or ch_routed < max(1, src_routed_pads // 2))
        return has_offboard or is_unrouted

    if selected_target_channels:
        for ch in selected_target_channels:
            if ch != source_ch and _ch_key(ch) not in excluded_keys and ch not in target_channels_raw:
                target_channels_raw.append(ch)
        for ch in chosen_group:
            if ch not in target_channels_raw and _is_eligible_target(ch):
                target_channels_raw.append(ch)
    else:
        for ch in chosen_group:
            if _is_eligible_target(ch):
                target_channels_raw.append(ch)
        # If user explicitly clicked Duplicate and all siblings are already on-board unrouted
        # (e.g. dumped on-board in a pile without routing yet), still allow duplicating non-excluded siblings!
        if explicit_duplicate and not target_channels_raw:
            for ch in chosen_group:
                if ch != source_ch and _ch_key(ch) not in excluded_keys:
                    ch_routed = sum(routed_pad_count.get(r, 0) for r in ch)
                    if ch_routed == 0:
                        target_channels_raw.append(ch)

    if not target_channels_raw:
        return None

    # Duplicate ONE sibling channel at a time (keeps cursor-attached stamp surgical & chainable!)
    total_target_channels = len(target_channels_raw)
    total_channels_in_group = len(chosen_group)
    target_channels_raw = target_channels_raw[:1]

    src_ordered = _order_channel_refs(source_ch, fp_meta)
    src_anchor = src_ordered[0]
    sm_anchor = fp_meta[src_anchor]
    sax, say = sm_anchor["x_mm"], sm_anchor["y_mm"]
    sarot = sm_anchor["rotation_deg"]
    salayer = sm_anchor["layer"]

    # Collective bounding box of source channel
    sc_x0 = min(fp_meta[r]["bbox"][0] for r in src_ordered)
    sc_y0 = min(fp_meta[r]["bbox"][1] for r in src_ordered)
    sc_x1 = max(fp_meta[r]["bbox"][2] for r in src_ordered)
    sc_y1 = max(fp_meta[r]["bbox"][3] for r in src_ordered)
    cw = max(sc_x1 - sc_x0, 2.0)
    ch_h = max(sc_y1 - sc_y0, 2.0)

    # Extract relative internal source copper segments & vias for fast affine cloning on stamp!
    src_nets: set[str] = set()
    for r in src_ordered:
        src_nets |= fp_meta[r]["nets"]
    exp_x0, exp_y0, exp_x1, exp_y1 = sc_x0 - 2.0, sc_y0 - 2.0, sc_x1 + 2.0, sc_y1 + 2.0
    src_rel_segs: list[dict[str, Any]] = []
    src_rel_vias: list[dict[str, Any]] = []
    for net in sorted(src_nets):
        is_global = _is_shared_bus_or_rail_net(net)
        for tr in tracks_by_net.get(net, ()):
            s_in = exp_x0 <= tr["sx"] <= exp_x1 and exp_y0 <= tr["sy"] <= exp_y1
            e_in = exp_x0 <= tr["ex"] <= exp_x1 and exp_y0 <= tr["ey"] <= exp_y1
            if (is_global and not (s_in and e_in)) or (not is_global and not (s_in or e_in)):
                continue
            src_rel_segs.append(
                {
                    "src_net": net,
                    "rx1": round(tr["sx"] - sax, 4),
                    "ry1": round(tr["sy"] - say, 4),
                    "rx2": round(tr["ex"] - sax, 4),
                    "ry2": round(tr["ey"] - say, 4),
                    "layer": tr["layer"],
                    "width_mm": tr["width_mm"],
                }
            )
        for v in vias_by_net_full.get(net, ()):
            vx, vy = v["x_mm"], v["y_mm"]
            if exp_x0 <= vx <= exp_x1 and exp_y0 <= vy <= exp_y1:
                src_rel_vias.append(
                    {
                        "src_net": net,
                        "rx": round(vx - sax, 4),
                        "ry": round(vy - say, 4),
                        "diameter_mm": v["diameter_mm"],
                        "drill_mm": v["drill_mm"],
                    }
                )

    # Fixed obstacles: all placed on-board footprints NOT belonging to target sibling channels
    all_target_refs = {r for tch in target_channels_raw for r in tch}
    occupied: list[tuple[float, float, float, float, set[str]]] = []
    for ref, m in fp_meta.items():
        if ref in all_target_refs or m["is_offboard"]:
            continue
        b = m["bbox"]
        occupied.append((b[0], b[1], b[2], b[3], set(m["sides"])))

    pitch_x = cw + 1.5
    pitch_y = ch_h + 1.5

    def _offset_valid(dx: float, dy: float, rot_delta_deg: float = 0.0) -> bool:
        rad = math.radians(-rot_delta_deg)
        cr, sr = math.cos(rad), math.sin(rad)
        for sref in src_ordered:
            sm = fp_meta[sref]
            ox = sm["x_mm"] - sax
            oy = sm["y_mm"] - say
            rx = ox * cr - oy * sr
            ry = ox * sr + oy * cr
            cx_n = sax + dx + rx
            cy_n = say + dy + ry
            bw, bh = sm["bbox_w"], sm["bbox_h"]
            if abs(rot_delta_deg % 180.0 - 90.0) < 15.0:
                bw, bh = bh, bw
            cand_bb = (cx_n - bw * 0.5, cy_n - bh * 0.5, cx_n + bw * 0.5, cy_n + bh * 0.5)
            if not _pose_is_clear(
                cand_bb,
                sm["sides"],
                board_bbox,
                occupied,
                keepouts,
                min_gap_mm=0.35,
                edge_margin_mm=0.5,
            ):
                return False
        return True

    # Generate deterministic candidate stacking offsets inside Edge.Cuts
    def _find_best_offset(tgt_anchor_ref: str, preferred_axis: str | None) -> tuple[float, float, float] | None:
        candidates: list[tuple[float, float]] = []
        seen_off: set[tuple[int, int]] = set()

        def _add_off(dx: float, dy: float) -> None:
            k = (round(dx * 20), round(dy * 20))
            if k not in seen_off and (abs(dx) > 0.2 or abs(dy) > 0.2):
                seen_off.add(k)
                candidates.append((round(dx, 3), round(dy, 3)))

        # If target anchor is already placed on-board (e.g. a locked edge connector J4),
        # snap directly onto its existing position & relative rotation delta!
        tam = fp_meta[tgt_anchor_ref]
        if not tam["is_offboard"]:
            exact_dx = round(tam["x_mm"] - sax, 3)
            exact_dy = round(tam["y_mm"] - say, 3)
            delta_rot = round((tam["rotation_deg"] - sarot) % 360.0, 2)
            if (abs(exact_dx) > 0.2 or abs(exact_dy) > 0.2):
                if _offset_valid(exact_dx, exact_dy, delta_rot):
                    return (exact_dx, exact_dy, delta_rot)
                # Even if tight on edge, locked anchor still defines exact snap offset for cursor carry!
                if tam["locked"] or explicit_duplicate:
                    return (exact_dx, exact_dy, delta_rot)
            if tam["locked"]:
                return None

        # Primary 1D row/column stacking along +X, -X, +Y, -Y
        for k in range(1, 9):
            _add_off(k * pitch_x, 0.0)
            _add_off(-k * pitch_x, 0.0)
            _add_off(0.0, k * pitch_y)
            _add_off(0.0, -k * pitch_y)

        # 2D tiled grid around source channel
        for gx in range(-4, 5):
            for gy in range(-4, 5):
                if gx == 0 and gy == 0:
                    continue
                _add_off(gx * pitch_x, gy * pitch_y)

        # Fallback board-wide scan if Edge.Cuts is known and channel sits near a corner
        if board_bbox is not None:
            bx0, by0, bx1, by1 = board_bbox
            step_x = max(2.0, min(pitch_x, 6.0))
            step_y = max(2.0, min(pitch_y, 6.0))
            x = bx0 + 0.6 + (sax - sc_x0)
            while x <= bx1 - 0.6 - (sc_x1 - sax) + 1e-6:
                y = by0 + 0.6 + (say - sc_y0)
                while y <= by1 - 0.6 - (sc_y1 - say) + 1e-6:
                    _add_off(x - sax, y - say)
                    y += step_y
                x += step_x

        best: tuple[float, tuple[float, float]] | None = None
        for dx, dy in candidates:
            if not _offset_valid(dx, dy, 0.0):
                continue
            dist = math.hypot(dx, dy)
            aligned_x = abs(dy) < 0.05
            aligned_y = abs(dx) < 0.05
            axis_bonus = 0.0
            if aligned_x or aligned_y:
                axis_bonus -= 2.5
            if preferred_axis == "x" and aligned_x:
                axis_bonus -= 2.0
            elif preferred_axis == "y" and aligned_y:
                axis_bonus -= 2.0
            if dx > 0 or dy > 0:
                axis_bonus -= 0.25
            score = dist + axis_bonus
            if best is None or score < best[0]:
                best = (score, (dx, dy))
        return (best[1][0], best[1][1], 0.0) if best is not None else None

    moves: list[dict[str, Any]] = []
    routes: list[dict[str, Any]] = []
    channel_plan_targets: list[dict[str, Any]] = []
    snap_anchors: list[dict[str, Any]] = []
    anchor_pose: dict[str, Any] | None = None
    preferred_axis: str | None = None
    target_ch_idx = 2

    for raw_tch in target_channels_raw:
        tgt_ordered = _map_channel_1to1(src_ordered, raw_tch, fp_meta)
        if not tgt_ordered:
            continue
        try:
            target_ch_idx = chosen_group.index(raw_tch) + 1
        except ValueError:
            target_ch_idx = 2
        off = _find_best_offset(tgt_ordered[0], preferred_axis)
        if off is None:
            continue
        dx, dy, delta_rot = off
        if preferred_axis is None:
            if abs(dy) < 0.05:
                preferred_axis = "x"
            elif abs(dx) < 0.05:
                preferred_axis = "y"

        rad_d = math.radians(-delta_rot)
        cos_d, sin_d = math.cos(rad_d), math.sin(rad_d)
        src_to_tgt_net, swapped_tgt_refs = _build_channel_net_map_and_swaps(src_ordered, tgt_ordered, fp_meta)

        # Record locked/on-board target anchor for magnetic snap-to-anchor in cursor carry!
        tgt_anchor_ref = tgt_ordered[0]
        tam = fp_meta[tgt_anchor_ref]
        if not tam["is_offboard"]:
            snap_anchors.append(
                {
                    "ref": tgt_anchor_ref,
                    "x_mm": round(tam["x_mm"], 3),
                    "y_mm": round(tam["y_mm"], 3),
                    "rotation_deg": round(tam["rotation_deg"], 2),
                    "delta_rot_deg": round((tam["rotation_deg"] - sarot) % 360.0, 2),
                    "locked": bool(tam["locked"]),
                }
            )
        anchor_pose = {
            "ref": tgt_anchor_ref,
            "x_mm": round(sax + dx, 3),
            "y_mm": round(say + dy, 3),
            "rotation_deg": round((sarot + delta_rot) % 360.0, 2),
            "layer": salayer,
            "pinned": bool(not tam["is_offboard"]),
        }

        for sref, tref in zip(src_ordered, tgt_ordered):
            sm = fp_meta[sref]
            tm = fp_meta[tref]
            ox = sm["x_mm"] - sax
            oy = sm["y_mm"] - say
            rx = ox * cos_d - oy * sin_d
            ry = ox * sin_d + oy * cos_d
            tx = round(sax + dx + rx, 3)
            ty = round(say + dy + ry, 3)
            trot = round((sm["rotation_deg"] + delta_rot + (180.0 if tref in swapped_tgt_refs else 0.0)) % 360.0, 2)
            bw, bh = sm["bbox_w"], sm["bbox_h"]
            if abs(delta_rot % 180.0 - 90.0) < 15.0:
                bw, bh = bh, bw
            placed_bb = (tx - bw * 0.5, ty - bh * 0.5, tx + bw * 0.5, ty + bh * 0.5)
            occupied.append((placed_bb[0], placed_bb[1], placed_bb[2], placed_bb[3], set(sm["sides"])))
            # Keep already-placed/locked anchor pinned at its exact board pose (don't drag J4 off edge!)
            if (
                not tm["is_offboard"]
                and math.hypot(tx - tm["x_mm"], ty - tm["y_mm"]) <= 0.05
                and _angle_diff_deg(trot, tm["rotation_deg"]) <= 1.0
            ):
                continue
            moves.append(
                {
                    "ref": tref,
                    "x_mm": tx,
                    "y_mm": ty,
                    "rotation_deg": trot,
                    "layer": sm["layer"],
                    "bbox_w": round(bw, 3),
                    "bbox_h": round(bh, 3),
                }
            )

        for seg in src_rel_segs:
            tnet = src_to_tgt_net.get(seg["src_net"], seg["src_net"] if _is_shared_bus_or_rail_net(seg["src_net"]) else "")
            if not tnet:
                continue
            r1x = seg["rx1"] * cos_d - seg["ry1"] * sin_d
            r1y = seg["rx1"] * sin_d + seg["ry1"] * cos_d
            r2x = seg["rx2"] * cos_d - seg["ry2"] * sin_d
            r2y = seg["rx2"] * sin_d + seg["ry2"] * cos_d
            routes.append(
                {
                    "net": tnet,
                    "x1": round(sax + dx + r1x, 3),
                    "y1": round(say + dy + r1y, 3),
                    "x2": round(sax + dx + r2x, 3),
                    "y2": round(say + dy + r2y, 3),
                    "layer": seg["layer"],
                    "width_mm": seg["width_mm"],
                }
            )

        channel_plan_targets.append(
            {
                "source_refs": list(src_ordered),
                "target_refs": list(tgt_ordered),
                "target_key": list(_ch_key(raw_tch)),
                "anchor_offset_mm": [round(dx, 3), round(dy, 3)],
                "delta_rot_deg": round(delta_rot, 2),
                "src_to_tgt_net": dict(src_to_tgt_net),
            }
        )

    if not moves:
        return None

    rem_after = max(0, total_target_channels - 1)
    src_preview = ", ".join(src_ordered[:4])
    if len(src_ordered) > 4:
        src_preview += f", +{len(src_ordered) - 4}"
    tgt_anchor_lbl = channel_plan_targets[0]["target_refs"][0] if channel_plan_targets else ""
    summary = (
        f"Stamp Ch {target_ch_idx}/{total_channels_in_group} ({tgt_anchor_lbl or len(moves)} · "
        f"{len(moves)} parts from {src_preview})"
    )
    target_refs_all = [m["ref"] for m in moves]

    return {
        "kind": "channel_replication",
        "title": "Channel Duplicate",
        "summary": summary,
        "anchor_ref": src_anchor,
        "anchor_xy": (sax, say),
        "parts": target_refs_all,
        "moves": moves,
        "routes": routes,
        "local_nets": sorted({r["net"] for r in routes if not is_gnd_net(r["net"])}),
        "channel_plan": {
            "source_refs": list(src_ordered),
            "src_anchor_xy": [round(sax, 3), round(say, 3)],
            "src_anchor_rot": round(sarot, 2),
            "src_anchor_layer": salayer,
            "src_rel_segs": src_rel_segs,
            "src_rel_vias": src_rel_vias,
            "target_channels": channel_plan_targets,
            "remaining_channels": rem_after,
            "channel_index": target_ch_idx,
            "total_channels": total_channels_in_group,
            "stamped_keys": [list(k) for k in excluded_keys],
        },
        "snap_anchors": snap_anchors,
        "anchor_pose": anchor_pose,
        "remaining_channels": rem_after,
        "channel_index": target_ch_idx,
        "total_channels": total_channels_in_group,
        "cursor_attach": True,
        "dismissal_key": _make_dismissal_key("channel_replication", target_refs_all, (sax, say)),
    }


# ---------------------------------------------------------------------------
# Detector 0 — Elastic Move ("Drag + Tab to Heal" for Moved/Rotated Routed Parts)
# ---------------------------------------------------------------------------


def _pad_touches_any_track(
    pad: dict[str, Any],
    fp_layer: str,
    tracks: list[dict[str, Any]],
) -> bool:
    px, py, pr = float(pad["x_mm"]), float(pad["y_mm"]), float(pad["radius_mm"])
    is_pth = bool(pad.get("is_pth", False))
    for tr in tracks:
        if not is_pth and tr.get("layer") and tr["layer"] != fp_layer:
            continue
        tol = pr + 0.15 + 0.5 * float(tr.get("width_mm") or 0.2)
        if _pt_seg_dist(px, py, tr["sx"], tr["sy"], tr["ex"], tr["ey"]) <= tol:
            return True
    return False


def _has_dangling_stub_near_fp(
    net: str,
    fp_meta_all: dict[str, dict[str, Any]],
    fp_xy: tuple[float, float],
    tracks: list[dict[str, Any]],
    vias: list[tuple[float, float, float]],
    search_radius_mm: float = 10.0,
) -> bool:
    """True iff `net` has a track endpoint within `search_radius_mm` of `fp_xy` that ends in open air
    (not connected to another track, via, or any pad on `net`) — the signature of a dragged routed part!"""
    if not tracks:
        return False
    fx, fy = fp_xy
    # Build endpoint degree counts (snapped to 0.1 mm)
    ep_counts: dict[tuple[int, int, str], int] = defaultdict(int)
    ep_coords: dict[tuple[int, int, str], tuple[float, float, str]] = {}
    for tr in tracks:
        lyr = str(tr.get("layer") or "F.Cu")
        for x, y in ((tr["sx"], tr["sy"]), (tr["ex"], tr["ey"])):
            k = (round(x * 10), round(y * 10), lyr)
            ep_counts[k] += 1
            ep_coords[k] = (x, y, lyr)

    # All on-board pads belonging to `net`
    net_pads: list[tuple[float, float, float, bool, str]] = []
    for m in fp_meta_all.values():
        if m["is_offboard"]:
            continue
        fl = m["layer"]
        for p in m["pads"]:
            if p["net"] == net:
                net_pads.append((p["x_mm"], p["y_mm"], p["radius_mm"], bool(p.get("is_pth", False)), fl))

    for k, cnt in ep_counts.items():
        if cnt != 1:
            continue
        ex, ey, lyr = ep_coords[k]
        if math.hypot(ex - fx, ey - fy) > search_radius_mm:
            continue
        # Check if this degree-1 endpoint touches a via
        if any(math.hypot(ex - vx, ey - vy) <= vr + 0.2 for vx, vy, vr in vias):
            continue
        # Check if this degree-1 endpoint touches ANY pad on `net`
        touches_pad = False
        for px, py, pr, is_pth, fl in net_pads:
            if not is_pth and fl != lyr:
                continue
            if math.hypot(ex - px, ey - py) <= pr + 0.35:
                touches_pad = True
                break
        if not touches_pad:
            return True
    return False


def _detect_elastic_heal(
    snap: dict[str, Any],
    selected_refs: list[str],
) -> dict[str, Any] | None:
    """Detector 0 (Elastic Move): When the user drags or rotates an already-routed footprint, leaving
    disconnected/dangling local track stubs, immediately offer `Heal N broken nets on REF`!"""
    fp_meta = snap["fp_meta"]
    prev_poses = snap.get("prev_fp_poses") or {}
    tracks_by_net = snap.get("tracks_by_net") or {}
    vias_by_net = snap.get("vias_by_net") or {}

    sel_onboard = [
        r for r in selected_refs if r in fp_meta and not fp_meta[r]["is_offboard"] and not fp_meta[r]["is_mech"]
    ]
    if not sel_onboard:
        return None

    moved_refs: list[str] = []
    broken_nets: list[str] = []
    broken_net_set: set[str] = set()
    old_poses_used: dict[str, tuple[float, float, float]] = {}
    win_xs: list[float] = []
    win_ys: list[float] = []

    for ref in sel_onboard:
        m = fp_meta[ref]
        cur_x, cur_y, cur_rot = m["x_mm"], m["y_mm"], m["rotation_deg"]
        prev = prev_poses.get(ref)
        did_move = False
        prev_was_offboard = False
        prev_routed_nets: frozenset[str] = frozenset()
        prev_xy = (cur_x, cur_y)
        if prev is not None:
            px, py, prot = float(prev[0]), float(prev[1]), float(prev[2])
            prev_was_offboard = bool(prev[3]) if len(prev) >= 4 else False
            prev_routed_nets = prev[4] if len(prev) >= 5 else frozenset()
            prev_xy = (px, py)
            # NEVER false-positive Elastic Heal on a brand-new part just dragged in from the off-board ratsnest!
            if prev_was_offboard:
                continue
            if math.hypot(cur_x - px, cur_y - py) >= 0.4 or _angle_diff_deg(cur_rot, prot) >= 5.0:
                did_move = True
                old_poses_used[ref] = (px, py, prot)

        ref_broken: list[str] = []
        for p in m["pads"]:
            net = p["net"]
            if _is_unconnected_net(net) or is_gnd_net(net):
                continue
            trs = tracks_by_net.get(net) or []
            if not trs:
                continue
            if _pad_touches_any_track(p, m["layer"], trs):
                continue
            # Pad is disconnected from an existing routed net!
            # Only trigger Elastic Heal if EITHER:
            # 1) This pad's net WAS previously connected to copper before the drag (`net in prev_routed_nets`), OR
            # 2) There is a genuine orphaned dangling stub right near the old/current pose!
            # (Never fire on a global power rail like +5V/+12V just because tracks exist elsewhere on the board!)
            is_global_pwr = _is_global_power_net(net) or is_power_net(net)
            was_routed_before = did_move and (net in prev_routed_nets)
            stub_radius = 4.5 if is_global_pwr else 6.5
            has_stub = _has_dangling_stub_near_fp(
                net,
                fp_meta,
                prev_xy if did_move else (cur_x, cur_y),
                trs,
                vias_by_net.get(net) or [],
                search_radius_mm=stub_radius,
            ) or (
                did_move
                and _has_dangling_stub_near_fp(
                    net,
                    fp_meta,
                    (cur_x, cur_y),
                    trs,
                    vias_by_net.get(net) or [],
                    search_radius_mm=stub_radius,
                )
            )
            if (was_routed_before and not is_global_pwr) or has_stub:
                if net not in broken_net_set:
                    broken_net_set.add(net)
                    broken_nets.append(net)
                ref_broken.append(net)

        if ref_broken:
            moved_refs.append(ref)
            b = m["bbox"]
            win_xs.extend([b[0], b[2]])
            win_ys.extend([b[1], b[3]])
            if ref in old_poses_used:
                ox, oy, _ = old_poses_used[ref]
                dx, dy = ox - cur_x, oy - cur_y
                win_xs.extend([b[0] + dx, b[2] + dx])
                win_ys.extend([b[1] + dy, b[3] + dy])

    if not broken_nets or not moved_refs:
        return None

    anchor_ref = moved_refs[0]
    ax, ay = fp_meta[anchor_ref]["x_mm"], fp_meta[anchor_ref]["y_mm"]
    heal_window = (
        round(min(win_xs) - 6.0, 2),
        round(min(win_ys) - 6.0, 2),
        round(max(win_xs) + 6.0, 2),
        round(max(win_ys) + 6.0, 2),
    )
    n_cnt = len(broken_nets)
    net_word = "net" if n_cnt == 1 else "nets"
    ref_lbl = ", ".join(moved_refs[:3])
    net_preview = ", ".join(broken_nets[:4]) + (f", +{n_cnt - 4}" if n_cnt > 4 else "")
    summary = f"Heal {n_cnt} broken {net_word} on {ref_lbl} ({net_preview})"

    return {
        "kind": "elastic_heal",
        "title": "Elastic Heal",
        "stage": "placed",
        "summary": summary,
        "anchor_ref": anchor_ref,
        "anchor_xy": (ax, ay),
        "parts": moved_refs[1:],
        "moves": [],
        "routes": [],
        "local_nets": broken_nets,
        "broken_nets": broken_nets,
        "heal_window": heal_window,
        "old_poses": old_poses_used,
        "dismissal_key": _make_dismissal_key("elastic_heal", [*moved_refs, *broken_nets], (ax, ay)),
    }


# ---------------------------------------------------------------------------
# Detector B — Support Passive / Decoupling Autocomplete
# ---------------------------------------------------------------------------


def _seg_intersects_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    box: tuple[float, float, float, float],
) -> bool:
    """Liang-Barsky test: True if segment (x1, y1)-(x2, y2) passes through axis-aligned `box`."""
    bx0, by0, bx1, by1 = box
    dx, dy = x2 - x1, y2 - y1
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, x1 - bx0),
        (dx, bx1 - x1),
        (-dy, y1 - by0),
        (dy, by1 - y1),
    ):
        if abs(p) <= 1e-12:
            if q < 0.0:
                return False
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return t0 <= t1


def _segments_cross(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
) -> bool:
    """True iff open/closed 2D line segments a1-a2 and b1-b2 properly cross each other."""
    def _ccw(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    d1 = _ccw(b1, b2, a1)
    d2 = _ccw(b1, b2, a2)
    d3 = _ccw(a1, a2, b1)
    d4 = _ccw(a1, a2, b2)
    return ((d1 > 1e-6 and d2 < -1e-6) or (d1 < -1e-6 and d2 > 1e-6)) and (
        (d3 > 1e-6 and d4 < -1e-6) or (d3 < -1e-6 and d4 > 1e-6)
    )


_DIFF_PAIR_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("+", "-"),
    ("_P", "_N"),
    ("_DP", "_DN"),
    ("_H", "_L"),
    ("_POS", "_NEG"),
    ("DP", "DM"),
    ("D+", "D-"),
)


# Universal industry-standard differential serial/high-speed bus tokens (no board-specific blocklists!)
_STD_DIFF_PROTOCOL_RE = re.compile(
    r"(?:^|[^A-Z0-9])(USB\w*|USBD\w*|CAN\w*|RS485\w*|RS422\w*|LVDS\w*|ETH\w*|MDI\w*|"
    r"HDMI\w*|MIPI\w*|PCIE\w*|SATA\w*|DSI\w*|CSI\w*|SERDES\w*|DIFF\w*|TMDS\w*|SGMII\w*|"
    r"LAN\w*|PHY\w*|DP|DM)(?:[^A-Z0-9]|$)",
    re.IGNORECASE,
)
_DIFF_NETCLASS_RE = re.compile(
    r"(diff|usb|lvds|can|eth|hdmi|mipi|pcie|sata|rs485|rs422|90\s*ohm|100\s*ohm|impedance)",
    re.IGNORECASE,
)


def _declared_diff_pair_nets(board: Any, net_names: Iterable[str]) -> set[str]:
    """Read KiCad's own `.kicad_pro` NetClass declarations to find nets explicitly assigned to a
    differential-pair NetClass on this board (works for any custom net naming scheme on any board)."""
    if board is None:
        return set()
    try:
        from tools.design_rules import load_project_rules_dict, resolve_net_rule

        proj = load_project_rules_dict(board)
    except Exception:
        return set()
    ncs = proj.get("netclasses") or {}
    if len(ncs) <= 1:
        return set()
    dflt = ncs.get("Default") or {}
    dflt_gap = float(dflt.get("diff_pair_gap_mm") or 0.2)
    dflt_w = float(dflt.get("diff_pair_width_mm") or 0.2)

    declared: set[str] = set()
    for n in net_names:
        try:
            rule = resolve_net_rule(proj, n)
        except Exception:
            continue
        cname = str(rule.get("netclass") or "Default")
        if cname == "Default":
            continue
        # Explicit diff-pair NetClass if its name indicates differential/impedance OR its diff_pair_gap
        # was explicitly tuned narrower/different from Default (excluding pure power classes with wide tracks).
        c_gap = float(rule.get("diff_pair_gap_mm") or dflt_gap)
        c_w = float(rule.get("diff_pair_width_mm") or dflt_w)
        is_named_diff = bool(_DIFF_NETCLASS_RE.search(cname))
        has_custom_dp = (abs(c_gap - dflt_gap) > 1e-3 or abs(c_w - dflt_w) > 1e-3) and c_w <= 0.45
        if is_named_diff or has_custom_dp:
            declared.add(n)
    return declared


def _pad_edge_side(px: float, py: float, bbox: tuple[float, float, float, float]) -> str:
    """Return which side ('W', 'E', 'N', 'S') of `bbox` a pad lies closest to."""
    x0, y0, x1, y1 = bbox
    dists = [
        (abs(px - x0), "W"),
        (abs(x1 - px), "E"),
        (abs(py - y0), "N"),
        (abs(y1 - py), "S"),
    ]
    return min(dists, key=lambda it: it[0])[1]


def _pair_endpoints_are_coupled(
    pos_net: str,
    neg_net: str,
    fp_meta: dict[str, dict[str, Any]] | None,
) -> bool:
    """Pure physical topology guard: a coupled differential pair shares >= 1 common component where
    the pos/neg pads sit adjacent on the same edge (<= 4.5 mm), and any non-shared endpoints are
    symmetric paired 2-pin passives within <= 6.5 mm (e.g. series resistors/caps)."""
    if not fp_meta:
        return True
    pos_pads_by_ref: dict[str, list[tuple[float, float]]] = defaultdict(list)
    neg_pads_by_ref: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for ref, m in fp_meta.items():
        if m.get("is_mech"):
            continue
        for p in m.get("pads") or ():
            pn = p.get("net")
            if pn == pos_net:
                pos_pads_by_ref[ref].append((float(p["x_mm"]), float(p["y_mm"])))
            elif pn == neg_net:
                neg_pads_by_ref[ref].append((float(p["x_mm"]), float(p["y_mm"])))

    pos_refs = set(pos_pads_by_ref.keys())
    neg_refs = set(neg_pads_by_ref.keys())
    common = pos_refs & neg_refs
    if not common:
        return False

    # Count common components that have adjacent pos/neg pads on the same edge (<= 4.5 mm)
    adjacent_common_count = 0
    for cref in common:
        cm = fp_meta[cref]
        cb = cm.get("bbox")
        is_multi_pin = len(cm.get("pads") or ()) >= 8
        found_adj = False
        for px, py in pos_pads_by_ref[cref]:
            for nx, ny in neg_pads_by_ref[cref]:
                if math.hypot(px - nx, py - ny) > 4.5:
                    continue
                if is_multi_pin and cb is not None:
                    if _pad_edge_side(px, py, cb) != _pad_edge_side(nx, ny, cb):
                        continue
                found_adj = True
                break
            if found_adj:
                break
        if found_adj:
            adjacent_common_count += 1
    if adjacent_common_count == 0:
        return False

    # Non-common endpoints:
    # - If >= 2 common components already share adjacent pads (e.g. CAN transceiver U5 <-> connectors J2/J3),
    #   allow nearby 2-pin termination/bias passives (e.g. 120R R13 + jumper JP4) within 10 mm of each other.
    # - Otherwise require tight symmetric 2-pin mates (e.g. series resistors R5 & R6) within 6.5 mm.
    pos_only = pos_refs - common
    neg_only = neg_refs - common
    if not pos_only and not neg_only:
        return True
    if len(pos_only) != len(neg_only):
        return False
    max_mate_dist = 10.0 if adjacent_common_count >= 2 else 6.5
    for pr in pos_only:
        pm = fp_meta[pr]
        if len(pm.get("pads") or ()) > 3:
            return False
        mates = [
            nr
            for nr in neg_only
            if len(fp_meta[nr].get("pads") or ()) <= 3
            and (
                (pm.get("is_offboard") and fp_meta[nr].get("is_offboard"))
                or math.hypot(pm["x_mm"] - fp_meta[nr]["x_mm"], pm["y_mm"] - fp_meta[nr]["y_mm"]) <= max_mate_dist
            )
        ]
        if not mates:
            return False
    return True


def _split_diff_pairs(
    net_names: Iterable[str],
    *,
    fp_meta: dict[str, dict[str, Any]] | None = None,
    board: Any = None,
) -> tuple[list[tuple[str, str, str]], list[str]]:
    """Split `net_names` into `(diff_pairs, single_ended)` from first principles:
    1) Explicit KiCad NetClass diff-pair rules on `board` (handles any custom net naming), OR
    2) Universal industry differential protocols (USB, CAN, RS485, LVDS, ETH, HDMI, MIPI, PCIe, SATA),
    BOTH gated by physical endpoint coupling & same-edge pad adjacency (zero board-specific word lists)."""
    nets = [str(n).strip() for n in net_names if str(n).strip()]
    declared_dp = _declared_diff_pair_nets(board, nets)
    by_upper = {n.upper(): n for n in nets}
    used: set[str] = set()
    pairs: list[tuple[str, str, str]] = []

    for n in sorted(nets):
        if n in used:
            continue
        nu = n.upper()
        for pos_suf, neg_suf in _DIFF_PAIR_SUFFIXES:
            if len(nu) <= len(pos_suf) or not nu.endswith(pos_suf):
                continue
            base_u = nu[: -len(pos_suf)]
            base_clean = base_u.strip("/_ -")
            if not any(ch.isalpha() for ch in base_clean) or is_power_net(n):
                continue
            mate_u = base_u + neg_suf
            mate = by_upper.get(mate_u)
            if not mate or mate == n or mate in used:
                continue
            is_declared = (n in declared_dp) and (mate in declared_dp)
            is_std_protocol = bool(_STD_DIFF_PROTOCOL_RE.search(base_clean))
            if not (is_declared or is_std_protocol):
                continue
            if not _pair_endpoints_are_coupled(n, mate, fp_meta):
                continue
            base_orig = n[: len(n) - len(pos_suf)]
            pairs.append((f"{base_orig}*", n, mate))
            used.add(n)
            used.add(mate)
            break

    singles = [n for n in nets if n not in used]
    return pairs, singles


def _local_copper_obstacles(
    snap: dict[str, Any] | None,
    center_xy: tuple[float, float],
    radius_mm: float = 16.0,
) -> tuple[list[tuple[str, str, float, float, float, float, float]], list[tuple[str, float, float, float]]]:
    """Collect nearby existing copper tracks & vias within `radius_mm` of `center_xy` so placement
    never drops an SMD/PTH pad directly onto an unrelated routed trace or via."""
    if not snap:
        return [], []
    cx, cy = center_xy
    x0, y0, x1, y1 = cx - radius_mm, cy - radius_mm, cx + radius_mm, cy + radius_mm
    local_tracks: list[tuple[str, str, float, float, float, float, float]] = []
    for net, trs in (snap.get("tracks_by_net") or {}).items():
        for tr in trs:
            sx, sy, ex, ey = tr["sx"], tr["sy"], tr["ex"], tr["ey"]
            if (ex if sx <= ex else sx) < x0 or (sx if sx <= ex else ex) > x1:
                continue
            if (ey if sy <= ey else sy) < y0 or (sy if sy <= ey else ey) > y1:
                continue
            local_tracks.append((net, str(tr.get("layer") or "F.Cu"), float(tr.get("width_mm") or 0.2), sx, sy, ex, ey))
    local_vias: list[tuple[str, float, float, float]] = []
    for net, vs in (snap.get("vias_by_net") or {}).items():
        for vx, vy, vr in vs:
            if x0 <= vx <= x1 and y0 <= vy <= y1:
                local_vias.append((net, vx, vy, vr))
    return local_tracks, local_vias


def _pad_copper_short_penalty(
    cand_pads: list[dict[str, Any]],
    fp_layer: str,
    local_tracks: list[tuple[str, str, float, float, float, float, float]],
    local_vias: list[tuple[str, float, float, float]],
) -> float:
    """Return heavy penalty if any candidate pad overlaps an existing OTHER-net track or via."""
    if not local_tracks and not local_vias:
        return 0.0
    penalty = 0.0
    for p in cand_pads:
        pnet = p.get("net") or ""
        px, py, pr = float(p["x_mm"]), float(p["y_mm"]), float(p.get("radius_mm") or 0.4)
        is_pth = bool(p.get("is_pth", False))
        for tnet, tlayer, tw, sx, sy, ex, ey in local_tracks:
            if tnet == pnet:
                continue
            if not is_pth and tlayer != fp_layer:
                continue
            clr = pr + 0.5 * tw + 0.22
            if sx <= ex:
                if px < sx - clr or px > ex + clr:
                    continue
            else:
                if px < ex - clr or px > sx + clr:
                    continue
            if sy <= ey:
                if py < sy - clr or py > ey + clr:
                    continue
            else:
                if py < ey - clr or py > sy + clr:
                    continue
            if _pt_seg_dist(px, py, sx, sy, ex, ey) < clr:
                penalty += 28.0
                break
        for vnet, vx, vy, vr in local_vias:
            if vnet == pnet:
                continue
            vclr = pr + vr + 0.25
            if abs(px - vx) >= vclr or abs(py - vy) >= vclr:
                continue
            if math.hypot(px - vx, py - vy) < vclr:
                penalty += 28.0
                break
    return penalty


def _seed_passive_near_anchor_pin(
    pm: dict[str, Any],
    anchor_meta: dict[str, Any],
    target_pad: dict[str, Any],
    shared_net: str,
    board_bbox: tuple[float, float, float, float] | None,
    obstacles: list[tuple[float, float, float, float, set[str]]],
    keepouts: list[dict[str, Any]],
    dest_hint_xy: tuple[float, float] | None = None,
    local_copper: tuple[list[tuple[str, str, float, float, float, float, float]], list[tuple[str, float, float, float]]] | None = None,
    *,
    prefer_alternate_side: bool = False,
    min_gap_override: float | None = None,
    edge_margin_override: float | None = None,
    align_grid_mm: float = 0.0,
    target_layer: str | None = None,
    sibling_poses: list[tuple[str, float, float, float]] | None = None,
    side_order_shift: int = 0,
    tangent_sign: float = 1.0,
) -> tuple[float, float, float, tuple[float, float, float, float], list[dict[str, Any]]] | None:
    """Find a fast, collision-free, space- and rotation-aware seed pose next to `anchor_meta`.

    - Scores ALL shared non-GND nets between `pm` and `anchor_meta` (critical for multi-pin ESD/diff-pair
      packages like USBLC6 D4 where `/USB+` and `/USB-` MUST face the connector in parallel with zero twist!).
    - Reserves realistic breakout/routing channels (`1.0-1.2 mm` min gap for multi-pin/large parts,
      falling back to `0.55 mm` only if tightly packed).
    - Strongly penalizes IC-body crossings, cross-pin paths, and backwards package orientations,
      and rewards output pads facing toward downstream destinations (e.g. `R5/R6 -> U3`).
    """
    ax, ay = anchor_meta["x_mm"], anchor_meta["y_mm"]
    ab = anchor_meta["bbox"]
    tx, ty = target_pad["x_mm"], target_pad["y_mm"]
    orig_pos = (pm["x_mm"], pm["y_mm"])
    orig_rot = pm["rotation_deg"]
    orig_bb = pm["bbox"]
    eff_layer = target_layer if target_layer in ("F.Cu", "B.Cu") else str(pm.get("layer") or "F.Cu")
    is_backside = eff_layer == "B.Cu" and str(pm.get("layer") or "F.Cu") != "B.Cu" and not pm.get("has_pth")
    sides = {"B.Cu"} if is_backside else pm["sides"]
    pw = max(orig_bb[2] - orig_bb[0], 0.8)
    ph = max(orig_bb[3] - orig_bb[1], 0.8)
    half_max = 0.5 * max(pw, ph)
    half_min = 0.5 * min(pw, ph)

    # All shared non-GND nets between `pm` and `anchor_meta` (for true multi-pin / diff-pair rotation alignment!)
    anchor_pads_by_net: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ap in anchor_meta["pads"]:
        anet = ap["net"]
        if anet and not _is_unconnected_net(anet) and not is_gnd_net(anet):
            anchor_pads_by_net[anet].append(ap)
    pm_shared_nets = sorted(n for n in pm["nets"] if n in anchor_pads_by_net)
    if shared_net and shared_net not in pm_shared_nets and shared_net in anchor_pads_by_net:
        pm_shared_nets.insert(0, shared_net)
    is_multi_shared = len(pm_shared_nets) >= 2

    # When sharing >= 2 nets (e.g. D4 sharing /USB+ and /USB- with J2), center the target on the centroid of those anchor pins!
    if is_multi_shared:
        all_shared_apads = [ap for sn in pm_shared_nets for ap in anchor_pads_by_net[sn]]
        tx = sum(ap["x_mm"] for ap in all_shared_apads) / len(all_shared_apads)
        ty = sum(ap["y_mm"] for ap in all_shared_apads) / len(all_shared_apads)

    # Shrunk anchor interior box for IC-body crossing detection
    ab_w = ab[2] - ab[0]
    ab_h = ab[3] - ab[1]
    shrink_x = min(0.45, ab_w * 0.2)
    shrink_y = min(0.45, ab_h * 0.2)
    inner_ab = (ab[0] + shrink_x, ab[1] + shrink_y, ab[2] - shrink_x, ab[3] - shrink_y)
    shared_net_set = set(pm_shared_nets) or {shared_net}
    other_anchor_pads = [
        op
        for op in anchor_meta["pads"]
        if op["net"] not in shared_net_set and not _is_unconnected_net(op["net"])
    ]

    # Determine primary outward side of target pin(s) relative to anchor bbox
    side_dists = [
        (abs(tx - ab[0]), (-1.0, 0.0)),
        (abs(ab[2] - tx), (1.0, 0.0)),
        (abs(ty - ab[1]), (0.0, -1.0)),
        (abs(ab[3] - ty), (0.0, 1.0)),
    ]
    side_dists.sort(key=lambda item: item[0])
    if prefer_alternate_side and len(side_dists) >= 3:
        # Pareto "Open Edge" mode: prefer an orthogonal side (2nd/3rd closest) to leave the primary side open for bus escape
        side_dists = [side_dists[1], side_dists[2], side_dists[0], side_dists[3]]
    elif side_order_shift and len(side_dists) == 4:
        sh = int(side_order_shift) % 4
        side_dists = side_dists[sh:] + side_dists[:sh]
    primary_nx, primary_ny = side_dists[0][1]

    # Space-aware clearances: leave real breakout channels around multi-pin/large footprints
    large_or_multipin = (
        len(anchor_meta["pads"]) >= 4
        or len(pm["pads"]) >= 4
        or max(pw, ph) >= 5.0
    )
    preferred_gap = float(min_gap_override) if min_gap_override is not None else (1.05 if large_or_multipin else 0.75)
    eff_edge_margin = float(edge_margin_override) if edge_margin_override is not None else 0.55

    cand_centers: list[tuple[float, float]] = []
    seen_c: set[tuple[int, int]] = set()

    def _add_c(x: float, y: float) -> None:
        if align_grid_mm > 0.0:
            x = round(x / align_grid_mm) * align_grid_mm
            y = round(y / align_grid_mm) * align_grid_mm
        k = (round(x * 10), round(y * 10))
        if k not in seen_c:
            seen_c.add(k)
            cand_centers.append((round(x, 3), round(y, 3)))

    # Backside (B.Cu) mode: prioritize centers directly behind the anchor's target pad(s) first!
    if is_backside:
        for bdx, bdy in (
            (0.0, 0.0),
            (0.8, 0.0),
            (-0.8, 0.0),
            (0.0, 0.8),
            (0.0, -0.8),
            (1.6, 0.0),
            (-1.6, 0.0),
            (0.0, 1.6),
            (0.0, -1.6),
            (1.4, 1.4),
            (-1.4, 1.4),
            (1.4, -1.4),
            (-1.4, -1.4),
        ):
            _add_c(tx + bdx, ty + bdy)

    # Aligned column/row candidate centers from already-placed siblings (snaps passives into crisp EE banks!)
    pm_pfx = _ref_prefix(pm["ref"])
    sib_list = list(sibling_poses or ())
    if sib_list and not is_backside:
        step_x = max(pw, ph) + max(0.65, preferred_gap * 0.7)
        step_y = min(pw, ph) + max(0.65, preferred_gap * 0.7)
        for spfx, sx_s, sy_s, _srot in sib_list:
            if spfx == pm_pfx:
                _add_c(sx_s, ty)
                _add_c(tx, sy_s)
                _add_c(sx_s, sy_s + tangent_sign * step_y)
                _add_c(sx_s, sy_s - tangent_sign * step_y)
                _add_c(sx_s + tangent_sign * step_x, sy_s)
                _add_c(sx_s - tangent_sign * step_x, sy_s)

    # Fast-mode flag for secondary Pareto candidate generation (fewer redundant outer rings)
    fast_alt = prefer_alternate_side or is_backside or (min_gap_override is not None) or (align_grid_mm > 0.0) or bool(side_order_shift)
    gaps = (
        (max(1.2, preferred_gap + 0.15), 2.3, 3.6, 5.2, 7.2)
        if fast_alt and large_or_multipin
        else (max(0.85, preferred_gap + 0.1), 1.8, 3.0, 4.6)
        if fast_alt
        else (max(1.2, preferred_gap + 0.15), 2.1, 3.1, 4.3, 5.6, 7.2, 9.0)
        if large_or_multipin
        else (max(0.85, preferred_gap + 0.1), 1.6, 2.5, 3.6, 5.0, 6.8)
    )
    base_tangents = (0.0, -1.6, 1.6, -3.4, 3.4, -5.6, 5.6) if fast_alt else (0.0, -1.4, 1.4, -2.8, 2.8, -4.6, 4.6, -6.8, 6.8)
    tangents = tuple(t * (1.0 if tangent_sign >= 0 else -1.0) for t in base_tangents)
    half_dims = (half_min,) if abs(half_max - half_min) < 0.25 else (half_min, half_max)
    for _, (nx, ny) in side_dists:
        for gap in gaps:
            for half_dim in half_dims:
                if nx < 0:
                    bx = ab[0] - gap - half_dim
                    for off_t in tangents:
                        _add_c(bx, ty + off_t)
                elif nx > 0:
                    bx = ab[2] + gap + half_dim
                    for off_t in tangents:
                        _add_c(bx, ty + off_t)
                elif ny < 0:
                    by = ab[1] - gap - half_dim
                    for off_t in tangents:
                        _add_c(tx + off_t, by)
                else:
                    by = ab[3] + gap + half_dim
                    for off_t in tangents:
                        _add_c(tx + off_t, by)

    # Radial fallback ring around target pin
    for r in (2.4, 3.8, 5.4, 7.4, 9.6):
        for k in range(12):
            ang = k * (2.0 * math.pi / 12.0)
            _add_c(tx + r * math.cos(ang), ty + r * math.sin(ang))

    # Pre-filter obstacles to local neighborhood around (tx, ty) for sub-50ms Pareto candidate search
    local_obstacles = [
        ob for ob in obstacles
        if ob[2] >= tx - 18.0 and ob[0] <= tx + 18.0 and ob[3] >= ty - 18.0 and ob[1] <= ty + 18.0
    ]

    def _search_with_gap(min_gap_mm: float) -> tuple[float, float, float, tuple[float, float, float, float], list[dict[str, Any]]] | None:
        best: tuple[float, float, float, float, tuple[float, float, float, float], list[dict[str, Any]]] | None = None
        best_clean = False
        early_thresh = 2.6 + (1.8 if prefer_alternate_side else 0.0) + max(0.0, min_gap_mm - 0.8) * 1.6
        for c_idx, (cx, cy) in enumerate(cand_centers):
            for rot in (0.0, 90.0, 180.0, 270.0):
                cand_bb = _transform_bbox(orig_bb, orig_pos, orig_rot, (cx, cy), rot)
                if not _pose_is_clear(
                    cand_bb,
                    sides,
                    board_bbox,
                    local_obstacles,
                    keepouts,
                    min_gap_mm=min_gap_mm,
                    edge_margin_mm=eff_edge_margin,
                ):
                    continue
                cand_pads = _transform_pads(pm["pads"], orig_pos, orig_rot, (cx, cy), rot)

                # Score ALL shared nets between `pm` and `anchor_meta`
                airwires: list[tuple[tuple[float, float], tuple[float, float]]] = []
                total_pad_d = 0.0
                inward_dists: list[float] = []
                for sn in pm_shared_nets:
                    spads = [p for p in cand_pads if p["net"] == sn]
                    apads = anchor_pads_by_net.get(sn) or []
                    if not spads or not apads:
                        continue
                    best_pair = min(
                        ((p, ap, math.hypot(p["x_mm"] - ap["x_mm"], p["y_mm"] - ap["y_mm"])) for p in spads for ap in apads),
                        key=lambda item: item[2],
                    )
                    bp, bap, bd = best_pair
                    total_pad_d += bd
                    inward_dists.append(bd)
                    airwires.append(((bp["x_mm"], bp["y_mm"]), (bap["x_mm"], bap["y_mm"])))

                avg_pad_d = (total_pad_d / len(airwires)) if airwires else math.hypot(cx - tx, cy - ty)

                # Multi-pin diff-pair / signal crossing & straight-line alignment check!
                crossing_penalty = 0.0
                bend_penalty = 0.0
                for i in range(len(airwires)):
                    p1, p2 = airwires[i]
                    bend_penalty += 0.35 * min(abs(p1[0] - p2[0]), abs(p1[1] - p2[1]))
                    if _seg_intersects_box(p1[0], p1[1], p2[0], p2[1], inner_ab):
                        crossing_penalty += 15.0
                    for op in other_anchor_pads:
                        if _pt_seg_dist(op["x_mm"], op["y_mm"], p1[0], p1[1], p2[0], p2[1]) <= op["radius_mm"] + 0.5:
                            crossing_penalty += 5.0
                    for j in range(i + 1, len(airwires)):
                        q1, q2 = airwires[j]
                        if _segments_cross(p1, p2, q1, q2):
                            crossing_penalty += 25.0

                # Reward matching pads facing INWARD toward anchor, and output pads facing OUTWARD!
                other_pads = [p for p in cand_pads if p["net"] not in shared_net_set and not is_gnd_net(p["net"])]
                if not other_pads:
                    other_pads = [p for p in cand_pads if p["net"] not in shared_net_set]
                facing_penalty = 0.0
                if other_pads and inward_dists:
                    in_mean = sum(inward_dists) / len(inward_dists)
                    out_dists = [math.hypot(p["x_mm"] - tx, p["y_mm"] - ty) for p in other_pads]
                    out_mean = sum(out_dists) / len(out_dists)
                    if in_mean > out_mean - 0.05:
                        facing_penalty += 6.0 if is_multi_shared else 3.0
                    # Bonus when input pads face anchor AND output pads align along outward primary direction!
                    if is_multi_shared:
                        in_pads = [p for p in cand_pads if p["net"] in shared_net_set]
                        if in_pads:
                            in_cx = sum(p["x_mm"] for p in in_pads) / len(in_pads)
                            in_cy = sum(p["y_mm"] for p in in_pads) / len(in_pads)
                            out_cx = sum(p["x_mm"] for p in other_pads) / len(other_pads)
                            out_cy = sum(p["y_mm"] for p in other_pads) / len(other_pads)
                            vx, vy = out_cx - in_cx, out_cy - in_cy
                            vlen = math.hypot(vx, vy)
                            if vlen > 0.1:
                                dot = (vx * primary_nx + vy * primary_ny) / vlen
                                # dot == +1 means input pins face anchor & output pins point straight outward!
                                facing_penalty -= 2.5 * dot

                # Destination-facing bonus (e.g. R5/R6 output pad pointing straight toward U3, or D3 toward U1!)
                dest_bonus = 0.0
                if dest_hint_xy is not None and other_pads:
                    dx_h, dy_h = dest_hint_xy
                    d_out = min(math.hypot(p["x_mm"] - dx_h, p["y_mm"] - dy_h) for p in other_pads)
                    d_in = min(
                        (math.hypot(p["x_mm"] - dx_h, p["y_mm"] - dy_h) for p in cand_pads if p["net"] in shared_net_set),
                        default=d_out,
                    )
                    if d_out + 0.1 < d_in:
                        dest_bonus -= 2.2
                    elif d_in + 0.1 < d_out:
                        dest_bonus += 1.4
                    # Mild positional pull so series passives sit on the destination-facing side of the anchor
                    d_anc_dest = math.hypot(tx - dx_h, ty - dy_h)
                    d_cand_dest = math.hypot(cx - dx_h, cy - dy_h)
                    dest_bonus += max(-1.2, min(1.2, 0.14 * (d_cand_dest - d_anc_dest)))

                # Crisp EE row/column alignment reward with already-placed cluster siblings
                align_bonus = 0.0
                if sib_list:
                    rot_axis = int(round(rot / 90.0)) % 2
                    for spfx, sx_s, sy_s, srot_s in sib_list:
                        if spfx != pm_pfx:
                            continue
                        s_axis = int(round(srot_s / 90.0)) % 2
                        same_col = abs(cx - sx_s) <= 0.2 and abs(cy - sy_s) <= 8.0
                        same_row = abs(cy - sy_s) <= 0.2 and abs(cx - sx_s) <= 8.0
                        if (same_col or same_row) and rot_axis == s_axis:
                            align_bonus = -1.6
                            break
                        if same_col or same_row:
                            align_bonus = min(align_bonus, -0.7)

                copper_penalty = 0.0
                if local_copper is not None:
                    copper_penalty = _pad_copper_short_penalty(
                        cand_pads,
                        eff_layer,
                        local_copper[0],
                        local_copper[1],
                    )
                center_d = math.hypot(cx - tx, cy - ty)
                out_dot = (cx - ax) * (tx - ax) + (cy - ay) * (ty - ay)
                side_bonus = -0.5 if out_dot > 0 else 0.5
                if prefer_alternate_side or side_order_shift:
                    # Reward placing along the chosen alternate side normal (primary_nx, primary_ny)
                    alt_dot = (cx - tx) * primary_nx + (cy - ty) * primary_ny
                    side_bonus = -1.8 if alt_dot > 0.2 else 1.4
                score = (
                    avg_pad_d
                    + 0.25 * center_d
                    + bend_penalty
                    + facing_penalty
                    + crossing_penalty
                    + copper_penalty
                    + side_bonus
                    + dest_bonus
                    + align_bonus
                )
                if best is None or score < best[0]:
                    best = (score, cx, cy, rot, cand_bb, cand_pads)
                    best_clean = (crossing_penalty == 0.0 and copper_penalty == 0.0)
            # Fast early-exit for 1-shared-net parts once a clean local minimum is found
            if not is_multi_shared and best is not None and (best_clean or c_idx >= 80):
                if best[0] < early_thresh or c_idx >= 48:
                    break
        if best is None:
            return None
        return (best[1], best[2], best[3], best[4], best[5])

    # Try space-aware gap first; relax progressively only if board area is tightly packed
    res = _search_with_gap(preferred_gap)
    if res is None and preferred_gap > 0.45:
        res = _search_with_gap(0.45)
    if res is None and preferred_gap > 0.28:
        res = _search_with_gap(0.28)
    return res


def _manhattan_preview_segments(
    p1: tuple[float, float],
    p2: tuple[float, float],
    net: str,
    anchor_center: tuple[float, float],
) -> list[dict[str, Any]]:
    x1, y1 = p1
    x2, y2 = p2
    if math.hypot(x2 - x1, y2 - y1) < 0.05:
        return []
    if abs(x2 - x1) <= 0.15 or abs(y2 - y1) <= 0.15:
        return [{"net": net, "x1": round(x1, 3), "y1": round(y1, 3), "x2": round(x2, 3), "y2": round(y2, 3)}]
    # Choose L-elbow farther from anchor IC body center so wire doesn't cross over IC
    acx, acy = anchor_center
    e1 = (x2, y1)
    e2 = (x1, y2)
    d1 = math.hypot(e1[0] - acx, e1[1] - acy)
    d2 = math.hypot(e2[0] - acx, e2[1] - acy)
    mx, my = e1 if d1 >= d2 else e2
    return [
        {"net": net, "x1": round(x1, 3), "y1": round(y1, 3), "x2": round(mx, 3), "y2": round(my, 3)},
        {"net": net, "x1": round(mx, 3), "y1": round(my, 3), "x2": round(x2, 3), "y2": round(y2, 3)},
    ]


def _is_protection_diode(ref: str, pm: dict[str, Any]) -> bool:
    if _ref_prefix(ref) != "D":
        return False
    return bool(_PROTECTION_DIODE_VAL_RE.search(str(pm.get("value") or "")))


def _detect_passive_autocomplete(
    snap: dict[str, Any],
    selected_refs: list[str],
) -> dict[str, Any] | None:
    """Detector B: Intelligent chain, protection, passive, and IC-cluster placement.

    Works on ANY on-board component:
    - ICs/regulators (`U*`, `VR*`, `PS*`, `IC*`): snaps local passives (inductors, catch diodes,
      feedback dividers) + true decoupling caps (`C*` on rail+GND), anchoring buck output caps
      near the series inductor's output pad when present.
    - Connectors (`J*`): walks up to 3 local signal/protection hops (e.g. `J1 -> F1 -> D9 -> D1`
      power protection chain, `J3 -> D5 + Q1 -> R7` pump driver, `J2 -> D4 -> R5/R6` USB ESD),
      including off-board TVS/protection diodes on the chain's output power rail.
    - Passives / diodes / fuses / FETs (`R*`, `C*`, `D*`, `F*`, `L*`, `FB*`, `Q*`): walks 1-2 local
      hops to preview & place the next connected component(s) straight out of the exit pad.
    """
    fp_meta = snap["fp_meta"]
    net_to_refs = snap["net_to_refs"]
    board_bbox = snap["board_bbox"]
    keepouts = snap["keepouts"]
    routed_pad_count = snap["routed_pad_count"]

    # ANY on-board non-mechanical footprint can serve as anchor (ICs, connectors, AND passives/diodes/fuses!)
    anchor_cands = [
        r
        for r in selected_refs
        if r in fp_meta and not fp_meta[r]["is_offboard"] and not fp_meta[r]["is_mech"]
    ]
    if not anchor_cands:
        return None
    anchor_cands.sort(
        key=lambda r: (0 if _ANCHOR_REF_RE.match(r) else 1, -len(fp_meta[r]["pads"]), _ref_sort_key(r))
    )
    anchor_ref = anchor_cands[0]
    anchor_meta = fp_meta[anchor_ref]
    ax, ay = anchor_meta["x_mm"], anchor_meta["y_mm"]

    # Non-GND nets present on anchor
    anchor_pads_by_net: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in anchor_meta["pads"]:
        net = p["net"]
        if not _is_unconnected_net(net) and not is_gnd_net(net):
            anchor_pads_by_net[net].append(p)
    if not anchor_pads_by_net:
        return None

    all_onboard_anchors = [
        r for r, m in fp_meta.items() if _ANCHOR_REF_RE.match(r) and not m["is_offboard"]
    ]
    anchor_pfx = _ref_prefix(anchor_ref)
    anchor_is_connector = anchor_pfx == "J"
    anchor_is_ic = bool(_ANCHOR_REF_RE.match(anchor_ref)) and not anchor_is_connector
    anchor_is_passive = not anchor_is_connector and not anchor_is_ic

    # Candidate record: (sort_key, ref, shared_net, parent_ref, hop_depth, dist_hint, needs_snap)
    candidates: list[tuple[tuple[int, int, float, int, tuple[str, int, str]], str, str, str, int, float, bool]] = []
    seen_p: set[str] = {anchor_ref}

    def _eligible_support_part(ref: str, *, allow_small_ic: bool = False) -> bool:
        if ref in seen_p or ref not in fp_meta:
            return False
        pm = fp_meta[ref]
        if pm["is_mech"]:
            return False
        # Only honor lock state for parts ALREADY placed on-board; never leave an off-board
        # ratsnest part stranded outside Edge.Cuts because of a stale lock flag.
        if pm["locked"] and not pm["is_offboard"]:
            return False
        if not pm["is_offboard"] and routed_pad_count.get(ref, 0) > 0:
            return False
        npads = len(pm["pads"])
        if _PASSIVE_REF_RE.match(ref) and 2 <= npads <= 6:
            return True
        if allow_small_ic and 3 <= npads <= 6 and _ANCHOR_REF_RE.match(ref):
            return True
        return False

    # 1) Multi-hop BFS along local non-wide-power-rail nets (discovers chains like J1->F1->D9->D1, J3->D5/Q1->R7, F1->D9)
    max_hops = 3 if anchor_is_connector else (2 if anchor_is_passive else 2)
    bfs_queue: list[tuple[str, int]] = [(anchor_ref, 0)]
    bfs_visited_nodes: set[str] = {anchor_ref}
    chain_terminal_power_rails: list[tuple[str, str, int]] = []  # (rail_net, parent_ref, hop_depth)

    while bfs_queue:
        cur_ref, depth = bfs_queue.pop(0)
        if depth >= max_hops:
            continue
        cur_meta = fp_meta[cur_ref]
        cur_nets = sorted(
            (n for n in cur_meta["nets"] if not _is_unconnected_net(n) and not is_gnd_net(n)),
            key=lambda n: (1 if (_is_global_power_net(n) or is_power_net(n)) else 0, n),
        )
        for net in cur_nets:
            refs_on_net = net_to_refs.get(net, set())
            is_wide_rail = (_is_global_power_net(net) or is_power_net(net)) and len(refs_on_net) >= 4
            if is_wide_rail:
                # If a power-input protection chain reached a power rail at hop >= 1 that the anchor
                # itself isn't already on (e.g. J1 -> F1 -> D9 -> +12V, NOT J3(+12V) -> D5 -> +12V),
                # attach any off-board TVS/protection diode on that rail right after D9!
                if depth >= 1 and (anchor_is_connector or anchor_is_passive) and net not in anchor_meta["nets"]:
                    chain_terminal_power_rails.append((net, cur_ref, depth + 1))
                continue
            if len(refs_on_net) > 8:
                continue
            for nb in sorted(refs_on_net, key=_ref_sort_key):
                if nb == cur_ref or nb in bfs_visited_nodes or nb not in fp_meta:
                    continue
                pm = fp_meta[nb]
                # Don't hop across a major multi-pin IC (>=8 pads) when walking a local chain
                if len(pm["pads"]) >= 8:
                    continue
                if not _eligible_support_part(nb, allow_small_ic=(depth == 0 and anchor_is_passive)):
                    continue
                is_off = pm["is_offboard"]
                # NEVER snatch or preview a component that is ALREADY placed on-board!
                if not is_off:
                    continue
                cur_xy = (cur_meta["x_mm"], cur_meta["y_mm"])
                dist_est = math.hypot(pm["x_mm"] - cur_xy[0], pm["y_mm"] - cur_xy[1])
                seen_p.add(nb)
                bfs_visited_nodes.add(nb)
                needs_snap = is_off or dist_est > 6.0
                area = round(pm["bbox_w"] * pm["bbox_h"], 1)
                sort_k = (depth, 0, -area, 0 if is_off else 1, _ref_sort_key(nb))
                candidates.append((sort_k, nb, net, cur_ref, depth + 1, dist_est, needs_snap))
                if len(pm["pads"]) <= 6:
                    bfs_queue.append((nb, depth + 1))

    # 1b) Power-input protection chain completion (e.g. J1 -> F1 -> D9 -> D1 TVS on +12V!)
    for rail_net, parent_ref, hop_d in chain_terminal_power_rails:
        for nb in sorted(net_to_refs.get(rail_net, set()), key=_ref_sort_key):
            if not _eligible_support_part(nb):
                continue
            pm = fp_meta[nb]
            if not pm["is_offboard"]:
                continue
            if not _is_protection_diode(nb, pm):
                continue
            other_nets = {pn for pn in pm["nets"] if pn != rail_net and not _is_unconnected_net(pn)}
            if not other_nets or not all(is_gnd_net(pn) for pn in other_nets):
                continue
            seen_p.add(nb)
            area = round(pm["bbox_w"] * pm["bbox_h"], 1)
            sort_k = (hop_d, 0, -area, 0, _ref_sort_key(nb))
            candidates.append((sort_k, nb, rail_net, parent_ref, hop_d, 99.0, True))

    # 2) Wide-rail decoupling capacitors for IC / regulator anchors (U*, VR*, PS*, IC*)
    if anchor_is_ic:
        ordered_anchor_nets = sorted(
            anchor_pads_by_net.items(),
            key=lambda kv: (1 if (_is_global_power_net(kv[0]) or is_power_net(kv[0])) else 0, kv[0]),
        )
        # If a series power inductor (L*) is in this cluster (e.g. L1: SW -> +5V), remember its output rail
        # so output decoupling caps anchor next to L1's output pad instead of crowding U1's GND tab!
        inductor_by_rail: dict[str, str] = {}
        for _, cref, cnet, _, _, _, _ in candidates:
            if _ref_prefix(cref) == "L":
                for ln in fp_meta[cref]["nets"]:
                    if ln != cnet and not _is_unconnected_net(ln) and not is_gnd_net(ln):
                        inductor_by_rail[ln] = cref

        for net, apads in ordered_anchor_nets:
            refs_on_net = net_to_refs.get(net, set())
            is_wide_rail = (_is_global_power_net(net) or is_power_net(net)) and len(refs_on_net) >= 4
            if not is_wide_rail:
                continue
            for ref in sorted(refs_on_net, key=_ref_sort_key):
                if not _eligible_support_part(ref):
                    continue
                pm = fp_meta[ref]
                if _ref_prefix(ref) != "C":
                    continue
                other_nets = {pn for pn in pm["nets"] if pn != net and not _is_unconnected_net(pn)}
                if not other_nets or not all(is_gnd_net(pn) for pn in other_nets):
                    continue

                is_off = pm["is_offboard"]
                # On a board-wide power rail (+3.3V, +5V, +12V, VCC), NEVER steal/move a capacitor that
                # is ALREADY placed on-board — only pull off-board (ratsnest) decoupling caps!
                if not is_off:
                    continue
                target_pad = min(apads, key=lambda ap: math.hypot(pm["x_mm"] - ap["x_mm"], pm["y_mm"] - ap["y_mm"]))
                dist_pin = math.hypot(pm["x_mm"] - target_pad["x_mm"], pm["y_mm"] - target_pad["y_mm"])

                seen_p.add(ref)
                needs_snap = is_off or dist_pin > 6.0
                area = round(pm["bbox_w"] * pm["bbox_h"], 1)
                parent_ref = inductor_by_rail.get(net, anchor_ref)
                hop_d = 2 if parent_ref != anchor_ref else 1
                sort_k = (hop_d, 1, -area, 0 if is_off else 1, _ref_sort_key(ref))
                candidates.append((sort_k, ref, net, parent_ref, hop_d, dist_pin, needs_snap))

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0])
    candidates = candidates[:8]  # Keep solve_cluster_layout strictly < 40 ms
    cand_refs = {c[1] for c in candidates}
    any_offboard = any(fp_meta[c[1]]["is_offboard"] for c in candidates)
    any_far = any(math.hypot(fp_meta[c[1]]["x_mm"] - ax, fp_meta[c[1]]["y_mm"] - ay) > 22.0 for c in candidates)
    any_needs_snap = any(c[6] for c in candidates)

    # Check if any nearby placed 2-pin passive is obviously backwards (matching pad faces AWAY from anchor pin)
    any_backtracked = False
    if not any_offboard and not any_far:
        for _sk, cref, cnet, _pref, _hd, _dh, _ns in candidates:
            pm = fp_meta[cref]
            if len(pm["pads"]) != 2:
                continue
            apads = anchor_pads_by_net.get(cnet)
            if not apads:
                continue
            tp = min(apads, key=lambda ap: math.hypot(pm["x_mm"] - ap["x_mm"], pm["y_mm"] - ap["y_mm"]))
            mp = [p for p in pm["pads"] if p["net"] == cnet]
            op = [p for p in pm["pads"] if p["net"] != cnet]
            if mp and op:
                d_match = min(math.hypot(p["x_mm"] - tp["x_mm"], p["y_mm"] - tp["y_mm"]) for p in mp)
                d_other = min(math.hypot(p["x_mm"] - tp["x_mm"], p["y_mm"] - tp["y_mm"]) for p in op)
                if d_match > d_other + 0.3:
                    any_backtracked = True
                    break

    # If every support part is ALREADY placed on-board nearby and properly oriented,
    # skip micro-nudging placement so Detector C jumps straight to Routing when unrouted nets exist!
    if not any_offboard and not any_far and not any_backtracked:
        vias_by_net = snap.get("vias_by_net") or {}
        if any(
            not _cluster_net_is_fully_routed(
                [
                    (p["x_mm"], p["y_mm"], p["radius_mm"], bool(p.get("is_pth", False)), fp_meta[cref]["layer"])
                    for cref in ({anchor_ref} | cand_refs)
                    for p in fp_meta[cref]["pads"]
                    if p["net"] == net
                ],
                snap["tracks_by_net"].get(net, []),
                vias_by_net.get(net, []),
            )
            for net in anchor_pads_by_net
            if sum(1 for cref in ({anchor_ref} | cand_refs) if net in fp_meta[cref]["nets"]) >= 2
        ):
            return None

    # Fixed obstacles: ALL placed on-board footprints outside {anchor_ref} U cand_refs (full board check, no blind spots!)
    all_onboard_obs: list[tuple[float, float, float, float, set[str]]] = []
    fixed_obstacles: list[tuple[float, float, float, float, set[str]]] = []
    for ref, m in fp_meta.items():
        if ref == anchor_ref or ref in cand_refs or m["is_offboard"]:
            continue
        b = m["bbox"]
        rec = (b[0], b[1], b[2], b[3], set(m["sides"]))
        all_onboard_obs.append(rec)
        if b[2] >= ax - 36.0 and b[0] <= ax + 36.0 and b[3] >= ay - 36.0 and b[1] <= ay + 36.0:
            fixed_obstacles.append(rec)

    # Obstacles list used during seeding (includes anchor + already seeded passives)
    seed_obstacles: list[tuple[float, float, float, float, set[str]]] = list(fixed_obstacles)
    ab = anchor_meta["bbox"]
    seed_obstacles.append((ab[0], ab[1], ab[2], ab[3], set(anchor_meta["sides"])))

    # Collect nearby existing copper tracks/vias so placement avoids shorting pads onto routed traces
    local_copper = _local_copper_obstacles(snap, (ax, ay), radius_mm=18.0)

    # Build working poses sequentially in hop order so chained parts (J1->F1->D9->D1, L1->C6/C13/C22)
    # seed right off their already-seeded parent's exit pad, with sibling alignment & downstream pull!
    dest_hint_by_ref: dict[str, tuple[float, float]] = {}
    for _sk, ref, shared_net, parent_ref, _hop_d, _dh, _ns in candidates:
        pm = fp_meta[ref]
        d_xy: tuple[float, float] | None = None
        # Pass 1: non-global signal exit net -> downstream on-board IC/part
        for other_net in pm["nets"]:
            if other_net == shared_net or is_gnd_net(other_net) or _is_global_power_net(other_net):
                continue
            pts_d = [
                (fp_meta[oref]["x_mm"], fp_meta[oref]["y_mm"])
                for oref in net_to_refs.get(other_net, set())
                if oref not in (ref, anchor_ref, parent_ref)
                and oref in fp_meta
                and not fp_meta[oref]["is_offboard"]
            ]
            if pts_d:
                d_xy = (sum(p[0] for p in pts_d) / len(pts_d), sum(p[1] for p in pts_d) / len(pts_d))
                break
        # Pass 2: power-rail exit net (e.g. D3 -> +5V -> U1) -> nearest on-board IC/regulator on that rail
        if d_xy is None:
            for other_net in pm["nets"]:
                if other_net == shared_net or is_gnd_net(other_net):
                    continue
                ic_pts = [
                    (fp_meta[oref]["x_mm"], fp_meta[oref]["y_mm"])
                    for oref in net_to_refs.get(other_net, set())
                    if oref not in (ref, anchor_ref, parent_ref)
                    and oref in fp_meta
                    and not fp_meta[oref]["is_offboard"]
                    and _ANCHOR_REF_RE.match(oref)
                ]
                if ic_pts:
                    d_xy = min(ic_pts, key=lambda p: math.hypot(p[0] - ax, p[1] - ay))
                    break
        if d_xy is not None:
            dest_hint_by_ref[ref] = d_xy

    working: dict[str, dict[str, Any]] = {}
    base_siblings: list[tuple[str, float, float, float]] = []
    for _sk, ref, shared_net, parent_ref, _hop_d, dist_hint, _needs_snap in candidates:
        pm = fp_meta[ref]
        # Resolve parent geometry (live anchor OR already-seeded parent in `working`)
        if parent_ref in working:
            parent_meta = working[parent_ref]
        else:
            parent_meta = fp_meta.get(parent_ref, anchor_meta)
        parent_matching_pads = [p for p in parent_meta["pads"] if p["net"] == shared_net]
        if not parent_matching_pads:
            parent_matching_pads = [p for p in anchor_meta["pads"] if p["net"] == shared_net]
        if not parent_matching_pads:
            continue
        target_pad = min(
            parent_matching_pads,
            key=lambda ap: math.hypot(pm["x_mm"] - ap["x_mm"], pm["y_mm"] - ap["y_mm"]),
        )
        dist_pin = math.hypot(pm["x_mm"] - target_pad["x_mm"], pm["y_mm"] - target_pad["y_mm"])
        dest_hint_xy = dest_hint_by_ref.get(ref)

        if pm["is_offboard"] or dist_pin > 4.0:
            seeded = _seed_passive_near_anchor_pin(
                pm,
                parent_meta,
                target_pad,
                shared_net,
                board_bbox,
                seed_obstacles,
                keepouts,
                dest_hint_xy=dest_hint_xy,
                local_copper=local_copper,
                sibling_poses=base_siblings,
            )
            if seeded is None and parent_meta is not anchor_meta:
                # Fallback to main anchor if parent's neighborhood is tightly packed
                a_pads = [p for p in anchor_meta["pads"] if p["net"] == shared_net]
                if a_pads:
                    seeded = _seed_passive_near_anchor_pin(
                        pm,
                        anchor_meta,
                        a_pads[0],
                        shared_net,
                        board_bbox,
                        seed_obstacles,
                        keepouts,
                        dest_hint_xy=dest_hint_xy,
                        local_copper=local_copper,
                        sibling_poses=base_siblings,
                    )
            if seeded is None:
                continue
            sx, sy, srot, sbb, spads = seeded
            base_siblings.append((_ref_prefix(ref), sx, sy, srot))
            working[ref] = {
                "ref": ref,
                "value": pm["value"],
                "x_mm": sx,
                "y_mm": sy,
                "rotation_deg": srot,
                "bbox": sbb,
                "sides": set(pm["sides"]),
                "locked": False,
                "pads": spads,
                "is_test_point": False,
                "shared_net": shared_net,
                "parent_ref": parent_ref,
                "was_seeded": True,
            }
            seed_obstacles.append((sbb[0], sbb[1], sbb[2], sbb[3], set(pm["sides"])))
        else:
            working[ref] = {
                "ref": ref,
                "value": pm["value"],
                "x_mm": pm["x_mm"],
                "y_mm": pm["y_mm"],
                "rotation_deg": pm["rotation_deg"],
                "bbox": pm["bbox"],
                "sides": set(pm["sides"]),
                "locked": False,
                "pads": list(pm["pads"]),
                "is_test_point": False,
                "shared_net": shared_net,
                "parent_ref": parent_ref,
                "was_seeded": False,
            }
            wb = pm["bbox"]
            seed_obstacles.append((wb[0], wb[1], wb[2], wb[3], set(pm["sides"])))

    if not working:
        return None

    # Diff-pair matched series passive alignment (e.g. R5 & R6 on USBD- / USBD+ coming out of D4):
    # align identical 2-pin pair resistors side-by-side at matching rotation facing their parent pins!
    all_working_nets = [n for ref in working for n in fp_meta[ref]["nets"] if not is_gnd_net(n)]
    dp_list, _ = _split_diff_pairs(all_working_nets, fp_meta=fp_meta, board=snap.get("board"))
    for _pat, p_net, n_net in dp_list:
        p_refs = [r for r in working if p_net in fp_meta[r]["nets"] and len(fp_meta[r]["pads"]) == 2]
        n_refs = [r for r in working if n_net in fp_meta[r]["nets"] and len(fp_meta[r]["pads"]) == 2]
        if len(p_refs) == 1 and len(n_refs) == 1 and p_refs[0] != n_refs[0]:
            ra, rb = p_refs[0], n_refs[0]
            wa, wb = working[ra], working[rb]
            if wa.get("parent_ref") == wb.get("parent_ref") and _ref_prefix(ra) == _ref_prefix(rb):
                pref = wa.get("parent_ref")
                pmeta = working.get(pref) or fp_meta.get(pref)
                if pmeta:
                    pa_pads = [p for p in pmeta["pads"] if p["net"] == wa["shared_net"]]
                    pb_pads = [p for p in pmeta["pads"] if p["net"] == wb["shared_net"]]
                    if pa_pads and pb_pads:
                        # Align both parts along the same axis/rotation perpendicular to the parent's paired pins
                        pad_a, pad_b = pa_pads[0], pb_pads[0]
                        dx_p = abs(pad_a["x_mm"] - pad_b["x_mm"])
                        dy_p = abs(pad_a["y_mm"] - pad_b["y_mm"])
                        if dy_p >= dx_p:
                            # Parent pins stacked vertically -> match X and align Y to each pin!
                            aligned_x = round(0.5 * (wa["x_mm"] + wb["x_mm"]), 3)
                            target_rot = wa["rotation_deg"]
                            # Check clearance before applying matched pair snap
                            other_obs = list(fixed_obstacles) + [
                                (m["bbox"][0], m["bbox"][1], m["bbox"][2], m["bbox"][3], set(m["sides"]))
                                for r2, m in working.items()
                                if r2 not in (ra, rb)
                            ] + [(ab[0], ab[1], ab[2], ab[3], set(anchor_meta["sides"]))]
                            pma, pmb = fp_meta[ra], fp_meta[rb]
                            # Ensure vertical pitch avoids overlap between ra and rb
                            ya, yb = pad_a["y_mm"], pad_b["y_mm"]
                            bba0 = _transform_bbox(pma["bbox"], (pma["x_mm"], pma["y_mm"]), pma["rotation_deg"], (aligned_x, ya), target_rot)
                            bbb0 = _transform_bbox(pmb["bbox"], (pmb["x_mm"], pmb["y_mm"]), pmb["rotation_deg"], (aligned_x, yb), target_rot)
                            min_pitch = 0.5 * ((bba0[3] - bba0[1]) + (bbb0[3] - bbb0[1])) + 0.55
                            if abs(ya - yb) < min_pitch:
                                mid_y = 0.5 * (ya + yb)
                                sgn = -1.0 if ya <= yb else 1.0
                                ya = mid_y + sgn * 0.5 * min_pitch
                                yb = mid_y - sgn * 0.5 * min_pitch
                                bba0 = _transform_bbox(pma["bbox"], (pma["x_mm"], pma["y_mm"]), pma["rotation_deg"], (aligned_x, ya), target_rot)
                                bbb0 = _transform_bbox(pmb["bbox"], (pmb["x_mm"], pmb["y_mm"]), pmb["rotation_deg"], (aligned_x, yb), target_rot)
                            if (
                                _pose_is_clear(bba0, pma["sides"], board_bbox, other_obs, keepouts, min_gap_mm=0.45)
                                and _pose_is_clear(bbb0, pmb["sides"], board_bbox, other_obs + [(bba0[0], bba0[1], bba0[2], bba0[3], set(pma["sides"]))], keepouts, min_gap_mm=0.45)
                            ):
                                wa["x_mm"], wa["y_mm"], wa["rotation_deg"], wa["bbox"] = aligned_x, round(ya, 3), target_rot, bba0
                                wa["pads"] = _transform_pads(pma["pads"], (pma["x_mm"], pma["y_mm"]), pma["rotation_deg"], (aligned_x, ya), target_rot)
                                wb["x_mm"], wb["y_mm"], wb["rotation_deg"], wb["bbox"] = aligned_x, round(yb, 3), target_rot, bbb0
                                wb["pads"] = _transform_pads(pmb["pads"], (pmb["x_mm"], pmb["y_mm"]), pmb["rotation_deg"], (aligned_x, yb), target_rot)

    # Assemble parts list for fast pure-Python cluster solver (<40ms)
    solver_parts: list[dict[str, Any]] = [
        {
            "ref": anchor_ref,
            "value": anchor_meta["value"],
            "x_mm": anchor_meta["x_mm"],
            "y_mm": anchor_meta["y_mm"],
            "rotation_deg": anchor_meta["rotation_deg"],
            "bbox": anchor_meta["bbox"],
            "sides": set(anchor_meta["sides"]),
            "locked": True,
            "pads": list(anchor_meta["pads"]),
            "is_test_point": False,
        }
    ]
    for ref in sorted(working.keys(), key=_ref_sort_key):
        w = working[ref]
        solver_parts.append(
            {
                "ref": w["ref"],
                "value": w["value"],
                "x_mm": w["x_mm"],
                "y_mm": w["y_mm"],
                "rotation_deg": w["rotation_deg"],
                "bbox": w["bbox"],
                "sides": w["sides"],
                "locked": False,
                "pads": w["pads"],
                "is_test_point": False,
            }
        )

    sol = solve_cluster_layout(
        parts=solver_parts,
        fixed_obstacles=fixed_obstacles,
        board_bbox=board_bbox,
        keepouts=keepouts,
        allow_translate=True,
        move_test_points_to_perimeter=False,
        step_mm=0.5,
        max_shift_mm=1.5 if any_needs_snap else 2.5,
        min_gap_mm=0.4,
        edge_margin_mm=0.5,
        anchor_refs=[anchor_ref],
    )

    # Apply solver refinements back onto working poses
    sol_by_ref = {m["ref"]: m for m in (sol.get("moves") or [])}
    if not any_needs_snap:
        # All passives were already close & on-board: require real orientation/wirelength/backtrack win
        wl_gain = float(sol.get("wirelength_before_mm", 0.0)) - float(sol.get("wirelength_after_mm", 0.0))
        bt_gain = float(sol.get("backtrack_before", 0.0)) - float(sol.get("backtrack_after", 0.0))
        cr_gain = int(sol.get("crossings_before", 0)) - int(sol.get("crossings_after", 0))
        if not sol_by_ref or (wl_gain < 0.25 and bt_gain < 0.1 and cr_gain < 1):
            return None

    moves: list[dict[str, Any]] = []
    routes: list[dict[str, Any]] = []
    for ref in sorted(working.keys(), key=_ref_sort_key):
        pm = fp_meta[ref]
        w = working[ref]
        if ref in sol_by_ref:
            fx = float(sol_by_ref[ref]["x_mm"])
            fy = float(sol_by_ref[ref]["y_mm"])
            frot = float(sol_by_ref[ref]["rotation_deg"]) % 360.0
        else:
            fx = float(w["x_mm"])
            fy = float(w["y_mm"])
            frot = float(w["rotation_deg"]) % 360.0

        moved_dist = math.hypot(fx - pm["x_mm"], fy - pm["y_mm"])
        rot_delta = _angle_diff_deg(frot, pm["rotation_deg"])
        if moved_dist <= 0.1 and rot_delta <= 1.0:
            continue

        final_bb = _transform_bbox(pm["bbox"], (pm["x_mm"], pm["y_mm"]), pm["rotation_deg"], (fx, fy), frot)
        final_pads = _transform_pads(pm["pads"], (pm["x_mm"], pm["y_mm"]), pm["rotation_deg"], (fx, fy), frot)
        moves.append(
            {
                "ref": ref,
                "x_mm": round(fx, 3),
                "y_mm": round(fy, 3),
                "rotation_deg": round(frot, 2),
                "bbox_w": round(final_bb[2] - final_bb[0], 3),
                "bbox_h": round(final_bb[3] - final_bb[1], 3),
            }
        )

        # Direct 1- or 2-segment Manhattan preview wire(s) from passive pad to matching anchor pad
        for pp in final_pads:
            pnet = pp["net"]
            if not pnet or pnet not in anchor_pads_by_net:
                continue
            ap = min(
                anchor_pads_by_net[pnet],
                key=lambda a: math.hypot(a["x_mm"] - pp["x_mm"], a["y_mm"] - pp["y_mm"]),
            )
            routes.extend(
                _manhattan_preview_segments(
                    (pp["x_mm"], pp["y_mm"]),
                    (ap["x_mm"], ap["y_mm"]),
                    pnet,
                    (ax, ay),
                )
            )

    if not moves:
        return None

    parts_list = [m["ref"] for m in moves]
    # Collect ALL non-GND nets connecting >= 2 footprints within {anchor_ref} U parts_list
    cluster_net_refs: dict[str, set[str]] = defaultdict(set)
    for cref in [anchor_ref, *parts_list]:
        for pn in fp_meta[cref]["nets"]:
            if not _is_unconnected_net(pn) and not is_gnd_net(pn):
                cluster_net_refs[pn].add(cref)
    cluster_local_nets = sorted(n for n, rset in cluster_net_refs.items() if len(rset) >= 2)
    if not cluster_local_nets:
        cluster_local_nets = sorted({r["net"] for r in routes if not is_gnd_net(r["net"])})

    p_word = "part" if len(parts_list) == 1 else "parts"
    refs_preview = ", ".join(parts_list[:5])
    if len(parts_list) > 5:
        refs_preview += f", +{len(parts_list) - 5}"
    summary = f"Place {len(parts_list)} {p_word} for {anchor_ref} ({refs_preview})"

    # IC-aware archetype classification (pure electrical topology — zero board-specific hardcoding!)
    cand_prefixes = {_ref_prefix(c[1]) for c in candidates}
    anchor_pwr_nets = [n for n in anchor_pads_by_net if _is_global_power_net(n) or is_power_net(n)]
    cand_all_nets = [n for _, cref, _, _, _, _, _ in candidates for n in fp_meta[cref]["nets"] if not is_gnd_net(n)]
    has_diff_pair = bool(_split_diff_pairs(cand_all_nets, fp_meta=fp_meta, board=snap.get("board"))[0])
    if anchor_is_ic and "L" in cand_prefixes:
        archetype = "Buck Power"
    elif anchor_is_ic and len(anchor_meta["pads"]) <= 6 and len(anchor_pwr_nets) >= 2:
        archetype = "LDO Power"
    elif has_diff_pair:
        archetype = "Diff Pair"
    elif anchor_is_ic and len(anchor_meta["pads"]) >= 12:
        archetype = "MCU Decap"
    elif anchor_is_connector:
        archetype = "Connector"
    else:
        archetype = "Cluster"

    # Strict full-board zero-overlap gate: NEVER preview ANY candidate whose moves overlap
    # ANY on-board footprint (same side or PTH), keepout, Edge.Cuts, or sibling move!
    full_board_with_anchor = list(all_onboard_obs) + [(ab[0], ab[1], ab[2], ab[3], set(anchor_meta["sides"]))]

    def _candidate_moves_collision_free(m_list: list[dict[str, Any]]) -> bool:
        placed_here: list[tuple[float, float, float, float, set[str]]] = []
        for mv in m_list:
            ref = mv["ref"]
            pm = fp_meta.get(ref)
            if pm is None:
                continue
            lyr = str(mv.get("layer") or pm.get("layer") or "F.Cu")
            mv_sides = {"F.Cu", "B.Cu"} if pm.get("has_pth") else {lyr}
            cbb = _transform_bbox(
                pm["bbox"],
                (pm["x_mm"], pm["y_mm"]),
                pm["rotation_deg"],
                (float(mv["x_mm"]), float(mv["y_mm"])),
                float(mv["rotation_deg"]),
            )
            if not _pose_is_clear(
                cbb,
                mv_sides,
                board_bbox,
                full_board_with_anchor + placed_here,
                keepouts,
                min_gap_mm=0.25,
                edge_margin_mm=0.35,
            ):
                return False
            placed_here.append((cbb[0], cbb[1], cbb[2], cbb[3], mv_sides))
        return True

    # Ensure base moves carry explicit layer and pass the strict zero-overlap gate
    for mv in moves:
        mv.setdefault("layer", str(fp_meta[mv["ref"]].get("layer") or "F.Cu"))
    if not _candidate_moves_collision_free(moves):
        # Fall back to the raw collision-free seeded working poses if solve_cluster_layout nudged into an edge/obstacle
        seeded_moves: list[dict[str, Any]] = []
        for ref in sorted(working.keys(), key=_ref_sort_key):
            w = working[ref]
            wb = w["bbox"]
            seeded_moves.append(
                {
                    "ref": ref,
                    "x_mm": round(float(w["x_mm"]), 3),
                    "y_mm": round(float(w["y_mm"]), 3),
                    "rotation_deg": round(float(w["rotation_deg"]) % 360.0, 2),
                    "layer": str(fp_meta[ref].get("layer") or "F.Cu"),
                    "bbox_w": round(wb[2] - wb[0], 3),
                    "bbox_h": round(wb[3] - wb[1], 3),
                }
            )
        if seeded_moves and _candidate_moves_collision_free(seeded_moves):
            moves = seeded_moves

    # Build distinct Pareto placement candidates (Electrical, Open Edge, DFM Grid, Bottom Layer B.Cu)
    from tools.style_profile import (
        load_style_profile,
        ordered_placement_modes,
        placement_params_for_mode,
    )

    try:
        copper_layers_here = int(snap["board"].get_copper_layer_count()) if snap.get("board") is not None else 2
    except Exception:
        copper_layers_here = 2

    # Persistent per-component cache check: if this anchor + cluster + local obstacles haven't moved,
    # return the EXACT fixed 3 deterministic (+ cached Smart) candidate list — zero dice rolling!
    pkey = _placement_cache_key(snap, anchor_ref, parts_list)
    cached_entry = _PERSISTENT_PLACEMENT_CACHE.get(pkey)
    if cached_entry and cached_entry.get("candidates"):
        pareto_candidates = [
            {
                **c,
                "moves": [dict(m) for m in c["moves"]],
                "routes": list(c.get("routes") or routes),
            }
            for c in cached_entry["candidates"]
            if len(c.get("moves") or []) == len(parts_list)
        ]
        if cached_entry.get("smart_candidate"):
            sc = cached_entry["smart_candidate"]
            if len(sc.get("moves") or []) == len(parts_list):
                pareto_candidates.append(
                    {
                        **sc,
                        "moves": [dict(m) for m in sc["moves"]],
                        "routes": list(sc.get("routes") or routes),
                    }
                )
        if pareto_candidates:
            return {
                "kind": "passive_autocomplete",
                "title": f"{archetype} Placement",
                "archetype": archetype,
                "stage": "ready",
                "summary": summary,
                "anchor_ref": anchor_ref,
                "anchor_xy": (ax, ay),
                "parts": parts_list,
                "moves": list(pareto_candidates[0]["moves"]),
                "routes": routes,
                "candidates": pareto_candidates,
                "candidate_index": 0,
                "candidate_mode": pareto_candidates[0]["mode"],
                "candidate_label": pareto_candidates[0]["label"],
                "candidate_hint": pareto_candidates[0]["hint"],
                "local_nets": cluster_local_nets,
                "placement_cache_key": pkey,
                "dismissal_key": _make_dismissal_key("passive_autocomplete", parts_list, (ax, ay)),
            }

    style_prof = load_style_profile()
    pareto_modes = ordered_placement_modes(style_prof)
    base_candidate = {
        "mode": pareto_modes[0]["id"],
        "label": pareto_modes[0]["label"],
        "hint": pareto_modes[0]["hint"],
        "moves": moves,
        "routes": routes,
    }
    pareto_candidates: list[dict[str, Any]] = [base_candidate]

    def _moves_sig(m_list: list[dict[str, Any]]) -> tuple[tuple[str, int, int, int, str], ...]:
        return tuple(
            sorted(
                (
                    m["ref"],
                    round(float(m["x_mm"]) * 2),
                    round(float(m["y_mm"]) * 2),
                    round(float(m["rotation_deg"]) / 90.0) % 4,
                    str(m.get("layer") or "F.Cu"),
                )
                for m in m_list
            )
        )

    seen_sigs = {_moves_sig(moves)}

    def _build_alt_mode_moves(
        mode_meta: dict[str, str],
        *,
        cand_order: list[Any] | None = None,
        side_order_shift: int = 0,
        tangent_sign: float = 1.0,
        gap_scale: float = 1.0,
        force_backside: bool | None = None,
        prefer_alt_override: bool | None = None,
        align_grid_override: float | None = None,
    ) -> list[dict[str, Any]]:
        mp = placement_params_for_mode(mode_meta["id"], style_prof)
        want_backside = (mp.get("target_layer") == "B.Cu") if force_backside is None else bool(force_backside)
        if want_backside and copper_layers_here < 2:
            return []
        eff_prefer_alt = bool(mp["prefer_alternate_side"]) if prefer_alt_override is None else bool(prefer_alt_override)
        eff_gap = float(mp["min_gap_mm"]) * float(gap_scale)
        eff_grid = float(mp["align_grid_mm"]) if align_grid_override is None else float(align_grid_override)
        alt_obs = list(all_onboard_obs) + [(ab[0], ab[1], ab[2], ab[3], set(anchor_meta["sides"]))]
        alt_working: dict[str, dict[str, Any]] = {}
        alt_siblings: list[tuple[str, float, float, float]] = []
        alt_moves: list[dict[str, Any]] = []
        any_flipped_back = False
        ordered_cands = list(cand_order if cand_order is not None else candidates)
        for _sk, ref, shared_net, parent_ref, _hop_d, _dh, _ns in ordered_cands:
            pm = fp_meta[ref]
            p_meta = alt_working.get(parent_ref) or fp_meta.get(parent_ref, anchor_meta)
            p_pads = [p for p in p_meta["pads"] if p["net"] == shared_net] or [p for p in anchor_meta["pads"] if p["net"] == shared_net]
            if not p_pads:
                continue
            tp = min(p_pads, key=lambda ap: math.hypot(pm["x_mm"] - ap["x_mm"], pm["y_mm"] - ap["y_mm"]))
            # In Bottom Layer mode, flip small SMD passives (<= 4 pads, no PTH, <= 5.5 mm) to B.Cu!
            can_flip_back = (
                want_backside
                and not pm.get("has_pth")
                and len(pm["pads"]) <= 4
                and max(pm["bbox_w"], pm["bbox_h"]) <= 5.5
                and str(pm.get("layer") or "F.Cu") == "F.Cu"
            )
            eff_layer = "B.Cu" if can_flip_back else str(pm.get("layer") or "F.Cu")
            if can_flip_back:
                any_flipped_back = True
            eff_sides = {"F.Cu", "B.Cu"} if pm.get("has_pth") else {eff_layer}
            d_hint = dest_hint_by_ref.get(ref)
            seeded = _seed_passive_near_anchor_pin(
                pm,
                p_meta,
                tp,
                shared_net,
                board_bbox,
                alt_obs,
                keepouts,
                dest_hint_xy=d_hint,
                local_copper=local_copper,
                prefer_alternate_side=eff_prefer_alt,
                min_gap_override=eff_gap,
                edge_margin_override=float(mp["edge_margin_mm"]),
                align_grid_mm=eff_grid,
                target_layer=eff_layer,
                sibling_poses=alt_siblings,
                side_order_shift=side_order_shift,
                tangent_sign=tangent_sign,
            )
            if seeded is None and p_meta is not anchor_meta:
                a_pads = [p for p in anchor_meta["pads"] if p["net"] == shared_net]
                if a_pads:
                    seeded = _seed_passive_near_anchor_pin(
                        pm,
                        anchor_meta,
                        a_pads[0],
                        shared_net,
                        board_bbox,
                        alt_obs,
                        keepouts,
                        dest_hint_xy=d_hint,
                        local_copper=local_copper,
                        prefer_alternate_side=eff_prefer_alt,
                        min_gap_override=eff_gap,
                        edge_margin_override=float(mp["edge_margin_mm"]),
                        align_grid_mm=eff_grid,
                        target_layer=eff_layer,
                        sibling_poses=alt_siblings,
                        side_order_shift=side_order_shift,
                        tangent_sign=tangent_sign,
                    )
            if seeded is None:
                continue
            sx, sy, srot, sbb, spads = seeded
            alt_siblings.append((_ref_prefix(ref), sx, sy, srot))
            alt_working[ref] = {
                **pm,
                "x_mm": sx,
                "y_mm": sy,
                "rotation_deg": srot,
                "layer": eff_layer,
                "sides": eff_sides,
                "bbox": sbb,
                "pads": spads,
            }
            alt_obs.append((sbb[0], sbb[1], sbb[2], sbb[3], eff_sides))
            alt_moves.append(
                {
                    "ref": ref,
                    "x_mm": round(sx, 3),
                    "y_mm": round(sy, 3),
                    "rotation_deg": round(srot, 2),
                    "layer": eff_layer,
                    "bbox_w": round(sbb[2] - sbb[0], 3),
                    "bbox_h": round(sbb[3] - sbb[1], 3),
                }
            )
        if want_backside and not any_flipped_back:
            return []
        return alt_moves

    # Build a FIXED set of 3 genuinely distinct deterministic Pareto candidates (+ optional Smart slot #4).
    # Prioritize maximally distinct modes first (Direct -> Open Edge -> Bottom Layer B.Cu -> DFM Grid),
    # then synthesize clean structural reorder / alternate-side variants if tight edges collapse a mode!
    if any_needs_snap:
        # Put `backside` ahead of `dfm_grid` among the alt modes so 2+ layer boards always get a true B.Cu option in the 3 slots!
        alt_modes_ordered = sorted(
            pareto_modes[1:],
            key=lambda m: 0 if m["id"] == "open_edge" else (1 if m["id"] == "backside" else 2),
        )
        for alt_m in alt_modes_ordered:
            if len(pareto_candidates) >= 3:
                break
            am = _build_alt_mode_moves(alt_m)
            if len(am) == len(moves) and _candidate_moves_collision_free(am):
                sig = _moves_sig(am)
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    pareto_candidates.append(
                        {
                            "mode": alt_m["id"],
                            "label": alt_m["label"],
                            "hint": alt_m["hint"],
                            "moves": am,
                            "routes": routes,
                        }
                    )

        # Structural reorder & alternate-quadrant fallbacks to guarantee 3 distinct deterministic options
        if len(pareto_candidates) < 3:
            # Reorder siblings within each hop depth (keeps hop-1 parents before hop-2 children!)
            by_hop: dict[int, list[Any]] = defaultdict(list)
            for c_item in candidates:
                by_hop[int(c_item[4])].append(c_item)
            rev_order = [item for h in sorted(by_hop) for item in reversed(by_hop[h])]
            small_first = [
                item
                for h in sorted(by_hop)
                for item in sorted(by_hop[h], key=lambda x: fp_meta[x[1]]["bbox_w"] * fp_meta[x[1]]["bbox_h"])
            ]
            fallback_specs = [
                ("reordered", "Reordered Bank", "Mirrored sibling order & orthogonal alignment", rev_order, 1, -1.0, 1.0, False, True, 0.5),
                ("compact_alt", "Compact Alt", "Alternate side ordering & tight escape", small_first, 2, -1.0, 0.75, False, False, 0.25),
                ("spread_alt", "Wide Escape", "Generous routing corridor & mirrored tangents", rev_order, 3, -1.0, 1.35, False, False, 0.5),
            ]
            for f_id, f_lbl, f_hint, f_ord, f_sh, f_ts, f_gs, f_bs, f_alt, f_gr in fallback_specs:
                if len(pareto_candidates) >= 3:
                    break
                am = _build_alt_mode_moves(
                    pareto_modes[0],
                    cand_order=f_ord,
                    side_order_shift=f_sh,
                    tangent_sign=f_ts,
                    gap_scale=f_gs,
                    force_backside=f_bs,
                    prefer_alt_override=f_alt,
                    align_grid_override=f_gr,
                )
                if len(am) == len(moves) and _candidate_moves_collision_free(am):
                    sig = _moves_sig(am)
                    if sig not in seen_sigs:
                        seen_sigs.add(sig)
                        pareto_candidates.append(
                            {
                                "mode": f_id,
                                "label": f_lbl,
                                "hint": f_hint,
                                "moves": am,
                                "routes": routes,
                            }
                        )

    # Persist the fixed deterministic 3-candidate set so Tab cycling is 100% consistent across Esc / re-select!
    _PERSISTENT_PLACEMENT_CACHE[pkey] = {
        "candidates": [
            {**c, "moves": [dict(m) for m in c["moves"]]}
            for c in pareto_candidates[:3]
        ],
        "smart_candidate": (cached_entry or {}).get("smart_candidate"),
    }
    while len(_PERSISTENT_PLACEMENT_CACHE) > _MAX_PERSISTENT_CACHE:
        _PERSISTENT_PLACEMENT_CACHE.pop(next(iter(_PERSISTENT_PLACEMENT_CACHE)), None)

    return {
        "kind": "passive_autocomplete",
        "title": f"{archetype} Placement",
        "archetype": archetype,
        "stage": "ready",
        "summary": summary,
        "anchor_ref": anchor_ref,
        "anchor_xy": (ax, ay),
        "parts": parts_list,
        "moves": moves,
        "routes": routes,
        "candidates": pareto_candidates[:3],
        "candidate_index": 0,
        "candidate_mode": pareto_candidates[0]["mode"],
        "candidate_label": pareto_candidates[0]["label"],
        "candidate_hint": pareto_candidates[0]["hint"],
        "local_nets": cluster_local_nets,
        "placement_cache_key": pkey,
        "dismissal_key": _make_dismissal_key("passive_autocomplete", parts_list, (ax, ay)),
    }


# ---------------------------------------------------------------------------
# Detector C — Jump Straight to Routing when Cluster Parts Are Already Placed
# ---------------------------------------------------------------------------


def _cluster_net_is_fully_routed(
    pads_xyr: list[tuple[Any, ...]],
    tracks: list[dict[str, Any]],
    vias: list[tuple[float, float, float]] | None = None,
) -> bool:
    """Fast layer-aware Union-Find connectivity check: True iff all pads are joined by `tracks` + `vias`.

    Each entry in `pads_xyr` may be `(x, y, radius)` (legacy) or `(x, y, radius, is_pth, layer_name)`.
    """
    n_pads = len(pads_xyr)
    if n_pads <= 1:
        return True
    if not tracks:
        return False

    via_list = list(vias or ())
    n_tr = len(tracks)
    n_v = len(via_list)
    total = n_pads + n_tr + n_v
    parent = list(range(total))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[ra] = rb

    # Connect pads to touching tracks on a compatible copper layer
    for pi, pentry in enumerate(pads_xyr):
        px, py, pr = float(pentry[0]), float(pentry[1]), float(pentry[2])
        is_pth = bool(pentry[3]) if len(pentry) >= 4 else True
        pad_layer = str(pentry[4]) if len(pentry) >= 5 and pentry[4] else ""
        for ti, tr in enumerate(tracks):
            tr_layer = str(tr.get("layer") or "")
            if not is_pth and pad_layer and tr_layer and tr_layer != pad_layer:
                continue
            tol = pr + 0.15 + 0.5 * float(tr.get("width_mm") or 0.2)
            if _pt_seg_dist(px, py, tr["sx"], tr["sy"], tr["ex"], tr["ey"]) <= tol:
                _union(pi, n_pads + ti)
        # Direct pad-to-via contact (e.g. via-in-pad or close pad/via)
        for vi, (vx, vy, vr) in enumerate(via_list):
            if math.hypot(px - vx, py - vy) <= pr + vr + 0.12:
                _union(pi, n_pads + n_tr + vi)

    # Connect tracks to touching vias (bridges F.Cu <-> B.Cu / inner layers!)
    for vi, (vx, vy, vr) in enumerate(via_list):
        for ti, tr in enumerate(tracks):
            tol = vr + 0.15 + 0.5 * float(tr.get("width_mm") or 0.2)
            if _pt_seg_dist(vx, vy, tr["sx"], tr["sy"], tr["ex"], tr["ey"]) <= tol:
                _union(n_pads + ti, n_pads + n_tr + vi)

    # Connect same-layer tracks that share endpoints or intersect (within 0.22 mm)
    for i in range(n_tr):
        ti = tracks[i]
        li = str(ti.get("layer") or "")
        for j in range(i + 1, n_tr):
            tj = tracks[j]
            lj = str(tj.get("layer") or "")
            if li and lj and li != lj:
                continue
            if (
                math.hypot(ti["sx"] - tj["sx"], ti["sy"] - tj["sy"]) <= 0.22
                or math.hypot(ti["sx"] - tj["ex"], ti["sy"] - tj["ey"]) <= 0.22
                or math.hypot(ti["ex"] - tj["sx"], ti["ey"] - tj["sy"]) <= 0.22
                or math.hypot(ti["ex"] - tj["ex"], ti["ey"] - tj["ey"]) <= 0.22
                or _pt_seg_dist(ti["sx"], ti["sy"], tj["sx"], tj["sy"], tj["ex"], tj["ey"]) <= 0.20
                or _pt_seg_dist(ti["ex"], ti["ey"], tj["sx"], tj["sy"], tj["ex"], tj["ey"]) <= 0.20
            ):
                _union(n_pads + i, n_pads + j)

    root0 = _find(0)
    return all(_find(pi) == root0 for pi in range(1, n_pads))


def _format_route_summary(
    scope_label: str,
    nets: list[str],
    *,
    fp_meta: dict[str, dict[str, Any]] | None = None,
    board: Any = None,
) -> str:
    dps, singles = _split_diff_pairs(nets, fp_meta=fp_meta, board=board)
    parts: list[str] = []
    if dps:
        dp_w = "diff pair" if len(dps) == 1 else "diff pairs"
        parts.append(f"{len(dps)} {dp_w}")
    if singles:
        n_w = "net" if len(singles) == 1 else "nets"
        parts.append(f"{len(singles)} {n_w}")
    count_str = " + ".join(parts) if parts else f"{len(nets)} nets"
    preview_items = [f"{pat.rstrip('*')}±" for pat, _, _ in dps] + singles
    preview = ", ".join(preview_items[:4])
    if len(preview_items) > 4:
        preview += f", +{len(preview_items) - 4}"
    return f"Route {count_str} {scope_label} ({preview})"


def _detect_multiselect_route_ready(
    snap: dict[str, Any],
    selected_refs: list[str],
) -> dict[str, Any] | None:
    """When the user selects >= 2 on-board components together, Tab directly routes the shared
    unrouted nets strictly between those selected components (diff-pair aware!)."""
    fp_meta = snap["fp_meta"]
    tracks_by_net = snap["tracks_by_net"]

    sel_onboard = [
        r for r in selected_refs if r in fp_meta and not fp_meta[r]["is_offboard"] and not fp_meta[r]["is_mech"]
    ]
    if len(sel_onboard) < 2:
        return None
    sel_onboard.sort(
        key=lambda r: (0 if _ANCHOR_REF_RE.match(r) else 1, -len(fp_meta[r]["pads"]), _ref_sort_key(r))
    )
    anchor_ref = sel_onboard[0]
    ax, ay = fp_meta[anchor_ref]["x_mm"], fp_meta[anchor_ref]["y_mm"]

    net_pads_map: dict[str, list[tuple[str, float, float, float, bool, str]]] = defaultdict(list)
    vias_by_net = snap.get("vias_by_net") or {}
    for cref in sel_onboard:
        flayer = fp_meta[cref]["layer"]
        for p in fp_meta[cref]["pads"]:
            pn = p["net"]
            if _is_unconnected_net(pn) or is_gnd_net(pn):
                continue
            net_pads_map[pn].append((cref, p["x_mm"], p["y_mm"], p["radius_mm"], bool(p.get("is_pth", False)), flayer))

    unrouted_nets: list[str] = []
    for net in sorted(net_pads_map.keys()):
        entries = net_pads_map[net]
        refs_here = {e[0] for e in entries}
        if len(refs_here) < 2:
            continue
        pads_xyr = [(e[1], e[2], e[3], e[4], e[5]) for e in entries]
        if not _cluster_net_is_fully_routed(pads_xyr, tracks_by_net.get(net, []), vias_by_net.get(net, [])):
            unrouted_nets.append(net)

    if not unrouted_nets:
        return None

    other_sel = sel_onboard[1:]
    sel_preview = ", ".join(sel_onboard[:4])
    if len(sel_onboard) > 4:
        sel_preview += f", +{len(sel_onboard) - 4}"
    summary = _format_route_summary(f"between {sel_preview}", unrouted_nets, fp_meta=fp_meta, board=snap.get("board"))

    return {
        "kind": "multiselect_route",
        "title": "Route Selection",
        "stage": "placed",
        "summary": summary,
        "anchor_ref": anchor_ref,
        "anchor_xy": (ax, ay),
        "parts": other_sel,
        "moves": [],
        "routes": [],
        "local_nets": unrouted_nets,
        "dismissal_key": _make_dismissal_key("multiselect_route", sel_onboard, (ax, ay)),
    }


def _detect_cluster_route_ready(
    snap: dict[str, Any],
    selected_refs: list[str],
) -> dict[str, Any] | None:
    """Detector C: When parts around the selected IC/connector/passive are ALREADY placed on-board
    but still have unrouted local cluster nets, jump directly to `stage='placed'` (Tab -> Route!)."""
    fp_meta = snap["fp_meta"]
    net_to_refs = snap["net_to_refs"]
    tracks_by_net = snap["tracks_by_net"]

    sel_onboard = [
        r for r in selected_refs if r in fp_meta and not fp_meta[r]["is_offboard"] and not fp_meta[r]["is_mech"]
    ]
    if not sel_onboard:
        return None
    sel_onboard.sort(
        key=lambda r: (0 if _ANCHOR_REF_RE.match(r) else 1, -len(fp_meta[r]["pads"]), _ref_sort_key(r))
    )
    anchor_ref = sel_onboard[0]
    anchor_meta = fp_meta[anchor_ref]
    ax, ay = anchor_meta["x_mm"], anchor_meta["y_mm"]

    # Gather nearby on-board cluster neighbors (up to 2 hops through nearby small passives/protection parts!)
    # so e.g. selecting J2 finds J2 -> D4 -> R5/R6 + R3/R4 + D3, and selecting U1 finds U1 -> L1 -> output caps!
    cluster_refs: set[str] = set(sel_onboard)
    frontier: list[tuple[str, int]] = [(r, 0) for r in sel_onboard]
    visited_hop: set[str] = set(sel_onboard)
    while frontier:
        ref, depth = frontier.pop(0)
        m = fp_meta[ref]
        for net in m["nets"]:
            if _is_unconnected_net(net) or is_gnd_net(net):
                continue
            refs_on_net = net_to_refs.get(net, set())
            is_wide = (_is_global_power_net(net) or is_power_net(net)) and len(refs_on_net) >= 4
            for nb in refs_on_net:
                if nb in cluster_refs or nb not in fp_meta:
                    continue
                nm = fp_meta[nb]
                if nm["is_offboard"] or nm["is_mech"]:
                    continue
                dist = math.hypot(nm["x_mm"] - ax, nm["y_mm"] - ay)
                added = False
                if is_wide:
                    if depth == 0:
                        if _PASSIVE_REF_RE.match(ref):
                            if dist <= 26.0:
                                added = True
                        elif dist <= 26.0 and _PASSIVE_REF_RE.match(nb):
                            added = True
                else:
                    if depth == 0 and (len(refs_on_net) <= 6 or dist <= 32.0):
                        added = True
                    elif depth == 1 and len(refs_on_net) <= 4 and dist <= 24.0 and (_PASSIVE_REF_RE.match(nb) or len(nm["pads"]) <= 6):
                        added = True
                if added:
                    cluster_refs.add(nb)
                    if depth == 0 and nb not in visited_hop and dist <= 20.0 and len(nm["pads"]) <= 6:
                        visited_hop.add(nb)
                        frontier.append((nb, 1))

    if len(cluster_refs) < 2:
        return None

    # Identify every non-GND net shared by >= 2 cluster parts that is NOT yet fully routed
    unrouted_nets: list[str] = []
    participating_parts: set[str] = set()
    vias_by_net = snap.get("vias_by_net") or {}
    net_pads_map: dict[str, list[tuple[str, float, float, float, bool, str]]] = defaultdict(list)
    for cref in sorted(cluster_refs, key=_ref_sort_key):
        flayer = fp_meta[cref]["layer"]
        for p in fp_meta[cref]["pads"]:
            pn = p["net"]
            if _is_unconnected_net(pn) or is_gnd_net(pn):
                continue
            net_pads_map[pn].append((cref, p["x_mm"], p["y_mm"], p["radius_mm"], bool(p.get("is_pth", False)), flayer))

    for net in sorted(net_pads_map.keys()):
        entries = net_pads_map[net]
        refs_here = {e[0] for e in entries}
        if len(refs_here) < 2:
            continue
        # Only consider nets touching at least one selected footprint (or chained local net)
        if not (refs_here & set(sel_onboard)) and (_is_global_power_net(net) or is_power_net(net)):
            continue
        pads_xyr = [(e[1], e[2], e[3], e[4], e[5]) for e in entries]
        if not _cluster_net_is_fully_routed(pads_xyr, tracks_by_net.get(net, []), vias_by_net.get(net, [])):
            unrouted_nets.append(net)
            participating_parts.update(refs_here)

    if not unrouted_nets:
        return None

    neighbor_parts = sorted(participating_parts - {anchor_ref}, key=_ref_sort_key)
    summary = _format_route_summary(f"around {anchor_ref}", unrouted_nets, fp_meta=fp_meta, board=snap.get("board"))

    return {
        "kind": "cluster_route_ready",
        "title": "Route Cluster",
        "stage": "placed",
        "summary": summary,
        "anchor_ref": anchor_ref,
        "anchor_xy": (ax, ay),
        "parts": neighbor_parts,
        "moves": [],
        "routes": [],
        "local_nets": unrouted_nets,
        "dismissal_key": _make_dismissal_key("cluster_route_ready", [anchor_ref, *unrouted_nets], (ax, ay)),
    }


def _detect_cluster_reroute_candidate(
    snap: dict[str, Any],
    selected_refs: list[str],
) -> dict[str, Any] | None:
    """Explicit reroute detector (Shift+Tab / Smart Route ONLY) when the selected cluster is ALREADY 100% routed.

    Computes the tight internal cluster bounding box (`reroute_window`) so ONLY internal cluster
    traces are ripped atomically when previewing a reroute (never touching unrelated board traces),
    and Right-Click / Esc restores the engineer's original drawn traces losslessly!
    """
    fp_meta = snap["fp_meta"]
    net_to_refs = snap["net_to_refs"]
    tracks_by_net = snap["tracks_by_net"]

    sel_onboard = [
        r for r in selected_refs if r in fp_meta and not fp_meta[r]["is_offboard"] and not fp_meta[r]["is_mech"]
    ]
    if not sel_onboard:
        return None
    sel_onboard.sort(
        key=lambda r: (0 if _ANCHOR_REF_RE.match(r) else 1, -len(fp_meta[r]["pads"]), _ref_sort_key(r))
    )
    anchor_ref = sel_onboard[0]
    anchor_meta = fp_meta[anchor_ref]
    ax, ay = anchor_meta["x_mm"], anchor_meta["y_mm"]

    cluster_refs: set[str] = set(sel_onboard)
    frontier: list[tuple[str, int]] = [(r, 0) for r in sel_onboard]
    visited_r: set[str] = set(sel_onboard)
    while frontier:
        cur_r, depth = frontier.pop(0)
        if depth >= 2:
            continue
        for net in fp_meta[cur_r]["nets"]:
            if _is_unconnected_net(net) or is_gnd_net(net):
                continue
            refs_on_net = net_to_refs.get(net, set())
            is_wide = (_is_global_power_net(net) or is_power_net(net)) and len(refs_on_net) >= 4
            if is_wide and depth >= 1:
                continue
            for nb in refs_on_net:
                if nb in visited_r or nb not in fp_meta:
                    continue
                nm = fp_meta[nb]
                if nm["is_offboard"] or nm["is_mech"]:
                    continue
                if math.hypot(nm["x_mm"] - ax, nm["y_mm"] - ay) > (14.0 if is_wide else 24.0):
                    continue
                if is_wide and _ref_prefix(nb) != "C":
                    continue
                visited_r.add(nb)
                cluster_refs.add(nb)
                if len(nm["pads"]) <= 6:
                    frontier.append((nb, depth + 1))

    if len(cluster_refs) < 2:
        return None

    net_refs_map: dict[str, set[str]] = defaultdict(set)
    for cref in cluster_refs:
        for pn in fp_meta[cref]["nets"]:
            if not _is_unconnected_net(pn) and not is_gnd_net(pn):
                net_refs_map[pn].add(cref)

    routed_local: list[str] = []
    participating: set[str] = set()
    for net in sorted(net_refs_map.keys()):
        rset = net_refs_map[net]
        if len(rset) < 2:
            continue
        if not (rset & set(sel_onboard)) and (_is_global_power_net(net) or is_power_net(net)):
            continue
        if tracks_by_net.get(net):
            routed_local.append(net)
            participating.update(rset)

    if not routed_local:
        return None

    bbs = [fp_meta[r]["bbox"] for r in participating if r in fp_meta]
    reroute_window = (
        round(min(b[0] for b in bbs) - 2.0, 2),
        round(min(b[1] for b in bbs) - 2.0, 2),
        round(max(b[2] for b in bbs) + 2.0, 2),
        round(max(b[3] for b in bbs) + 2.0, 2),
    )
    neighbor_parts = sorted(participating - {anchor_ref}, key=_ref_sort_key)
    summary = f"Reroute {len(routed_local)} nets around {anchor_ref} (replaces existing internal traces)"
    return {
        "kind": "cluster_reroute",
        "title": "Reroute Cluster",
        "stage": "placed",
        "summary": summary,
        "anchor_ref": anchor_ref,
        "anchor_xy": (ax, ay),
        "parts": neighbor_parts,
        "moves": [],
        "routes": [],
        "local_nets": routed_local,
        "reroute_window": reroute_window,
        "dismissal_key": _make_dismissal_key("cluster_reroute", [anchor_ref, *routed_local], (ax, ay)),
    }


# ---------------------------------------------------------------------------
# Non-Destructive KiCad Canvas Overlay
# ---------------------------------------------------------------------------


def clear_ghost_overlay(board: Any = None, layer: str = GHOST_OVERLAY_LAYER) -> int:
    """Remove ONLY `[KP-GHOST]` overlay items on `layer` via `live_commit` — never touches user graphics."""
    if board is None:
        _, board = connect()
    layer_id = _resolve_overlay_layer_id(board, layer)
    bid = id(board)
    tracked_sigs = _GHOST_SHAPE_SIGS_BY_BOARD.get(bid, set())

    to_remove: list[Any] = []
    seen_keys: set[tuple[str, Any]] = set()

    def _add_rm(item: Any) -> None:
        uid = _item_uuid(item)
        key = ("uid", uid) if uid else ("obj", id(item))
        if key not in seen_keys:
            seen_keys.add(key)
            to_remove.append(item)

    # 1) BoardText items on `layer_id` whose text starts with `[KP-GHOST]` or tracked UUID
    get_text_fn = getattr(board, "get_text", None)
    if callable(get_text_fn):
        try:
            for txt in get_text_fn() or []:
                if int(getattr(txt, "layer", -1)) != layer_id:
                    continue
                val = str(getattr(txt, "value", "") or "")
                uid = _item_uuid(txt)
                if val.startswith(GHOST_TAG_PREFIX) or (uid and uid in _GHOST_ITEM_IDS):
                    _add_rm(txt)
        except Exception:
            pass

    # 2) BoardRectangle / BoardSegment items on `layer_id` matching tracked UUIDs or tracked geometry
    get_shapes_fn = getattr(board, "get_shapes", None)
    if callable(get_shapes_fn):
        try:
            for sh in get_shapes_fn() or []:
                if int(getattr(sh, "layer", -1)) != layer_id:
                    continue
                if not isinstance(sh, (BoardRectangle, BoardSegment)):
                    continue
                uid = _item_uuid(sh)
                sig = _shape_signature(sh)
                if (uid and uid in _GHOST_ITEM_IDS) or (sig is not None and sig in tracked_sigs):
                    _add_rm(sh)
        except Exception:
            pass

    # 3) Fallback tracked items for boards without get_text() / Eco1.User shape echo (e.g. HeadlessBoard)
    tracked_items = _GHOST_ITEMS_BY_BOARD.pop(bid, [])
    if not callable(get_text_fn):
        for item in tracked_items:
            _add_rm(item)

    if to_remove:
        with live_commit(board, f"KiCad Pilot: clear {len(to_remove)} ghost overlay item(s)"):
            board.remove_items(to_remove)

    for item in to_remove:
        uid = _item_uuid(item)
        if uid:
            _GHOST_ITEM_IDS.discard(uid)
    _GHOST_SHAPE_SIGS_BY_BOARD.pop(bid, None)
    return len(to_remove)


def render_ghost_overlay(
    suggestion: dict[str, Any],
    board: Any = None,
    layer: str = GHOST_OVERLAY_LAYER,
) -> dict[str, Any]:
    """Draw non-destructive ghost rectangles, preview wire segments, and `[KP-GHOST]` labels onto `Eco1.User`."""
    if board is None:
        _, board = connect()
    layer_id = _resolve_overlay_layer_id(board, layer)
    cleared = clear_ghost_overlay(board=board, layer=layer)

    new_items: list[Any] = []
    sigs: set[tuple[str, int, int, int, int]] = set()
    rect_count = 0
    seg_count = 0
    label_count = 0

    for m in suggestion.get("moves") or []:
        x = float(m["x_mm"])
        y = float(m["y_mm"])
        w = max(0.8, float(m.get("bbox_w") or 1.6))
        h = max(0.8, float(m.get("bbox_h") or 1.0))
        x0, y0 = round(x - 0.5 * w, 3), round(y - 0.5 * h, 3)
        x1, y1 = round(x + 0.5 * w, 3), round(y + 0.5 * h, 3)

        rect = BoardRectangle()
        rect.layer = layer_id
        rect.top_left = Vector2.from_xy_mm(x0, y0)
        rect.bottom_right = Vector2.from_xy_mm(x1, y1)
        try:
            rect.attributes.stroke.width = from_mm(0.15)
        except Exception:
            pass
        new_items.append(rect)
        rect_count += 1
        sig = _shape_signature(rect)
        if sig is not None:
            sigs.add(sig)

        bt = BoardText()
        bt.layer = layer_id
        bt.value = f"{GHOST_TAG_PREFIX} {m['ref']}"
        bt.position = Vector2.from_xy_mm(round(x, 3), round(y0 - 0.5, 3))
        try:
            bt.attributes.size = Vector2.from_xy_mm(0.75, 0.75)
            bt.attributes.stroke_width = from_mm(0.12)
        except Exception:
            pass
        new_items.append(bt)
        label_count += 1

    for r in suggestion.get("routes") or []:
        x1, y1 = round(float(r["x1"]), 3), round(float(r["y1"]), 3)
        x2, y2 = round(float(r["x2"]), 3), round(float(r["y2"]), 3)
        if math.hypot(x2 - x1, y2 - y1) < 0.05:
            continue
        seg = BoardSegment()
        seg.layer = layer_id
        seg.start = Vector2.from_xy_mm(x1, y1)
        seg.end = Vector2.from_xy_mm(x2, y2)
        try:
            seg.attributes.stroke.width = from_mm(0.15)
        except Exception:
            pass
        new_items.append(seg)
        seg_count += 1
        sig = _shape_signature(seg)
        if sig is not None:
            sigs.add(sig)

    created: list[Any] = []
    if new_items:
        with live_commit(
            board,
            f"KiCad Pilot: preview ghost overlay ({rect_count} parts on {layer})",
        ):
            res = board.create_items(new_items)
            created = list(res) if res else list(new_items)

    bid = id(board)
    _GHOST_ITEMS_BY_BOARD[bid] = list(created)
    _GHOST_SHAPE_SIGS_BY_BOARD[bid] = sigs
    for it in created:
        uid = _item_uuid(it)
        if uid:
            _GHOST_ITEM_IDS.add(uid)

    return {
        "ok": True,
        "layer": layer,
        "cleared_previous": cleared,
        "drawn": len(created),
        "rects": rect_count,
        "segments": seg_count,
        "labels": label_count,
    }


# ---------------------------------------------------------------------------
# Public Prediction, Accept, and Dismiss API
# ---------------------------------------------------------------------------


def _store_active_ghost(sid: str, suggestion: dict[str, Any]) -> None:
    if sid in _ACTIVE_GHOST:
        _ACTIVE_GHOST.pop(sid, None)
    _ACTIVE_GHOST[sid] = suggestion
    while len(_ACTIVE_GHOST) > _MAX_ACTIVE_GHOSTS:
        oldest = next(iter(_ACTIVE_GHOST))
        _ACTIVE_GHOST.pop(oldest, None)


def _select_refs_on_board(board: Any, refs: Iterable[str]) -> int:
    """Select the given footprint refs on `board` so KiCad renders them as highlighted footprints."""
    by_ref = fp_by_ref(board)
    fps = [by_ref[r] for r in refs if r in by_ref]
    try:
        if hasattr(board, "clear_selection"):
            board.clear_selection()
        if fps:
            if hasattr(board, "add_to_selection"):
                board.add_to_selection(fps)
            elif hasattr(board, "set_selection"):
                board.set_selection(fps)
        elif hasattr(board, "set_selection"):
            board.set_selection([])
    except Exception:
        pass
    return len(fps)


def _select_route_preview_items(
    board: Any,
    added_tr_uids: Iterable[str],
    added_tr_sigs: Iterable[tuple[Any, ...]],
    added_v_uids: Iterable[str],
    added_v_sigs: Iterable[tuple[Any, ...]],
) -> int:
    """Select/highlight all newly previewed tracks & vias in KiCad (same highlight UX as clicking a diff in chat!)."""
    tr_uid_set = {str(u) for u in added_tr_uids if u}
    tr_sig_set = set(added_tr_sigs)
    v_uid_set = {str(u) for u in added_v_uids if u}
    v_sig_set = set(added_v_sigs)
    items: list[Any] = []
    try:
        for t in board.get_tracks() or []:
            uid = _item_uuid(t)
            sig = (
                str(getattr(getattr(t, "net", None), "name", "") or ""),
                int(getattr(t, "layer", BoardLayer.BL_F_Cu)),
                int(t.start.x),
                int(t.start.y),
                int(t.end.x),
                int(t.end.y),
            )
            if (uid and uid in tr_uid_set) or sig in tr_sig_set:
                items.append(t)
        for v in board.get_vias() or []:
            uid = _item_uuid(v)
            sig = (str(getattr(getattr(v, "net", None), "name", "") or ""), int(v.position.x), int(v.position.y))
            if (uid and uid in v_uid_set) or sig in v_sig_set:
                items.append(v)
        if hasattr(board, "clear_selection"):
            board.clear_selection()
        if items:
            if hasattr(board, "add_to_selection"):
                board.add_to_selection(items)
            elif hasattr(board, "set_selection"):
                board.set_selection(items)
    except Exception:
        pass
    return len(items)


def _restore_preview_poses(board: Any, suggestion: dict[str, Any]) -> int:
    """Restore footprints moved during Stage-1 Preview back to their exact pre-preview poses & layers."""
    orig_poses = suggestion.get("original_poses") or {}
    if not orig_poses:
        return 0
    moves = [
        {
            "ref": ref,
            "x_mm": float(pose["x_mm"]),
            "y_mm": float(pose["y_mm"]),
            "rotation_deg": float(pose["rotation_deg"]),
            **({"layer": pose["layer"]} if pose.get("layer") else {}),
        }
        for ref, pose in orig_poses.items()
    ]
    restored = _apply_moves_directly(board, moves, "KiCad Pilot: cancel Tab preview")
    orig_sel = suggestion.get("original_selection")
    if orig_sel is not None:
        _select_refs_on_board(board, orig_sel)
    suggestion["original_poses"] = {}
    suggestion["stage"] = "ready"
    return restored


def _find_staged_suggestion() -> tuple[str, dict[str, Any]] | None:
    """Return the most recent suggestion currently in `previewed`, `placed`, or `route_previewed` stage."""
    for sid in reversed(list(_ACTIVE_GHOST.keys())):
        s = _ACTIVE_GHOST.get(sid)
        if s and s.get("stage") in ("previewed", "placed", "route_previewed"):
            return sid, s
    return None


def _suggestion_public_payload(s: dict[str, Any], elapsed_ms: float) -> dict[str, Any]:
    stage = str(s.get("stage") or "ready")
    if stage == "route_previewed":
        c_idx = int(s.get("route_candidate_index") or 0)
        c_list = s.get("route_candidates") or []
        c_cnt = len(c_list)
        c_mode = s.get("route_candidate_mode")
        c_label = s.get("route_candidate_label")
        c_hint = s.get("route_candidate_hint")
    else:
        c_idx = int(s.get("candidate_index") or 0)
        c_list = s.get("candidates") or []
        c_cnt = len(c_list)
        c_mode = s.get("candidate_mode")
        c_label = s.get("candidate_label")
        c_hint = s.get("candidate_hint")

    payload: dict[str, Any] = {
        "has_suggestion": True,
        "suggestion_id": s["suggestion_id"],
        "stage": stage,
        "kind": s["kind"],
        "title": s["title"],
        "summary": s["summary"],
        "anchor_ref": s["anchor_ref"],
        "parts": list(s["parts"]),
        "moves": list(s["moves"]),
        "local_nets": list(s.get("local_nets") or []),
        "routes_count": len(s.get("local_nets") or s.get("routes") or []),
        "elapsed_ms": elapsed_ms,
    }
    if s.get("archetype"):
        payload["archetype"] = s["archetype"]
    if s.get("cursor_attach"):
        payload["cursor_attach"] = True
    if s.get("snap_anchors"):
        payload["snap_anchors"] = list(s["snap_anchors"])
    if s.get("anchor_pose"):
        payload["anchor_pose"] = dict(s["anchor_pose"])
    if s.get("remaining_channels") is not None:
        payload["remaining_channels"] = int(s["remaining_channels"])
    if s.get("channel_index") is not None:
        payload["channel_index"] = int(s["channel_index"])
    if s.get("total_channels") is not None:
        payload["total_channels"] = int(s["total_channels"])
    if s.get("has_channel_duplicate"):
        payload["has_channel_duplicate"] = True
    if s.get("broken_nets"):
        payload["broken_nets"] = list(s["broken_nets"])
    if c_cnt > 0:
        payload["candidate_index"] = c_idx
        payload["candidate_count"] = c_cnt
        payload["candidate_mode"] = c_mode
        payload["candidate_label"] = c_label
        payload["candidate_hint"] = c_hint
    if stage == "route_previewed":
        payload["routed_nets"] = list(s.get("preview_routed_nets") or [])
        payload["failed_nets"] = list(s.get("preview_failed_nets") or [])
        payload["tracks_created"] = int(s.get("preview_tracks_created") or 0)
        payload["vias_created"] = int(s.get("preview_vias_created") or 0)
    return payload


def predict_ghost_suggestion(
    selected_refs: list[str] | None = None,
    board: Any = None,
    draw_overlay: bool = True,
    ignore_dismissals: bool = False,
) -> dict[str, Any]:
    """Sub-second (<300ms) deterministic Tab Assist predictor (zero LLM calls).

    Evaluates Detector A (isomorphic channel replication), Detector B (chain/passive placement),
    and Detector C (jump-to-route when parts are already placed). When `ignore_dismissals=True`
    (explicit user Tab press via `/tab/step` or `/tab/smart`), clears prior Esc dismissal so
    cancelling a preview never blocks pressing Tab again!
    """
    global _DISMISSED_SELECTION
    t0 = time.perf_counter()

    if board is None:
        _, board = connect()

    resolved_refs = _resolve_selected_refs(board, selected_refs)
    sel_key = tuple(sorted(set(resolved_refs)))
    sel_set = set(resolved_refs)

    if ignore_dismissals:
        _DISMISSED_KEYS.clear()
        _DISMISSED_SELECTION = None

    # Check if a 3-stage Preview/Place workflow is already active
    staged = _find_staged_suggestion()
    if staged is not None:
        st_sid, st_sugg = staged
        st_stage = st_sugg.get("stage")
        cluster_refs = {str(st_sugg.get("anchor_ref") or "")} | {str(r) for r in (st_sugg.get("parts") or [])}
        cluster_refs.discard("")
        if sel_set and sel_set.issubset(cluster_refs):
            return _suggestion_public_payload(st_sugg, round((time.perf_counter() - t0) * 1000.0, 2))
        # Selection moved away from the active staged cluster:
        # - If previewed (unconfirmed placement), revert footprints back to their original poses!
        # - If route_previewed (unconfirmed route), revert temporary preview tracks/vias!
        # - If placed (already confirmed), leave footprints placed and simply drop the route prompt.
        if st_stage == "previewed":
            _restore_preview_poses(board, st_sugg)
        elif st_stage == "route_previewed":
            _restore_route_preview(board, st_sugg)
        _ACTIVE_GHOST.pop(st_sid, None)

    # Reset dismissals as soon as the user selects something different
    if _DISMISSED_SELECTION is not None and sel_key != _DISMISSED_SELECTION:
        _DISMISSED_KEYS.clear()
        _DISMISSED_SELECTION = None

    if not resolved_refs:
        if draw_overlay and (_GHOST_ITEM_IDS or _GHOST_ITEMS_BY_BOARD.get(id(board))):
            clear_ghost_overlay(board=board)
        return {
            "has_suggestion": False,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    snap = _extract_board_snapshot(board)

    # Evaluate Detector 0 (Elastic Heal for dragged/rotated routed parts),
    # Detector A (Channel Replication — including 2-channel selections!),
    # Multi-Select Direct Routing (>= 2 on-board parts),
    # Detector B (IC-aware Pareto Placement), then Detector C (Jump Straight to Routing!)
    chosen: dict[str, Any] | None = None
    for detector in (
        _detect_elastic_heal,
        _detect_channel_replication,
        _detect_multiselect_route_ready,
        _detect_passive_autocomplete,
        _detect_cluster_route_ready,
    ):
        cand = detector(snap, resolved_refs)
        if cand is None:
            continue
        if not cand.get("moves") and cand.get("stage") != "placed":
            continue
        if cand.get("dismissal_key") in _DISMISSED_KEYS:
            # User explicitly dismissed this exact suggestion at this anchor pose -> don't fall through!
            break
        chosen = cand
        break

    if chosen is None:
        # Even when normal Tab has no placement/route suggestion (e.g. channel is already placed & routed,
        # or user selected a part of a repeatable channel), check if explicit Duplicate (Space+D) is available!
        dup_probe = _detect_channel_replication(snap, resolved_refs, explicit_duplicate=True)
        if dup_probe is not None and dup_probe.get("moves"):
            chosen = dup_probe
        else:
            if draw_overlay and (_GHOST_ITEM_IDS or _GHOST_ITEMS_BY_BOARD.get(id(board))):
                clear_ghost_overlay(board=board)
            return {
                "has_suggestion": False,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

    if chosen.get("kind") != "channel_replication":
        try:
            dup_hint = _detect_channel_replication(snap, resolved_refs, explicit_duplicate=True)
            if dup_hint is not None and dup_hint.get("moves"):
                chosen["has_channel_duplicate"] = True
        except Exception:
            pass
    else:
        chosen["has_channel_duplicate"] = True

    sid = uuid.uuid4().hex[:10]
    chosen["suggestion_id"] = sid
    chosen["selection_key"] = sel_key
    chosen.setdefault("stage", "ready")
    _store_active_ghost(sid, chosen)

    if draw_overlay and chosen.get("moves"):
        render_ghost_overlay(chosen, board=board)

    # If already placed with unrouted nets, precompute route candidates in background so Tab/Shift+Tab is instant!
    if chosen.get("stage") == "placed" and chosen.get("kind") in ("cluster_route_ready", "multiselect_route"):
        _start_route_precompute_async(chosen, board, board_was_explicit=(board is not None and not os.environ.get("KICAD_PILOT_HEADLESS_PCB", "").strip()))

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return _suggestion_public_payload(chosen, elapsed_ms)


def _apply_moves_directly(board: Any, moves: list[dict[str, Any]], commit_msg: str) -> int:
    by_ref = fp_by_ref(board)
    to_flip: list[tuple[Any, int]] = []
    move_pairs: list[tuple[Any, dict[str, Any]]] = []
    for m in moves:
        fp = by_ref.get(m["ref"])
        if fp is None:
            continue
        target_lyr = str(m.get("layer") or "").strip()
        if target_lyr in ("F.Cu", "B.Cu"):
            want_lid = int(BoardLayer.BL_B_Cu) if target_lyr == "B.Cu" else int(BoardLayer.BL_F_Cu)
            cur_lid = int(getattr(fp, "layer", BoardLayer.BL_F_Cu))
            if cur_lid != want_lid:
                to_flip.append((fp, want_lid))
        move_pairs.append((fp, m))

    # KiCad 10.0.6+ requires native `board.flip_items()` to truly flip footprints (pads, mask, paste,
    # silkscreen, courtyard) between F.Cu and B.Cu; setting `fp.layer` alone is ignored by KiCad UpdateItems!
    if to_flip:
        flip_fps = [fp for fp, _ in to_flip]
        flipped_ok = False
        if hasattr(board, "flip_items"):
            try:
                res_fl = board.flip_items(flip_fps)
                flipped_ok = bool(res_fl)
            except Exception:
                flipped_ok = False
        if not flipped_ok:
            for fp, want_lid in to_flip:
                try:
                    fp.layer = want_lid
                except Exception:
                    pass

    updated: list[Any] = []
    for fp, m in move_pairs:
        fp.position = Vector2.from_xy_mm(float(m["x_mm"]), float(m["y_mm"]))
        fp.orientation = Angle.from_degrees(float(m["rotation_deg"]))
        if getattr(fp, "locked", False):
            try:
                fp.locked = False
            except Exception:
                pass
        updated.append(fp)
    if updated:
        with live_commit(board, commit_msg):
            board.update_items(updated)
    return len(updated)


def _apply_moves_helper(
    board: Any,
    board_was_explicit: bool,
    moves: list[dict[str, Any]],
    commit_msg: str,
) -> int:
    """Apply moves via `tools.placement.move_footprints` when connected (or `_apply_moves_directly` for layer flips)."""
    has_layer_flip = any(str(m.get("layer") or "").strip() == "B.Cu" for m in moves)
    if not has_layer_flip and (not board_was_explicit or os.environ.get("KICAD_PILOT_HEADLESS_PCB", "").strip()):
        try:
            from tools.placement import move_footprints

            fp_moves = [
                {
                    "reference": m["ref"],
                    "x_mm": float(m["x_mm"]),
                    "y_mm": float(m["y_mm"]),
                    "rotation_deg": float(m["rotation_deg"]),
                }
                for m in moves
            ]
            raw = move_footprints(fp_moves, commit_message=commit_msg)
            parsed = json.loads(raw)
            if parsed.get("status") == "ok":
                if hasattr(board, "_invalidate"):
                    board._invalidate()
                return len(parsed.get("moved") or [])
        except Exception:
            if not board_was_explicit:
                raise
    return _apply_moves_directly(board, moves, commit_msg)


def _build_cluster_pad_subsets(board: Any, cluster_refs: set[str]) -> dict[str, list[str]]:
    """Collect `{net_name: ['REF.PAD', ...]}` for all non-GND nets connecting >= 2 pads inside `cluster_refs`."""
    by_ref = fp_by_ref(board)
    net_pads: dict[str, list[str]] = defaultdict(list)
    net_refs: dict[str, set[str]] = defaultdict(set)
    for ref in sorted(cluster_refs, key=_ref_sort_key):
        fp = by_ref.get(ref)
        if fp is None or not getattr(fp, "definition", None):
            continue
        for p in getattr(fp.definition, "pads", None) or []:
            net = str(getattr(getattr(p, "net", None), "name", "") or "").strip()
            if _is_unconnected_net(net) or is_gnd_net(net):
                continue
            pnum = str(getattr(p, "number", "") or "").strip()
            if not pnum:
                continue
            pid = f"{ref}.{pnum}"
            if pid not in net_pads[net]:
                net_pads[net].append(pid)
                net_refs[net].add(ref)
    return {
        net: pads
        for net, pads in net_pads.items()
        if len(pads) >= 2 and len(net_refs[net]) >= 2
    }


def _all_net_pads_onboard(board: Any, net_names: Iterable[str]) -> bool:
    """True iff every non-TP pad on every net in `net_names` sits inside Edge.Cuts."""
    try:
        from tools.placement import _get_board_edge_bbox

        eb = _get_board_edge_bbox(board)
    except Exception:
        eb = None
    if eb is None:
        return True
    ex0, ey0, ex1, ey1 = eb
    targets = {str(n).strip().lower() for n in net_names if str(n).strip()}
    for fp in board.get_footprints():
        ref = str(getattr(getattr(getattr(fp, "reference_field", None), "text", None), "value", "") or "").strip()
        if _MECH_REF_RE.match(ref):
            continue
        defn = getattr(fp, "definition", None)
        if not defn:
            continue
        for p in getattr(defn, "pads", None) or []:
            pn = str(getattr(getattr(p, "net", None), "name", "") or "").strip().lower()
            if pn not in targets:
                continue
            px, py = to_mm(p.position.x), to_mm(p.position.y)
            if not (ex0 - 0.5 <= px <= ex1 + 0.5 and ey0 - 0.5 <= py <= ey1 + 0.5):
                return False
    return True


def _route_local_nets_detailed(
    suggestion: dict[str, Any],
    board: Any,
    board_was_explicit: bool,
    *,
    mode_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Route cluster nets cleanly: coupled diff pairs FIRST via `autoroute_diff_pairs`, then
    single-ended nets via obstacle-aware Rust A* `autoroute_nets(..., pad_subsets=...)`.

    NEVER falls back to collision-ignoring raw Manhattan segments (which would short pads!).
    """
    can_use_global_connect = (not board_was_explicit) or bool(
        os.environ.get("KICAD_PILOT_HEADLESS_PCB", "").strip()
    )
    if not can_use_global_connect:
        return {"routed_nets": [], "failed_nets": [], "tracks_created": 0, "vias_created": 0}

    cluster_refs = {str(suggestion.get("anchor_ref") or "")} | {str(r) for r in (suggestion.get("parts") or [])}
    cluster_refs.discard("")
    pad_subsets = _build_cluster_pad_subsets(board, cluster_refs)
    explicit_local = [str(n) for n in (suggestion.get("local_nets") or []) if str(n).strip()]
    if suggestion.get("kind") == "elastic_heal" and explicit_local:
        # Elastic Move: route strictly the broken nets to reconnect the moved footprint's pads to the live copper
        local_nets = explicit_local
        pad_subsets = {}
    elif suggestion.get("kind") in ("cluster_route_ready", "multiselect_route", "cluster_reroute") and explicit_local:
        # Route strictly the unrouted (or explicitly rerouted) nets for this selection
        local_nets = explicit_local
        pad_subsets = {n: pad_subsets[n] for n in local_nets if n in pad_subsets}
    else:
        local_nets = list(pad_subsets.keys()) if pad_subsets else explicit_local
    if not local_nets:
        return {"routed_nets": [], "failed_nets": [], "tracks_created": 0, "vias_created": 0}

    routed_names: list[str] = []
    failed_list: list[str] = []
    tracks_created = 0
    vias_created = 0
    errors: list[str] = []
    engines: list[str] = []

    snap_for_dp = _extract_board_snapshot(board)
    diff_pairs, single_nets = _split_diff_pairs(local_nets, fp_meta=snap_for_dp.get("fp_meta"), board=board)

    # 1) Route differential pairs FIRST as coupled Dubins pairs (only when all pads of the pair are on-board)
    for dp_pat, p_net, n_net in diff_pairs:
        if not _all_net_pads_onboard(board, (p_net, n_net)):
            single_nets.extend([p_net, n_net])
            continue
        try:
            from tools.autoroute import autoroute_diff_pairs

            raw_dp = autoroute_diff_pairs(
                [dp_pat],
                in_process=True,
                fast=True,
                refill_zones=False,
            )
            parsed_dp = json.loads(raw_dp)
            dp_ok = parsed_dp.get("status") == "ok" and int(parsed_dp.get("failed_count") or 0) == 0
            if dp_ok:
                routed_names.extend([p_net, n_net])
                tracks_created += int(
                    parsed_dp.get("segments_added")
                    or parsed_dp.get("tracks_created")
                    or parsed_dp.get("segments_created")
                    or 0
                )
                vias_created += int(parsed_dp.get("vias_added") or parsed_dp.get("vias_created") or 0)
                if parsed_dp.get("engine"):
                    engines.append(str(parsed_dp["engine"]))
            else:
                # Fallback to single-ended pad-subset A* if coupled pair couldn't close
                single_nets.extend([p_net, n_net])
        except Exception:
            single_nets.extend([p_net, n_net])

    # 2) Route remaining single-ended nets via in-process Rust A* with cluster pad_subsets.
    #    Split into two fast waves when mixed: tight local signal nets FIRST, wider/power nets SECOND,
    #    so wide power traces never build a copper wall trapping short adjacent IC/passive signal ties!
    if single_nets:
        signal_wave: list[str] = []
        wide_wave: list[str] = []
        try:
            from tools.design_rules import load_project_rules_dict, resolve_net_rule

            proj_rules = load_project_rules_dict(board)
        except Exception:
            proj_rules = None
        for sn in single_nets:
            w_mm = 0.2
            if proj_rules is not None:
                try:
                    w_mm = float(resolve_net_rule(proj_rules, sn).get("track_width_mm") or 0.2)
                except Exception:
                    w_mm = 0.2
            if w_mm > 0.35 or is_power_net(sn):
                wide_wave.append(sn)
            else:
                signal_wave.append(sn)

        waves = [w for w in (signal_wave, wide_wave) if w]
        try:
            from tools.autoroute import autoroute_nets

            for wave_nets in waves:
                se_subsets = {n: pad_subsets[n] for n in wave_nets if n in pad_subsets}
                ar_kwargs: dict[str, Any] = {
                    "fast": bool(mode_params.get("fast", True)) if mode_params else True,
                    "in_process": True,
                    "pad_subsets": se_subsets or None,
                    "allow_blocker_shove": bool(mode_params.get("allow_blocker_shove", False)) if mode_params else False,
                    "allow_escalation": bool(mode_params.get("allow_escalation", False)) if mode_params else False,
                    "body_keepouts": bool(mode_params.get("body_keepouts", True)) if mode_params else True,
                    "negotiate": bool(mode_params.get("negotiate", True)) if mode_params else True,
                    "refill_zones": False,
                    "verify_drc": False,
                }
                if mode_params:
                    if mode_params.get("layers") is not None:
                        ar_kwargs["layers"] = list(mode_params["layers"])
                    if mode_params.get("via_cost") is not None:
                        ar_kwargs["via_cost"] = int(mode_params["via_cost"])
                    if mode_params.get("layer_costs") is not None:
                        ar_kwargs["layer_costs"] = list(mode_params["layer_costs"])
                    if mode_params.get("clearance_mm") is not None:
                        ar_kwargs["clearance_mm"] = float(mode_params["clearance_mm"])
                    if mode_params.get("track_width_mm") is not None:
                        ar_kwargs["track_width_mm"] = float(mode_params["track_width_mm"])
                        ar_kwargs["respect_explicit_width"] = True
                raw = autoroute_nets(wave_nets, **ar_kwargs)
                parsed = json.loads(raw)
                if parsed.get("status") == "ok":
                    se_failed = [str(n) for n in (parsed.get("failed_nets") or parsed.get("failed") or []) if n]
                    failed_set = set(se_failed)
                    failed_list.extend(se_failed)
                    routed_list = parsed.get("routed_nets") or parsed.get("routed")
                    if isinstance(routed_list, list):
                        se_routed = [str(n) for n in routed_list if n]
                    elif isinstance(routed_list, int):
                        se_routed = [n for n in wave_nets if n not in failed_set][:routed_list]
                    else:
                        all_nets = [str(n) for n in (parsed.get("nets") or wave_nets) if n]
                        routed_count = int(parsed.get("routed_count") or 0)
                        se_routed = [n for n in all_nets if n not in failed_set]
                        if routed_count > 0 and len(se_routed) > routed_count:
                            se_routed = se_routed[:routed_count]
                        elif routed_count == 0 and not se_failed:
                            se_routed = []
                    routed_names.extend(se_routed)
                    tracks_created += int(
                        parsed.get("segments_added")
                        or parsed.get("tracks_created")
                        or parsed.get("segments_created")
                        or 0
                    )
                    vias_created += int(parsed.get("vias_added") or parsed.get("vias_created") or 0)
                    if parsed.get("engine"):
                        engines.append(str(parsed["engine"]))
                else:
                    failed_list.extend(wave_nets)
                    errors.append(str(parsed.get("error") or parsed.get("message") or "Autoroute failed"))
        except Exception as exc:
            failed_list.extend(n for n in single_nets if n not in routed_names and n not in failed_list)
            errors.append(str(exc))

    if hasattr(board, "_invalidate"):
        board._invalidate()

    res: dict[str, Any] = {
        "routed_nets": routed_names,
        "failed_nets": failed_list,
        "tracks_created": tracks_created,
        "vias_created": vias_created,
        "engine": "+".join(dict.fromkeys(engines)),
    }
    if errors:
        res["error"] = "; ".join(errors)
    return res


def _route_local_nets(
    suggestion: dict[str, Any],
    board_was_explicit: bool,
    board: Any = None,
) -> int:
    if board is None:
        _, board = connect()
    res = _route_local_nets_detailed(suggestion, board, board_was_explicit)
    return len(res.get("routed_nets") or [])


def _resolve_active_suggestion(suggestion_id: str | None) -> tuple[str | None, dict[str, Any] | None]:
    if suggestion_id is None:
        if not _ACTIVE_GHOST:
            return None, None
        sid = next(reversed(_ACTIVE_GHOST))
        return sid, _ACTIVE_GHOST.get(sid)
    sid = str(suggestion_id)
    return sid, _ACTIVE_GHOST.get(sid)


def duplicate_tab_suggestion(
    selected_refs: list[str] | None = None,
    board: Any = None,
) -> dict[str, Any]:
    """Explicit `Tab+D` channel duplication: detect isomorphic sibling channels for `selected_refs`
    and immediately enter Stage-1 highlighted footprint preview (`Tab -> Place -> Route`, `Esc` to cancel)."""
    t0 = time.perf_counter()
    board_was_explicit = board is not None
    if board is None:
        _, board = connect()

    # Revert any unconfirmed active preview first so snapshot reflects true board state
    staged = _find_staged_suggestion()
    if staged is not None:
        st_sid, st_sugg = staged
        if st_sugg.get("stage") == "previewed":
            _restore_preview_poses(board, st_sugg)
        _ACTIVE_GHOST.pop(st_sid, None)

    resolved_refs = _resolve_selected_refs(board, selected_refs)
    if not resolved_refs:
        return {
            "ok": True,
            "stage": "noop",
            "message": "Select any part in a placed channel to duplicate (Space+D)",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    snap = _extract_board_snapshot(board)
    cand = _detect_channel_replication(snap, resolved_refs, explicit_duplicate=True)
    if cand is None or not cand.get("moves"):
        lbl = ", ".join(resolved_refs[:3])
        return {
            "ok": True,
            "stage": "noop",
            "message": f"{lbl}: no repeatable unplaced sibling channel found",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    sid = uuid.uuid4().hex[:10]
    cand["suggestion_id"] = sid
    cand["selection_key"] = tuple(sorted(set(resolved_refs)))
    cand["stage"] = "ready"
    _store_active_ghost(sid, cand)
    prev = preview_tab_suggestion(suggestion_id=sid, board=board)
    prev["action"] = "duplicate"
    return prev


def preview_tab_suggestion(
    suggestion_id: str | None = None,
    board: Any = None,
) -> dict[str, Any]:
    """Stage 1 (1st Tab): Move real footprints to proposed poses & highlight them in KiCad (reversible via Esc)."""
    t0 = time.perf_counter()
    sid, suggestion = _resolve_active_suggestion(suggestion_id)
    if suggestion is None or sid is None:
        return {"ok": False, "error": "No active Tab suggestion to preview."}

    if board is None:
        _, board = connect()

    # Clear any legacy Eco1.User ghost boxes if present
    try:
        clear_ghost_overlay(board=board)
    except Exception:
        pass

    # If already previewed, re-highlight cleanly and return
    if suggestion.get("stage") == "previewed":
        _select_refs_on_board(board, suggestion.get("parts") or [])
        return {
            "ok": True,
            "stage": "previewed",
            "suggestion_id": sid,
            "kind": suggestion["kind"],
            "summary": suggestion["summary"],
            "anchor_ref": suggestion["anchor_ref"],
            "parts": list(suggestion.get("parts") or []),
            "moves": list(suggestion.get("moves") or []),
            "cursor_attach": bool(suggestion.get("cursor_attach", False)),
            **({"snap_anchors": list(suggestion["snap_anchors"])} if suggestion.get("snap_anchors") else {}),
            **({"anchor_pose": dict(suggestion["anchor_pose"])} if suggestion.get("anchor_pose") else {}),
            **({"remaining_channels": int(suggestion["remaining_channels"])} if suggestion.get("remaining_channels") is not None else {}),
            **({"channel_index": int(suggestion["channel_index"])} if suggestion.get("channel_index") is not None else {}),
            **({"total_channels": int(suggestion["total_channels"])} if suggestion.get("total_channels") is not None else {}),
            "local_nets": list(suggestion.get("local_nets") or []),
            "moved": len(suggestion.get("moves") or []),
            **({
                "candidate_index": int(suggestion.get("candidate_index") or 0),
                "candidate_count": len(suggestion.get("candidates") or []),
                "candidate_mode": suggestion.get("candidate_mode"),
                "candidate_label": suggestion.get("candidate_label"),
                "candidate_hint": suggestion.get("candidate_hint"),
            } if suggestion.get("candidates") else {}),
            **({"archetype": suggestion["archetype"]} if suggestion.get("archetype") else {}),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Revert any OTHER previewed suggestion before starting a new preview
    for other_sid, other in list(_ACTIVE_GHOST.items()):
        if other_sid != sid and other.get("stage") == "previewed":
            _restore_preview_poses(board, other)

    by_ref = fp_by_ref(board)
    moves = list(suggestion.get("moves") or [])
    orig_poses: dict[str, dict[str, float]] = {}
    for m in moves:
        ref = m["ref"]
        fp = by_ref.get(ref)
        if fp is None:
            continue
        cur_lid = int(getattr(fp, "layer", BoardLayer.BL_F_Cu))
        orig_poses[ref] = {
            "x_mm": float(to_mm(fp.position.x)),
            "y_mm": float(to_mm(fp.position.y)),
            "rotation_deg": float(getattr(getattr(fp, "orientation", None), "degrees", 0.0) or 0.0) % 360.0,
            "layer": "B.Cu" if cur_lid == int(BoardLayer.BL_B_Cu) else "F.Cu",
        }

    suggestion["original_poses"] = orig_poses
    suggestion["original_selection"] = list(suggestion.get("selection_key") or [suggestion.get("anchor_ref", "")])
    moved_count = _apply_moves_directly(board, moves, f"KiCad Pilot Tab Preview: {suggestion['summary']}")
    _select_refs_on_board(board, [m["ref"] for m in moves])
    suggestion["stage"] = "previewed"

    return {
        "ok": True,
        "stage": "previewed",
        "suggestion_id": sid,
        "kind": suggestion["kind"],
        "summary": suggestion["summary"],
        "anchor_ref": suggestion["anchor_ref"],
        "parts": list(suggestion.get("parts") or []),
        "moves": list(moves),
        "cursor_attach": bool(suggestion.get("cursor_attach", False)),
        **({"snap_anchors": list(suggestion["snap_anchors"])} if suggestion.get("snap_anchors") else {}),
        **({"anchor_pose": dict(suggestion["anchor_pose"])} if suggestion.get("anchor_pose") else {}),
        **({"remaining_channels": int(suggestion["remaining_channels"])} if suggestion.get("remaining_channels") is not None else {}),
        **({"channel_index": int(suggestion["channel_index"])} if suggestion.get("channel_index") is not None else {}),
        **({"total_channels": int(suggestion["total_channels"])} if suggestion.get("total_channels") is not None else {}),
        "local_nets": list(suggestion.get("local_nets") or []),
        "moved": moved_count,
        **({
            "candidate_index": int(suggestion.get("candidate_index") or 0),
            "candidate_count": len(suggestion.get("candidates") or []),
            "candidate_mode": suggestion.get("candidate_mode"),
            "candidate_label": suggestion.get("candidate_label"),
            "candidate_hint": suggestion.get("candidate_hint"),
        } if suggestion.get("candidates") else {}),
        **({"archetype": suggestion["archetype"]} if suggestion.get("archetype") else {}),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ---------------------------------------------------------------------------
# Reversible Route Candidate Preview, Candidate Cycling (Tab / Shift+Tab), & Enter Commit
# ---------------------------------------------------------------------------


def _snapshot_copper_records(board: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Capture lightweight track & via dicts (including UUIDs) for exact route-preview rollback."""
    tr_recs: list[dict[str, Any]] = []
    for t in board.get_tracks() or []:
        try:
            tr_recs.append(
                {
                    "uid": _item_uuid(t),
                    "net": str(getattr(getattr(t, "net", None), "name", "") or ""),
                    "layer": int(getattr(t, "layer", BoardLayer.BL_F_Cu)),
                    "width_nm": int(getattr(t, "width", from_mm(0.2))),
                    "sx": int(t.start.x),
                    "sy": int(t.start.y),
                    "ex": int(t.end.x),
                    "ey": int(t.end.y),
                }
            )
        except Exception:
            continue
    via_recs: list[dict[str, Any]] = []
    for v in board.get_vias() or []:
        try:
            via_recs.append(
                {
                    "uid": _item_uuid(v),
                    "net": str(getattr(getattr(v, "net", None), "name", "") or ""),
                    "x": int(v.position.x),
                    "y": int(v.position.y),
                    "diam_nm": int(getattr(v, "diameter", from_mm(0.6))),
                    "drill_nm": int(getattr(v, "drill_diameter", from_mm(0.3))),
                }
            )
        except Exception:
            continue
    return tr_recs, via_recs


def _rip_local_heal_stubs(
    board: Any,
    broken_nets: list[str],
    heal_window: tuple[float, float, float, float],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Rip ONLY tracks/vias on `broken_nets` inside `heal_window` (never touches unrelated board copper!)."""
    target_set = set(broken_nets)
    wx0, wy0, wx1, wy1 = heal_window
    to_rm: list[Any] = []
    ripped_tr: list[dict[str, Any]] = []
    ripped_v: list[dict[str, Any]] = []

    for t in board.get_tracks() or []:
        net = str(getattr(getattr(t, "net", None), "name", "") or "")
        if net not in target_set:
            continue
        sx, sy = float(to_mm(t.start.x)), float(to_mm(t.start.y))
        ex, ey = float(to_mm(t.end.x)), float(to_mm(t.end.y))
        in_win = (wx0 <= sx <= wx1 and wy0 <= sy <= wy1) or (wx0 <= ex <= wx1 and wy0 <= ey <= wy1)
        if in_win:
            to_rm.append(t)
            ripped_tr.append(
                {
                    "net": net,
                    "layer": int(getattr(t, "layer", BoardLayer.BL_F_Cu)),
                    "width_nm": int(getattr(t, "width", from_mm(0.2))),
                    "sx": int(t.start.x),
                    "sy": int(t.start.y),
                    "ex": int(t.end.x),
                    "ey": int(t.end.y),
                }
            )
    for v in board.get_vias() or []:
        net = str(getattr(getattr(v, "net", None), "name", "") or "")
        if net not in target_set:
            continue
        vx, vy = float(to_mm(v.position.x)), float(to_mm(v.position.y))
        if wx0 <= vx <= wx1 and wy0 <= vy <= wy1:
            to_rm.append(v)
            ripped_v.append(
                {
                    "net": net,
                    "x": int(v.position.x),
                    "y": int(v.position.y),
                    "diam_nm": int(getattr(v, "diameter", from_mm(0.6))),
                    "drill_nm": int(getattr(v, "drill_diameter", from_mm(0.3))),
                }
            )
    if to_rm:
        with live_commit(board, f"KiCad Pilot Elastic Heal: clear {len(to_rm)} local stub(s)"):
            board.remove_items(to_rm)
        if hasattr(board, "_invalidate"):
            board._invalidate()
    return ripped_tr, ripped_v


def _seg_to_seg_dist(
    ax1: float, ay1: float, ax2: float, ay2: float,
    bx1: float, by1: float, bx2: float, by2: float,
) -> float:
    if _segments_cross((ax1, ay1), (ax2, ay2), (bx1, by1), (bx2, by2)):
        return 0.0
    return min(
        _pt_seg_dist(ax1, ay1, bx1, by1, bx2, by2),
        _pt_seg_dist(ax2, ay2, bx1, by1, bx2, by2),
        _pt_seg_dist(bx1, by1, ax1, ay1, ax2, ay2),
        _pt_seg_dist(bx2, by2, ax1, ay1, ax2, ay2),
    )


def _surgical_elastic_stitch(
    board: Any,
    suggestion: dict[str, Any],
) -> tuple[list[str], list[str], int]:
    """Trace-preserving Elastic Move heal:
    Instead of ripping up the engineer's original trace, find the closest dangling trace endpoint
    on each broken net and stitch a clean obstacle-free 1-segment or 45-deg chamfered 2-segment jog
    straight to the moved component's pad (<15ms, 0 vias, 100% original trace layout preserved!).

    Returns `(stitched_nets, remaining_nets, tracks_created)`.
    """
    broken_nets = list(suggestion.get("broken_nets") or suggestion.get("local_nets") or [])
    if not broken_nets:
        return [], [], 0
    moved_refs = [str(suggestion.get("anchor_ref") or "")] + [str(r) for r in (suggestion.get("parts") or [])]
    moved_refs = [r for r in moved_refs if r]
    if not moved_refs:
        return [], broken_nets, 0

    snap = _extract_board_snapshot(board)
    fp_meta = snap["fp_meta"]
    tracks_by_net = snap["tracks_by_net"]
    vias_by_net = snap.get("vias_by_net") or {}
    board_bbox = snap.get("board_bbox")

    # Pre-collect all pads/tracks/vias for fast collision verification
    all_pads: list[tuple[str, str, bool, float, float, float]] = []
    for ref, m in fp_meta.items():
        if m["is_offboard"]:
            continue
        fl = str(m.get("layer") or "F.Cu")
        for p in m["pads"]:
            all_pads.append((p["net"], fl, bool(p.get("is_pth", False)), p["x_mm"], p["y_mm"], p["radius_mm"]))
    all_tracks: list[tuple[str, str, float, float, float, float, float]] = []
    for n, trs in tracks_by_net.items():
        for tr in trs:
            all_tracks.append((n, str(tr.get("layer") or "F.Cu"), float(tr.get("width_mm") or 0.2), tr["sx"], tr["sy"], tr["ex"], tr["ey"]))
    all_vias: list[tuple[str, float, float, float]] = []
    for n, vs in vias_by_net.items():
        for vx, vy, vr in vs:
            all_vias.append((n, vx, vy, vr))

    def _path_is_clear(net: str, layer: str, width_mm: float, segs: list[tuple[float, float, float, float]], extra_segs: list[tuple[str, str, float, float, float, float, float]]) -> bool:
        half_w = 0.5 * width_mm
        for x1, y1, x2, y2 in segs:
            if board_bbox is not None:
                bx0, by0, bx1, by1 = board_bbox
                mrg = half_w + 0.25
                if min(x1, x2) < bx0 + mrg or max(x1, x2) > bx1 - mrg or min(y1, y2) < by0 + mrg or max(y1, y2) > by1 - mrg:
                    return False
            # Other-net pads
            for pnet, player, is_pth, px, py, pr in all_pads:
                if pnet == net:
                    continue
                if not is_pth and player != layer:
                    continue
                if _pt_seg_dist(px, py, x1, y1, x2, y2) < pr + half_w + 0.16:
                    return False
            # Other-net tracks on same layer
            for tnet, tlayer, tw, sx, sy, ex, ey in all_tracks:
                if tnet == net or tlayer != layer:
                    continue
                if _seg_to_seg_dist(x1, y1, x2, y2, sx, sy, ex, ey) < half_w + 0.5 * tw + 0.16:
                    return False
            for tnet, tlayer, tw, sx, sy, ex, ey in extra_segs:
                if tnet == net or tlayer != layer:
                    continue
                if _seg_to_seg_dist(x1, y1, x2, y2, sx, sy, ex, ey) < half_w + 0.5 * tw + 0.16:
                    return False
            # Other-net vias
            for vnet, vx, vy, vr in all_vias:
                if vnet == net:
                    continue
                if _pt_seg_dist(vx, vy, x1, y1, x2, y2) < vr + half_w + 0.18:
                    return False
        return True

    def _candidate_jogs(ex: float, ey: float, px: float, py: float) -> list[list[tuple[float, float, float, float]]]:
        dx, dy = px - ex, py - ey
        adx, ady = abs(dx), abs(dy)
        cands: list[list[tuple[float, float, float, float]]] = []
        if adx <= 0.08 or ady <= 0.08 or abs(adx - ady) <= 0.08:
            cands.append([(ex, ey, px, py)])
        else:
            # 45-degree chamfered doglegs (both orientations) — native EE routing aesthetic!
            diag = min(adx, ady)
            sx = 1.0 if dx > 0 else -1.0
            sy = 1.0 if dy > 0 else -1.0
            # Diagonal first from existing trace endpoint, then H/V into pad
            m1 = (round(ex + sx * diag, 4), round(ey + sy * diag, 4))
            cands.append([(ex, ey, m1[0], m1[1]), (m1[0], m1[1], px, py)])
            # H/V first from existing trace endpoint, then 45-deg into pad
            m2 = (round(px - sx * diag, 4), round(py - sy * diag, 4))
            cands.append([(ex, ey, m2[0], m2[1]), (m2[0], m2[1], px, py)])
            # Orthogonal L fallbacks
            cands.append([(ex, ey, px, ey), (px, ey, px, py)])
            cands.append([(ex, ey, ex, py), (ex, py, px, py)])
            # Direct straight line fallback if very short (< 2.0 mm)
            if math.hypot(dx, dy) <= 2.0:
                cands.append([(ex, ey, px, py)])
        return cands

    stitched_nets: list[str] = []
    remaining_nets: list[str] = []
    new_segs_spec: list[tuple[str, str, float, float, float, float, float]] = []

    for net in broken_nets:
        trs = tracks_by_net.get(net) or []
        if not trs:
            remaining_nets.append(net)
            continue

        # Find disconnected pad(s) on `moved_refs` for this net
        disc_pads: list[tuple[float, float, bool, str]] = []
        for mref in moved_refs:
            mm = fp_meta.get(mref)
            if not mm:
                continue
            for p in mm["pads"]:
                if p["net"] == net and not _pad_touches_any_track(p, mm["layer"], trs):
                    disc_pads.append((p["x_mm"], p["y_mm"], bool(p.get("is_pth", False)), str(mm["layer"])))
        if not disc_pads:
            stitched_nets.append(net)
            continue

        # Build endpoint degrees on `net` to locate dangling tips of the existing trace
        end_pts: list[tuple[float, float, str, float]] = []
        for tr in trs:
            end_pts.append((tr["sx"], tr["sy"], str(tr.get("layer") or "F.Cu"), float(tr.get("width_mm") or 0.2)))
            end_pts.append((tr["ex"], tr["ey"], str(tr.get("layer") or "F.Cu"), float(tr.get("width_mm") or 0.2)))

        dangling_tips: list[tuple[float, float, str, float]] = []
        for i, (ex, ey, elyr, ew) in enumerate(end_pts):
            deg = 0
            for j, (ox, oy, olyr, _) in enumerate(end_pts):
                if i != j and olyr == elyr and math.hypot(ex - ox, ey - oy) <= 0.15:
                    deg += 1
                    break
            if deg > 0:
                continue
            # Skip tips already touching a via or another pad on `net`
            if any(math.hypot(ex - vx, ey - vy) <= vr + 0.15 for vx, vy, vr in (vias_by_net.get(net) or [])):
                continue
            if any(
                pnet == net and (is_pth or player == elyr) and math.hypot(ex - px, ey - py) <= pr + 0.22
                for pnet, player, is_pth, px, py, pr in all_pads
            ):
                continue
            dangling_tips.append((ex, ey, elyr, ew))

        if not dangling_tips:
            remaining_nets.append(net)
            continue

        net_ok = True
        net_staged: list[tuple[str, str, float, float, float, float, float]] = []
        for px, py, is_pth, fp_layer in disc_pads:
            compat_tips = [t for t in dangling_tips if is_pth or t[2] == fp_layer]
            if not compat_tips:
                net_ok = False
                break
            compat_tips.sort(key=lambda t: math.hypot(t[0] - px, t[1] - py))
            ex, ey, elyr, ew = compat_tips[0]
            if math.hypot(ex - px, ey - py) > 12.0:
                net_ok = False
                break
            chosen_segs: list[tuple[float, float, float, float]] | None = None
            for cand in _candidate_jogs(ex, ey, px, py):
                if _path_is_clear(net, elyr, ew, cand, new_segs_spec + net_staged):
                    chosen_segs = cand
                    break
            if chosen_segs is None:
                net_ok = False
                break
            for x1, y1, x2, y2 in chosen_segs:
                if math.hypot(x2 - x1, y2 - y1) >= 0.03:
                    net_staged.append((net, elyr, ew, x1, y1, x2, y2))

        if net_ok and net_staged:
            stitched_nets.append(net)
            new_segs_spec.extend(net_staged)
        else:
            remaining_nets.append(net)

    tracks_created = 0
    if new_segs_spec:
        from kipy.board_types import Track

        nets_by_name = {n.name: n for n in (board.get_nets() or []) if n and n.name}
        to_create: list[Any] = []
        for net, lyr, w_mm, x1, y1, x2, y2 in new_segs_spec:
            nobj = nets_by_name.get(net)
            if nobj is None:
                continue
            seg = Track()
            seg.net = nobj
            seg.layer = int(BoardLayer.BL_B_Cu) if lyr == "B.Cu" else int(BoardLayer.BL_F_Cu)
            seg.width = from_mm(w_mm)
            seg.start = Vector2.from_xy_mm(x1, y1)
            seg.end = Vector2.from_xy_mm(x2, y2)
            to_create.append(seg)
        if to_create:
            with live_commit(board, f"KiCad Pilot Elastic Nudge: {len(stitched_nets)} net(s)"):
                board.create_items(to_create)
            if hasattr(board, "_invalidate"):
                board._invalidate()
            tracks_created = len(to_create)

    return stitched_nets, remaining_nets, tracks_created


def _inject_cached_route_preview(board: Any, cached: dict[str, Any]) -> tuple[int, int]:
    """Inject pre-computed Rust A* segments & vias onto `board` in a single fast (<25ms) IPC call."""
    segs = list(cached.get("segments") or [])
    vias = list(cached.get("vias") or [])
    if not segs and not vias:
        return 0, 0
    from kipy.board_types import Track, Via

    nets_by_name = {n.name: n for n in (board.get_nets() or []) if n and n.name}
    to_create: list[Any] = []
    tr_cnt = 0
    via_cnt = 0
    for s in segs:
        nobj = nets_by_name.get(str(s.get("net") or ""))
        if nobj is None:
            continue
        sm = s.get("start_mm") or [0.0, 0.0]
        em = s.get("end_mm") or [0.0, 0.0]
        if math.hypot(float(em[0]) - float(sm[0]), float(em[1]) - float(sm[1])) < 0.02:
            continue
        t = Track()
        t.net = nobj
        lyr_name = str(s.get("layer") or "F.Cu")
        if lyr_name == "B.Cu":
            t.layer = int(BoardLayer.BL_B_Cu)
        elif lyr_name == "F.Cu":
            t.layer = int(BoardLayer.BL_F_Cu)
        else:
            try:
                t.layer = int(board.get_layer_by_name(lyr_name))
            except Exception:
                t.layer = int(BoardLayer.BL_F_Cu)
        t.width = from_mm(float(s.get("width_mm") or 0.2))
        t.start = Vector2.from_xy_mm(float(sm[0]), float(sm[1]))
        t.end = Vector2.from_xy_mm(float(em[0]), float(em[1]))
        to_create.append(t)
        tr_cnt += 1
    for v in vias:
        nobj = nets_by_name.get(str(v.get("net") or ""))
        if nobj is None:
            continue
        vo = Via()
        vo.net = nobj
        vo.position = Vector2.from_xy_mm(float(v["x_mm"]), float(v["y_mm"]))
        vo.diameter = from_mm(float(v.get("size_mm") or 0.6))
        vo.drill_diameter = from_mm(float(v.get("drill_mm") or 0.3))
        to_create.append(vo)
        via_cnt += 1
    if to_create:
        with live_commit(board, f"KiCad Pilot Tab Route Preview ({cached.get('mode', 'auto')})"):
            board.create_items(to_create)
        if hasattr(board, "_invalidate"):
            board._invalidate()
    return tr_cnt, via_cnt


def _start_route_precompute_async(
    suggestion: dict[str, Any],
    board: Any,
    board_was_explicit: bool,
    *,
    data_dir: Path | None = None,
) -> None:
    """Pre-compute deterministic Pareto route candidates (Planar, Direct, Aggressive) in a background
    daemon thread on an isolated in-memory PCB snapshot so Tab / Shift+Tab route cycling is instant!"""
    if suggestion.get("_precompute_started"):
        return
    if suggestion.get("kind") in ("channel_replication", "elastic_heal"):
        return
    if board_was_explicit and not os.environ.get("KICAD_PILOT_HEADLESS_PCB", "").strip():
        return
    if not hasattr(board, "get_as_string"):
        return

    cluster_refs = {str(suggestion.get("anchor_ref") or "")} | {str(r) for r in (suggestion.get("parts") or [])}
    cluster_refs.discard("")
    pad_subsets = _build_cluster_pad_subsets(board, cluster_refs)
    explicit_local = [str(n) for n in (suggestion.get("local_nets") or []) if str(n).strip()]
    if suggestion.get("kind") in ("cluster_route_ready", "multiselect_route") and explicit_local:
        local_nets = explicit_local
        pad_subsets = {n: pad_subsets[n] for n in local_nets if n in pad_subsets}
    else:
        local_nets = list(pad_subsets.keys()) if pad_subsets else explicit_local
    if not local_nets:
        return

    # Persist background precompute directly into _PERSISTENT_ROUTE_CACHE so ALL 3 deterministic
    # profiles are ready in <25ms even if the user cancels and comes back later!
    rkey_bg = _route_cache_key(board, cluster_refs, local_nets)
    existing_bg = _PERSISTENT_ROUTE_CACHE.get(rkey_bg) or {}

    try:
        pcb_text = board.get_as_string()
    except Exception:
        return
    if not pcb_text or "(kicad_pcb" not in pcb_text:
        return

    try:
        copper_layers = int(board.get_copper_layer_count())
    except Exception:
        copper_layers = 2

    base_clr = 0.2
    net_widths: dict[str, float] = {}
    try:
        from tools.design_rules import load_project_rules_dict, resolve_net_rule

        pr = load_project_rules_dict(board)
        base_clr = float((pr.get("rules") or {}).get("min_clearance_mm") or 0.2)
        for n in local_nets:
            try:
                net_widths[n] = float(resolve_net_rule(pr, n).get("track_width_mm") or 0.2)
            except Exception:
                net_widths[n] = 0.2
    except Exception:
        pass

    from tools.style_profile import load_style_profile, ordered_routing_modes, routing_params_for_mode

    prof = load_style_profile(data_dir)
    modes = [m for m in ordered_routing_modes(prof, copper_layers=copper_layers) if m["id"] != "smart"]
    if not modes:
        return

    suggestion["_precompute_started"] = True
    precomputed: dict[str, dict[str, Any]] = {}
    events: dict[str, threading.Event] = {m["id"]: threading.Event() for m in modes}
    for m in modes:
        if m["id"] in existing_bg:
            precomputed[m["id"]] = existing_bg[m["id"]]
            events[m["id"]].set()
    suggestion["precomputed_routes"] = precomputed
    suggestion["precompute_events"] = events
    modes_to_solve = [m for m in modes if m["id"] not in existing_bg]
    if not modes_to_solve:
        return
    cancel_ev = threading.Event()
    suggestion["_precompute_cancel"] = cancel_ev

    def _worker() -> None:
        td = None
        try:
            from tools.autoroute import route_nets_via_session

            td = tempfile.mkdtemp(prefix="kp_route_pre_")
            snap_path = Path(td) / "snap.kicad_pcb"
            snap_path.write_text(pcb_text, encoding="utf-8")
            for m in modes_to_solve:
                m_id = m["id"]
                if cancel_ev.is_set():
                    events[m_id].set()
                    continue
                try:
                    mp = routing_params_for_mode(m_id, prof, copper_layers=copper_layers, base_clearance_mm=base_clr)
                    res = route_nets_via_session(
                        snap_path,
                        list(local_nets),
                        layers=mp.get("layers"),
                        clearance_mm=float(mp.get("clearance_mm") or base_clr),
                        via_cost=int(mp.get("via_cost") or 260),
                        layer_costs=mp.get("layer_costs"),
                        net_widths=net_widths or None,
                        pad_subsets=pad_subsets or None,
                        negotiate=bool(mp.get("negotiate", True)),
                        stage2_retry_failed=bool(mp.get("allow_escalation", False)),
                        reuse_session=True,
                    )
                    entry = {
                        "mode": m_id,
                        "routed_nets": list(res.get("routed") or []),
                        "failed_nets": list(res.get("failed") or []),
                        "segments": list(res.get("segments") or []),
                        "vias": list(res.get("vias") or []),
                    }
                    precomputed[m_id] = entry
                    if entry["segments"] or entry["vias"]:
                        cache_route_candidate(rkey_bg, m_id, entry)
                except Exception:
                    pass
                finally:
                    events[m_id].set()
        except Exception:
            for ev in events.values():
                ev.set()
        finally:
            if td:
                try:
                    import shutil
                    shutil.rmtree(td, ignore_errors=True)
                except Exception:
                    pass

    threading.Thread(target=_worker, daemon=True, name="kp-route-precompute").start()


def _write_tmp_pcb_snapshot(td: str, pcb_text: str) -> Path:
    snap_path = Path(td) / "snap.kicad_pcb"
    snap_path.write_text(pcb_text, encoding="utf-8")
    return snap_path


def cancel_board_route_prewarmer() -> int:
    """Bump the pre-warmer generation so any in-flight background scan aborts immediately."""
    global _BOARD_PREWARM_GEN
    with _BOARD_PREWARM_LOCK:
        _BOARD_PREWARM_GEN += 1
        return _BOARD_PREWARM_GEN


def start_board_route_prewarmer(
    board: Any = None,
    *,
    focus_refs: list[str] | None = None,
    data_dir: Path | None = None,
    max_clusters: int = 8,
    min_interval_s: float = 2.0,
) -> bool:
    """Event-driven dirty-cluster background pre-warmer (zero idle CPU!).

    Scans placed-but-unrouted clusters across the board (prioritizing `focus_refs` and nearest neighbors),
    skips every cluster/profile already warm in `_PERSISTENT_ROUTE_CACHE`, and solves only dirty clusters
    on 1 background thread reusing ONE shared Rust `RouterSession` over a single `/tmp` snapshot.
    Cancels immediately if a newer board edit bumps `_BOARD_PREWARM_GEN`.
    """
    global _BOARD_PREWARM_GEN, _BOARD_PREWARM_LAST_TS

    # Never compete with an active unconfirmed preview
    if _find_staged_suggestion() is not None:
        return False

    now_m = time.monotonic()
    with _BOARD_PREWARM_LOCK:
        if min_interval_s > 0.0 and (now_m - _BOARD_PREWARM_LAST_TS) < min_interval_s:
            return False

    if board is None:
        try:
            _, board = connect()
        except Exception:
            return False
    if not hasattr(board, "get_as_string"):
        return False

    try:
        snap = _extract_board_snapshot(board)
    except Exception:
        return False
    fp_meta = snap["fp_meta"]
    focus_set = {str(r) for r in (focus_refs or ()) if str(r) in fp_meta}
    # Determine spatial reference point for priority sorting (selected part or board center)
    if focus_set:
        fx = sum(fp_meta[r]["x_mm"] for r in focus_set) / len(focus_set)
        fy = sum(fp_meta[r]["y_mm"] for r in focus_set) / len(focus_set)
    elif snap.get("board_bbox"):
        bx0, by0, bx1, by1 = snap["board_bbox"]
        fx, fy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
    else:
        fx = fy = 0.0

    # Collect placed on-board anchors prioritized by focus_refs first, then distance to cursor/focus
    anchor_refs = [
        r
        for r, m in fp_meta.items()
        if not m["is_offboard"] and not m["is_mech"] and _ANCHOR_REF_RE.match(r)
    ]
    anchor_refs.sort(
        key=lambda r: (
            0 if r in focus_set else 1,
            round(math.hypot(fp_meta[r]["x_mm"] - fx, fp_meta[r]["y_mm"] - fy), 1),
            _ref_sort_key(r),
        )
    )

    try:
        copper_layers = int(board.get_copper_layer_count())
    except Exception:
        copper_layers = 2
    from tools.style_profile import load_style_profile, ordered_routing_modes, routing_params_for_mode

    prof = load_style_profile(data_dir)
    modes = [m for m in ordered_routing_modes(prof, copper_layers=copper_layers) if m["id"] != "smart"]
    if not modes:
        return False

    jobs: list[tuple[tuple[Any, ...], list[str], dict[str, list[str]], list[dict[str, str]]]] = []
    seen_rkeys: set[tuple[Any, ...]] = set()
    for aref in anchor_refs:
        if len(jobs) >= max_clusters:
            break
        cand = _detect_cluster_route_ready(snap, [aref])
        if not cand or not cand.get("local_nets"):
            continue
        cl_refs = {aref} | {str(r) for r in (cand.get("parts") or [])}
        lnets = list(cand["local_nets"])
        rkey = _route_cache_key(board, cl_refs, lnets)
        if rkey in seen_rkeys:
            continue
        seen_rkeys.add(rkey)
        cached_bucket = _PERSISTENT_ROUTE_CACHE.get(rkey) or {}
        missing_modes = [m for m in modes if m["id"] not in cached_bucket]
        if not missing_modes:
            continue
        psub = _build_cluster_pad_subsets(board, cl_refs)
        psub = {n: psub[n] for n in lnets if n in psub}
        jobs.append((rkey, lnets, psub, missing_modes))

    if not jobs:
        return False

    try:
        pcb_text = board.get_as_string()
    except Exception:
        return False
    if not pcb_text or "(kicad_pcb" not in pcb_text:
        return False

    base_clr = 0.2
    net_widths: dict[str, float] = {}
    try:
        from tools.design_rules import load_project_rules_dict, resolve_net_rule

        pr = load_project_rules_dict(board)
        base_clr = float((pr.get("rules") or {}).get("min_clearance_mm") or 0.2)
        all_job_nets = {n for _, lnets, _, _ in jobs for n in lnets}
        for n in all_job_nets:
            try:
                net_widths[n] = float(resolve_net_rule(pr, n).get("track_width_mm") or 0.2)
            except Exception:
                net_widths[n] = 0.2
    except Exception:
        pass

    with _BOARD_PREWARM_LOCK:
        _BOARD_PREWARM_GEN += 1
        my_gen = _BOARD_PREWARM_GEN
        _BOARD_PREWARM_LAST_TS = now_m

    def _board_prewarm_worker() -> None:
        td = None
        try:
            from tools.autoroute import route_nets_via_session

            td = tempfile.mkdtemp(prefix="kp_board_prewarm_")
            snap_path = _write_tmp_pcb_snapshot(td, pcb_text)
            for rkey, lnets, psub, missing_modes in jobs:
                if _BOARD_PREWARM_GEN != my_gen:
                    return
                for m in missing_modes:
                    if _BOARD_PREWARM_GEN != my_gen:
                        return
                    m_id = m["id"]
                    if get_cached_route_candidate(rkey, m_id) is not None:
                        continue
                    try:
                        mp = routing_params_for_mode(m_id, prof, copper_layers=copper_layers, base_clearance_mm=base_clr)
                        res = route_nets_via_session(
                            snap_path,
                            list(lnets),
                            layers=mp.get("layers"),
                            clearance_mm=float(mp.get("clearance_mm") or base_clr),
                            via_cost=int(mp.get("via_cost") or 260),
                            layer_costs=mp.get("layer_costs"),
                            net_widths={n: net_widths[n] for n in lnets if n in net_widths} or None,
                            pad_subsets=psub or None,
                            negotiate=bool(mp.get("negotiate", True)),
                            stage2_retry_failed=bool(mp.get("allow_escalation", False)),
                            reuse_session=True,
                        )
                        segs = list(res.get("segments") or [])
                        vias = list(res.get("vias") or [])
                        if segs or vias:
                            cache_route_candidate(
                                rkey,
                                m_id,
                                {
                                    "mode": m_id,
                                    "routed_nets": list(res.get("routed") or []),
                                    "failed_nets": list(res.get("failed") or []),
                                    "segments": segs,
                                    "vias": vias,
                                },
                            )
                    except Exception:
                        continue
        except Exception:
            pass
        finally:
            if td:
                try:
                    import shutil

                    shutil.rmtree(td, ignore_errors=True)
                except Exception:
                    pass

    threading.Thread(target=_board_prewarm_worker, daemon=True, name="kp-board-prewarm").start()
    return True


def _restore_route_preview(board: Any, suggestion: dict[str, Any]) -> int:
    """Losslessly revert temporary previewed route copper (removes preview-added tracks/vias and
    restores any locally ripped Elastic Heal stubs)."""
    undo = suggestion.get("route_preview_undo")
    if not isinstance(undo, dict):
        return 0
    added_tr_uids = set(undo.get("added_track_uids") or ())
    added_v_uids = set(undo.get("added_via_uids") or ())
    added_tr_sigs = set(undo.get("added_track_sigs") or ())
    added_v_sigs = set(undo.get("added_via_sigs") or ())
    ripped_tr = list(undo.get("ripped_tracks") or ())
    ripped_v = list(undo.get("ripped_vias") or ())

    to_rm: list[Any] = []
    for t in board.get_tracks() or []:
        uid = _item_uuid(t)
        sig = (
            str(getattr(getattr(t, "net", None), "name", "") or ""),
            int(getattr(t, "layer", BoardLayer.BL_F_Cu)),
            int(t.start.x), int(t.start.y), int(t.end.x), int(t.end.y),
        )
        if (uid and uid in added_tr_uids) or sig in added_tr_sigs:
            to_rm.append(t)
    for v in board.get_vias() or []:
        uid = _item_uuid(v)
        sig = (str(getattr(getattr(v, "net", None), "name", "") or ""), int(v.position.x), int(v.position.y))
        if (uid and uid in added_v_uids) or sig in added_v_sigs:
            to_rm.append(v)

    to_add: list[Any] = []
    if ripped_tr or ripped_v:
        from kipy.board_types import Track, Via

        nets_by_name = {n.name: n for n in (board.get_nets() or []) if n and n.name}
        for r in ripped_tr:
            nobj = nets_by_name.get(r["net"])
            if nobj is None:
                continue
            seg = Track()
            seg.net = nobj
            seg.layer = r["layer"]
            seg.width = r["width_nm"]
            seg.start = Vector2.from_xy(r["sx"], r["sy"])
            seg.end = Vector2.from_xy(r["ex"], r["ey"])
            to_add.append(seg)
        for r in ripped_v:
            nobj = nets_by_name.get(r["net"])
            if nobj is None:
                continue
            via = Via()
            via.net = nobj
            via.position = Vector2.from_xy(r["x"], r["y"])
            via.diameter = r["diam_nm"]
            via.drill_diameter = r["drill_nm"]
            to_add.append(via)

    changed = len(to_rm) + len(to_add)
    if to_rm or to_add:
        with live_commit(board, "KiCad Pilot: revert route preview"):
            if to_rm:
                board.remove_items(to_rm)
            if to_add:
                board.create_items(to_add)
        if hasattr(board, "_invalidate"):
            board._invalidate()

    suggestion["route_preview_undo"] = None
    suggestion["stage"] = "placed"
    # Restore clean footprint selection so cancelled preview doesn't leave dead selection state
    anchor_r = str(suggestion.get("anchor_ref") or "")
    orig_sel = suggestion.get("original_selection") or ([anchor_r] if anchor_r else [])
    if orig_sel:
        _select_refs_on_board(board, orig_sel)
    return changed


def _copper_diff_to_cache_entry(
    mode_id: str,
    post_tr: list[dict[str, Any]],
    post_v: list[dict[str, Any]],
    pre_tr_sigs: set[tuple[Any, ...]],
    pre_v_sigs: set[tuple[Any, ...]],
    routed_nets: list[str],
    failed_nets: list[str],
) -> dict[str, Any]:
    """Convert added copper records into a portable `{segments, vias}` persistent cache record."""
    segs: list[dict[str, Any]] = []
    for r in post_tr:
        sig = (r["net"], r["layer"], r["sx"], r["sy"], r["ex"], r["ey"])
        if sig in pre_tr_sigs:
            continue
        lname = "B.Cu" if int(r["layer"]) == int(BoardLayer.BL_B_Cu) else "F.Cu"
        segs.append(
            {
                "net": r["net"],
                "layer": lname,
                "width_mm": round(float(to_mm(r["width_nm"])), 3),
                "start_mm": [round(float(to_mm(r["sx"])), 4), round(float(to_mm(r["sy"])), 4)],
                "end_mm": [round(float(to_mm(r["ex"])), 4), round(float(to_mm(r["ey"])), 4)],
            }
        )
    vias: list[dict[str, Any]] = []
    for r in post_v:
        sig = (r["net"], r["x"], r["y"])
        if sig in pre_v_sigs:
            continue
        vias.append(
            {
                "net": r["net"],
                "x_mm": round(float(to_mm(r["x"])), 4),
                "y_mm": round(float(to_mm(r["y"])), 4),
                "size_mm": round(float(to_mm(r["diam_nm"])), 3),
                "drill_mm": round(float(to_mm(r["drill_nm"])), 3),
            }
        )
    return {
        "mode": mode_id,
        "routed_nets": list(routed_nets),
        "failed_nets": list(failed_nets),
        "segments": segs,
        "vias": vias,
    }


def preview_route_candidate(
    selected_refs: list[str] | None = None,
    suggestion_id: str | None = None,
    mode_id: str | None = None,
    board: Any = None,
    preferred_provider: str | None = None,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """Preview a reversible Pareto Route candidate (Shift+Tab: Planar -> Direct -> Aggressive -> Smart Route).

    - Atomic visual swap: NEVER wipes the currently displayed route preview until the next route is ready!
    - Persistent per-component route cache: caches Planar/Direct/Aggressive AND Smart Route keyed by
      unchanged cluster+obstacle poses so returning to a component swaps in <25 ms!
    - Respects existing traces: preserves routed nets when partially routed, and cleanly rips/replaces
      ONLY internal cluster traces (reversibly!) when explicitly rerouting an already-routed cluster.
    """
    from tools.style_profile import load_style_profile, ordered_routing_modes, routing_params_for_mode

    t0 = time.perf_counter()
    board_was_explicit = board is not None
    if board is None:
        _, board = connect()
    cancel_board_route_prewarmer()

    sid = str(suggestion_id) if suggestion_id else None
    suggestion = _ACTIVE_GHOST.get(sid) if sid else None
    if suggestion is None:
        staged = _find_staged_suggestion()
        if staged is not None:
            st_sid, st_sugg = staged
            cl_refs = {str(st_sugg.get("anchor_ref") or "")} | {str(r) for r in (st_sugg.get("parts") or [])}
            cl_refs.discard("")
            if not selected_refs or set(selected_refs).issubset(cl_refs):
                sid, suggestion = st_sid, st_sugg

    if suggestion is None:
        pred = predict_ghost_suggestion(
            selected_refs=selected_refs,
            board=board,
            draw_overlay=False,
            ignore_dismissals=True,
        )
        if not pred.get("has_suggestion"):
            # Explicit Shift+Tab on an ALREADY-ROUTED cluster -> offer respectful reversible reroute!
            resolved_rr = _resolve_selected_refs(board, selected_refs)
            rr_cand = _detect_cluster_reroute_candidate(_extract_board_snapshot(board), resolved_rr) if resolved_rr else None
            if rr_cand is None:
                return {
                    "ok": True,
                    "stage": "noop",
                    "message": "No routable nets found for the selected component(s)",
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            sid = uuid.uuid4().hex[:10]
            rr_cand["suggestion_id"] = sid
            rr_cand["selection_key"] = tuple(sorted(set(resolved_rr)))
            _store_active_ghost(sid, rr_cand)
            suggestion = rr_cand
        else:
            sid = pred["suggestion_id"]
            suggestion = _ACTIVE_GHOST.get(sid)
            if suggestion is None:
                return {"ok": False, "error": "Suggestion expired."}
            # If parts were still unplaced, commit their placement first before routing
            if suggestion.get("stage") in ("ready", "previewed") and suggestion.get("moves"):
                place_tab_suggestion(suggestion_id=sid, board=board)
    elif suggestion.get("stage") in ("ready", "previewed") and suggestion.get("moves"):
        place_tab_suggestion(suggestion_id=sid, board=board)

    try:
        copper_layers = int(board.get_copper_layer_count())
    except Exception:
        copper_layers = 2
    prof = load_style_profile(data_dir)
    if not suggestion.get("route_candidates"):
        suggestion["route_candidates"] = ordered_routing_modes(prof, copper_layers=copper_layers)
        suggestion["route_candidate_index"] = -1
        suggestion["visited_route_modes"] = []

    r_cands = suggestion["route_candidates"]
    if mode_id:
        idx = next((i for i, m in enumerate(r_cands) if m["id"] == mode_id), 0)
    else:
        cur_idx = int(suggestion.get("route_candidate_index", -1))
        idx = (cur_idx + 1) % len(r_cands)

    chosen_mode = r_cands[idx]
    m_id = chosen_mode["id"]
    suggestion["route_candidate_index"] = idx
    suggestion["route_candidate_mode"] = m_id
    suggestion["route_candidate_label"] = chosen_mode["label"]
    suggestion["route_candidate_hint"] = chosen_mode["hint"]
    visited = list(suggestion.get("visited_route_modes") or [])
    already_visited_this_mode = m_id in visited
    if not already_visited_this_mode:
        visited.append(m_id)
    suggestion["visited_route_modes"] = visited
    if idx == 0:
        suggestion["last_route_sig"] = None

    # Compute persistent route cache key (cluster + local obstacle poses)
    anchor_ref = str(suggestion.get("anchor_ref") or "")
    cluster_refs = {anchor_ref} | {str(r) for r in (suggestion.get("parts") or [])}
    cluster_refs.discard("")
    local_nets_key = list(suggestion.get("local_nets") or [])
    rkey = (
        _route_cache_key(board, cluster_refs, local_nets_key)
        if suggestion.get("kind") not in ("elastic_heal", "channel_replication") and local_nets_key
        else None
    )

    # Atomic swap manager: keeps the currently previewed route VISIBLE on screen while the next
    # route is loading (waiting on background Rust worker or LLM!), swapping only once ready!
    had_old_preview = suggestion.get("stage") == "route_previewed"
    old_preview_undo = dict(suggestion.get("route_preview_undo") or {}) if had_old_preview else None
    swapped_state: dict[str, Any] = {
        "done": False,
        "pre_tr": [],
        "pre_v": [],
        "pre_tr_uids": set(),
        "pre_v_uids": set(),
        "pre_tr_sigs": set(),
        "pre_v_sigs": set(),
        "ripped_tr": [],
        "ripped_v": [],
    }

    def _ensure_swapped_baseline(*, rip_reroute: bool = True) -> None:
        if swapped_state["done"]:
            return
        if had_old_preview:
            _restore_route_preview(board, suggestion)
        pre_tr, pre_v = _snapshot_copper_records(board)
        swapped_state["pre_tr"] = pre_tr
        swapped_state["pre_v"] = pre_v
        swapped_state["pre_tr_uids"] = {r["uid"] for r in pre_tr if r["uid"]}
        swapped_state["pre_v_uids"] = {r["uid"] for r in pre_v if r["uid"]}
        swapped_state["pre_tr_sigs"] = {(r["net"], r["layer"], r["sx"], r["sy"], r["ex"], r["ey"]) for r in pre_tr}
        swapped_state["pre_v_sigs"] = {(r["net"], r["x"], r["y"]) for r in pre_v}
        if rip_reroute and suggestion.get("kind") == "cluster_reroute" and suggestion.get("reroute_window"):
            r_tr, r_v = _rip_local_heal_stubs(
                board,
                list(suggestion.get("local_nets") or []),
                suggestion["reroute_window"],
            )
            swapped_state["ripped_tr"] = r_tr
            swapped_state["ripped_v"] = r_v
        swapped_state["done"] = True

    # Kick off background precomputation for sibling deterministic tiers (only when not rerouting/healing)
    if suggestion.get("kind") not in ("elastic_heal", "cluster_reroute"):
        _start_route_precompute_async(suggestion, board, board_was_explicit, data_dir=data_dir)

    stitched_nets: list[str] = []
    stitched_tracks = 0
    elastic_remaining: list[str] | None = None
    routed_nets: list[str] = []
    failed_nets: list[str] = []
    tracks_created = 0
    vias_created = 0
    route_err = ""

    # Fast path 0: Persistent cache hit for ANY mode (including cached Smart Route!) -> atomic <25ms swap!
    persisted_hit = get_cached_route_candidate(rkey, m_id)
    if persisted_hit is not None and (persisted_hit.get("segments") or persisted_hit.get("vias")):
        _ensure_swapped_baseline()
        inj_tr, inj_v = _inject_cached_route_preview(board, persisted_hit)
        routed_nets = list(persisted_hit.get("routed_nets") or [])
        failed_nets = list(persisted_hit.get("failed_nets") or [])
        tracks_created = inj_tr
        vias_created = inj_v
    elif suggestion.get("kind") == "elastic_heal":
        _ensure_swapped_baseline(rip_reroute=False)
        if m_id == "planar":
            stitched_nets, rem_nets, stitched_tracks = _surgical_elastic_stitch(board, suggestion)
            elastic_remaining = rem_nets
            if rem_nets and suggestion.get("heal_window"):
                r_tr, r_v = _rip_local_heal_stubs(board, rem_nets, suggestion["heal_window"])
                swapped_state["ripped_tr"].extend(r_tr)
                swapped_state["ripped_v"].extend(r_v)
        elif suggestion.get("heal_window"):
            r_tr, r_v = _rip_local_heal_stubs(
                board,
                list(suggestion.get("broken_nets") or suggestion.get("local_nets") or []),
                suggestion["heal_window"],
            )
            swapped_state["ripped_tr"].extend(r_tr)
            swapped_state["ripped_v"].extend(r_v)
        routed_nets = list(stitched_nets)
        tracks_created = stitched_tracks
        if not (elastic_remaining == [] and stitched_nets):
            if m_id == "smart":
                from tools.smart_tab import smart_route_tab_suggestion

                sr = smart_route_tab_suggestion(
                    selected_refs=selected_refs,
                    suggestion_id=sid,
                    board=board,
                    data_dir=data_dir,
                    preferred_provider=preferred_provider,
                    preview=True,
                )
                if sid:
                    _store_active_ghost(sid, suggestion)
                routed_nets = list(sr.get("routed_nets") or [])
                failed_nets = list(sr.get("failed_nets") or [])
                tracks_created = int(sr.get("tracks_created") or 0)
                vias_created = int(sr.get("vias_created") or 0)
                route_err = str(sr.get("route_error") or sr.get("error") or "")
            else:
                base_clr = 0.2
                try:
                    from tools.design_rules import load_project_rules_dict

                    base_clr = float((load_project_rules_dict(board).get("rules") or {}).get("min_clearance_mm") or 0.2)
                except Exception:
                    pass
                m_params = routing_params_for_mode(m_id, prof, copper_layers=copper_layers, base_clearance_mm=base_clr)
                route_target_sugg = (
                    {**suggestion, "local_nets": elastic_remaining, "broken_nets": elastic_remaining}
                    if elastic_remaining is not None
                    else suggestion
                )
                r_res = _route_local_nets_detailed(route_target_sugg, board, board_was_explicit, mode_params=m_params)
                routed_nets = list(stitched_nets) + [n for n in (r_res.get("routed_nets") or []) if n not in stitched_nets]
                failed_nets = list(r_res.get("failed_nets") or [])
                tracks_created = stitched_tracks + int(r_res.get("tracks_created") or 0)
                vias_created = int(r_res.get("vias_created") or 0)
                route_err = str(r_res.get("error") or "")
    elif suggestion.get("kind") == "channel_replication" and m_id != "smart":
        _ensure_swapped_baseline()
        targets = (suggestion.get("channel_plan") or {}).get("target_channels") or []
        can_use_global = (not board_was_explicit) or bool(os.environ.get("KICAD_PILOT_HEADLESS_PCB", "").strip())
        if targets and can_use_global:
            try:
                from tools.placement import replicate_channel

                for tgt in targets:
                    raw = replicate_channel(
                        source_refs=tgt["source_refs"],
                        target_refs=tgt["target_refs"],
                        anchor_offset_mm=tgt.get("anchor_offset_mm"),
                        copy_routing=True,
                        reroute=True,
                    )
                    parsed = json.loads(raw)
                    if parsed.get("status") == "ok":
                        tracks_created += int(parsed.get("cloned_tracks", 0) or 0)
                        routed_nets.extend(list(parsed.get("routed_nets") or []))
                if hasattr(board, "_invalidate"):
                    board._invalidate()
            except Exception as exc:
                route_err = str(exc)
    elif m_id == "smart":
        from tools.smart_tab import smart_route_tab_suggestion

        # Keep the old route preview VISIBLE while the LLM thinks; swap atomically right before injecting!
        sr = smart_route_tab_suggestion(
            selected_refs=selected_refs,
            suggestion_id=sid,
            board=board,
            data_dir=data_dir,
            preferred_provider=preferred_provider,
            preview=True,
            pre_swap_callback=_ensure_swapped_baseline,
            exclude_preview_undo=old_preview_undo,
        )
        _ensure_swapped_baseline()
        if sid:
            _store_active_ghost(sid, suggestion)
        routed_nets = list(sr.get("routed_nets") or [])
        failed_nets = list(sr.get("failed_nets") or [])
        tracks_created = int(sr.get("tracks_created") or 0)
        vias_created = int(sr.get("vias_created") or 0)
        route_err = str(sr.get("route_error") or sr.get("error") or "")
    else:
        # Resolve base clearance from board rules
        base_clr = 0.2
        try:
            from tools.design_rules import load_project_rules_dict

            pr = load_project_rules_dict(board)
            base_clr = float((pr.get("rules") or {}).get("min_clearance_mm") or 0.2)
        except Exception:
            pass

        prev_route_sig = suggestion.get("last_route_sig")
        tried_modes = [idx]
        while True:
            cur_mode = r_cands[idx]
            m_id = cur_mode["id"]
            if m_id == "smart":
                break
            chosen_mode = cur_mode
            suggestion["route_candidate_index"] = idx
            suggestion["route_candidate_mode"] = m_id
            suggestion["route_candidate_label"] = cur_mode["label"]
            suggestion["route_candidate_hint"] = cur_mode["hint"]
            if m_id not in visited:
                visited.append(m_id)
                suggestion["visited_route_modes"] = visited

            # Check persistent cache OR background precomputed worker WHILE old preview stays visible!
            cached_route = get_cached_route_candidate(rkey, m_id)
            if cached_route is None:
                pre_map = suggestion.get("precomputed_routes") or {}
                pre_evs = suggestion.get("precompute_events") or {}
                cached_route = pre_map.get(m_id)
                if cached_route is None and m_id in pre_evs:
                    pre_evs[m_id].wait(timeout=4.5)
                    cached_route = pre_map.get(m_id)

            # Atomically swap out old preview ONLY once we are ready to inject or solve!
            _ensure_swapped_baseline()
            pre_tr_uids = swapped_state["pre_tr_uids"]
            pre_v_uids = swapped_state["pre_v_uids"]
            pre_tr_sigs = swapped_state["pre_tr_sigs"]
            pre_v_sigs = swapped_state["pre_v_sigs"]

            if cached_route is not None and (cached_route.get("segments") or cached_route.get("vias")):
                inj_tr, inj_v = _inject_cached_route_preview(board, cached_route)
                routed_nets = list(cached_route.get("routed_nets") or [])
                failed_nets = list(cached_route.get("failed_nets") or [])
                tracks_created = inj_tr
                vias_created = inj_v
                route_err = ""
            else:
                m_params = routing_params_for_mode(m_id, prof, copper_layers=copper_layers, base_clearance_mm=base_clr)
                r_res = _route_local_nets_detailed(suggestion, board, board_was_explicit, mode_params=m_params)
                routed_nets = list(r_res.get("routed_nets") or [])
                failed_nets = list(r_res.get("failed_nets") or [])
                tracks_created = int(r_res.get("tracks_created") or 0)
                vias_created = int(r_res.get("vias_created") or 0)
                route_err = str(r_res.get("error") or "")

            cand_post_tr, cand_post_v = _snapshot_copper_records(board)
            cand_added_tr = sorted(
                (r["net"], r["layer"], r["sx"], r["sy"], r["ex"], r["ey"])
                for r in cand_post_tr
                if (r["net"], r["layer"], r["sx"], r["sy"], r["ex"], r["ey"]) not in pre_tr_sigs
            )
            cand_added_v = sorted(
                (r["net"], r["x"], r["y"])
                for r in cand_post_v
                if (r["net"], r["x"], r["y"]) not in pre_v_sigs
            )
            cur_sig = (tuple(cand_added_tr), tuple(cand_added_v))

            # Persist this tier's result into persistent cache so future Tab/Shift+Tab is instant!
            if rkey is not None and (cand_added_tr or cand_added_v):
                cache_route_candidate(
                    rkey,
                    m_id,
                    _copper_diff_to_cache_entry(m_id, cand_post_tr, cand_post_v, pre_tr_sigs, pre_v_sigs, routed_nets, failed_nets),
                )

            need_escalate = (
                not mode_id
                and not already_visited_this_mode
                and (not routed_nets or (prev_route_sig is not None and cur_sig == prev_route_sig and len(cand_added_tr) > 0))
            )
            next_idx = (idx + 1) % len(r_cands)
            if (
                need_escalate
                and next_idx not in tried_modes
                and r_cands[next_idx]["id"] != "smart"
                and (not board_was_explicit or bool(os.environ.get("KICAD_PILOT_HEADLESS_PCB", "").strip()))
            ):
                tmp_undo = {
                    "added_track_uids": [r["uid"] for r in cand_post_tr if r["uid"] and r["uid"] not in pre_tr_uids],
                    "added_via_uids": [r["uid"] for r in cand_post_v if r["uid"] and r["uid"] not in pre_v_uids],
                    "added_track_sigs": cand_added_tr,
                    "added_via_sigs": cand_added_v,
                    "ripped_tracks": [],
                    "ripped_vias": [],
                }
                suggestion["route_preview_undo"] = tmp_undo
                _restore_route_preview(board, suggestion)
                idx = next_idx
                tried_modes.append(idx)
                continue
            suggestion["last_route_sig"] = cur_sig
            break

    _ensure_swapped_baseline()
    pre_tr_uids = swapped_state["pre_tr_uids"]
    pre_v_uids = swapped_state["pre_v_uids"]
    pre_tr_sigs = swapped_state["pre_tr_sigs"]
    pre_v_sigs = swapped_state["pre_v_sigs"]
    ripped_tr = swapped_state["ripped_tr"]
    ripped_v = swapped_state["ripped_v"]

    # Compute exact added copper diff for lossless rollback on next cycle or Right-Click/Esc
    post_tr, post_v = _snapshot_copper_records(board)
    added_tr_uids = [r["uid"] for r in post_tr if r["uid"] and r["uid"] not in pre_tr_uids]
    added_v_uids = [r["uid"] for r in post_v if r["uid"] and r["uid"] not in pre_v_uids]
    added_tr_sigs = [
        (r["net"], r["layer"], r["sx"], r["sy"], r["ex"], r["ey"])
        for r in post_tr
        if (r["net"], r["layer"], r["sx"], r["sy"], r["ex"], r["ey"]) not in pre_tr_sigs
    ]
    added_v_sigs = [
        (r["net"], r["x"], r["y"])
        for r in post_v
        if (r["net"], r["x"], r["y"]) not in pre_v_sigs
    ]

    # Persist Smart Route (and any freshly solved tier!) into persistent per-component cache!
    if rkey is not None and (added_tr_sigs or added_v_sigs):
        cache_route_candidate(
            rkey,
            m_id,
            _copper_diff_to_cache_entry(m_id, post_tr, post_v, pre_tr_sigs, pre_v_sigs, routed_nets, failed_nets),
        )

    suggestion["route_preview_undo"] = {
        "added_track_uids": added_tr_uids,
        "added_via_uids": added_v_uids,
        "added_track_sigs": added_tr_sigs,
        "added_via_sigs": added_v_sigs,
        "ripped_tracks": ripped_tr,
        "ripped_vias": ripped_v,
    }
    suggestion["preview_routed_nets"] = routed_nets
    suggestion["preview_failed_nets"] = failed_nets
    suggestion["preview_tracks_created"] = tracks_created or len(added_tr_sigs)
    suggestion["preview_vias_created"] = vias_created or len(added_v_sigs)
    suggestion["stage"] = "route_previewed"
    if m_id == "smart":
        suggestion["last_route_sig"] = None
    if sid:
        _store_active_ghost(sid, suggestion)
    # Highlight all previewed tracks & vias in KiCad (exact same visual feedback as clicking a chat diff!)
    if added_tr_uids or added_tr_sigs or added_v_uids or added_v_sigs:
        _select_route_preview_items(board, added_tr_uids, added_tr_sigs, added_v_uids, added_v_sigs)

    return {
        "ok": True,
        "action": "route_preview",
        "stage": "route_previewed",
        "suggestion_id": sid,
        "kind": suggestion["kind"],
        "summary": suggestion["summary"],
        "anchor_ref": suggestion["anchor_ref"],
        "parts": list(suggestion.get("parts") or []),
        "local_nets": list(suggestion.get("local_nets") or []),
        "candidate_index": idx,
        "candidate_count": len(r_cands),
        "candidate_mode": m_id,
        "candidate_label": chosen_mode["label"],
        "candidate_hint": chosen_mode["hint"],
        "routed": len(routed_nets),
        "routed_nets": routed_nets,
        "failed_nets": failed_nets,
        "tracks_created": suggestion["preview_tracks_created"],
        "vias_created": suggestion["preview_vias_created"],
        "ripped_stubs": len(ripped_tr) + len(ripped_v),
        "route_error": route_err or None,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def cycle_tab_candidate(
    suggestion_id: str | None = None,
    selected_refs: list[str] | None = None,
    board: Any = None,
    preferred_provider: str | None = None,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """Tab key behavior:
    - If not previewing yet -> predict & immediately preview Candidate #1 (or Route Candidate #1 if placed/heal).
    - If previewing Placement (`previewed`) -> cycle to the next Pareto placement candidate (1/3 -> 2/3 -> 3/3)!
    - If previewing Route (`route_previewed`) -> cycle to the next Pareto route candidate (Planar -> Shortest -> 3W -> Smart)!
    """
    t0 = time.perf_counter()
    board_was_explicit = board is not None
    if board is None:
        _, board = connect()

    sid = str(suggestion_id) if suggestion_id else None
    sugg = _ACTIVE_GHOST.get(sid) if sid else None
    # If an explicit staged preview (`previewed` / `route_previewed`) is ALREADY active for `sid`,
    # ALWAYS cycle that exact suggestion deterministically without letting KiCad's temporary selection
    # change (e.g. during B.Cu flip or highlighted preview traces!) knock it off-track!
    if sugg is None or sugg.get("stage") not in ("previewed", "route_previewed"):
        staged = _find_staged_suggestion()
        if staged is not None:
            st_sid, st_sugg = staged
            st_stage = str(st_sugg.get("stage") or "")
            if sugg is None or (st_stage in ("previewed", "route_previewed") and sugg.get("stage") not in ("previewed", "route_previewed")):
                cl_refs = {str(st_sugg.get("anchor_ref") or "")} | {str(r) for r in (st_sugg.get("parts") or [])}
                cl_refs.discard("")
                sel_set = set(selected_refs or ())
                matches = (not sel_set) or (
                    (sel_set == cl_refs) if st_sugg.get("kind") == "multiselect_route" else sel_set.issubset(cl_refs)
                )
                if matches:
                    sid, sugg = st_sid, st_sugg
                elif st_stage in ("previewed", "route_previewed"):
                    # Selection genuinely moved to another part -> cleanly revert unconfirmed preview first!
                    if st_stage == "previewed":
                        _restore_preview_poses(board, st_sugg)
                    else:
                        _restore_route_preview(board, st_sugg)
                    _ACTIVE_GHOST.pop(st_sid, None)
                    if sid == st_sid:
                        sid, sugg = None, None

    # 1) Already previewing a Route candidate -> cycle to next Routing Pareto mode!
    if sugg is not None and sugg.get("stage") == "route_previewed":
        return preview_route_candidate(
            selected_refs=selected_refs,
            suggestion_id=sid,
            board=board,
            preferred_provider=preferred_provider,
            data_dir=data_dir,
        )

    # 2) Already previewing a Placement candidate -> cycle to next Pareto Placement candidate!
    if sugg is not None and sugg.get("stage") == "previewed":
        cands = sugg.get("candidates") or []
        if len(cands) > 1:
            nxt_idx = (int(sugg.get("candidate_index") or 0) + 1) % len(cands)
            c = cands[nxt_idx]
            sugg["candidate_index"] = nxt_idx
            sugg["candidate_mode"] = c["mode"]
            sugg["candidate_label"] = c["label"]
            sugg["candidate_hint"] = c.get("hint", "")
            sugg["moves"] = list(c["moves"])
            visited = list(sugg.get("visited_placement_modes") or [cands[0]["mode"]])
            if c["mode"] not in visited:
                visited.append(c["mode"])
            sugg["visited_placement_modes"] = visited

            moved_count = _apply_moves_directly(
                board,
                sugg["moves"],
                f"KiCad Pilot Tab Preview ({c['label']}): {sugg['summary']}",
            )
            _select_refs_on_board(board, [m["ref"] for m in sugg["moves"]])
            return {
                "ok": True,
                "action": "cycle_preview",
                "stage": "previewed",
                "suggestion_id": sid,
                "kind": sugg["kind"],
                "summary": sugg["summary"],
                "anchor_ref": sugg["anchor_ref"],
                "parts": list(sugg.get("parts") or []),
                "moves": list(sugg["moves"]),
                "cursor_attach": bool(sugg.get("cursor_attach", False)),
                "local_nets": list(sugg.get("local_nets") or []),
                "moved": moved_count,
                "candidate_index": nxt_idx,
                "candidate_count": len(cands),
                "candidate_mode": c["mode"],
                "candidate_label": c["label"],
                "candidate_hint": c.get("hint", ""),
                **({"archetype": sugg["archetype"]} if sugg.get("archetype") else {}),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        # Only 1 placement candidate (e.g. Channel Duplicate or tightly constrained cluster):
        # never silently pretend to cycle — tell the user clearly!
        _select_refs_on_board(board, sugg.get("parts") or [])
        return {
            "ok": True,
            "action": "preview",
            "stage": "previewed",
            "no_more_candidates": True,
            "message": "Only 1 collision-free layout — press Enter to place or Esc to cancel",
            "suggestion_id": sid,
            "kind": sugg["kind"],
            "summary": sugg["summary"],
            "anchor_ref": sugg["anchor_ref"],
            "parts": list(sugg.get("parts") or []),
            "moves": list(sugg.get("moves") or []),
            "cursor_attach": bool(sugg.get("cursor_attach", False)),
            "local_nets": list(sugg.get("local_nets") or []),
            "moved": len(sugg.get("moves") or []),
            "candidate_index": 0,
            "candidate_count": max(1, len(cands)),
            "candidate_mode": sugg.get("candidate_mode") or sugg["kind"],
            "candidate_label": sugg.get("candidate_label") or ("Duplicate" if sugg["kind"] == "channel_replication" else "Default"),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # 3) Already placed (ready to route) -> preview Route Candidate #1!
    if sugg is not None and sugg.get("stage") == "placed":
        return preview_route_candidate(
            selected_refs=selected_refs,
            suggestion_id=sid,
            board=board,
            preferred_provider=preferred_provider,
            data_dir=data_dir,
        )

    # 3b) Already predicted (`ready` / `suggested`) -> preview Candidate #1 directly without re-predicting!
    if sugg is not None and sugg.get("stage") in ("ready", "suggested") and sid:
        prev = preview_tab_suggestion(suggestion_id=sid, board=board)
        prev["action"] = "preview"
        return prev

    # 4) Fresh prediction -> preview Candidate #1 immediately!
    pred = predict_ghost_suggestion(
        selected_refs=selected_refs,
        board=board,
        draw_overlay=False,
        ignore_dismissals=True,
    )
    if not pred.get("has_suggestion"):
        sel_lbl = ", ".join((selected_refs or [])[:3])
        noop_msg = (
            f"{sel_lbl}: nothing unplaced nearby (already placed & routed)"
            if sel_lbl
            else "Select a component on the board first"
        )
        return {
            "ok": True,
            "stage": "noop",
            "message": noop_msg,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    new_sid = pred["suggestion_id"]
    if pred.get("stage") == "placed":
        return preview_route_candidate(
            selected_refs=selected_refs,
            suggestion_id=new_sid,
            board=board,
            preferred_provider=preferred_provider,
            data_dir=data_dir,
        )
    prev = preview_tab_suggestion(suggestion_id=new_sid, board=board)
    prev["action"] = "preview"
    return prev


def _clone_channel_copper_transformed(
    board: Any,
    suggestion: dict[str, Any],
) -> tuple[int, int, list[str]]:
    """Fast (<50ms) affine copper cloner for stamped channel duplicates.

    Fits the exact rigid 2D transform (translation + rotation + optional mirror/layer-flip)
    directly from the committed source -> target footprint coordinates, then clones every
    mapped internal source track segment & via with a foreign-copper clearance guard.
    """
    plan = suggestion.get("channel_plan") or {}
    targets = plan.get("target_channels") or []
    src_rel_segs = list(plan.get("src_rel_segs") or [])
    src_rel_vias = list(plan.get("src_rel_vias") or [])
    if not targets or (not src_rel_segs and not src_rel_vias):
        return 0, 0, []

    tgt_info = targets[0]
    src_refs = list(tgt_info.get("source_refs") or [])
    tgt_refs = list(tgt_info.get("target_refs") or [])
    src_to_tgt_net = dict(tgt_info.get("src_to_tgt_net") or {})
    if not src_refs or len(src_refs) != len(tgt_refs):
        return 0, 0, []

    by_ref = fp_by_ref(board)
    s0_fp = by_ref.get(src_refs[0])
    t0_fp = by_ref.get(tgt_refs[0])
    if s0_fp is None or t0_fp is None:
        return 0, 0, []

    sax, say = float(to_mm(s0_fp.position.x)), float(to_mm(s0_fp.position.y))
    tax, tay = float(to_mm(t0_fp.position.x)), float(to_mm(t0_fp.position.y))
    s_layer = "B.Cu" if int(getattr(s0_fp, "layer", BoardLayer.BL_F_Cu)) == int(BoardLayer.BL_B_Cu) else "F.Cu"
    t_layer = "B.Cu" if int(getattr(t0_fp, "layer", BoardLayer.BL_F_Cu)) == int(BoardLayer.BL_B_Cu) else "F.Cu"
    flipped = t_layer != s_layer

    # Fit exact (mirror_x, mirror_y, cos_t, sin_t) from source -> committed target footprint positions
    pairs_xy: list[tuple[float, float, float, float]] = []
    for sref, tref in zip(src_refs[1:], tgt_refs[1:]):
        sfp, tfp = by_ref.get(sref), by_ref.get(tref)
        if sfp is None or tfp is None:
            continue
        ux = float(to_mm(sfp.position.x)) - sax
        uy = float(to_mm(sfp.position.y)) - say
        vx = float(to_mm(tfp.position.x)) - tax
        vy = float(to_mm(tfp.position.y)) - tay
        if math.hypot(ux, uy) > 0.2 and math.hypot(vx, vy) > 0.2:
            pairs_xy.append((ux, uy, vx, vy))

    # Default rigid parameters from anchor orientation delta
    sarot = float(getattr(getattr(s0_fp, "orientation", None), "degrees", 0.0) or 0.0) % 360.0
    tarot = float(getattr(getattr(t0_fp, "orientation", None), "degrees", 0.0) or 0.0) % 360.0
    d_rad = math.radians(-((tarot - sarot) % 360.0))
    best_cfg = (1.0, 1.0, math.cos(d_rad), math.sin(d_rad))

    if pairs_xy:
        # Use longest lever arm to compute angle for candidate mirror axes and pick lowest residual!
        far = max(pairs_xy, key=lambda p: p[0] * p[0] + p[1] * p[1])
        mirror_modes = [(-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] if flipped else [(1.0, 1.0), (-1.0, 1.0), (1.0, -1.0)]
        best_err = 1e9
        for mx, my in mirror_modes:
            umx, umy = far[0] * mx, far[1] * my
            theta = math.atan2(umx * far[3] - umy * far[2], umx * far[2] + umy * far[3])
            ct, st = math.cos(theta), math.sin(theta)
            err = 0.0
            for ux, uy, vx, vy in pairs_xy:
                px = (ux * mx) * ct - (uy * my) * st
                py = (ux * mx) * st + (uy * my) * ct
                err += math.hypot(px - vx, py - vy)
            if err < best_err:
                best_err = err
                best_cfg = (mx, my, ct, st)
                if err < 0.08:
                    break

    mx, my, ct, st = best_cfg

    def _xform(rx: float, ry: float) -> tuple[float, float]:
        x_m, y_m = rx * mx, ry * my
        return (round(tax + x_m * ct - y_m * st, 3), round(tay + x_m * st + y_m * ct, 3))

    def _flip_lyr(lyr: str) -> str:
        if not flipped:
            return lyr
        if lyr == "F.Cu":
            return "B.Cu"
        if lyr == "B.Cu":
            return "F.Cu"
        return lyr

    # Collect existing tracks on board for foreign-copper collision guard
    existing_tracks: list[tuple[str, str, float, float, float, float, float]] = []
    try:
        for tr in (board.get_tracks() or []):
            t_net = str(getattr(getattr(tr, "net", None), "name", "") or "").strip()
            t_lid = int(getattr(tr, "layer", BoardLayer.BL_F_Cu))
            t_lname = "B.Cu" if t_lid == int(BoardLayer.BL_B_Cu) else "F.Cu"
            tw = float(to_mm(tr.width)) if getattr(tr, "width", None) else 0.25
            existing_tracks.append(
                (
                    t_net,
                    t_lname,
                    float(to_mm(tr.start.x)),
                    float(to_mm(tr.start.y)),
                    float(to_mm(tr.end.x)),
                    float(to_mm(tr.end.y)),
                    tw,
                )
            )
    except Exception:
        pass

    def _seg_conflicts_foreign(net: str, lyr: str, x1: float, y1: float, x2: float, y2: float, w: float) -> bool:
        for e_net, e_lyr, sx, sy, ex, ey, ew in existing_tracks:
            if e_lyr != lyr or e_net == net:
                continue
            min_d = 0.5 * (w + ew) + 0.14
            if max(x1, x2) + min_d < min(sx, ex) or min(x1, x2) - min_d > max(sx, ex):
                continue
            if max(y1, y2) + min_d < min(sy, ey) or min(y1, y2) - min_d > max(sy, ey):
                continue
            if _segments_distance(x1, y1, x2, y2, sx, sy, ex, ey) < min_d:
                return True
        return False

    from kipy.board_types import Track, Via

    nets_by_name = {n.name: n for n in (board.get_nets() or []) if n and n.name}
    to_create: list[Any] = []
    tr_cnt = 0
    via_cnt = 0
    routed_nets: set[str] = set()

    for seg in src_rel_segs:
        snet = str(seg.get("src_net") or "")
        tnet = src_to_tgt_net.get(snet, snet if _is_shared_bus_or_rail_net(snet) else "")
        nobj = nets_by_name.get(tnet)
        if nobj is None:
            continue
        x1, y1 = _xform(float(seg["rx1"]), float(seg["ry1"]))
        x2, y2 = _xform(float(seg["rx2"]), float(seg["ry2"]))
        if math.hypot(x2 - x1, y2 - y1) < 0.02:
            continue
        lyr = _flip_lyr(str(seg.get("layer") or "F.Cu"))
        w = float(seg.get("width_mm") or 0.25)
        if _seg_conflicts_foreign(tnet, lyr, x1, y1, x2, y2, w):
            continue
        t = Track()
        t.net = nobj
        t.layer = int(BoardLayer.BL_B_Cu) if lyr == "B.Cu" else int(BoardLayer.BL_F_Cu)
        t.width = from_mm(w)
        t.start = Vector2.from_xy_mm(x1, y1)
        t.end = Vector2.from_xy_mm(x2, y2)
        to_create.append(t)
        tr_cnt += 1
        routed_nets.add(tnet)

    for v in src_rel_vias:
        snet = str(v.get("src_net") or "")
        tnet = src_to_tgt_net.get(snet, snet if _is_shared_bus_or_rail_net(snet) else "")
        nobj = nets_by_name.get(tnet)
        if nobj is None:
            continue
        vx, vy = _xform(float(v["rx"]), float(v["ry"]))
        vo = Via()
        vo.net = nobj
        vo.position = Vector2.from_xy_mm(vx, vy)
        vo.diameter = from_mm(float(v.get("diameter_mm") or 0.7))
        vo.drill_diameter = from_mm(float(v.get("drill_mm") or 0.3))
        to_create.append(vo)
        via_cnt += 1
        routed_nets.add(tnet)

    if to_create:
        with live_commit(board, f"KiCad Pilot Stamp Route: {suggestion.get('summary', 'channel')}"):
            board.create_items(to_create)
        if hasattr(board, "_invalidate"):
            board._invalidate()

    return tr_cnt, via_cnt, sorted(routed_nets)


def commit_tab_preview(
    suggestion_id: str | None = None,
    board: Any = None,
    data_dir: Path | None = None,
    final_poses: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Enter / Left-Click behavior: accept & commit whichever Placement, Duplicate, Heal, or Route candidate is previewed!

    For `channel_replication` previews:
    - Stamps the carried channel at `final_poses`, immediately clones its transformed internal
      routing/vias, and auto-chains the NEXT unplaced sibling channel straight onto the cursor!
    """
    from tools.style_profile import record_candidate_choice

    t0 = time.perf_counter()
    board_was_explicit = board is not None
    if board is None:
        _, board = connect()

    sid, suggestion = _resolve_active_suggestion(suggestion_id)
    if suggestion is None or sid is None:
        staged = _find_staged_suggestion()
        if staged is not None:
            sid, suggestion = staged
    if suggestion is None or sid is None:
        return {"ok": False, "error": "No active Tab preview to accept."}

    stage = str(suggestion.get("stage") or "ready")
    if stage == "route_previewed":
        # Copper is ALREADY live on the board — commit it and record user's Pareto preference!
        chosen_mode = str(suggestion.get("route_candidate_mode") or "")
        visited = list(suggestion.get("visited_route_modes") or [])
        if chosen_mode and len(visited) > 1:
            record_candidate_choice(
                "routing",
                chosen_mode,
                [m for m in visited if m != chosen_mode],
                data_dir=data_dir,
            )
        suggestion["route_preview_undo"] = None
        routed_nets = list(suggestion.get("preview_routed_nets") or [])
        failed_nets = list(suggestion.get("preview_failed_nets") or [])
        tracks_created = int(suggestion.get("preview_tracks_created") or 0)
        vias_created = int(suggestion.get("preview_vias_created") or 0)
        cancel_ev = suggestion.get("_precompute_cancel")
        if cancel_ev is not None:
            try:
                cancel_ev.set()
            except Exception:
                pass
        _ACTIVE_GHOST.pop(sid, None)
        cancel_board_route_prewarmer()
        # Clear preview track/via highlight so committed copper settles into normal layer color!
        anchor_r = str(suggestion.get("anchor_ref") or "")
        _select_refs_on_board(board, [anchor_r] if anchor_r else [])
        if not board_was_explicit:
            threading.Thread(
                target=lambda: start_board_route_prewarmer(
                    focus_refs=[anchor_r] if anchor_r else None,
                    data_dir=data_dir,
                    min_interval_s=0.0,
                ),
                daemon=True,
                name="kp-post-commit-prewarm",
            ).start()
        return {
            "ok": True,
            "action": "commit_route",
            "stage": "done",
            "suggestion_id": sid,
            "kind": suggestion["kind"],
            "summary": suggestion["summary"],
            "anchor_ref": suggestion["anchor_ref"],
            "parts": list(suggestion.get("parts") or []),
            "refs": list(suggestion.get("parts") or []),
            "candidate_mode": chosen_mode,
            "candidate_label": suggestion.get("route_candidate_label"),
            "routed": len(routed_nets),
            "routed_nets": routed_nets,
            "failed_nets": failed_nets,
            "tracks_created": tracks_created,
            "vias_created": vias_created,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    if stage == "placed":
        res = route_tab_suggestion(suggestion_id=sid, board=board)
        res["action"] = "commit_route"
        return res

    # Channel Duplication Stamp-and-Chain:
    # 1) Commit exact carried/snapped/rotated/flipped footprint poses
    # 2) Immediately clone transformed source copper tracks & vias
    # 3) Auto-load the NEXT unplaced sibling channel onto the cursor until all siblings are stamped!
    if suggestion.get("kind") == "channel_replication":
        plan = dict(suggestion.get("channel_plan") or {})
        src_refs = list(plan.get("source_refs") or [])
        stamped_keys: set[tuple[str, ...]] = {tuple(k) for k in (plan.get("stamped_keys") or []) if k}
        for tc in (plan.get("target_channels") or []):
            tk = tc.get("target_key") or sorted(tc.get("target_refs") or [])
            if tk:
                stamped_keys.add(tuple(sorted(str(x) for x in tk)))

        place_res = place_tab_suggestion(suggestion_id=sid, board=board, final_poses=final_poses)
        if not place_res.get("ok"):
            return place_res

        # Clear active suggestion entry for this stamped channel before cloning & chaining
        _ACTIVE_GHOST.pop(sid, None)
        tr_cnt, via_cnt, cloned_nets = _clone_channel_copper_transformed(board, suggestion)
        placed_n = int(place_res.get("moved") or len(place_res.get("parts") or []))
        stamped_summary = (
            f"Stamped {placed_n} parts + {tr_cnt} tracks"
            if tr_cnt > 0
            else f"Stamped {placed_n} parts"
        )

        # Auto-chain next unplaced sibling channel onto cursor!
        next_cand = None
        if src_refs:
            try:
                next_snap = _extract_board_snapshot(board)
                next_cand = _detect_channel_replication(
                    next_snap,
                    src_refs,
                    explicit_duplicate=True,
                    exclude_target_keys=stamped_keys,
                )
            except Exception:
                next_cand = None

        if next_cand is not None and next_cand.get("moves"):
            next_sid = uuid.uuid4().hex[:10]
            next_cand["suggestion_id"] = next_sid
            next_cand["selection_key"] = tuple(sorted(set(src_refs)))
            next_cand["stage"] = "ready"
            _store_active_ghost(next_sid, next_cand)
            next_prev = preview_tab_suggestion(suggestion_id=next_sid, board=board)
            next_prev["action"] = "stamp_and_chain"
            next_prev["stamped_summary"] = stamped_summary
            next_prev["stamped_parts"] = list(place_res.get("parts") or [])
            next_prev["tracks_created"] = tr_cnt
            next_prev["vias_created"] = via_cnt
            next_prev["routed_nets"] = cloned_nets
            next_prev["routed"] = len(cloned_nets)
            next_prev["toast_message"] = (
                f"{stamped_summary} — carrying next channel "
                f"({int(next_cand.get('remaining_channels') or 0) + 1} left, Esc to finish)"
            )
            next_prev["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return next_prev

        return {
            "ok": True,
            "action": "stamp_complete",
            "stage": "done",
            "suggestion_id": sid,
            "kind": "channel_replication",
            "summary": suggestion["summary"],
            "stamped_summary": stamped_summary,
            "toast_message": f"{stamped_summary} — all sibling channels stamped",
            "anchor_ref": suggestion["anchor_ref"],
            "parts": list(place_res.get("parts") or []),
            "refs": list(place_res.get("parts") or []),
            "moved": placed_n,
            "routed": len(cloned_nets),
            "routed_nets": cloned_nets,
            "tracks_created": tr_cnt,
            "vias_created": via_cnt,
            "remaining_channels": 0,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Placement preview -> commit footprints & record placement Pareto preference!
    chosen_mode = str(suggestion.get("candidate_mode") or "")
    visited = list(suggestion.get("visited_placement_modes") or [])
    if chosen_mode and len(visited) > 1:
        record_candidate_choice(
            "placement",
            chosen_mode,
            [m for m in visited if m != chosen_mode],
            data_dir=data_dir,
        )
    res = place_tab_suggestion(suggestion_id=sid, board=board, final_poses=final_poses)
    res["action"] = "commit_place"
    res["candidate_mode"] = chosen_mode
    res["candidate_label"] = suggestion.get("candidate_label")
    return res


def place_tab_suggestion(
    suggestion_id: str | None = None,
    board: Any = None,
    final_poses: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Stage 2: Confirm footprint placement (including any cursor-carried final_poses), then advance to Route-ready state."""
    t0 = time.perf_counter()
    sid, suggestion = _resolve_active_suggestion(suggestion_id)
    if suggestion is None or sid is None:
        return {"ok": False, "error": "No active Tab suggestion to place."}

    board_was_explicit = board is not None
    if board is None:
        _, board = connect()
    cancel_board_route_prewarmer()

    try:
        clear_ghost_overlay(board=board)
    except Exception:
        pass

    moves = list(suggestion.get("moves") or [])
    if final_poses:
        # User dragged/rotated the cursor-attached preview before clicking/pressing Enter:
        # commit those exact final coordinates & rotations via IPC!
        pose_map = {str(p.get("ref") or ""): p for p in final_poses if isinstance(p, dict) and p.get("ref")}
        updated_moves: list[dict[str, Any]] = []
        for m in moves:
            ref = m["ref"]
            if ref in pose_map:
                fp_p = pose_map[ref]
                updated_moves.append(
                    {
                        **m,
                        "x_mm": round(float(fp_p["x_mm"]), 3),
                        "y_mm": round(float(fp_p["y_mm"]), 3),
                        "rotation_deg": round(float(fp_p.get("rotation_deg", m.get("rotation_deg", 0.0))) % 360.0, 2),
                        **({"layer": fp_p["layer"]} if fp_p.get("layer") else {}),
                    }
                )
            else:
                updated_moves.append(m)
        moves = updated_moves
        suggestion["moves"] = moves
        moved_count = _apply_moves_directly(board, moves, f"KiCad Pilot Tab Place: {suggestion['summary']}")
        suggestion["original_poses"] = {}
    else:
        stage = suggestion.get("stage", "ready")
        if stage == "previewed":
            # Real footprints are ALREADY sitting at the previewed coordinates!
            moved_count = len(moves)
            suggestion["original_poses"] = {}
        else:
            moved_count = _apply_moves_helper(
                board,
                board_was_explicit,
                moves,
                f"KiCad Pilot Tab Place: {suggestion['summary']}",
            )

    # Settle visual selection back to the anchor so placed footprints look committed (no highlight clutter)
    anchor_ref = str(suggestion.get("anchor_ref") or "")
    if anchor_ref:
        _select_refs_on_board(board, [anchor_ref])

    # Compute live routable cluster nets for Stage 3 (Route)
    cluster_refs = {anchor_ref} | {str(r) for r in (suggestion.get("parts") or [])}
    cluster_refs.discard("")
    pad_subsets = _build_cluster_pad_subsets(board, cluster_refs)
    routable_nets = list(pad_subsets.keys())
    if not routable_nets and suggestion.get("kind") == "channel_replication":
        routable_nets = list(suggestion.get("local_nets") or [])
    suggestion["local_nets"] = routable_nets

    next_stage = "placed" if routable_nets else "done"
    suggestion["stage"] = next_stage
    if next_stage == "done":
        _ACTIVE_GHOST.pop(sid, None)
    elif suggestion.get("kind") != "channel_replication":
        # Immediately pre-compute Planar / Direct / Aggressive routes in background while user prepares Shift+Tab!
        _start_route_precompute_async(suggestion, board, board_was_explicit)

    return {
        "ok": True,
        "stage": next_stage,
        "suggestion_id": sid,
        "kind": suggestion["kind"],
        "summary": suggestion["summary"],
        "anchor_ref": anchor_ref,
        "parts": list(suggestion.get("parts") or []),
        "refs": list(suggestion.get("parts") or []),
        "local_nets": routable_nets,
        "moved": moved_count,
        "routed": 0,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def route_tab_suggestion(
    suggestion_id: str | None = None,
    board: Any = None,
) -> dict[str, Any]:
    """Stage 3 (3rd Tab): Route placed cluster cleanly via obstacle-aware Rust A* `autoroute_nets`."""
    t0 = time.perf_counter()
    sid, suggestion = _resolve_active_suggestion(suggestion_id)
    if suggestion is None or sid is None:
        return {"ok": False, "error": "No active Tab suggestion to route."}

    board_was_explicit = board is not None
    if board is None:
        _, board = connect()
    cancel_board_route_prewarmer()

    # Ensure footprints are placed first if invoked directly from ready/previewed
    if suggestion.get("stage") in ("ready", "previewed"):
        place_tab_suggestion(suggestion_id=sid, board=board)

    kind = suggestion["kind"]
    summary = suggestion["summary"]
    anchor_ref = str(suggestion.get("anchor_ref") or "")
    routed_nets: list[str] = []
    failed_nets: list[str] = []
    tracks_created = 0
    vias_created = 0
    route_err = ""

    if kind == "channel_replication":
        targets = (suggestion.get("channel_plan") or {}).get("target_channels") or []
        can_use_global_connect = (not board_was_explicit) or bool(
            os.environ.get("KICAD_PILOT_HEADLESS_PCB", "").strip()
        )
        if targets and can_use_global_connect:
            try:
                from tools.placement import replicate_channel

                for tgt in targets:
                    raw = replicate_channel(
                        source_refs=tgt["source_refs"],
                        target_refs=tgt["target_refs"],
                        anchor_offset_mm=tgt.get("anchor_offset_mm"),
                        copy_routing=True,
                        reroute=True,
                    )
                    parsed = json.loads(raw)
                    if parsed.get("status") == "ok":
                        tracks_created += int(parsed.get("cloned_tracks", 0) or 0)
                        routed_nets.extend(list(parsed.get("routed_nets") or []))
                if hasattr(board, "_invalidate"):
                    board._invalidate()
            except Exception as exc:
                route_err = str(exc)
    else:
        r_res = _route_local_nets_detailed(suggestion, board, board_was_explicit)
        routed_nets = list(r_res.get("routed_nets") or [])
        failed_nets = list(r_res.get("failed_nets") or [])
        tracks_created = int(r_res.get("tracks_created") or 0)
        vias_created = int(r_res.get("vias_created") or 0)
        route_err = str(r_res.get("error") or "")

    cancel_ev = suggestion.get("_precompute_cancel")
    if cancel_ev is not None:
        try:
            cancel_ev.set()
        except Exception:
            pass
    _ACTIVE_GHOST.pop(sid, None)
    return {
        "ok": True,
        "stage": "done",
        "suggestion_id": sid,
        "kind": kind,
        "summary": summary,
        "anchor_ref": anchor_ref,
        "parts": list(suggestion.get("parts") or []),
        "refs": list(suggestion.get("parts") or []),
        "routed": len(routed_nets),
        "routed_nets": routed_nets,
        "failed_nets": failed_nets,
        "tracks_created": tracks_created,
        "vias_created": vias_created,
        "route_error": route_err or None,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def accept_ghost_suggestion(
    suggestion_id: str | None = None,
    board: Any = None,
    route: bool = True,
) -> dict[str, Any]:
    """One-shot accept (place + optional DRC-clean A* route) for legacy callers & unit tests."""
    t0 = time.perf_counter()
    sid, suggestion = _resolve_active_suggestion(suggestion_id)
    if suggestion is None or sid is None:
        return {"ok": False, "error": f"Suggestion '{suggestion_id}' not found or expired."}

    board_was_explicit = board is not None
    if board is None:
        _, board = connect()
    cancel_board_route_prewarmer()

    clear_ghost_overlay(board=board)

    kind = suggestion["kind"]
    summary = suggestion["summary"]
    moves = list(suggestion.get("moves") or [])
    moved_count = 0
    routed_count = 0

    if kind == "passive_autocomplete":
        if suggestion.get("stage") == "previewed":
            moved_count = len(moves)
            suggestion["original_poses"] = {}
        else:
            moved_count = _apply_moves_helper(
                board,
                board_was_explicit,
                moves,
                f"KiCad Pilot Tab Assist: {summary}",
            )
        if route:
            routed_count = _route_local_nets(suggestion, board_was_explicit, board=board)

    elif kind == "channel_replication":
        targets = (suggestion.get("channel_plan") or {}).get("target_channels") or []
        used_replicate = False
        can_use_global_connect = (not board_was_explicit) or bool(
            os.environ.get("KICAD_PILOT_HEADLESS_PCB", "").strip()
        )
        if targets and can_use_global_connect:
            try:
                from tools.placement import replicate_channel

                rep_moved = 0
                rep_routed = 0
                all_ok = True
                for tgt in targets:
                    raw = replicate_channel(
                        source_refs=tgt["source_refs"],
                        target_refs=tgt["target_refs"],
                        anchor_offset_mm=tgt.get("anchor_offset_mm"),
                        copy_routing=bool(route),
                        reroute=bool(route),
                    )
                    parsed = json.loads(raw)
                    if parsed.get("status") != "ok":
                        all_ok = False
                        break
                    rep_moved += len(tgt["target_refs"])
                    rep_routed += int(parsed.get("cloned_tracks", 0) or 0) + len(parsed.get("routed_nets") or [])
                if all_ok and rep_moved > 0:
                    if hasattr(board, "_invalidate"):
                        board._invalidate()
                    moved_count = rep_moved
                    routed_count = rep_routed
                    used_replicate = True
            except Exception:
                used_replicate = False

        if not used_replicate:
            moved_count = _apply_moves_helper(
                board,
                board_was_explicit,
                moves,
                f"KiCad Pilot Tab Assist: {summary}",
            )
            if route and can_use_global_connect:
                routed_count = _route_local_nets(suggestion, board_was_explicit, board=board)

    _ACTIVE_GHOST.pop(sid, None)
    return {
        "ok": True,
        "suggestion_id": sid,
        "kind": kind,
        "moved": moved_count,
        "routed": routed_count,
        "summary": summary,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def dismiss_ghost_suggestion(
    suggestion_id: str | None = None,
    board: Any = None,
) -> dict[str, Any]:
    """Cancel/dismiss an active Tab suggestion, ALWAYS reverting ANY unconfirmed previewed footprints or copper!"""
    global _DISMISSED_SELECTION

    cleared = 0
    try:
        cleared = clear_ghost_overlay(board=board)
    except Exception:
        cleared = 0

    reverted_preview = 0
    # First revert ANY staged preview (`previewed` or `route_previewed`) in _ACTIVE_GHOST — even if
    # `suggestion_id` was None or stale — so Esc / Right-Click NEVER leaves previewed parts stranded on the board!
    sids_to_cancel: list[str] = []
    if suggestion_id and str(suggestion_id) in _ACTIVE_GHOST:
        sids_to_cancel.append(str(suggestion_id))
    for k_sid, k_sugg in list(_ACTIVE_GHOST.items()):
        if k_sugg and k_sugg.get("stage") in ("previewed", "route_previewed") and k_sid not in sids_to_cancel:
            sids_to_cancel.append(k_sid)
    if not sids_to_cancel:
        res_sid, _ = _resolve_active_suggestion(suggestion_id)
        if res_sid:
            sids_to_cancel.append(res_sid)

    primary_sid = sids_to_cancel[0] if sids_to_cancel else (str(suggestion_id) if suggestion_id else None)
    for c_sid in sids_to_cancel:
        suggestion = _ACTIVE_GHOST.pop(c_sid, None)
        if suggestion is None:
            continue
        cancel_ev = suggestion.get("_precompute_cancel")
        if cancel_ev is not None:
            try:
                cancel_ev.set()
            except Exception:
                pass
        if suggestion.get("stage") == "previewed" and suggestion.get("original_poses"):
            try:
                b = board if board is not None else connect()[1]
                reverted_preview += _restore_preview_poses(b, suggestion)
            except Exception:
                pass
        elif suggestion.get("stage") == "route_previewed" and suggestion.get("route_preview_undo"):
            try:
                b = board if board is not None else connect()[1]
                reverted_preview += _restore_route_preview(b, suggestion)
            except Exception:
                pass
        dkey = suggestion.get("dismissal_key")
        if dkey:
            _DISMISSED_KEYS.add(str(dkey))
        sel_k = suggestion.get("selection_key")
        if isinstance(sel_k, tuple):
            _DISMISSED_SELECTION = sel_k

    return {
        "ok": True,
        "dismissed": True,
        "suggestion_id": primary_sid,
        "cleared_overlay_items": cleared,
        "reverted_preview": reverted_preview,
    }
