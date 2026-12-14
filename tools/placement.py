"""Live KiCad 10 placement, selection, pin-facing snapping, connected moves, and channel replication."""

from __future__ import annotations

import heapq
import json
import math
import re
import time
from typing import Any

from kipy.board_types import ArcTrack, FootprintInstance, LockedState, Track
from kipy.geometry import Angle, Vector2
from kipy.proto.board.board_types_pb2 import PadType as _PbPadType
from kipy.util.units import from_mm, to_mm

from tools.cluster_optimizer import compute_corridor_boxes, is_gnd_net, is_test_point, solve_cluster_layout
from tools.ipc_client import connect, fp_by_ref, fp_to_dict, get_board_bounds_mm, live_commit, normalize_net_name


def _rotate_offset_kicad(dx: float, dy: float, delta_deg: float) -> tuple[float, float]:
    """Rotate a (dx, dy) offset in KiCad PCB coords (+X right, +Y down, +deg CCW on screen)."""
    rad = math.radians(delta_deg)
    c, s = math.cos(rad), math.sin(rad)
    return (dx * c + dy * s, -dx * s + dy * c)


def _pt_seg_dist_mm(px: float, py: float, sx: float, sy: float, ex: float, ey: float) -> float:
    vx, vy = ex - sx, ey - sy
    l2 = vx * vx + vy * vy
    if l2 <= 1e-12:
        return math.hypot(px - sx, py - sy)
    t = max(0.0, min(1.0, ((px - sx) * vx + (py - sy) * vy) / l2))
    return math.hypot(px - (sx + t * vx), py - (sy + t * vy))


def _pt_obb_dist_mm(
    px: float, py: float, cx: float, cy: float, hx: float, hy: float, deg: float
) -> float:
    """Exact Euclidean distance from point (px, py) to rotated rectangle centered at (cx, cy)."""
    rad = math.radians(-deg)
    c, s = math.cos(rad), math.sin(rad)
    lx = (px - cx) * c + (py - cy) * s
    ly = -(px - cx) * s + (py - cy) * c
    dx = max(abs(lx) - hx, 0.0)
    dy = max(abs(ly) - hy, 0.0)
    return math.hypot(dx, dy)


def _local_same_layer_splice(
    p0: tuple[float, float],
    p1: tuple[float, float],
    w_mm: float,
    clr_mm: float,
    pad_obbs: list[tuple[float, float, float, float, float]],
    tracks_same_lyr: list[tuple[float, float, float, float, float]],
    vias_all: list[tuple[float, float, float]],
    board_bbox: tuple[float, float, float, float] | None,
) -> list[tuple[float, float, float, float]]:
    """Fast local 2D octilinear (0/45/90 deg) same-layer A* splice for short internal channel nets (<= 12 mm).

    Used when a single foreign obstacle (e.g. cogless `NTC` crossing `Net-(Q9-Pad1)`) or 180-deg passive flip
    prevents verbatim cloning of a short pad-to-pad internal channel trace, avoiding global wraparound detours.
    Returns a minimal list of `(x1, y1, x2, y2)` segments on the same layer, or `[]` if no DRC-clean path exists.
    """
    dist01 = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    if dist01 < 0.05 or dist01 > 12.0:
        return []

    hw = w_mm * 0.5
    # Slight +0.015 mm margin so snapped diagonal corners clear KiCad DRC cleanly
    eff_clr = clr_mm + 0.015

    pad_margin = 2.8
    wx0 = min(p0[0], p1[0]) - pad_margin
    wx1 = max(p0[0], p1[0]) + pad_margin
    wy0 = min(p0[1], p1[1]) - pad_margin
    wy1 = max(p0[1], p1[1]) + pad_margin
    if board_bbox is not None:
        wx0 = max(wx0, board_bbox[0] + 0.35)
        wy0 = max(wy0, board_bbox[1] + 0.35)
        wx1 = min(wx1, board_bbox[2] - 0.35)
        wy1 = min(wy1, board_bbox[3] - 0.35)

    # Pre-filter obstacles to local search window (+2 mm) for O(1) inner checks
    lx0, ly0, lx1, ly1 = wx0 - 2.0, wy0 - 2.0, wx1 + 2.0, wy1 + 2.0
    loc_pads = [
        o for o in pad_obbs
        if (o[0] + math.hypot(o[2], o[3]) >= lx0 and o[0] - math.hypot(o[2], o[3]) <= lx1
            and o[1] + math.hypot(o[2], o[3]) >= ly0 and o[1] - math.hypot(o[2], o[3]) <= ly1)
    ]
    loc_tracks = [
        t for t in tracks_same_lyr
        if (max(t[1], t[3]) + t[0] >= lx0 and min(t[1], t[3]) - t[0] <= lx1
            and max(t[2], t[4]) + t[0] >= ly0 and min(t[2], t[4]) - t[0] <= ly1)
    ]
    loc_vias = [
        v for v in vias_all
        if (v[0] + v[2] >= lx0 and v[0] - v[2] <= lx1 and v[1] + v[2] >= ly0 and v[1] - v[2] <= ly1)
    ]

    def _pt_clear(x: float, y: float, margin: float = eff_clr) -> bool:
        if x < wx0 or x > wx1 or y < wy0 or y > wy1:
            return False
        for cx, cy, hx, hy, deg in loc_pads:
            if _pt_obb_dist_mm(x, y, cx, cy, hx, hy, deg) < (hw + margin):
                return False
        for thw, tx1, ty1, tx2, ty2 in loc_tracks:
            if _pt_seg_dist_mm(x, y, tx1, ty1, tx2, ty2) < (hw + thw + margin):
                return False
        for vx, vy, vr in loc_vias:
            if math.hypot(x - vx, y - vy) < (hw + vr + margin):
                return False
        return True

    def _seg_clear(ax: float, ay: float, bx: float, by: float, margin: float = eff_clr) -> bool:
        # Check endpoints + sub-samples along segment (fast & exact for short <= 12 mm segments)
        slen = math.hypot(bx - ax, by - ay)
        steps = max(2, int(math.ceil(slen / 0.08)))
        for k in range(steps + 1):
            t = k / steps
            if not _pt_clear(ax + t * (bx - ax), ay + t * (by - ay), margin=margin):
                return False
        return True

    # Fast check: direct straight or 1-bend 45° line (zero A* needed if wide open!)
    if _seg_clear(p0[0], p0[1], p1[0], p1[1]):
        return [(round(p0[0], 4), round(p0[1], 4), round(p1[0], 4), round(p1[1], 4))]

    dirs = [
        (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
        (1, 1, 1.41421356), (1, -1, 1.41421356), (-1, 1, 1.41421356), (-1, -1, 1.41421356),
    ]

    for grid_step, max_exp, run_margin in (
        (0.10, 4500, eff_clr),
        (0.05, 14000, eff_clr),
        (0.05, 14000, clr_mm),
    ):
        nx = max(2, int(math.ceil((wx1 - wx0) / grid_step)) + 1)
        ny = max(2, int(math.ceil((wy1 - wy0) / grid_step)) + 1)

        def _to_grid(pt: tuple[float, float]) -> tuple[int, int]:
            return (
                max(0, min(nx - 1, int(round((pt[0] - wx0) / grid_step)))),
                max(0, min(ny - 1, int(round((pt[1] - wy0) / grid_step)))),
            )

        def _to_world(ix: int, iy: int) -> tuple[float, float]:
            return (wx0 + ix * grid_step, wy0 + iy * grid_step)

        sg = _to_grid(p0)
        eg = _to_grid(p1)
        clear_cache: dict[tuple[int, int], bool] = {}

        def _cell_ok(ix: int, iy: int) -> bool:
            if ix < 0 or ix >= nx or iy < 0 or iy >= ny:
                return False
            if (ix, iy) == sg or (ix, iy) == eg:
                return True
            v = clear_cache.get((ix, iy))
            if v is not None:
                return v
            wx, wy = _to_world(ix, iy)
            ok = _pt_clear(wx, wy, margin=run_margin)
            clear_cache[(ix, iy)] = ok
            return ok

        # State: (f, g, ix, iy, prev_dir_idx)
        pq: list[tuple[float, float, int, int, int]] = []
        h0 = math.hypot(eg[0] - sg[0], eg[1] - sg[1])
        heapq.heappush(pq, (h0, 0.0, sg[0], sg[1], -1))
        best_g: dict[tuple[int, int], float] = {sg: 0.0}
        parent: dict[tuple[int, int], tuple[int, int]] = {}
        goal_hit: tuple[int, int] | None = None
        exp = 0

        while pq and exp < max_exp:
            _f, g, cx, cy, pdir = heapq.heappop(pq)
            if g > best_g.get((cx, cy), 1e9) + 1e-6:
                continue
            if (cx, cy) == eg or (abs(cx - eg[0]) <= 1 and abs(cy - eg[1]) <= 1):
                wx, wy = _to_world(cx, cy)
                if _seg_clear(wx, wy, p1[0], p1[1], margin=clr_mm * 0.96):
                    goal_hit = (cx, cy)
                    break
            exp += 1
            wx_c, wy_c = _to_world(cx, cy)
            for didx, (dx, dy, dcost) in enumerate(dirs):
                nix, niy = cx + dx, cy + dy
                if not _cell_ok(nix, niy):
                    continue
                if dx != 0 and dy != 0:
                    # Midpoint check prevents diagonal steps from slicing across thin foreign traces
                    wx_n, wy_n = _to_world(nix, niy)
                    if not _pt_clear(0.5 * (wx_c + wx_n), 0.5 * (wy_c + wy_n), margin=run_margin):
                        continue
                turn_pen = 0.0 if (pdir == -1 or pdir == didx) else 0.18
                ng = g + dcost + turn_pen
                if ng < best_g.get((nix, niy), 1e9) - 1e-6:
                    best_g[(nix, niy)] = ng
                    parent[(nix, niy)] = (cx, cy)
                    h = math.hypot(eg[0] - nix, eg[1] - niy)
                    heapq.heappush(pq, (ng + h * 1.05, ng, nix, niy, didx))

        if goal_hit is None:
            continue

        # Reconstruct grid path and collapse collinear 0/45/90-deg runs into clean KiCad segments
        rev_cells = [goal_hit]
        cur = goal_hit
        while cur in parent:
            cur = parent[cur]
            rev_cells.append(cur)
        rev_cells.reverse()

        pts_world: list[tuple[float, float]] = [(p0[0], p0[1])]
        for ix, iy in rev_cells[1:]:
            pts_world.append(_to_world(ix, iy))
        if math.hypot(pts_world[-1][0] - p1[0], pts_world[-1][1] - p1[1]) >= 0.005:
            pts_world.append((p1[0], p1[1]))

        # Simplify collinear intermediate vertices
        simp: list[tuple[float, float]] = [pts_world[0]]
        for pt in pts_world[1:-1]:
            ax, ay = simp[-1]
            bx, by = pt
            if math.hypot(bx - ax, by - ay) < 0.02:
                continue
            if len(simp) >= 2:
                px0, py0 = simp[-2]
                v1x, v1y = ax - px0, ay - py0
                v2x, v2y = bx - ax, by - ay
                cross = abs(v1x * v2y - v1y * v2x)
                dot = v1x * v2x + v1y * v2y
                if dot > 0 and cross <= 1e-4 * (math.hypot(v1x, v1y) * math.hypot(v2x, v2y) + 1e-9):
                    simp[-1] = pt
                    continue
            simp.append(pt)
        if math.hypot(pts_world[-1][0] - simp[-1][0], pts_world[-1][1] - simp[-1][1]) >= 0.005:
            simp.append(pts_world[-1])

        segs: list[tuple[float, float, float, float]] = []
        valid = True
        for a, b in zip(simp, simp[1:]):
            if math.hypot(b[0] - a[0], b[1] - a[1]) < 0.01:
                continue
            if not _seg_clear(a[0], a[1], b[0], b[1], margin=clr_mm * 0.96):
                valid = False
                break
            segs.append((round(a[0], 4), round(a[1], 4), round(b[0], 4), round(b[1], 4)))
        if valid and segs:
            return segs
    return []


def _fp_copper_sides(board, fp) -> set[str]:
    """Return the set of outer copper sides ({'F.Cu'}, {'B.Cu'}, or both for THT) occupied by a footprint."""
    try:
        fp_lyr = board.get_layer_name(int(fp.layer))
    except Exception:
        fp_lyr = "F.Cu"
    sides: set[str] = {fp_lyr if fp_lyr in ("F.Cu", "B.Cu") else "F.Cu"}
    if fp.definition:
        for p in fp.definition.pads:
            ptype = getattr(getattr(p, "_proto", None), "type", None)
            if ptype in (_PbPadType.PT_PTH, _PbPadType.PT_NPTH):
                return {"F.Cu", "B.Cu"}
            try:
                dr = p.padstack.drill.diameter
                if to_mm(dr.x) > 0.01 or to_mm(dr.y) > 0.01:
                    return {"F.Cu", "B.Cu"}
            except Exception:
                pass
    return sides


def get_board_summary() -> str:
    """Get a high-level summary of the currently open KiCad PCB.

    Returns board name, dimensions (mm), copper layers, footprint/net/track/via/zone counts,
    and currently selected footprints.
    """
    _, board = connect()
    min_x, min_y, max_x, max_y = get_board_bounds_mm(board)
    selection = board.get_selection()
    selected_refs = [
        item.reference_field.text.value
        for item in selection
        if isinstance(item, FootprintInstance) and item.reference_field
    ]
    return json.dumps(
        {
            "board_name": board.name,
            "board_size_mm": [round(max_x - min_x, 2), round(max_y - min_y, 2)],
            "board_bounds_mm": [round(min_x, 2), round(min_y, 2), round(max_x, 2), round(max_y, 2)],
            "copper_layers": board.get_copper_layer_count(),
            "footprint_count": len(board.get_footprints()),
            "net_count": len(board.get_nets()),
            "track_count": len(board.get_tracks()),
            "via_count": len(board.get_vias()),
            "zone_count": len(board.get_zones()),
            "selected_count": len(selection),
            "selected_footprints": selected_refs,
        },
        separators=(",", ":"),
    )


def get_selected_footprints(include_pads: bool = True) -> str:
    """Inspect all footprints currently selected in the live KiCad PCB Editor.

    Args:
        include_pads: Include each footprint's pad numbers, net names, and live (x_mm, y_mm) coordinates.
    """
    _, board = connect()
    selection = board.get_selection()
    fps = [item for item in selection if isinstance(item, FootprintInstance)]
    if not fps:
        return json.dumps({"selected_footprints": [], "note": "No footprints are currently selected in KiCad."})
    return json.dumps(
        {"selected_footprints": [fp_to_dict(fp, board, include_pads=include_pads) for fp in fps]},
        separators=(",", ":"),
    )


def find_footprints(
    query: str = "",
    include_pads: bool = False,
    references: list[str] | None = None,
    limit: int = 60,
) -> str:
    """Search footprints on the open KiCad board by reference prefix, value substring, or exact reference list.

    Args:
        query: Case-insensitive match against reference (e.g. 'U3', 'C', 'R') or value (e.g. '100nF', 'ESP32').
        include_pads: If True, include pad numbers, nets, and coordinates.
        references: Optional explicit list of exact reference designators (e.g. ['J2', 'D4', 'R3']).
        limit: Maximum number of matched footprints to return (default 60).
    """
    _, board = connect()
    q = query.strip().lower()
    ref_set = {r.strip().lower() for r in (references or []) if r and r.strip()}
    matches = []
    for fp in board.get_footprints():
        ref = (fp.reference_field.text.value if fp.reference_field else "").lower()
        val = (fp.value_field.text.value if fp.value_field else "").lower()
        if ref_set:
            if ref in ref_set:
                matches.append(fp_to_dict(fp, board, include_pads=include_pads))
        elif not q or q in ref or q in val:
            matches.append(fp_to_dict(fp, board, include_pads=include_pads))
    cap = max(1, int(limit))
    return json.dumps({"query": query, "references": references, "count": len(matches), "truncated": len(matches) > cap, "matches": matches[:cap]}, separators=(",", ":"))


def get_net_connections(
    net_query: str = "",
    references: list[str] | None = None,
    limit_pads_per_net: int = 25,
) -> str:
    """Find all footprints and pads connected to matching nets or to a given list of footprint references.

    Args:
        net_query: Optional substring of the net name (e.g. '3V3', 'GND', 'SDA', 'USB').
        references: Optional list of footprint references (e.g. ['J2', 'D4', 'R3']). When provided,
            returns all nets touching any of those footprints (and all pads on those nets).
        limit_pads_per_net: When `net_query` is empty and a net has more than this many pads (e.g. GND),
            return `{pad_count, truncated: true, pads: [...first N...]}` to keep payloads compact (default 25; pass 0 for all).
    """
    _, board = connect()
    q = net_query.strip().lower()
    ref_set = {r.strip().lower() for r in (references or []) if r and r.strip()}
    fps = list(board.get_footprints())

    target_nets: set[str] | None = None
    if ref_set:
        target_nets = set()
        for fp in fps:
            if not fp.definition:
                continue
            ref = (fp.reference_field.text.value if fp.reference_field else "").lower()
            if ref in ref_set:
                for p in fp.definition.pads:
                    nn = p.net.name if p.net and p.net.name else ""
                    if nn and (not q or q in nn.lower()):
                        target_nets.add(nn)

    by_net: dict[str, list[dict[str, Any]]] = {}
    for fp in fps:
        if not fp.definition:
            continue
        ref = fp.reference_field.text.value if fp.reference_field else ""
        val = fp.value_field.text.value if fp.value_field else ""
        for p in fp.definition.pads:
            net_name = p.net.name if p.net and p.net.name else ""
            if not net_name:
                continue
            if target_nets is not None:
                if net_name not in target_nets:
                    continue
            elif q and q not in net_name.lower():
                continue
            by_net.setdefault(net_name, []).append(
                {
                    "reference": ref,
                    "value": val,
                    "pad": p.number,
                    "x_mm": round(to_mm(p.position.x), 3),
                    "y_mm": round(to_mm(p.position.y), 3),
                }
            )
    cap = int(limit_pads_per_net)
    nets_out: dict[str, Any] = {}
    for net_name, pads in by_net.items():
        if not q and cap > 0 and len(pads) > cap:
            nets_out[net_name] = {
                "pad_count": len(pads),
                "truncated": True,
                "pads": pads[:cap],
            }
        else:
            nets_out[net_name] = pads
    return json.dumps({"net_query": net_query, "references": references, "nets": nets_out}, separators=(",", ":"))


def select_footprints(references: list[str], clear_existing: bool = True) -> str:
    """Highlight/select specific footprints live in the KiCad PCB Editor viewport.

    Args:
        references: List of footprint references to highlight (e.g. ['C1', 'C2', 'U3']).
        clear_existing: Whether to clear the current selection first (default True).
    """
    _, board = connect()
    by_ref = fp_by_ref(board)
    found = [by_ref[r] for r in references if r in by_ref]
    missing = [r for r in references if r not in by_ref]
    if clear_existing:
        board.clear_selection()
    if found:
        board.add_to_selection(found)
    return json.dumps(
        {"status": "ok", "selected": [fp.reference_field.text.value for fp in found], "missing": missing},
        separators=(",", ":"),
    )


def select_tracks(
    net_query: str = "",
    near_mm: list[float] | None = None,
    radius_mm: float = 1.0,
    box_mm: list[float] | None = None,
    layer: str = "",
    max_width_mm: float = 0.0,
    min_width_mm: float = 0.0,
    include_vias: bool = False,
    clear_existing: bool = True,
) -> str:
    """Highlight/select track segments (and optionally vias) live in the KiCad PCB Editor viewport.

    Use this whenever pointing the user at specific copper (a narrow power segment, stub, wrong-layer track,
    or trace to reroute) instead of only describing coordinates.

    Args:
        net_query: Case-insensitive substring of the net name (normalizes KiCad `{slash}` -> `/`). Empty = any net.
        near_mm: Optional [x, y] in mm; only segments passing within `radius_mm` of this point are selected.
        radius_mm: Search radius around `near_mm` in mm (default 1.0 mm).
        box_mm: Optional [x0, y0, x1, y1] bounding box in mm; selects copper intersecting the box.
        layer: Optional copper layer name filter (case-insensitive, e.g. 'F.Cu', 'B.Cu').
        max_width_mm: If > 0, only segments not wider than this in mm (e.g. 0.5 to spot narrow power segments).
        min_width_mm: If > 0, only segments at least this wide in mm.
        include_vias: If True, also highlight matching vias on the same net/spatial filter (default False).
        clear_existing: Whether to clear the current selection first (default True).
    """
    q_norm = normalize_net_name(net_query) if net_query and net_query.strip() else ""
    lyr_q = layer.strip().lower() if layer and layer.strip() else ""
    has_filter = bool(
        q_norm
        or near_mm is not None
        or box_mm is not None
        or lyr_q
        or float(max_width_mm) > 0.0
        or float(min_width_mm) > 0.0
    )
    if not has_filter:
        return json.dumps(
            {
                "status": "error",
                "error": (
                    "Provide at least one filter (net_query, near_mm, box_mm, layer, max_width_mm, or min_width_mm) "
                    "so select_tracks does not accidentally select every track on the board."
                ),
            },
            separators=(",", ":"),
        )

    if near_mm is not None:
        if len(near_mm) != 2:
            return json.dumps({"status": "error", "error": "near_mm must be a 2-element [x_mm, y_mm] list."})
        if float(radius_mm) <= 0.0:
            return json.dumps({"status": "error", "error": "radius_mm must be > 0."})
        px, py = float(near_mm[0]), float(near_mm[1])
        rad = float(radius_mm)
    else:
        px = py = rad = 0.0

    rect_mm: tuple[float, float, float, float] | None = None
    if box_mm is not None:
        if len(box_mm) != 4:
            return json.dumps({"status": "error", "error": "box_mm must be a 4-element [x0, y0, x1, y1] list."})
        rect_mm = (
            min(float(box_mm[0]), float(box_mm[2])),
            min(float(box_mm[1]), float(box_mm[3])),
            max(float(box_mm[0]), float(box_mm[2])),
            max(float(box_mm[1]), float(box_mm[3])),
        )

    _, board = connect()
    picked: list[Any] = []
    seg_info: list[dict[str, Any]] = []
    via_info: list[dict[str, Any]] = []

    for t in board.get_tracks():
        tnet_raw = t.net.name if t.net and t.net.name else ""
        if q_norm and q_norm not in normalize_net_name(tnet_raw):
            continue
        try:
            lname = board.get_layer_name(int(t.layer))
        except Exception:
            lname = str(t.layer)
        if lyr_q and lname.lower() != lyr_q:
            continue
        w = to_mm(t.width)
        if float(max_width_mm) > 0.0 and w > float(max_width_mm) + 1e-6:
            continue
        if float(min_width_mm) > 0.0 and w < float(min_width_mm) - 1e-6:
            continue

        sx, sy, ex, ey = to_mm(t.start.x), to_mm(t.start.y), to_mm(t.end.x), to_mm(t.end.y)
        is_arc = isinstance(t, ArcTrack) or (hasattr(t, "mid") and getattr(t, "mid", None) is not None)
        mx = my = 0.0
        if is_arc:
            mid = t.mid
            mx, my = to_mm(mid.x), to_mm(mid.y)

        if near_mm is not None:
            if is_arc:
                d_near = min(
                    _pt_seg_dist_mm(px, py, sx, sy, mx, my),
                    _pt_seg_dist_mm(px, py, mx, my, ex, ey),
                )
            else:
                d_near = _pt_seg_dist_mm(px, py, sx, sy, ex, ey)
            if d_near > rad:
                continue

        if rect_mm is not None:
            x0, y0, x1, y1 = rect_mm
            xs = (sx, mx, ex) if is_arc else (sx, ex)
            ys = (sy, my, ey) if is_arc else (sy, ey)
            if max(xs) < x0 or min(xs) > x1 or max(ys) < y0 or min(ys) > y1:
                continue

        picked.append(t)
        entry: dict[str, Any] = {
            "net": tnet_raw,
            "layer": lname,
            "width_mm": round(w, 3),
            "start_mm": [round(sx, 3), round(sy, 3)],
            "end_mm": [round(ex, 3), round(ey, 3)],
        }
        if is_arc:
            entry["kind"] = "arc"
            entry["mid_mm"] = [round(mx, 3), round(my, 3)]
        seg_info.append(entry)

    if include_vias:
        for v in board.get_vias():
            vnet_raw = v.net.name if v.net and v.net.name else ""
            if q_norm and q_norm not in normalize_net_name(vnet_raw):
                continue
            vx, vy = to_mm(v.position.x), to_mm(v.position.y)
            if near_mm is not None and math.hypot(vx - px, vy - py) > rad:
                continue
            if rect_mm is not None and not (rect_mm[0] <= vx <= rect_mm[2] and rect_mm[1] <= vy <= rect_mm[3]):
                continue
            picked.append(v)
            via_info.append(
                {
                    "net": vnet_raw,
                    "pos_mm": [round(vx, 3), round(vy, 3)],
                    "diameter_mm": round(to_mm(v.diameter), 3),
                    "drill_mm": round(to_mm(v.drill_diameter), 3),
                }
            )

    if clear_existing:
        board.clear_selection()
    if picked:
        board.add_to_selection(picked)

    resp: dict[str, Any] = {
        "status": "ok",
        "selected_count": len(picked),
        "selected_tracks_count": len(seg_info),
        "segments": seg_info[:50],
    }
    if include_vias:
        resp["selected_vias_count"] = len(via_info)
        resp["vias"] = via_info[:50]
    return json.dumps(resp, separators=(",", ":"))


def lock_footprints(references: list[str], locked: bool = True) -> str:
    """Lock or unlock one or more footprints on the live KiCad board in a single Cmd+Z transaction.

    Args:
        references: List of footprint references (e.g. ['U3', 'J3']).
        locked: True to lock, False to unlock.
    """
    _, board = connect()
    by_ref = fp_by_ref(board)
    targets = [by_ref[r] for r in references if r in by_ref]
    missing = [r for r in references if r not in by_ref]
    if not targets:
        return json.dumps({"status": "no_op", "missing": missing})
    for fp in targets:
        fp.locked = LockedState.LS_LOCKED if locked else LockedState.LS_UNLOCKED
    with live_commit(board, f"KiCad Pilot: {'lock' if locked else 'unlock'} {len(targets)} footprints"):
        board.update_items(targets)
    return json.dumps(
        {"status": "ok", "locked": locked, "updated": [r for r in references if r in by_ref], "missing": missing},
        separators=(",", ":"),
    )


def move_footprints(moves: list[dict[str, Any]], commit_message: str = "KiCad Pilot: move footprints") -> str:
    """Move and/or rotate one or more footprints on the live KiCad board in a single Cmd+Z transaction.

    Args:
        moves: List of dicts with keys:
            - 'reference' (str): Footprint reference designator.
            - 'x_mm' (float): Target X in mm (or omit if using dx_mm/dy_mm).
            - 'y_mm' (float): Target Y in mm.
            - 'dx_mm' (float, optional): Relative X delta in mm.
            - 'dy_mm' (float, optional): Relative Y delta in mm (negative = UP in KiCad).
            - 'rotation_deg' (float, optional): Absolute target rotation in degrees.
        commit_message: Undo history description shown in KiCad.
    """
    _, board = connect()
    by_ref = fp_by_ref(board)
    updated = []
    missing = []
    warnings: list[str] = []
    allowed_keys = {"reference", "x_mm", "y_mm", "dx_mm", "dy_mm", "rotation_deg", "angle_deg", "deg"}
    for m in moves:
        ref = m.get("reference", "")
        fp = by_ref.get(ref)
        if fp is None:
            missing.append(ref)
            continue
        unknown = sorted(k for k in m.keys() if k not in allowed_keys)
        if unknown:
            warnings.append(
                f"{ref}: ignored unrecognized key(s) {unknown}; valid keys are {sorted(allowed_keys)}"
            )
        cur_x = to_mm(fp.position.x)
        cur_y = to_mm(fp.position.y)
        tx = float(m["x_mm"]) if "x_mm" in m and m["x_mm"] is not None else cur_x + float(m.get("dx_mm", 0.0))
        ty = float(m["y_mm"]) if "y_mm" in m and m["y_mm"] is not None else cur_y + float(m.get("dy_mm", 0.0))
        fp.position = Vector2.from_xy_mm(tx, ty)
        rot_val = None
        for rk in ("rotation_deg", "angle_deg", "deg"):
            if rk in m and m[rk] is not None:
                rot_val = float(m[rk])
                break
        if rot_val is not None:
            fp.orientation = Angle.from_degrees(rot_val)
        updated.append(fp)

    if not updated:
        return json.dumps({"status": "no_op", "missing": missing, "warnings": warnings})

    with live_commit(board, commit_message):
        board.update_items(updated)

    # Re-fetch updated footprints so post-rotation bounding boxes (width_mm/height_mm) are fresh
    by_ref_fresh = fp_by_ref(board)
    moved_dicts = []
    for fp in updated:
        ref = fp.reference_field.text.value if fp.reference_field else ""
        fresh_fp = by_ref_fresh.get(ref, fp)
        moved_dicts.append(fp_to_dict(fresh_fp, board))

    resp: dict[str, Any] = {
        "status": "ok",
        "moved": moved_dicts,
        "missing": missing,
        "undoable": True,
    }
    if warnings:
        resp["warnings"] = warnings
    return json.dumps(resp, separators=(",", ":"))


def move_with_connected_tracks(
    reference: str,
    dx_mm: float = 0.0,
    dy_mm: float = 0.0,
    x_mm: float | None = None,
    y_mm: float | None = None,
    tolerance_mm: float = 0.08,
) -> str:
    """Move a footprint while rubber-banding all connected track endpoints and attached vias in one Cmd+Z commit.

    Args:
        reference: Footprint reference designator (e.g. 'R2').
        dx_mm: Relative X shift in mm (ignored if x_mm is provided).
        dy_mm: Relative Y shift in mm (negative = UP in KiCad; ignored if y_mm is provided).
        x_mm: Optional absolute target X in mm.
        y_mm: Optional absolute target Y in mm.
        tolerance_mm: Distance tolerance to match track endpoints/vias touching pads (default 0.08 mm).
    """
    _, board = connect()
    by_ref = fp_by_ref(board)
    fp = by_ref.get(reference)
    if fp is None:
        return json.dumps({"status": "error", "error": f"Footprint '{reference}' not found."})

    cur_x, cur_y = to_mm(fp.position.x), to_mm(fp.position.y)
    actual_dx = (float(x_mm) - cur_x) if x_mm is not None else float(dx_mm)
    actual_dy = (float(y_mm) - cur_y) if y_mm is not None else float(dy_mm)

    pad_coords: list[tuple[float, float, str]] = []
    if fp.definition:
        for p in fp.definition.pads:
            net_name = p.net.name if p.net else ""
            pad_coords.append((to_mm(p.position.x), to_mm(p.position.y), net_name))

    def _touches_pad(px: float, py: float, net_name: str) -> bool:
        for cx, cy, pnet in pad_coords:
            if pnet and net_name and pnet != net_name:
                continue
            if math.hypot(px - cx, py - cy) <= tolerance_mm:
                return True
        return False

    moved_tracks = []
    for tr in board.get_tracks():
        tnet = tr.net.name if tr.net else ""
        sx, sy = to_mm(tr.start.x), to_mm(tr.start.y)
        ex, ey = to_mm(tr.end.x), to_mm(tr.end.y)
        changed = False
        if _touches_pad(sx, sy, tnet):
            tr.start = Vector2.from_xy_mm(sx + actual_dx, sy + actual_dy)
            changed = True
        if _touches_pad(ex, ey, tnet):
            tr.end = Vector2.from_xy_mm(ex + actual_dx, ey + actual_dy)
            changed = True
        if changed:
            moved_tracks.append(tr)

    moved_vias = []
    for via in board.get_vias():
        vnet = via.net.name if via.net else ""
        vx, vy = to_mm(via.position.x), to_mm(via.position.y)
        if _touches_pad(vx, vy, vnet):
            via.position = Vector2.from_xy_mm(vx + actual_dx, vy + actual_dy)
            moved_vias.append(via)

    fp.position = Vector2.from_xy_mm(cur_x + actual_dx, cur_y + actual_dy)

    items_to_update: list[Any] = [fp] + moved_tracks + moved_vias
    with live_commit(board, f"KiCad Pilot: move {reference} with {len(moved_tracks)} connected tracks"):
        board.update_items(items_to_update)

    return json.dumps(
        {
            "status": "ok",
            "footprint": fp_to_dict(fp, board),
            "delta_mm": [round(actual_dx, 3), round(actual_dy, 3)],
            "tracks_rubberbanded": len(moved_tracks),
            "vias_shifted": len(moved_vias),
            "undoable": True,
        },
        separators=(",", ":"),
    )


def place_near_pin(
    target_ref: str,
    anchor_ref: str,
    pin_or_net: str = "",
    gap_mm: float = 1.2,
    side: str = "auto",
) -> str:
    """Place a passive/component right next to a specific pin or net on an anchor IC with auto pin-facing rotation.

    Inspired by pcb_spatial_dsl.py's PLACE_NEAR_PIN: finds the matching pin on anchor_ref,
    places target_ref cleanly outside the anchor's edge at gap_mm, and rotates target_ref
    so its shared-net pad faces the anchor pin directly.

    Args:
        target_ref: Component to place (e.g. 'C12').
        anchor_ref: Anchor IC reference (e.g. 'U3').
        pin_or_net: Optional pad number (e.g. '2') or net substring (e.g. '3V3'). If omitted, auto-matches shared non-GND net.
        gap_mm: Clearance gap in mm from anchor edge to target center (default 1.2 mm).
        side: 'auto' (nearest edge to the target pin), 'top', 'bottom', 'left', or 'right'.
    """
    _, board = connect()
    by_ref = fp_by_ref(board)
    anchor = by_ref.get(anchor_ref)
    target = by_ref.get(target_ref)
    if anchor is None or target is None:
        return json.dumps({"status": "error", "error": f"Missing anchor ({anchor_ref}) or target ({target_ref})."})

    target_nets = {
        p.net.name for p in (target.definition.pads if target.definition else []) if p.net and p.net.name
    }
    anchor_pads = list(anchor.definition.pads) if anchor.definition else []

    chosen_pad = None
    q = pin_or_net.strip().lower()
    if q:
        for p in anchor_pads:
            pnet = (p.net.name if p.net else "").lower()
            if p.number.lower() == q or q in pnet:
                chosen_pad = p
                break
    if chosen_pad is None:
        # Auto-match shared non-GND net first, then any shared net
        for p in anchor_pads:
            pnet = p.net.name if p.net else ""
            if pnet and pnet in target_nets and "gnd" not in pnet.lower():
                chosen_pad = p
                break
    if chosen_pad is None:
        for p in anchor_pads:
            pnet = p.net.name if p.net else ""
            if pnet and pnet in target_nets:
                chosen_pad = p
                break

    ax, ay = to_mm(anchor.position.x), to_mm(anchor.position.y)
    abb = board.get_item_bounding_box(anchor)
    aw = to_mm(abb.size.x) if abb else 4.0
    ah = to_mm(abb.size.y) if abb else 4.0
    tbb = board.get_item_bounding_box(target)
    tw = to_mm(tbb.size.x) if tbb else 1.6
    th = to_mm(tbb.size.y) if tbb else 0.8

    px = to_mm(chosen_pad.position.x) if chosen_pad else ax
    py = to_mm(chosen_pad.position.y) if chosen_pad else ay

    side_l = side.strip().lower()
    if side_l == "auto":
        dx = px - ax
        dy = py - ay
        if abs(dx) >= abs(dy):
            side_l = "right" if dx >= 0 else "left"
        else:
            side_l = "bottom" if dy >= 0 else "top"

    half_span = max(tw, th) / 2.0
    if side_l == "top":
        tx, ty = px, ay - (ah / 2.0) - gap_mm - half_span
        desired_angle = 90.0
    elif side_l == "bottom":
        tx, ty = px, ay + (ah / 2.0) + gap_mm + half_span
        desired_angle = 270.0
    elif side_l == "left":
        tx, ty = ax - (aw / 2.0) - gap_mm - half_span, py
        desired_angle = 0.0
    else:
        tx, ty = ax + (aw / 2.0) + gap_mm + half_span, py
        desired_angle = 180.0

    # Geometrically pick the exact cardinal rotation (0/90/180/270 deg) that minimizes Euclidean
    # distance between the target's shared-net pad(s) and the anchor pin (px, py) using real pad offsets.
    shared_net = chosen_pad.net.name if (chosen_pad and chosen_pad.net) else ""
    if shared_net and target.definition and target.definition.pads:
        cur_tx, cur_ty = to_mm(target.position.x), to_mm(target.position.y)
        cur_deg = float(target.orientation.degrees)
        matching_offsets = [
            (to_mm(p.position.x) - cur_tx, to_mm(p.position.y) - cur_ty)
            for p in target.definition.pads
            if p.net and p.net.name == shared_net
        ]
        if matching_offsets:
            # Prefer horizontal (0/180) on left/right and vertical (90/270) on top/bottom on exact ties
            preferred_axes = (0.0, 180.0) if side_l in ("left", "right") else (90.0, 270.0)
            best_deg = desired_angle
            best_score = float("inf")
            for cand_deg in (0.0, 90.0, 180.0, 270.0):
                delta = cand_deg - cur_deg
                d_sum = sum(
                    math.hypot(tx + _rotate_offset_kicad(ox, oy, delta)[0] - px,
                               ty + _rotate_offset_kicad(ox, oy, delta)[1] - py)
                    for ox, oy in matching_offsets
                ) / len(matching_offsets)
                axis_tie = 0.0 if (cand_deg % 360.0) in preferred_axes else 0.02
                score = d_sum + axis_tie
                if score < best_score:
                    best_score = score
                    best_deg = cand_deg
            desired_angle = best_deg

    target.position = Vector2.from_xy_mm(tx, ty)
    target.orientation = Angle.from_degrees(desired_angle)

    with live_commit(board, f"KiCad Pilot: place {target_ref} near {anchor_ref} ({side_l})"):
        board.update_items([target])

    return json.dumps(
        {
            "status": "ok",
            "target": fp_to_dict(target, board),
            "anchor": anchor_ref,
            "matched_pad": chosen_pad.number if chosen_pad else None,
            "matched_net": shared_net or None,
            "side": side_l,
            "undoable": True,
        },
        separators=(",", ":"),
    )


def _get_board_edge_bbox(board) -> tuple[float, float, float, float] | None:
    """Return (min_x, min_y, max_x, max_y) in mm of Edge.Cuts board outline, or None if unavailable."""
    xs: list[float] = []
    ys: list[float] = []
    try:
        for sh in board.get_shapes():
            if board.get_layer_name(sh.layer) != "Edge.Cuts":
                continue
            bb = board.get_item_bounding_box(sh)
            if bb:
                x0, y0 = to_mm(bb.pos.x), to_mm(bb.pos.y)
                xs.extend([x0, x0 + to_mm(bb.size.x)])
                ys.extend([y0, y0 + to_mm(bb.size.y)])
    except Exception:
        pass
    if len(xs) >= 2 and len(ys) >= 2:
        return (min(xs), min(ys), max(xs), max(ys))
    return None


def _fp_bbox_mm(board, fp) -> tuple[float, float, float, float]:
    """Return physical footprint bbox (x0, y0, x1, y1) in mm.

    Clamps wildly oversized KiCad item bounding boxes (e.g. RF modules like ESP32-WROOM whose
    separate antenna keepout/silkscreen wings inflate get_item_bounding_box >6 mm past the
    actual pads) so adjacent empty board space is not falsely blocked. Keepout zones are
    handled separately via board.get_zones().
    """
    bb = board.get_item_bounding_box(fp)
    item_bb = None
    if bb:
        x0, y0 = to_mm(bb.pos.x), to_mm(bb.pos.y)
        item_bb = (x0, y0, x0 + to_mm(bb.size.x), y0 + to_mm(bb.size.y))

    pad_bb = None
    try:
        if fp.definition and fp.definition.pads:
            px0s, py0s, px1s, py1s = [], [], [], []
            for p in fp.definition.pads:
                px, py = to_mm(p.position.x), to_mm(p.position.y)
                try:
                    sz = p.padstack.copper_layers[0].size
                    rx, ry = to_mm(sz.x) * 0.5, to_mm(sz.y) * 0.5
                except Exception:
                    rx, ry = 0.6, 0.6
                px0s.append(px - max(rx, 0.3))
                py0s.append(py - max(ry, 0.3))
                px1s.append(px + max(rx, 0.3))
                py1s.append(py + max(ry, 0.3))
            pad_bb = (min(px0s), min(py0s), max(px1s), max(py1s))
    except Exception:
        pad_bb = None

    if item_bb and pad_bb:
        # Clamp any side where item_bb overhangs actual pads by > 6.0 mm (e.g. RF module keepout wing or far ref text)
        # Castellated RF modules (e.g. ESP32-WROOM) have pads flush with the physical PCB edge, so 0.6 mm is accurate.
        overhang_limit = 6.0
        body_pad = 0.6
        cx0 = max(item_bb[0], pad_bb[0] - body_pad) if (pad_bb[0] - item_bb[0]) > overhang_limit else item_bb[0]
        cy0 = max(item_bb[1], pad_bb[1] - body_pad) if (pad_bb[1] - item_bb[1]) > overhang_limit else item_bb[1]
        cx1 = min(item_bb[2], pad_bb[2] + body_pad) if (item_bb[2] - pad_bb[2]) > overhang_limit else item_bb[2]
        cy1 = min(item_bb[3], pad_bb[3] + body_pad) if (item_bb[3] - pad_bb[3]) > overhang_limit else item_bb[3]
        return (cx0, cy0, cx1, cy1)
    if item_bb:
        return item_bb
    if pad_bb:
        return (pad_bb[0] - 0.8, pad_bb[1] - 0.8, pad_bb[2] + 0.8, pad_bb[3] + 0.8)
    cx, cy = to_mm(fp.position.x), to_mm(fp.position.y)
    return (cx - 1.5, cy - 1.5, cx + 1.5, cy + 1.5)


def _seg_seg_dist(
    ax1: float, ay1: float, ax2: float, ay2: float,
    bx1: float, by1: float, bx2: float, by2: float,
) -> float:
    """Exact Euclidean distance between two 2D line segments A and B (0.0 if intersecting)."""
    import math

    def _orient(px: float, py: float, qx: float, qy: float, rx: float, ry: float) -> float:
        return (qx - px) * (ry - py) - (qy - py) * (rx - px)

    def _on_seg(px: float, py: float, qx: float, qy: float, rx: float, ry: float) -> bool:
        return (
            min(px, rx) - 1e-9 <= qx <= max(px, rx) + 1e-9
            and min(py, ry) - 1e-9 <= qy <= max(py, ry) + 1e-9
        )

    o1 = _orient(ax1, ay1, ax2, ay2, bx1, by1)
    o2 = _orient(ax1, ay1, ax2, ay2, bx2, by2)
    o3 = _orient(bx1, by1, bx2, by2, ax1, ay1)
    o4 = _orient(bx1, by1, bx2, by2, ax2, ay2)

    if ((o1 > 0) != (o2 > 0)) and ((o3 > 0) != (o4 > 0)):
        return 0.0
    if abs(o1) < 1e-9 and _on_seg(ax1, ay1, bx1, by1, ax2, ay2):
        return 0.0
    if abs(o2) < 1e-9 and _on_seg(ax1, ay1, bx2, by2, ax2, ay2):
        return 0.0
    if abs(o3) < 1e-9 and _on_seg(bx1, by1, ax1, ay1, bx2, by2):
        return 0.0
    if abs(o4) < 1e-9 and _on_seg(bx1, by1, ax2, ay2, bx2, by2):
        return 0.0

    def _pt_seg(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        if l2 < 1e-9:
            return math.hypot(px - x1, py - y1)
        t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
        return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))

    return min(
        _pt_seg(ax1, ay1, bx1, by1, bx2, by2),
        _pt_seg(ax2, ay2, bx1, by1, bx2, by2),
        _pt_seg(bx1, by1, ax1, ay1, ax2, ay2),
        _pt_seg(bx2, by2, ax1, ay1, ax2, ay2),
    )


def replicate_channel(
    source_refs: list[str],
    target_refs: list[str],
    anchor_offset_mm: list[float] | None = None,
    copy_routing: bool = True,
    reroute: bool = True,
) -> str:
    """Replicate BOTH relative placement/rotations AND exact internal channel copper (tracks, widths, F.Cu/B.Cu layers, vias)
    from a template channel onto another identical channel (1-to-1 ordered), then connect any remaining airwires & verify DRC.

    For example, replicate PUMP_4 driver parts ['J6', 'Q4', 'R10', 'D8'] onto PUMP_2 ['J4', 'Q2', 'R8', 'D6'].
    Uses the first footprint in target_refs as the anchor unless anchor_offset_mm is provided.

    Features:
    - Multi-pin-first net mapping with automatic 180° flip for pin-swapped symmetric 2-pin passives (R/C/L/FB).
    - Homologous host-IC offset inference (e.g. U_CAN2 - U_CAN1) + layer-aware ratsnest-guided auto-stacking.
    - Pad-anchored graph extraction (iterative leaf peeling) so ONLY internal channel copper & pad-embedded thermal
      via arrays are cloned (including intra-channel SMD-to-PTH GND straps), never external feeder tails.
    - Pre-commit foreign-copper collision guard on cloned tracks/vias and obstacle-checked power taps.
    - Precise clearance-only GND via removal (never wipes unrelated corridor vias) and Edge.Cuts-clipped GND stitching.

    Args:
        source_refs: Ordered list of template channel references (anchor first).
        target_refs: Ordered list of target channel references matching source_refs 1-to-1.
        anchor_offset_mm: Optional [dx_mm, dy_mm] shift from source_refs[0]; if omitted, auto-infers or uses target_refs[0].
        copy_routing: If True (default), clones the source channel's exact internal tracks, widths, layers, and pad vias.
        reroute: If True (default), taps power rails cleanly, routes remaining target airwires, refills zones, and checks DRC.
    """
    if len(source_refs) != len(target_refs) or len(source_refs) < 2:
        return json.dumps({"status": "error", "error": "source_refs and target_refs must have the same length (>= 2)."})

    import math
    import re
    from kipy.board_types import Track, Via, ViaType
    from kipy.util.units import from_mm
    from tools.autoroute import _diagnose_unrouted_endpoints, autoroute_diff_pairs, autoroute_nets, get_unrouted_nets
    from tools.codesign import _auto_stitch_isolated_gnd_pads, _prune_dangling_track_stubs
    from tools.design_rules import auto_drc_enabled, compute_drc_delta, load_project_rules_dict, snapshot_drc_signatures
    from tools.ipc_client import resolve_layer, resolve_net

    _POWER_NET_RE = re.compile(
        r"^(\+?3\.?3v|\+?5v|\+?12v|\+?24v|\+?batt|vcc|vdd|vbat|vbus|vin|vout|gnd.*|agnd|dgnd|pgnd|vss)$",
        re.IGNORECASE,
    )
    _SYMMETRIC_2PIN_RE = re.compile(r"^(R|C|L|FB|RN)\d*", re.IGNORECASE)
    _DIFF_PAIR_BASE_RE = re.compile(
        r"(usb|can|rs485|lvds|eth|mdio|rgmii|mipi|hdmi|pcie|sata|sgmii|diff|clk|tx|rx|dp$|dn$)",
        re.IGNORECASE,
    )

    def _detect_diff_pairs(net_names: set[str], all_board_nets: set[str]) -> tuple[list[tuple[str, str]], set[str]]:
        """Detect TRUE high-speed differential pairs (USB, CAN, LVDS, etc.) — never pump/sensor rails like Dosing_PH+/-!"""
        pairs: list[tuple[str, str]] = []
        used: set[str] = set()
        for n in sorted(net_names):
            if n in used:
                continue
            for pos_s, neg_s in (("+", "-"), ("_P", "_N"), ("_DP", "_DN")):
                if n.endswith(pos_s) and len(n) > len(pos_s):
                    base = n[: -len(pos_s)]
                    mate = base + neg_s
                    if mate in all_board_nets and _DIFF_PAIR_BASE_RE.search(base):
                        pairs.append((n, mate))
                        used.update((n, mate))
                        break
                elif n.endswith(neg_s) and len(n) > len(neg_s):
                    base = n[: -len(neg_s)]
                    mate = base + pos_s
                    if mate in all_board_nets and _DIFF_PAIR_BASE_RE.search(base):
                        pairs.append((mate, n))
                        used.update((mate, n))
                        break
        return pairs, used

    def _pt_seg_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        if l2 < 1e-9:
            return math.hypot(px - x1, py - y1)
        t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
        return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))

    def _pad_meta(fp, default_layer: int) -> list[tuple[float, float, float, str, bool, int, str]]:
        """Return [(px, py, rad_mm, net_name, is_pth, layer_id, pad_num), ...] for a footprint."""
        out: list[tuple[float, float, float, str, bool, int, str]] = []
        if not fp or not fp.definition:
            return out
        fp_layer = int(fp.layer) if hasattr(fp, "layer") else default_layer
        for p in fp.definition.pads:
            pn = p.net.name if p.net and p.net.name else ""
            try:
                sz = p.padstack.copper_layers[0].size
                rad = max(to_mm(sz.x), to_mm(sz.y)) * 0.5
            except Exception:
                rad = 0.65
            is_pth = False
            try:
                pt_s = str(p.pad_type or "").upper()
                is_pth = (
                    ("PTH" in pt_s)
                    or ("NPTH" in pt_s)
                    or (getattr(p.padstack, "drill", None) is not None and to_mm(p.padstack.drill.diameter.x) > 0.05)
                )
            except Exception:
                is_pth = False
            out.append((to_mm(p.position.x), to_mm(p.position.y), max(rad, 0.35), pn, is_pth, fp_layer, str(p.number)))
        return out

    _, board = connect()
    by_ref = fp_by_ref(board)
    missing = [r for r in source_refs + target_refs if r not in by_ref]
    if missing:
        return json.dumps({"status": "error", "error": "Missing footprints", "missing": missing})

    f_cu_layer = resolve_layer(board, "F.Cu")
    proj_rules = load_project_rules_dict(board)
    min_w = max(0.2, float(proj_rules["rules"]["min_track_width_mm"]))
    min_clr = max(0.2, float(proj_rules["rules"]["min_clearance_mm"]))
    min_vs = max(0.6, float(proj_rules["rules"]["min_via_diameter_mm"]))
    min_vd = max(0.3, float(proj_rules["rules"]["min_via_drill_mm"]))

    before_drc = snapshot_drc_signatures(board) if (reroute and auto_drc_enabled()) else None

    src_anchor = by_ref[source_refs[0]]
    dst_anchor = by_ref[target_refs[0]]
    sax, say = to_mm(src_anchor.position.x), to_mm(src_anchor.position.y)
    board_bbox = _get_board_edge_bbox(board)

    # Guard: never blindly clone a template channel when one of its OWN source footprints sits outside Edge.Cuts!
    if board_bbox is not None:
        bx0_g, by0_g, bx1_g, by1_g = board_bbox
        offboard_src = []
        for sref in source_refs:
            sfp = by_ref[sref]
            sx_m, sy_m = to_mm(sfp.position.x), to_mm(sfp.position.y)
            if not (bx0_g - 0.5 <= sx_m <= bx1_g + 0.5 and by0_g - 0.5 <= sy_m <= by1_g + 0.5):
                offboard_src.append({"ref": sref, "pos_mm": [round(sx_m, 2), round(sy_m, 2)]})
        if offboard_src:
            bad_names = [o["ref"] for o in offboard_src]
            return json.dumps(
                {
                    "status": "error",
                    "error": (
                        f"Template source footprint(s) {bad_names} are currently sitting outside Edge.Cuts! "
                        f"Replicating them would clone off-board offsets across every target channel. "
                        f"Place {bad_names} onto the board next to the template channel first (e.g. via "
                        f"`place_near_pin` or `move_footprints`), or omit them from `source_refs`/`target_refs`."
                    ),
                    "offboard_source_refs": offboard_src,
                    "board_edge_bbox_mm": [round(v, 2) for v in board_bbox],
                },
                separators=(",", ":"),
            )

    # 1) Build pin-swap-safe 1-to-1 net map (multi-pin anchors first, then symmetric 2-pin passives!)
    src_to_dst_net: dict[str, str] = {}
    pin_swapped_refs: set[str] = set()
    src_pad_info: list[tuple[float, float, float, str, bool, int, str]] = []
    target_channel_nets: set[str] = set()
    src_set = set(source_refs)
    tgt_set = set(target_refs)

    multi_pairs: list[tuple[str, str]] = []
    sym2_pairs: list[tuple[str, str]] = []
    for sref, tref in zip(source_refs, target_refs):
        sfp = by_ref[sref]
        spads = {str(p.number): p for p in (sfp.definition.pads if sfp.definition else [])}
        if len(spads) == 2 and _SYMMETRIC_2PIN_RE.match(sref):
            sym2_pairs.append((sref, tref))
        else:
            multi_pairs.append((sref, tref))

    for sref, tref in multi_pairs:
        sfp, tfp = by_ref[sref], by_ref[tref]
        spads = {str(p.number): p for p in (sfp.definition.pads if sfp.definition else [])}
        tpads = {str(p.number): p for p in (tfp.definition.pads if tfp.definition else [])}
        for pnum, sp in spads.items():
            sn = sp.net.name if sp.net and sp.net.name else ""
            tp = tpads.get(pnum)
            tn = tp.net.name if tp and tp.net and tp.net.name else ""
            if sn and tn and sn not in src_to_dst_net:
                src_to_dst_net[sn] = tn
            if tn and tn.upper() != "GND":
                target_channel_nets.add(tn)

    # Reconcile 2-pin symmetric passives (R, C, L, FB): detect swapped schematic pins & auto-flip 180°!
    for sref, tref in sym2_pairs:
        sfp, tfp = by_ref[sref], by_ref[tref]
        spads = {str(p.number): p for p in (sfp.definition.pads if sfp.definition else [])}
        tpads = {str(p.number): p for p in (tfp.definition.pads if tfp.definition else [])}
        pnums = sorted(spads.keys())
        if len(pnums) == 2 and all(pn in tpads for pn in pnums):
            sn1 = spads[pnums[0]].net.name if spads[pnums[0]].net and spads[pnums[0]].net.name else ""
            sn2 = spads[pnums[1]].net.name if spads[pnums[1]].net and spads[pnums[1]].net.name else ""
            tn1 = tpads[pnums[0]].net.name if tpads[pnums[0]].net and tpads[pnums[0]].net.name else ""
            tn2 = tpads[pnums[1]].net.name if tpads[pnums[1]].net and tpads[pnums[1]].net.name else ""

            def _pair_score(pairs_list: list[tuple[str, str]]) -> int:
                sc = 0
                for s_n, t_n in pairs_list:
                    if not s_n or not t_n:
                        continue
                    if s_n in src_to_dst_net:
                        sc += 3 if src_to_dst_net[s_n] == t_n else -5
                    elif s_n == t_n:
                        sc += 2
                return sc

            sc_straight = _pair_score([(sn1, tn1), (sn2, tn2)])
            sc_swapped = _pair_score([(sn1, tn2), (sn2, tn1)])
            if sc_swapped > sc_straight and (sn1 != sn2 or tn1 != tn2):
                pin_swapped_refs.add(tref)
                chosen_pairs = [(sn1, tn2), (sn2, tn1)]
            else:
                chosen_pairs = [(sn1, tn1), (sn2, tn2)]
            for s_n, t_n in chosen_pairs:
                if s_n and t_n and s_n not in src_to_dst_net:
                    src_to_dst_net[s_n] = t_n
                if t_n and t_n.upper() != "GND":
                    target_channel_nets.add(t_n)
        else:
            for pnum, sp in spads.items():
                sn = sp.net.name if sp.net and sp.net.name else ""
                tp = tpads.get(pnum)
                tn = tp.net.name if tp and tp.net and tp.net.name else ""
                if sn and tn and sn not in src_to_dst_net:
                    src_to_dst_net[sn] = tn
                if tn and tn.upper() != "GND":
                    target_channel_nets.add(tn)

    for sref in source_refs:
        src_pad_info.extend(_pad_meta(by_ref[sref], f_cu_layer))
    src_pad_pts = [(p[0], p[1]) for p in src_pad_info]

    # Collect non-source / non-target on-board pads by net for host-IC matching & graph classification
    other_pads_by_net: dict[str, list[tuple[float, float, str]]] = {}
    for r, fp in by_ref.items():
        if r in src_set or r in tgt_set:
            continue
        fx, fy = to_mm(fp.position.x), to_mm(fp.position.y)
        if board_bbox is not None and not (
            board_bbox[0] - 0.5 <= fx <= board_bbox[2] + 0.5 and board_bbox[1] - 0.5 <= fy <= board_bbox[3] + 0.5
        ):
            continue
        if fp.definition:
            for p in fp.definition.pads:
                pn = p.net.name if p.net and p.net.name else ""
                if pn:
                    other_pads_by_net.setdefault(pn, []).append((to_mm(p.position.x), to_mm(p.position.y), r))

    # 2) Compute target anchor position: explicit anchor_offset_mm -> homologous host-IC -> layer-aware auto-stack
    auto_placed_anchor = False
    auto_place_method: str | None = None
    if anchor_offset_mm and len(anchor_offset_mm) == 2:
        dax, day = sax + float(anchor_offset_mm[0]), say + float(anchor_offset_mm[1])
    else:
        cur_dx, cur_dy = to_mm(dst_anchor.position.x), to_mm(dst_anchor.position.y)
        is_offboard = (
            board_bbox is not None
            and not (board_bbox[0] <= cur_dx <= board_bbox[2] and board_bbox[1] <= cur_dy <= board_bbox[3])
        )
        if is_offboard and board_bbox is not None:
            bx0, by0, bx1, by1 = board_bbox
            src_boxes = [_fp_bbox_mm(board, by_ref[r]) for r in source_refs]
            src_sides = [_fp_copper_sides(board, by_ref[r]) for r in source_refs]
            scx0, scy0 = min(b[0] for b in src_boxes), min(b[1] for b in src_boxes)
            scx1, scy1 = max(b[2] for b in src_boxes), max(b[3] for b in src_boxes)
            ch_w, ch_h = (scx1 - scx0), (scy1 - scy0)
            # Compute tightest interlocking Y & X pitches across source footprint pairs that strictly overlap orthogonally
            # (e.g. HydroPCB J6 [154.8..161.6] vs Q4/R10 [161.57..165.02] do not truly overlap in X -> pitch ~8.85 mm!)
            min_dy = 0.0
            min_dx = 0.0
            stack_gap = 0.40
            for i_s, a_b in enumerate(src_boxes):
                for j_s, b_b in enumerate(src_boxes):
                    if not (src_sides[i_s] & src_sides[j_s]):
                        continue
                    x_ov = min(a_b[2], b_b[2]) - max(a_b[0], b_b[0])
                    y_ov = min(a_b[3], b_b[3]) - max(a_b[1], b_b[1])
                    if x_ov > 0.15:
                        min_dy = max(min_dy, (a_b[3] - b_b[1]) + stack_gap, (b_b[3] - a_b[1]) + stack_gap)
                    if y_ov > 0.15:
                        min_dx = max(min_dx, (a_b[2] - b_b[0]) + stack_gap, (b_b[2] - a_b[0]) + stack_gap)
            step_y = round(max(min_dy, 2.0), 2) if min_dy > 0.0 else round(ch_h + 0.8, 2)
            step_x = round(max(min_dx, 2.0), 2) if min_dx > 0.0 else round(ch_w + 0.8, 2)
            ignore_set = set(target_refs)
            obs_boxes_layered: list[tuple[float, float, float, float, set[str]]] = []
            for r, fp in by_ref.items():
                if r in ignore_set:
                    continue
                if bx0 <= to_mm(fp.position.x) <= bx1 and by0 <= to_mm(fp.position.y) <= by1:
                    bb = _fp_bbox_mm(board, fp)
                    obs_boxes_layered.append((bb[0], bb[1], bb[2], bb[3], _fp_copper_sides(board, fp)))
            for z in board.get_zones():
                try:
                    if z.net is None or not z.net.name:
                        zbb = board.get_item_bounding_box(z)
                        if zbb:
                            zx0, zy0 = to_mm(zbb.pos.x), to_mm(zbb.pos.y)
                            z_sides = set()
                            for lid in getattr(z, "layers", []) or []:
                                ln = board.get_layer_name(int(lid))
                                if ln in ("F.Cu", "B.Cu"):
                                    z_sides.add(ln)
                            obs_boxes_layered.append(
                                (zx0, zy0, zx0 + to_mm(zbb.size.x), zy0 + to_mm(zbb.size.y), z_sides or {"F.Cu", "B.Cu"})
                            )
                except Exception:
                    pass

            chosen_off: tuple[float, float] | None = None
            margin = 1.5
            min_x_lim = min(bx0 + margin, scx0 - 0.05)
            max_x_lim = max(bx1 - margin, scx1 + 0.05)
            min_y_lim = min(by0 + margin, scy0 - 0.05)
            max_y_lim = max(by1 - margin, scy1 + 0.05)

            def _fits(ox: float, oy: float) -> bool:
                nx0, ny0, nx1, ny1 = scx0 + ox, scy0 + oy, scx1 + ox, scy1 + oy
                if nx0 < min_x_lim or ny0 < min_y_lim or nx1 > max_x_lim or ny1 > max_y_lim:
                    return False
                for sb, ss in zip(src_boxes, src_sides):
                    tx0_f, ty0_f, tx1_f, ty1_f = sb[0] + ox - 0.08, sb[1] + oy - 0.08, sb[2] + ox + 0.08, sb[3] + oy + 0.08
                    for ob0, ob1, ob2, ob3, osides in obs_boxes_layered:
                        if not (ss & osides):
                            continue
                        if min(tx1_f, ob2) - max(tx0_f, ob0) > 0.15 and min(ty1_f, ob3) - max(ty0_f, ob1) > 0.15:
                            return False
                return True

            # Step A: Homologous host-IC offset inference (e.g. Y1->U_CAN1 vs Y2->U_CAN2)!
            src_host_refs: set[str] = set()
            dst_host_refs: set[str] = set()
            for sn, dn in src_to_dst_net.items():
                if _POWER_NET_RE.match(sn) or sn == dn:
                    continue
                for _, _, r_h in other_pads_by_net.get(sn, []):
                    src_host_refs.add(r_h)
                for _, _, r_h in other_pads_by_net.get(dn, []):
                    dst_host_refs.add(r_h)
            if len(src_host_refs) == 1 and len(dst_host_refs) == 1:
                sh_r = next(iter(src_host_refs))
                dh_r = next(iter(dst_host_refs))
                if sh_r != dh_r and sh_r in by_ref and dh_r in by_ref:
                    sh_fp, dh_fp = by_ref[sh_r], by_ref[dh_r]
                    sh_n = len(sh_fp.definition.pads) if sh_fp.definition else 0
                    dh_n = len(dh_fp.definition.pads) if dh_fp.definition else 0
                    rot_diff = abs(((sh_fp.orientation.degrees - dh_fp.orientation.degrees + 180.0) % 360.0) - 180.0)
                    if sh_n >= 4 and sh_n == dh_n and rot_diff < 1.5:
                        hdx = round(to_mm(dh_fp.position.x) - to_mm(sh_fp.position.x), 3)
                        hdy = round(to_mm(dh_fp.position.y) - to_mm(sh_fp.position.y), 3)
                        if _fits(hdx, hdy):
                            chosen_off = (hdx, hdy)
                            auto_place_method = f"homologous_host_ic:{sh_r}->{dh_r}"

            # Step B: Layer-aware ratsnest-guided adjacent stacking fallback
            if chosen_off is None:
                # Compute ratsnest gravity of non-power target nets to prefer stacking toward connected ICs/headers
                grav_pts: list[tuple[float, float]] = []
                for tn in target_channel_nets:
                    if _POWER_NET_RE.match(tn):
                        continue
                    for gx, gy, _ in other_pads_by_net.get(tn, []):
                        grav_pts.append((gx, gy))
                gx_avg = sum(p[0] for p in grav_pts) / len(grav_pts) if grav_pts else sax
                gy_avg = sum(p[1] for p in grav_pts) / len(grav_pts) if grav_pts else say

                cands: list[tuple[float, float, float]] = []
                for k in range(1, 8):
                    for ox, oy in ((0.0, -k * step_y), (0.0, k * step_y), (k * step_x, 0.0), (-k * step_x, 0.0)):
                        if _fits(ox, oy):
                            # Prefer nearest slot k, breaking ties toward ratsnest gravity center
                            dist_g = math.hypot((sax + ox) - gx_avg, (say + oy) - gy_avg)
                            cands.append((k * 100.0 + dist_g, ox, oy))
                if cands:
                    cands.sort(key=lambda t: t[0])
                    chosen_off = (cands[0][1], cands[0][2])
                    auto_place_method = "adjacent_stack"

            if chosen_off is None:
                max_span_y = max(by1 - by0, 40.0)
                start_scan = max(2.0, step_y - 0.2)
                for dist in [round(start_scan + i * 1.0, 2) for i in range(int(max_span_y / 1.0) + 1)]:
                    for oy in (-dist, dist):
                        if _fits(0.0, oy):
                            chosen_off = (0.0, oy)
                            auto_place_method = "fine_vertical_scan"
                            break
                    if chosen_off is not None:
                        break

            if chosen_off is not None:
                dax, day = sax + chosen_off[0], say + chosen_off[1]
                auto_placed_anchor = True
            else:
                return json.dumps(
                    {
                        "status": "error",
                        "error": (
                            f"Target channel {target_refs} is outside Edge.Cuts and no collision-free "
                            f"stacked slot was found inside the board outline. Refusing to replicate/route off-board. "
                            f"Pass an explicit `anchor_offset_mm=[dx, dy]` or free up space inside Edge.Cuts."
                        ),
                        "board_edge_bbox_mm": [round(v, 2) for v in board_bbox],
                        "source_channel_size_mm": [round(ch_w, 2), round(ch_h, 2)],
                    },
                    separators=(",", ":"),
                )
        else:
            dax, day = cur_dx, cur_dy
    shift_x, shift_y = dax - sax, day - say

    # 3) Pad-anchored graph extraction of template channel copper (tracks + vias)
    #    - Case 1 (channel-private net): clone 100% of tracks & vias on that net.
    #    - Case 2 (pad-embedded vias on any mapped net): clone vias sitting inside a source pad (e.g. 5x5 MOSFET drain vias).
    #    - Case 3 (shared/external net, INCLUDING GND): build graph inside tight source hull, split at source pads,
    #      and iteratively peel degree-1 vertices NOT on a source pad -> keeps ONLY intra-channel pad-to-pad copper!
    sx0_hull = min(p[0] for p in src_pad_pts) - 2.0
    sx1_hull = max(p[0] for p in src_pad_pts) + 2.0
    sy0_hull = min(p[1] for p in src_pad_pts) - 2.0
    sy1_hull = max(p[1] for p in src_pad_pts) + 2.0

    src_pads_by_net: dict[str, list[tuple[float, float, float, bool, int]]] = {}
    for px, py, prad, pnet, is_pth, plyr, _ in src_pad_info:
        if pnet:
            src_pads_by_net.setdefault(pnet, []).append((px, py, prad, is_pth, plyr))

    src_private_nets: set[str] = {
        sn for sn in src_to_dst_net
        if not _POWER_NET_RE.match(sn) and not other_pads_by_net.get(sn)
    }
    target_private_nets: set[str] = {src_to_dst_net[sn] for sn in src_private_nets}

    template_tracks: list[tuple[str, int, float, float, float, float, float]] = []
    template_vias: list[tuple[str, float, float, float, float]] = []
    template_width_by_dst_net: dict[str, float] = {}
    all_board_nets: set[str] = set()

    all_tracks_snap = list(board.get_tracks())
    all_vias_snap = list(board.get_vias())

    # Index tracks and vias per mapped source net
    segs_by_sn: dict[str, list[tuple[int, float, float, float, float, float]]] = {}
    vias_by_sn: dict[str, list[tuple[float, float, float, float]]] = {}

    for tr in all_tracks_snap:
        if not isinstance(tr, Track) or not tr.net or not tr.net.name:
            continue
        sn = tr.net.name
        all_board_nets.add(sn)
        if not copy_routing or sn not in src_to_dst_net:
            continue
        x1, y1 = to_mm(tr.start.x), to_mm(tr.start.y)
        x2, y2 = to_mm(tr.end.x), to_mm(tr.end.y)
        w = round(to_mm(tr.width), 4)
        dn = src_to_dst_net[sn]
        if any(math.hypot(x1 - px, y1 - py) < 1.5 or math.hypot(x2 - px, y2 - py) < 1.5 for px, py in src_pad_pts):
            if w > template_width_by_dst_net.get(dn, 0.0):
                template_width_by_dst_net[dn] = w
        segs_by_sn.setdefault(sn, []).append((int(tr.layer), w, x1, y1, x2, y2))

    for v in all_vias_snap:
        if not v.net or not v.net.name:
            continue
        sn = v.net.name
        all_board_nets.add(sn)
        if not copy_routing or sn not in src_to_dst_net:
            continue
        vx, vy = to_mm(v.position.x), to_mm(v.position.y)
        vias_by_sn.setdefault(sn, []).append((vx, vy, round(to_mm(v.diameter), 4), round(to_mm(v.drill_diameter), 4)))

    if copy_routing:
        for sn, dn in src_to_dst_net.items():
            sn_segs = segs_by_sn.get(sn) or []
            sn_vias = vias_by_sn.get(sn) or []
            sn_pads = src_pads_by_net.get(sn) or []
            is_pwr = bool(_POWER_NET_RE.match(sn))

            # Case 1: Channel-private net -> clone 100% of its tracks and vias!
            if sn in src_private_nets:
                for lyr, w, x1, y1, x2, y2 in sn_segs:
                    template_tracks.append((dn, lyr, w, x1, y1, x2, y2))
                    if w > template_width_by_dst_net.get(dn, 0.0):
                        template_width_by_dst_net[dn] = w
                for vx, vy, vd, vdr in sn_vias:
                    template_vias.append((dn, vx, vy, vd, vdr))
                continue

            # Case 2: Pad-embedded thermal/power via arrays inside a source_refs pad (e.g. 5x5 / 6x5 +BATT MOSFET drain vias!)
            pad_embedded_vias: set[tuple[float, float]] = set()
            for vx, vy, vd, vdr in sn_vias:
                in_src_pad = any(
                    math.hypot(vx - px, vy - py) <= (prad * 1.42 + 0.15)
                    for px, py, prad, _, _ in sn_pads
                )
                if in_src_pad and (sn.upper() != "GND" or any(prad >= 1.2 for _, _, prad, _, _ in sn_pads)):
                    template_vias.append((dn, vx, vy, vd, vdr))
                    pad_embedded_vias.add((round(vx, 3), round(vy, 3)))

            # Case 3: Shared/external net (including GND!) -> only clone strictly intra-channel pad-to-pad subgraph
            if len(sn_pads) < 2:
                # Only 1 source pad touches this external/shared net (e.g. +3.3V on R9.1, /IEC_CLK on Q1.3):
                # NO internal pad-to-pad routing exists; any track is an external feeder tail -> do NOT clone!
                continue

            # Filter candidate segments inside tight source hull (exclude >1.4mm main power bus trunks)
            hull_segs: list[tuple[int, float, float, float, float, float]] = []
            for lyr, w, x1, y1, x2, y2 in sn_segs:
                if is_pwr and w > 1.4:
                    continue
                if (
                    (sx0_hull <= x1 <= sx1_hull and sy0_hull <= y1 <= sy1_hull)
                    and (sx0_hull <= x2 <= sx1_hull and sy0_hull <= y2 <= sy1_hull)
                ):
                    hull_segs.append((lyr, w, x1, y1, x2, y2))
            if not hull_segs:
                continue

            # Split segments passing directly over a source pad so external tails clip cleanly right at the pad
            split_segs: list[tuple[int, float, float, float, float, float]] = []
            for lyr, w, x1, y1, x2, y2 in hull_segs:
                dx_s, dy_s = x2 - x1, y2 - y1
                l2 = dx_s * dx_s + dy_s * dy_s
                if l2 < 1e-6:
                    continue
                ts: list[float] = [0.0, 1.0]
                for px, py, prad, is_pth, plyr in sn_pads:
                    if not is_pth and plyr != lyr:
                        continue
                    t = ((px - x1) * dx_s + (py - y1) * dy_s) / l2
                    if 0.02 < t < 0.98:
                        qx, qy = x1 + t * dx_s, y1 + t * dy_s
                        if math.hypot(px - qx, py - qy) <= max(prad * 0.65, 0.25):
                            ts.append(t)
                ts.sort()
                for ta, tb in zip(ts, ts[1:]):
                    if tb - ta < 1e-4:
                        continue
                    ax, ay = x1 + ta * dx_s, y1 + ta * dy_s
                    bx, by = x1 + tb * dx_s, y1 + tb * dy_s
                    if math.hypot(bx - ax, by - ay) >= 0.02:
                        split_segs.append((lyr, w, ax, ay, bx, by))

            # Build node-merging graph across layers (vias inside hull bridge layers!)
            nodes: list[tuple[float, float]] = []

            def _get_node(x: float, y: float) -> int:
                for idx, (nx, ny) in enumerate(nodes):
                    if math.hypot(x - nx, y - ny) <= 0.12:
                        return idx
                nodes.append((x, y))
                return len(nodes) - 1

            # Seed source pad centers as anchor nodes
            pad_node_ids: set[int] = set()
            for px, py, _, _, _ in sn_pads:
                pad_node_ids.add(_get_node(px, py))

            # Map segments to edges (u, v, seg_tuple)
            edges: list[tuple[int, int, tuple[int, float, float, float, float, float]]] = []
            for seg in split_segs:
                lyr, w, x1, y1, x2, y2 = seg
                u = _get_node(x1, y1)
                v = _get_node(x2, y2)
                if u != v:
                    edges.append((u, v, seg))

            # Mark any node touching a source pad (within pad radius + 0.15 mm) as a protected pad anchor!
            for idx, (nx, ny) in enumerate(nodes):
                if any(math.hypot(nx - px, ny - py) <= (prad + 0.15) for px, py, prad, _, _ in sn_pads):
                    pad_node_ids.add(idx)

            # Iteratively peel degree-1 vertices NOT in pad_node_ids (strips all external tails & dangling spurs!)
            alive_edges = list(edges)
            changed = True
            while changed and alive_edges:
                changed = False
                deg: dict[int, int] = {}
                for u, v, _ in alive_edges:
                    deg[u] = deg.get(u, 0) + 1
                    deg[v] = deg.get(v, 0) + 1
                next_edges = []
                for e in alive_edges:
                    u, v, _ = e
                    if (deg[u] <= 1 and u not in pad_node_ids) or (deg[v] <= 1 and v not in pad_node_ids):
                        changed = True
                        continue
                    next_edges.append(e)
                alive_edges = next_edges

            # Keep only connected components that actually bridge >= 2 DISTINCT source pads!
            if alive_edges:
                adj: dict[int, list[int]] = {}
                for u, v, _ in alive_edges:
                    adj.setdefault(u, []).append(v)
                    adj.setdefault(v, []).append(u)
                visited: set[int] = set()
                valid_nodes: set[int] = set()
                for nid in list(adj.keys()):
                    if nid in visited:
                        continue
                    comp: set[int] = set()
                    stack = [nid]
                    while stack:
                        cur = stack.pop()
                        if cur in comp:
                            continue
                        comp.add(cur)
                        visited.add(cur)
                        stack.extend(adj.get(cur, ()))
                    # Count distinct source pads touched by this component
                    touched_pads = set()
                    for cn in comp:
                        nx, ny = nodes[cn]
                        for pidx, (px, py, prad, _, _) in enumerate(sn_pads):
                            if math.hypot(nx - px, ny - py) <= (prad + 0.18):
                                touched_pads.add(pidx)
                    if len(touched_pads) >= 2:
                        valid_nodes.update(comp)

                kept_segs: list[tuple[int, float, float, float, float, float]] = []
                for u, v, seg in alive_edges:
                    if u in valid_nodes and v in valid_nodes:
                        lyr, w, x1, y1, x2, y2 = seg
                        template_tracks.append((dn, lyr, w, x1, y1, x2, y2))
                        kept_segs.append(seg)
                        if w > template_width_by_dst_net.get(dn, 0.0):
                            template_width_by_dst_net[dn] = w

                # Also clone internal vias that bridge two kept segments on different layers!
                if kept_segs and sn.upper() != "GND":
                    for vx, vy, vd, vdr in sn_vias:
                        if (round(vx, 3), round(vy, 3)) in pad_embedded_vias:
                            continue
                        hit_layers = {
                            lyr for lyr, _, x1, y1, x2, y2 in kept_segs
                            if _pt_seg_dist(vx, vy, x1, y1, x2, y2) <= (vd * 0.5 + 0.15)
                        }
                        if len(hit_layers) >= 2:
                            template_vias.append((dn, vx, vy, vd, vdr))

    # 3.5) PRE-MOVE cleanup of standalone GND stitching vias that will collide with landed target pads or cloned copper!
    #      Deleting colliding standalone GND vias BEFORE moving footprints / committing cloned tracks prevents KiCad's
    #      live IPC from silently net-hijacking those vias into +12V / signal nets (which leaves via_dangling warnings).
    vias_removed = 0
    removed_vias_list: list[dict[str, Any]] = []
    pre_standalone_gnd_coords: list[tuple[float, float]] = []
    if copy_routing or reroute:
        pre_gnd_track_pts: list[tuple[float, float]] = []
        for tr in all_tracks_snap:
            if isinstance(tr, Track) and tr.net and tr.net.name.upper() == "GND":
                pre_gnd_track_pts.append((to_mm(tr.start.x), to_mm(tr.start.y)))
                pre_gnd_track_pts.append((to_mm(tr.end.x), to_mm(tr.end.y)))

        pred_landed_pads: list[tuple[float, float, float, str]] = [
            (px + shift_x, py + shift_y, max(prad, 0.40), src_to_dst_net.get(pnet, pnet))
            for px, py, prad, pnet, _, _, _ in src_pad_info
        ]
        pred_cloned_tracks: list[tuple[str, float, float, float, float, float]] = (
            [
                (dn, w_mm * 0.5, x1 + shift_x, y1 + shift_y, x2 + shift_x, y2 + shift_y)
                for dn, _lyr, w_mm, x1, y1, x2, y2 in template_tracks
            ]
            if copy_routing
            else []
        )
        pred_cloned_vias: list[tuple[str, float, float, float]] = (
            [
                (dn, vx + shift_x, vy + shift_y, vd * 0.5)
                for dn, vx, vy, vd, _vdr in template_vias
            ]
            if copy_routing
            else []
        )

        pre_vias_to_remove: list[Any] = []
        for v in all_vias_snap:
            vnet = v.net.name if v.net and v.net.name else ""
            if vnet.upper() != "GND":
                continue
            vx, vy = to_mm(v.position.x), to_mm(v.position.y)
            if any(math.hypot(vx - gx, vy - gy) < 0.35 for gx, gy in pre_gnd_track_pts):
                continue
            vrad = to_mm(v.diameter) * 0.5
            hit_pred_pad = any(
                pnet.upper() != "GND" and math.hypot(vx - px, vy - py) < (prad + vrad + min_clr + 0.08)
                for px, py, prad, pnet in pred_landed_pads
            )
            hit_pred_clone = any(
                dn.upper() != "GND" and _pt_seg_dist(vx, vy, cx1, cy1, cx2, cy2) < (chw + vrad + min_clr + 0.05)
                for dn, chw, cx1, cy1, cx2, cy2 in pred_cloned_tracks
            ) or any(
                dn.upper() != "GND" and math.hypot(vx - cvx, vy - cvy) < (cvr + vrad + min_clr + 0.05)
                for dn, cvx, cvy, cvr in pred_cloned_vias
            )
            if hit_pred_pad or hit_pred_clone:
                pre_vias_to_remove.append(v)
                vias_removed += 1
                removed_vias_list.append({"net": vnet, "pos_mm": [round(vx, 3), round(vy, 3)], "phase": "pre_move"})
            else:
                pre_standalone_gnd_coords.append((vx, vy))

        if pre_vias_to_remove:
            with live_commit(board, f"KiCad Pilot: pre-clear {len(pre_vias_to_remove)} colliding GND stitching via(s)"):
                board.remove_items(pre_vias_to_remove)

    # 4) Move target footprints into replicated poses (with auto-180° flip for pin-swapped 2-pin passives!)
    updated = []
    for sref, tref in zip(source_refs, target_refs):
        sfp = by_ref[sref]
        tfp = by_ref[tref]
        rel_x = to_mm(sfp.position.x) - sax
        rel_y = to_mm(sfp.position.y) - say
        tfp.position = Vector2.from_xy_mm(dax + rel_x, day + rel_y)
        base_deg = sfp.orientation.degrees
        if tref in pin_swapped_refs:
            base_deg = (base_deg + 180.0) % 360.0
        tfp.orientation = Angle.from_degrees(base_deg)
        updated.append(tfp)

    with live_commit(board, f"KiCad Pilot: replicate channel {source_refs[0]} -> {target_refs[0]}"):
        board.update_items(updated)

    # Check per-member copper pad-hull collisions against non-target on-board footprints (layer-aware!)
    # Uses tight pad hulls (not oversized silkscreen/refdes boxes) so tight neighboring resistors don't false-trigger.
    def _pad_hull_mm(fp) -> tuple[float, float, float, float]:
        if fp and fp.definition and fp.definition.pads:
            x0s, y0s, x1s, y1s = [], [], [], []
            for p in fp.definition.pads:
                px, py = to_mm(p.position.x), to_mm(p.position.y)
                try:
                    sz = p.padstack.copper_layers[0].size
                    rx, ry = to_mm(sz.x) * 0.5, to_mm(sz.y) * 0.5
                except Exception:
                    rx, ry = 0.4, 0.4
                x0s.append(px - max(rx, 0.2))
                y0s.append(py - max(ry, 0.2))
                x1s.append(px + max(rx, 0.2))
                y1s.append(py + max(ry, 0.2))
            return (min(x0s), min(y0s), max(x1s), max(y1s))
        return _fp_bbox_mm(board, fp)

    by_ref_after = fp_by_ref(board)
    member_collisions: list[dict[str, Any]] = []
    other_fp_boxes: list[tuple[str, tuple[float, float, float, float], set[str]]] = []
    for r, fp in by_ref_after.items():
        if r in tgt_set:
            continue
        fx, fy = to_mm(fp.position.x), to_mm(fp.position.y)
        if board_bbox is not None and not (board_bbox[0] <= fx <= board_bbox[2] and board_bbox[1] <= fy <= board_bbox[3]):
            continue
        other_fp_boxes.append((r, _pad_hull_mm(fp), _fp_copper_sides(board, fp)))

    for tref in target_refs:
        tfp = by_ref_after.get(tref)
        if not tfp:
            continue
        tbb = _pad_hull_mm(tfp)
        tsides = _fp_copper_sides(board, tfp)
        for oref, obb, osides in other_fp_boxes:
            if not (tsides & osides):
                continue
            ox_ov = min(tbb[2], obb[2]) - max(tbb[0], obb[0])
            oy_ov = min(tbb[3], obb[3]) - max(tbb[1], obb[1])
            if ox_ov > 0.05 and oy_ov > 0.05:
                member_collisions.append(
                    {
                        "target_ref": tref,
                        "collides_with": oref,
                        "overlap_mm": [round(ox_ov, 3), round(oy_ov, 3)],
                        "target_pos_mm": [round(to_mm(tfp.position.x), 3), round(to_mm(tfp.position.y), 3)],
                    }
                )

    vias_nudged = 0
    cloned_tracks_cnt = 0
    cloned_vias_cnt = 0
    skipped_cloned_items: list[dict[str, Any]] = []
    spliced_internal_nets: list[str] = []
    unrouted_power_pads: list[dict[str, Any]] = []
    collided_foreign_nets: set[str] = set()
    reroute_report = None
    zones_refilled = False

    if copy_routing or reroute:
        # (px, py, rad, net, is_pth, pad_layer, ref)
        new_pads: list[tuple[float, float, float, str, bool, int, str]] = []
        for r in target_refs:
            fp_a = by_ref_after.get(r)
            for px, py, prad, pn, is_pth, plyr, _ in _pad_meta(fp_a, f_cu_layer):
                new_pads.append((px, py, max(prad, 0.40), pn, is_pth, plyr, r))

        # Index all non-target on-board pads for foreign-copper collision checks
        foreign_board_pads: list[tuple[float, float, float, str, bool, int]] = []
        for r, fp in by_ref_after.items():
            if r in tgt_set:
                continue
            fx, fy = to_mm(fp.position.x), to_mm(fp.position.y)
            if board_bbox is not None and not (
                board_bbox[0] - 1.0 <= fx <= board_bbox[2] + 1.0 and board_bbox[1] - 1.0 <= fy <= board_bbox[3] + 1.0
            ):
                continue
            for px, py, prad, pn, is_pth, plyr, _ in _pad_meta(fp, f_cu_layer):
                foreign_board_pads.append((px, py, prad, pn, is_pth, plyr))

        tx0, tx1 = sx0_hull + shift_x, sx1_hull + shift_x
        ty0, ty1 = sy0_hull + shift_y, sy1_hull + shift_y

        # 5) Rip ONLY stale internal copper on target PRIVATE nets (NEVER rip global _POWER_NET_RE trunks!)
        if copy_routing and (template_tracks or template_vias):
            stale_internal: list[Any] = []
            for tr in board.get_tracks():
                if not isinstance(tr, Track) or not tr.net:
                    continue
                tn = tr.net.name
                if tn not in target_private_nets:
                    continue
                x1, y1 = to_mm(tr.start.x), to_mm(tr.start.y)
                x2, y2 = to_mm(tr.end.x), to_mm(tr.end.y)
                if tn.startswith("Net-(") or (
                    (tx0 <= x1 <= tx1 and ty0 <= y1 <= ty1) and (tx0 <= x2 <= tx1 and ty0 <= y2 <= ty1)
                ):
                    stale_internal.append(tr)
            for v in board.get_vias():
                if v.net and v.net.name in target_private_nets:
                    vx, vy = to_mm(v.position.x), to_mm(v.position.y)
                    if tx0 <= vx <= tx1 and ty0 <= vy <= ty1:
                        stale_internal.append(v)
            if stale_internal:
                with live_commit(board, f"KiCad Pilot: replace {len(stale_internal)} old channel item(s)"):
                    board.remove_items(stale_internal)

            # 6) Pre-commit foreign-copper collision guard BEFORE creating cloned tracks & vias!
            #    Also remove standalone GND stitching vias strictly colliding with landed pads or cloned copper first
            existing_tracks = [
                (
                    tr.net.name if tr.net else "",
                    int(tr.layer),
                    to_mm(tr.width) * 0.5,
                    to_mm(tr.start.x),
                    to_mm(tr.start.y),
                    to_mm(tr.end.x),
                    to_mm(tr.end.y),
                )
                for tr in board.get_tracks()
                if isinstance(tr, Track)
            ]
            # Standalone GND stitching vias colliding with target pads or cloned tracks are cleanly removed below
            # regardless of reroute=True/False so they never block cloning internal channel copper!
            gnd_track_pts_pre: list[tuple[float, float]] = []
            for tnet, _, _, x1, y1, x2, y2 in existing_tracks:
                if tnet.upper() == "GND":
                    gnd_track_pts_pre.append((x1, y1))
                    gnd_track_pts_pre.append((x2, y2))

            existing_vias = []
            for v in board.get_vias():
                vn = v.net.name if v.net else ""
                vx, vy, vr = to_mm(v.position.x), to_mm(v.position.y), to_mm(v.diameter) * 0.5
                is_standalone_gnd = (
                    vn.upper() == "GND"
                    and not any(math.hypot(vx - gx, vy - gy) < 0.35 for gx, gy in gnd_track_pts_pre)
                )
                if not is_standalone_gnd:
                    existing_vias.append((vn, vx, vy, vr))

            colliding_member_refs = {m["target_ref"] for m in member_collisions}
            colliding_member_pads = [
                (px, py, max(prad, 0.45) + 0.35)
                for px, py, prad, _, _, _, r in new_pads
                if r in colliding_member_refs
            ]

            def _seg_collides_foreign(dn: str, layer_id: int, w_mm: float, x1: float, y1: float, x2: float, y2: float) -> str | None:
                hw = w_mm * 0.5
                clr = min_clr * 0.92
                if colliding_member_pads:
                    for cpx, cpy, cr in colliding_member_pads:
                        if _pt_seg_dist(cpx, cpy, x1, y1, x2, y2) < cr:
                            return "colliding_target_member"
                for px, py, prad, pnet, is_pth, plyr in foreign_board_pads:
                    if pnet == dn:
                        continue
                    if not is_pth and plyr != layer_id:
                        continue
                    if _pt_seg_dist(px, py, x1, y1, x2, y2) < (prad + hw + clr):
                        return f"foreign_pad:{pnet}"
                for tnet, tlyr, thw, tx1, ty1, tx2, ty2 in existing_tracks:
                    if tnet == dn or tlyr != layer_id:
                        continue
                    if _seg_seg_dist(x1, y1, x2, y2, tx1, ty1, tx2, ty2) < (hw + thw + clr):
                        return f"foreign_track:{tnet}"
                for vnet, vx, vy, vr in existing_vias:
                    if vnet == dn:
                        continue
                    if _pt_seg_dist(vx, vy, x1, y1, x2, y2) < (hw + vr + clr):
                        return f"foreign_via:{vnet}"
                return None

            def _via_collides_foreign(dn: str, vx: float, vy: float, vd: float) -> str | None:
                vr = vd * 0.5
                clr = min_clr * 0.92
                if colliding_member_pads:
                    for cpx, cpy, cr in colliding_member_pads:
                        if math.hypot(vx - cpx, vy - cpy) < cr:
                            return "colliding_target_member"
                for px, py, prad, pnet, _, _ in foreign_board_pads:
                    if pnet == dn:
                        continue
                    if math.hypot(vx - px, vy - py) < (prad + vr + clr):
                        return f"foreign_pad:{pnet}"
                for tnet, _, thw, tx1, ty1, tx2, ty2 in existing_tracks:
                    if tnet == dn:
                        continue
                    if _pt_seg_dist(vx, vy, tx1, ty1, tx2, ty2) < (vr + thw + clr):
                        return f"foreign_track:{tnet}"
                for vnet, evx, evy, evr in existing_vias:
                    if vnet == dn:
                        continue
                    if math.hypot(vx - evx, vy - evy) < (vr + evr + clr):
                        return f"foreign_via:{vnet}"
                return None

            cand_tracks: list[tuple[str, int, float, float, float, float, float]] = []
            cand_vias: list[tuple[str, float, float, float, float]] = []
            skipped_nets: set[str] = set()
            for dn, layer_id, w_mm, x1, y1, x2, y2 in template_tracks:
                if resolve_net(board, dn) is None:
                    continue
                nx1, ny1 = round(x1 + shift_x, 4), round(y1 + shift_y, 4)
                nx2, ny2 = round(x2 + shift_x, 4), round(y2 + shift_y, 4)
                reason = _seg_collides_foreign(dn, layer_id, w_mm, nx1, ny1, nx2, ny2)
                if reason is not None:
                    skipped_cloned_items.append({"kind": "track", "net": dn, "reason": reason, "start_mm": [nx1, ny1], "end_mm": [nx2, ny2]})
                    skipped_nets.add(dn)
                    continue
                cand_tracks.append((dn, layer_id, w_mm, nx1, ny1, nx2, ny2))
            for dn, vx, vy, vd, vdr in template_vias:
                if resolve_net(board, dn) is None:
                    continue
                nvx, nvy = round(vx + shift_x, 4), round(vy + shift_y, 4)
                reason = _via_collides_foreign(dn, nvx, nvy, vd)
                if reason is not None:
                    skipped_cloned_items.append({"kind": "via", "net": dn, "reason": reason, "pos_mm": [nvx, nvy]})
                    skipped_nets.add(dn)
                    continue
                cand_vias.append((dn, nvx, nvy, vd, vdr))

            # Post-skip degree-1 dead-end stub pruning: if collision filtering dropped part of a net's cloned chain,
            # peel away any orphaned dead-end stub whose free endpoint isn't anchored on a target pad or committed via!
            if skipped_nets and cand_tracks:
                kept_after_prune: list[tuple[str, int, float, float, float, float, float]] = []
                by_dn_tr: dict[str, list[tuple[str, int, float, float, float, float, float]]] = {}
                for t in cand_tracks:
                    by_dn_tr.setdefault(t[0], []).append(t)
                for dn, segs_dn in by_dn_tr.items():
                    if dn not in skipped_nets:
                        kept_after_prune.extend(segs_dn)
                        continue
                    anchors = [(px, py, max(prad, 0.4) + 0.15) for px, py, prad, pn, _, _, _ in new_pads if pn == dn]
                    anchors += [(nvx, nvy, vd * 0.5 + 0.15) for vdn, nvx, nvy, vd, _ in cand_vias if vdn == dn]
                    alive = list(segs_dn)
                    changed_p = True
                    while changed_p and alive:
                        changed_p = False
                        pts_deg: list[tuple[float, float]] = []
                        for _, _, _, ax, ay, bx, by in alive:
                            pts_deg.append((ax, ay))
                            pts_deg.append((bx, by))
                        nxt = []
                        for seg in alive:
                            _, _, _, ax, ay, bx, by = seg
                            def _anchored(px0: float, py0: float) -> bool:
                                if any(math.hypot(px0 - ax0, py0 - ay0) <= ar for ax0, ay0, ar in anchors):
                                    return True
                                cnt = sum(1 for qx, qy in pts_deg if math.hypot(px0 - qx, py0 - qy) <= 0.12)
                                return cnt >= 2
                            if _anchored(ax, ay) and _anchored(bx, by):
                                nxt.append(seg)
                            else:
                                changed_p = True
                        alive = nxt
                    kept_after_prune.extend(alive)
                cand_tracks = kept_after_prune

            # 6.5) Local same-layer 45-deg obstacle-detour splice for short (<=12 mm) 2-pad channel-private nets
            #      whose cloned copper was dropped/disconnected by a local foreign obstacle (e.g. cogless NTC crossing
            #      Net-(Q9-Pad1)) or displaced by a 180-deg passive flip! Keeps internal channel copper short, 0-via,
            #      and pour-safe (dropping any orphaned half-stub left inside a large SMD pad).
            if skipped_nets or pin_swapped_refs:
                def _two_pads_connected_in_cands(
                    dn_chk: str,
                    pa: tuple[float, float, float],
                    pb: tuple[float, float, float],
                ) -> bool:
                    segs_dn = [(ax, ay, bx, by) for cdn, _, _, ax, ay, bx, by in cand_tracks if cdn == dn_chk]
                    if not segs_dn:
                        return False
                    # BFS across segment endpoints + pad anchors
                    adj_pts: list[tuple[float, float]] = [(pa[0], pa[1]), (pb[0], pb[1])]
                    edges_c: list[tuple[int, int]] = []
                    for ax, ay, bx, by in segs_dn:
                        ia = len(adj_pts)
                        adj_pts.append((ax, ay))
                        ib = len(adj_pts)
                        adj_pts.append((bx, by))
                        edges_c.append((ia, ib))
                    n_pts = len(adj_pts)
                    g_adj: dict[int, list[int]] = {i: [] for i in range(n_pts)}
                    for u_c, v_c in edges_c:
                        g_adj[u_c].append(v_c)
                        g_adj[v_c].append(u_c)
                    for i in range(2, n_pts):
                        px_i, py_i = adj_pts[i]
                        if math.hypot(px_i - pa[0], py_i - pa[1]) <= max(pa[2], 0.4) + 0.15:
                            g_adj[0].append(i)
                            g_adj[i].append(0)
                        if math.hypot(px_i - pb[0], py_i - pb[1]) <= max(pb[2], 0.4) + 0.15:
                            g_adj[1].append(i)
                            g_adj[i].append(1)
                        for j in range(i + 1, n_pts):
                            if math.hypot(px_i - adj_pts[j][0], py_i - adj_pts[j][1]) <= 0.15:
                                g_adj[i].append(j)
                                g_adj[j].append(i)
                    seen_c = {0}
                    q_c = [0]
                    while q_c:
                        cur_c = q_c.pop()
                        if cur_c == 1:
                            return True
                        for nb in g_adj.get(cur_c, ()):
                            if nb not in seen_c:
                                seen_c.add(nb)
                                q_c.append(nb)
                    return False

                splice_candidates: list[str] = []
                for dn in sorted(target_private_nets):
                    if resolve_net(board, dn) is None:
                        continue
                    dn_pads_chk = [p for p in new_pads if p[3] == dn]
                    if len(dn_pads_chk) != 2:
                        continue
                    pa_c = (dn_pads_chk[0][0], dn_pads_chk[0][1], dn_pads_chk[0][2])
                    pb_c = (dn_pads_chk[1][0], dn_pads_chk[1][1], dn_pads_chk[1][2])
                    if not _two_pads_connected_in_cands(dn, pa_c, pb_c):
                        splice_candidates.append(dn)
                if splice_candidates:
                    # Build exact rotated-rectangle pad OBBs across all on-board footprints once
                    all_pad_obbs_meta: list[tuple[str, bool, int, float, float, float, float, float]] = []
                    for r_ob, fp_ob in by_ref_after.items():
                        if not fp_ob.definition:
                            continue
                        fx_ob, fy_ob = to_mm(fp_ob.position.x), to_mm(fp_ob.position.y)
                        if board_bbox is not None and not (
                            board_bbox[0] - 1.0 <= fx_ob <= board_bbox[2] + 1.0
                            and board_bbox[1] - 1.0 <= fy_ob <= board_bbox[3] + 1.0
                        ):
                            continue
                        fdeg_ob = float(fp_ob.orientation.degrees)
                        fp_lyr_id_ob = int(fp_ob.layer)
                        for p_ob in fp_ob.definition.pads:
                            pnet_ob = p_ob.net.name if p_ob.net and p_ob.net.name else ""
                            ptype_ob = getattr(getattr(p_ob, "_proto", None), "type", None)
                            is_pth_ob = ptype_ob in (_PbPadType.PT_PTH, _PbPadType.PT_NPTH)
                            try:
                                sz_ob = p_ob.padstack.copper_layers[0].size
                                hx_ob, hy_ob = to_mm(sz_ob.x) * 0.5, to_mm(sz_ob.y) * 0.5
                            except Exception:
                                hx_ob, hy_ob = 0.4, 0.4
                            all_pad_obbs_meta.append(
                                (pnet_ob, is_pth_ob, fp_lyr_id_ob, to_mm(p_ob.position.x), to_mm(p_ob.position.y), hx_ob, hy_ob, fdeg_ob)
                            )

                    for dn in splice_candidates:
                        dn_pads = [p for p in new_pads if p[3] == dn]
                        if len(dn_pads) != 2:
                            continue
                        (p0x, p0y, _, _, p0_pth, p0_lyr, _), (p1x, p1y, _, _, p1_pth, p1_lyr, _) = dn_pads
                        # Determine common copper layer (prefer template track layer, else shared pad layer)
                        tmpl_lyrs = [lyr for tdn, lyr, *_ in template_tracks if tdn == dn]
                        if tmpl_lyrs:
                            splice_lyr = tmpl_lyrs[0]
                        elif p0_lyr == p1_lyr:
                            splice_lyr = p0_lyr
                        elif p0_pth:
                            splice_lyr = p1_lyr
                        elif p1_pth:
                            splice_lyr = p0_lyr
                        else:
                            continue
                        if (not p0_pth and p0_lyr != splice_lyr) or (not p1_pth and p1_lyr != splice_lyr):
                            continue
                        w_sp = template_width_by_dst_net.get(dn) or min_w
                        pad_obbs_dn = [
                            (cx, cy, hx, hy, deg)
                            for pnet_ob, is_pth_ob, plyr_ob, cx, cy, hx, hy, deg in all_pad_obbs_meta
                            if pnet_ob != dn and (is_pth_ob or plyr_ob == splice_lyr)
                        ]
                        trks_dn = [
                            (thw, tx1, ty1, tx2, ty2)
                            for tnet, tlyr, thw, tx1, ty1, tx2, ty2 in existing_tracks
                            if tnet != dn and tlyr == splice_lyr
                        ] + [
                            (cw * 0.5, cx1, cy1, cx2, cy2)
                            for cdn, clyr, cw, cx1, cy1, cx2, cy2 in cand_tracks
                            if cdn != dn and clyr == splice_lyr
                        ]
                        vias_dn = [
                            (vx, vy, vr) for vnet, vx, vy, vr in existing_vias if vnet != dn
                        ] + [
                            (cvx, cvy, cvd * 0.5) for cdn, cvx, cvy, cvd, _ in cand_vias if cdn != dn
                        ]
                        spliced_segs = _local_same_layer_splice(
                            (p0x, p0y),
                            (p1x, p1y),
                            w_mm=w_sp,
                            clr_mm=min_clr,
                            pad_obbs=pad_obbs_dn,
                            tracks_same_lyr=trks_dn,
                            vias_all=vias_dn,
                            board_bbox=board_bbox,
                        )
                        if spliced_segs:
                            # Remove any orphaned half-stub on `dn` before inserting the clean spliced path
                            cand_tracks = [t for t in cand_tracks if t[0] != dn]
                            for sx1, sy1, sx2, sy2 in spliced_segs:
                                cand_tracks.append((dn, splice_lyr, w_sp, sx1, sy1, sx2, sy2))
                            spliced_internal_nets.append(dn)
                            skipped_nets.discard(dn)
                            skipped_cloned_items = [it for it in skipped_cloned_items if it.get("net") != dn]

            to_clone: list[Any] = []
            cloned_track_geom: list[tuple[str, int, float, float, float, float, float]] = []
            cloned_via_pts: list[tuple[float, float, float, str]] = []
            for dn, layer_id, w_mm, nx1, ny1, nx2, ny2 in cand_tracks:
                net_obj = resolve_net(board, dn)
                if net_obj is None:
                    continue
                tr = Track()
                tr.net = net_obj
                tr.layer = layer_id
                tr.width = from_mm(w_mm)
                tr.start = Vector2.from_xy_mm(nx1, ny1)
                tr.end = Vector2.from_xy_mm(nx2, ny2)
                to_clone.append(tr)
                cloned_track_geom.append((dn, layer_id, w_mm * 0.5, nx1, ny1, nx2, ny2))
                cloned_tracks_cnt += 1
            for dn, nvx, nvy, vd, vdr in cand_vias:
                net_obj = resolve_net(board, dn)
                if net_obj is None:
                    continue
                v = Via()
                v.type = ViaType.VT_THROUGH
                v.net = net_obj
                v.position = Vector2.from_xy_mm(nvx, nvy)
                v.diameter = from_mm(vd)
                v.drill_diameter = from_mm(vdr)
                to_clone.append(v)
                cloned_via_pts.append((nvx, nvy, vd * 0.5, dn))
                cloned_vias_cnt += 1
            if to_clone:
                with live_commit(board, f"KiCad Pilot: clone {cloned_tracks_cnt} track(s) & {cloned_vias_cnt} via(s)"):
                    board.create_items(to_clone)
        else:
            cloned_track_geom = []
            cloned_via_pts = []

        # 7) Always delete ONLY standalone GND stitching vias that actually violate clearance against landed pads
        #    or newly cloned non-GND copper (both reroute=True and reroute=False!), never wiping non-colliding vias!
        gnd_track_pts: list[tuple[float, float]] = []
        for tr in board.get_tracks():
            if isinstance(tr, Track) and tr.net and tr.net.name.upper() == "GND":
                gnd_track_pts.append((to_mm(tr.start.x), to_mm(tr.start.y)))
                gnd_track_pts.append((to_mm(tr.end.x), to_mm(tr.end.y)))

        vias_to_remove: list[Via] = []
        for v in board.get_vias():
            vx, vy = to_mm(v.position.x), to_mm(v.position.y)
            vrad = to_mm(v.diameter) * 0.5
            vnet = v.net.name if v.net and v.net.name else ""
            hit_pad = any(
                vnet != pnet and math.hypot(vx - px, vy - py) < (prad + vrad + min_clr + 0.08)
                for px, py, prad, pnet, _, _, _ in new_pads
            )
            hit_cloned = any(
                vnet != dn and _pt_seg_dist(vx, vy, cx1, cy1, cx2, cy2) < (chw + vrad + min_clr + 0.05)
                for dn, _, chw, cx1, cy1, cx2, cy2 in cloned_track_geom
            ) or any(
                vnet != cvnet and math.hypot(vx - cvx, vy - cvy) < (cvr + vrad + min_clr + 0.05)
                for cvx, cvy, cvr, cvnet in cloned_via_pts
            )
            was_pre_standalone_gnd = any(math.hypot(vx - gx, vy - gy) < 0.05 for gx, gy in pre_standalone_gnd_coords)
            if (vnet.upper() == "GND" or was_pre_standalone_gnd) and (hit_pad or hit_cloned):
                if not any(math.hypot(vx - gx, vy - gy) < 0.35 for gx, gy in gnd_track_pts):
                    vias_to_remove.append(v)
                    vias_removed += 1
                    removed_vias_list.append({"net": vnet, "pos_mm": [round(vx, 3), round(vy, 3)], "phase": "post_clone"})
            elif reroute and hit_pad and vnet and not _POWER_NET_RE.match(vnet):
                collided_foreign_nets.add(vnet)

        if vias_to_remove:
            with live_commit(board, f"KiCad Pilot: delete {len(vias_to_remove)} colliding GND stitching via(s)"):
                board.remove_items(vias_to_remove)

        if reroute:

            # 8) Layer-aware foreign track collision detection against landed pads ONLY (never touch bystander nets otherwise)
            collided_track_ids: set[str] = set()
            for tr in board.get_tracks():
                if not isinstance(tr, Track) or not tr.net:
                    continue
                tnet = tr.net.name
                if not tnet or _POWER_NET_RE.match(tnet) or tnet in target_channel_nets:
                    continue
                tlayer = int(tr.layer)
                sx, sy = to_mm(tr.start.x), to_mm(tr.start.y)
                ex, ey = to_mm(tr.end.x), to_mm(tr.end.y)
                tw = to_mm(tr.width) * 0.5
                hit = False
                for px, py, prad, pnet, is_pth, pad_layer, _ in new_pads:
                    if tnet == pnet:
                        continue
                    if not is_pth and tlayer != pad_layer:
                        continue
                    if _pt_seg_dist(px, py, sx, sy, ex, ey) < (prad + tw + min_clr):
                        hit = True
                        break
                if hit:
                    collided_foreign_nets.add(tnet)
                    collided_track_ids.add(tr.id.value)

            # 9) Query live unrouted nets; handle power nets via OBSTACLE-CHECKED direct local tap (NEVER short pads!)
            unrouted_target_nets: set[str] = set()
            try:
                uinfo = json.loads(get_unrouted_nets())
                for rec in uinfo.get("unrouted_nets") or []:
                    un = str(rec.get("net") if isinstance(rec, dict) else rec).strip()
                    if un in target_channel_nets:
                        unrouted_target_nets.add(un)
            except Exception:
                unrouted_target_nets = set(target_channel_nets)

            # Snapshot all current pads/tracks/vias for power-tap obstacle verification
            tap_tracks = [
                (
                    tr.net.name if tr.net else "",
                    int(tr.layer),
                    to_mm(tr.width) * 0.5,
                    to_mm(tr.start.x),
                    to_mm(tr.start.y),
                    to_mm(tr.end.x),
                    to_mm(tr.end.y),
                )
                for tr in board.get_tracks()
                if isinstance(tr, Track)
            ]
            tap_vias = [
                (v.net.name if v.net else "", to_mm(v.position.x), to_mm(v.position.y), to_mm(v.diameter) * 0.5)
                for v in board.get_vias()
            ]
            all_onboard_pads = list(foreign_board_pads) + [
                (px, py, prad, pn, is_pth, plyr) for px, py, prad, pn, is_pth, plyr, _ in new_pads
            ]

            def _tap_polyline_clear(pnet: str, lyr: int, w_mm: float, pts: list[tuple[float, float]]) -> bool:
                hw = w_mm * 0.5
                for a_pt, b_pt in zip(pts, pts[1:]):
                    if math.hypot(b_pt[0] - a_pt[0], b_pt[1] - a_pt[1]) < 0.02:
                        continue
                    ax, ay, bx, by = a_pt[0], a_pt[1], b_pt[0], b_pt[1]
                    for px, py, prad, fnet, is_pth, plyr in all_onboard_pads:
                        if fnet == pnet:
                            continue
                        if not is_pth and plyr != lyr:
                            continue
                        if _pt_seg_dist(px, py, ax, ay, bx, by) < (prad + hw + min_clr):
                            return False
                    for tnet, tlyr, thw, tx1, ty1, tx2, ty2 in tap_tracks:
                        if tnet == pnet or tlyr != lyr:
                            continue
                        if _seg_seg_dist(ax, ay, bx, by, tx1, ty1, tx2, ty2) < (hw + thw + min_clr):
                            return False
                    for vnet, vx, vy, vr in tap_vias:
                        if vnet == pnet:
                            continue
                        if _pt_seg_dist(vx, vy, ax, ay, bx, by) < (hw + vr + min_clr):
                            return False
                return True

            power_taps_to_create: list[Track] = []
            for pnet in list(unrouted_target_nets):
                if not _POWER_NET_RE.match(pnet):
                    continue
                cand_pads = [(px, py, pad_layer, is_pth) for px, py, _, pn, is_pth, pad_layer, _ in new_pads if pn == pnet]
                existing_pwr_segs = [
                    (to_mm(tr.start.x), to_mm(tr.start.y), to_mm(tr.end.x), to_mm(tr.end.y), to_mm(tr.width), int(tr.layer))
                    for tr in board.get_tracks()
                    if isinstance(tr, Track) and tr.net and tr.net.name == pnet
                ]
                if not existing_pwr_segs:
                    unrouted_target_nets.discard(pnet)
                    continue
                net_obj = resolve_net(board, pnet)
                if net_obj is None:
                    unrouted_target_nets.discard(pnet)
                    continue

                max_pwr_w = max(s[4] for s in existing_pwr_segs)
                all_tapped = True
                for px, py, pad_layer, is_pth in cand_pads:
                    # Skip pads already touching an existing power segment on any matching layer
                    if any(
                        _pt_seg_dist(px, py, x1, y1, x2, y2) < (w * 0.5 + 0.4)
                        for x1, y1, x2, y2, w, lyr in existing_pwr_segs
                        if is_pth or lyr == pad_layer
                    ):
                        continue

                    # Evaluate candidate projections on matching layers; prefer wide main trunks & collision-free L-bends!
                    cand_routes: list[tuple[float, list[tuple[float, float]], float, int]] = []
                    for x1, y1, x2, y2, w, lyr in existing_pwr_segs:
                        if not is_pth and lyr != pad_layer:
                            continue
                        dx_s, dy_s = x2 - x1, y2 - y1
                        l2 = dx_s * dx_s + dy_s * dy_s
                        t = 0.0 if l2 < 1e-9 else max(0.0, min(1.0, ((px - x1) * dx_s + (py - y1) * dy_s) / l2))
                        qx, qy = x1 + t * dx_s, y1 + t * dy_s
                        d = math.hypot(px - qx, py - qy)
                        if d > 25.0:
                            continue
                        # Small priority bonus for tapping main trunks (width >= 1.2 mm or >= 80% of max rail width)
                        trunk_bonus = -1.5 if (w >= 1.2 or w >= max_pwr_w * 0.8) else 0.0
                        # Test up to 3 clean 90°/45° routes: straight/octagonal, H-then-V L-bend, V-then-H L-bend
                        dx_t, dy_t = qx - px, qy - py
                        geoms: list[list[tuple[float, float]]] = []
                        if abs(dx_t) <= 0.15 or abs(dy_t) <= 0.15 or abs(abs(dx_t) - abs(dy_t)) <= 0.15:
                            geoms.append([(px, py), (qx, qy)])
                        else:
                            diag = min(abs(dx_t), abs(dy_t))
                            if abs(dy_t) >= abs(dx_t):
                                geoms.append([(px, py), (px, qy - math.copysign(diag, dy_t)), (qx, qy)])
                            else:
                                geoms.append([(px, py), (qx - math.copysign(diag, dx_t), py), (qx, qy)])
                            geoms.append([(px, py), (qx, py), (qx, qy)])
                            geoms.append([(px, py), (px, qy), (qx, qy)])
                        for pts_cand in geoms:
                            if _tap_polyline_clear(pnet, lyr, w, pts_cand):
                                plen = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts_cand, pts_cand[1:]))
                                cand_routes.append((plen + trunk_bonus, pts_cand, w, lyr))

                    if cand_routes:
                        cand_routes.sort(key=lambda r: r[0])
                        _, best_pts, w_exact, lyr_best = cand_routes[0]
                        for a_pt, b_pt in zip(best_pts, best_pts[1:]):
                            if math.hypot(b_pt[0] - a_pt[0], b_pt[1] - a_pt[1]) < 0.02:
                                continue
                            tr_tap = Track()
                            tr_tap.net = net_obj
                            tr_tap.layer = lyr_best
                            tr_tap.width = from_mm(round(w_exact, 4))
                            tr_tap.start = Vector2.from_xy_mm(round(a_pt[0], 4), round(a_pt[1], 4))
                            tr_tap.end = Vector2.from_xy_mm(round(b_pt[0], 4), round(b_pt[1], 4))
                            power_taps_to_create.append(tr_tap)
                            existing_pwr_segs.append((a_pt[0], a_pt[1], b_pt[0], b_pt[1], w_exact, lyr_best))
                            tap_tracks.append((pnet, lyr_best, w_exact * 0.5, a_pt[0], a_pt[1], b_pt[0], b_pt[1]))
                    else:
                        all_tapped = False
                        unrouted_power_pads.append({"net": pnet, "pad_mm": [round(px, 3), round(py, 3)], "reason": "no_collision_free_local_tap"})
                # Never pass board-wide power rails to autoroute_nets!
                unrouted_target_nets.discard(pnet)
                _ = all_tapped

            if power_taps_to_create:
                with live_commit(board, f"KiCad Pilot: tap {len(power_taps_to_create)} power pad(s) cleanly at bus width"):
                    board.create_items(power_taps_to_create)

            all_to_fix = {n for n in (unrouted_target_nets | collided_foreign_nets) if not _POWER_NET_RE.match(n)}
            diff_pairs, diff_pair_nets = _detect_diff_pairs(all_to_fix, all_board_nets)
            single_ended_nets = sorted(all_to_fix - diff_pair_nets)

            if diff_pair_nets or collided_foreign_nets:
                rip_foreign: list[Any] = []
                for tr in board.get_tracks():
                    if not isinstance(tr, Track) or not tr.net:
                        continue
                    tnet = tr.net.name
                    sx, sy = to_mm(tr.start.x), to_mm(tr.start.y)
                    ex, ey = to_mm(tr.end.x), to_mm(tr.end.y)
                    if tnet in diff_pair_nets:
                        rip_foreign.append(tr)
                    elif tnet in collided_foreign_nets and (
                        tr.id.value in collided_track_ids
                        or any(_pt_seg_dist(px, py, sx, sy, ex, ey) < 4.5 for px, py, _, _, _, _, _ in new_pads)
                    ):
                        rip_foreign.append(tr)
                for v in board.get_vias():
                    if v.net and v.net.name in diff_pair_nets:
                        rip_foreign.append(v)
                if rip_foreign:
                    with live_commit(board, f"KiCad Pilot: rip {len(rip_foreign)} colliding foreign trace(s)"):
                        board.remove_items(rip_foreign)

            dp_reports = []
            for pos_n, neg_n in diff_pairs:
                dp_reports.append(
                    json.loads(
                        autoroute_diff_pairs(
                            net_patterns=[pos_n, neg_n],
                            track_width_mm=min_w,
                            clearance_mm=min_clr,
                            via_size_mm=min_vs,
                            via_drill_mm=min_vd,
                        )
                    )
                )

            if single_ended_nets:
                p_nets = []
                p_widths = []
                for n in single_ended_nets:
                    tw = template_width_by_dst_net.get(n, 0.0)
                    if tw > 0.25:
                        p_nets.append(n)
                        p_widths.append(round(min(tw, 1.0), 3))
                reroute_report = json.loads(
                    autoroute_nets(
                        net_names=single_ended_nets,
                        track_width_mm=min_w,
                        clearance_mm=min_clr,
                        via_size_mm=min_vs,
                        via_drill_mm=min_vd,
                        rip_existing=False,
                        bus=len(single_ended_nets) >= 2,
                        via_cost=250,
                        power_nets=p_nets or None,
                        power_widths_mm=p_widths or None,
                    )
                )
                # Fallback pass: properly unwrap dict/str entries from get_unrouted_nets!
                try:
                    u2 = json.loads(get_unrouted_nets())
                    still_unrouted: list[str] = []
                    for rec in u2.get("unrouted_nets") or []:
                        un = str(rec.get("net") if isinstance(rec, dict) else rec).strip()
                        if un in target_channel_nets and not _POWER_NET_RE.match(un):
                            still_unrouted.append(un)
                    if still_unrouted:
                        retry_rep = json.loads(
                            autoroute_nets(
                                net_names=still_unrouted,
                                track_width_mm=min_w,
                                clearance_mm=min_clr,
                                via_size_mm=min_vs,
                                via_drill_mm=min_vd,
                                rip_existing=True,
                                bus=len(still_unrouted) >= 2,
                                via_cost=250,
                            )
                        )
                        reroute_report = {"initial": reroute_report, "still_unrouted_retry": retry_rep}
                except Exception:
                    pass
            if dp_reports:
                reroute_report = {"single_ended": reroute_report, "diff_pairs": dp_reports}

            # Prune dangling stubs ONLY on non-power signal nets
            signal_cleanup_nets = {n for n in (all_to_fix | target_channel_nets) if not _POWER_NET_RE.match(n)}
            try:
                _prune_dangling_track_stubs(board, signal_cleanup_nets)
            except Exception:
                pass
            # Prune orphaned dangling signal vias (skipping vias sitting inside a same-net pad!)
            try:
                dangling_vias: list[Via] = []
                sig_lower = {n.lower() for n in signal_cleanup_nets}
                sig_segs = [
                    (tr.net.name.lower(), int(tr.layer), to_mm(tr.start.x), to_mm(tr.start.y), to_mm(tr.end.x), to_mm(tr.end.y))
                    for tr in board.get_tracks()
                    if isinstance(tr, Track) and tr.net and tr.net.name.lower() in sig_lower
                ]
                sig_pads_all: list[tuple[str, float, float, float]] = [
                    (pn.lower(), px, py, prad)
                    for px, py, prad, pn, _, _ in all_onboard_pads
                    if pn and pn.lower() in sig_lower
                ]
                for v in board.get_vias():
                    if not v.net or v.net.name.lower() not in sig_lower:
                        continue
                    vn = v.net.name.lower()
                    vx, vy = to_mm(v.position.x), to_mm(v.position.y)
                    vr = to_mm(v.diameter) * 0.5 + 0.15
                    if any(pn == vn and math.hypot(vx - px, vy - py) <= (prad + 0.15) for pn, px, py, prad in sig_pads_all):
                        continue
                    layers_hit = {
                        lyr for sn, lyr, x1, y1, x2, y2 in sig_segs
                        if sn == vn and _pt_seg_dist(vx, vy, x1, y1, x2, y2) <= vr
                    }
                    if len(layers_hit) < 2:
                        dangling_vias.append(v)
                if dangling_vias:
                    with live_commit(board, f"KiCad Pilot: prune {len(dangling_vias)} dangling signal via(s)"):
                        board.remove_items(dangling_vias)
                    _prune_dangling_track_stubs(board, signal_cleanup_nets)
            except Exception:
                pass
            try:
                if board.get_zones():
                    board.refill_zones()
                    zones_refilled = True
            except Exception:
                pass
            try:
                _auto_stitch_isolated_gnd_pads(board, scope_refs=set(target_refs))
            except Exception:
                pass

    drc_delta = None
    drc_error_count_after: int | None = None
    unrouted_airwire_count: int | None = None
    unrouted_target_nets_after: list[str] = []
    unrouted_diags: list[dict[str, Any]] = []
    if before_drc is not None:
        after_drc = snapshot_drc_signatures(board)
        drc_delta = compute_drc_delta(before_drc, after_drc)
        drc_error_count_after = after_drc.get("error_count")
        unrouted_airwire_count = int(after_drc.get("unconnected_count", 0))
        for un in after_drc.get("unconnected_nets") or []:
            if un in target_channel_nets:
                unrouted_target_nets_after.append(un)
        if unrouted_target_nets_after:
            try:
                diag_nets = {n for n in unrouted_target_nets_after if not _POWER_NET_RE.match(n)}
                if diag_nets:
                    unrouted_diags = _diagnose_unrouted_endpoints(board, target_nets=diag_nets)
            except Exception:
                unrouted_diags = []

    verification_complete = bool(
        reroute
        and unrouted_airwire_count == 0
        and drc_delta is not None
        and drc_delta.get("verdict") == "PASS"
    )

    return json.dumps(
        {
            "status": "ok",
            "replicated": [fp_to_dict(by_ref_after[r], board) for r in target_refs if r in by_ref_after],
            "anchor_offset_used_mm": [round(shift_x, 3), round(shift_y, 3)],
            "auto_placed_anchor": auto_placed_anchor,
            "auto_place_method": auto_place_method,
            "pin_swapped_refs_flipped": sorted(pin_swapped_refs),
            "member_collisions": member_collisions,
            "cloned_tracks": cloned_tracks_cnt,
            "cloned_vias": cloned_vias_cnt,
            "spliced_internal_nets": spliced_internal_nets,
            "skipped_cloned_items": skipped_cloned_items[:20],
            "skipped_cloned_count": len(skipped_cloned_items),
            "vias_nudged": vias_nudged,
            "vias_removed": vias_removed,
            "removed_vias": removed_vias_list,
            "unrouted_power_pads": unrouted_power_pads,
            "collided_foreign_nets_rerouted": sorted(collided_foreign_nets),
            "zones_refilled": zones_refilled,
            "unrouted_airwire_count": unrouted_airwire_count,
            "unrouted_target_nets_after": sorted(unrouted_target_nets_after),
            "drc_error_count_after": drc_error_count_after,
            "verification_complete": verification_complete,
            "reroute": reroute_report,
            "unrouted_diagnostics": unrouted_diags,
            "drc_delta": drc_delta,
            "undoable": True,
        },
        separators=(",", ":"),
    )


def align_and_distribute(references: list[str], axis: str = "horizontal", spacing_mm: float = 2.5) -> str:
    """Neatly align and evenly space a group of footprints in a single Cmd+Z transaction.

    Args:
        references: List of footprint references to align (first footprint is the anchor).
        axis: 'horizontal' (same Y, spaced along X) or 'vertical' (same X, spaced along Y).
        spacing_mm: Center-to-center spacing in mm.
    """
    _, board = connect()
    by_ref = fp_by_ref(board)
    fps = [by_ref[r] for r in references if r in by_ref]
    missing = [r for r in references if r not in by_ref]
    if len(fps) < 2:
        return json.dumps({"status": "error", "error": "Need at least 2 valid footprints.", "missing": missing})

    x0, y0 = to_mm(fps[0].position.x), to_mm(fps[0].position.y)
    horiz = axis.lower().startswith("h")
    for idx, fp in enumerate(fps):
        fp.position = Vector2.from_xy_mm(x0 + idx * spacing_mm, y0) if horiz else Vector2.from_xy_mm(x0, y0 + idx * spacing_mm)

    with live_commit(board, f"KiCad Pilot: align {len(fps)} footprints ({axis})"):
        board.update_items(fps)

    return json.dumps(
        {"status": "ok", "aligned": [fp_to_dict(fp, board) for fp in fps], "missing": missing, "undoable": True},
        separators=(",", ":"),
    )


def snap_components_near(
    anchor_ref: str,
    target_refs: list[str],
    offset_mm: float = 1.5,
    side: str = "right",
) -> str:
    """Snap target components (e.g. decoupling caps) neatly next to an anchor IC in a single Cmd+Z transaction."""
    _, board = connect()
    by_ref = fp_by_ref(board)
    anchor = by_ref.get(anchor_ref)
    if anchor is None:
        return json.dumps({"status": "error", "error": f"Anchor '{anchor_ref}' not found."})

    anchor_bbox = board.get_item_bounding_box(anchor)
    ax, ay = to_mm(anchor.position.x), to_mm(anchor.position.y)
    aw = to_mm(anchor_bbox.size.x) if anchor_bbox else 4.0
    ah = to_mm(anchor_bbox.size.y) if anchor_bbox else 4.0

    targets = [by_ref[r] for r in target_refs if r in by_ref]
    missing = [r for r in target_refs if r not in by_ref]
    if not targets:
        return json.dumps({"status": "error", "error": "None of target_refs found.", "missing": missing})

    pitch_mm = 2.2
    start_offset = -((len(targets) - 1) * pitch_mm) / 2.0
    side_l = side.lower().strip()
    for idx, fp in enumerate(targets):
        step = start_offset + idx * pitch_mm
        if side_l == "top":
            tx, ty = ax + step, ay - (ah / 2.0) - offset_mm
        elif side_l == "bottom":
            tx, ty = ax + step, ay + (ah / 2.0) + offset_mm
        elif side_l == "left":
            tx, ty = ax - (aw / 2.0) - offset_mm, ay + step
        else:
            tx, ty = ax + (aw / 2.0) + offset_mm, ay + step
        fp.position = Vector2.from_xy_mm(tx, ty)

    with live_commit(board, f"KiCad Pilot: snap {len(targets)} parts near {anchor_ref}"):
        board.update_items(targets)

    return json.dumps(
        {"status": "ok", "anchor": anchor_ref, "side": side_l, "moved": [fp_to_dict(fp, board) for fp in targets], "missing": missing, "undoable": True},
        separators=(",", ":"),
    )


def place_offboard_parts(
    references: list[str] | None = None,
    margin_mm: float = 2.5,
    clearance_mm: float = 1.2,
    route_after: bool = False,
    refill_zones: bool = True,
    region_box_mm: list[float] | None = None,
    optimize_rotation: bool = True,
    defer_test_points: bool = True,
) -> str:
    """Automatically place off-board / ratsnest footprints onto open board space inside Edge.Cuts using ratsnest gravity.

    Finds footprints currently sitting outside the Edge.Cuts board outline (or the requested `references`),
    computes each part's optimal ratsnest attraction centroid from already-placed connected pads, and places
    each part into the nearest collision-free open slot inside the board outline (or inside `region_box_mm`
    when executing a floorplan zone), avoiding existing footprints and keepout zones.

    Args:
        references: Optional list of specific references to place. If omitted, automatically finds all off-board parts.
        margin_mm: Minimum inset margin from Edge.Cuts outline (default 2.5 mm; automatically relaxed inside tight region_box_mm).
        clearance_mm: Minimum gap between placed footprints and existing on-board footprints (default 1.2 mm).
        route_after: If True, runs `autoroute_nets` on the newly placed parts' non-power signal nets after placing.
        refill_zones: If True, refills copper zones after placing/routing (default True).
        region_box_mm: Optional [x0, y0, x1, y1] mm zone box constraining placement to a planned floorplan region.
        optimize_rotation: After placing, run `optimize_orientations` on the just-placed parts (fixes backwards
            2-pin parts and swapped pull-up pairs) and include its summary (default True).
        defer_test_points: Skip TP* footprints (reported as `deferred_test_points`); place them after routing
            with `place_test_points` so they don't block routing corridors (default True).
    """
    import math
    import re
    from tools.autoroute import autoroute_nets

    _, board = connect()
    board_bbox = _get_board_edge_bbox(board)
    if board_bbox is None:
        return json.dumps({"status": "error", "error": "Could not determine Edge.Cuts board outline."})
    bx0, by0, bx1, by1 = board_bbox
    # When executing a floorplan zone, intersect region_box_mm with Edge.Cuts to keep placed parts inside the zone!
    if region_box_mm is not None:
        if len(region_box_mm) != 4:
            return json.dumps({"status": "error", "error": "region_box_mm must be a 4-element [x0, y0, x1, y1] list."})
        rx0 = min(float(region_box_mm[0]), float(region_box_mm[2]))
        ry0 = min(float(region_box_mm[1]), float(region_box_mm[3]))
        rx1 = max(float(region_box_mm[0]), float(region_box_mm[2]))
        ry1 = max(float(region_box_mm[1]), float(region_box_mm[3]))
        px0 = max(bx0 + min(margin_mm, 1.0), rx0)
        py0 = max(by0 + min(margin_mm, 1.0), ry0)
        px1 = min(bx1 - min(margin_mm, 1.0), rx1)
        py1 = min(by1 - min(margin_mm, 1.0), ry1)
        if px1 <= px0 + 1.0 or py1 <= py0 + 1.0:
            return json.dumps(
                {
                    "status": "error",
                    "error": f"region_box_mm {region_box_mm} has no valid interior overlap with Edge.Cuts {[round(bx0,2), round(by0,2), round(bx1,2), round(by1,2)]}.",
                }
            )
        place_x0, place_y0, place_x1, place_y1 = px0, py0, px1, py1
        eff_margin_mm = 0.25
    else:
        place_x0, place_y0, place_x1, place_y1 = bx0, by0, bx1, by1
        eff_margin_mm = float(margin_mm)
    by_ref = fp_by_ref(board)

    # Identify off-board targets (origin OR footprint body center outside Edge.Cuts)
    if references:
        targets = [by_ref[r] for r in references if r in by_ref]
        missing = [r for r in references if r not in by_ref]
    else:
        missing = []
        targets = []
        for fp in by_ref.values():
            px, py = to_mm(fp.position.x), to_mm(fp.position.y)
            bb = _fp_bbox_mm(board, fp)
            cx, cy = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
            pos_in = bx0 <= px <= bx1 and by0 <= py <= by1
            ctr_in = bx0 <= cx <= bx1 and by0 <= cy <= by1
            if not (pos_in and ctr_in):
                targets.append(fp)

    deferred_tps: list[str] = []
    if defer_test_points:
        kept = []
        for fp in targets:
            r_ = fp.reference_field.text.value if fp.reference_field else ""
            v_ = fp.value_field.text.value if fp.value_field else ""
            fpn_ = str(fp.definition.id.name) if fp.definition and getattr(fp.definition, "id", None) else ""
            if is_test_point(r_, v_, fpn_):
                deferred_tps.append(r_)
            else:
                kept.append(fp)
        targets = kept
    tp_hint = (
        "Test points deferred: route the board first, then call place_test_points() to drop them into open "
        "space next to their net's copper with a short stub."
    ) if deferred_tps else None

    if not targets:
        return json.dumps({
            "status": "ok",
            "placed": [],
            "note": "No off-board footprints found." if not deferred_tps else "Only test points were off-board; deferred.",
            "deferred_test_points": deferred_tps,
            "deferred_hint": tp_hint,
            "missing": missing,
            "board_edge_bbox_mm": [round(bx0, 3), round(by0, 3), round(bx1, 3), round(by1, 3)],
        })

    target_refs_set = {fp.reference_field.text.value for fp in targets if fp.reference_field}
    _pwr_re = re.compile(
        r"^(\+?3\.?3v|\+?5v|\+?12v|\+?24v|vcc|vdd|vbat|vbus|vin|vout|gnd.*|agnd|dgnd|pgnd|vss)$",
        re.IGNORECASE,
    )

    # Build layer-aware footprint obstacles + keepouts + pad-level foreign copper (tracks & vias)
    onboard_pads_by_net: dict[str, list[tuple[float, float, set[str]]]] = {}
    # Each obstacle: (x0, y0, x1, y1, sides_set)
    obstacle_boxes: list[tuple[float, float, float, float, set[str]]] = []
    for ref, fp in by_ref.items():
        if ref in target_refs_set:
            continue
        fx, fy = to_mm(fp.position.x), to_mm(fp.position.y)
        if not (bx0 <= fx <= bx1 and by0 <= fy <= by1):
            continue
        obs_sides = _fp_copper_sides(board, fp)
        bb = _fp_bbox_mm(board, fp)
        # For heavily rotated (e.g. 45°) ICs, avoid inflated AABB corners by using pad-hull boxes when much tighter
        obstacle_boxes.append((bb[0], bb[1], bb[2], bb[3], obs_sides))
        if fp.definition:
            for p in fp.definition.pads:
                pn = p.net.name if p.net and p.net.name else ""
                if pn:
                    onboard_pads_by_net.setdefault(pn, []).append(
                        (to_mm(p.position.x), to_mm(p.position.y), obs_sides)
                    )

    for z in board.get_zones():
        try:
            if z.net is None or not z.net.name:
                bb = board.get_item_bounding_box(z)
                if bb:
                    zx0, zy0 = to_mm(bb.pos.x), to_mm(bb.pos.y)
                    z_sides = set()
                    for lid in getattr(z, "layers", []) or []:
                        ln = board.get_layer_name(int(lid))
                        if ln in ("F.Cu", "B.Cu"):
                            z_sides.add(ln)
                    obstacle_boxes.append(
                        (zx0, zy0, zx0 + to_mm(bb.size.x), zy0 + to_mm(bb.size.y), z_sides or {"F.Cu", "B.Cu"})
                    )
        except Exception:
            pass

    # Index existing copper tracks & vias for pad-level copper collision avoidance
    # Tracks: (net_lower, layer_name, sx, sy, ex, ey, half_width, min_x, min_y, max_x, max_y)
    tracks_by_layer: dict[str, list[tuple[str, float, float, float, float, float, float, float, float, float]]] = {}
    # Also detect dangling/open same-layer power stubs as soft placement hints (e.g. U5 B.Cu decap stubs!)
    dangling_stubs_by_net_layer: dict[tuple[str, str], list[tuple[float, float]]] = {}
    ep_counts: dict[tuple[str, str, int, int], int] = {}
    raw_tracks: list[tuple[str, str, float, float, float, float, float]] = []
    for tr in board.get_tracks():
        if not isinstance(tr, Track):
            continue
        tn = (tr.net.name if tr.net and tr.net.name else "").lower()
        try:
            tlyr = board.get_layer_name(int(tr.layer))
        except Exception:
            tlyr = "F.Cu"
        sx, sy = to_mm(tr.start.x), to_mm(tr.start.y)
        ex, ey = to_mm(tr.end.x), to_mm(tr.end.y)
        hw = to_mm(tr.width) * 0.5
        if tlyr in ("F.Cu", "B.Cu"):
            tracks_by_layer.setdefault(tlyr, []).append(
                (tn, sx, sy, ex, ey, hw, min(sx, ex) - hw, min(sy, ey) - hw, max(sx, ex) + hw, max(sy, ey) + hw)
            )
            raw_tracks.append((tn, tlyr, sx, sy, ex, ey, hw))
            ep_counts[(tn, tlyr, round(sx * 10), round(sy * 10))] = ep_counts.get((tn, tlyr, round(sx * 10), round(sy * 10)), 0) + 1
            ep_counts[(tn, tlyr, round(ex * 10), round(ey * 10))] = ep_counts.get((tn, tlyr, round(ex * 10), round(ey * 10)), 0) + 1

    for tn, tlyr, sx, sy, ex, ey, _hw in raw_tracks:
        if tn:
            if ep_counts.get((tn, tlyr, round(sx * 10), round(sy * 10)), 0) == 1:
                dangling_stubs_by_net_layer.setdefault((tn, tlyr), []).append((sx, sy))
            if ep_counts.get((tn, tlyr, round(ex * 10), round(ey * 10)), 0) == 1:
                dangling_stubs_by_net_layer.setdefault((tn, tlyr), []).append((ex, ey))

    all_vias_obs: list[tuple[str, float, float, float]] = []
    for v in board.get_vias():
        vn = (v.net.name if v.net and v.net.name else "").lower()
        all_vias_obs.append((vn, to_mm(v.position.x), to_mm(v.position.y), to_mm(v.diameter) * 0.5))

    # Prioritize multi-pin active parts (>=3 pads: ICs, transistors, crystals) before 2-pin passives, then by area
    def _place_priority(fp) -> tuple[int, int, float]:
        n_pads = len(fp.definition.pads) if fp.definition else 0
        b = _fp_bbox_mm(board, fp)
        area = (b[2] - b[0]) * (b[3] - b[1])
        return (1 if n_pads >= 3 else 0, n_pads, area)

    targets.sort(key=_place_priority, reverse=True)
    board_cx, board_cy = 0.5 * (place_x0 + place_x1), 0.5 * (place_y0 + place_y1)
    placed_recs: list[dict[str, Any]] = []
    placed_nets: set[str] = set()
    updated_fps: list[Any] = []
    copper_clear_mm = 0.25

    for fp in targets:
        ref = fp.reference_field.text.value if fp.reference_field else ""
        val = fp.value_field.text.value if fp.value_field else ""
        fpn = str(fp.definition.id.name) if fp.definition and getattr(fp.definition, "id", None) else ""
        fp_is_tp = is_test_point(ref, val, fpn)
        tp_corridor_boxes: list[tuple[float, float, float, float]] = []
        if fp_is_tp:
            active_anchor_pads = [
                {"x": ox, "y": oy, "net": pn, "ref": f"onboard_{pi}", "is_tp": False}
                for pn, pts in onboard_pads_by_net.items()
                for pi, (ox, oy, _os) in enumerate(pts)
            ]
            tp_corridor_boxes = compute_corridor_boxes(active_anchor_pads, [], pad_margin_mm=1.0)
        fx_orig, fy_orig = to_mm(fp.position.x), to_mm(fp.position.y)
        deg_orig = float(fp.orientation.degrees)
        t_sides = _fp_copper_sides(board, fp)
        b = _fp_bbox_mm(board, fp)
        # Preserve exact footprint-origin-to-bbox offsets (critical for Pin-1-origin connectors!)
        dx0, dy0, dx1, dy1 = b[0] - fx_orig, b[1] - fy_orig, b[2] - fx_orig, b[3] - fy_orig

        # Snapshot pad local offsets, radii, and nets at current orientation
        pad_specs: list[tuple[float, float, float, str]] = []
        fp_sig_nets: set[str] = set()
        fp_pwr_nets: set[str] = set()
        if fp.definition:
            for p in fp.definition.pads:
                pn = p.net.name if p.net and p.net.name else ""
                ox, oy = to_mm(p.position.x) - fx_orig, to_mm(p.position.y) - fy_orig
                try:
                    sz = p.padstack.copper_layers[0].size
                    pr = max(to_mm(sz.x), to_mm(sz.y)) * 0.5
                except Exception:
                    pr = 0.45
                pad_specs.append((ox, oy, max(pr, 0.25), pn))
                if pn and not pn.lower().startswith("unconnected-"):
                    if _pwr_re.match(pn) or len(onboard_pads_by_net.get(pn) or ()) >= 8:
                        fp_pwr_nets.add(pn)
                    else:
                        fp_sig_nets.add(pn)
                        placed_nets.add(pn)

        # Normalized signal-first ratsnest gravity (1.0 per unique signal net so high-fanout power rails never hijack placement)
        net_anchors: dict[str, list[tuple[float, float]]] = {}
        wx_sum, wy_sum, w_tot = 0.0, 0.0, 0.0
        for sn in sorted(fp_sig_nets):
            pts = [(ox, oy) for ox, oy, _s in (onboard_pads_by_net.get(sn) or [])]
            if pts:
                net_anchors[sn] = pts
                mx = sum(p[0] for p in pts) / len(pts)
                my = sum(p[1] for p in pts) / len(pts)
                wx_sum += mx
                wy_sum += my
                w_tot += 1.0

        # Soft hint from same-layer dangling power/signal stubs near signal centroid (e.g. abandoned decap stubs for B.Cu ICs!)
        stub_hints: list[tuple[float, float]] = []
        sig_cx = (wx_sum / w_tot) if w_tot > 0 else board_cx
        sig_cy = (wy_sum / w_tot) if w_tot > 0 else board_cy
        for pn in (fp_sig_nets | fp_pwr_nets):
            for slyr in t_sides:
                for sx, sy in dangling_stubs_by_net_layer.get((pn.lower(), slyr), ()):
                    if w_tot == 0 or math.hypot(sx - sig_cx, sy - sig_cy) <= 18.0:
                        stub_hints.append((sx, sy))
        if w_tot == 0:
            # Fallback for power-only parts: prefer same-layer dangling stubs or nearest same-layer power pad
            if stub_hints:
                wx_sum = sum(p[0] for p in stub_hints)
                wy_sum = sum(p[1] for p in stub_hints)
                w_tot = float(len(stub_hints))
            else:
                for pn in sorted(fp_pwr_nets):
                    pts = [(ox, oy) for ox, oy, osides in (onboard_pads_by_net.get(pn) or []) if (osides & t_sides)]
                    if not pts:
                        pts = [(ox, oy) for ox, oy, _s in (onboard_pads_by_net.get(pn) or [])]
                    if pts:
                        wx_sum += sum(p[0] for p in pts) / len(pts)
                        wy_sum += sum(p[1] for p in pts) / len(pts)
                        w_tot += 1.0

        gx = (wx_sum / w_tot) if w_tot > 0 else board_cx
        gy = (wy_sum / w_tot) if w_tot > 0 else board_cy
        if stub_hints and w_tot > 0:
            # Gently blend toward nearby same-layer open copper stubs (keeps B.Cu ICs next to their decap stubs)
            smx = sum(p[0] for p in stub_hints) / len(stub_hints)
            smy = sum(p[1] for p in stub_hints) / len(stub_hints)
            gx = 0.75 * gx + 0.25 * smx
            gy = 0.75 * gy + 0.25 * smy

        # Precompute rotated bbox offsets and rotated pad specs for all 4 relative cardinal rotations
        rot_variants: list[tuple[float, tuple[float, float, float, float], list[tuple[float, float, float, str]]]] = []
        for rel_d in (0.0, 90.0, 180.0, 270.0):
            corners = [
                _rotate_offset_kicad(dx0, dy0, rel_d),
                _rotate_offset_kicad(dx1, dy0, rel_d),
                _rotate_offset_kicad(dx0, dy1, rel_d),
                _rotate_offset_kicad(dx1, dy1, rel_d),
            ]
            rbb = (
                min(c[0] for c in corners),
                min(c[1] for c in corners),
                max(c[0] for c in corners),
                max(c[1] for c in corners),
            )
            rpads = [
                (_rotate_offset_kicad(ox, oy, rel_d)[0], _rotate_offset_kicad(ox, oy, rel_d)[1], pr, pn)
                for ox, oy, pr, pn in pad_specs
            ]
            rot_variants.append(((deg_orig + rel_d) % 360.0, rbb, rpads))

        # Clamp gravity seed inside placement region (Edge.Cuts or planned zone box)
        gx = max(place_x0 + eff_margin_mm - dx0, min(place_x1 - eff_margin_mm - dx1, gx))
        gy = max(place_y0 + eff_margin_mm - dy0, min(place_y1 - eff_margin_mm - dy1, gy))

        # Layer-filtered footprint/keepout obstacles
        rel_obs = [ob for ob in obstacle_boxes if (ob[4] & t_sides)]
        rel_tracks = [tr for slyr in t_sides for tr in tracks_by_layer.get(slyr, ())]

        def _pads_clear_copper(cx: float, cy: float, rpads: list[tuple[float, float, float, str]]) -> bool:
            for rox, roy, pr, pn in rpads:
                px, py = cx + rox, cy + roy
                pn_l = pn.lower()
                need_base = pr + copper_clear_mm
                for tn, sx, sy, ex, ey, hw, tminx, tminy, tmaxx, tmaxy in rel_tracks:
                    if pn_l and tn == pn_l:
                        continue
                    need = need_base + hw
                    if px + need < tminx or px - need > tmaxx or py + need < tminy or py - need > tmaxy:
                        continue
                    if _pt_seg_dist_mm(px, py, sx, sy, ex, ey) < need:
                        return False
                for vn, vx, vy, vr in all_vias_obs:
                    if pn_l and vn == pn_l:
                        continue
                    if math.hypot(px - vx, py - vy) < (need_base + vr):
                        return False
            return True

        def _pose_score(
            cx: float,
            cy: float,
            rpads: list[tuple[float, float, float, str]],
            cand_deg: float,
            rbb: tuple[float, float, float, float],
        ) -> float:
            hpwl = 0.0
            for rox, roy, _pr, pn in rpads:
                ancs = net_anchors.get(pn)
                if ancs:
                    px, py = cx + rox, cy + roy
                    hpwl += min(math.hypot(px - ax, py - ay) for ax, ay in ancs)
            # Add gentle attraction to nearest same-layer dangling stub if any
            stub_term = 0.0
            if stub_hints:
                stub_term = 0.35 * min(math.hypot(cx - sx, cy - sy) for sx, sy in stub_hints)
            # Keep test points strictly outside active signal routing corridors
            corridor_pen = 0.0
            if fp_is_tp and tp_corridor_boxes:
                bx0_c, by0_c, bx1_c, by1_c = cx + rbb[0], cy + rbb[1], cx + rbb[2], cy + rbb[3]
                for cb in tp_corridor_boxes:
                    if bx0_c < cb[2] and bx1_c > cb[0] and by0_c < cb[3] and by1_c > cb[1]:
                        corridor_pen += 50.0
                        break
            # Tiny preference for preserving original rotation on exact ties
            rot_tie = 0.0 if abs(((cand_deg - deg_orig + 180.0) % 360.0) - 180.0) < 1.0 else 0.08
            return hpwl + 0.45 * math.hypot(cx - gx, cy - gy) + stub_term + corridor_pen + rot_tie

        best_clean: tuple[float, float, float, float, tuple[float, float, float, float], list[tuple[float, float, float, str]]] | None = None
        best_fallback: tuple[float, float, float, float, tuple[float, float, float, float], list[tuple[float, float, float, str]]] | None = None
        first_clean_ring: int | None = None
        max_r = max(place_x1 - place_x0, place_y1 - place_y0)
        radii: list[float] = [0.0]
        r_cur = 1.0
        while r_cur <= max_r + 2.0:
            radii.append(r_cur)
            r_cur += 1.0 if r_cur < 12.0 else 1.5

        for ring_idx, r_mm in enumerate(radii):
            if first_clean_ring is not None and ring_idx > first_clean_ring + 2:
                break
            n_ang = 1 if r_mm == 0.0 else max(16, min(40, int(round(2.0 * math.pi * r_mm / 1.4))))
            cands = [(gx, gy)] if r_mm == 0.0 else [
                (gx + r_mm * math.cos(i * 2.0 * math.pi / n_ang), gy + r_mm * math.sin(i * 2.0 * math.pi / n_ang))
                for i in range(n_ang)
            ]
            for raw_cx, raw_cy in cands:
                cx, cy = round(raw_cx, 2), round(raw_cy, 2)
                for cand_deg, rbb, rpads in rot_variants:
                    rdx0, rdy0, rdx1, rdy1 = rbb
                    if cx + rdx0 < place_x0 + eff_margin_mm or cx + rdx1 > place_x1 - eff_margin_mm:
                        continue
                    if cy + rdy0 < place_y0 + eff_margin_mm or cy + rdy1 > place_y1 - eff_margin_mm:
                        continue
                    tx0, ty0 = cx + rdx0 - clearance_mm, cy + rdy0 - clearance_mm
                    tx1, ty1 = cx + rdx1 + clearance_mm, cy + rdy1 + clearance_mm
                    if any(not (tx1 < ob[0] or ob[2] < tx0 or ty1 < ob[1] or ob[3] < ty0) for ob in rel_obs):
                        continue
                    sc = _pose_score(cx, cy, rpads, cand_deg, rbb)
                    if _pads_clear_copper(cx, cy, rpads):
                        if first_clean_ring is None:
                            first_clean_ring = ring_idx
                        if best_clean is None or sc < best_clean[0]:
                            best_clean = (sc, cx, cy, cand_deg, rbb, rpads)
                    elif best_fallback is None or sc < best_fallback[0]:
                        best_fallback = (sc, cx, cy, cand_deg, rbb, rpads)

        chosen = best_clean if best_clean is not None else best_fallback
        if chosen is not None:
            _sc, cx, cy, cand_deg, rbb, rpads = chosen
            fp.position = Vector2.from_xy_mm(cx, cy)
            fp.orientation = Angle.from_degrees(cand_deg)
            updated_fps.append(fp)
            obstacle_boxes.append((cx + rbb[0], cy + rbb[1], cx + rbb[2], cy + rbb[3], t_sides))
            # Add newly placed exact pad coordinates as ratsnest anchors for subsequent off-board parts!
            for rox, roy, _pr, pn in rpads:
                if pn:
                    onboard_pads_by_net.setdefault(pn, []).append((cx + rox, cy + roy, t_sides))
            rec: dict[str, Any] = {
                "ref": ref,
                "layer": next(iter(t_sides)) if len(t_sides) == 1 else "THT",
                "pos_mm": [cx, cy],
                "rotation_deg": round(cand_deg, 1),
                "ratsnest_target_mm": [round(gx, 2), round(gy, 2)],
                "copper_clear": best_clean is not None,
            }
            placed_recs.append(rec)

    zones_refilled = False
    orient_rep: dict[str, Any] | None = None
    if updated_fps:
        with live_commit(board, f"KiCad Pilot: place {len(updated_fps)} off-board ratsnest part(s)"):
            board.update_items(updated_fps)
        if optimize_rotation:
            try:
                full = _optimize_orientations_core(
                    board,
                    refs=[r["ref"] for r in placed_recs],
                    include_swaps=True,
                    commit_message="KiCad Pilot: optimize orientations of placed parts",
                )
                orient_rep = _orientation_summary(full)
                rot_by_ref = {c["ref"]: c for c in full.get("changes", [])}
                for rec in placed_recs:
                    ch = rot_by_ref.get(rec["ref"])
                    if ch:
                        rec["rotation_deg"] = ch.get("new_rot", rec["rotation_deg"])
                        if ch.get("new_pos_mm"):
                            rec["pos_mm"] = ch["new_pos_mm"]
            except Exception as exc:  # never fail placement because of the optimizer
                orient_rep = {"error": f"optimize_orientations failed: {exc}"}
        if refill_zones:
            try:
                if board.get_zones():
                    board.refill_zones()
                    zones_refilled = True
            except Exception:
                pass

    route_rep = None
    if route_after and placed_nets:
        route_rep = json.loads(autoroute_nets(net_names=sorted(placed_nets), bus=len(placed_nets) >= 2))

    return json.dumps(
        {
            "status": "ok",
            "placed_count": len(placed_recs),
            "placed": placed_recs,
            "missing": missing,
            "orientation_optimization": orient_rep,
            "deferred_test_points": deferred_tps,
            "deferred_hint": tp_hint,
            "zones_refilled": zones_refilled,
            "route_after": route_rep,
            "undoable": True,
        },
        separators=(",", ":"),
    )


def inspect_subcircuit_context(
    references: list[str],
    search_box_mm: list[float] | None = None,
    margin_mm: float = 12.0,
) -> str:
    """Single-call subcircuit spatial + netlist + DRC context bundle (replaces 10-15 discovery calls).

    Returns Edge.Cuts bounds, project DRC floors, exact pad/body/F.Fab bounding boxes for every
    target footprint (immediately revealing connector mating-edge orientation), all connected signal
    nets with their on-board anchor pad coordinates, and nearby on-board obstacles, zones, and vias.

    Args:
        references: Target footprint references to inspect (e.g. ['J2', 'D4', 'R3', 'R4', 'R5', 'R6']).
        search_box_mm: Optional [x0, y0, x1, y1] region in mm to list nearby on-board obstacles/vias.
            If omitted, automatically centers on the on-board ratsnest anchor centroid ± `margin_mm`.
        margin_mm: Padding around the ratsnest anchor centroid when `search_box_mm` is omitted (default 12 mm).
    """
    import re
    from tools.design_rules import load_project_rules_dict

    _, board = connect()
    edge_bb = _get_board_edge_bbox(board)
    bx0, by0, bx1, by1 = edge_bb if edge_bb else (0.0, 0.0, 0.0, 0.0)
    by_ref = fp_by_ref(board)
    req_set = {r.strip().lower() for r in references if r and r.strip()}

    rules_bundle = load_project_rules_dict(board)
    proj_rules = rules_bundle.get("rules", {})
    compact_rules = {
        k: proj_rules.get(k)
        for k in (
            "min_track_width_mm",
            "min_clearance_mm",
            "min_via_diameter_mm",
            "min_via_drill_mm",
            "min_hole_clearance_mm",
            "min_copper_edge_clearance_mm",
        )
        if k in proj_rules
    }
    compact_rules["netclass_clearance_mm"] = {n: nc.get("clearance_mm") for n, nc in (rules_bundle.get("netclasses") or {}).items()}
    clr_rules = rules_bundle.get("clearance_rules") or {}
    if clr_rules.get("enforced") or clr_rules.get("not_enforced"):
        compact_rules["custom_clearance_rules"] = clr_rules

    targets_out: list[dict[str, Any]] = []
    missing: list[str] = []
    target_nets: set[str] = set()
    _pwr_re = re.compile(r"^(gnd.*|agnd|dgnd|pgnd|vss|unconnected-.*)$", re.IGNORECASE)

    for req in references:
        fp = by_ref.get(req) or next((f for k, f in by_ref.items() if k.lower() == req.lower()), None)
        if fp is None:
            missing.append(req)
            continue
        ref = fp.reference_field.text.value if fp.reference_field else req
        val = fp.value_field.text.value if fp.value_field else ""
        px, py = round(to_mm(fp.position.x), 3), round(to_mm(fp.position.y), 3)
        rot = round(float(fp.orientation.degrees if hasattr(fp.orientation, "degrees") else fp.orientation) % 360.0, 2)
        bb = _fp_bbox_mm(board, fp)
        offboard = bool(edge_bb and not (bx0 <= px <= bx1 and by0 <= py <= by1))

        pads_compact = []
        p_xs, p_ys = [], []
        if fp.definition:
            for p in fp.definition.pads:
                ppx, ppy = round(to_mm(p.position.x), 3), round(to_mm(p.position.y), 3)
                pn = p.net.name if p.net and p.net.name else ""
                ptype = str(getattr(p, "pad_type", "")).split(".")[-1]
                pads_compact.append([str(p.number), pn, ppx, ppy, ptype])
                p_xs.append(ppx)
                p_ys.append(ppy)
                if pn and not _pwr_re.match(pn):
                    target_nets.add(pn)

        pad_bb = (
            [round(min(p_xs), 3), round(min(p_ys), 3), round(max(p_xs), 3), round(max(p_ys), 3)]
            if p_xs
            else [round(v, 3) for v in bb]
        )
        # Compute relative offset from origin to pad centroid & body bbox so connector mating face is obvious
        targets_out.append(
            {
                "ref": ref,
                "value": val,
                "layer": board.get_layer_name(fp.layer) if hasattr(fp, "layer") else "F.Cu",
                "pos_mm": [px, py],
                "rotation_deg": rot,
                "offboard": offboard,
                "bbox_mm": [round(v, 3) for v in bb],
                "pad_bbox_mm": pad_bb,
                "size_mm": [round(bb[2] - bb[0], 3), round(bb[3] - bb[1], 3)],
                "pads": pads_compact,
            }
        )

    # Collect all connected pads on target_nets (including on-board anchors)
    signal_nets: dict[str, list[dict[str, Any]]] = {}
    anchor_pts: list[tuple[float, float]] = []
    for ref, fp in by_ref.items():
        if not fp.definition:
            continue
        is_target = ref.lower() in req_set
        for p in fp.definition.pads:
            pn = p.net.name if p.net and p.net.name else ""
            if pn in target_nets:
                ppx, ppy = round(to_mm(p.position.x), 3), round(to_mm(p.position.y), 3)
                signal_nets.setdefault(pn, []).append(
                    {"ref": ref, "pad": str(p.number), "x_mm": ppx, "y_mm": ppy, "on_target": is_target}
                )
                if not is_target and (not edge_bb or (bx0 <= ppx <= bx1 and by0 <= ppy <= by1)):
                    anchor_pts.append((ppx, ppy))

    # Determine search box for nearby obstacles/zones/vias:
    # Prefer the on-board target footprints' bounding box when targets are already on-board;
    # fall back to on-board ratsnest anchor centroid when targets are off-board.
    onboard_target_bbs = [t["bbox_mm"] for t in targets_out if not t["offboard"]]
    if search_box_mm and len(search_box_mm) == 4:
        sx0, sy0, sx1, sy1 = [float(v) for v in search_box_mm]
    elif onboard_target_bbs:
        sx0 = min(b[0] for b in onboard_target_bbs) - margin_mm
        sy0 = min(b[1] for b in onboard_target_bbs) - margin_mm
        sx1 = max(b[2] for b in onboard_target_bbs) + margin_mm
        sy1 = max(b[3] for b in onboard_target_bbs) + margin_mm
    elif anchor_pts:
        ax = sum(x for x, _ in anchor_pts) / len(anchor_pts)
        ay = sum(y for _, y in anchor_pts) / len(anchor_pts)
        sx0, sy0, sx1, sy1 = ax - margin_mm, ay - margin_mm, ax + margin_mm, ay + margin_mm
    elif edge_bb:
        sx0, sy0, sx1, sy1 = bx0, by0, bx1, by1
    else:
        sx0, sy0, sx1, sy1 = -50.0, -50.0, 50.0, 50.0

    nearby_fps: list[dict[str, Any]] = []
    for ref, fp in by_ref.items():
        if ref.lower() in req_set:
            continue
        bb = _fp_bbox_mm(board, fp)
        if bb[2] < sx0 or bb[0] > sx1 or bb[3] < sy0 or bb[1] > sy1:
            continue
        nearby_fps.append(
            {
                "ref": ref,
                "value": fp.value_field.text.value if fp.value_field else "",
                "bbox_mm": [round(v, 2) for v in bb],
            }
        )

    nearby_zones: list[dict[str, Any]] = []
    for z in board.get_zones():
        znet = z.net.name if getattr(z, "net", None) and z.net.name else None
        bb = board.get_item_bounding_box(z)
        zbb = None
        if bb:
            zx0, zy0 = to_mm(bb.pos.x), to_mm(bb.pos.y)
            zx1, zy1 = zx0 + to_mm(bb.size.x), zy0 + to_mm(bb.size.y)
            if zx1 < sx0 or zx0 > sx1 or zy1 < sy0 or zy0 > sy1:
                continue
            zbb = [round(zx0, 2), round(zy0, 2), round(zx1, 2), round(zy1, 2)]
        zlyrs = []
        for lid in getattr(z, "layers", []) or []:
            try:
                zlyrs.append(board.get_layer_name(int(lid)))
            except Exception:
                zlyrs.append(str(lid))
        nearby_zones.append({"net": znet, "is_keepout": not bool(znet), "layers": zlyrs, "bbox_mm": zbb})

    nearby_vias: list[list[Any]] = []
    for v in board.get_vias():
        vx, vy = to_mm(v.position.x), to_mm(v.position.y)
        if sx0 <= vx <= sx1 and sy0 <= vy <= sy1:
            vn = v.net.name if v.net and v.net.name else ""
            nearby_vias.append([vn, round(vx, 2), round(vy, 2)])

    return json.dumps(
        {
            "status": "ok",
            "board_edge_bbox_mm": [round(v, 3) for v in edge_bb] if edge_bb else None,
            "board_size_mm": [round(bx1 - bx0, 2), round(by1 - by0, 2)] if edge_bb else None,
            "copper_layers": int(board.get_copper_layer_count()),
            "design_rules": compact_rules,
            "targets": targets_out,
            "missing": missing,
            "signal_nets": signal_nets,
            "search_box_mm": [round(sx0, 2), round(sy0, 2), round(sx1, 2), round(sy1, 2)],
            "nearby_footprints": nearby_fps[:40],
            "nearby_zones": nearby_zones[:20],
            "nearby_vias_count": len(nearby_vias),
            "nearby_vias_sample": nearby_vias[:30],
        },
        separators=(",", ":"),
    )


# ---------------------------------------------------------------------------
# Orientation / pair-swap optimizer + deferred test-point placement
# ---------------------------------------------------------------------------

try:  # numpy is optional: every hot loop has a pure-Python fallback
    import numpy as _np  # type: ignore
except Exception:  # pragma: no cover - numpy is a hard dep in practice
    _np = None

_TP_REF_RE = re.compile(r"^TP\d*$|^TP\d", re.IGNORECASE)
_REF_PREFIX_RE = re.compile(r"^[A-Za-z_]+")
# Ref prefixes that are safe to auto-rotate (passives, discretes, small regulators). Connectors,
# switches, mounting holes etc. carry mechanical intent and are only rotated when explicitly listed.
_ORIENT_PREFIXES = {"R", "C", "D", "F", "L", "FB", "Q", "U", "Y", "LED", "Z", "ZD", "TVS", "RN", "VR", "RV", "X"}
_ORIENT_CROSS_PENALTY_MM = 5.0
_ORIENT_PLANE_NET_WEIGHT = 0.25


def _is_test_point_ref(ref: str) -> bool:
    return bool(ref) and bool(_TP_REF_RE.match(ref.strip()))


def _fp_is_locked(fp) -> bool:
    lk = getattr(fp, "locked", False)
    if isinstance(lk, bool):
        return lk
    try:
        return int(lk) == int(LockedState.LS_LOCKED)
    except Exception:
        return bool(lk)


def _segments_properly_cross(
    p1: tuple[float, float], p2: tuple[float, float], q1: tuple[float, float], q2: tuple[float, float], eps: float = 1e-6
) -> bool:
    """True when two segments cross at an interior point (touching / shared endpoints / colinear do NOT count)."""

    def _ccw(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    d1, d2 = _ccw(p1, p2, q1), _ccw(p1, p2, q2)
    d3, d4 = _ccw(q1, q2, p1), _ccw(q1, q2, p2)
    return ((d1 > eps and d2 < -eps) or (d1 < -eps and d2 > eps)) and ((d3 > eps and d4 < -eps) or (d3 < -eps and d4 > eps))


def _count_airwire_crossings(wires: list[tuple[str, tuple[float, float], tuple[float, float]]]) -> int:
    """Count crossings between airwires of *different* nets. wires: [(net, (x1, y1), (x2, y2)), ...]."""
    n = 0
    for i in range(len(wires)):
        ni, a1, a2 = wires[i]
        for j in range(i + 1, len(wires)):
            nj, b1, b2 = wires[j]
            if ni == nj:
                continue
            if max(a1[0], a2[0]) < min(b1[0], b2[0]) or max(b1[0], b2[0]) < min(a1[0], a2[0]):
                continue
            if max(a1[1], a2[1]) < min(b1[1], b2[1]) or max(b1[1], b2[1]) < min(a1[1], a2[1]):
                continue
            if _segments_properly_cross(a1, a2, b1, b2):
                n += 1
    return n


def _cross_count_vs_arrays(x1, y1, x2, y2, net_id, OX1, OY1, OX2, OY2, ONET) -> int:
    """Count proper crossings of segment (x1,y1)-(x2,y2) against an array bundle of other segments (diff nets only)."""
    if OX1 is None or len(OX1) == 0:
        return 0
    eps = 1e-6
    if _np is not None:
        d1 = (x2 - x1) * (OY1 - y1) - (y2 - y1) * (OX1 - x1)
        d2 = (x2 - x1) * (OY2 - y1) - (y2 - y1) * (OX2 - x1)
        d3 = (OX2 - OX1) * (y1 - OY1) - (OY2 - OY1) * (x1 - OX1)
        d4 = (OX2 - OX1) * (y2 - OY1) - (OY2 - OY1) * (x2 - OX1)
        m = (((d1 > eps) & (d2 < -eps)) | ((d1 < -eps) & (d2 > eps))) & (
            ((d3 > eps) & (d4 < -eps)) | ((d3 < -eps) & (d4 > eps))
        )
        m &= ONET != net_id
        return int(m.sum())
    n = 0
    for k in range(len(OX1)):
        if ONET[k] == net_id:
            continue
        if _segments_properly_cross((x1, y1), (x2, y2), (OX1[k], OY1[k]), (OX2[k], OY2[k])):
            n += 1
    return n


def _pt_seg_dist_vec(px: float, py: float, SX, SY, EX, EY):
    """Vectorized point->segment distances (numpy) or list fallback."""
    if _np is not None:
        vx, vy = EX - SX, EY - SY
        l2 = vx * vx + vy * vy
        with _np.errstate(divide="ignore", invalid="ignore"):
            t = _np.where(l2 > 1e-12, ((px - SX) * vx + (py - SY) * vy) / _np.where(l2 > 1e-12, l2, 1.0), 0.0)
        t = _np.clip(t, 0.0, 1.0)
        return _np.hypot(px - (SX + t * vx), py - (SY + t * vy))
    return [_pt_seg_dist_mm(px, py, SX[i], SY[i], EX[i], EY[i]) for i in range(len(SX))]


def _arr(vals: list[float]):
    return _np.asarray(vals, dtype=float) if _np is not None else list(vals)


def _side_bits(sides: set[str]) -> int:
    return (1 if "F.Cu" in sides else 0) | (2 if "B.Cu" in sides else 0)


def _optimize_orientations_core(
    board,
    refs: list[str] | None = None,
    region_box_mm: list[float] | None = None,
    include_swaps: bool = True,
    dry_run: bool = False,
    max_parts: int = 200,
    max_pads: int = 3,
    any_prefix: bool = False,
    commit_message: str = "KiCad Pilot: optimize orientations",
) -> dict[str, Any]:
    """Greedy 0/90/180/270 rotation + same-type pair-swap optimizer (see `optimize_orientations`)."""
    t_start = time.perf_counter()
    edge_bb = _get_board_edge_bbox(board)
    max_pads = max(2, min(int(max_pads), 8))
    refs_set = {r.strip() for r in refs} if refs else None
    region = None
    if region_box_mm is not None and len(region_box_mm) == 4:
        region = (
            min(region_box_mm[0], region_box_mm[2]),
            min(region_box_mm[1], region_box_mm[3]),
            max(region_box_mm[0], region_box_mm[2]),
            max(region_box_mm[1], region_box_mm[3]),
        )

    # --- Net registry -----------------------------------------------------------------------
    net_ids: dict[str, int] = {}

    def _nid(name: str, empty_id: int) -> int:
        if not name:
            return empty_id
        if name not in net_ids:
            net_ids[name] = len(net_ids)
        return net_ids[name]

    plane_nets: set[str] = set()
    try:
        for z in board.get_zones():
            try:
                if hasattr(z, "is_rule_area") and z.is_rule_area():
                    continue
            except Exception:
                pass
            zn = z.net.name if getattr(z, "net", None) and z.net.name else ""
            if zn:
                plane_nets.add(zn)
    except Exception:
        pass

    # --- Tracks / vias (fixed copper) ---------------------------------------------------------
    trk_sx: list[float] = []
    trk_sy: list[float] = []
    trk_ex: list[float] = []
    trk_ey: list[float] = []
    trk_hw: list[float] = []
    trk_net: list[int] = []
    trk_side: list[int] = []
    endpoints_by_net: dict[str, list[tuple[float, float]]] = {}
    try:
        tracks = list(board.get_tracks())
    except Exception:
        tracks = []
    for tr in tracks:
        if not isinstance(tr, Track) and not hasattr(tr, "start"):
            continue
        if isinstance(tr, ArcTrack):
            continue
        tn = tr.net.name if getattr(tr, "net", None) and tr.net.name else ""
        try:
            lname = board.get_layer_name(int(tr.layer))
        except Exception:
            lname = "F.Cu"
        sx, sy, ex, ey = to_mm(tr.start.x), to_mm(tr.start.y), to_mm(tr.end.x), to_mm(tr.end.y)
        trk_sx.append(sx)
        trk_sy.append(sy)
        trk_ex.append(ex)
        trk_ey.append(ey)
        trk_hw.append(to_mm(tr.width) * 0.5)
        trk_net.append(_nid(tn, -3))
        trk_side.append(1 if lname == "F.Cu" else (2 if lname == "B.Cu" else 0))
        if tn:
            endpoints_by_net.setdefault(tn, []).extend([(sx, sy), (ex, ey)])
    via_x: list[float] = []
    via_y: list[float] = []
    via_r: list[float] = []
    via_net: list[int] = []
    try:
        vias = list(board.get_vias())
    except Exception:
        vias = []
    for v in vias:
        vn = v.net.name if getattr(v, "net", None) and v.net.name else ""
        via_x.append(to_mm(v.position.x))
        via_y.append(to_mm(v.position.y))
        try:
            via_r.append(to_mm(v.diameter) * 0.5)
        except Exception:
            via_r.append(0.3)
        via_net.append(_nid(vn, -3))
        if vn:
            endpoints_by_net.setdefault(vn, []).append((via_x[-1], via_y[-1]))
    TSX, TSY, TEX, TEY = _arr(trk_sx), _arr(trk_sy), _arr(trk_ex), _arr(trk_ey)
    THW, TNET, TSIDE = _arr(trk_hw), _arr(trk_net), _arr(trk_side)
    VX, VY, VR, VNET = _arr(via_x), _arr(via_y), _arr(via_r), _arr(via_net)

    # --- Parts ---------------------------------------------------------------------------------
    parts: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for fp in board.get_footprints():
        ref = fp.reference_field.text.value if fp.reference_field else ""
        if not ref:
            continue
        px, py = to_mm(fp.position.x), to_mm(fp.position.y)
        try:
            bb = _fp_bbox_mm(board, fp)
        except Exception:
            bb = (px - 1.0, py - 1.0, px + 1.0, py + 1.0)
        sides = _fp_copper_sides(board, fp)
        pads: list[list[Any]] = []
        for p in (fp.definition.pads if fp.definition else []):
            pn = p.net.name if getattr(p, "net", None) and p.net.name else ""
            try:
                sz = p.padstack.copper_layers[0].size
                pr = max(to_mm(sz.x), to_mm(sz.y)) * 0.5
            except Exception:
                pr = 0.45
            pads.append([to_mm(p.position.x), to_mm(p.position.y), max(pr, 0.2), pn])
        if pads:
            cx = 0.5 * (min(q[0] for q in pads) + max(q[0] for q in pads))
            cy = 0.5 * (min(q[1] for q in pads) + max(q[1] for q in pads))
        else:
            cx, cy = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
        onboard = edge_bb is None or (edge_bb[0] <= cx <= edge_bb[2] and edge_bb[1] <= cy <= edge_bb[3])
        try:
            fp_name = str(fp.definition.id.name) if fp.definition and fp.definition.id else ""
        except Exception:
            fp_name = ""
        prefix_m = _REF_PREFIX_RE.match(ref)
        prefix = prefix_m.group(0).upper() if prefix_m else ""
        parts.append(
            {
                "ref": ref,
                "fp": fp,
                "pos": (px, py),
                "rot": float(fp.orientation.degrees),
                "c": (cx, cy),
                "pads": pads,
                "bb": bb,
                "sides": sides,
                "sbits": _side_bits(sides),
                "fp_name": fp_name,
                "prefix": prefix,
                "onboard": onboard,
                "movable": False,
            }
        )

    by_idx_ref = {p["ref"]: i for i, p in enumerate(parts)}
    movable_idx: list[int] = []
    for i, p in enumerate(parts):
        ref = p["ref"]
        if refs_set is not None and ref not in refs_set:
            continue
        reason = ""
        n_pads = len([q for q in p["pads"]])
        if _fp_is_locked(p["fp"]):
            reason = "locked"
        elif _is_test_point_ref(ref):
            reason = "test_point"
        elif not p["onboard"]:
            reason = "off_board"
        elif n_pads < 2 or n_pads > max_pads:
            reason = f"pad_count_{n_pads}"
        elif not any_prefix and p["prefix"] not in _ORIENT_PREFIXES:
            reason = f"prefix_{p['prefix'] or '?'}"
        elif (
            refs_set is None
            and p["prefix"] in ("L", "T")
            and (p["bb"][2] - p["bb"][0]) * (p["bb"][3] - p["bb"][1]) >= 25.0
        ):
            reason = "large_magnetic"
        elif region is not None and not (region[0] <= p["c"][0] <= region[2] and region[1] <= p["c"][1] <= region[3]):
            reason = "outside_region"
        else:
            for x, y, r, pn in p["pads"]:
                if any(math.hypot(x - ex, y - ey) <= r + 0.05 for ex, ey in endpoints_by_net.get(pn, ()) if pn):
                    reason = "routed"
                    break
        if reason:
            if refs_set is not None:
                skipped.append({"ref": ref, "reason": reason})
            continue
        if len(movable_idx) >= max_parts:
            skipped.append({"ref": ref, "reason": "max_parts"})
            continue
        p["movable"] = True
        movable_idx.append(i)
    if refs_set is not None:
        for r in sorted(refs_set):
            if r not in by_idx_ref:
                skipped.append({"ref": r, "reason": "not_found"})

    # --- Pads registry (onboard parts only) ----------------------------------------------------
    PX: list[float] = []
    PY: list[float] = []
    P_part: list[int] = []
    P_net: list[str] = []
    part_pids: list[list[int]] = [[] for _ in parts]
    net_pads: dict[str, list[int]] = {}
    for k, p in enumerate(parts):
        if not p["onboard"]:
            continue
        for q_i, (x, y, r, pn) in enumerate(p["pads"]):
            gid = len(PX)
            PX.append(x)
            PY.append(y)
            P_part.append(k)
            P_net.append(pn)
            part_pids[k].append(gid)
            if pn and not pn.lower().startswith("unconnected-"):
                net_pads.setdefault(pn, []).append(gid)
    routable_nets = {n for n, ids in net_pads.items() if len({P_part[g] for g in ids}) >= 2}
    _gnd_re = re.compile(r"^(gnd.*|vss.*|agnd.*|dgnd.*|pgnd.*)$", re.IGNORECASE)
    _pwr_rail_re = re.compile(r"^(\+?\d+(\.\d+)?v.*|vcc.*|vdd.*|vin.*|vbus.*)$", re.IGNORECASE)
    routed_power_nets: set[str] = set()
    for _n, _gids in net_pads.items():
        if _gnd_re.match(_n.strip()):
            plane_nets.add(_n)
        elif _n not in plane_nets and _pwr_rail_re.match(_n.strip()):
            routed_power_nets.add(_n)
        elif len(_gids) >= 12 and _n not in routed_power_nets:
            plane_nets.add(_n)
    routable_pids = [g for n in routable_nets for g in net_pads[n]]

    def _nearest(gid: int, override: dict[int, tuple[float, float]]) -> int | None:
        net = P_net[gid]
        if net not in routable_nets:
            return None
        x, y = override.get(gid, (PX[gid], PY[gid]))
        me = P_part[gid]
        best, best_d = None, float("inf")
        for j in net_pads[net]:
            if P_part[j] == me:
                continue
            jx, jy = override.get(j, (PX[j], PY[j]))
            d = (jx - x) * (jx - x) + (jy - y) * (jy - y)
            if d < best_d:
                best_d, best = d, j
        return best

    target: dict[int, int] = {}
    wires: dict[tuple[int, int], str] = {}

    def _recompute_wires() -> None:
        target.clear()
        wires.clear()
        for g in routable_pids:
            j = _nearest(g, {})
            if j is not None:
                target[g] = j
                wires[(min(g, j), max(g, j))] = P_net[g]

    def _wire_weight(net: str) -> float:
        if net in plane_nets:
            return _ORIENT_PLANE_NET_WEIGHT
        if net in routed_power_nets:
            return 0.85
        return 1.0

    def _global_totals() -> tuple[float, int, float]:
        segs = [(n, (PX[a], PY[a]), (PX[b], PY[b])) for (a, b), n in wires.items()]
        length = sum(_wire_weight(n) * math.hypot(p2[0] - p1[0], p2[1] - p1[1]) for n, p1, p2 in segs)
        sig = [s for s in segs if s[0] not in plane_nets]
        if _np is not None and len(sig) > 40:
            OX1 = _np.array([s[1][0] for s in sig])
            OY1 = _np.array([s[1][1] for s in sig])
            OX2 = _np.array([s[2][0] for s in sig])
            OY2 = _np.array([s[2][1] for s in sig])
            ON = _np.array([_nid(s[0], -1) for s in sig])
            cr2 = sum(
                _cross_count_vs_arrays(s[1][0], s[1][1], s[2][0], s[2][1], _nid(s[0], -1), OX1, OY1, OX2, OY2, ON) for s in sig
            )
            crossings = cr2 // 2
        else:
            crossings = _count_airwire_crossings(sig)
        return length + _ORIENT_CROSS_PENALTY_MM * crossings, crossings, length

    # --- Part geometry under a candidate pose --------------------------------------------------
    def _pose(k: int, tc: tuple[float, float], delta: float):
        p = parts[k]
        c0, c1 = p["c"]
        new_pads = []
        for x, y, r, pn in p["pads"]:
            rx, ry = _rotate_offset_kicad(x - c0, y - c1, delta) if delta else (x - c0, y - c1)
            new_pads.append((tc[0] + rx, tc[1] + ry, r, pn))
        b = p["bb"]
        corners = [
            _rotate_offset_kicad(cx_ - c0, cy_ - c1, delta) if delta else (cx_ - c0, cy_ - c1)
            for cx_, cy_ in ((b[0], b[1]), (b[2], b[1]), (b[0], b[3]), (b[2], b[3]))
        ]
        nbb = (
            tc[0] + min(c[0] for c in corners),
            tc[1] + min(c[1] for c in corners),
            tc[0] + max(c[0] for c in corners),
            tc[1] + max(c[1] for c in corners),
        )
        return new_pads, nbb

    def _make_ctx(S: list[int]) -> dict[str, Any]:
        s_set = set(S)
        s_pids = {g for k in S for g in part_pids[k]}
        inbound = [g for g, t in target.items() if g not in s_pids and t in s_pids]
        others = [(a, b, n) for (a, b), n in wires.items() if a not in s_pids and b not in s_pids and n not in plane_nets]
        obs = [
            (j, parts[j]["bb"], parts[j]["sbits"])
            for j in range(len(parts))
            if j not in s_set and parts[j]["onboard"]
        ]
        ctx: dict[str, Any] = {"S": S, "s_pids": s_pids, "inbound": inbound, "obs": obs}
        if others:
            ctx["OX1"] = _arr([PX[a] for a, _b, _n in others])
            ctx["OY1"] = _arr([PY[a] for a, _b, _n in others])
            ctx["OX2"] = _arr([PX[b] for _a, b, _n in others])
            ctx["OY2"] = _arr([PY[b] for _a, b, _n in others])
            ctx["ON"] = _arr([_nid(n, -1) for _a, _b, n in others])
        else:
            ctx["OX1"] = ctx["OY1"] = ctx["OX2"] = ctx["OY2"] = ctx["ON"] = None
        return ctx

    def _cost(ctx: dict[str, Any], poses: dict[int, tuple[tuple[float, float], float]]) -> tuple[float, int]:
        override: dict[int, tuple[float, float]] = {}
        geoms: dict[int, tuple[list, tuple]] = {}
        for k, (tc, d) in poses.items():
            npads, nbb = _pose(k, tc, d)
            geoms[k] = (npads, nbb)
            for gid, (x, y, _r, _pn) in zip(part_pids[k], npads):
                override[gid] = (x, y)
        inc: dict[tuple[int, int], str] = {}
        for g in ctx["s_pids"]:
            j = _nearest(g, override)
            if j is not None:
                inc[(min(g, j), max(g, j))] = P_net[g]
        for g in ctx["inbound"]:
            t = target[g]
            inc[(min(g, t), max(g, t))] = P_net[g]

        def _xy(g: int) -> tuple[float, float]:
            return override.get(g, (PX[g], PY[g]))

        cost = 0.0
        crossings = 0
        inc_list = []
        for (a, b), n in inc.items():
            (x1, y1), (x2, y2) = _xy(a), _xy(b)
            cost += _wire_weight(n) * math.hypot(x2 - x1, y2 - y1)
            if n not in plane_nets:
                nid = _nid(n, -1)
                inc_list.append((n, (x1, y1), (x2, y2)))
                crossings += _cross_count_vs_arrays(
                    x1, y1, x2, y2, nid, ctx["OX1"], ctx["OY1"], ctx["OX2"], ctx["OY2"], ctx["ON"]
                )
        crossings += _count_airwire_crossings(inc_list)
        cost += _ORIENT_CROSS_PENALTY_MM * crossings

        # Self-pad-loop penalty: penalize any non-plane airwire (including routed power rails like +3.3V/+12V!)
        # that passes directly over ANOTHER pad of the same part (prevents power-over-GND loops that trap F.Cu GND islands!)
        for k, (npads, _nbb) in geoms.items():
            if len(npads) < 2:
                continue
            kpids = part_pids[k]
            for idx_a, gid_a in enumerate(kpids):
                net_a = P_net[gid_a]
                if not net_a or net_a in plane_nets:
                    continue
                tgt_b = _nearest(gid_a, override)
                if tgt_b is None:
                    continue
                ax, ay = _xy(gid_a)
                bx, by = _xy(tgt_b)
                if math.hypot(bx - ax, by - ay) < 0.2:
                    continue
                for idx_o, (ox, oy, orad, _opn) in enumerate(npads):
                    if idx_o == idx_a:
                        continue
                    if _pt_seg_dist_mm(ox, oy, ax, ay, bx, by) < (orad + 0.35):
                        cost += 4.5
                        break

        # Courtyard overlap / Edge.Cuts / foreign copper penalties
        S = list(poses.keys())
        for idx_k, k in enumerate(S):
            npads, nbb = geoms[k]
            sb = parts[k]["sbits"]
            boxes = [(o_bb, o_sb) for _j, o_bb, o_sb in ctx["obs"]]
            boxes += [(geoms[k2][1], parts[k2]["sbits"]) for k2 in S[idx_k + 1:]]
            for o_bb, o_sb in boxes:
                if not (o_sb & sb):
                    continue
                ox = min(nbb[2], o_bb[2]) - max(nbb[0], o_bb[0]) - 0.05
                oy = min(nbb[3], o_bb[3]) - max(nbb[1], o_bb[1]) - 0.05
                if ox > 0 and oy > 0:
                    cost += 50.0 + 30.0 * ox * oy
            if edge_bb is not None:
                excess = (
                    max(0.0, edge_bb[0] - nbb[0])
                    + max(0.0, edge_bb[1] - nbb[1])
                    + max(0.0, nbb[2] - edge_bb[2])
                    + max(0.0, nbb[3] - edge_bb[3])
                )
                if excess > 0.01:
                    cost += 200.0 + 50.0 * excess
            for x, y, r, pn in npads:
                pnid = net_ids.get(pn, -1) if pn else -1
                if trk_sx:
                    dd = _pt_seg_dist_vec(x, y, TSX, TSY, TEX, TEY)
                    if _np is not None:
                        hits = (dd < (r + THW + 0.1)) & (TNET != pnid) & ((TSIDE.astype(int) & sb) > 0)
                        cost += 40.0 * int(hits.sum())
                    else:
                        cost += 40.0 * sum(
                            1
                            for t in range(len(dd))
                            if dd[t] < r + trk_hw[t] + 0.1 and trk_net[t] != pnid and (trk_side[t] & sb)
                        )
                if via_x:
                    if _np is not None:
                        vd = _np.hypot(VX - x, VY - y)
                        cost += 40.0 * int(((vd < r + VR + 0.1) & (VNET != pnid)).sum())
                    else:
                        cost += 40.0 * sum(
                            1
                            for t in range(len(via_x))
                            if math.hypot(via_x[t] - x, via_y[t] - y) < r + via_r[t] + 0.1 and via_net[t] != pnid
                        )
        return cost, crossings

    changes: dict[str, dict[str, Any]] = {}

    def _apply(k: int, tc: tuple[float, float], delta: float, gain: float, swapped_with: str | None = None) -> None:
        p = parts[k]
        npads, nbb = _pose(k, tc, delta)
        c0, c1 = p["c"]
        ox, oy = p["pos"][0] - c0, p["pos"][1] - c1
        rx, ry = _rotate_offset_kicad(ox, oy, delta) if delta else (ox, oy)
        rec = changes.setdefault(
            p["ref"],
            {"ref": p["ref"], "old_rot": round(p["rot"] % 360.0, 1), "old_pos_mm": [round(p["pos"][0], 3), round(p["pos"][1], 3)],
             "swapped_with": None, "delta_cost_mm": 0.0, "_orig_pos": p["pos"], "_orig_rot": p["rot"]},
        )
        p["pos"] = (tc[0] + rx, tc[1] + ry)
        p["rot"] = (p["rot"] + delta) % 360.0
        p["c"] = tc
        p["pads"] = [[x, y, r, pn] for x, y, r, pn in npads]
        p["bb"] = nbb
        for gid, (x, y, _r, _pn) in zip(part_pids[k], npads):
            PX[gid], PY[gid] = x, y
        rec["new_rot"] = round(p["rot"] % 360.0, 1)
        rec["new_pos_mm"] = [round(p["pos"][0], 3), round(p["pos"][1], 3)]
        rec["delta_cost_mm"] = round(rec["delta_cost_mm"] - gain, 3)
        if swapped_with:
            rec["swapped_with"] = swapped_with if rec["swapped_with"] in (None, swapped_with) else rec["swapped_with"]

    _recompute_wires()
    cost_before, cross_before, len_before = _global_totals()

    # Candidate swap pairs (same footprint type, same side, <= 6 mm apart, sharing >= 1 net)
    pairs: list[tuple[int, int]] = []
    if include_swaps:
        for ii in range(len(movable_idx)):
            a = movable_idx[ii]
            pa = parts[a]
            nets_a = {q[3] for q in pa["pads"] if q[3]}
            for jj in range(ii + 1, len(movable_idx)):
                b = movable_idx[jj]
                pb = parts[b]
                if pa["fp_name"] != pb["fp_name"] or pa["sbits"] != pb["sbits"] or pa["prefix"] != pb["prefix"]:
                    continue
                if len(pa["pads"]) != len(pb["pads"]):
                    continue
                if math.hypot(pa["c"][0] - pb["c"][0], pa["c"][1] - pb["c"][1]) > 6.0:
                    continue
                if not (nets_a & {q[3] for q in pb["pads"] if q[3]}):
                    continue
                pairs.append((a, b))

    min_gain = 0.05
    passes_run = 0
    deltas = (0.0, 90.0, 180.0, 270.0)
    for _pass in range(3):
        passes_run += 1
        improved = False
        for a, b in pairs:
            ctx = _make_ctx([a, b])
            ca, cb = parts[a]["c"], parts[b]["c"]
            base, _ = _cost(ctx, {a: (ca, 0.0), b: (cb, 0.0)})
            best = None
            for da in deltas:
                for db in deltas:
                    c_, _x = _cost(ctx, {a: (cb, da), b: (ca, db)})
                    if best is None or c_ < best[0]:
                        best = (c_, da, db)
            if best is not None and best[0] < base - min_gain:
                gain = base - best[0]
                ra, rb = parts[a]["ref"], parts[b]["ref"]
                _apply(a, cb, best[1], gain / 2.0, swapped_with=rb)
                _apply(b, ca, best[2], gain / 2.0, swapped_with=ra)
                _recompute_wires()
                improved = True
        for k in movable_idx:
            ctx = _make_ctx([k])
            ck = parts[k]["c"]
            base, _ = _cost(ctx, {k: (ck, 0.0)})
            best = None
            for d in deltas[1:]:
                c_, _x = _cost(ctx, {k: (ck, d)})
                if best is None or c_ < best[0]:
                    best = (c_, d)
            if best is not None and best[0] < base - min_gain:
                _apply(k, ck, best[1], base - best[0])
                _recompute_wires()
                improved = True
        if not improved:
            break

    cost_after, cross_after, len_after = _global_totals()

    # Drop no-op records (e.g. rotated 4x90 back to start)
    out_changes = []
    to_update = []
    for ref, rec in changes.items():
        p = parts[by_idx_ref[ref]]
        moved = math.hypot(p["pos"][0] - rec["_orig_pos"][0], p["pos"][1] - rec["_orig_pos"][1]) > 1e-4
        rotated = abs(((p["rot"] - rec["_orig_rot"] + 180.0) % 360.0) - 180.0) > 0.01
        if not (moved or rotated):
            continue
        fp = p["fp"]
        if not dry_run:
            fp.orientation = Angle.from_degrees(p["rot"])
            fp.position = Vector2.from_xy_mm(round(p["pos"][0], 4), round(p["pos"][1], 4))
            to_update.append(fp)
        out_changes.append({k: v for k, v in rec.items() if not k.startswith("_")})

    applied = False
    if to_update and not dry_run:
        with live_commit(board, commit_message):
            board.update_items(to_update)
        applied = True

    return {
        "status": "ok",
        "dry_run": bool(dry_run),
        "applied": applied,
        "candidates": len(movable_idx),
        "swap_pairs_considered": len(pairs),
        "passes": passes_run,
        "changes": out_changes,
        "total_cost_before_mm": round(cost_before, 3),
        "total_cost_after_mm": round(cost_after, 3),
        "airwire_length_before_mm": round(len_before, 3),
        "airwire_length_after_mm": round(len_after, 3),
        "crossings_before": cross_before,
        "crossings_after": cross_after,
        "skipped": skipped[:60],
        "elapsed_s": round(time.perf_counter() - t_start, 3),
        "undoable": applied,
    }


def optimize_orientations(
    refs: list[str] | None = None,
    region_box_mm: list[float] | None = None,
    include_swaps: bool = True,
    dry_run: bool = False,
    max_parts: int = 200,
    max_pads: int = 3,
) -> str:
    """Fix backwards / mis-rotated passives and swapped pull-up pairs by greedy 0/90/180/270 rotation + pair swaps.

    For every unlocked, unrouted, on-board footprint with 2..max_pads pads (R, C, D, F, L, FB, Q, U, Y... by default;
    any prefix when `refs` is given) tries each cardinal rotation about its pad-hull center (same side), scoring
    cost = airwire length (pad -> nearest same-net pad on another footprint) + 5 mm x airwire crossings (different nets)
    + heavy penalties for courtyard overlap, leaving Edge.Cuts, or landing a pad on a different-net track/via.
    Same-footprint passives within 6 mm sharing a net (e.g. SCL/SDA pull-ups to +3.3V) are also tried swapped.
    Greedy passes (<= 3) until no improvement; applied in one undoable commit unless dry_run.

    Args:
        refs: Optional list of references to optimize (default: all eligible parts on the board).
        region_box_mm: Optional [x0, y0, x1, y1] box; only parts whose center lies inside are considered.
        include_swaps: Try position swaps between same-type nearby passives sharing a net (default True).
        dry_run: Report proposed changes without modifying the board.
        max_parts: Cap on the number of parts optimized (default 200).
        max_pads: Max pad count of parts considered (2..8, default 3 = 2-pin passives + SOT-23).
    """
    _, board = connect()
    rep = _optimize_orientations_core(
        board,
        refs=refs,
        region_box_mm=region_box_mm,
        include_swaps=include_swaps,
        dry_run=dry_run,
        max_parts=max_parts,
        max_pads=max_pads,
        any_prefix=bool(refs),
    )
    return json.dumps(rep, separators=(",", ":"))


def _orientation_summary(rep: dict[str, Any]) -> dict[str, Any]:
    return {
        "changed": [
            {k: c.get(k) for k in ("ref", "old_rot", "new_rot", "swapped_with", "delta_cost_mm")} for c in rep.get("changes", [])
        ],
        "total_cost_before_mm": rep.get("total_cost_before_mm"),
        "total_cost_after_mm": rep.get("total_cost_after_mm"),
        "crossings_before": rep.get("crossings_before"),
        "crossings_after": rep.get("crossings_after"),
        "elapsed_s": rep.get("elapsed_s"),
    }


# ----------------------------- deferred test points ---------------------------------------------

def _dogleg_45(ax: float, ay: float, bx: float, by: float) -> list[tuple[float, float, float, float]]:
    """Straight or 45-degree dogleg path from A to B as a list of segments (diagonal first, then orthogonal)."""
    dx, dy = bx - ax, by - ay
    adx, ady = abs(dx), abs(dy)
    if adx < 1e-6 or ady < 1e-6 or abs(adx - ady) < 1e-6:
        return [(ax, ay, bx, by)]
    d = min(adx, ady)
    mx, my = ax + math.copysign(d, dx), ay + math.copysign(d, dy)
    return [(ax, ay, mx, my), (mx, my, bx, by)]


def _seg_seg_min_dist(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    return _seg_seg_dist(a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3])


def place_test_points(
    refs: list[str] | None = None,
    max_stub_mm: float = 6.0,
    min_clearance_mm: float = 1.0,
    dry_run: bool = False,
    route_stub: bool = True,
    grid_mm: float = 0.5,
) -> str:
    """Place test points AFTER routing into open space next to their net's existing copper, then stub them in.

    For each TP (default: every TP* footprint sitting off-board), collects the net's existing copper (tracks,
    pads, vias), searches a `grid_mm` grid within `max_stub_mm` of it for positions whose courtyard keeps
    >= `min_clearance_mm` from all foreign-net tracks, vias, pads and courtyards, stays inside Edge.Cuts and
    outside rule-area keepouts, preferring open space (max distance to foreign copper) and short stubs.
    Optionally draws a straight / 45-degree stub on the TP's copper side at the anchor track's width.

    Args:
        refs: Test point references to place (default: all off-board TP* footprints).
        max_stub_mm: Maximum stub length from the TP pad to its net's copper (default 6 mm).
        min_clearance_mm: Courtyard clearance to foreign copper / courtyards (default 1.0 mm).
        dry_run: Report positions without modifying the board.
        route_stub: Draw the stub track(s) from the nearest same-net copper to the TP pad (default True).
        grid_mm: Candidate search grid pitch (default 0.5 mm).
    """
    _, board = connect()
    rep = _place_test_points_core(board, refs, max_stub_mm, min_clearance_mm, dry_run, route_stub, grid_mm)
    return json.dumps(rep, separators=(",", ":"))


def _place_test_points_core(
    board,
    refs: list[str] | None,
    max_stub_mm: float,
    min_clearance_mm: float,
    dry_run: bool,
    route_stub: bool,
    grid_mm: float,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    edge_bb = _get_board_edge_bbox(board)
    if edge_bb is None:
        return {"status": "error", "error": "Could not determine Edge.Cuts board outline."}
    grid_mm = max(0.1, float(grid_mm))
    by_ref = fp_by_ref(board)

    def _center_onboard(fp) -> bool:
        b = _fp_bbox_mm(board, fp)
        cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
        return edge_bb[0] <= cx <= edge_bb[2] and edge_bb[1] <= cy <= edge_bb[3]

    missing: list[str] = []
    if refs:
        tp_refs = [r for r in refs if r in by_ref]
        missing = [r for r in refs if r not in by_ref]
    else:
        tp_refs = sorted(
            (r for r, fp in by_ref.items() if _is_test_point_ref(r) and not _center_onboard(fp)),
            key=lambda s: (len(s), s),
        )
    if not tp_refs:
        return {"status": "ok", "placed": [], "missing": missing, "note": "No off-board test points to place."}
    tp_set = set(tp_refs)

    # --- Copper inventory -----------------------------------------------------------------------
    # segments: [net, layer_name, sx, sy, ex, ey, hw, track_obj]
    segs: list[list[Any]] = []
    for tr in board.get_tracks():
        if isinstance(tr, ArcTrack) or not hasattr(tr, "start"):
            continue
        try:
            lname = board.get_layer_name(int(tr.layer))
        except Exception:
            lname = "F.Cu"
        segs.append(
            [tr.net.name if getattr(tr, "net", None) and tr.net.name else "", lname,
             to_mm(tr.start.x), to_mm(tr.start.y), to_mm(tr.end.x), to_mm(tr.end.y), to_mm(tr.width) * 0.5, tr]
        )
    # circles: [net, x, y, r, side_bits, kind, obj]
    circles: list[list[Any]] = []
    for v in board.get_vias():
        try:
            vr = to_mm(v.diameter) * 0.5
        except Exception:
            vr = 0.3
        circles.append([v.net.name if getattr(v, "net", None) and v.net.name else "", to_mm(v.position.x), to_mm(v.position.y), vr, 3, "via", v])
    # boxes: [x0, y0, x1, y1, nets_set, side_bits]
    boxes: list[list[Any]] = []
    for ref, fp in by_ref.items():
        if ref in tp_set or not _center_onboard(fp):
            continue
        sb = _side_bits(_fp_copper_sides(board, fp))
        nets = set()
        for p in (fp.definition.pads if fp.definition else []):
            pn = p.net.name if getattr(p, "net", None) and p.net.name else ""
            nets.add(pn)
            try:
                sz = p.padstack.copper_layers[0].size
                pr = max(to_mm(sz.x), to_mm(sz.y)) * 0.5
            except Exception:
                pr = 0.45
            circles.append([pn, to_mm(p.position.x), to_mm(p.position.y), max(pr, 0.2), sb, "pad", p])
        b = _fp_bbox_mm(board, fp)
        boxes.append([b[0], b[1], b[2], b[3], nets, sb])
    keepouts: list[tuple[float, float, float, float]] = []
    for z in board.get_zones():
        try:
            is_rule = z.is_rule_area() if hasattr(z, "is_rule_area") else not (getattr(z, "net", None) and z.net.name)
        except Exception:
            is_rule = False
        if not is_rule:
            continue
        bb = board.get_item_bounding_box(z)
        if bb:
            zx0, zy0 = to_mm(bb.pos.x), to_mm(bb.pos.y)
            keepouts.append((zx0, zy0, zx0 + to_mm(bb.size.x), zy0 + to_mm(bb.size.y)))

    from tools.autoroute import _extract_keepout_polys, _pt_seg_dist, _seg_hits_keepouts
    from tools.codesign import _point_in_poly
    from tools.ipc_client import temp_board_snapshot

    ko_polys: list[dict[str, Any]] = []
    try:
        with temp_board_snapshot(board) as tp_ko_snap:
            ko_polys = _extract_keepout_polys(tp_ko_snap.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        ko_polys = []

    placed: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    updated_fps: list[Any] = []
    new_tracks: list[Any] = []
    stub_clear_mm = 0.2

    for ref in tp_refs:
        fp = by_ref[ref]
        pads = list(fp.definition.pads) if fp.definition else []
        tp_net = ""
        for p in pads:
            if getattr(p, "net", None) and p.net.name:
                tp_net = p.net.name
                break
        if not tp_net:
            failed.append({"ref": ref, "reason": "test point pad has no net"})
            continue
        fx, fy = to_mm(fp.position.x), to_mm(fp.position.y)
        pad0 = next((p for p in pads if getattr(p, "net", None) and p.net.name == tp_net), pads[0])
        pad_off = (to_mm(pad0.position.x) - fx, to_mm(pad0.position.y) - fy)
        b = _fp_bbox_mm(board, fp)
        # courtyard circle relative to the TP pad center
        bc_off = (0.5 * (b[0] + b[2]) - fx - pad_off[0], 0.5 * (b[1] + b[3]) - fy - pad_off[1])
        R = 0.5 * max(b[2] - b[0], b[3] - b[1])
        tp_sides = _fp_copper_sides(board, fp)
        tp_sides_set = set(tp_sides)
        tp_sb = _side_bits(tp_sides)
        net_l = tp_net

        same_segs = [s for s in segs if s[0] == net_l]
        same_circ = [c for c in circles if c[0] == net_l and c[5] in ("pad", "via")]
        if not same_segs and not same_circ:
            failed.append({"ref": ref, "net": tp_net, "reason": "net has no existing copper on the board (route first)"})
            continue
        foreign_segs = [s for s in segs if s[0] != net_l or not s[0]]
        foreign_circ = [c for c in circles if c[0] != net_l or not c[0]]

        xs = [s[2] for s in same_segs] + [s[4] for s in same_segs] + [c[1] for c in same_circ]
        ys = [s[3] for s in same_segs] + [s[5] for s in same_segs] + [c[2] for c in same_circ]
        gx0 = max(edge_bb[0], min(xs) - max_stub_mm)
        gx1 = min(edge_bb[2], max(xs) + max_stub_mm)
        gy0 = max(edge_bb[1], min(ys) - max_stub_mm)
        gy1 = min(edge_bb[3], max(ys) + max_stub_mm)
        gx0 = math.floor(gx0 / grid_mm) * grid_mm
        gy0 = math.floor(gy0 / grid_mm) * grid_mm
        nx = int((gx1 - gx0) / grid_mm) + 1
        ny = int((gy1 - gy0) / grid_mm) + 1
        if nx * ny > 400_000:
            failed.append({"ref": ref, "net": tp_net, "reason": "search area too large"})
            continue

        cand: list[tuple[float, float, float, float, tuple[str, int]]] = []  # (score, x, y, stub_len, anchor)
        for iy in range(ny):
            py = gy0 + iy * grid_mm
            for ix in range(nx):
                px = gx0 + ix * grid_mm
                ccx, ccy = px + bc_off[0], py + bc_off[1]
                if ccx - R < edge_bb[0] + 0.3 or ccx + R > edge_bb[2] - 0.3 or ccy - R < edge_bb[1] + 0.3 or ccy + R > edge_bb[3] - 0.3:
                    continue
                if any(not (ccx + R < k[0] or ccx - R > k[2] or ccy + R < k[1] or ccy - R > k[3]) for k in keepouts):
                    continue
                if ko_polys and any(
                    (k["layers"] is None or bool(tp_sides_set & k["layers"]))
                    and not (
                        ccx + R + 0.1 < k["bbox"][0]
                        or ccx - R - 0.1 > k["bbox"][2]
                        or ccy + R + 0.1 < k["bbox"][1]
                        or ccy - R - 0.1 > k["bbox"][3]
                    )
                    and (
                        _point_in_poly(ccx, ccy, k["pts"])
                        or any(
                            _pt_seg_dist(ccx, ccy, a[0], a[1], b[0], b[1]) < R + 0.1
                            for a, b in zip(k["pts"], k["pts"][1:] + k["pts"][:1])
                        )
                    )
                    for k in ko_polys
                ):
                    continue
                # stub length to same-net copper
                best_stub, anchor = float("inf"), ("", -1)
                for si, s in enumerate(same_segs):
                    d = _pt_seg_dist_mm(px, py, s[2], s[3], s[4], s[5])
                    if d < best_stub:
                        best_stub, anchor = d, ("seg", si)
                for ci, c in enumerate(same_circ):
                    d = math.hypot(px - c[1], py - c[2])
                    if d < best_stub:
                        best_stub, anchor = d, ("circ", ci)
                if best_stub > max_stub_mm:
                    continue
                slack = float("inf")
                ok = True
                for s in foreign_segs:
                    need = R + s[6] + min_clearance_mm
                    if ccx + need < min(s[2], s[4]) or ccx - need > max(s[2], s[4]) or ccy + need < min(s[3], s[5]) or ccy - need > max(s[3], s[5]):
                        slack = min(slack, 3.0)
                        continue
                    sl = _pt_seg_dist_mm(ccx, ccy, s[2], s[3], s[4], s[5]) - need
                    if sl < 0:
                        ok = False
                        break
                    slack = min(slack, sl)
                if not ok:
                    continue
                for c in foreign_circ:
                    sl = math.hypot(ccx - c[1], ccy - c[2]) - (R + c[3] + min_clearance_mm)
                    if sl < 0:
                        ok = False
                        break
                    slack = min(slack, sl)
                if not ok:
                    continue
                for bx0, by0, bx1, by1, nets, bsb in boxes:
                    if not (bsb & tp_sb):
                        continue
                    gap = 0.25 if net_l in nets else min_clearance_mm
                    ddx = max(bx0 - ccx, 0.0, ccx - bx1)
                    ddy = max(by0 - ccy, 0.0, ccy - by1)
                    sl = math.hypot(ddx, ddy) - (R + gap)
                    if sl < 0:
                        ok = False
                        break
                    slack = min(slack, sl)
                if not ok:
                    continue
                score = 0.6 * best_stub - min(slack, 2.0)
                cand.append((score, px, py, best_stub, anchor))

        if not cand:
            failed.append({"ref": ref, "net": tp_net, "reason": f"no clear spot within {max_stub_mm} mm of net copper"})
            continue
        cand.sort(key=lambda c: c[0])

        def _stub_plan(px: float, py: float, anchor: tuple[str, int]):
            kind, ai = anchor
            if kind == "seg":
                s = same_segs[ai]
                vx, vy = s[4] - s[2], s[5] - s[3]
                l2 = vx * vx + vy * vy
                t = 0.0 if l2 < 1e-12 else max(0.0, min(1.0, ((px - s[2]) * vx + (py - s[3]) * vy) / l2))
                ax, ay = s[2] + t * vx, s[3] + t * vy
                layer = s[1] if s[1] in tp_sides else None
                return ax, ay, layer, max(s[6] * 2.0, 0.2), s[7]
            c = same_circ[ai]
            layer = None
            for ln, bit in (("F.Cu", 1), ("B.Cu", 2)):
                if (tp_sb & bit) and (c[4] & bit):
                    layer = ln
                    break
            if same_segs:
                ws = sorted(round(min(max(s[6] * 2.0, 0.2), 1.5), 3) for s in same_segs)
                pad_w = ws[len(ws) // 2]
            else:
                pad_w = 0.25
            return c[1], c[2], layer, pad_w, c[6]

        def _stub_clear(path, layer: str, hw: float) -> bool:
            bit = 1 if layer == "F.Cu" else 2
            for seg in path:
                if math.hypot(seg[2] - seg[0], seg[3] - seg[1]) < 1e-6:
                    continue
                if ko_polys and _seg_hits_keepouts((seg[0], seg[1]), (seg[2], seg[3]), layer, hw, ko_polys):
                    return False
                for s in foreign_segs:
                    if s[1] != layer:
                        continue
                    if _seg_seg_min_dist(seg, (s[2], s[3], s[4], s[5])) < hw + s[6] + stub_clear_mm:
                        return False
                for c in foreign_circ:
                    if not (c[4] & bit):
                        continue
                    if _pt_seg_dist_mm(c[1], c[2], seg[0], seg[1], seg[2], seg[3]) < hw + c[3] + stub_clear_mm:
                        return False
            return True

        chosen = None
        for sc, px, py, stub_len, anchor in cand[:1000]:
            ax, ay, layer, width, aobj = _stub_plan(px, py, anchor)
            path = _dogleg_45(ax, ay, px, py)
            if layer is not None and _stub_clear(path, layer, width * 0.5):
                chosen = (sc, px, py, stub_len, anchor, ax, ay, layer, width, aobj, path, True)
                break
        if chosen is None:
            sc, px, py, stub_len, anchor = cand[0]
            ax, ay, layer, width, aobj = _stub_plan(px, py, anchor)
            chosen = (sc, px, py, stub_len, anchor, ax, ay, layer, width, aobj, _dogleg_45(ax, ay, px, py), False)
        sc, px, py, stub_len, anchor, ax, ay, layer, width, aobj, path, stub_ok = chosen

        new_fx, new_fy = px - pad_off[0], py - pad_off[1]
        rec: dict[str, Any] = {
            "ref": ref,
            "net": tp_net,
            "pos_mm": [round(new_fx, 3), round(new_fy, 3)],
            "pad_mm": [round(px, 3), round(py, 3)],
            "stub_start_mm": [round(ax, 3), round(ay, 3)],
            "stub_length_mm": round(stub_len, 3),
            "stub_layer": layer,
            "stub_path_clear": stub_ok,
            "score": round(sc, 3),
        }
        stub_drawn = False
        if not dry_run:
            fp.position = Vector2.from_xy_mm(round(new_fx, 4), round(new_fy, 4))
            updated_fps.append(fp)
            if route_stub and stub_ok and layer is not None and stub_len > 0.01:
                net_obj = getattr(aobj, "net", None)
                if layer == "F.Cu":
                    from kipy.board_types import BoardLayer

                    layer_id = BoardLayer.BL_F_Cu
                else:
                    from kipy.board_types import BoardLayer

                    layer_id = BoardLayer.BL_B_Cu
                for seg in path:
                    if math.hypot(seg[2] - seg[0], seg[3] - seg[1]) < 1e-3:
                        continue
                    t = Track()
                    if net_obj is not None:
                        t.net = net_obj
                    t.layer = layer_id
                    t.width = from_mm(width)
                    t.start = Vector2.from_xy_mm(seg[0], seg[1])
                    t.end = Vector2.from_xy_mm(seg[2], seg[3])
                    new_tracks.append(t)
                stub_drawn = True
        rec["stub_routed"] = stub_drawn
        if not stub_drawn:
            rec["hint"] = (
                "Stub not drawn: " + ("dry run" if dry_run else ("needs a via / different layer" if layer is None else "route manually"))
                + f" from {rec['stub_start_mm']} to {rec['pad_mm']}."
            )
        placed.append(rec)
        # Register the placed TP (+ stub) as obstacles for subsequent test points
        ccx, ccy = px + bc_off[0], py + bc_off[1]
        boxes.append([ccx - R, ccy - R, ccx + R, ccy + R, {tp_net}, tp_sb])
        circles.append([tp_net, px, py, R, tp_sb, "pad", pad0])
        if layer is not None:
            for seg in path:
                segs.append([tp_net, layer, seg[0], seg[1], seg[2], seg[3], width * 0.5, aobj])

    applied = False
    if not dry_run and (updated_fps or new_tracks):
        with live_commit(board, f"KiCad Pilot: place {len(updated_fps)} test point(s)"):
            if updated_fps:
                board.update_items(updated_fps)
            if new_tracks:
                board.create_items(new_tracks)
        applied = True

    return {
        "status": "ok",
        "dry_run": bool(dry_run),
        "applied": applied,
        "placed": placed,
        "failed": failed,
        "missing": missing,
        "stubs_created": len(new_tracks),
        "elapsed_s": round(time.perf_counter() - t_start, 3),
        "undoable": applied,
    }


def optimize_cluster_layout(
    refs: list[str] | None = None,
    anchor_ref: str | None = None,
    allow_translate: bool = True,
    move_test_points_to_perimeter: bool = True,
    max_shift_mm: float = 4.0,
    dry_run: bool = False,
) -> str:
    """Jointly optimize cluster component placement, rotation, and corridor-aware test-point perimeter positioning.

    Eliminates backwards component rotations (e.g. fuse/diode wrap-around U-turns), untangles
    coupled subcircuit passives (e.g. I2C pull-ups R20/R21 + decoupling caps around U9) via
    2-pass Gauss-Seidel coordinate descent + pair swaps, and relocates test points (TP*) sitting
    inside active signal routing corridors onto the clean outer perimeter of their subcircuit.
    Strictly enforces zero courtyard collisions, locked footprints, Edge.Cuts boundaries, and keepouts.

    Args:
        refs: Optional explicit list of footprint references to optimize. If omitted and `anchor_ref`
            is given, automatically gathers the 1-hop non-GND/non-global-rail neighbors of `anchor_ref`
            plus nearby decoupling passives and test points.
        anchor_ref: Optional anchor IC/connector reference (e.g. 'U9') around which to gather and sort the cluster.
        allow_translate: Evaluate local micro-shifts, pin-aligned slots, and pair swaps in addition to
            cardinal rotations (default True).
        move_test_points_to_perimeter: Relocate unlocked TP* footprints out of active signal routing
            corridors onto the clean outer perimeter (default True).
        max_shift_mm: Maximum translation radius from each non-TP component's starting position in mm (default 4.0).
        dry_run: If True, compute and return proposed moves and metrics without modifying the board.
    """
    t_start = time.perf_counter()
    _, board = connect()
    by_ref = fp_by_ref(board)
    board_bbox = _get_board_edge_bbox(board)

    def _onboard(bb: tuple[float, float, float, float]) -> bool:
        if board_bbox is None:
            return True
        cx, cy = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
        return board_bbox[0] <= cx <= board_bbox[2] and board_bbox[1] <= cy <= board_bbox[3]

    # Snapshot all on-board footprints into uniform metadata dicts
    fp_meta: dict[str, dict[str, Any]] = {}
    net_to_refs: dict[str, set[str]] = {}
    for ref, fp in by_ref.items():
        if not ref:
            continue
        bb = _fp_bbox_mm(board, fp)
        if not _onboard(bb):
            continue
        val = fp.value_field.text.value if getattr(fp, "value_field", None) and fp.value_field.text else ""
        fp_name = str(fp.definition.id.name) if fp.definition and getattr(fp.definition, "id", None) else ""
        sides = _fp_copper_sides(board, fp)
        pads: list[dict[str, Any]] = []
        fp_nets: set[str] = set()
        for p in (fp.definition.pads if fp.definition else []):
            pn = p.net.name if getattr(p, "net", None) and p.net.name else ""
            try:
                sz = p.padstack.copper_layers[0].size
                pr = max(to_mm(sz.x), to_mm(sz.y)) * 0.5
            except Exception:
                pr = 0.45
            pads.append(
                {
                    "num": str(getattr(p, "number", "") or ""),
                    "net": pn,
                    "x_mm": to_mm(p.position.x),
                    "y_mm": to_mm(p.position.y),
                    "radius_mm": max(pr, 0.2),
                }
            )
            if pn and not pn.lower().startswith("unconnected-"):
                fp_nets.add(pn)
                net_to_refs.setdefault(pn, set()).add(ref)
        fp_meta[ref] = {
            "ref": ref,
            "fp": fp,
            "value": val,
            "footprint": fp_name,
            "x_mm": to_mm(fp.position.x),
            "y_mm": to_mm(fp.position.y),
            "rotation_deg": float(fp.orientation.degrees) % 360.0,
            "bbox": bb,
            "sides": sides,
            "locked": _fp_is_locked(fp),
            "pads": pads,
            "nets": fp_nets,
            "is_test_point": is_test_point(ref, val, fp_name),
        }

    # Global high-fanout rails (GND or nets spanning >= 10 footprints)
    global_nets = {
        n for n, rset in net_to_refs.items() if is_gnd_net(n) or len(rset) >= 10
    }

    missing: list[str] = []
    target_refs: set[str] = set()
    context_refs: set[str] = set()

    if anchor_ref and anchor_ref not in fp_meta:
        return json.dumps({"status": "error", "error": f"Anchor footprint '{anchor_ref}' not found on board."})

    def _box_gap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
        return math.hypot(max(0.0, b[0] - a[2], a[0] - b[2]), max(0.0, b[1] - a[3], a[1] - b[3]))

    if refs is not None:
        for r in refs:
            if r in fp_meta:
                target_refs.add(r)
            else:
                missing.append(r)
        if anchor_ref and anchor_ref in fp_meta:
            context_refs.add(anchor_ref)
    elif anchor_ref:
        anc = fp_meta[anchor_ref]
        context_refs.add(anchor_ref)
        # 1-hop non-GND, non-global-rail neighbors of anchor_ref
        for n in anc["nets"]:
            if n in global_nets:
                continue
            for nb in net_to_refs.get(n, ()):
                if nb != anchor_ref and nb in fp_meta:
                    target_refs.add(nb)
        # Nearby passives and test points sharing any non-GND net with anchor_ref or its 1-hop neighbors
        cluster_non_gnd_nets = {
            n
            for r in (target_refs | {anchor_ref})
            for n in fp_meta[r]["nets"]
            if not is_gnd_net(n)
        }
        for ref, m in fp_meta.items():
            if ref == anchor_ref or ref in target_refs:
                continue
            if not (m["nets"] & cluster_non_gnd_nets):
                continue
            if _box_gap(m["bbox"], anc["bbox"]) <= 8.0 and (m["is_test_point"] or len(m["pads"]) <= 3):
                target_refs.add(ref)
    else:
        for ref, m in fp_meta.items():
            if m["locked"]:
                context_refs.add(ref)
            else:
                target_refs.add(ref)

    if not target_refs:
        return json.dumps(
            {
                "status": "ok",
                "dry_run": bool(dry_run),
                "applied": False,
                "anchor_ref": anchor_ref,
                "cluster_refs": [],
                "missing": missing,
                "moves": [],
                "moved_count": 0,
                "wirelength_before_mm": 0.0,
                "wirelength_after_mm": 0.0,
                "crossings_before": 0,
                "crossings_after": 0,
                "tps_relocated": 0,
                "note": "No movable target footprints found for cluster optimization.",
                "elapsed_s": round(time.perf_counter() - t_start, 3),
                "undoable": False,
            },
            separators=(",", ":"),
        )

    # Include 1-hop non-GND neighbors of target_refs as locked context anchors so airwires & crossings are exact
    for r in list(target_refs):
        for n in fp_meta[r]["nets"]:
            if is_gnd_net(n):
                continue
            rset = net_to_refs.get(n, ())
            # For global power rails, only pull nearby context anchors within 12 mm so we stay local
            for nb in rset:
                if nb in target_refs or nb not in fp_meta:
                    continue
                if n not in global_nets or _box_gap(fp_meta[nb]["bbox"], fp_meta[r]["bbox"]) <= 12.0:
                    context_refs.add(nb)

    cluster_all = target_refs | context_refs
    cx0 = min(fp_meta[r]["bbox"][0] for r in cluster_all)
    cy0 = min(fp_meta[r]["bbox"][1] for r in cluster_all)
    cx1 = max(fp_meta[r]["bbox"][2] for r in cluster_all)
    cy1 = max(fp_meta[r]["bbox"][3] for r in cluster_all)
    obs_pad = float(max_shift_mm) + 12.0

    solver_parts: list[dict[str, Any]] = []
    for r in sorted(cluster_all):
        m = fp_meta[r]
        is_locked = m["locked"] or (r not in target_refs)
        solver_parts.append(
            {
                "ref": m["ref"],
                "value": m["value"],
                "footprint": m["footprint"],
                "x_mm": m["x_mm"],
                "y_mm": m["y_mm"],
                "rotation_deg": m["rotation_deg"],
                "bbox": m["bbox"],
                "sides": set(m["sides"]),
                "locked": is_locked,
                "pads": list(m["pads"]),
                "is_test_point": m["is_test_point"],
            }
        )

    fixed_obstacles: list[tuple[float, float, float, float, set[str]]] = []
    for r, m in fp_meta.items():
        if r in cluster_all:
            continue
        b = m["bbox"]
        if b[2] < cx0 - obs_pad or b[0] > cx1 + obs_pad or b[3] < cy0 - obs_pad or b[1] > cy1 + obs_pad:
            continue
        fixed_obstacles.append((b[0], b[1], b[2], b[3], set(m["sides"])))

    # Extract keepout zones (rule areas from board.get_zones + polygon keepouts if snapshot available)
    keepouts: list[dict[str, Any]] = []
    try:
        for z in board.get_zones():
            try:
                is_rule = z.is_rule_area() if hasattr(z, "is_rule_area") else not (getattr(z, "net", None) and z.net.name)
            except Exception:
                is_rule = False
            if not is_rule:
                continue
            bb = board.get_item_bounding_box(z)
            if bb:
                zx0, zy0 = to_mm(bb.pos.x), to_mm(bb.pos.y)
                z_layers = set()
                for lid in getattr(z, "layers", []) or []:
                    try:
                        ln = board.get_layer_name(int(lid))
                        if ln in ("F.Cu", "B.Cu"):
                            z_layers.add(ln)
                    except Exception:
                        pass
                keepouts.append(
                    {
                        "bbox": (zx0, zy0, zx0 + to_mm(bb.size.x), zy0 + to_mm(bb.size.y)),
                        "layers": z_layers or {"F.Cu", "B.Cu"},
                    }
                )
    except Exception:
        pass

    try:
        from tools.autoroute import _extract_keepout_polys
        from tools.ipc_client import temp_board_snapshot

        with temp_board_snapshot(board) as snap_path:
            ko_polys = _extract_keepout_polys(snap_path.read_text(encoding="utf-8", errors="replace"))
        if ko_polys:
            # Prefer exact polygons over raw zone AABBs when available
            keepouts = [
                {
                    "pts": k["pts"],
                    "bbox": k["bbox"],
                    "layers": k["layers"] if k["layers"] is not None else {"F.Cu", "B.Cu"},
                }
                for k in ko_polys
            ]
    except Exception:
        pass

    sol = solve_cluster_layout(
        parts=solver_parts,
        fixed_obstacles=fixed_obstacles,
        board_bbox=board_bbox,
        keepouts=keepouts,
        allow_translate=bool(allow_translate),
        move_test_points_to_perimeter=bool(move_test_points_to_perimeter),
        max_shift_mm=float(max_shift_mm),
        anchor_refs=[anchor_ref] if anchor_ref else None,
    )

    applied = False
    updated_fps: list[Any] = []
    if not dry_run and sol["moves"]:
        for m in sol["moves"]:
            fp = by_ref.get(m["ref"])
            if fp is None:
                continue
            fp.position = Vector2.from_xy_mm(float(m["x_mm"]), float(m["y_mm"]))
            fp.orientation = Angle.from_degrees(float(m["rotation_deg"]))
            updated_fps.append(fp)
        if updated_fps:
            with live_commit(board, f"KiCad Pilot: optimize cluster layout ({len(updated_fps)} parts)"):
                board.update_items(updated_fps)
            applied = True

    sol.update(
        {
            "dry_run": bool(dry_run),
            "applied": applied,
            "anchor_ref": anchor_ref,
            "cluster_refs": sorted(target_refs),
            "context_refs": sorted(context_refs - target_refs),
            "missing": missing,
            "elapsed_s": round(time.perf_counter() - t_start, 3),
            "undoable": applied,
        }
    )
    return json.dumps(sol, separators=(",", ":"))


PLACEMENT_TOOLS = [
    get_board_summary,
    get_selected_footprints,
    find_footprints,
    get_net_connections,
    inspect_subcircuit_context,
    select_footprints,
    select_tracks,
    lock_footprints,
    move_footprints,
    move_with_connected_tracks,
    place_near_pin,
    place_offboard_parts,
    optimize_orientations,
    optimize_cluster_layout,
    place_test_points,
    replicate_channel,
    align_and_distribute,
    snap_components_near,
]
