"""Live KiCad 10 placement, selection, pin-facing snapping, connected moves, and channel replication."""

from __future__ import annotations

import json
import math
from typing import Any

from kipy.board_types import FootprintInstance, LockedState, Track
from kipy.geometry import Angle, Vector2
from kipy.proto.board.board_types_pb2 import PadType as _PbPadType
from kipy.util.units import from_mm, to_mm

from tools.ipc_client import connect, fp_by_ref, fp_to_dict, get_board_bounds_mm, live_commit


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
        indent=2,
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
        indent=2,
    )


def find_footprints(query: str, include_pads: bool = False) -> str:
    """Search footprints on the open KiCad board by reference prefix or value substring.

    Args:
        query: Case-insensitive match against reference (e.g. 'U3', 'C', 'R') or value (e.g. '100nF', 'ESP32').
        include_pads: If True, include pad numbers, nets, and coordinates.
    """
    _, board = connect()
    q = query.strip().lower()
    matches = []
    for fp in board.get_footprints():
        ref = (fp.reference_field.text.value if fp.reference_field else "").lower()
        val = (fp.value_field.text.value if fp.value_field else "").lower()
        if q in ref or q in val:
            matches.append(fp_to_dict(fp, board, include_pads=include_pads))
    return json.dumps({"query": query, "count": len(matches), "matches": matches[:50]}, indent=2)


def get_net_connections(net_query: str) -> str:
    """Find all footprints and pads connected to a net (case-insensitive substring match).

    Args:
        net_query: Substring of the net name (e.g. '3V3', 'GND', 'SDA', 'USB').
    """
    _, board = connect()
    q = net_query.strip().lower()
    by_net: dict[str, list[dict[str, Any]]] = {}
    for fp in board.get_footprints():
        if not fp.definition:
            continue
        ref = fp.reference_field.text.value if fp.reference_field else ""
        val = fp.value_field.text.value if fp.value_field else ""
        for p in fp.definition.pads:
            net_name = p.net.name if p.net and p.net.name else ""
            if net_name and q in net_name.lower():
                by_net.setdefault(net_name, []).append(
                    {
                        "reference": ref,
                        "value": val,
                        "pad": p.number,
                        "x_mm": round(to_mm(p.position.x), 3),
                        "y_mm": round(to_mm(p.position.y), 3),
                    }
                )
    return json.dumps({"net_query": net_query, "nets": by_net}, indent=2)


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
        indent=2,
    )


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
        indent=2,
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
    return json.dumps(resp, indent=2)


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
        indent=2,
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
        indent=2,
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

    Args:
        source_refs: Ordered list of template channel references (anchor first).
        target_refs: Ordered list of target channel references matching source_refs 1-to-1.
        anchor_offset_mm: Optional [dx_mm, dy_mm] shift from source_refs[0]; if omitted, uses target_refs[0]'s current position.
        copy_routing: If True (default), clones the source channel's exact internal tracks, widths, layers (F.Cu/B.Cu), and vias.
        reroute: If True (default), nudges blocking vias, routes remaining airwires & collided diff pairs, refills zones, and checks DRC.
    """
    if len(source_refs) != len(target_refs) or len(source_refs) < 2:
        return json.dumps({"status": "error", "error": "source_refs and target_refs must have the same length (>= 2)."})

    import math
    import re
    from kipy.board_types import Track, Via, ViaType
    from kipy.util.units import from_mm
    from tools.autoroute import _diagnose_unrouted_endpoints, autoroute_diff_pairs, autoroute_nets, get_unrouted_nets
    from tools.codesign import _auto_stitch_isolated_gnd_pads, _prune_dangling_track_stubs
    from tools.design_rules import compute_drc_delta, load_project_rules_dict, snapshot_drc_signatures
    from tools.ipc_client import resolve_net

    _POWER_NET_RE = re.compile(r"^(\+?3\.?3v|\+?5v|\+?12v|\+?24v|vcc|vdd|vbat|vbus|vin|vout|gnd.*)$", re.IGNORECASE)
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

    _, board = connect()
    by_ref = fp_by_ref(board)
    missing = [r for r in source_refs + target_refs if r not in by_ref]
    if missing:
        return json.dumps({"status": "error", "error": "Missing footprints", "missing": missing})

    before_drc = snapshot_drc_signatures(board) if reroute else None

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
                indent=2,
            )

    auto_placed_anchor = False
    if anchor_offset_mm and len(anchor_offset_mm) == 2:
        dax, day = sax + float(anchor_offset_mm[0]), say + float(anchor_offset_mm[1])
    else:
        cur_dx, cur_dy = to_mm(dst_anchor.position.x), to_mm(dst_anchor.position.y)
        is_offboard = (
            board_bbox is not None
            and not (board_bbox[0] <= cur_dx <= board_bbox[2] and board_bbox[1] <= cur_dy <= board_bbox[3])
        )
        if is_offboard and board_bbox is not None:
            # Target channel is sitting off-board in the ratsnest! Auto-stack cleanly INSIDE Edge.Cuts adjacent to source!
            bx0, by0, bx1, by1 = board_bbox
            src_boxes = [_fp_bbox_mm(board, by_ref[r]) for r in source_refs]
            scx0, scy0 = min(b[0] for b in src_boxes), min(b[1] for b in src_boxes)
            scx1, scy1 = max(b[2] for b in src_boxes), max(b[3] for b in src_boxes)
            ch_w, ch_h = (scx1 - scx0), (scy1 - scy0)
            step_y = round(ch_h + 1.2, 2)
            step_x = round(ch_w + 1.8, 2)
            ignore_set = set(target_refs)
            obs_boxes = [
                _fp_bbox_mm(board, fp)
                for r, fp in by_ref.items()
                if r not in ignore_set
                and bx0 <= to_mm(fp.position.x) <= bx1
                and by0 <= to_mm(fp.position.y) <= by1
            ]
            # Also avoid netless keepout zones (e.g. RF antenna keepout at top of board)
            for z in board.get_zones():
                try:
                    if z.net is None or not z.net.name:
                        zbb = board.get_item_bounding_box(z)
                        if zbb:
                            zx0, zy0 = to_mm(zbb.pos.x), to_mm(zbb.pos.y)
                            obs_boxes.append((zx0, zy0, zx0 + to_mm(zbb.size.x), zy0 + to_mm(zbb.size.y)))
                except Exception:
                    pass
            chosen_off: tuple[float, float] | None = None
            margin = 1.5
            # Allow stacking aligned with source even when source sits flush against a board edge (e.g. edge terminal blocks!)
            min_x_lim = min(bx0 + margin, scx0 - 0.05)
            max_x_lim = max(bx1 - margin, scx1 + 0.05)
            min_y_lim = min(by0 + margin, scy0 - 0.05)
            max_y_lim = max(by1 - margin, scy1 + 0.05)

            def _fits(ox: float, oy: float) -> bool:
                nx0, ny0, nx1, ny1 = scx0 + ox, scy0 + oy, scx1 + ox, scy1 + oy
                if nx0 < min_x_lim or ny0 < min_y_lim or nx1 > max_x_lim or ny1 > max_y_lim:
                    return False
                for sb in src_boxes:
                    tx0_f, ty0_f, tx1_f, ty1_f = sb[0] + ox - 0.20, sb[1] + oy - 0.20, sb[2] + ox + 0.20, sb[3] + oy + 0.20
                    if any(not (tx1_f < ob[0] or ob[2] < tx0_f or ty1_f < ob[1] or ob[3] < ty0_f) for ob in obs_boxes):
                        return False
                return True

            for k in range(1, 8):
                for ox, oy in ((0.0, -k * step_y), (0.0, k * step_y), (k * step_x, 0.0), (-k * step_x, 0.0)):
                    if _fits(ox, oy):
                        chosen_off = (ox, oy)
                        break
                if chosen_off is not None:
                    break
            # Fine vertical scan fallback if quantized multiples of step_y hit an obstacle
            if chosen_off is None:
                max_span_y = max(by1 - by0, 40.0)
                for dist in [round(ch_h + 0.6 + i * 1.5, 2) for i in range(int(max_span_y / 1.5) + 1)]:
                    for oy in (-dist, dist):
                        if _fits(0.0, oy):
                            chosen_off = (0.0, oy)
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
                    indent=2,
                )
        else:
            dax, day = cur_dx, cur_dy
    shift_x, shift_y = dax - sax, day - say

    # 1) Build exact 1-to-1 pad net map (source net -> target net) & source channel bounding box
    src_to_dst_net: dict[str, str] = {}
    src_pad_pts: list[tuple[float, float]] = []
    target_channel_nets: set[str] = set()
    old_pad_pts: list[tuple[float, float, str]] = []

    for sref, tref in zip(source_refs, target_refs):
        sfp = by_ref[sref]
        tfp = by_ref[tref]
        spads = {str(p.number): p for p in (sfp.definition.pads if sfp.definition else [])}
        tpads = {str(p.number): p for p in (tfp.definition.pads if tfp.definition else [])}
        for pnum, sp in spads.items():
            src_pad_pts.append((to_mm(sp.position.x), to_mm(sp.position.y)))
            sn = sp.net.name if sp.net and sp.net.name else ""
            tp = tpads.get(pnum)
            tn = tp.net.name if tp and tp.net and tp.net.name else ""
            if sn and tn:
                src_to_dst_net[sn] = tn
            if tn and tn.upper() != "GND":
                target_channel_nets.add(tn)
        if tfp.definition:
            for p in tfp.definition.pads:
                pn = p.net.name if p.net and p.net.name else ""
                old_pad_pts.append((to_mm(p.position.x), to_mm(p.position.y), pn))

    sx0 = min(p[0] for p in src_pad_pts) - 3.0
    sx1 = max(p[0] for p in src_pad_pts) + 3.0
    sy0 = min(p[1] for p in src_pad_pts) - 3.0
    sy1 = max(p[1] for p in src_pad_pts) + 3.0

    # 2) Snapshot template channel tracks & vias (exact widths, exact F.Cu/B.Cu layers, exact via sizes!)
    template_tracks: list[tuple[str, int, float, float, float, float, float]] = []
    template_vias: list[tuple[str, float, float, float, float]] = []
    template_width_by_dst_net: dict[str, float] = {}
    all_board_nets: set[str] = set()

    for tr in board.get_tracks():
        if not isinstance(tr, Track) or not tr.net or not tr.net.name:
            continue
        sn = tr.net.name
        all_board_nets.add(sn)
        if not copy_routing or sn not in src_to_dst_net or sn.upper() == "GND":
            continue
        x1, y1 = to_mm(tr.start.x), to_mm(tr.start.y)
        x2, y2 = to_mm(tr.end.x), to_mm(tr.end.y)
        w = round(to_mm(tr.width), 4)
        # Always record the actual trace width touching any source pad (e.g. 2.0mm on D8.1 +12V!)
        dn = src_to_dst_net[sn]
        if any(math.hypot(x1 - px, y1 - py) < 1.5 or math.hypot(x2 - px, y2 - py) < 1.5 for px, py in src_pad_pts):
            if w > template_width_by_dst_net.get(dn, 0.0):
                template_width_by_dst_net[dn] = w
        # Keep segments inside source channel bbox (skip board-wide >1.4mm main power trunks from cloning)
        if _POWER_NET_RE.match(sn) and w > 1.4:
            continue
        in_box = (sx0 <= x1 <= sx1 and sy0 <= y1 <= sy1) and (sx0 <= x2 <= sx1 and sy0 <= y2 <= sy1)
        if in_box:
            template_tracks.append((dn, int(tr.layer), w, x1, y1, x2, y2))
            if w > template_width_by_dst_net.get(dn, 0.0):
                template_width_by_dst_net[dn] = w

    for v in board.get_vias():
        if not v.net or not v.net.name:
            continue
        sn = v.net.name
        if not copy_routing or sn not in src_to_dst_net or sn.upper() == "GND":
            continue
        vx, vy = to_mm(v.position.x), to_mm(v.position.y)
        if sx0 <= vx <= sx1 and sy0 <= vy <= sy1:
            template_vias.append(
                (src_to_dst_net[sn], vx, vy, round(to_mm(v.diameter), 4), round(to_mm(v.drill_diameter), 4))
            )

    # 3) Move target footprints into exact replicated poses
    updated = []
    for sref, tref in zip(source_refs, target_refs):
        sfp = by_ref[sref]
        tfp = by_ref[tref]
        rel_x = to_mm(sfp.position.x) - sax
        rel_y = to_mm(sfp.position.y) - say
        tfp.position = Vector2.from_xy_mm(dax + rel_x, day + rel_y)
        tfp.orientation = Angle.from_degrees(sfp.orientation.degrees)
        updated.append(tfp)

    with live_commit(board, f"KiCad Pilot: replicate channel {source_refs[0]} -> {target_refs[0]}"):
        board.update_items(updated)

    vias_nudged = 0
    vias_removed = 0
    cloned_tracks_cnt = 0
    cloned_vias_cnt = 0
    collided_foreign_nets: set[str] = set()
    reroute_report = None

    if copy_routing or reroute:
        from tools.ipc_client import resolve_layer
        f_cu_layer = resolve_layer(board, "F.Cu")
        b_cu_layer = resolve_layer(board, "B.Cu")
        by_ref_after = fp_by_ref(board)
        # (px, py, rad, net, is_pth, pad_layer)
        new_pads: list[tuple[float, float, float, str, bool, int]] = []
        for r in target_refs:
            fp_a = by_ref_after.get(r)
            if not fp_a or not fp_a.definition:
                continue
            fp_layer = int(fp_a.layer) if hasattr(fp_a, "layer") else f_cu_layer
            for p in fp_a.definition.pads:
                pn = p.net.name if p.net and p.net.name else ""
                try:
                    sz = p.padstack.copper_layers[0].size
                    rad = max(to_mm(sz.x), to_mm(sz.y)) * 0.5
                except Exception:
                    rad = 0.65
                is_pth = False
                try:
                    pt_s = str(p.pad_type or "").upper()
                    is_pth = ("PTH" in pt_s) or ("NPTH" in pt_s) or (getattr(p.padstack, "drill", None) is not None and to_mm(p.padstack.drill.diameter.x) > 0.05)
                except Exception:
                    is_pth = False
                new_pads.append((to_mm(p.position.x), to_mm(p.position.y), max(rad, 0.45), pn, is_pth, fp_layer))

        tx0, tx1 = sx0 + shift_x, sx1 + shift_x
        ty0, ty1 = sy0 + shift_y, sy1 + shift_y

        # 4) Rip old stale internal target-channel copper inside target bbox (NEVER rip >1.4mm main power trunks!)
        if copy_routing and template_tracks:
            stale_internal: list[Any] = []
            for tr in board.get_tracks():
                if not isinstance(tr, Track) or not tr.net:
                    continue
                tn = tr.net.name
                if tn not in target_channel_nets:
                    continue
                if _POWER_NET_RE.match(tn) and to_mm(tr.width) > 1.4:
                    continue
                x1, y1 = to_mm(tr.start.x), to_mm(tr.start.y)
                x2, y2 = to_mm(tr.end.x), to_mm(tr.end.y)
                if tn.startswith("Net-(") or (
                    (tx0 <= x1 <= tx1 and ty0 <= y1 <= ty1) and (tx0 <= x2 <= tx1 and ty0 <= y2 <= ty1)
                ):
                    stale_internal.append(tr)
            for v in board.get_vias():
                if v.net and v.net.name in target_channel_nets:
                    vx, vy = to_mm(v.position.x), to_mm(v.position.y)
                    if tx0 <= vx <= tx1 and ty0 <= vy <= ty1:
                        stale_internal.append(v)
            if stale_internal:
                with live_commit(board, f"KiCad Pilot: replace {len(stale_internal)} old channel item(s)"):
                    board.remove_items(stale_internal)

            # 5) CLONE exact template tracks & vias (exact widths, exact F.Cu/B.Cu layers!) onto target channel
            to_clone: list[Any] = []
            cloned_via_pts: list[tuple[float, float, float, str]] = []
            for dn, layer_id, w_mm, x1, y1, x2, y2 in template_tracks:
                net_obj = resolve_net(board, dn)
                if net_obj is None:
                    continue
                tr = Track()
                tr.net = net_obj
                tr.layer = layer_id
                tr.width = from_mm(w_mm)
                tr.start = Vector2.from_xy_mm(round(x1 + shift_x, 4), round(y1 + shift_y, 4))
                tr.end = Vector2.from_xy_mm(round(x2 + shift_x, 4), round(y2 + shift_y, 4))
                to_clone.append(tr)
                cloned_tracks_cnt += 1
            for dn, vx, vy, vd, vdr in template_vias:
                net_obj = resolve_net(board, dn)
                if net_obj is None:
                    continue
                nvx, nvy = round(vx + shift_x, 4), round(vy + shift_y, 4)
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

        if reroute:
            # 6) Delete any standalone GND stitching via blocking the target channel corridor or colliding with pads!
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
                    vnet != pnet and math.hypot(vx - px, vy - py) < (prad + vrad + 0.35)
                    for px, py, prad, pnet, _, _ in new_pads
                )
                in_corridor = (tx0 <= vx <= tx1 and ty0 <= vy <= ty1)
                if vnet.upper() == "GND" and (hit_pad or in_corridor):
                    # Safe to delete standalone GND stitching vias (isolated islands get re-stitched cleanly at end)
                    if not any(math.hypot(vx - gx, vy - gy) < 0.35 for gx, gy in gnd_track_pts):
                        vias_to_remove.append(v)
                        vias_removed += 1
                elif hit_pad and vnet:
                    collided_foreign_nets.add(vnet)

            if vias_to_remove:
                with live_commit(board, f"KiCad Pilot: delete {len(vias_to_remove)} blocking GND stitching via(s)"):
                    board.remove_items(vias_to_remove)

            # 7) Layer-aware foreign track collision detection against BOTH landed pads AND cloned through-vias!
            #    (Catches B.Cu tracks like Dosing_PH+ sitting directly under a newly cloned Dosing_2 via!)
            collided_track_ids: set[str] = set()
            for tr in board.get_tracks():
                if not isinstance(tr, Track) or not tr.net:
                    continue
                tnet = tr.net.name
                if not tnet or tnet.upper() == "GND" or tnet in target_channel_nets:
                    continue
                tlayer = int(tr.layer)
                sx, sy = to_mm(tr.start.x), to_mm(tr.start.y)
                ex, ey = to_mm(tr.end.x), to_mm(tr.end.y)
                tw = to_mm(tr.width) * 0.5
                hit = False
                for px, py, prad, pnet, is_pth, pad_layer in new_pads:
                    if tnet == pnet:
                        continue
                    if not is_pth and tlayer != pad_layer:
                        continue
                    if _pt_seg_dist(px, py, sx, sy, ex, ey) < (prad + tw + 0.25):
                        hit = True
                        break
                if not hit:
                    for vx, vy, vrad, vnet in locals().get("cloned_via_pts", []):
                        if tnet != vnet and _pt_seg_dist(vx, vy, sx, sy, ex, ey) < (vrad + tw + 0.25):
                            hit = True
                            break
                if hit:
                    collided_foreign_nets.add(tnet)
                    collided_track_ids.add(tr.id.value)

            # 8) Query live unrouted nets; handle power nets (+12V) via direct same-width local tap (NEVER re-route whole +12V bus!)
            unrouted_target_nets: set[str] = set()
            try:
                uinfo = json.loads(get_unrouted_nets())
                for rec in uinfo.get("unrouted_nets") or []:
                    un = str(rec.get("net") if isinstance(rec, dict) else rec).strip()
                    if un in target_channel_nets:
                        unrouted_target_nets.add(un)
            except Exception:
                unrouted_target_nets = set(target_channel_nets)

            # Direct local tap for unrouted power pads (e.g. D5.1 +12V -> extend nearest +12V track at its EXACT width!)
            power_taps_to_create: list[Track] = []
            for pnet in list(unrouted_target_nets):
                if not _POWER_NET_RE.match(pnet):
                    continue
                # Find target pads on this power net
                cand_pads = [(px, py, pad_layer) for px, py, _, pn, _, pad_layer in new_pads if pn == pnet]
                existing_pwr_segs = [
                    (to_mm(tr.start.x), to_mm(tr.start.y), to_mm(tr.end.x), to_mm(tr.end.y), to_mm(tr.width), int(tr.layer))
                    for tr in board.get_tracks()
                    if isinstance(tr, Track) and tr.net and tr.net.name == pnet
                ]
                if not existing_pwr_segs:
                    continue
                net_obj = resolve_net(board, pnet)
                if net_obj is None:
                    continue
                any_tapped = False
                for px, py, pad_layer in cand_pads:
                    # Skip pads already touching an existing power segment
                    if any(_pt_seg_dist(px, py, x1, y1, x2, y2) < (w * 0.5 + 0.4) for x1, y1, x2, y2, w, lyr in existing_pwr_segs if lyr == pad_layer):
                        continue
                    # Find nearest same-layer power track endpoint/projection and tap at its EXACT width!
                    best = None
                    for x1, y1, x2, y2, w, lyr in existing_pwr_segs:
                        if lyr != pad_layer:
                            continue
                        dx_s, dy_s = x2 - x1, y2 - y1
                        l2 = dx_s * dx_s + dy_s * dy_s
                        t = 0.0 if l2 < 1e-9 else max(0.0, min(1.0, ((px - x1) * dx_s + (py - y1) * dy_s) / l2))
                        qx, qy = x1 + t * dx_s, y1 + t * dy_s
                        d = math.hypot(px - qx, py - qy)
                        if best is None or d < best[0]:
                            best = (d, qx, qy, w, lyr)
                    if best and best[0] <= 25.0:
                        _, qx, qy, w_exact, lyr = best
                        # Use clean 90°/45° Manhattan+octagonal tap instead of an arbitrary off-angle diagonal!
                        dx_t, dy_t = qx - px, qy - py
                        if abs(dx_t) > 0.15 and abs(dy_t) > 0.15 and abs(abs(dx_t) - abs(dy_t)) > 0.15:
                            diag = min(abs(dx_t), abs(dy_t))
                            if abs(dy_t) >= abs(dx_t):
                                mid_x = px
                                mid_y = qy - math.copysign(diag, dy_t)
                            else:
                                mid_x = qx - math.copysign(diag, dx_t)
                                mid_y = py
                            pts_tap = [(px, py), (mid_x, mid_y), (qx, qy)]
                        else:
                            pts_tap = [(px, py), (qx, qy)]
                        for a_pt, b_pt in zip(pts_tap, pts_tap[1:]):
                            if math.hypot(b_pt[0] - a_pt[0], b_pt[1] - a_pt[1]) < 0.02:
                                continue
                            tr_tap = Track()
                            tr_tap.net = net_obj
                            tr_tap.layer = lyr
                            tr_tap.width = from_mm(round(w_exact, 4))
                            tr_tap.start = Vector2.from_xy_mm(round(a_pt[0], 4), round(a_pt[1], 4))
                            tr_tap.end = Vector2.from_xy_mm(round(b_pt[0], 4), round(b_pt[1], 4))
                            power_taps_to_create.append(tr_tap)
                        any_tapped = True
                if any_tapped:
                    unrouted_target_nets.discard(pnet)

            if power_taps_to_create:
                with live_commit(board, f"KiCad Pilot: tap {len(power_taps_to_create)} power pad(s) at exact bus width"):
                    board.create_items(power_taps_to_create)

            all_to_fix = unrouted_target_nets | collided_foreign_nets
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
                        or any(_pt_seg_dist(px, py, sx, sy, ex, ey) < 4.5 for px, py, _, _, _, _ in new_pads)
                    ):
                        rip_foreign.append(tr)
                for v in board.get_vias():
                    if v.net and v.net.name in diff_pair_nets:
                        rip_foreign.append(v)
                if rip_foreign:
                    with live_commit(board, f"KiCad Pilot: rip {len(rip_foreign)} colliding foreign trace(s)"):
                        board.remove_items(rip_foreign)

            proj_rules = load_project_rules_dict(board)
            min_w = max(0.2, float(proj_rules["rules"]["min_track_width_mm"]))
            min_clr = max(0.2, float(proj_rules["rules"]["min_clearance_mm"]))
            min_vs = max(0.6, float(proj_rules["rules"]["min_via_diameter_mm"]))
            min_vd = max(0.3, float(proj_rules["rules"]["min_via_drill_mm"]))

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
                # Preserve exact source template widths (e.g. 2.0mm for +12V bus, 1.0mm for Net-(D*-A))
                p_nets = []
                p_widths = []
                for n in single_ended_nets:
                    tw = template_width_by_dst_net.get(n, 0.0)
                    if _POWER_NET_RE.match(n):
                        p_nets.append(n)
                        p_widths.append(round(min(max(tw, 0.8), 2.0), 3))
                    elif tw > 0.25:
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
                        via_cost=4000,
                        power_nets=p_nets or None,
                        power_widths_mm=p_widths or None,
                    )
                )
                # Fallback pass: if any non-power signal net is STILL unrouted (e.g. broken micro-stubs),
                # rip-and-reroute ONLY those still-unrouted signal nets cleanly!
                try:
                    u2 = json.loads(get_unrouted_nets())
                    still_unrouted = [
                        str(r).strip()
                        for r in (u2.get("unrouted_nets") or [])
                        if str(r).strip() in target_channel_nets and not _POWER_NET_RE.match(str(r).strip())
                    ]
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
                                via_cost=3500,
                            )
                        )
                        reroute_report = {"initial": reroute_report, "still_unrouted_retry": retry_rep}
                except Exception:
                    pass
            if dp_reports:
                reroute_report = {"single_ended": reroute_report, "diff_pairs": dp_reports}

            # Prune dangling stubs ONLY on non-power signal nets (NEVER touch +12V/+5V/+3.3V!)
            signal_cleanup_nets = {n for n in (all_to_fix | target_channel_nets) if not _POWER_NET_RE.match(n)}
            try:
                _prune_dangling_track_stubs(board, signal_cleanup_nets)
            except Exception:
                pass
            # Also prune any orphaned dangling signal vias (0 tracks connected on F.Cu or B.Cu)
            try:
                dangling_vias: list[Via] = []
                sig_lower = {n.lower() for n in signal_cleanup_nets}
                sig_segs = [
                    (tr.net.name.lower(), int(tr.layer), to_mm(tr.start.x), to_mm(tr.start.y), to_mm(tr.end.x), to_mm(tr.end.y))
                    for tr in board.get_tracks()
                    if isinstance(tr, Track) and tr.net and tr.net.name.lower() in sig_lower
                ]
                for v in board.get_vias():
                    if not v.net or v.net.name.lower() not in sig_lower:
                        continue
                    vn = v.net.name.lower()
                    vx, vy = to_mm(v.position.x), to_mm(v.position.y)
                    vr = to_mm(v.diameter) * 0.5 + 0.15
                    layers_hit = {
                        lyr for sn, lyr, x1, y1, x2, y2 in sig_segs
                        if sn == vn and _pt_seg_dist(vx, vy, x1, y1, x2, y2) <= vr
                    }
                    if len(layers_hit) < 2:
                        dangling_vias.append(v)
                if dangling_vias:
                    with live_commit(board, f"KiCad Pilot: prune {len(dangling_vias)} dangling signal via(s)"):
                        board.remove_items(dangling_vias)
                    # Second pass: prune any old traces that were only anchored by those orphaned vias!
                    _prune_dangling_track_stubs(board, signal_cleanup_nets)
            except Exception:
                pass
            try:
                if board.get_zones():
                    board.refill_zones()
            except Exception:
                pass
            try:
                _auto_stitch_isolated_gnd_pads(board)
            except Exception:
                pass

    drc_delta = None
    if before_drc is not None:
        after_drc = snapshot_drc_signatures(board)
        drc_delta = compute_drc_delta(before_drc, after_drc)

    unrouted_diags: list[dict[str, Any]] = []
    if reroute:
        try:
            unrouted_diags = _diagnose_unrouted_endpoints(board, target_nets=target_channel_nets)
        except Exception:
            unrouted_diags = []

    return json.dumps(
        {
            "status": "ok",
            "replicated": [fp_to_dict(fp, board) for fp in updated],
            "cloned_tracks": cloned_tracks_cnt,
            "cloned_vias": cloned_vias_cnt,
            "vias_nudged": vias_nudged,
            "vias_removed": vias_removed,
            "collided_foreign_nets_rerouted": sorted(collided_foreign_nets),
            "reroute": reroute_report,
            "unrouted_diagnostics": unrouted_diags,
            "drc_delta": drc_delta,
            "undoable": True,
        },
        indent=2,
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
        indent=2,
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
        indent=2,
    )


def place_offboard_parts(
    references: list[str] | None = None,
    margin_mm: float = 2.5,
    clearance_mm: float = 1.2,
    route_after: bool = False,
    refill_zones: bool = True,
) -> str:
    """Automatically place off-board / ratsnest footprints onto open board space inside Edge.Cuts using ratsnest gravity.

    Finds footprints currently sitting outside the Edge.Cuts board outline (or the requested `references`),
    computes each part's optimal ratsnest attraction centroid from already-placed connected pads, and places
    each part into the nearest collision-free open slot inside the board outline (avoiding existing footprints
    and keepout zones).

    Args:
        references: Optional list of specific references to place. If omitted, automatically finds all off-board parts.
        margin_mm: Minimum inset margin from Edge.Cuts outline (default 2.5 mm).
        clearance_mm: Minimum gap between placed footprints and existing on-board footprints (default 1.2 mm).
        route_after: If True, runs `autoroute_nets` on the newly placed parts' non-power signal nets after placing.
    """
    import math
    import re
    from tools.autoroute import autoroute_nets

    _, board = connect()
    board_bbox = _get_board_edge_bbox(board)
    if board_bbox is None:
        return json.dumps({"status": "error", "error": "Could not determine Edge.Cuts board outline."})
    bx0, by0, bx1, by1 = board_bbox
    by_ref = fp_by_ref(board)

    # Identify off-board targets
    if references:
        targets = [by_ref[r] for r in references if r in by_ref]
        missing = [r for r in references if r not in by_ref]
    else:
        missing = []
        targets = [
            fp for fp in by_ref.values()
            if not (bx0 <= to_mm(fp.position.x) <= bx1 and by0 <= to_mm(fp.position.y) <= by1)
        ]

    if not targets:
        return json.dumps({"status": "ok", "placed": [], "note": "No off-board footprints found.", "missing": missing})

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
    board_cx, board_cy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
    placed_recs: list[dict[str, Any]] = []
    placed_nets: set[str] = set()
    updated_fps: list[Any] = []
    copper_clear_mm = 0.25

    for fp in targets:
        ref = fp.reference_field.text.value if fp.reference_field else ""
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

        # Clamp gravity seed inside Edge.Cuts
        gx = max(bx0 + margin_mm - dx0, min(bx1 - margin_mm - dx1, gx))
        gy = max(by0 + margin_mm - dy0, min(by1 - margin_mm - dy1, gy))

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

        def _pose_score(cx: float, cy: float, rpads: list[tuple[float, float, float, str]], cand_deg: float) -> float:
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
            # Tiny preference for preserving original rotation on exact ties
            rot_tie = 0.0 if abs(((cand_deg - deg_orig + 180.0) % 360.0) - 180.0) < 1.0 else 0.08
            return hpwl + 0.45 * math.hypot(cx - gx, cy - gy) + stub_term + rot_tie

        best_clean: tuple[float, float, float, float, tuple[float, float, float, float], list[tuple[float, float, float, str]]] | None = None
        best_fallback: tuple[float, float, float, float, tuple[float, float, float, float], list[tuple[float, float, float, str]]] | None = None
        first_clean_ring: int | None = None
        max_r = max(bx1 - bx0, by1 - by0)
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
                    if cx + rdx0 < bx0 + margin_mm or cx + rdx1 > bx1 - margin_mm:
                        continue
                    if cy + rdy0 < by0 + margin_mm or cy + rdy1 > by1 - margin_mm:
                        continue
                    tx0, ty0 = cx + rdx0 - clearance_mm, cy + rdy0 - clearance_mm
                    tx1, ty1 = cx + rdx1 + clearance_mm, cy + rdy1 + clearance_mm
                    if any(not (tx1 < ob[0] or ob[2] < tx0 or ty1 < ob[1] or ob[3] < ty0) for ob in rel_obs):
                        continue
                    sc = _pose_score(cx, cy, rpads, cand_deg)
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
    if updated_fps:
        with live_commit(board, f"KiCad Pilot: place {len(updated_fps)} off-board ratsnest part(s)"):
            board.update_items(updated_fps)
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
            "zones_refilled": zones_refilled,
            "route_after": route_rep,
            "undoable": True,
        },
        indent=2,
    )


PLACEMENT_TOOLS = [
    get_board_summary,
    get_selected_footprints,
    find_footprints,
    get_net_connections,
    select_footprints,
    lock_footprints,
    move_footprints,
    move_with_connected_tracks,
    place_near_pin,
    place_offboard_parts,
    replicate_channel,
    align_and_distribute,
    snap_components_near,
]
