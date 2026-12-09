"""Advanced PCB layout tools: flip/layer-swap, silkscreen tidy, length meanders, IC fanout, and JLCPCB fab export."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any

from kipy.board_types import BoardLayer, Track, Via, ViaType
from kipy.geometry import Angle, Vector2
from kipy.util.units import from_mm, to_mm

from tools.ipc_client import (
    KICAD_CLI,
    connect,
    fp_by_ref,
    fp_to_dict,
    get_board_file_path,
    live_commit,
    resolve_layer,
    temp_board_snapshot,
)


# ---------------------------------------------------------------------------
# 1. Flip Footprints & Swap Track Layer With Transition Vias
# ---------------------------------------------------------------------------

def flip_footprints(references: list[str]) -> str:
    """Flip one or more footprints between F.Cu (front) and B.Cu (back) live in a single Cmd+Z commit.

    Args:
        references: List of footprint references to flip (e.g. ['C12', 'C13']).
    """
    _, board = connect()
    by_ref = fp_by_ref(board)
    targets = [by_ref[r] for r in references if r in by_ref]
    missing = [r for r in references if r not in by_ref]
    if not targets:
        return json.dumps({"status": "no_op", "missing": missing})

    with live_commit(board, f"KiCad Pilot: flip {len(targets)} footprint(s)"):
        board.flip_items(targets)

    # Re-read updated footprints so we report the new layers accurately
    fresh = fp_by_ref(board)
    return json.dumps(
        {
            "status": "ok",
            "flipped": [fp_to_dict(fresh[r], board) for r in references if r in fresh],
            "missing": missing,
            "undoable": True,
        },
        indent=2,
    )


def swap_tracks_layer_with_vias(
    target_layer: str = "B.Cu",
    net_name: str = "",
    selected_only: bool = True,
    add_transition_vias: bool = True,
    via_diameter_mm: float = 0.6,
    via_drill_mm: float = 0.3,
) -> str:
    """Move selected (or net-matched) tracks to target_layer and optionally drop transition vias at chain ends.

    Args:
        target_layer: Destination copper layer ('F.Cu', 'B.Cu', 'In1.Cu', 'In2.Cu').
        net_name: Net filter when selected_only=False.
        selected_only: If True (default), swaps only the currently selected tracks in KiCad.
        add_transition_vias: If True (default), drops through-vias at the outer endpoints of the swapped track chain.
        via_diameter_mm: Transition via outer diameter in mm (default 0.6).
        via_drill_mm: Transition via drill diameter in mm (default 0.3).
    """
    _, board = connect()
    dst_layer = resolve_layer(board, target_layer)

    if selected_only:
        tracks = [x for x in board.get_selection() if isinstance(x, Track)]
    else:
        q = net_name.strip().lower()
        tracks = [t for t in board.get_tracks() if isinstance(t, Track) and t.net and t.net.name.lower() == q]

    if not tracks:
        return json.dumps({"status": "no_op", "note": "No matching tracks found to swap layer."})

    # Find degree-1 outer endpoints of the swapped track group so we drop transition vias cleanly
    eps = 0.06
    pts: list[tuple[float, float, Any]] = []
    for t in tracks:
        pts.append((to_mm(t.start.x), to_mm(t.start.y), t.net))
        pts.append((to_mm(t.end.x), to_mm(t.end.y), t.net))

    existing_vias = [(to_mm(v.position.x), to_mm(v.position.y)) for v in board.get_vias()]
    new_vias: list[Via] = []
    if add_transition_vias:
        added_pts: list[tuple[float, float]] = []
        for idx, (px, py, pnet) in enumerate(pts):
            # Degree 1 within this swapped track set -> outer endpoint
            matches = sum(
                1 for j, (qx, qy, _) in enumerate(pts) if j != idx and math.hypot(px - qx, py - qy) <= eps
            )
            if matches == 0:
                if any(math.hypot(px - vx, py - vy) <= 0.2 for vx, vy in existing_vias + added_pts):
                    continue
                v = Via()
                v.type = ViaType.VT_THROUGH
                if pnet:
                    v.net = pnet
                v.position = Vector2.from_xy_mm(px, py)
                v.diameter = from_mm(float(via_diameter_mm))
                v.drill_diameter = from_mm(float(via_drill_mm))
                new_vias.append(v)
                added_pts.append((px, py))

    for t in tracks:
        t.layer = dst_layer

    with live_commit(board, f"KiCad Pilot: move {len(tracks)} track(s) to {target_layer}"):
        board.update_items(tracks)
        if new_vias:
            board.create_items(new_vias)

    return json.dumps(
        {
            "status": "ok",
            "target_layer": target_layer,
            "tracks_moved": len(tracks),
            "transition_vias_added": len(new_vias),
            "undoable": True,
        },
        indent=2,
    )


# ---------------------------------------------------------------------------
# 2. Silkscreen & Reference Designator Auto-Tidy
# ---------------------------------------------------------------------------

def set_values_visibility(visible: bool = False, references: list[str] | None = None) -> str:
    """Show or hide footprint Value silkscreen text across the board or on specific parts in one Cmd+Z commit.

    Args:
        visible: False to hide value labels (clean fab look), True to show them.
        references: Optional subset of footprint references; omit for all footprints.
    """
    _, board = connect()
    ref_set = set(references) if references else None
    updated = []
    for fp in board.get_footprints():
        ref = fp.reference_field.text.value if fp.reference_field else ""
        if ref_set is not None and ref not in ref_set:
            continue
        if fp.value_field and bool(fp.value_field.visible) != bool(visible):
            fp.value_field.visible = bool(visible)
            updated.append(fp)

    if not updated:
        return json.dumps({"status": "no_op", "note": "All target value fields already have that visibility."})

    with live_commit(board, f"KiCad Pilot: {'show' if visible else 'hide'} {len(updated)} value labels"):
        board.update_items(updated)

    return json.dumps({"status": "ok", "updated_count": len(updated), "visible": visible, "undoable": True}, indent=2)


def _read_text_angle_deg(attrs) -> float:
    """Safely read TextAttributes.angle as float degrees across kipy versions (float or Angle)."""
    raw = getattr(attrs, "angle", 0.0)
    if hasattr(raw, "degrees"):
        return float(raw.degrees)
    try:
        return float(raw)
    except Exception:
        return 0.0


def _write_text_angle_deg(attrs, deg: float) -> None:
    """Safely assign TextAttributes.angle across kipy versions (plain float preferred, Angle fallback)."""
    val = float(deg)
    try:
        attrs.angle = val
    except TypeError:
        attrs.angle = Angle.from_degrees(val)


def move_reference_text(
    reference: str,
    x_mm: float | None = None,
    y_mm: float | None = None,
    dx_mm: float = 0.0,
    dy_mm: float = 0.0,
    angle_deg: float | None = None,
    font_size_mm: float | None = None,
    visible: bool | None = None,
) -> str:
    """Reposition, rotate, resize, or toggle visibility of a single footprint's reference designator silkscreen."""
    _, board = connect()
    fp = fp_by_ref(board).get(reference)
    if fp is None or not fp.reference_field:
        return json.dumps({"status": "error", "error": f"Footprint '{reference}' not found."})

    rf = fp.reference_field
    cur_x, cur_y = to_mm(rf.text.position.x), to_mm(rf.text.position.y)
    nx = float(x_mm) if x_mm is not None else cur_x + float(dx_mm)
    ny = float(y_mm) if y_mm is not None else cur_y + float(dy_mm)
    rf.text.position = Vector2.from_xy_mm(nx, ny)
    if angle_deg is not None:
        _write_text_angle_deg(rf.text.attributes, float(angle_deg))
    if font_size_mm is not None:
        sz = from_mm(float(font_size_mm))
        rf.text.attributes.size = Vector2.from_xy(sz, sz)
    if visible is not None:
        rf.visible = bool(visible)

    with live_commit(board, f"KiCad Pilot: adjust silkscreen ref {reference}"):
        board.update_items([fp])

    return json.dumps(
        {"status": "ok", "reference": reference, "pos_mm": [round(nx, 3), round(ny, 3)], "undoable": True},
        indent=2,
    )


def tidy_silkscreen(
    references: list[str] | None = None,
    font_size_mm: float = 0.8,
    stroke_width_mm: float = 0.15,
    hide_values: bool = True,
    clearance_mm: float = 0.65,
) -> str:
    """Auto-tidy silkscreen reference labels: uniform readable font/orientation, pushed clear of pads & vias.

    Args:
        references: Optional subset of footprints to tidy; omit to tidy the entire board.
        font_size_mm: Uniform refdes text height/width in mm (default 0.8 mm — JLCPCB crisp readable).
        stroke_width_mm: Silkscreen line thickness in mm (default 0.15 mm — JLCPCB min).
        hide_values: If True (default), hides noisy footprint Value silkscreen text.
        clearance_mm: Minimum clearance from pads and vias when choosing N/S/E/W label slot (default 0.65 mm).
    """
    _, board = connect()
    fps = board.get_footprints()
    ref_set = set(references) if references else None

    # Gather all pads & vias as silkscreen keep-off obstacles
    obstacles: list[tuple[float, float]] = []
    for fp in fps:
        if fp.definition:
            for p in fp.definition.pads:
                obstacles.append((to_mm(p.position.x), to_mm(p.position.y)))
    for v in board.get_vias():
        obstacles.append((to_mm(v.position.x), to_mm(v.position.y)))

    sz = from_mm(float(font_size_mm))
    sw = from_mm(float(stroke_width_mm))
    updated = []
    repositioned = 0
    values_hidden = 0

    for fp in fps:
        ref = fp.reference_field.text.value if fp.reference_field else ""
        if not ref or (ref_set is not None and ref not in ref_set):
            continue
        rf = fp.reference_field
        if rf is None:
            continue

        # Normalize font size, stroke, and readable angle (0° or 90°)
        rf.text.attributes.size = Vector2.from_xy(sz, sz)
        rf.text.attributes.stroke_width = sw
        cur_ang = _read_text_angle_deg(rf.text.attributes) % 180.0
        _write_text_angle_deg(rf.text.attributes, 90.0 if 45.0 <= cur_ang <= 135.0 else 0.0)

        # Pick best N/S/W/E candidate just outside the footprint bbox clear of pads/vias
        bb = board.get_item_bounding_box(fp)
        fx, fy = to_mm(fp.position.x), to_mm(fp.position.y)
        hw = (to_mm(bb.size.x) / 2.0) if bb else 1.2
        hh = (to_mm(bb.size.y) / 2.0) if bb else 0.8
        margin = font_size_mm * 0.75 + 0.35

        candidates = [
            (fx, fy - hh - margin),  # North (preferred)
            (fx, fy + hh + margin),  # South
            (fx - hw - margin, fy),  # West
            (fx + hw + margin, fy),  # East
        ]
        best_pt = candidates[0]
        best_score = -1.0
        for cx, cy in candidates:
            min_d = min((math.hypot(cx - ox, cy - oy) for ox, oy in obstacles), default=10.0)
            if min_d > best_score:
                best_score = min_d
                best_pt = (cx, cy)
            if min_d >= clearance_mm + 0.5:
                break

        rf.text.position = Vector2.from_xy_mm(*best_pt)
        repositioned += 1

        if hide_values and fp.value_field and fp.value_field.visible:
            fp.value_field.visible = False
            values_hidden += 1

        updated.append(fp)

    if not updated:
        return json.dumps({"status": "no_op", "note": "No matching footprints found."})

    with live_commit(board, f"KiCad Pilot: tidy silkscreen on {len(updated)} footprints"):
        board.update_items(updated)

    return json.dumps(
        {
            "status": "ok",
            "footprints_tidied": len(updated),
            "labels_repositioned": repositioned,
            "values_hidden": values_hidden,
            "font_size_mm": font_size_mm,
            "undoable": True,
        },
        indent=2,
    )


# ---------------------------------------------------------------------------
# 4. Deterministic Length-Matching Meander Generator
# ---------------------------------------------------------------------------

def tune_trace_length(
    net_name: str,
    add_length_mm: float | None = None,
    target_length_mm: float | None = None,
    amplitude_mm: float = 0.8,
    pitch_mm: float = 0.8,
) -> str:
    """Insert a deterministic serpentine meander on the longest clear straight segment of a net in one Cmd+Z commit.

    Args:
        net_name: Exact net name to lengthen (e.g. 'USB_D+', 'SPI_MOSI').
        add_length_mm: Exact extra copper length to add in mm (overrides target_length_mm).
        target_length_mm: Desired total net copper length in mm (computes needed delta automatically).
        amplitude_mm: Peak height of each meander lobe perpendicular to the trace (default 0.8 mm).
        pitch_mm: Step pitch along the trace per half-cycle (default 0.8 mm).
    """
    _, board = connect()
    tl = net_name.strip().lower()
    ntracks = [t for t in board.get_tracks() if isinstance(t, Track) and t.net and t.net.name.lower() == tl]
    if not ntracks:
        return json.dumps({"status": "error", "error": f"No tracks found on net '{net_name}'."})

    cur_len = sum(to_mm(t.length()) if callable(t.length) else to_mm(t.length) for t in ntracks)
    delta = float(add_length_mm) if add_length_mm is not None else (
        (float(target_length_mm) - cur_len) if target_length_mm is not None else 0.0
    )
    if delta <= 0.1:
        return json.dumps(
            {"status": "no_op", "current_length_mm": round(cur_len, 3), "note": "Net already meets or exceeds target length."}
        )

    # Pick longest straight segment to host the meander
    best_seg = max(ntracks, key=lambda t: math.hypot(to_mm(t.end.x) - to_mm(t.start.x), to_mm(t.end.y) - to_mm(t.start.y)))
    sx, sy = to_mm(best_seg.start.x), to_mm(best_seg.start.y)
    ex, ey = to_mm(best_seg.end.x), to_mm(best_seg.end.y)
    seg_len = math.hypot(ex - sx, ey - sy)
    if seg_len < pitch_mm * 3.0:
        return json.dumps({"status": "error", "error": f"Longest segment ({seg_len:.2f} mm) is too short for pitch {pitch_mm} mm."})

    ux, uy = (ex - sx) / seg_len, (ey - sy) / seg_len
    nx, ny = -uy, ux  # perpendicular normal

    # Each rectangular meander lobe adds 2 * amplitude_mm of extra path length
    max_lobes = max(1, int((seg_len - 1.0) / pitch_mm))
    lobes_needed = max(1, min(max_lobes, math.ceil(delta / max(2.0 * amplitude_mm, 0.2))))
    eff_amp = min(amplitude_mm, delta / (2.0 * lobes_needed))
    span = lobes_needed * pitch_mm
    start_s = (seg_len - span) / 2.0

    pts: list[tuple[float, float]] = [(sx, sy)]
    cur_s = start_s
    pts.append((sx + ux * cur_s, sy + uy * cur_s))
    for i in range(lobes_needed):
        side = 1.0 if (i % 2 == 0) else -1.0
        p1 = (sx + ux * cur_s + nx * (side * eff_amp), sy + uy * cur_s + ny * (side * eff_amp))
        cur_s += pitch_mm
        p2 = (sx + ux * cur_s + nx * (side * eff_amp), sy + uy * cur_s + ny * (side * eff_amp))
        p3 = (sx + ux * cur_s, sy + uy * cur_s)
        pts.extend([p1, p2, p3])
    pts.append((ex, ey))

    new_tracks = []
    for a, b in zip(pts[:-1], pts[1:]):
        if math.hypot(b[0] - a[0], b[1] - a[1]) < 0.02:
            continue
        tr = Track()
        tr.net = best_seg.net
        tr.layer = best_seg.layer
        tr.width = best_seg.width
        tr.start = Vector2.from_xy_mm(*a)
        tr.end = Vector2.from_xy_mm(*b)
        new_tracks.append(tr)

    added_actual = round(2.0 * lobes_needed * eff_amp, 3)
    with live_commit(board, f"KiCad Pilot: tune {net_name} (+{added_actual} mm)"):
        board.remove_items([best_seg])
        board.create_items(new_tracks)

    return json.dumps(
        {
            "status": "ok",
            "net": net_name,
            "previous_length_mm": round(cur_len, 3),
            "added_length_mm": added_actual,
            "new_length_mm": round(cur_len + added_actual, 3),
            "lobes": lobes_needed,
            "amplitude_mm": round(eff_amp, 3),
            "undoable": True,
        },
        indent=2,
    )


# ---------------------------------------------------------------------------
# 5. IC Escape Fanout & Turnkey JLCPCB Fab Export
# ---------------------------------------------------------------------------

def fanout_ic(
    reference: str,
    via_offset_mm: float = 1.2,
    track_width_mm: float = 0.2,
    via_diameter_mm: float = 0.6,
    via_drill_mm: float = 0.3,
    skip_already_connected: bool = True,
    nets: list[str] | None = None,
    clearance_mm: float = 0.2,
) -> str:
    """Create radial escape fanout stubs + vias outward from an SMD IC's pads in one Cmd+Z commit.

    Automatically skips NC / `unconnected-(...)` single-pin nets and checks clearance against all
    existing foreign tracks, vias, and pads before placing each stub and via.

    Args:
        reference: IC footprint reference (e.g. 'U7', 'U8').
        via_offset_mm: Outward escape stub length from pad center to via center in mm (default 1.2).
        track_width_mm: Fanout stub trace width in mm (default 0.2).
        via_diameter_mm: Via outer diameter in mm (default 0.6).
        via_drill_mm: Via drill diameter in mm (default 0.3).
        skip_already_connected: Skip pads that already have a track or via attached (default True).
        nets: Optional list of specific net names to fan out (if omitted, fans out all eligible multi-pin nets).
        clearance_mm: Minimum copper clearance to foreign tracks/vias/pads in mm (default 0.2).
    """
    _, board = connect()
    all_fps = list(board.get_footprints())
    fp = next((f for f in all_fps if f.reference_field and f.reference_field.text.value == reference), None)
    if fp is None or not fp.definition:
        return json.dumps({"status": "error", "error": f"Footprint '{reference}' not found."})

    # Count total pads per net across the board so single-pin / NC nets are never fanned out
    net_pad_counts: dict[str, int] = {}
    foreign_pads: list[tuple[str, float, float, float]] = []
    for ofp in all_fps:
        if not ofp.definition:
            continue
        for op in ofp.definition.pads:
            on = op.net.name if op.net and op.net.name else ""
            if on:
                net_pad_counts[on.lower()] = net_pad_counts.get(on.lower(), 0) + 1
            opx, opy = to_mm(op.position.x), to_mm(op.position.y)
            try:
                sz = op.padstack.copper_layers[0].size
                opr = max(to_mm(sz.x), to_mm(sz.y)) * 0.5
            except Exception:
                opr = 0.45
            foreign_pads.append((on.lower(), opx, opy, max(opr, 0.25)))

    cx, cy = to_mm(fp.position.x), to_mm(fp.position.y)
    fp_layer = fp.layer if fp.layer in (BoardLayer.BL_F_Cu, BoardLayer.BL_B_Cu) else BoardLayer.BL_F_Cu
    net_filter = {n.strip().lower() for n in nets if n.strip()} if nets else None

    existing_pts_by_net: dict[str, list[tuple[float, float]]] = {}
    all_tracks_obs: list[tuple[str, int, float, float, float, float, float]] = []
    for tr in board.get_tracks():
        if not isinstance(tr, Track):
            continue
        tn = (tr.net.name if tr.net and tr.net.name else "").lower()
        sx, sy = to_mm(tr.start.x), to_mm(tr.start.y)
        ex, ey = to_mm(tr.end.x), to_mm(tr.end.y)
        all_tracks_obs.append((tn, int(tr.layer), sx, sy, ex, ey, to_mm(tr.width) * 0.5))
        if skip_already_connected:
            existing_pts_by_net.setdefault(tn, []).extend([(sx, sy), (ex, ey)])

    placed_vias: list[tuple[str, float, float, float]] = []
    for v in board.get_vias():
        vn = (v.net.name if v.net and v.net.name else "").lower()
        vx0, vy0 = to_mm(v.position.x), to_mm(v.position.y)
        vr0 = to_mm(v.diameter) * 0.5
        placed_vias.append((vn, vx0, vy0, vr0))
        if skip_already_connected:
            existing_pts_by_net.setdefault(vn, []).append((vx0, vy0))

    def _pt_seg(px: float, py: float, sx: float, sy: float, ex: float, ey: float) -> float:
        dx, dy = ex - sx, ey - sy
        l2 = dx * dx + dy * dy
        if l2 <= 1e-12:
            return math.hypot(px - sx, py - sy)
        t = max(0.0, min(1.0, ((px - sx) * dx + (py - sy) * dy) / l2))
        return math.hypot(px - (sx + t * dx), py - (sy + t * dy))

    created_tracks: list[Track] = []
    created_vias: list[Via] = []
    placed_details: list[dict[str, Any]] = []
    skipped_nc = 0
    skipped_blocked: list[dict[str, Any]] = []
    v_rad = float(via_diameter_mm) * 0.5
    stub_hw = float(track_width_mm) * 0.5

    for p in fp.definition.pads:
        if not p.net or not p.net.name:
            skipped_nc += 1
            continue
        pnet = p.net.name
        pnet_l = pnet.lower()
        if pnet_l.startswith("unconnected-") or net_pad_counts.get(pnet_l, 0) <= 1:
            skipped_nc += 1
            continue
        if net_filter is not None and pnet_l not in net_filter:
            continue
        px, py = to_mm(p.position.x), to_mm(p.position.y)
        if skip_already_connected:
            pts_same = existing_pts_by_net.get(pnet_l, ())
            if any(math.hypot(px - ex, py - ey) <= 0.20 for ex, ey in pts_same):
                continue
        dx, dy = px - cx, py - cy
        if abs(dx) < 0.05 and abs(dy) < 0.05:
            continue
        if abs(dx) >= abs(dy):
            ux, uy = (1.0 if dx > 0 else -1.0), 0.0
        else:
            ux, uy = 0.0, (1.0 if dy > 0 else -1.0)
        vx, vy = px + ux * via_offset_mm, py + uy * via_offset_mm

        blocked_reason = None
        for vn, ox, oy, orad in placed_vias:
            if math.hypot(vx - ox, vy - oy) < (v_rad + orad + clearance_mm):
                blocked_reason = f"via ({vn or 'unnetted'})"
                break
        if blocked_reason is None:
            for on, opx, opy, opr in foreign_pads:
                if on != pnet_l and math.hypot(vx - opx, vy - opy) < (v_rad + opr + clearance_mm):
                    blocked_reason = f"pad ({on})"
                    break
        if blocked_reason is None:
            for tn, tlyr, sx, sy, ex, ey, thw in all_tracks_obs:
                if tn == pnet_l:
                    continue
                if _pt_seg(vx, vy, sx, sy, ex, ey) < (v_rad + thw + clearance_mm):
                    blocked_reason = f"track ({tn})"
                    break
                if tlyr == int(fp_layer):
                    mx, my = 0.5 * (px + vx), 0.5 * (py + vy)
                    if _pt_seg(mx, my, sx, sy, ex, ey) < (stub_hw + thw + clearance_mm):
                        blocked_reason = f"same-layer track ({tn})"
                        break
        if blocked_reason is not None:
            skipped_blocked.append({"pad": p.number, "net": pnet, "reason": blocked_reason})
            continue

        tr = Track()
        tr.net = p.net
        tr.layer = fp_layer
        tr.width = from_mm(float(track_width_mm))
        tr.start = Vector2.from_xy_mm(px, py)
        tr.end = Vector2.from_xy_mm(vx, vy)
        created_tracks.append(tr)

        v = Via()
        v.type = ViaType.VT_THROUGH
        v.net = p.net
        v.position = Vector2.from_xy_mm(vx, vy)
        v.diameter = from_mm(float(via_diameter_mm))
        v.drill_diameter = from_mm(float(via_drill_mm))
        created_vias.append(v)
        placed_vias.append((pnet_l, vx, vy, v_rad))
        placed_details.append({"pad": p.number, "net": pnet, "via_mm": [round(vx, 3), round(vy, 3)]})

    if not created_vias:
        return json.dumps(
            {
                "status": "no_op",
                "note": f"No unrouted clear pads needed fanout on {reference}.",
                "skipped_nc_or_single_pin": skipped_nc,
                "skipped_blocked": skipped_blocked,
            },
            indent=2,
        )

    with live_commit(board, f"KiCad Pilot: fanout {reference} ({len(created_vias)} vias)"):
        board.create_items(created_tracks + created_vias)

    return json.dumps(
        {
            "status": "ok",
            "reference": reference,
            "fanout_vias": len(created_vias),
            "placed_vias": placed_details,
            "skipped_nc_or_single_pin": skipped_nc,
            "skipped_blocked": skipped_blocked,
            "undoable": True,
        },
        indent=2,
    )


def export_jlcpcb_fab(output_dir: str = "") -> str:
    """Export turnkey JLCPCB fabrication files (Gerbers, Excellon drill, CPL position CSV) from live board snapshot.

    Never overwrites your saved .kicad_pcb file on disk — exports from an in-memory snapshot.
    """
    _, board = connect()
    real_pcb = get_board_file_path(board)
    out_root = Path(output_dir) if output_dir.strip() else ((real_pcb.parent / "fab_output") if real_pcb else Path("/tmp/kicad_fab_output"))
    gerber_dir = out_root / "gerbers"
    gerber_dir.mkdir(parents=True, exist_ok=True)
    cpl_csv = out_root / f"{Path(board.name).stem}_cpl.csv"

    with temp_board_snapshot(board) as snap_pcb:
        g_proc = subprocess.run(
            [KICAD_CLI, "pcb", "export", "gerbers", "-o", str(gerber_dir), str(snap_pcb)],
            capture_output=True, text=True, timeout=60,
        )
        d_proc = subprocess.run(
            [KICAD_CLI, "pcb", "export", "drill", "-o", str(gerber_dir) + "/", "--format", "excellon", str(snap_pcb)],
            capture_output=True, text=True, timeout=60,
        )
        p_proc = subprocess.run(
            [KICAD_CLI, "pcb", "export", "pos", "--format", "csv", "--units", "mm", "--side", "both", "-o", str(cpl_csv), str(snap_pcb)],
            capture_output=True, text=True, timeout=60,
        )

    files = sorted(p.name for p in gerber_dir.iterdir() if p.is_file())
    return json.dumps(
        {
            "status": "ok" if (g_proc.returncode == 0 and d_proc.returncode == 0) else "partial",
            "output_dir": str(out_root),
            "gerber_and_drill_files": files,
            "cpl_csv": str(cpl_csv) if cpl_csv.exists() else None,
            "cpl_ok": p_proc.returncode == 0,
        },
        indent=2,
    )


PCB_ADVANCED_TOOLS = [
    flip_footprints,
    swap_tracks_layer_with_vias,
    set_values_visibility,
    move_reference_text,
    tidy_silkscreen,
    tune_trace_length,
    fanout_ic,
    export_jlcpcb_fab,
]
