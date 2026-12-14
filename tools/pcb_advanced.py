"""Advanced PCB layout tools: flip/layer-swap, silkscreen tidy, length meanders, IC fanout, and JLCPCB fab export."""

from __future__ import annotations

import csv
import json
import math
import re
import subprocess
import zipfile
from pathlib import Path
from typing import Any

from kipy.board_types import BoardLayer, Track, Via, ViaType, ZoneType
from kipy.geometry import Angle, Vector2
from kipy.proto.board.board_types_pb2 import PadType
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
        separators=(",", ":"),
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
        separators=(",", ":"),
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

    return json.dumps({"status": "ok", "updated_count": len(updated), "visible": visible, "undoable": True}, separators=(",", ":"))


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
        separators=(",", ":"),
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
    from tools.placement import _get_board_edge_bbox

    edge_bb = _get_board_edge_bbox(board)

    # Gather all pads (real rotated AABB from padstack) & vias as silkscreen keep-off obstacles
    # Tuple: (x0, y0, x1, y1, layer_mask) where layer_mask is 0 for all layers (THT/via) or int(fp.layer)
    pad_boxes: list[tuple[float, float, float, float, int]] = []
    fp_body_boxes: dict[str, tuple[float, float, float, float, int]] = {}
    for fp in fps:
        ref_k = fp.reference_field.text.value if fp.reference_field else ""
        fp_lyr = int(fp.layer)
        try:
            fbb = board.get_item_bounding_box(fp)
            if fbb is not None and to_mm(fbb.size.x) > 0.05 and to_mm(fbb.size.y) > 0.05:
                bx0, by0 = to_mm(fbb.pos.x), to_mm(fbb.pos.y)
                fp_body_boxes[ref_k] = (bx0, by0, bx0 + to_mm(fbb.size.x), by0 + to_mm(fbb.size.y), fp_lyr)
        except Exception:
            pass
        if fp.definition:
            for p in fp.definition.pads:
                px_m, py_m = to_mm(p.position.x), to_mm(p.position.y)
                pw, ph = 0.9, 0.9
                try:
                    if hasattr(p, "padstack") and p.padstack and p.padstack.copper_layers:
                        psz = p.padstack.copper_layers[0].size
                        pw, ph = max(to_mm(psz.x), 0.2), max(to_mm(psz.y), 0.2)
                    elif hasattr(p, "size") and p.size:
                        pw, ph = max(to_mm(p.size.x), 0.2), max(to_mm(p.size.y), 0.2)
                except Exception:
                    pass
                try:
                    pang = math.radians(float(p.orientation.degrees))
                except Exception:
                    pang = 0.0
                ca, sa = abs(math.cos(pang)), abs(math.sin(pang))
                hx = 0.5 * (pw * ca + ph * sa)
                hy = 0.5 * (pw * sa + ph * ca)
                is_tht = "TH" in str(getattr(p, "pad_type", "")).upper()
                pad_boxes.append((px_m - hx, py_m - hy, px_m + hx, py_m + hy, 0 if is_tht else fp_lyr))
    via_boxes: list[tuple[float, float, float, float]] = []
    for v in board.get_vias():
        vx_m, vy_m = to_mm(v.position.x), to_mm(v.position.y)
        vr = (to_mm(v.diameter) if hasattr(v, "diameter") and v.diameter else 0.6) * 0.5
        via_boxes.append((vx_m - vr, vy_m - vr, vx_m + vr, vy_m + vr))

    # Gather keepout zone bboxes per layer so labels don't overlap RF keepouts
    # (tuple: x0, y0, x1, y1, layers_set where empty set = all layers)
    keepout_boxes: list[tuple[float, float, float, float, set[int]]] = []
    for z in board.get_zones():
        is_ko = (
            getattr(z, "type", None) == ZoneType.ZT_RULE_AREA
            or (callable(getattr(z, "is_rule_area", None)) and z.is_rule_area())
            or (z.net is None)
        )
        if is_ko:
            try:
                zbb = board.get_item_bounding_box(z)
                if zbb:
                    zx0, zy0 = to_mm(zbb.pos.x), to_mm(zbb.pos.y)
                    z_lyrs = {int(l) for l in (getattr(z, "layers", []) or [])}
                    keepout_boxes.append((zx0, zy0, zx0 + to_mm(zbb.size.x), zy0 + to_mm(zbb.size.y), z_lyrs))
            except Exception:
                pass

    def _box_overlaps(a: tuple[float, float, float, float], b: tuple[float, float, float, float], pad: float = 0.0) -> bool:
        return (a[0] - pad) < b[2] and (a[2] + pad) > b[0] and (a[1] - pad) < b[3] and (a[3] + pad) > b[1]

    def _box_box_dist(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
        dx = max(b[0] - a[2], a[0] - b[2], 0.0)
        dy = max(b[1] - a[3], a[1] - b[3], 0.0)
        return math.hypot(dx, dy)

    def _eval_label_box(
        lbox: tuple[float, float, float, float],
        fp_lyr: int,
        self_ref: str,
        placed_boxes: list[tuple[float, float, float, float]],
    ) -> tuple[int, int, int, int, int, float]:
        lbl_hits = sum(1 for pb in placed_boxes if _box_overlaps(lbox, pb, pad=0.15))
        ko_hits = sum(
            1 for kx0, ky0, kx1, ky1, klyrs in keepout_boxes
            if (not klyrs or fp_lyr in klyrs) and _box_overlaps(lbox, (kx0, ky0, kx1, ky1), pad=0.1)
        )
        out_of_board = 0
        if edge_bb is not None:
            if lbox[0] < edge_bb[0] + 0.25 or lbox[2] > edge_bb[2] - 0.25 or lbox[1] < edge_bb[1] + 0.25 or lbox[3] > edge_bb[3] - 0.25:
                out_of_board = 1
        min_pad_d = 5.0
        pad_hits = 0
        req_clr = max(0.15, clearance_mm * 0.30)
        for bx0, by0, bx1, by1, lyr_m in pad_boxes:
            if lyr_m != 0 and lyr_m != fp_lyr:
                continue
            d = _box_box_dist(lbox, (bx0, by0, bx1, by1))
            if d < min_pad_d:
                min_pad_d = d
            if d < req_clr:
                pad_hits += 1
        body_hits = 0
        for oref, (ox0, oy0, ox1, oy1, olyr) in fp_body_boxes.items():
            if oref == self_ref or olyr != fp_lyr:
                continue
            if _box_overlaps(lbox, (ox0, oy0, ox1, oy1), pad=0.12):
                body_hits += 1
        return (lbl_hits, pad_hits, body_hits, ko_hits, out_of_board, min_pad_d)

    sz = from_mm(float(font_size_mm))
    sw = from_mm(float(stroke_width_mm))
    updated = []
    repositioned = 0
    kept_clean = 0
    values_hidden = 0
    placed_label_boxes: list[tuple[float, float, float, float]] = []

    # Sort deterministically by position so neighboring labels resolve cleanly without collisions
    sorted_fps = sorted(
        fps,
        key=lambda f: (round(to_mm(f.position.y), 1), round(to_mm(f.position.x), 1), f.reference_field.text.value if f.reference_field else ""),
    )

    # Pass 1: Keep already-clean existing reference labels in place (only normalizing font/hiding value)
    # so clean designer-placed silkscreen is never scrambled into neighboring outlines.
    needs_move = []
    for fp in sorted_fps:
        ref = fp.reference_field.text.value if fp.reference_field else ""
        if not ref or (ref_set is not None and ref not in ref_set):
            continue
        rf = fp.reference_field
        if rf is None:
            continue

        rf.text.attributes.size = Vector2.from_xy(sz, sz)
        rf.text.attributes.stroke_width = sw
        if hide_values and fp.value_field and fp.value_field.visible:
            fp.value_field.visible = False
            values_hidden += 1

        fp_lyr = int(fp.layer)
        txt_w = max(len(ref) * font_size_mm * 0.82, font_size_mm)
        txt_h = font_size_mm * 1.25
        cur_x, cur_y = to_mm(rf.text.position.x), to_mm(rf.text.position.y)
        try:
            cur_ang = float(rf.text.attributes.angle.degrees) % 180.0
        except Exception:
            cur_ang = 0.0
        is_vert = abs(cur_ang - 90.0) < 45.0
        bw_c = txt_h if is_vert else txt_w
        bh_c = txt_w if is_vert else txt_h
        cur_box = (cur_x - bw_c * 0.5, cur_y - bh_c * 0.5, cur_x + bw_c * 0.5, cur_y + bh_c * 0.5)
        lbl_hits, pad_hits, _body_hits, ko_hits, out_of_board, _ = _eval_label_box(cur_box, fp_lyr, ref, placed_label_boxes)
        if lbl_hits == 0 and pad_hits == 0 and ko_hits == 0 and out_of_board == 0:
            placed_label_boxes.append(cur_box)
            kept_clean += 1
            updated.append(fp)
        else:
            needs_move.append((fp, ref, rf, fp_lyr, txt_w, txt_h))

    # Pass 2: Relocate only colliding/offending reference labels using full multi-ring + diagonal search
    for fp, ref, rf, fp_lyr, txt_w, txt_h in needs_move:
        fbb = fp_body_boxes.get(ref)
        if fbb is not None:
            fx = 0.5 * (fbb[0] + fbb[2])
            fy = 0.5 * (fbb[1] + fbb[3])
            hw = 0.5 * (fbb[2] - fbb[0])
            hh = 0.5 * (fbb[3] - fbb[1])
        else:
            fx, fy = to_mm(fp.position.x), to_mm(fp.position.y)
            hw, hh = 1.2, 0.8

        candidates: list[tuple[float, float, float, int]] = []
        for ring_i, extra in enumerate((0.0, 0.85, 1.7, 2.7)):
            m_y = txt_h * 0.5 + 0.45 + extra
            m_x = txt_w * 0.5 + 0.45 + extra
            m_y90 = txt_w * 0.5 + 0.45 + extra
            m_x90 = txt_h * 0.5 + 0.45 + extra
            candidates.extend([
                (fx, fy - hh - m_y, 0.0, ring_i),               # N horiz
                (fx, fy + hh + m_y, 0.0, ring_i),               # S horiz
                (fx - hw - m_x, fy, 0.0, ring_i),               # W horiz
                (fx + hw + m_x, fy, 0.0, ring_i),               # E horiz
                (fx - hw - m_x * 0.7, fy - hh - m_y, 0.0, ring_i),  # NW
                (fx + hw + m_x * 0.7, fy - hh - m_y, 0.0, ring_i),  # NE
                (fx - hw - m_x * 0.7, fy + hh + m_y, 0.0, ring_i),  # SW
                (fx + hw + m_x * 0.7, fy + hh + m_y, 0.0, ring_i),  # SE
                (fx - hw - m_x90, fy, 90.0, ring_i),            # W vert
                (fx + hw + m_x90, fy, 90.0, ring_i),            # E vert
                (fx, fy - hh - m_y90, 90.0, ring_i),            # N vert
                (fx, fy + hh + m_y90, 90.0, ring_i),            # S vert
            ])

        best_choice = (fx, fy - hh - txt_h * 0.5 - 0.45, 0.0, (fx - txt_w * 0.5, fy - hh - txt_h - 0.45, fx + txt_w * 0.5, fy - hh - 0.45))
        best_score = -1e9
        for cx, cy, ang, ring_i in candidates:
            bw_t = txt_h if ang == 90.0 else txt_w
            bh_t = txt_w if ang == 90.0 else txt_h
            lbox = (cx - bw_t * 0.5, cy - bh_t * 0.5, cx + bw_t * 0.5, cy + bh_t * 0.5)

            lbl_hits, pad_hits, body_hits, ko_hits, out_of_board, min_pad_d = _eval_label_box(lbox, fp_lyr, ref, placed_label_boxes)
            pad_pen = 0.0 if pad_hits == 0 else (80.0 * pad_hits + max(0.0, clearance_mm - min_pad_d) * 30.0)
            score = (
                -120.0 * lbl_hits
                - 60.0 * out_of_board
                - pad_pen
                - 35.0 * body_hits
                - 20.0 * ko_hits
                - 1.6 * ring_i
                - (0.4 if ang == 90.0 else 0.0)
                + min(min_pad_d, 1.5)
            )
            if score > best_score:
                best_score = score
                best_choice = (cx, cy, ang, lbox)
            if lbl_hits == 0 and pad_hits == 0 and body_hits == 0 and ko_hits == 0 and out_of_board == 0 and ring_i == 0:
                break

        best_x, best_y, best_ang, best_box = best_choice
        _write_text_angle_deg(rf.text.attributes, best_ang)
        rf.text.position = Vector2.from_xy_mm(round(best_x, 3), round(best_y, 3))
        placed_label_boxes.append(best_box)
        repositioned += 1
        updated.append(fp)

    if not updated:
        return json.dumps({"status": "no_op", "note": "No matching footprints found."})

    with live_commit(board, f"KiCad Pilot: tidy silkscreen on {len(updated)} footprints"):
        board.update_items(updated)

    return json.dumps(
        {
            "status": "ok",
            "footprints_tidied": len(updated),
            "labels_kept_clean": kept_clean,
            "labels_repositioned": repositioned,
            "values_hidden": values_hidden,
            "font_size_mm": font_size_mm,
            "undoable": True,
        },
        separators=(",", ":"),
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
    clearance_mm: float | None = None,
    refill_zones: bool = True,
) -> str:
    """Insert an obstacle- and diff-pair-aware serpentine meander on a clear straight segment of a net in one Cmd+Z commit.

    Automatically tests both single-sided normal directions (+normal and -normal, preferred for differential pairs so
    the meander bulges away from the paired trace) as well as alternating lobes, checking exact clearance against all
    foreign tracks, vias, rotated pads, and board edges before committing.

    Args:
        net_name: Exact net name to lengthen (e.g. 'USB_D+', 'SPI_MOSI').
        add_length_mm: Exact extra copper length to add in mm (overrides target_length_mm).
        target_length_mm: Desired total net copper length in mm (computes needed delta automatically).
        amplitude_mm: Peak height of each meander lobe perpendicular to the trace (default 0.8 mm).
        pitch_mm: Step pitch along the trace per lobe (default 0.8 mm).
        clearance_mm: Optional minimum clearance to foreign copper in mm (defaults to project DRC floor).
        refill_zones: Refill copper zones after committing if the board has zones (default True).
    """
    from tools.autoroute import _pt_seg_dist, _seg_seg_clearance_ok
    from tools.design_rules import load_project_rules_dict, resolve_net_rule
    from tools.ipc_client import normalize_net_name, resolve_net_name
    from tools.placement import _get_board_edge_bbox
    from tools.routing_and_rules import seg_to_obb_dist

    _, board = connect()
    all_tracks = [t for t in board.get_tracks() if isinstance(t, Track)]
    all_net_names = [t.net.name for t in all_tracks if t.net and t.net.name]
    canon_net = resolve_net_name(all_net_names, net_name) if all_net_names else net_name
    tl = normalize_net_name(canon_net)
    ntracks = [t for t in all_tracks if t.net and normalize_net_name(t.net.name) == tl]
    if not ntracks:
        return json.dumps({"status": "error", "error": f"No tracks found on net '{net_name}'."})

    cur_len = sum(to_mm(t.length()) if callable(t.length) else to_mm(t.length) for t in ntracks)
    delta = float(add_length_mm) if add_length_mm is not None else (
        (float(target_length_mm) - cur_len) if target_length_mm is not None else 0.0
    )
    if delta <= 0.05:
        return json.dumps(
            {"status": "no_op", "current_length_mm": round(cur_len, 3), "note": "Net already meets or exceeds target length."}
        )

    proj_rules = load_project_rules_dict(board)
    net_rule = resolve_net_rule(proj_rules, canon_net)
    eff_clr = max(float(clearance_mm or 0.0), float(net_rule.get("clearance_mm", 0.2)))
    safe_clr = eff_clr + 0.02  # small guardband against 45° / KiCad rounding

    # Collect board edge bbox and foreign copper once
    edge_bb = _get_board_edge_bbox(board)
    all_vias = list(board.get_vias())
    foreign_vias: list[tuple[float, float, float, str]] = []
    for v in all_vias:
        vn = v.net.name if v.net and v.net.name else ""
        if normalize_net_name(vn) == tl:
            continue
        vd = to_mm(v.diameter) if hasattr(v, "diameter") and v.diameter else 0.6
        foreign_vias.append((to_mm(v.position.x), to_mm(v.position.y), vd * 0.5, vn or "via"))

    # Pre-index foreign pads as OBBs: (cx, cy, hx, hy, deg, layer_set_or_none_for_pth, label)
    foreign_pads: list[tuple[float, float, float, float, float, set[int] | None, str]] = []
    for fp in board.get_footprints():
        if not fp.definition:
            continue
        fref = fp.reference_field.text.value if fp.reference_field else ""
        fp_deg = float(fp.orientation.degrees) if getattr(fp, "orientation", None) else 0.0
        for p in fp.definition.pads:
            pn = p.net.name if p.net and p.net.name else ""
            if pn and normalize_net_name(pn) == tl:
                continue
            cx, cy = to_mm(p.position.x), to_mm(p.position.y)
            sz = p.padstack.copper_layer(BoardLayer.BL_F_Cu).size if hasattr(p, "padstack") else None
            # Robustly extract pad size + layers
            pw = ph = 0.6
            try:
                if hasattr(p, "size") and p.size:
                    pw, ph = to_mm(p.size.x), to_mm(p.size.y)
                elif sz:
                    pw, ph = to_mm(sz.x), to_mm(sz.y)
            except Exception:
                pass
            if pw <= 0.01 or ph <= 0.01:
                continue
            is_pth = "PTH" in str(getattr(p, "pad_type", "")) or "NPTH" in str(getattr(p, "pad_type", ""))
            lyr_set: set[int] | None = None
            if not is_pth:
                try:
                    lyr_set = {int(l) for l in (p.padstack.layers or [])} if hasattr(p, "padstack") else None
                except Exception:
                    lyr_set = None
            p_deg = fp_deg
            try:
                if getattr(p, "orientation", None):
                    p_deg = float(p.orientation.degrees)
            except Exception:
                pass
            foreign_pads.append((cx, cy, pw * 0.5, ph * 0.5, p_deg, lyr_set, f"{fref}.{p.number}[{pn}]"))

    def _build_meander_pts(
        sx: float, sy: float, ux: float, uy: float, nx: float, ny: float,
        seg_len: float, ex: float, ey: float,
        lobes: int, eff_amp: float, step_pitch: float, gap_between: float,
        start_s: float, mode: str,
    ) -> list[tuple[float, float]]:
        pts: list[tuple[float, float]] = [(sx, sy)]
        cur_s = start_s
        pts.append((sx + ux * cur_s, sy + uy * cur_s))
        for i in range(lobes):
            if mode == "+normal":
                side = 1.0
            elif mode == "-normal":
                side = -1.0
            else:
                side = 1.0 if (i % 2 == 0) else -1.0
            p1 = (sx + ux * cur_s + nx * (side * eff_amp), sy + uy * cur_s + ny * (side * eff_amp))
            cur_s += step_pitch
            p2 = (sx + ux * cur_s + nx * (side * eff_amp), sy + uy * cur_s + ny * (side * eff_amp))
            p3 = (sx + ux * cur_s, sy + uy * cur_s)
            pts.extend([p1, p2, p3])
            if i + 1 < lobes and gap_between > 0.02:
                cur_s += gap_between
                pts.append((sx + ux * cur_s, sy + uy * cur_s))
        pts.append((ex, ey))
        return pts

    def _eval_meander_clearance(
        pts: list[tuple[float, float]],
        layer_id: int,
        width_mm: float,
        host_seg: Track,
        foreign_layer_tracks: list[tuple[float, float, float, float, float, str]],
    ) -> tuple[bool, float, str]:
        """Return (is_clear, min_clearance_mm, closest_blocker)."""
        half_w = width_mm * 0.5
        min_clr = 999.0
        blocker = ""
        segs = [(a, b) for a, b in zip(pts[:-1], pts[1:]) if math.hypot(b[0] - a[0], b[1] - a[1]) >= 0.02]
        if not segs:
            return False, 0.0, "degenerate"

        # 1. Board edge check (keep at least 0.35 mm inside Edge.Cuts)
        if edge_bb:
            bx0, by0, bx1, by1 = edge_bb
            margin = half_w + 0.35
            for a, b in segs:
                for px, py in (a, b):
                    if px < bx0 + margin or px > bx1 - margin or py < by0 + margin or py > by1 - margin:
                        return False, 0.0, "Edge.Cuts"

        # 2. Self-clearance between non-adjacent meander segments
        for i in range(len(segs)):
            a0, a1 = segs[i]
            for j in range(i + 2, len(segs)):
                b0, b1 = segs[j]
                if not _seg_seg_clearance_ok(a0, a1, b0, b1, width_mm + safe_clr):
                    return False, 0.0, "self_meander"

        # 3. Foreign tracks on same layer
        for a, b in segs:
            minx = min(a[0], b[0]) - half_w - safe_clr - 2.0
            maxx = max(a[0], b[0]) + half_w + safe_clr + 2.0
            miny = min(a[1], b[1]) - half_w - safe_clr - 2.0
            maxy = max(a[1], b[1]) + half_w + safe_clr + 2.0
            for fx0, fy0, fx1, fy1, fw, fn in foreign_layer_tracks:
                if max(fx0, fx1) < minx or min(fx0, fx1) > maxx or max(fy0, fy1) < miny or min(fy0, fy1) > maxy:
                    continue
                req_cc = half_w + fw * 0.5 + safe_clr
                if not _seg_seg_clearance_ok(a, b, (fx0, fy0), (fx1, fy1), req_cc):
                    return False, 0.0, f"track:{fn}"
                # Track approximate clearance margin for tie-breaking
                d_cc = min(
                    _pt_seg_dist(a[0], a[1], fx0, fy0, fx1, fy1),
                    _pt_seg_dist(b[0], b[1], fx0, fy0, fx1, fy1),
                    _pt_seg_dist(fx0, fy0, a[0], a[1], b[0], b[1]),
                    _pt_seg_dist(fx1, fy1, a[0], a[1], b[0], b[1]),
                )
                edge_gap = d_cc - half_w - fw * 0.5
                if edge_gap < min_clr:
                    min_clr = edge_gap
                    blocker = f"track:{fn}"

        # 4. Foreign vias (through-hole)
        for a, b in segs:
            for vx, vy, vr, vn in foreign_vias:
                d_edge = _pt_seg_dist(vx, vy, a[0], a[1], b[0], b[1]) - half_w - vr
                if d_edge < safe_clr:
                    return False, d_edge, f"via:{vn}"
                if d_edge < min_clr:
                    min_clr = d_edge
                    blocker = f"via:{vn}"

        # 5. Foreign pads on same layer or PTH/NPTH
        for a, b in segs:
            for cx, cy, hx, hy, deg, lyr_set, plbl in foreign_pads:
                if lyr_set is not None and layer_id not in lyr_set:
                    continue
                if abs(cx - 0.5 * (a[0] + b[0])) > abs(a[0] - b[0]) * 0.5 + hx + hy + half_w + safe_clr + 1.0:
                    continue
                if abs(cy - 0.5 * (a[1] + b[1])) > abs(a[1] - b[1]) * 0.5 + hx + hy + half_w + safe_clr + 1.0:
                    continue
                d_edge = seg_to_obb_dist(a[0], a[1], b[0], b[1], cx, cy, hx, hy, deg) - half_w
                if d_edge < safe_clr:
                    return False, d_edge, f"pad:{plbl}"
                if d_edge < min_clr:
                    min_clr = d_edge
                    blocker = f"pad:{plbl}"

        return True, min_clr, blocker

    # Sort candidate host segments longest-first
    cand_segs = sorted(
        ntracks,
        key=lambda t: math.hypot(to_mm(t.end.x) - to_mm(t.start.x), to_mm(t.end.y) - to_mm(t.start.y)),
        reverse=True,
    )

    best_choice: dict[str, Any] | None = None
    last_blocker = "segment_too_short"
    layer_tracks_cache: dict[int, list[tuple[float, float, float, float, float, str]]] = {}

    for seg in cand_segs[:8]:
        sx, sy = to_mm(seg.start.x), to_mm(seg.start.y)
        ex, ey = to_mm(seg.end.x), to_mm(seg.end.y)
        seg_len = math.hypot(ex - sx, ey - sy)
        seg_w = to_mm(seg.width) if seg.width else 0.2
        min_step = max(float(pitch_mm), seg_w + safe_clr + 0.05)
        if seg_len < min_step + 0.5:
            continue

        lid = int(seg.layer)
        if lid not in layer_tracks_cache:
            layer_tracks_cache[lid] = [
                (
                    to_mm(t.start.x), to_mm(t.start.y),
                    to_mm(t.end.x), to_mm(t.end.y),
                    to_mm(t.width) if t.width else 0.2,
                    t.net.name if t.net and t.net.name else "",
                )
                for t in all_tracks
                if int(t.layer) == lid and (not t.net or normalize_net_name(t.net.name) != tl)
            ]
        foreign_layer_tracks = layer_tracks_cache[lid]

        ux, uy = (ex - sx) / seg_len, (ey - sy) / seg_len
        nx, ny = -uy, ux

        # Try amplitudes from requested down to smaller heights if tight; prefer single-sided (+normal / -normal)
        amp_candidates = []
        for frac in (1.0, 0.75, 0.55, 0.4):
            a_val = round(max(0.25, float(amplitude_mm) * frac), 3)
            if a_val not in amp_candidates:
                amp_candidates.append(a_val)

        for mode in ("+normal", "-normal", "alternating"):
            # Single-sided meanders need a small gap between adjacent lobes so they don't self-short
            gap_between = (seg_w + safe_clr + 0.05) if mode != "alternating" else 0.0
            for amp_cap in amp_candidates:
                step_pitch = max(min_step, float(pitch_mm))
                stride = step_pitch + gap_between
                max_lobes = int((seg_len - 0.6 + gap_between) / max(stride, 0.2))
                if max_lobes < 1:
                    continue
                lobes_needed = max(1, math.ceil(delta / max(2.0 * amp_cap, 0.1)))
                if lobes_needed > max_lobes:
                    # Only accept partial if we have no full match, skip for now
                    continue
                eff_amp = delta / (2.0 * lobes_needed)
                span = lobes_needed * step_pitch + max(0, lobes_needed - 1) * gap_between
                avail = seg_len - span
                if avail < 0.4:
                    continue
                # Try centered, then shifted earlier/later along the segment
                offsets = [avail * 0.5]
                if avail > 1.2:
                    offsets.extend([0.3, avail - 0.3, avail * 0.25, avail * 0.75])

                for start_s in offsets:
                    pts = _build_meander_pts(
                        sx, sy, ux, uy, nx, ny, seg_len, ex, ey,
                        lobes_needed, eff_amp, step_pitch, gap_between, start_s, mode,
                    )
                    ok, min_clr, blk = _eval_meander_clearance(pts, lid, seg_w, seg, foreign_layer_tracks)
                    if not ok:
                        last_blocker = blk
                        continue
                    # Score: prefer single-sided over alternating, higher clearance margin, fewer lobes
                    mode_bonus = 2.0 if mode != "alternating" else 0.0
                    score = mode_bonus + min(min_clr, 3.0) - 0.05 * lobes_needed
                    if best_choice is None or score > best_choice["score"]:
                        best_choice = {
                            "score": score,
                            "seg": seg,
                            "pts": pts,
                            "lobes": lobes_needed,
                            "eff_amp": eff_amp,
                            "mode": mode,
                            "min_clr": min_clr,
                        }
                # If we found a clean single-sided placement on this segment at full amplitude, no need to shrink amp
                if best_choice and best_choice["seg"] is seg and best_choice["mode"] != "alternating" and best_choice["min_clr"] >= 0.4:
                    break
        if best_choice and best_choice["mode"] != "alternating" and best_choice["min_clr"] >= 0.4:
            break

    if best_choice is None:
        return json.dumps(
            {
                "status": "error",
                "net": canon_net,
                "error": (
                    f"Could not place a collision-free +{delta:.3f} mm meander on '{canon_net}' "
                    f"(closest blocker: {last_blocker}). Live board was NOT modified; try smaller amplitude_mm/pitch_mm "
                    f"or route a manual meander via route_segments_batch."
                ),
                "current_length_mm": round(cur_len, 3),
                "requested_delta_mm": round(delta, 3),
            },
            separators=(",", ":"),
        )

    best_seg = best_choice["seg"]
    pts = best_choice["pts"]
    lobes_needed = best_choice["lobes"]
    eff_amp = best_choice["eff_amp"]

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
    with live_commit(board, f"KiCad Pilot: tune {canon_net} (+{added_actual} mm)"):
        board.remove_items([best_seg])
        board.create_items(new_tracks)

    zones_refilled = False
    if refill_zones:
        try:
            if board.get_zones():
                board.refill_zones()
                zones_refilled = True
        except Exception:
            pass

    return json.dumps(
        {
            "status": "ok",
            "net": canon_net,
            "previous_length_mm": round(cur_len, 3),
            "added_length_mm": added_actual,
            "new_length_mm": round(cur_len + added_actual, 3),
            "lobes": lobes_needed,
            "amplitude_mm": round(eff_amp, 3),
            "side_chosen": best_choice["mode"],
            "min_foreign_clearance_mm": round(best_choice["min_clr"], 3),
            "zones_refilled": zones_refilled,
            "undoable": True,
        },
        separators=(",", ":"),
    )


# ---------------------------------------------------------------------------
# 5. IC Escape Fanout & Turnkey JLCPCB Fab Export
# ---------------------------------------------------------------------------

def fanout_ic(
    reference: str | list[str],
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

    Board-wide mode (a list of references, or '*' for every footprint, e.g. `reference='*', nets=['GND']`)
    drops a plane via next to each SMD pad: through-hole pads are skipped, and with skip_already_connected
    a pad is skipped only if a same-net via already sits within 2 x via_offset_mm.

    Args:
        reference: Footprint reference (e.g. 'U7'), a list of references, or '*' for all footprints ('*' requires nets).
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
    multi = not isinstance(reference, str) or reference == "*"
    if reference == "*":
        if not nets:
            return json.dumps({"status": "error", "error": "reference='*' requires nets (e.g. ['GND'])."})
        targets = [f for f in all_fps if f.definition]
    else:
        wanted = [reference] if isinstance(reference, str) else list(reference)
        targets = [f for f in all_fps if f.definition and f.reference_field and f.reference_field.text.value in wanted]
    if not targets:
        return json.dumps({"status": "error", "error": f"Footprint '{reference}' not found."})
    label = reference if isinstance(reference, str) else ",".join(reference)

    # Count total pads per net across the board so single-pin / NC nets are never fanned out
    net_pad_counts: dict[str, int] = {}
    # Tuple: (net_lower, px, py, half_x, half_y, rad_max, is_tht, layer_id)
    foreign_pads: list[tuple[str, float, float, float, float, bool, int]] = []
    for ofp in all_fps:
        if not ofp.definition:
            continue
        ofp_lyr = int(ofp.layer)
        for op in ofp.definition.pads:
            on = op.net.name if op.net and op.net.name else ""
            if on:
                net_pad_counts[on.lower()] = net_pad_counts.get(on.lower(), 0) + 1
            opx, opy = to_mm(op.position.x), to_mm(op.position.y)
            pw, ph = 0.7, 0.7
            try:
                sz = op.padstack.copper_layers[0].size
                pw, ph = max(to_mm(sz.x), 0.15), max(to_mm(sz.y), 0.15)
            except Exception:
                pass
            opr = max(pw, ph) * 0.5
            is_tht = "TH" in str(getattr(op, "pad_type", "")).upper()
            foreign_pads.append((on.lower(), opx, opy, opr, min(pw, ph) * 0.5, is_tht, ofp_lyr))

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

    from tools.placement import _rotate_offset_kicad

    created_tracks: list[Track] = []
    created_vias: list[Via] = []
    placed_details: list[dict[str, Any]] = []
    skipped_nc = 0
    skipped_blocked: list[dict[str, Any]] = []
    v_rad = float(via_diameter_mm) * 0.5
    stub_hw = float(track_width_mm) * 0.5

    def _check_fanout_path(
        pnet_l: str,
        fp_lyr_id: int,
        segs: list[tuple[float, float, float, float]],
        vx: float,
        vy: float,
    ) -> str | None:
        for vn, ox, oy, orad in placed_vias:
            if math.hypot(vx - ox, vy - oy) < (v_rad + orad + clearance_mm):
                return f"via ({vn or 'unnetted'})"
            if vn != pnet_l:
                for sx0, sy0, ex0, ey0 in segs:
                    if _pt_seg(ox, oy, sx0, sy0, ex0, ey0) < (stub_hw + orad + clearance_mm):
                        return f"stub vs via ({vn or 'unnetted'})"
        for on, opx, opy, opr, opr_min, is_tht, ofp_lyr in foreign_pads:
            if on == pnet_l:
                continue
            if math.hypot(vx - opx, vy - opy) < (v_rad + opr + clearance_mm):
                return f"pad ({on})"
            if is_tht or ofp_lyr == fp_lyr_id:
                for sx0, sy0, ex0, ey0 in segs:
                    if _pt_seg(opx, opy, sx0, sy0, ex0, ey0) < (stub_hw + opr_min + clearance_mm * 0.9):
                        return f"stub vs pad ({on})"
        for tn, tlyr, sx, sy, ex, ey, thw in all_tracks_obs:
            if tn == pnet_l:
                continue
            if _pt_seg(vx, vy, sx, sy, ex, ey) < (v_rad + thw + clearance_mm):
                return f"track ({tn})"
            if tlyr == fp_lyr_id:
                for sx0, sy0, ex0, ey0 in segs:
                    # Sample along segment for fast clearance check against same-layer foreign tracks
                    for frac in (0.25, 0.5, 0.75, 1.0):
                        mx = sx0 + (ex0 - sx0) * frac
                        my = sy0 + (ey0 - sy0) * frac
                        if _pt_seg(mx, my, sx, sy, ex, ey) < (stub_hw + thw + clearance_mm):
                            return f"same-layer track ({tn})"
        return None

    for fp, p in ((f, p) for f in targets for p in f.definition.pads):
        if multi and p.pad_type != PadType.PT_SMD:
            continue  # through-hole pads already reach both layers
        cx, cy = to_mm(fp.position.x), to_mm(fp.position.y)
        fp_layer = fp.layer if fp.layer in (BoardLayer.BL_F_Cu, BoardLayer.BL_B_Cu) else BoardLayer.BL_F_Cu
        fp_lyr_id = int(fp_layer)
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
        pad_half = 0.25
        try:
            psz = p.padstack.copper_layers[0].size
            pad_half = max(to_mm(psz.x), to_mm(psz.y)) * 0.5 + 0.08
        except Exception:
            pass
        if skip_already_connected and multi:
            if any(vn == pnet_l and math.hypot(px - ox, py - oy) <= via_offset_mm * 2 for vn, ox, oy, _ in placed_vias):
                continue
        elif skip_already_connected:
            pts_same = existing_pts_by_net.get(pnet_l, ())
            if any(math.hypot(px - ex, py - ey) <= max(0.25, pad_half) for ex, ey in pts_same):
                continue

        dx, dy = px - cx, py - cy
        if abs(dx) < 0.05 and abs(dy) < 0.05:
            continue

        # Compute exact perpendicular outward normal in footprint's rotated local frame!
        try:
            fp_deg = float(fp.orientation.degrees)
        except Exception:
            fp_deg = 0.0
        ldx, ldy = _rotate_offset_kicad(dx, dy, -fp_deg)
        if abs(ldx) >= abs(ldy):
            ulx, uly = (1.0 if ldx > 0 else -1.0), 0.0
        else:
            ulx, uly = 0.0, (1.0 if ldy > 0 else -1.0)
        ux, uy = _rotate_offset_kicad(ulx, uly, fp_deg)
        # Tangent unit vector along pad row for splayed 2-segment escape on fine-pitch ICs
        tx, ty = -uy, ux

        # Try straight staggered offsets first, then straight exit + splayed tail (solves 0.5mm-pitch QFN/LQFP!)
        chosen_segs: list[tuple[float, float, float, float]] | None = None
        chosen_via: tuple[float, float] | None = None
        last_reason = "blocked"

        straight_exit = max(0.85, pad_half + 0.45)
        mx0, my0 = px + ux * straight_exit, py + uy * straight_exit
        cand_paths: list[tuple[list[tuple[float, float, float, float]], float, float]] = []
        for off in (via_offset_mm, via_offset_mm + 0.75, via_offset_mm + 1.5, via_offset_mm + 2.25):
            cand_paths.append(([(px, py, px + ux * off, py + uy * off)], px + ux * off, py + uy * off))
        for extra_out in (0.7, 1.3, 2.0, 2.7):
            for lat in (-0.6, 0.6, -1.2, 1.2, -1.8, 1.8):
                vx_c = mx0 + ux * extra_out + tx * lat
                vy_c = my0 + uy * extra_out + ty * lat
                cand_paths.append(([(px, py, mx0, my0), (mx0, my0, vx_c, vy_c)], vx_c, vy_c))

        for segs_c, vx_c, vy_c in cand_paths:
            reason = _check_fanout_path(pnet_l, fp_lyr_id, segs_c, vx_c, vy_c)
            if reason is None:
                chosen_segs = segs_c
                chosen_via = (vx_c, vy_c)
                break
            if last_reason == "blocked":
                last_reason = reason

        if chosen_segs is None or chosen_via is None:
            skipped_blocked.append({"ref": fp.reference_field.text.value, "pad": p.number, "net": pnet, "reason": last_reason})
            continue

        vx, vy = chosen_via
        for sx0, sy0, ex0, ey0 in chosen_segs:
            tr = Track()
            tr.net = p.net
            tr.layer = fp_layer
            tr.width = from_mm(float(track_width_mm))
            tr.start = Vector2.from_xy_mm(round(sx0, 4), round(sy0, 4))
            tr.end = Vector2.from_xy_mm(round(ex0, 4), round(ey0, 4))
            created_tracks.append(tr)
            all_tracks_obs.append((pnet_l, fp_lyr_id, sx0, sy0, ex0, ey0, stub_hw))

        v = Via()
        v.type = ViaType.VT_THROUGH
        v.net = p.net
        v.position = Vector2.from_xy_mm(round(vx, 4), round(vy, 4))
        v.diameter = from_mm(float(via_diameter_mm))
        v.drill_diameter = from_mm(float(via_drill_mm))
        created_vias.append(v)
        placed_vias.append((pnet_l, vx, vy, v_rad))
        placed_details.append({"ref": fp.reference_field.text.value, "pad": p.number, "net": pnet, "via_mm": [round(vx, 3), round(vy, 3)]})

    if not created_vias:
        return json.dumps(
            {
                "status": "no_op",
                "note": f"No unrouted clear pads needed fanout on {label}.",
                "skipped_nc_or_single_pin": skipped_nc,
                "skipped_blocked": skipped_blocked,
            },
            separators=(",", ":"),
        )

    with live_commit(board, f"KiCad Pilot: fanout {label} ({len(created_vias)} vias)"):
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
        separators=(",", ":"),
    )


# ---------------------------------------------------------------------------
# JLCPCB BOM Generation & CPL Pin-1 Rotation Normalization Helpers
# ---------------------------------------------------------------------------

# Ordered (regex_pattern, offset_deg) rules for well-known KiCad-vs-JLCPCB
# footprint Pin-1 / polarity orientation discrepancies (matched against the
# footprint name with any "Library:" prefix stripped, case-insensitively).
JLCPCB_CPL_ROTATION_OFFSETS: list[tuple[str, int]] = [
    (r"(?:^|[_-])SOT-?23(?:$|[_-])", 180),
    (r"(?:^|[_-])SOT-?323(?:$|[_-])", 180),
    (r"(?:^|[_-])SOT-?363(?:$|[_-])", 180),
    (r"(?:^|[_-])SC-?70(?:$|[_-])", 180),
    (r"(?:^|[_-])SOT-?223(?:$|[_-])", 180),
    (r"(?:^|[_-])SOIC(?:$|[_\d-])", 270),
    (r"(?:^|[_-])T?SSOP(?:$|[_\d-])", 270),
    (r"(?:^|[_-])(?:MSOP|HSOP|QSOP|VSOP|SOP)(?:$|[_\d-])", 270),
    (r"(?:^|[_-])(?:[VWU]?QFN|[VWU]?DFN|H?L?T?QFP)(?:$|[_\d-])", 270),
    (r"(?:^|[_-])D_SOD-?(?:123|323|523)(?:$|[_-])", 180),
    (r"(?:^|[_-])D_SM[ABC](?:$|[_-])", 180),
    (r"^LED_", 180),
    (r"USB_C_Receptacle", 180),
]
_COMPILED_JLCPCB_ROTATION_OFFSETS: list[tuple[re.Pattern[str], int]] = [
    (re.compile(pat, re.IGNORECASE), deg) for pat, deg in JLCPCB_CPL_ROTATION_OFFSETS
]

_REF_NUM_SPLIT_RE = re.compile(r"(\d+)")
_LCSC_CODE_RE = re.compile(r"\b(C\d{4,9})\b", re.IGNORECASE)
_LCSC_PROP_KEYS: tuple[str, ...] = (
    "lcsc",
    "lcsc part",
    "lcsc part #",
    "lcsc_part",
    "lcsc#",
    "lcsc_pn",
    "lcsc pn",
    "jlc",
    "jlcpcb",
    "jlc part",
    "jlcpcb part",
    "partnumber",
    "part_number",
    "part number",
)
_EXCLUDED_REF_RE = re.compile(
    r"^(?:TP(?:\d|[_-]|$)|H(?:\d|[_-]|$)|MH(?:\d|[_-]|$)|FID|LOGO|G\*\*\*|REF\*\*)",
    re.IGNORECASE,
)
_EXCLUDED_FP_OR_VAL_RE = re.compile(
    r"(?:mounting[_\s-]?hole|fiducial|test[_\s-]?point|silkscreen[_\s-]?logo|oshw[_\s-]?logo)",
    re.IGNORECASE,
)
_DNP_WORD_RE = re.compile(r"(?:\bDNP\b|do\s+not\s+populate)", re.IGNORECASE)


def _natural_ref_key(ref: str) -> tuple[tuple[int, Any], ...]:
    """Natural sort key for designators so C1, C2, C10 sort numerically."""
    out: list[tuple[int, Any]] = []
    for tok in _REF_NUM_SPLIT_RE.split(ref.strip()):
        if not tok:
            continue
        if tok.isdigit():
            out.append((1, int(tok)))
        else:
            out.append((0, tok.upper()))
    return tuple(out)


def _strip_fp_lib(footprint: str) -> str:
    fp = (footprint or "").strip()
    return fp.split(":", 1)[-1].strip() if ":" in fp else fp


def get_jlcpcb_cpl_rotation_offset(footprint: str) -> int:
    """Return the JLCPCB Pin-1 rotation offset in degrees (0, 90, 180, or 270) for a footprint name."""
    short_fp = _strip_fp_lib(footprint)
    if not short_fp:
        return 0
    for rx, offset_deg in _COMPILED_JLCPCB_ROTATION_OFFSETS:
        if rx.search(short_fp):
            return int(offset_deg)
    return 0


def compute_jlcpcb_cpl_rotation(
    footprint: str,
    kicad_rot_deg: float,
    layer: str = "Top",
) -> tuple[float, int]:
    """Compute JLCPCB CPL rotation (0..360) and Pin-1 offset from KiCad footprint rotation and layer.

    Bottom-layer footprints undergo `(-rot) % 360` mirroring normalization before applying the
    JLCPCB package Pin-1 offset.
    """
    is_bottom = (layer or "Top").strip().lower().startswith("b")
    offset_deg = get_jlcpcb_cpl_rotation_offset(footprint)
    base = (-float(kicad_rot_deg)) % 360.0 if is_bottom else float(kicad_rot_deg) % 360.0
    jlcpcb_rot = round((base + offset_deg) % 360.0, 4) % 360.0
    if jlcpcb_rot == 0.0:
        jlcpcb_rot = 0.0  # avoid -0.0
    return jlcpcb_rot, offset_deg


def _format_rot(val: float) -> str:
    rounded = round(float(val), 4)
    if rounded == 0.0:
        return "0"
    if abs(rounded - round(rounded)) < 1e-6:
        return str(int(round(rounded)))
    return f"{rounded:.4f}".rstrip("0").rstrip(".")


def _extract_lcsc_code(properties: dict[str, str] | None) -> str:
    """Extract a valid `C\\d{4,9}` LCSC part number from component properties."""
    if not properties:
        return ""
    norm_map: dict[str, str] = {}
    for k, v in properties.items():
        if k is None or v is None:
            continue
        nk = re.sub(r"\s+", " ", str(k).strip().lower())
        sv = str(v).strip()
        if sv and nk not in norm_map:
            norm_map[nk] = sv
    for key in _LCSC_PROP_KEYS:
        raw = norm_map.get(key)
        if not raw:
            continue
        m = _LCSC_CODE_RE.search(raw)
        if m:
            return m.group(1).upper()
    # Also scan any custom property key containing "lcsc" or "jlc"
    for nk, raw in norm_map.items():
        if "lcsc" in nk or "jlc" in nk:
            m = _LCSC_CODE_RE.search(raw)
            if m:
                return m.group(1).upper()
    return ""


def _is_excluded_from_bom(
    ref: str,
    value: str,
    footprint: str,
    *,
    dnp: bool = False,
    exclude_from_bom: bool = False,
    properties: dict[str, str] | None = None,
) -> bool:
    """Return True if a component is mechanical, fiducial, testpoint, DNP, or excluded from BOM."""
    if dnp or exclude_from_bom:
        return True
    ref_s = (ref or "").strip()
    if not ref_s or ref_s.startswith("#"):
        return True
    if _EXCLUDED_REF_RE.match(ref_s):
        return True
    val_s = (value or "").strip()
    fp_s = (footprint or "").strip()
    if _DNP_WORD_RE.search(val_s):
        return True
    if _EXCLUDED_FP_OR_VAL_RE.search(fp_s) or _EXCLUDED_FP_OR_VAL_RE.search(val_s):
        return True
    if properties:
        for k, v in properties.items():
            kl = str(k).strip().lower()
            vl = str(v).strip().lower()
            if kl in ("dnp", "do_not_populate", "do not populate") and vl in ("1", "yes", "true", "dnp"):
                return True
            if kl in ("populate", "in_bom") and vl in ("0", "no", "false"):
                return True
            if kl == "exclude_from_bom" and vl in ("1", "yes", "true"):
                return True
    return False


def _unescape_sexpr_str(s: str) -> str:
    return s.replace('\\"', '"').replace("\\\\", "\\")


def _parse_pcb_footprints_for_bom(pcb_text: str) -> list[dict[str, Any]]:
    """Extract footprint metadata (ref, value, footprint, dnp, exclude_from_bom, properties) from `.kicad_pcb` text."""
    parts: list[dict[str, Any]] = []
    if not pcb_text:
        return parts

    n = len(pcb_text)
    depth = 0
    in_str = False
    i = 0
    prop_re = re.compile(r'\(property\s+"((?:\\.|[^"\\])*)"\s+"((?:\\.|[^"\\])*)"')
    fp_head_re = re.compile(r'^\(footprint\s+"((?:\\.|[^"\\])*)"')
    attr_re = re.compile(r'\(attr\s+([^\)]+)\)')
    fp_ref_re = re.compile(r'\(fp_text\s+reference\s+"((?:\\.|[^"\\])*)"')
    fp_val_re = re.compile(r'\(fp_text\s+value\s+"((?:\\.|[^"\\])*)"')

    while i < n:
        ch = pcb_text[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == "(":
            if depth == 1 and pcb_text.startswith("(footprint", i) and (i + 10 < n and pcb_text[i + 10] in " \t\r\n"):
                start = i
                sub_depth = 0
                sub_str = False
                j = i
                while j < n:
                    c2 = pcb_text[j]
                    if sub_str:
                        if c2 == "\\" and j + 1 < n:
                            j += 2
                            continue
                        if c2 == '"':
                            sub_str = False
                        j += 1
                        continue
                    if c2 == '"':
                        sub_str = True
                        j += 1
                        continue
                    if c2 == "(":
                        sub_depth += 1
                    elif c2 == ")":
                        sub_depth -= 1
                        if sub_depth == 0:
                            j += 1
                            break
                    j += 1
                block = pcb_text[start:j]
                m_head = fp_head_re.match(block)
                fp_id = _unescape_sexpr_str(m_head.group(1)) if m_head else ""
                props: dict[str, str] = {}
                for pm in prop_re.finditer(block):
                    pk = _unescape_sexpr_str(pm.group(1))
                    pv = _unescape_sexpr_str(pm.group(2))
                    props[pk] = pv
                ref = props.get("Reference", "")
                val = props.get("Value", "")
                if not ref:
                    m_r = fp_ref_re.search(block)
                    if m_r:
                        ref = _unescape_sexpr_str(m_r.group(1))
                if not val:
                    m_v = fp_val_re.search(block)
                    if m_v:
                        val = _unescape_sexpr_str(m_v.group(1))
                attrs_tokens: set[str] = set()
                for am in attr_re.finditer(block):
                    attrs_tokens.update(tok.strip().lower() for tok in am.group(1).split())
                dnp = ("dnp" in attrs_tokens) or bool(re.search(r"\(dnp\s+yes\)", block))
                excl_bom = ("exclude_from_bom" in attrs_tokens) or bool(re.search(r"\(exclude_from_bom\s+yes\)", block))
                if ref:
                    parts.append({
                        "ref": ref.strip(),
                        "value": val.strip(),
                        "footprint": fp_id.strip(),
                        "dnp": dnp,
                        "exclude_from_bom": excl_bom,
                        "properties": props,
                    })
                i = j
                continue
            depth += 1
            i += 1
            continue
        if ch == ")":
            depth = max(0, depth - 1)
            i += 1
            continue
        i += 1

    return parts


def _collect_board_bom_parts(board, snap_pcb: Path | None, real_pcb: Path | None) -> list[dict[str, Any]]:
    """Collect component BOM metadata from snapshot `.kicad_pcb`, live board footprints, and project schematics."""
    by_ref: dict[str, dict[str, Any]] = {}

    # 1. Full S-expression parse from temp board snapshot (authoritative for properties, attrs, DNP, footprint ID)
    if snap_pcb is not None and snap_pcb.exists():
        try:
            pcb_txt = snap_pcb.read_text(encoding="utf-8", errors="replace")
            for p in _parse_pcb_footprints_for_bom(pcb_txt):
                by_ref[p["ref"]] = p
        except Exception:
            pass

    # 2. Merge / supplement from live or mocked board.get_footprints()
    try:
        for fp in board.get_footprints():
            ref = ""
            if getattr(fp, "reference_field", None) and getattr(fp.reference_field, "text", None):
                ref = str(fp.reference_field.text.value or "").strip()
            if not ref:
                continue
            val = ""
            if getattr(fp, "value_field", None) and getattr(fp.value_field, "text", None):
                val = str(fp.value_field.text.value or "").strip()
            fp_id = ""
            defn = getattr(fp, "definition", None)
            if defn is not None and getattr(defn, "id", None) is not None:
                did = defn.id
                lib = str(getattr(did, "library_nickname", "") or getattr(did, "library", "") or "").strip()
                name = str(getattr(did, "name", "") or "").strip()
                if lib and name:
                    fp_id = f"{lib}:{name}"
                elif name:
                    fp_id = name
            if not fp_id and isinstance(getattr(fp, "footprint", None), str):
                fp_id = fp.footprint.strip()

            attrs = getattr(fp, "attributes", None)
            dnp = bool(getattr(attrs, "do_not_populate", False)) if attrs is not None else False
            excl_bom = bool(getattr(attrs, "exclude_from_bill_of_materials", False)) if attrs is not None else False

            fp_props: dict[str, str] = {}
            raw_props = getattr(fp, "properties", None)
            if isinstance(raw_props, dict):
                for pk, pv in raw_props.items():
                    if pv is not None:
                        fp_props[str(pk)] = str(pv)
            for fld in getattr(fp, "texts_and_fields", None) or ():
                fname = str(getattr(fld, "name", "") or "").strip()
                ftxt = getattr(fld, "text", None)
                fval = str(getattr(ftxt, "value", "") or "").strip() if ftxt is not None else ""
                if fname and fval:
                    fp_props[fname] = fval

            if ref in by_ref:
                entry = by_ref[ref]
                if not entry["value"] and val:
                    entry["value"] = val
                if not entry["footprint"] and fp_id:
                    entry["footprint"] = fp_id
                entry["dnp"] = bool(entry["dnp"] or dnp)
                entry["exclude_from_bom"] = bool(entry["exclude_from_bom"] or excl_bom)
                for pk, pv in fp_props.items():
                    entry["properties"].setdefault(pk, pv)
            else:
                by_ref[ref] = {
                    "ref": ref,
                    "value": val,
                    "footprint": fp_id,
                    "dnp": dnp,
                    "exclude_from_bom": excl_bom,
                    "properties": fp_props,
                }
    except Exception:
        pass

    # 3. Enrich with schematic symbol properties (LCSC, Value, Footprint, DNP) safely
    try:
        from tools.schematic import _extract_schematic_data, _find_project_schematics

        _, sheets = _find_project_schematics()
        if real_pcb is not None:
            proj_parent = real_pcb.parent.resolve()
            sheets = [s for s in sheets if s.parent.resolve() == proj_parent]
        for sp in sheets:
            sch_data = _extract_schematic_data(sp)
            # Also scan raw sheet for explicit (dnp yes) / (in_bom no) on symbols if needed
            for sym in sch_data.get("symbols") or []:
                sref = str(sym.get("reference") or "").strip()
                if not sref or sref not in by_ref:
                    continue
                entry = by_ref[sref]
                if not entry["value"] and sym.get("value"):
                    entry["value"] = str(sym["value"]).strip()
                if not entry["footprint"] and sym.get("footprint"):
                    entry["footprint"] = str(sym["footprint"]).strip()
                sprops = sym.get("properties") or {}
                # If PCB lacks a valid LCSC code, copy schematic properties (including LCSC)
                pcb_has_lcsc = bool(_extract_lcsc_code(entry["properties"]))
                for pk, pv in sprops.items():
                    if not pv:
                        continue
                    if pk not in entry["properties"] or (
                        not pcb_has_lcsc and any(tok in pk.lower() for tok in ("lcsc", "jlc", "part"))
                    ):
                        entry["properties"][pk] = str(pv)
    except Exception:
        pass

    return list(by_ref.values())


def build_jlcpcb_bom_rows(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """Filter mechanical/DNP parts, extract LCSC codes, and group JLCPCB SMT BOM rows."""
    excluded_refs: list[str] = []
    missing_lcsc_refs: list[str] = []
    groups: dict[tuple[str, str, str], list[str]] = {}
    total_bom_parts = 0

    for p in parts:
        ref = str(p.get("ref") or "").strip()
        if not ref:
            continue
        val = str(p.get("value") or "").strip()
        fp_raw = str(p.get("footprint") or "").strip()
        props = p.get("properties") or {}
        if _is_excluded_from_bom(
            ref,
            val,
            fp_raw,
            dnp=bool(p.get("dnp", False)),
            exclude_from_bom=bool(p.get("exclude_from_bom", False)),
            properties=props,
        ):
            excluded_refs.append(ref)
            continue

        fp_short = _strip_fp_lib(fp_raw)
        lcsc = _extract_lcsc_code(props)
        if not lcsc:
            missing_lcsc_refs.append(ref)
        key = (val, fp_short, lcsc)
        groups.setdefault(key, []).append(ref)
        total_bom_parts += 1

    rows: list[dict[str, Any]] = []
    for (comment, footprint, lcsc), refs in groups.items():
        sorted_refs = sorted(set(refs), key=_natural_ref_key)
        rows.append({
            "Comment": comment,
            "Designator": ",".join(sorted_refs),
            "Footprint": footprint,
            "LCSC Part #": lcsc,
            "_sort_key": _natural_ref_key(sorted_refs[0]),
            "_qty": len(sorted_refs),
        })

    rows.sort(key=lambda r: r["_sort_key"])
    for r in rows:
        r.pop("_sort_key", None)

    return {
        "rows": rows,
        "bom_unique_lines": len(rows),
        "bom_total_parts": total_bom_parts,
        "missing_lcsc_refs": sorted(set(missing_lcsc_refs), key=_natural_ref_key),
        "excluded_non_bom_refs": sorted(set(excluded_refs), key=_natural_ref_key),
    }


def export_jlcpcb_fab(output_dir: str = "", apply_cpl_rotations: bool = True) -> str:
    """Export turnkey JLCPCB fabrication & SMT assembly files (Gerbers, drill, gerbers.zip, BOM CSV, and CPL CSV).

    Never overwrites your saved .kicad_pcb file on disk — exports from an in-memory snapshot.
    Filters Gerber layers to standard JLCPCB fabrication layers (copper, solder mask, silkscreen,
    solder paste, and Edge.Cuts), packages a ready-to-upload `gerbers.zip`, generates a grouped
    `bom_jlcpcb.csv` (`Comment,Designator,Footprint,LCSC Part #`) excluding mechanical/DNP parts,
    and formats the CPL CSV (`Designator,Mid X,Mid Y,Layer,Rotation`) with deterministic JLCPCB
    Pin-1 rotation offsets and bottom-layer mirroring normalization when `apply_cpl_rotations=True`.
    """
    _, board = connect()
    real_pcb = get_board_file_path(board)
    out_root = Path(output_dir) if output_dir.strip() else ((real_pcb.parent / "fab_output") if real_pcb else Path("/tmp/kicad_fab_output"))
    gerber_dir = out_root / "gerbers"
    gerber_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(board.name).stem
    cpl_csv = out_root / f"{stem}_cpl.csv"
    bom_csv = out_root / "bom_jlcpcb.csv"
    raw_pos_csv = out_root / f".{stem}_pos_raw.csv"
    gerber_zip = out_root / f"{stem}_gerbers.zip"

    # Build standard JLCPCB fabrication layer list (2L / 4L / 6L+)
    try:
        n_cu = int(board.get_copper_layer_count())
    except Exception:
        n_cu = 2
    cu_layers = ["F.Cu"] + [f"In{i}.Cu" for i in range(1, max(1, n_cu - 1))] + ["B.Cu"]
    fab_layers = ",".join(
        cu_layers + ["F.Mask", "B.Mask", "F.Silkscreen", "B.Silkscreen", "F.Paste", "B.Paste", "Edge.Cuts"]
    )

    with temp_board_snapshot(board) as snap_pcb:
        bom_parts = _collect_board_bom_parts(board, snap_pcb, real_pcb)
        g_proc = subprocess.run(
            [KICAD_CLI, "pcb", "export", "gerbers", "--layers", fab_layers, "-o", str(gerber_dir), str(snap_pcb)],
            capture_output=True, text=True, timeout=60,
        )
        d_proc = subprocess.run(
            [KICAD_CLI, "pcb", "export", "drill", "-o", str(gerber_dir) + "/", "--format", "excellon", str(snap_pcb)],
            capture_output=True, text=True, timeout=60,
        )
        p_proc = subprocess.run(
            [KICAD_CLI, "pcb", "export", "pos", "--format", "csv", "--units", "mm", "--side", "both", "-o", str(raw_pos_csv), str(snap_pcb)],
            capture_output=True, text=True, timeout=60,
        )

    # Build and write grouped JLCPCB SMT BOM (`bom_jlcpcb.csv`)
    bom_result = build_jlcpcb_bom_rows(bom_parts)
    fp_by_ref_map = {str(p.get("ref") or "").strip(): str(p.get("footprint") or "").strip() for p in bom_parts}
    with bom_csv.open("w", encoding="utf-8", newline="") as bfout:
        bwriter = csv.writer(bfout)
        bwriter.writerow(["Comment", "Designator", "Footprint", "LCSC Part #"])
        for row in bom_result["rows"]:
            bwriter.writerow([
                row["Comment"],
                row["Designator"],
                row["Footprint"],
                row["LCSC Part #"],
            ])

    # Convert KiCad pos CSV (Ref,Val,Package,PosX,PosY,Rot,Side) -> JLCPCB CPL (Designator,Mid X,Mid Y,Layer,Rotation)
    cpl_ok = False
    cpl_rotation_adjustments: list[dict[str, Any]] = []
    if p_proc.returncode == 0 and raw_pos_csv.exists():
        try:
            with raw_pos_csv.open("r", encoding="utf-8", newline="") as fin, cpl_csv.open("w", encoding="utf-8", newline="") as fout:
                reader = csv.DictReader(fin)
                writer = csv.writer(fout)
                writer.writerow(["Designator", "Mid X", "Mid Y", "Layer", "Rotation"])
                for row in reader:
                    ref = (row.get("Ref") or "").strip()
                    pkg = (row.get("Package") or "").strip() or fp_by_ref_map.get(ref, "")
                    side_raw = (row.get("Side") or "top").strip().lower()
                    layer_lbl = "Bottom" if side_raw.startswith("b") else "Top"
                    rot_raw = (row.get("Rot") or "0").strip()
                    rot_out = rot_raw
                    if apply_cpl_rotations:
                        try:
                            kicad_rot = float(rot_raw or "0")
                        except ValueError:
                            kicad_rot = 0.0
                        jlcpcb_rot, offset_deg = compute_jlcpcb_cpl_rotation(pkg, kicad_rot, layer_lbl)
                        rot_out = _format_rot(jlcpcb_rot)
                        is_bottom = layer_lbl == "Bottom"
                        changed_by_mirror = is_bottom and abs((jlcpcb_rot - (kicad_rot % 360.0) + 180.0) % 360.0 - 180.0) > 1e-4
                        if offset_deg != 0 or changed_by_mirror:
                            cpl_rotation_adjustments.append({
                                "ref": ref,
                                "footprint": _strip_fp_lib(pkg),
                                "layer": layer_lbl,
                                "kicad_rot": round(kicad_rot, 3),
                                "offset_deg": offset_deg,
                                "jlcpcb_rot": round(jlcpcb_rot, 3),
                            })
                    writer.writerow([
                        ref,
                        (row.get("PosX") or "0").strip(),
                        (row.get("PosY") or "0").strip(),
                        layer_lbl,
                        rot_out,
                    ])
            cpl_ok = cpl_csv.exists() and cpl_csv.stat().st_size > 0
        finally:
            try:
                raw_pos_csv.unlink()
            except OSError:
                pass

    files = sorted(p.name for p in gerber_dir.iterdir() if p.is_file())
    if files:
        with zipfile.ZipFile(gerber_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for fname in files:
                zf.write(gerber_dir / fname, arcname=fname)

    gerber_zip_str = str(gerber_zip) if gerber_zip.exists() else None
    cpl_csv_str = str(cpl_csv) if cpl_csv.exists() else None

    return json.dumps(
        {
            "status": "ok" if (g_proc.returncode == 0 and d_proc.returncode == 0) else "partial",
            "output_dir": str(out_root),
            "gerber_dir": str(gerber_dir),
            "gerber_zip": gerber_zip_str,
            "gerbers_zip": gerber_zip_str,
            "gerber_and_drill_files": files,
            "cpl_csv": cpl_csv_str,
            "cpl_path": cpl_csv_str,
            "cpl_ok": cpl_ok,
            "cpl_rotations_applied": bool(apply_cpl_rotations),
            "cpl_rotation_adjustments": cpl_rotation_adjustments,
            "bom_path": str(bom_csv) if bom_csv.exists() else None,
            "bom_unique_lines": bom_result["bom_unique_lines"],
            "bom_total_parts": bom_result["bom_total_parts"],
            "missing_lcsc_refs": bom_result["missing_lcsc_refs"],
            "excluded_non_bom_refs": bom_result["excluded_non_bom_refs"],
        },
        separators=(",", ":"),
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
