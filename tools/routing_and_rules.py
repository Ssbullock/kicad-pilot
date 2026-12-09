"""Live KiCad 10 routing, track/via pushing, NetClass rules, diff-pair skew, teardrops, and round tracks."""

from __future__ import annotations

import json
import math
from typing import Any

from kipy.board_types import ArcTrack, PadTeardropMode, Track, Via, ViaType
from kipy.geometry import Vector2
from kipy.project import MapMergeMode, NetClass
from kipy.proto.board.board_types_pb2 import PadType as _PbPadType
from kipy.util.units import from_mm, to_mm

from tools.ipc_client import connect, fp_by_ref, live_commit, resolve_layer, resolve_net, uv_to_mm


def get_net_classes() -> str:
    """List all NetClass rules on the live KiCad project (track width, clearance, via sizes, diff-pair rules)."""
    _, board = connect()
    proj = board.get_project()
    out = []
    for nc in proj.get_net_classes():
        out.append(
            {
                "name": nc.name,
                "track_width_mm": round(to_mm(nc.track_width), 4) if nc.track_width is not None else None,
                "clearance_mm": round(to_mm(nc.clearance), 4) if nc.clearance is not None else None,
                "via_diameter_mm": round(to_mm(nc.via_diameter), 4) if nc.via_diameter is not None else None,
                "via_drill_mm": round(to_mm(nc.via_drill), 4) if nc.via_drill is not None else None,
                "diff_pair_width_mm": round(to_mm(nc.diff_pair_track_width), 4) if nc.diff_pair_track_width is not None else None,
                "diff_pair_gap_mm": round(to_mm(nc.diff_pair_gap), 4) if nc.diff_pair_gap is not None else None,
                "diff_pair_via_gap_mm": round(to_mm(nc.diff_pair_via_gap), 4) if nc.diff_pair_via_gap is not None else None,
                "priority": nc.priority,
            }
        )
    return json.dumps({"net_classes": out}, indent=2)


def set_net_class(
    name: str,
    track_width_mm: float | None = None,
    clearance_mm: float | None = None,
    via_diameter_mm: float | None = None,
    via_drill_mm: float | None = None,
    diff_pair_width_mm: float | None = None,
    diff_pair_gap_mm: float | None = None,
    diff_pair_via_gap_mm: float | None = None,
) -> str:
    """Create or update a NetClass rule live on the open KiCad project (track widths, clearances, vias, diff pairs).

    Args:
        name: NetClass name (e.g. 'Default', 'Power', 'USB_DIFF', '12V Power').
        track_width_mm: Default track width in mm.
        clearance_mm: Minimum copper clearance in mm.
        via_diameter_mm: Via annular outer diameter in mm.
        via_drill_mm: Via drill hole diameter in mm.
        diff_pair_width_mm: Differential pair trace width in mm.
        diff_pair_gap_mm: Differential pair spacing/gap in mm.
        diff_pair_via_gap_mm: Differential pair via gap in mm.
    """
    _, board = connect()
    proj = board.get_project()
    existing = {nc.name: nc for nc in proj.get_net_classes()}
    nc = existing.get(name) or NetClass()
    nc.name = name
    if track_width_mm is not None:
        nc.track_width = from_mm(float(track_width_mm))
    if clearance_mm is not None:
        nc.clearance = from_mm(float(clearance_mm))
    if via_diameter_mm is not None:
        nc.via_diameter = from_mm(float(via_diameter_mm))
    if via_drill_mm is not None:
        nc.via_drill = from_mm(float(via_drill_mm))
    if diff_pair_width_mm is not None:
        nc.diff_pair_track_width = from_mm(float(diff_pair_width_mm))
    if diff_pair_gap_mm is not None:
        nc.diff_pair_gap = from_mm(float(diff_pair_gap_mm))
    if diff_pair_via_gap_mm is not None:
        nc.diff_pair_via_gap = from_mm(float(diff_pair_via_gap_mm))

    proj.set_net_classes([nc], merge_mode=MapMergeMode.MMM_MERGE)
    return json.dumps(
        {
            "status": "ok",
            "net_class": name,
            "track_width_mm": track_width_mm,
            "clearance_mm": clearance_mm,
            "via_diameter_mm": via_diameter_mm,
            "via_drill_mm": via_drill_mm,
            "diff_pair_width_mm": diff_pair_width_mm,
            "diff_pair_gap_mm": diff_pair_gap_mm,
        },
        indent=2,
    )


def get_tracks_and_vias(
    net_query: str = "",
    selected_only: bool = False,
    layer: str = "",
    focus_ref: str = "",
    radius_mm: float = 15.0,
    box_mm: list[float] | None = None,
    limit: int = 100,
) -> str:
    """Inspect tracks and vias on the live board, filtered by net substring, layer, spatial box_mm/focus_ref, or selection.

    Args:
        net_query: Case-insensitive net substring (e.g. '3V3', 'SDA'). Empty returns summary across all nets.
        selected_only: If True, inspect only currently selected tracks/vias in KiCad.
        layer: Optional layer filter for tracks (e.g. 'F.Cu', 'B.Cu').
        focus_ref: Optional footprint reference to filter tracks/vias within `radius_mm` around it.
        radius_mm: Half-width in mm around `focus_ref` (default 15.0 mm).
        box_mm: Optional explicit [x0, y0, x1, y1] mm spatial filter (overrides focus_ref).
        limit: Maximum number of sample tracks/vias returned (default 100).
    """
    _, board = connect()
    q = net_query.strip().lower()
    lyr_filter = resolve_layer(board, layer) if layer.strip() else None

    rect_mm = None
    if box_mm and len(box_mm) == 4:
        rect_mm = (
            min(float(box_mm[0]), float(box_mm[2])),
            min(float(box_mm[1]), float(box_mm[3])),
            max(float(box_mm[0]), float(box_mm[2])),
            max(float(box_mm[1]), float(box_mm[3])),
        )
    elif focus_ref.strip():
        fp = fp_by_ref(board).get(focus_ref.strip())
        if fp is not None:
            fx, fy = to_mm(fp.position.x), to_mm(fp.position.y)
            r = max(1.0, float(radius_mm))
            rect_mm = (fx - r, fy - r, fx + r, fy + r)

    def _seg_in_rect(sx: float, sy: float, ex: float, ey: float) -> bool:
        if rect_mm is None:
            return True
        x0, y0, x1, y1 = rect_mm
        return not (max(sx, ex) < x0 or min(sx, ex) > x1 or max(sy, ey) < y0 or min(sy, ey) > y1)

    if selected_only:
        sel = board.get_selection()
        tracks = [x for x in sel if isinstance(x, (Track, ArcTrack))]
        vias = [x for x in sel if isinstance(x, Via)]
    else:
        tracks = list(board.get_tracks())
        vias = list(board.get_vias())

    if q:
        tracks = [t for t in tracks if t.net and q in t.net.name.lower()]
        vias = [v for v in vias if v.net and q in v.net.name.lower()]
    if lyr_filter is not None:
        tracks = [t for t in tracks if int(t.layer) == int(lyr_filter)]
    if rect_mm is not None:
        tracks = [
            t for t in tracks
            if _seg_in_rect(to_mm(t.start.x), to_mm(t.start.y), to_mm(t.end.x), to_mm(t.end.y))
        ]
        vias = [
            v for v in vias
            if rect_mm[0] <= to_mm(v.position.x) <= rect_mm[2] and rect_mm[1] <= to_mm(v.position.y) <= rect_mm[3]
        ]

    cap = max(1, min(int(limit), 300))
    total_len_mm = 0.0
    widths: set[float] = set()
    layers: set[str] = set()
    sample_tracks = []
    for t in tracks:
        l_mm = to_mm(t.length()) if callable(t.length) else to_mm(t.length)
        total_len_mm += l_mm
        w_mm = round(to_mm(t.width), 3)
        widths.add(w_mm)
        lname = board.get_layer_name(t.layer)
        layers.add(lname)
        if len(sample_tracks) < cap:
            sample_tracks.append(
                {
                    "net": t.net.name if t.net else "",
                    "layer": lname,
                    "width_mm": w_mm,
                    "start_mm": [round(to_mm(t.start.x), 3), round(to_mm(t.start.y), 3)],
                    "end_mm": [round(to_mm(t.end.x), 3), round(to_mm(t.end.y), 3)],
                    "length_mm": round(l_mm, 3),
                }
            )

    sample_vias = [
        {
            "net": v.net.name if v.net else "",
            "x_mm": round(to_mm(v.position.x), 3),
            "y_mm": round(to_mm(v.position.y), 3),
            "diameter_mm": round(to_mm(v.diameter), 3),
            "drill_mm": round(to_mm(v.drill_diameter), 3),
        }
        for v in vias[:cap]
    ]

    return json.dumps(
        {
            "filter": {
                "net_query": net_query,
                "layer": layer or None,
                "box_mm": [round(c, 2) for c in rect_mm] if rect_mm else None,
                "selected_only": selected_only,
            },
            "track_count": len(tracks),
            "via_count": len(vias),
            "total_track_length_mm": round(total_len_mm, 3),
            "widths_mm": sorted(widths),
            "layers": sorted(layers),
            "tracks_sample": sample_tracks,
            "vias_sample": sample_vias,
        },
        indent=2,
    )


def resize_net_tracks_and_vias(
    net_name: str = "",
    selected_only: bool = False,
    track_width_mm: float | None = None,
    via_diameter_mm: float | None = None,
    via_drill_mm: float | None = None,
    box_mm: list[float] | None = None,
    layer: str = "",
) -> str:
    """Bulk-resize track widths and/or via sizes on a specific net, local box_mm region, or selection in one Cmd+Z commit.

    Args:
        net_name: Exact net name (case-insensitive, e.g. '5V', '12V', '3V3'). Ignored if selected_only=True.
        selected_only: If True, resize only the currently selected tracks and vias in KiCad.
        track_width_mm: New track width in mm.
        via_diameter_mm: New via outer diameter in mm.
        via_drill_mm: New via drill diameter in mm.
        box_mm: Optional [x0, y0, x1, y1] mm region to resize only local tracks/vias on that net.
        layer: Optional layer filter for tracks (e.g. 'F.Cu').
    """
    _, board = connect()
    lyr_filter = resolve_layer(board, layer) if layer.strip() else None
    rect_mm = None
    if box_mm and len(box_mm) == 4:
        rect_mm = (
            min(float(box_mm[0]), float(box_mm[2])),
            min(float(box_mm[1]), float(box_mm[3])),
            max(float(box_mm[0]), float(box_mm[2])),
            max(float(box_mm[1]), float(box_mm[3])),
        )

    if selected_only:
        sel = board.get_selection()
        tracks = [x for x in sel if isinstance(x, (Track, ArcTrack))]
        vias = [x for x in sel if isinstance(x, Via)]
    else:
        target = net_name.strip().lower()
        tracks = [t for t in board.get_tracks() if t.net and t.net.name.lower() == target]
        vias = [v for v in board.get_vias() if v.net and v.net.name.lower() == target]

    if lyr_filter is not None:
        tracks = [t for t in tracks if int(t.layer) == int(lyr_filter)]
    if rect_mm is not None:
        x0, y0, x1, y1 = rect_mm
        tracks = [
            t for t in tracks
            if (x0 <= to_mm(t.start.x) <= x1 and y0 <= to_mm(t.start.y) <= y1)
            or (x0 <= to_mm(t.end.x) <= x1 and y0 <= to_mm(t.end.y) <= y1)
        ]
        vias = [
            v for v in vias
            if x0 <= to_mm(v.position.x) <= x1 and y0 <= to_mm(v.position.y) <= y1
        ]

    updated: list[Any] = []
    if track_width_mm is not None:
        w = from_mm(float(track_width_mm))
        for t in tracks:
            t.width = w
            updated.append(t)
    if via_diameter_mm is not None or via_drill_mm is not None:
        for v in vias:
            if via_diameter_mm is not None:
                v.diameter = from_mm(float(via_diameter_mm))
            if via_drill_mm is not None:
                v.drill_diameter = from_mm(float(via_drill_mm))
            updated.append(v)

    if not updated:
        return json.dumps({"status": "no_op", "note": "No matching tracks or vias found."})

    with live_commit(board, f"KiCad Pilot: resize {len(updated)} tracks/vias on {net_name or 'selection'}"):
        board.update_items(updated)

    return json.dumps(
        {
            "status": "ok",
            "tracks_updated": len(tracks) if track_width_mm is not None else 0,
            "vias_updated": len(vias) if (via_diameter_mm is not None or via_drill_mm is not None) else 0,
            "undoable": True,
        },
        indent=2,
    )


def route_net_segments(
    net_name: str,
    waypoints_mm: list[list[float]],
    layer: str = "F.Cu",
    width_mm: float = 0.25,
    check_collisions: bool = True,
    clearance_mm: float = 0.18,
) -> str:
    """Create live copper track segments along a polyline of [x_mm, y_mm] waypoints in a single Cmd+Z commit.

    When `check_collisions=True` (default), immediately checks each drawn segment against foreign
    same-layer tracks, foreign vias, and foreign pads, reporting exact colliding items and coordinates.

    Args:
        net_name: Target net name on the board (e.g. '3V3', 'I2C_SDA').
        waypoints_mm: Ordered list of [x_mm, y_mm] points (at least 2 points).
        layer: Copper layer ('F.Cu', 'B.Cu', 'In1.Cu', 'In2.Cu').
        width_mm: Track width in mm (default 0.25 mm).
        check_collisions: Check drawn segments for same-layer copper collisions (default True).
        clearance_mm: Clearance threshold in mm for collision warning detection (default 0.18 mm).
    """
    if len(waypoints_mm) < 2:
        return json.dumps({"status": "error", "error": "Provide at least 2 [x_mm, y_mm] waypoints."})

    _, board = connect()
    net = resolve_net(board, net_name)
    if net is None:
        return json.dumps({"status": "error", "error": f"Net '{net_name}' not found on board."})

    layer_id = resolve_layer(board, layer)
    w = from_mm(float(width_mm))
    hw = float(width_mm) * 0.5
    tracks = []
    segs_xy: list[tuple[float, float, float, float]] = []
    for p0, p1 in zip(waypoints_mm[:-1], waypoints_mm[1:]):
        sx, sy, ex, ey = float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1])
        tr = Track()
        tr.net = net
        tr.layer = layer_id
        tr.width = w
        tr.start = Vector2.from_xy_mm(sx, sy)
        tr.end = Vector2.from_xy_mm(ex, ey)
        tracks.append(tr)
        segs_xy.append((sx, sy, ex, ey))

    collisions: list[dict[str, Any]] = []
    if check_collisions:
        n_low = net.name.lower()

        def _pt_seg(px: float, py: float, sx: float, sy: float, ex: float, ey: float) -> float:
            vx, vy = ex - sx, ey - sy
            l2 = vx * vx + vy * vy
            if l2 <= 1e-12:
                return math.hypot(px - sx, py - sy)
            t = max(0.0, min(1.0, ((px - sx) * vx + (py - sy) * vy) / l2))
            return math.hypot(px - (sx + t * vx), py - (sy + t * vy))

        def _segs_intersect(a0, a1, b0, b1) -> bool:
            def _ccw(p, q, r):
                return (r[1] - p[1]) * (q[0] - p[0]) > (q[1] - p[1]) * (r[0] - p[0])
            return (_ccw(a0, b0, b1) != _ccw(a1, b0, b1)) and (_ccw(a0, a1, b0) != _ccw(a0, a1, b1))

        def _seg_seg_dist(a0, a1, b0, b1) -> float:
            if _segs_intersect(a0, a1, b0, b1):
                return 0.0
            return min(
                _pt_seg(a0[0], a0[1], b0[0], b0[1], b1[0], b1[1]),
                _pt_seg(a1[0], a1[1], b0[0], b0[1], b1[0], b1[1]),
                _pt_seg(b0[0], b0[1], a0[0], a0[1], a1[0], a1[1]),
                _pt_seg(b1[0], b1[1], a0[0], a0[1], a1[0], a1[1]),
            )

        existing_tracks = [
            t for t in board.get_tracks()
            if isinstance(t, Track) and int(t.layer) == int(layer_id)
            and (t.net.name.lower() if t.net and t.net.name else "") != n_low
        ]
        existing_vias = [
            v for v in board.get_vias()
            if (v.net.name.lower() if v.net and v.net.name else "") != n_low
        ]
        # Gather foreign pads active on layer_id (same copper side SMD or any PTH/NPTH) with rotated local OBBs
        foreign_pads: list[tuple[str, str, str, float, float, float, float, float]] = []
        target_lyr_name = board.get_layer_name(int(layer_id))
        for fp in board.get_footprints():
            if not fp.definition:
                continue
            fref = fp.reference_field.text.value if fp.reference_field else ""
            fp_lyr = board.get_layer_name(int(fp.layer))
            fp_deg = float(fp.orientation.degrees)
            for p in fp.definition.pads:
                pnet = p.net.name if p.net and p.net.name else ""
                if pnet.lower() == n_low:
                    continue
                ptype = getattr(getattr(p, "_proto", None), "type", None)
                is_pth = ptype in (_PbPadType.PT_PTH, _PbPadType.PT_NPTH)
                if not is_pth and fp_lyr != target_lyr_name:
                    continue
                px, py = to_mm(p.position.x), to_mm(p.position.y)
                try:
                    sz = p.padstack.copper_layers[0].size
                    hx, hy = to_mm(sz.x) * 0.5, to_mm(sz.y) * 0.5
                except Exception:
                    hx, hy = 0.4, 0.4
                foreign_pads.append((fref, str(p.number), pnet, px, py, hx, hy, fp_deg))

        def _seg_to_obb_dist(
            sx: float, sy: float, ex: float, ey: float,
            cx: float, cy: float, hx: float, hy: float, deg: float,
        ) -> float:
            # Transform segment endpoints into the pad's local axis-aligned frame (inverse KiCad rotation)
            rad = math.radians(-deg)
            c, s = math.cos(rad), math.sin(rad)
            ax = (sx - cx) * c + (sy - cy) * s
            ay = -(sx - cx) * s + (sy - cy) * c
            bx = (ex - cx) * c + (ey - cy) * s
            by = -(ex - cx) * s + (ey - cy) * c
            # Sample closest distance from segment (a->b) to AABB [-hx, hx] x [-hy, hy]
            # Exact check: if segment intersects box return 0.0; else min distance to 4 box edges & corners
            b_edges = [
                ((-hx, -hy), (hx, -hy)),
                ((hx, -hy), (hx, hy)),
                ((hx, hy), (-hx, hy)),
                ((-hx, hy), (-hx, -hy)),
            ]
            if (-hx <= ax <= hx and -hy <= ay <= hy) or (-hx <= bx <= hx and -hy <= by <= hy):
                return 0.0
            return min(_seg_seg_dist((ax, ay), (bx, by), e0, e1) for e0, e1 in b_edges)

        for idx, (sx, sy, ex, ey) in enumerate(segs_xy):
            for et in existing_tracks:
                esx, esy = to_mm(et.start.x), to_mm(et.start.y)
                eex, eey = to_mm(et.end.x), to_mm(et.end.y)
                ehw = to_mm(et.width) * 0.5
                d = _seg_seg_dist((sx, sy), (ex, ey), (esx, esy), (eex, eey)) - (hw + ehw)
                if d < clearance_mm:
                    collisions.append(
                        {
                            "segment_index": idx,
                            "kind": "track",
                            "foreign_net": et.net.name if et.net else "",
                            "layer": layer,
                            "gap_mm": round(d, 3),
                            "segment_mm": [[round(sx, 2), round(sy, 2)], [round(ex, 2), round(ey, 2)]],
                        }
                    )
                    if len(collisions) >= 12:
                        break
            if len(collisions) >= 12:
                break
            for ev in existing_vias:
                vx, vy = to_mm(ev.position.x), to_mm(ev.position.y)
                vr = to_mm(ev.diameter) * 0.5
                d = _pt_seg(vx, vy, sx, sy, ex, ey) - (hw + vr)
                if d < clearance_mm:
                    collisions.append(
                        {
                            "segment_index": idx,
                            "kind": "via",
                            "foreign_net": ev.net.name if ev.net else "",
                            "pos_mm": [round(vx, 2), round(vy, 2)],
                            "gap_mm": round(d, 3),
                        }
                    )
                    if len(collisions) >= 12:
                        break
            if len(collisions) >= 12:
                break
            for fref, pnum, pnet, px, py, hx, hy, fdeg in foreign_pads:
                # Quick bounding circle reject
                rmax = math.hypot(hx, hy) + hw + clearance_mm + 0.05
                if _pt_seg(px, py, sx, sy, ex, ey) > rmax:
                    continue
                d = _seg_to_obb_dist(sx, sy, ex, ey, px, py, hx, hy, fdeg) - hw
                if d < clearance_mm:
                    collisions.append(
                        {
                            "segment_index": idx,
                            "kind": "pad",
                            "pad": f"{fref}.{pnum}",
                            "foreign_net": pnet,
                            "pos_mm": [round(px, 2), round(py, 2)],
                            "gap_mm": round(d, 3),
                        }
                    )
                    if len(collisions) >= 12:
                        break

    with live_commit(board, f"KiCad Pilot: route {len(tracks)} segments on {net.name}"):
        board.create_items(tracks)

    resp: dict[str, Any] = {
        "status": "ok",
        "net": net.name,
        "layer": layer,
        "width_mm": width_mm,
        "segments_created": len(tracks),
        "copper_collisions": collisions,
        "undoable": True,
    }
    if collisions:
        resp["collision_warning"] = (
            f"WARNING: {len(collisions)} drawn segment(s) collide with foreign copper on {layer}! "
            f"Inspect `copper_collisions` and reroute or hop layers via a via."
        )
    return json.dumps(resp, indent=2)


def add_vias(
    net_name: str,
    positions_mm: list[list[float]],
    diameter_mm: float = 0.6,
    drill_mm: float = 0.3,
) -> str:
    """Place one or more through-hole vias on a net in a single Cmd+Z commit.

    Args:
        net_name: Target net name (e.g. 'GND', '3V3').
        positions_mm: List of [x_mm, y_mm] coordinates.
        diameter_mm: Via outer copper diameter in mm (default 0.6 mm).
        drill_mm: Via drill diameter in mm (default 0.3 mm).
    """
    _, board = connect()
    net = resolve_net(board, net_name)
    if net is None:
        return json.dumps({"status": "error", "error": f"Net '{net_name}' not found on board."})

    vias = []
    for x, y in positions_mm:
        v = Via()
        v.type = ViaType.VT_THROUGH
        v.net = net
        v.position = Vector2.from_xy_mm(float(x), float(y))
        v.diameter = from_mm(float(diameter_mm))
        v.drill_diameter = from_mm(float(drill_mm))
        vias.append(v)

    with live_commit(board, f"KiCad Pilot: add {len(vias)} vias on {net.name}"):
        board.create_items(vias)

    return json.dumps(
        {"status": "ok", "net": net.name, "vias_created": len(vias), "undoable": True},
        indent=2,
    )


def push_tracks_and_vias(
    dx_mm: float,
    dy_mm: float,
    net_name: str = "",
    selected_only: bool = True,
    tolerance_mm: float = 0.05,
) -> str:
    """Push/shift selected (or net-matched) tracks and vias by (dx_mm, dy_mm) while keeping connected neighbor segments attached.

    Args:
        dx_mm: Horizontal push distance in mm.
        dy_mm: Vertical push distance in mm (negative = UP in KiCad).
        net_name: Optional net filter when selected_only=False.
        selected_only: If True (default), push the tracks/vias currently selected in KiCad.
        tolerance_mm: Endpoint-matching tolerance to keep adjacent tracks connected (default 0.05 mm).
    """
    _, board = connect()
    all_tracks = list(board.get_tracks())
    all_vias = list(board.get_vias())

    if selected_only:
        sel = board.get_selection()
        target_ids = {x.id.value for x in sel if isinstance(x, (Track, Via))}
        target_tracks = [t for t in all_tracks if t.id.value in target_ids]
        target_vias = [v for v in all_vias if v.id.value in target_ids]
    else:
        q = net_name.strip().lower()
        target_tracks = [t for t in all_tracks if t.net and t.net.name.lower() == q]
        target_vias = [v for v in all_vias if v.net and v.net.name.lower() == q]
        target_ids = {t.id.value for t in target_tracks} | {v.id.value for v in target_vias}

    if not target_tracks and not target_vias:
        return json.dumps({"status": "no_op", "note": "No selected or matching tracks/vias to push."})

    # Record old endpoint coordinates so connected neighbor segments stay attached
    moved_points: list[tuple[float, float, str]] = []
    for t in target_tracks:
        tnet = t.net.name if t.net else ""
        sx, sy = to_mm(t.start.x), to_mm(t.start.y)
        ex, ey = to_mm(t.end.x), to_mm(t.end.y)
        moved_points.append((sx, sy, tnet))
        moved_points.append((ex, ey, tnet))
        t.start = Vector2.from_xy_mm(sx + dx_mm, sy + dy_mm)
        t.end = Vector2.from_xy_mm(ex + dx_mm, ey + dy_mm)

    for v in target_vias:
        vnet = v.net.name if v.net else ""
        vx, vy = to_mm(v.position.x), to_mm(v.position.y)
        moved_points.append((vx, vy, vnet))
        v.position = Vector2.from_xy_mm(vx + dx_mm, vy + dy_mm)

    def _matches_moved(px: float, py: float, net_str: str) -> bool:
        for mx, my, mnet in moved_points:
            if mnet and net_str and mnet != net_str:
                continue
            if math.hypot(px - mx, py - my) <= tolerance_mm:
                return True
        return False

    rubberbanded = []
    for t in all_tracks:
        if t.id.value in target_ids:
            continue
        tnet = t.net.name if t.net else ""
        sx, sy = to_mm(t.start.x), to_mm(t.start.y)
        ex, ey = to_mm(t.end.x), to_mm(t.end.y)
        changed = False
        if _matches_moved(sx, sy, tnet):
            t.start = Vector2.from_xy_mm(sx + dx_mm, sy + dy_mm)
            changed = True
        if _matches_moved(ex, ey, tnet):
            t.end = Vector2.from_xy_mm(ex + dx_mm, ey + dy_mm)
            changed = True
        if changed:
            rubberbanded.append(t)

    updated: list[Any] = target_tracks + target_vias + rubberbanded
    with live_commit(board, f"KiCad Pilot: push {len(target_tracks)} tracks & {len(target_vias)} vias"):
        board.update_items(updated)

    return json.dumps(
        {
            "status": "ok",
            "pushed_tracks": len(target_tracks),
            "pushed_vias": len(target_vias),
            "neighbor_segments_stretched": len(rubberbanded),
            "delta_mm": [dx_mm, dy_mm],
            "undoable": True,
        },
        indent=2,
    )


def measure_net_length(net_names: list[str]) -> str:
    """Measure exact routed copper length (mm), segment count, and via count for one or more nets.

    Args:
        net_names: List of exact net names (e.g. ['USB_D+', 'USB_D-'] or ['I2C_SDA', 'I2C_SCL']).
    """
    _, board = connect()
    tracks = list(board.get_tracks())
    vias = list(board.get_vias())
    results = {}
    for target in net_names:
        tl = target.strip().lower()
        ntracks = [t for t in tracks if t.net and t.net.name.lower() == tl]
        nvias = [v for v in vias if v.net and v.net.name.lower() == tl]
        total_mm = sum(to_mm(t.length()) if callable(t.length) else to_mm(t.length) for t in ntracks)
        results[target] = {
            "length_mm": round(total_mm, 3),
            "segment_count": len(ntracks),
            "via_count": len(nvias),
        }
    return json.dumps({"measurements": results}, indent=2)


def check_diff_pair_skew(positive_net: str, negative_net: str, max_skew_mm: float = 0.5) -> str:
    """Compare routed copper length & via count of a differential pair (P vs N) and report skew in mm.

    Args:
        positive_net: Positive net name (e.g. 'USB_D+').
        negative_net: Negative net name (e.g. 'USB_D-').
        max_skew_mm: Pass/fail skew threshold in mm (default 0.5 mm).
    """
    data = json.loads(measure_net_length([positive_net, negative_net]))["measurements"]
    p_len = data[positive_net]["length_mm"]
    n_len = data[negative_net]["length_mm"]
    skew = round(abs(p_len - n_len), 3)
    shorter = positive_net if p_len < n_len else negative_net
    return json.dumps(
        {
            "positive": {positive_net: data[positive_net]},
            "negative": {negative_net: data[negative_net]},
            "skew_mm": skew,
            "within_spec": skew <= max_skew_mm,
            "max_skew_mm": max_skew_mm,
            "shorter_leg": shorter if skew > 0 else "matched",
        },
        indent=2,
    )


def apply_teardrops(enabled: bool = True, selected_only: bool = False) -> str:
    """Enable or disable native KiCad teardrops on vias (all or selected) in a single Cmd+Z commit.

    Args:
        enabled: True to enable teardrops, False to disable.
        selected_only: Apply only to currently selected vias if True, else all vias on board.
    """
    _, board = connect()
    vias = (
        [x for x in board.get_selection() if isinstance(x, Via)]
        if selected_only
        else list(board.get_vias())
    )
    if not vias:
        return json.dumps({"status": "no_op", "note": "No vias found."})

    mode = PadTeardropMode.PTM_ENABLED if enabled else PadTeardropMode.PTM_NONE
    for v in vias:
        v.teardrop.mode = mode

    with live_commit(board, f"KiCad Pilot: {'enable' if enabled else 'disable'} teardrops on {len(vias)} vias"):
        board.update_items(vias)

    return json.dumps({"status": "ok", "vias_updated": len(vias), "teardrops_enabled": enabled, "undoable": True}, indent=2)


def round_tracks(net_name: str = "", selected_only: bool = True, fillet_mm: float = 0.5) -> str:
    """Round sharp corners between connected track segments into smooth ArcTrack fillets (like the Round Tracks plugin).

    Args:
        net_name: Net name to round when selected_only=False.
        selected_only: Round only selected tracks if True (default).
        fillet_mm: Corner trim/fillet distance along each segment in mm (default 0.5 mm).
    """
    _, board = connect()
    tracks = (
        [x for x in board.get_selection() if isinstance(x, Track)]
        if selected_only
        else [t for t in board.get_tracks() if isinstance(t, Track) and t.net and t.net.name.lower() == net_name.strip().lower()]
    )
    if len(tracks) < 2:
        return json.dumps({"status": "no_op", "note": "Need at least 2 connected straight Track segments."})

    # Find pairs of segments sharing an endpoint on the same layer and net
    arcs: list[ArcTrack] = []
    modified: set[int] = set()
    eps = 0.02

    for i in range(len(tracks)):
        t1 = tracks[i]
        if i in modified:
            continue
        for j in range(i + 1, len(tracks)):
            t2 = tracks[j]
            if j in modified or t1.layer != t2.layer:
                continue
            if (t1.net.name if t1.net else "") != (t2.net.name if t2.net else ""):
                continue

            p1s = (to_mm(t1.start.x), to_mm(t1.start.y))
            p1e = (to_mm(t1.end.x), to_mm(t1.end.y))
            p2s = (to_mm(t2.start.x), to_mm(t2.start.y))
            p2e = (to_mm(t2.end.x), to_mm(t2.end.y))

            corner = None
            a_end = b_end = None
            which1 = which2 = ""
            if math.hypot(p1e[0] - p2s[0], p1e[1] - p2s[1]) < eps:
                corner, a_end, b_end, which1, which2 = p1e, p1s, p2e, "end", "start"
            elif math.hypot(p1e[0] - p2e[0], p1e[1] - p2e[1]) < eps:
                corner, a_end, b_end, which1, which2 = p1e, p1s, p2s, "end", "end"
            elif math.hypot(p1s[0] - p2s[0], p1s[1] - p2s[1]) < eps:
                corner, a_end, b_end, which1, which2 = p1s, p1e, p2e, "start", "start"
            elif math.hypot(p1s[0] - p2e[0], p1s[1] - p2e[1]) < eps:
                corner, a_end, b_end, which1, which2 = p1s, p1e, p2s, "start", "end"
            if corner is None:
                continue

            v1 = (a_end[0] - corner[0], a_end[1] - corner[1])
            v2 = (b_end[0] - corner[0], b_end[1] - corner[1])
            l1, l2 = math.hypot(*v1), math.hypot(*v2)
            d = min(fillet_mm, l1 * 0.35, l2 * 0.35)
            if d < 0.08:
                continue

            u1 = (v1[0] / l1, v1[1] / l1)
            u2 = (v2[0] / l2, v2[1] / l2)
            dot = max(-1.0, min(1.0, u1[0] * u2[0] + u1[1] * u2[1]))
            if abs(dot) > 0.995:  # collinear
                continue

            q1 = (corner[0] + u1[0] * d, corner[1] + u1[1] * d)
            q2 = (corner[0] + u2[0] * d, corner[1] + u2[1] * d)
            # Quadratic Bezier midpoint at t=0.5 gives a clean tangent arc mid-point
            mid = (0.25 * q1[0] + 0.5 * corner[0] + 0.25 * q2[0], 0.25 * q1[1] + 0.5 * corner[1] + 0.25 * q2[1])

            if which1 == "end":
                t1.end = Vector2.from_xy_mm(*q1)
            else:
                t1.start = Vector2.from_xy_mm(*q1)
            if which2 == "start":
                t2.start = Vector2.from_xy_mm(*q2)
            else:
                t2.end = Vector2.from_xy_mm(*q2)

            arc = ArcTrack()
            arc.net = t1.net
            arc.layer = t1.layer
            arc.width = t1.width
            arc.start = Vector2.from_xy_mm(*q1)
            arc.mid = Vector2.from_xy_mm(*mid)
            arc.end = Vector2.from_xy_mm(*q2)
            arcs.append(arc)
            modified.add(i)
            modified.add(j)
            break

    if not arcs:
        return json.dumps({"status": "no_op", "note": "No eligible sharp corners found to fillet."})

    updated_tracks = [tracks[idx] for idx in sorted(modified)]
    with live_commit(board, f"KiCad Pilot: round {len(arcs)} track corners"):
        board.update_items(updated_tracks)
        board.create_items(arcs)

    return json.dumps({"status": "ok", "corners_rounded": len(arcs), "undoable": True}, indent=2)


def delete_tracks_and_vias(
    net_names: list[str] | None = None,
    selected_only: bool = False,
    layer: str = "",
    box_uv: list[float] | None = None,
    box_mm: list[float] | None = None,
    require_both_endpoints: bool = False,
    include_tracks: bool = True,
    include_vias: bool = True,
) -> str:
    """Delete (rip up) tracks and/or vias on the live KiCad board in a single Cmd+Z commit.

    Provide at least one filter (net_names, selected_only=True, box_mm, or box_uv) to avoid wiping the whole board.

    Args:
        net_names: List of net names to rip up (case-insensitive exact match, e.g. ['Dosing_2', '3V3']).
        selected_only: If True, delete only the currently selected tracks and vias in KiCad.
        layer: Optional layer filter for tracks (e.g. 'F.Cu' or 'B.Cu').
        box_uv: Optional [u0, v0, u1, v1] normalized [0..100] region to rip up tracks/vias inside.
        box_mm: Optional [x0, y0, x1, y1] absolute mm region (preferred over box_uv for surgical rip-up).
        require_both_endpoints: If True, delete a track only when BOTH endpoints lie inside the box (default False).
        include_tracks: Delete matching straight & arc tracks (default True).
        include_vias: Delete matching vias (default True).
    """
    if not selected_only and not net_names and not box_uv and not box_mm:
        return json.dumps(
            {
                "status": "error",
                "error": "Safety check: pass net_names, selected_only=True, box_mm, or box_uv to specify which tracks/vias to delete.",
            }
        )

    _, board = connect()
    net_set = {n.strip().lower() for n in (net_names or []) if n.strip()}
    layer_id = resolve_layer(board, layer) if layer.strip() else None

    rect_mm = None
    if box_mm and len(box_mm) == 4:
        rect_mm = (
            min(float(box_mm[0]), float(box_mm[2])),
            min(float(box_mm[1]), float(box_mm[3])),
            max(float(box_mm[0]), float(box_mm[2])),
            max(float(box_mm[1]), float(box_mm[3])),
        )
    elif box_uv and len(box_uv) == 4:
        x0, y0 = uv_to_mm(board, float(box_uv[0]), float(box_uv[1]))
        x1, y1 = uv_to_mm(board, float(box_uv[2]), float(box_uv[3]))
        rect_mm = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))

    def _in_rect(px: float, py: float) -> bool:
        if rect_mm is None:
            return True
        return rect_mm[0] <= px <= rect_mm[2] and rect_mm[1] <= py <= rect_mm[3]

    if selected_only:
        sel = board.get_selection()
        tracks = [x for x in sel if isinstance(x, (Track, ArcTrack))]
        vias = [x for x in sel if isinstance(x, Via)]
    else:
        tracks = list(board.get_tracks())
        vias = list(board.get_vias())

    to_delete: list[Any] = []
    del_tracks = 0
    del_vias = 0

    if include_tracks:
        for t in tracks:
            if net_set and (not t.net or t.net.name.lower() not in net_set):
                continue
            if layer_id is not None and t.layer != layer_id:
                continue
            if rect_mm is not None:
                sx, sy = to_mm(t.start.x), to_mm(t.start.y)
                ex, ey = to_mm(t.end.x), to_mm(t.end.y)
                hit = (_in_rect(sx, sy) and _in_rect(ex, ey)) if require_both_endpoints else (_in_rect(sx, sy) or _in_rect(ex, ey))
                if not hit:
                    continue
            to_delete.append(t)
            del_tracks += 1

    if include_vias:
        for v in vias:
            if net_set and (not v.net or v.net.name.lower() not in net_set):
                continue
            if rect_mm is not None:
                vx, vy = to_mm(v.position.x), to_mm(v.position.y)
                if not _in_rect(vx, vy):
                    continue
            to_delete.append(v)
            del_vias += 1

    if not to_delete:
        return json.dumps({"status": "no_op", "note": "No matching tracks or vias found to delete."})

    with live_commit(board, f"KiCad Pilot: delete {del_tracks} tracks & {del_vias} vias"):
        board.remove_items(to_delete)

    return json.dumps(
        {
            "status": "ok",
            "tracks_deleted": del_tracks,
            "vias_deleted": del_vias,
            "undoable": True,
        },
        indent=2,
    )


ROUTING_AND_RULES_TOOLS = [
    get_net_classes,
    set_net_class,
    get_tracks_and_vias,
    resize_net_tracks_and_vias,
    route_net_segments,
    add_vias,
    push_tracks_and_vias,
    delete_tracks_and_vias,
    measure_net_length,
    check_diff_pair_skew,
    apply_teardrops,
    round_tracks,
]
