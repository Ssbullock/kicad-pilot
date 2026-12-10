"""Live KiCad 10 copper pours, keepouts, zone refill, GND via stitching, and 3D model management."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from kipy.board_types import (
    BoardArc,
    BoardCircle,
    BoardLayer,
    BoardRectangle,
    BoardSegment,
    Footprint3DModel,
    Via,
    ViaType,
    Zone,
    ZoneType,
)
from kipy.geometry import PolyLine, PolyLineNode, PolygonWithHoles, Vector2, Vector3D
from kipy.util.units import from_mm, to_mm

from tools.ipc_client import (
    connect,
    fp_by_ref,
    get_board_bounds_mm,
    live_commit,
    resolve_layer,
    resolve_net,
    temp_board_snapshot,
    uv_to_mm,
)


def _rect_polygon(x0: float, y0: float, x1: float, y1: float) -> PolygonWithHoles:
    pl = PolyLine()
    pl.closed = True
    for cx, cy in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]:
        pl.append(PolyLineNode.from_xy(from_mm(cx), from_mm(cy)))
    poly = PolygonWithHoles()
    poly.outline = pl
    return poly


def add_keepout_zone(
    x_mm: float | None = None,
    y_mm: float | None = None,
    width_mm: float | None = None,
    height_mm: float | None = None,
    box_uv: list[float] | None = None,
    layers: str = "all_copper",
    no_copper: bool = True,
    no_vias: bool = True,
    no_tracks: bool = True,
    no_footprints: bool = False,
    name: str = "KiCad_Pilot_Keepout",
) -> str:
    """Create a rectangular rule-area keepout zone (e.g. antenna keepout) in mm OR normalized [u0, v0, u1, v1] coords.

    Args:
        x_mm, y_mm, width_mm, height_mm: Center and size in mm.
        box_uv: Optional [u0, v0, u1, v1] in normalized [0..100] board coordinates (overrides mm args).
        layers: 'front' (F.Cu), 'back' (B.Cu), or 'all_copper'.
        no_copper, no_vias, no_tracks, no_footprints: Keepout rules.
        name: Zone label.
    """
    _, board = connect()
    if box_uv and len(box_uv) == 4:
        x0, y0 = uv_to_mm(board, float(box_uv[0]), float(box_uv[1]))
        x1, y1 = uv_to_mm(board, float(box_uv[2]), float(box_uv[3]))
    elif None not in (x_mm, y_mm, width_mm, height_mm):
        hx, hy = float(width_mm) / 2.0, float(height_mm) / 2.0
        x0, y0, x1, y1 = float(x_mm) - hx, float(y_mm) - hy, float(x_mm) + hx, float(y_mm) + hy
    else:
        return json.dumps({"status": "error", "error": "Provide either box_uv=[u0,v0,u1,v1] or x_mm/y_mm/width_mm/height_mm."})

    zone = Zone()
    zone.type = ZoneType.ZT_RULE_AREA
    zone.name = name
    if layers == "front":
        zone.layers = [BoardLayer.BL_F_Cu]
    elif layers == "back":
        zone.layers = [BoardLayer.BL_B_Cu]
    else:
        copper_count = board.get_copper_layer_count()
        layer_list = [BoardLayer.BL_F_Cu, BoardLayer.BL_B_Cu]
        if copper_count >= 4:
            layer_list.extend([BoardLayer.BL_In1_Cu, BoardLayer.BL_In2_Cu])
        zone.layers = layer_list

    zone.rule_area_settings.keepout_copper = no_copper
    zone.rule_area_settings.keepout_vias = no_vias
    zone.rule_area_settings.keepout_tracks = no_tracks
    zone.rule_area_settings.keepout_footprints = no_footprints
    zone.outline = _rect_polygon(x0, y0, x1, y1)

    with live_commit(board, f"KiCad Pilot: add keepout zone {name}"):
        board.create_items([zone])

    return json.dumps(
        {"status": "ok", "name": name, "rect_mm": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)], "layers": layers, "undoable": True},
        indent=2,
    )


def add_copper_pour(
    net_name: str,
    layer: str = "B.Cu",
    box_uv: list[float] | None = None,
    inset_mm: float = 0.5,
    clearance_mm: float = 0.3,
    priority: int = 0,
    refill: bool = True,
) -> str:
    """Create a copper pour zone on a net and layer (defaults to full board minus inset_mm) and optionally refill all zones.

    Args:
        net_name: Net to pour (e.g. 'GND', '3V3', '12V').
        layer: Copper layer ('F.Cu', 'B.Cu', 'In1.Cu', 'In2.Cu').
        box_uv: Optional [u0, v0, u1, v1] in [0..100] coords; omit to pour the full board outline.
        inset_mm: Edge pullback in mm when pouring the full board (default 0.5 mm).
        clearance_mm: Copper-to-copper zone clearance in mm (default 0.3 mm).
        priority: Zone priority (higher wins over lower).
        refill: If True (default), immediately trigger KiCad zone refill.
    """
    _, board = connect()
    net = resolve_net(board, net_name)
    if net is None:
        return json.dumps({"status": "error", "error": f"Net '{net_name}' not found."})

    if box_uv and len(box_uv) == 4:
        x0, y0 = uv_to_mm(board, float(box_uv[0]), float(box_uv[1]))
        x1, y1 = uv_to_mm(board, float(box_uv[2]), float(box_uv[3]))
    else:
        bx0, by0, bx1, by1 = get_board_bounds_mm(board)
        x0, y0, x1, y1 = bx0 + inset_mm, by0 + inset_mm, bx1 - inset_mm, by1 - inset_mm

    zone = Zone()
    zone.type = ZoneType.ZT_COPPER
    zone.net = net
    zone.layers = [resolve_layer(board, layer)]
    zone.clearance = from_mm(float(clearance_mm))
    zone.priority = int(priority)
    zone.name = f"Pour_{net.name}_{layer}"
    zone.outline = _rect_polygon(x0, y0, x1, y1)

    with live_commit(board, f"KiCad Pilot: add {net.name} copper pour on {layer}"):
        board.create_items([zone])
    if refill:
        board.refill_zones()

    return json.dumps(
        {
            "status": "ok",
            "net": net.name,
            "layer": layer,
            "rect_mm": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
            "refilled": refill,
            "undoable": True,
        },
        indent=2,
    )


def extract_zone_islands(pcb_text: str) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Extract filled copper polygon islands keyed by (net_name, layer) with area, bbox, and center."""
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}
    if not pcb_text:
        return out
    xy_re = re.compile(r"\(xy\s+([-\d.]+)\s+([-\d.]+)\)")
    net_name_re = re.compile(r'\(net_name\s+"([^"]*)"\)')
    net_str_re = re.compile(r'\(net\s+"([^"]*)"\)')
    lyr_re = re.compile(r'\(layer\s+"([^"]+)"\)')

    for zm in re.finditer(r"\(zone\b", pcb_text):
        depth = 0
        end = zm.start()
        for idx in range(zm.start(), len(pcb_text)):
            ch = pcb_text[idx]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    end = idx + 1
                    break
        zblk = pcb_text[zm.start():end]
        head = zblk[:450]
        if "(keepout" in head:
            continue
        nm = net_name_re.search(head) or net_str_re.search(head)
        znet = nm.group(1).strip() if nm else ""
        if not znet:
            continue

        for fpm in re.finditer(r"\(filled_polygon\b", zblk):
            d2 = 0
            fend = fpm.start()
            for idx in range(fpm.start(), len(zblk)):
                ch = zblk[idx]
                if ch == "(":
                    d2 += 1
                elif ch == ")":
                    d2 -= 1
                    if d2 == 0:
                        fend = idx + 1
                        break
            fpblk = zblk[fpm.start():fend]
            lm = lyr_re.search(fpblk[:160])
            if not lm:
                continue
            pts = [(float(x), float(y)) for x, y in xy_re.findall(fpblk)]
            if len(pts) < 3:
                continue
            # Shoelace area in mm^2
            acc = 0.0
            for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
                acc += x0 * y1 - x1 * y0
            area = abs(acc) * 0.5
            if area < 0.05:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            minx, maxx, miny, maxy = min(xs), max(xs), min(ys), max(ys)
            out.setdefault((znet, lm.group(1)), []).append(
                {
                    "area_mm2": round(area, 2),
                    "center_mm": [round(0.5 * (minx + maxx), 2), round(0.5 * (miny + maxy), 2)],
                    "bbox_mm": [round(minx, 2), round(miny, 2), round(maxx, 2), round(maxy, 2)],
                }
            )
    return out


def summarize_zone_islands(pcb_path: Path) -> tuple[dict[tuple[str, str], list[dict[str, Any]]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (raw_islands, multi_island_summary, non_gnd_split_warnings) for filled zones on `pcb_path`."""
    try:
        pcb_text = pcb_path.read_text(encoding="utf-8", errors="replace") if pcb_path.exists() else ""
    except OSError:
        return {}, [], []
    islands = extract_zone_islands(pcb_text)
    multi: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    for (znet, lyr), polys in islands.items():
        if len(polys) < 2:
            continue
        ordered = sorted(polys, key=lambda d: d["area_mm2"])
        entry = {
            "net": znet,
            "layer": lyr,
            "island_count": len(ordered),
            "largest_area_mm2": ordered[-1]["area_mm2"],
            "smallest_area_mm2": ordered[0]["area_mm2"],
            "smallest_center_mm": ordered[0]["center_mm"],
            "smallest_bbox_mm": ordered[0]["bbox_mm"],
        }
        multi.append(entry)
        if znet.upper() != "GND" and ordered[0]["area_mm2"] < 30.0:
            warnings.append(entry)
    multi.sort(key=lambda e: (0 if e["net"].upper() != "GND" else 1, -e["island_count"], e["net"], e["layer"]))
    warnings.sort(key=lambda e: (e["smallest_area_mm2"], e["net"], e["layer"]))
    return islands, multi[:15], warnings[:10]


def refill_zones() -> str:
    """Trigger KiCad to refill all copper zones live on the open board and report multi-island pour splits."""
    _, board = connect()
    board.refill_zones()
    z_cnt = len(board.get_zones())
    payload: dict[str, Any] = {"status": "ok", "zone_count": z_cnt}
    if z_cnt > 0:
        try:
            with temp_board_snapshot(board) as pcb_path:
                _, multi, split_warns = summarize_zone_islands(pcb_path)
            if multi:
                payload["multi_island_zones"] = multi
            if split_warns:
                payload["zone_split_warnings"] = split_warns
                payload["warning"] = (
                    f"{len(split_warns)} non-GND copper pour(s) have small disconnected island(s) "
                    f"(check `zone_split_warnings` to ensure high-current pads were not severed from their pour)."
                )
        except Exception:
            pass
    return json.dumps(payload, indent=2)


def delete_zones(name_query: str = "", net_name: str = "", keepouts_only: bool = False) -> str:
    """Delete matching copper pours or keepout zones live in a single Cmd+Z commit.

    Args:
        name_query: Substring match on zone name (e.g. 'KiCad_Pilot_Keepout', 'Pour_GND').
        net_name: Optional exact net match (case-insensitive).
        keepouts_only: If True, only delete rule-area keepout zones.
    """
    if not name_query and not net_name and not keepouts_only:
        return json.dumps({"status": "error", "error": "Provide name_query, net_name, or keepouts_only=True."})
    _, board = connect()
    nq = name_query.strip().lower()
    net_q = net_name.strip().lower()
    matches = []
    for z in board.get_zones():
        if keepouts_only and z.type != ZoneType.ZT_RULE_AREA:
            continue
        if nq and nq not in (z.name or "").lower():
            continue
        if net_q and (not z.net or z.net.name.lower() != net_q):
            continue
        matches.append(z)
    if not matches:
        return json.dumps({"status": "no_op", "note": "No matching zones found."})
    with live_commit(board, f"KiCad Pilot: delete {len(matches)} zone(s)"):
        board.remove_items(matches)
    return json.dumps({"status": "ok", "zones_deleted": len(matches), "undoable": True}, indent=2)


def stitch_gnd_vias(
    net_name: str = "GND",
    grid_pitch_mm: float = 5.0,
    clearance_mm: float = 1.2,
    via_diameter_mm: float = 0.6,
    via_drill_mm: float = 0.3,
    box_uv: list[float] | None = None,
    max_vias: int = 80,
) -> str:
    """Drop a clearance-checked grid of stitching vias (e.g. GND stitching) in a single Cmd+Z commit.

    Automatically avoids existing pads, footprints' inner pads, and existing vias by clearance_mm.

    Args:
        net_name: Net to stitch (default 'GND').
        grid_pitch_mm: Grid spacing between stitching vias in mm (default 5.0 mm).
        clearance_mm: Minimum distance from existing pads and vias in mm (default 1.2 mm).
        via_diameter_mm: Via outer diameter in mm (default 0.6 mm).
        via_drill_mm: Via drill diameter in mm (default 0.3 mm).
        box_uv: Optional [u0, v0, u1, v1] sub-region; omit to stitch across the full board.
        max_vias: Safety cap on maximum vias added in one call (default 80).
    """
    _, board = connect()
    net = resolve_net(board, net_name)
    if net is None:
        return json.dumps({"status": "error", "error": f"Net '{net_name}' not found."})

    if box_uv and len(box_uv) == 4:
        x0, y0 = uv_to_mm(board, float(box_uv[0]), float(box_uv[1]))
        x1, y1 = uv_to_mm(board, float(box_uv[2]), float(box_uv[3]))
    else:
        bx0, by0, bx1, by1 = get_board_bounds_mm(board)
        x0, y0, x1, y1 = bx0 + 2.0, by0 + 2.0, bx1 - 2.0, by1 - 2.0

    obstacles: list[tuple[float, float]] = []
    for fp in board.get_footprints():
        if fp.definition:
            for p in fp.definition.pads:
                obstacles.append((to_mm(p.position.x), to_mm(p.position.y)))
    for v in board.get_vias():
        obstacles.append((to_mm(v.position.x), to_mm(v.position.y)))

    vias: list[Via] = []
    y = y0
    while y <= y1 and len(vias) < max_vias:
        x = x0
        while x <= x1 and len(vias) < max_vias:
            if all(math.hypot(x - ox, y - oy) >= clearance_mm for ox, oy in obstacles):
                v = Via()
                v.type = ViaType.VT_THROUGH
                v.net = net
                v.position = Vector2.from_xy_mm(x, y)
                v.diameter = from_mm(float(via_diameter_mm))
                v.drill_diameter = from_mm(float(via_drill_mm))
                vias.append(v)
                obstacles.append((x, y))
            x += grid_pitch_mm
        y += grid_pitch_mm

    if not vias:
        return json.dumps({"status": "no_op", "note": "No clear grid points met clearance_mm."})

    with live_commit(board, f"KiCad Pilot: stitch {len(vias)} {net.name} vias"):
        board.create_items(vias)

    return json.dumps(
        {"status": "ok", "net": net.name, "vias_added": len(vias), "grid_pitch_mm": grid_pitch_mm, "undoable": True},
        indent=2,
    )


def inspect_3d_models(query: str = "") -> str:
    """Inspect attached 3D models (STEP/WRL filename, offset, rotation, scale, visibility) on footprints.

    Args:
        query: Optional reference/value substring filter (e.g. 'U3', 'J'). Empty lists all footprints with 3D models.
    """
    _, board = connect()
    q = query.strip().lower()
    items = []
    for fp in board.get_footprints():
        ref = fp.reference_field.text.value if fp.reference_field else ""
        val = fp.value_field.text.value if fp.value_field else ""
        if q and (q not in ref.lower() and q not in val.lower()):
            continue
        models = []
        if fp.definition:
            for m in fp.definition.models:
                models.append(
                    {
                        "filename": m.filename,
                        "visible": bool(m.visible),
                        "opacity": round(float(m.opacity), 2),
                        "offset_mm": [round(m.offset.x, 3), round(m.offset.y, 3), round(m.offset.z, 3)],
                        "rotation_deg": [round(m.rotation.x, 2), round(m.rotation.y, 2), round(m.rotation.z, 2)],
                        "scale": [round(m.scale.x, 3), round(m.scale.y, 3), round(m.scale.z, 3)],
                    }
                )
        items.append({"reference": ref, "value": val, "models": models})
    return json.dumps({"count": len(items), "footprints": items[:60]}, indent=2)


def find_missing_3d_models() -> str:
    """Audit the open KiCad board and list all footprints that have no 3D STEP/WRL model attached."""
    _, board = connect()
    missing = []
    with_models = 0
    for fp in board.get_footprints():
        ref = fp.reference_field.text.value if fp.reference_field else ""
        val = fp.value_field.text.value if fp.value_field else ""
        models = list(fp.definition.models) if fp.definition else []
        if not models:
            missing.append({"reference": ref, "value": val})
        else:
            with_models += 1
    return json.dumps(
        {"with_3d_model": with_models, "missing_count": len(missing), "missing": missing},
        indent=2,
    )


def set_3d_model(
    reference: str,
    filename: str | None = None,
    offset_mm: list[float] | None = None,
    rotation_deg: list[float] | None = None,
    scale: list[float] | None = None,
    visible: bool | None = None,
) -> str:
    """Attach or adjust a footprint's 3D STEP/WRL model (filename, XYZ offset, XYZ rotation, scale, visibility) live.

    Args:
        reference: Footprint reference (e.g. 'U3', 'J3').
        filename: STEP/WRL file path (may use ${KICAD10_3DMODEL_DIR}/... or absolute path). If omitted, edits model[0].
        offset_mm: Optional [x, y, z] offset in mm.
        rotation_deg: Optional [rx, ry, rz] rotation in degrees.
        scale: Optional [sx, sy, sz] scale factors.
        visible: Optional visibility flag.
    """
    _, board = connect()
    fp = fp_by_ref(board).get(reference)
    if fp is None or not fp.definition:
        return json.dumps({"status": "error", "error": f"Footprint '{reference}' not found."})

    models = list(fp.definition.models)
    if models:
        model = models[0]
        if filename is not None:
            model.filename = filename
    else:
        if not filename:
            return json.dumps({"status": "error", "error": f"Footprint '{reference}' has no existing 3D model; pass filename."})
        model = Footprint3DModel()
        model.filename = filename
        model.scale = Vector3D.from_xyz(1.0, 1.0, 1.0)
        model.visible = True
        fp.definition.models.append(model)

    if offset_mm and len(offset_mm) == 3:
        model.offset = Vector3D.from_xyz(*[float(c) for c in offset_mm])
    if rotation_deg and len(rotation_deg) == 3:
        model.rotation = Vector3D.from_xyz(*[float(c) for c in rotation_deg])
    if scale and len(scale) == 3:
        model.scale = Vector3D.from_xyz(*[float(c) for c in scale])
    if visible is not None:
        model.visible = bool(visible)

    with live_commit(board, f"KiCad Pilot: update 3D model on {reference}"):
        board.update_items([fp])

    return json.dumps(
        {
            "status": "ok",
            "reference": reference,
            "filename": model.filename,
            "offset_mm": [model.offset.x, model.offset.y, model.offset.z],
            "rotation_deg": [model.rotation.x, model.rotation.y, model.rotation.z],
            "visible": bool(model.visible),
            "undoable": True,
        },
        indent=2,
    )


def _edge_seg(x0: float, y0: float, x1: float, y1: float, stroke_mm: float = 0.15) -> BoardSegment:
    seg = BoardSegment()
    seg.layer = BoardLayer.BL_Edge_Cuts
    seg.start = Vector2.from_xy_mm(x0, y0)
    seg.end = Vector2.from_xy_mm(x1, y1)
    seg.attributes.stroke.width = from_mm(stroke_mm)
    return seg


def _edge_arc(sx: float, sy: float, mx: float, my: float, ex: float, ey: float, stroke_mm: float = 0.15) -> BoardArc:
    arc = BoardArc()
    arc.layer = BoardLayer.BL_Edge_Cuts
    arc.start = Vector2.from_xy_mm(sx, sy)
    arc.mid = Vector2.from_xy_mm(mx, my)
    arc.end = Vector2.from_xy_mm(ex, ey)
    arc.attributes.stroke.width = from_mm(stroke_mm)
    return arc


def get_board_outline() -> str:
    """Inspect all Edge.Cuts board outline shapes and return exact dimensions (mm) and bounding box."""
    _, board = connect()
    edge_shapes = [sh for sh in board.get_shapes() if sh.layer == BoardLayer.BL_Edge_Cuts]
    min_x, min_y, max_x, max_y = get_board_bounds_mm(board)
    by_kind: dict[str, int] = {}
    for sh in edge_shapes:
        k = type(sh).__name__
        by_kind[k] = by_kind.get(k, 0) + 1
    return json.dumps(
        {
            "board": board.name,
            "width_mm": round(max_x - min_x, 3),
            "height_mm": round(max_y - min_y, 3),
            "origin_mm": [round(min_x, 3), round(min_y, 3)],
            "bounds_mm": [round(min_x, 3), round(min_y, 3), round(max_x, 3), round(max_y, 3)],
            "edge_cuts_shape_count": len(edge_shapes),
            "shapes_by_type": by_kind,
        },
        indent=2,
    )


def set_board_outline(
    width_mm: float,
    height_mm: float,
    origin_x_mm: float | None = None,
    origin_y_mm: float | None = None,
    corner_radius_mm: float = 0.0,
    replace_existing: bool = True,
) -> str:
    """Create or resize the Edge.Cuts board outline (rectangular or rounded corners) in one Cmd+Z commit.

    Args:
        width_mm: Board width in mm.
        height_mm: Board height in mm.
        origin_x_mm: Optional top-left X coordinate in mm (defaults to current board min_x).
        origin_y_mm: Optional top-left Y coordinate in mm (defaults to current board min_y).
        corner_radius_mm: Corner fillet radius in mm (0 = sharp rectangle, e.g. 3.0 = 3mm rounded corners).
        replace_existing: If True (default), removes existing Edge.Cuts shapes before creating the new outline.
    """
    if width_mm <= 1.0 or height_mm <= 1.0:
        return json.dumps({"status": "error", "error": "width_mm and height_mm must be > 1.0 mm."})

    _, board = connect()
    cur_x0, cur_y0, _, _ = get_board_bounds_mm(board)
    x0 = float(origin_x_mm) if origin_x_mm is not None else cur_x0
    y0 = float(origin_y_mm) if origin_y_mm is not None else cur_y0
    x1 = x0 + float(width_mm)
    y1 = y0 + float(height_mm)

    r = max(0.0, min(float(corner_radius_mm), width_mm / 2.0 - 0.1, height_mm / 2.0 - 0.1))
    new_items: list[Any] = []
    if r <= 0.05:
        rect = BoardRectangle()
        rect.layer = BoardLayer.BL_Edge_Cuts
        rect.top_left = Vector2.from_xy_mm(x0, y0)
        rect.bottom_right = Vector2.from_xy_mm(x1, y1)
        rect.attributes.stroke.width = from_mm(0.15)
        new_items.append(rect)
    else:
        # 4 straight edges + 4 true 90-degree tangent corner arcs
        k = r * (1.0 - math.sqrt(0.5))  # distance from corner box along diagonal to arc midpoint
        new_items.extend(
            [
                _edge_seg(x0 + r, y0, x1 - r, y0),  # top
                _edge_seg(x1, y0 + r, x1, y1 - r),  # right
                _edge_seg(x1 - r, y1, x0 + r, y1),  # bottom
                _edge_seg(x0, y1 - r, x0, y0 + r),  # left
                # Top-left arc: (x0, y0+r) -> (x0+r, y0)
                _edge_arc(x0, y0 + r, x0 + k, y0 + k, x0 + r, y0),
                # Top-right arc: (x1-r, y0) -> (x1, y0+r)
                _edge_arc(x1 - r, y0, x1 - k, y0 + k, x1, y0 + r),
                # Bottom-right arc: (x1, y1-r) -> (x1-r, y1)
                _edge_arc(x1, y1 - r, x1 - k, y1 - k, x1 - r, y1),
                # Bottom-left arc: (x0+r, y1) -> (x0, y1-r)
                _edge_arc(x0 + r, y1, x0 + k, y1 - k, x0, y1 - r),
            ]
        )

    old_edge = [sh for sh in board.get_shapes() if sh.layer == BoardLayer.BL_Edge_Cuts] if replace_existing else []
    with live_commit(board, f"KiCad Pilot: set Edge.Cuts outline {width_mm}x{height_mm}mm (R={r}mm)"):
        if old_edge:
            board.remove_items(old_edge)
        board.create_items(new_items)

    return json.dumps(
        {
            "status": "ok",
            "bounds_mm": [round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3)],
            "size_mm": [round(width_mm, 3), round(height_mm, 3)],
            "corner_radius_mm": round(r, 3),
            "replaced_shapes": len(old_edge),
            "created_shapes": len(new_items),
            "undoable": True,
        },
        indent=2,
    )


def add_board_cutout(
    x_mm: float,
    y_mm: float,
    width_mm: float = 5.0,
    height_mm: float = 5.0,
    shape: str = "rect",
    diameter_mm: float | None = None,
) -> str:
    """Add an interior cutout or mounting slot on Edge.Cuts in a single Cmd+Z commit.

    Args:
        x_mm: Center X in mm.
        y_mm: Center Y in mm.
        width_mm: Cutout width in mm (for shape='rect').
        height_mm: Cutout height in mm (for shape='rect').
        shape: 'rect' (rectangular slot/cutout) or 'circle' (circular cutout).
        diameter_mm: Diameter in mm when shape='circle' (defaults to width_mm).
    """
    _, board = connect()
    sh_l = shape.strip().lower()
    if sh_l == "circle":
        dia = float(diameter_mm if diameter_mm is not None else width_mm)
        circ = BoardCircle()
        circ.layer = BoardLayer.BL_Edge_Cuts
        circ.center = Vector2.from_xy_mm(float(x_mm), float(y_mm))
        circ.radius_point = Vector2.from_xy_mm(float(x_mm) + dia / 2.0, float(y_mm))
        circ.attributes.stroke.width = from_mm(0.15)
        item: Any = circ
    else:
        hx, hy = float(width_mm) / 2.0, float(height_mm) / 2.0
        rect = BoardRectangle()
        rect.layer = BoardLayer.BL_Edge_Cuts
        rect.top_left = Vector2.from_xy_mm(float(x_mm) - hx, float(y_mm) - hy)
        rect.bottom_right = Vector2.from_xy_mm(float(x_mm) + hx, float(y_mm) + hy)
        rect.attributes.stroke.width = from_mm(0.15)
        item = rect

    with live_commit(board, f"KiCad Pilot: add Edge.Cuts {sh_l} cutout"):
        board.create_items([item])

    return json.dumps(
        {"status": "ok", "shape": sh_l, "center_mm": [x_mm, y_mm], "size_mm": [width_mm, height_mm], "undoable": True},
        indent=2,
    )


def get_zones(
    net_query: str = "",
    layer: str = "",
    focus_ref: str = "",
    radius_mm: float = 15.0,
) -> str:
    """List copper pours and keepout rule-area zones on the live board with their net, layers, and exact bbox_mm.

    Args:
        net_query: Optional case-insensitive substring filter on zone net name (e.g. 'GND', 'IN1').
        layer: Optional copper layer filter (e.g. 'F.Cu', 'B.Cu', 'In1.Cu').
        focus_ref: Optional footprint reference to filter zones overlapping within `radius_mm`.
        radius_mm: Search half-width in mm around `focus_ref` (default 15.0 mm).
    """
    _, board = connect()
    q = net_query.strip().lower()
    lyr_q = layer.strip().lower()
    win = None
    if focus_ref.strip():
        fp = fp_by_ref(board).get(focus_ref.strip())
        if fp is not None:
            fx, fy = to_mm(fp.position.x), to_mm(fp.position.y)
            r = max(1.0, float(radius_mm))
            win = (fx - r, fy - r, fx + r, fy + r)

    out = []
    for z in board.get_zones():
        znet = z.net.name if getattr(z, "net", None) and z.net.name else ""
        if q and q not in znet.lower():
            continue
        zlyrs = []
        for lid in getattr(z, "layers", []) or []:
            try:
                zlyrs.append(board.get_layer_name(int(lid)))
            except Exception:
                zlyrs.append(str(lid))
        if lyr_q and not any(l.lower() == lyr_q for l in zlyrs):
            continue
        bb = board.get_item_bounding_box(z)
        bbox_mm = None
        if bb:
            x0, y0 = to_mm(bb.pos.x), to_mm(bb.pos.y)
            x1, y1 = x0 + to_mm(bb.size.x), y0 + to_mm(bb.size.y)
            if win is not None and (x1 < win[0] or x0 > win[2] or y1 < win[1] or y0 > win[3]):
                continue
            bbox_mm = [round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3)]
        out.append(
            {
                "name": getattr(z, "name", "") or "",
                "net": znet or None,
                "is_keepout": not bool(znet),
                "layers": zlyrs,
                "bbox_mm": bbox_mm,
            }
        )

    return json.dumps({"zone_count": len(out), "zones": out}, indent=2)


ZONES_AND_3D_TOOLS = [
    get_board_outline,
    get_zones,
    set_board_outline,
    add_board_cutout,
    add_keepout_zone,
    add_copper_pour,
    refill_zones,
    delete_zones,
    stitch_gnd_vias,
    inspect_3d_models,
    find_missing_3d_models,
    set_3d_model,
]
