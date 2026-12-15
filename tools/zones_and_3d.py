"""Live KiCad 10 copper pours, keepouts, zone refill, GND via stitching, and 3D model management."""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any

from kipy.board_types import (
    BoardArc,
    BoardCircle,
    BoardLayer,
    BoardRectangle,
    BoardSegment,
    Footprint3DModel,
    Track,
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
        separators=(",", ":"),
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
        separators=(",", ":"),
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
                    "pts": pts,
                }
            )
    return out


def _poly_contains(island: dict[str, Any], x: float, y: float, ring_r: float = 0.0) -> bool:
    """True if (x, y) and, when ring_r > 0, 8 points at ring_r around it all lie inside the island's filled polygon."""
    from tools.codesign import _point_in_poly

    bx0, by0, bx1, by1 = island["bbox_mm"]
    pts = [(x, y)] + ([(x + ring_r * math.cos(k * math.pi / 4), y + ring_r * math.sin(k * math.pi / 4)) for k in range(8)] if ring_r > 0 else [])
    return all(bx0 <= px <= bx1 and by0 <= py <= by1 and _point_in_poly(px, py, island["pts"]) for px, py in pts)


def find_unstitched_islands(
    fill_by_layer: dict[str, list[dict[str, Any]]],
    joints: list[tuple[float, float, float]],
) -> tuple[list[tuple[str, dict[str, Any]]], list[tuple[str, dict[str, Any]]]]:
    """Group one net's filled islands (all layers) via joints (x, y, radius) = same-net vias / THT pads.

    Returns (stray, main): islands not joined to the component holding the largest island, and that main component.
    """
    nodes = [(lyr, isl) for lyr, polys in fill_by_layer.items() for isl in polys]
    parent = list(range(len(nodes)))

    def _find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for jx, jy, jr in joints:
        # Pad centres sit in the thermal-relief hole, so also probe just outside the antipad ring
        probes = [(jx, jy)] + [(jx + (jr + 0.75) * math.cos(k * math.pi / 4), jy + (jr + 0.75) * math.sin(k * math.pi / 4)) for k in range(8)]
        hit = [i for i, (_l, isl) in enumerate(nodes) if any(_poly_contains(isl, px, py) for px, py in probes)]
        for i in hit[1:]:
            parent[_find(i)] = _find(hit[0])
    if not nodes:
        return [], []
    main = _find(max(range(len(nodes)), key=lambda i: nodes[i][1]["area_mm2"]))
    stray = [nodes[i] for i in range(len(nodes)) if _find(i) != main]
    return stray, [nodes[i] for i in range(len(nodes)) if _find(i) == main]


def pick_island_via_site(
    island: dict[str, Any],
    other_layer_fills: list[dict[str, Any]],
    ok,
    ring_r: float,
) -> tuple[float, float] | None:
    """Nearest-to-centre point whose via pad (ring_r) lies fully inside `island` AND inside one of `other_layer_fills`, with ok(x, y)."""
    x0, y0, x1, y1 = island["bbox_mm"]
    step = max(0.25, math.sqrt(max((x1 - x0) * (y1 - y0), 0.01) / 4000.0))
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    nx, ny = int((x1 - x0) / step) + 1, int((y1 - y0) / step) + 1
    pts = sorted(((x0 + i * step, y0 + j * step) for i in range(nx) for j in range(ny)), key=lambda p: math.hypot(p[0] - cx, p[1] - cy))
    for x, y in pts:
        if not _poly_contains(island, x, y, ring_r):
            continue
        if not any(_poly_contains(o, x, y, ring_r) for o in other_layer_fills):
            continue
        if ok(x, y):
            return round(x, 3), round(y, 3)
    return None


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


# ---------------------------------------------------------------------------
# Shared via-site exclusion data (no via-in-pad, no vias under part bodies)
# ---------------------------------------------------------------------------

_SEXPR_NUM = r"(-?[\d.]+(?:[eE][-+]?\d+)?)"


def _sexpr_children(block: str) -> list[str]:
    """Return direct child S-expressions of a balanced `(head ...)` block (string-literal aware)."""
    out: list[str] = []
    depth = 0
    start = -1
    in_str = False
    esc = False
    for i, ch in enumerate(block):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "(":
            depth += 1
            if depth == 2:
                start = i
        elif ch == ")":
            if depth == 2 and start >= 0:
                out.append(block[start:i + 1])
                start = -1
            depth -= 1
            if depth == 0:
                break
    return out


def _balanced_end(text: str, pos: int) -> int:
    depth = 0
    in_str = False
    esc = False
    for k in range(pos, len(text)):
        ch = text[k]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return k + 1
    return len(text)


def extract_footprint_courtyards(pcb_text: str) -> list[dict[str, Any]]:
    """Parse every footprint's F/B.CrtYd graphics from `.kicad_pcb` text into board-space bounding boxes.

    Returns a list of `{"ref": str, "layer": "F.CrtYd"|"B.CrtYd", "bbox": [x0, y0, x1, y1]}` (mm).
    Footprint-local coordinates are rotated by the footprint `(at x y rot)` (KiCad convention, y down).
    """
    out: list[dict[str, Any]] = []
    if not pcb_text:
        return out
    at_re = re.compile(r"^\(at\s+" + _SEXPR_NUM + r"\s+" + _SEXPR_NUM + r"(?:\s+" + _SEXPR_NUM + r")?")
    pt_re = re.compile(r"\((?:start|end|mid|center|xy)\s+" + _SEXPR_NUM + r"\s+" + _SEXPR_NUM + r"\)")
    ref_prop_re = re.compile(r'^\(property\s+"Reference"\s+"([^"]*)"')
    ref_txt_re = re.compile(r'^\(fp_text\s+reference\s+"?([^"\s)]*)"?')
    lyr_re = re.compile(r'\(layer\s+"?([FB]\.CrtYd)"?\)')
    idx = 0
    while True:
        pos = pcb_text.find("(footprint", idx)
        if pos < 0:
            break
        end = _balanced_end(pcb_text, pos)
        idx = end
        block = pcb_text[pos:end]
        fx = fy = frot = 0.0
        ref = ""
        shapes: list[str] = []
        for child in _sexpr_children(block):
            if child.startswith("(at "):
                m = at_re.match(child)
                if m:
                    fx, fy = float(m.group(1)), float(m.group(2))
                    frot = float(m.group(3)) if m.group(3) else 0.0
            elif not ref and child.startswith("(property"):
                m = ref_prop_re.match(child)
                if m:
                    ref = m.group(1)
            elif not ref and child.startswith("(fp_text"):
                m = ref_txt_re.match(child)
                if m:
                    ref = m.group(1)
            elif child.startswith(("(fp_line", "(fp_rect", "(fp_poly", "(fp_circle", "(fp_arc")) and "CrtYd" in child:
                shapes.append(child)
        if not shapes or not ref or ref.startswith("#"):
            continue
        ang = math.radians(frot)
        ca, sa = math.cos(ang), math.sin(ang)
        by_layer: dict[str, list[tuple[float, float]]] = {}
        for sh in shapes:
            lm = lyr_re.search(sh)
            if not lm:
                continue
            pts = [(float(a), float(b)) for a, b in pt_re.findall(sh)]
            if sh.startswith("(fp_circle") and len(pts) >= 2:
                (cx0, cy0), (ex0, ey0) = pts[0], pts[1]
                r = math.hypot(ex0 - cx0, ey0 - cy0)
                pts = [(cx0 - r, cy0 - r), (cx0 + r, cy0 - r), (cx0 + r, cy0 + r), (cx0 - r, cy0 + r)]
            elif sh.startswith("(fp_rect") and len(pts) >= 2:
                (ax, ay), (bx, by) = pts[0], pts[1]
                pts = [(ax, ay), (bx, ay), (bx, by), (ax, by)]
            for lx, ly in pts:
                # KiCad RotatePoint: x' = x*cos + y*sin ; y' = -x*sin + y*cos
                gx = fx + lx * ca + ly * sa
                gy = fy - lx * sa + ly * ca
                by_layer.setdefault(lm.group(1), []).append((gx, gy))
        for lyr, gpts in by_layer.items():
            if len(gpts) < 2:
                continue
            xs = [p[0] for p in gpts]
            ys = [p[1] for p in gpts]
            if max(xs) - min(xs) < 0.05 or max(ys) - min(ys) < 0.05:
                continue
            out.append(
                {
                    "ref": ref,
                    "layer": lyr,
                    "bbox": [round(min(xs), 4), round(min(ys), 4), round(max(xs), 4), round(max(ys), 4)],
                }
            )
    return out


def collect_via_exclusions(
    footprints: list[Any], pcb_text: str = ""
) -> tuple[list[tuple[float, float, float, float, float, str]], list[dict[str, Any]]]:
    """Build `(smd_pads, courtyards)` for `via_site_exclusion_reason` from live footprints + snapshot text.

    - smd_pads: every SMD / edge-connector pad on the board (ANY net, incl. same net) as
      `(cx, cy, hx, hy, deg, "REF.PAD")`.
    - courtyards: parsed CrtYd boxes for every footprint; U*/Y*/X*/L* parts without CrtYd graphics fall back
      to their pad hull (+0.25 mm) so vias never land under IC/crystal/inductor bodies.
    """
    from kipy.proto.board.board_types_pb2 import PadType as _PT

    from tools.routing_and_rules import VIA_BODY_REF_RE

    smd_pads: list[tuple[float, float, float, float, float, str]] = []
    hulls: dict[str, list[float]] = {}
    for fp in footprints or []:
        if not getattr(fp, "definition", None):
            continue
        try:
            ref = fp.reference_field.text.value if fp.reference_field else ""
        except Exception:
            ref = ""
        try:
            fp_deg = float(fp.orientation.degrees)
        except Exception:
            fp_deg = 0.0
        for p in fp.definition.pads:
            try:
                cx, cy = to_mm(p.position.x), to_mm(p.position.y)
            except Exception:
                continue
            try:
                sz = p.padstack.copper_layers[0].size
                hx, hy = to_mm(sz.x) * 0.5, to_mm(sz.y) * 0.5
            except Exception:
                hx = hy = 0.4
            if ref and VIA_BODY_REF_RE.match(ref):
                r_h = max(hx, hy)
                hb = hulls.setdefault(ref, [cx - r_h, cy - r_h, cx + r_h, cy + r_h])
                hb[0], hb[1] = min(hb[0], cx - r_h), min(hb[1], cy - r_h)
                hb[2], hb[3] = max(hb[2], cx + r_h), max(hb[3], cy + r_h)
            ptype = getattr(p, "pad_type", None)
            if ptype in (_PT.PT_PTH, _PT.PT_NPTH):
                continue
            if ptype not in (_PT.PT_SMD, _PT.PT_EDGE_CONNECTOR):
                try:
                    if p.padstack.drill.diameter.x > 0:
                        continue
                except Exception:
                    pass
            smd_pads.append((cx, cy, hx, hy, fp_deg, f"{ref}.{p.number}"))

    courtyards = extract_footprint_courtyards(pcb_text) if pcb_text else []
    have = {c["ref"] for c in courtyards}
    for ref, hb in hulls.items():
        if ref not in have:
            courtyards.append({"ref": ref, "layer": "pad_hull", "bbox": [hb[0] - 0.25, hb[1] - 0.25, hb[2] + 0.25, hb[3] + 0.25]})
    return smd_pads, courtyards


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
    return json.dumps(payload, separators=(",", ":"))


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
    return json.dumps({"status": "ok", "zones_deleted": len(matches), "undoable": True}, separators=(",", ":"))


def stitch_gnd_vias(
    net_name: str = "GND",
    grid_pitch_mm: float = 6.0,
    clearance_mm: float = 0.35,
    via_diameter_mm: float = 0.6,
    via_drill_mm: float = 0.3,
    box_uv: list[float] | None = None,
    max_vias: int = 80,
    refill_zones: bool = True,
    allow_under_parts: bool = False,
    avoid_tht_courtyards: bool = True,
) -> str:
    """Drop a multi-layer collision-checked, keepout-aware grid of stitching vias in a single Cmd+Z commit.

    Automatically:
    - Clamps via diameter/drill to the project's declared DRC minimums (including annular width).
    - Avoids ALL foreign tracks across ALL copper layers (F.Cu, In*.Cu, B.Cu), ALL rotated pads & drills,
      ALL existing vias, ALL board & footprint keepout rule areas, and board edges.
    - Never places a via whose pad (diameter + clearance) overlaps ANY SMD pad (any net: no via-in-pad) and
      never under a part body/courtyard (unless `allow_under_parts=True`, and skips THT courtyards when `avoid_tht_courtyards=True`).
    - Keeps at least one via in every pour island that has a clear site (finer search for islands the grid misses),
      then subsamples the rest evenly across the full board if more than `max_vias` clear grid points exist.

    Args:
        net_name: Net to stitch (default 'GND').
        grid_pitch_mm: Grid spacing between stitching vias in mm (default 5.0 mm).
        clearance_mm: Minimum edge-to-edge copper clearance from foreign tracks/pads/vias in mm (default 0.35 mm).
        via_diameter_mm: Via outer diameter in mm (auto-clamped to board DRC floor, default 0.6 mm).
        via_drill_mm: Via drill diameter in mm (auto-clamped to board DRC floor, default 0.3 mm).
        box_uv: Optional [u0, v0, u1, v1] sub-region; omit to stitch across the full board.
        max_vias: Safety cap on maximum vias added in one call (default 80).
        refill_zones: Refill copper pours after placing stitching vias (default True).
        allow_under_parts: If True, permit vias inside footprint courtyards (via-in-pad is still rejected).
        avoid_tht_courtyards: Skip the footprint area of parts with through-hole pads (default True).
    """
    from tools.autoroute import _pt_seg_dist
    from tools.codesign import _point_in_poly
    from tools.design_rules import load_project_rules_dict
    from tools.ipc_client import normalize_net_name, temp_board_snapshot
    from tools.routing_and_rules import pt_to_obb_dist, via_site_exclusion_reason

    _, board = connect()
    net = resolve_net(board, net_name)
    if net is None:
        return json.dumps({"status": "error", "error": f"Net '{net_name}' not found."})

    # Enforce project DRC floor on via size, drill, annular ring, copper clearance, and edge clearance
    proj_rules = load_project_rules_dict(board)
    rules = proj_rules.get("rules") or {}
    eff_drill = max(float(via_drill_mm), float(rules.get("min_via_drill_mm", 0.3)))
    min_ann = float(rules.get("min_via_annular_width_mm", 0.13))
    eff_diam = max(
        float(via_diameter_mm),
        float(rules.get("min_via_diameter_mm", 0.6)),
        round(eff_drill + 2.0 * min_ann + 0.01, 3),
    )
    eff_clr = max(float(clearance_mm), float(rules.get("min_clearance_mm", 0.2)) + 0.08)
    edge_clr = max(0.8, float(rules.get("min_copper_edge_clearance_mm", 0.5)) + eff_diam * 0.5 + 0.15)
    v_rad = eff_diam * 0.5

    bx0, by0, bx1, by1 = get_board_bounds_mm(board)
    if box_uv and len(box_uv) == 4:
        ux0, uy0 = uv_to_mm(board, float(box_uv[0]), float(box_uv[1]))
        ux1, uy1 = uv_to_mm(board, float(box_uv[2]), float(box_uv[3]))
        x0, y0 = max(bx0 + edge_clr, min(ux0, ux1)), max(by0 + edge_clr, min(uy0, uy1))
        x1, y1 = min(bx1 - edge_clr, max(ux0, ux1)), min(by1 - edge_clr, max(uy0, uy1))
    else:
        x0, y0, x1, y1 = bx0 + edge_clr, by0 + edge_clr, bx1 - edge_clr, by1 - edge_clr

    target_norm = normalize_net_name(net.name)

    # 1. Collect ALL tracks across ALL copper layers (through-hole via must clear every foreign track)
    foreign_tracks: list[tuple[float, float, float, float, float]] = []
    for tr in board.get_tracks():
        if not isinstance(tr, Track):
            continue
        tn = normalize_net_name(tr.net.name) if tr.net and tr.net.name else ""
        if tn == target_norm:
            continue
        w = to_mm(tr.width) if tr.width else 0.2
        foreign_tracks.append((to_mm(tr.start.x), to_mm(tr.start.y), to_mm(tr.end.x), to_mm(tr.end.y), w * 0.5))

    # 2. Collect ALL pads (rotated OBBs) across ALL footprints (avoid landing on ANY pad or drill hole)
    all_pads: list[tuple[float, float, float, float, float, float]] = []
    footprints = list(board.get_footprints())
    for fp in footprints:
        if not fp.definition:
            continue
        fp_deg = float(fp.orientation.degrees) if getattr(fp, "orientation", None) else 0.0
        for p in fp.definition.pads:
            cx, cy = to_mm(p.position.x), to_mm(p.position.y)
            pw = ph = 0.8
            try:
                if hasattr(p, "size") and p.size:
                    pw, ph = to_mm(p.size.x), to_mm(p.size.y)
                elif getattr(p, "padstack", None) and getattr(p.padstack, "copper_layers", None):
                    sz = p.padstack.copper_layers[0].size
                    pw, ph = to_mm(sz.x), to_mm(sz.y)
            except Exception:
                pass
            drill_r = 0.0
            try:
                if getattr(p, "padstack", None) and getattr(p.padstack, "drill", None):
                    drill_r = max(to_mm(p.padstack.drill.diameter.x), to_mm(p.padstack.drill.diameter.y)) * 0.5
            except Exception:
                pass
            p_deg = fp_deg
            try:
                if getattr(p, "orientation", None):
                    p_deg = float(p.orientation.degrees)
            except Exception:
                pass
            is_npth = "NPTH" in str(getattr(p, "pad_type", "")).upper()
            all_pads.append((cx, cy, max(pw, 0.3) * 0.5, max(ph, 0.3) * 0.5, p_deg, max(drill_r, max(pw, ph) * 0.5 if is_npth else 0.0)))

    # 2b. Footprint boxes of through-hole parts (vias under THT bodies are unreachable / short to the body)
    tht_boxes: list[tuple[float, float, float, float]] = []
    if avoid_tht_courtyards:
        from kipy.proto.board.board_types_pb2 import PadType

        for fp in board.get_footprints():
            if not fp.definition or not any(p.pad_type == PadType.PT_PTH for p in fp.definition.pads):
                continue
            # shortcut: axis-aligned footprint bbox (no text) stands in for the courtyard polygon on both live and headless boards
            bb = board.get_item_bounding_box(fp)
            if bb is not None:
                bx = to_mm(bb.pos.x)
                by = to_mm(bb.pos.y)
                tht_boxes.append((bx, by, bx + to_mm(bb.size.x), by + to_mm(bb.size.y)))

    # 3. Collect ALL existing vias (track same-net vs foreign separately so small domains never get over-stitched!)
    existing_same_vias: list[tuple[float, float, float]] = []
    existing_foreign_vias: list[tuple[float, float, float]] = []
    for v in board.get_vias():
        vr = (to_mm(v.diameter) if hasattr(v, "diameter") and v.diameter else 0.6) * 0.5
        vn = normalize_net_name(v.net.name) if v.net and v.net.name else ""
        rec = (to_mm(v.position.x), to_mm(v.position.y), vr)
        if vn == target_norm:
            existing_same_vias.append(rec)
        else:
            existing_foreign_vias.append(rec)

    # 4. Collect ALL keepout / rule-area polygons (board-level AND footprint-embedded) + foreign zone polygons
    keepout_polys: list[tuple[tuple[float, float, float, float], list[tuple[float, float]]]] = []
    target_pour_polys: list[tuple[tuple[float, float, float, float], list[tuple[float, float]]]] = []
    pcb_txt = ""
    try:
        with temp_board_snapshot(board) as snap_pcb:
            pcb_txt = snap_pcb.read_text(encoding="utf-8", errors="replace")
        # Extract keepout zones (both top-level and footprint-embedded) using balanced S-expr scan
        xy_re = re.compile(r"\(xy\s+([-\d.]+)\s+([-\d.]+)\)")
        idx = 0
        while True:
            pos = pcb_txt.find("(zone", idx)
            if pos < 0:
                break
            depth = 0
            end = pos
            for k in range(pos, len(pcb_txt)):
                ch = pcb_txt[k]
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        end = k + 1
                        break
            block = pcb_txt[pos:end]
            idx = end
            if "(keepout" in block and ("(vias not_allowed)" in block or "(copperpour not_allowed)" in block):
                p_start = block.find("(polygon")
                if p_start >= 0:
                    pts = [(float(mx), float(my)) for mx, my in xy_re.findall(block[p_start:])]
                    if len(pts) >= 3:
                        xs_p = [q[0] for q in pts]
                        ys_p = [q[1] for q in pts]
                        keepout_polys.append(((min(xs_p), min(ys_p), max(xs_p), max(ys_p)), pts))
        # Also extract filled polygons of target net keyed by layer so stitching vias land where >=2 layers have target pour
        target_pour_by_layer: dict[str, list[dict[str, Any]]] = {}
        for (znet, lyr), polys in extract_zone_islands(pcb_txt).items():
            if normalize_net_name(znet) == target_norm:
                target_pour_by_layer.setdefault(lyr, []).extend(polys)
    except Exception:
        target_pour_by_layer = {}

    # No via-in-pad (any SMD pad, any net) and no vias under part bodies / courtyards
    excl_smd_pads, excl_courtyards = collect_via_exclusions(footprints, pcb_txt)
    rejected_counts: dict[str, int] = {"via_in_pad": 0, "under_part": 0}

    def _is_clear(x: float, y: float) -> bool:
        reason = via_site_exclusion_reason(
            x, y, v_rad, eff_clr, excl_smd_pads, excl_courtyards, allow_under_parts=allow_under_parts
        )
        if reason:
            rejected_counts[reason.split(":", 1)[0]] = rejected_counts.get(reason.split(":", 1)[0], 0) + 1
            return False
        if avoid_tht_courtyards:
            for tx0, ty0, tx1, ty1 in tht_boxes:
                if tx0 - v_rad <= x <= tx1 + v_rad and ty0 - v_rad <= y <= ty1 + v_rad:
                    return False
        # Keepout polygons (inflated by v_rad + 0.25mm)
        for (kx0, ky0, kx1, ky1), kpts in keepout_polys:
            if (kx0 - v_rad - 0.3) <= x <= (kx1 + v_rad + 0.3) and (ky0 - v_rad - 0.3) <= y <= (ky1 + v_rad + 0.3):
                if _point_in_poly(x, y, kpts):
                    return False
                # Also reject points just outside keepout edges within via radius + clearance
                for a, b in zip(kpts, kpts[1:] + kpts[:1]):
                    if _pt_seg_dist(x, y, a[0], a[1], b[0], b[1]) < v_rad + 0.25:
                        return False
        # Existing vias: enforce full grid deduplication spacing against same-net vias, DRC floor against foreign vias
        same_via_min_sep = max(v_rad * 2.0 + eff_clr, grid_pitch_mm * 0.72)
        for vx, vy, vr in existing_same_vias:
            if math.hypot(x - vx, y - vy) < same_via_min_sep:
                return False
        for vx, vy, vr in existing_foreign_vias:
            if math.hypot(x - vx, y - vy) < (v_rad + vr + eff_clr):
                return False
        # Foreign tracks on ALL layers
        for sx, sy, ex, ey, hw in foreign_tracks:
            if min(sx, ex) - v_rad - hw - eff_clr > x or max(sx, ex) + v_rad + hw + eff_clr < x:
                continue
            if min(sy, ey) - v_rad - hw - eff_clr > y or max(sy, ey) + v_rad + hw + eff_clr < y:
                continue
            if _pt_seg_dist(x, y, sx, sy, ex, ey) < v_rad + hw + eff_clr:
                return False
        # All pads & drills (give large mounting holes / NPTH drills >= 1.0mm radius a generous 2.0mm clearance)
        for cx, cy, hx, hy, deg, dr in all_pads:
            pad_margin = max(eff_clr, 0.35)
            drill_clr = 2.0 if dr >= 1.0 else 0.4
            reach = max(hx + hy + pad_margin, dr + drill_clr) + v_rad + 0.5
            if abs(x - cx) > reach or abs(y - cy) > reach:
                continue
            if pt_to_obb_dist(x, y, cx, cy, hx, hy, deg) < v_rad + pad_margin:
                return False
            if dr > 0.0 and math.hypot(x - cx, y - cy) < dr + v_rad + drill_clr:
                return False
        # If target net has filled copper pours on >= 2 layers, require via to connect >= 2 target-pour layers
        # (prevents dangling/unconnected vias in isolated domains like GND_ISO_PH or single-layer pockets)
        if target_pour_by_layer:
            need_layers = 2 if len(target_pour_by_layer) >= 2 else 1
            hit_layers = 0
            for lyr_polys in target_pour_by_layer.values():
                if any(_poly_contains(isl, x, y) for isl in lyr_polys):
                    hit_layers += 1
                if hit_layers >= need_layers:
                    break
            if hit_layers < need_layers:
                return False
        return True

    # Guard against dropping dangling vias when the target net only has a copper pour on 1 layer (e.g. 4L with only In1.Cu GND!)
    if target_pour_by_layer and len(target_pour_by_layer) < 2:
        only_lyr = next(iter(target_pour_by_layer.keys()))
        return json.dumps(
            {
                "status": "skipped",
                "net": net.name,
                "vias_added": 0,
                "reason": (
                    f"Net '{net.name}' only has a filled copper pour on 1 layer ({only_lyr}). "
                    f"Stitching vias require >= 2 poured layers for '{net.name}' (otherwise KiCad flags via_dangling). "
                    f"Add a second '{net.name}' pour (e.g. on B.Cu) with `add_copper_pour` before stitching."
                ),
            },
            separators=(",", ":"),
        )

    # Scan full grid first, then subsample evenly if len(valid_pts) > max_vias (no top-heavy bias!)
    valid_pts: list[tuple[float, float]] = []
    y = y0
    while y <= y1 + 1e-6:
        x = x0
        while x <= x1 + 1e-6:
            if _is_clear(x, y):
                valid_pts.append((round(x, 3), round(y, 3)))
            x += grid_pitch_mm
        y += grid_pitch_mm

    # One via per pour island first: the grid pick for islands it hits, else a finer search inside the island
    islands = [isl for polys in target_pour_by_layer.values() for isl in polys]
    must_pts: list[tuple[float, float]] = []
    for isl in sorted(islands, key=lambda d: d["area_mm2"]):
        if any(_poly_contains(isl, px, py) for px, py in must_pts):
            continue
        site = next((p for p in valid_pts if _poly_contains(isl, p[0], p[1])), None)
        if site is None:
            others = [o for o in islands if o is not isl]
            site = pick_island_via_site(isl, others, lambda x, y: x0 <= x <= x1 and y0 <= y <= y1 and _is_clear(x, y), 0.0)
        if site is not None:
            must_pts.append(site)
    must_pts = must_pts[:max_vias]
    min_sep = max(v_rad * 2.0 + eff_clr, grid_pitch_mm * 0.72)
    valid_pts = must_pts + [p for p in valid_pts if all(math.hypot(p[0] - mx, p[1] - my) >= min_sep for mx, my in must_pts)]

    if not valid_pts:
        return json.dumps(
            {
                "status": "no_op",
                "note": "No collision-free grid points met clearance_mm.",
                "rejected_sites": rejected_counts,
            }
        )

    if len(valid_pts) > max_vias:
        rest = valid_pts[len(must_pts):]
        n_rest = max_vias - len(must_pts)
        step = len(rest) / float(max(n_rest, 1))
        chosen_pts = must_pts + [rest[int(i * step)] for i in range(n_rest)]
    else:
        chosen_pts = valid_pts

    vias: list[Via] = []
    for px, py in chosen_pts:
        v = Via()
        v.type = ViaType.VT_THROUGH
        v.net = net
        v.position = Vector2.from_xy_mm(px, py)
        v.diameter = from_mm(eff_diam)
        v.drill_diameter = from_mm(eff_drill)
        vias.append(v)

    with live_commit(board, f"KiCad Pilot: stitch {len(vias)} {net.name} vias"):
        board.create_items(vias)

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
            "net": net.name,
            "vias_added": len(vias),
            "candidates_found": len(valid_pts),
            "via_diameter_mm": round(eff_diam, 3),
            "via_drill_mm": round(eff_drill, 3),
            "clearance_mm": round(eff_clr, 3),
            "grid_pitch_mm": grid_pitch_mm,
            "zones_refilled": zones_refilled,
            "rejected_sites": rejected_counts,
            "allow_under_parts": allow_under_parts,
            "undoable": True,
        },
        separators=(",", ":"),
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
    return json.dumps({"count": len(items), "footprints": items[:60]}, separators=(",", ":"))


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
        separators=(",", ":"),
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
        separators=(",", ":"),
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
        separators=(",", ":"),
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
        separators=(",", ":"),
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
        separators=(",", ":"),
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

    return json.dumps({"zone_count": len(out), "zones": out}, separators=(",", ":"))


def _zone_obj_has_fill(z: Any) -> bool:
    """Return True if a live KiCad Zone object already reports filled copper polygons."""
    try:
        fps = getattr(z, "filled_polygons", None)
        if isinstance(fps, dict) and any(bool(v) for v in fps.values()):
            return True
    except Exception:
        pass
    try:
        if bool(getattr(z, "filled", False)):
            return True
    except Exception:
        pass
    return False


def _target_zones_filled_in_islands(
    target_zones: list[Any],
    islands: dict[tuple[str, str], list[dict[str, Any]]],
    board: Any,
    normalize_net_name,
) -> bool:
    """Return True if every target copper zone already has filled polygon(s) in `islands`."""
    if not target_zones:
        return True
    if not islands:
        return False
    filled_by_net_layer: set[tuple[str, str]] = set()
    filled_nets: set[str] = set()
    for (znet, lyr), polys in islands.items():
        if polys:
            nk = normalize_net_name(znet)
            filled_nets.add(nk)
            filled_by_net_layer.add((nk, str(lyr)))
    for z in target_zones:
        zn = z.net.name if getattr(z, "net", None) and z.net.name else ""
        nk = normalize_net_name(zn)
        if not nk or nk not in filled_nets:
            return False
        z_layers = getattr(z, "layers", None) or []
        if z_layers:
            resolved_names: list[str] = []
            for lid in z_layers:
                try:
                    resolved_names.append(board.get_layer_name(int(lid)))
                except Exception:
                    pass
            if resolved_names and not any((nk, ln) in filled_by_net_layer for ln in resolved_names):
                return False
    return True


def fix_gnd_islands_and_thermals(
    references: list[str] | None = None,
    net_names: list[str] | None = None,
    include_power_pours: bool = True,
    via_diameter_mm: float | None = None,
    via_drill_mm: float | None = None,
    allow_under_parts: bool = False,
    refill_before: bool = True,
    force_refill_before: bool = False,
) -> str:
    """Single-call post-routing cleanup: auto-stitch isolated pour islands (GND & power pours) + tie starved thermals.

    Replaces 10-20 manual `add_vias` + `route_net_segments` + `refill_zones` calls:
    1. Refills zones and runs live DRC to find unconnected pour-backed airwires and `starved_thermal` pads.
    2. For each net with unconnected items, finds its filled pour islands not joined (via / THT pad) to the
       net's main fill and drops a DRC-safe via INSIDE each such island where another layer has the same
       net's main fill. For disconnected pad/track endpoints, searches concentric rings for a DRC-safe via
       site (clearing all foreign pads, tracks, vias, NPTH holes and board edges) plus a short F.Cu tie track.
    3. For each `starved_thermal` pad (e.g. fine-pitch USB-C GND pads A1/B12), adds a short DRC-safe
       F.Cu tie track to the nearest same-net pad (e.g. shield PTH) or same-net via within 3.5 mm.
    4. Commits all ties & vias in 1 atomic undoable commit, refills zones, and reports before/after DRC.

    Stitching vias never overlap ANY SMD pad (no via-in-pad, even same-net) and never land under part
    bodies / courtyards unless `allow_under_parts=True`. Returns immediately (no extra refill/DRC) when
    there is nothing to fix.

    Args:
        references: Optional footprint references to scope `starved_thermal` fixes (e.g. ['J2', 'D4']).
            If omitted, fixes starved thermals across the board.
        net_names: Optional explicit pour net names to stitch (default: all poured nets if `include_power_pours`,
            else ['GND']).
        include_power_pours: When `net_names` is omitted, also stitch split non-GND poured nets (e.g. VBUS, +VSW).
        via_diameter_mm: Optional override for stitching via outer diameter (default: project DRC floor >= 0.6 mm).
        via_drill_mm: Optional override for stitching via drill diameter (default: project DRC floor >= 0.3 mm).
        allow_under_parts: If True, permit stitching vias inside footprint courtyards (via-in-pad still rejected).
        refill_before: Refill zones before the initial DRC (default True). Skipped automatically when target
            copper zones already have filled polygons unless `force_refill_before=True`.
        force_refill_before: If True, always call `board.refill_zones()` before the initial DRC even when
            target zones already have filled polygons.
    """
    import math
    import re
    import subprocess
    import tempfile

    from kipy.board_types import Track
    from kipy.proto.board.board_types_pb2 import PadType, ViaType
    from tools.autoroute import _pt_seg_dist, _seg_seg_clearance_ok
    from tools.design_rules import load_project_rules_dict, run_drc_cached
    from tools.ipc_client import normalize_net_name, resolve_layer, resolve_net
    from tools.placement import _get_board_edge_bbox
    from tools.routing_and_rules import pt_to_obb_dist, seg_to_obb_dist, via_site_exclusion_reason

    t_start = time.perf_counter()
    _, board = connect()
    zones_list: list[Any] = []
    try:
        zones_list = list(board.get_zones())
    except Exception:
        zones_list = []

    # Determine target pour nets BEFORE pre-refill so we can check if target zones are already filled
    poured_nets: set[str] = set()
    for z in zones_list:
        zn = z.net.name if getattr(z, "net", None) and z.net.name else ""
        if zn:
            if include_power_pours or zn.upper() == "GND":
                poured_nets.add(normalize_net_name(zn))
    if net_names:
        target_pour_nets = {normalize_net_name(n) for n in net_names if n and n.strip()}
    else:
        target_pour_nets = poured_nets or {"gnd"}

    target_copper_zones = [
        z for z in zones_list
        if getattr(z, "net", None) and z.net.name and normalize_net_name(z.net.name) in target_pour_nets
    ]

    did_refill_before = False
    skipped_refill_before = False
    isl_map: dict[tuple[str, str], list[dict[str, Any]]] | None = None
    pcb_txt = ""
    drc_before: dict[str, Any] | None = None

    if zones_list and refill_before:
        if force_refill_before:
            try:
                board.refill_zones()
                did_refill_before = True
            except Exception:
                pass
        elif target_copper_zones and all(_zone_obj_has_fill(z) for z in target_copper_zones):
            skipped_refill_before = True
        elif not target_copper_zones:
            skipped_refill_before = True
        else:
            # Inspect one board snapshot to see if target copper zones already carry filled polygons
            with temp_board_snapshot(board) as snap0:
                try:
                    pcb_txt = snap0.read_text(encoding="utf-8", errors="replace")
                except Exception:
                    pcb_txt = ""
                try:
                    isl_map = extract_zone_islands(pcb_txt) if pcb_txt else {}
                except Exception:
                    isl_map = {}
                if _target_zones_filled_in_islands(target_copper_zones, isl_map, board, normalize_net_name):
                    skipped_refill_before = True
                    drc_before = run_drc_cached(snap0, timeout=45)
                else:
                    pcb_txt = ""
                    isl_map = None
            if not skipped_refill_before:
                try:
                    board.refill_zones()
                    did_refill_before = True
                except Exception:
                    pass

    edge_bb = _get_board_edge_bbox(board)
    proj_rules = load_project_rules_dict(board).get("rules", {})
    eff_clr = max(float(proj_rules.get("min_clearance_mm", 0.2)), 0.15)
    eff_hole_clr = max(float(proj_rules.get("min_hole_clearance_mm", 0.25)), eff_clr)
    eff_drill = max(float(via_drill_mm) if via_drill_mm else 0.3, float(proj_rules.get("min_via_drill_mm", 0.3)))
    eff_dia = max(float(via_diameter_mm) if via_diameter_mm else 0.6, float(proj_rules.get("min_via_diameter_mm", 0.6)), eff_drill + 0.25)
    v_rad = eff_dia * 0.5
    v_drill_r = eff_drill * 0.5
    tie_w = max(0.25, float(proj_rules.get("min_track_width_mm", 0.2)))
    tie_hw = tie_w * 0.5

    def _run_drc_json() -> dict[str, Any]:
        with temp_board_snapshot(board) as snap:
            return run_drc_cached(snap, timeout=45)

    # One snapshot serves both the initial DRC and the keepout/courtyard parse (reused if already read above)
    if drc_before is None:
        with temp_board_snapshot(board) as snap0:
            try:
                pcb_txt = snap0.read_text(encoding="utf-8", errors="replace")
            except Exception:
                pcb_txt = ""
            drc_before = run_drc_cached(snap0, timeout=45)
    drc_before = drc_before or {}
    unconn_before = drc_before.get("unconnected_items") or []
    starved_before = [v for v in (drc_before.get("violations") or []) if v.get("type") == "starved_thermal"]
    ref_filter = {r.strip().lower() for r in (references or []) if r and r.strip()}

    def _has_work() -> bool:
        for u in unconn_before:
            for it in u.get("items") or []:
                desc = str(it.get("description", ""))
                if "[" in desc and "]" in desc:
                    if normalize_net_name(desc.split("[")[-1].split("]")[0].strip()) in target_pour_nets:
                        return True
        for sv in starved_before:
            for it in sv.get("items") or []:
                m_ = re.search(r"Pad\s+(\S+)\s+\[([^\]]+)\]\s+of\s+(\S+)", str(it.get("description", "")))
                if m_ and (not ref_filter or m_.group(3).strip().lower() in ref_filter):
                    return True
        return False

    if not _has_work():
        return json.dumps(
            {
                "status": "no_op",
                "note": "No disconnected pour islands or starved thermals on target nets; nothing to fix.",
                "vias_added": 0,
                "ties_added": 0,
                "refill_before_performed": did_refill_before,
                "refill_before_skipped_already_filled": skipped_refill_before,
                "refill_after_performed": False,
                "unconnected_before": len(unconn_before),
                "unconnected_after": len(unconn_before),
                "starved_thermal_before": len(starved_before),
                "starved_thermal_after": len(starved_before),
                "elapsed_s": round(time.perf_counter() - t_start, 2),
                "undoable": False,
            },
            separators=(",", ":"),
        )

    fcu_id = resolve_layer(board, "F.Cu")
    bcu_id = resolve_layer(board, "B.Cu")
    # Snapshot all board copper obstacles for DRC-safe via & tie-track checks (exact rotated pad OBBs + bbox pre-filters)
    all_pads: list[tuple[str, str, str, float, float, float, float, float, float, bool]] = []
    all_pad_radii: list[float] = []
    tht_joints: list[tuple[str, float, float, float]] = []
    all_pad_layers: list[set[int]] = []
    footprints = list(board.get_footprints())
    for fp in footprints:
        if not fp.definition:
            continue
        fref = fp.reference_field.text.value if fp.reference_field else ""
        fp_deg = float(fp.orientation.degrees) if hasattr(fp.orientation, "degrees") else float(fp.orientation)
        fp_lyr_id = int(getattr(fp, "layer", fcu_id))
        for p in fp.definition.pads:
            pn = normalize_net_name(p.net.name) if p.net and p.net.name else ""
            px, py = to_mm(p.position.x), to_mm(p.position.y)
            try:
                sz = p.padstack.copper_layers[0].size
                hx, hy = to_mm(sz.x) * 0.5, to_mm(sz.y) * 0.5
            except Exception:
                hx, hy = 0.5, 0.5
            dr = 0.0
            try:
                dsz = p.padstack.drill.diameter
                dr = max(to_mm(dsz.x), to_mm(dsz.y)) * 0.5
            except Exception:
                pass
            p_ori = getattr(p, "orientation", None)
            p_deg = float(p_ori.degrees) if (p_ori is not None and hasattr(p_ori, "degrees")) else fp_deg
            is_npth = (not pn) and dr > 0.05
            is_th = (dr > 0.05) or ("TH" in str(getattr(p, "pad_type", "")).upper())
            eff_hx, eff_hy = max(hx, dr), max(hy, dr)
            all_pads.append((pn, fref, str(p.number), px, py, eff_hx, eff_hy, dr, p_deg, is_npth))
            all_pad_radii.append(math.hypot(eff_hx, eff_hy))
            all_pad_layers.append({fcu_id, bcu_id} if is_th else {fp_lyr_id})
            if pn and (p.pad_type == PadType.PT_PTH or dr > 0.05):
                tht_joints.append((pn, px, py, max(hx, hy, dr)))
    all_tracks: list[tuple[str, int, float, float, float, float, float]] = []
    all_track_bboxes: list[tuple[float, float, float, float]] = []

    def _add_track_obs(tn_: str, lid_: int, sx_: float, sy_: float, ex_: float, ey_: float, hw_: float) -> None:
        all_tracks.append((tn_, lid_, sx_, sy_, ex_, ey_, hw_))
        all_track_bboxes.append(
            (min(sx_, ex_) - hw_, min(sy_, ey_) - hw_, max(sx_, ex_) + hw_, max(sy_, ey_) + hw_)
        )

    for tr in board.get_tracks():
        if not isinstance(tr, Track):
            continue
        tn = normalize_net_name(tr.net.name) if tr.net and tr.net.name else ""
        _add_track_obs(
            tn,
            int(tr.layer),
            to_mm(tr.start.x),
            to_mm(tr.start.y),
            to_mm(tr.end.x),
            to_mm(tr.end.y),
            to_mm(tr.width) * 0.5,
        )

    all_vias: list[tuple[str, float, float, float]] = []
    for v in board.get_vias():
        vn = normalize_net_name(v.net.name) if v.net and v.net.name else ""
        all_vias.append((vn, to_mm(v.position.x), to_mm(v.position.y), to_mm(v.diameter) * 0.5))

    from tools.codesign import _point_in_poly
    # Extract board/footprint keepout polygons so fix_gnd_islands_and_thermals never drops vias inside keepouts
    ko_polys: list[tuple[tuple[float, float, float, float], list[tuple[float, float]]]] = []
    try:
        xy_re_ko = re.compile(r"\(xy\s+([-\d.]+)\s+([-\d.]+)\)")
        idx_k = 0
        while True:
            pos_k = pcb_txt.find("(zone", idx_k)
            if pos_k < 0:
                break
            d_k = 0
            end_k = pos_k
            for kk in range(pos_k, len(pcb_txt)):
                ch = pcb_txt[kk]
                if ch == "(":
                    d_k += 1
                elif ch == ")":
                    d_k -= 1
                    if d_k == 0:
                        end_k = kk + 1
                        break
            blk_k = pcb_txt[pos_k:end_k]
            idx_k = end_k
            if "(keepout" in blk_k and (
                "(vias not_allowed)" in blk_k
                or "(copperpour not_allowed)" in blk_k
                or "(tracks not_allowed)" in blk_k
            ):
                ps_k = blk_k.find("(polygon")
                if ps_k >= 0:
                    pts_k = [(float(mx), float(my)) for mx, my in xy_re_ko.findall(blk_k[ps_k:])]
                    if len(pts_k) >= 3:
                        xs_k = [q[0] for q in pts_k]
                        ys_k = [q[1] for q in pts_k]
                        ko_polys.append(((min(xs_k), min(ys_k), max(xs_k), max(ys_k)), pts_k))
    except Exception:
        pass

    edge_safe_margin = max(0.85, float(proj_rules.get("min_copper_edge_clearance_mm", 0.5)) + v_rad + 0.15)
    excl_smd_pads, excl_courtyards = collect_via_exclusions(footprints, pcb_txt)
    rejected_counts: dict[str, int] = {"via_in_pad": 0, "under_part": 0}

    def _inside_board(x: float, y: float, margin: float | None = None) -> bool:
        if edge_bb is None:
            return True
        m = edge_safe_margin if margin is None else margin
        return (edge_bb[0] + m <= x <= edge_bb[2] - m) and (edge_bb[1] + m <= y <= edge_bb[3] - m)

    def _via_ok(
        x: float,
        y: float,
        net_norm: str,
        allow_under: bool | None = None,
        min_same_via_sep: float | None = None,
    ) -> bool:
        if not _inside_board(x, y):
            return False
        eff_allow_under = allow_under_parts if allow_under is None else allow_under
        reason = via_site_exclusion_reason(
            x, y, v_rad, eff_clr, excl_smd_pads, excl_courtyards, allow_under_parts=eff_allow_under
        )
        if reason:
            kind = reason.split(":", 1)[0]
            rejected_counts[kind] = rejected_counts.get(kind, 0) + 1
            return False
        for (kx0, ky0, kx1, ky1), kpts in ko_polys:
            if (kx0 - v_rad - 0.25) <= x <= (kx1 + v_rad + 0.25) and (ky0 - v_rad - 0.25) <= y <= (ky1 + v_rad + 0.25):
                if _point_in_poly(x, y, kpts):
                    return False
                for a, b in zip(kpts, kpts[1:] + kpts[:1]):
                    if _pt_seg_dist(x, y, a[0], a[1], b[0], b[1]) < v_rad + 0.25:
                        return False
        via_pad_margin = v_rad + max(eff_clr, eff_hole_clr) + 0.08
        for idx_p, (pn, _r, _pnum, opx, opy, ohx, ohy, odr, odeg, is_npth) in enumerate(all_pads):
            reach = all_pad_radii[idx_p] + via_pad_margin
            if abs(x - opx) > reach or abs(y - opy) > reach:
                continue
            if is_npth:
                if math.hypot(x - opx, y - opy) < (odr + v_rad + eff_hole_clr + 0.06):
                    return False
            else:
                # Never drop a via on top of ANY PTH drill hole (even same-net!)
                if odr > 0.05 and math.hypot(x - opx, y - opy) < (odr + v_drill_r + eff_hole_clr + 0.05):
                    return False
                if pn != net_norm and (pt_to_obb_dist(x, y, opx, opy, ohx, ohy, odeg) - v_rad) < (eff_clr + 0.06):
                    return False
        same_sep = max(eff_dia + 0.4, 2.0) if min_same_via_sep is None else float(min_same_via_sep)
        via_other_margin = v_rad + eff_clr + 0.06
        for vn, ovx, ovy, ovr in all_vias:
            lim = same_sep if vn == net_norm else (ovr + via_other_margin)
            if abs(x - ovx) >= lim or abs(y - ovy) >= lim:
                continue
            if math.hypot(x - ovx, y - ovy) < lim:
                return False
        trk_margin = v_rad + eff_clr + 0.06
        for idx_t, (tn, _lid, sx, sy, ex, ey, hw) in enumerate(all_tracks):
            if tn == net_norm:
                continue
            tx0, ty0, tx1, ty1 = all_track_bboxes[idx_t]
            if x < tx0 - trk_margin or x > tx1 + trk_margin or y < ty0 - trk_margin or y > ty1 + trk_margin:
                continue
            if _pt_seg_dist(x, y, sx, sy, ex, ey) < (hw + trk_margin):
                return False
        return True

    tie_edge_margin = max(0.5, float(proj_rules.get("min_copper_edge_clearance_mm", 0.5)) + tie_hw + 0.05)

    def _edge_clear_dist(px_: float, py_: float) -> float:
        if edge_bb is None:
            return 999.0
        return min(px_ - edge_bb[0], edge_bb[2] - px_, py_ - edge_bb[1], edge_bb[3] - py_)

    def _tie_track_ok(
        p1: tuple[float, float],
        p2: tuple[float, float],
        net_norm: str,
        layer_id: int,
        p1_is_existing_pad: bool = False,
        track_w: float | None = None,
    ) -> bool:
        eff_tw = tie_w if track_w is None else float(track_w)
        eff_thw = eff_tw * 0.5
        eff_edge_m = max(0.5, float(proj_rules.get("min_copper_edge_clearance_mm", 0.5)) + eff_thw + 0.05)
        if not _inside_board(p2[0], p2[1], eff_edge_m):
            return False
        if p1_is_existing_pad:
            if not _inside_board(p1[0], p1[1], 0.05):
                return False
            d1 = _edge_clear_dist(p1[0], p1[1])
            d2 = _edge_clear_dist(p2[0], p2[1])
            if d1 < eff_edge_m and d2 < d1:
                return False
        elif not _inside_board(p1[0], p1[1], eff_edge_m):
            return False
        mx, my = 0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])
        seg_x0, seg_x1 = min(p1[0], p2[0]) - eff_thw - 0.05, max(p1[0], p2[0]) + eff_thw + 0.05
        seg_y0, seg_y1 = min(p1[1], p2[1]) - eff_thw - 0.05, max(p1[1], p2[1]) + eff_thw + 0.05
        for (kx0, ky0, kx1, ky1), kpts in ko_polys:
            if seg_x1 < kx0 or seg_x0 > kx1 or seg_y1 < ky0 or seg_y0 > ky1:
                continue
            if _point_in_poly(p1[0], p1[1], kpts) or _point_in_poly(p2[0], p2[1], kpts) or _point_in_poly(mx, my, kpts):
                return False
            for a, b in zip(kpts, kpts[1:] + kpts[:1]):
                if not _seg_seg_clearance_ok(p1, p2, a, b, eff_thw + 0.05):
                    return False
        seg_pad_margin = eff_thw + max(eff_clr, eff_hole_clr) + 0.06
        for idx_p, (pn, _r, _pnum, opx, opy, ohx, ohy, odr, odeg, is_npth) in enumerate(all_pads):
            if not is_npth and (pn == net_norm or layer_id not in all_pad_layers[idx_p]):
                continue
            pr = all_pad_radii[idx_p] + seg_pad_margin
            if opx < seg_x0 - pr or opx > seg_x1 + pr or opy < seg_y0 - pr or opy > seg_y1 + pr:
                continue
            if is_npth:
                if _pt_seg_dist(opx, opy, p1[0], p1[1], p2[0], p2[1]) < (odr + eff_thw + eff_hole_clr + 0.04):
                    return False
            else:
                if (seg_to_obb_dist(p1[0], p1[1], p2[0], p2[1], opx, opy, ohx, ohy, odeg) - eff_thw) < (eff_clr + 0.02):
                    return False
        via_seg_margin = eff_thw + eff_clr + 0.04
        for vn, ovx, ovy, ovr in all_vias:
            if vn == net_norm:
                continue
            vr_lim = ovr + via_seg_margin
            if ovx < seg_x0 - vr_lim or ovx > seg_x1 + vr_lim or ovy < seg_y0 - vr_lim or ovy > seg_y1 + vr_lim:
                continue
            if _pt_seg_dist(ovx, ovy, p1[0], p1[1], p2[0], p2[1]) < vr_lim:
                return False
        trk_seg_margin = eff_thw + eff_clr + 0.04
        for idx_t, (tn, lid, sx, sy, ex, ey, hw) in enumerate(all_tracks):
            if lid != layer_id or tn == net_norm:
                continue
            tx0, ty0, tx1, ty1 = all_track_bboxes[idx_t]
            if seg_x1 < tx0 - trk_seg_margin or seg_x0 > tx1 + trk_seg_margin or seg_y1 < ty0 - trk_seg_margin or seg_y0 > ty1 + trk_seg_margin:
                continue
            if not _seg_seg_clearance_ok(p1, p2, (sx, sy), (ex, ey), hw + trk_seg_margin):
                return False
        return True

    new_items: list[Any] = []
    vias_added_log: list[dict[str, Any]] = []
    ties_added_log: list[dict[str, Any]] = []

    def _mk_via(net_obj, x: float, y: float):
        v = Via()
        v.type = ViaType.VT_THROUGH
        v.position = Vector2.from_xy_mm(x, y)
        v.diameter = from_mm(eff_dia)
        v.drill_diameter = from_mm(eff_drill)
        v.net = net_obj
        return v

    def _mk_track(net_obj, p1: tuple[float, float], p2: tuple[float, float], layer_id: int, width_mm: float | None = None):
        tr = Track()
        tr.start = Vector2.from_xy_mm(p1[0], p1[1])
        tr.end = Vector2.from_xy_mm(p2[0], p2[1])
        tr.width = from_mm(tie_w if width_mm is None else float(width_mm))
        tr.layer = layer_id
        tr.net = net_obj
        return tr

    # --- PART A: Stitch disconnected pour-backed airwires ---
    def _has_existing_tie(net_norm: str, x1: float, y1: float, x2: float, y2: float) -> bool:
        """True if an F.Cu same-net track already ties (x1,y1)<->(x2,y2) or leaves (x1,y1) at nearly the same angle."""
        if math.hypot(x2 - x1, y2 - y1) < 1e-4:
            return False
        ang_cand = math.atan2(y2 - y1, x2 - x1)
        for tn, lid, sx, sy, ex, ey, _hw in all_tracks:
            if lid != fcu_id or tn != net_norm:
                continue
            if (math.hypot(sx - x1, sy - y1) <= 0.15 and math.hypot(ex - x2, ey - y2) <= 0.15) or (
                math.hypot(sx - x2, sy - y2) <= 0.15 and math.hypot(ex - x1, ey - y1) <= 0.15
            ):
                return True
            tlen = math.hypot(ex - sx, ey - sy)
            if tlen < 0.45:
                continue
            if math.hypot(sx - x1, sy - y1) <= 0.15:
                ang_tr = math.atan2(ey - sy, ex - sx)
            elif math.hypot(ex - x1, ey - y1) <= 0.15:
                ang_tr = math.atan2(sy - ey, sx - ex)
            else:
                continue
            if abs(math.atan2(math.sin(ang_cand - ang_tr), math.cos(ang_cand - ang_tr))) < math.radians(25.0):
                return True
        return False

    def _get_isl_map() -> dict[tuple[str, str], list[dict[str, Any]]]:
        nonlocal isl_map
        if isl_map is None:
            if pcb_txt:
                try:
                    isl_map = extract_zone_islands(pcb_txt)
                except Exception:
                    isl_map = {}
            else:
                isl_map = {}
        return isl_map

    stitched_pts: list[tuple[str, float, float]] = []
    stitched_nets: set[str] = set()
    unresolved_log: list[dict[str, Any]] = []
    saw_zone_endpoint = False
    zone_unconn_nets: set[str] = set()
    for u in unconn_before:
        for it in u.get("items") or []:
            desc = str(it.get("description", ""))
            if desc.lower().startswith("zone "):
                # KiCad reports zone outline corners (often on Edge.Cuts or a moat corner) — never drop a via/tie there!
                saw_zone_endpoint = True
                if "[" in desc and "]" in desc:
                    zn_u = normalize_net_name(desc.split("[")[-1].split("]")[0].strip())
                    if zn_u in target_pour_nets:
                        zone_unconn_nets.add(zn_u)
                continue
            pos = it.get("pos") or {}
            if "x" not in pos or "y" not in pos or "[" not in desc or "]" not in desc:
                continue
            net_str = desc.split("[")[-1].split("]")[0].strip()
            nk = normalize_net_name(net_str)
            if nk not in target_pour_nets:
                continue
            px, py = float(pos["x"]), float(pos["y"])
            if any(sn == nk and math.hypot(px - sx, py - sy) < 1.2 for sn, sx, sy in stitched_pts):
                continue
            net_obj = resolve_net(board, net_str)
            if net_obj is None:
                continue

            is_pad_src = desc.lower().startswith("pad ")
            found_site = None
            for rad in (0.0, 0.75, 1.05, 1.4, 1.8, 2.2, 2.8, 3.5, 4.2):
                n_ang = 1 if rad == 0.0 else 16
                for k in range(n_ang):
                    ang = k * (2.0 * math.pi / n_ang)
                    vx = round(px + rad * math.cos(ang), 3)
                    vy = round(py + rad * math.sin(ang), 3)
                    if not _via_ok(vx, vy, nk):
                        continue
                    if rad > 0.05 and not _tie_track_ok((px, py), (vx, vy), nk, fcu_id, p1_is_existing_pad=is_pad_src):
                        continue
                    found_site = (vx, vy, rad)
                    break
                if found_site is not None:
                    break

            if found_site is not None:
                vx, vy, rad = found_site
                new_items.append(_mk_via(net_obj, vx, vy))
                all_vias.append((nk, vx, vy, v_rad))
                vias_added_log.append({"net": net_obj.name, "pos_mm": [vx, vy], "from_mm": [round(px, 2), round(py, 2)]})
                if rad > 0.05:
                    new_items.append(_mk_track(net_obj, (px, py), (vx, vy), fcu_id))
                    _add_track_obs(nk, fcu_id, px, py, vx, vy, tie_hw)
                    ties_added_log.append({"net": net_obj.name, "reason": "island_stitch_tie", "start_mm": [round(px, 2), round(py, 2)], "end_mm": [vx, vy]})
                stitched_pts.append((nk, px, py))
                stitched_nets.add(nk)
                continue

            # Fallback 1: Direct F.Cu tie track to nearest same-net pad/via within 4.5 mm (no new via needed)
            tie_cands: list[tuple[float, float, float]] = []
            for pn, _orf, _opnum, opx, opy, _ohx, _ohy, _odr, _odeg, is_npth in all_pads:
                if is_npth or pn != nk:
                    continue
                d = math.hypot(opx - px, opy - py)
                if 0.2 <= d <= 4.5:
                    tie_cands.append((d, opx, opy))
            for vn, ovx, ovy, _ovr in all_vias:
                if vn != nk:
                    continue
                d = math.hypot(ovx - px, ovy - py)
                if 0.2 <= d <= 4.5:
                    tie_cands.append((d, ovx, ovy))
            tie_cands.sort(key=lambda t: t[0])
            min_tie_w = max(0.15, float(proj_rules.get("min_track_width_mm", 0.2)))
            tie_widths_try = [tie_w] + ([min_tie_w] if min_tie_w < tie_w - 0.005 else [])
            tied_fallback = False
            for cand_tw in tie_widths_try:
                for _d, tx, ty in tie_cands:
                    if _has_existing_tie(nk, px, py, tx, ty):
                        continue
                    if _tie_track_ok((px, py), (tx, ty), nk, fcu_id, p1_is_existing_pad=is_pad_src, track_w=cand_tw):
                        new_items.append(_mk_track(net_obj, (px, py), (tx, ty), fcu_id, width_mm=cand_tw))
                        _add_track_obs(nk, fcu_id, px, py, tx, ty, cand_tw * 0.5)
                        ties_added_log.append({"net": net_obj.name, "reason": "island_direct_tie", "start_mm": [round(px, 2), round(py, 2)], "end_mm": [round(tx, 2), round(ty, 2)]})
                        stitched_pts.append((nk, px, py))
                        stitched_nets.add(nk)
                        tied_fallback = True
                        break
                if tied_fallback:
                    break
            if tied_fallback:
                continue

            # Fallback 2: Allow via inside part courtyard (still strictly enforcing no via-in-pad & keepouts)
            chosen_esc_tw = tie_w
            for cand_tw in tie_widths_try:
                for rad in (0.75, 1.05, 1.4, 1.8, 2.2, 2.8, 3.5):
                    for k in range(16):
                        ang = k * (2.0 * math.pi / 16)
                        vx = round(px + rad * math.cos(ang), 3)
                        vy = round(py + rad * math.sin(ang), 3)
                        if not _via_ok(vx, vy, nk, allow_under=True):
                            continue
                        if not _tie_track_ok((px, py), (vx, vy), nk, fcu_id, p1_is_existing_pad=is_pad_src, track_w=cand_tw):
                            continue
                        found_site = (vx, vy, rad)
                        chosen_esc_tw = cand_tw
                        break
                    if found_site is not None:
                        break
                if found_site is not None:
                    break
            if found_site is None:
                # Fine local 0.25 mm grid search within +-1.5 mm (catches exact interior gaps on encircled fine-pitch pads like D4.2)
                tight_sep = eff_dia + eff_clr + 0.1
                local_pts: list[tuple[float, float, float]] = []
                for gy in range(-6, 7):
                    for gx in range(-6, 7):
                        vx = round(px + gx * 0.25, 3)
                        vy = round(py + gy * 0.25, 3)
                        d_l = math.hypot(vx - px, vy - py)
                        if 0.45 <= d_l <= 1.65:
                            local_pts.append((d_l, vx, vy))
                local_pts.sort(key=lambda t: t[0])
                for cand_tw in tie_widths_try:
                    for d_l, vx, vy in local_pts:
                        if not _via_ok(vx, vy, nk, allow_under=True, min_same_via_sep=tight_sep):
                            continue
                        if not _tie_track_ok((px, py), (vx, vy), nk, fcu_id, p1_is_existing_pad=is_pad_src, track_w=cand_tw):
                            continue
                        found_site = (vx, vy, d_l)
                        chosen_esc_tw = cand_tw
                        break
                    if found_site is not None:
                        break

            if found_site is not None:
                vx, vy, rad = found_site
                new_items.append(_mk_via(net_obj, vx, vy))
                all_vias.append((nk, vx, vy, v_rad))
                vias_added_log.append({"net": net_obj.name, "pos_mm": [vx, vy], "from_mm": [round(px, 2), round(py, 2)], "reason": "courtyard_escape_via"})
                new_items.append(_mk_track(net_obj, (px, py), (vx, vy), fcu_id, width_mm=chosen_esc_tw))
                _add_track_obs(nk, fcu_id, px, py, vx, vy, chosen_esc_tw * 0.5)
                ties_added_log.append({"net": net_obj.name, "reason": "island_stitch_tie", "start_mm": [round(px, 2), round(py, 2)], "end_mm": [vx, vy]})
                stitched_pts.append((nk, px, py))
                stitched_nets.add(nk)
            else:
                unresolved_log.append({"net": net_obj.name, "from_mm": [round(px, 2), round(py, 2)]})

    def _find_polygon_via_site(
        pts: list[tuple[float, float]] | None,
        bbox: list[float] | tuple[float, float, float, float],
        net_norm: str,
        extra_polys_other_layer: list[list[tuple[float, float]]] | None = None,
    ) -> tuple[float, float] | None:
        bx0, by0, bx1, by1 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        if bx1 - bx0 < 2.0 * v_rad or by1 - by0 < 2.0 * v_rad:
            return None
        cx, cy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
        cands: list[tuple[float, float]] = [(round(cx, 3), round(cy, 3))]
        for rad in (0.7, 1.4, 2.2):
            for k in range(12):
                ang = k * (2.0 * math.pi / 12)
                cands.append((round(cx + rad * math.cos(ang), 3), round(cy + rad * math.sin(ang), 3)))
        gx0, gx1 = bx0 + v_rad, bx1 - v_rad
        gy0, gy1 = by0 + v_rad, by1 - v_rad
        area_box = max((gx1 - gx0) * (gy1 - gy0), 1.0)
        step = max(0.75, math.sqrt(area_box / 360.0))
        seen = set(cands)
        n_added = 0
        yy = gy0
        while yy <= gy1 + 1e-6 and n_added < 400:
            xx = gx0
            while xx <= gx1 + 1e-6 and n_added < 400:
                pt = (round(xx, 3), round(yy, 3))
                if pt not in seen:
                    seen.add(pt)
                    cands.append(pt)
                    n_added += 1
                xx += step
            yy += step
        filtered: list[tuple[float, float]] = []
        for vx, vy in cands:
            if not (gx0 <= vx <= gx1 and gy0 <= vy <= gy1):
                continue
            if pts and not _point_in_poly(vx, vy, pts):
                continue
            if extra_polys_other_layer and not any(_point_in_poly(vx, vy, opt) for opt in extra_polys_other_layer if opt):
                continue
            filtered.append((vx, vy))
        for sep_lim in (None, eff_dia + eff_clr + 0.1):
            for allow_u in (False, True):
                for vx, vy in filtered:
                    if _via_ok(vx, vy, net_norm, allow_under=allow_u, min_same_via_sep=sep_lim):
                        return (vx, vy)
        return None

    if saw_zone_endpoint and pcb_txt:
        cur_isl = _get_isl_map()
        min_tie_w = max(0.15, float(proj_rules.get("min_track_width_mm", 0.2)))
        for (znet, _lyr), polys in cur_isl.items():
            nk = normalize_net_name(znet)
            if nk not in target_pour_nets or len(polys) < 2:
                continue
            net_obj = resolve_net(board, znet)
            if net_obj is None:
                continue
            isl_lyr_id = resolve_layer(board, _lyr)
            # Non-largest polygons in filled zones are candidate isolated islands
            ordered = sorted(polys, key=lambda d: d["area_mm2"])
            main_pts = ordered[-1].get("pts") or []
            for isl in ordered[:-1]:
                cx, cy = isl["center_mm"]
                if any(sn == nk and math.hypot(cx - sx, cy - sy) < 2.0 for sn, sx, sy in stitched_pts):
                    continue
                isl_pts = isl.get("pts") or []
                found_isl = _find_polygon_via_site(isl_pts, isl["bbox_mm"], nk)
                if found_isl is not None:
                    vx, vy = found_isl
                    new_items.append(_mk_via(net_obj, vx, vy))
                    all_vias.append((nk, vx, vy, v_rad))
                    vias_added_log.append({"net": net_obj.name, "pos_mm": [vx, vy], "from_mm": [round(cx, 2), round(cy, 2)], "reason": "zone_island_centroid"})
                    stitched_pts.append((nk, cx, cy))
                    stitched_nets.add(nk)
                else:
                    # Tiny sliver (< via diameter): bridge on its own layer to nearest same-net via, pad, or main pour edge
                    src_pts_try: list[tuple[float, float]] = [(cx, cy)]
                    if isl_pts:
                        step_v = max(1, len(isl_pts) // 6)
                        src_pts_try.extend(isl_pts[::step_v][:6])
                    tgt_cands: list[tuple[float, float, float]] = []
                    for vn, ovx, ovy, _ovr in all_vias:
                        if vn == nk:
                            d = math.hypot(ovx - cx, ovy - cy)
                            if d <= 3.0:
                                tgt_cands.append((d, ovx, ovy))
                    for pn, _orf, _opn, opx, opy, _ohx, _ohy, _odr, _odeg, is_npth in all_pads:
                        if not is_npth and pn == nk:
                            d = math.hypot(opx - cx, opy - cy)
                            if d <= 3.0:
                                tgt_cands.append((d, opx, opy))
                    if main_pts:
                        for (ax_m, ay_m), (bx_m, by_m) in zip(main_pts, main_pts[1:] + main_pts[:1]):
                            dx_m, dy_m = bx_m - ax_m, by_m - ay_m
                            l2_m = dx_m * dx_m + dy_m * dy_m
                            t_m = 0.0 if l2_m < 1e-12 else max(0.0, min(1.0, ((cx - ax_m) * dx_m + (cy - ay_m) * dy_m) / l2_m))
                            mx_p, my_p = round(ax_m + t_m * dx_m, 3), round(ay_m + t_m * dy_m, 3)
                            d = math.hypot(mx_p - cx, my_p - cy)
                            if d <= 3.0:
                                tgt_cands.append((d, mx_p, my_p))
                    tgt_cands.sort(key=lambda t: t[0])
                    bridged = False
                    for sx_i, sy_i in src_pts_try:
                        for _d, tx_i, ty_i in tgt_cands:
                            if math.hypot(tx_i - sx_i, ty_i - sy_i) < 0.05:
                                continue
                            if _tie_track_ok((sx_i, sy_i), (tx_i, ty_i), nk, isl_lyr_id, track_w=min_tie_w):
                                new_items.append(_mk_track(net_obj, (sx_i, sy_i), (tx_i, ty_i), isl_lyr_id, width_mm=min_tie_w))
                                _add_track_obs(nk, isl_lyr_id, sx_i, sy_i, tx_i, ty_i, min_tie_w * 0.5)
                                ties_added_log.append({
                                    "net": net_obj.name,
                                    "reason": "zone_sliver_bridge",
                                    "start_mm": [round(sx_i, 2), round(sy_i, 2)],
                                    "end_mm": [round(tx_i, 2), round(ty_i, 2)],
                                })
                                stitched_pts.append((nk, cx, cy))
                                stitched_nets.add(nk)
                                bridged = True
                                break
                        if bridged:
                            break

        # Dual-layer single-polygon disconnected pours (e.g. Zone 'Sheild' [PH+] on F.Cu and B.Cu)
        by_net_layers: dict[str, tuple[str, dict[str, list[dict[str, Any]]]]] = {}
        for (znet, lyr), polys in cur_isl.items():
            nk = normalize_net_name(znet)
            if nk not in (zone_unconn_nets & target_pour_nets) or not polys:
                continue
            if nk not in by_net_layers:
                by_net_layers[nk] = (znet, {})
            by_net_layers[nk][1][lyr] = polys
        for nk, (znet, lyr_polys) in by_net_layers.items():
            if len(lyr_polys) < 2 or nk in stitched_nets:
                continue
            net_obj = resolve_net(board, znet)
            if net_obj is None:
                continue
            # Pick the layer whose largest polygon has the smaller area, and look for overlap with other layers
            layer_largest = {lyr: max(ps, key=lambda d: d["area_mm2"]) for lyr, ps in lyr_polys.items()}
            src_lyr, src_poly = min(layer_largest.items(), key=lambda kv: kv[1]["area_mm2"])
            other_pts_list = [p.get("pts") for lyr, ps in lyr_polys.items() if lyr != src_lyr for p in ps if p.get("pts")]
            other_boxes = [p["bbox_mm"] for lyr, ps in lyr_polys.items() if lyr != src_lyr for p in ps]
            sbx0, sby0, sbx1, sby1 = src_poly["bbox_mm"]
            cx, cy = src_poly["center_mm"]
            scan_bbox: list[float] = [sbx0, sby0, sbx1, sby1]
            for obx0, oby0, obx1, oby1 in other_boxes:
                ix0, iy0, ix1, iy1 = max(sbx0, obx0), max(sby0, oby0), min(sbx1, obx1), min(sby1, oby1)
                if ix1 - ix0 >= 2.0 * v_rad and iy1 - iy0 >= 2.0 * v_rad:
                    scan_bbox = [ix0, iy0, ix1, iy1]
                    break
            found_layer_via = _find_polygon_via_site(
                src_poly.get("pts"),
                scan_bbox,
                nk,
                extra_polys_other_layer=other_pts_list or None,
            )
            if found_layer_via is not None:
                vx, vy = found_layer_via
                new_items.append(_mk_via(net_obj, vx, vy))
                all_vias.append((nk, vx, vy, v_rad))
                vias_added_log.append({"net": net_obj.name, "pos_mm": [vx, vy], "from_mm": [round(cx, 2), round(cy, 2)], "reason": "zone_layer_stitch"})
                stitched_pts.append((nk, vx, vy))
                stitched_nets.add(nk)

    # --- PART B: Tie starved_thermal pads to nearest same-net pad, via, or open F.Cu pour ---
    for sv in starved_before:
        for it in sv.get("items") or []:
            desc = str(it.get("description", ""))
            # e.g. "Pad A1 [GND] of J2 on F.Cu"
            m = re.search(r"Pad\s+(\S+)\s+\[([^\]]+)\]\s+of\s+(\S+)", desc)
            if not m:
                continue
            pnum, net_str, fref = m.group(1), m.group(2).strip(), m.group(3).strip()
            if ref_filter and fref.lower() not in ref_filter:
                continue
            nk = normalize_net_name(net_str)
            net_obj = resolve_net(board, net_str)
            if net_obj is None:
                continue
            src_pad = next((p for p in all_pads if p[1].lower() == fref.lower() and p[2] == pnum), None)
            if src_pad is None:
                continue
            px, py = src_pad[3], src_pad[4]

            # Find nearest same-net pad (different pad) or same-net via within 3.5 mm with clear F.Cu path
            cands: list[tuple[float, float, float]] = []
            for pn, orf, opnum, opx, opy, _ohx, _ohy, _odr, _odeg, is_npth in all_pads:
                if is_npth or pn != nk:
                    continue
                if orf.lower() == fref.lower() and opnum == pnum:
                    continue
                d = math.hypot(opx - px, opy - py)
                if 0.35 <= d <= 3.5:
                    cands.append((d, opx, opy))
            for vn, ovx, ovy, _ovr in all_vias:
                if vn != nk:
                    continue
                d = math.hypot(ovx - px, ovy - py)
                if 0.35 <= d <= 3.5:
                    cands.append((d, ovx, ovy))
            cands.sort(key=lambda t: t[0])

            tied_pad = False
            for _d, tx, ty in cands:
                if _has_existing_tie(nk, px, py, tx, ty):
                    continue
                if _tie_track_ok((px, py), (tx, ty), nk, fcu_id, p1_is_existing_pad=True):
                    new_items.append(_mk_track(net_obj, (px, py), (tx, ty), fcu_id))
                    _add_track_obs(nk, fcu_id, px, py, tx, ty, tie_hw)
                    ties_added_log.append({
                        "net": net_obj.name,
                        "reason": "starved_thermal_tie",
                        "pad": f"{fref}.{pnum}",
                        "start_mm": [round(px, 2), round(py, 2)],
                        "end_mm": [round(tx, 2), round(ty, 2)],
                    })
                    tied_pad = True
                    break
            if not tied_pad:
                for rad in (0.9, 1.3, 1.8, 2.4, 3.0):
                    for k in range(16):
                        ang = k * (2.0 * math.pi / 16)
                        vx = round(px + rad * math.cos(ang), 3)
                        vy = round(py + rad * math.sin(ang), 3)
                        if _has_existing_tie(nk, px, py, vx, vy):
                            continue
                        if _via_ok(vx, vy, nk) and _tie_track_ok((px, py), (vx, vy), nk, fcu_id, p1_is_existing_pad=True):
                            new_items.append(_mk_via(net_obj, vx, vy))
                            new_items.append(_mk_track(net_obj, (px, py), (vx, vy), fcu_id))
                            all_vias.append((nk, vx, vy, v_rad))
                            _add_track_obs(nk, fcu_id, px, py, vx, vy, tie_hw)
                            vias_added_log.append({"net": net_obj.name, "pos_mm": [vx, vy], "from_mm": [round(px, 2), round(py, 2)], "reason": "starved_thermal_via"})
                            ties_added_log.append({
                                "net": net_obj.name,
                                "reason": "starved_thermal_via_tie",
                                "pad": f"{fref}.{pnum}",
                                "start_mm": [round(px, 2), round(py, 2)],
                                "end_mm": [vx, vy],
                            })
                            tied_pad = True
                            break
                    if tied_pad:
                        break
            if not tied_pad:
                # Short F.Cu open-pour spoke (replaces needing a new via when near Edge.Cuts or tight courtyards)
                cur_isl = _get_isl_map()
                fcu_polys = [
                    (p["bbox_mm"], p.get("pts"))
                    for (zn_i, lyr_i), ps_i in cur_isl.items()
                    if normalize_net_name(zn_i) == nk and lyr_i == "F.Cu"
                    for p in ps_i
                ]
                min_tie_w = max(0.15, float(proj_rules.get("min_track_width_mm", 0.2)))
                spoke_widths = [tie_w] + ([min_tie_w] if min_tie_w < tie_w - 0.005 else [])
                spoke_site = None
                fallback_spoke = None
                chosen_spoke_w = tie_w
                for cand_sw in spoke_widths:
                    for rad in (1.5, 1.8, 1.2, 0.9):
                        for k in range(16):
                            ang = k * (2.0 * math.pi / 16)
                            sx = round(px + rad * math.cos(ang), 3)
                            sy = round(py + rad * math.sin(ang), 3)
                            if _has_existing_tie(nk, px, py, sx, sy):
                                continue
                            if not _tie_track_ok((px, py), (sx, sy), nk, fcu_id, p1_is_existing_pad=True, track_w=cand_sw):
                                continue
                            in_fill = False
                            for (bx0, by0, bx1, by1), fpts in fcu_polys:
                                if bx0 <= sx <= bx1 and by0 <= sy <= by1:
                                    if not fpts or _point_in_poly(sx, sy, fpts):
                                        in_fill = True
                                        break
                            if in_fill:
                                spoke_site = (sx, sy)
                                chosen_spoke_w = cand_sw
                                break
                            if fallback_spoke is None:
                                fallback_spoke = (sx, sy)
                                chosen_spoke_w = cand_sw
                        if spoke_site is not None:
                            break
                    if spoke_site is not None:
                        break
                chosen_spoke = spoke_site or fallback_spoke
                if chosen_spoke is not None:
                    sx, sy = chosen_spoke
                    new_items.append(_mk_track(net_obj, (px, py), (sx, sy), fcu_id, width_mm=chosen_spoke_w))
                    _add_track_obs(nk, fcu_id, px, py, sx, sy, chosen_spoke_w * 0.5)
                    ties_added_log.append({
                        "net": net_obj.name,
                        "reason": "starved_thermal_pour_spoke",
                        "pad": f"{fref}.{pnum}",
                        "start_mm": [round(px, 2), round(py, 2)],
                        "end_mm": [sx, sy],
                    })

    refill_after_performed = False
    if new_items:
        with live_commit(board, f"KiCad Pilot: fix {len(vias_added_log)} pour island(s) & {len(ties_added_log)} thermal tie(s)"):
            board.create_items(new_items)
        # Only refill zones once at the end when stitching vias were actually added (vias_added > 0)
        if zones_list and vias_added_log:
            try:
                board.refill_zones()
                refill_after_performed = True
            except Exception:
                pass
        drc_after = _run_drc_json()
    else:
        # Nothing committed -> board unchanged; skip the redundant refill + DRC
        drc_after = drc_before
    unconn_after = drc_after.get("unconnected_items") or []
    starved_after = [v for v in (drc_after.get("violations") or []) if v.get("type") == "starved_thermal"]

    return json.dumps(
        {
            "status": "ok" if new_items else "no_op",
            "vias_added": len(vias_added_log),
            "ties_added": len(ties_added_log),
            "refill_before_performed": did_refill_before,
            "refill_before_skipped_already_filled": skipped_refill_before,
            "refill_after_performed": refill_after_performed,
            "vias": vias_added_log[:20],
            "ties": ties_added_log[:20],
            "unresolved_islands": unresolved_log[:10],
            "rejected_sites": rejected_counts,
            "unconnected_before": len(unconn_before),
            "unconnected_after": len(unconn_after),
            "starved_thermal_before": len(starved_before),
            "starved_thermal_after": len(starved_after),
            "elapsed_s": round(time.perf_counter() - t_start, 2),
            "undoable": bool(new_items),
        },
        separators=(",", ":"),
    )


ZONES_AND_3D_TOOLS = [
    get_board_outline,
    get_zones,
    set_board_outline,
    add_board_cutout,
    add_keepout_zone,
    add_copper_pour,
    refill_zones,
    fix_gnd_islands_and_thermals,
    delete_zones,
    stitch_gnd_vias,
    inspect_3d_models,
    find_missing_3d_models,
    set_3d_model,
]
