"""Phase 2: Origin-Independent [0..100] (u, v) Spatial DSL, Live DRC, and Built-in Multimodal Vision Feedback.

Renders live KiCad 9/10 boards directly from in-memory IPC data with a crisp [0..100] (u, v)
grid overlay and optional DRC hotspots (with optional external `vlm_board_renderer` support),
returning native MCP ImageContent so multimodal agents can literally SEE the board.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

import mcp.types as mtypes
from kipy.board_types import ArcTrack, Track
from kipy.proto.board.board_types_pb2 import PadStackShape as _PbPadStackShape
from kipy.proto.board.board_types_pb2 import PadType as _PbPadType
from kipy.util.units import to_mm
try:
    from mcp.server.mcpserver import Image as MCPImage
except ImportError:
    from mcp.server.fastmcp import Image as MCPImage

from tools.ipc_client import (
    KICAD_CLI,
    connect,
    fp_by_ref,
    fp_to_dict,
    get_board_bounds_mm,
    mm_to_uv,
    normalize_net_name,
    resolve_layer,
    temp_board_snapshot,
    uv_to_mm,
)

VLM_RENDERER_DIR = os.environ.get("VLM_RENDERER_DIR", "").strip()
RENDER_DIR = Path(__file__).resolve().parent.parent / ".renders"


def _ensure_render_dir() -> Path:
    RENDER_DIR.mkdir(parents=True, exist_ok=True)
    return RENDER_DIR


def _compass_zone(u: float, v: float) -> str:
    col = "W" if u < 33.3 else ("E" if u > 66.7 else "")
    row = "N" if v < 33.3 else ("S" if v > 66.7 else "")
    return (row + col) or "C"


def inspect_spatial_map(cols: int = 24, rows: int = 12) -> str:
    """Render a compact, origin-independent [0..100] (u, v) ASCII spatial occupancy map of the live KiCad board.

    Legend: U=IC, J=Connector, Q=Transistor/FET, L=Inductor, D=Diode, C/R=Passives, *=Locked, .=Open space.
    Also reports board size (mm), bounds, and 3x3 compass zone counts (NW..SE).
    """
    _, board = connect()
    min_x, min_y, max_x, max_y = get_board_bounds_mm(board)
    w_mm = max(max_x - min_x, 1e-6)
    h_mm = max(max_y - min_y, 1e-6)

    grid = [["." for _ in range(cols)] for _ in range(rows)]
    zone_counts: dict[str, int] = {z: 0 for z in ("NW", "N", "NE", "W", "C", "E", "SW", "S", "SE")}
    priority = {".": 0, "c": 1, "r": 1, "d": 2, "l": 3, "q": 3, "J": 4, "U": 5, "*": 6}

    fps = board.get_footprints()
    for fp in fps:
        ref = fp.reference_field.text.value if fp.reference_field else ""
        x_mm, y_mm = to_mm(fp.position.x), to_mm(fp.position.y)
        u = 100.0 * (x_mm - min_x) / w_mm
        v = 100.0 * (y_mm - min_y) / h_mm
        if not (0.0 <= u <= 100.0 and 0.0 <= v <= 100.0):
            continue
        zone_counts[_compass_zone(u, v)] += 1
        c = min(cols - 1, max(0, int((u / 100.0) * cols)))
        r = min(rows - 1, max(0, int((v / 100.0) * rows)))
        if fp.locked:
            sym = "*"
        elif ref.startswith("U"):
            sym = "U"
        elif ref.startswith("J") or ref.startswith("P") or ref.startswith("H"):
            sym = "J"
        elif ref.startswith(("Q", "L", "D")):
            sym = ref[0].lower()
        elif ref.startswith("C"):
            sym = "c"
        elif ref.startswith("R"):
            sym = "r"
        else:
            sym = "o"
        if priority.get(sym, 1) >= priority.get(grid[r][c], 0):
            grid[r][c] = sym

    header = "     " + "".join(f"{int((i / max(cols - 1, 1)) * 100):2d}"[0] for i in range(cols))
    lines = [header]
    for r in range(rows):
        v_pct = int((r / max(rows - 1, 1)) * 100)
        lines.append(f"v{v_pct:02d} |" + "".join(grid[r]) + "|")

    return json.dumps(
        {
            "board_name": board.name,
            "board_size_mm": [round(w_mm, 2), round(h_mm, 2)],
            "footprint_count": len(fps),
            "zone_counts": zone_counts,
            "legend": "U=IC, J=Connector, *=Locked, l/q/d=Inductor/FET/Diode, c/r=Cap/Res, .=Empty",
            "ascii_map": "\n".join(lines),
        },
        separators=(",", ":"),
    )


def inspect_region(
    focus_ref: str = "",
    center_uv: list[float] | None = None,
    radius_uv: float = 15.0,
    radius_mm: float | None = None,
    include_pads: bool = False,
    include_zones: bool = True,
    limit: int = 40,
) -> str:
    """Zoom into a region around a footprint OR [u, v] coordinate and list parts, pads/nets, local zones, and close neighbors.

    Args:
        focus_ref: Reference designator to center on (e.g. 'U3', 'U1').
        center_uv: Optional [u, v] in [0..100] coordinates (used if focus_ref is empty).
        radius_uv: Half-width/height of the inspection window in [0..100] units (default 15.0; overridden by radius_mm).
        radius_mm: Optional half-width/height in mm around focus_ref/center (preferred for exact local queries).
        include_pads: Include pad numbers, nets, and exact (x_mm, y_mm) coordinates for each part (default False).
        include_zones: Include overlapping copper pours and keepout zones with bbox_mm (default True).
        limit: Maximum number of parts returned, sorted closest to region center (default 40).
    """
    _, board = connect()
    by_ref = fp_by_ref(board)
    bx0, by0, bx1, by1 = get_board_bounds_mm(board)
    bw, bh = max(bx1 - bx0, 1.0), max(by1 - by0, 1.0)

    if focus_ref:
        fp = by_ref.get(focus_ref)
        if fp is None:
            return json.dumps({"status": "error", "error": f"Footprint '{focus_ref}' not found."})
        cx_mm, cy_mm = to_mm(fp.position.x), to_mm(fp.position.y)
        cu, cv = mm_to_uv(board, cx_mm, cy_mm)
    elif center_uv and len(center_uv) == 2:
        cu, cv = float(center_uv[0]), float(center_uv[1])
        cx_mm, cy_mm = uv_to_mm(board, cu, cv)
    else:
        cu, cv = 50.0, 50.0
        cx_mm, cy_mm = uv_to_mm(board, cu, cv)

    if radius_mm is not None:
        r = max(1.0, float(radius_mm))
        wx0, wy0, wx1, wy1 = cx_mm - r, cy_mm - r, cx_mm + r, cy_mm + r
        u0, v0 = mm_to_uv(board, wx0, wy0)
        u1, v1 = mm_to_uv(board, wx1, wy1)
    else:
        u0, v0 = max(0.0, cu - radius_uv), max(0.0, cv - radius_uv)
        u1, v1 = min(100.0, cu + radius_uv), min(100.0, cv + radius_uv)
        wx0, wy0 = uv_to_mm(board, u0, v0)
        wx1, wy1 = uv_to_mm(board, u1, v1)

    parts_in_view = []
    for fp in board.get_footprints():
        x_mm, y_mm = to_mm(fp.position.x), to_mm(fp.position.y)
        if wx0 <= x_mm <= wx1 and wy0 <= y_mm <= wy1:
            info = fp_to_dict(fp, board, include_pads=include_pads)
            nets = sorted(
                {p.net.name for p in (fp.definition.pads if fp.definition else []) if p.net and p.net.name}
            )
            info["nets"] = nets[:20]
            parts_in_view.append((math.hypot(x_mm - cx_mm, y_mm - cy_mm), info))

    parts_in_view.sort(key=lambda pair: pair[0])
    total_parts = len(parts_in_view)
    cap = max(1, int(limit))
    capped_parts = [info for _, info in parts_in_view[:cap]]

    zones_in_view = []
    if include_zones:
        for z in board.get_zones():
            try:
                bb = board.get_item_bounding_box(z)
                if not bb:
                    continue
                zx0, zy0 = to_mm(bb.pos.x), to_mm(bb.pos.y)
                zx1, zy1 = zx0 + to_mm(bb.size.x), zy0 + to_mm(bb.size.y)
                if not (zx1 < wx0 or zx0 > wx1 or zy1 < wy0 or zy0 > wy1):
                    znet = z.net.name if getattr(z, "net", None) and z.net.name else ""
                    zlyrs = [board.get_layer_name(int(l)) for l in (getattr(z, "layers", []) or [])]
                    zones_in_view.append(
                        {
                            "net": znet or "(keepout)",
                            "layers": zlyrs,
                            "bbox_mm": [round(zx0, 3), round(zy0, 3), round(zx1, 3), round(zy1, 3)],
                        }
                    )
            except Exception:
                pass

    # Check close pairs (< 2.0 mm center distance) for crowding hints
    crowded_pairs = []
    for i in range(len(capped_parts)):
        for j in range(i + 1, len(capped_parts)):
            a, b = capped_parts[i], capped_parts[j]
            d = math.hypot(a["x_mm"] - b["x_mm"], a["y_mm"] - b["y_mm"])
            if d < 2.0:
                crowded_pairs.append({"a": a["reference"], "b": b["reference"], "center_dist_mm": round(d, 2)})

    return json.dumps(
        {
            "center_mm": [round(cx_mm, 3), round(cy_mm, 3)],
            "window_mm": [round(wx0, 3), round(wy0, 3), round(wx1, 3), round(wy1, 3)],
            "center_uv": [round(cu, 2), round(cv, 2)],
            "window_uv": [round(u0, 2), round(v0, 2), round(u1, 2), round(v1, 2)],
            "parts_count": total_parts,
            "truncated": total_parts > cap,
            "parts": capped_parts,
            "zones": zones_in_view[:20],
            "crowded_pairs": crowded_pairs[:20],
        },
        separators=(",", ":"),
    )


def propose_sections() -> str:
    """Partition movable footprints into ordered EE layout sections (power_entry, rf_and_io, core_mcu, drivers_and_analog, misc_passives).

    Inspired by pcb_spatial_dsl.py's section-by-section workflow so complex boards can be organized cleanly.
    """
    _, board = connect()
    sections: dict[str, list[dict[str, Any]]] = {
        "power_entry": [],
        "rf_and_io": [],
        "core_mcu": [],
        "drivers_and_analog": [],
        "misc_passives": [],
    }
    locked_refs = []

    for fp in board.get_footprints():
        ref = fp.reference_field.text.value if fp.reference_field else ""
        val = (fp.value_field.text.value if fp.value_field else "").upper()
        nets = {
            p.net.name.upper()
            for p in (fp.definition.pads if fp.definition else [])
            if p.net and p.net.name
        }
        if fp.locked:
            locked_refs.append(ref)
        entry = {"ref": ref, "value": val, "locked": bool(fp.locked)}

        if any(k in val for k in ("LM2596", "AMS1117", "MCP1700", "LDO", "BUCK", "REG", "TPS", "MP1584", "FUSE", "TVS")) or ref.startswith(("L", "F")):
            sections["power_entry"].append(entry)
        elif any(k in val for k in ("ESP32", "STM32", "NRF", "RP2040", "MCU", "ATMEGA", "WROOM")):
            sections["core_mcu"].append(entry)
        elif ref.startswith(("J", "P", "USB", "SW", "BTN")) or any(k in val for k in ("USB", "UART", "CAN", "ESD", "USBLC", "ANT")):
            sections["rf_and_io"].append(entry)
        elif ref.startswith(("U", "Q", "K")) or any(k in val for k in ("ADS", "ISO", "OPAMP", "LMC", "INA", "SHT", "MOSFET", "DRV")):
            sections["drivers_and_analog"].append(entry)
        else:
            # Classify passives by power/signal net affinity
            if any(k in n for n in nets for k in ("12V", "VIN", "VBUS", "5V")):
                sections["power_entry"].append(entry)
            else:
                sections["misc_passives"].append(entry)

    return json.dumps(
        {
            "locked_anchors": locked_refs,
            "sections": [
                {"order": idx + 1, "name": name, "count": len(items), "parts": items}
                for idx, (name, items) in enumerate(sections.items())
            ],
        },
        separators=(",", ":"),
    )


def _run_drc_raw(pcb_path: Path) -> dict[str, Any]:
    from tools.design_rules import run_drc_cached

    return run_drc_cached(pcb_path)


def _short_drc_item(desc: str, limit: int = 60) -> str:
    """Shorten a KiCad DRC item description, e.g. 'Pad 2 [GND] of C5 on F.Cu' -> 'C5.2 [GND]'."""
    import re as _re

    d = str(desc or "").strip()
    m = _re.match(r"Pad\s+(\S+)\s+\[([^\]]*)\]\s+of\s+(\S+)", d)
    if m:
        return f"{m.group(3)}.{m.group(1)} [{m.group(2)}]"
    d = _re.sub(r"\s+", " ", d)
    return d if len(d) <= limit else d[: limit - 1] + "\u2026"


def _summarize_unconnected(unconnected: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
    import re as _re

    out: list[dict[str, Any]] = []
    for u in unconnected[:cap]:
        items = u.get("items") or []
        net = ""
        for it in items:
            m = _re.search(r"\[([^\]]+)\]", str(it.get("description", "")))
            if m:
                net = m.group(1)
                break
        pos = (items[0].get("pos") if items else None) or {}
        out.append(
            {
                "net": net,
                "items": [_short_drc_item(it.get("description", ""), 48) for it in items[:2]],
                "pos_mm": [round(float(pos.get("x", 0.0)), 2), round(float(pos.get("y", 0.0)), 2)] if pos else None,
            }
        )
    return out


def run_live_drc(select_offending: bool = False, compact: bool = True, max_violations: int = 15) -> str:
    """Run KiCad DRC on a non-destructive snapshot of the live open board (never saves/overwrites your file on disk).

    Args:
        select_offending: If True, highlight offending footprints directly in KiCad's viewport.
        compact: If True (default), return counts by type, the top `max_violations` violations
            (type, severity, pos, short item strings) and a short unconnected list. Pass False for the
            full verbose report (up to 50 sampled violations with descriptions + uv, 200 unconnected).
        max_violations: Number of violations to list in compact mode (default 15).
    """
    _, board = connect()
    with temp_board_snapshot(board) as pcb_path:
        report = _run_drc_raw(pcb_path)
    violations = report.get("violations") or []
    unconnected = report.get("unconnected_items") or []

    by_type: dict[str, int] = {}
    errors_by_type: dict[str, int] = {}
    warnings_by_type: dict[str, int] = {}
    sample_violations = []
    offending_refs: set[str] = set()
    all_refs = fp_by_ref(board)

    # Always sort severity=='error' first, then actionable warnings (silk/dangling/thermal), then noisy lib warnings
    def _viol_rank(v: dict[str, Any]) -> tuple[int, int]:
        sev = v.get("severity", "")
        vt = v.get("type", "")
        if sev == "error":
            return (0, 0)
        if sev == "warning":
            return (1, 1 if vt.startswith("lib_footprint_") else 0)
        return (2, 0)

    sorted_violations = sorted(violations, key=_viol_rank)
    error_count = 0
    warning_count = 0

    for v in sorted_violations:
        vtype = v.get("type", "unknown")
        sev = v.get("severity", "")
        by_type[vtype] = by_type.get(vtype, 0) + 1
        if sev == "error":
            error_count += 1
            errors_by_type[vtype] = errors_by_type.get(vtype, 0) + 1
        elif sev == "warning":
            warning_count += 1
            warnings_by_type[vtype] = warnings_by_type.get(vtype, 0) + 1
        items = v.get("items") or []
        pos_mm = None
        uv = None
        descs = []
        for it in items:
            desc = it.get("description", "")
            descs.append(desc)
            for token in desc.replace(",", " ").replace("(", " ").replace(")", " ").split():
                if token in all_refs:
                    offending_refs.add(token)
            pos = it.get("pos")
            if pos and pos_mm is None:
                pos_mm = [round(float(pos.get("x", 0.0)), 3), round(float(pos.get("y", 0.0)), 3)]
                uv = list(mm_to_uv(board, pos_mm[0], pos_mm[1]))
        # Include all errors up to 50 before sampling warnings (capped at 35 total when warnings only)
        if compact:
            if len(sample_violations) < max(1, int(max_violations)):
                sample_violations.append(
                    {
                        "type": vtype,
                        "severity": sev,
                        "pos_mm": [round(pos_mm[0], 2), round(pos_mm[1], 2)] if pos_mm else None,
                        "items": [_short_drc_item(d) for d in descs[:2]],
                    }
                )
        elif (sev == "error" and len(sample_violations) < 50) or len(sample_violations) < 30:
            sample_violations.append(
                {
                    "type": vtype,
                    "severity": sev,
                    "description": v.get("description", ""),
                    "pos_mm": pos_mm,
                    "uv": uv,
                    "items": descs[:2],
                }
            )

    if select_offending and offending_refs:
        board.clear_selection()
        board.add_to_selection([all_refs[r] for r in sorted(offending_refs) if r in all_refs])

    offending_sorted = sorted(offending_refs)
    payload: dict[str, Any] = {
        "board": board.name,
        "error_count": error_count,
        "warning_count": warning_count,
        "violation_count": len(violations),
        "unconnected_count": len(unconnected),
        "errors_by_type": errors_by_type,
        "warnings_by_type": warnings_by_type,
        "violations_by_type": by_type,
        "offending_footprints": offending_sorted[:30] if compact else offending_sorted,
        "sample_violations": sample_violations,
        "unconnected": _summarize_unconnected(unconnected, 25 if compact else 200),
    }
    if compact:
        payload["compact"] = True
        omitted = len(violations) - len(sample_violations)
        if omitted > 0 or len(unconnected) > 25 or len(offending_sorted) > 30:
            payload["truncated"] = {
                "violations_omitted": max(0, omitted),
                "unconnected_omitted": max(0, len(unconnected) - 25),
                "offending_footprints_omitted": max(0, len(offending_sorted) - 30),
                "hint": "Call run_live_drc(compact=False) for the full list.",
            }
        return json.dumps(payload, separators=(",", ":"))
    return json.dumps(payload, separators=(",", ":"))


def _render_board_png_to_path(out_png: Path, max_size: int = 1280) -> tuple[bool, str]:
    """Render live in-memory PCB directly to `out_png` without saving the board to disk."""
    try:
        _, board = connect()
        used_external = False
        if VLM_RENDERER_DIR and Path(VLM_RENDERER_DIR).is_dir():
            try:
                with temp_board_snapshot(board) as pcb_path:
                    if VLM_RENDERER_DIR not in sys.path:
                        sys.path.insert(0, VLM_RENDERER_DIR)
                    import vlm_board_renderer as vbr

                    vbr.render_routed_board_with_grid(
                        pcb_path,
                        out_png,
                        max_size=max_size,
                        show_grid=True,
                        title=f"{board.name} (Live PCB)",
                    )
                used_external = out_png.exists()
            except Exception:
                used_external = False
        if not used_external:
            _render_live_board_pillow(board, out_png, mode="routed", max_size=max_size)
        return (out_png.exists(), "")
    except Exception as exc:
        return (False, str(exc))


def _sample_arc_points_mm(
    sx: float, sy: float, mx: float, my: float, ex: float, ey: float
) -> list[tuple[float, float]]:
    """Sample a KiCad 3-point arc (start, mid, end) into a smooth polyline in mm."""
    d = 2.0 * (sx * (my - ey) + mx * (ey - sy) + ex * (sy - my))
    if abs(d) < 1e-7:
        return [(sx, sy), (mx, my), (ex, ey)]
    s2 = sx * sx + sy * sy
    m2 = mx * mx + my * my
    e2 = ex * ex + ey * ey
    cx = (s2 * (my - ey) + m2 * (ey - sy) + e2 * (sy - my)) / d
    cy = (s2 * (ex - mx) + m2 * (sx - ex) + e2 * (mx - sx)) / d
    r = math.hypot(sx - cx, sy - cy)
    if r <= 1e-6 or r > 1e5:
        return [(sx, sy), (mx, my), (ex, ey)]

    a_s = math.atan2(sy - cy, sx - cx)
    a_m = math.atan2(my - cy, mx - cx)
    a_e = math.atan2(ey - cy, ex - cx)
    two_pi = 2.0 * math.pi
    ccw_m = (a_m - a_s) % two_pi
    ccw_e = (a_e - a_s) % two_pi
    sweep = ccw_e if ccw_m < ccw_e else -(two_pi - ccw_e)

    n = max(8, min(48, int(math.ceil(abs(sweep) / 0.12))))
    return [
        (cx + r * math.cos(a_s + sweep * i / n), cy + r * math.sin(a_s + sweep * i / n))
        for i in range(n + 1)
    ]


def _extract_polyline_mm(pl: Any) -> list[tuple[float, float]]:
    """Extract (x_mm, y_mm) vertices from a kipy PolyLine or plain sequence of (x, y) tuples."""
    if pl is None:
        return []
    pts: list[tuple[float, float]] = []
    # Plain list/tuple of numeric (x, y) pairs (e.g., synthetic/mock zones)
    if isinstance(pl, (list, tuple)) and pl and isinstance(pl[0], (list, tuple)) and len(pl[0]) >= 2:
        for item in pl:
            pts.append((float(item[0]), float(item[1])))
        return pts
    nodes = getattr(pl, "nodes", pl)
    try:
        for node in nodes:
            if getattr(node, "has_point", False):
                pt = node.point
                pts.append((to_mm(pt.x), to_mm(pt.y)))
            elif getattr(node, "has_arc", False):
                arc = node.arc
                arc_pts = _sample_arc_points_mm(
                    to_mm(arc.start.x),
                    to_mm(arc.start.y),
                    to_mm(arc.mid.x),
                    to_mm(arc.mid.y),
                    to_mm(arc.end.x),
                    to_mm(arc.end.y),
                )
                if pts and arc_pts and math.hypot(pts[-1][0] - arc_pts[0][0], pts[-1][1] - arc_pts[0][1]) < 1e-4:
                    pts.extend(arc_pts[1:])
                else:
                    pts.extend(arc_pts)
            elif hasattr(node, "x") and hasattr(node, "y"):
                pts.append((to_mm(node.x), to_mm(node.y)))
            elif isinstance(node, (list, tuple)) and len(node) >= 2:
                pts.append((float(node[0]), float(node[1])))
    except Exception:
        return pts
    return pts


def _extract_zones_from_sexpr(
    pcb_text: str,
) -> list[tuple[str, str, bool, list[tuple[float, float]], list[list[tuple[float, float]]]]]:
    """Parse real filled copper polygons (or zone outlines if unfilled/keepout) from KiCad `.kicad_pcb` S-expr."""
    out: list[tuple[str, str, bool, list[tuple[float, float]], list[list[tuple[float, float]]]]] = []
    if not pcb_text or "(zone" not in pcb_text:
        return out
    xy_re = re.compile(r"\(xy\s+([-\d.]+)\s+([-\d.]+)\)")

    def _balanced_block(src: str, start: int) -> str:
        depth = 0
        for idx in range(start, len(src)):
            ch = src[idx]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return src[start : idx + 1]
        return src[start:]

    for zm in re.finditer(r"\(zone\b", pcb_text):
        zblk = _balanced_block(pcb_text, zm.start())
        hdr = zblk[:500]
        is_keepout = "(keepout" in zblk[:800]
        nm = re.search(r'\(net_name\s+"([^"]*)"\)', hdr)
        znet = nm.group(1) if nm else ""
        if not znet and not is_keepout:
            # Older KiCad format `(net N "name")` or `(net "name")`
            nm2 = re.search(r'\(net\s+(?:\d+\s+)?"([^"]*)"\)', hdr)
            znet = nm2.group(1) if nm2 else ""

        found_filled = False
        for fpm in re.finditer(r"\(filled_polygon\b", zblk):
            fpblk = _balanced_block(zblk, fpm.start())
            lm = re.search(r'\(layer\s+"([^"]+)"\)', fpblk[:160])
            if not lm:
                continue
            pts = [(float(x), float(y)) for x, y in xy_re.findall(fpblk)]
            if len(pts) >= 3:
                out.append((lm.group(1), znet, is_keepout, pts, []))
                found_filled = True

        if not found_filled:
            pm = re.search(r"\(polygon\b", zblk)
            if pm:
                pblk = _balanced_block(zblk, pm.start())
                pts = [(float(x), float(y)) for x, y in xy_re.findall(pblk)]
                if len(pts) >= 3:
                    lyrs: list[str] = []
                    lm_multi = re.search(r"\(layers\s+([^)]+)\)", hdr)
                    if lm_multi:
                        lyrs = re.findall(r'"([^"]+)"', lm_multi.group(1))
                    if not lyrs:
                        lm_one = re.search(r'\(layer\s+"([^"]+)"\)', hdr)
                        if lm_one:
                            lyrs = [lm_one.group(1)]
                    if not lyrs:
                        lyrs = ["F.Cu"]
                    for lname in lyrs:
                        out.append((lname, znet, is_keepout or not bool(znet), pts, []))
    return out


def _collect_zone_polygons(
    board,
    pcb_text: str | None = None,
) -> tuple[list[tuple[str, str, bool, list[tuple[float, float]], list[list[tuple[float, float]]]]], bool]:
    """Collect real filled copper polygons (or zone outline polygons) and whether a GND zone exists.

    NEVER synthesizes bounding boxes.
    """
    polys: list[tuple[str, str, bool, list[tuple[float, float]], list[list[tuple[float, float]]]]] = []
    outline_fallback: list[tuple[str, str, bool, list[tuple[float, float]], list[list[tuple[float, float]]]]] = []
    has_gnd_zone = False
    zones = []
    try:
        zones = list(board.get_zones())
    except Exception:
        zones = []

    def _lyr_name(lid: Any) -> str:
        if isinstance(lid, str):
            return lid
        try:
            return board.get_layer_name(int(lid))
        except Exception:
            return str(lid)

    for z in zones:
        znet = z.net.name if getattr(z, "net", None) and getattr(z.net, "name", None) else ""
        is_keepout = bool(getattr(z, "is_rule_area", False)) or not bool(znet)
        if znet and normalize_net_name(znet) == "gnd":
            has_gnd_zone = True
        z_layers = [_lyr_name(l) for l in (getattr(z, "layers", None) or [])] or ["F.Cu"]

        got_filled = False
        try:
            fp_attr = getattr(z, "filled_polygons", None)
        except Exception:
            fp_attr = None
        if isinstance(fp_attr, dict) and fp_attr:
            for lid, poly_list in fp_attr.items():
                lname = _lyr_name(lid)
                for pwh in poly_list or []:
                    outer = _extract_polyline_mm(getattr(pwh, "outline", pwh))
                    holes = [_extract_polyline_mm(h) for h in (getattr(pwh, "holes", None) or [])]
                    holes = [h for h in holes if len(h) >= 3]
                    if len(outer) >= 3:
                        polys.append((lname, znet, is_keepout, outer, holes))
                        got_filled = True
        elif isinstance(fp_attr, (list, tuple)) and fp_attr:
            for pwh in fp_attr:
                outer = _extract_polyline_mm(getattr(pwh, "outline", pwh))
                holes = [_extract_polyline_mm(h) for h in (getattr(pwh, "holes", None) or [])]
                holes = [h for h in holes if len(h) >= 3]
                if len(outer) >= 3:
                    for lname in z_layers:
                        polys.append((lname, znet, is_keepout, outer, holes))
                    got_filled = True

        if not got_filled:
            try:
                ol = getattr(z, "outline", None)
            except Exception:
                ol = None
            if ol is not None:
                outer = _extract_polyline_mm(getattr(ol, "outline", ol))
                holes = [_extract_polyline_mm(h) for h in (getattr(ol, "holes", None) or [])]
                holes = [h for h in holes if len(h) >= 3]
                if len(outer) >= 3:
                    for lname in z_layers:
                        outline_fallback.append((lname, znet, is_keepout, outer, holes))

    if not polys and zones:
        text = pcb_text
        if not text:
            try:
                text = board.get_as_string()
            except Exception:
                text = ""
        if text:
            sexpr_polys = _extract_zones_from_sexpr(text)
            if sexpr_polys:
                polys.extend(sexpr_polys)
                for _ln, zn, _ko, _o, _h in sexpr_polys:
                    if zn and normalize_net_name(zn) == "gnd":
                        has_gnd_zone = True

    if not polys and outline_fallback:
        polys.extend(outline_fallback)

    return polys, has_gnd_zone


def _pad_world_deg(p: Any, fp_deg: float) -> float:
    """Resolve pad world rotation in degrees across real KiCad IPC, HeadlessBoard, and mocks."""
    p_ori = getattr(p, "orientation", None)
    if p_ori is not None:
        return float(p_ori.degrees if hasattr(p_ori, "degrees") else p_ori)
    ps = getattr(p, "padstack", None)
    ps_ang = getattr(ps, "angle", None) if ps is not None else None
    if ps_ang is not None:
        val = float(ps_ang.degrees if hasattr(ps_ang, "degrees") else ps_ang)
        proto = getattr(p, "_proto", None)
        if proto is not None and hasattr(proto, "pad_stack") and hasattr(proto.pad_stack, "HasField"):
            try:
                if proto.pad_stack.HasField("angle"):
                    return val
            except Exception:
                pass
        if abs(val) > 1e-6:
            return val
    return fp_deg


def _rotate_local_kicad(cx: float, cy: float, lx: float, ly: float, deg: float) -> tuple[float, float]:
    """Rotate local pad offset (lx, ly) by KiCad CCW angle `deg` around (cx, cy) (+X right, +Y down)."""
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return (cx + lx * c + ly * s, cy - lx * s + ly * c)


def _pad_shape_polygon_mm(
    cx: float, cy: float, hx: float, hy: float, deg: float, shape_kind: str, round_ratio: float = 0.25
) -> list[tuple[float, float]]:
    """Build world-mm polygon for a rotated rectangle, roundrect, or oval pad."""
    local_pts: list[tuple[float, float]] = []
    if shape_kind == "oval":
        if hx >= hy:
            r = hy
            flat = max(0.0, hx - r)
            for i in range(9):
                ang = -math.pi * 0.5 + math.pi * (i / 8.0)
                local_pts.append((flat + r * math.cos(ang), r * math.sin(ang)))
            for i in range(9):
                ang = math.pi * 0.5 + math.pi * (i / 8.0)
                local_pts.append((-flat + r * math.cos(ang), r * math.sin(ang)))
        else:
            r = hx
            flat = max(0.0, hy - r)
            for i in range(9):
                ang = math.pi * (i / 8.0)
                local_pts.append((r * math.cos(ang), flat + r * math.sin(ang)))
            for i in range(9):
                ang = math.pi + math.pi * (i / 8.0)
                local_pts.append((r * math.cos(ang), -flat + r * math.sin(ang)))
    elif shape_kind == "roundrect":
        r = min(hx, hy) * max(0.05, min(0.5, float(round_ratio)))
        corners = [
            (hx - r, -hy + r, -math.pi * 0.5, 0.0),
            (hx - r, hy - r, 0.0, math.pi * 0.5),
            (-hx + r, hy - r, math.pi * 0.5, math.pi),
            (-hx + r, -hy + r, math.pi, 1.5 * math.pi),
        ]
        for ccx, ccy, a0, a1 in corners:
            for i in range(4):
                a = a0 + (a1 - a0) * (i / 3.0)
                local_pts.append((ccx + r * math.cos(a), ccy + r * math.sin(a)))
    else:
        local_pts = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
    return [_rotate_local_kicad(cx, cy, lx, ly, deg) for lx, ly in local_pts]


def _classify_pad_shape(p: Any) -> tuple[str, float]:
    """Return ('circle'|'oval'|'roundrect'|'rect', corner_rounding_ratio) for a kipy/mock pad."""
    try:
        cl = p.padstack.copper_layers[0]
        raw_shape = getattr(cl, "shape", None)
        ratio = float(getattr(cl, "corner_rounding_ratio", 0.25) or 0.25)
    except Exception:
        return ("rect", 0.25)
    if isinstance(raw_shape, str):
        s = raw_shape.strip().lower()
        if "circle" in s:
            return ("circle", ratio)
        if "oval" in s:
            return ("oval", ratio)
        if "roundrect" in s:
            return ("roundrect", ratio)
        return ("rect", ratio)
    if raw_shape == _PbPadStackShape.PSS_CIRCLE:
        return ("circle", ratio)
    if raw_shape == _PbPadStackShape.PSS_OVAL:
        return ("oval", ratio)
    if raw_shape == _PbPadStackShape.PSS_ROUNDRECT:
        return ("roundrect", ratio)
    return ("rect", ratio)


def _pt_obb_dist_local(px: float, py: float, cx: float, cy: float, hx: float, hy: float, deg: float) -> float:
    rad = math.radians(-deg)
    c, s = math.cos(rad), math.sin(rad)
    lx = (px - cx) * c + (py - cy) * s
    ly = -(px - cx) * s + (py - cy) * c
    return math.hypot(max(abs(lx) - hx, 0.0), max(abs(ly) - hy, 0.0))


def _compute_airwires_mm(
    board,
    skip_gnd: bool = False,
) -> list[tuple[str, tuple[float, float], tuple[float, float]]]:
    """Compute lightweight per-net MST airwires between pads not yet linked by tracks/vias."""
    pads_by_net: dict[str, list[tuple[float, float, float, float, float, bool, int]]] = {}
    for fp in board.get_footprints():
        if not fp.definition:
            continue
        fp_lyr = int(getattr(fp, "layer", 0))
        fp_ori = getattr(fp, "orientation", None)
        fp_deg = float(fp_ori.degrees if hasattr(fp_ori, "degrees") else (fp_ori or 0.0))
        for p in fp.definition.pads:
            raw_net = p.net.name if getattr(p, "net", None) and getattr(p.net, "name", None) else ""
            if not raw_net:
                continue
            nk = normalize_net_name(raw_net)
            if not nk or (skip_gnd and nk == "gnd"):
                continue
            px_m, py_m = to_mm(p.position.x), to_mm(p.position.y)
            try:
                sz = p.padstack.copper_layers[0].size
                hx, hy = to_mm(sz.x) * 0.5, to_mm(sz.y) * 0.5
            except Exception:
                hx, hy = 0.4, 0.4
            ptype = getattr(getattr(p, "_proto", None), "type", None)
            is_pth = ptype in (_PbPadType.PT_PTH, _PbPadType.PT_NPTH)
            if not is_pth:
                try:
                    dr = p.padstack.drill.diameter
                    if to_mm(dr.x) > 0.01 or to_mm(dr.y) > 0.01:
                        is_pth = True
                except Exception:
                    pass
            p_deg = _pad_world_deg(p, fp_deg)
            pads_by_net.setdefault(nk, []).append((px_m, py_m, hx, hy, p_deg, is_pth, fp_lyr))

    tracks_by_net: dict[str, list[tuple[float, float, float, float, int, float]]] = {}
    for tr in board.get_tracks():
        raw_net = tr.net.name if getattr(tr, "net", None) and getattr(tr.net, "name", None) else ""
        if not raw_net:
            continue
        nk = normalize_net_name(raw_net)
        if nk not in pads_by_net:
            continue
        tracks_by_net.setdefault(nk, []).append(
            (
                to_mm(tr.start.x),
                to_mm(tr.start.y),
                to_mm(tr.end.x),
                to_mm(tr.end.y),
                int(tr.layer),
                to_mm(tr.width) * 0.5,
            )
        )

    vias_by_net: dict[str, list[tuple[float, float, float]]] = {}
    for v in board.get_vias():
        raw_net = v.net.name if getattr(v, "net", None) and getattr(v.net, "name", None) else ""
        if not raw_net:
            continue
        nk = normalize_net_name(raw_net)
        if nk not in pads_by_net:
            continue
        vias_by_net.setdefault(nk, []).append(
            (to_mm(v.position.x), to_mm(v.position.y), to_mm(v.diameter) * 0.5)
        )

    airwires: list[tuple[str, tuple[float, float], tuple[float, float]]] = []
    tol = 0.15

    for nk, pads in pads_by_net.items():
        n_pads = len(pads)
        if n_pads < 2:
            continue
        trs = tracks_by_net.get(nk, [])
        vias = vias_by_net.get(nk, [])
        n_tr = len(trs)
        n_via = len(vias)
        # DSU nodes: [0..n_pads-1] pads, [n_pads..n_pads+n_tr-1] tracks, [n_pads+n_tr..end] vias
        total_nodes = n_pads + n_tr + n_via
        parent = list(range(total_nodes))

        def _find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        def _union(a: int, b: int) -> None:
            ra, rb = _find(a), _find(b)
            if ra != rb:
                parent[ra] = rb

        # Spatial hash for same-layer track endpoint stitching
        ep_grid: dict[tuple[int, int, int], list[tuple[float, float, int]]] = {}
        cell = 0.25
        for ti, (sx, sy, ex, ey, lyr, hw) in enumerate(trs):
            t_node = n_pads + ti
            for px_e, py_e in ((sx, sy), (ex, ey)):
                gx, gy = int(math.floor(px_e / cell)), int(math.floor(py_e / cell))
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for ox, oy, o_node in ep_grid.get((lyr, gx + dx, gy + dy), ()):
                            if math.hypot(px_e - ox, py_e - oy) <= tol:
                                _union(t_node, o_node)
                ep_grid.setdefault((lyr, gx, gy), []).append((px_e, py_e, t_node))
                # Connect track endpoint to pads on compatible layer
                reach = hw + tol
                for pi, (cx, cy, hx, hy, deg, is_pth, plyr) in enumerate(pads):
                    if not is_pth and plyr != lyr:
                        continue
                    if abs(px_e - cx) > hx + hy + reach or abs(py_e - cy) > hx + hy + reach:
                        continue
                    if _pt_obb_dist_local(px_e, py_e, cx, cy, hx, hy, deg) <= reach:
                        _union(t_node, pi)

        for vi, (vx, vy, vr) in enumerate(vias):
            v_node = n_pads + n_tr + vi
            v_reach = vr + tol
            for ti, (sx, sy, ex, ey, _lyr, hw) in enumerate(trs):
                if math.hypot(vx - sx, vy - sy) <= v_reach + hw or math.hypot(vx - ex, vy - ey) <= v_reach + hw:
                    _union(v_node, n_pads + ti)
            for pi, (cx, cy, hx, hy, deg, _is_pth, _plyr) in enumerate(pads):
                if abs(vx - cx) > hx + hy + v_reach or abs(vy - cy) > hx + hy + v_reach:
                    continue
                if _pt_obb_dist_local(vx, vy, cx, cy, hx, hy, deg) <= v_reach:
                    _union(v_node, pi)

        # Group pads into connected components
        comps_map: dict[int, list[int]] = {}
        for pi in range(n_pads):
            comps_map.setdefault(_find(pi), []).append(pi)
        comps = list(comps_map.values())
        if len(comps) <= 1:
            continue

        # Lightweight Prim's MST across disconnected components
        in_tree = [0]
        remaining = set(range(1, len(comps)))
        # For large nets, limit per-component sample points to keep MST instant
        comp_pts = [
            [(pads[pi][0], pads[pi][1]) for pi in c[:16]]
            for c in comps
        ]
        while remaining:
            best_d2 = float("inf")
            best_ci = -1
            best_pair = ((0.0, 0.0), (0.0, 0.0))
            for ti_c in in_tree:
                pts_a = comp_pts[ti_c]
                for ci in remaining:
                    for pa in pts_a:
                        for pb in comp_pts[ci]:
                            d2 = (pa[0] - pb[0]) ** 2 + (pa[1] - pb[1]) ** 2
                            if d2 < best_d2:
                                best_d2 = d2
                                best_ci = ci
                                best_pair = (pa, pb)
            if best_ci < 0:
                break
            airwires.append((nk, best_pair[0], best_pair[1]))
            in_tree.append(best_ci)
            remaining.remove(best_ci)

    return airwires


def _draw_dashed_line(
    draw,
    p0: tuple[int, int],
    p1: tuple[int, int],
    fill: tuple[int, int, int, int],
    width: int = 1,
    dash: int = 6,
    gap: int = 4,
) -> None:
    x0, y0 = p0
    x1, y1 = p1
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist < 1.0:
        return
    ux, uy = (x1 - x0) / dist, (y1 - y0) / dist
    pos = 0.0
    step = float(dash + gap)
    while pos < dist:
        end = min(pos + dash, dist)
        ax, ay = int(round(x0 + ux * pos)), int(round(y0 + uy * pos))
        bx, by = int(round(x0 + ux * end)), int(round(y0 + uy * end))
        draw.line([(ax, ay), (bx, by)], fill=fill, width=width)
        pos += step


def _nice_mm_step(span_mm: float) -> float:
    for step in (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 25.0, 50.0, 100.0):
        if span_mm / step <= 10.0:
            return step
    return 100.0


def _render_live_board_pillow(
    board,
    out_png: Path,
    mode: str = "routed",
    max_size: int = 1024,
    hotspots: list[dict[str, Any]] | None = None,
    viewport_mm: tuple[float, float, float, float] | None = None,
    show_airwires: bool = True,
    show_net_labels: bool = True,
    pcb_text: str | None = None,
) -> tuple[int, int, float]:
    """Self-contained high-fidelity pure-Pillow board renderer directly from live KiCad IPC objects.

    Supports native zoomed viewports (no blurry post-cropping), real filled copper zone polygons
    with alpha compositing, curved ArcTrack polylines, rotated & shaped pads, MST airwires, and
    zoomed pad net labels.
    """
    from PIL import Image, ImageDraw

    bx0, by0, bx1, by1 = get_board_bounds_mm(board)
    bw = max(bx1 - bx0, 1.0)
    bh = max(by1 - by0, 1.0)

    is_zoomed = viewport_mm is not None
    if viewport_mm is not None:
        vx0, vy0, vx1, vy1 = (
            min(float(viewport_mm[0]), float(viewport_mm[2])),
            min(float(viewport_mm[1]), float(viewport_mm[3])),
            max(float(viewport_mm[0]), float(viewport_mm[2])),
            max(float(viewport_mm[1]), float(viewport_mm[3])),
        )
    else:
        vx0, vy0, vx1, vy1 = bx0, by0, bx1, by1

    vw = max(vx1 - vx0, 1.0)
    vh = max(vy1 - vy0, 1.0)
    margin = 48
    scale = min((max_size - 2 * margin) / vw, (max_size - 2 * margin) / vh)
    content_w = max(64, int(round(vw * scale)))
    content_h = max(64, int(round(vh * scale)))
    img_w = content_w + 2 * margin
    img_h = content_h + 2 * margin

    def cpx(x_mm: float, y_mm: float) -> tuple[int, int]:
        return (int(round((x_mm - vx0) * scale)), int(round((y_mm - vy0) * scale)))

    # Draw board interior onto a clipped RGBA canvas so nothing ever bleeds onto ruler margins
    canvas = Image.new("RGBA", (content_w, content_h), (11, 17, 30, 255))
    draw = ImageDraw.Draw(canvas, "RGBA")

    # Board substrate & Edge.Cuts border
    b0p = cpx(bx0, by0)
    b1p = cpx(bx1, by1)
    draw.rectangle([b0p[0], b0p[1], b1p[0], b1p[1]], fill=(17, 34, 29, 255), outline=(182, 245, 222, 255), width=2)

    # Interior grid lines
    if is_zoomed:
        step = _nice_mm_step(max(vw, vh))
        gx_mm = math.ceil(vx0 / step) * step
        while gx_mm <= vx1 + 1e-6:
            gx = cpx(gx_mm, vy0)[0]
            draw.line([(gx, 0), (gx, content_h)], fill=(180, 210, 225, 36), width=1)
            gx_mm += step
        gy_mm = math.ceil(vy0 / step) * step
        while gy_mm <= vy1 + 1e-6:
            gy = cpx(vx0, gy_mm)[1]
            draw.line([(0, gy), (content_w, gy)], fill=(180, 210, 225, 36), width=1)
            gy_mm += step
    else:
        for tick in range(0, 101, 10):
            gx = int(round(content_w * (tick / 100.0)))
            gy = int(round(content_h * (tick / 100.0)))
            col = (180, 210, 225, 45) if tick % 20 == 0 else (180, 210, 225, 22)
            draw.line([(gx, 0), (gx, content_h)], fill=col, width=1)
            draw.line([(0, gy), (content_w, gy)], fill=col, width=1)

    mode_l = mode.strip().lower()
    zone_polys, has_gnd_zone = _collect_zone_polygons(board, pcb_text=pcb_text)

    # Real filled copper zone polygons (alpha-blended per-zone RGBA overlays, bottom-to-top)
    if mode_l != "floorplan" and zone_polys:
        def _zone_prio(item: tuple[str, str, bool, Any, Any]) -> int:
            lname, _zn, is_ko, _o, _h = item
            if is_ko:
                return 3
            if lname == "B.Cu":
                return 0
            if lname == "F.Cu":
                return 2
            return 1

        for lname, _znet, is_ko, outer, holes in sorted(zone_polys, key=_zone_prio):
            xs = [pt[0] for pt in outer]
            ys = [pt[1] for pt in outer]
            if max(xs) < vx0 or min(xs) > vx1 or max(ys) < vy0 or min(ys) > vy1:
                continue
            outer_px = [cpx(x, y) for x, y in outer]
            if len(outer_px) < 3:
                continue
            if is_ko:
                z_fill, z_out = (239, 68, 68, 34), (239, 68, 68, 130)
            elif lname == "F.Cu":
                z_fill, z_out = (232, 74, 95, 52), (232, 74, 95, 130)
            elif lname == "B.Cu":
                z_fill, z_out = (66, 153, 225, 48), (66, 153, 225, 115)
            else:
                z_fill, z_out = (246, 173, 85, 42), (246, 173, 85, 105)

            z_overlay = Image.new("RGBA", (content_w, content_h), (0, 0, 0, 0))
            z_draw = ImageDraw.Draw(z_overlay, "RGBA")
            z_draw.polygon(outer_px, fill=z_fill, outline=z_out)
            for hole in holes:
                hole_px = [cpx(x, y) for x, y in hole]
                if len(hole_px) >= 3:
                    z_draw.polygon(hole_px, fill=(0, 0, 0, 0), outline=z_out)
            canvas = Image.alpha_composite(canvas, z_overlay)
        draw = ImageDraw.Draw(canvas, "RGBA")

    # Copper tracks (straight Track + curved ArcTrack) & vias (in routed mode)
    if mode_l != "floorplan":
        f_cu = resolve_layer(board, "F.Cu")
        b_cu = resolve_layer(board, "B.Cu")
        all_tracks = list(board.get_tracks())
        all_tracks.sort(key=lambda t: 2 if int(t.layer) == f_cu else (0 if int(t.layer) == b_cu else 1))
        for tr in all_tracks:
            is_arc = isinstance(tr, ArcTrack) or (hasattr(tr, "mid") and getattr(tr, "mid", None) is not None)
            if not is_arc and not isinstance(tr, Track) and not (hasattr(tr, "start") and hasattr(tr, "end")):
                continue
            lyr = int(tr.layer)
            col = (232, 74, 95, 225) if lyr == f_cu else ((66, 153, 225, 210) if lyr == b_cu else (246, 173, 85, 200))
            w_px = max(1, int(round(to_mm(tr.width) * scale)))
            sx, sy = to_mm(tr.start.x), to_mm(tr.start.y)
            ex, ey = to_mm(tr.end.x), to_mm(tr.end.y)
            if is_arc:
                mx, my = to_mm(tr.mid.x), to_mm(tr.mid.y)
                arc_mm = _sample_arc_points_mm(sx, sy, mx, my, ex, ey)
                pts_px = [cpx(ax, ay) for ax, ay in arc_mm]
                if len(pts_px) >= 2:
                    draw.line(pts_px, fill=col, width=w_px, joint="curve")
                    if w_px >= 3:
                        r_cap = w_px // 2
                        for cap_pt in (pts_px[0], pts_px[-1]):
                            draw.ellipse([cap_pt[0] - r_cap, cap_pt[1] - r_cap, cap_pt[0] + r_cap, cap_pt[1] + r_cap], fill=col)
            else:
                p0, p1 = cpx(sx, sy), cpx(ex, ey)
                draw.line([p0, p1], fill=col, width=w_px)
                if w_px >= 3:
                    r_cap = w_px // 2
                    for cap_pt in (p0, p1):
                        draw.ellipse([cap_pt[0] - r_cap, cap_pt[1] - r_cap, cap_pt[0] + r_cap, cap_pt[1] + r_cap], fill=col)

        for v in board.get_vias():
            vx_m, vy_m = to_mm(v.position.x), to_mm(v.position.y)
            if vx_m < vx0 - 2.0 or vx_m > vx1 + 2.0 or vy_m < vy0 - 2.0 or vy_m > vy1 + 2.0:
                continue
            vx, vy = cpx(vx_m, vy_m)
            vr = max(2, int(round(to_mm(v.diameter) * 0.5 * scale)))
            dr = max(1, int(round(to_mm(v.drill_diameter) * 0.5 * scale)))
            draw.ellipse([vx - vr, vy - vr, vx + vr, vy + vr], fill=(226, 232, 240, 240))
            draw.ellipse([vx - dr, vy - dr, vx + dr, vy + dr], fill=(10, 15, 24, 255))

    # Footprints, rotated & shaped pads, reference labels, and zoomed pad net labels
    pad_labels_to_draw: list[tuple[int, int, str]] = []
    for fp in board.get_footprints():
        ref = fp.reference_field.text.value if fp.reference_field else ""
        fp_ori = getattr(fp, "orientation", None)
        fp_deg = float(fp_ori.degrees if hasattr(fp_ori, "degrees") else (fp_ori or 0.0))
        bb = board.get_item_bounding_box(fp)
        if bb:
            fx0, fy0 = to_mm(bb.pos.x), to_mm(bb.pos.y)
            fx1, fy1 = fx0 + to_mm(bb.size.x), fy0 + to_mm(bb.size.y)
            if not (fx1 < vx0 or fx0 > vx1 or fy1 < vy0 or fy0 > vy1):
                p0, p1 = cpx(fx0, fy0), cpx(fx1, fy1)
                if ref.startswith(("U", "PS", "IC")):
                    fill_c, out_c = (56, 224, 255, 34), (56, 224, 255, 195)
                elif ref.startswith(("J", "P", "H", "SW")):
                    fill_c, out_c = (245, 158, 11, 38), (251, 191, 36, 200)
                else:
                    fill_c, out_c = (148, 163, 184, 28), (148, 163, 184, 155)
                draw.rectangle([p0[0], p0[1], p1[0], p1[1]], fill=fill_c, outline=out_c, width=1)

        if fp.definition:
            for p in fp.definition.pads:
                pmx, pmy = to_mm(p.position.x), to_mm(p.position.y)
                if pmx < vx0 - 5.0 or pmx > vx1 + 5.0 or pmy < vy0 - 5.0 or pmy > vy1 + 5.0:
                    continue
                cx, cy = cpx(pmx, pmy)
                try:
                    sz = p.padstack.copper_layers[0].size
                    hx_mm = max(to_mm(sz.x) * 0.5, 0.05)
                    hy_mm = max(to_mm(sz.y) * 0.5, 0.05)
                except Exception:
                    hx_mm, hy_mm = 0.35, 0.35

                shape_kind, round_ratio = _classify_pad_shape(p)
                p_deg = _pad_world_deg(p, fp_deg)
                pad_fill = (246, 224, 94, 225)
                pad_out = (254, 240, 138, 245)

                if shape_kind == "circle":
                    rx = max(2, int(round(hx_mm * scale)))
                    ry = max(2, int(round(hy_mm * scale)))
                    draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=pad_fill, outline=pad_out)
                else:
                    poly_mm = _pad_shape_polygon_mm(pmx, pmy, hx_mm, hy_mm, p_deg, shape_kind, round_ratio)
                    poly_px = [cpx(x, y) for x, y in poly_mm]
                    # Guarantee minimum visible size when zoomed far out
                    if max(hx_mm, hy_mm) * scale < 1.5:
                        draw.rectangle([cx - 2, cy - 2, cx + 2, cy + 2], fill=pad_fill)
                    else:
                        draw.polygon(poly_px, fill=pad_fill, outline=pad_out)

                # Draw drill hole on PTH/NPTH pads
                try:
                    dr = p.padstack.drill.diameter
                    drx = to_mm(dr.x) * 0.5
                    dry = to_mm(dr.y) * 0.5
                    if drx > 0.02 or dry > 0.02:
                        dr_px = max(1, int(round(drx * scale)))
                        dy_px = max(1, int(round(dry * scale)))
                        draw.ellipse([cx - dr_px, cy - dy_px, cx + dr_px, cy + dy_px], fill=(10, 15, 24, 255))
                except Exception:
                    pass

                if show_net_labels and scale >= 12.0:
                    pnet = p.net.name if getattr(p, "net", None) and getattr(p.net, "name", None) else ""
                    if pnet and vx0 <= pmx <= vx1 and vy0 <= pmy <= vy1:
                        lbl = pnet.lstrip("/") if len(pnet) > 6 and pnet.startswith("/") else pnet
                        if len(lbl) > 10:
                            lbl = lbl[:9] + "…"
                        pad_labels_to_draw.append((cx, cy, lbl))

        if ref:
            fpx_m, fpy_m = to_mm(fp.position.x), to_mm(fp.position.y)
            if vx0 <= fpx_m <= vx1 and vy0 <= fpy_m <= vy1:
                lx, ly = cpx(fpx_m, fpy_m)
                draw.text((lx - 8, ly - 5), ref, fill=(241, 245, 249, 240))

    # MST airwires (routed mode, skipping GND if a GND zone exists)
    if show_airwires and mode_l != "floorplan":
        try:
            airwires = _compute_airwires_mm(board, skip_gnd=has_gnd_zone)
            for _nk, pa, pb in airwires:
                if (
                    max(pa[0], pb[0]) < vx0
                    or min(pa[0], pb[0]) > vx1
                    or max(pa[1], pb[1]) < vy0
                    or min(pa[1], pb[1]) > vy1
                ):
                    continue
                _draw_dashed_line(
                    draw,
                    cpx(pa[0], pa[1]),
                    cpx(pb[0], pb[1]),
                    fill=(253, 224, 71, 220),
                    width=1,
                    dash=6,
                    gap=4,
                )
        except Exception:
            pass

    # Zoomed net labels drawn on top with compact backing pills for instant VLM legibility
    if pad_labels_to_draw:
        for cx, cy, lbl in pad_labels_to_draw:
            lw = len(lbl) * 6 + 4
            lh = 11
            tx = max(2, min(content_w - lw - 2, cx - lw // 2))
            ty = max(2, min(content_h - lh - 2, cy - lh // 2))
            draw.rectangle([tx, ty, tx + lw, ty + lh], fill=(10, 15, 24, 185))
            draw.text((tx + 2, ty + 1), lbl, fill=(248, 250, 252, 245))

    # Optional DRC hotspots (exact mm coords preferred, fallback to UV)
    for hs in hotspots or []:
        if hs.get("mm") and len(hs["mm"]) == 2:
            hx_m, hy_m = float(hs["mm"][0]), float(hs["mm"][1])
        else:
            u_h, v_h = hs["uv"]
            hx_m = bx0 + bw * (float(u_h) / 100.0)
            hy_m = by0 + bh * (float(v_h) / 100.0)
        if not (vx0 - 2.0 <= hx_m <= vx1 + 2.0 and vy0 - 2.0 <= hy_m <= vy1 + 2.0):
            continue
        hx, hy = cpx(hx_m, hy_m)
        r_hs = 8
        hc = tuple(hs["color"]) + (255,) if hs.get("color") and len(hs["color"]) == 3 else (239, 68, 68, 255)
        draw.ellipse([hx - r_hs, hy - r_hs, hx + r_hs, hy + r_hs], outline=hc, width=2)
        lbl = hs.get("label", "DRC")
        lbl_w = max(24, len(lbl) * 6 + 6)
        lx = hx + r_hs + 4 if (hx + r_hs + 4 + lbl_w) < (content_w - 6) else max(6, hx - r_hs - lbl_w)
        ly = max(10, min(content_h - 14, hy - 6))
        draw.text((lx, ly), lbl, fill=(252, 165, 165, 255))

    # Composite interior canvas onto outer image with crisp ruler margins
    img = Image.new("RGB", (img_w, img_h), (11, 17, 30))
    img.paste(canvas.convert("RGB"), (margin, margin))
    odraw = ImageDraw.Draw(img)
    odraw.rectangle([margin, margin, margin + content_w, margin + content_h], outline=(100, 130, 155), width=1)

    if is_zoomed:
        step = _nice_mm_step(max(vw, vh))
        gx_mm = math.ceil(vx0 / step) * step
        while gx_mm <= vx1 + 1e-6:
            gx = margin + cpx(gx_mm, vy0)[0]
            odraw.line([(gx, margin - 5), (gx, margin)], fill=(160, 185, 205), width=1)
            lbl_x = f"{gx_mm:.1f}" if step < 1.0 else f"{int(round(gx_mm))}"
            odraw.text((gx - 10, margin - 18), lbl_x, fill=(180, 205, 225))
            gx_mm += step
        gy_mm = math.ceil(vy0 / step) * step
        while gy_mm <= vy1 + 1e-6:
            gy = margin + cpx(vx0, gy_mm)[1]
            odraw.line([(margin - 5, gy), (margin, gy)], fill=(160, 185, 205), width=1)
            lbl_y = f"{gy_mm:.1f}" if step < 1.0 else f"{int(round(gy_mm))}"
            odraw.text((4, gy - 5), lbl_y, fill=(180, 205, 225))
            gy_mm += step
        title = f"{board.name} ({mode}) [{vx0:.1f}..{vx1:.1f}, {vy0:.1f}..{vy1:.1f} mm] ({scale:.1f} px/mm)"
    else:
        for tick in range(0, 101, 20):
            gx = margin + int(round(content_w * (tick / 100.0)))
            gy = margin + int(round(content_h * (tick / 100.0)))
            odraw.text((gx - 8, margin - 16), f"{tick}", fill=(160, 185, 205))
            odraw.text((margin - 26, gy - 5), f"{tick}", fill=(160, 185, 205))
        title = f"{board.name} ({mode}) [0..100 UV]"

    odraw.text((margin, 12), title, fill=(226, 232, 240))
    img.save(out_png)
    return (img_w, img_h, scale)


def render_board_view(
    mode: str = "routed",
    include_drc_hotspots: bool = False,
    max_size: int = 1024,
    focus_ref: str = "",
    radius_mm: float = 15.0,
    box_mm: list[float] | None = None,
    errors_only_hotspots: bool = True,
    drc_hotspot_filter: str = "all",
    show_airwires: bool = True,
    show_net_labels: bool = True,
) -> list[Any]:
    """Render a pixel-aligned gridded PNG of the live in-memory board (never saves to disk).

    When `box_mm` or `focus_ref` is provided, renders the zoomed world viewport natively onto the
    full-resolution canvas with local mm ruler ticks (no blurry post-cropping) and pad net labels.

    Args:
        mode: 'routed' (copper traces + vias + pads + zones + airwires + grid) or 'floorplan' (courtyards + parts + grid).
        include_drc_hotspots: If True, runs live DRC and overlays red hotspot markers on violation coordinates.
        max_size: Maximum image dimension in pixels (default 1024).
        focus_ref: Optional footprint reference (e.g. 'U1', 'Y1') to zoom tightly into a local region.
        radius_mm: Zoom half-width in mm around `focus_ref` (default 15.0 mm).
        box_mm: Optional explicit [x0, y0, x1, y1] mm viewport (overrides focus_ref if provided).
        errors_only_hotspots: When True (default), plot only DRC error-severity hotspots so warnings don't clutter.
        drc_hotspot_filter: 'all' (default) or 'copper_only' (focus on routing/clearance/short/thermal errors, hiding library annular_width noise).
        show_airwires: If True (default), draw lightweight per-net MST airwires between unlinked pads (skips GND when a GND zone exists).
        show_net_labels: If True (default), draw compact pad net labels when zoomed in (>= 12 px/mm).
    """
    _, board = connect()
    suffix = f"_{focus_ref}" if focus_ref.strip() else ("_crop" if box_mm else "")
    # Unique per-call filename prevents cross-board overwrite races when parallel sessions render concurrently
    out_png = _ensure_render_dir() / f"live_{mode}{suffix}_{os.getpid()}_{uuid.uuid4().hex[:6]}.png"

    crop_mm: tuple[float, float, float, float] | None = None
    if box_mm and len(box_mm) == 4:
        crop_mm = (
            min(float(box_mm[0]), float(box_mm[2])),
            min(float(box_mm[1]), float(box_mm[3])),
            max(float(box_mm[0]), float(box_mm[2])),
            max(float(box_mm[1]), float(box_mm[3])),
        )
    elif focus_ref.strip():
        fp = fp_by_ref(board).get(focus_ref.strip())
        if fp is not None:
            fx, fy = to_mm(fp.position.x), to_mm(fp.position.y)
            r = max(4.0, float(radius_mm))
            crop_mm = (fx - r, fy - r, fx + r, fy + r)

    _COPPER_HOTSPOT_TYPES = {
        "shorting_items",
        "tracks_crossing",
        "clearance",
        "track_dangling",
        "via_dangling",
        "starved_thermal",
        "copper_edge_clearance",
        "hole_clearance",
        "hole_to_hole",
        "unconnected_items",
    }

    img_size_px: list[int] | None = None
    px_per_mm: float | None = None
    with temp_board_snapshot(board) as pcb_path:
        hotspots = []
        drc_err_count: int | None = None
        drc_warn_count: int | None = None
        drc_unconn_count: int | None = None
        hotspots_in_crop = 0
        if include_drc_hotspots:
            rep = _run_drc_raw(pcb_path)
            raw_viols = rep.get("violations") or []
            drc_unconn_count = len(rep.get("unconnected_items") or [])
            errs = [v for v in raw_viols if v.get("severity") == "error"]
            warns = [v for v in raw_viols if v.get("severity") == "warning"]
            drc_err_count = len(errs)
            drc_warn_count = len(warns)
            selected_pool = errs if errors_only_hotspots else (errs + warns)
            if str(drc_hotspot_filter).strip().lower() == "copper_only":
                selected_pool = [v for v in selected_pool if str(v.get("type", "")) in _COPPER_HOTSPOT_TYPES]
            selected_viols = selected_pool[:35]
            for v in selected_viols:
                sev = v.get("severity", "error")
                v_items = v.get("items") or []
                # Prefer non-zone item coordinates (e.g. Pad 2 of J9 on starved_thermal) over zone outline origin!
                ordered_items = sorted(
                    v_items,
                    key=lambda it: 1 if str(it.get("description", "")).startswith("Zone ") else 0,
                )
                for it in ordered_items:
                    pos = it.get("pos")
                    if pos:
                        hx_mm, hy_mm = float(pos.get("x", 0.0)), float(pos.get("y", 0.0))
                        u, v_coord = mm_to_uv(board, hx_mm, hy_mm)
                        hs = {
                            "u": u,
                            "v": v_coord,
                            "uv": [u, v_coord],
                            "mm": [hx_mm, hy_mm],
                            "label": v.get("type", "DRC")[:16],
                        }
                        if sev != "error":
                            hs["color"] = [245, 158, 11]
                        hotspots.append(hs)
                        if crop_mm is None or (crop_mm[0] <= hx_mm <= crop_mm[2] and crop_mm[1] <= hy_mm <= crop_mm[3]):
                            hotspots_in_crop += 1
                        break

        pcb_text: str | None = None
        try:
            pcb_text = pcb_path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            pcb_text = None

        used_external = False
        # Native zoomed viewports always render directly via Pillow (no blurry post-cropping)
        if crop_mm is None and VLM_RENDERER_DIR and Path(VLM_RENDERER_DIR).is_dir():
            try:
                if VLM_RENDERER_DIR not in sys.path:
                    sys.path.insert(0, VLM_RENDERER_DIR)
                import vlm_board_renderer as vbr
                if mode.strip().lower() == "floorplan":
                    vbr.render_unrouted_floorplan(
                        pcb_path, out_png, max_size=max_size, show_grid=True,
                        hotspots=hotspots or None, title=f"{board.name} (Floorplan [0..100] UV Grid)",
                    )
                else:
                    vbr.render_routed_board_with_grid(
                        pcb_path, out_png, max_size=max_size, show_grid=True,
                        hotspots=hotspots or None, title=f"{board.name} (Routed [0..100] UV Grid)",
                    )
                used_external = True
            except Exception:
                used_external = False

        if not used_external:
            rw, rh, rscale = _render_live_board_pillow(
                board,
                out_png,
                mode=mode,
                max_size=max_size,
                hotspots=hotspots or None,
                viewport_mm=crop_mm,
                show_airwires=show_airwires,
                show_net_labels=show_net_labels,
                pcb_text=pcb_text,
            )
            img_size_px = [rw, rh]
            px_per_mm = round(rscale, 2)

    meta = {
        "status": "ok",
        "mode": mode,
        "image_path": str(out_png),
        "image_size_px": img_size_px,
        "px_per_mm": px_per_mm,
        "focus_ref": focus_ref or None,
        "crop_mm": [round(c, 2) for c in crop_mm] if crop_mm else None,
        "drc_hotspots_plotted": len(hotspots),
        "drc_hotspots_in_crop": hotspots_in_crop,
        "drc_errors_total": drc_err_count,
        "drc_warnings_total": drc_warn_count,
        "drc_unconnected_total": drc_unconn_count,
        "drc_violations_sampled": len(hotspots),
        "grid_convention": "local mm ticks" if crop_mm else "u in [0..100] West->East, v in [0..100] North->South",
    }
    return [
        mtypes.TextContent(type="text", text=json.dumps(meta, separators=(",", ":"))),
        MCPImage(path=out_png).to_image_content(),
    ]


def render_3d_view(
    side: str = "top",
    width: int = 1024,
    height: int = 768,
) -> list[Any]:
    """Render a photorealistic 3D image of the live KiCad board via kicad-cli (never saves to disk).

    Args:
        side: 'top', 'bottom', 'front', 'back', 'left', 'right', or 'iso' (tilted isometric view).
        width: Image width in pixels (default 1024).
        height: Image height in pixels (default 768).
    """
    _, board = connect()
    side_l = side.strip().lower()
    out_png = _ensure_render_dir() / f"live_3d_{side_l}_{os.getpid()}_{uuid.uuid4().hex[:8]}.png"
    with temp_board_snapshot(board) as pcb_path:
        cmd = [
            KICAD_CLI,
            "pcb",
            "render",
            "--width",
            str(width),
            "--height",
            str(height),
            "--quality",
            "basic",
            "--background",
            "opaque",
            "--zoom",
            "0.95",
            "-o",
            str(out_png),
        ]
        if side_l == "iso":
            cmd.extend(["--side", "top", "--rotate", "-35,0,25"])
        else:
            cmd.extend(["--side", side_l])
        cmd.append(str(pcb_path))

        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if proc.returncode != 0 or not out_png.exists():
            return [
                mtypes.TextContent(
                    type="text",
                    text=json.dumps({"status": "error", "stderr": proc.stderr.strip()}, separators=(",", ":")),
                )
            ]

    meta = {"status": "ok", "side": side_l, "image_path": str(out_png)}
    return [
        mtypes.TextContent(type="text", text=json.dumps(meta, separators=(",", ":"))),
        MCPImage(path=out_png).to_image_content(),
    ]


SPATIAL_AND_VISION_TOOLS = [
    inspect_spatial_map,
    inspect_region,
    propose_sections,
    run_live_drc,
    render_board_view,
    render_3d_view,
]
