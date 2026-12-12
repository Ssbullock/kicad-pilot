"""Phase 2: Origin-Independent [0..100] (u, v) Spatial DSL, Live DRC, and Built-in Multimodal Vision Feedback.

Renders live KiCad 9/10 boards directly from in-memory IPC data with a crisp [0..100] (u, v)
grid overlay and optional DRC hotspots (with optional external `vlm_board_renderer` support),
returning native MCP ImageContent so multimodal agents can literally SEE the board.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

import mcp.types as mtypes
from kipy.board_types import Track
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
        indent=2,
    )


def inspect_region(
    focus_ref: str = "",
    center_uv: list[float] | None = None,
    radius_uv: float = 15.0,
    radius_mm: float | None = None,
    include_pads: bool = True,
    include_zones: bool = True,
) -> str:
    """Zoom into a region around a footprint OR [u, v] coordinate and list parts, pads/nets, local zones, and close neighbors.

    Args:
        focus_ref: Reference designator to center on (e.g. 'U3', 'U1').
        center_uv: Optional [u, v] in [0..100] coordinates (used if focus_ref is empty).
        radius_uv: Half-width/height of the inspection window in [0..100] units (default 15.0; overridden by radius_mm).
        radius_mm: Optional half-width/height in mm around focus_ref/center (preferred for exact local queries).
        include_pads: Include pad numbers, nets, and exact (x_mm, y_mm) coordinates for each part (default True).
        include_zones: Include overlapping copper pours and keepout zones with bbox_mm (default True).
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
            parts_in_view.append(info)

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
    for i in range(len(parts_in_view)):
        for j in range(i + 1, len(parts_in_view)):
            a, b = parts_in_view[i], parts_in_view[j]
            d = math.hypot(a["x_mm"] - b["x_mm"], a["y_mm"] - b["y_mm"])
            if d < 2.0:
                crowded_pairs.append({"a": a["reference"], "b": b["reference"], "center_dist_mm": round(d, 2)})

    return json.dumps(
        {
            "center_mm": [round(cx_mm, 3), round(cy_mm, 3)],
            "window_mm": [round(wx0, 3), round(wy0, 3), round(wx1, 3), round(wy1, 3)],
            "center_uv": [round(cu, 2), round(cv, 2)],
            "window_uv": [round(u0, 2), round(v0, 2), round(u1, 2), round(v1, 2)],
            "parts_count": len(parts_in_view),
            "parts": parts_in_view,
            "zones": zones_in_view[:20],
            "crowded_pairs": crowded_pairs[:20],
        },
        indent=2,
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
        indent=2,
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
    return json.dumps(payload, indent=2)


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


def _render_live_board_pillow(
    board,
    out_png: Path,
    mode: str = "routed",
    max_size: int = 1024,
    hotspots: list[dict[str, Any]] | None = None,
) -> None:
    """Self-contained pure-Pillow [0..100] UV board renderer directly from live KiCad IPC objects."""
    from PIL import Image, ImageDraw

    min_x, min_y, max_x, max_y = get_board_bounds_mm(board)
    bw = max(max_x - min_x, 1.0)
    bh = max(max_y - min_y, 1.0)
    margin = 48
    scale = min((max_size - 2 * margin) / bw, (max_size - 2 * margin) / bh)
    img_w = int(round(bw * scale)) + 2 * margin
    img_h = int(round(bh * scale)) + 2 * margin

    def px(x_mm: float, y_mm: float) -> tuple[int, int]:
        return (int(round(margin + (x_mm - min_x) * scale)), int(round(margin + (y_mm - min_y) * scale)))

    img = Image.new("RGB", (img_w, img_h), (11, 17, 30))
    draw = ImageDraw.Draw(img, "RGBA")

    # Board substrate & Edge.Cuts border
    x0p, y0p = px(min_x, min_y)
    x1p, y1p = px(max_x, max_y)
    draw.rectangle([x0p, y0p, x1p, y1p], fill=(17, 34, 29, 255), outline=(182, 245, 222, 255), width=2)

    # [0..100] UV grid lines + ruler ticks
    for tick in range(0, 101, 10):
        gx = int(round(x0p + (x1p - x0p) * (tick / 100.0)))
        gy = int(round(y0p + (y1p - y0p) * (tick / 100.0)))
        col = (180, 210, 225, 45) if tick % 20 == 0 else (180, 210, 225, 22)
        draw.line([(gx, y0p), (gx, y1p)], fill=col, width=1)
        draw.line([(x0p, gy), (x1p, gy)], fill=col, width=1)
        if tick % 20 == 0:
            draw.text((gx - 8, y0p - 16), f"{tick}", fill=(160, 185, 205, 220))
            draw.text((x0p - 26, gy - 5), f"{tick}", fill=(160, 185, 205, 220))

    # Copper zones & keepout rule areas (bottom-to-top so F.Cu pours appear over B.Cu)
    if mode.strip().lower() != "floorplan":
        try:
            f_cu_z = resolve_layer(board, "F.Cu")
            b_cu_z = resolve_layer(board, "B.Cu")
            z_items = []
            for z in board.get_zones():
                bb = board.get_item_bounding_box(z)
                if not bb:
                    continue
                zlyrs = [int(l) for l in (getattr(z, "layers", []) or [])]
                znet = z.net.name if getattr(z, "net", None) and z.net.name else ""
                is_f = f_cu_z in zlyrs
                is_b = b_cu_z in zlyrs
                prio = 2 if is_f else (0 if is_b else 1)
                z_items.append((prio, is_f, is_b, znet, bb))
            z_items.sort(key=lambda x: x[0])
            for _prio, is_f, is_b, znet, bb in z_items:
                zx0, zy0 = to_mm(bb.pos.x), to_mm(bb.pos.y)
                zx1, zy1 = zx0 + to_mm(bb.size.x), zy0 + to_mm(bb.size.y)
                zp0, zp1 = px(zx0, zy0), px(zx1, zy1)
                if not znet:
                    draw.rectangle([zp0[0], zp0[1], zp1[0], zp1[1]], fill=(239, 68, 68, 28), outline=(239, 68, 68, 120), width=1)
                elif is_f:
                    draw.rectangle([zp0[0], zp0[1], zp1[0], zp1[1]], fill=(232, 74, 95, 36), outline=(232, 74, 95, 110), width=1)
                elif is_b:
                    draw.rectangle([zp0[0], zp0[1], zp1[0], zp1[1]], fill=(66, 153, 225, 28), outline=(66, 153, 225, 85), width=1)
                else:
                    draw.rectangle([zp0[0], zp0[1], zp1[0], zp1[1]], fill=(246, 173, 85, 26), outline=(246, 173, 85, 80), width=1)
        except Exception:
            pass

    # Copper tracks & vias (in routed mode)
    if mode.strip().lower() != "floorplan":
        f_cu = resolve_layer(board, "F.Cu")
        b_cu = resolve_layer(board, "B.Cu")
        for tr in board.get_tracks():
            if not isinstance(tr, Track):
                continue
            lyr = int(tr.layer)
            col = (232, 74, 95, 215) if lyr == f_cu else ((66, 153, 225, 200) if lyr == b_cu else (246, 173, 85, 190))
            w_px = max(1, int(round(to_mm(tr.width) * scale)))
            draw.line([px(to_mm(tr.start.x), to_mm(tr.start.y)), px(to_mm(tr.end.x), to_mm(tr.end.y))], fill=col, width=w_px)
        for v in board.get_vias():
            vx, vy = px(to_mm(v.position.x), to_mm(v.position.y))
            vr = max(2, int(round(to_mm(v.diameter) * 0.5 * scale)))
            dr = max(1, int(round(to_mm(v.drill_diameter) * 0.5 * scale)))
            draw.ellipse([vx - vr, vy - vr, vx + vr, vy + vr], fill=(226, 232, 240, 235))
            draw.ellipse([vx - dr, vy - dr, vx + dr, vy + dr], fill=(10, 15, 24, 255))

    # Footprints, pads, and reference labels
    for fp in board.get_footprints():
        ref = fp.reference_field.text.value if fp.reference_field else ""
        bb = board.get_item_bounding_box(fp)
        if bb:
            fx0, fy0 = to_mm(bb.pos.x), to_mm(bb.pos.y)
            fx1, fy1 = fx0 + to_mm(bb.size.x), fy0 + to_mm(bb.size.y)
            p0, p1 = px(fx0, fy0), px(fx1, fy1)
            if ref.startswith(("U", "PS", "IC")):
                fill_c, out_c = (56, 224, 255, 34), (56, 224, 255, 185)
            elif ref.startswith(("J", "P", "H", "SW")):
                fill_c, out_c = (245, 158, 11, 38), (251, 191, 36, 195)
            else:
                fill_c, out_c = (148, 163, 184, 28), (148, 163, 184, 150)
            draw.rectangle([p0[0], p0[1], p1[0], p1[1]], fill=fill_c, outline=out_c, width=1)
        if fp.definition:
            for p in fp.definition.pads:
                cx, cy = px(to_mm(p.position.x), to_mm(p.position.y))
                try:
                    sz = p.padstack.copper_layers[0].size
                    rx = max(2, int(round(to_mm(sz.x) * 0.5 * scale)))
                    ry = max(2, int(round(to_mm(sz.y) * 0.5 * scale)))
                except Exception:
                    rx, ry = 3, 3
                draw.rectangle([cx - rx, cy - ry, cx + rx, cy + ry], fill=(246, 224, 94, 210))
        if ref:
            lx, ly = px(to_mm(fp.position.x), to_mm(fp.position.y))
            draw.text((lx - 8, ly - 5), ref, fill=(241, 245, 249, 235))

    # Optional DRC hotspots (clamped inside canvas bounds so labels never clip off edges)
    for hs in hotspots or []:
        u_h, v_h = hs["uv"]
        hx = int(round(x0p + (x1p - x0p) * (u_h / 100.0)))
        hy = int(round(y0p + (y1p - y0p) * (v_h / 100.0)))
        r_hs = 8
        draw.ellipse([hx - r_hs, hy - r_hs, hx + r_hs, hy + r_hs], outline=(239, 68, 68, 255), width=2)
        lbl = hs.get("label", "DRC")
        lbl_w = max(24, len(lbl) * 6 + 6)
        lx = hx + r_hs + 4 if (hx + r_hs + 4 + lbl_w) < (img_w - 6) else max(6, hx - r_hs - lbl_w)
        ly = max(14, min(img_h - 14, hy - 6))
        draw.text((lx, ly), lbl, fill=(252, 165, 165, 255))

    draw.text((margin, 12), f"{board.name} ({mode}) [0..100 UV]", fill=(226, 232, 240, 255))
    img.save(out_png)


def render_board_view(
    mode: str = "routed",
    include_drc_hotspots: bool = False,
    max_size: int = 1024,
    focus_ref: str = "",
    radius_mm: float = 15.0,
    box_mm: list[float] | None = None,
    errors_only_hotspots: bool = True,
    drc_hotspot_filter: str = "all",
) -> list[Any]:
    """Render a pixel-aligned [0..100] (u, v) gridded PNG of the live in-memory board (never saves to disk).

    Returns BOTH metadata text and an inline MCP ImageContent so multimodal agents can directly inspect
    placement, routing congestion, copper pours, and DRC hotspots.

    Args:
        mode: 'routed' (copper traces + vias + pads + zones + grid) or 'floorplan' (courtyards + parts + grid).
        include_drc_hotspots: If True, runs live DRC and overlays red hotspot markers on violation coordinates.
        max_size: Maximum image dimension in pixels (default 1024).
        focus_ref: Optional footprint reference (e.g. 'U1', 'Y1') to zoom tightly into a local region.
        radius_mm: Zoom half-width in mm around `focus_ref` (default 15.0 mm).
        box_mm: Optional explicit [x0, y0, x1, y1] mm crop window (overrides focus_ref if provided).
        errors_only_hotspots: When True (default), plot only DRC error-severity hotspots so warnings don't clutter.
        drc_hotspot_filter: 'all' (default) or 'copper_only' (focus on routing/clearance/short/thermal errors, hiding library annular_width noise).
    """
    from PIL import Image

    _, board = connect()
    suffix = f"_{focus_ref}" if focus_ref.strip() else ("_crop" if box_mm else "")
    # Unique per-call filename prevents cross-board overwrite races when parallel sessions render concurrently
    out_png = _ensure_render_dir() / f"live_{mode}{suffix}_{os.getpid()}_{uuid.uuid4().hex[:6]}.png"
    bx0, by0, bx1, by1 = get_board_bounds_mm(board)
    bw = max(bx1 - bx0, 1.0)
    bh = max(by1 - by0, 1.0)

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

    # Render higher base resolution when zooming so zoomed crop stays crisp and legible
    render_size = max(max_size, 1600) if crop_mm is not None else max_size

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
                            "label": v.get("type", "DRC")[:16],
                        }
                        if sev != "error":
                            hs["color"] = [245, 158, 11]
                        hotspots.append(hs)
                        if crop_mm is None or (crop_mm[0] <= hx_mm <= crop_mm[2] and crop_mm[1] <= hy_mm <= crop_mm[3]):
                            hotspots_in_crop += 1
                        break

        used_external = False
        if VLM_RENDERER_DIR and Path(VLM_RENDERER_DIR).is_dir():
            try:
                if VLM_RENDERER_DIR not in sys.path:
                    sys.path.insert(0, VLM_RENDERER_DIR)
                import vlm_board_renderer as vbr
                if mode.strip().lower() == "floorplan":
                    vbr.render_unrouted_floorplan(
                        pcb_path, out_png, max_size=render_size, show_grid=True,
                        hotspots=hotspots or None, title=f"{board.name} (Floorplan [0..100] UV Grid)",
                    )
                else:
                    vbr.render_routed_board_with_grid(
                        pcb_path, out_png, max_size=render_size, show_grid=True,
                        hotspots=hotspots or None, title=f"{board.name} (Routed [0..100] UV Grid)",
                    )
                used_external = True
            except Exception:
                used_external = False

        if not used_external:
            _render_live_board_pillow(board, out_png, mode=mode, max_size=render_size, hotspots=hotspots or None)

    if crop_mm is not None and out_png.exists():
        try:
            im = Image.open(out_png)
            w, h = im.size
            cx0, cy0, cx1, cy1 = crop_mm
            u0 = max(0.0, min(0.95, (cx0 - bx0) / bw))
            v0 = max(0.0, min(0.95, (cy0 - by0) / bh))
            u1 = max(u0 + 0.05, min(1.0, (cx1 - bx0) / bw))
            v1 = max(v0 + 0.05, min(1.0, (cy1 - by0) / bh))
            px0 = max(0, int((0.05 + u0 * 0.90) * w) - 36)
            py0 = max(0, int((0.08 + v0 * 0.86) * h) - 36)
            px1 = min(w, int((0.05 + u1 * 0.90) * w) + 36)
            py1 = min(h, int((0.08 + v1 * 0.86) * h) + 36)
            if px1 - px0 >= 100 and py1 - py0 >= 100:
                cropped = im.crop((px0, py0, px1, py1))
                cropped.save(out_png, optimize=True)
        except Exception:
            pass

    meta = {
        "status": "ok",
        "mode": mode,
        "image_path": str(out_png),
        "focus_ref": focus_ref or None,
        "crop_mm": [round(c, 2) for c in crop_mm] if crop_mm else None,
        "drc_hotspots_plotted": len(hotspots),
        "drc_hotspots_in_crop": hotspots_in_crop,
        "drc_errors_total": drc_err_count,
        "drc_warnings_total": drc_warn_count,
        "drc_unconnected_total": drc_unconn_count,
        "drc_violations_sampled": len(hotspots),
        "grid_convention": "u in [0..100] West->East, v in [0..100] North->South",
    }
    return [
        mtypes.TextContent(type="text", text=json.dumps(meta, indent=2)),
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
    out_png = _ensure_render_dir() / f"live_3d_{side}.png"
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
        side_l = side.strip().lower()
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
                    text=json.dumps({"status": "error", "stderr": proc.stderr.strip()}),
                )
            ]

    meta = {"status": "ok", "side": side_l, "image_path": str(out_png)}
    return [
        mtypes.TextContent(type="text", text=json.dumps(meta, indent=2)),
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
