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
) -> str:
    """Zoom into a region around a footprint OR [u, v] coordinate and list every part, its pads/nets, and close neighbors.

    Args:
        focus_ref: Reference designator to center on (e.g. 'U3', 'U1').
        center_uv: Optional [u, v] in [0..100] coordinates (used if focus_ref is empty).
        radius_uv: Half-width/height of the inspection window in [0..100] units (default 15.0).
    """
    _, board = connect()
    by_ref = fp_by_ref(board)

    if focus_ref:
        fp = by_ref.get(focus_ref)
        if fp is None:
            return json.dumps({"status": "error", "error": f"Footprint '{focus_ref}' not found."})
        cu, cv = mm_to_uv(board, to_mm(fp.position.x), to_mm(fp.position.y))
    elif center_uv and len(center_uv) == 2:
        cu, cv = float(center_uv[0]), float(center_uv[1])
    else:
        cu, cv = 50.0, 50.0

    u0, v0 = max(0.0, cu - radius_uv), max(0.0, cv - radius_uv)
    u1, v1 = min(100.0, cu + radius_uv), min(100.0, cv + radius_uv)

    parts_in_view = []
    for fp in board.get_footprints():
        x_mm, y_mm = to_mm(fp.position.x), to_mm(fp.position.y)
        u, v = mm_to_uv(board, x_mm, y_mm)
        if u0 <= u <= u1 and v0 <= v <= v1:
            info = fp_to_dict(fp, board, include_pads=False)
            nets = sorted(
                {p.net.name for p in (fp.definition.pads if fp.definition else []) if p.net and p.net.name}
            )
            info["nets"] = nets[:20]
            parts_in_view.append(info)

    # Check close pairs (< 1.5 mm center distance) for crowding hints
    crowded_pairs = []
    for i in range(len(parts_in_view)):
        for j in range(i + 1, len(parts_in_view)):
            a, b = parts_in_view[i], parts_in_view[j]
            d = math.hypot(a["x_mm"] - b["x_mm"], a["y_mm"] - b["y_mm"])
            if d < 2.0:
                crowded_pairs.append({"a": a["reference"], "b": b["reference"], "center_dist_mm": round(d, 2)})

    return json.dumps(
        {
            "center_uv": [round(cu, 2), round(cv, 2)],
            "window_uv": [round(u0, 2), round(v0, 2), round(u1, 2), round(v1, 2)],
            "parts_count": len(parts_in_view),
            "parts": parts_in_view,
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
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        out_json = Path(tf.name)
    try:
        subprocess.run(
            [KICAD_CLI, "pcb", "drc", "--format", "json", "--severity-all", "-o", str(out_json), str(pcb_path)],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if out_json.exists():
            return json.loads(out_json.read_text(encoding="utf-8"))
        return {}
    finally:
        out_json.unlink(missing_ok=True)


def run_live_drc(select_offending: bool = False) -> str:
    """Run KiCad DRC on a non-destructive snapshot of the live open board (never saves/overwrites your file on disk).

    Args:
        select_offending: If True, highlight offending footprints directly in KiCad's viewport.
    """
    _, board = connect()
    with temp_board_snapshot(board) as pcb_path:
        report = _run_drc_raw(pcb_path)
    violations = report.get("violations") or []
    unconnected = report.get("unconnected_items") or []

    by_type: dict[str, int] = {}
    sample_violations = []
    offending_refs: set[str] = set()
    all_refs = fp_by_ref(board)

    for v in violations:
        vtype = v.get("type", "unknown")
        by_type[vtype] = by_type.get(vtype, 0) + 1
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
        if len(sample_violations) < 25:
            sample_violations.append(
                {
                    "type": vtype,
                    "severity": v.get("severity", ""),
                    "description": v.get("description", ""),
                    "pos_mm": pos_mm,
                    "uv": uv,
                    "items": descs[:2],
                }
            )

    if select_offending and offending_refs:
        board.clear_selection()
        board.add_to_selection([all_refs[r] for r in sorted(offending_refs) if r in all_refs])

    return json.dumps(
        {
            "board": board.name,
            "violation_count": len(violations),
            "unconnected_count": len(unconnected),
            "violations_by_type": by_type,
            "offending_footprints": sorted(offending_refs),
            "sample_violations": sample_violations,
        },
        indent=2,
    )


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

    # Optional DRC hotspots
    for hs in hotspots or []:
        u_h, v_h = hs["uv"]
        hx = int(round(x0p + (x1p - x0p) * (u_h / 100.0)))
        hy = int(round(y0p + (y1p - y0p) * (v_h / 100.0)))
        draw.ellipse([hx - 10, hy - 10, hx + 10, hy + 10], outline=(239, 68, 68, 255), width=2)
        draw.text((hx + 12, hy - 6), hs.get("label", "DRC"), fill=(252, 165, 165, 255))

    draw.text((margin, 12), f"{board.name} ({mode}) [0..100 UV]", fill=(226, 232, 240, 255))
    img.save(out_png)


def render_board_view(
    mode: str = "routed",
    include_drc_hotspots: bool = False,
    max_size: int = 1024,
) -> list[Any]:
    """Render a pixel-aligned [0..100] (u, v) gridded PNG of the live in-memory board (never saves to disk).

    Returns BOTH metadata text and an inline MCP ImageContent so multimodal agents can directly inspect
    placement, routing congestion, copper pours, and DRC hotspots.

    Args:
        mode: 'routed' (copper traces + vias + pads + grid) or 'floorplan' (courtyards + color-coded parts + grid).
        include_drc_hotspots: If True, runs live DRC and overlays red hotspot markers on violation coordinates.
        max_size: Maximum image dimension in pixels (default 1024).
    """
    _, board = connect()
    out_png = _ensure_render_dir() / f"live_{mode}.png"
    with temp_board_snapshot(board) as pcb_path:
        hotspots = []
        drc_count = 0
        if include_drc_hotspots:
            rep = _run_drc_raw(pcb_path)
            for v in (rep.get("violations") or [])[:30]:
                drc_count += 1
                for it in v.get("items") or []:
                    pos = it.get("pos")
                    if pos:
                        u, v_coord = mm_to_uv(board, float(pos.get("x", 0.0)), float(pos.get("y", 0.0)))
                        hotspots.append({"uv": [u, v_coord], "label": v.get("type", "DRC")[:16]})
                        break

        used_external = False
        if VLM_RENDERER_DIR and Path(VLM_RENDERER_DIR).is_dir():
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
            _render_live_board_pillow(board, out_png, mode=mode, max_size=max_size, hotspots=hotspots or None)

    meta = {
        "status": "ok",
        "mode": mode,
        "image_path": str(out_png),
        "drc_hotspots_plotted": len(hotspots),
        "drc_violations_sampled": drc_count,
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
