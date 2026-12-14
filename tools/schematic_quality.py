"""Copperhead / Fang-Inspired Schematic Legibility Checker & Firmware Pinout Drift Sync.

- `check_schematic_legibility`: Uses KiCad stroke-font metrics (~0.85 * font_height per char) on `.kicad_sch`
  files to detect overlapping labels, overlapping reference/value text, and labels colliding with wires.
- `sync_firmware_pinout`: Generates or drift-checks a clean `PINOUT.md` & C/C++ `#define` header directly
  from the live Schematic + PCB net mapping so MCU pin swaps stay 100% synchronized with firmware!
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from tools.ipc_client import connect, fp_by_ref, get_board_file_path
from tools.schematic import _extract_schematic_data, _find_project_schematics, _parse_sexpr


def _text_bbox_mm(text: str, x: float, y: float, angle_deg: float, font_h: float = 1.27) -> tuple[float, float, float, float]:
    """Approximate KiCad stroke-font bounding box in schematic mm coordinates."""
    w = max(1.0, len(text) * font_h * 0.78)
    h = max(1.0, font_h * 1.15)
    ang = abs(angle_deg) % 180.0
    if 45.0 <= ang <= 135.0:
        w, h = h, w
    return (x - w * 0.15, y - h * 0.5, x + w * 0.85, y + h * 0.5)


def _boxes_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float], tol: float = 0.1) -> bool:
    return (min(a[2], b[2]) - max(a[0], b[0])) > tol and (min(a[3], b[3]) - max(a[1], b[1])) > tol


def _seg_hits_box(x1: float, y1: float, x2: float, y2: float, box: tuple[float, float, float, float]) -> bool:
    bx0, by0, bx1, by1 = box
    if max(x1, x2) < bx0 or min(x1, x2) > bx1 or max(y1, y2) < by0 or min(y1, y2) > by1:
        return False
    # Check interior samples (skip endpoints which legitimately attach to the label origin!)
    for i in range(1, 8):
        t = i / 8.0
        px = x1 + t * (x2 - x1)
        py = y1 + t * (y2 - y1)
        if bx0 + 0.15 <= px <= bx1 - 0.15 and by0 + 0.15 <= py <= by1 - 0.15:
            return True
    return False


def check_schematic_legibility(sheet_name: str | None = None) -> str:
    """Audit `.kicad_sch` schematic readability using KiCad stroke-font bounding boxes (Copperhead pattern).

    Detects:
    - Overlapping net labels or overlapping Reference/Value annotations
    - Labels running across unrelated wire segments
    - Crowded/colliding symbol origins
    """
    _, sheets = _find_project_schematics()
    if not sheets:
        return json.dumps({"verdict": "UNDECIDED", "error": "No .kicad_sch files found."})

    if sheet_name:
        sheets = [s for s in sheets if sheet_name.lower() in s.name.lower()]

    text_overlaps: list[dict[str, Any]] = []
    label_wire_hits: list[dict[str, Any]] = []
    crowded_symbols: list[dict[str, Any]] = []

    for sh in sheets:
        tree = _parse_sexpr(sh.read_text(encoding="utf-8"))
        text_items: list[dict[str, Any]] = []
        wires: list[tuple[float, float, float, float]] = []
        sym_pts: list[tuple[str, float, float]] = []

        for node in tree[1:]:
            if not isinstance(node, list) or not node:
                continue
            tag = node[0]
            if tag in ("label", "global_label", "hierarchical_label") and len(node) >= 2:
                txt = str(node[1])
                x, y, ang, fh = 0.0, 0.0, 0.0, 1.27
                for ch in node[2:]:
                    if isinstance(ch, list) and ch:
                        if ch[0] == "at" and len(ch) >= 3:
                            x, y = float(ch[1]), float(ch[2])
                            ang = float(ch[3]) if len(ch) >= 4 else 0.0
                        elif ch[0] == "effects":
                            for e in ch[1:]:
                                if isinstance(e, list) and e and e[0] == "font":
                                    for f in e[1:]:
                                        if isinstance(f, list) and f and f[0] == "size" and len(f) >= 3:
                                            fh = float(f[2])
                text_items.append(
                    {"kind": tag, "text": txt, "x": x, "y": y, "box": _text_bbox_mm(txt, x, y, ang, fh)}
                )
            elif tag == "wire":
                pts = []
                for ch in node[1:]:
                    if isinstance(ch, list) and ch and ch[0] == "pts":
                        for p in ch[1:]:
                            if isinstance(p, list) and p and p[0] == "xy" and len(p) >= 3:
                                pts.append((float(p[1]), float(p[2])))
                for i in range(len(pts) - 1):
                    wires.append((pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]))
            elif tag == "symbol":
                sx, sy = 0.0, 0.0
                ref = ""
                for ch in node[1:]:
                    if not isinstance(ch, list) or not ch:
                        continue
                    if ch[0] == "at" and len(ch) >= 3:
                        sx, sy = float(ch[1]), float(ch[2])
                    elif ch[0] == "property" and len(ch) >= 3:
                        pname, pval = str(ch[1]), str(ch[2])
                        if pname == "Reference":
                            ref = pval
                        if pname in ("Reference", "Value") and pval and not pval.startswith("#"):
                            hidden = False
                            px, py, pang, fh = sx, sy, 0.0, 1.27
                            for sub in ch[3:]:
                                if isinstance(sub, list) and sub:
                                    if sub[0] == "at" and len(sub) >= 3:
                                        px, py = float(sub[1]), float(sub[2])
                                        pang = float(sub[3]) if len(sub) >= 4 else 0.0
                                    elif sub[0] == "effects":
                                        for e in sub[1:]:
                                            if e == "hide" or (isinstance(e, list) and e and e[0] == "hide" and (len(e) == 1 or e[1] == "yes")):
                                                hidden = True
                                            elif isinstance(e, list) and e and e[0] == "font":
                                                for f in e[1:]:
                                                    if isinstance(f, list) and f and f[0] == "size" and len(f) >= 3:
                                                        fh = float(f[2])
                            if not hidden:
                                text_items.append(
                                    {"kind": f"prop:{pname}", "text": pval, "x": px, "y": py, "box": _text_bbox_mm(pval, px, py, pang, fh)}
                                )
                if ref and not ref.startswith("#"):
                    sym_pts.append((ref, sx, sy))

        # Check pairwise text overlaps
        for i, a in enumerate(text_items):
            for b in text_items[i + 1:]:
                if _boxes_overlap(a["box"], b["box"], tol=0.25):
                    text_overlaps.append(
                        {
                            "sheet": sh.name,
                            "a": f"{a['kind']}:{a['text']}",
                            "b": f"{b['kind']}:{b['text']}",
                            "at_mm": [round(a["x"], 2), round(a["y"], 2)],
                        }
                    )

        # Check labels crossing unrelated wires
        for it in text_items:
            if "label" not in it["kind"]:
                continue
            for wx1, wy1, wx2, wy2 in wires:
                # Skip wires that start/end right at this label's anchor
                if math.hypot(wx1 - it["x"], wy1 - it["y"]) < 0.3 or math.hypot(wx2 - it["x"], wy2 - it["y"]) < 0.3:
                    continue
                if _seg_hits_box(wx1, wy1, wx2, wy2, it["box"]):
                    label_wire_hits.append(
                        {
                            "sheet": sh.name,
                            "label": it["text"],
                            "at_mm": [round(it["x"], 2), round(it["y"], 2)],
                        }
                    )
                    break

        # Check crowded symbols (< 2.54mm apart)
        for i, (r1, x1, y1) in enumerate(sym_pts):
            for r2, x2, y2 in sym_pts[i + 1:]:
                d = math.hypot(x2 - x1, y2 - y1)
                if d < 2.54:
                    crowded_symbols.append({"sheet": sh.name, "pair": [r1, r2], "distance_mm": round(d, 2)})

    total_issues = len(text_overlaps) + len(label_wire_hits) + len(crowded_symbols)
    verdict = "FAIL" if total_issues > 0 else "PASS"
    return json.dumps(
        {
            "verdict": verdict,
            "sheets_checked": [s.name for s in sheets],
            "text_overlap_count": len(text_overlaps),
            "label_wire_collision_count": len(label_wire_hits),
            "crowded_symbol_count": len(crowded_symbols),
            "sample_text_overlaps": text_overlaps[:20],
            "sample_label_wire_hits": label_wire_hits[:15],
            "sample_crowded_symbols": crowded_symbols[:10],
        },
        separators=(",", ":"),
    )


def sync_firmware_pinout(
    mcu_ref: str = "U3",
    write_files: bool = False,
) -> str:
    """Generate or drift-check `PINOUT.md` & `pinout_generated.h` from the live Schematic + PCB net mapping.

    Keeps firmware `#define` pin macros 100% in sync after Schematic <-> PCB pin swaps (Copperhead pattern).

    Args:
        mcu_ref: Reference designator of the MCU/controller (default 'U3').
        write_files: If True, writes `PINOUT.md` and `pinout_generated.h` into the project directory.
    """
    _, board = connect()
    by_ref = fp_by_ref(board)
    fp = by_ref.get(mcu_ref)
    if fp is None or not fp.definition:
        return json.dumps({"status": "error", "error": f"MCU footprint '{mcu_ref}' not found on live PCB."})

    _, sheets = _find_project_schematics()
    pin_names: dict[str, str] = {}
    mcu_val = fp.value_field.text.value if fp.value_field else ""
    for sh in sheets:
        data = _extract_schematic_data(sh)
        for s in data.get("symbols") or []:
            if s["reference"] == mcu_ref:
                mcu_val = s.get("value") or mcu_val
                for p in (data.get("lib_pins") or {}).get(s.get("lib_id", ""), []):
                    pin_names[str(p["number"])] = str(p["name"])
                break

    rows = []
    seen_pin_rows: set[tuple[str, str]] = set()
    defines = []
    for p in sorted(fp.definition.pads, key=lambda pad: (len(str(pad.number)), str(pad.number))):
        pnum = str(p.number).strip()
        if not pnum:
            continue  # skip unnumbered mechanical/fiducial pads
        pname = pin_names.get(pnum, "")
        net = (p.net.name if p.net and p.net.name else "").replace("{slash}", "/")
        if (pnum, net) in seen_pin_rows:
            continue  # deduplicate multi-pad thermal pins (e.g. ESP32-S3 pad 41 GND)
        seen_pin_rows.add((pnum, net))
        rows.append({"pin": pnum, "sch_name": pname, "net": net})
        if net and not re.search(r"^(gnd|vcc|vdd|3v3|5v|12v|unconnected)", net, re.IGNORECASE):
            m = re.search(r"(?:GPIO|IO)(\d+)", pname, re.IGNORECASE)
            if m:
                # Preserve differential/polarity signs (+ -> _P, - -> _N) so pairs like EC+/EC- never collide!
                norm_net = net.lstrip("/").upper().replace("+", "_P").replace("-", "_N")
                macro = "PIN_" + re.sub(r"[^A-Z0-9]+", "_", norm_net).strip("_")
                defines.append(f"#define {macro:<28} {int(m.group(1))}  // {mcu_ref} pin {pnum} ({pname})")

    md_lines = [
        f"# {board.name} — {mcu_ref} ({mcu_val}) Pinout",
        "",
        "| Pin | Symbol Pin | Connected Net |",
        "|---|---|---|",
    ] + [f"| `{r['pin']}` | `{r['sch_name']}` | `{r['net'] or 'NC'}` |" for r in rows]
    md_text = "\n".join(md_lines) + "\n"

    h_text = (
        f"// Auto-generated from live KiCad Schematic + PCB ({board.name} / {mcu_ref} {mcu_val})\n"
        "#pragma once\n\n"
        + "\n".join(sorted(set(defines)))
        + "\n"
    )

    written = []
    drift = {}
    pcb_path = get_board_file_path(board)
    if pcb_path:
        proj_dir = pcb_path.parent
        md_path = proj_dir / "PINOUT.md"
        h_path = proj_dir / "pinout_generated.h"
        if md_path.exists():
            drift["PINOUT.md_in_sync"] = (md_path.read_text(encoding="utf-8") == md_text)
        if h_path.exists():
            drift["pinout_generated.h_in_sync"] = (h_path.read_text(encoding="utf-8") == h_text)
        if write_files:
            md_path.write_text(md_text, encoding="utf-8")
            h_path.write_text(h_text, encoding="utf-8")
            written = [str(md_path), str(h_path)]

    return json.dumps(
        {
            "status": "ok",
            "mcu_ref": mcu_ref,
            "mcu_value": mcu_val,
            "total_pins": len(rows),
            "gpio_defines_count": len(defines),
            "drift_check": drift,
            "written_files": written,
            "c_header_preview": h_text,
        },
        separators=(",", ":"),
    )


SCHEMATIC_QUALITY_TOOLS = [
    check_schematic_legibility,
    sync_firmware_pinout,
]
