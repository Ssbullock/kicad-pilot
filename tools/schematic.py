"""Schematic Editor Intelligence & Live PCB <-> Schematic Cross-Editor Bridge.

Reads KiCad `.kicad_sch` files (including hierarchical sub-sheets) for the active KiCad project,
exposes symbol properties, pin names/functions, schematic nets, live ERC checks, and cross-checks
schematic vs. live open PCB state so PCB & Schematic workflows work seamlessly together.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from tools.ipc_client import KICAD_CLI, connect, fp_by_ref, get_board_file_path
from tools.sch_guard import write_schematic


# ---------------------------------------------------------------------------
# Lightweight S-expression parser for KiCad .kicad_sch files
# ---------------------------------------------------------------------------

def _tokenize_sexpr(text: str) -> list[str]:
    tokens: list[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch in " \t\r\n":
            i += 1
        elif ch in "()":
            tokens.append(ch)
            i += 1
        elif ch == '"':
            j = i + 1
            buf = []
            while j < n:
                if text[j] == "\\" and j + 1 < n:
                    buf.append(text[j + 1])
                    j += 2
                elif text[j] == '"':
                    j += 1
                    break
                else:
                    buf.append(text[j])
                    j += 1
            tokens.append('"' + "".join(buf) + '"')
            i = j
        else:
            j = i
            while j < n and text[j] not in " \t\r\n()":
                j += 1
            tokens.append(text[i:j])
            i = j
    return tokens


def _parse_sexpr(text: str) -> list[Any]:
    tokens = _tokenize_sexpr(text)
    stack: list[list[Any]] = [[]]
    for tok in tokens:
        if tok == "(":
            lst: list[Any] = []
            stack[-1].append(lst)
            stack.append(lst)
        elif tok == ")":
            if len(stack) > 1:
                stack.pop()
        elif tok.startswith('"') and tok.endswith('"'):
            stack[-1].append(tok[1:-1])
        else:
            stack[-1].append(tok)
    return stack[0][0] if stack[0] else []


def _find_project_schematics() -> tuple[Path | None, list[Path]]:
    """Resolve the active project's root .kicad_sch and all .kicad_sch sheets in the project folder."""
    proj_dir: Path | None = None
    stem: str | None = None
    headless_pcb = os.environ.get("KICAD_PILOT_HEADLESS_PCB", "").strip()
    if headless_pcb:
        pcb_path = Path(headless_pcb).expanduser().resolve()
        if pcb_path.parent.exists():
            proj_dir = pcb_path.parent
            stem = pcb_path.stem
    if proj_dir is None:
        try:
            _, board = connect()
            pcb_path = get_board_file_path(board)
            if pcb_path is not None:
                proj_dir = pcb_path.parent
                stem = pcb_path.stem
        except Exception:
            pass

    if proj_dir is None:
        # Fallback to current working directory (or KICAD_PILOT_CWD) if KiCad IPC is disconnected
        env_cwd = os.environ.get("KICAD_PILOT_CWD") or os.environ.get("KICAD_AI_CWD")
        cand = Path(env_cwd).expanduser() if env_cwd else Path.cwd()
        if cand.exists() and list(cand.glob("*.kicad_sch")):
            proj_dir = cand
            stem = cand.name

    if proj_dir is None:
        return None, []

    sheets = sorted(proj_dir.glob("*.kicad_sch"))
    if not sheets:
        return None, []
    root = next((p for p in sheets if stem and p.stem == stem), sheets[0])
    # If root matches the active board stem, scope strictly to root + its hierarchical sub-sheets
    # so sibling backups/copies (e.g. `01_clean.kicad_sch`, `backup.kicad_sch`) are NEVER mutated!
    if stem and root.stem == stem:
        ordered: list[Path] = []
        seen: set[Path] = set()
        queue: list[Path] = [root]
        while queue:
            cur = queue.pop(0)
            if cur in seen or not cur.exists():
                continue
            seen.add(cur)
            ordered.append(cur)
            try:
                raw = cur.read_text(encoding="utf-8", errors="replace")
                for m in re.finditer(r'\(property\s+"Sheetfile"\s+"([^"]+)"', raw):
                    child = (cur.parent / m.group(1)).resolve()
                    if child.exists() and child not in seen:
                        queue.append(child)
            except Exception:
                pass
        return root, ordered
    # Otherwise put root first
    ordered_all = [root] + [p for p in sheets if p != root]
    return root, ordered_all


def _extract_schematic_data(sch_path: Path) -> dict[str, Any]:
    """Extract symbols, lib_symbols pin tables, and labels from a single .kicad_sch file."""
    tree = _parse_sexpr(sch_path.read_text(encoding="utf-8"))
    lib_pins: dict[str, list[dict[str, str]]] = {}
    symbols: list[dict[str, Any]] = []
    labels: list[dict[str, Any]] = []

    def _collect_pins(node: list[Any], out: list[dict[str, str]]) -> None:
        if not isinstance(node, list) or not node:
            return
        if node[0] == "pin":
            elec_type = str(node[1]) if len(node) > 1 and isinstance(node[1], str) else ""
            pname, pnum = "", ""
            for child in node[1:]:
                if isinstance(child, list) and child:
                    if child[0] == "name" and len(child) > 1:
                        pname = str(child[1])
                    elif child[0] == "number" and len(child) > 1:
                        pnum = str(child[1])
            if pnum or pname:
                out.append({"number": pnum, "name": pname, "type": elec_type})
            return
        for child in node[1:]:
            if isinstance(child, list):
                _collect_pins(child, out)

    for node in tree[1:]:
        if not isinstance(node, list) or not node:
            continue
        tag = node[0]
        if tag == "lib_symbols":
            for sym in node[1:]:
                if isinstance(sym, list) and len(sym) > 1 and sym[0] == "symbol":
                    lib_id = str(sym[1])
                    pins: list[dict[str, str]] = []
                    _collect_pins(sym, pins)
                    lib_pins[lib_id] = pins
        elif tag == "symbol":
            lib_id = ""
            at_xy = [0.0, 0.0]
            props: dict[str, str] = {}
            for child in node[1:]:
                if not isinstance(child, list) or not child:
                    continue
                if child[0] == "lib_id" and len(child) > 1:
                    lib_id = str(child[1])
                elif child[0] == "at" and len(child) >= 3:
                    try:
                        at_xy = [round(float(child[1]), 2), round(float(child[2]), 2)]
                    except Exception:
                        pass
                elif child[0] == "property" and len(child) >= 3:
                    props[str(child[1])] = str(child[2])
            ref = props.get("Reference", "")
            if ref and not ref.startswith("#"):
                symbols.append(
                    {
                        "reference": ref,
                        "value": props.get("Value", ""),
                        "footprint": props.get("Footprint", ""),
                        "lib_id": lib_id,
                        "sheet": sch_path.name,
                        "at_mm": at_xy,
                        "properties": {k: v for k, v in props.items() if v and k not in ("Reference", "Value", "Footprint")},
                    }
                )
        elif tag in ("label", "global_label", "hierarchical_label") and len(node) > 1:
            labels.append({"kind": str(tag), "name": str(node[1]), "sheet": sch_path.name})

    return {"sheet": sch_path.name, "lib_pins": lib_pins, "symbols": symbols, "labels": labels}


# ---------------------------------------------------------------------------
# Exposed Schematic + Cross-Editor MCP Tools
# ---------------------------------------------------------------------------

def get_schematic_summary() -> str:
    """Summarize the active KiCad project's schematic sheets, symbols, key ICs, and net labels."""
    root, sheets = _find_project_schematics()
    if not sheets:
        return json.dumps({"status": "error", "error": "No .kicad_sch files found for the active project."})

    all_symbols: list[dict[str, Any]] = []
    all_labels: set[str] = set()
    for sp in sheets:
        d = _extract_schematic_data(sp)
        all_symbols.extend(d["symbols"])
        for lb in d["labels"]:
            all_labels.add(lb["name"])

    ics = [
        {"ref": s["reference"], "value": s["value"], "lib_id": s["lib_id"], "sheet": s["sheet"]}
        for s in all_symbols
        if s["reference"].startswith(("U", "J", "D", "Q"))
    ]
    return json.dumps(
        {
            "root_schematic": root.name if root else None,
            "sheet_files": [p.name for p in sheets],
            "total_symbols": len(all_symbols),
            "unique_labels": len(all_labels),
            "labels_sample": sorted(all_labels)[:40],
            "key_parts": ics[:40],
        },
        separators=(",", ":"),
    )


def inspect_schematic_part(reference: str) -> str:
    """Inspect a part's full schematic context (pin names/types, datasheet, MPN/LCSC, footprint) + live PCB cross-probe.

    Intertwines Schematic intent with live PCB state so the agent knows pin electrical functions
    (e.g. VBUS, EN, I/O1, GND) before placing or routing on the PCB.
    """
    _, sheets = _find_project_schematics()
    if not sheets:
        return json.dumps({"status": "error", "error": "No .kicad_sch files found."})

    target = reference.strip().upper()
    found_sym = None
    found_sheet: Path | None = None
    pins: list[dict[str, str]] = []
    for sp in sheets:
        d = _extract_schematic_data(sp)
        for s in d["symbols"]:
            if s["reference"].upper() == target:
                found_sym = s
                found_sheet = sp
                pins = d["lib_pins"].get(s["lib_id"], [])
                break
        if found_sym:
            break

    if not found_sym:
        return json.dumps({"status": "error", "error": f"Symbol '{reference}' not found in schematic."})

    # Compute exact schematic pin world coordinates & rotation
    sch_rot = 0.0
    sch_pin_xy: dict[str, tuple[float, float]] = {}
    if found_sheet is not None:
        try:
            from tools.schematic_edit import _block_ref, _iter_top_blocks, _symbol_world_pins
            raw_s = found_sheet.read_text(encoding="utf-8", errors="replace")
            blk = next(
                (b for _, _, t, b in _iter_top_blocks(raw_s) if t == "symbol" and _block_ref(b).upper() == target),
                None,
            )
            if blk:
                sch_rot, wpins = _symbol_world_pins(raw_s, blk)
                sch_pin_xy = {p["number"]: (p["x_mm"], p["y_mm"]) for p in wpins}
        except Exception:
            pass

    # Enrich pins with live PCB net names if KiCad PCB Editor is open!
    pcb_nets_by_pad: dict[str, str] = {}
    pcb_pos = None
    try:
        _, board = connect()
        fp = fp_by_ref(board).get(found_sym["reference"])
        if fp and fp.definition:
            from kipy.util.units import to_mm
            pcb_pos = [round(to_mm(fp.position.x), 3), round(to_mm(fp.position.y), 3)]
            for p in fp.definition.pads:
                if p.number and p.net and p.net.name:
                    pcb_nets_by_pad[p.number] = p.net.name
    except Exception:
        pass

    enriched_pins = [
        {
            **p,
            "pcb_net": pcb_nets_by_pad.get(p["number"], ""),
            **({"x_mm": sch_pin_xy[p["number"]][0], "y_mm": sch_pin_xy[p["number"]][1]} if p["number"] in sch_pin_xy else {}),
        }
        for p in sorted(pins, key=lambda x: (int(x["number"]) if x["number"].isdigit() else 9999, x["number"]))
    ]
    return json.dumps(
        {
            **found_sym,
            "rotation_deg": sch_rot,
            "pcb_pos_mm": pcb_pos,
            "pins": enriched_pins[:80],
        },
        separators=(",", ":"),
    )


def find_schematic_pcb_mismatches() -> str:
    """Cross-audit the project's .kicad_sch schematic against the live open .kicad_pcb for missing parts or Value drift."""
    _, sheets = _find_project_schematics()
    if not sheets:
        return json.dumps({"status": "error", "error": "No .kicad_sch files found."})

    sch_parts: dict[str, dict[str, str]] = {}
    for sp in sheets:
        d = _extract_schematic_data(sp)
        for s in d["symbols"]:
            sch_parts[s["reference"]] = {"value": s["value"], "footprint": s["footprint"], "sheet": s["sheet"]}

    _, board = connect()
    pcb_parts: dict[str, str] = {}
    for fp in board.get_footprints():
        ref = fp.reference_field.text.value if fp.reference_field else ""
        val = fp.value_field.text.value if fp.value_field else ""
        if ref:
            pcb_parts[ref] = val

    only_in_sch = sorted(set(sch_parts.keys()) - set(pcb_parts.keys()))
    only_in_pcb = sorted(set(pcb_parts.keys()) - set(sch_parts.keys()))
    value_mismatches = [
        {"reference": r, "sch_value": sch_parts[r]["value"], "pcb_value": pcb_parts[r]}
        for r in sorted(set(sch_parts.keys()) & set(pcb_parts.keys()))
        if sch_parts[r]["value"].strip() != pcb_parts[r].strip()
    ]
    return json.dumps(
        {
            "schematic_symbol_count": len(sch_parts),
            "pcb_footprint_count": len(pcb_parts),
            "in_sync": not (only_in_sch or only_in_pcb or value_mismatches),
            "missing_from_pcb": only_in_sch,
            "extra_on_pcb": only_in_pcb,
            "value_mismatches": value_mismatches,
        },
        separators=(",", ":"),
    )


def update_schematic_symbol_property(reference: str, property_name: str, new_value: str) -> str:
    """Update a property (e.g. Value, Footprint, MPN, LCSC, Datasheet) on a symbol in the .kicad_sch file.

    Creates a `.bak` backup alongside the schematic before modifying it.
    """
    _, sheets = _find_project_schematics()
    if not sheets:
        return json.dumps({"status": "error", "error": "No .kicad_sch files found."})

    ref_escaped = re.escape(reference.strip())
    prop_escaped = re.escape(property_name.strip())

    for sp in sheets:
        txt = sp.read_text(encoding="utf-8")
        # Locate symbol block containing (property "Reference" "<ref>"
        m_ref = re.search(rf'\(property\s+"Reference"\s+"{ref_escaped}"', txt)
        if not m_ref:
            continue
        # Walk backward to owning `(symbol` and forward to its balanced closing `)`
        start = txt.rfind("(symbol", 0, m_ref.start())
        if start < 0:
            continue
        depth = 0
        end = start
        for idx in range(start, len(txt)):
            if txt[idx] == "(":
                depth += 1
            elif txt[idx] == ")":
                depth -= 1
                if depth == 0:
                    end = idx + 1
                    break
        block = txt[start:end]
        pat = re.compile(rf'(\(property\s+"{prop_escaped}"\s+")([^"]*)(")')
        if not pat.search(block):
            return json.dumps(
                {"status": "error", "error": f"Property '{property_name}' not found on symbol '{reference}' in {sp.name}."}
            )
        old_val = pat.search(block).group(2)  # type: ignore[union-attr]
        new_block = pat.sub(rf"\g<1>{new_value}\g<3>", block, count=1)
        new_txt = txt[:start] + new_block + txt[end:]
        shutil.copy2(sp, sp.with_suffix(".kicad_sch.bak"))
        write_schematic(sp, new_txt)
        return json.dumps(
            {
                "status": "ok",
                "sheet": sp.name,
                "reference": reference,
                "property": property_name,
                "old_value": old_val,
                "new_value": new_value,
                "backup": sp.with_suffix(".kicad_sch.bak").name,
                "note": "If the Schematic Editor is open, KiCad Pilot reloads it (File -> Revert) to show the update.",
            },
            separators=(",", ":"),
        )

    return json.dumps({"status": "error", "error": f"Symbol '{reference}' not found in any schematic sheet."})


def run_schematic_erc() -> str:
    """Run KiCad Electrical Rules Check (ERC) on the active project's schematic via kicad-cli."""
    root, _ = _find_project_schematics()
    if root is None:
        return json.dumps({"status": "error", "error": "No root .kicad_sch found."})

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        out_json = Path(tf.name)
    try:
        subprocess.run(
            [KICAD_CLI, "sch", "erc", "--format", "json", "--severity-all", "-o", str(out_json), str(root)],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        rep = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}
    finally:
        out_json.unlink(missing_ok=True)

    violations = []
    by_type: dict[str, int] = {}
    for sheet in rep.get("sheets") or []:
        for v in sheet.get("violations") or []:
            vtype = v.get("type", "unknown")
            by_type[vtype] = by_type.get(vtype, 0) + 1
            if len(violations) < 25:
                violations.append(
                    {
                        "sheet": sheet.get("path", "/"),
                        "type": vtype,
                        "severity": v.get("severity", ""),
                        "description": v.get("description", ""),
                        "items": [it.get("description", "") for it in (v.get("items") or [])[:2]],
                    }
                )

    return json.dumps(
        {
            "schematic": root.name,
            "total_violations": sum(by_type.values()),
            "violations_by_type": by_type,
            "sample_violations": violations,
        },
        separators=(",", ":"),
    )


def render_schematic_preview_svgs(
    before_text: str,
    after_text: str,
    focus_refs: list[str] | None = None,
    sheet_name: str = "schematic.kicad_sch",
) -> dict[str, Any]:
    """Render a cropped KiCad Schematic SVG of the updated schematic with red highlight boxes around changed items."""
    with tempfile.TemporaryDirectory(prefix="kicad_sch_prev_") as td:
        tdir = Path(td)
        b_sch = tdir / "before.kicad_sch"
        a_sch = tdir / "after.kicad_sch"
        b_sch.write_text(before_text, encoding="utf-8")
        a_sch.write_text(after_text, encoding="utf-8")

        a_out = tdir / "a_svg"
        a_out.mkdir()
        r = subprocess.run(
            [KICAD_CLI, "sch", "export", "svg", "-o", str(a_out), str(a_sch)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if r.returncode != 0:
            return {"ok": False, "error": (r.stderr or r.stdout or "kicad-cli sch export svg failed").strip()}

        a_svgs = list(a_out.glob("*.svg"))
        if not a_svgs:
            return {"ok": False, "error": "kicad-cli did not produce schematic SVG output."}

        a_svg = a_svgs[0].read_text(encoding="utf-8", errors="replace")

        # Diff labels & symbols between before and after to draw crisp red highlight boxes + tight crop
        highlight_rects: list[tuple[float, float, float, float]] = []
        focus_pts: list[tuple[float, float]] = []
        try:
            b_data = _extract_schematic_data(b_sch)
            a_data = _extract_schematic_data(a_sch)
            wanted = set(focus_refs or [])
            for sym in a_data.get("symbols") or []:
                if sym.get("reference") in wanted:
                    at = sym.get("at_mm") or sym.get("pos") or sym.get("at")
                    if isinstance(at, (list, tuple)) and len(at) >= 2:
                        focus_pts.append((float(at[0]), float(at[1])))

            # Check for newly added symbols (e.g. duplicate_schematic_circuit, add_schematic_symbol)
            b_sym_refs = {str(s.get("reference") or "") for s in (b_data.get("symbols") or [])}
            added_sym_pts: list[tuple[float, float]] = []
            for sym in a_data.get("symbols") or []:
                ref = str(sym.get("reference") or "")
                if ref and ref not in b_sym_refs:
                    at = sym.get("at_mm") or sym.get("pos") or sym.get("at")
                    if isinstance(at, (list, tuple)) and len(at) >= 2:
                        pt = (float(at[0]), float(at[1]))
                        added_sym_pts.append(pt)
                        focus_pts.append(pt)

            # Find every label whose text changed or was newly added at (x, y)
            lbl_re = re.compile(
                r'\((?:global_label|hierarchical_label|label)\s+"([^"]+)"[\s\S]{0,160}?\(at\s+([-\d.]+)\s+([-\d.]+)'
            )
            b_lbl_by_pos: dict[tuple[float, float], set[str]] = {}
            for m in lbl_re.finditer(before_text):
                key = (round(float(m.group(2)), 2), round(float(m.group(3)), 2))
                b_lbl_by_pos.setdefault(key, set()).add(m.group(1))

            sym_cx = (sum(p[0] for p in focus_pts) / len(focus_pts)) if focus_pts else None
            changed_lbl_rects: list[tuple[float, float, float, float]] = []
            for m in lbl_re.finditer(after_text):
                ltxt = m.group(1)
                lx, ly = float(m.group(2)), float(m.group(3))
                key = (round(lx, 2), round(ly, 2))
                if ltxt and ltxt not in b_lbl_by_pos.get(key, set()):
                    box_w = max(7.5, len(ltxt) * 1.45 + 3.2)
                    box_h = 2.8
                    rx = (lx - box_w + 0.8) if (sym_cx is not None and lx < sym_cx) else (lx - 0.8)
                    changed_lbl_rects.append((rx, ly - box_h * 0.5, box_w, box_h))
                    focus_pts.append((lx, ly))

            # Build mini-boxes for all newly added symbols and changed labels, then cluster by proximity
            mini_boxes: list[tuple[float, float, float, float]] = []
            for px, py in added_sym_pts:
                mini_boxes.append((px - 8.5, py - 12.5, px + 8.5, py + 12.5))
            for rx, ry, rw, rh in changed_lbl_rects:
                mini_boxes.append((rx, ry, rx + rw, ry + rh))

            if mini_boxes:
                # Connected-components clustering: merge boxes within 18mm gap into one tight cluster box
                gap = 18.0
                n_b = len(mini_boxes)
                visited = [False] * n_b

                def _near(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
                    return not (a[2] + gap < b[0] or b[2] + gap < a[0] or a[3] + gap < b[1] or b[3] + gap < a[1])

                for i in range(n_b):
                    if visited[i]:
                        continue
                    stack = [i]
                    visited[i] = True
                    comp = []
                    while stack:
                        cur = stack.pop()
                        comp.append(mini_boxes[cur])
                        for j in range(n_b):
                            if not visited[j] and _near(mini_boxes[cur], mini_boxes[j]):
                                visited[j] = True
                                stack.append(j)
                    cx0 = min(b[0] for b in comp)
                    cy0 = min(b[1] for b in comp)
                    cx1 = max(b[2] for b in comp)
                    cy1 = max(b[3] for b in comp)
                    highlight_rects.append((cx0, cy0, cx1 - cx0, cy1 - cy0))
        except Exception:
            pass

        crop_vb: tuple[float, float, float, float] | None = None
        if focus_pts:
            m_vb = re.search(r'viewBox="([\d.-]+)\s+([\d.-]+)\s+([\d.-]+)\s+([\d.-]+)"', a_svg)
            sw = float(m_vb.group(3)) if m_vb else 508.0
            sh = float(m_vb.group(4)) if m_vb else 279.4
            pad_x, pad_y = 40.0, 34.0
            x0 = max(0.0, min(p[0] for p in focus_pts) - pad_x)
            y0 = max(0.0, min(p[1] for p in focus_pts) - pad_y)
            x1 = min(sw, max(p[0] for p in focus_pts) + pad_x)
            y1 = min(sh, max(p[1] for p in focus_pts) + pad_y)
            if (x1 - x0) >= 20.0 and (y1 - y0) >= 20.0:
                crop_vb = (x0, y0, x1 - x0, y1 - y0)

        # Strip XML/DOCTYPE preamble and <title> tooltip tag
        idx = a_svg.find("<svg")
        if idx >= 0:
            a_svg = a_svg[idx:]
        a_svg = re.sub(r"<title>.*?</title>", "", a_svg, flags=re.S)
        if crop_vb is not None:
            vb_str = f'viewBox="{crop_vb[0]:.2f} {crop_vb[1]:.2f} {crop_vb[2]:.2f} {crop_vb[3]:.2f}"'
            a_svg = re.sub(r'viewBox="[^"]*"', vb_str, a_svg, count=1)
        a_svg = re.sub(r'width="[^"]*"', 'width="100%"', a_svg, count=1)
        a_svg = re.sub(r'height="[^"]*"', 'height="auto"', a_svg, count=1)

        if highlight_rects:
            overlay = '<g id="antigravity-diff-boxes">' + "".join(
                f'<rect x="{rx:.2f}" y="{ry:.2f}" width="{rw:.2f}" height="{rh:.2f}" rx="0.7" '
                f'fill="rgba(239,68,68,0.13)" stroke="#ef4444" stroke-width="0.45"/>'
                for rx, ry, rw, rh in highlight_rects
            ) + "</g>"
            a_svg = a_svg.replace("</svg>", overlay + "</svg>", 1)

        return {
            "ok": True,
            "sheet": sheet_name,
            "after_svg": a_svg,
            "changed_box_count": len(highlight_rects),
        }


SCHEMATIC_TOOLS = [
    get_schematic_summary,
    inspect_schematic_part,
    find_schematic_pcb_mismatches,
    update_schematic_symbol_property,
    run_schematic_erc,
]
