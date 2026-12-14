"""KiCad 10 Schematic Authoring & Circuit Duplication Engine (`.kicad_sch` S-expression surgery).

Provides full schematic editing alongside live PCB IPC:
- `duplicate_schematic_circuit`: Duplicates a highlighted subcircuit (symbols + connected wires +
  junctions + labels + attached power symbols), auto-annotates references (`D11->D12`, `R24->R25`,
  `TP7->TP8`, `#PWR*`), mints fresh UUIDs, updates BOTH `property "Reference"` AND `(instances ...)`,
  auto-places into open whitespace on the 1.27mm grid if `dx/dy` omitted, and runs `kicad-cli sch erc`!
- `move_schematic_circuit`: Rigidly moves a circuit block + connected wires/labels/power symbols.
- `delete_schematic_items`: Deletes symbols & optional attached dangling wires/power symbols.
- `add_schematic_symbol`: Places a new symbol from any `lib_id` or existing template symbol in the sheet.
- `add_schematic_wire_and_label`: Draws grid-snapped wires and optional net/global/hierarchical labels.
- `rename_schematic_net_labels`: Byte-span renames net labels (globally or scoped near specific parts).
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from tools.ipc_client import KICAD_CLI
from tools.sch_guard import check_schematic_writable, write_schematic
from tools.schematic import _extract_schematic_data, _find_project_schematics

SCH_GRID_MM = 1.27  # Standard KiCad 50-mil schematic grid


def _snap_grid(val: float) -> float:
    return round(round(val / SCH_GRID_MM) * SCH_GRID_MM, 4)


def _iter_top_blocks(text: str) -> list[tuple[int, int, str, str]]:
    """Return list of `(start, end, tag, block_text)` for all depth-2 S-expr blocks inside `(kicad_sch ...)`."""
    out: list[tuple[int, int, str, str]] = []
    i = text.find("(kicad_sch")
    if i < 0:
        return out
    depth = 0
    start: int | None = None
    in_str = False
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == '"' and (i == 0 or text[i - 1] != "\\"):
            in_str = not in_str
        elif not in_str:
            if ch == "(":
                depth += 1
                if depth == 2:
                    start = i
            elif ch == ")":
                if depth == 2 and start is not None:
                    blk = text[start : i + 1]
                    m = re.match(r"\(([a-zA-Z0-9_]+)", blk)
                    tag = m.group(1) if m else ""
                    out.append((start, i + 1, tag, blk))
                    start = None
                depth -= 1
        i += 1
    return out


def _block_ref(blk: str) -> str:
    m = re.search(r'\(property\s+"Reference"\s+"([^"]+)"', blk)
    return m.group(1) if m else ""


def _block_origin(blk: str) -> tuple[float, float] | None:
    m = re.search(r"\(at\s+([\-0-9.]+)\s+([\-0-9.]+)", blk)
    return (float(m.group(1)), float(m.group(2))) if m else None


def _block_wire_pts(blk: str) -> list[tuple[float, float]]:
    return [(float(x), float(y)) for x, y in re.findall(r"\(xy\s+([\-0-9.]+)\s+([\-0-9.]+)\)", blk)]


def _all_refs_in_sheet(blocks: list[tuple[int, int, str, str]]) -> set[str]:
    refs: set[str] = set()
    for _, _, tag, blk in blocks:
        if tag == "symbol":
            r = _block_ref(blk)
            if r:
                refs.add(r)
    return refs


def _next_free_ref(ref: str, used: set[str]) -> str:
    """Allocate the next unused reference preserving prefix and zero-padding (e.g. D11->D12, #PWR04->#PWR05)."""
    m = re.match(r"^(#?[A-Za-z_]+)(\d+)$", ref)
    if not m:
        base = ref.rstrip("?") or "U"
        idx = 1
        while f"{base}{idx}" in used:
            idx += 1
        nxt = f"{base}{idx}"
        used.add(nxt)
        return nxt
    prefix, num_str = m.group(1), m.group(2)
    width = len(num_str) if num_str.startswith("0") else 0
    num = int(num_str) + 1
    while True:
        cand = f"{prefix}{str(num).zfill(width)}" if width else f"{prefix}{num}"
        if cand not in used:
            used.add(cand)
            return cand
        num += 1


def _shift_block_coords(blk: str, dx: float, dy: float) -> str:
    """Shift every `(at X Y ...)` and `(xy X Y)` coordinate inside an S-expression block by `(dx, dy)`."""
    def _repl_at(m: re.Match) -> str:
        x = round(float(m.group(1)) + dx, 4)
        y = round(float(m.group(2)) + dy, 4)
        rest = m.group(3) or ""
        return f"(at {x:g} {y:g}{rest})"

    def _repl_xy(m: re.Match) -> str:
        x = round(float(m.group(1)) + dx, 4)
        y = round(float(m.group(2)) + dy, 4)
        return f"(xy {x:g} {y:g})"

    blk = re.sub(r"\(at\s+([\-0-9.]+)\s+([\-0-9.]+)(\s+[^)]*)?\)", _repl_at, blk)
    blk = re.sub(r"\(xy\s+([\-0-9.]+)\s+([\-0-9.]+)\)", _repl_xy, blk)
    return blk


def _refresh_uuids(blk: str) -> str:
    return re.sub(r'\(uuid\s+"[^"]+"\)', lambda _: f'(uuid "{uuid.uuid4()}")', blk)


def _replace_symbol_reference(blk: str, old_ref: str, new_ref: str) -> str:
    """Update BOTH `(property "Reference" "...")` AND `(instances ... (reference "..."))` in KiCad 10."""
    blk = re.sub(
        r'(\(property\s+"Reference"\s+")' + re.escape(old_ref) + r'(")',
        rf"\g<1>{new_ref}\g<2>",
        blk,
        count=1,
    )
    blk = re.sub(
        r'(\(reference\s+")' + re.escape(old_ref) + r'(")',
        rf"\g<1>{new_ref}\g<2>",
        blk,
    )
    return blk


def _replace_symbol_value(blk: str, new_val: str) -> str:
    return re.sub(
        r'(\(property\s+"Value"\s+")[^"]*(")',
        lambda m: f"{m.group(1)}{new_val}{m.group(2)}",
        blk,
        count=1,
    )


def _replace_symbol_footprint(blk: str, new_fp: str) -> str:
    return re.sub(
        r'(\(property\s+"Footprint"\s+")[^"]*(")',
        lambda m: f"{m.group(1)}{new_fp}{m.group(2)}",
        blk,
        count=1,
    )


def _backup_schematic(sch_path: Path) -> Path:
    bdir = sch_path.parent / ".sch_backups"
    bdir.mkdir(exist_ok=True)
    bfile = bdir / f"{sch_path.stem}_{int(time.time() * 1000)}.kicad_sch"
    shutil.copy2(sch_path, bfile)
    return bfile


def _run_erc_count(sch_path: Path) -> dict[str, int]:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        out_j = Path(tf.name)
    try:
        subprocess.run(
            [KICAD_CLI, "sch", "erc", "--format", "json", "--severity-all", "-o", str(out_j), str(sch_path)],
            check=False,
            capture_output=True,
            timeout=30,
        )
        if not out_j.exists() or out_j.stat().st_size == 0:
            return {"errors": -1, "warnings": -1}
        rep = json.loads(out_j.read_text(encoding="utf-8"))
        errs, warns = 0, 0
        for sh in rep.get("sheets") or []:
            for v in sh.get("violations") or []:
                sev = str(v.get("severity", "")).lower()
                if sev == "error":
                    errs += 1
                elif sev == "warning":
                    warns += 1
        return {"errors": errs, "warnings": warns}
    except (FileNotFoundError, OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return {"errors": -1, "warnings": -1}
    finally:
        out_j.unlink(missing_ok=True)


def _collect_circuit_block_indices(
    blocks: list[tuple[int, int, str, str]],
    target_refs: set[str],
    include_connected_wires: bool = True,
    include_power_symbols: bool = True,
    include_labels: bool = True,
) -> list[int]:
    """Collect block indices for `target_refs` plus connected wires, junctions, labels, and power symbols."""
    selected_syms: list[int] = []
def _symbol_world_pins(raw: str, sym_blk: str) -> tuple[float, list[dict[str, Any]]]:
    """Return (rotation_deg, [{'number', 'name', 'x_mm', 'y_mm'}, ...]) for a placed symbol block."""
    m_lib = re.search(r'\(lib_id\s+"([^"]+)"\)', sym_blk)
    m_at = re.search(r"\(at\s+([-\d.]+)\s+([-\d.]+)(?:\s+([-\d.]+))?\)", sym_blk)
    if not m_lib or not m_at:
        return 0.0, []
    lib_id = m_lib.group(1)
    sx, sy = float(m_at.group(1)), float(m_at.group(2))
    rot = float(m_at.group(3)) if m_at.group(3) else 0.0
    m_mir = re.search(r"\(mirror\s+([xy])\)", sym_blk)
    mirror = m_mir.group(1) if m_mir else ""

    # Locate lib_symbols definition for lib_id
    ls_start = raw.find("(lib_symbols")
    if ls_start < 0:
        return rot, []
    pat = f'(symbol "{lib_id}"'
    pos = raw.find(pat, ls_start)
    if pos < 0:
        return rot, []
    depth = 0
    end = pos
    for k in range(pos, len(raw)):
        ch = raw[k]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                end = k + 1
                break
    lib_blk = raw[pos:end]

    rad = math.radians(rot)
    c, s = math.cos(rad), math.sin(rad)
    pins_out: list[dict[str, Any]] = []
    seen_nums: set[str] = set()
    for pm in re.finditer(r"\(pin\s+[a-zA-Z0-9_]+\s+[a-zA-Z0-9_]+", lib_blk):
        d2 = 0
        pend = pm.start()
        for k in range(pm.start(), len(lib_blk)):
            ch = lib_blk[k]
            if ch == "(":
                d2 += 1
            elif ch == ")":
                d2 -= 1
                if d2 == 0:
                    pend = k + 1
                    break
        pblk = lib_blk[pm.start():pend]
        pat_m = re.search(r"\(at\s+([-\d.]+)\s+([-\d.]+)", pblk)
        num_m = re.search(r'\(number\s+"([^"]*)"', pblk)
        name_m = re.search(r'\(name\s+"([^"]*)"', pblk)
        if not pat_m or not num_m:
            continue
        pnum = num_m.group(1)
        if pnum in seen_nums:
            continue
        seen_nums.add(pnum)
        lx, ly = float(pat_m.group(1)), float(pat_m.group(2))
        if mirror == "x":
            ly = -ly
        elif mirror == "y":
            lx = -lx
        # KiCad schematic lib Y points UP, sheet Y points DOWN
        rx = lx * c - ly * s
        ry = lx * s + ly * c
        wx = round(sx + rx, 3)
        wy = round(sy - ry, 3)
        pins_out.append({"number": pnum, "name": name_m.group(1) if name_m else "", "x_mm": wx, "y_mm": wy})
    pins_out.sort(key=lambda p: (int(p["number"]) if p["number"].isdigit() else 9999, p["number"]))
    return rot, pins_out


def _find_sheet_for_refs(sheets: list[Path], target_set: set[str]) -> Path | None:
    """Locate the schematic sheet containing any ref in `target_set` (including `#PWR*` power symbols)."""
    for sh in sheets:
        raw = sh.read_text(encoding="utf-8", errors="replace")
        if _all_refs_in_sheet(_iter_top_blocks(raw)) & target_set:
            return sh
    return None


def _collect_circuit_block_indices(
    blocks: list[tuple[int, int, str, str]],
    target_refs: set[str],
    include_connected_wires: bool,
    include_power_symbols: bool,
    include_labels: bool,
    raw: str = "",
    for_delete: bool = False,
) -> list[int]:
    selected_syms: list[int] = []
    other_sym_pts: list[tuple[float, float]] = []
    other_pin_pts: list[tuple[float, float]] = []
    seed_pts: list[tuple[float, float]] = []
    seed_pin_pts: list[tuple[float, float]] = []

    for idx, (_, _, tag, blk) in enumerate(blocks):
        if tag != "symbol":
            continue
        r = _block_ref(blk)
        org = _block_origin(blk)
        if r in target_refs:
            selected_syms.append(idx)
            if org:
                seed_pts.append(org)
            if raw:
                _, wpins = _symbol_world_pins(raw, blk)
                seed_pin_pts.extend((p["x_mm"], p["y_mm"]) for p in wpins)
        elif org and not r.startswith("#"):
            other_sym_pts.append(org)
            if raw:
                _, wpins = _symbol_world_pins(raw, blk)
                other_pin_pts.extend((p["x_mm"], p["y_mm"]) for p in wpins)

    if not selected_syms:
        return []

    chosen: set[int] = set(selected_syms)
    if not include_connected_wires:
        return sorted(chosen)

    all_seed = seed_pts + seed_pin_pts
    xs = [p[0] for p in all_seed]
    ys = [p[1] for p in all_seed]
    sym_box = (min(xs) - 7.0, min(ys) - 7.0, max(xs) + 7.0, max(ys) + 7.0)

    def _in_box(pt: tuple[float, float], box: tuple[float, float, float, float]) -> bool:
        return box[0] <= pt[0] <= box[2] and box[1] <= pt[1] <= box[3]

    def _on_seed_pin(pt: tuple[float, float]) -> bool:
        return any(math.hypot(pt[0] - sp[0], pt[1] - sp[1]) <= 0.25 for sp in seed_pin_pts)

    def _on_other_pin(pt: tuple[float, float]) -> bool:
        if other_pin_pts:
            return any(math.hypot(pt[0] - op[0], pt[1] - op[1]) <= 0.25 for op in other_pin_pts)
        return any(math.hypot(pt[0] - ox, pt[1] - oy) < 3.5 for ox, oy in other_sym_pts)

    def _near_other_sym(pt: tuple[float, float]) -> bool:
        if _on_seed_pin(pt):
            return False
        if other_pin_pts:
            return _on_other_pin(pt)
        return any(math.hypot(pt[0] - ox, pt[1] - oy) < 4.5 for ox, oy in other_sym_pts)

    wire_indices = [i for i, (_, _, tag, _) in enumerate(blocks) if tag == "wire"]
    wire_pts_map = {i: _block_wire_pts(blocks[i][3]) for i in wire_indices}

    def _pt_on_seg(pt: tuple[float, float], a: tuple[float, float], b: tuple[float, float], tol: float = 0.2) -> bool:
        vx, vy = b[0] - a[0], b[1] - a[1]
        l2 = vx * vx + vy * vy
        if l2 < 1e-9:
            return math.hypot(pt[0] - a[0], pt[1] - a[1]) <= tol
        t = max(0.0, min(1.0, ((pt[0] - a[0]) * vx + (pt[1] - a[1]) * vy) / l2))
        return math.hypot(pt[0] - (a[0] + t * vx), pt[1] - (a[1] + t * vy)) <= tol

    if for_delete and raw:
        # Exact shared-rail-safe deletion: keep any wire/junction/power/label connected to a surviving symbol's pin!
        surviving_wires: set[int] = set()
        surv_frontier: list[tuple[float, float]] = list(other_pin_pts)
        for wi in wire_indices:
            pts = wire_pts_map[wi]
            if len(pts) >= 2 and any(_pt_on_seg(op, pts[0], pts[-1]) for op in other_pin_pts):
                surviving_wires.add(wi)
                surv_frontier.extend(pts)
        changed = True
        while changed:
            changed = False
            for wi in wire_indices:
                if wi in surviving_wires:
                    continue
                pts = wire_pts_map[wi]
                if len(pts) < 2:
                    continue
                if any(_pt_on_seg(fp, pts[0], pts[-1]) for fp in surv_frontier) or any(
                    _pt_on_seg(p, wire_pts_map[sw][0], wire_pts_map[sw][-1])
                    for p in pts
                    for sw in surviving_wires
                    if len(wire_pts_map[sw]) >= 2
                ):
                    surviving_wires.add(wi)
                    surv_frontier.extend(pts)
                    changed = True

        # Only delete wires that touch a deleted symbol's pin/box AND are NOT part of any surviving symbol's net!
        del_frontier: list[tuple[float, float]] = list(seed_pin_pts)
        for wi in wire_indices:
            if wi in surviving_wires:
                continue
            pts = wire_pts_map[wi]
            if any(_on_seed_pin(p) or _in_box(p, sym_box) for p in pts):
                chosen.add(wi)
                del_frontier.extend(pts)
        changed = True
        while changed:
            changed = False
            for wi in wire_indices:
                if wi in chosen or wi in surviving_wires:
                    continue
                pts = wire_pts_map[wi]
                if any(math.hypot(p[0] - fp[0], p[1] - fp[1]) <= 0.2 for p in pts for fp in del_frontier):
                    chosen.add(wi)
                    del_frontier.extend(pts)
                    changed = True

        def _touches_surviving(pt: tuple[float, float]) -> bool:
            return any(
                len(wire_pts_map[sw]) >= 2 and _pt_on_seg(pt, wire_pts_map[sw][0], wire_pts_map[sw][-1], tol=0.35)
                for sw in surviving_wires
            ) or _on_other_pin(pt)

        for idx, (_, _, tag, blk) in enumerate(blocks):
            if idx in chosen:
                continue
            org = _block_origin(blk)
            if org is None or _touches_surviving(org):
                continue
            touches_del = any(math.hypot(org[0] - fp[0], org[1] - fp[1]) <= 0.35 for fp in del_frontier)
            if tag == "junction" and touches_del:
                chosen.add(idx)
            elif include_labels and tag in ("label", "global_label", "hierarchical_label") and touches_del:
                chosen.add(idx)
            elif include_power_symbols and tag == "symbol" and _block_ref(blk).startswith("#") and touches_del:
                chosen.add(idx)
        return sorted(chosen)

    # Seed wires whose endpoints lie directly on a target symbol's pin (falling back to sym_box only if pins unavailable)
    frontier_pts: list[tuple[float, float]] = []
    for wi in wire_indices:
        pts = wire_pts_map[wi]
        if seed_pin_pts:
            if any(_on_seed_pin(p) for p in pts) and not any(_on_other_pin(p) for p in pts):
                chosen.add(wi)
                frontier_pts.extend(pts)
        elif any(_in_box(p, sym_box) for p in pts) and not any(_near_other_sym(p) for p in pts):
            chosen.add(wi)
            frontier_pts.extend(pts)

    # BFS expand along directly touching wires (without jumping into unrelated non-power symbols)
    changed = True
    while changed:
        changed = False
        for wi in wire_indices:
            if wi in chosen:
                continue
            pts = wire_pts_map[wi]
            if any(_near_other_sym(p) for p in pts):
                continue
            if any(
                math.hypot(p[0] - fp[0], p[1] - fp[1]) <= 0.2
                for p in pts
                for fp in frontier_pts
            ):
                chosen.add(wi)
                frontier_pts.extend(pts)
                changed = True

    # Include junctions, labels, and power symbols touching our wire frontier or symbol box
    all_pts = seed_pts + frontier_pts
    for idx, (_, _, tag, blk) in enumerate(blocks):
        if idx in chosen:
            continue
        org = _block_origin(blk)
        if org is None:
            continue
        touches_wire = any(math.hypot(org[0] - fp[0], org[1] - fp[1]) <= 0.35 for fp in frontier_pts)
        near_seed = any(math.hypot(org[0] - sp[0], org[1] - sp[1]) <= 6.5 for sp in seed_pts)
        if tag == "junction" and (touches_wire or any(math.hypot(org[0] - p[0], org[1] - p[1]) <= 0.35 for p in all_pts)):
            chosen.add(idx)
        elif include_labels and tag in ("label", "global_label", "hierarchical_label") and (touches_wire or near_seed):
            chosen.add(idx)
        elif include_power_symbols and tag == "symbol" and _block_ref(blk).startswith("#"):
            if touches_wire or any(math.hypot(org[0] - p[0], org[1] - p[1]) <= 4.0 for p in all_pts):
                chosen.add(idx)

    return sorted(chosen)


_STANDARD_PAPERS: dict[str, tuple[float, float]] = {
    "A4": (297.0, 210.0),
    "A3": (420.0, 297.0),
    "A2": (594.0, 420.0),
    "A1": (841.0, 594.0),
    "A0": (1189.0, 841.0),
    "A": (279.4, 215.9),
    "B": (431.8, 279.4),
    "C": (558.8, 431.8),
    "D": (863.6, 558.8),
    "E": (1117.6, 863.6),
    "USLetter": (279.4, 215.9),
    "USLegal": (355.6, 215.9),
    "USLedger": (431.8, 279.4),
}

_NEXT_PAPER: dict[str, str] = {
    "A4": "A3",
    "A3": "A2",
    "A2": "A1",
    "A1": "A0",
    "A": "B",
    "B": "C",
    "C": "D",
    "D": "E",
    "USLetter": "USLedger",
    "USLegal": "USLedger",
    "USLedger": "C",
}


def _parse_paper_size(raw: str) -> tuple[str, float, float, bool]:
    """Return (paper_name, width_mm, height_mm, is_portrait) from `(paper ...)` in `.kicad_sch`."""
    m_user = re.search(r'\(paper\s+"User"\s+([\d.]+)\s+([\d.]+)(\s+portrait)?\)', raw)
    if m_user:
        w, h = float(m_user.group(1)), float(m_user.group(2))
        portrait = bool(m_user.group(3))
        return ("User", (h, w)[0] if portrait else w, (w, h)[0] if portrait else h, portrait)
    m_std = re.search(r'\(paper\s+"([^"]+)"(\s+portrait)?\)', raw)
    if m_std:
        name = m_std.group(1)
        portrait = bool(m_std.group(2))
        w, h = _STANDARD_PAPERS.get(name, (420.0, 297.0))
        return (name, h if portrait else w, w if portrait else h, portrait)
    return ("A3", 420.0, 297.0, False)


def _expand_paper_in_raw(raw: str) -> tuple[str, str | None, float, float]:
    """Upgrade `(paper ...)` to the next larger sheet size. Returns (new_raw, resize_note, new_w, new_h)."""
    name, w, h, portrait = _parse_paper_size(raw)
    if name == "User":
        nw, nh = round(w + 101.6, 2), round(h + 76.2, 2)
        p_str = " portrait" if portrait else ""
        new_raw = re.sub(
            r'\(paper\s+"User"\s+[\d.]+\s+[\d.]+(?:\s+portrait)?\)',
            f'(paper "User" {nw} {nh}{p_str})',
            raw,
            count=1,
        )
        return new_raw, f"User {w:.0f}x{h:.0f} -> {nw:.0f}x{nh:.0f} mm", nw, nh
    nxt = _NEXT_PAPER.get(name)
    if nxt:
        nw, nh = _STANDARD_PAPERS[nxt]
        if portrait:
            nw, nh = nh, nw
        p_str = " portrait" if portrait else ""
        new_raw = re.sub(
            r'\(paper\s+"[^"]+"(?:\s+portrait)?\)',
            f'(paper "{nxt}"{p_str})',
            raw,
            count=1,
        )
        return new_raw, f"{name} -> {nxt} ({nw:.0f}x{nh:.0f} mm)", nw, nh
    # Already A0/E -> expand as User
    nw, nh = round(w + 127.0, 2), round(h + 101.6, 2)
    new_raw = re.sub(
        r'\(paper\s+"[^"]+"(?:\s+portrait)?\)',
        f'(paper "User" {nw} {nh})',
        raw,
        count=1,
    )
    return new_raw, f"{name} -> User {nw:.0f}x{nh:.0f} mm", nw, nh


def _choose_open_offset(
    blocks: list[tuple[int, int, str, str]],
    chosen_indices: list[int],
    sheet_w: float = 420.0,
    sheet_h: float = 297.0,
) -> tuple[float, float, bool]:
    """Auto-find clean open whitespace inside sheet borders (avoiding title block & existing circuitry).

    Returns `(dx, dy, needs_sheet_expand)`.
    """
    sel_pts: list[tuple[float, float]] = []
    other_pts: list[tuple[float, float]] = []
    chosen_set = set(chosen_indices)
    for idx, (_, _, tag, blk) in enumerate(blocks):
        if tag not in ("symbol", "wire", "label", "global_label", "hierarchical_label"):
            continue
        pts = _block_wire_pts(blk) if tag == "wire" else ([_block_origin(blk)] if _block_origin(blk) else [])
        pts = [p for p in pts if p is not None]
        if idx in chosen_set:
            sel_pts.extend(pts)
        else:
            other_pts.extend(pts)

    if not sel_pts:
        return (0.0, 25.4, False)
    x0, x1 = min(p[0] for p in sel_pts), max(p[0] for p in sel_pts)
    y0, y1 = min(p[1] for p in sel_pts), max(p[1] for p in sel_pts)
    w = max(12.7, (x1 - x0) + 10.16)
    h = max(12.7, (y1 - y0) + 10.16)

    margin = 14.0
    pad = 5.08
    # Title block in bottom-right corner of KiCad schematic frame (~115mm x 42mm)
    tb_x0, tb_y0 = sheet_w - 118.0, sheet_h - 46.0

    # Treat BOTH existing other circuitry AND the source circuit itself as obstacles so we NEVER overlap the original!
    occupied_pts = other_pts + sel_pts

    def _fits(dx: float, dy: float, sw: float, sh: float) -> bool:
        nx0, ny0 = x0 + dx - pad, y0 + dy - pad
        nx1, ny1 = x1 + dx + pad, y1 + dy + pad
        if nx0 < margin or ny0 < margin or nx1 > sw - margin or ny1 > sh - margin:
            return False
        # Avoid overlapping the bottom-right title block
        if nx1 > (sw - 118.0) and ny1 > (sh - 46.0):
            return False
        return not any(nx0 <= ox <= nx1 and ny0 <= oy <= ny1 for ox, oy in occupied_pts)

    # 1) Try nearby clean offsets first (right, below, above, left, diagonals)
    step_y = _snap_grid(h + 7.62)
    step_x = _snap_grid(w + 10.16)
    candidates = [
        (0.0, step_y),
        (step_x, 0.0),
        (0.0, -step_y),
        (-step_x, 0.0),
        (step_x, step_y),
        (step_x, -step_y),
        (-step_x, step_y),
        (-step_x, -step_y),
        (0.0, _snap_grid(step_y * 2)),
        (_snap_grid(step_x * 2), 0.0),
    ]
    for dx, dy in candidates:
        if _fits(dx, dy, sheet_w, sheet_h):
            return (_snap_grid(dx), _snap_grid(dy), False)

    # 2) Full-sheet empty-space scan on a 12.7mm grid, picking the closest open slot to the source circuit!
    grid_hits: list[tuple[float, float, float]] = []
    cx_src, cy_src = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    gx = margin + pad
    while gx + (x1 - x0) + pad <= sheet_w - margin:
        gy = margin + pad
        while gy + (y1 - y0) + pad <= sheet_h - margin:
            dx = _snap_grid(gx - x0)
            dy = _snap_grid(gy - y0)
            if _fits(dx, dy, sheet_w, sheet_h):
                dist = math.hypot((cx_src + dx) - cx_src, (cy_src + dy) - cy_src)
                grid_hits.append((dist, dx, dy))
            gy += 12.7
        gx += 12.7
    if grid_hits:
        grid_hits.sort(key=lambda t: t[0])
        _, best_dx, best_dy = grid_hits[0]
        return (best_dx, best_dy, False)

    # 3) No empty space left on current sheet -> signal caller to expand sheet size!
    return (_snap_grid(step_x), 0.0, True)


def duplicate_schematic_circuit(
    references: list[str],
    dx_mm: float | None = None,
    dy_mm: float | None = None,
    include_connected_wires: bool = True,
    include_power_symbols: bool = True,
    include_labels: bool = True,
    net_rename_map: dict[str, str] | None = None,
    value_overrides: dict[str, str] | None = None,
    sheet_name: str | None = None,
) -> str:
    """Duplicate a highlighted schematic circuit (symbols + connected wires + junctions + labels + power symbols)
    directly in `.kicad_sch` with automatic reference annotation, fresh UUIDs, open-space placement, and ERC check!

    Args:
        references: Symbol references to duplicate (e.g. `['D11', 'R24', 'TP7']`).
        dx_mm: Optional horizontal offset in mm (snapped to 1.27mm grid). Auto-placed in open space if omitted.
        dy_mm: Optional vertical offset in mm (snapped to 1.27mm grid). Auto-placed in open space if omitted.
        include_connected_wires: Also duplicate directly-connected wires & junctions (default True).
        include_power_symbols: Also duplicate attached power symbols like `+3.3V`, `GND` (default True).
        include_labels: Also duplicate attached local/global/hierarchical net labels (default True).
        net_rename_map: Optional `{old_label: new_label}` to rename labels on the duplicated copy.
        value_overrides: Optional `{orig_ref: new_value}` to override values on the duplicated copy.
        sheet_name: Optional schematic filename if multi-sheet project.
    """
    if not references:
        return json.dumps({"status": "error", "error": "Provide at least one symbol reference in `references`."})

    root, sheets = _find_project_schematics()
    if not sheets:
        return json.dumps({"status": "error", "error": "No .kicad_sch file found in project."})

    target_set = set(references)
    sch_path = None
    for sh in sheets:
        if sheet_name and sheet_name.lower() not in sh.name.lower():
            continue
        d = _extract_schematic_data(sh)
        if any(s["reference"] in target_set for s in d["symbols"]):
            sch_path = sh
            break
    if sch_path is None:
        return json.dumps({"status": "error", "error": f"None of {references} found in project schematics."})

    raw = sch_path.read_text(encoding="utf-8")
    blocks = _iter_top_blocks(raw)
    chosen = _collect_circuit_block_indices(
        blocks, target_set, include_connected_wires, include_power_symbols, include_labels
    )
    if not chosen:
        return json.dumps({"status": "error", "error": f"Could not locate S-expression blocks for {references}."})

    _, sheet_w, sheet_h, _ = _parse_paper_size(raw)
    sheet_resized: str | None = None
    if dx_mm is None and dy_mm is None:
        dx, dy, needs_expand = _choose_open_offset(blocks, chosen, sheet_w=sheet_w, sheet_h=sheet_h)
        if needs_expand:
            raw, sheet_resized, new_w, new_h = _expand_paper_in_raw(raw)
            blocks = _iter_top_blocks(raw)
            chosen = _collect_circuit_block_indices(
                blocks, target_set, include_connected_wires, include_power_symbols, include_labels
            )
            dx, dy, _ = _choose_open_offset(blocks, chosen, sheet_w=new_w, sheet_h=new_h)
    else:
        dx = _snap_grid(float(dx_mm or 0.0))
        dy = _snap_grid(float(dy_mm or 0.0))

    used_refs = _all_refs_in_sheet(blocks)
    val_map = value_overrides or {}
    net_map = net_rename_map or {}

    new_blocks: list[str] = []
    ref_mapping: dict[str, str] = {}
    power_mapping: dict[str, str] = {}
    wires_copied = 0
    junctions_copied = 0
    labels_copied = 0

    for idx in chosen:
        _, _, tag, blk = blocks[idx]
        nb = _refresh_uuids(_shift_block_coords(blk, dx, dy))
        if tag == "symbol":
            orig_r = _block_ref(blk)
            new_r = _next_free_ref(orig_r, used_refs)
            nb = _replace_symbol_reference(nb, orig_r, new_r)
            if orig_r in val_map:
                nb = _replace_symbol_value(nb, str(val_map[orig_r]))
            if orig_r.startswith("#"):
                power_mapping[orig_r] = new_r
            else:
                ref_mapping[orig_r] = new_r
        elif tag == "wire":
            wires_copied += 1
        elif tag == "junction":
            junctions_copied += 1
        elif tag in ("label", "global_label", "hierarchical_label"):
            labels_copied += 1
            for old_n, new_n in net_map.items():
                nb = re.sub(
                    r'(\((?:label|global_label|hierarchical_label)\s+")' + re.escape(old_n) + r'(")',
                    rf"\g<1>{new_n}\g<2>",
                    nb,
                    count=1,
                )
        new_blocks.append("\t" + nb)

    # Insert cleanly before the final `(sheet_instances ...)` or closing `)` of `(kicad_sch ...)`
    insert_pos = raw.rfind("(sheet_instances")
    if insert_pos < 0:
        insert_pos = raw.rfind(")")
    else:
        # Back up to start of line
        nl = raw.rfind("\n", 0, insert_pos)
        insert_pos = nl + 1 if nl >= 0 else insert_pos

    backup = _backup_schematic(sch_path)
    erc_before = _run_erc_count(sch_path)
    updated = raw[:insert_pos] + "\n".join(new_blocks) + "\n" + raw[insert_pos:]
    write_schematic(sch_path, updated)
    erc_after = _run_erc_count(sch_path)

    return json.dumps(
        {
            "status": "ok",
            "schematic": str(sch_path),
            "backup": str(backup),
            "offset_mm": [dx, dy],
            "duplicated_symbols": ref_mapping,
            "duplicated_power_symbols": power_mapping,
            "wires_copied": wires_copied,
            "junctions_copied": junctions_copied,
            "labels_copied": labels_copied,
            "erc_before": erc_before,
            "erc_after": erc_after,
            "next_step": "In KiCad Schematic Editor, click File -> Revert to reload the new circuit visually (then F8 in PCB Editor to sync footprints, or Reject in Review Changes to undo).",
        },
        indent=2,
    )


def move_schematic_circuit(
    references: list[str],
    dx_mm: float,
    dy_mm: float,
    include_connected_wires: bool = True,
    include_power_symbols: bool = True,
    include_labels: bool = True,
) -> str:
    """Move a group of schematic symbols (plus connected wires/junctions/labels/power symbols) on the 1.27mm grid."""
    if not references:
        return json.dumps({"status": "error", "error": "Provide at least one reference."})
    _, sheets = _find_project_schematics()
    target_set = set(references)
    sch_path = _find_sheet_for_refs(sheets, target_set)
    if sch_path is None:
        return json.dumps({"status": "error", "error": f"None of {references} found in project schematics."})

    raw = sch_path.read_text(encoding="utf-8")
    blocks = _iter_top_blocks(raw)
    chosen = _collect_circuit_block_indices(
        blocks, target_set, include_connected_wires, include_power_symbols, include_labels, raw=raw
    )
    if not chosen:
        return json.dumps({"status": "error", "error": "No matching schematic blocks found."})

    dx, dy = _snap_grid(dx_mm), _snap_grid(dy_mm)
    backup = _backup_schematic(sch_path)
    out = raw
    for idx in sorted(chosen, reverse=True):
        s, e, _, blk = blocks[idx]
        out = out[:s] + _shift_block_coords(blk, dx, dy) + out[e:]
    write_schematic(sch_path, out)
    return json.dumps(
        {
            "status": "ok",
            "schematic": str(sch_path),
            "backup": str(backup),
            "offset_mm": [dx, dy],
            "blocks_moved": len(chosen),
            "erc_after": _run_erc_count(sch_path),
            "next_step": "Click File -> Revert in KiCad Schematic Editor to refresh the canvas.",
        },
        indent=2,
    )


def delete_schematic_items(
    references: list[str],
    delete_connected_wires: bool = True,
) -> str:
    """Delete specified symbol references (and optionally their directly-connected wires/power symbols) from `.kicad_sch`."""
    if not references:
        return json.dumps({"status": "error", "error": "Provide at least one reference."})
    _, sheets = _find_project_schematics()
    target_set = set(references)
    sch_path = _find_sheet_for_refs(sheets, target_set)
    if sch_path is None:
        return json.dumps({"status": "error", "error": f"None of {references} found in project schematics."})

    raw = sch_path.read_text(encoding="utf-8")
    blocks = _iter_top_blocks(raw)
    chosen = _collect_circuit_block_indices(
        blocks, target_set, include_connected_wires=delete_connected_wires, include_power_symbols=delete_connected_wires, include_labels=delete_connected_wires, raw=raw, for_delete=True
    )
    if not chosen:
        return json.dumps({"status": "error", "error": "No matching schematic items found."})

    backup = _backup_schematic(sch_path)
    out = raw
    for idx in sorted(chosen, reverse=True):
        s, e, _, _ = blocks[idx]
        # Clean leading whitespace/newline
        ls = out.rfind("\n", 0, s)
        start_cut = ls if ls >= 0 else s
        out = out[:start_cut] + out[e:]
    write_schematic(sch_path, out)
    return json.dumps(
        {
            "status": "ok",
            "schematic": str(sch_path),
            "backup": str(backup),
            "blocks_deleted": len(chosen),
            "erc_after": _run_erc_count(sch_path),
            "next_step": "Click File -> Revert in KiCad Schematic Editor to refresh the canvas.",
        },
        indent=2,
    )


def add_schematic_symbol(
    template_ref: str,
    x_mm: float,
    y_mm: float,
    reference: str | None = None,
    value: str | None = None,
    footprint: str | None = None,
) -> str:
    """Add a new schematic symbol at `(x_mm, y_mm)` (1.27mm grid-snapped) by cloning any existing symbol template in the schematic.

    Args:
        template_ref: Existing symbol reference whose `lib_id` & symbol geometry to clone (e.g. 'R24', 'C16', 'D11').
        x_mm: Target X position in mm.
        y_mm: Target Y position in mm.
        reference: Optional explicit reference (auto-annotates to next free number if omitted).
        value: Optional new value (e.g. '10k', '100nF').
        footprint: Optional footprint override.
    """
    _, sheets = _find_project_schematics()
    sch_path = next(
        (sh for sh in sheets if any(s["reference"] == template_ref for s in _extract_schematic_data(sh)["symbols"])),
        None,
    )
    if sch_path is None:
        return json.dumps({"status": "error", "error": f"Template symbol '{template_ref}' not found in project schematics."})

    raw = sch_path.read_text(encoding="utf-8")
    blocks = _iter_top_blocks(raw)
    tmpl = next((blk for _, _, tag, blk in blocks if tag == "symbol" and _block_ref(blk) == template_ref), None)
    if tmpl is None:
        return json.dumps({"status": "error", "error": f"Block for '{template_ref}' not found."})

    org = _block_origin(tmpl) or (0.0, 0.0)
    dx = _snap_grid(x_mm - org[0])
    dy = _snap_grid(y_mm - org[1])
    used_refs = _all_refs_in_sheet(blocks)
    new_ref = reference if (reference and reference not in used_refs) else _next_free_ref(template_ref, used_refs)

    nb = _refresh_uuids(_shift_block_coords(tmpl, dx, dy))
    nb = _replace_symbol_reference(nb, template_ref, new_ref)
    if value is not None:
        nb = _replace_symbol_value(nb, value)
    if footprint is not None:
        nb = _replace_symbol_footprint(nb, footprint)

    insert_pos = raw.rfind("(sheet_instances")
    if insert_pos < 0:
        insert_pos = raw.rfind(")")
    else:
        nl = raw.rfind("\n", 0, insert_pos)
        insert_pos = nl + 1 if nl >= 0 else insert_pos

    backup = _backup_schematic(sch_path)
    new_raw = raw[:insert_pos] + "\t" + nb + "\n" + raw[insert_pos:]
    write_schematic(sch_path, new_raw)
    rot_deg, pins_xy = _symbol_world_pins(new_raw, nb)
    return json.dumps(
        {
            "status": "ok",
            "schematic": str(sch_path),
            "backup": str(backup),
            "added_reference": new_ref,
            "at_mm": [_snap_grid(org[0] + dx), _snap_grid(org[1] + dy)],
            "rotation_deg": rot_deg,
            "pins_xy_mm": pins_xy,
            "value": value,
            "erc_after": _run_erc_count(sch_path),
            "next_step": "Click File -> Revert in KiCad Schematic Editor to refresh the canvas.",
        },
        indent=2,
    )


def add_schematic_wire_and_label(
    x1_mm: float,
    y1_mm: float,
    x2_mm: float,
    y2_mm: float,
    label_name: str | None = None,
    label_kind: str = "label",
    sheet_name: str | None = None,
) -> str:
    """Add an orthogonal wire (auto-splits into L-bend if diagonal) and optional net label on the 1.27mm schematic grid."""
    root, sheets = _find_project_schematics()
    sch_path = next((s for s in sheets if sheet_name and sheet_name.lower() in s.name.lower()), root)
    if sch_path is None:
        return json.dumps({"status": "error", "error": "No .kicad_sch file found."})

    x1, y1, x2, y2 = _snap_grid(x1_mm), _snap_grid(y1_mm), _snap_grid(x2_mm), _snap_grid(y2_mm)
    segs = [(x1, y1, x2, y2)] if (abs(x1 - x2) < 0.01 or abs(y1 - y2) < 0.01) else [(x1, y1, x2, y1), (x2, y1, x2, y2)]

    snippets = []
    for ax, ay, bx, by in segs:
        snippets.append(
            f'\t(wire\n\t\t(pts (xy {ax:g} {ay:g}) (xy {bx:g} {by:g}))\n'
            f'\t\t(stroke (width 0) (type default))\n'
            f'\t\t(uuid "{uuid.uuid4()}")\n\t)'
        )
    if label_name:
        lk = label_kind if label_kind in ("label", "global_label", "hierarchical_label") else "label"
        shape_line = "\t\t(shape bidirectional)\n" if lk != "label" else ""
        snippets.append(
            f'\t({lk} "{label_name}"\n{shape_line}'
            f'\t\t(at {x2:g} {y2:g} 0)\n'
            f'\t\t(effects (font (size 1.27 1.27)) (justify left bottom))\n'
            f'\t\t(uuid "{uuid.uuid4()}")\n\t)'
        )

    raw = sch_path.read_text(encoding="utf-8")
    insert_pos = raw.rfind("(sheet_instances")
    if insert_pos < 0:
        insert_pos = raw.rfind(")")
    else:
        nl = raw.rfind("\n", 0, insert_pos)
        insert_pos = nl + 1 if nl >= 0 else insert_pos

    backup = _backup_schematic(sch_path)
    write_schematic(sch_path, raw[:insert_pos] + "\n".join(snippets) + "\n" + raw[insert_pos:])
    return json.dumps(
        {
            "status": "ok",
            "schematic": str(sch_path),
            "backup": str(backup),
            "wire_segments_added": len(segs),
            "label_added": label_name,
            "erc_after": _run_erc_count(sch_path),
            "next_step": "Click File -> Revert in KiCad Schematic Editor to refresh the canvas.",
        },
        indent=2,
    )


def rename_schematic_net_labels(
    old_net: str,
    new_net: str,
    near_references: list[str] | None = None,
    radius_mm: float = 45.0,
) -> str:
    """Byte-span rename net labels in `.kicad_sch` (globally, or scoped within `radius_mm` of `near_references`)."""
    _, sheets = _find_project_schematics()
    if not sheets:
        return json.dumps({"status": "error", "error": "No .kicad_sch file found."})
    # Multi-sheet edit: validate every sheet up front so a refusal never leaves a partial rename.
    check_schematic_writable(sheets)

    renamed_total = 0
    touched_sheets = []
    for sh in sheets:
        raw = sh.read_text(encoding="utf-8")
        data = _extract_schematic_data(sh)
        anchors = [
            tuple(s["at_mm"]) for s in data["symbols"]
            if near_references and s["reference"] in set(near_references)
        ]
        if near_references and not anchors:
            continue
        lbl_re = re.compile(
            r'(\((?:label|global_label|hierarchical_label)\s+")(' + re.escape(old_net) + r')("\s*(?:\(shape[^)]+\)\s*)?\(at\s+([\-0-9.]+)\s+([\-0-9.]+))'
        )
        hits = []
        for m in lbl_re.finditer(raw):
            lx, ly = float(m.group(4)), float(m.group(5))
            if not anchors or any(math.hypot(lx - ax, ly - ay) <= radius_mm for ax, ay in anchors):
                hits.append((m.start(2), m.end(2)))
        if hits:
            _backup_schematic(sh)
            out = raw
            for s, e in sorted(hits, key=lambda t: t[0], reverse=True):
                out = out[:s] + new_net + out[e:]
            write_schematic(sh, out, check=False)
            renamed_total += len(hits)
            touched_sheets.append(sh.name)

    return json.dumps(
        {
            "status": "ok",
            "old_net": old_net,
            "new_net": new_net,
            "labels_renamed": renamed_total,
            "sheets_updated": touched_sheets,
            "next_step": "Click File -> Revert in KiCad Schematic Editor to refresh the canvas.",
        },
        indent=2,
    )


def add_schematic_wires_batch(
    wires: list[dict[str, Any]],
    sheet_name: str | None = None,
) -> str:
    """Add multiple orthogonal wires and optional net labels in ONE guarded schematic write + ONE ERC check.

    Replaces N individual `add_schematic_wire_and_label` calls with a single fast atomic write.

    Args:
        wires: List of dicts, each with `x1_mm`, `y1_mm`, `x2_mm`, `y2_mm`, and optional
            `label_name` (str), `label_kind` ('label' | 'global_label' | 'hierarchical_label'),
            and `label_at` ('end' | 'start' | 'mid'; default 'end' places the label at `(x2_mm, y2_mm)`).
        sheet_name: Optional target sheet filename substring (defaults to root schematic).
    """
    if not wires:
        return json.dumps({"status": "error", "error": "Provide at least one wire entry in `wires`."})

    root, sheets = _find_project_schematics()
    sch_path = next((s for s in sheets if sheet_name and sheet_name.lower() in s.name.lower()), root)
    if sch_path is None:
        return json.dumps({"status": "error", "error": "No .kicad_sch file found."})

    snippets: list[str] = []
    seg_count = 0
    labels_added: list[str] = []
    for w in wires:
        x1, y1 = _snap_grid(float(w["x1_mm"])), _snap_grid(float(w["y1_mm"]))
        x2, y2 = _snap_grid(float(w["x2_mm"])), _snap_grid(float(w["y2_mm"]))
        segs = [(x1, y1, x2, y2)] if (abs(x1 - x2) < 0.01 or abs(y1 - y2) < 0.01) else [(x1, y1, x2, y1), (x2, y1, x2, y2)]
        for ax, ay, bx, by in segs:
            snippets.append(
                f'\t(wire\n\t\t(pts (xy {ax:g} {ay:g}) (xy {bx:g} {by:g}))\n'
                f'\t\t(stroke (width 0) (type default))\n'
                f'\t\t(uuid "{uuid.uuid4()}")\n\t)'
            )
            seg_count += 1
        label_name = w.get("label_name")
        if label_name:
            lk = w.get("label_kind") if w.get("label_kind") in ("label", "global_label", "hierarchical_label") else "label"
            lat = str(w.get("label_at") or "end").lower()
            if lat == "start":
                lx, ly = x1, y1
            elif lat == "mid":
                lx, ly = _snap_grid(0.5 * (x1 + x2)), _snap_grid(0.5 * (y1 + y2))
            else:
                lx, ly = x2, y2
            shape_line = "\t\t(shape bidirectional)\n" if lk != "label" else ""
            snippets.append(
                f'\t({lk} "{label_name}"\n{shape_line}'
                f'\t\t(at {lx:g} {ly:g} 0)\n'
                f'\t\t(effects (font (size 1.27 1.27)) (justify left bottom))\n'
                f'\t\t(uuid "{uuid.uuid4()}")\n\t)'
            )
            labels_added.append(str(label_name))

    raw = sch_path.read_text(encoding="utf-8")
    insert_pos = raw.rfind("(sheet_instances")
    if insert_pos < 0:
        insert_pos = raw.rfind(")")
    else:
        nl = raw.rfind("\n", 0, insert_pos)
        insert_pos = nl + 1 if nl >= 0 else insert_pos

    backup = _backup_schematic(sch_path)
    write_schematic(sch_path, raw[:insert_pos] + "\n".join(snippets) + "\n" + raw[insert_pos:])
    return json.dumps(
        {
            "status": "ok",
            "schematic": str(sch_path),
            "backup": str(backup),
            "wire_segments_added": seg_count,
            "labels_added": labels_added,
            "erc_after": _run_erc_count(sch_path),
        },
        indent=2,
    )


SCHEMATIC_EDIT_TOOLS = [
    duplicate_schematic_circuit,
    move_schematic_circuit,
    delete_schematic_items,
    add_schematic_symbol,
    add_schematic_wire_and_label,
    add_schematic_wires_batch,
    rename_schematic_net_labels,
]
