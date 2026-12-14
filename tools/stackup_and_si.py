"""Board Stackup S-Expr Parser, Controlled-Impedance / IPC-2152 Solvers & Reference-Plane Audit.

Provides pure-Python electromagnetic and thermal solvers plus two MCP tools:
- `parse_board_stackup`: Parses KiCad 8/9/10 `(setup (stackup ...))` blocks with JLCPCB 2L/4L fallbacks.
- `solve_microstrip_width_mm`: Hammerstad-Jensen microstrip impedance solver (< 0.1 ohm accuracy).
- `solve_stripline_width_mm`: Continuous Wadell/Cohn offset-stripline impedance solver (< 0.1 ohm accuracy).
- `solve_edge_coupled_diff_pair_mm`: Edge-coupled microstrip & stripline differential-pair solver.
- `solve_ipc2152_trace_width_mm`: Conservative IPC-2221/IPC-2152 ampacity + 0.3 mm via-count solver.
- `analyze_stackup_and_impedance`: MCP tool returning per-layer 50/90/100 ohm & IPC-2152 tables.
- `audit_reference_planes`: MCP tool using Shapely to detect reference-plane voids/splits (>= 0.8 mm)
  under sensitive traces and layer-transition vias lacking a nearby return-path GND via.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

from kipy.board_types import Track, Via
from kipy.util.units import to_mm
from shapely import make_valid
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import linemerge, unary_union

from tools.emi_rules import classify_sensitive_nets
from tools.ipc_client import connect, normalize_net_name

# Free-space wave impedance (ohms)
_ETA0 = 376.730313668
# 1 oz/ft^2 copper thickness in mm and mils
_MM_PER_OZ = 0.035
_MILS_PER_OZ = 1.378
_MM_PER_MIL = 0.0254

_GND_NET_RE = re.compile(
    r"(?:^|[/_\-\s])("
    r"gnd|agnd|dgnd|pgnd|sgnd|cgnd|fgnd|egnd|gnda|gndd|gndp|chassis_?gnd|"
    r"vss|avss|dvss|vssa|vssd|earth|pe|gnd_[a-z0-9]+"
    r")(?:$|[/_\-\s])",
    re.IGNORECASE,
)


def _is_gnd_net(name: str) -> bool:
    if not name:
        return False
    cleaned = str(name).strip().replace("{slash}", "/")
    return bool(_GND_NET_RE.search(cleaned))


# ---------------------------------------------------------------------------
# Quote-aware S-expression extraction helpers (pure Python)
# ---------------------------------------------------------------------------

def _find_matching_paren(text: str, start: int) -> int:
    """Return index immediately after the matching ')' for '(' at `start`, or -1."""
    n = len(text)
    if start < 0 or start >= n or text[start] != "(":
        return -1
    depth = 0
    in_str = False
    esc = False
    for idx in range(start, n):
        ch = text[idx]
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
                return idx + 1
    return -1


def _iter_sexpr_blocks(text: str, keyword: str) -> list[str]:
    """Extract all balanced `(<keyword> ...)` blocks from `text` (respecting quoted strings)."""
    if not text:
        return []
    blocks: list[str] = []
    pat = re.compile(rf"\({re.escape(keyword)}(?=[\s)])")
    pos = 0
    n = len(text)
    while pos < n:
        m = pat.search(text, pos)
        if not m:
            break
        end = _find_matching_paren(text, m.start())
        if end <= m.start():
            pos = m.start() + 1
            continue
        blocks.append(text[m.start():end])
        pos = end
    return blocks


def _iter_direct_children(block: str) -> list[tuple[str, str]]:
    """Return direct child `(keyword ...)` blocks of an S-expression `block`."""
    if not block or block[0] != "(" or block[-1] != ")":
        return []
    inner = block[1:-1]
    n = len(inner)
    # Skip head keyword
    i = 0
    while i < n and inner[i].isspace():
        i += 1
    while i < n and not inner[i].isspace() and inner[i] not in "()":
        i += 1

    children: list[tuple[str, str]] = []
    in_str = False
    esc = False
    while i < n:
        ch = inner[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == "(":
            end = _find_matching_paren(inner, i)
            if end <= i:
                break
            child = inner[i:end]
            km = re.match(r"\(\s*([^\s()\"]+)", child)
            kw = km.group(1) if km else ""
            children.append((kw, child))
            i = end
            continue
        i += 1
    return children


def _parse_first_atom(block: str) -> str | None:
    """Return the first argument token (unquoted) after the head keyword of `(<kw> <arg> ...)`."""
    m = re.match(r'\(\s*[^\s()"]+\s+(?:"((?:\\.|[^"\\])*)"|([^\s()]+))', block)
    if not m:
        return None
    if m.group(1) is not None:
        return m.group(1).replace('\\"', '"').replace("\\\\", "\\")
    return m.group(2)


def _parse_float_child(children: list[tuple[str, str]], key: str) -> float | None:
    for kw, blk in children:
        if kw == key:
            tok = _parse_first_atom(blk)
            if tok is not None:
                try:
                    return float(tok)
                except ValueError:
                    pass
    return None


def _parse_str_child(children: list[tuple[str, str]], key: str) -> str | None:
    for kw, blk in children:
        if kw == key:
            tok = _parse_first_atom(blk)
            if tok is not None:
                return tok
    return None


# ---------------------------------------------------------------------------
# 1. Board Stackup Parser
# ---------------------------------------------------------------------------

def _default_jlcpcb_layers(copper_layers: int) -> tuple[str, list[dict[str, Any]]]:
    """Return `(stackup_source, raw_layers)` for standard JLCPCB 1.6 mm FR4 stackups."""
    n_cu = max(2, int(copper_layers))
    if n_cu <= 2:
        return (
            "default_jlcpcb_2l",
            [
                {"name": "F.Cu", "type": "copper", "kind": "copper", "thickness_mm": 0.035, "epsilon_r": None, "material": None, "loss_tangent": None},
                {"name": "dielectric 1", "type": "core", "kind": "dielectric", "thickness_mm": 1.53, "epsilon_r": 4.5, "material": "FR4", "loss_tangent": 0.02},
                {"name": "B.Cu", "type": "copper", "kind": "copper", "thickness_mm": 0.035, "epsilon_r": None, "material": None, "loss_tangent": None},
            ],
        )
    if n_cu == 4:
        # Standard JLCPCB JLC04161H-7628 1.6 mm 4-layer stackup
        return (
            "default_jlcpcb_4l",
            [
                {"name": "F.Cu", "type": "copper", "kind": "copper", "thickness_mm": 0.035, "epsilon_r": None, "material": None, "loss_tangent": None},
                {"name": "dielectric 1", "type": "prepreg", "kind": "dielectric", "thickness_mm": 0.2104, "epsilon_r": 4.4, "material": "FR4-7628", "loss_tangent": 0.02},
                {"name": "In1.Cu", "type": "copper", "kind": "copper", "thickness_mm": 0.0175, "epsilon_r": None, "material": None, "loss_tangent": None},
                {"name": "dielectric 2", "type": "core", "kind": "dielectric", "thickness_mm": 1.065, "epsilon_r": 4.5, "material": "FR4", "loss_tangent": 0.02},
                {"name": "In2.Cu", "type": "copper", "kind": "copper", "thickness_mm": 0.0175, "epsilon_r": None, "material": None, "loss_tangent": None},
                {"name": "dielectric 3", "type": "prepreg", "kind": "dielectric", "thickness_mm": 0.2104, "epsilon_r": 4.4, "material": "FR4-7628", "loss_tangent": 0.02},
                {"name": "B.Cu", "type": "copper", "kind": "copper", "thickness_mm": 0.035, "epsilon_r": None, "material": None, "loss_tangent": None},
            ],
        )
    # Generic symmetric 6L+ 1.6 mm JLCPCB stackup
    cu_names = ["F.Cu"] + [f"In{i}.Cu" for i in range(1, n_cu - 1)] + ["B.Cu"]
    outer_prepreg = 0.15
    outer_cu = 0.035
    inner_cu = 0.0175
    rem_diel = max(0.4, 1.6 - 2 * outer_cu - (n_cu - 2) * inner_cu - 2 * outer_prepreg)
    inner_diel_count = max(1, n_cu - 3)
    each_inner = round(rem_diel / inner_diel_count, 4)
    raw: list[dict[str, Any]] = []
    for idx, cname in enumerate(cu_names):
        t = outer_cu if idx in (0, n_cu - 1) else inner_cu
        raw.append({"name": cname, "type": "copper", "kind": "copper", "thickness_mm": t, "epsilon_r": None, "material": None, "loss_tangent": None})
        if idx < n_cu - 1:
            is_outer_pp = idx in (0, n_cu - 2)
            raw.append(
                {
                    "name": f"dielectric {idx + 1}",
                    "type": "prepreg" if is_outer_pp else ("core" if idx % 2 == 1 else "prepreg"),
                    "kind": "dielectric",
                    "thickness_mm": outer_prepreg if is_outer_pp else each_inner,
                    "epsilon_r": 4.4 if is_outer_pp else 4.5,
                    "material": "FR4",
                    "loss_tangent": 0.02,
                }
            )
    return (f"default_jlcpcb_{n_cu}l", raw)


def _detect_copper_layers_from_layers_block(pcb_text: str) -> list[str]:
    """Extract ordered `*.Cu` layer names from KiCad's `(layers ...)` section."""
    if not pcb_text:
        return []
    out: list[tuple[int, str]] = []
    for lblk in _iter_sexpr_blocks(pcb_text, "layers"):
        for kw, child in _iter_direct_children(lblk):
            try:
                num = int(kw)
            except ValueError:
                continue
            lname = _parse_first_atom(child)
            if lname and lname.endswith(".Cu"):
                out.append((num, lname))
        if out:
            break
    out.sort(key=lambda pair: pair[0])
    return [name for _, name in out]


def _parse_stackup_layer_block(blk: str) -> dict[str, Any] | None:
    name = _parse_first_atom(blk)
    if not name:
        return None
    children = _iter_direct_children(blk)
    ltype = _parse_str_child(children, "type") or ""
    ltype_low = ltype.lower()
    if ltype_low == "copper" or name.endswith(".Cu"):
        kind = "copper"
    elif ltype_low in ("core", "prepreg", "dielectric") or name.lower().startswith("dielectric"):
        kind = "dielectric"
    else:
        kind = "other"

    base_t = _parse_float_child(children, "thickness")
    base_er = _parse_float_child(children, "epsilon_r")
    material = _parse_str_child(children, "material")
    loss_tan = _parse_float_child(children, "loss_tangent")

    # Handle KiCad multi-sublayer dielectrics `(addsublayer (thickness ...) (epsilon_r ...))`
    sublayers: list[tuple[float, float | None]] = []
    if base_t is not None:
        sublayers.append((base_t, base_er))
    for kw, cblk in children:
        if kw == "addsublayer":
            sc = _iter_direct_children(cblk)
            st = _parse_float_child(sc, "thickness")
            ser = _parse_float_child(sc, "epsilon_r")
            if st is not None:
                sublayers.append((st, ser if ser is not None else base_er))
            if material is None:
                material = _parse_str_child(sc, "material")

    if sublayers:
        total_t = sum(h for h, _ in sublayers)
        if kind == "dielectric":
            valid_ers = [(h, er) for h, er in sublayers if er is not None and er > 0.0 and h > 0.0]
            if valid_ers:
                h_sum = sum(h for h, _ in valid_ers)
                eff_er: float | None = h_sum / sum(h / er for h, er in valid_ers)
            else:
                eff_er = base_er
        else:
            eff_er = base_er
    else:
        total_t = base_t if base_t is not None else (0.035 if kind == "copper" else 0.0)
        eff_er = base_er

    return {
        "name": name,
        "type": ltype or kind,
        "kind": kind,
        "thickness_mm": round(float(total_t), 4),
        "epsilon_r": round(float(eff_er), 4) if eff_er is not None else None,
        "material": material,
        "loss_tangent": round(float(loss_tan), 5) if loss_tan is not None else None,
    }


def parse_board_stackup(pcb_text: str, copper_layers: int = 2) -> dict[str, Any]:
    """Parse KiCad 8/9/10 `(setup (stackup ...))` from `.kicad_pcb` text.

    Falls back to standard JLCPCB 2L or 4L 1.6 mm FR4 stackups when the board has
    no explicit `(stackup ...)` block.
    """
    parsed_layers: list[dict[str, Any]] = []
    stackup_source = ""

    # Search inside (setup ...) first, then fall back to any top-level (stackup ...) snippet
    stackup_blocks: list[str] = []
    if pcb_text:
        for sblk in _iter_sexpr_blocks(pcb_text, "setup"):
            stackup_blocks.extend(_iter_sexpr_blocks(sblk, "stackup"))
        if not stackup_blocks:
            stackup_blocks = _iter_sexpr_blocks(pcb_text, "stackup")

    if stackup_blocks:
        for kw, cblk in _iter_direct_children(stackup_blocks[0]):
            if kw == "layer":
                item = _parse_stackup_layer_block(cblk)
                if item is not None:
                    parsed_layers.append(item)

    parsed_cu = [l for l in parsed_layers if l["kind"] == "copper"]
    if len(parsed_cu) >= 2:
        stackup_source = "board_file"
        layers = parsed_layers
    else:
        declared_cu = _detect_copper_layers_from_layers_block(pcb_text)
        eff_cu_count = len(declared_cu) if len(declared_cu) >= 2 else max(2, int(copper_layers))
        stackup_source, layers = _default_jlcpcb_layers(eff_cu_count)

    # Enrich copper entries with copper_oz
    for lyr in layers:
        if lyr["kind"] == "copper":
            t_mm = float(lyr["thickness_mm"]) if lyr["thickness_mm"] > 0 else _MM_PER_OZ
            lyr["thickness_mm"] = round(t_mm, 4)
            lyr["copper_oz"] = round(t_mm / _MM_PER_OZ, 3)
        else:
            lyr["copper_oz"] = None

    cu_indices = [i for i, lyr in enumerate(layers) if lyr["kind"] == "copper"]
    cu_names = [layers[i]["name"] for i in cu_indices]
    n_cu = len(cu_indices)

    def _span_between(i_top: int, i_bot: int) -> tuple[float, float]:
        """Compute total dielectric thickness (mm) and series-effective er between two copper indices."""
        diels = [l for l in layers[i_top + 1 : i_bot] if l["kind"] == "dielectric" and l["thickness_mm"] > 0]
        if not diels:
            return (0.21 if n_cu >= 4 else 1.53, 4.4)
        h_tot = sum(float(d["thickness_mm"]) for d in diels)
        inv_sum = sum(float(d["thickness_mm"]) / float(d["epsilon_r"] or 4.4) for d in diels)
        er_eff = h_tot / inv_sum if inv_sum > 0 else 4.4
        return (round(h_tot, 4), round(er_eff, 4))

    copper_layer_info: dict[str, dict[str, Any]] = {}
    for k, idx in enumerate(cu_indices):
        lyr = layers[idx]
        lname = lyr["name"]
        t_mm = float(lyr["thickness_mm"])
        is_outer = k == 0 or k == n_cu - 1

        h_above: float | None = None
        er_above: float | None = None
        ref_above: str | None = None
        if k > 0:
            h_above, er_above = _span_between(cu_indices[k - 1], idx)
            ref_above = layers[cu_indices[k - 1]]["name"]

        h_below: float | None = None
        er_below: float | None = None
        ref_below: str | None = None
        if k + 1 < n_cu:
            h_below, er_below = _span_between(idx, cu_indices[k + 1])
            ref_below = layers[cu_indices[k + 1]]["name"]

        if k == 0:
            h_primary = h_below if h_below is not None else 1.53
            er_primary = er_below if er_below is not None else 4.4
            primary_ref = ref_below
            adj_sorted = [ref_below] if ref_below else []
        elif k == n_cu - 1:
            h_primary = h_above if h_above is not None else 1.53
            er_primary = er_above if er_above is not None else 4.4
            primary_ref = ref_above
            adj_sorted = [ref_above] if ref_above else []
        else:
            assert h_above is not None and h_below is not None
            assert er_above is not None and er_below is not None
            h_primary = min(h_above, h_below)
            # Series-weighted effective dielectric constant for offset stripline
            er_primary = round((h_above + h_below) / (h_above / er_above + h_below / er_below), 4)
            pairs = sorted(
                [(h_above, ref_above), (h_below, ref_below)],
                key=lambda item: item[0],
            )
            adj_sorted = [r for _, r in pairs if r]
            primary_ref = adj_sorted[0] if adj_sorted else None

        copper_layer_info[lname] = {
            "position": "outer" if is_outer else "inner",
            "topology": "microstrip" if is_outer else "stripline",
            "thickness_mm": round(t_mm, 4),
            "copper_oz": round(t_mm / _MM_PER_OZ, 3),
            "h_mm": round(float(h_primary), 4),
            "epsilon_r": round(float(er_primary), 4),
            "dielectric_above_mm": h_above,
            "epsilon_r_above": er_above,
            "ref_layer_above": ref_above,
            "dielectric_below_mm": h_below,
            "epsilon_r_below": er_below,
            "ref_layer_below": ref_below,
            "primary_ref_layer": primary_ref,
            "adjacent_copper_layers": adj_sorted,
        }

    outer_ts = [float(layers[cu_indices[0]]["thickness_mm"]), float(layers[cu_indices[-1]]["thickness_mm"])]
    outer_cu_mm = round(sum(outer_ts) / len(outer_ts), 4)
    inner_ts = [float(layers[i]["thickness_mm"]) for i in cu_indices[1:-1]]
    inner_cu_mm = round(sum(inner_ts) / len(inner_ts), 4) if inner_ts else None

    total_thickness = sum(float(l["thickness_mm"]) for l in layers if l["thickness_mm"] > 0)
    if total_thickness <= 0.0 and pcb_text:
        for gblk in _iter_sexpr_blocks(pcb_text, "general"):
            gt = _parse_float_child(_iter_direct_children(gblk), "thickness")
            if gt and gt > 0:
                total_thickness = gt
                break
    if total_thickness <= 0.0:
        total_thickness = 1.6

    return {
        "stackup_source": stackup_source,
        "copper_layer_count": n_cu,
        "copper_layers": cu_names,
        "total_thickness_mm": round(total_thickness, 4),
        "outer_copper_mm": outer_cu_mm,
        "outer_copper_oz": round(outer_cu_mm / _MM_PER_OZ, 3),
        "inner_copper_mm": inner_cu_mm,
        "inner_copper_oz": round(inner_cu_mm / _MM_PER_OZ, 3) if inner_cu_mm is not None else None,
        "layers": layers,
        "copper_layer_info": copper_layer_info,
    }


# ---------------------------------------------------------------------------
# 2. Controlled-Impedance & IPC-2152 Solvers (pure Python)
# ---------------------------------------------------------------------------

def microstrip_impedance_ohms(
    w_mm: float,
    h_mm: float,
    t_mm: float = 0.035,
    er: float = 4.4,
) -> float:
    """Hammerstad-Jensen (1980) microstrip characteristic impedance Z0 in ohms."""
    if w_mm <= 0.0 or h_mm <= 0.0 or er < 1.0:
        raise ValueError("Microstrip geometry requires w_mm > 0, h_mm > 0, and er >= 1.0.")
    u = w_mm / h_mm
    if t_mm > 0.0:
        th = t_mm / h_mm
        s = math.sqrt(6.517 * u)
        # coth(s) = 1/tanh(s); guard tiny s
        tanh_s = math.tanh(s) if s > 1e-9 else s
        coth_s = 1.0 / tanh_s
        du1 = (th / math.pi) * math.log(1.0 + (4.0 * math.e) / (th * coth_s * coth_s))
        dur = 0.5 * (1.0 + 1.0 / math.cosh(math.sqrt(max(er - 1.0, 0.0)))) * du1
        ur = u + dur
    else:
        ur = u

    a_u = (
        1.0
        + (1.0 / 49.0) * math.log((ur**4 + (ur / 52.0) ** 2) / (ur**4 + 0.432))
        + (1.0 / 18.7) * math.log(1.0 + (ur / 18.1) ** 3)
    )
    b_er = 0.564 * ((er - 0.9) / (er + 3.0)) ** 0.053
    er_eff = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) * (1.0 + 10.0 / ur) ** (-a_u * b_er)
    f_u = 6.0 + (2.0 * math.pi - 6.0) * math.exp(-((30.666 / ur) ** 0.7528))
    z01 = (_ETA0 / (2.0 * math.pi)) * math.log(f_u / ur + math.sqrt(1.0 + (2.0 / ur) ** 2))
    return z01 / math.sqrt(er_eff)


def solve_microstrip_width_mm(
    target_ohms: float,
    h_mm: float,
    t_mm: float = 0.035,
    er: float = 4.4,
) -> float:
    """Solve microstrip trace width (mm) for `target_ohms` via Hammerstad-Jensen bisection (< 0.1 ohm)."""
    if target_ohms <= 0.0 or h_mm <= 0.0 or er < 1.0:
        raise ValueError("Invalid microstrip parameters.")
    lo = 1e-5 * h_mm
    hi = 50.0 * h_mm
    while microstrip_impedance_ohms(hi, h_mm, t_mm, er) > target_ohms and hi < 1e4 * h_mm:
        hi *= 2.0
    while microstrip_impedance_ohms(lo, h_mm, t_mm, er) < target_ohms and lo > 1e-8 * h_mm:
        lo *= 0.5

    for _ in range(80):
        mid = 0.5 * (lo + hi)
        z = microstrip_impedance_ohms(mid, h_mm, t_mm, er)
        if abs(z - target_ohms) < 1e-4:
            return round(mid, 4)
        if z > target_ohms:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi), 4)


def _symmetric_stripline_z0(w_mm: float, b_mm: float, t_mm: float, er: float) -> float:
    """Continuous Wadell/Wheeler/Cohn symmetric stripline Z0 (ohms)."""
    if t_mm > 0.0 and b_mm > t_mm:
        m = 6.0 * (b_mm - t_mm) / (3.0 * b_mm - t_mm)
        inner = (t_mm / (2.0 * b_mm - t_mm)) ** 2 + (1.0 / (4.0 * math.pi * (w_mm / t_mm) + 1.10)) ** m
        dw = (t_mm / math.pi) * math.log(math.e / math.sqrt(inner))
        w_eff = w_mm + dw
        u = (b_mm - t_mm) / w_eff
    else:
        u = b_mm / w_mm
    term = (8.0 / math.pi) * u
    return (30.0 / math.sqrt(er)) * math.log(
        1.0 + (4.0 / math.pi) * u * (term + math.sqrt(term * term + 6.27))
    )


def stripline_impedance_ohms(
    w_mm: float,
    h1_mm: float,
    h2_mm: float,
    t_mm: float = 0.035,
    er: float = 4.4,
) -> float:
    """Offset stripline characteristic impedance Z0 (ohms) via Wadell/Cohn parallel-plane model."""
    if w_mm <= 0.0 or h1_mm <= 0.0 or h2_mm <= 0.0 or er < 1.0:
        raise ValueError("Stripline geometry requires w_mm, h1_mm, h2_mm > 0 and er >= 1.0.")
    z1 = _symmetric_stripline_z0(w_mm, 2.0 * h1_mm + t_mm, t_mm, er)
    z2 = _symmetric_stripline_z0(w_mm, 2.0 * h2_mm + t_mm, t_mm, er)
    return 2.0 * z1 * z2 / (z1 + z2)


def solve_stripline_width_mm(
    target_ohms: float,
    h1_mm: float,
    h2_mm: float,
    t_mm: float = 0.035,
    er: float = 4.4,
) -> float:
    """Solve offset stripline trace width (mm) for `target_ohms` via bisection (< 0.1 ohm)."""
    if target_ohms <= 0.0 or h1_mm <= 0.0 or h2_mm <= 0.0 or er < 1.0:
        raise ValueError("Invalid stripline parameters.")
    h_min = min(h1_mm, h2_mm)
    h_max = max(h1_mm, h2_mm)
    lo = 1e-5 * h_min
    hi = 50.0 * h_max
    while stripline_impedance_ohms(hi, h1_mm, h2_mm, t_mm, er) > target_ohms and hi < 1e4 * h_max:
        hi *= 2.0
    while stripline_impedance_ohms(lo, h1_mm, h2_mm, t_mm, er) < target_ohms and lo > 1e-8 * h_min:
        lo *= 0.5

    for _ in range(80):
        mid = 0.5 * (lo + hi)
        z = stripline_impedance_ohms(mid, h1_mm, h2_mm, t_mm, er)
        if abs(z - target_ohms) < 1e-4:
            return round(mid, 4)
        if z > target_ohms:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi), 4)


def solve_edge_coupled_diff_pair_mm(
    target_zdiff: float,
    h_mm: float,
    gap_mm: float = 0.15,
    t_mm: float = 0.035,
    er: float = 4.4,
    stripline: bool = False,
    h2_mm: float | None = None,
) -> dict[str, Any]:
    """Solve edge-coupled differential-pair trace width (mm) for `target_zdiff` at `gap_mm`.

    Uses Hammerstad-Jensen (microstrip) or Wadell/Cohn (stripline) with standard coupled-line
    even/odd mode coupling factors:
      - Microstrip: Zdiff = 2 * Z0 * (1 - 0.48 * exp(-0.96 * s / h))
      - Stripline:  Zdiff = 2 * Z0 * (1 - 0.347 * exp(-2.9 * s / b))
    """
    if target_zdiff <= 0.0 or h_mm <= 0.0 or gap_mm <= 0.0 or er < 1.0:
        raise ValueError("Invalid differential-pair parameters.")

    if stripline:
        eff_h2 = h_mm if h2_mm is None else float(h2_mm)
        b_mm = h_mm + eff_h2 + t_mm
        k_c = 1.0 - 0.347 * math.exp(-2.9 * gap_mm / b_mm)
        target_z0 = target_zdiff / (2.0 * k_c)
        w_mm = solve_stripline_width_mm(target_z0, h_mm, eff_h2, t_mm=t_mm, er=er)
        actual_z0 = stripline_impedance_ohms(w_mm, h_mm, eff_h2, t_mm=t_mm, er=er)
    else:
        k_c = 1.0 - 0.48 * math.exp(-0.96 * gap_mm / h_mm)
        target_z0 = target_zdiff / (2.0 * k_c)
        w_mm = solve_microstrip_width_mm(target_z0, h_mm, t_mm=t_mm, er=er)
        actual_z0 = microstrip_impedance_ohms(w_mm, h_mm, t_mm=t_mm, er=er)

    actual_zdiff = 2.0 * actual_z0 * k_c
    return {
        "width_mm": round(w_mm, 4),
        "gap_mm": round(gap_mm, 4),
        "zdiff_ohms": round(actual_zdiff, 2),
        "z0_single_ohms": round(actual_z0, 2),
        "coupling_factor": round(k_c, 4),
        "topology": "stripline" if stripline else "microstrip",
    }


def solve_ipc2152_trace_width_mm(
    current_amps: float,
    copper_oz: float = 1.0,
    temp_rise_c: float = 10.0,
    internal: bool = False,
) -> dict[str, Any]:
    """Solve conservative IPC-2221/IPC-2152 trace width (mm) and minimum 0.3 mm-drill via count.

    Curve: I = k * (dT^0.44) * (A_mils2^0.725), k = 0.048 (outer) or 0.024 (inner).
    Minimum 0.3 mm drill vias: ceil(current_amps / (1.5 * (dT/10)^0.44)), min 1.
    """
    if current_amps <= 0.0 or copper_oz <= 0.0 or temp_rise_c <= 0.0:
        raise ValueError("IPC-2152 solver requires current_amps > 0, copper_oz > 0, temp_rise_c > 0.")

    k = 0.024 if internal else 0.048
    b = 0.44
    c = 0.725
    area_mils2 = (current_amps / (k * (temp_rise_c ** b))) ** (1.0 / c)
    thickness_mils = copper_oz * _MILS_PER_OZ
    width_mils = area_mils2 / thickness_mils
    width_mm = width_mils * _MM_PER_MIL

    via_rating_amps = 1.5 * ((temp_rise_c / 10.0) ** b)
    min_vias = max(1, int(math.ceil(current_amps / via_rating_amps)))
    return {
        "current_amps": round(float(current_amps), 3),
        "copper_oz": round(float(copper_oz), 3),
        "temp_rise_c": round(float(temp_rise_c), 2),
        "internal": bool(internal),
        "area_mils2": round(area_mils2, 2),
        "width_mm": round(width_mm, 4),
        "min_vias_03mm": min_vias,
    }


# ---------------------------------------------------------------------------
# 3. MCP Tool: analyze_stackup_and_impedance
# ---------------------------------------------------------------------------

def _get_board_copper_layer_count(board) -> int:
    try:
        n = int(board.get_copper_layer_count())
        if n >= 2:
            return n
    except Exception:
        pass
    seen: set[str] = set()
    try:
        for tr in board.get_tracks():
            lname = board.get_layer_name(tr.layer)
            if isinstance(lname, str) and lname.endswith(".Cu"):
                seen.add(lname)
    except Exception:
        pass
    return max(2, len(seen))


def analyze_stackup_and_impedance(
    target_se_ohms: float = 50.0,
    target_diff_ohms: float = 90.0,
    diff_gap_mm: float = 0.15,
    current_amps: float | None = None,
    temp_rise_c: float = 10.0,
) -> str:
    """Analyze live board stackup, controlled-impedance widths (50/90/100 ohm & custom), and IPC-2152 ampacity."""
    _, board = connect()
    copper_layers = _get_board_copper_layer_count(board)
    pcb_text = ""
    try:
        pcb_text = board.get_as_string()
    except Exception:
        pcb_text = ""

    stackup = parse_board_stackup(pcb_text, copper_layers=copper_layers)
    gap_candidates = sorted({round(float(g), 4) for g in (0.127, 0.15, 0.2, diff_gap_mm) if g > 0})

    per_layer_impedance: dict[str, Any] = {}
    for lname in stackup["copper_layers"]:
        info = stackup["copper_layer_info"][lname]
        t_mm = float(info["thickness_mm"])
        er = float(info["epsilon_r"])
        is_sl = info["topology"] == "stripline"

        if is_sl:
            h1 = float(info["dielectric_above_mm"] or info["h_mm"])
            h2 = float(info["dielectric_below_mm"] or info["h_mm"])
            w50 = solve_stripline_width_mm(50.0, h1, h2, t_mm=t_mm, er=er)
            w_custom_se = solve_stripline_width_mm(target_se_ohms, h1, h2, t_mm=t_mm, er=er)
            d90 = solve_edge_coupled_diff_pair_mm(90.0, h1, diff_gap_mm, t_mm=t_mm, er=er, stripline=True, h2_mm=h2)
            d100 = solve_edge_coupled_diff_pair_mm(100.0, h1, diff_gap_mm, t_mm=t_mm, er=er, stripline=True, h2_mm=h2)
            d_custom = solve_edge_coupled_diff_pair_mm(
                target_diff_ohms, h1, diff_gap_mm, t_mm=t_mm, er=er, stripline=True, h2_mm=h2
            )
            d90_table = [
                {
                    "gap_mm": g,
                    "width_mm": solve_edge_coupled_diff_pair_mm(90.0, h1, g, t_mm=t_mm, er=er, stripline=True, h2_mm=h2)["width_mm"],
                }
                for g in gap_candidates
            ]
            d100_table = [
                {
                    "gap_mm": g,
                    "width_mm": solve_edge_coupled_diff_pair_mm(100.0, h1, g, t_mm=t_mm, er=er, stripline=True, h2_mm=h2)["width_mm"],
                }
                for g in gap_candidates
            ]
        else:
            h = float(info["h_mm"])
            w50 = solve_microstrip_width_mm(50.0, h, t_mm=t_mm, er=er)
            w_custom_se = solve_microstrip_width_mm(target_se_ohms, h, t_mm=t_mm, er=er)
            d90 = solve_edge_coupled_diff_pair_mm(90.0, h, diff_gap_mm, t_mm=t_mm, er=er, stripline=False)
            d100 = solve_edge_coupled_diff_pair_mm(100.0, h, diff_gap_mm, t_mm=t_mm, er=er, stripline=False)
            d_custom = solve_edge_coupled_diff_pair_mm(
                target_diff_ohms, h, diff_gap_mm, t_mm=t_mm, er=er, stripline=False
            )
            d90_table = [
                {
                    "gap_mm": g,
                    "width_mm": solve_edge_coupled_diff_pair_mm(90.0, h, g, t_mm=t_mm, er=er, stripline=False)["width_mm"],
                }
                for g in gap_candidates
            ]
            d100_table = [
                {
                    "gap_mm": g,
                    "width_mm": solve_edge_coupled_diff_pair_mm(100.0, h, g, t_mm=t_mm, er=er, stripline=False)["width_mm"],
                }
                for g in gap_candidates
            ]

        per_layer_impedance[lname] = {
            "topology": info["topology"],
            "primary_ref_layer": info["primary_ref_layer"],
            "h_mm": info["h_mm"],
            "dielectric_above_mm": info["dielectric_above_mm"],
            "dielectric_below_mm": info["dielectric_below_mm"],
            "epsilon_r": info["epsilon_r"],
            "copper_mm": info["thickness_mm"],
            "copper_oz": info["copper_oz"],
            "se_50_ohm_width_mm": w50,
            "target_se_ohms": round(float(target_se_ohms), 2),
            "target_se_width_mm": w_custom_se,
            "diff_90_ohm_usb": d90,
            "diff_100_ohm_eth_lvds": d100,
            "target_diff_ohms": round(float(target_diff_ohms), 2),
            "target_diff": d_custom,
            "diff_90_table_mm": d90_table,
            "diff_100_table_mm": d100_table,
        }

    currents = [0.5, 1.0, 2.0, 3.0, 5.0]
    if current_amps is not None and current_amps > 0 and round(float(current_amps), 3) not in currents:
        currents.append(round(float(current_amps), 3))
        currents.sort()

    outer_oz = float(stackup["outer_copper_oz"])
    inner_oz = stackup["inner_copper_oz"]
    ipc_table: list[dict[str, Any]] = []
    for amps in currents:
        outer_res = solve_ipc2152_trace_width_mm(amps, copper_oz=outer_oz, temp_rise_c=temp_rise_c, internal=False)
        row: dict[str, Any] = {
            "current_amps": amps,
            "outer_width_mm": outer_res["width_mm"],
            "min_vias_03mm": outer_res["min_vias_03mm"],
        }
        if inner_oz is not None:
            inner_res = solve_ipc2152_trace_width_mm(amps, copper_oz=float(inner_oz), temp_rise_c=temp_rise_c, internal=True)
            row["inner_width_mm"] = inner_res["width_mm"]
        ipc_table.append(row)

    custom_current_res = None
    if current_amps is not None and current_amps > 0:
        custom_current_res = {
            "outer": solve_ipc2152_trace_width_mm(current_amps, copper_oz=outer_oz, temp_rise_c=temp_rise_c, internal=False),
            "inner": (
                solve_ipc2152_trace_width_mm(current_amps, copper_oz=float(inner_oz), temp_rise_c=temp_rise_c, internal=True)
                if inner_oz is not None
                else None
            ),
        }

    payload: dict[str, Any] = {
        "status": "ok",
        "stackup_source": stackup["stackup_source"],
        "copper_layer_count": stackup["copper_layer_count"],
        "copper_layers": stackup["copper_layers"],
        "total_thickness_mm": stackup["total_thickness_mm"],
        "outer_copper_mm": stackup["outer_copper_mm"],
        "outer_copper_oz": stackup["outer_copper_oz"],
        "inner_copper_mm": stackup["inner_copper_mm"],
        "inner_copper_oz": stackup["inner_copper_oz"],
        "impedance_by_layer": per_layer_impedance,
        "ipc2152_temp_rise_c": round(float(temp_rise_c), 2),
        "ipc2152_table": ipc_table,
    }
    if custom_current_res is not None:
        payload["custom_current"] = custom_current_res

    return json.dumps(payload, separators=(",", ":"))


# ---------------------------------------------------------------------------
# 4. Reference-Plane Geometry Extraction & Audit
# ---------------------------------------------------------------------------

def _to_valid_polygons(geom: BaseGeometry | None) -> list[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if not geom.is_valid:
        geom = make_valid(geom)
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area >= 0.05 else []
    if isinstance(geom, MultiPolygon):
        return [g for g in geom.geoms if isinstance(g, Polygon) and not g.is_empty and g.area >= 0.05]
    if hasattr(geom, "geoms"):
        out: list[Polygon] = []
        for g in geom.geoms:
            out.extend(_to_valid_polygons(g))
        return out
    return []


def _extract_xy_points(block: str) -> list[tuple[float, float]]:
    xy_re = re.compile(r"\(xy\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\)")
    return [(float(x), float(y)) for x, y in xy_re.findall(block)]


def _extract_reference_plane_polygons(
    pcb_text: str,
    copper_layers: list[str],
    net_code_to_name: dict[int, str] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], bool]:
    """Extract filled copper plane polygons (or zone outlines if unfilled) per layer from S-expr.

    Returns `(planes_by_layer, used_unfilled_fallback)` where each entry in
    `planes_by_layer[layer]` is `{"net": str, "is_gnd": bool, "poly": Polygon}`.
    """
    planes_by_layer: dict[str, list[dict[str, Any]]] = {}
    used_fallback = False
    if not pcb_text:
        return planes_by_layer, used_fallback

    cu_set = set(copper_layers)
    net_map = net_code_to_name or {}

    for zblk in _iter_sexpr_blocks(pcb_text, "zone"):
        children = _iter_direct_children(zblk)
        if any(kw == "keepout" for kw, _ in children):
            continue

        znet = _parse_str_child(children, "net_name") or ""
        if not znet:
            raw_net = _parse_str_child(children, "net")
            if raw_net is not None:
                try:
                    znet = net_map.get(int(raw_net), "")
                except ValueError:
                    znet = raw_net
        if not znet:
            continue

        is_gnd = _is_gnd_net(znet)
        filled_blocks = [cblk for kw, cblk in children if kw == "filled_polygon"]

        if filled_blocks:
            for fpblk in filled_blocks:
                fchildren = _iter_direct_children(fpblk)
                flayer = _parse_str_child(fchildren, "layer")
                if not flayer:
                    continue
                pts_blocks = [c for k, c in fchildren if k == "pts"]
                pts = _extract_xy_points(pts_blocks[0]) if pts_blocks else _extract_xy_points(fpblk)
                if len(pts) < 3:
                    continue
                for poly in _to_valid_polygons(Polygon(pts)):
                    planes_by_layer.setdefault(flayer, []).append(
                        {"net": znet, "is_gnd": is_gnd, "poly": poly}
                    )
        else:
            # Fallback to unfilled zone outline `(polygon (pts ...))`
            zlayers: list[str] = []
            single_lyr = _parse_str_child(children, "layer")
            if single_lyr:
                zlayers.append(single_lyr)
            for kw, cblk in children:
                if kw == "layers":
                    tokens = re.findall(r'"([^"]+)"', cblk)
                    for tok in tokens:
                        if tok == "*.Cu":
                            zlayers.extend(copper_layers)
                        elif tok not in zlayers:
                            zlayers.append(tok)
            poly_blocks = [cblk for kw, cblk in children if kw == "polygon"]
            for pblk in poly_blocks:
                pts = _extract_xy_points(pblk)
                if len(pts) < 3:
                    continue
                valid_polys = _to_valid_polygons(Polygon(pts))
                if not valid_polys:
                    continue
                for lyr in zlayers:
                    if cu_set and lyr not in cu_set and not lyr.endswith(".Cu"):
                        continue
                    used_fallback = True
                    for poly in valid_polys:
                        planes_by_layer.setdefault(lyr, []).append(
                            {"net": znet, "is_gnd": is_gnd, "poly": poly}
                        )

    return planes_by_layer, used_fallback


def _extract_linestrings(geom: BaseGeometry | None) -> list[LineString]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, LineString):
        return [geom] if geom.length > 1e-6 else []
    if isinstance(geom, MultiLineString):
        return [g for g in geom.geoms if isinstance(g, LineString) and g.length > 1e-6]
    if hasattr(geom, "geoms"):
        out: list[LineString] = []
        for g in geom.geoms:
            out.extend(_extract_linestrings(g))
        return out
    return []


def audit_reference_planes(
    net_names: list[str] | None = None,
    return_via_radius_mm: float = 2.5,
) -> str:
    """Audit adjacent reference-plane continuity and return-path GND vias for high-speed/sensitive nets.

    Flags:
      1. Any trace segment crossing a reference-plane void/split/cutout (`void_span_mm >= 0.8 mm`).
      2. Any layer-transition via on a checked net lacking a return-path GND via within `return_via_radius_mm`.
    """
    _, board = connect()
    copper_count = _get_board_copper_layer_count(board)
    pcb_text = ""
    try:
        pcb_text = board.get_as_string()
    except Exception:
        pcb_text = ""

    stackup = parse_board_stackup(pcb_text, copper_layers=copper_count)
    copper_layers = stackup["copper_layers"]

    net_code_to_name: dict[int, str] = {}
    if pcb_text:
        for nm in re.finditer(r'\(net\s+(\d+)\s+"((?:\\.|[^"\\])*)"\)', pcb_text):
            try:
                net_code_to_name[int(nm.group(1))] = nm.group(2)
            except ValueError:
                pass
    all_board_nets: list[str] = []
    try:
        for n in board.get_nets():
            if n and n.name:
                all_board_nets.append(n.name)
    except Exception:
        pass

    tracks = [t for t in board.get_tracks() if isinstance(t, Track)]
    vias = [v for v in board.get_vias() if isinstance(v, Via)]

    routed_nets: list[str] = []
    seen_routed: set[str] = set()
    for item in (*tracks, *vias):
        nname = item.net.name if getattr(item, "net", None) and item.net.name else ""
        if nname and nname.lower() not in seen_routed:
            seen_routed.add(nname.lower())
            routed_nets.append(nname)

    if net_names:
        canon_map = {normalize_net_name(n): n for n in (*all_board_nets, *routed_nets)}
        checked_nets: list[str] = []
        seen_c: set[str] = set()
        for req in net_names:
            norm = normalize_net_name(str(req))
            resolved = canon_map.get(norm, str(req).strip())
            if resolved and resolved.lower() not in seen_c:
                seen_c.add(resolved.lower())
                checked_nets.append(resolved)
    else:
        checked_nets = classify_sensitive_nets(routed_nets)

    checked_norms = {normalize_net_name(n) for n in checked_nets}

    planes_by_layer, used_unfilled_fallback = _extract_reference_plane_polygons(
        pcb_text, copper_layers, net_code_to_name=net_code_to_name
    )

    ref_union_by_layer: dict[str, BaseGeometry] = {}
    ref_layers_found: dict[str, list[str]] = {}
    for lyr, entries in planes_by_layer.items():
        polys = [e["poly"] for e in entries if e.get("poly") is not None]
        if polys:
            ref_union_by_layer[lyr] = unary_union(polys)
            ref_layers_found[lyr] = sorted({e["net"] for e in entries})

    def _pick_ref_layer(track_layer: str) -> str | None:
        info = stackup["copper_layer_info"].get(track_layer)
        adj = list(info["adjacent_copper_layers"]) if info else []
        for cand in adj:
            if cand in ref_union_by_layer:
                return cand
        # Fallback: nearest inner plane layer if immediate adjacent layer has no pour
        if track_layer in copper_layers:
            idx = copper_layers.index(track_layer)
            other_planes = [
                (abs(copper_layers.index(pl) - idx), pl)
                for pl in ref_union_by_layer
                if pl in copper_layers and pl != track_layer
            ]
            # On 2-layer boards, don't check a B.Cu track against a non-existent F.Cu plane;
            # other_planes only includes layers that actually have planes.
            if other_planes:
                other_planes.sort(key=lambda x: x[0])
                return other_planes[0][1]
        return None

    # Group checked tracks by (net, layer) so chained segments across a void merge cleanly
    segs_by_net_layer: dict[tuple[str, str], list[LineString]] = {}
    checked_track_count = 0
    for tr in tracks:
        nname = tr.net.name if getattr(tr, "net", None) and tr.net.name else ""
        if not nname or normalize_net_name(nname) not in checked_norms:
            continue
        checked_track_count += 1
        lyr_name = board.get_layer_name(tr.layer)
        sx, sy = to_mm(tr.start.x), to_mm(tr.start.y)
        ex, ey = to_mm(tr.end.x), to_mm(tr.end.y)
        if math.hypot(ex - sx, ey - sy) < 1e-4:
            continue
        segs_by_net_layer.setdefault((nname, lyr_name), []).append(LineString([(sx, sy), (ex, ey)]))

    void_crossings: list[dict[str, Any]] = []
    min_void_mm = 0.8

    for (nname, lyr_name), segs in sorted(segs_by_net_layer.items()):
        ref_layer = _pick_ref_layer(lyr_name)
        if ref_layer is None:
            continue
        ref_union = ref_union_by_layer[ref_layer]
        merged = linemerge(unary_union(segs)) if len(segs) > 1 else segs[0]
        uncovered = merged.difference(ref_union)
        for piece in _extract_linestrings(uncovered):
            span = float(piece.length)
            if span >= min_void_mm:
                mid = piece.interpolate(0.5, normalized=True)
                p0 = piece.coords[0]
                p1 = piece.coords[-1]
                void_crossings.append(
                    {
                        "net": nname,
                        "layer": lyr_name,
                        "ref_layer": ref_layer,
                        "void_span_mm": round(span, 3),
                        "pos_mm": [round(float(mid.x), 2), round(float(mid.y), 2)],
                        "start_mm": [round(float(p0[0]), 2), round(float(p0[1]), 2)],
                        "end_mm": [round(float(p1[0]), 2), round(float(p1[1]), 2)],
                    }
                )

    void_crossings.sort(key=lambda item: (-item["void_span_mm"], item["net"]))

    # Return-path GND via audit for vias on checked nets
    gnd_via_coords: list[tuple[float, float]] = []
    checked_vias: list[tuple[str, float, float]] = []
    for v in vias:
        nname = v.net.name if getattr(v, "net", None) and v.net.name else ""
        vx, vy = to_mm(v.position.x), to_mm(v.position.y)
        if _is_gnd_net(nname):
            gnd_via_coords.append((vx, vy))
        if nname and normalize_net_name(nname) in checked_norms:
            checked_vias.append((nname, vx, vy))

    missing_return_vias: list[dict[str, Any]] = []
    radius = max(0.0, float(return_via_radius_mm))
    for nname, vx, vy in checked_vias:
        if gnd_via_coords:
            nearest = min(math.hypot(vx - gx, vy - gy) for gx, gy in gnd_via_coords)
        else:
            nearest = None
        if nearest is None or nearest > radius:
            missing_return_vias.append(
                {
                    "net": nname,
                    "pos_mm": [round(vx, 2), round(vy, 2)],
                    "nearest_gnd_via_mm": round(nearest, 3) if nearest is not None else None,
                    "required_radius_mm": round(radius, 2),
                }
            )

    missing_return_vias.sort(
        key=lambda item: (
            -(item["nearest_gnd_via_mm"] if item["nearest_gnd_via_mm"] is not None else 1e9),
            item["net"],
        )
    )

    verdict = "PASS" if (not void_crossings and not missing_return_vias) else "FAIL"
    payload: dict[str, Any] = {
        "verdict": verdict,
        "copper_layers": stackup["copper_layer_count"],
        "checked_nets": checked_nets,
        "reference_layers_found": ref_layers_found,
        "used_unfilled_zone_fallback": used_unfilled_fallback,
        "return_via_radius_mm": round(radius, 2),
        "checked_track_count": checked_track_count,
        "checked_via_count": len(checked_vias),
        "gnd_via_count": len(gnd_via_coords),
        "void_crossing_count": len(void_crossings),
        "void_crossings": void_crossings[:50],
        "missing_return_via_count": len(missing_return_vias),
        "missing_return_vias": missing_return_vias[:50],
    }
    if not ref_layers_found:
        payload["warning"] = "No copper reference plane zones found on board."

    return json.dumps(payload, separators=(",", ":"))


STACKUP_SI_TOOLS = [
    analyze_stackup_and_impedance,
    audit_reference_planes,
]
