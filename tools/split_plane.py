"""Automatic split power-plane synthesis for multi-layer (4-layer / 6-layer+) KiCad boards.

Inspired by `kicad-splitplane` and built natively for KiCad Pilot using Shapely Voronoi
partitioning with exact inter-rail clearance erosion, Edge.Cuts outline & cutout extraction,
RF/copper keepout subtraction, disconnected-island detection with bridge hints, and atomic
KiCad 9/10 `Zone` synthesis.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

from kipy.board_types import BoardLayer, Zone, ZoneType
from kipy.geometry import PolyLine, PolyLineNode, PolygonWithHoles
from kipy.util.units import from_mm, to_mm
from shapely import STRtree, make_valid
from shapely.geometry import LineString, MultiPoint, MultiPolygon, Point, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import nearest_points, polygonize, unary_union, voronoi_diagram

from tools.ipc_client import (
    connect,
    get_board_bounds_mm,
    live_commit,
    normalize_net_name,
    resolve_layer,
    resolve_net,
    temp_board_snapshot,
)

# ---------------------------------------------------------------------------
# Power-rail auto-detection patterns
# ---------------------------------------------------------------------------

_GND_NET_RE = re.compile(
    r"(?:^|[/_\-\s])("
    r"gnd|agnd|dgnd|pgnd|sgnd|cgnd|fgnd|egnd|gnda|gndd|gndp|chassis_?gnd|"
    r"vss|avss|dvss|vssa|vssd|earth|pe|gnd_[a-z0-9]+"
    r")(?:$|[/_\-\s])",
    re.IGNORECASE,
)

# Signal suffixes that disqualify voltage-named signal nets (e.g. VBUS_DET, 5V_SENSE, EN_3V3)
_NON_POWER_SIGNAL_RE = re.compile(
    r"(?:^|/)(?:unconnected-|net-\()|"
    r"(?:_|-)(?:en|enable|pg|pgood|fault|sns|sense|mon|monitor|det|detect|div|fb|feedback|"
    r"sw|switch|boot|bst|gate|drv|drive|ctrl|flag|oc|ov|uv|stat|status|ok|rdy|ready|"
    r"adc|meas|pwm|clk|clock|data|tx|rx|sda|scl|int|irq|rst|reset|cs|ss|led|btn|key)$|"
    r"^(?:en|pg|pgood|det|sns|sense|adc|fb|sw|mon|ctrl|flag|rst|reset|irq|int)(?:_|-)",
    re.IGNORECASE,
)

# Positive/negative voltage rails (+3.3V, +5V, +12V, +24V, 3V3, 5V, 12V, -5V, V3P3, etc.)
# and standard named supply rails (VCC, VDD, VBUS, VBAT, VIN, VSYS, AVDD, DVDD, PVDD, VCORE, etc.)
_POWER_VOLTAGE_RE = re.compile(
    r"(?:^|/|_|pwr_?)(?:"
    r"[+-]?\d+(?:\.\d+)?v(?:\d+)?|"
    r"[+-]?\d+v\d+|"
    r"v\d+p\d+"
    r")(?:$|_|[a-z](?:$|_)|_(?:in|out|reg|mcu|iso|usb|aux|sys|ana|dig|rf|io|core|pwr|rail|main|bus|mot|motor|chg|bat|raw|filt|sw|l|h))",
    re.IGNORECASE,
)

_POWER_NAMED_RE = re.compile(
    r"(?:^|/|_)(?:"
    r"vcc|vdd|vbus|vbat|vin|vsys|vmot|vmotor|vpwr|vmain|vout|vreg|"
    r"avdd|dvdd|pvdd|iovdd|vddio|vcore|vdda|vddd|vcca|vccd|vccq|vddq|"
    r"vee|vneg|vpos|vref|vpp|vaux|vbackup|v_bat|v_bus|v_in|v_sys|v_pwr|v_mot"
    r")(?:$|_|[0-9]|a$|d$)",
    re.IGNORECASE,
)


def _is_gnd_net(name: str) -> bool:
    if not name:
        return False
    cleaned = name.strip().replace("{slash}", "/")
    return bool(_GND_NET_RE.search(cleaned))


def _is_power_rail_name(name: str, exclude_gnd: bool = True) -> bool:
    """Return True if `name` represents a power supply rail (excluding GND when `exclude_gnd=True`)."""
    if not name or not name.strip():
        return False
    cleaned = name.strip().replace("{slash}", "/")
    leaf = cleaned.rsplit("/", 1)[-1]
    if not leaf:
        return False
    if exclude_gnd and _is_gnd_net(cleaned):
        return False
    if _NON_POWER_SIGNAL_RE.search(cleaned) or _NON_POWER_SIGNAL_RE.search(leaf):
        return False
    if leaf.startswith(("+", "-")) and re.search(r"\d", leaf):
        return True
    if _POWER_VOLTAGE_RE.search(leaf) or _POWER_NAMED_RE.search(leaf):
        return True
    return False


def detect_power_rails(board, exclude_gnd: bool = True) -> list[str]:
    """Scan board nets and footprint pads to identify power rails with >= 2 pads.

    Identifies positive/negative voltage rails (`+3.3V`, `+5V`, `+12V`, `+24V`, `3V3`, `5V`,
    `12V`, `-5V`, etc.) and named power nets (`VCC`, `VDD`, `VBUS`, `VBAT`, `VIN`, `VSYS`,
    `AVDD`, `DVDD`, etc.), excluding ground nets (`GND`, `AGND`, `DGND`, `PGND`, `VSS`, `EARTH`)
    when `exclude_gnd=True`.

    Returns:
        List of canonical board net names sorted by pad count descending, then name ascending.
    """
    pad_counts: dict[str, int] = {}
    canonical_by_norm: dict[str, str] = {}

    try:
        for n in board.get_nets():
            if n and n.name:
                canonical_by_norm[normalize_net_name(n.name)] = n.name
    except Exception:
        pass

    for fp in board.get_footprints():
        if not getattr(fp, "definition", None):
            continue
        for p in fp.definition.pads:
            nname = p.net.name if getattr(p, "net", None) and p.net.name else ""
            if not nname:
                continue
            norm = normalize_net_name(nname)
            canon = canonical_by_norm.setdefault(norm, nname)
            pad_counts[canon] = pad_counts.get(canon, 0) + 1

    detected: list[tuple[int, str]] = []
    for net_name, count in pad_counts.items():
        if count < 2:
            continue
        if _is_power_rail_name(net_name, exclude_gnd=exclude_gnd):
            detected.append((count, net_name))

    detected.sort(key=lambda item: (-item[0], item[1]))
    return [name for _, name in detected]


# ---------------------------------------------------------------------------
# Geometry helpers (pure Python / Shapely)
# ---------------------------------------------------------------------------


def _extract_polygons(geom: BaseGeometry | None) -> list[Polygon]:
    """Extract all valid non-empty Polygon components from any Shapely geometry."""
    if geom is None or geom.is_empty:
        return []
    if not geom.is_valid:
        geom = make_valid(geom)
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area > 1e-9 else []
    if isinstance(geom, MultiPolygon):
        return [g for g in geom.geoms if isinstance(g, Polygon) and not g.is_empty and g.area > 1e-9]
    if hasattr(geom, "geoms"):
        out: list[Polygon] = []
        for g in geom.geoms:
            out.extend(_extract_polygons(g))
        return out
    return []


def _deduplicate_seeds(
    rail_points: dict[str, list[tuple[float, float]]],
    min_dist_mm: float = 0.05,
) -> tuple[list[tuple[float, float, str]], list[str]]:
    """Deduplicate close points within each rail and nudge cross-rail coincidences.

    Returns `(seeds, warnings)` where each seed is `(x_mm, y_mm, rail_name)`.
    """
    warnings: list[str] = []
    seeds: list[tuple[float, float, str]] = []
    min_d2 = min_dist_mm * min_dist_mm

    for rail, pts in rail_points.items():
        kept_rail: list[tuple[float, float]] = []
        for raw_pt in pts:
            x, y = float(raw_pt[0]), float(raw_pt[1])
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            if any((x - kx) ** 2 + (y - ky) ** 2 < min_d2 for kx, ky in kept_rail):
                continue
            kept_rail.append((x, y))

        for x, y in kept_rail:
            # Guard against exact or near-exact coincidence with a DIFFERENT rail's seed
            conflict = any(
                (x - sx) ** 2 + (y - sy) ** 2 < (0.01 * 0.01)
                for sx, sy, sr in seeds
                if sr != rail
            )
            if conflict:
                warnings.append(
                    f"Rail '{rail}' has a seed at ({x:.3f}, {y:.3f}) coinciding with another rail; nudged by 0.02mm for Voronoi stability."
                )
                angle = (len(seeds) * 1.61803398875) * 2.0 * math.pi
                x += 0.02 * math.cos(angle)
                y += 0.02 * math.sin(angle)
            seeds.append((x, y, rail))

    return seeds, warnings


def _voronoi_cells_halfplane(
    seeds: list[tuple[float, float, str]],
    clip_poly: Polygon,
) -> dict[str, list[Polygon]]:
    """Exact O(N^2) half-plane clipping Voronoi fallback for degenerate seed configurations."""
    minx, miny, maxx, maxy = clip_poly.bounds
    span = max(maxx - minx, maxy - miny, 100.0) * 4.0
    cells_by_rail: dict[str, list[Polygon]] = {}

    for i, (xi, yi, rail) in enumerate(seeds):
        cell: BaseGeometry = clip_poly
        for j, (xj, yj, _) in enumerate(seeds):
            if i == j or cell.is_empty:
                continue
            dx, dy = xj - xi, yj - yi
            dist = math.hypot(dx, dy)
            if dist < 1e-9:
                continue
            mx, my = 0.5 * (xi + xj), 0.5 * (yi + yj)
            # Unit normal pointing from j toward i (kept side)
            nx, ny = -dx / dist, -dy / dist
            # Tangent along bisector
            tx, ty = -ny, nx
            half_plane = Polygon(
                [
                    (mx - tx * span, my - ty * span),
                    (mx + tx * span, my + ty * span),
                    (mx + tx * span + nx * span, my + ty * span + ny * span),
                    (mx - tx * span + nx * span, my - ty * span + ny * span),
                ]
            )
            cell = cell.intersection(half_plane)
        polys = _extract_polygons(cell)
        if polys:
            cells_by_rail.setdefault(rail, []).extend(polys)
    return cells_by_rail


def _compute_voronoi_regions(
    seeds: list[tuple[float, float, str]],
    usable_board: Polygon,
) -> dict[str, list[Polygon]]:
    """Compute bounded Voronoi cells clipped to `usable_board`, grouped by rail name."""
    if not seeds:
        return {}
    if len(seeds) == 1:
        return {seeds[0][2]: _extract_polygons(usable_board)}

    seed_pts = [Point(x, y) for x, y, _ in seeds]
    all_geom = unary_union([usable_board, MultiPoint(seed_pts)])
    minx, miny, maxx, maxy = all_geom.bounds
    pad = max(maxx - minx, maxy - miny, 50.0) * 1.5
    envelope = box(minx - pad, miny - pad, maxx + pad, maxy + pad)

    try:
        vd = voronoi_diagram(MultiPoint(seed_pts), envelope=envelope, edges=False)
        raw_cells = [g for g in vd.geoms if isinstance(g, Polygon) and not g.is_empty]
        if len(raw_cells) < len(seeds):
            return _voronoi_cells_halfplane(seeds, usable_board)

        tree = STRtree(seed_pts)
        cells_by_rail: dict[str, list[Polygon]] = {}
        matched_count = 0

        for cell in raw_cells:
            cand_idxs = tree.query(cell, predicate="intersects")
            best_idx: int | None = None
            for idx in cand_idxs:
                i = int(idx)
                if cell.contains(seed_pts[i]):
                    best_idx = i
                    break
            if best_idx is None:
                if len(cand_idxs) > 0:
                    best_idx = min((int(i) for i in cand_idxs), key=lambda i: cell.distance(seed_pts[i]))
                else:
                    best_idx = min(range(len(seed_pts)), key=lambda i: cell.distance(seed_pts[i]))
            matched_count += 1
            clipped = cell.intersection(usable_board)
            polys = _extract_polygons(clipped)
            if polys:
                rail = seeds[best_idx][2]
                cells_by_rail.setdefault(rail, []).extend(polys)

        if matched_count < len(seeds):
            return _voronoi_cells_halfplane(seeds, usable_board)
        return cells_by_rail
    except Exception:
        return _voronoi_cells_halfplane(seeds, usable_board)


def _poly_covers_point(poly: Polygon, pt: Point, tol: float = 1e-3) -> bool:
    return bool(poly.covers(pt) or poly.distance(pt) <= tol)


def _safe_simplify_polygon(
    poly: Polygon,
    tol_mm: float,
    usable_board: Polygon,
    keepout_union: BaseGeometry | None,
    other_raw_union: BaseGeometry | None,
    min_other_dist: float,
    covered_pts: list[Point],
) -> Polygon:
    """Simplify `poly` while preserving board inset, keepout exclusion, split gap, and pad coverage."""
    if tol_mm <= 0.0:
        return poly

    candidates: list[float] = []
    t = float(tol_mm)
    for _ in range(6):
        if t >= 0.004:
            candidates.append(t)
        t *= 0.5
    for extra in (0.05, 0.02, 0.005):
        if extra < tol_mm and extra not in candidates:
            candidates.append(extra)
    candidates = sorted(set(candidates), reverse=True)

    for cand_tol in candidates:
        cand = poly.simplify(cand_tol, preserve_topology=True)
        if not isinstance(cand, Polygon) or cand.is_empty or not cand.is_valid:
            continue
        if cand.difference(usable_board).area > 1e-4:
            continue
        if keepout_union is not None and not keepout_union.is_empty:
            if cand.intersection(keepout_union).area > 1e-6:
                continue
        if other_raw_union is not None and not other_raw_union.is_empty and min_other_dist > 0.0:
            if cand.distance(other_raw_union) < min_other_dist:
                continue
        if covered_pts and not all(_poly_covers_point(cand, pt) for pt in covered_pts):
            continue
        return cand

    return poly


def _compute_bridge_hints(
    rail: str,
    polys: list[Polygon],
    all_polygons_by_rail: dict[str, list[Polygon]],
) -> list[dict[str, Any]]:
    """Compute shortest MST bridge corridors connecting >1 disconnected islands of `rail`."""
    n = len(polys)
    if n <= 1:
        return []

    # Prim's MST over islands using exact nearest-point distance
    in_tree = {0}
    hints: list[dict[str, Any]] = []
    other_geoms = {
        r: unary_union(ps)
        for r, ps in all_polygons_by_rail.items()
        if r != rail and ps
    }

    while len(in_tree) < n:
        best_dist = float("inf")
        best_pair: tuple[int, int] | None = None
        best_pts: tuple[Point, Point] | None = None
        for i in in_tree:
            for j in range(n):
                if j in in_tree:
                    continue
                p1, p2 = nearest_points(polys[i], polys[j])
                d = float(p1.distance(p2))
                if d < best_dist:
                    best_dist = d
                    best_pair = (i, j)
                    best_pts = (p1, p2)
        if best_pair is None or best_pts is None:
            break
        in_tree.add(best_pair[1])
        p1, p2 = best_pts
        seg = LineString([p1, p2])
        crossing = sorted(
            r for r, g in other_geoms.items() if not g.is_empty and seg.intersects(g)
        )
        hints.append(
            {
                "from_mm": [round(float(p1.x), 3), round(float(p1.y), 3)],
                "to_mm": [round(float(p2.x), 3), round(float(p2.y), 3)],
                "length_mm": round(best_dist, 3),
                "crosses_rails": crossing,
                "suggestion": (
                    f"Add a bridge trace + vias on an adjacent copper layer between "
                    f"({p1.x:.2f}, {p1.y:.2f}) and ({p2.x:.2f}, {p2.y:.2f}) mm "
                    f"(~{best_dist:.2f} mm) to join disconnected '{rail}' islands."
                ),
            }
        )

    return hints


def compute_split_plane_polygons(
    board_poly: Polygon,
    rail_points: dict[str, list[tuple[float, float]]],
    keepout_polys: list[Polygon] | None = None,
    split_gap_mm: float = 0.4,
    edge_clearance_mm: float = 0.3,
    min_island_area_mm2: float = 2.0,
    simplify_tol_mm: float = 0.25,
) -> dict[str, Any]:
    """Compute non-overlapping, DRC-clean split power-plane polygons via bounded Voronoi partitioning.

    Args:
        board_poly: Shapely Polygon of the board outline (`Edge.Cuts`).
        rail_points: Mapping `{rail_net_name: [(x_mm, y_mm), ...]}` of pad & via coordinates.
        keepout_polys: Optional list of keepout/cutout Shapely Polygons subtracted from all power zones.
        split_gap_mm: Minimum copper-to-copper gap between adjacent voltage domains (default 0.4 mm).
        edge_clearance_mm: Board edge and keepout clearance pullback (default 0.3 mm).
        min_island_area_mm2: Drop pad-less sliver islands smaller than this area (default 2.0 mm²).
        simplify_tol_mm: Polygon simplification tolerance in mm (default 0.25 mm), safely bounded
            so simplification never violates `split_gap_mm`, `edge_clearance_mm`, or keepouts.

    Returns:
        Dict with `polygons_by_rail`, `area_mm2_by_rail`, `coverage_pct_by_rail`,
        `pads_covered_by_rail`, `pads_missed_by_rail`, `missed_pads_by_rail`,
        `disconnected_rails`, `min_inter_rail_gap_mm`, `overlap_area_mm2`, and `warnings`.
    """
    warnings: list[str] = []
    split_gap = max(0.0, float(split_gap_mm))
    edge_clr = max(0.0, float(edge_clearance_mm))
    min_island = max(0.0, float(min_island_area_mm2))
    simp_tol = max(0.0, float(simplify_tol_mm))

    # 1. Validate & inset board outline
    if board_poly is None or board_poly.is_empty:
        return {
            "polygons_by_rail": {},
            "area_mm2_by_rail": {},
            "coverage_pct_by_rail": {},
            "pads_covered_by_rail": {},
            "pads_missed_by_rail": {},
            "missed_pads_by_rail": {},
            "disconnected_rails": [],
            "min_inter_rail_gap_mm": None,
            "overlap_area_mm2": 0.0,
            "warnings": ["Board outline polygon is empty."],
        }

    valid_board_polys = _extract_polygons(board_poly)
    if not valid_board_polys:
        return {
            "polygons_by_rail": {},
            "area_mm2_by_rail": {},
            "coverage_pct_by_rail": {},
            "pads_covered_by_rail": {},
            "pads_missed_by_rail": {},
            "missed_pads_by_rail": {},
            "disconnected_rails": [],
            "min_inter_rail_gap_mm": None,
            "overlap_area_mm2": 0.0,
            "warnings": ["Board outline polygon is invalid or zero-area."],
        }
    clean_board = unary_union(valid_board_polys)
    usable_geom = (
        clean_board.buffer(-edge_clr, join_style="mitre", mitre_limit=2.0)
        if edge_clr > 0.0
        else clean_board
    )
    usable_polys = _extract_polygons(usable_geom)
    if not usable_polys:
        return {
            "polygons_by_rail": {},
            "area_mm2_by_rail": {},
            "coverage_pct_by_rail": {},
            "pads_covered_by_rail": {},
            "pads_missed_by_rail": {},
            "missed_pads_by_rail": {},
            "disconnected_rails": [],
            "min_inter_rail_gap_mm": None,
            "overlap_area_mm2": 0.0,
            "warnings": [f"Board polygon vanished after applying edge_clearance_mm={edge_clr} mm."],
        }
    usable_board = max(usable_polys, key=lambda p: p.area) if len(usable_polys) == 1 else unary_union(usable_polys)

    # Active rails with at least one valid coordinate
    active_rail_pts: dict[str, list[tuple[float, float]]] = {}
    for rail, pts in rail_points.items():
        clean_pts = [
            (float(p[0]), float(p[1]))
            for p in (pts or [])
            if len(p) >= 2 and math.isfinite(float(p[0])) and math.isfinite(float(p[1]))
        ]
        if clean_pts:
            active_rail_pts[rail] = clean_pts
        else:
            warnings.append(f"Rail '{rail}' has no valid pad/via coordinates and was skipped.")

    if not active_rail_pts:
        return {
            "polygons_by_rail": {},
            "area_mm2_by_rail": {},
            "coverage_pct_by_rail": {},
            "pads_covered_by_rail": {},
            "pads_missed_by_rail": {},
            "missed_pads_by_rail": {},
            "disconnected_rails": [],
            "min_inter_rail_gap_mm": None,
            "overlap_area_mm2": 0.0,
            "warnings": warnings + ["No power rails with seed points provided."],
        }

    # Prepare expanded keepout union
    expanded_keepouts: list[BaseGeometry] = []
    for kp in keepout_polys or []:
        for kpoly in _extract_polygons(kp):
            exp = (
                kpoly.buffer(edge_clr, join_style="mitre", mitre_limit=2.0)
                if edge_clr > 0.0
                else kpoly
            )
            if not exp.is_empty:
                expanded_keepouts.append(exp)
    keepout_union: BaseGeometry | None = unary_union(expanded_keepouts) if expanded_keepouts else None

    rail_names = list(active_rail_pts.keys())

    # 2. Compute raw Voronoi regions (or single-rail full board)
    raw_regions: dict[str, BaseGeometry] = {}
    if len(rail_names) == 1:
        r0 = rail_names[0]
        raw_regions[r0] = usable_board
    else:
        seeds, dedup_warns = _deduplicate_seeds(active_rail_pts, min_dist_mm=0.05)
        warnings.extend(dedup_warns)
        cells_by_rail = _compute_voronoi_regions(seeds, usable_board)
        for rail in rail_names:
            cells = cells_by_rail.get(rail) or []
            raw_regions[rail] = unary_union(cells) if cells else Polygon()

    # 3. Subtract expanded keepouts & apply exact inter-rail clearance erosion
    # Using quad_segs=6 and scaling half_gap by 1/cos(pi/(4*quad_segs)) ensures even inscribed
    # buffer chords satisfy Euclidean distance >= split_gap / 2 from neighboring raw regions,
    # guaranteeing >= split_gap between every pair of distinct rail polygons while keeping
    # exact edge_clearance_mm along the outer board boundary!
    quad_segs = 6
    half_gap = split_gap / 2.0
    eff_half_gap = (
        half_gap / math.cos(math.pi / (4 * quad_segs))
        if half_gap > 0.0
        else 0.0
    )
    min_other_dist = max(0.0, half_gap - 0.002)

    other_raw_by_rail: dict[str, BaseGeometry | None] = {}
    eroded_regions: dict[str, BaseGeometry] = {}

    for rail in rail_names:
        reg = raw_regions.get(rail, Polygon())
        if reg.is_empty:
            other_raw_by_rail[rail] = None
            eroded_regions[rail] = Polygon()
            continue

        if keepout_union is not None and not keepout_union.is_empty:
            reg = reg.difference(keepout_union)

        if len(rail_names) > 1 and eff_half_gap > 0.0:
            others = [raw_regions[o] for o in rail_names if o != rail and not raw_regions[o].is_empty]
            if others:
                other_u = unary_union(others)
                other_raw_by_rail[rail] = other_u
                reg = reg.difference(other_u.buffer(eff_half_gap, quad_segs=quad_segs))
            else:
                other_raw_by_rail[rail] = None
        else:
            other_raw_by_rail[rail] = None

        eroded_regions[rail] = reg

    # 4. Extract valid rings, filter dead slivers, simplify safely, and verify pad coverage
    polygons_by_rail: dict[str, list[Polygon]] = {}
    area_mm2_by_rail: dict[str, float] = {}
    coverage_pct_by_rail: dict[str, float] = {}
    pads_covered_by_rail: dict[str, int] = {}
    pads_missed_by_rail: dict[str, int] = {}
    missed_pads_by_rail: dict[str, list[list[float]]] = {}

    for rail in rail_names:
        orig_pts = [Point(x, y) for x, y in active_rail_pts[rail]]
        raw_polys = _extract_polygons(eroded_regions[rail])
        other_u = other_raw_by_rail.get(rail)

        # Classify components by whether they contain >= 1 pad of this rail
        polys_with_pads: list[tuple[Polygon, list[Point]]] = []
        padless_polys: list[Polygon] = []
        for poly in raw_polys:
            hits = [pt for pt in orig_pts if _poly_covers_point(poly, pt)]
            if hits:
                polys_with_pads.append((poly, hits))
            else:
                padless_polys.append(poly)

        kept_pairs: list[tuple[Polygon, list[Point]]] = []
        for poly, hits in polys_with_pads:
            if poly.area < min_island:
                warnings.append(
                    f"Rail '{rail}' has a small island ({poly.area:.2f} mm² < {min_island:.2f} mm²) "
                    f"kept to preserve copper coverage for {len(hits)} pad(s)."
                )
            kept_pairs.append((poly, hits))

        # Only keep pad-less polygons if the rail has NO pad-bearing polygons at all (e.g. edge pads),
        # and only when >= min_island_area_mm2. Otherwise drop dead floating islands!
        if not kept_pairs:
            for poly in padless_polys:
                if poly.area >= min_island:
                    kept_pairs.append((poly, []))
        elif padless_polys:
            dropped = [p for p in padless_polys if p.area >= 0.05]
            if dropped:
                warnings.append(
                    f"Dropped {len(dropped)} unpowered floating island(s) on rail '{rail}' "
                    f"(total {sum(p.area for p in dropped):.2f} mm² with 0 pads)."
                )

        # Sort largest island first for deterministic output
        kept_pairs.sort(key=lambda item: item[0].area, reverse=True)

        final_polys: list[Polygon] = []
        for poly, hits in kept_pairs:
            simp = _safe_simplify_polygon(
                poly=poly,
                tol_mm=simp_tol,
                usable_board=usable_board,
                keepout_union=keepout_union,
                other_raw_union=other_u,
                min_other_dist=min_other_dist,
                covered_pts=hits,
            )
            final_polys.append(simp)

        polygons_by_rail[rail] = final_polys
        area_mm2_by_rail[rail] = round(sum(p.area for p in final_polys), 3)

        covered = 0
        missed_coords: list[list[float]] = []
        for pt in orig_pts:
            if any(_poly_covers_point(p, pt) for p in final_polys):
                covered += 1
            else:
                missed_coords.append([round(float(pt.x), 3), round(float(pt.y), 3)])
        total = len(orig_pts)
        pads_covered_by_rail[rail] = covered
        pads_missed_by_rail[rail] = total - covered
        missed_pads_by_rail[rail] = missed_coords
        coverage_pct_by_rail[rail] = round(100.0 * covered / total, 1) if total > 0 else 100.0
        if missed_coords:
            warnings.append(
                f"Rail '{rail}': {len(missed_coords)}/{total} pad(s) fell outside synthesized copper "
                f"(inside keepout, near board edge, or within split_gap_mm of another rail)."
            )

    # 5. Disconnected-rail detection + shortest bridge corridor hints
    disconnected_rails: list[dict[str, Any]] = []
    for rail in rail_names:
        rpolys = polygons_by_rail.get(rail) or []
        if len(rpolys) > 1:
            bridge_hints = _compute_bridge_hints(rail, rpolys, polygons_by_rail)
            disconnected_rails.append(
                {
                    "rail": rail,
                    "island_count": len(rpolys),
                    "island_areas_mm2": [round(p.area, 2) for p in rpolys],
                    "bridge_hints": bridge_hints,
                }
            )
            shortest = min((h["length_mm"] for h in bridge_hints), default=0.0)
            warnings.append(
                f"Rail '{rail}' is split into {len(rpolys)} disconnected copper islands on this layer "
                f"(shortest bridge corridor: {shortest:.2f} mm). Route a bridge trace/via on another layer to join them."
            )

    # 6. Measure exact minimum inter-rail gap & verify zero overlap
    min_gap: float | None = None
    max_overlap = 0.0
    non_empty_rails = [r for r in rail_names if polygons_by_rail.get(r)]
    for i in range(len(non_empty_rails)):
        r1 = non_empty_rails[i]
        for j in range(i + 1, len(non_empty_rails)):
            r2 = non_empty_rails[j]
            for p1 in polygons_by_rail[r1]:
                for p2 in polygons_by_rail[r2]:
                    ov = float(p1.intersection(p2).area)
                    if ov > max_overlap:
                        max_overlap = ov
                    d = float(p1.distance(p2))
                    if min_gap is None or d < min_gap:
                        min_gap = d

    return {
        "polygons_by_rail": polygons_by_rail,
        "area_mm2_by_rail": area_mm2_by_rail,
        "coverage_pct_by_rail": coverage_pct_by_rail,
        "pads_covered_by_rail": pads_covered_by_rail,
        "pads_missed_by_rail": pads_missed_by_rail,
        "missed_pads_by_rail": missed_pads_by_rail,
        "disconnected_rails": disconnected_rails,
        "min_inter_rail_gap_mm": round(min_gap, 4) if min_gap is not None else None,
        "overlap_area_mm2": round(max_overlap, 6),
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# KiCad S-expression board outline & keepout extraction
# ---------------------------------------------------------------------------

_NUM_RE = r"(-?[\d.]+(?:[eE][-+]?\d+)?)"
_XY_RE = re.compile(r"\(xy\s+" + _NUM_RE + r"\s+" + _NUM_RE + r"\)")
_START_RE = re.compile(r"\(start\s+" + _NUM_RE + r"\s+" + _NUM_RE + r"\)")
_MID_RE = re.compile(r"\(mid\s+" + _NUM_RE + r"\s+" + _NUM_RE + r"\)")
_END_RE = re.compile(r"\(end\s+" + _NUM_RE + r"\s+" + _NUM_RE + r"\)")
_CENTER_RE = re.compile(r"\(center\s+" + _NUM_RE + r"\s+" + _NUM_RE + r"\)")
_AT_RE = re.compile(r"^\(at\s+" + _NUM_RE + r"\s+" + _NUM_RE + r"(?:\s+" + _NUM_RE + r")?")
_LAYER_SINGLE_RE = re.compile(r'\(layer\s+"([^"]+)"\)')
_LAYERS_MULTI_RE = re.compile(r"\(layers\s+([^)]+)\)")


def _sexpr_top_children(block: str) -> list[str]:
    """Return direct child S-expressions of a balanced `(head ...)` block (string-aware)."""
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
                out.append(block[start : i + 1])
                start = -1
            depth -= 1
            if depth == 0:
                break
    return out


def _discretize_arc(
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    steps: int = 16,
) -> list[tuple[float, float]]:
    """Discretize a 3-point KiCad circular arc (start, mid, end) into polyline points."""
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    d = 2.0 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if abs(d) < 1e-9:
        return [p1, p2, p3]
    ux = ((x1 * x1 + y1 * y1) * (y2 - y3) + (x2 * x2 + y2 * y2) * (y3 - y1) + (x3 * x3 + y3 * y3) * (y1 - y2)) / d
    uy = ((x1 * x1 + y1 * y1) * (x3 - x2) + (x2 * x2 + y2 * y2) * (x1 - x3) + (x3 * x3 + y3 * y3) * (x2 - x1)) / d
    r = math.hypot(x1 - ux, y1 - uy)
    if r < 1e-6:
        return [p1, p3]

    a1 = math.atan2(y1 - uy, x1 - ux)
    a2 = math.atan2(y2 - uy, x2 - ux)
    a3 = math.atan2(y3 - uy, x3 - ux)

    def _norm(ang: float) -> float:
        return ang % (2.0 * math.pi)

    ccw_13 = _norm(a3 - a1)
    ccw_12 = _norm(a2 - a1)
    if ccw_12 <= ccw_13:
        sweep = ccw_13
    else:
        sweep = -(2.0 * math.pi - ccw_13)

    pts = [p1]
    for k in range(1, steps):
        ang = a1 + sweep * (k / steps)
        pts.append((ux + r * math.cos(ang), uy + r * math.sin(ang)))
    pts.append(p3)
    return pts


def _zone_applies_to_layer(zone_block: str, canonical_layer: str) -> bool:
    """Return True if a KiCad `(zone ...)` block applies to `canonical_layer`."""
    target = canonical_layer.lower()
    m_multi = _LAYERS_MULTI_RE.search(zone_block[:600])
    if m_multi:
        tokens = [t.strip().strip('"').lower() for t in m_multi.group(1).split()]
        for tok in tokens:
            if tok == target or tok in ("*.cu", "f&b.cu"):
                if tok == "f&b.cu" and target not in ("f.cu", "b.cu"):
                    continue
                return True
        return False
    m_single = _LAYER_SINGLE_RE.search(zone_block[:600])
    if m_single:
        tok = m_single.group(1).strip().lower()
        return tok == target or tok == "*.cu"
    return False


def _zone_is_rule_area(z: Any) -> bool:
    if getattr(z, "type", None) == ZoneType.ZT_RULE_AREA:
        return True
    fn = getattr(z, "is_rule_area", None)
    if callable(fn):
        try:
            return bool(fn())
        except Exception:
            return False
    return bool(fn)


def _extract_board_outline_and_keepouts(
    board,
    canonical_layer: str,
    pcb_text: str,
) -> tuple[Polygon, list[Polygon]]:
    """Extract the outer Edge.Cuts Polygon plus all cutouts and keepouts on `canonical_layer`."""
    edge_polys: list[Polygon] = []
    edge_lines: list[LineString] = []
    keepouts: list[Polygon] = []

    if pcb_text:
        children = _sexpr_top_children(pcb_text)
        for child in children:
            if child.startswith("(gr_") and "Edge.Cuts" in child:
                lm = _LAYER_SINGLE_RE.search(child)
                if not lm or lm.group(1) != "Edge.Cuts":
                    continue
                if child.startswith("(gr_rect"):
                    ms, me = _START_RE.search(child), _END_RE.search(child)
                    if ms and me:
                        x0, y0 = float(ms.group(1)), float(ms.group(2))
                        x1, y1 = float(me.group(1)), float(me.group(2))
                        if abs(x1 - x0) > 1e-4 and abs(y1 - y0) > 1e-4:
                            edge_polys.append(box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))
                elif child.startswith("(gr_circle"):
                    mc, me = _CENTER_RE.search(child), _END_RE.search(child)
                    if mc and me:
                        cx, cy = float(mc.group(1)), float(mc.group(2))
                        ex, ey = float(me.group(1)), float(me.group(2))
                        r = math.hypot(ex - cx, ey - cy)
                        if r > 1e-4:
                            edge_polys.append(Point(cx, cy).buffer(r, quad_segs=24))
                elif child.startswith("(gr_poly"):
                    pts = [(float(x), float(y)) for x, y in _XY_RE.findall(child)]
                    if len(pts) >= 3:
                        edge_polys.extend(_extract_polygons(Polygon(pts)))
                elif child.startswith("(gr_line"):
                    ms, me = _START_RE.search(child), _END_RE.search(child)
                    if ms and me:
                        p1 = (float(ms.group(1)), float(ms.group(2)))
                        p2 = (float(me.group(1)), float(me.group(2)))
                        if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) > 1e-5:
                            edge_lines.append(LineString([p1, p2]))
                elif child.startswith("(gr_arc"):
                    ms, mm, me = _START_RE.search(child), _MID_RE.search(child), _END_RE.search(child)
                    if ms and mm and me:
                        p1 = (float(ms.group(1)), float(ms.group(2)))
                        p2 = (float(mm.group(1)), float(mm.group(2)))
                        p3 = (float(me.group(1)), float(me.group(2)))
                        arc_pts = _discretize_arc(p1, p2, p3, steps=16)
                        edge_lines.append(LineString(arc_pts))
            elif child.startswith("(zone") and "(keepout" in child:
                if "(copperpour not_allowed)" in child and _zone_applies_to_layer(child, canonical_layer):
                    p_idx = child.find("(polygon")
                    if p_idx >= 0:
                        pts = [(float(x), float(y)) for x, y in _XY_RE.findall(child[p_idx:])]
                        if len(pts) >= 3:
                            keepouts.extend(_extract_polygons(Polygon(pts)))
            elif child.startswith("(footprint") and "(zone" in child and "(keepout" in child:
                fx = fy = frot = 0.0
                fp_children = _sexpr_top_children(child)
                for fc in fp_children:
                    if fc.startswith("(at "):
                        ma = _AT_RE.match(fc)
                        if ma:
                            fx, fy = float(ma.group(1)), float(ma.group(2))
                            frot = float(ma.group(3)) if ma.group(3) else 0.0
                            break
                ang = math.radians(frot)
                ca, sa = math.cos(ang), math.sin(ang)
                for fc in fp_children:
                    if fc.startswith("(zone") and "(keepout" in fc and "(copperpour not_allowed)" in fc:
                        if _zone_applies_to_layer(fc, canonical_layer):
                            p_idx = fc.find("(polygon")
                            if p_idx >= 0:
                                raw_pts = [(float(x), float(y)) for x, y in _XY_RE.findall(fc[p_idx:])]
                                gpts = [
                                    (fx + lx * ca + ly * sa, fy - lx * sa + ly * ca)
                                    for lx, ly in raw_pts
                                ]
                                if len(gpts) >= 3:
                                    keepouts.extend(_extract_polygons(Polygon(gpts)))

    if edge_lines:
        try:
            for p in polygonize(edge_lines):
                edge_polys.extend(_extract_polygons(p))
        except Exception:
            pass

    if edge_polys:
        edge_polys.sort(key=lambda p: p.area, reverse=True)
        outer = edge_polys[0]
        # Any smaller Edge.Cuts polygon enclosed inside the outer outline is an interior cutout!
        for sub in edge_polys[1:]:
            if outer.contains(sub.representative_point()) or (
                sub.intersection(outer).area / max(sub.area, 1e-9) > 0.5
            ):
                keepouts.append(sub)
    else:
        min_x, min_y, max_x, max_y = get_board_bounds_mm(board)
        outer = box(min_x, min_y, max_x, max_y)

    # Fallback: if no keepouts came from S-expr text, inspect live board rule-area zones directly
    if not pcb_text:
        target_lid = resolve_layer(board, canonical_layer)
        for z in board.get_zones():
            if not _zone_is_rule_area(z):
                continue
            z_layers = [int(l) for l in (getattr(z, "layers", None) or [])]
            if z_layers and int(target_lid) not in z_layers:
                continue
            ras = getattr(z, "rule_area_settings", None)
            if ras is not None and not getattr(ras, "keepout_copper", True):
                continue
            pts: list[tuple[float, float]] = []
            try:
                ol = z.outline
                if ol and getattr(ol, "outline", None):
                    for node in ol.outline.nodes:
                        pts.append((to_mm(node.point.x), to_mm(node.point.y)))
            except Exception:
                pass
            if len(pts) >= 3:
                keepouts.extend(_extract_polygons(Polygon(pts)))
            else:
                bb = board.get_item_bounding_box(z)
                if bb is not None:
                    x0, y0 = to_mm(bb.pos.x), to_mm(bb.pos.y)
                    keepouts.append(box(x0, y0, x0 + to_mm(bb.size.x), y0 + to_mm(bb.size.y)))

    return outer, keepouts


# ---------------------------------------------------------------------------
# Layer stackup validation & KiCad Zone construction
# ---------------------------------------------------------------------------


def _available_copper_layers(board) -> list[str]:
    """Return canonical copper layer names available in `board`'s physical stackup."""
    try:
        count = int(board.get_copper_layer_count())
    except Exception:
        count = 2
    count = max(2, count)
    layers = ["F.Cu"]
    for i in range(1, count - 1):
        layers.append(f"In{i}.Cu")
    layers.append("B.Cu")
    return layers


def _canonicalize_copper_layer(layer: str) -> str:
    """Normalize user-provided copper layer name (e.g. 'in2.cu' -> 'In2.Cu', 'front' -> 'F.Cu')."""
    key = layer.strip().lower()
    if key in ("f.cu", "front", "top"):
        return "F.Cu"
    if key in ("b.cu", "back", "bottom"):
        return "B.Cu"
    m = re.match(r"^in(\d+)\.cu$", key)
    if m:
        return f"In{int(m.group(1))}.Cu"
    return layer.strip()


def _resolve_copper_layer_id(board, canonical_layer: str) -> int:
    if canonical_layer == "F.Cu":
        return int(BoardLayer.BL_F_Cu)
    if canonical_layer == "B.Cu":
        return int(BoardLayer.BL_B_Cu)
    m = re.match(r"^In(\d+)\.Cu$", canonical_layer)
    if m:
        attr = f"BL_In{int(m.group(1))}_Cu"
        if hasattr(BoardLayer, attr):
            return int(getattr(BoardLayer, attr))
    return int(resolve_layer(board, canonical_layer))


def _shapely_to_kipy_polygon(poly: Polygon) -> PolygonWithHoles:
    """Convert a Shapely Polygon (with optional holes) into a KiCad `PolygonWithHoles`."""
    pl = PolyLine()
    pl.closed = True
    ext_coords = list(poly.exterior.coords)
    if len(ext_coords) > 1 and ext_coords[0] == ext_coords[-1]:
        ext_coords = ext_coords[:-1]
    for cx, cy in ext_coords:
        pl.append(PolyLineNode.from_xy(from_mm(float(cx)), from_mm(float(cy))))
    pwh = PolygonWithHoles()
    pwh.outline = pl

    for interior in poly.interiors:
        h_coords = list(interior.coords)
        if len(h_coords) > 1 and h_coords[0] == h_coords[-1]:
            h_coords = h_coords[:-1]
        if len(h_coords) >= 3:
            hpl = PolyLine()
            hpl.closed = True
            for hx, hy in h_coords:
                hpl.append(PolyLineNode.from_xy(from_mm(float(hx)), from_mm(float(hy))))
            pwh.add_hole(hpl)

    return pwh


# ---------------------------------------------------------------------------
# MCP Tool: split_power_plane
# ---------------------------------------------------------------------------


def split_power_plane(
    layer: str = "In2.Cu",
    rail_nets: list[str] | None = None,
    split_gap_mm: float = 0.4,
    edge_clearance_mm: float = 0.3,
    clearance_mm: float = 0.25,
    replace_existing_on_layer: bool = True,
    refill_zones: bool = True,
    dry_run: bool = False,
) -> str:
    """Synthesize non-overlapping, DRC-clean split power-plane copper zones on a copper layer.

    Uses bounded Voronoi partitioning over pad & via coordinates of each voltage rail,
    subtracts board cutouts and RF/copper keepouts, erodes inter-rail boundaries by
    `split_gap_mm / 2` (preserving exact `edge_clearance_mm` at the board outline), verifies
    pad coverage & island connectivity, and creates KiCad `Zone` items in one undoable commit.

    Args:
        layer: Target copper layer (default `'In2.Cu'`; must exist in the board's stackup).
        rail_nets: Optional list of voltage rail net names (e.g. `['+12V', '+5V', '+3.3V']`).
            If omitted (`None`), auto-detects power rails with >= 2 pads (excluding GND).
        split_gap_mm: Minimum copper-to-copper clearance between adjacent rail zones (default 0.4 mm).
        edge_clearance_mm: Inset from `Edge.Cuts` and pullback from keepouts/cutouts (default 0.3 mm).
        clearance_mm: KiCad local zone clearance in mm for each created Zone (default 0.25 mm).
        replace_existing_on_layer: If True (default), removes existing non-keepout zones on `layer`.
        refill_zones: If True (default), runs KiCad zone refill after creating the split zones.
        dry_run: If True, computes geometry and reports full diagnostics without modifying the board.
    """
    _, board = connect()

    # 1. Validate copper layer exists in the board stackup
    canonical_layer = _canonicalize_copper_layer(layer)
    available_layers = _available_copper_layers(board)
    if canonical_layer not in available_layers:
        cu_count = len(available_layers)
        return json.dumps(
            {
                "status": "error",
                "layer": canonical_layer,
                "copper_layer_count": cu_count,
                "available_copper_layers": available_layers,
                "error": (
                    f"Layer '{canonical_layer}' does not exist on this {cu_count}-layer board "
                    f"(available copper layers: {', '.join(available_layers)}). "
                    f"Use 'F.Cu'/'B.Cu' or switch the board stackup to 4+ layers "
                    f"(File -> Board Setup -> Physical Stackup)."
                ),
            },
            separators=(",", ":"),
        )

    target_layer_id = _resolve_copper_layer_id(board, canonical_layer)

    # 2. Extract Edge.Cuts polygon & keepout polygons on `canonical_layer`
    pcb_text = ""
    try:
        with temp_board_snapshot(board) as snap_pcb:
            pcb_text = snap_pcb.read_text(encoding="utf-8", errors="replace")
    except Exception:
        try:
            pcb_text = board.get_as_string()
        except Exception:
            pcb_text = ""

    board_poly, keepout_polys = _extract_board_outline_and_keepouts(board, canonical_layer, pcb_text)

    # 3. Determine target rails & resolve KiCad Net objects
    extra_warnings: list[str] = []
    if rail_nets is None:
        requested_names = detect_power_rails(board, exclude_gnd=True)
        if not requested_names:
            return json.dumps(
                {
                    "status": "error",
                    "layer": canonical_layer,
                    "error": (
                        "Auto-detection found no power rails with >= 2 pads (excluding GND). "
                        "Pass `rail_nets=['+5V', '+3.3V', ...]` explicitly."
                    ),
                },
                separators=(",", ":"),
            )
    else:
        requested_names = [str(n).strip() for n in rail_nets if str(n).strip()]
        if not requested_names:
            return json.dumps(
                {
                    "status": "error",
                    "layer": canonical_layer,
                    "error": "`rail_nets` was empty; provide at least one valid net name or omit for auto-detection.",
                },
                separators=(",", ":"),
            )

    resolved_nets: dict[str, Any] = {}
    norm_to_canon: dict[str, str] = {}
    for req in requested_names:
        net_obj = resolve_net(board, req)
        if net_obj is None:
            extra_warnings.append(f"Requested rail net '{req}' was not found on the board and was skipped.")
            continue
        if net_obj.name not in resolved_nets:
            resolved_nets[net_obj.name] = net_obj
            norm_to_canon[normalize_net_name(net_obj.name)] = net_obj.name

    if not resolved_nets:
        return json.dumps(
            {
                "status": "error",
                "layer": canonical_layer,
                "error": f"None of the requested rail_nets {requested_names} exist on the board.",
                "warnings": extra_warnings,
            },
            separators=(",", ":"),
        )

    # 4. Collect pad & via coordinates for each resolved rail (skipping far off-board ratsnest parts)
    rail_points: dict[str, list[tuple[float, float]]] = {name: [] for name in resolved_nets}
    board_capture_zone = board_poly.buffer(1.0)
    offboard_skipped: dict[str, int] = {}

    for fp in board.get_footprints():
        if not getattr(fp, "definition", None):
            continue
        for p in fp.definition.pads:
            nname = p.net.name if getattr(p, "net", None) and p.net.name else ""
            if not nname:
                continue
            canon = norm_to_canon.get(normalize_net_name(nname))
            if canon is None:
                continue
            px, py = to_mm(p.position.x), to_mm(p.position.y)
            if board_capture_zone.covers(Point(px, py)):
                rail_points[canon].append((px, py))
            else:
                offboard_skipped[canon] = offboard_skipped.get(canon, 0) + 1

    for v in board.get_vias():
        nname = v.net.name if getattr(v, "net", None) and v.net.name else ""
        if not nname:
            continue
        canon = norm_to_canon.get(normalize_net_name(nname))
        if canon is None:
            continue
        vx, vy = to_mm(v.position.x), to_mm(v.position.y)
        if board_capture_zone.covers(Point(vx, vy)):
            rail_points[canon].append((vx, vy))

    for rail, cnt in offboard_skipped.items():
        extra_warnings.append(
            f"Skipped {cnt} off-board pad(s) on rail '{rail}' sitting outside Edge.Cuts."
        )

    active_rails = {r: pts for r, pts in rail_points.items() if pts}
    if not active_rails:
        return json.dumps(
            {
                "status": "error",
                "layer": canonical_layer,
                "error": (
                    f"No pads or vias inside Edge.Cuts were found for rails {list(resolved_nets.keys())}."
                ),
                "warnings": extra_warnings,
            },
            separators=(",", ":"),
        )

    # 5. Run pure-Python Voronoi split-plane geometry solver
    geom_result = compute_split_plane_polygons(
        board_poly=board_poly,
        rail_points=active_rails,
        keepout_polys=keepout_polys,
        split_gap_mm=split_gap_mm,
        edge_clearance_mm=edge_clearance_mm,
    )
    all_warnings = extra_warnings + list(geom_result["warnings"])
    polygons_by_rail: dict[str, list[Polygon]] = geom_result["polygons_by_rail"]

    # 6. Build KiCad Zone objects
    new_zones: list[Zone] = []
    for rail, polys in polygons_by_rail.items():
        net_obj = resolved_nets[rail]
        for idx, poly in enumerate(polys):
            z = Zone()
            z.type = ZoneType.ZT_COPPER
            z.net = net_obj
            z.layers = [target_layer_id]
            z.clearance = from_mm(float(clearance_mm))
            z.priority = 0
            suffix = "" if len(polys) == 1 else f"_{idx + 1}"
            z.name = f"SplitPlane_{net_obj.name}_{canonical_layer}{suffix}"
            z.outline = _shapely_to_kipy_polygon(poly)
            new_zones.append(z)

    # 7. Commit live (unless dry_run=True)
    zones_replaced = 0
    zones_created = 0
    did_refill = False

    if not dry_run:
        zones_to_remove: list[Zone] = []
        if replace_existing_on_layer:
            for existing in board.get_zones():
                if _zone_is_rule_area(existing):
                    continue
                e_layers = [int(l) for l in (getattr(existing, "layers", None) or [])]
                if int(target_layer_id) in e_layers:
                    if len(e_layers) == 1:
                        zones_to_remove.append(existing)
                    else:
                        all_warnings.append(
                            f"Existing multi-layer zone '{getattr(existing, 'name', '') or 'unnamed'}' "
                            f"also spans '{canonical_layer}' and was preserved to avoid removing copper on other layers."
                        )

        with live_commit(
            board,
            f"KiCad Pilot: split power plane on {canonical_layer} ({len(new_zones)} zone(s))",
        ):
            if zones_to_remove:
                board.remove_items(zones_to_remove)
                zones_replaced = len(zones_to_remove)
            if new_zones:
                board.create_items(new_zones)
                zones_created = len(new_zones)

        if refill_zones and new_zones:
            board.refill_zones()
            did_refill = True

    payload: dict[str, Any] = {
        "status": "ok",
        "layer": canonical_layer,
        "rails": list(polygons_by_rail.keys()),
        "zones_created": zones_created,
        "zones_planned": len(new_zones),
        "zones_replaced": zones_replaced,
        "area_mm2_by_rail": geom_result["area_mm2_by_rail"],
        "min_inter_rail_gap_mm": geom_result["min_inter_rail_gap_mm"],
        "overlap_area_mm2": geom_result["overlap_area_mm2"],
        "coverage_pct_by_rail": geom_result["coverage_pct_by_rail"],
        "pads_covered_by_rail": geom_result["pads_covered_by_rail"],
        "pads_missed_by_rail": geom_result["pads_missed_by_rail"],
        "disconnected_rails": geom_result["disconnected_rails"],
        "keepouts_subtracted": len(keepout_polys),
        "split_gap_mm": float(split_gap_mm),
        "edge_clearance_mm": float(edge_clearance_mm),
        "clearance_mm": float(clearance_mm),
        "refilled": did_refill,
        "dry_run": bool(dry_run),
        "undoable": not dry_run,
        "warnings": all_warnings,
    }
    return json.dumps(payload, separators=(",", ":"))


SPLIT_PLANE_TOOLS = [split_power_plane]
