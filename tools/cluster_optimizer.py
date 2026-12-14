"""Upgrade #5: Joint Placement + Rotation + Corridor-Aware Test-Point Solver.

Pure, fast, deterministic 2D geometry solver for local PCB subcircuit clusters:
- Eliminates backwards component rotations (e.g. fuse/diode/resistor wrap-around U-turns)
  via Manhattan wirelength + ratsnest crossing count + pad outward-vector backtrack penalty.
- Untangles coupled passives (e.g. I2C pull-ups R20/R21 + decoupling cap C19 around U9)
  via 2-pass Gauss-Seidel coordinate descent over (dx, dy, rot) plus coupled pair swaps.
- Relocates test points (TP*) that sit inside active signal routing corridors cleanly onto
  the outer perimeter of their subcircuit, respecting courtyards, Edge.Cuts, and keepouts.
"""

from __future__ import annotations

import math
import re
from typing import Any, Iterable

_TP_REF_RE = re.compile(r"^TP(\d+|[_\-].*)?$", re.IGNORECASE)
_TP_TEXT_RE = re.compile(r"test[\s_\-]?point|test[\s_\-]?pad|testpad", re.IGNORECASE)
_GND_NET_RE = re.compile(r"^(gnd.*|agnd.*|dgnd.*|pgnd.*|gnda.*|gndd.*|vss.*|earth.*)$", re.IGNORECASE)
_POWER_NET_RE = re.compile(
    r"^([+\-]?\d+(\.\d+)?v.*|vcc.*|vdd.*|vbat.*|vbus.*|vin.*|vout.*|3v3.*|5v.*|12v.*|24v.*|pwr.*)$",
    re.IGNORECASE,
)


def is_test_point(ref: str, value: str = "", footprint: str = "") -> bool:
    """Return True if a component is a test point by refdes (TP*), value, or footprint name."""
    if ref and _TP_REF_RE.match(ref.strip()):
        return True
    if value and _TP_TEXT_RE.search(value.strip()):
        return True
    if footprint and _TP_TEXT_RE.search(footprint.strip()):
        return True
    return False


def is_gnd_net(net: str) -> bool:
    """Return True if a net is a ground/return plane net."""
    n = (net or "").strip()
    if not n:
        return False
    return bool(_GND_NET_RE.match(n))


def is_power_net(net: str) -> bool:
    """Return True if a non-GND net is a power rail (e.g. +3.3V, +5V, +12V, VIN, VCC)."""
    n = (net or "").strip()
    if not n or is_gnd_net(n):
        return False
    return bool(_POWER_NET_RE.match(n))


def _is_unconnected_net(net: str) -> bool:
    n = (net or "").strip()
    return (not n) or n.lower().startswith("unconnected-")


def rotate_offset_kicad(dx: float, dy: float, delta_deg: float) -> tuple[float, float]:
    """Rotate a (dx, dy) offset in KiCad PCB coords (+X right, +Y down, +deg CCW on screen)."""
    if abs(delta_deg % 360.0) < 1e-9:
        return (dx, dy)
    rad = math.radians(delta_deg)
    c, s = math.cos(rad), math.sin(rad)
    return (dx * c + dy * s, -dx * s + dy * c)


def _ccw(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _segments_properly_cross(
    ax1: float,
    ay1: float,
    ax2: float,
    ay2: float,
    bx1: float,
    by1: float,
    bx2: float,
    by2: float,
    eps: float = 1e-6,
) -> bool:
    """True iff segments A and B cross strictly in their interiors (not touching endpoints or collinear)."""
    # Shared endpoints are never crossings
    if (
        (abs(ax1 - bx1) <= eps and abs(ay1 - by1) <= eps)
        or (abs(ax1 - bx2) <= eps and abs(ay1 - by2) <= eps)
        or (abs(ax2 - bx1) <= eps and abs(ay2 - by1) <= eps)
        or (abs(ax2 - bx2) <= eps and abs(ay2 - by2) <= eps)
    ):
        return False
    if max(ax1, ax2) < min(bx1, bx2) - eps or max(bx1, bx2) < min(ax1, ax2) - eps:
        return False
    if max(ay1, ay2) < min(by1, by2) - eps or max(by1, by2) < min(ay1, ay2) - eps:
        return False
    d1 = _ccw(ax1, ay1, ax2, ay2, bx1, by1)
    d2 = _ccw(ax1, ay1, ax2, ay2, bx2, by2)
    if not ((d1 > eps and d2 < -eps) or (d1 < -eps and d2 > eps)):
        return False
    d3 = _ccw(bx1, by1, bx2, by2, ax1, ay1)
    d4 = _ccw(bx1, by1, bx2, by2, ax2, ay2)
    return (d3 > eps and d4 < -eps) or (d3 < -eps and d4 > eps)


def _segments_intersect_inclusive(
    ax1: float,
    ay1: float,
    ax2: float,
    ay2: float,
    bx1: float,
    by1: float,
    bx2: float,
    by2: float,
    eps: float = 1e-9,
) -> bool:
    """True if segments A and B intersect or touch anywhere (including endpoints/collinear overlap)."""
    if max(ax1, ax2) < min(bx1, bx2) - eps or max(bx1, bx2) < min(ax1, ax2) - eps:
        return False
    if max(ay1, ay2) < min(by1, by2) - eps or max(by1, by2) < min(ay1, ay2) - eps:
        return False
    d1 = _ccw(ax1, ay1, ax2, ay2, bx1, by1)
    d2 = _ccw(ax1, ay1, ax2, ay2, bx2, by2)
    d3 = _ccw(bx1, by1, bx2, by2, ax1, ay1)
    d4 = _ccw(bx1, by1, bx2, by2, ax2, ay2)
    if ((d1 > eps and d2 < -eps) or (d1 < -eps and d2 > eps)) and (
        (d3 > eps and d4 < -eps) or (d3 < -eps and d4 > eps)
    ):
        return True

    def _on_seg(px: float, py: float, sx: float, sy: float, ex: float, ey: float) -> bool:
        return (
            min(sx, ex) - eps <= px <= max(sx, ex) + eps
            and min(sy, ey) - eps <= py <= max(sy, ey) + eps
        )

    if abs(d1) <= eps and _on_seg(bx1, by1, ax1, ay1, ax2, ay2):
        return True
    if abs(d2) <= eps and _on_seg(bx2, by2, ax1, ay1, ax2, ay2):
        return True
    if abs(d3) <= eps and _on_seg(ax1, ay1, bx1, by1, bx2, by2):
        return True
    if abs(d4) <= eps and _on_seg(ax2, ay2, bx1, by1, bx2, by2):
        return True
    return False


def _pt_seg_dist_and_t(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> tuple[float, float]:
    """Return (Euclidean distance from P to segment AB, unclamped projection parameter t)."""
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    if l2 <= 1e-12:
        return math.hypot(px - ax, py - ay), 0.0
    t_raw = ((px - ax) * vx + (py - ay) * vy) / l2
    t = max(0.0, min(1.0, t_raw))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy)), t_raw


def _point_in_poly(px: float, py: float, pts: list[tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon check."""
    inside = False
    n = len(pts)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = pts[i]
        xj, yj = pts[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) or 1e-15) + xi):
            inside = not inside
        j = i
    return inside


def _boxes_overlap(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    gap: float = 0.0,
) -> bool:
    """Return True if axis-aligned boxes A and B violate minimum clearance `gap`."""
    return (
        a[0] < b[2] + gap - 1e-9
        and a[2] > b[0] - gap + 1e-9
        and a[1] < b[3] + gap - 1e-9
        and a[3] > b[1] - gap + 1e-9
    )


def _box_box_dist(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    """Exact Euclidean distance between two axis-aligned boxes (0.0 if overlapping/touching)."""
    dx = max(0.0, b[0] - a[2], a[0] - b[2])
    dy = max(0.0, b[1] - a[3], a[1] - b[3])
    return math.hypot(dx, dy)


def _box_intersects_poly(
    box: tuple[float, float, float, float],
    pts: list[tuple[float, float]],
    gap: float = 0.0,
) -> bool:
    """Return True if expanded box (by `gap`) intersects polygon `pts`."""
    if len(pts) < 3:
        return False
    x0, y0, x1, y1 = box[0] - gap, box[1] - gap, box[2] + gap, box[3] + gap
    pxs = [p[0] for p in pts]
    pys = [p[1] for p in pts]
    if x1 < min(pxs) or x0 > max(pxs) or y1 < min(pys) or y0 > max(pys):
        return False
    # Any box corner or center inside polygon
    for cx, cy in ((x0, y0), (x1, y0), (x1, y1), (x0, y1), (0.5 * (x0 + x1), 0.5 * (y0 + y1))):
        if _point_in_poly(cx, cy, pts):
            return True
    # Any polygon vertex inside box
    for vx, vy in pts:
        if x0 <= vx <= x1 and y0 <= vy <= y1:
            return True
    # Any box edge intersects any polygon edge
    box_edges = (
        (x0, y0, x1, y0),
        (x1, y0, x1, y1),
        (x1, y1, x0, y1),
        (x0, y1, x0, y0),
    )
    n = len(pts)
    for i in range(n):
        pa = pts[i]
        pb = pts[(i + 1) % n]
        for bx1, by1, bx2, by2 in box_edges:
            if _segments_intersect_inclusive(pa[0], pa[1], pb[0], pb[1], bx1, by1, bx2, by2):
                return True
    return False


def count_ratsnest_crossings(edges: Iterable[Any]) -> int:
    """Exact 2D proper segment-intersection counter over non-GND signal airwires.

    Args:
        edges: Iterable of `(x1, y1, x2, y2, net)` tuples (also accepts `(net, (x1, y1), (x2, y2))`).
            Edges on GND/unconnected nets, pairs sharing the same net, and pairs sharing
            an endpoint are ignored.
    """
    filtered: list[tuple[float, float, float, float, str]] = []
    for e in edges:
        if len(e) == 5:
            x1, y1, x2, y2, net = float(e[0]), float(e[1]), float(e[2]), float(e[3]), str(e[4] or "")
        elif len(e) == 3 and isinstance(e[1], (tuple, list)):
            net = str(e[0] or "")
            x1, y1 = float(e[1][0]), float(e[1][1])
            x2, y2 = float(e[2][0]), float(e[2][1])
        else:
            continue
        if _is_unconnected_net(net) or is_gnd_net(net):
            continue
        if abs(x2 - x1) < 1e-9 and abs(y2 - y1) < 1e-9:
            continue
        filtered.append((x1, y1, x2, y2, net))

    crossings = 0
    n = len(filtered)
    for i in range(n):
        ax1, ay1, ax2, ay2, net_a = filtered[i]
        for j in range(i + 1, n):
            bx1, by1, bx2, by2, net_b = filtered[j]
            if net_a == net_b:
                continue
            if _segments_properly_cross(ax1, ay1, ax2, ay2, bx1, by1, bx2, by2):
                crossings += 1
    return crossings


def _extract_pad_tuple(pad: Any, default_ref: str = "") -> tuple[float, float, str, str, bool] | None:
    """Normalize a pad dict or tuple into `(x, y, net, ref, is_tp)`."""
    if isinstance(pad, dict):
        x = pad.get("x_mm", pad.get("x"))
        y = pad.get("y_mm", pad.get("y"))
        if x is None or y is None:
            return None
        net = str(pad.get("net") or "")
        ref = str(pad.get("ref", pad.get("reference", default_ref)) or "")
        val = str(pad.get("value", "") or "")
        fp = str(pad.get("footprint", "") or "")
        tp_flag = bool(pad.get("is_tp", pad.get("is_test_point", False))) or is_test_point(ref, val, fp)
        return (float(x), float(y), net, ref, tp_flag)
    if isinstance(pad, (tuple, list)) and len(pad) >= 3:
        x, y, net = float(pad[0]), float(pad[1]), str(pad[2] or "")
        ref = str(pad[3]) if len(pad) >= 4 else default_ref
        tp_flag = bool(pad[4]) if len(pad) >= 5 else is_test_point(ref)
        return (x, y, net, ref, tp_flag)
    return None


def _mst_edges_for_pads(
    pads: list[tuple[float, float, str, str]],
) -> list[tuple[float, float, float, float, str]]:
    """Build Prim's MST airwire edges per non-GND net across distinct components (or distinct pads)."""
    by_net: dict[str, list[tuple[float, float, str]]] = {}
    for idx, (x, y, net, ref) in enumerate(pads):
        if _is_unconnected_net(net) or is_gnd_net(net):
            continue
        owner = ref if ref else f"__pad_{idx}"
        by_net.setdefault(net, []).append((x, y, owner))

    edges: list[tuple[float, float, float, float, str]] = []
    for net in sorted(by_net.keys()):
        pts = by_net[net]
        # Group pads by owner component so a multi-pad component on one net doesn't connect to itself
        groups: dict[str, list[tuple[float, float]]] = {}
        for x, y, owner in pts:
            groups.setdefault(owner, []).append((x, y))
        owners = sorted(groups.keys())
        if len(owners) < 2:
            continue
        in_tree = {owners[0]}
        remaining = set(owners[1:])
        while remaining:
            best_d = float("inf")
            best_edge: tuple[float, float, float, float, str] | None = None
            best_owner = ""
            for o_in in sorted(in_tree):
                for ax, ay in groups[o_in]:
                    for o_out in sorted(remaining):
                        for bx, by in groups[o_out]:
                            d = abs(bx - ax) + abs(by - ay)
                            if d < best_d - 1e-9:
                                best_d = d
                                best_edge = (ax, ay, bx, by, net)
                                best_owner = o_out
            if best_edge is None:
                break
            edges.append(best_edge)
            in_tree.add(best_owner)
            remaining.remove(best_owner)
    return edges


def _segment_to_corridor_boxes(
    x1: float, y1: float, x2: float, y2: float, margin_mm: float
) -> list[tuple[float, float, float, float]]:
    """Convert a routing airwire segment into 1+ tight axis-aligned corridor boxes."""
    dx = abs(x2 - x1)
    dy = abs(y2 - y1)
    seg_len = math.hypot(dx, dy)
    if seg_len <= 6.0 or dx <= 2.5 or dy <= 2.5:
        return [
            (
                round(min(x1, x2) - margin_mm, 4),
                round(min(y1, y2) - margin_mm, 4),
                round(max(x1, x2) + margin_mm, 4),
                round(max(y1, y2) + margin_mm, 4),
            )
        ]
    # Subdivide long diagonal segments so the corridor hugs the diagonal instead of blocking corners
    steps = max(2, int(math.ceil(seg_len / 3.0)))
    boxes: list[tuple[float, float, float, float]] = []
    for k in range(steps):
        t0 = k / steps
        t1 = (k + 1) / steps
        ax, ay = x1 + t0 * (x2 - x1), y1 + t0 * (y2 - y1)
        bx, by = x1 + t1 * (x2 - x1), y1 + t1 * (y2 - y1)
        boxes.append(
            (
                round(min(ax, bx) - margin_mm, 4),
                round(min(ay, by) - margin_mm, 4),
                round(max(ax, bx) + margin_mm, 4),
                round(max(ay, by) + margin_mm, 4),
            )
        )
    return boxes


def compute_corridor_boxes(
    anchor_pads: Iterable[Any],
    movable_pads: Iterable[Any],
    pad_margin_mm: float = 1.0,
) -> list[tuple[float, float, float, float]]:
    """Compute active signal routing corridor bounding boxes between active non-TP pads.

    Excludes test-point pads and GND/unconnected nets so test points can be scored and
    relocated strictly outside active routing corridors.

    Args:
        anchor_pads: Pads on anchor / locked components (dicts with x/y/net or tuples).
        movable_pads: Pads on movable non-TP components (dicts with x/y/net or tuples).
        pad_margin_mm: Half-width margin expanded around each active signal corridor (default 1.0 mm).

    Returns:
        Deterministic list of `(x0, y0, x1, y1)` corridor bounding boxes in mm.
    """
    m = max(0.1, float(pad_margin_mm))
    norm_anchor: list[tuple[float, float, str, str]] = []
    norm_movable: list[tuple[float, float, str, str]] = []

    for idx, p in enumerate(anchor_pads or ()):
        rec = _extract_pad_tuple(p, default_ref=f"__anchor_{idx}")
        if rec is None or rec[4]:
            continue
        x, y, net, ref, _ = rec
        if not is_gnd_net(net):
            norm_anchor.append((x, y, net, ref))

    for idx, p in enumerate(movable_pads or ()):
        rec = _extract_pad_tuple(p, default_ref=f"__movable_{idx}")
        if rec is None or rec[4]:
            continue
        x, y, net, ref, _ = rec
        if not is_gnd_net(net):
            norm_movable.append((x, y, net, ref))

    all_active = norm_anchor + norm_movable
    edges = _mst_edges_for_pads(all_active)

    boxes_set: set[tuple[float, float, float, float]] = set()
    for x1, y1, x2, y2, net in edges:
        # Exclude pure power-only corridors if signal corridors also exist? Wait: power rails also
        # should not have foreign TPs dropped across them; include all non-GND active corridors.
        for b in _segment_to_corridor_boxes(x1, y1, x2, y2, m):
            boxes_set.add(b)

    # Fallback when caller provides unlabeled anchor & movable pads without matching net names
    if not boxes_set and norm_anchor and norm_movable:
        for mx, my, _mnet, _mref in norm_movable:
            best_a = min(norm_anchor, key=lambda a: math.hypot(a[0] - mx, a[1] - my))
            if math.hypot(best_a[0] - mx, best_a[1] - my) <= 12.0:
                for b in _segment_to_corridor_boxes(best_a[0], best_a[1], mx, my, m):
                    boxes_set.add(b)

    return sorted(boxes_set)


def _normalize_sides(val: Any) -> set[str]:
    if val is None:
        return {"F.Cu", "B.Cu"}
    if isinstance(val, str):
        s = val.strip().upper()
        if s in ("F.CU", "FRONT", "TOP"):
            return {"F.Cu"}
        if s in ("B.CU", "BACK", "BOTTOM"):
            return {"B.Cu"}
        return {"F.Cu", "B.Cu"}
    if isinstance(val, (set, list, tuple)):
        out = {str(x) for x in val if str(x) in ("F.Cu", "B.Cu")}
        return out or {"F.Cu", "B.Cu"}
    return {"F.Cu", "B.Cu"}


def _normalize_obstacles(fixed_obstacles: Iterable[Any] | None) -> list[tuple[float, float, float, float, set[str]]]:
    out: list[tuple[float, float, float, float, set[str]]] = []
    for obs in fixed_obstacles or ():
        if isinstance(obs, dict):
            if "bbox" in obs and len(obs["bbox"]) == 4:
                b = obs["bbox"]
                x0, y0, x1, y1 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
            elif all(k in obs for k in ("x0", "y0", "x1", "y1")):
                x0, y0, x1, y1 = float(obs["x0"]), float(obs["y0"]), float(obs["x1"]), float(obs["y1"])
            else:
                continue
            sides = _normalize_sides(obs.get("sides", obs.get("side", obs.get("layer"))))
            out.append((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1), sides))
        elif isinstance(obs, (tuple, list)):
            if len(obs) == 4:
                x0, y0, x1, y1 = map(float, obs)
                out.append((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1), {"F.Cu", "B.Cu"}))
            elif len(obs) >= 5:
                x0, y0, x1, y1 = map(float, obs[:4])
                out.append((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1), _normalize_sides(obs[4])))
    return out


def _normalize_keepouts(keepouts: Iterable[Any] | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ko in keepouts or ():
        if isinstance(ko, dict):
            pts_raw = ko.get("pts") or ko.get("polygon")
            layers = ko.get("layers")
            layer_set = _normalize_sides(layers) if layers is not None else {"F.Cu", "B.Cu"}
            if pts_raw and len(pts_raw) >= 3:
                pts = [(float(p[0]), float(p[1])) for p in pts_raw]
                bbox = (
                    min(p[0] for p in pts),
                    min(p[1] for p in pts),
                    max(p[0] for p in pts),
                    max(p[1] for p in pts),
                )
                out.append({"kind": "poly", "pts": pts, "bbox": bbox, "layers": layer_set})
            elif "bbox" in ko and len(ko["bbox"]) == 4:
                b = ko["bbox"]
                bbox = (min(float(b[0]), float(b[2])), min(float(b[1]), float(b[3])), max(float(b[0]), float(b[2])), max(float(b[1]), float(b[3])))
                out.append({"kind": "box", "bbox": bbox, "layers": layer_set})
            elif all(k in ko for k in ("x0", "y0", "x1", "y1")):
                bbox = (
                    min(float(ko["x0"]), float(ko["x1"])),
                    min(float(ko["y0"]), float(ko["y1"])),
                    max(float(ko["x0"]), float(ko["x1"])),
                    max(float(ko["y0"]), float(ko["y1"])),
                )
                out.append({"kind": "box", "bbox": bbox, "layers": layer_set})
        elif isinstance(ko, (tuple, list)):
            if len(ko) == 4 and all(isinstance(v, (int, float)) for v in ko):
                x0, y0, x1, y1 = map(float, ko)
                out.append({"kind": "box", "bbox": (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)), "layers": {"F.Cu", "B.Cu"}})
            elif len(ko) >= 3 and all(isinstance(p, (tuple, list)) and len(p) == 2 for p in ko):
                pts = [(float(p[0]), float(p[1])) for p in ko]
                bbox = (
                    min(p[0] for p in pts),
                    min(p[1] for p in pts),
                    max(p[0] for p in pts),
                    max(p[1] for p in pts),
                )
                out.append({"kind": "poly", "pts": pts, "bbox": bbox, "layers": {"F.Cu", "B.Cu"}})
    return out


def _normalize_part(raw: dict[str, Any]) -> dict[str, Any]:
    ref = str(raw.get("ref", raw.get("reference", "")) or "")
    value = str(raw.get("value", "") or "")
    footprint = str(raw.get("footprint", raw.get("fp_name", "")) or "")
    fx = float(raw.get("x_mm", raw.get("x", 0.0)))
    fy = float(raw.get("y_mm", raw.get("y", 0.0)))
    rot = float(raw.get("rotation_deg", raw.get("rot", 0.0))) % 360.0
    locked = bool(raw.get("locked", raw.get("fixed", False)))
    sides = _normalize_sides(raw.get("sides", raw.get("side", raw.get("layer", "F.Cu"))))
    tp_flag = bool(raw.get("is_test_point", raw.get("is_tp", False))) or is_test_point(ref, value, footprint)

    pads_abs: list[tuple[float, float, float, str, str]] = []
    for pidx, p in enumerate(raw.get("pads") or ()):
        if isinstance(p, dict):
            if "x_mm" in p or "x" in p:
                px = float(p.get("x_mm", p.get("x", fx)))
                py = float(p.get("y_mm", p.get("y", fy)))
            else:
                dx = float(p.get("dx_mm", p.get("dx", 0.0)))
                dy = float(p.get("dy_mm", p.get("dy", 0.0)))
                rx, ry = rotate_offset_kicad(dx, dy, rot)
                px, py = fx + rx, fy + ry
            pr = float(p.get("radius_mm", p.get("r", 0.45)))
            net = str(p.get("net", "") or "")
            num = str(p.get("num", p.get("pad", p.get("number", str(pidx + 1)))) or "")
            pads_abs.append((px, py, max(pr, 0.15), net, num))
        elif isinstance(p, (tuple, list)) and len(p) >= 3:
            px, py, net = float(p[0]), float(p[1]), str(p[2] or "")
            pr = float(p[3]) if len(p) >= 4 else 0.45
            pads_abs.append((px, py, max(pr, 0.15), net, str(pidx + 1)))

    if "bbox" in raw and raw["bbox"] is not None and len(raw["bbox"]) == 4:
        b = raw["bbox"]
        bbox = (min(float(b[0]), float(b[2])), min(float(b[1]), float(b[3])), max(float(b[0]), float(b[2])), max(float(b[1]), float(b[3])))
    elif "width_mm" in raw and "height_mm" in raw:
        w = float(raw["width_mm"])
        h = float(raw["height_mm"])
        bbox = (fx - w * 0.5, fy - h * 0.5, fx + w * 0.5, fy + h * 0.5)
    elif pads_abs:
        x0 = min(p[0] - p[2] for p in pads_abs) - 0.25
        y0 = min(p[1] - p[2] for p in pads_abs) - 0.25
        x1 = max(p[0] + p[2] for p in pads_abs) + 0.25
        y1 = max(p[1] + p[2] for p in pads_abs) + 0.25
        bbox = (x0, y0, x1, y1)
    else:
        bbox = (fx - 0.75, fy - 0.75, fx + 0.75, fy + 0.75)

    cx = 0.5 * (bbox[0] + bbox[2])
    cy = 0.5 * (bbox[1] + bbox[3])
    base_bbox_rel = (bbox[0] - cx, bbox[1] - cy, bbox[2] - cx, bbox[3] - cy)
    base_pos_rel = (fx - cx, fy - cy)
    base_pads_rel = [(px - cx, py - cy, pr, net, num) for px, py, pr, net, num in pads_abs]

    return {
        "ref": ref,
        "value": value,
        "footprint": footprint,
        "is_tp": tp_flag,
        "locked": locked,
        "sides": sides,
        "orig_pos": (fx, fy),
        "pos": (fx, fy),
        "orig_rot": rot,
        "rot": rot,
        "orig_center": (cx, cy),
        "center": (cx, cy),
        "cur_delta": 0.0,
        "base_bbox_rel": base_bbox_rel,
        "base_pos_rel": base_pos_rel,
        "base_pads_rel": base_pads_rel,
        "bbox": bbox,
        "pads": pads_abs,
    }


def _eval_pose(
    part: dict[str, Any],
    center_xy: tuple[float, float],
    delta_deg: float,
) -> tuple[tuple[float, float, float, float], list[tuple[float, float, float, str, str]], tuple[float, float]]:
    """Compute (bbox, pads, ki_pos) for placing `part`'s body center at `center_xy` with rotation `delta_deg`."""
    cx, cy = center_xy
    dx0, dy0, dx1, dy1 = part["base_bbox_rel"]
    if abs(delta_deg % 360.0) < 1e-9:
        nbb = (cx + dx0, cy + dy0, cx + dx1, cy + dy1)
        npads = [(cx + rx, cy + ry, pr, net, num) for rx, ry, pr, net, num in part["base_pads_rel"]]
        npos = (cx + part["base_pos_rel"][0], cy + part["base_pos_rel"][1])
        return nbb, npads, npos

    corners = (
        rotate_offset_kicad(dx0, dy0, delta_deg),
        rotate_offset_kicad(dx1, dy0, delta_deg),
        rotate_offset_kicad(dx0, dy1, delta_deg),
        rotate_offset_kicad(dx1, dy1, delta_deg),
    )
    nbb = (
        cx + min(c[0] for c in corners),
        cy + min(c[1] for c in corners),
        cx + max(c[0] for c in corners),
        cy + max(c[1] for c in corners),
    )
    npads = []
    for rx, ry, pr, net, num in part["base_pads_rel"]:
        nx, ny = rotate_offset_kicad(rx, ry, delta_deg)
        npads.append((cx + nx, cy + ny, pr, net, num))
    pox, poy = rotate_offset_kicad(part["base_pos_rel"][0], part["base_pos_rel"][1], delta_deg)
    npos = (cx + pox, cy + poy)
    return nbb, npads, npos


def _compute_cluster_objective(
    state: list[dict[str, Any]],
    non_tp_indices: list[int],
    overrides: dict[int, tuple[tuple[float, float], list[tuple[float, float, float, str, str]]]] | None = None,
) -> tuple[float, float, int, float, list[tuple[float, float, float, float, str]]]:
    """Evaluate the joint cluster objective over non-TP components.

    Objective (lower is better):
        total_signal_manhattan_mm
        + 4.5 * ratsnest_crossings
        + 0.8 * power_manhattan_mm
        + 1.2 * pin_entry_backtrack_penalty

    Returns:
        (objective, total_wirelength_mm, crossings, backtrack_penalty, mst_edges)
    """
    ov = overrides or {}
    # Collect pads by net and component index
    by_net: dict[str, dict[int, list[tuple[float, float, int]]]] = {}
    centers: dict[int, tuple[float, float]] = {}
    part_pads: dict[int, list[tuple[float, float, float, str, str]]] = {}

    for idx in non_tp_indices:
        if idx in ov:
            cxy, pads = ov[idx]
        else:
            cxy, pads = state[idx]["center"], state[idx]["pads"]
        centers[idx] = cxy
        part_pads[idx] = pads
        for pidx, (px, py, _pr, net, _num) in enumerate(pads):
            if _is_unconnected_net(net) or is_gnd_net(net):
                continue
            by_net.setdefault(net, {}).setdefault(idx, []).append((px, py, pidx))

    # Build Prim's MST per non-GND net across distinct components
    edges: list[tuple[float, float, float, float, str]] = []
    # Track per-pad connected targets for pin_entry_backtrack_penalty: (part_idx, pad_idx) -> [(tx, ty), ...]
    pad_targets: dict[tuple[int, int], list[tuple[float, float]]] = {}
    signal_manhattan = 0.0
    power_manhattan = 0.0

    for net in sorted(by_net.keys()):
        comp_map = by_net[net]
        comps = sorted(comp_map.keys())
        if len(comps) < 2:
            continue
        is_pwr = is_power_net(net)
        in_tree = {comps[0]}
        remaining = set(comps[1:])
        while remaining:
            best_d = float("inf")
            best_rec: tuple[int, int, float, float, int, int, float, float] | None = None
            for ci in sorted(in_tree):
                for ax, ay, apidx in comp_map[ci]:
                    for co in sorted(remaining):
                        for bx, by, bpidx in comp_map[co]:
                            d = abs(bx - ax) + abs(by - ay)
                            if d < best_d - 1e-9:
                                best_d = d
                                best_rec = (ci, apidx, ax, ay, co, bpidx, bx, by)
            if best_rec is None:
                break
            ci, apidx, ax, ay, co, bpidx, bx, by = best_rec
            edges.append((ax, ay, bx, by, net))
            if is_pwr:
                power_manhattan += best_d
            else:
                signal_manhattan += best_d
            pad_targets.setdefault((ci, apidx), []).append((bx, by))
            pad_targets.setdefault((co, bpidx), []).append((ax, ay))
            in_tree.add(co)
            remaining.remove(co)

    crossings = count_ratsnest_crossings(edges)

    # Pin-entry backtrack penalty: penalize pads whose outward vector points AWAY from target pad,
    # plus a penalty when an outgoing airwire crosses directly over another pad of the SAME component.
    backtrack_penalty = 0.0
    for (pidx_part, pidx_pad), targets in pad_targets.items():
        cx, cy = centers[pidx_part]
        pads = part_pads[pidx_part]
        px, py, _pr, _net, _num = pads[pidx_pad]
        ox, oy = px - cx, py - cy
        ol = math.hypot(ox, oy)
        if ol > 1e-4:
            ux, uy = ox / ol, oy / ol
            scale = max(1.0, 2.0 * ol)
            for tx, ty in targets:
                vx, vy = tx - px, ty - py
                vl = math.hypot(vx, vy)
                if vl > 1e-4:
                    cos_t = (ux * vx + uy * vy) / vl
                    if cos_t < 0.0:
                        backtrack_penalty += (-cos_t) * scale
        # Self-pad crossing check (trace exits straight over a sibling pad on the same part)
        if len(pads) >= 2:
            for tx, ty in targets:
                if math.hypot(tx - px, ty - py) < 0.2:
                    continue
                for other_i, (qx, qy, qr, _qnet, _qnum) in enumerate(pads):
                    if other_i == pidx_pad:
                        continue
                    dist_q, t_q = _pt_seg_dist_and_t(qx, qy, px, py, tx, ty)
                    if 0.02 < t_q < 0.98 and dist_q < qr + 0.35:
                        backtrack_penalty += 1.5
                        break

    # Foreign-pad obstruction check: penalize non-GND airwires that pass directly over
    # another component's foreign-net pad (prevents stacking a passive behind a neighbor's signal pad).
    for ax, ay, bx, by, enet in edges:
        if math.hypot(bx - ax, by - ay) < 0.2:
            continue
        min_x, max_x = (ax, bx) if ax <= bx else (bx, ax)
        min_y, max_y = (ay, by) if ay <= by else (by, ay)
        for idx_other in non_tp_indices:
            for qx, qy, qr, qnet, _qnum in part_pads[idx_other]:
                if qnet == enet or _is_unconnected_net(qnet):
                    continue
                margin = qr + 0.35
                if qx < min_x - margin or qx > max_x + margin or qy < min_y - margin or qy > max_y + margin:
                    continue
                dist_q, t_q = _pt_seg_dist_and_t(qx, qy, ax, ay, bx, by)
                if 0.03 < t_q < 0.97 and dist_q < margin:
                    backtrack_penalty += 2.5

    total_wl = signal_manhattan + power_manhattan
    objective = signal_manhattan + 4.5 * crossings + 0.8 * power_manhattan + 1.2 * backtrack_penalty
    return objective, total_wl, crossings, backtrack_penalty, edges


def solve_cluster_layout(
    parts: list[dict[str, Any]],
    fixed_obstacles: list[Any],
    board_bbox: tuple[float, float, float, float] | None,
    keepouts: list[Any] | None = None,
    allow_translate: bool = True,
    move_test_points_to_perimeter: bool = True,
    step_mm: float = 0.5,
    max_shift_mm: float = 4.0,
    min_gap_mm: float = 0.25,
    edge_margin_mm: float = 0.5,
    anchor_refs: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Jointly optimize component positions/rotations and relocate corridor-blocking test points.

    Args:
        parts: List of component dicts in the cluster (including locked anchors and unlocked passives/TPs).
        fixed_obstacles: List of fixed courtyard obstacle boxes `(x0, y0, x1, y1[, sides])` or dicts.
        board_bbox: Optional `(min_x, min_y, max_x, max_y)` Edge.Cuts outline in mm.
        keepouts: Optional list of keepout boxes or polygon dicts/lists.
        allow_translate: If True, evaluates local micro-shifts, pin-aligned slots, and pair swaps
            in addition to `{0, 90, 180, 270}` rotations (default True).
        move_test_points_to_perimeter: If True, relocates unlocked TP* footprints out of active
            signal routing corridors onto the clean outer perimeter (default True).
        step_mm: Micro-shift grid step size in mm (default 0.5).
        max_shift_mm: Maximum displacement from each non-TP part's original position in mm (default 4.0).
        min_gap_mm: Strict minimum courtyard gap between components and obstacles in mm (default 0.25).
        edge_margin_mm: Minimum inset from `board_bbox` in mm (default 0.5).
        anchor_refs: Optional explicit anchor reference designators for proximity sorting.

    Returns:
        Dict with `moves` list and before/after objective, wirelength, crossing, and TP metrics.
    """
    state = [_normalize_part(p) for p in parts]
    obs_list = _normalize_obstacles(fixed_obstacles)
    ko_list = _normalize_keepouts(keepouts)
    step_mm = max(0.1, float(step_mm))
    max_shift_mm = max(0.0, float(max_shift_mm))
    min_gap_mm = max(0.0, float(min_gap_mm))
    edge_margin_mm = max(0.0, float(edge_margin_mm))
    anchor_ref_set = {str(r) for r in (anchor_refs or ())}

    bbox_bounds: tuple[float, float, float, float] | None = None
    if board_bbox is not None and len(board_bbox) == 4:
        bbox_bounds = (
            min(float(board_bbox[0]), float(board_bbox[2])),
            min(float(board_bbox[1]), float(board_bbox[3])),
            max(float(board_bbox[0]), float(board_bbox[2])),
            max(float(board_bbox[1]), float(board_bbox[3])),
        )

    def _is_pose_valid(
        part_idx: int,
        cand_bb: tuple[float, float, float, float],
        sides: set[str],
        ignore_indices: tuple[int, ...] = (),
    ) -> bool:
        if bbox_bounds is not None:
            if (
                cand_bb[0] < bbox_bounds[0] + edge_margin_mm - 1e-6
                or cand_bb[1] < bbox_bounds[1] + edge_margin_mm - 1e-6
                or cand_bb[2] > bbox_bounds[2] - edge_margin_mm + 1e-6
                or cand_bb[3] > bbox_bounds[3] - edge_margin_mm + 1e-6
            ):
                return False
        for ko in ko_list:
            if not (ko["layers"] & sides):
                continue
            if ko["kind"] == "poly":
                if _box_intersects_poly(cand_bb, ko["pts"], gap=0.05):
                    return False
            else:
                if _boxes_overlap(cand_bb, ko["bbox"], gap=0.05):
                    return False
        for ox0, oy0, ox1, oy1, osides in obs_list:
            if not (osides & sides):
                continue
            if _boxes_overlap(cand_bb, (ox0, oy0, ox1, oy1), gap=min_gap_mm):
                return False
        for j, other in enumerate(state):
            if j == part_idx or j in ignore_indices:
                continue
            if not (other["sides"] & sides):
                continue
            if _boxes_overlap(cand_bb, other["bbox"], gap=min_gap_mm):
                return False
        return True

    non_tp_indices = [i for i, p in enumerate(state) if not p["is_tp"]]
    tp_indices = [i for i, p in enumerate(state) if p["is_tp"]]
    unlocked_non_tp = [i for i in non_tp_indices if not state[i]["locked"]]
    unlocked_tps = [i for i in tp_indices if not state[i]["locked"]]

    # Determine anchor center for deterministic proximity sorting
    anchor_idxs = [i for i in non_tp_indices if state[i]["ref"] in anchor_ref_set]
    if not anchor_idxs:
        anchor_idxs = [i for i in non_tp_indices if state[i]["locked"]]
    if not anchor_idxs and non_tp_indices:
        anchor_idxs = [max(non_tp_indices, key=lambda i: (len(state[i]["pads"]), -i))]
    if anchor_idxs:
        anc_cx = sum(state[i]["center"][0] for i in anchor_idxs) / len(anchor_idxs)
        anc_cy = sum(state[i]["center"][1] for i in anchor_idxs) / len(anchor_idxs)
    else:
        anc_cx, anc_cy = 0.0, 0.0

    # Compute non-GND net degree for ordering unlocked non-TP components
    def _part_degree(idx: int) -> int:
        nets = {p[3] for p in state[idx]["pads"] if not _is_unconnected_net(p[3]) and not is_gnd_net(p[3])}
        return len(nets)

    unlocked_non_tp.sort(
        key=lambda i: (
            -_part_degree(i),
            round(math.hypot(state[i]["center"][0] - anc_cx, state[i]["center"][1] - anc_cy), 4),
            state[i]["ref"],
        )
    )

    obj_before, wl_before, cross_before, bt_before, _edges_before = _compute_cluster_objective(
        state, non_tp_indices
    )
    cur_obj, cur_wl, cur_cross = obj_before, wl_before, cross_before

    # Track per-part attribution for reporting
    part_reasons: dict[int, list[str]] = {}
    part_wl_delta: dict[int, float] = {i: 0.0 for i in range(len(state))}
    part_cross_delta: dict[int, int] = {i: 0 for i in range(len(state))}

    def _neighbor_target_pads(idx: int) -> list[tuple[float, float, tuple[float, float, float, float]]]:
        my_nets = {
            p[3] for p in state[idx]["pads"] if not _is_unconnected_net(p[3]) and not is_gnd_net(p[3])
        }
        out: list[tuple[float, float, tuple[float, float, float, float]]] = []
        for j in non_tp_indices:
            if j == idx:
                continue
            jb = state[j]["bbox"]
            for px, py, _pr, pnet, _pnum in state[j]["pads"]:
                if pnet in my_nets:
                    out.append((px, py, jb))
        return out

    def _candidate_centers(idx: int) -> list[tuple[float, float]]:
        p = state[idx]
        cur_cx, cur_cy = p["center"]
        orig_cx, orig_cy = p["orig_center"]
        cands: list[tuple[float, float]] = [(cur_cx, cur_cy)]
        if not allow_translate or max_shift_mm <= 1e-6:
            return cands

        seen: set[tuple[int, int]] = {(round(cur_cx * 1000), round(cur_cy * 1000))}

        def _add(x: float, y: float) -> None:
            if math.hypot(x - orig_cx, y - orig_cy) > max_shift_mm + 1e-6:
                return
            key = (round(x * 1000), round(y * 1000))
            if key not in seen:
                seen.add(key)
                cands.append((round(x, 4), round(y, 4)))

        _add(orig_cx, orig_cy)

        # Fine local grid around current position (+/- 2 * step_mm)
        for gx in (-2, -1, 0, 1, 2):
            for gy in (-2, -1, 0, 1, 2):
                _add(cur_cx + gx * step_mm, cur_cy + gy * step_mm)

        # Cardinal & diagonal micro-shift rings out to max_shift_mm around both current & original center
        r = step_mm
        dirs = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
        while r <= max_shift_mm + 1e-6:
            for dx, dy in dirs:
                _add(cur_cx + dx * r, cur_cy + dy * r)
                _add(orig_cx + dx * r, orig_cy + dy * r)
            r += step_mm

        # Pin-aligned slots facing primary connected neighbor pads
        bw = p["bbox"][2] - p["bbox"][0]
        bh = p["bbox"][3] - p["bbox"][1]
        half_span = 0.5 * max(bw, bh)
        half_minor = 0.5 * min(bw, bh)
        for tx, ty, nb_bb in _neighbor_target_pads(idx):
            # Align X with neighbor pad (same Y as current or adjacent to neighbor top/bottom)
            _add(tx, cur_cy)
            _add(tx, orig_cy)
            for pad_half in (half_span, half_minor):
                _add(tx, nb_bb[1] - min_gap_mm - pad_half - 0.15)
                _add(tx, nb_bb[3] + min_gap_mm + pad_half + 0.15)
            # Align Y with neighbor pad (same X as current or adjacent to neighbor left/right)
            _add(cur_cx, ty)
            _add(orig_cx, ty)
            for pad_half in (half_span, half_minor):
                _add(nb_bb[0] - min_gap_mm - pad_half - 0.15, ty)
                _add(nb_bb[2] + min_gap_mm + pad_half + 0.15, ty)

        return cands

    # Build candidate swap pairs among nearby unlocked non-TP parts
    swap_pairs: list[tuple[int, int]] = []
    if allow_translate and len(unlocked_non_tp) >= 2:
        for ii in range(len(unlocked_non_tp)):
            a = unlocked_non_tp[ii]
            nets_a = {q[3] for q in state[a]["pads"] if not _is_unconnected_net(q[3])}
            nb_a = {
                j
                for j in non_tp_indices
                if j != a and (nets_a & {q[3] for q in state[j]["pads"] if not _is_unconnected_net(q[3])})
            }
            for jj in range(ii + 1, len(unlocked_non_tp)):
                b = unlocked_non_tp[jj]
                if state[a]["sides"] != state[b]["sides"]:
                    continue
                if math.hypot(
                    state[a]["orig_center"][0] - state[b]["orig_center"][0],
                    state[a]["orig_center"][1] - state[b]["orig_center"][1],
                ) > max(max_shift_mm + 1e-6, 0.0):
                    continue
                nets_b = {q[3] for q in state[b]["pads"] if not _is_unconnected_net(q[3])}
                nb_b = {
                    j
                    for j in non_tp_indices
                    if j != b and (nets_b & {q[3] for q in state[j]["pads"] if not _is_unconnected_net(q[3])})
                }
                if (nets_a & nets_b) or (nb_a & nb_b):
                    swap_pairs.append((a, b))

    rot_deltas = (0.0, 90.0, 180.0, 270.0)
    min_gain = 1e-3

    # --- 2-pass Gauss-Seidel coordinate descent + coupled pair swaps ---
    for _pass in range(2):
        pass_improved = False

        # Coupled pair swaps first so symmetric crossed pull-ups (e.g. R20/R21) untangle cleanly
        for a, b in swap_pairs:
            ca, cb = state[a]["center"], state[b]["center"]
            oa, ob = state[a]["orig_center"], state[b]["orig_center"]
            if (
                math.hypot(cb[0] - oa[0], cb[1] - oa[1]) > max_shift_mm + 1e-6
                or math.hypot(ca[0] - ob[0], ca[1] - ob[1]) > max_shift_mm + 1e-6
            ):
                continue
            best_swap: tuple[float, float, int, float, float, Any, Any] | None = None
            for da in rot_deltas:
                nbb_a, npads_a, npos_a = _eval_pose(state[a], cb, da)
                if not _is_pose_valid(a, nbb_a, state[a]["sides"], ignore_indices=(b,)):
                    continue
                for db in rot_deltas:
                    nbb_b, npads_b, npos_b = _eval_pose(state[b], ca, db)
                    if not _is_pose_valid(b, nbb_b, state[b]["sides"], ignore_indices=(a,)):
                        continue
                    if (state[a]["sides"] & state[b]["sides"]) and _boxes_overlap(nbb_a, nbb_b, gap=min_gap_mm):
                        continue
                    obj, wl, cr, _bt, _ed = _compute_cluster_objective(
                        state, non_tp_indices, overrides={a: (cb, npads_a), b: (ca, npads_b)}
                    )
                    tie = 1e-4 * (math.hypot(cb[0] - oa[0], cb[1] - oa[1]) + math.hypot(ca[0] - ob[0], ca[1] - ob[1]))
                    score = obj + tie
                    if best_swap is None or score < best_swap[0]:
                        best_swap = (score, obj, cr, wl, da, (cb, nbb_a, npads_a, npos_a), (ca, nbb_b, npads_b, npos_b, db))

            if best_swap is not None and best_swap[1] < cur_obj - min_gain:
                _sc, new_obj, new_cr, new_wl, da, geom_a, geom_b = best_swap
                cb_a, nbb_a, npads_a, npos_a = geom_a
                ca_b, nbb_b, npads_b, npos_b, db = geom_b
                d_wl = new_wl - cur_wl
                d_cr = new_cr - cur_cross
                for idx_s, c_s, bb_s, pads_s, pos_s, del_s, other_ref in (
                    (a, cb_a, nbb_a, npads_a, npos_a, da, state[b]["ref"]),
                    (b, ca_b, nbb_b, npads_b, npos_b, db, state[a]["ref"]),
                ):
                    state[idx_s]["center"] = c_s
                    state[idx_s]["bbox"] = bb_s
                    state[idx_s]["pads"] = pads_s
                    state[idx_s]["pos"] = pos_s
                    state[idx_s]["cur_delta"] = del_s
                    state[idx_s]["rot"] = (state[idx_s]["orig_rot"] + del_s) % 360.0
                    part_wl_delta[idx_s] += d_wl * 0.5
                    part_cross_delta[idx_s] += d_cr
                    part_reasons.setdefault(idx_s, []).append(f"swapped with {other_ref} to untangle ratsnest")
                cur_obj, cur_wl, cur_cross = new_obj, new_wl, new_cr
                pass_improved = True

        # Single-component joint (dx, dy, rot) Gauss-Seidel sweep
        for idx in unlocked_non_tp:
            p = state[idx]
            orig_cx, orig_cy = p["orig_center"]
            cands = _candidate_centers(idx)
            cur_shift_tie = 1e-4 * math.hypot(p["center"][0] - orig_cx, p["center"][1] - orig_cy) + (
                0.0 if abs(p["cur_delta"]) < 1e-6 else 5e-5
            )
            best_score = cur_obj + cur_shift_tie
            best_choice: tuple[float, float, int, tuple[float, float], float, tuple[float, float, float, float], list[Any], tuple[float, float]] | None = None

            for cxy in cands:
                shift_d = math.hypot(cxy[0] - orig_cx, cxy[1] - orig_cy)
                for delta in rot_deltas:
                    if (
                        abs(cxy[0] - p["center"][0]) < 1e-6
                        and abs(cxy[1] - p["center"][1]) < 1e-6
                        and abs((delta - p["cur_delta"]) % 360.0) < 1e-6
                    ):
                        continue
                    nbb, npads, npos = _eval_pose(p, cxy, delta)
                    if not _is_pose_valid(idx, nbb, p["sides"]):
                        continue
                    obj, wl, cr, _bt, _ed = _compute_cluster_objective(
                        state, non_tp_indices, overrides={idx: (cxy, npads)}
                    )
                    tie = 1e-4 * shift_d + (0.0 if abs(delta) < 1e-6 else 5e-5)
                    score = obj + tie
                    if score < best_score - min_gain:
                        best_score = score
                        best_choice = (obj, wl, cr, cxy, delta, nbb, npads, npos)

            if best_choice is not None:
                new_obj, new_wl, new_cr, cxy, delta, nbb, npads, npos = best_choice
                rotated = abs((delta - p["cur_delta"]) % 360.0) > 1e-6
                moved = math.hypot(cxy[0] - p["center"][0], cxy[1] - p["center"][1]) > 1e-4
                d_wl = new_wl - cur_wl
                d_cr = new_cr - cur_cross
                p["center"] = cxy
                p["bbox"] = nbb
                p["pads"] = npads
                p["pos"] = npos
                p["cur_delta"] = delta
                p["rot"] = (p["orig_rot"] + delta) % 360.0
                part_wl_delta[idx] += d_wl
                part_cross_delta[idx] += d_cr
                if rotated and moved:
                    part_reasons.setdefault(idx, []).append("repositioned and rotated to reduce wirelength/crossings")
                elif rotated:
                    part_reasons.setdefault(idx, []).append("rotated to eliminate pad backtrack and shorten wirelength")
                elif moved:
                    part_reasons.setdefault(idx, []).append("shifted to pin-aligned slot to reduce wirelength/crossings")
                cur_obj, cur_wl, cur_cross = new_obj, new_wl, new_cr
                pass_improved = True

        if not pass_improved:
            break

    obj_after, wl_after, cross_after, bt_after, active_edges = _compute_cluster_objective(
        state, non_tp_indices
    )

    # --- Perimeter Test-Point Pass ---
    anchor_pad_dicts = [
        {"x": px, "y": py, "net": pnet, "ref": state[i]["ref"], "is_tp": False}
        for i in non_tp_indices
        if state[i]["locked"] or state[i]["ref"] in anchor_ref_set
        for (px, py, _pr, pnet, _pnum) in state[i]["pads"]
    ]
    movable_pad_dicts = [
        {"x": px, "y": py, "net": pnet, "ref": state[i]["ref"], "is_tp": False}
        for i in non_tp_indices
        if not (state[i]["locked"] or state[i]["ref"] in anchor_ref_set)
        for (px, py, _pr, pnet, _pnum) in state[i]["pads"]
    ]
    corridor_boxes = compute_corridor_boxes(anchor_pad_dicts, movable_pad_dicts, pad_margin_mm=1.0)

    # Active non-TP non-GND pads for direct-line foreign-pad blocking checks
    active_non_tp_pads: list[tuple[float, float, str, str]] = [
        (px, py, pnet, state[i]["ref"])
        for i in non_tp_indices
        for (px, py, _pr, pnet, _pnum) in state[i]["pads"]
        if not _is_unconnected_net(pnet) and not is_gnd_net(pnet)
    ]

    # Cluster centroid of active non-TP components
    if non_tp_indices:
        ccx = sum(state[i]["center"][0] for i in non_tp_indices) / len(non_tp_indices)
        ccy = sum(state[i]["center"][1] for i in non_tp_indices) / len(non_tp_indices)
    else:
        ccx, ccy = 0.0, 0.0

    def _tp_in_corridor(
        cand_cx: float,
        cand_cy: float,
        cand_bb: tuple[float, float, float, float],
        tp_net: str,
    ) -> bool:
        tp_r = 0.5 * max(cand_bb[2] - cand_bb[0], cand_bb[3] - cand_bb[1])
        # 1. Intersects any active signal routing corridor box
        for cb in corridor_boxes:
            if _boxes_overlap(cand_bb, cb, gap=0.0):
                return True
        # 2. Lies within tp_r + 0.8mm of an active foreign-net airwire segment
        for ax, ay, bx, by, enet in active_edges:
            if enet == tp_net:
                continue
            d, _t = _pt_seg_dist_and_t(cand_cx, cand_cy, ax, ay, bx, by)
            if d < tp_r + 0.8:
                return True
        # 3. Blocks direct line between two closely spaced foreign-net pads on different components (<= 2.0mm)
        foreign_pads = [p for p in active_non_tp_pads if p[2] != tp_net]
        nf = len(foreign_pads)
        for ii in range(nf):
            ax, ay, _na, ra = foreign_pads[ii]
            for jj in range(ii + 1, nf):
                bx, by, _nb, rb = foreign_pads[jj]
                if ra == rb:
                    continue
                seg_d = math.hypot(bx - ax, by - ay)
                if seg_d < 1.2 or seg_d > 10.0:
                    continue
                d, t_raw = _pt_seg_dist_and_t(cand_cx, cand_cy, ax, ay, bx, by)
                if 0.08 < t_raw < 0.92 and d < min(2.0, tp_r + 0.85):
                    return True
        return False

    tps_relocated = 0
    if move_test_points_to_perimeter and unlocked_tps:
        unlocked_tps.sort(key=lambda i: state[i]["ref"])
        candidate_radii = (1.8, 2.5, 3.5, 5.0, 6.5)
        angles_rad = [k * (2.0 * math.pi / 16.0) for k in range(16)]

        for tp_idx in unlocked_tps:
            tp = state[tp_idx]
            tp_net = ""
            for _px, _py, _pr, pnet, _pnum in tp["pads"]:
                if not _is_unconnected_net(pnet):
                    tp_net = pnet
                    break

            cur_violates_corridor = _tp_in_corridor(tp["center"][0], tp["center"][1], tp["bbox"], tp_net)
            cur_invalid_pose = not _is_pose_valid(tp_idx, tp["bbox"], tp["sides"])
            if not (cur_violates_corridor or cur_invalid_pose):
                continue

            # Connected non-TP pads on the TP's net, sorted closest to TP's current position first
            conn_pads: list[tuple[float, float]] = []
            if tp_net:
                for i in non_tp_indices:
                    for px, py, _pr, pnet, _pnum in state[i]["pads"]:
                        if pnet == tp_net:
                            conn_pads.append((px, py))
                conn_pads.sort(key=lambda pt: math.hypot(pt[0] - tp["center"][0], pt[1] - tp["center"][1]))
            if not conn_pads:
                conn_pads = [tp["center"]]

            best_tp: tuple[float, tuple[float, float], tuple[float, float, float, float], list[Any], tuple[float, float]] | None = None
            for ax, ay in conn_pads:
                out_vx, out_vy = ax - ccx, ay - ccy
                out_len = math.hypot(out_vx, out_vy)
                for r in candidate_radii:
                    for ang in angles_rad:
                        tx = round(ax + r * math.cos(ang), 4)
                        ty = round(ay + r * math.sin(ang), 4)
                        cand_bb, cand_pads, cand_pos = _eval_pose(tp, (tx, ty), 0.0)
                        if not _is_pose_valid(tp_idx, cand_bb, tp["sides"]):
                            continue
                        if _tp_in_corridor(tx, ty, cand_bb, tp_net):
                            continue
                        dist_pad = math.hypot(tx - ax, ty - ay)
                        # Prefer the outward side away from cluster centroid
                        if out_len > 1e-4 and dist_pad > 1e-4:
                            out_dot = ((tx - ax) * out_vx + (ty - ay) * out_vy) / (dist_pad * out_len)
                        else:
                            dist_c = math.hypot(tx - ccx, ty - ccy)
                            out_dot = min(1.0, dist_c / 5.0)
                        corridor_clr = min((_box_box_dist(cand_bb, cb) for cb in corridor_boxes), default=3.0)
                        score = dist_pad - 0.75 * out_dot - 0.2 * min(corridor_clr, 3.0)
                        if best_tp is None or score < best_tp[0]:
                            best_tp = (score, (tx, ty), cand_bb, cand_pads, cand_pos)
                    # Once we have a clean perimeter spot on an inner ring (<= 5.0), no need to jump to 6.5 fallback
                    if best_tp is not None and r >= 3.5:
                        break
                if best_tp is not None:
                    break

            if best_tp is not None:
                _sc, cxy, cand_bb, cand_pads, cand_pos = best_tp
                tp["center"] = cxy
                tp["bbox"] = cand_bb
                tp["pads"] = cand_pads
                tp["pos"] = cand_pos
                tps_relocated += 1
                part_reasons.setdefault(tp_idx, []).append(
                    "relocated test point outside active signal routing corridor onto outer perimeter"
                )

    # Assemble structured moves list
    moves: list[dict[str, Any]] = []
    for idx, p in enumerate(state):
        moved = math.hypot(p["pos"][0] - p["orig_pos"][0], p["pos"][1] - p["orig_pos"][1]) > 1e-4
        rotated = abs(((p["rot"] - p["orig_rot"] + 180.0) % 360.0) - 180.0) > 0.01
        if not (moved or rotated):
            continue
        reasons = part_reasons.get(idx) or ["optimized placement/orientation"]
        moves.append(
            {
                "ref": p["ref"],
                "x_mm": round(p["pos"][0], 4),
                "y_mm": round(p["pos"][1], 4),
                "rotation_deg": round(p["rot"] % 360.0, 2),
                "old_x_mm": round(p["orig_pos"][0], 4),
                "old_y_mm": round(p["orig_pos"][1], 4),
                "old_rotation_deg": round(p["orig_rot"] % 360.0, 2),
                "reason": "; ".join(dict.fromkeys(reasons)),
                "crossings_delta": int(part_cross_delta.get(idx, 0)),
                "wirelength_delta_mm": round(float(part_wl_delta.get(idx, 0.0)), 3),
                "is_test_point": bool(p["is_tp"]),
            }
        )

    return {
        "status": "ok",
        "moves": moves,
        "moved_count": len(moves),
        "wirelength_before_mm": round(wl_before, 3),
        "wirelength_after_mm": round(wl_after, 3),
        "crossings_before": int(cross_before),
        "crossings_after": int(cross_after),
        "objective_before": round(obj_before, 3),
        "objective_after": round(obj_after, 3),
        "backtrack_before": round(bt_before, 3),
        "backtrack_after": round(bt_after, 3),
        "tps_relocated": int(tps_relocated),
        "corridor_boxes": [[round(b[0], 3), round(b[1], 3), round(b[2], 3), round(b[3], 3)] for b in corridor_boxes],
    }
