"""Live KiCad 10 routing, track/via pushing, NetClass rules, diff-pair skew, teardrops, and round tracks."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from kipy.board_types import ArcTrack, PadTeardropMode, Track, Via, ViaType
from kipy.geometry import Vector2
from kipy.project import MapMergeMode, NetClass
from kipy.proto.board.board_types_pb2 import PadType as _PbPadType
from kipy.util.units import from_mm, to_mm

from tools.ipc_client import connect, fp_by_ref, live_commit, resolve_layer, resolve_net, uv_to_mm


def _item_id_str(item: Any) -> str:
    """Return stable string UUID for a KiCad board item (Track, ArcTrack, Via, etc.)."""
    raw = getattr(item, "id", None)
    if raw is None:
        return ""
    val = getattr(raw, "value", raw)
    return str(val) if val is not None else ""


def get_net_classes() -> str:
    """List all NetClass rules on the live KiCad project (track width, clearance, via sizes, diff-pair rules)."""
    _, board = connect()
    proj = board.get_project()
    out = []
    if hasattr(proj, "get_net_classes"):
        for nc in proj.get_net_classes():
            out.append(
                {
                    "name": nc.name,
                    "track_width_mm": round(to_mm(nc.track_width), 4) if nc.track_width is not None else None,
                    "clearance_mm": round(to_mm(nc.clearance), 4) if nc.clearance is not None else None,
                    "via_diameter_mm": round(to_mm(nc.via_diameter), 4) if nc.via_diameter is not None else None,
                    "via_drill_mm": round(to_mm(nc.via_drill), 4) if nc.via_drill is not None else None,
                    "diff_pair_width_mm": round(to_mm(nc.diff_pair_track_width), 4) if nc.diff_pair_track_width is not None else None,
                    "diff_pair_gap_mm": round(to_mm(nc.diff_pair_gap), 4) if nc.diff_pair_gap is not None else None,
                    "diff_pair_via_gap_mm": round(to_mm(nc.diff_pair_via_gap), 4) if nc.diff_pair_via_gap is not None else None,
                    "priority": nc.priority,
                }
            )
    else:
        from tools.design_rules import load_project_rules_dict
        bundle = load_project_rules_dict(board)
        for nc_name, nc_data in (bundle.get("netclasses") or {}).items():
            out.append({"name": nc_name, **nc_data})
    return json.dumps({"net_classes": out}, separators=(",", ":"))


_NC_FIELD_MAP: tuple[tuple[str, str], ...] = (
    ("track_width_mm", "track_width"),
    ("clearance_mm", "clearance"),
    ("via_diameter_mm", "via_diameter"),
    ("via_drill_mm", "via_drill"),
    ("diff_pair_width_mm", "diff_pair_track_width"),
    ("diff_pair_gap_mm", "diff_pair_gap"),
    ("diff_pair_via_gap_mm", "diff_pair_via_gap"),
)
# Accepted aliases in batch specs -> canonical kwarg
_NC_ALIASES: dict[str, str] = {
    "via_size_mm": "via_diameter_mm",
    "via_dia_mm": "via_diameter_mm",
    "width_mm": "track_width_mm",
    "track_mm": "track_width_mm",
    "diff_pair_track_width_mm": "diff_pair_width_mm",
    "dp_width_mm": "diff_pair_width_mm",
    "dp_gap_mm": "diff_pair_gap_mm",
    "nets": "net_patterns",
    "patterns": "net_patterns",
}


def _nc_tokens(name: str) -> tuple[str, ...]:
    return tuple(t for t in re.split(r"[\s_\-./]+", str(name or "").strip().lower()) if t)


def match_existing_netclass(name: str, existing_names: list[str]) -> tuple[str | None, str]:
    """Fuzzy-match a requested NetClass name against existing ones.

    Returns `(matched_name, how)` where how is 'exact', 'normalized' (case/space/underscore/hyphen-insensitive),
    'token_set' (same words in any order, e.g. '5V Power' == 'Power_5V'), or 'none'.
    """
    raw = str(name or "").strip()
    if raw in existing_names:
        return raw, "exact"
    toks = _nc_tokens(raw)
    key = "".join(toks)
    for en in existing_names:
        if "".join(_nc_tokens(en)) == key and key:
            return en, "normalized"
    tset = tuple(sorted(toks))
    for en in existing_names:
        if tset and tuple(sorted(_nc_tokens(en))) == tset:
            return en, "token_set"
    return None, "none"


def find_duplicate_netclasses(names: list[str]) -> list[list[str]]:
    """Group existing NetClass names that collide case/space/underscore/word-order-insensitively."""
    groups: dict[tuple[str, ...], list[str]] = {}
    for n in names:
        groups.setdefault(tuple(sorted(_nc_tokens(n))), []).append(n)
    return [sorted(v) for v in groups.values() if len(v) > 1]


def _normalize_nc_spec(spec: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in (spec or {}).items():
        out[_NC_ALIASES.get(str(k), str(k))] = v
    pats = out.get("net_patterns")
    if isinstance(pats, str):
        out["net_patterns"] = [p.strip() for p in pats.split(",") if p.strip()]
    return out


def _write_netclass_patterns(board, assignments: list[tuple[str, str]]) -> None:
    """Persist (netclass_name, pattern) assignments into the sibling .kicad_pro in ONE write."""
    from tools.ipc_client import get_board_file_path

    if not assignments:
        return
    pcb_path = get_board_file_path(board)
    if pcb_path is None:
        return
    pro_path = pcb_path.with_suffix(".kicad_pro")
    try:
        pro_data = json.loads(pro_path.read_text(encoding="utf-8")) if pro_path.is_file() else {}
    except Exception:
        pro_data = {}
    ns = pro_data.setdefault("net_settings", {})
    pats = list(ns.get("netclass_patterns") or [])
    assigns = dict(ns.get("netclass_assignments") or {})
    for nc_name, pat in assignments:
        if any(ch in pat for ch in "*?["):
            pats = [x for x in pats if x.get("pattern") != pat]
            pats.append({"netclass": nc_name, "pattern": pat})
        else:
            assigns[pat] = nc_name
    ns["netclass_patterns"] = pats
    ns["netclass_assignments"] = assigns
    with open(pro_path, "w", encoding="utf-8") as fh:
        json.dump(pro_data, fh, indent=2)


def _build_netclass(existing: dict[str, Any], spec: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Create/update a NetClass object from a normalized spec, resolving fuzzy name collisions."""
    req_name = str(spec.get("name") or "").strip()
    matched, how = match_existing_netclass(req_name, list(existing.keys()))
    final_name = matched or req_name
    nc = existing.get(final_name) if matched else None
    if nc is None:
        nc = NetClass(None)
    nc._proto.name = final_name
    applied: dict[str, float] = {}
    for kw, attr in _NC_FIELD_MAP:
        val = spec.get(kw)
        if val is None:
            continue
        if attr == "via_diameter" and not nc._proto.board.via_stack.copper_layers:
            nc._proto.board.via_stack.copper_layers.add()
        setattr(nc, attr, from_mm(float(val)))
        applied[kw] = float(val)
    pats = [str(p or "").strip() for p in (spec.get("net_patterns") or []) if str(p or "").strip()]
    info = {
        "requested": req_name,
        "net_class": final_name,
        "matched_existing": matched,
        "match": how,
        "created": matched is None,
        "applied": applied,
        "net_patterns": pats,
    }
    return nc, info


def set_net_class(
    name: str,
    track_width_mm: float | None = None,
    clearance_mm: float | None = None,
    via_diameter_mm: float | None = None,
    via_drill_mm: float | None = None,
    diff_pair_width_mm: float | None = None,
    diff_pair_gap_mm: float | None = None,
    diff_pair_via_gap_mm: float | None = None,
    net_patterns: list[str] | None = None,
) -> str:
    """Create or update a NetClass rule live on the open KiCad project (track widths, clearances, vias, diff pairs, patterns).

    The name is fuzzy-matched against existing classes (case/space/underscore/hyphen-insensitive and word-order
    insensitive, e.g. '5V Power' updates an existing 'Power_5V'); `matched_existing` reports the class that was
    updated (null when a new class was created). Prefer `set_net_classes` to define many classes in one call.

    Args:
        name: NetClass name (e.g. 'Default', 'Power', 'USB_DIFF', '12V Power').
        track_width_mm: Default track width in mm.
        clearance_mm: Minimum copper clearance in mm.
        via_diameter_mm: Via annular outer diameter in mm.
        via_drill_mm: Via drill hole diameter in mm.
        diff_pair_width_mm: Differential pair trace width in mm.
        diff_pair_gap_mm: Differential pair spacing/gap in mm.
        diff_pair_via_gap_mm: Differential pair via gap in mm.
        net_patterns: Optional list of net names or wildcard patterns (e.g. ['+12V', 'Net-(F1-*)']) assigned to this NetClass.
    """
    _, board = connect()
    proj = board.get_project()
    existing = {nc.name: nc for nc in proj.get_net_classes()}
    spec = {
        "name": name,
        "track_width_mm": track_width_mm,
        "clearance_mm": clearance_mm,
        "via_diameter_mm": via_diameter_mm,
        "via_drill_mm": via_drill_mm,
        "diff_pair_width_mm": diff_pair_width_mm,
        "diff_pair_gap_mm": diff_pair_gap_mm,
        "diff_pair_via_gap_mm": diff_pair_via_gap_mm,
        "net_patterns": list(net_patterns or []),
    }
    nc, info = _build_netclass(existing, spec)
    proj.set_net_classes([nc], merge_mode=MapMergeMode.MMM_MERGE)
    final_name = info["net_class"]
    _write_netclass_patterns(board, [(final_name, p) for p in info["net_patterns"]])

    resp: dict[str, Any] = {
        "status": "ok",
        "net_class": final_name,
        "requested_name": name,
        "matched_existing": info["matched_existing"],
        "match": info["match"],
        "created": info["created"],
        "track_width_mm": track_width_mm,
        "clearance_mm": clearance_mm,
        "via_diameter_mm": via_diameter_mm,
        "via_drill_mm": via_drill_mm,
        "diff_pair_width_mm": diff_pair_width_mm,
        "diff_pair_gap_mm": diff_pair_gap_mm,
        "net_patterns": info["net_patterns"],
    }
    dups = find_duplicate_netclasses(list(existing.keys()))
    if dups:
        resp["existing_duplicate_classes"] = dups
    return json.dumps(resp, separators=(",", ":"))


def set_net_classes(classes: list[dict[str, Any]]) -> str:
    """Create/update MANY NetClasses in ONE call (one project write, one .kicad_pro pattern write).

    Each dict: `name` (required), `track_width_mm`, `clearance_mm`, `via_size_mm` (alias `via_diameter_mm`),
    `via_drill_mm`, `diff_pair_width_mm`, `diff_pair_gap_mm`, `diff_pair_via_gap_mm`, and `nets` / `patterns` /
    `net_patterns` (list or comma-separated string of net names / wildcards).

    Names are matched against existing classes (and each other) case/space/underscore/word-order-insensitively,
    so '5V Power' merges into an existing 'Power_5V' instead of creating a duplicate class.

    Args:
        classes: List of NetClass spec dicts (see above).
    """
    if not classes:
        return json.dumps({"status": "error", "error": "classes is empty; pass [{'name': ..., 'track_width_mm': ...}, ...]."})
    _, board = connect()
    proj = board.get_project()
    existing = {nc.name: nc for nc in proj.get_net_classes()}
    pre_dups = find_duplicate_netclasses(list(existing.keys()))

    built: dict[str, Any] = {}
    results: list[dict[str, Any]] = []
    merged_in_batch: list[dict[str, str]] = []
    errors: list[dict[str, Any]] = []
    assignments: list[tuple[str, str]] = []
    for raw in classes:
        if not isinstance(raw, dict):
            errors.append({"spec": str(raw)[:80], "error": "spec must be a dict"})
            continue
        spec = _normalize_nc_spec(raw)
        if not str(spec.get("name") or "").strip():
            errors.append({"spec": str(raw)[:80], "error": "missing name"})
            continue
        # Resolve against existing classes AND classes already built in this batch
        pool = dict(existing)
        pool.update(built)
        prior_batch, _ = match_existing_netclass(str(spec["name"]), list(built.keys()))
        try:
            nc, info = _build_netclass(pool, spec)
        except Exception as exc:  # bad numeric value etc.
            errors.append({"name": spec.get("name"), "error": str(exc)[:120]})
            continue
        if prior_batch is not None:
            merged_in_batch.append({"requested": info["requested"], "merged_into": info["net_class"]})
        built[info["net_class"]] = nc
        assignments.extend((info["net_class"], p) for p in info["net_patterns"])
        results.append(
            {
                "name": info["net_class"],
                **({"requested": info["requested"]} if info["requested"] != info["net_class"] else {}),
                "matched_existing": info["matched_existing"] if info["matched_existing"] in existing else None,
                "created": info["matched_existing"] not in existing,
                "applied": info["applied"],
                "nets": len(info["net_patterns"]),
            }
        )

    if built:
        proj.set_net_classes(list(built.values()), merge_mode=MapMergeMode.MMM_MERGE)
        _write_netclass_patterns(board, assignments)

    resp: dict[str, Any] = {
        "status": "ok" if not errors else ("partial" if built else "error"),
        "classes_written": len(built),
        "created": sorted({r["name"] for r in results if r["created"]}),
        "updated": sorted({r["name"] for r in results if not r["created"]}),
        "pattern_assignments": len(assignments),
        "classes": results,
    }
    if merged_in_batch:
        resp["merged_in_batch"] = merged_in_batch
    if pre_dups:
        resp["existing_duplicate_classes"] = pre_dups
        resp["note"] = "Pre-existing near-duplicate NetClasses detected; updates were applied to the first fuzzy match."
    if errors:
        resp["errors"] = errors
    return json.dumps(resp, separators=(",", ":"))


def get_tracks_and_vias(
    net_query: str = "",
    selected_only: bool = False,
    layer: str = "",
    focus_ref: str = "",
    radius_mm: float = 15.0,
    box_mm: list[float] | None = None,
    limit: int = 40,
    summary_only: bool = False,
) -> str:
    """Inspect tracks and vias on the live board, filtered by net substring, layer, spatial box_mm/focus_ref, or selection.

    Args:
        net_query: Case-insensitive net substring (e.g. '3V3', 'SDA'). Empty returns summary across all nets.
        selected_only: If True, inspect only currently selected tracks/vias in KiCad.
        layer: Optional layer filter for tracks (e.g. 'F.Cu', 'B.Cu').
        focus_ref: Optional footprint reference to filter tracks/vias within `radius_mm` around it.
        radius_mm: Half-width in mm around `focus_ref` (default 15.0 mm).
        box_mm: Optional explicit [x0, y0, x1, y1] mm spatial filter (overrides focus_ref).
        limit: Maximum number of sample tracks/vias returned (default 40).
        summary_only: If True, return only aggregate track/via counts, total length, widths, and layers without sample lists.
    """
    _, board = connect()
    q = net_query.strip().lower()
    lyr_filter = resolve_layer(board, layer) if layer.strip() else None

    rect_mm = None
    if box_mm and len(box_mm) == 4:
        rect_mm = (
            min(float(box_mm[0]), float(box_mm[2])),
            min(float(box_mm[1]), float(box_mm[3])),
            max(float(box_mm[0]), float(box_mm[2])),
            max(float(box_mm[1]), float(box_mm[3])),
        )
    elif focus_ref.strip():
        fp = fp_by_ref(board).get(focus_ref.strip())
        if fp is not None:
            fx, fy = to_mm(fp.position.x), to_mm(fp.position.y)
            r = max(1.0, float(radius_mm))
            rect_mm = (fx - r, fy - r, fx + r, fy + r)

    def _seg_in_rect(sx: float, sy: float, ex: float, ey: float) -> bool:
        if rect_mm is None:
            return True
        x0, y0, x1, y1 = rect_mm
        return not (max(sx, ex) < x0 or min(sx, ex) > x1 or max(sy, ey) < y0 or min(sy, ey) > y1)

    if selected_only:
        sel = board.get_selection()
        tracks = [x for x in sel if isinstance(x, (Track, ArcTrack))]
        vias = [x for x in sel if isinstance(x, Via)]
    else:
        tracks = list(board.get_tracks())
        vias = list(board.get_vias())

    if q:
        tracks = [t for t in tracks if t.net and q in t.net.name.lower()]
        vias = [v for v in vias if v.net and q in v.net.name.lower()]
    if lyr_filter is not None:
        tracks = [t for t in tracks if int(t.layer) == int(lyr_filter)]
    if rect_mm is not None:
        tracks = [
            t for t in tracks
            if _seg_in_rect(to_mm(t.start.x), to_mm(t.start.y), to_mm(t.end.x), to_mm(t.end.y))
        ]
        vias = [
            v for v in vias
            if rect_mm[0] <= to_mm(v.position.x) <= rect_mm[2] and rect_mm[1] <= to_mm(v.position.y) <= rect_mm[3]
        ]

    cap = max(1, min(int(limit), 300))
    total_len_mm = 0.0
    widths: set[float] = set()
    layers: set[str] = set()
    sample_tracks = []
    for t in tracks:
        l_mm = to_mm(t.length()) if callable(t.length) else to_mm(t.length)
        total_len_mm += l_mm
        w_mm = round(to_mm(t.width), 3)
        widths.add(w_mm)
        lname = board.get_layer_name(t.layer)
        layers.add(lname)
        if not summary_only and len(sample_tracks) < cap:
            sample_tracks.append(
                {
                    "id": _item_id_str(t),
                    "net": t.net.name if t.net else "",
                    "layer": lname,
                    "width_mm": w_mm,
                    "start_mm": [round(to_mm(t.start.x), 3), round(to_mm(t.start.y), 3)],
                    "end_mm": [round(to_mm(t.end.x), 3), round(to_mm(t.end.y), 3)],
                    "length_mm": round(l_mm, 3),
                }
            )

    payload: dict[str, Any] = {
        "filter": {
            "net_query": net_query,
            "layer": layer or None,
            "box_mm": [round(c, 2) for c in rect_mm] if rect_mm else None,
            "selected_only": selected_only,
        },
        "track_count": len(tracks),
        "via_count": len(vias),
        "total_track_length_mm": round(total_len_mm, 3),
        "widths_mm": sorted(widths),
        "layers": sorted(layers),
    }
    if summary_only:
        payload["summary_only"] = True
    else:
        sample_vias = [
            {
                "id": _item_id_str(v),
                "net": v.net.name if v.net else "",
                "x_mm": round(to_mm(v.position.x), 3),
                "y_mm": round(to_mm(v.position.y), 3),
                "diameter_mm": round(to_mm(v.diameter), 3),
                "drill_mm": round(to_mm(v.drill_diameter), 3),
            }
            for v in vias[:cap]
        ]
        payload["tracks_sample"] = sample_tracks
        payload["vias_sample"] = sample_vias

    return json.dumps(payload, separators=(",", ":"))


def resize_net_tracks_and_vias(
    net_name: str = "",
    selected_only: bool = False,
    track_width_mm: float | None = None,
    via_diameter_mm: float | None = None,
    via_drill_mm: float | None = None,
    box_mm: list[float] | None = None,
    layer: str = "",
    refill_zones: bool = True,
) -> str:
    """Bulk-resize track widths and/or via sizes on a specific net, local box_mm region, or selection in one Cmd+Z commit.

    Args:
        net_name: Exact net name (case-insensitive, e.g. '5V', '12V', '3V3'). Ignored if selected_only=True.
        selected_only: If True, resize only the currently selected tracks and vias in KiCad.
        track_width_mm: New track width in mm.
        via_diameter_mm: New via outer diameter in mm.
        via_drill_mm: New via drill diameter in mm.
        box_mm: Optional [x0, y0, x1, y1] mm region to resize only local tracks/vias on that net.
        layer: Optional layer filter for tracks (e.g. 'F.Cu').
        refill_zones: Refill copper pours after resizing so zones clear widened tracks/vias (default True).
    """
    _, board = connect()
    lyr_filter = resolve_layer(board, layer) if layer.strip() else None
    rect_mm = None
    if box_mm and len(box_mm) == 4:
        rect_mm = (
            min(float(box_mm[0]), float(box_mm[2])),
            min(float(box_mm[1]), float(box_mm[3])),
            max(float(box_mm[0]), float(box_mm[2])),
            max(float(box_mm[1]), float(box_mm[3])),
        )

    if selected_only:
        sel = board.get_selection()
        tracks = [x for x in sel if isinstance(x, (Track, ArcTrack))]
        vias = [x for x in sel if isinstance(x, Via)]
    else:
        target = net_name.strip().lower()
        tracks = [t for t in board.get_tracks() if t.net and t.net.name.lower() == target]
        vias = [v for v in board.get_vias() if v.net and v.net.name.lower() == target]

    if lyr_filter is not None:
        tracks = [t for t in tracks if int(t.layer) == int(lyr_filter)]
    if rect_mm is not None:
        x0, y0, x1, y1 = rect_mm
        tracks = [
            t for t in tracks
            if (x0 <= to_mm(t.start.x) <= x1 and y0 <= to_mm(t.start.y) <= y1)
            or (x0 <= to_mm(t.end.x) <= x1 and y0 <= to_mm(t.end.y) <= y1)
        ]
        vias = [
            v for v in vias
            if x0 <= to_mm(v.position.x) <= x1 and y0 <= to_mm(v.position.y) <= y1
        ]

    updated: list[Any] = []
    if track_width_mm is not None:
        w = from_mm(float(track_width_mm))
        for t in tracks:
            t.width = w
            updated.append(t)
    if via_diameter_mm is not None or via_drill_mm is not None:
        for v in vias:
            if via_diameter_mm is not None:
                v.diameter = from_mm(float(via_diameter_mm))
            if via_drill_mm is not None:
                v.drill_diameter = from_mm(float(via_drill_mm))
            updated.append(v)

    if not updated:
        return json.dumps({"status": "no_op", "note": "No matching tracks or vias found."})

    with live_commit(board, f"KiCad Pilot: resize {len(updated)} tracks/vias on {net_name or 'selection'}"):
        board.update_items(updated)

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
            "tracks_updated": len(tracks) if track_width_mm is not None else 0,
            "vias_updated": len(vias) if (via_diameter_mm is not None or via_drill_mm is not None) else 0,
            "zones_refilled": zones_refilled,
            "undoable": True,
        },
        separators=(",", ":"),
    )


def _pt_seg_closest(px: float, py: float, sx: float, sy: float, ex: float, ey: float) -> tuple[float, float, float]:
    """Return (distance_mm, closest_x_mm, closest_y_mm) from point (px, py) to segment (sx, sy)->(ex, ey)."""
    vx, vy = ex - sx, ey - sy
    l2 = vx * vx + vy * vy
    if l2 <= 1e-12:
        return (math.hypot(px - sx, py - sy), sx, sy)
    t = max(0.0, min(1.0, ((px - sx) * vx + (py - sy) * vy) / l2))
    qx, qy = sx + t * vx, sy + t * vy
    return (math.hypot(px - qx, py - qy), qx, qy)


def _pt_obb_closest(
    px: float, py: float, cx: float, cy: float, hx: float, hy: float, deg: float
) -> tuple[float, float, float]:
    """Return (distance_mm, closest_x_mm, closest_y_mm) from point (px, py) to rotated rectangle pad."""
    rad = math.radians(-deg)
    c, s = math.cos(rad), math.sin(rad)
    lx = (px - cx) * c + (py - cy) * s
    ly = -(px - cx) * s + (py - cy) * c
    clx = max(-hx, min(hx, lx))
    cly = max(-hy, min(hy, ly))
    d = math.hypot(lx - clx, ly - cly)
    # Transform closest local point back to world mm (forward KiCad rotation)
    wx = cx + clx * c - cly * s
    wy = cy + clx * s + cly * c
    return (d, wx, wy)


def route_net_segments(
    net_name: str,
    waypoints_mm: list[list[float]],
    layer: str = "F.Cu",
    width_mm: float = 0.25,
    check_collisions: bool = True,
    clearance_mm: float | None = None,
    abort_on_collision: bool = True,
) -> str:
    """Create live copper track segments along a polyline of [x_mm, y_mm] waypoints in a single Cmd+Z commit.

    When `check_collisions=True` (default), checks each segment against foreign same-layer tracks,
    foreign vias, and foreign pads using the board's live DRC clearance rule (unless `clearance_mm`
    is explicitly overridden). When `abort_on_collision=True` (default), refuses to commit colliding
    segments so the live board stays DRC-clean.

    Args:
        net_name: Target net name on the board (e.g. '3V3', 'I2C_SDA').
        waypoints_mm: Ordered list of [x_mm, y_mm] points (at least 2 points).
        layer: Copper layer ('F.Cu', 'B.Cu', 'In1.Cu', 'In2.Cu').
        width_mm: Track width in mm (default 0.25 mm).
        check_collisions: Check drawn segments for same-layer copper collisions (default True).
        clearance_mm: Clearance threshold in mm (default None = auto-read live project/netclass DRC clearance).
        abort_on_collision: If True (default), refuse to commit segments when collisions are detected.
    """
    if len(waypoints_mm) < 2:
        return json.dumps({"status": "error", "error": "Provide at least 2 [x_mm, y_mm] waypoints."})

    _, board = connect()
    net = resolve_net(board, net_name)
    if net is None:
        return json.dumps({"status": "error", "error": f"Net '{net_name}' not found on board."})

    if clearance_mm is None:
        try:
            from tools.design_rules import load_project_rules_dict, resolve_net_rule
            eff_clr = float(resolve_net_rule(load_project_rules_dict(board), net.name)["clearance_mm"])
        except Exception:
            eff_clr = 0.2
    else:
        eff_clr = float(clearance_mm)
    clearance_mm = eff_clr

    layer_id = resolve_layer(board, layer)
    w = from_mm(float(width_mm))
    hw = float(width_mm) * 0.5
    tracks = []
    segs_xy: list[tuple[float, float, float, float]] = []
    for p0, p1 in zip(waypoints_mm[:-1], waypoints_mm[1:]):
        sx, sy, ex, ey = float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1])
        tr = Track()
        tr.net = net
        tr.layer = layer_id
        tr.width = w
        tr.start = Vector2.from_xy_mm(sx, sy)
        tr.end = Vector2.from_xy_mm(ex, ey)
        tracks.append(tr)
        segs_xy.append((sx, sy, ex, ey))

    collisions: list[dict[str, Any]] = []
    if check_collisions:
        n_low = net.name.lower()

        def _pt_seg(px: float, py: float, sx: float, sy: float, ex: float, ey: float) -> float:
            vx, vy = ex - sx, ey - sy
            l2 = vx * vx + vy * vy
            if l2 <= 1e-12:
                return math.hypot(px - sx, py - sy)
            t = max(0.0, min(1.0, ((px - sx) * vx + (py - sy) * vy) / l2))
            return math.hypot(px - (sx + t * vx), py - (sy + t * vy))

        def _segs_intersect(a0, a1, b0, b1) -> bool:
            def _ccw(p, q, r):
                return (r[1] - p[1]) * (q[0] - p[0]) > (q[1] - p[1]) * (r[0] - p[0])
            return (_ccw(a0, b0, b1) != _ccw(a1, b0, b1)) and (_ccw(a0, a1, b0) != _ccw(a0, a1, b1))

        def _seg_seg_dist(a0, a1, b0, b1) -> float:
            if _segs_intersect(a0, a1, b0, b1):
                return 0.0
            return min(
                _pt_seg(a0[0], a0[1], b0[0], b0[1], b1[0], b1[1]),
                _pt_seg(a1[0], a1[1], b0[0], b0[1], b1[0], b1[1]),
                _pt_seg(b0[0], b0[1], a0[0], a0[1], a1[0], a1[1]),
                _pt_seg(b1[0], b1[1], a0[0], a0[1], a1[0], a1[1]),
            )

        existing_tracks = [
            t for t in board.get_tracks()
            if isinstance(t, Track) and int(t.layer) == int(layer_id)
            and (t.net.name.lower() if t.net and t.net.name else "") != n_low
        ]
        existing_vias = [
            v for v in board.get_vias()
            if (v.net.name.lower() if v.net and v.net.name else "") != n_low
        ]
        # Gather foreign pads active on layer_id (same copper side SMD or any PTH/NPTH) with rotated local OBBs
        foreign_pads: list[tuple[str, str, str, float, float, float, float, float]] = []
        target_lyr_name = board.get_layer_name(int(layer_id))
        for fp in board.get_footprints():
            if not fp.definition:
                continue
            fref = fp.reference_field.text.value if fp.reference_field else ""
            fp_lyr = board.get_layer_name(int(fp.layer))
            fp_deg = float(fp.orientation.degrees)
            for p in fp.definition.pads:
                pnet = p.net.name if p.net and p.net.name else ""
                if pnet.lower() == n_low:
                    continue
                ptype = getattr(getattr(p, "_proto", None), "type", None)
                is_pth = ptype in (_PbPadType.PT_PTH, _PbPadType.PT_NPTH)
                if not is_pth and fp_lyr != target_lyr_name:
                    continue
                px, py = to_mm(p.position.x), to_mm(p.position.y)
                try:
                    sz = p.padstack.copper_layers[0].size
                    hx, hy = to_mm(sz.x) * 0.5, to_mm(sz.y) * 0.5
                except Exception:
                    hx, hy = 0.4, 0.4
                foreign_pads.append((fref, str(p.number), pnet, px, py, hx, hy, fp_deg))

        def _seg_to_obb_dist(
            sx: float, sy: float, ex: float, ey: float,
            cx: float, cy: float, hx: float, hy: float, deg: float,
        ) -> float:
            # Transform segment endpoints into the pad's local axis-aligned frame (inverse KiCad rotation)
            rad = math.radians(-deg)
            c, s = math.cos(rad), math.sin(rad)
            ax = (sx - cx) * c + (sy - cy) * s
            ay = -(sx - cx) * s + (sy - cy) * c
            bx = (ex - cx) * c + (ey - cy) * s
            by = -(ex - cx) * s + (ey - cy) * c
            # Sample closest distance from segment (a->b) to AABB [-hx, hx] x [-hy, hy]
            # Exact check: if segment intersects box return 0.0; else min distance to 4 box edges & corners
            b_edges = [
                ((-hx, -hy), (hx, -hy)),
                ((hx, -hy), (hx, hy)),
                ((hx, hy), (-hx, hy)),
                ((-hx, hy), (-hx, -hy)),
            ]
            if (-hx <= ax <= hx and -hy <= ay <= hy) or (-hx <= bx <= hx and -hy <= by <= hy):
                return 0.0
            return min(_seg_seg_dist((ax, ay), (bx, by), e0, e1) for e0, e1 in b_edges)

        for idx, (sx, sy, ex, ey) in enumerate(segs_xy):
            mx, my = 0.5 * (sx + ex), 0.5 * (sy + ey)
            for et in existing_tracks:
                esx, esy = to_mm(et.start.x), to_mm(et.start.y)
                eex, eey = to_mm(et.end.x), to_mm(et.end.y)
                ehw = to_mm(et.width) * 0.5
                d = _seg_seg_dist((sx, sy), (ex, ey), (esx, esy), (eex, eey)) - (hw + ehw)
                if d < clearance_mm:
                    _, ox, oy = _pt_seg_closest(mx, my, esx, esy, eex, eey)
                    fnet = et.net.name if et.net else ""
                    collisions.append(
                        {
                            "segment_index": idx,
                            "kind": "track",
                            "obstacle_kind": "track",
                            "foreign_net": fnet,
                            "colliding_net": fnet,
                            "layer": layer,
                            "obstacle_xy_mm": [round(ox, 3), round(oy, 3)],
                            "gap_mm": round(d, 3),
                            "required_clearance_mm": round(clearance_mm, 4),
                            "clearance_deficit_mm": round(clearance_mm - d, 4),
                            "segment_mm": [[round(sx, 2), round(sy, 2)], [round(ex, 2), round(ey, 2)]],
                        }
                    )
                    if len(collisions) >= 12:
                        break
            if len(collisions) >= 12:
                break
            for ev in existing_vias:
                vx, vy = to_mm(ev.position.x), to_mm(ev.position.y)
                vr = to_mm(ev.diameter) * 0.5
                d = _pt_seg(vx, vy, sx, sy, ex, ey) - (hw + vr)
                if d < clearance_mm:
                    fnet = ev.net.name if ev.net else ""
                    collisions.append(
                        {
                            "segment_index": idx,
                            "kind": "via",
                            "obstacle_kind": "via",
                            "foreign_net": fnet,
                            "colliding_net": fnet,
                            "layer": layer,
                            "pos_mm": [round(vx, 3), round(vy, 3)],
                            "obstacle_xy_mm": [round(vx, 3), round(vy, 3)],
                            "gap_mm": round(d, 3),
                            "required_clearance_mm": round(clearance_mm, 4),
                            "clearance_deficit_mm": round(clearance_mm - d, 4),
                        }
                    )
                    if len(collisions) >= 12:
                        break
            if len(collisions) >= 12:
                break
            for fref, pnum, pnet, px, py, hx, hy, fdeg in foreign_pads:
                # Quick bounding circle reject
                rmax = math.hypot(hx, hy) + hw + clearance_mm + 0.05
                if _pt_seg(px, py, sx, sy, ex, ey) > rmax:
                    continue
                d = _seg_to_obb_dist(sx, sy, ex, ey, px, py, hx, hy, fdeg) - hw
                if d < clearance_mm:
                    _, ox, oy = _pt_obb_closest(mx, my, px, py, hx, hy, fdeg)
                    collisions.append(
                        {
                            "segment_index": idx,
                            "kind": "pad",
                            "obstacle_kind": "pad",
                            "pad": f"{fref}.{pnum}",
                            "foreign_net": pnet,
                            "colliding_net": pnet,
                            "layer": layer,
                            "pos_mm": [round(px, 3), round(py, 3)],
                            "obstacle_xy_mm": [round(ox, 3), round(oy, 3)],
                            "gap_mm": round(d, 3),
                            "required_clearance_mm": round(clearance_mm, 4),
                            "clearance_deficit_mm": round(clearance_mm - d, 4),
                        }
                    )
                    if len(collisions) >= 12:
                        break

    if collisions and abort_on_collision:
        return json.dumps(
            {
                "status": "error",
                "error": (
                    f"Aborted: {len(collisions)} segment(s) collide with foreign copper on {layer} "
                    f"(clearance_mm={round(clearance_mm, 4)}). Live board was NOT modified; adjust waypoints "
                    f"or pass abort_on_collision=False to force."
                ),
                "net": net.name,
                "layer": layer,
                "width_mm": width_mm,
                "clearance_mm": round(clearance_mm, 4),
                "segments_created": 0,
                "copper_collisions": collisions,
                "undoable": False,
            },
            separators=(",", ":"),
        )

    with live_commit(board, f"KiCad Pilot: route {len(tracks)} segments on {net.name}"):
        board.create_items(tracks)

    resp: dict[str, Any] = {
        "status": "ok",
        "net": net.name,
        "layer": layer,
        "width_mm": width_mm,
        "clearance_mm": round(clearance_mm, 4),
        "segments_created": len(tracks),
        "copper_collisions": collisions,
        "undoable": True,
    }
    if collisions:
        resp["collision_warning"] = (
            f"WARNING: {len(collisions)} drawn segment(s) collide with foreign copper on {layer}! "
            f"Inspect `copper_collisions` and reroute or hop layers via a via."
        )
    return json.dumps(resp, separators=(",", ":"))


def add_vias(
    net_name: str,
    positions_mm: list[list[float]],
    diameter_mm: float = 0.6,
    drill_mm: float = 0.3,
    check_collisions: bool = True,
    clearance_mm: float | None = None,
    abort_on_collision: bool = True,
    force: bool = False,
) -> str:
    """Place one or more through-hole vias on a net in a single Cmd+Z commit, with multi-layer collision & net-hijack verification.

    Batch ALL vias for a net into ONE call (positions_mm accepts many points) instead of many single-via calls.
    Positions whose via pad (diameter + clearance) overlaps ANY SMD pad (including same-net pads, i.e.
    via-in-pad) are rejected with a reason in `rejected_via_in_pad` and skipped unless `force=True`;
    the remaining positions are still placed in the same commit.

    Args:
        net_name: Target net name (e.g. 'GND', '3V3').
        positions_mm: List of [x_mm, y_mm] coordinates (batch many vias in one call).
        diameter_mm: Via outer copper diameter in mm (default 0.6 mm).
        drill_mm: Via drill diameter in mm (default 0.3 mm).
        check_collisions: If True (default), checks every via against foreign tracks, vias, and pads across all layers.
        clearance_mm: Minimum copper clearance in mm (default None = auto-read live project/netclass DRC clearance).
        abort_on_collision: If True (default), refuses to commit colliding vias so live board stays DRC-clean.
        force: If True, allow via-in-pad on SMD pads (default False rejects those positions).
    """
    import math

    _, board = connect()
    net = resolve_net(board, net_name)
    if net is None:
        return json.dumps({"status": "error", "error": f"Net '{net_name}' not found on board."})
    positions_mm = [[float(p[0]), float(p[1])] for p in (positions_mm or []) if p is not None and len(p) >= 2]
    if not positions_mm:
        return json.dumps({"status": "error", "error": "positions_mm is empty; pass [[x_mm, y_mm], ...]."})

    vrad = float(diameter_mm) * 0.5
    vdrill_r = float(drill_mm) * 0.5
    min_h2h = 0.25
    try:
        from tools.design_rules import load_project_rules_dict, resolve_net_rule
        proj_rules_v = load_project_rules_dict(board)
        min_h2h = float(proj_rules_v["rules"].get("min_hole_to_hole_mm", 0.25))
        if clearance_mm is None:
            clr = float(resolve_net_rule(proj_rules_v, net.name)["clearance_mm"])
        else:
            clr = float(clearance_mm)
    except Exception:
        clr = float(clearance_mm) if clearance_mm is not None else 0.2
    target_lower = net.name.lower()
    collisions: list[dict[str, Any]] = []

    # No via-in-pad: reject positions overlapping ANY SMD pad (any net) unless force=True.
    # Foreign-net pads are already reported (with richer metadata) by the collision check when it runs.
    rejected_via_in_pad: list[dict[str, Any]] = []
    if not force:
        smd_pads: list[tuple[float, float, float, float, float, str]] = []
        for fp in board.get_footprints():
            if not fp.definition:
                continue
            ref_s = fp.reference_field.text.value if fp.reference_field else ""
            try:
                fdeg_s = float(fp.orientation.degrees)
            except Exception:
                fdeg_s = 0.0
            for p in fp.definition.pads:
                ptype = getattr(getattr(p, "_proto", None), "type", None)
                if ptype in (_PbPadType.PT_PTH, _PbPadType.PT_NPTH):
                    continue
                try:
                    if p.padstack.drill.diameter.x > 0:
                        continue
                except Exception:
                    pass
                pn_s = p.net.name if p.net and p.net.name else ""
                if check_collisions and pn_s.lower() != target_lower:
                    continue
                try:
                    sz = p.padstack.copper_layers[0].size
                    hx_s, hy_s = to_mm(sz.x) * 0.5, to_mm(sz.y) * 0.5
                except Exception:
                    hx_s, hy_s = 0.4, 0.4
                smd_pads.append((to_mm(p.position.x), to_mm(p.position.y), hx_s, hy_s, fdeg_s, f"{ref_s}.{p.number}"))
        kept: list[list[float]] = []
        for vx_s, vy_s in positions_mm:
            reason = via_site_exclusion_reason(vx_s, vy_s, vrad, clr, smd_pads, None, allow_under_parts=True)
            if reason:
                rejected_via_in_pad.append({"pos_mm": [round(vx_s, 3), round(vy_s, 3)], "reason": reason})
            else:
                kept.append([vx_s, vy_s])
        vip_kept_positions = kept
    else:
        vip_kept_positions = positions_mm

    if check_collisions and positions_mm:
        f_tracks = [
            (
                tr.net.name if tr.net else "",
                board.get_layer_name(int(tr.layer)),
                to_mm(tr.width) * 0.5,
                to_mm(tr.start.x),
                to_mm(tr.start.y),
                to_mm(tr.end.x),
                to_mm(tr.end.y),
            )
            for tr in board.get_tracks()
            if isinstance(tr, Track) and (not tr.net or tr.net.name.lower() != target_lower)
        ]
        all_existing_vias = [
            (
                v.net.name if v.net else "",
                to_mm(v.position.x),
                to_mm(v.position.y),
                to_mm(v.diameter) * 0.5,
                to_mm(v.drill_diameter) * 0.5,
            )
            for v in board.get_vias()
        ]
        # Exact rotated-rectangle OBBs for all foreign pads + drill holes for ALL PTH/NPTH pads (same-net included!)
        f_pads_obb: list[tuple[str, str, str, str, float, float, float, float, float]] = []
        pth_holes: list[tuple[str, str, str, float, float, float]] = []
        for fp in board.get_footprints():
            ref = fp.reference_field.text.value if fp.reference_field else ""
            if not fp.definition:
                continue
            fp_lyr = board.get_layer_name(int(fp.layer))
            fp_deg = float(fp.orientation.degrees)
            for p in fp.definition.pads:
                pn = p.net.name if p.net and p.net.name else ""
                px, py = to_mm(p.position.x), to_mm(p.position.y)
                ptype = getattr(getattr(p, "_proto", None), "type", None)
                is_pth = ptype in (_PbPadType.PT_PTH, _PbPadType.PT_NPTH)
                if is_pth:
                    try:
                        dr_sz = p.padstack.drill.diameter
                        hdr = max(to_mm(dr_sz.x), to_mm(dr_sz.y)) * 0.5
                    except Exception:
                        hdr = 0.4
                    if hdr > 0.05:
                        pth_holes.append((ref, str(p.number), pn, px, py, hdr))
                if pn.lower() == target_lower:
                    continue
                try:
                    sz = p.padstack.copper_layers[0].size
                    hx, hy = to_mm(sz.x) * 0.5, to_mm(sz.y) * 0.5
                except Exception:
                    hx, hy = 0.4, 0.4
                ply_lbl = "all" if is_pth else fp_lyr
                f_pads_obb.append((ref, str(p.number), pn, ply_lbl, px, py, hx, hy, fp_deg))

        for x_raw, y_raw in positions_mm:
            vx, vy = float(x_raw), float(y_raw)
            for tnet, tlyr, thw, tx1, ty1, tx2, ty2 in f_tracks:
                raw_d, ox, oy = _pt_seg_closest(vx, vy, tx1, ty1, tx2, ty2)
                d = raw_d - (vrad + thw)
                if d < clr:
                    collisions.append(
                        {
                            "pos_mm": [round(vx, 3), round(vy, 3)],
                            "hits": "track",
                            "obstacle_kind": "track",
                            "foreign_net": tnet,
                            "colliding_net": tnet,
                            "layer": tlyr,
                            "obstacle_xy_mm": [round(ox, 3), round(oy, 3)],
                            "gap_mm": round(d, 3),
                            "required_clearance_mm": round(clr, 4),
                            "clearance_deficit_mm": round(clr - d, 4),
                        }
                    )
                    break
            for vnet, evx, evy, evr, evdr in all_existing_vias:
                center_d = math.hypot(vx - evx, vy - evy)
                if vnet.lower() != target_lower:
                    d = center_d - (vrad + evr)
                    if d < clr:
                        collisions.append(
                            {
                                "pos_mm": [round(vx, 3), round(vy, 3)],
                                "hits": "via",
                                "obstacle_kind": "via",
                                "foreign_net": vnet,
                                "colliding_net": vnet,
                                "layer": "all",
                                "obstacle_xy_mm": [round(evx, 3), round(evy, 3)],
                                "gap_mm": round(d, 3),
                                "required_clearance_mm": round(clr, 4),
                                "clearance_deficit_mm": round(clr - d, 4),
                            }
                        )
                        break
                # Check hole-to-hole drill spacing against BOTH foreign and same-net vias!
                h2h_gap = center_d - (vdrill_r + evdr)
                if h2h_gap < min_h2h:
                    collisions.append(
                        {
                            "pos_mm": [round(vx, 3), round(vy, 3)],
                            "hits": "via_hole_to_hole",
                            "obstacle_kind": "hole_to_hole",
                            "foreign_net": vnet,
                            "colliding_net": vnet,
                            "layer": "drill",
                            "obstacle_xy_mm": [round(evx, 3), round(evy, 3)],
                            "gap_mm": round(h2h_gap, 3),
                            "required_clearance_mm": round(min_h2h, 4),
                            "clearance_deficit_mm": round(min_h2h - h2h_gap, 4),
                        }
                    )
                    break
            for ref, pnum, pnet, ply_lbl, px, py, hx, hy, fdeg in f_pads_obb:
                # Exact rotated-rectangle pad OBB distance (handles large rectangular SMD pads like Q9.4 accurately!)
                raw_d, ox, oy = _pt_obb_closest(vx, vy, px, py, hx, hy, fdeg)
                d = raw_d - vrad
                if d < clr:
                    collisions.append(
                        {
                            "pos_mm": [round(vx, 3), round(vy, 3)],
                            "hits": f"pad {ref}.{pnum}",
                            "obstacle_kind": "pad",
                            "pad": f"{ref}.{pnum}",
                            "foreign_net": pnet,
                            "colliding_net": pnet,
                            "layer": ply_lbl,
                            "obstacle_xy_mm": [round(ox, 3), round(oy, 3)],
                            "gap_mm": round(d, 3),
                            "required_clearance_mm": round(clr, 4),
                            "clearance_deficit_mm": round(clr - d, 4),
                        }
                    )
                    break
            for ref, pnum, pnet, px, py, hdr in pth_holes:
                h2h_gap = math.hypot(vx - px, vy - py) - (vdrill_r + hdr)
                if h2h_gap < min_h2h:
                    collisions.append(
                        {
                            "pos_mm": [round(vx, 3), round(vy, 3)],
                            "hits": f"pth_hole {ref}.{pnum}",
                            "obstacle_kind": "hole_to_hole",
                            "pad": f"{ref}.{pnum}",
                            "foreign_net": pnet,
                            "colliding_net": pnet,
                            "layer": "drill",
                            "obstacle_xy_mm": [round(px, 3), round(py, 3)],
                            "gap_mm": round(h2h_gap, 3),
                            "required_clearance_mm": round(min_h2h, 4),
                            "clearance_deficit_mm": round(min_h2h - h2h_gap, 4),
                        }
                    )
                    break

    if collisions and abort_on_collision:
        return json.dumps(
            {
                "status": "error",
                "error": (
                    f"Aborted: {len(collisions)} via collision(s) detected across copper layers "
                    f"(clearance_mm={round(clr, 4)}). Live board was NOT modified; shift coordinates "
                    f"into a clear site or pass abort_on_collision=False to force."
                ),
                "net": net.name,
                "clearance_mm": round(clr, 4),
                "vias_created": 0,
                "copper_collisions": collisions,
                "rejected_via_in_pad": rejected_via_in_pad,
                "undoable": False,
            },
            separators=(",", ":"),
        )

    positions_mm = vip_kept_positions
    if not positions_mm:
        return json.dumps(
            {
                "status": "error",
                "error": "All via positions overlap SMD pads (via-in-pad). Move them off the pads or pass force=True.",
                "net": net.name,
                "vias_created": 0,
                "copper_collisions": collisions,
                "rejected_via_in_pad": rejected_via_in_pad,
                "undoable": False,
            },
            separators=(",", ":"),
        )

    vias = []
    for x, y in positions_mm:
        v = Via()
        v.type = ViaType.VT_THROUGH
        v.net = net
        v.position = Vector2.from_xy_mm(float(x), float(y))
        v.diameter = from_mm(float(diameter_mm))
        v.drill_diameter = from_mm(float(drill_mm))
        vias.append(v)

    with live_commit(board, f"KiCad Pilot: add {len(vias)} vias on {net.name}"):
        board.create_items(vias)

    # Read back created vias to catch silent KiCad net hijacking (e.g., touching a foreign track/zone on creation)
    net_hijack_warnings: list[dict[str, Any]] = []
    try:
        live_vias = [(to_mm(lv.position.x), to_mm(lv.position.y), lv.net.name if lv.net else "") for lv in board.get_vias()]
        for x_raw, y_raw in positions_mm:
            vx, vy = float(x_raw), float(y_raw)
            matched = [lnet for lx, ly, lnet in live_vias if math.hypot(lx - vx, ly - vy) < 0.05]
            if matched and all(m.lower() != target_lower for m in matched):
                net_hijack_warnings.append(
                    {"pos_mm": [round(vx, 3), round(vy, 3)], "requested_net": net.name, "actual_net": matched[0]}
                )
    except Exception:
        pass

    resp: dict[str, Any] = {
        "status": "ok" if not rejected_via_in_pad else "partial",
        "net": net.name,
        "vias_created": len(vias),
        "copper_collisions": collisions,
        "net_hijack_warnings": net_hijack_warnings,
        "undoable": True,
    }
    if rejected_via_in_pad:
        resp["rejected_via_in_pad"] = rejected_via_in_pad
        resp["note"] = f"{len(rejected_via_in_pad)} position(s) skipped (via-in-pad); pass force=True to override."
    if collisions or net_hijack_warnings:
        resp["collision_warning"] = (
            f"WARNING: {len(collisions)} via collision(s) and {len(net_hijack_warnings)} net reassignment(s) detected! "
            f"Delete and reposition the offending via(s) into a clear multi-layer site."
        )
    return json.dumps(resp, separators=(",", ":"))


def push_tracks_and_vias(
    dx_mm: float,
    dy_mm: float,
    net_name: str = "",
    selected_only: bool = True,
    tolerance_mm: float = 0.05,
    item_ids: list[str] | None = None,
) -> str:
    """Push/shift selected, item-ID-addressed, or net-matched tracks and vias by (dx_mm, dy_mm) while keeping connected neighbor segments attached.

    Args:
        dx_mm: Horizontal push distance in mm.
        dy_mm: Vertical push distance in mm (negative = UP in KiCad).
        net_name: Optional net filter when selected_only=False.
        selected_only: If True (default), push the tracks/vias currently selected in KiCad (ignored when `item_ids` is provided).
        tolerance_mm: Endpoint-matching tolerance to keep adjacent tracks connected (default 0.05 mm).
        item_ids: Optional list of exact track/via UUIDs (from `get_tracks_and_vias`) for surgical pushing without touching the rest of the net.
    """
    _, board = connect()
    all_tracks = list(board.get_tracks())
    all_vias = list(board.get_vias())

    id_set = {str(i).strip() for i in (item_ids or []) if str(i).strip()}
    if id_set:
        target_tracks = [t for t in all_tracks if _item_id_str(t) in id_set]
        target_vias = [v for v in all_vias if _item_id_str(v) in id_set]
        target_ids = {_item_id_str(t) for t in target_tracks} | {_item_id_str(v) for v in target_vias}
    elif selected_only:
        sel = board.get_selection()
        target_ids = {_item_id_str(x) for x in sel if isinstance(x, (Track, ArcTrack, Via))}
        target_tracks = [t for t in all_tracks if _item_id_str(t) in target_ids]
        target_vias = [v for v in all_vias if _item_id_str(v) in target_ids]
    else:
        q = net_name.strip().lower()
        target_tracks = [t for t in all_tracks if t.net and t.net.name.lower() == q]
        target_vias = [v for v in all_vias if v.net and v.net.name.lower() == q]
        target_ids = {_item_id_str(t) for t in target_tracks} | {_item_id_str(v) for v in target_vias}

    if not target_tracks and not target_vias:
        return json.dumps({"status": "no_op", "note": "No selected or matching tracks/vias to push."}, separators=(",", ":"))

    # Record old endpoint coordinates so connected neighbor segments stay attached
    moved_points: list[tuple[float, float, str]] = []
    for t in target_tracks:
        tnet = t.net.name if t.net else ""
        sx, sy = to_mm(t.start.x), to_mm(t.start.y)
        ex, ey = to_mm(t.end.x), to_mm(t.end.y)
        moved_points.append((sx, sy, tnet))
        moved_points.append((ex, ey, tnet))
        t.start = Vector2.from_xy_mm(sx + dx_mm, sy + dy_mm)
        t.end = Vector2.from_xy_mm(ex + dx_mm, ey + dy_mm)

    for v in target_vias:
        vnet = v.net.name if v.net else ""
        vx, vy = to_mm(v.position.x), to_mm(v.position.y)
        moved_points.append((vx, vy, vnet))
        v.position = Vector2.from_xy_mm(vx + dx_mm, vy + dy_mm)

    def _matches_moved(px: float, py: float, net_str: str) -> bool:
        for mx, my, mnet in moved_points:
            if mnet and net_str and mnet != net_str:
                continue
            if math.hypot(px - mx, py - my) <= tolerance_mm:
                return True
        return False

    rubberbanded = []
    for t in all_tracks:
        if _item_id_str(t) in target_ids:
            continue
        tnet = t.net.name if t.net else ""
        sx, sy = to_mm(t.start.x), to_mm(t.start.y)
        ex, ey = to_mm(t.end.x), to_mm(t.end.y)
        changed = False
        if _matches_moved(sx, sy, tnet):
            t.start = Vector2.from_xy_mm(sx + dx_mm, sy + dy_mm)
            changed = True
        if _matches_moved(ex, ey, tnet):
            t.end = Vector2.from_xy_mm(ex + dx_mm, ey + dy_mm)
            changed = True
        if changed:
            rubberbanded.append(t)

    updated: list[Any] = target_tracks + target_vias + rubberbanded
    with live_commit(board, f"KiCad Pilot: push {len(target_tracks)} tracks & {len(target_vias)} vias"):
        board.update_items(updated)

    return json.dumps(
        {
            "status": "ok",
            "pushed_tracks": len(target_tracks),
            "pushed_vias": len(target_vias),
            "neighbor_segments_stretched": len(rubberbanded),
            "delta_mm": [dx_mm, dy_mm],
            "undoable": True,
        },
        separators=(",", ":"),
    )


def measure_net_length(net_names: list[str]) -> str:
    """Measure exact routed copper length (mm), segment count, and via count for one or more nets.

    Args:
        net_names: List of exact net names (e.g. ['USB_D+', 'USB_D-'] or ['I2C_SDA', 'I2C_SCL']).
    """
    _, board = connect()
    tracks = list(board.get_tracks())
    vias = list(board.get_vias())
    results = {}
    for target in net_names:
        tl = target.strip().lower()
        ntracks = [t for t in tracks if t.net and t.net.name.lower() == tl]
        nvias = [v for v in vias if v.net and v.net.name.lower() == tl]
        total_mm = sum(to_mm(t.length()) if callable(t.length) else to_mm(t.length) for t in ntracks)
        results[target] = {
            "length_mm": round(total_mm, 3),
            "segment_count": len(ntracks),
            "via_count": len(nvias),
        }
    return json.dumps({"measurements": results}, separators=(",", ":"))


def check_diff_pair_skew(positive_net: str, negative_net: str, max_skew_mm: float = 0.5) -> str:
    """Compare routed copper length & via count of a differential pair (P vs N) and report skew in mm.

    Args:
        positive_net: Positive net name (e.g. 'USB_D+').
        negative_net: Negative net name (e.g. 'USB_D-').
        max_skew_mm: Pass/fail skew threshold in mm (default 0.5 mm).
    """
    data = json.loads(measure_net_length([positive_net, negative_net]))["measurements"]
    p_len = data[positive_net]["length_mm"]
    n_len = data[negative_net]["length_mm"]
    skew = round(abs(p_len - n_len), 3)
    shorter = positive_net if p_len < n_len else negative_net
    return json.dumps(
        {
            "positive": {positive_net: data[positive_net]},
            "negative": {negative_net: data[negative_net]},
            "skew_mm": skew,
            "within_spec": skew <= max_skew_mm,
            "max_skew_mm": max_skew_mm,
            "shorter_leg": shorter if skew > 0 else "matched",
        },
        separators=(",", ":"),
    )


def apply_teardrops(enabled: bool = True, selected_only: bool = False, refill_zones: bool = True) -> str:
    """Enable or disable native KiCad teardrops on vias (all or selected) in a single Cmd+Z commit.

    Args:
        enabled: True to enable teardrops, False to disable.
        selected_only: Apply only to currently selected vias if True, else all vias on board.
        refill_zones: Automatically refill copper zones after updating teardrops (default True).
    """
    _, board = connect()
    vias = (
        [x for x in board.get_selection() if isinstance(x, Via)]
        if selected_only
        else list(board.get_vias())
    )
    if not vias:
        return json.dumps({"status": "no_op", "note": "No vias found."})

    mode = PadTeardropMode.PTM_ENABLED if enabled else PadTeardropMode.PTM_NONE
    for v in vias:
        v.teardrop.mode = mode

    with live_commit(board, f"KiCad Pilot: {'enable' if enabled else 'disable'} teardrops on {len(vias)} vias"):
        board.update_items(vias)

    zones_refilled = False
    if refill_zones and hasattr(board, "get_zones") and board.get_zones():
        try:
            board.refill_zones()
            zones_refilled = True
        except Exception:
            pass

    return json.dumps(
        {
            "status": "ok",
            "vias_updated": len(vias),
            "teardrops_enabled": enabled,
            "zones_refilled": zones_refilled,
            "undoable": True,
        },
        separators=(",", ":"),
    )


def round_tracks(net_name: str = "", selected_only: bool = True, fillet_mm: float = 0.5) -> str:
    """Round sharp corners between connected track segments into smooth ArcTrack fillets (like the Round Tracks plugin).

    Args:
        net_name: Net name to round when selected_only=False.
        selected_only: Round only selected tracks if True (default).
        fillet_mm: Corner trim/fillet distance along each segment in mm (default 0.5 mm).
    """
    _, board = connect()
    tracks = (
        [x for x in board.get_selection() if isinstance(x, Track)]
        if selected_only
        else [t for t in board.get_tracks() if isinstance(t, Track) and t.net and t.net.name.lower() == net_name.strip().lower()]
    )
    if len(tracks) < 2:
        return json.dumps({"status": "no_op", "note": "Need at least 2 connected straight Track segments."})

    # Find pairs of segments sharing an endpoint on the same layer and net
    arcs: list[ArcTrack] = []
    modified: set[int] = set()
    eps = 0.02

    for i in range(len(tracks)):
        t1 = tracks[i]
        if i in modified:
            continue
        for j in range(i + 1, len(tracks)):
            t2 = tracks[j]
            if j in modified or t1.layer != t2.layer:
                continue
            if (t1.net.name if t1.net else "") != (t2.net.name if t2.net else ""):
                continue

            p1s = (to_mm(t1.start.x), to_mm(t1.start.y))
            p1e = (to_mm(t1.end.x), to_mm(t1.end.y))
            p2s = (to_mm(t2.start.x), to_mm(t2.start.y))
            p2e = (to_mm(t2.end.x), to_mm(t2.end.y))

            corner = None
            a_end = b_end = None
            which1 = which2 = ""
            if math.hypot(p1e[0] - p2s[0], p1e[1] - p2s[1]) < eps:
                corner, a_end, b_end, which1, which2 = p1e, p1s, p2e, "end", "start"
            elif math.hypot(p1e[0] - p2e[0], p1e[1] - p2e[1]) < eps:
                corner, a_end, b_end, which1, which2 = p1e, p1s, p2s, "end", "end"
            elif math.hypot(p1s[0] - p2s[0], p1s[1] - p2s[1]) < eps:
                corner, a_end, b_end, which1, which2 = p1s, p1e, p2e, "start", "start"
            elif math.hypot(p1s[0] - p2e[0], p1s[1] - p2e[1]) < eps:
                corner, a_end, b_end, which1, which2 = p1s, p1e, p2s, "start", "end"
            if corner is None:
                continue

            v1 = (a_end[0] - corner[0], a_end[1] - corner[1])
            v2 = (b_end[0] - corner[0], b_end[1] - corner[1])
            l1, l2 = math.hypot(*v1), math.hypot(*v2)
            d = min(fillet_mm, l1 * 0.35, l2 * 0.35)
            if d < 0.08:
                continue

            u1 = (v1[0] / l1, v1[1] / l1)
            u2 = (v2[0] / l2, v2[1] / l2)
            dot = max(-1.0, min(1.0, u1[0] * u2[0] + u1[1] * u2[1]))
            if abs(dot) > 0.995:  # collinear
                continue

            q1 = (corner[0] + u1[0] * d, corner[1] + u1[1] * d)
            q2 = (corner[0] + u2[0] * d, corner[1] + u2[1] * d)
            # Quadratic Bezier midpoint at t=0.5 gives a clean tangent arc mid-point
            mid = (0.25 * q1[0] + 0.5 * corner[0] + 0.25 * q2[0], 0.25 * q1[1] + 0.5 * corner[1] + 0.25 * q2[1])

            if which1 == "end":
                t1.end = Vector2.from_xy_mm(*q1)
            else:
                t1.start = Vector2.from_xy_mm(*q1)
            if which2 == "start":
                t2.start = Vector2.from_xy_mm(*q2)
            else:
                t2.end = Vector2.from_xy_mm(*q2)

            arc = ArcTrack()
            arc.net = t1.net
            arc.layer = t1.layer
            arc.width = t1.width
            arc.start = Vector2.from_xy_mm(*q1)
            arc.mid = Vector2.from_xy_mm(*mid)
            arc.end = Vector2.from_xy_mm(*q2)
            arcs.append(arc)
            modified.add(i)
            modified.add(j)
            break

    if not arcs:
        return json.dumps({"status": "no_op", "note": "No eligible sharp corners found to fillet."})

    updated_tracks = [tracks[idx] for idx in sorted(modified)]
    with live_commit(board, f"KiCad Pilot: round {len(arcs)} track corners"):
        board.update_items(updated_tracks)
        board.create_items(arcs)

    return json.dumps({"status": "ok", "corners_rounded": len(arcs), "undoable": True}, separators=(",", ":"))


def delete_tracks_and_vias(
    net_names: list[str] | None = None,
    selected_only: bool = False,
    layer: str = "",
    box_uv: list[float] | None = None,
    box_mm: list[float] | None = None,
    require_both_endpoints: bool = False,
    include_tracks: bool = True,
    include_vias: bool = True,
    item_ids: list[str] | None = None,
) -> str:
    """Delete (rip up) tracks and/or vias on the live KiCad board in a single Cmd+Z commit.

    Provide at least one filter (item_ids, net_names, selected_only=True, box_mm, or box_uv) to avoid wiping the whole board.

    Args:
        net_names: List of net names to rip up (case-insensitive exact match, e.g. ['Dosing_2', '3V3']).
        selected_only: If True, delete only the currently selected tracks and vias in KiCad.
        layer: Optional layer filter for tracks (e.g. 'F.Cu' or 'B.Cu').
        box_uv: Optional [u0, v0, u1, v1] normalized [0..100] region to rip up tracks/vias inside.
        box_mm: Optional [x0, y0, x1, y1] absolute mm region (preferred over box_uv for surgical rip-up).
        require_both_endpoints: If True, delete a track only when BOTH endpoints lie inside the box (default False).
        include_tracks: Delete matching straight & arc tracks (default True).
        include_vias: Delete matching vias (default True).
        item_ids: Optional list of exact track/via UUIDs (from `get_tracks_and_vias`) to delete surgically.
    """
    id_set = {str(i).strip() for i in (item_ids or []) if str(i).strip()}
    if not selected_only and not net_names and not box_uv and not box_mm and not id_set:
        return json.dumps(
            {
                "status": "error",
                "error": "Safety check: pass item_ids, net_names, selected_only=True, box_mm, or box_uv to specify which tracks/vias to delete.",
            },
            separators=(",", ":"),
        )

    _, board = connect()
    net_set = {n.strip().lower() for n in (net_names or []) if n.strip()}
    layer_id = resolve_layer(board, layer) if layer.strip() else None

    rect_mm = None
    if box_mm and len(box_mm) == 4:
        rect_mm = (
            min(float(box_mm[0]), float(box_mm[2])),
            min(float(box_mm[1]), float(box_mm[3])),
            max(float(box_mm[0]), float(box_mm[2])),
            max(float(box_mm[1]), float(box_mm[3])),
        )
    elif box_uv and len(box_uv) == 4:
        x0, y0 = uv_to_mm(board, float(box_uv[0]), float(box_uv[1]))
        x1, y1 = uv_to_mm(board, float(box_uv[2]), float(box_uv[3]))
        rect_mm = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))

    def _in_rect(px: float, py: float) -> bool:
        if rect_mm is None:
            return True
        return rect_mm[0] <= px <= rect_mm[2] and rect_mm[1] <= py <= rect_mm[3]

    if selected_only:
        sel = board.get_selection()
        tracks = [x for x in sel if isinstance(x, (Track, ArcTrack))]
        vias = [x for x in sel if isinstance(x, Via)]
    else:
        tracks = list(board.get_tracks())
        vias = list(board.get_vias())

    to_delete: list[Any] = []
    del_tracks = 0
    del_vias = 0

    if include_tracks:
        for t in tracks:
            if id_set and _item_id_str(t) not in id_set:
                continue
            if net_set and (not t.net or t.net.name.lower() not in net_set):
                continue
            if layer_id is not None and t.layer != layer_id:
                continue
            if rect_mm is not None:
                sx, sy = to_mm(t.start.x), to_mm(t.start.y)
                ex, ey = to_mm(t.end.x), to_mm(t.end.y)
                hit = (_in_rect(sx, sy) and _in_rect(ex, ey)) if require_both_endpoints else (_in_rect(sx, sy) or _in_rect(ex, ey))
                if not hit:
                    continue
            to_delete.append(t)
            del_tracks += 1

    if include_vias:
        for v in vias:
            if id_set and _item_id_str(v) not in id_set:
                continue
            if net_set and (not v.net or v.net.name.lower() not in net_set):
                continue
            if rect_mm is not None:
                vx, vy = to_mm(v.position.x), to_mm(v.position.y)
                if not _in_rect(vx, vy):
                    continue
            to_delete.append(v)
            del_vias += 1

    if not to_delete:
        return json.dumps({"status": "no_op", "note": "No matching tracks or vias found to delete."}, separators=(",", ":"))

    with live_commit(board, f"KiCad Pilot: delete {del_tracks} tracks & {del_vias} vias"):
        board.remove_items(to_delete)

    return json.dumps(
        {
            "status": "ok",
            "tracks_deleted": del_tracks,
            "vias_deleted": del_vias,
            "undoable": True,
        },
        separators=(",", ":"),
    )


def pt_to_obb_dist(
    px: float, py: float, cx: float, cy: float, hx: float, hy: float, deg: float
) -> float:
    """Exact Euclidean distance from point (px, py) to rotated rectangle centered at (cx, cy) with half-extents (hx, hy)."""
    rad = math.radians(-deg)
    c, s = math.cos(rad), math.sin(rad)
    lx = (px - cx) * c + (py - cy) * s
    ly = -(px - cx) * s + (py - cy) * c
    dx = max(abs(lx) - hx, 0.0)
    dy = max(abs(ly) - hy, 0.0)
    return math.hypot(dx, dy)


# Refs whose package body always gets a pad-hull fallback courtyard when no CrtYd graphics are found.
VIA_BODY_REF_RE = re.compile(r"^(U|Y|X|L)\d", re.IGNORECASE)


def via_site_exclusion_reason(
    x: float,
    y: float,
    via_radius_mm: float,
    clearance_mm: float,
    smd_pads: list[tuple[Any, ...]] | None = None,
    courtyards: list[dict[str, Any]] | None = None,
    allow_under_parts: bool = False,
) -> str | None:
    """Shared no-via-in-pad / no-via-under-part test used by every via-placing tool.

    Args:
        x, y: Candidate via center (mm).
        via_radius_mm: Via copper radius (mm).
        clearance_mm: Extra copper clearance the via pad must keep from any SMD pad (mm).
        smd_pads: Tuples `(cx, cy, hx, hy, deg, label)` for EVERY SMD pad on the board (any net, incl. same net).
        courtyards: Dicts `{"ref": str, "bbox": [x0, y0, x1, y1]}` of footprint courtyards / body extents.
        allow_under_parts: If True, skip the courtyard test (via-in-pad is still rejected).

    Returns:
        None when the site is acceptable, else a short reason string such as
        `"via_in_pad:C19.2"` or `"under_part:U3"`.
    """
    reach = via_radius_mm + clearance_mm
    for pad in smd_pads or ():
        cx, cy, hx, hy, deg = float(pad[0]), float(pad[1]), float(pad[2]), float(pad[3]), float(pad[4])
        lim = max(hx, hy) * 1.4143 + reach
        if abs(x - cx) > lim or abs(y - cy) > lim:
            continue
        if pt_to_obb_dist(x, y, cx, cy, hx, hy, deg) < reach:
            label = pad[5] if len(pad) > 5 else f"{cx:.2f},{cy:.2f}"
            return f"via_in_pad:{label}"
    if not allow_under_parts:
        for cy_rec in courtyards or ():
            bb = cy_rec.get("bbox") or ()
            if len(bb) != 4:
                continue
            x0, y0, x1, y1 = (float(v) for v in bb)
            # Via copper must not intrude into the courtyard (center inside bbox inflated by the via radius)
            if (x0 - via_radius_mm) < x < (x1 + via_radius_mm) and (y0 - via_radius_mm) < y < (y1 + via_radius_mm):
                return f"under_part:{cy_rec.get('ref', '?')}"
    return None


def seg_to_obb_dist(
    sx: float, sy: float, ex: float, ey: float,
    cx: float, cy: float, hx: float, hy: float, deg: float,
) -> float:
    """Exact Euclidean distance from segment (sx,sy)->(ex,ey) to rotated rectangle centered at (cx,cy)."""
    rad = math.radians(-deg)
    c, s = math.cos(rad), math.sin(rad)
    ax = (sx - cx) * c + (sy - cy) * s
    ay = -(sx - cx) * s + (sy - cy) * c
    bx = (ex - cx) * c + (ey - cy) * s
    by = -(ex - cx) * s + (ey - cy) * c
    if (-hx <= ax <= hx and -hy <= ay <= hy) or (-hx <= bx <= hx and -hy <= by <= hy):
        return 0.0

    def _pt_seg(px: float, py: float, x0: float, y0: float, x1: float, y1: float) -> float:
        vx, vy = x1 - x0, y1 - y0
        l2 = vx * vx + vy * vy
        if l2 <= 1e-12:
            return math.hypot(px - x0, py - y0)
        t = max(0.0, min(1.0, ((px - x0) * vx + (py - y0) * vy) / l2))
        return math.hypot(px - (x0 + t * vx), py - (y0 + t * vy))

    def _ccw(p, q, r):
        return (r[1] - p[1]) * (q[0] - p[0]) > (q[1] - p[1]) * (r[0] - p[0])

    def _ss(a0, a1, b0, b1) -> float:
        if (_ccw(a0, b0, b1) != _ccw(a1, b0, b1)) and (_ccw(a0, a1, b0) != _ccw(a0, a1, b1)):
            return 0.0
        return min(
            _pt_seg(a0[0], a0[1], b0[0], b0[1], b1[0], b1[1]),
            _pt_seg(a1[0], a1[1], b0[0], b0[1], b1[0], b1[1]),
            _pt_seg(b0[0], b0[1], a0[0], a0[1], a1[0], a1[1]),
            _pt_seg(b1[0], b1[1], a0[0], a0[1], a1[0], a1[1]),
        )

    b_edges = (
        ((-hx, -hy), (hx, -hy)),
        ((hx, -hy), (hx, hy)),
        ((hx, hy), (-hx, hy)),
        ((-hx, hy), (-hx, -hy)),
    )
    return min(_ss((ax, ay), (bx, by), e0, e1) for e0, e1 in b_edges)


def _seg_seg_dist_and_closest(
    a0: tuple[float, float],
    a1: tuple[float, float],
    b0: tuple[float, float],
    b1: tuple[float, float],
) -> tuple[float, float, float]:
    """Return (distance_mm, closest_b_x_mm, closest_b_y_mm) between segments a0->a1 and b0->b1."""
    ax, ay = a1[0] - a0[0], a1[1] - a0[1]
    bx, by = b1[0] - b0[0], b1[1] - b0[1]
    denom = ax * by - ay * bx
    if abs(denom) > 1e-12:
        dx, dy = b0[0] - a0[0], b0[1] - a0[1]
        t = (dx * by - dy * bx) / denom
        u = (dx * ay - dy * ax) / denom
        if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
            return (0.0, b0[0] + u * bx, b0[1] + u * by)
    # Non-intersecting: minimum distance occurs at one of the 4 endpoint-to-segment pairs
    d1, ox1, oy1 = _pt_seg_closest(a0[0], a0[1], b0[0], b0[1], b1[0], b1[1])
    d2, ox2, oy2 = _pt_seg_closest(a1[0], a1[1], b0[0], b0[1], b1[0], b1[1])
    d3, _, _ = _pt_seg_closest(b0[0], b0[1], a0[0], a0[1], a1[0], a1[1])
    d4, _, _ = _pt_seg_closest(b1[0], b1[1], a0[0], a0[1], a1[0], a1[1])
    candidates = [
        (d1, ox1, oy1),
        (d2, ox2, oy2),
        (d3, b0[0], b0[1]),
        (d4, b1[0], b1[1]),
    ]
    return min(candidates, key=lambda item: item[0])


def route_segments_batch(
    routes: list[dict[str, Any]],
    vias: list[dict[str, Any]] | None = None,
    check_collisions: bool = True,
    clearance_mm: float | None = None,
    abort_on_collision: bool = True,
    refill_zones: bool = False,
) -> str:
    """Atomically route multiple traces (across nets/layers) and optional vias in ONE single KiCad IPC commit.

    Replaces 5-20 separate `route_net_segments` + `add_vias` + `refill_zones` calls with 1 fast atomic commit
    (1 board snapshot instead of N).

    Args:
        routes: List of route dicts, each with:
            - `net_name` (str): Target net name (supports `/` or `{slash}`).
            - `waypoints_mm` (list[[x, y]]): Ordered polyline points (>= 2 points).
            - `layer` (str, optional): Copper layer (default `'F.Cu'`).
            - `width_mm` (float, optional): Track width in mm (default `0.25`).
        vias: Optional list of via dicts, each with:
            - `net_name` (str): Target net name.
            - `positions_mm` (list[[x, y]]): Via coordinates.
            - `diameter_mm` (float, optional): Outer diameter in mm (default `0.6`).
            - `drill_mm` (float, optional): Drill diameter in mm (default `0.3`).
        check_collisions: Verify every segment & via against foreign copper on live board (default True).
        clearance_mm: Optional minimum clearance in mm; per-net-pair net class and `.kicad_dru` clearances still apply.
        abort_on_collision: If True (default), refuse the entire batch if any collision is found.
        refill_zones: If True, refill copper pours after committing.
    """
    from tools.autoroute import _pt_seg_dist, _seg_seg_clearance_ok
    from tools.design_rules import load_project_rules_dict, net_pair_clearance_mm, resolve_net_rule
    from tools.ipc_client import normalize_net_name

    if not routes and not vias:
        return json.dumps({"status": "error", "error": "Provide at least one route in `routes` or via in `vias`."}, separators=(",", ":"))

    _, board = connect()
    full_proj_rules = load_project_rules_dict(board)
    proj_rules = full_proj_rules.get("rules", {})
    eff_clr = float(clearance_mm) if clearance_mm is not None else max(float(proj_rules.get("min_clearance_mm", 0.2)), 0.15)
    eff_hole_clr = max(float(proj_rules.get("min_hole_clearance_mm", 0.25)), eff_clr)
    pair_clr: dict[tuple[str, str], float] = {}

    def _clr(na: str, nb: str) -> float:
        """Per-pair clearance (net classes + .kicad_dru rules); an explicit `clearance_mm` still acts as a minimum."""
        key = (na, nb) if na <= nb else (nb, na)
        if key not in pair_clr:
            pair_clr[key] = max(float(clearance_mm or 0.0), net_pair_clearance_mm(full_proj_rules, na, nb))
        return pair_clr[key]

    # Pre-resolve all nets & build track/via items with (route_idx, seg_idx) tracking
    created_tracks: list[tuple[Track, str, str, int, str, float, float, float, float, float, int, int]] = []
    created_vias: list[tuple[Via, str, str, float, float, float, float, int, int]] = []
    errors: list[str] = []

    for r_idx, r in enumerate(routes or []):
        net_name = str(r.get("net_name", "")).strip()
        wpts = r.get("waypoints_mm") or []
        layer = str(r.get("layer") or "F.Cu")
        if len(wpts) < 2:
            errors.append(f"route[{r_idx}]: needs >= 2 waypoints")
            continue
        net = resolve_net(board, net_name)
        if net is None:
            errors.append(f"route[{r_idx}]: Net '{net_name}' not found on board.")
            continue
        raw_w = r.get("width_mm")
        if raw_w is not None and float(raw_w) > 0:
            width_mm = float(raw_w)
        else:
            # Inherit declared KiCad NetClass width automatically for consistent widths!
            width_mm = max(float(resolve_net_rule(full_proj_rules, net.name).get("track_width_mm", 0.25)), 0.15)
        layer_id = resolve_layer(board, layer)
        w = from_mm(width_mm)
        hw = width_mm * 0.5
        nk = normalize_net_name(net.name)
        for s_idx, (p0, p1) in enumerate(zip(wpts[:-1], wpts[1:])):
            sx, sy, ex, ey = float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1])
            tr = Track()
            tr.net = net
            tr.layer = layer_id
            tr.width = w
            tr.start = Vector2.from_xy_mm(sx, sy)
            tr.end = Vector2.from_xy_mm(ex, ey)
            created_tracks.append((tr, nk, net.name, int(layer_id), layer, sx, sy, ex, ey, hw, r_idx, s_idx))

    for vb_idx, vb in enumerate(vias or []):
        net_name = str(vb.get("net_name", "")).strip()
        pts = vb.get("positions_mm")
        if not pts:
            if "x_mm" in vb and "y_mm" in vb:
                pts = [[vb["x_mm"], vb["y_mm"]]]
            elif "pos_mm" in vb and len(vb["pos_mm"]) == 2:
                pts = [vb["pos_mm"]]
            else:
                errors.append(f"vias[{vb_idx}]: provide `positions_mm: [[x, y], ...]` or `x_mm`/`y_mm`.")
                continue
        dia = float(vb.get("diameter_mm") or 0.6)
        drill = float(vb.get("drill_mm") or 0.3)
        net = resolve_net(board, net_name)
        if net is None:
            errors.append(f"vias[{vb_idx}]: Net '{net_name}' not found on board.")
            continue
        nk = normalize_net_name(net.name)
        for p_idx, pt in enumerate(pts):
            vx, vy = float(pt[0]), float(pt[1])
            v = Via()
            v.type = ViaType.VT_THROUGH
            v.position = Vector2.from_xy_mm(vx, vy)
            v.diameter = from_mm(dia)
            v.drill_diameter = from_mm(drill)
            v.net = net
            created_vias.append((v, nk, net.name, vx, vy, dia * 0.5, drill * 0.5, vb_idx, p_idx))

    if errors:
        return json.dumps({"status": "error", "errors": errors}, separators=(",", ":"))

    collisions: list[dict[str, Any]] = []
    if check_collisions:
        # Gather existing board copper once for the entire batch
        def _board_layer_name(lid: int) -> str:
            try:
                return board.get_layer_name(lid)
            except Exception:
                return str(lid)

        ex_tracks = [
            (
                normalize_net_name(t.net.name) if t.net and t.net.name else "",
                t.net.name if t.net and t.net.name else "",
                int(t.layer),
                _board_layer_name(int(t.layer)),
                to_mm(t.start.x),
                to_mm(t.start.y),
                to_mm(t.end.x),
                to_mm(t.end.y),
                to_mm(t.width) * 0.5,
            )
            for t in board.get_tracks()
            if isinstance(t, Track)
        ]
        ex_vias = [
            (
                normalize_net_name(v.net.name) if v.net and v.net.name else "",
                v.net.name if v.net and v.net.name else "",
                to_mm(v.position.x),
                to_mm(v.position.y),
                to_mm(v.diameter) * 0.5,
            )
            for v in board.get_vias()
        ]
        ex_pads: list[tuple[str, str, str, str, int | None, float, float, float, float, float, float, bool]] = []
        for fp in board.get_footprints():
            if not fp.definition:
                continue
            fref = fp.reference_field.text.value if fp.reference_field else ""
            fp_lyr = int(fp.layer)
            fp_deg = float(fp.orientation.degrees) if hasattr(fp.orientation, "degrees") else float(fp.orientation)
            for p in fp.definition.pads:
                pn_raw = p.net.name if p.net and p.net.name else ""
                pn = normalize_net_name(pn_raw) if pn_raw else ""
                ptype = getattr(getattr(p, "_proto", None), "type", None)
                is_pth = ptype in (_PbPadType.PT_PTH, _PbPadType.PT_NPTH)
                is_npth = ptype == _PbPadType.PT_NPTH
                px, py = to_mm(p.position.x), to_mm(p.position.y)
                try:
                    sz = p.padstack.copper_layers[0].size
                    hx, hy = to_mm(sz.x) * 0.5, to_mm(sz.y) * 0.5
                except Exception:
                    hx, hy = 0.4, 0.4
                dr = 0.0
                try:
                    dsz = p.padstack.drill.diameter
                    dr = max(to_mm(dsz.x), to_mm(dsz.y)) * 0.5
                except Exception:
                    pass
                p_ori = getattr(p, "orientation", None)
                p_deg = float(p_ori.degrees) if (p_ori is not None and hasattr(p_ori, "degrees")) else fp_deg
                ex_pads.append((pn, pn_raw, fref, str(p.number), None if is_pth else fp_lyr, px, py, max(hx, dr), max(hy, dr), dr, p_deg, is_npth))

        for t_idx, (_tr, nk, raw_net, lid, lname, sx, sy, ex, ey, hw, r_idx, s_idx) in enumerate(created_tracks):
            mx, my = 0.5 * (sx + ex), 0.5 * (sy + ey)
            for tn, tn_raw, tlid, _tlname, tsx, tsy, tex, tey, thw in ex_tracks:
                if tlid == lid and tn != nk:
                    req = _clr(nk, tn)
                    if not _seg_seg_clearance_ok((sx, sy), (ex, ey), (tsx, tsy), (tex, tey), hw + thw + req):
                        dist_c, ox, oy = _seg_seg_dist_and_closest((sx, sy), (ex, ey), (tsx, tsy), (tex, tey))
                        gap = dist_c - (hw + thw)
                        collisions.append(
                            {
                                "kind": "track_vs_track",
                                "route_seg": t_idx,
                                "route_idx": r_idx,
                                "seg_idx": s_idx,
                                "net": nk,
                                "net_name": raw_net,
                                "layer": lname,
                                "blocker_net": tn,
                                "obstacle_type": "track",
                                "obstacle_net": tn_raw,
                                "obstacle_ref": None,
                                "obstacle_xy_mm": [round(ox, 3), round(oy, 3)],
                                "gap_mm": round(gap, 4),
                                "required_clearance_mm": round(req, 4),
                                "clearance_deficit_mm": round(req - gap, 4),
                            }
                        )
                        break
            for vn, vn_raw, ovx, ovy, ovr in ex_vias:
                if vn != nk:
                    req = _clr(nk, vn)
                    gap = _pt_seg_dist(ovx, ovy, sx, sy, ex, ey) - (hw + ovr)
                    if gap < req:
                        collisions.append(
                            {
                                "kind": "track_vs_via",
                                "route_seg": t_idx,
                                "route_idx": r_idx,
                                "seg_idx": s_idx,
                                "net": nk,
                                "net_name": raw_net,
                                "layer": lname,
                                "blocker_net": vn,
                                "obstacle_type": "via",
                                "obstacle_net": vn_raw,
                                "obstacle_ref": None,
                                "obstacle_xy_mm": [round(ovx, 3), round(ovy, 3)],
                                "gap_mm": round(gap, 4),
                                "required_clearance_mm": round(req, 4),
                                "clearance_deficit_mm": round(req - gap, 4),
                            }
                        )
                        break
            for pn, pn_raw, fref, pnum, plid, px, py, hx, hy, dr, p_deg, is_npth in ex_pads:
                if plid is not None and plid != lid:
                    continue
                if is_npth:
                    gap = _pt_seg_dist(px, py, sx, sy, ex, ey) - (hw + dr)
                    if gap < eff_hole_clr:
                        collisions.append(
                            {
                                "kind": "track_vs_npth",
                                "route_seg": t_idx,
                                "route_idx": r_idx,
                                "seg_idx": s_idx,
                                "net": nk,
                                "net_name": raw_net,
                                "layer": lname,
                                "blocker": f"{fref}.{pnum}",
                                "obstacle_type": "npth",
                                "obstacle_net": "",
                                "obstacle_ref": f"{fref}.{pnum}",
                                "obstacle_xy_mm": [round(px, 3), round(py, 3)],
                                "gap_mm": round(gap, 4),
                                "required_clearance_mm": round(eff_hole_clr, 4),
                                "clearance_deficit_mm": round(eff_hole_clr - gap, 4),
                            }
                        )
                        break
                elif pn != nk:
                    req = _clr(nk, pn)
                    gap = seg_to_obb_dist(sx, sy, ex, ey, px, py, hx, hy, p_deg) - hw
                    if gap < req:
                        _, ox, oy = _pt_obb_closest(mx, my, px, py, hx, hy, p_deg)
                        collisions.append(
                            {
                                "kind": "track_vs_pad",
                                "route_seg": t_idx,
                                "route_idx": r_idx,
                                "seg_idx": s_idx,
                                "net": nk,
                                "net_name": raw_net,
                                "layer": lname,
                                "blocker": f"{fref}.{pnum}[{pn}]",
                                "obstacle_type": "pad",
                                "obstacle_net": pn_raw,
                                "obstacle_ref": f"{fref}.{pnum}",
                                "obstacle_xy_mm": [round(ox, 3), round(oy, 3)],
                                "gap_mm": round(gap, 4),
                                "required_clearance_mm": round(req, 4),
                                "clearance_deficit_mm": round(req - gap, 4),
                            }
                        )
                        break

            # Intra-batch cross-net track-vs-track and track-vs-via collision checks!
            for o_idx in range(t_idx + 1, len(created_tracks)):
                _otr, onk, onk_raw, olid, _olname, osx, osy, oex, oey, ohw, or_idx, os_idx = created_tracks[o_idx]
                if olid == lid and onk != nk:
                    req = _clr(nk, onk)
                    if not _seg_seg_clearance_ok((sx, sy), (ex, ey), (osx, osy), (oex, oey), hw + ohw + req):
                        dist_c, ox, oy = _seg_seg_dist_and_closest((sx, sy), (ex, ey), (osx, osy), (oex, oey))
                        gap = dist_c - (hw + ohw)
                        collisions.append(
                            {
                                "kind": "intra_batch_track_vs_track",
                                "route_seg": t_idx,
                                "other_seg": o_idx,
                                "route_idx": r_idx,
                                "seg_idx": s_idx,
                                "other_route_idx": or_idx,
                                "other_seg_idx": os_idx,
                                "net": nk,
                                "net_name": raw_net,
                                "layer": lname,
                                "blocker_net": onk,
                                "obstacle_type": "track",
                                "obstacle_net": onk_raw,
                                "obstacle_ref": None,
                                "obstacle_xy_mm": [round(ox, 3), round(oy, 3)],
                                "gap_mm": round(gap, 4),
                                "required_clearance_mm": round(req, 4),
                                "clearance_deficit_mm": round(req - gap, 4),
                            }
                        )
                        break
            for v_idx2, (_ov, onk, onk_raw, ovx, ovy, ovr, _ovdr, _ovb, _ovp) in enumerate(created_vias):
                if onk != nk:
                    req = _clr(nk, onk)
                    gap = _pt_seg_dist(ovx, ovy, sx, sy, ex, ey) - (hw + ovr)
                    if gap < req:
                        collisions.append(
                            {
                                "kind": "intra_batch_track_vs_via",
                                "route_seg": t_idx,
                                "via": v_idx2,
                                "route_idx": r_idx,
                                "seg_idx": s_idx,
                                "net": nk,
                                "net_name": raw_net,
                                "layer": lname,
                                "blocker_net": onk,
                                "obstacle_type": "via",
                                "obstacle_net": onk_raw,
                                "obstacle_ref": None,
                                "obstacle_xy_mm": [round(ovx, 3), round(ovy, 3)],
                                "gap_mm": round(gap, 4),
                                "required_clearance_mm": round(req, 4),
                                "clearance_deficit_mm": round(req - gap, 4),
                            }
                        )
                        break

        for v_idx, (_v, nk, raw_net, vx, vy, vr, vdr, vb_idx, vp_idx) in enumerate(created_vias):
            for v_idx2 in range(v_idx + 1, len(created_vias)):
                _ov, onk, onk_raw, ovx, ovy, ovr, _ovdr, _ovb, _ovp = created_vias[v_idx2]
                if onk != nk:
                    req = _clr(nk, onk)
                    gap = math.hypot(vx - ovx, vy - ovy) - (vr + ovr)
                    if gap < req:
                        collisions.append(
                            {
                                "kind": "intra_batch_via_vs_via",
                                "via": v_idx,
                                "other_via": v_idx2,
                                "via_idx": vb_idx,
                                "pos_idx": vp_idx,
                                "net": nk,
                                "net_name": raw_net,
                                "layer": "all",
                                "blocker_net": onk,
                                "obstacle_type": "via",
                                "obstacle_net": onk_raw,
                                "obstacle_ref": None,
                                "obstacle_xy_mm": [round(ovx, 3), round(ovy, 3)],
                                "gap_mm": round(gap, 4),
                                "required_clearance_mm": round(req, 4),
                                "clearance_deficit_mm": round(req - gap, 4),
                            }
                        )
                        break
            for tn, tn_raw, _tlid, tlname, tsx, tsy, tex, tey, thw in ex_tracks:
                if tn != nk:
                    req = _clr(nk, tn)
                    d_c, ox, oy = _pt_seg_closest(vx, vy, tsx, tsy, tex, tey)
                    gap = d_c - (vr + thw)
                    if gap < req:
                        collisions.append(
                            {
                                "kind": "via_vs_track",
                                "via": v_idx,
                                "via_idx": vb_idx,
                                "pos_idx": vp_idx,
                                "net": nk,
                                "net_name": raw_net,
                                "layer": tlname,
                                "blocker_net": tn,
                                "obstacle_type": "track",
                                "obstacle_net": tn_raw,
                                "obstacle_ref": None,
                                "obstacle_xy_mm": [round(ox, 3), round(oy, 3)],
                                "gap_mm": round(gap, 4),
                                "required_clearance_mm": round(req, 4),
                                "clearance_deficit_mm": round(req - gap, 4),
                            }
                        )
                        break
            for vn, vn_raw, ovx, ovy, ovr in ex_vias:
                if vn != nk:
                    req = _clr(nk, vn)
                    gap = math.hypot(vx - ovx, vy - ovy) - (vr + ovr)
                    if gap < req:
                        collisions.append(
                            {
                                "kind": "via_vs_via",
                                "via": v_idx,
                                "via_idx": vb_idx,
                                "pos_idx": vp_idx,
                                "net": nk,
                                "net_name": raw_net,
                                "layer": "all",
                                "blocker_net": vn,
                                "obstacle_type": "via",
                                "obstacle_net": vn_raw,
                                "obstacle_ref": None,
                                "obstacle_xy_mm": [round(ovx, 3), round(ovy, 3)],
                                "gap_mm": round(gap, 4),
                                "required_clearance_mm": round(req, 4),
                                "clearance_deficit_mm": round(req - gap, 4),
                            }
                        )
                        break
            for pn, pn_raw, fref, pnum, _plid, px, py, hx, hy, dr, p_deg, is_npth in ex_pads:
                if is_npth:
                    gap = math.hypot(vx - px, vy - py) - (vr + dr)
                    if gap < eff_hole_clr:
                        collisions.append(
                            {
                                "kind": "via_vs_npth",
                                "via": v_idx,
                                "via_idx": vb_idx,
                                "pos_idx": vp_idx,
                                "net": nk,
                                "net_name": raw_net,
                                "layer": "all",
                                "blocker": f"{fref}.{pnum}",
                                "obstacle_type": "npth",
                                "obstacle_net": "",
                                "obstacle_ref": f"{fref}.{pnum}",
                                "obstacle_xy_mm": [round(px, 3), round(py, 3)],
                                "gap_mm": round(gap, 4),
                                "required_clearance_mm": round(eff_hole_clr, 4),
                                "clearance_deficit_mm": round(eff_hole_clr - gap, 4),
                            }
                        )
                        break
                elif pn != nk:
                    req = _clr(nk, pn)
                    d_c, ox, oy = _pt_obb_closest(vx, vy, px, py, hx, hy, p_deg)
                    gap = d_c - vr
                    if gap < req:
                        collisions.append(
                            {
                                "kind": "via_vs_pad",
                                "via": v_idx,
                                "via_idx": vb_idx,
                                "pos_idx": vp_idx,
                                "net": nk,
                                "net_name": raw_net,
                                "layer": "all",
                                "blocker": f"{fref}.{pnum}[{pn}]",
                                "obstacle_type": "pad",
                                "obstacle_net": pn_raw,
                                "obstacle_ref": f"{fref}.{pnum}",
                                "obstacle_xy_mm": [round(ox, 3), round(oy, 3)],
                                "gap_mm": round(gap, 4),
                                "required_clearance_mm": round(req, 4),
                                "clearance_deficit_mm": round(req - gap, 4),
                            }
                        )
                        break

    if collisions and abort_on_collision:
        return json.dumps(
            {
                "status": "error",
                "error": f"Aborted batch: {len(collisions)} copper collision(s) detected. Live board was NOT modified.",
                "collisions": collisions[:15],
            },
            separators=(",", ":"),
        )

    items = [t[0] for t in created_tracks] + [v[0] for v in created_vias]
    with live_commit(board, f"KiCad Pilot: batch route {len(created_tracks)} seg(s) + {len(created_vias)} via(s)"):
        board.create_items(items)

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
            "segments_created": len(created_tracks),
            "vias_created": len(created_vias),
            "zones_refilled": zones_refilled,
            "collisions_ignored": len(collisions),
            "undoable": True,
        },
        separators=(",", ":"),
    )


ROUTING_AND_RULES_TOOLS = [
    get_net_classes,
    set_net_class,
    set_net_classes,
    get_tracks_and_vias,
    resize_net_tracks_and_vias,
    route_net_segments,
    route_segments_batch,
    add_vias,
    push_tracks_and_vias,
    delete_tracks_and_vias,
    measure_net_length,
    check_diff_pair_skew,
    apply_teardrops,
    round_tracks,
]
