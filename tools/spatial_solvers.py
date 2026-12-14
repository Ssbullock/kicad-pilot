"""TSCircuit-Inspired Capacity-Mesh Congestion Map, 4-Rotation Cluster Packer & Trace Simplifier.

- `check_routing_congestion`: Subdivides the board into an adaptive capacity grid, estimates local
  ratsnest crossing demand + track/via copper occupancy vs. physical routing channel capacity, and
  pinpoints hot congestion cells before routing (`CapacityMeshSolver` pattern).
- `pack_cluster`: Inflated-AABB 4-rotation (0/90/180/270 deg) sequential packer (`calculate-packing`
  pattern) that packs passives/decouplers/subcircuit parts tightly around an anchor minimizing shared-net
  pad distances with zero overlap.
- `simplify_traces`: Post-route cleanup solver (`AutoroutingPipelineSolver11_Simplification` pattern)
  that merges collinear segments and removes micro-jogs (`< min_jog_mm`) cleanly via KiCad IPC!
"""

from __future__ import annotations

import json
import math
from typing import Any

from kipy.board_types import Track, ZoneType
from kipy.geometry import Angle, Vector2
from kipy.util.units import from_mm, to_mm

from tools.design_rules import load_project_rules_dict
from tools.ipc_client import connect, fp_by_ref, get_board_bounds_mm, live_commit, mm_to_uv


def check_routing_congestion(grid_cols: int = 8, grid_rows: int = 6) -> str:
    """Estimate routing congestion hotspots across a board capacity mesh (TSCircuit CapacityMeshSolver pattern).

    Computes per-cell track occupancy, via density, pad blockage, and estimated channel utilization (%)
    under the project's live clearance + track-width rules.
    """
    _, board = connect()
    proj_rules = load_project_rules_dict(board)
    pitch = float(proj_rules["rules"]["min_track_width_mm"]) + float(proj_rules["rules"]["min_clearance_mm"])
    bx0, by0, bx1, by1 = get_board_bounds_mm(board)
    bw = max(1.0, bx1 - bx0)
    bh = max(1.0, by1 - by0)
    cw = bw / max(1, grid_cols)
    ch = bh / max(1, grid_rows)

    cells = [
        {"col": c, "row": r, "tracks": 0, "vias": 0, "pads": 0, "track_len_mm": 0.0}
        for r in range(grid_rows)
        for c in range(grid_cols)
    ]

    def _cell_idx(x: float, y: float) -> int | None:
        c = int((x - bx0) / cw)
        r = int((y - by0) / ch)
        if 0 <= c < grid_cols and 0 <= r < grid_rows:
            return r * grid_cols + c
        return None

    for tr in board.get_tracks():
        if not isinstance(tr, Track):
            continue
        sx, sy = to_mm(tr.start.x), to_mm(tr.start.y)
        ex, ey = to_mm(tr.end.x), to_mm(tr.end.y)
        seg_len = math.hypot(ex - sx, ey - sy)
        mx, my = (sx + ex) / 2.0, (sy + ey) / 2.0
        idx = _cell_idx(mx, my)
        if idx is not None:
            cells[idx]["tracks"] += 1
            cells[idx]["track_len_mm"] += seg_len

    for v in board.get_vias():
        idx = _cell_idx(to_mm(v.position.x), to_mm(v.position.y))
        if idx is not None:
            cells[idx]["vias"] += 1

    for fp in board.get_footprints():
        if not fp.definition:
            continue
        for p in fp.definition.pads:
            idx = _cell_idx(to_mm(p.position.x), to_mm(p.position.y))
            if idx is not None:
                cells[idx]["pads"] += 1

    # Realistic 2-layer usable routing channel length per cell (accounting for clearance, pads & 45-deg turns)
    usable_tracks_across = (min(cw, ch) / max(pitch, 0.3)) * 0.55
    layer_cap_mm = max(20.0, 2.0 * usable_tracks_across * max(cw, ch))
    all_cells = []
    for cell in cells:
        demand_mm = cell["track_len_mm"] + cell["vias"] * 3.5 + cell["pads"] * 2.5
        util_pct = round(min(200.0, (demand_mm / layer_cap_mm) * 100.0), 1)
        cx = bx0 + (cell["col"] + 0.5) * cw
        cy = by0 + (cell["row"] + 0.5) * ch
        u, v = mm_to_uv(board, cx, cy)
        all_cells.append(
            {
                "cell": [cell["col"], cell["row"]],
                "center_mm": [round(cx, 2), round(cy, 2)],
                "uv": [u, v],
                "utilization_pct": util_pct,
                "tracks": cell["tracks"],
                "vias": cell["vias"],
                "pads": cell["pads"],
            }
        )

    all_cells.sort(key=lambda h: h["utilization_pct"], reverse=True)
    hotspots = [c for c in all_cells if c["utilization_pct"] >= 15.0][:10] or all_cells[:5]
    max_util = all_cells[0]["utilization_pct"] if all_cells else 0.0
    verdict = "FAIL" if max_util >= 90.0 else "PASS"
    return json.dumps(
        {
            "verdict": verdict,
            "grid": f"{grid_cols}x{grid_rows}",
            "cell_size_mm": [round(cw, 2), round(ch, 2)],
            "rule_pitch_mm": round(pitch, 3),
            "peak_utilization_pct": max_util,
            "hotspots": hotspots[:10],
        },
        separators=(",", ":"),
    )


def _fp_bbox_mm(board, fp) -> tuple[float, float, float, float]:
    """Return exact (x0, y0, x1, y1) bounding box in mm via board.get_item_bounding_box(fp)."""
    try:
        bb = board.get_item_bounding_box(fp)
        if bb is not None and to_mm(bb.size.x) > 0.2 and to_mm(bb.size.y) > 0.2:
            x0, y0 = to_mm(bb.pos.x), to_mm(bb.pos.y)
            return (x0, y0, x0 + to_mm(bb.size.x), y0 + to_mm(bb.size.y))
    except Exception:
        pass
    # Fallback: pad extents + margin
    if fp.definition and fp.definition.pads:
        xs = [to_mm(p.position.x) for p in fp.definition.pads]
        ys = [to_mm(p.position.y) for p in fp.definition.pads]
        return (min(xs) - 0.6, min(ys) - 0.6, max(xs) + 0.6, max(ys) + 0.6)
    cx, cy = to_mm(fp.position.x), to_mm(fp.position.y)
    return (cx - 1.1, cy - 0.7, cx + 1.1, cy + 0.7)


def _fp_dims_mm(board, fp) -> tuple[float, float]:
    x0, y0, x1, y1 = _fp_bbox_mm(board, fp)
    return (max(0.4, x1 - x0), max(0.4, y1 - y0))


def pack_cluster(
    anchor_ref: str,
    target_refs: list[str],
    gap_mm: float = 0.6,
    try_rotations: bool = True,
    optimize_rotation: bool = True,
    defer_test_points: bool = True,
) -> str:
    """Pack a cluster of passives/support parts tightly around `anchor_ref` with 4-rotation net-proximity optimization.

    Inspired by TSCircuit `calculate-packing`: sorts target parts largest-to-smallest, probes candidate
    positions around the inflated AABB boundary of already-packed components, tests 0/90/180/270 deg
    rotations, avoids all existing board footprints with `gap_mm`, and minimizes distance to connected nets!

    Args:
        anchor_ref: Anchor footprint to pack around (e.g. 'U3').
        target_refs: Footprints to pack.
        gap_mm: Courtyard gap between packed parts (default 0.6 mm).
        try_rotations: Test 0/90/180/270 deg per part while packing (default True).
        optimize_rotation: After packing, run `optimize_orientations` (rotations + pull-up pair swaps) on the
            packed parts and include its summary (default True).
        defer_test_points: Skip TP* refs (reported as `deferred_test_points`; place after routing with
            `place_test_points`) (default True).
    """
    if not target_refs:
        return json.dumps({"status": "error", "error": "Provide at least one reference in target_refs."})

    _, board = connect()
    by_ref = fp_by_ref(board)
    if anchor_ref not in by_ref:
        return json.dumps({"status": "error", "error": f"Anchor '{anchor_ref}' not found on board."})

    from tools.placement import _is_test_point_ref

    anchor_fp = by_ref[anchor_ref]
    target_set = {r for r in target_refs if r in by_ref and r != anchor_ref}
    deferred_tps: list[str] = []
    if defer_test_points:
        deferred_tps = sorted(r for r in target_set if _is_test_point_ref(r))
        target_set -= set(deferred_tps)
    tp_hint = (
        "Test points deferred: route first, then call place_test_points() to put them in open space with a short stub."
    ) if deferred_tps else None
    if not target_set:
        if deferred_tps:
            return json.dumps({"status": "ok", "anchor": anchor_ref, "packed_count": 0, "placed": [],
                               "deferred_test_points": deferred_tps, "deferred_hint": tp_hint})
        return json.dumps({"status": "error", "error": "No valid target_refs found on board."})

    anchor_layer = anchor_fp.layer
    # Existing same-side static obstacles (excluding parts we're packing right now)
    occupied: list[tuple[float, float, float, float]] = []
    anchor_pads_by_net: dict[str, list[tuple[float, float]]] = {}

    for ref, fp in by_ref.items():
        if ref in target_set:
            continue
        if fp.layer == anchor_layer:
            occupied.append(_fp_bbox_mm(board, fp))
        if ref == anchor_ref and fp.definition:
            for p in fp.definition.pads:
                n = p.net.name if p.net and p.net.name else ""
                if n and "gnd" not in n.lower():
                    anchor_pads_by_net.setdefault(n, []).append((to_mm(p.position.x), to_mm(p.position.y)))

    # Gather rule-area keepout zones (e.g. RF antenna keepouts on anchor_layer or all layers)
    # so packed parts never land inside them
    keepout_boxes: list[tuple[float, float, float, float]] = []
    for z in board.get_zones():
        is_ko = (
            getattr(z, "type", None) == ZoneType.ZT_RULE_AREA
            or (callable(getattr(z, "is_rule_area", None)) and z.is_rule_area())
        )
        if not is_ko:
            continue
        z_layers = list(getattr(z, "layers", []) or [])
        if z_layers and anchor_layer not in z_layers:
            continue
        try:
            zbb = board.get_item_bounding_box(z)
            if zbb and to_mm(zbb.size.x) > 0.2 and to_mm(zbb.size.y) > 0.2:
                zx0, zy0 = to_mm(zbb.pos.x), to_mm(zbb.pos.y)
                keepout_boxes.append((zx0, zy0, zx0 + to_mm(zbb.size.x), zy0 + to_mm(zbb.size.y)))
        except Exception:
            pass

    # Detect tall THT anchors (connectors, inductors, electrolytics, DC-DC SIPs) to enforce DFA clearance >= 1.5 mm
    def _is_tall_tht(fp_obj) -> bool:
        if not fp_obj or not fp_obj.definition:
            return False
        ref_s = fp_obj.reference_field.text.value.strip() if fp_obj.reference_field and fp_obj.reference_field.text else ""
        fp_n = str(fp_obj.definition.id.name).lower() if fp_obj.definition.id else ""
        has_tht = any("TH" in str(getattr(p, "pad_type", "")).upper() and "NPTH" not in str(getattr(p, "pad_type", "")).upper() for p in fp_obj.definition.pads)
        if has_tht and (ref_s[:1].upper() in ("J", "P", "L") or ref_s.upper().startswith("PS")):
            return True
        if any(k in fp_n for k in ("cp_elec", "radial", "barrel", "pj-", "srr1260", "terminalblock", "bnc")):
            return True
        return False

    anchor_is_tall = _is_tall_tht(anchor_fp)
    tall_boxes: list[tuple[float, float, float, float]] = []
    for ref, fp in by_ref.items():
        if ref not in target_set and fp.layer == anchor_layer and _is_tall_tht(fp):
            tall_boxes.append(_fp_bbox_mm(board, fp))

    # Build board-wide net-anchor pad lookup so rotations align pads toward actual connected pads (not just anchor center!)
    all_net_pads: dict[str, list[tuple[float, float]]] = {}
    for ref, fp in by_ref.items():
        if ref in target_set or not fp.definition:
            continue
        for p in fp.definition.pads:
            n = p.net.name if p.net and p.net.name else ""
            if n and "gnd" not in n.lower():
                all_net_pads.setdefault(n, []).append((to_mm(p.position.x), to_mm(p.position.y)))

    from tools.placement import _rotate_offset_kicad, _get_board_edge_bbox
    edge_bb = _get_board_edge_bbox(board)

    anchor_box = _fp_bbox_mm(board, anchor_fp)
    ax = 0.5 * (anchor_box[0] + anchor_box[2])
    ay = 0.5 * (anchor_box[1] + anchor_box[3])
    packed_boxes: list[tuple[float, float, float, float]] = [anchor_box]

    # Sort target parts largest-area first (calculate-packing greedy rule)
    ordered = sorted(
        target_set,
        key=lambda r: (_fp_dims_mm(board, by_ref[r])[0] * _fp_dims_mm(board, by_ref[r])[1]),
        reverse=True,
    )

    def _free(box: tuple[float, float, float, float], is_part_tall: bool = False) -> bool:
        x0, y0, x1, y1 = box
        if edge_bb is not None:
            if x0 < edge_bb[0] + 0.5 or x1 > edge_bb[2] - 0.5 or y0 < edge_bb[1] + 0.5 or y1 > edge_bb[3] - 0.5:
                return False
        for kx0, ky0, kx1, ky1 in keepout_boxes:
            if (x0 - 0.2) < kx1 and (x1 + 0.2) > kx0 and (y0 - 0.2) < ky1 and (y1 + 0.2) > ky0:
                return False
        for ox0, oy0, ox1, oy1 in occupied:
            if (x0 - gap_mm) < ox1 and (x1 + gap_mm) > ox0 and (y0 - gap_mm) < oy1 and (y1 + gap_mm) > oy0:
                return False
        # Enforce DFA rework/soldering gap >= 1.5mm next to tall THT connectors/electrolytics/inductors
        tht_gap = max(gap_mm, 1.5)
        if not is_part_tall:
            for tx0, ty0, tx1, ty1 in tall_boxes:
                if (x0 - tht_gap) < tx1 and (x1 + tht_gap) > tx0 and (y0 - tht_gap) < ty1 and (y1 + tht_gap) > ty0:
                    return False
        return True

    def _airwires_cross(p1, p2, q1, q2) -> bool:
        def _ccw(a, b, c):
            return (c[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (c[0] - a[0])
        d1, d2 = _ccw(p1, p2, q1), _ccw(p1, p2, q2)
        d3, d4 = _ccw(q1, q2, p1), _ccw(q1, q2, p2)
        return ((d1 > 1e-4 and d2 < -1e-4) or (d1 < -1e-4 and d2 > 1e-4)) and (
            (d3 > 1e-4 and d4 < -1e-4) or (d3 < -1e-4 and d4 > 1e-4)
        )

    committed_airwires: list[tuple[tuple[float, float], tuple[float, float]]] = []
    to_update = []
    placed_summary = []

    for ref in ordered:
        fp = by_ref[ref]
        w0, h0 = _fp_dims_mm(board, fp)
        orig_rot = float(fp.orientation.degrees) % 360.0
        orig_x, orig_y = to_mm(fp.position.x), to_mm(fp.position.y)
        part_is_tall = _is_tall_tht(fp)
        # Capture exact local pad offsets at current orientation for true polarity-aware scoring
        local_pads: list[tuple[float, float, str]] = []
        if fp.definition:
            for p in fp.definition.pads:
                pn = p.net.name if p.net and p.net.name else ""
                local_pads.append((to_mm(p.position.x) - orig_x, to_mm(p.position.y) - orig_y, pn))

        # Compute desired target point from shared non-GND nets with anchor
        goals = []
        for _, _, pn in local_pads:
            if pn in anchor_pads_by_net:
                goals.extend(anchor_pads_by_net[pn])
        gx = sum(pt[0] for pt in goals) / len(goals) if goals else ax
        gy = sum(pt[1] for pt in goals) / len(goals) if goals else ay

        rots = [0.0, 90.0, 180.0, 270.0] if try_rotations else [orig_rot]
        best_cand = None  # (score, cx, cy, rot, box, new_wires)

        for rot in rots:
            rel_deg = (rot - orig_rot) % 360.0
            rotated = abs(((rot - orig_rot) % 180.0) - 90.0) < 45.0
            w, h = (h0, w0) if rotated else (w0, h0)
            rot_pads = [
                (_rotate_offset_kicad(dx, dy, rel_deg)[0], _rotate_offset_kicad(dx, dy, rel_deg)[1], pn)
                for dx, dy, pn in local_pads
            ]
            # Probe perimeter around every already-packed box (respecting tall-THT gap when probing around anchor)
            for b_idx, (bx0, by0, bx1, by1) in enumerate(packed_boxes):
                eff_g = max(gap_mm, 1.5) if (b_idx == 0 and anchor_is_tall and not part_is_tall) else gap_mm
                steps = (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0) if b_idx == 0 else (0.0, 0.25, 0.5, 0.75, 1.0)
                xs = [bx0 + (bx1 - bx0) * t for t in steps]
                ys = [by0 + (by1 - by0) * t for t in steps]
                probes = (
                    [(px, by0 - eff_g - h / 2.0) for px in xs]
                    + [(px, by1 + eff_g + h / 2.0) for px in xs]
                    + [(bx0 - eff_g - w / 2.0, py) for py in ys]
                    + [(bx1 + eff_g + w / 2.0, py) for py in ys]
                )
                for cx, cy in probes:
                    box = (cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0)
                    if not _free(box, part_is_tall):
                        continue
                    # True pad-to-pad HPWL + ratsnest crossing penalty (fixes backwards F1/C2 & swapped R20/R21, R17/R19!)
                    pad_hpwl = 0.0
                    cand_wires: list[tuple[tuple[float, float], tuple[float, float]]] = []
                    for pdx, pdy, pn in rot_pads:
                        if not pn or "gnd" in pn.lower():
                            continue
                        px, py = cx + pdx, cy + pdy
                        ancs = anchor_pads_by_net.get(pn) or all_net_pads.get(pn)
                        if ancs:
                            best_anc = min(ancs, key=lambda pt: math.hypot(px - pt[0], py - pt[1]))
                            d = math.hypot(px - best_anc[0], py - best_anc[1])
                            pad_hpwl += d * (1.4 if pn in anchor_pads_by_net else 0.4)
                            if pn in anchor_pads_by_net:
                                cand_wires.append(((px, py), best_anc))
                    crossings = 0
                    for w1 in cand_wires:
                        for w2 in committed_airwires:
                            if _airwires_cross(w1[0], w1[1], w2[0], w2[1]):
                                crossings += 1
                    score = (
                        (pad_hpwl if cand_wires or pad_hpwl > 0 else math.hypot(cx - gx, cy - gy))
                        + 6.0 * crossings
                        + 0.12 * math.hypot(cx - ax, cy - ay)
                    )
                    if best_cand is None or score < best_cand[0]:
                        best_cand = (score, cx, cy, rot, box, cand_wires)

        if best_cand is not None:
            _, cx, cy, rot, box, cand_wires = best_cand
            rel_deg = (rot - orig_rot) % 360.0
            fp.position = Vector2.from_xy_mm(round(cx, 3), round(cy, 3))
            fp.orientation = Angle.from_degrees(rot)
            to_update.append(fp)
            occupied.append(box)
            packed_boxes.append(box)
            committed_airwires.extend(cand_wires)
            # Update all_net_pads with newly placed part's pads so subsequent parts chain cleanly!
            for dx, dy, pn in local_pads:
                if pn and "gnd" not in pn.lower():
                    rdx, rdy = _rotate_offset_kicad(dx, dy, rel_deg)
                    all_net_pads.setdefault(pn, []).append((cx + rdx, cy + rdy))
            placed_summary.append({"ref": ref, "x_mm": round(cx, 3), "y_mm": round(cy, 3), "rot_deg": rot})

    orient_rep = None
    if to_update:
        pre_opt_state = {fp.reference_field.text.value: (fp.position, fp.orientation) for fp in to_update if fp.reference_field}
        with live_commit(board, f"KiCad Pilot: pack {len(to_update)} parts around {anchor_ref}"):
            board.update_items(to_update)
        if optimize_rotation:
            try:
                from tools.placement import _optimize_orientations_core, _orientation_summary

                full = _optimize_orientations_core(
                    board,
                    refs=[p["ref"] for p in placed_summary],
                    include_swaps=True,
                    commit_message=f"KiCad Pilot: optimize orientations around {anchor_ref}",
                )
                # Guard: if a 90° post-pack rotation caused any courtyard overlap against static obstacles or keepouts, revert it!
                re_by_ref = fp_by_ref(board)
                static_obs = [
                    _fp_bbox_mm(board, ofp)
                    for oref, ofp in re_by_ref.items()
                    if oref not in target_set and ofp.layer == anchor_layer
                ]
                reverted: list[Any] = []
                for p in placed_summary:
                    r = p["ref"]
                    fp_now = re_by_ref.get(r)
                    if fp_now is None or r not in pre_opt_state:
                        continue
                    bx0, by0, bx1, by1 = _fp_bbox_mm(board, fp_now)
                    collides = any(
                        (bx0 - 0.05) < ox1 and (bx1 + 0.05) > ox0 and (by0 - 0.05) < oy1 and (by1 + 0.05) > oy0
                        for ox0, oy0, ox1, oy1 in static_obs + keepout_boxes
                    )
                    if collides:
                        fp_now.position, fp_now.orientation = pre_opt_state[r]
                        reverted.append(fp_now)
                if reverted:
                    with live_commit(board, f"KiCad Pilot: revert colliding post-pack rotations around {anchor_ref}"):
                        board.update_items(reverted)
                orient_rep = _orientation_summary(full)
                re_by_ref2 = fp_by_ref(board)
                for p in placed_summary:
                    fp_f = re_by_ref2.get(p["ref"])
                    if fp_f is not None:
                        p["x_mm"] = round(to_mm(fp_f.position.x), 3)
                        p["y_mm"] = round(to_mm(fp_f.position.y), 3)
                        p["rot_deg"] = float(fp_f.orientation.degrees) % 360.0
            except Exception as exc:  # never fail packing because of the optimizer
                orient_rep = {"error": f"optimize_orientations failed: {exc}"}

    return json.dumps(
        {
            "status": "ok",
            "anchor": anchor_ref,
            "gap_mm": gap_mm,
            "packed_count": len(placed_summary),
            "placed": placed_summary,
            "orientation_optimization": orient_rep,
            "deferred_test_points": deferred_tps,
            "deferred_hint": tp_hint,
            "undoable": True,
        },
        separators=(",", ":"),
    )


def simplify_traces(
    net_names: list[str] | None = None,
    min_jog_mm: float = 0.12,
    collapse_short_vias: bool = True,
    max_via_hop_mm: float = 3.5,
    refill_zones: bool = True,
) -> str:
    """Post-route trace simplification solver (TSCircuit AutoroutingPipelineSolver11_Simplification + via collapse).

    1. Merges back-to-back collinear track segments on the same net/layer/width into single clean segments.
    2. Collapses tiny zero-length / sub-`min_jog_mm` staircase slivers.
    3. When `collapse_short_vias=True`, detects unnecessary short-hop 2-via layer doglegs (< `max_via_hop_mm`)
       and replaces them with a single clean same-layer segment whenever collision-free!
    """
    _, board = connect()
    filter_set = {n.lower() for n in (net_names or [])}
    eps = 0.02

    # Group tracks by (net_name, layer, rounded_width) AND count cross-width junctions per (net, layer)
    # so merging/sliver cleanup never orphans a T-junction of a different track width!
    groups: dict[tuple[str, int, float], list[Track]] = {}
    net_layer_pt_deg: dict[tuple[str, int, int, int], int] = {}

    def _key(x: float, y: float) -> tuple[int, int]:
        return (round(x * 20), round(y * 20))

    for tr in board.get_tracks():
        if not isinstance(tr, Track):
            continue
        nname = tr.net.name if tr.net and tr.net.name else ""
        lyr_id = int(tr.layer)
        sk = _key(to_mm(tr.start.x), to_mm(tr.start.y))
        ek = _key(to_mm(tr.end.x), to_mm(tr.end.y))
        net_layer_pt_deg[(nname, lyr_id, sk[0], sk[1])] = net_layer_pt_deg.get((nname, lyr_id, sk[0], sk[1]), 0) + 1
        net_layer_pt_deg[(nname, lyr_id, ek[0], ek[1])] = net_layer_pt_deg.get((nname, lyr_id, ek[0], ek[1]), 0) + 1
        if filter_set and nname.lower() not in filter_set:
            continue
        w = round(to_mm(tr.width), 3)
        groups.setdefault((nname, lyr_id, w), []).append(tr)

    # Collect pad/via pins so we never merge across a pad or via junction!
    protected_pts: set[tuple[int, int]] = set()
    for fp in board.get_footprints():
        if fp.definition:
            for p in fp.definition.pads:
                protected_pts.add((round(to_mm(p.position.x) * 20), round(to_mm(p.position.y) * 20)))
    for v in board.get_vias():
        protected_pts.add((round(to_mm(v.position.x) * 20), round(to_mm(v.position.y) * 20)))

    # Protect degree-1 endpoints of same-net/same-layer tracks so merging a wide bus never orphans a mid-segment tap!
    deg1_pts_by_net_layer: dict[tuple[str, int], list[tuple[float, float]]] = {}
    for (nname, lyr_id, kx, ky), cnt in net_layer_pt_deg.items():
        if cnt == 1:
            deg1_pts_by_net_layer.setdefault((nname, lyr_id), []).append((kx / 20.0, ky / 20.0))

    to_remove: list[Track] = []
    to_create: list[Track] = []
    merged_count = 0
    zero_removed = 0

    for (nname, layer_id, width_mm), trks in groups.items():
        if len(trks) < 2:
            continue
        deg1_here = deg1_pts_by_net_layer.get((nname, layer_id), ())
        segs: dict[str, tuple[tuple[float, float], tuple[float, float], Track]] = {}
        for tr in trks:
            s = (to_mm(tr.start.x), to_mm(tr.start.y))
            e = (to_mm(tr.end.x), to_mm(tr.end.y))
            seg_len = math.hypot(e[0] - s[0], e[1] - s[1])
            sk, ek = _key(*s), _key(*e)
            deg_s = net_layer_pt_deg.get((nname, layer_id, sk[0], sk[1]), 0)
            deg_e = net_layer_pt_deg.get((nname, layer_id, ek[0], ek[1]), 0)
            if seg_len < 1e-4 or (seg_len < min_jog_mm * 0.25 and (deg_s <= 1 or deg_e <= 1) and sk not in protected_pts and ek not in protected_pts):
                to_remove.append(tr)
                zero_removed += 1
                continue
            segs[tr.id.value] = (s, e, tr)

        # Build degree map at rounded endpoints
        changed = True
        replaced_orig_ids: set[str] = set()
        virtual_segs: dict[str, tuple[tuple[float, float], tuple[float, float], Track]] = dict(segs)

        while changed:
            changed = False
            adj: dict[tuple[int, int], list[str]] = {}
            for sid, (s, e, _) in virtual_segs.items():
                adj.setdefault(_key(*s), []).append(sid)
                adj.setdefault(_key(*e), []).append(sid)

            for pt_k, sids in list(adj.items()):
                if len(sids) != 2 or pt_k in protected_pts or net_layer_pt_deg.get((nname, layer_id, pt_k[0], pt_k[1]), 0) != 2:
                    continue
                if deg1_here and any(math.hypot(pt_k[0] / 20.0 - dx1, pt_k[1] / 20.0 - dy1) <= width_mm * 1.1 for dx1, dy1 in deg1_here):
                    continue
                id1, id2 = sids[0], sids[1]
                if id1 not in virtual_segs or id2 not in virtual_segs:
                    continue
                s1, e1, proto = virtual_segs[id1]
                s2, e2, _ = virtual_segs[id2]

                # Find shared point and outer endpoints a, b
                if _key(*s1) == pt_k:
                    a, mid = e1, s1
                else:
                    a, mid = s1, e1
                if _key(*s2) == pt_k:
                    b = e2
                else:
                    b = s2

                # Strict collinearity + max midpoint deviation (< 0.005 mm) so long buses never drift off mid-segment T-junctions
                v1x, v1y = mid[0] - a[0], mid[1] - a[1]
                v2x, v2y = b[0] - mid[0], b[1] - mid[1]
                l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
                if l1 < 1e-6 or l2 < 1e-6:
                    continue
                cross = abs(v1x * v2y - v1y * v2x) / (l1 * l2)
                dot = (v1x * v2x + v1y * v2y) / (l1 * l2)
                lab = math.hypot(b[0] - a[0], b[1] - a[1])
                mid_dev = abs((b[0] - a[0]) * (mid[1] - a[1]) - (b[1] - a[1]) * (mid[0] - a[0])) / max(lab, 1e-6)
                if cross < 0.002 and dot > 0.999 and mid_dev < 0.005:
                    # Merge id1 + id2 into single straight segment a -> b!
                    if id1 in segs:
                        replaced_orig_ids.add(id1)
                    if id2 in segs:
                        replaced_orig_ids.add(id2)
                    virtual_segs.pop(id1)
                    virtual_segs.pop(id2)
                    new_id = f"m_{merged_count}"
                    virtual_segs[new_id] = (a, b, proto)
                    merged_count += 1
                    changed = True
                    break

        for oid in replaced_orig_ids:
            to_remove.append(segs[oid][2])
        for sid, (a, b, proto) in virtual_segs.items():
            if sid.startswith("m_"):
                nt = Track()
                nt.net = proto.net
                nt.layer = proto.layer
                nt.width = from_mm(width_mm)
                nt.start = Vector2.from_xy_mm(a[0], a[1])
                nt.end = Vector2.from_xy_mm(b[0], b[1])
                to_create.append(nt)

    if to_remove or to_create:
        with live_commit(board, f"KiCad Pilot: simplify traces ({merged_count} merged)"):
            if to_remove:
                board.remove_items(to_remove)
            if to_create:
                board.create_items(to_create)

    # Pass 2: Collapse unnecessary short-hop 2-via layer jumps (< max_via_hop_mm) on non-GND nets when planar path is clear
    vias_collapsed = 0
    if collapse_short_vias and max_via_hop_mm > 0.2:
        from tools.autoroute import _extract_keepout_polys, _pt_seg_dist, _seg_hits_keepouts, _seg_seg_clearance_ok
        from tools.design_rules import load_project_rules_dict
        from tools.ipc_client import normalize_net_name, temp_board_snapshot

        proj_clr = max(float(load_project_rules_dict(board).get("rules", {}).get("min_clearance_mm", 0.2)), 0.18) + 0.02
        live_tracks = [tr for tr in board.get_tracks() if isinstance(tr, Track)]
        live_vias = list(board.get_vias())
        ko_polys: list[dict[str, Any]] = []
        try:
            with temp_board_snapshot(board) as simp_snap:
                ko_polys = _extract_keepout_polys(simp_snap.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            ko_polys = []

        # Index foreign tracks, pads, and vias by layer
        tracks_by_layer: dict[int, list[tuple[str, float, float, float, float, float]]] = {}
        for tr in live_tracks:
            tn = normalize_net_name(tr.net.name) if tr.net and tr.net.name else ""
            tracks_by_layer.setdefault(int(tr.layer), []).append(
                (tn, to_mm(tr.start.x), to_mm(tr.start.y), to_mm(tr.end.x), to_mm(tr.end.y), to_mm(tr.width) * 0.5)
            )
        pads_obs: list[tuple[str, float, float, float, set[int]]] = []
        for fp in board.get_footprints():
            if not fp.definition:
                continue
            for p in fp.definition.pads:
                pn = normalize_net_name(p.net.name) if p.net and p.net.name else ""
                px, py = to_mm(p.position.x), to_mm(p.position.y)
                pr = 0.5
                try:
                    if hasattr(p, "padstack") and p.padstack and p.padstack.copper_layers:
                        sz = p.padstack.copper_layers[0].size
                        pr = max(to_mm(sz.x), to_mm(sz.y)) * 0.5
                    elif hasattr(p, "size") and p.size:
                        pr = max(to_mm(p.size.x), to_mm(p.size.y)) * 0.5
                except Exception:
                    pass
                is_tht = "TH" in str(getattr(p, "pad_type", "")).upper()
                plyrs = set(tracks_by_layer.keys()) if is_tht else {int(fp.layer)}
                pads_obs.append((pn, px, py, pr, plyrs))

        def _planar_clear(net_k: str, lyr_id: int, ax: float, ay: float, bx: float, by: float, hw: float, skip_vias: set[str]) -> bool:
            if ko_polys:
                try:
                    lyr_name = board.get_layer_name(lyr_id)
                except Exception:
                    lyr_name = "F.Cu"
                if _seg_hits_keepouts((ax, ay), (bx, by), lyr_name, hw, ko_polys):
                    return False
            for tn, sx, sy, ex, ey, ohw in tracks_by_layer.get(lyr_id, ()):
                if tn == net_k:
                    continue
                if not _seg_seg_clearance_ok((ax, ay), (bx, by), (sx, sy), (ex, ey), hw + ohw + proj_clr):
                    return False
            for pn, px, py, pr, plyrs in pads_obs:
                if pn == net_k or (lyr_id not in plyrs):
                    continue
                if _pt_seg_dist(px, py, ax, ay, bx, by) < hw + pr + proj_clr:
                    return False
            for vv in live_vias:
                if vv.id.value in skip_vias:
                    continue
                vn = normalize_net_name(vv.net.name) if vv.net and vv.net.name else ""
                if vn == net_k:
                    continue
                vr = (to_mm(vv.diameter) if hasattr(vv, "diameter") and vv.diameter else 0.6) * 0.5
                if _pt_seg_dist(to_mm(vv.position.x), to_mm(vv.position.y), ax, ay, bx, by) < hw + vr + proj_clr:
                    return False
            return True

        # Group non-GND vias and tracks by net
        vias_by_net: dict[str, list[Any]] = {}
        for vv in live_vias:
            nn = vv.net.name if vv.net and vv.net.name else ""
            if not nn or "gnd" in nn.lower():
                continue
            if filter_set and nn.lower() not in filter_set:
                continue
            vias_by_net.setdefault(nn, []).append(vv)

        rm_items: list[Any] = []
        add_items: list[Any] = []
        used_via_ids: set[str] = set()
        used_trk_ids: set[str] = set()

        for nn, nvias in vias_by_net.items():
            if len(nvias) < 2:
                continue
            nk = normalize_net_name(nn)
            ntrks = [tr for tr in live_tracks if tr.net and tr.net.name == nn]
            for i, v1 in enumerate(nvias):
                if v1.id.value in used_via_ids:
                    continue
                v1x, v1y = to_mm(v1.position.x), to_mm(v1.position.y)
                for v2 in nvias[i + 1:]:
                    if v2.id.value in used_via_ids:
                        continue
                    v2x, v2y = to_mm(v2.position.x), to_mm(v2.position.y)
                    if math.hypot(v2x - v1x, v2y - v1y) > max_via_hop_mm:
                        continue
                    # Find a single direct bridge segment connecting v1 <-> v2 on layer L_hop
                    bridge = None
                    for tr in ntrks:
                        if tr.id.value in used_trk_ids:
                            continue
                        sx, sy, ex, ey = to_mm(tr.start.x), to_mm(tr.start.y), to_mm(tr.end.x), to_mm(tr.end.y)
                        d_a = math.hypot(sx - v1x, sy - v1y) + math.hypot(ex - v2x, ey - v2y)
                        d_b = math.hypot(sx - v2x, sy - v2y) + math.hypot(ex - v1x, ey - v1y)
                        if min(d_a, d_b) < 0.12:
                            bridge = tr
                            break
                    if bridge is None:
                        continue
                    hop_lyr = int(bridge.layer)
                    # Find what other single layer connects to BOTH v1 and v2 (and verify neither via has other tracks on hop_lyr)
                    v1_other_lyrs, v2_other_lyrs = set(), set()
                    v1_hop_deg = v2_hop_deg = 0
                    for tr in ntrks:
                        if tr.id.value == bridge.id.value:
                            continue
                        sx, sy, ex, ey = to_mm(tr.start.x), to_mm(tr.start.y), to_mm(tr.end.x), to_mm(tr.end.y)
                        at_v1 = min(math.hypot(sx - v1x, sy - v1y), math.hypot(ex - v1x, ey - v1y)) < 0.08
                        at_v2 = min(math.hypot(sx - v2x, sy - v2y), math.hypot(ex - v2x, ey - v2y)) < 0.08
                        if at_v1:
                            if int(tr.layer) == hop_lyr:
                                v1_hop_deg += 1
                            else:
                                v1_other_lyrs.add(int(tr.layer))
                        if at_v2:
                            if int(tr.layer) == hop_lyr:
                                v2_hop_deg += 1
                            else:
                                v2_other_lyrs.add(int(tr.layer))
                    common_main = v1_other_lyrs & v2_other_lyrs
                    if v1_hop_deg > 0 or v2_hop_deg > 0 or len(common_main) != 1:
                        continue
                    main_lyr = next(iter(common_main))
                    w_mm = to_mm(bridge.width)
                    if _planar_clear(nk, main_lyr, v1x, v1y, v2x, v2y, w_mm * 0.5, {v1.id.value, v2.id.value}):
                        nt = Track()
                        nt.net = bridge.net
                        nt.layer = main_lyr
                        nt.width = bridge.width
                        nt.start = Vector2.from_xy_mm(v1x, v1y)
                        nt.end = Vector2.from_xy_mm(v2x, v2y)
                        add_items.append(nt)
                        rm_items.extend([bridge, v1, v2])
                        used_via_ids.update({v1.id.value, v2.id.value})
                        used_trk_ids.add(bridge.id.value)
                        tracks_by_layer.setdefault(main_lyr, []).append((nk, v1x, v1y, v2x, v2y, w_mm * 0.5))
                        vias_collapsed += 2
                        break

        if rm_items and add_items:
            with live_commit(board, f"KiCad Pilot: collapse {vias_collapsed} short-hop vias"):
                board.remove_items(rm_items)
                board.create_items(add_items)

    # Pass 3: Prune orphaned / zombie single-layer vias (non-GND vias whose connected tracks only touch <= 1 copper layer
    # and have no same-net copper pour on another layer — e.g. leftover artifacts after moving a route from B.Cu to F.Cu!)
    zombie_vias_removed = 0
    try:
        cur_tracks = [tr for tr in board.get_tracks() if isinstance(tr, Track)]
        cur_vias = list(board.get_vias())
        zone_layers_by_net: dict[str, set[int]] = {}
        if hasattr(board, "get_zones"):
            for z in board.get_zones():
                if z.net and z.net.name:
                    zn = z.net.name.lower()
                    for zl in (getattr(z, "layers", []) or []):
                        zone_layers_by_net.setdefault(zn, set()).add(int(zl))
        zombie_vias: list[Any] = []
        for vv in cur_vias:
            nn = vv.net.name if vv.net and vv.net.name else ""
            nn_l = nn.lower()
            if not nn or "gnd" in nn_l:
                continue
            if filter_set and nn_l not in filter_set:
                continue
            vx, vy = to_mm(vv.position.x), to_mm(vv.position.y)
            touched_layers: set[int] = set(zone_layers_by_net.get(nn_l, set()))
            for tr in cur_tracks:
                if not tr.net or tr.net.name.lower() != nn_l:
                    continue
                sx, sy = to_mm(tr.start.x), to_mm(tr.start.y)
                ex, ey = to_mm(tr.end.x), to_mm(tr.end.y)
                if min(math.hypot(vx - sx, vy - sy), math.hypot(vx - ex, vy - ey)) <= 0.15:
                    touched_layers.add(int(tr.layer))
            if len(touched_layers) <= 1:
                zombie_vias.append(vv)
        if zombie_vias:
            with live_commit(board, f"KiCad Pilot: prune {len(zombie_vias)} orphaned single-layer via(s)"):
                board.remove_items(zombie_vias)
            zombie_vias_removed = len(zombie_vias)
    except Exception:
        pass

    zones_refilled = False
    if refill_zones and (to_remove or to_create or vias_collapsed > 0 or zombie_vias_removed > 0) and hasattr(board, "get_zones") and board.get_zones():
        try:
            board.refill_zones()
            zones_refilled = True
        except Exception:
            pass

    return json.dumps(
        {
            "status": "ok",
            "collinear_merges": merged_count,
            "slivers_removed": zero_removed,
            "short_hop_vias_collapsed": vias_collapsed,
            "zombie_vias_removed": zombie_vias_removed,
            "segments_removed": len(to_remove),
            "segments_created": len(to_create),
            "net_reduction": len(to_remove) - len(to_create),
            "zones_refilled": zones_refilled,
            "undoable": True,
        },
        separators=(",", ":"),
    )


SPATIAL_SOLVER_TOOLS = [
    check_routing_congestion,
    pack_cluster,
    simplify_traces,
]
