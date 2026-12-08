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

from kipy.board_types import Track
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
        indent=2,
    )


def _fp_dims_mm(fp) -> tuple[float, float]:
    try:
        bb = fp.bounding_box()
        if bb is not None and to_mm(bb.size.x) > 0.2 and to_mm(bb.size.y) > 0.2:
            return (to_mm(bb.size.x), to_mm(bb.size.y))
    except Exception:
        pass
    return (2.2, 1.4)


def pack_cluster(
    anchor_ref: str,
    target_refs: list[str],
    gap_mm: float = 0.6,
    try_rotations: bool = True,
) -> str:
    """Pack a cluster of passives/support parts tightly around `anchor_ref` with 4-rotation net-proximity optimization.

    Inspired by TSCircuit `calculate-packing`: sorts target parts largest-to-smallest, probes candidate
    positions around the inflated AABB boundary of already-packed components, tests 0/90/180/270 deg
    rotations, avoids all existing board footprints with `gap_mm`, and minimizes distance to connected nets!
    """
    if not target_refs:
        return json.dumps({"status": "error", "error": "Provide at least one reference in target_refs."})

    _, board = connect()
    by_ref = fp_by_ref(board)
    if anchor_ref not in by_ref:
        return json.dumps({"status": "error", "error": f"Anchor '{anchor_ref}' not found on board."})

    anchor_fp = by_ref[anchor_ref]
    target_set = {r for r in target_refs if r in by_ref and r != anchor_ref}
    if not target_set:
        return json.dumps({"status": "error", "error": "No valid target_refs found on board."})

    anchor_layer = anchor_fp.layer
    # Existing same-side static obstacles (excluding parts we're packing right now)
    occupied: list[tuple[float, float, float, float]] = []
    anchor_pads_by_net: dict[str, list[tuple[float, float]]] = {}

    for ref, fp in by_ref.items():
        if ref in target_set:
            continue
        if fp.layer == anchor_layer:
            w, h = _fp_dims_mm(fp)
            cx, cy = to_mm(fp.position.x), to_mm(fp.position.y)
            occupied.append((cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0))
        if ref == anchor_ref and fp.definition:
            for p in fp.definition.pads:
                n = p.net.name if p.net and p.net.name else ""
                if n and "gnd" not in n.lower():
                    anchor_pads_by_net.setdefault(n, []).append((to_mm(p.position.x), to_mm(p.position.y)))

    ax, ay = to_mm(anchor_fp.position.x), to_mm(anchor_fp.position.y)
    aw, ah = _fp_dims_mm(anchor_fp)
    packed_boxes: list[tuple[float, float, float, float]] = [(ax - aw / 2.0, ay - ah / 2.0, ax + aw / 2.0, ay + ah / 2.0)]

    # Sort target parts largest-area first (calculate-packing greedy rule)
    ordered = sorted(
        target_set,
        key=lambda r: (_fp_dims_mm(by_ref[r])[0] * _fp_dims_mm(by_ref[r])[1]),
        reverse=True,
    )

    def _free(box: tuple[float, float, float, float]) -> bool:
        x0, y0, x1, y1 = box
        for ox0, oy0, ox1, oy1 in occupied:
            if (x0 - gap_mm) < ox1 and (x1 + gap_mm) > ox0 and (y0 - gap_mm) < oy1 and (y1 + gap_mm) > oy0:
                return False
        return True

    to_update = []
    placed_summary = []

    for ref in ordered:
        fp = by_ref[ref]
        w0, h0 = _fp_dims_mm(fp)
        orig_rot = float(fp.orientation.degrees) % 360.0
        # Compute desired target point from shared non-GND nets with anchor
        goals = []
        if fp.definition:
            for p in fp.definition.pads:
                n = p.net.name if p.net and p.net.name else ""
                if n in anchor_pads_by_net:
                    goals.extend(anchor_pads_by_net[n])
        gx = sum(pt[0] for pt in goals) / len(goals) if goals else ax
        gy = sum(pt[1] for pt in goals) / len(goals) if goals else ay

        rots = [0.0, 90.0, 180.0, 270.0] if try_rotations else [orig_rot]
        best_cand = None  # (score, cx, cy, rot, box)

        for rot in rots:
            rotated = abs(((rot - orig_rot) % 180.0) - 90.0) < 45.0
            w, h = (h0, w0) if rotated else (w0, h0)
            # Probe perimeter around every already-packed box
            for bx0, by0, bx1, by1 in packed_boxes:
                xs = [bx0 + (bx1 - bx0) * t for t in (0.0, 0.25, 0.5, 0.75, 1.0)]
                ys = [by0 + (by1 - by0) * t for t in (0.0, 0.25, 0.5, 0.75, 1.0)]
                probes = (
                    [(px, by0 - gap_mm - h / 2.0) for px in xs]
                    + [(px, by1 + gap_mm + h / 2.0) for px in xs]
                    + [(bx0 - gap_mm - w / 2.0, py) for py in ys]
                    + [(bx1 + gap_mm + w / 2.0, py) for py in ys]
                )
                for cx, cy in probes:
                    box = (cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0)
                    if not _free(box):
                        continue
                    dist = math.hypot(cx - gx, cy - gy) + 0.15 * math.hypot(cx - ax, cy - ay)
                    if best_cand is None or dist < best_cand[0]:
                        best_cand = (dist, cx, cy, rot, box)

        if best_cand is not None:
            _, cx, cy, rot, box = best_cand
            fp.position = Vector2.from_xy_mm(round(cx, 3), round(cy, 3))
            fp.orientation = Angle.from_degrees(rot)
            to_update.append(fp)
            occupied.append(box)
            packed_boxes.append(box)
            placed_summary.append({"ref": ref, "x_mm": round(cx, 3), "y_mm": round(cy, 3), "rot_deg": rot})

    if to_update:
        with live_commit(board, f"KiCad Pilot: pack {len(to_update)} parts around {anchor_ref}"):
            board.update_items(to_update)

    return json.dumps(
        {
            "status": "ok",
            "anchor": anchor_ref,
            "gap_mm": gap_mm,
            "packed_count": len(placed_summary),
            "placed": placed_summary,
            "undoable": True,
        },
        indent=2,
    )


def simplify_traces(
    net_names: list[str] | None = None,
    min_jog_mm: float = 0.12,
) -> str:
    """Post-route trace simplification solver (TSCircuit AutoroutingPipelineSolver11_Simplification pattern).

    Merges back-to-back collinear track segments on the same net/layer/width into single clean segments
    and collapses tiny zero-length / sub-`min_jog_mm` staircase slivers without altering electrical connectivity!
    """
    _, board = connect()
    filter_set = {n.lower() for n in (net_names or [])}
    eps = 0.02

    # Group tracks by (net_name, layer, rounded_width)
    groups: dict[tuple[str, int, float], list[Track]] = {}
    for tr in board.get_tracks():
        if not isinstance(tr, Track):
            continue
        nname = tr.net.name if tr.net and tr.net.name else ""
        if filter_set and nname.lower() not in filter_set:
            continue
        w = round(to_mm(tr.width), 3)
        groups.setdefault((nname, int(tr.layer), w), []).append(tr)

    # Collect pad/via pins so we never merge across a pad or via junction!
    protected_pts: set[tuple[int, int]] = set()
    for fp in board.get_footprints():
        if fp.definition:
            for p in fp.definition.pads:
                protected_pts.add((round(to_mm(p.position.x) * 20), round(to_mm(p.position.y) * 20)))
    for v in board.get_vias():
        protected_pts.add((round(to_mm(v.position.x) * 20), round(to_mm(v.position.y) * 20)))

    def _key(x: float, y: float) -> tuple[int, int]:
        return (round(x * 20), round(y * 20))

    to_remove: list[Track] = []
    to_create: list[Track] = []
    merged_count = 0
    zero_removed = 0

    for (nname, layer_id, width_mm), trks in groups.items():
        if len(trks) < 2:
            continue
        segs: dict[str, tuple[tuple[float, float], tuple[float, float], Track]] = {}
        for tr in trks:
            s = (to_mm(tr.start.x), to_mm(tr.start.y))
            e = (to_mm(tr.end.x), to_mm(tr.end.y))
            if math.hypot(e[0] - s[0], e[1] - s[1]) < min_jog_mm * 0.25:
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
                if len(sids) != 2 or pt_k in protected_pts:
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

                # Collinear test via cross product normalized by lengths
                v1x, v1y = mid[0] - a[0], mid[1] - a[1]
                v2x, v2y = b[0] - mid[0], b[1] - mid[1]
                l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
                if l1 < 1e-6 or l2 < 1e-6:
                    continue
                cross = abs(v1x * v2y - v1y * v2x) / (l1 * l2)
                dot = (v1x * v2x + v1y * v2y) / (l1 * l2)
                if cross < 0.015 and dot > 0.99:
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

    return json.dumps(
        {
            "status": "ok",
            "collinear_merges": merged_count,
            "slivers_removed": zero_removed,
            "segments_removed": len(to_remove),
            "segments_created": len(to_create),
            "net_reduction": len(to_remove) - len(to_create),
            "undoable": True,
        },
        indent=2,
    )


SPATIAL_SOLVER_TOOLS = [
    check_routing_congestion,
    pack_cluster,
    simplify_traces,
]
