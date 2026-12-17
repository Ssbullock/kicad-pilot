"""Phase 3: Non-Destructive Rust A* / Diff-Pair Autorouting & 3-Stage Smart Group Move.

GOLDEN RULE: Never calls `board.save()`. All external routers & kicad-cli checks run on
in-memory `temp_board_snapshot(board)` copies so rejected/discarded edits can NEVER
accidentally overwrite your saved `.kicad_pcb` on disk.

3-Stage `move_group_and_reroute`:
  - Rigidly shifts group footprints + internal nets (tracks & vias connecting only group parts).
  - Stage 1 (Slide/Extend): Slides short lead-out stubs and shortens/extends collinear segments
    along the move axis — 0 vias added, 100% original widths & diff-pair coupling preserved!
  - Stage 2 (Local-Window Rip): For nets that cannot slide cleanly (inversion or obstacle),
    records each net's original track width & primary layer and rips ONLY segments inside a
    local padded box around the moved parts (never nuclear full-net rip-up).
  - Stage 3 (Width/Layer/Diff-Pair Reconnect): Pairs +/- or _P/_N nets for coupled `route_diff.py`
    and routes single-ended nets with their exact original widths & high via penalty (`--via-cost 15000`).
"""

from __future__ import annotations

import collections
import contextlib
import copy
import fnmatch
import hashlib
import inspect
import io
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from kipy.board_types import Track, Via, ViaType
from kipy.geometry import Vector2
from kipy.util.units import from_mm, to_mm

from tools.design_rules import (
    auto_drc_enabled,
    compute_drc_delta,
    load_project_rules_dict,
    resolve_net_rule,
    run_drc_cached,
    snapshot_drc_signatures,
)
from tools.ipc_client import (
    KICAD_CLI,
    connect,
    fp_by_ref,
    fp_to_dict,
    live_commit,
    resolve_layer,
    resolve_net,
    temp_board_snapshot,
)

def _find_krt_root() -> Path:
    """Auto-discover KiCadRoutingTools across env vars, local vendor dir, and standard user locations."""
    repo_root = Path(__file__).resolve().parent.parent
    candidates = [
        os.environ.get("KICAD_ROUTING_TOOLS_DIR", "").strip(),
        os.environ.get("KRT_ROOT", "").strip(),
        str(repo_root / "vendor" / "KiCadRoutingTools"),
        str(repo_root.parent / "KiCadRoutingTools"),
        str(Path.home() / ".kicad-pilot" / "KiCadRoutingTools"),
        str(Path.home() / ".gemini" / "config" / "tools" / "KiCadRoutingTools"),
        str(Path.home() / "KiCadRoutingTools"),
    ]
    for raw in candidates:
        if not raw:
            continue
        p = Path(raw).expanduser()
        if (p / "py_router" / "route.py").exists():
            return p
    return repo_root / "vendor" / "KiCadRoutingTools"


KRT_ROOT = _find_krt_root()
KRT_PY_ROUTER = KRT_ROOT / "py_router"


def _ensure_krt_available() -> str | None:
    if (KRT_PY_ROUTER / "route.py").exists():
        return None
    return (
        "KiCadRoutingTools (Rust A* autorouter) was not found. "
        "Run `./install.sh --with-router` or clone https://github.com/drandyhaas/KiCadRoutingTools "
        "into `./vendor/KiCadRoutingTools` (or set KICAD_ROUTING_TOOLS_DIR)."
    )


def _canonical_seg_tuple(
    net_name: str,
    layer: str,
    width: float,
    sx: float,
    sy: float,
    ex: float,
    ey: float,
) -> tuple[str, str, float, float, float, float, float]:
    p0 = (round(float(sx), 4), round(float(sy), 4))
    p1 = (round(float(ex), 4), round(float(ey), 4))
    if p1 < p0:
        p0, p1 = p1, p0
    return (str(net_name or ""), str(layer or ""), round(float(width), 4), p0[0], p0[1], p1[0], p1[1])


def _canonical_via_tuple(
    net_name: str,
    x: float,
    y: float,
    size: float,
    drill: float,
) -> tuple[str, float, float, float, float]:
    return (str(net_name or ""), round(float(x), 4), round(float(y), 4), round(float(size), 4), round(float(drill), 4))


def _parse_pcb_segments_and_vias(pcb_path: Path):
    if str(KRT_PY_ROUTER) not in sys.path:
        sys.path.insert(0, str(KRT_PY_ROUTER))
    import kicad_parser

    # Silence kicad_parser stdout/stderr warnings (e.g. duplicate mounting-hole refs)
    # so they never corrupt MCP stdio JSON-RPC framing or CLI JSON output.
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        pcb = kicad_parser.parse_kicad_pcb(str(pcb_path))
    net_names = {nid: n.name for nid, n in (pcb.nets or {}).items()}
    segs = [
        _canonical_seg_tuple(
            net_names.get(s.net_id, ""),
            s.layer,
            float(s.width),
            float(s.start_x),
            float(s.start_y),
            float(s.end_x),
            float(s.end_y),
        )
        for s in (pcb.segments or [])
    ]
    vias = [
        (
            net_names.get(v.net_id, ""),
            round(float(v.x), 4),
            round(float(v.y), 4),
            round(float(v.size), 4),
            round(float(v.drill), 4),
        )
        for v in (pcb.vias or [])
    ]
    return segs, vias


def _count_short_cross_drc(pcb_path: Path) -> tuple[int, int, list[dict[str, Any]]]:
    """Fast cached DRC count of severe copper errors (shorting_items, tracks_crossing)."""
    shorts, crossings, _clearances, samples = _count_copper_drc(pcb_path)
    return (shorts, crossings, samples)


def _count_copper_drc(pcb_path: Path) -> tuple[int, int, int, list[dict[str, Any]]]:
    """Cached DRC count of copper errors (shorting_items, tracks_crossing, clearance)."""
    shorts, crossings, clearances, _unconn_by_net, samples = _snapshot_copper_gate(pcb_path)
    return (shorts, crossings, clearances, samples)


def _snapshot_copper_gate(
    pcb_path: Path, ignore_zone_items: bool = False
) -> tuple[int, int, int, dict[str, int], list[dict[str, Any]]]:
    """Cached DRC snapshot of copper errors AND per-net unconnected counts for atomic post-merge gating.

    `ignore_zone_items=True` (fast wave mode) ignores violations involving stale zone fills.
    """
    rep = run_drc_cached(pcb_path, timeout=45)
    return _gate_from_drc_report(rep or {}, ignore_zone_items=ignore_zone_items)


def _inject_routed_diff_into_live_board(
    board,
    before_segs: list[tuple],
    before_vias: list[tuple],
    after_segs: list[tuple],
    after_vias: list[tuple],
    rip_nets: set[str],
    commit_label: str,
    allowed_nets: set[str] | None = None,
) -> tuple[int, int, int, list[str]]:
    """Apply an exact, symmetric, net-scoped copper diff to the live KiCad board.

    Guarantees:
    - Never adds or deletes copper on nets outside `allowed_nets` (prevents silent
      bystander-net corruption from router smoothing/regrading).
    - Uses undirected canonicalized segment keys so reversed existing tracks are never
      re-injected as overlapping duplicates.
    - Removes replaced segments/vias (`before - after`) inside `allowed_nets` before
      inserting new ones, even when `rip_nets` is empty.
    - Snaps newly created track endpoints within a newly created same-net via's copper
      radius directly to that via's exact center.
    """
    rip_lower = {n.lower() for n in rip_nets if n}
    allowed_lower = ({n.lower() for n in allowed_nets if n} | rip_lower) if allowed_nets is not None else None

    bystander_ignored: set[str] = set()
    if allowed_lower is not None:
        b_all_s = collections.Counter(before_segs)
        a_all_s = collections.Counter(after_segs)
        for s in (a_all_s - b_all_s):
            if s[0] and s[0].lower() not in allowed_lower:
                bystander_ignored.add(s[0])
        for s in (b_all_s - a_all_s):
            if s[0] and s[0].lower() not in allowed_lower:
                bystander_ignored.add(s[0])
        b_all_v = collections.Counter(before_vias)
        a_all_v = collections.Counter(after_vias)
        for v in (a_all_v - b_all_v):
            if v[0] and v[0].lower() not in allowed_lower:
                bystander_ignored.add(v[0])
        for v in (b_all_v - a_all_v):
            if v[0] and v[0].lower() not in allowed_lower:
                bystander_ignored.add(v[0])

    def _is_allowed(net_name: str) -> bool:
        if allowed_lower is None:
            return True
        return bool(net_name) and net_name.lower() in allowed_lower

    before_s_allowed = [s for s in before_segs if _is_allowed(s[0])]
    after_s_allowed = [s for s in after_segs if _is_allowed(s[0])]
    before_v_allowed = [v for v in before_vias if _is_allowed(v[0])]
    after_v_allowed = [v for v in after_vias if _is_allowed(v[0])]

    # Non-ripped allowed nets: exact symmetric multiset diff
    b_nonrip_s = collections.Counter(s for s in before_s_allowed if s[0].lower() not in rip_lower)
    a_nonrip_s = collections.Counter(s for s in after_s_allowed if s[0].lower() not in rip_lower)
    removed_nonrip_s = b_nonrip_s - a_nonrip_s
    added_nonrip_s = a_nonrip_s - b_nonrip_s

    b_nonrip_v = collections.Counter(v for v in before_v_allowed if v[0].lower() not in rip_lower)
    a_nonrip_v = collections.Counter(v for v in after_v_allowed if v[0].lower() not in rip_lower)
    removed_nonrip_v = b_nonrip_v - a_nonrip_v
    added_nonrip_v = a_nonrip_v - b_nonrip_v

    new_segs: list[tuple] = [s for s in after_s_allowed if s[0].lower() in rip_lower]
    for s, cnt in added_nonrip_s.items():
        new_segs.extend([s] * cnt)

    new_vias: list[tuple] = [v for v in after_v_allowed if v[0].lower() in rip_lower]
    for v, cnt in added_nonrip_v.items():
        new_vias.extend([v] * cnt)

    to_remove: list[Any] = []
    if rip_lower or removed_nonrip_s or removed_nonrip_v:
        rem_s_pool = list(removed_nonrip_s.elements())
        rem_v_pool = list(removed_nonrip_v.elements())
        for tr in board.get_tracks():
            if not isinstance(tr, Track):
                continue
            tn = tr.net.name if tr.net and tr.net.name else ""
            if tn.lower() in rip_lower:
                to_remove.append(tr)
                continue
            if rem_s_pool and _is_allowed(tn):
                try:
                    tlyr = board.get_layer_name(int(tr.layer))
                except Exception:
                    tlyr = str(tr.layer)
                key = _canonical_seg_tuple(
                    tn,
                    tlyr,
                    to_mm(tr.width),
                    to_mm(tr.start.x),
                    to_mm(tr.start.y),
                    to_mm(tr.end.x),
                    to_mm(tr.end.y),
                )
                matched_idx = None
                for i, rs in enumerate(rem_s_pool):
                    if (
                        rs[0].lower() == key[0].lower()
                        and rs[1] == key[1]
                        and abs(rs[2] - key[2]) <= 0.01
                        and abs(rs[3] - key[3]) <= 0.008
                        and abs(rs[4] - key[4]) <= 0.008
                        and abs(rs[5] - key[5]) <= 0.008
                        and abs(rs[6] - key[6]) <= 0.008
                    ):
                        matched_idx = i
                        break
                if matched_idx is not None:
                    to_remove.append(tr)
                    rem_s_pool.pop(matched_idx)

        for v in board.get_vias():
            vn = v.net.name if v.net and v.net.name else ""
            if vn.lower() in rip_lower:
                to_remove.append(v)
                continue
            if rem_v_pool and _is_allowed(vn):
                vx, vy = to_mm(v.position.x), to_mm(v.position.y)
                matched_idx = None
                for i, rv in enumerate(rem_v_pool):
                    if (
                        rv[0].lower() == vn.lower()
                        and abs(rv[1] - vx) <= 0.008
                        and abs(rv[2] - vy) <= 0.008
                    ):
                        matched_idx = i
                        break
                if matched_idx is not None:
                    to_remove.append(v)
                    rem_v_pool.pop(matched_idx)

    # Snap newly created track endpoints within newly created OR existing same-net via annular ring
    # (+0.25 mm margin) directly to exact via center so A* never leaves tangential via-rim grazes!
    vias_by_net_lower: dict[str, list[tuple[float, float, float]]] = {}
    for nname, vx, vy, size, _drill in new_vias:
        vias_by_net_lower.setdefault(nname.lower(), []).append((vx, vy, max(size * 0.5 + 0.25, 0.50)))
    for v_ex in board.get_vias():
        if v_ex.net and v_ex.net.name and _is_allowed(v_ex.net.name):
            vias_by_net_lower.setdefault(v_ex.net.name.lower(), []).append(
                (to_mm(v_ex.position.x), to_mm(v_ex.position.y), max(to_mm(v_ex.diameter) * 0.5 + 0.25, 0.50))
            )

    def _snap_to_via(nname: str, x: float, y: float) -> tuple[float, float]:
        best_pt = (x, y)
        best_d = 999.0
        for vx, vy, snap_r in vias_by_net_lower.get(nname.lower(), ()):
            d = math.hypot(x - vx, y - vy)
            if 0.001 < d <= snap_r and d < best_d:
                best_d = d
                best_pt = (vx, vy)
        return best_pt

    to_create: list[Any] = []
    net_cache: dict[str, Any] = {}
    for nname, layer, width, sx, sy, ex, ey in new_segs:
        sx, sy = _snap_to_via(nname, sx, sy)
        ex, ey = _snap_to_via(nname, ex, ey)
        if math.hypot(ex - sx, ey - sy) < 0.001:
            continue
        if nname not in net_cache:
            net_cache[nname] = resolve_net(board, nname) if nname else None
        tr = Track()
        if net_cache[nname]:
            tr.net = net_cache[nname]
        tr.layer = resolve_layer(board, layer)
        tr.width = from_mm(width)
        tr.start = Vector2.from_xy_mm(sx, sy)
        tr.end = Vector2.from_xy_mm(ex, ey)
        to_create.append(tr)

    for nname, vx, vy, size, drill in new_vias:
        if nname not in net_cache:
            net_cache[nname] = resolve_net(board, nname) if nname else None
        v = Via()
        v.type = ViaType.VT_THROUGH
        if net_cache[nname]:
            v.net = net_cache[nname]
        v.position = Vector2.from_xy_mm(vx, vy)
        v.diameter = from_mm(size)
        v.drill_diameter = from_mm(drill)
        to_create.append(v)

    if to_remove or to_create:
        with live_commit(board, commit_label):
            if to_remove:
                board.remove_items(to_remove)
            if to_create:
                board.create_items(to_create)

    return (len(new_segs), len(new_vias), len(to_remove), sorted(bystander_ignored))


def get_unrouted_nets() -> str:
    """List all unrouted / partially unconnected nets (open airwires) on the live board without saving to disk."""
    _, board = connect()
    with temp_board_snapshot(board) as pcb_path:
        rep = run_drc_cached(pcb_path)

    # Pre-index pads by net so Teardrop endpoints reported by KiCad DRC resolve to actual pad coords
    pads_by_net: dict[str, list[tuple[str, str, float, float]]] = {}
    for fp in board.get_footprints():
        if not fp.definition:
            continue
        fref = fp.reference_field.text.value if fp.reference_field else ""
        for p in fp.definition.pads:
            pn = p.net.name if p.net and p.net.name else ""
            if pn:
                pads_by_net.setdefault(pn, []).append((fref, str(p.number), to_mm(p.position.x), to_mm(p.position.y)))

    unconnected = rep.get("unconnected_items") or []
    by_net: dict[str, list[dict[str, Any]]] = {}
    for item in unconnected:
        desc = item.get("description", "")
        pts = []
        net_label = "unknown"
        for sub in item.get("items") or []:
            sd = sub.get("description", "")
            pos = sub.get("pos") or {}
            px = round(float(pos.get("x", 0.0)), 3)
            py = round(float(pos.get("y", 0.0)), 3)
            ep_entry: dict[str, Any] = {"item": sd, "x_mm": px, "y_mm": py}
            if "[" in sd and "]" in sd:
                net_label = sd.split("[")[-1].split("]")[0].strip()
            elif " on " in sd:
                net_label = sd.split(" on ")[-1].strip().strip("'\"")
            # If KiCad reported a Teardrop zone polygon instead of the host pad, attach exact nearest pad coords
            if sd.startswith("Teardrop ") and net_label in pads_by_net:
                best_pad = min(
                    pads_by_net[net_label],
                    key=lambda p: math.hypot(p[2] - px, p[3] - py),
                )
                if math.hypot(best_pad[2] - px, best_pad[3] - py) <= 4.0:
                    ep_entry["pad_ref"] = best_pad[0]
                    ep_entry["pad_number"] = best_pad[1]
                    ep_entry["x_mm"] = round(best_pad[2], 3)
                    ep_entry["y_mm"] = round(best_pad[3], 3)
                    ep_entry["teardrop_pos_mm"] = [px, py]
            pts.append(ep_entry)
        by_net.setdefault(net_label, []).append({"description": desc, "endpoints": pts})

    # When GND has disconnected copper pour islands (KiCad reports zone origin x0,y0 for both endpoints),
    # report actual isolated polygon centroids + bboxes so the agent can stitch them in 1 call!
    isolated_gnd_islands: list[dict[str, Any]] = []
    if any(
        net_k.upper() == "GND" and any(ep.get("item", "").startswith("Zone ") for d in dets for ep in d.get("endpoints", []))
        for net_k, dets in by_net.items()
    ):
        try:
            from tools.codesign import _extract_gnd_filled_polygons, _point_in_poly
            with temp_board_snapshot(board) as pcb_path_z:
                pcb_text_z = pcb_path_z.read_text(encoding="utf-8", errors="replace") if pcb_path_z.exists() else ""
            if pcb_text_z:
                gnd_ties: list[tuple[float, float]] = []
                for ofp in board.get_footprints():
                    if not ofp.definition:
                        continue
                    for p in ofp.definition.pads:
                        if p.net and p.net.name.upper() == "GND":
                            try:
                                if p.pad_type and "PTH" in str(p.pad_type):
                                    gnd_ties.append((to_mm(p.position.x), to_mm(p.position.y)))
                            except Exception:
                                pass
                for v in board.get_vias():
                    if v.net and v.net.name.upper() == "GND":
                        gnd_ties.append((to_mm(v.position.x), to_mm(v.position.y)))
                polys_by_layer = _extract_gnd_filled_polygons(pcb_text_z)
                for lyr_n, polys in polys_by_layer.items():
                    for poly in polys:
                        xs = [p[0] for p in poly]
                        ys = [p[1] for p in poly]
                        minx, maxx, miny, maxy = min(xs), max(xs), min(ys), max(ys)
                        if any(minx <= tx <= maxx and miny <= ty <= maxy and _point_in_poly(tx, ty, poly) for tx, ty in gnd_ties):
                            continue
                        isolated_gnd_islands.append(
                            {
                                "layer": lyr_n,
                                "center_mm": [round(0.5 * (minx + maxx), 2), round(0.5 * (miny + maxy), 2)],
                                "bbox_mm": [round(minx, 2), round(miny, 2), round(maxx, 2), round(maxy, 2)],
                            }
                        )
        except Exception:
            pass

    payload: dict[str, Any] = {
        "board": board.name,
        "unrouted_airwire_count": len(unconnected),
        "unrouted_nets": sorted(by_net.keys()),
        "details": by_net,
    }
    if isolated_gnd_islands:
        payload["isolated_gnd_islands"] = isolated_gnd_islands[:15]
    return json.dumps(payload, separators=(",", ":"))


def _diagnose_unrouted_endpoints(
    board,
    target_nets: set[str] | None = None,
    clearance_mm: float = 0.2,
    via_diam_mm: float = 0.6,
) -> list[dict[str, Any]]:
    """X-ray local obstacle & open via-escape site analyzer for every open airwire endpoint.

    Gives the agent concrete geometric facts (exact blocking tracks/vias/pads within 2.5mm,
    clear 2-layer via-escape coordinates, and actionable routing strategies) so it can reason
    like a human PCB engineer instead of blindly retrying autoroute_nets.
    """
    try:
        uinfo = json.loads(get_unrouted_nets())
    except Exception:
        return []
    details = uinfo.get("details") or {}
    if not details:
        return []

    target_lower = {n.lower() for n in target_nets} if target_nets else None
    f_cu_id = resolve_layer(board, "F.Cu")
    b_cu_id = resolve_layer(board, "B.Cu")
    v_rad = via_diam_mm * 0.5

    # Pre-index all pads, vias, tracks, and copper zones once
    all_pads: list[tuple[str, float, float, float, str, str, int]] = []
    for fp in board.get_footprints():
        if not fp.definition:
            continue
        fref = fp.reference_field.text.value if fp.reference_field else ""
        try:
            fp_lyr_name = board.get_layer_name(int(fp.layer))
        except Exception:
            fp_lyr_name = "B.Cu" if int(fp.layer) == b_cu_id else "F.Cu"
        fp_lyr_id = resolve_layer(board, fp_lyr_name)
        for p in fp.definition.pads:
            pn = p.net.name if p.net and p.net.name else ""
            px, py = to_mm(p.position.x), to_mm(p.position.y)
            try:
                sz = p.padstack.copper_layers[0].size
                pr = max(to_mm(sz.x), to_mm(sz.y)) * 0.5
            except Exception:
                pr = 0.55
            all_pads.append((pn, px, py, max(pr, 0.35), f"{fref}.{p.number}", fp_lyr_name, fp_lyr_id))

    zones_by_net: dict[str, list[tuple[str, float, float, float, float]]] = {}
    try:
        for z in board.get_zones():
            zn = z.net.name if getattr(z, "net", None) and z.net.name else ""
            if not zn:
                continue
            bb = board.get_item_bounding_box(z)
            if not bb:
                continue
            zx0, zy0 = to_mm(bb.pos.x), to_mm(bb.pos.y)
            zx1, zy1 = zx0 + to_mm(bb.size.x), zy0 + to_mm(bb.size.y)
            zlyrs = []
            for lid in getattr(z, "layers", []) or []:
                try:
                    zlyrs.append(board.get_layer_name(int(lid)))
                except Exception:
                    zlyrs.append(str(lid))
            zones_by_net.setdefault(zn.lower(), []).append((",".join(zlyrs) or "plane", zx0, zy0, zx1, zy1))
    except Exception:
        pass

    all_tracks: list[tuple[str, int, str, float, float, float, float, float]] = []
    gnd_trk_pts: list[tuple[float, float]] = []
    for tr in board.get_tracks():
        if not isinstance(tr, Track):
            continue
        tn = tr.net.name if tr.net and tr.net.name else ""
        lyr_id = int(tr.layer)
        try:
            lyr_name = board.get_layer_name(lyr_id)
        except Exception:
            lyr_name = "F.Cu" if lyr_id == f_cu_id else ("B.Cu" if lyr_id == b_cu_id else str(lyr_id))
        sx, sy, ex, ey = to_mm(tr.start.x), to_mm(tr.start.y), to_mm(tr.end.x), to_mm(tr.end.y)
        hw = to_mm(tr.width) * 0.5
        all_tracks.append((tn, lyr_id, lyr_name, sx, sy, ex, ey, hw))
        if tn.upper() == "GND":
            gnd_trk_pts.append((sx, sy))
            gnd_trk_pts.append((ex, ey))

    all_vias: list[tuple[str, float, float, float, bool]] = []
    for v in board.get_vias():
        vn = v.net.name if v.net and v.net.name else ""
        vx, vy = to_mm(v.position.x), to_mm(v.position.y)
        vr = to_mm(v.diameter) * 0.5
        is_stitch = (vn.upper() == "GND") and not any(math.hypot(vx - gx, vy - gy) < 0.35 for gx, gy in gnd_trk_pts)
        all_vias.append((vn, vx, vy, vr, is_stitch))

    _pwr_re = re.compile(r"^(\+?3\.?3v|\+?5v|\+?12v|\+?24v|vcc|vdd|vbat|vbus|vin|vout|gnd.*)$", re.IGNORECASE)
    _dp_re = re.compile(r"(usb|can|rs485|lvds|eth|mipi|hdmi|pcie|diff)", re.IGNORECASE)

    def _dir_label(dx: float, dy: float) -> str:
        ang = math.degrees(math.atan2(dy, dx))
        if -22.5 <= ang < 22.5:
            return "right"
        if 22.5 <= ang < 67.5:
            return "down-right"
        if 67.5 <= ang < 112.5:
            return "down"
        if 112.5 <= ang < 157.5:
            return "down-left"
        if ang >= 157.5 or ang < -157.5:
            return "left"
        if -157.5 <= ang < -112.5:
            return "up-left"
        if -112.5 <= ang < -67.5:
            return "up"
        return "up-right"

    reports: list[dict[str, Any]] = []
    for net_name, airwires in sorted(details.items()):
        if target_lower is not None and net_name.lower() not in target_lower:
            continue
        if len(reports) >= 8:
            break
        n_low = net_name.lower()
        ep_reports: list[dict[str, Any]] = []
        shovable_blockers: list[str] = []
        has_gnd_stitch_blocker = False

        for aw in airwires[:3]:
            for ep in (aw.get("endpoints") or [])[:2]:
                px = float(ep.get("x_mm", 0.0))
                py = float(ep.get("y_mm", 0.0))
                item_desc = str(ep.get("item") or "")
                blockers: list[dict[str, Any]] = []

                # 1) Foreign tracks within 2.2mm
                seen_tr_blks: dict[tuple[str, str], float] = {}
                for tn, _lid, lyr_name, sx, sy, ex, ey, hw in all_tracks:
                    if not tn or tn.lower() == n_low:
                        continue
                    d = _pt_seg_dist(px, py, sx, sy, ex, ey) - hw
                    if d < 2.2:
                        k = (tn, lyr_name)
                        if k not in seen_tr_blks or d < seen_tr_blks[k]:
                            seen_tr_blks[k] = d
                for (tn, lyr_name), d in sorted(seen_tr_blks.items(), key=lambda kv: kv[1])[:5]:
                    blockers.append(
                        {
                            "kind": "track",
                            "net": tn,
                            "layer": lyr_name,
                            "dist_mm": round(max(0.0, d), 2),
                            "directly_under_endpoint": d < 0.65,
                        }
                    )
                    if not _pwr_re.match(tn) and not _dp_re.search(tn) and tn not in shovable_blockers:
                        shovable_blockers.append(tn)

                # 2) Foreign vias within 2.2mm
                for vn, vx, vy, vr, is_stitch in all_vias:
                    if vn.lower() == n_low:
                        continue
                    d = math.hypot(px - vx, py - vy) - vr
                    if d < 2.2:
                        blockers.append(
                            {
                                "kind": "gnd_stitching_via" if is_stitch else "via",
                                "net": vn,
                                "pos_mm": [round(vx, 2), round(vy, 2)],
                                "dist_mm": round(max(0.0, d), 2),
                            }
                        )
                        if is_stitch:
                            has_gnd_stitch_blocker = True

                # Detect endpoint's actual copper layer from nearest matching pad (critical for B.Cu SMD parts!)
                ep_layer = "F.Cu"
                ep_layer_id = f_cu_id
                if " on B.Cu" in item_desc or "B.Cu" in item_desc:
                    ep_layer = "B.Cu"
                    ep_layer_id = b_cu_id
                else:
                    best_pd = 0.6
                    for pn, opx, opy, _opr, _plbl, plyr, plyr_id in all_pads:
                        if pn.lower() == n_low:
                            pd = math.hypot(px - opx, py - opy)
                            if pd < best_pd:
                                best_pd = pd
                                ep_layer = plyr
                                ep_layer_id = plyr_id

                # Detect overlapping same-net copper zones (e.g. internal GND/power planes)
                overlapping_zones = [
                    zlyr
                    for zlyr, zx0, zy0, zx1, zy1 in zones_by_net.get(n_low, ())
                    if (zx0 - 0.5 <= px <= zx1 + 0.5 and zy0 - 0.5 <= py <= zy1 + 0.5)
                ]

                # 3) Find top 3 clear via-escape sites around (px, py) strictly inside Edge.Cuts
                from tools.placement import _get_board_edge_bbox
                _eb = _get_board_edge_bbox(board)
                open_sites: list[dict[str, Any]] = []
                for rad in (0.95, 1.25, 1.6, 2.0, 2.4):
                    for k in range(16):
                        ang = k * (2.0 * math.pi / 16.0)
                        vx = round(px + rad * math.cos(ang), 3)
                        vy = round(py + rad * math.sin(ang), 3)
                        if _eb is not None:
                            if not (_eb[0] + 0.6 <= vx <= _eb[2] - 0.6 and _eb[1] + 0.6 <= vy <= _eb[3] - 0.6):
                                continue
                        # Check via clearance against all foreign pads, vias, and ALL-layer tracks
                        ok = True
                        for pn, opx, opy, opr, _, _plyr, _plid in all_pads:
                            if pn.lower() != n_low and math.hypot(vx - opx, vy - opy) < (opr + v_rad + clearance_mm + 0.08):
                                ok = False
                                break
                        if not ok:
                            continue
                        for vn, ovx, ovy, ovr, _ in all_vias:
                            if vn.lower() != n_low and math.hypot(vx - ovx, vy - ovy) < (ovr + v_rad + clearance_mm + 0.08):
                                ok = False
                                break
                        if not ok:
                            continue
                        for tn, lid, _ln, sx, sy, ex, ey, hw in all_tracks:
                            if tn.lower() == n_low:
                                continue
                            # Via must clear foreign tracks on ALL copper layers
                            if _pt_seg_dist(vx, vy, sx, sy, ex, ey) < (hw + v_rad + clearance_mm + 0.08):
                                ok = False
                                break
                            # Escape stub (px,py)->(vx,vy) on ep_layer must not cross foreign same-layer tracks
                            if lid == ep_layer_id and not _seg_seg_clearance_ok(
                                (px, py), (vx, vy), (sx, sy), (ex, ey), hw + 0.1 + clearance_mm
                            ):
                                ok = False
                                break
                        if ok:
                            dx_s, dy_s = round(vx - px, 2), round(vy - py, 2)
                            open_sites.append(
                                {
                                    "x_mm": round(vx, 2),
                                    "y_mm": round(vy, 2),
                                    "dx_mm": dx_s,
                                    "dy_mm": dy_s,
                                    "direction": _dir_label(dx_s, dy_s),
                                    "dist_mm": round(rad, 2),
                                }
                            )
                            if len(open_sites) >= 3:
                                break
                    if len(open_sites) >= 3:
                        break

                ep_reports.append(
                    {
                        "item": item_desc,
                        "pad_layer": ep_layer,
                        "pos_mm": [round(px, 2), round(py, 2)],
                        "overlapping_same_net_zones": sorted(set(overlapping_zones)),
                        "blockers_within_2_2mm": blockers[:6],
                        "open_via_escape_sites": open_sites,
                    }
                )

        # Build concrete actionable human routing options
        actions: list[str] = []
        best_site = next((ep["open_via_escape_sites"][0] for ep in ep_reports if ep["open_via_escape_sites"]), None)
        best_ep = next((ep for ep in ep_reports if ep["open_via_escape_sites"]), None)
        if best_site and best_ep:
            ex0, ey0 = best_ep["pos_mm"]
            ep_lyr = best_ep.get("pad_layer", "F.Cu")
            if best_ep.get("overlapping_same_net_zones"):
                zlist = ", ".join(best_ep["overlapping_same_net_zones"])
                actions.append(
                    f"Option 0 (Local via drop to {zlist} plane): route_net_segments('{net_name}', layer='{ep_lyr}', "
                    f"waypoints_mm=[[{ex0}, {ey0}], [{best_site['x_mm']}, {best_site['y_mm']}]]) + "
                    f"add_vias('{net_name}', [[{best_site['x_mm']}, {best_site['y_mm']}]]) + refill_zones()"
                )
            actions.append(
                f"Option A (Escape stub + via): route_net_segments('{net_name}', layer='{ep_lyr}', "
                f"waypoints_mm=[[{ex0}, {ey0}], [{best_site['x_mm']}, {best_site['y_mm']}]]) + "
                f"add_vias('{net_name}', [[{best_site['x_mm']}, {best_site['y_mm']}]]) + "
                f"autoroute_nets(['{net_name}'])"
            )
        if shovable_blockers:
            co = [net_name] + shovable_blockers[:2]
            actions.append(
                f"Option B (Shove blocking signal trace(s)): autoroute_nets({co}, rip_existing=True, bus=True, via_cost=3500)"
            )
        if has_gnd_stitch_blocker:
            actions.append(
                "Option C (Clear blocking GND stitching via): remove the blocking standalone GND via in that area, then autoroute_nets."
            )

        reports.append(
            {
                "net": net_name,
                "airwire_count": len(airwires),
                "endpoints": ep_reports,
                "recommended_actions": actions,
            }
        )
    return reports


def diagnose_unrouted_net(net_name: str = "") -> str:
    """Inspect WHY one or more nets failed to route: lists exact blocking tracks/vias within 2.2mm,
    clear 2-layer via-escape coordinates (`open_via_escape_sites`), and concrete human-style fix options
    (short escape stub + via, shove/co-route blocking trace, or clear blocking GND stitching via).

    Args:
        net_name: Optional specific net name to diagnose (e.g. 'Dosing_2'). If empty, diagnoses all unrouted nets.
    """
    _, board = connect()
    proj_rules = load_project_rules_dict(board)
    clr = max(0.2, float(proj_rules["rules"]["min_clearance_mm"]))
    v_diam = max(0.6, float(proj_rules["rules"]["min_via_diameter_mm"]))
    targets = {net_name.strip()} if net_name and net_name.strip() else None
    diags = _diagnose_unrouted_endpoints(board, target_nets=targets, clearance_mm=clr, via_diam_mm=v_diam)
    return json.dumps(
        {
            "board": board.name,
            "diagnosed_count": len(diags),
            "unrouted_diagnostics": diags,
        },
        separators=(",", ":"),
    )


_PLANE_POWER_RE = re.compile(
    r"^(\+?3\.?3v|\+?5v|\+?12v|\+?24v|\+?batt|vcc|vdd|vbat|vbus|vin|vout|gnd.*|agnd|dgnd|pgnd|vss)$",
    re.IGNORECASE,
)


def _detect_poured_plane_layers(board) -> set[str]:
    """Identify inner copper layers whose aggregate poured zone area covers >= 25% of the board.

    Handles both single full-board planes (e.g. GND) AND split multi-net power planes
    (e.g. In1.Cu holding +BATT + VSU + VSW + VSV on a 4-layer motor controller).
    """
    try:
        n_cu = int(board.get_copper_layer_count())
    except Exception:
        return set()
    if n_cu <= 2:
        return set()
    inner_names = {f"In{i}.Cu" for i in range(1, n_cu - 1)}
    plane_layers: set[str] = set()
    try:
        from tools.ipc_client import get_board_bounds_mm
        bx0, by0, bx1, by1 = get_board_bounds_mm(board)
        b_area = max((bx1 - bx0) * (by1 - by0), 1.0)
        area_by_layer: dict[str, float] = {}
        for z in board.get_zones():
            znet = z.net.name if getattr(z, "net", None) and z.net.name else ""
            if not znet:
                continue
            bb = board.get_item_bounding_box(z)
            if not bb:
                continue
            z_area = to_mm(bb.size.x) * to_mm(bb.size.y)
            for lid in getattr(z, "layers", []) or []:
                ln = board.get_layer_name(int(lid))
                if ln in inner_names:
                    area_by_layer[ln] = area_by_layer.get(ln, 0.0) + z_area
        for ln, total_a in area_by_layer.items():
            if total_a >= 0.25 * b_area:
                plane_layers.add(ln)
    except Exception:
        pass
    return plane_layers


def _auto_signal_layers(board) -> list[str]:
    """Return usable copper signal layers (excluding poured inner plane layers unless signal tracks already live there)."""
    try:
        n_cu = int(board.get_copper_layer_count())
    except Exception:
        n_cu = 2
    if n_cu <= 2:
        return ["F.Cu", "B.Cu"]

    inner_names = [f"In{i}.Cu" for i in range(1, n_cu - 1)]
    plane_layers = _detect_poured_plane_layers(board)
    signal_track_layers: set[str] = set()
    try:
        for tr in board.get_tracks():
            if isinstance(tr, Track):
                ln = board.get_layer_name(int(tr.layer))
                tnet = tr.net.name if tr.net and tr.net.name else ""
                if ln in inner_names and tnet and not _PLANE_POWER_RE.match(tnet):
                    signal_track_layers.add(ln)
    except Exception:
        pass

    chosen_inner = [ln for ln in inner_names if (ln not in plane_layers) or (ln in signal_track_layers)]
    return ["F.Cu", *chosen_inner, "B.Cu"]


def _resolve_routing_via_floor(
    proj_rules: dict[str, Any],
    via_size_mm: float,
    via_drill_mm: float,
) -> tuple[float, float, dict[str, Any]]:
    """Clamp requested via dimensions ONLY to the board's actual KiCad DRC floor (min drill + 2x min annular ring),
    NOT the interactive Default NetClass diameter (e.g. 0.8/0.4 mm when DRC allows 0.6/0.3 or 0.5/0.3 mm).
    """
    r = proj_rules["rules"]
    min_drill = float(r.get("min_via_drill_mm", 0.25))
    min_annular = float(r.get("min_via_annular_width_mm", 0.125))
    min_diam = float(r.get("min_via_diameter_mm", 0.5))
    eff_drill = round(max(float(via_drill_mm), min_drill), 4)
    annular_floor = round(eff_drill + 2.0 * min_annular, 4)
    eff_size = round(max(float(via_size_mm), min_diam, annular_floor), 4)
    clamped: dict[str, Any] = {}
    if eff_size > float(via_size_mm) + 1e-6:
        clamped["via_size_mm"] = {
            "requested": round(float(via_size_mm), 4),
            "clamped_to": eff_size,
            "reason": f"board_drc_floor(min_diam={min_diam}, drill+2*annular={annular_floor})",
        }
    if eff_drill > float(via_drill_mm) + 1e-6:
        clamped["via_drill_mm"] = {
            "requested": round(float(via_drill_mm), 4),
            "clamped_to": eff_drill,
            "reason": f"board_drc_min_drill({min_drill})",
        }
    return eff_size, eff_drill, clamped


def _min_target_pad_pitch_mm(board, allowed_nets: set[str]) -> float | None:
    """Compute the tightest center-to-center neighbor pad pitch among footprints touched by `allowed_nets`."""
    if not allowed_nets:
        return None
    allow_low = {n.lower() for n in allowed_nets if n}
    min_pitch: float | None = None
    try:
        for fp in board.get_footprints():
            if not fp.definition or len(fp.definition.pads) < 3:
                continue
            pads = list(fp.definition.pads)
            hit_pts: list[tuple[float, float]] = []
            all_pts: list[tuple[float, float]] = []
            for p in pads:
                px, py = to_mm(p.position.x), to_mm(p.position.y)
                all_pts.append((px, py))
                pn = p.net.name.lower() if p.net and p.net.name else ""
                if pn in allow_low:
                    hit_pts.append((px, py))
            if not hit_pts:
                continue
            for hx, hy in hit_pts:
                best = 999.0
                for ox, oy in all_pts:
                    d = math.hypot(hx - ox, hy - oy)
                    if 0.05 < d < best:
                        best = d
                if best < 999.0 and (min_pitch is None or best < min_pitch):
                    min_pitch = best
    except Exception:
        return None
    return round(min_pitch, 4) if min_pitch is not None else None


# ---------------------------------------------------------------------------
# Speed caches: fingerprint-keyed DRC-gate reuse, refill skipping, fail-fast memo
# ---------------------------------------------------------------------------

_GATE_CACHE_MAX = 8
_FAIL_MEMO_MAX = 64
_ROUTE_CACHE: dict[str, Any] = {
    "last_refill_fp": None,
    "gate": collections.OrderedDict(),
    "fail_memo": collections.OrderedDict(),
}


def reset_autoroute_caches() -> None:
    """Drop every autoroute speed cache (gate results, refill fingerprint, fail-fast memo, session cache)."""
    _ROUTE_CACHE["last_refill_fp"] = None
    _ROUTE_CACHE["gate"] = collections.OrderedDict()
    _ROUTE_CACHE["fail_memo"] = collections.OrderedDict()
    with _ROUTER_CACHE_LOCK:
        _ROUTER_SESSION_CACHE.clear()
        _PCB_DATA_CACHE.clear()
        _PCB_SHA_CACHE.clear()


def _iu(v: Any) -> str:
    try:
        return str(int(v))
    except Exception:
        return str(v)


def _live_copper_fingerprint(board) -> str:
    """Cheap, order-independent hash of everything the copper DRC gate depends on.

    Covers tracks/arcs (net, layer, width, endpoints), vias, footprint placement + pad nets,
    zone outlines/nets/layers (NOT zone fills, so a refill alone keeps the fingerprint stable),
    and the mtimes of the sibling .kicad_pro/.kicad_dru rule files. Returns "" on failure
    (an empty fingerprint never hits any cache).
    """
    try:
        items: list[str] = [f"board:{getattr(board, 'name', '')}"]
        for tr in board.get_tracks():
            net = tr.net.name if getattr(tr, "net", None) and tr.net.name else ""
            parts = ["T", type(tr).__name__, net, _iu(getattr(tr, "layer", "")), _iu(getattr(tr, "width", 0))]
            for attr in ("start", "mid", "end"):
                v = getattr(tr, attr, None)
                if v is not None and hasattr(v, "x"):
                    parts += [_iu(v.x), _iu(v.y)]
            items.append("|".join(parts))
        for v in board.get_vias():
            net = v.net.name if getattr(v, "net", None) and v.net.name else ""
            items.append(
                "|".join(
                    [
                        "V",
                        net,
                        _iu(v.position.x),
                        _iu(v.position.y),
                        _iu(getattr(v, "diameter", 0)),
                        _iu(getattr(v, "drill_diameter", 0)),
                    ]
                )
            )
        for fp in board.get_footprints():
            ref = ""
            try:
                ref = fp.reference_field.text.value
            except Exception:
                pass
            try:
                ori = round(float(fp.orientation.degrees), 3)
            except Exception:
                ori = 0.0
            pad_parts: list[str] = []
            try:
                for p in fp.definition.pads if fp.definition else []:
                    pad_parts.append(f"{p.number}:{p.net.name if p.net and p.net.name else ''}")
            except Exception:
                pass
            items.append(
                "|".join(["F", ref, _iu(fp.position.x), _iu(fp.position.y), str(ori), _iu(getattr(fp, "layer", ""))])
                + "|" + ",".join(sorted(pad_parts))
            )
        try:
            zones = list(board.get_zones() or [])
        except Exception:
            zones = []
        for z in zones:
            zparts = ["Z", str(getattr(z, "name", ""))]
            try:
                zparts.append(z.net.name if z.net else "")
            except Exception:
                pass
            try:
                zparts.append(",".join(_iu(lv) for lv in (z.layers or [])))
            except Exception:
                pass
            try:
                outline = z.outline
                pr = getattr(outline, "proto", None)
                if pr is not None and hasattr(pr, "SerializeToString"):
                    zparts.append(hashlib.sha1(pr.SerializeToString(deterministic=True)).hexdigest())
                else:
                    zparts.append(str(outline))
            except Exception:
                pass
            items.append("|".join(zparts))
        try:
            from tools.ipc_client import get_board_file_path

            real = get_board_file_path(board)
            if real is not None:
                for ext in (".kicad_pro", ".kicad_dru"):
                    sib = real.with_suffix(ext)
                    if sib.exists():
                        items.append(f"R|{ext}|{sib.stat().st_mtime_ns}")
        except Exception:
            pass
        h = hashlib.sha1()
        for s in sorted(items):
            h.update(s.encode("utf-8", errors="replace"))
            h.update(b"\x00")
        return h.hexdigest()
    except Exception:
        return ""


def _gate_cache_get(fp: str, fast: bool, zones_fresh: bool, need_islands: bool) -> dict[str, Any] | None:
    if not fp:
        return None
    ent = _ROUTE_CACHE["gate"].get((fp, bool(fast), bool(zones_fresh)))
    if ent is None:
        return None
    if need_islands and ent.get("zone_islands") is None:
        return None
    return ent


def _gate_cache_put(
    fp: str,
    fast: bool,
    zones_fresh: bool,
    shorts: int,
    crossings: int,
    clearances: int,
    unconn_by_net: dict[str, int],
    zone_islands: dict | None,
) -> None:
    if not fp:
        return
    cache = _ROUTE_CACHE["gate"]
    key = (fp, bool(fast), bool(zones_fresh))
    cache[key] = {
        "shorts": int(shorts),
        "crossings": int(crossings),
        "clearances": int(clearances),
        "unconn_by_net": dict(unconn_by_net or {}),
        "zone_islands": zone_islands,
    }
    cache.move_to_end(key)
    while len(cache) > _GATE_CACHE_MAX:
        cache.popitem(last=False)


def _route_params_key(**params: Any) -> str:
    return json.dumps(params, sort_keys=True, default=str)


def _fail_memo_get(fp: str, params_key: str) -> set[str]:
    if not fp:
        return set()
    return set(_ROUTE_CACHE["fail_memo"].get((fp, params_key)) or set())


def _fail_memo_put(fp: str, params_key: str, failed: list[str] | set[str]) -> None:
    if not fp:
        return
    memo = _ROUTE_CACHE["fail_memo"]
    key = (fp, params_key)
    memo[key] = {str(n).lower() for n in failed if n}
    memo.move_to_end(key)
    while len(memo) > _FAIL_MEMO_MAX:
        memo.popitem(last=False)


def _gate_from_drc_report(
    rep: dict[str, Any], ignore_zone_items: bool = False
) -> tuple[int, int, int, dict[str, int], list[dict[str, Any]]]:
    """Count copper errors + per-net unconnected items from a kicad-cli DRC JSON report.

    `ignore_zone_items=True` (fast wave mode, zones NOT refilled) skips violations that involve
    a zone fill, since stale fills would otherwise flag every fresh track as a false short.
    """
    shorts = crossings = clearances = 0
    samples: list[dict[str, Any]] = []
    for v in rep.get("violations") or []:
        if v.get("severity") != "error":
            continue
        vt = v.get("type", "")
        if vt not in ("shorting_items", "tracks_crossing", "clearance", "items_not_allowed"):
            continue
        descs = [str(it.get("description", "")) for it in (v.get("items") or [])]
        if ignore_zone_items and vt != "items_not_allowed" and any(d.lstrip().lower().startswith("zone") for d in descs):
            continue
        if vt == "shorting_items":
            shorts += 1
        elif vt == "tracks_crossing":
            crossings += 1
        else:
            clearances += 1
        if len(samples) < 10:
            samples.append({"type": vt, "description": v.get("description", ""), "items": descs[:2]})
    unconn_by_net: dict[str, int] = {}
    for item in rep.get("unconnected_items") or []:
        net_label = ""
        for sub in item.get("items") or []:
            sd = str(sub.get("description", ""))
            if "[" in sd and "]" in sd:
                net_label = sd.split("[")[-1].split("]")[0].strip()
                break
        if net_label:
            unconn_by_net[net_label] = unconn_by_net.get(net_label, 0) + 1
    return (shorts, crossings, clearances, unconn_by_net, samples)


def _extract_keepout_polys(pcb_txt: str) -> list[dict[str, Any]]:
    """Extract board + embedded-footprint keepout polygons with layer filter and track/via flags."""
    if not pcb_txt:
        return []
    out: list[dict[str, Any]] = []
    xy_re = re.compile(r"\(xy\s+([-\d.]+)\s+([-\d.]+)\)")
    lyrs_re = re.compile(r"\(layers\s+([^)]+)\)")
    lyr_re = re.compile(r'\(layer\s+"([^"]+)"\)')
    q_re = re.compile(r'"([^"]+)"')
    idx = 0
    while True:
        pos = pcb_txt.find("(zone", idx)
        if pos < 0:
            break
        depth = 0
        end = pos
        for k in range(pos, len(pcb_txt)):
            ch = pcb_txt[k]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    end = k + 1
                    break
        blk = pcb_txt[pos:end]
        idx = end
        if "(keepout" not in blk:
            continue
        no_tracks = "(tracks not_allowed)" in blk
        no_vias = "(vias not_allowed)" in blk
        if not (no_tracks or no_vias):
            continue
        ps = blk.find("(polygon")
        if ps < 0:
            continue
        pts = [(float(mx), float(my)) for mx, my in xy_re.findall(blk[ps:])]
        if len(pts) < 3:
            continue
        head = blk[:ps]
        lyrs_set: set[str] | None = set()
        ml = lyrs_re.search(head)
        if ml:
            tokens = q_re.findall(ml.group(1))
            if any("*" in t or "F&B" in t for t in tokens):
                lyrs_set = None
            else:
                lyrs_set = set(tokens)
        else:
            m1 = lyr_re.search(head)
            if m1:
                t = m1.group(1)
                lyrs_set = None if ("*" in t or "F&B" in t) else {t}
            else:
                lyrs_set = None
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        out.append(
            {
                "bbox": (min(xs), min(ys), max(xs), max(ys)),
                "pts": pts,
                "layers": lyrs_set,
                "no_tracks": no_tracks,
                "no_vias": no_vias,
            }
        )
    return out


def _seg_hits_keepouts(
    p1: tuple[float, float],
    p2: tuple[float, float],
    layer_name: str,
    hw: float,
    ko_polys: list[dict[str, Any]],
) -> bool:
    """True if segment p1->p2 on `layer_name` enters or clears inside any track-blocking keepout polygon."""
    if not ko_polys:
        return False
    from tools.codesign import _point_in_poly

    pad = hw + 0.02
    sx0, sx1 = min(p1[0], p2[0]) - pad, max(p1[0], p2[0]) + pad
    sy0, sy1 = min(p1[1], p2[1]) - pad, max(p1[1], p2[1]) + pad
    samples = [
        (p1[0] + (p2[0] - p1[0]) * t, p1[1] + (p2[1] - p1[1]) * t)
        for t in (0.25, 0.5, 0.75, 1.0)
    ]
    for k in ko_polys:
        if not k.get("no_tracks"):
            continue
        lyrs = k.get("layers")
        if lyrs is not None and layer_name not in lyrs:
            continue
        bx0, by0, bx1, by1 = k["bbox"]
        if sx1 < bx0 or sx0 > bx1 or sy1 < by0 or sy0 > by1:
            continue
        pts = k["pts"]
        if any(_point_in_poly(qx, qy, pts) for qx, qy in samples):
            return True
        for a, b in zip(pts, pts[1:] + pts[:1]):
            if not _seg_seg_clearance_ok(p1, p2, a, b, pad):
                return True
    return False


def _via_hits_keepouts(vx: float, vy: float, v_rad: float, ko_polys: list[dict[str, Any]]) -> bool:
    """True if a through-via at (vx, vy) lands inside/too close to any via-blocking keepout polygon."""
    if not ko_polys:
        return False
    from tools.codesign import _point_in_poly

    pad = v_rad + 0.05
    for k in ko_polys:
        if not k.get("no_vias"):
            continue
        bx0, by0, bx1, by1 = k["bbox"]
        if vx + pad < bx0 or vx - pad > bx1 or vy + pad < by0 or vy - pad > by1:
            continue
        pts = k["pts"]
        if _point_in_poly(vx, vy, pts):
            return True
        for a, b in zip(pts, pts[1:] + pts[:1]):
            if _pt_seg_dist(vx, vy, a[0], a[1], b[0], b[1]) < pad:
                return True
    return False


# ---------------------------------------------------------------------------
# Net ordering (power trunks first, then diff pairs, then signals)
# ---------------------------------------------------------------------------

_POWER_NET_RE = re.compile(
    r"^(\+?\d+(\.\d+)?v\d*|\+?\d+v\d+|\+?batt?|vcc.*|vdd.*|vbat.*|vbus|vin.*|vout.*|vsys|vmot.*|vsw|sw_?node|gnd.*|agnd|dgnd|pgnd|vss|vee|vpp)$",
    re.IGNORECASE,
)


def _diff_pair_base(net_name: str, all_lower: set[str]) -> str | None:
    """Return the shared base name if `net_name` has a complementary partner in `all_lower`."""
    n = net_name.strip()
    pairs = (("+", "-"), ("_P", "_N"), ("P", "N"), ("_DP", "_DM"))
    low = n.lower()
    for a, b in pairs:
        for mine, other in ((a, b), (b, a)):
            if low.endswith(mine.lower()) and len(low) > len(mine):
                base = low[: -len(mine)]
                if (base + other.lower()) in all_lower:
                    return base
    return None


def order_nets_for_routing(net_names: list[str], proj_rules: dict[str, Any] | None = None) -> list[str]:
    """Sort nets for routing: wide power trunks first (netclass width desc), then diff pairs, then signals.

    Pure function. A net is a power trunk when its resolved NetClass track width is wider than the
    narrowest width in the batch, or its name looks like a supply/ground rail. Diff pairs are nets with a
    complementary partner in the batch (X+/X-, X_P/X_N, XP/XN, X_DP/X_DM) and are kept adjacent.
    Signals keep the caller's original relative order.
    """
    names = [n for n in (net_names or []) if n]
    if not names:
        return []
    widths: dict[str, float] = {}
    for n in names:
        w = 0.0
        if proj_rules:
            try:
                w = float(resolve_net_rule(proj_rules, n).get("track_width_mm", 0.0) or 0.0)
            except Exception:
                w = 0.0
        widths[n] = w
    base_w = min(widths.values()) if widths else 0.0
    all_lower = {n.lower() for n in names}

    def _key(item: tuple[int, str]) -> tuple:
        idx, n = item
        w = widths.get(n, 0.0)
        is_pwr = (w > base_w + 0.01) or bool(_POWER_NET_RE.match(n.strip()))
        if is_pwr:
            return (0, -w, idx)
        base = _diff_pair_base(n, all_lower)
        if base is not None:
            first_idx = min(i for i, m in enumerate(names) if _diff_pair_base(m, all_lower) == base)
            return (1, first_idx, idx)
        return (2, idx)

    return [n for _, n in sorted(enumerate(names), key=_key)]


# ---------------------------------------------------------------------------
# Component-body avoidance keepouts (pure geometry + .kicad_pcb rule-area injection)
# ---------------------------------------------------------------------------

_SWITCHER_RE = re.compile(
    r"(LM25\d\d|LM257\d|LM267\d|LM2731|LM3478|MP1584|MP2\d{3}|MP1\d{3}|TPS5\d{3,}|TPS6\d{4}|TPS4\d{4}|XL\d{4}|"
    r"MC34063|AP6\d{3}|RT8\d{3}|SY8\d{3}|AOZ\d{4}|LMR\d{4,}|LT\d{4}|LTC3\d{3}|MT36\d\d|BUCK|BOOST|"
    r"SWITCH(ING)?_?REG|DC-?DC)",
    re.IGNORECASE,
)
_POWER_DIODE_FP_RE = re.compile(r"(SMA|SMB|SMC|DO-?214|DO-?201|DO-?41|DO-?15|PowerDI|SOD-?123F|TO-?277|DPAK|D2PAK)", re.IGNORECASE)
_POWER_DIODE_VAL_RE = re.compile(r"^(SS\d|B\d{3}|SMBJ|SMAJ|SMCJ|MBR|STPS|1N58|1N540|ES\d|US\d|SK\d)", re.IGNORECASE)
_GND_NET_RE = re.compile(r"^(gnd.*|agnd|dgnd|pgnd|vss|earth)$", re.IGNORECASE)
_BODY_TIERS_ALL = ("magnetic", "ic", "passive")
_KP_ZONE_PREFIX = "_kp_body_"


def _classify_body(info: dict[str, Any], inductor_nets: set[str] | None = None) -> str | None:
    """Return the body-keepout tier for a footprint: 'magnetic', 'ic', 'passive' or None.

    magnetic: inductors (L*) and switching regulators (U* whose value/footprint names a buck/boost
              controller, or any large U* (>= 40 mm^2) sharing a non-GND net with an inductor).
    ic:       other ICs/LDOs/op-amps/sensors (U*/IC*/PS*/VR*), crystals (Y*/X*), fuses (F*),
              and power diodes (D* in SMA/SMB/SMC/DO-214/PowerDI/... packages).
    passive:  remaining 2-3 pad parts with a body area >= 2.5 mm^2 (0603 and up).
    """
    ref = str(info.get("ref") or "").strip().upper()
    val = str(info.get("value") or "")
    fpn = str(info.get("footprint") or "")
    pads = info.get("pads") or []
    bbox = info.get("bbox")
    if not ref or not bbox:
        return None
    x0, y0, x1, y1 = bbox
    area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if re.match(r"^L\d", ref):
        return "magnetic"
    if re.match(r"^(U|IC|PS|VR)\d", ref):
        if _SWITCHER_RE.search(val) or _SWITCHER_RE.search(fpn):
            return "magnetic"
        if area >= 40.0 and inductor_nets:
            own = {str(p.get("net") or "").lower() for p in pads if p.get("net")}
            own = {n for n in own if not _GND_NET_RE.match(n)}
            if own & inductor_nets:
                return "magnetic"
        return "ic"
    if re.match(r"^(Y|X|F)\d", ref):
        return "ic"
    if re.match(r"^D\d", ref) and (_POWER_DIODE_FP_RE.search(fpn) or _POWER_DIODE_VAL_RE.search(val)):
        return "ic"
    if 1 <= len(pads) <= 3 and area >= 2.5:
        return "passive"
    return None


def _pad_rect(p: dict[str, Any]) -> tuple[float, float, float, float]:
    x, y = float(p["x"]), float(p["y"])
    hw, hh = float(p.get("hw", 0.4)), float(p.get("hh", 0.4))
    return (x - hw, y - hh, x + hw, y + hh)


def _cut_rect_around(
    rect: tuple[float, float, float, float],
    obstacles: list[tuple[float, float, float, float]],
    margin: float,
    min_size: float = 0.6,
) -> tuple[float, float, float, float] | None:
    """Shrink `rect` until no obstacle (+margin) overlaps it.

    Uses exact max-area branch-and-bound when <= 20 obstacles overlap, with a greedy fallback
    above that. Returns None if no remaining rectangle meets `min_size` on both axes.
    """
    rx0, ry0, rx1, ry1 = rect
    padded = [
        (ox0 - margin, oy0 - margin, ox1 + margin, oy1 + margin)
        for ox0, oy0, ox1, oy1 in obstacles
        if (ox1 + margin) > rx0 and (ox0 - margin) < rx1 and (oy1 + margin) > ry0 and (oy0 - margin) < ry1
    ]
    if not padded:
        return rect if (rx1 - rx0) >= min_size and (ry1 - ry0) >= min_size else None

    if len(padded) <= 20:
        best_rect: tuple[float, float, float, float] | None = None
        best_area = 0.0

        def _search(cx0: float, cy0: float, cx1: float, cy1: float) -> None:
            nonlocal best_rect, best_area
            w, h = cx1 - cx0, cy1 - cy0
            if w < min_size or h < min_size or w * h <= best_area:
                return
            hit = None
            for obs in padded:
                if obs[2] > cx0 and obs[0] < cx1 and obs[3] > cy0 and obs[1] < cy1:
                    hit = obs
                    break
            if hit is None:
                best_rect = (cx0, cy0, cx1, cy1)
                best_area = w * h
                return
            ox0, oy0, ox1, oy1 = hit
            cands = [
                (cx0, cy0, min(cx1, ox0), cy1),
                (max(cx0, ox1), cy0, cx1, cy1),
                (cx0, cy0, cx1, min(cy1, oy0)),
                (cx0, max(cy0, oy1), cx1, cy1),
            ]
            cands.sort(key=lambda c: (c[2] - c[0]) * (c[3] - c[1]), reverse=True)
            for nx0, ny0, nx1, ny1 in cands:
                if (nx1 - nx0) >= min_size and (ny1 - ny0) >= min_size:
                    _search(nx0, ny0, nx1, ny1)

        _search(rx0, ry0, rx1, ry1)
        return best_rect

    x0, y0, x1, y1 = rect
    for ox0, oy0, ox1, oy1 in padded:
        if ox1 <= x0 or ox0 >= x1 or oy1 <= y0 or oy0 >= y1:
            continue
        cands = [
            (x0, y0, min(x1, ox0), y1),
            (max(x0, ox1), y0, x1, y1),
            (x0, y0, x1, min(y1, oy0)),
            (x0, max(y0, oy1), x1, y1),
        ]
        best = None
        best_area = 0.0
        for c in cands:
            w, h = c[2] - c[0], c[3] - c[1]
            if w <= 0 or h <= 0:
                continue
            if w * h > best_area:
                best, best_area = c, w * h
        if best is None:
            return None
        x0, y0, x1, y1 = best
    if (x1 - x0) < min_size or (y1 - y0) < min_size:
        return None
    return (x0, y0, x1, y1)


def compute_body_keepouts(
    infos: list[dict[str, Any]],
    target_nets_lower: set[str],
    copper_layers: list[str] | None = None,
    target_vias: list[tuple[float, float, float]] | None = None,
    tiers: tuple[str, ...] = _BODY_TIERS_ALL,
    magnetic_margin_mm: float = 0.5,
    passive_inset_mm: float = 0.25,
    pad_margin_mm: float = 0.4,
) -> list[dict[str, Any]]:
    """Pure geometry: derive keepout rectangles from footprint body data.

    `infos` items: {ref, value, footprint, layer ('F.Cu'|'B.Cu'), bbox (x0,y0,x1,y1 courtyard mm),
    pads: [{number, net, x, y, hw, hh, smd}]}.

    Rules (target nets = nets routed in this call):
      - magnetic: tracks AND vias blocked on ALL copper layers inside courtyard + magnetic_margin_mm.
      - ic:       tracks blocked on the footprint's own side, vias blocked everywhere in the courtyard.
      - passive:  vias blocked inside the (slightly inset) courtyard.
    Graceful fallback: a footprint touching a target net keeps only its pad-free CORE (the courtyard
    cut back around every own pad) so the target net can still reach its pads; passives touching a
    target net are skipped. Every keepout is also cut back around target-net pads of OTHER footprints
    and existing target-net vias, so overlapping courtyards can never seal off a target pad.
    """
    targets = {str(n).lower() for n in (target_nets_lower or set()) if n}
    layers_all = list(copper_layers or ["F.Cu", "B.Cu"])
    inductor_nets: set[str] = set()
    for info in infos:
        if re.match(r"^L\d", str(info.get("ref") or "").upper()):
            for p in info.get("pads") or []:
                n = str(p.get("net") or "").lower()
                if n and not _GND_NET_RE.match(n):
                    inductor_nets.add(n)
    target_pad_rects: list[tuple[str, tuple[float, float, float, float]]] = []
    for info in infos:
        for p in info.get("pads") or []:
            if str(p.get("net") or "").lower() in targets:
                target_pad_rects.append((str(info.get("ref") or ""), _pad_rect(p)))
    via_rects = [(x - r, y - r, x + r, y + r) for x, y, r in (target_vias or [])]

    out: list[dict[str, Any]] = []
    for info in infos:
        tier = _classify_body(info, inductor_nets)
        if tier is None or tier not in tiers:
            continue
        ref = str(info.get("ref") or "")
        pads = info.get("pads") or []
        own_nets = {str(p.get("net") or "").lower() for p in pads if p.get("net")}
        related = bool(own_nets & targets)
        if related and tier == "passive":
            continue
        x0, y0, x1, y1 = info["bbox"]
        if tier == "magnetic":
            m = float(magnetic_margin_mm)
            rect = (x0 - m, y0 - m, x1 + m, y1 + m)
        elif tier == "passive":
            ins = float(passive_inset_mm)
            rect = (x0 + ins, y0 + ins, x1 - ins, y1 - ins)
        else:
            rect = (x0, y0, x1, y1)
        if rect[2] - rect[0] <= 0 or rect[3] - rect[1] <= 0:
            continue
        obstacles = [r for oref, r in target_pad_rects if oref != ref] + via_rects
        if related:
            obstacles = [_pad_rect(p) for p in pads] + obstacles
        cut = _cut_rect_around(rect, obstacles, pad_margin_mm, min_size=0.5 if tier == "passive" else 0.6)
        if cut is None:
            continue
        side = str(info.get("layer") or "F.Cu")
        if side not in ("F.Cu", "B.Cu"):
            side = "F.Cu"
        val_fp_l = f"{info.get('value') or ''} {info.get('footprint') or ''}".lower()
        is_rf_or_mcu = any(k in val_fp_l for k in ("esp32", "wroom", "wrover", "nrf52", "stm32", "rp2040", "atmega", "mcu"))
        has_high_voltage_power = any(
            re.search(r"(^|[+_/ -])(12v|24v|vin|vbat|vmot|vbus|pvdd)($|[+_/ -])", t)
            for t in targets
        )
        # Check if a related IC has multiple pads sharing the same pin number & target net (e.g. SOT-223 LDO tab + leg)
        same_pin_target = False
        if related:
            pin_net_counts: dict[tuple[str, str], int] = {}
            for p in pads:
                pn = str(p.get("net") or "").lower()
                if pn in targets:
                    k = (str(p.get("number") or ""), pn)
                    pin_net_counts[k] = pin_net_counts.get(k, 0) + 1
                    if pin_net_counts[k] >= 2:
                        same_pin_target = True
                        break
        if tier == "magnetic":
            ko_layers, block_tracks = list(layers_all), True
        elif tier == "ic" and (not related) and is_rf_or_mcu and has_high_voltage_power:
            # Never route noisy high-current power trunks (+12V/VIN/VBAT/VMOT) under an MCU/RF module on ANY layer!
            ko_layers, block_tracks = list(layers_all), True
        elif tier == "ic":
            ko_layers, block_tracks = [side], (not same_pin_target)
        else:
            ko_layers, block_tracks = [side], False
        out.append(
            {
                "ref": ref,
                "tier": tier,
                "mode": "core" if related else "full",
                "layers": ko_layers,
                "block_tracks": block_tracks,
                "block_vias": True,
                "rect": tuple(round(c, 3) for c in cut),
            }
        )
    return out


def _keepout_zone_sexpr(ko: dict[str, Any]) -> str:
    import uuid as _uuid

    kx0, ky0, kx1, ky1 = ko["rect"]
    kind = "core" if ko.get("mode") == "core" else "avoid"
    layers = ko.get("layers") or ["F.Cu"]
    if len(layers) == 1:
        layer_clause = f'\t\t(layer "{layers[0]}")\n'
    else:
        layer_clause = "\t\t(layers " + " ".join(f'"{ln}"' for ln in layers) + ")\n"
    return (
        f"\t(zone\n"
        f"\t\t(net 0)\n"
        f'\t\t(net_name "")\n'
        f"{layer_clause}"
        f'\t\t(uuid "{_uuid.uuid4()}")\n'
        f'\t\t(name "{_KP_ZONE_PREFIX}{kind}_{ko["ref"]}")\n'
        f"\t\t(hatch edge 0.5)\n"
        f"\t\t(connect_pads (clearance 0))\n"
        f"\t\t(min_thickness 0.25)\n"
        f"\t\t(keepout\n"
        f"\t\t\t(tracks {'not_allowed' if ko.get('block_tracks') else 'allowed'})\n"
        f"\t\t\t(vias {'not_allowed' if ko.get('block_vias', True) else 'allowed'})\n"
        f"\t\t\t(pads allowed)\n"
        f"\t\t\t(copperpour allowed)\n"
        f"\t\t\t(footprints allowed)\n"
        f"\t\t)\n"
        f"\t\t(polygon (pts (xy {kx0:.3f} {ky0:.3f}) (xy {kx1:.3f} {ky0:.3f}) "
        f"(xy {kx1:.3f} {ky1:.3f}) (xy {kx0:.3f} {ky1:.3f})))\n"
        f"\t)\n"
    )


def _strip_kp_zones(pcb_text: str) -> str:
    """Remove every temporary `_kp_body_*` keepout zone block (balanced-paren scan)."""
    out: list[str] = []
    i = 0
    n = len(pcb_text)
    while True:
        j = pcb_text.find("(zone", i)
        if j < 0:
            out.append(pcb_text[i:])
            break
        nxt = pcb_text[j + 5 : j + 6]
        if nxt and not (nxt.isspace() or nxt == ")"):
            out.append(pcb_text[i : j + 5])
            i = j + 5
            continue
        depth = 0
        k = j
        while k < n:
            c = pcb_text[k]
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    break
            k += 1
        block = pcb_text[j : k + 1]
        if _KP_ZONE_PREFIX in block:
            out.append(pcb_text[i:j])
        else:
            out.append(pcb_text[i : k + 1])
        i = k + 1
    return "".join(out)


_FP_REF_RE = re.compile(
    r'\(\s*(?:property\s+"Reference"|fp_text\s+reference)\s+"([^"]+)"',
    re.IGNORECASE,
)
_DEFERRED_TP_REF_RE = re.compile(r"^TP\d*$", re.IGNORECASE)


def _strip_footprints_from_pcb_text(pcb_text: str, refs_to_strip: set[str]) -> str:
    """Remove top-level `(footprint ...)` blocks matching `refs_to_strip` (balanced-paren + quote scan)."""
    refs_lower = {str(r).strip().lower() for r in (refs_to_strip or set()) if str(r).strip()}
    if not refs_lower:
        return pcb_text
    out: list[str] = []
    i = 0
    n = len(pcb_text)
    while True:
        j = pcb_text.find("(footprint", i)
        if j < 0:
            out.append(pcb_text[i:])
            break
        nxt = pcb_text[j + 10 : j + 11]
        if nxt and not (nxt.isspace() or nxt in ('"', "(")):
            out.append(pcb_text[i : j + 10])
            i = j + 10
            continue
        depth = 0
        k = j
        in_str = False
        esc = False
        while k < n:
            c = pcb_text[k]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            else:
                if c == '"':
                    in_str = True
                elif c == "(":
                    depth += 1
                elif c == ")":
                    depth -= 1
                    if depth == 0:
                        break
            k += 1
        block = pcb_text[j : k + 1]
        m = _FP_REF_RE.search(block)
        if m and m.group(1).strip().lower() in refs_lower:
            out.append(pcb_text[i:j])
        else:
            out.append(pcb_text[i : k + 1])
        i = k + 1
    return "".join(out)


def _scan_offboard_pads(
    board: Any,
    target_patterns: list[str] | None = None,
    pad_subsets: dict[str, list[str]] | None = None,
) -> tuple[set[str], list[str]]:
    """Inspect pads outside Edge.Cuts.

    Returns `(deferred_offboard_tps, non_tp_offboard_hits)` where single-pad `TP*` footprints
    outside Edge.Cuts are treated as intentionally deferred test points (stripped before routing
    so power/signal routing is never blocked while test points wait for `place_test_points`).
    When `pad_subsets` restricts a net to specific `REF.PAD` endpoints, off-board pads outside
    that subset are ignored so local cluster routing works on partially placed boards.
    """
    deferred_tps: set[str] = set()
    offboard_hits: list[str] = []
    try:
        from tools.placement import _get_board_edge_bbox
        edge_bb = _get_board_edge_bbox(board)
    except Exception:
        return deferred_tps, offboard_hits
    if edge_bb is None:
        return deferred_tps, offboard_hits
    ex0, ey0, ex1, ey1 = edge_bb
    pats = [str(n) for n in (target_patterns or []) if n]
    subset_map: dict[str, set[str]] = {}
    if pad_subsets:
        for k, vals in pad_subsets.items():
            if vals:
                subset_map[str(k).strip().lower()] = {str(v).strip().lower() for v in vals if str(v).strip()}

    def _matches_target(net_name: str) -> bool:
        if not net_name or not pats:
            return False
        nl = net_name.lower()
        for pat in pats:
            if any(ch in pat for ch in "*?["):
                if fnmatch.fnmatchcase(nl, pat.lower()):
                    return True
            elif nl == pat.lower() or net_name == pat:
                return True
        return False

    for fp in board.get_footprints():
        if not getattr(fp, "definition", None):
            continue
        fref = fp.reference_field.text.value.strip() if getattr(fp, "reference_field", None) else ""
        pads = list(getattr(fp.definition, "pads", None) or [])
        is_single_tp = bool(_DEFERRED_TP_REF_RE.match(fref)) and len(pads) <= 1
        for p in pads:
            px, py = to_mm(p.position.x), to_mm(p.position.y)
            if ex0 - 0.5 <= px <= ex1 + 0.5 and ey0 - 0.5 <= py <= ey1 + 0.5:
                continue
            if is_single_tp:
                deferred_tps.add(fref)
            else:
                pn = p.net.name if p.net and p.net.name else ""
                if _matches_target(pn):
                    sub = subset_map.get(pn.strip().lower())
                    if sub is not None and f"{fref}.{p.number}".lower() not in sub:
                        continue
                    offboard_hits.append(f"{fref}.{p.number}[{pn}]@({px:.1f},{py:.1f})")
    return deferred_tps, offboard_hits


def _inject_keepouts_into_pcb_text(pcb_text: str, keepouts: list[dict[str, Any]]) -> str:
    base = _strip_kp_zones(pcb_text)
    if not keepouts:
        return base
    end_idx = base.rfind(")")
    if end_idx <= 0:
        return base
    return base[:end_idx] + "\n" + "".join(_keepout_zone_sexpr(k) for k in keepouts) + "\n)\n"


def _courtyard_bbox_mm(fp) -> tuple[float, float, float, float] | None:
    """Union bbox of the footprint's F/B.CrtYd shapes (computed locally, no IPC round-trip)."""
    try:
        from kipy.proto.board.board_types_pb2 import BoardLayer

        crt = {int(BoardLayer.BL_F_CrtYd), int(BoardLayer.BL_B_CrtYd)}
    except Exception:
        return None
    xs: list[float] = []
    ys: list[float] = []
    try:
        for sh in getattr(fp.definition, "shapes", None) or []:
            try:
                if int(getattr(sh, "layer", -1)) not in crt:
                    continue
                bb = sh.bounding_box()
                x0, y0 = to_mm(bb.pos.x), to_mm(bb.pos.y)
                xs += [x0, x0 + to_mm(bb.size.x)]
                ys += [y0, y0 + to_mm(bb.size.y)]
            except Exception:
                continue
    except Exception:
        return None
    if not xs or (max(xs) - min(xs)) < 0.2 or (max(ys) - min(ys)) < 0.2:
        return None
    return (min(xs), min(ys), max(xs), max(ys))


def _collect_body_infos(board) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract per-footprint body info for keepout generation + the flat list of SMD pads."""
    infos: list[dict[str, Any]] = []
    smd_pads: list[dict[str, Any]] = []
    try:
        from tools.placement import _fp_bbox_mm
    except Exception:
        _fp_bbox_mm = None  # type: ignore[assignment]
    for fp in board.get_footprints():
        if not getattr(fp, "definition", None):
            continue
        try:
            ref = fp.reference_field.text.value.strip()
        except Exception:
            ref = ""
        try:
            val = fp.value_field.text.value
        except Exception:
            val = ""
        fpn = ""
        try:
            fid = fp.definition.id
            fpn = str(getattr(fid, "name", "") or fid)
        except Exception:
            pass
        try:
            side = board.get_layer_name(int(fp.layer))
        except Exception:
            side = "F.Cu"
        bbox = _courtyard_bbox_mm(fp)
        if bbox is None and _fp_bbox_mm is not None:
            try:
                bbox = _fp_bbox_mm(board, fp)
            except Exception:
                bbox = None
        pads: list[dict[str, Any]] = []
        for p in fp.definition.pads:
            try:
                px, py = to_mm(p.position.x), to_mm(p.position.y)
            except Exception:
                continue
            hw = hh = 0.4
            try:
                sz = p.padstack.copper_layers[0].size
                hw, hh = to_mm(sz.x) * 0.5, to_mm(sz.y) * 0.5
            except Exception:
                pass
            ang = 0.0
            for getter in (lambda: p.orientation.degrees, lambda: fp.orientation.degrees, lambda: p.padstack.angle.degrees):
                try:
                    ang = float(getter())
                    break
                except Exception:
                    continue
            a = math.radians(ang)
            ca, sa = abs(math.cos(a)), abs(math.sin(a))
            hw, hh = ca * hw + sa * hh, sa * hw + ca * hh
            ptype = str(getattr(p, "pad_type", "") or "")
            th = _pad_is_through_hole(p) or ("PTH" in ptype.upper())
            net = p.net.name if getattr(p, "net", None) and p.net.name else ""
            pd = {"number": str(getattr(p, "number", "")), "net": net, "x": px, "y": py, "hw": hw, "hh": hh, "smd": not th}
            pads.append(pd)
            if not th:
                smd_pads.append({"ref": ref, **pd})
        if bbox is None and pads:
            bbox = (
                min(pd["x"] - pd["hw"] for pd in pads) - 0.3,
                min(pd["y"] - pd["hh"] for pd in pads) - 0.3,
                max(pd["x"] + pd["hw"] for pd in pads) + 0.3,
                max(pd["y"] + pd["hh"] for pd in pads) + 0.3,
            )
        infos.append({"ref": ref, "value": val, "footprint": fpn, "layer": side, "bbox": bbox, "pads": pads})
    return infos, smd_pads


def _target_via_points(board, target_nets_lower: set[str]) -> list[tuple[float, float, float]]:
    pts: list[tuple[float, float, float]] = []
    try:
        for v in board.get_vias():
            if v.net and v.net.name and v.net.name.lower() in target_nets_lower:
                pts.append((to_mm(v.position.x), to_mm(v.position.y), max(0.2, to_mm(v.diameter) / 2.0)))
    except Exception:
        pass
    return pts


def _write_body_keepout_copy(
    in_pcb: Path,
    out_path: Path,
    keepouts: list[dict[str, Any]],
    strip_refs: set[str] | None = None,
) -> bool:
    if not keepouts and not strip_refs:
        return False
    try:
        raw = in_pcb.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    if raw.rfind(")") <= 0:
        return False
    body_txt = _strip_footprints_from_pcb_text(raw, strip_refs) if strip_refs else raw
    out_path.write_text(_inject_keepouts_into_pcb_text(body_txt, keepouts), encoding="utf-8")
    return True


# ---------------------------------------------------------------------------
# Via-in-pad detection
# ---------------------------------------------------------------------------

def find_vias_in_smd_pads(
    vias: list[tuple],
    smd_pads: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return routed vias whose DRILL overlaps any SMD pad copper (any net).

    `vias`: (net, x, y, size, drill) tuples (mm). `smd_pads`: {ref, number, net, x, y, hw, hh}
    axis-aligned half extents (mm). Through-hole pads are never passed in, so vias inside a
    same-net PTH are not flagged.
    """
    hits: list[dict[str, Any]] = []
    for v in vias:
        try:
            vnet, vx, vy, _vsize, vdrill = v[0], float(v[1]), float(v[2]), float(v[3]), float(v[4])
        except Exception:
            continue
        r = max(0.0, vdrill) / 2.0
        for p in smd_pads:
            dx = max(abs(vx - float(p["x"])) - float(p["hw"]), 0.0)
            dy = max(abs(vy - float(p["y"])) - float(p["hh"]), 0.0)
            if math.hypot(dx, dy) < r - 1e-6:
                hits.append(
                    {
                        "net": vnet,
                        "via_mm": [round(vx, 3), round(vy, 3)],
                        "drill_mm": round(vdrill, 3),
                        "pad": f"{p.get('ref', '')}.{p.get('number', '')}",
                        "pad_net": p.get("net", ""),
                    }
                )
                break
    return hits


def _new_vias_for_nets(before_vias: list[tuple], after_vias: list[tuple], nets_lower: set[str]) -> list[tuple]:
    added = collections.Counter(after_vias) - collections.Counter(before_vias)
    return [v for v in added.elements() if str(v[0]).lower() in nets_lower]


def _parse_router_summary(stdout: str) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for line in (stdout or "").splitlines():
        s = line.strip()
        if s.startswith("JSON_SUMMARY:"):
            try:
                summary = json.loads(s[len("JSON_SUMMARY:"):].strip())
            except Exception:
                pass
    return summary


def _router_failed_nets(summary: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for k in ("failed_nets", "failed_single"):
        for n in summary.get(k) or []:
            s = str(n.get("net") if isinstance(n, dict) else n).strip()
            if s and s not in out:
                out.append(s)
    return out


# ---------------------------------------------------------------------------
# In-process persistent Rust RouterSession bridge (Ssbullock/KiCadRoutingTools v0.25+)
# ---------------------------------------------------------------------------

_ROUTER_CACHE_LOCK = threading.RLock()
_ROUTER_SESSION_CACHE: collections.OrderedDict[tuple[Any, ...], Any] = collections.OrderedDict()
_PCB_DATA_CACHE: collections.OrderedDict[str, Any] = collections.OrderedDict()
_PCB_SHA_CACHE: collections.OrderedDict[tuple[str, int, int], str] = collections.OrderedDict()
_ORIG_SUBPROCESS_RUN = subprocess.run


def _fast_pcb_sha256(pcb_path: Path) -> str:
    """Stat-cached SHA-256 of a `.kicad_pcb` file so repeated profile calls never re-hash identical bytes."""
    if not pcb_path.exists():
        return f"missing:{pcb_path}"
    try:
        st = pcb_path.stat()
        skey = (str(pcb_path), int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return hashlib.sha256(pcb_path.read_bytes()).hexdigest()
    with _ROUTER_CACHE_LOCK:
        cached = _PCB_SHA_CACHE.get(skey)
        if cached is not None:
            _PCB_SHA_CACHE.move_to_end(skey)
            return cached
    digest = hashlib.sha256(pcb_path.read_bytes()).hexdigest()
    with _ROUTER_CACHE_LOCK:
        while len(_PCB_SHA_CACHE) >= 16:
            _PCB_SHA_CACHE.popitem(last=False)
        _PCB_SHA_CACHE[skey] = digest
    return digest


def _clone_parsed_pcb_data(base_pcb: Any) -> Any:
    """Create a fast shallow copy of parsed `PCBData` sharing immutable geometry/caches with isolated mutable copper lists."""
    cloned = copy.copy(base_pcb)
    if hasattr(base_pcb, "segments") and isinstance(base_pcb.segments, list):
        cloned.segments = list(base_pcb.segments)
    if hasattr(base_pcb, "vias") and isinstance(base_pcb.vias, list):
        cloned.vias = list(base_pcb.vias)
    return cloned


def _get_or_parse_pcb_data(pcb_path: Path, pcb_sha256: str) -> Any | None:
    """Parse `.kicad_pcb` ONCE per content SHA-256 and return a fast isolated shallow clone for `RouterSession`."""
    with _ROUTER_CACHE_LOCK:
        cached = _PCB_DATA_CACHE.get(pcb_sha256)
        if cached is not None:
            _PCB_DATA_CACHE.move_to_end(pcb_sha256)
            return _clone_parsed_pcb_data(cached)
    try:
        from kicad_parser import parse_kicad_pcb  # type: ignore

        parsed = parse_kicad_pcb(str(pcb_path))
    except Exception:
        return None
    with _ROUTER_CACHE_LOCK:
        while len(_PCB_DATA_CACHE) >= 3:
            _PCB_DATA_CACHE.popitem(last=False)
        _PCB_DATA_CACHE[pcb_sha256] = parsed
    return _clone_parsed_pcb_data(parsed)


def build_soft_penalty_zones_from_body_infos(
    body_infos: list[dict[str, Any]],
    copper_layers: list[str] | None = None,
    *,
    tiers: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Convert footprint body metadata into native Rust SoftPenaltyZone dicts.

    Instead of injecting hard keepouts and running a 2nd relaxed retry pass,
    the Rust A* grid pays a soft detour cost under component bodies and only
    traverses them if no clean path exists:
      - magnetic / switcher: all layers, track_cost=15000, via_cost="block"
      - ic / LDO / diode: own side, track_cost=6000, via_cost="block"
      - passive: own side, track_cost=3000, via_cost="block"
    """
    zones: list[dict[str, Any]] = []
    for info in body_infos or []:
        ref = str(info.get("ref") or "")
        tier = _classify_body(info)
        if tier is None:
            continue
        if tiers is not None and tier not in tiers:
            continue
        bbox = info.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x0, y0, x1, y1 = [float(v) for v in bbox]
        side = str(info.get("side") or info.get("layer") or "F.Cu")
        if tier == "magnetic":
            pad_m = 0.5
            zones.append({
                "min_x": x0 - pad_m,
                "min_y": y0 - pad_m,
                "max_x": x1 + pad_m,
                "max_y": y1 + pad_m,
                "layers": list(copper_layers) if copper_layers else None,
                "track_cost": 15000,
                "via_cost": "block",
                "owner_refs": [ref] if ref else [],
            })
        elif tier == "ic":
            zones.append({
                "min_x": x0,
                "min_y": y0,
                "max_x": x1,
                "max_y": y1,
                "layers": [side],
                "track_cost": 6000,
                "via_cost": "block",
                "owner_refs": [ref] if ref else [],
            })
        elif tier == "passive":
            zones.append({
                "min_x": x0,
                "min_y": y0,
                "max_x": x1,
                "max_y": y1,
                "layers": [side],
                "track_cost": 3000,
                "via_cost": "block",
                "owner_refs": [ref] if ref else [],
            })
    return zones


def _make_router_session_cache_key(
    pcb_path: Path,
    *,
    layers: list[str] | None,
    track_width_mm: float,
    clearance_mm: float,
    via_size_mm: float,
    via_drill_mm: float,
    grid_step_mm: float,
    no_via_in_smd_pad: bool,
    layer_costs: list[float] | None = None,
    pcb_sha256: str | None = None,
) -> tuple[Any, ...]:
    digest = pcb_sha256 if pcb_sha256 is not None else _fast_pcb_sha256(pcb_path)
    lc_key = tuple(round(float(x), 4) for x in layer_costs) if layer_costs is not None else None
    return (
        digest,
        round(float(track_width_mm), 4),
        round(float(clearance_mm), 4),
        round(float(via_size_mm), 4),
        round(float(via_drill_mm), 4),
        round(float(grid_step_mm), 4),
        tuple(layers or ()),
        bool(no_via_in_smd_pad),
        lc_key,
    )


def _snapshot_session_nets(session: Any, net_names: list[str]) -> dict[str, tuple[list[Any], list[Any]]] | None:
    """Capture mutable unlocked copper for `net_names` inside a cached RouterSession before routing."""
    pcb_data = getattr(session, "pcb_data", None)
    name_to_id = getattr(session, "name_to_net_id", None)
    if pcb_data is None or not isinstance(name_to_id, dict) or not hasattr(session, "_restore_net_copper"):
        return None
    snap: dict[str, tuple[list[Any], list[Any]]] = {}
    for n in net_names:
        nid = name_to_id.get(n)
        if nid is None or n in snap:
            continue
        segs = [
            s for s in pcb_data.segments
            if s.net_id == nid and not getattr(s, "locked", False) and not getattr(s, "graphic", False)
        ]
        vias = [v for v in pcb_data.vias if v.net_id == nid and not getattr(v, "locked", False)]
        snap[n] = (segs, vias)
    return snap


def _restore_session_nets(session: Any, snap: dict[str, tuple[list[Any], list[Any]]]) -> bool:
    """Restore any net copper mutated during routing so the cached RouterSession stays 100% faithful to pcb_sha256."""
    pcb_data = getattr(session, "pcb_data", None)
    name_to_id = getattr(session, "name_to_net_id", None)
    if pcb_data is None or not isinstance(name_to_id, dict) or not hasattr(session, "_restore_net_copper"):
        return False
    try:
        for n, (orig_segs, orig_vias) in snap.items():
            nid = name_to_id.get(n)
            if nid is None:
                continue
            cur_segs = [
                s for s in pcb_data.segments
                if s.net_id == nid and not getattr(s, "locked", False) and not getattr(s, "graphic", False)
            ]
            cur_vias = [v for v in pcb_data.vias if v.net_id == nid and not getattr(v, "locked", False)]
            if cur_segs != orig_segs or cur_vias != orig_vias:
                session._restore_net_copper(n, orig_segs, orig_vias)
        return True
    except Exception:
        return False


def _get_or_create_router_session(
    pcb_path: Path | str,
    *,
    layers: list[str] | None = None,
    track_width_mm: float = 0.2,
    clearance_mm: float = 0.2,
    via_size_mm: float = 0.6,
    via_drill_mm: float = 0.3,
    grid_step_mm: float = 0.1,
    via_cost: int = 80,
    soft_penalty_zones: list[dict[str, Any]] | None = None,
    net_widths: dict[str, float] | None = None,
    no_via_in_smd_pad: bool = True,
    neckdown_radius_mm: float = 0.8,
    layer_costs: list[float] | None = None,
    reuse_session: bool = True,
    pcb_sha256: str | None = None,
) -> tuple[Any, bool]:
    krt_py = str(KRT_PY_ROUTER)
    krt_rs = str(KRT_ROOT / "rust_router")
    if krt_py not in sys.path:
        sys.path.insert(0, krt_py)
    if krt_rs not in sys.path:
        sys.path.insert(0, krt_rs)
    from router_session import RouterSession  # type: ignore

    p = Path(pcb_path).resolve()
    digest = pcb_sha256 if pcb_sha256 is not None else _fast_pcb_sha256(p)
    cache_key = _make_router_session_cache_key(
        p,
        layers=layers,
        track_width_mm=track_width_mm,
        clearance_mm=clearance_mm,
        via_size_mm=via_size_mm,
        via_drill_mm=via_drill_mm,
        grid_step_mm=grid_step_mm,
        no_via_in_smd_pad=no_via_in_smd_pad,
        layer_costs=layer_costs,
        pcb_sha256=digest,
    )
    with _ROUTER_CACHE_LOCK:
        session = _ROUTER_SESSION_CACHE.get(cache_key) if reuse_session else None
        cache_hit = session is not None
        if cache_hit:
            _ROUTER_SESSION_CACHE.move_to_end(cache_key)

    if cache_hit:
        sess_lock = getattr(session, "_kp_lock", None)
        if sess_lock is None:
            sess_lock = threading.RLock()
            try:
                session._kp_lock = sess_lock
            except Exception:
                pass
        with sess_lock:
            # Reset mutable per-call configuration so earlier calls never leak penalties or widths
            if hasattr(session, "set_soft_penalty_zones"):
                session.set_soft_penalty_zones(soft_penalty_zones or [])
            if hasattr(session, "net_widths") and isinstance(session.net_widths, dict):
                session.net_widths.clear()
                if net_widths:
                    session.net_widths.update({str(k): float(v) for k, v in net_widths.items()})
            if hasattr(session, "neckdown_radius_mm"):
                session.neckdown_radius_mm = float(neckdown_radius_mm)
            if hasattr(session, "config") and hasattr(session.config, "via_cost"):
                session.config.via_cost = int(via_cost)
    else:
        init_kwargs: dict[str, Any] = {
            "layers": layers,
            "track_width": track_width_mm,
            "clearance": clearance_mm,
            "via_size": via_size_mm,
            "via_drill": via_drill_mm,
            "grid_step": grid_step_mm,
            "via_cost": via_cost,
            "no_via_in_smd_pad": no_via_in_smd_pad,
            "soft_penalty_zones": soft_penalty_zones or [],
            "net_widths": net_widths or {},
            "neckdown_radius_mm": neckdown_radius_mm,
        }
        if layer_costs is not None:
            try:
                init_params = inspect.signature(RouterSession.__init__).parameters
            except (TypeError, ValueError):
                init_params = {}
            if "layer_costs" in init_params:
                init_kwargs["layer_costs"] = list(layer_costs)
        parsed_pcb = _get_or_parse_pcb_data(p, digest) if reuse_session else None
        if parsed_pcb is not None and hasattr(RouterSession, "from_pcb_data"):
            session = RouterSession.from_pcb_data(parsed_pcb, source_path=str(p), **init_kwargs)
        else:
            session = RouterSession.from_pcb_file(str(p), **init_kwargs)
        try:
            session._kp_lock = threading.RLock()
        except Exception:
            pass
        if reuse_session:
            with _ROUTER_CACHE_LOCK:
                while len(_ROUTER_SESSION_CACHE) >= 8:
                    _ROUTER_SESSION_CACHE.popitem(last=False)
                _ROUTER_SESSION_CACHE[cache_key] = session
    return session, cache_hit


def route_nets_via_session(
    pcb_path: Path | str,
    net_names: list[str],
    *,
    layers: list[str] | None = None,
    track_width_mm: float = 0.2,
    clearance_mm: float = 0.2,
    via_size_mm: float = 0.6,
    via_drill_mm: float = 0.3,
    grid_step_mm: float = 0.1,
    via_cost: int = 80,
    rip_existing: bool = False,
    net_widths: dict[str, float] | None = None,
    soft_penalty_zones: list[dict[str, Any]] | None = None,
    per_net_soft_penalty_zones: dict[str, list[dict[str, Any]]] | None = None,
    bundle_buses: bool = True,
    no_via_in_smd_pad: bool = True,
    neckdown_radius_mm: float = 0.8,
    cleanup: bool = True,
    layer_costs: list[float] | None = None,
    pad_subsets: dict[str, list[str]] | None = None,
    negotiate: bool = True,
    negotiate_budget_s: float | None = None,
    stage2_soft_penalty_zones: list[dict[str, Any]] | None = None,
    stage2_retry_failed: bool = False,
    reuse_session: bool = True,
) -> dict[str, Any]:
    """Route nets in-process using Ssbullock/KiCadRoutingTools' persistent Rust `RouterSession`.

    Zero subprocess startup, native Rust soft-cost penalty zones + per-net EMI keepouts,
    bus bundling guide corridors, `--no-via-in-smd-pad`, per-net widths with fine-pitch
    pad neck-down, Rust path cleanup + zombie via pruning, and frontier diagnostics.
    """
    p = Path(pcb_path).resolve()
    digest = _fast_pcb_sha256(p) if reuse_session else None
    cache_key = (
        _make_router_session_cache_key(
            p,
            layers=layers,
            track_width_mm=track_width_mm,
            clearance_mm=clearance_mm,
            via_size_mm=via_size_mm,
            via_drill_mm=via_drill_mm,
            grid_step_mm=grid_step_mm,
            no_via_in_smd_pad=no_via_in_smd_pad,
            layer_costs=layer_costs,
            pcb_sha256=digest,
        )
        if reuse_session
        else None
    )
    session, cache_hit = _get_or_create_router_session(
        p,
        layers=layers,
        track_width_mm=track_width_mm,
        clearance_mm=clearance_mm,
        via_size_mm=via_size_mm,
        via_drill_mm=via_drill_mm,
        grid_step_mm=grid_step_mm,
        via_cost=via_cost,
        soft_penalty_zones=soft_penalty_zones,
        net_widths=net_widths,
        no_via_in_smd_pad=no_via_in_smd_pad,
        neckdown_radius_mm=neckdown_radius_mm,
        layer_costs=layer_costs,
        reuse_session=reuse_session,
        pcb_sha256=digest,
    )

    extra_rn_kwargs: dict[str, Any] = {}
    try:
        rn_params = inspect.signature(session.route_nets).parameters
    except (TypeError, ValueError):
        rn_params = {}
    if layer_costs is not None and "layer_costs" in rn_params:
        extra_rn_kwargs["layer_costs"] = list(layer_costs)
    if pad_subsets is not None and "pad_subsets" in rn_params:
        extra_rn_kwargs["pad_subsets"] = pad_subsets
    if "negotiate" in rn_params:
        extra_rn_kwargs["negotiate"] = bool(negotiate)
    if negotiate_budget_s is not None and "negotiate_budget_s" in rn_params:
        extra_rn_kwargs["negotiate_budget_s"] = float(negotiate_budget_s)

    sess_lock = getattr(session, "_kp_lock", None) or contextlib.nullcontext()
    with sess_lock:
        if cache_hit:
            if hasattr(session, "set_soft_penalty_zones"):
                session.set_soft_penalty_zones(soft_penalty_zones or [])
            if hasattr(session, "net_widths") and isinstance(session.net_widths, dict):
                session.net_widths.clear()
                if net_widths:
                    session.net_widths.update({str(k): float(v) for k, v in net_widths.items()})
            if hasattr(session, "neckdown_radius_mm"):
                session.neckdown_radius_mm = float(neckdown_radius_mm)
            if hasattr(session, "config") and hasattr(session.config, "via_cost"):
                session.config.via_cost = int(via_cost)
        pre_snap = _snapshot_session_nets(session, list(net_names)) if reuse_session else None
        try:
            res = session.route_nets(
                net_names,
                rip_existing=rip_existing,
                net_widths=net_widths,
                soft_penalty_zones=soft_penalty_zones or [],
                per_net_soft_penalty_zones=per_net_soft_penalty_zones,
                bundle_buses=bundle_buses,
                via_cost=via_cost,
                cleanup=cleanup,
                neckdown=True,
                **extra_rn_kwargs,
            )
            # Fast in-process Stage-2 retry inside the same RouterSession for ONLY remaining failed net(s):
            # relaxes soft IC/passive body penalties (keeping magnetic/inductor penalties!) + negotiate=True
            # so a single soft-penalty-blocked net resolves in ~0.2-0.5s instead of spawning route.py (9s).
            stage1_failed = list(res.get("failed") or [])
            if stage1_failed and (stage2_retry_failed or stage2_soft_penalty_zones is not None):
                s2_zones = list(stage2_soft_penalty_zones) if stage2_soft_penalty_zones is not None else []
                s2_worth_trying = (
                    len(s2_zones) < len(soft_penalty_zones or [])
                    or (not negotiate and "negotiate" in rn_params)
                    or stage2_retry_failed
                )
                if s2_worth_trying:
                    if hasattr(session, "set_soft_penalty_zones"):
                        session.set_soft_penalty_zones(s2_zones)
                    s2_extra = dict(extra_rn_kwargs)
                    if "negotiate" in rn_params:
                        s2_extra["negotiate"] = True
                    res2 = session.route_nets(
                        stage1_failed,
                        rip_existing=False,
                        net_widths=net_widths,
                        soft_penalty_zones=s2_zones,
                        per_net_soft_penalty_zones=per_net_soft_penalty_zones,
                        bundle_buses=bundle_buses,
                        via_cost=via_cost,
                        cleanup=cleanup,
                        neckdown=True,
                        **s2_extra,
                    )
                    s1_routed = list(res.get("routed") or [])
                    s2_routed = list(res2.get("routed") or [])
                    s2_failed = list(res2.get("failed") or [])
                    s2_recovered = [n for n in s2_routed if n not in s1_routed]
                    merged_routed = list(s1_routed)
                    for rn in s2_routed:
                        if rn not in merged_routed:
                            merged_routed.append(rn)
                    merged_diags = dict(res.get("diagnostics") or {})
                    for rn in s2_routed:
                        merged_diags.pop(rn, None)
                    merged_diags.update(res2.get("diagnostics") or {})
                    res = dict(res)
                    res["routed"] = merged_routed
                    res["failed"] = s2_failed
                    res["segments"] = list(res.get("segments") or []) + list(res2.get("segments") or [])
                    res["vias"] = list(res.get("vias") or []) + list(res2.get("vias") or [])
                    res["diagnostics"] = merged_diags
                    res["elapsed_ms"] = round(
                        float(res.get("elapsed_ms") or 0.0) + float(res2.get("elapsed_ms") or 0.0), 2
                    )
                    res["ok"] = len(s2_failed) == 0
                    res["stage2_retried_nets"] = stage1_failed
                    res["stage2_recovered_nets"] = s2_recovered
        finally:
            if reuse_session and cache_key is not None:
                if pre_snap is None or not _restore_session_nets(session, pre_snap):
                    with _ROUTER_CACHE_LOCK:
                        _ROUTER_SESSION_CACHE.pop(cache_key, None)

    res["session_cache_hit"] = cache_hit
    res["session_init_ms"] = session.init_ms
    return res


def route_diff_pairs_via_session(
    pcb_path: Path | str,
    pairs: list[Any],
    *,
    layers: list[str] | None = None,
    track_width_mm: float = 0.2,
    diff_pair_gap_mm: float = 0.2,
    clearance_mm: float = 0.2,
    via_size_mm: float = 0.6,
    via_drill_mm: float = 0.3,
    grid_step_mm: float = 0.1,
    via_cost: int = 500,
    turn_cost: int = 2000,
    same_net_pad_clearance_mm: float = 0.25,
    rip_existing: bool = False,
    soft_penalty_zones: list[dict[str, Any]] | None = None,
    per_net_soft_penalty_zones: dict[str, list[dict[str, Any]]] | None = None,
    no_via_in_smd_pad: bool = True,
    reuse_session: bool = True,
) -> dict[str, Any]:
    """Route coupled differential pairs in-process via persistent `RouterSession.route_diff_pairs`."""
    p = Path(pcb_path).resolve()
    digest = _fast_pcb_sha256(p) if reuse_session else None
    cache_key = (
        _make_router_session_cache_key(
            p,
            layers=layers,
            track_width_mm=track_width_mm,
            clearance_mm=clearance_mm,
            via_size_mm=via_size_mm,
            via_drill_mm=via_drill_mm,
            grid_step_mm=grid_step_mm,
            no_via_in_smd_pad=no_via_in_smd_pad,
            pcb_sha256=digest,
        )
        if reuse_session
        else None
    )
    session, cache_hit = _get_or_create_router_session(
        p,
        layers=layers,
        track_width_mm=track_width_mm,
        clearance_mm=clearance_mm,
        via_size_mm=via_size_mm,
        via_drill_mm=via_drill_mm,
        grid_step_mm=grid_step_mm,
        via_cost=via_cost,
        soft_penalty_zones=soft_penalty_zones,
        no_via_in_smd_pad=no_via_in_smd_pad,
        reuse_session=reuse_session,
        pcb_sha256=digest,
    )
    if not hasattr(session, "route_diff_pairs"):
        raise AttributeError("RouterSession.route_diff_pairs is not available")

    sess_lock = getattr(session, "_kp_lock", None) or contextlib.nullcontext()
    with sess_lock:
        dp_snap: dict[str, tuple[list[Any], list[Any]]] | None = None
        if reuse_session and hasattr(session, "_resolve_diff_pair_specs"):
            try:
                member_nets: list[str] = []
                for _base, pn, nn in session._resolve_diff_pair_specs(pairs):
                    member_nets.extend([pn, nn])
                dp_snap = _snapshot_session_nets(session, member_nets)
            except Exception:
                dp_snap = None

        try:
            res = session.route_diff_pairs(
                pairs,
                track_width=track_width_mm,
                diff_pair_gap=diff_pair_gap_mm,
                clearance=clearance_mm,
                via_size=via_size_mm,
                via_drill=via_drill_mm,
                via_cost=via_cost,
                turn_cost=turn_cost,
                same_net_pad_clearance=same_net_pad_clearance_mm,
                rip_existing=rip_existing,
                soft_penalty_zones=soft_penalty_zones or [],
                per_net_soft_penalty_zones=per_net_soft_penalty_zones,
            )
        finally:
            if reuse_session and cache_key is not None:
                if dp_snap is None or not _restore_session_nets(session, dp_snap):
                    with _ROUTER_CACHE_LOCK:
                        _ROUTER_SESSION_CACHE.pop(cache_key, None)

    res["session_cache_hit"] = cache_hit
    res["session_init_ms"] = session.init_ms
    return res


def _write_session_copper_to_pcb(
    in_pcb: Path,
    out_pcb: Path,
    segments: list[dict[str, Any]],
    vias: list[dict[str, Any]],
    eff_layers: list[str],
) -> bool:
    """Append session-routed segment/via S-expressions to a temp copy of `in_pcb` for DRC/staging."""
    try:
        if str(KRT_PY_ROUTER) not in sys.path:
            sys.path.insert(0, str(KRT_PY_ROUTER))
        from kicad_writer import generate_segment_sexpr, generate_via_sexpr  # type: ignore

        base_txt = in_pcb.read_text(encoding="utf-8", errors="replace")
        end_i = base_txt.rfind(")")
        if end_i <= 0:
            return False
        nid_map = {
            m.group(2): int(m.group(1))
            for m in re.finditer(r'\(net\s+(\d+)\s+"([^"]+)"\)', base_txt)
        }
        extra_blocks: list[str] = []
        for seg in segments or []:
            extra_blocks.append(
                generate_segment_sexpr(
                    (seg["start_mm"][0], seg["start_mm"][1]),
                    (seg["end_mm"][0], seg["end_mm"][1]),
                    seg["width_mm"],
                    seg["layer"],
                    nid_map.get(seg["net"], 0),
                )
            )
        via_layers = [eff_layers[0], eff_layers[-1]] if eff_layers else ["F.Cu", "B.Cu"]
        for via in vias or []:
            extra_blocks.append(
                generate_via_sexpr(
                    via["x_mm"],
                    via["y_mm"],
                    via["size_mm"],
                    via["drill_mm"],
                    via_layers,
                    nid_map.get(via["net"], 0),
                )
            )
        out_pcb.write_text(base_txt[:end_i] + "\n" + "\n".join(extra_blocks) + "\n)\n", encoding="utf-8")
        return True
    except Exception:
        return False


def autoroute_nets(
    net_names: list[str],
    track_width_mm: float = 0.2,
    clearance_mm: float = 0.2,
    via_size_mm: float = 0.6,
    via_drill_mm: float = 0.3,
    layers: list[str] | None = None,
    rip_existing: bool = False,
    bus: bool = False,
    via_cost: int = 260,
    power_nets: list[str] | None = None,
    power_widths_mm: list[float] | None = None,
    allow_blocker_shove: bool = False,
    allow_escalation: bool = False,
    body_keepouts: bool = True,
    fast: bool = False,
    in_process: bool | None = None,
    emi_avoidance: bool = True,
    bundle_buses: bool = True,
    respect_explicit_width: bool = False,
    allow_via_in_pad: bool = False,
    layer_costs: list[float] | None = None,
    custom_soft_penalty_zones: list[dict[str, Any]] | None = None,
    pad_subsets: dict[str, list[str]] | None = None,
    negotiate: bool = True,
    refill_zones: bool | None = None,
    verify_drc: bool | None = None,
    verbose: bool = False,
) -> str:
    """Obstacle-aware Rust A* autorouting for one or more nets, injected LIVE into KiCad (never saves to disk).

    Batch tip: pass 10-20 signal nets per call (not 2-3). Snapshot/DRC/refill overhead is paid once per
    call, the router orders the batch itself, and when power trunks are mixed with signals the wide trunks
    are routed first (see `order_nets_for_routing`).

    Wave mode: during a multi-call routing wave pass `fast=True` — it skips zone refill and zone-island
    continuity analysis (short/crossing/clearance DRC gating is kept, ignoring stale-fill items). At the
    END of the wave, call `refill_zones` once and run a full DRC (`run_live_drc` / `verify_drc_and_erc`).

    Speed: the pre-route DRC gate is reused from the previous call's post-route gate when the live copper
    fingerprint is unchanged, and the pre-route refill is skipped when nothing changed since the last refill.
    If a net already failed on the identical copper with identical parameters, it is not re-searched
    (`status: "unchanged_failure"`): move a part, change parameters, or pass `allow_blocker_shove=True`.
    The result includes `elapsed_s` per phase (snapshot, drc_pre, route, inject, drc_post, ...).

    Args:
        net_names: List of net names or glob patterns to route.
        track_width_mm: Default trace width in mm (default 0.2).
        clearance_mm: Copper clearance in mm (default 0.2).
        via_size_mm: Via outer diameter in mm (default 0.6).
        via_drill_mm: Via drill diameter in mm (default 0.3).
        layers: Optional copper layers (e.g. ['F.Cu', 'B.Cu']; auto-detects inner signal layers on >=4L boards).
        rip_existing: If True, rips up existing tracks on net_names and cleanly reroutes them.
        bus: If True, enables laminar parallel bus routing.
        via_cost: Via penalty cost in 0.1 mm grid steps (default 260 = 26 mm path equivalent).
        power_nets: Optional list of wider net names to preserve custom trace widths.
        power_widths_mm: Optional matching widths in mm for power_nets.
        allow_blocker_shove: If True, allows co-routing/shoving nearby blocking signal nets if a net fails (default False).
        allow_escalation: If True, allows route.py to downsize vias/tracks to board floors on tight pins (default False).
        body_keepouts: If True (default), unrelated component bodies become temporary router keepouts:
            inductors/switchers block tracks+vias on ALL layers (courtyard +0.5 mm); ICs/LDOs/op-amps/sensors/
            crystals/power diodes block tracks on their own side and vias everywhere; larger 2-terminal parts
            block vias. Nets that fail under keepouts are retried once with magnetics-only keepouts.
        fast: If True, batch wave mode: no zone refill / zone-island analysis (refill + full DRC once at end of wave).
        in_process: If True/False, force or disable in-process Rust RouterSession (default None = auto).
        emi_avoidance: If True (default), apply automatic EMI soft penalty zones for sensitive nets around noisy parts.
        bundle_buses: If True (default), group related bus nets into parallel guide corridors.
        respect_explicit_width: If True and track_width_mm is provided, do not let NetClass rules silently promote width.
        allow_via_in_pad: If True, allow via-in-pad (HDI/VIPPO & thermal pads) instead of rejecting SMD pad vias.
        layer_costs: Optional per-layer cost multipliers matching `layers` (overrides default [1.0, 1.5] / [6.0, 1.0]).
        custom_soft_penalty_zones: Optional list of custom soft-penalty zone dicts (merged with auto EMI zones, or
            replacing them when `emi_avoidance=False`). Dicts with `"net"` or `"nets"` apply per-net.
        pad_subsets: Optional `{net_name: [pad_ref, ...]}` subset routing hint forwarded to RouterSession if supported.
        negotiate: Forwarded to RouterSession if supported (default True).
        verbose: If True, include empty/boilerplate diagnostic arrays and full keepout ref lists in JSON output.
    """
    t_start = time.perf_counter()
    timings: dict[str, float] = {}

    def _tick(phase: str, t0: float) -> None:
        timings[phase] = round(timings.get(phase, 0.0) + (time.perf_counter() - t0), 3)

    def _elapsed() -> dict[str, float]:
        out = dict(timings)
        out["total"] = round(time.perf_counter() - t_start, 3)
        return out

    if not net_names:
        return json.dumps({"status": "error", "error": "Provide at least one net name in net_names."}, separators=(",", ":"))
    krt_err = _ensure_krt_available()
    if krt_err:
        return json.dumps({"status": "error", "error": krt_err}, separators=(",", ":"))

    _, board = connect()
    # Fail-fast guard: refuse nets whose non-TP pads sit outside Edge.Cuts,
    # while collecting intentionally deferred off-board TP* test points to strip from route.py input.
    deferred_offboard_tps: set[str] = set()
    try:
        deferred_offboard_tps, offboard_hits = _scan_offboard_pads(board, net_names, pad_subsets=pad_subsets)
        if offboard_hits:
            return json.dumps(
                {
                    "status": "error",
                    "error": (
                        "Refusing to autoroute nets with pads sitting outside Edge.Cuts "
                        "(Rust A* cannot route off-board). Place these footprints inside the board first "
                        "using `place_offboard_parts` or `replicate_channel`."
                    ),
                    "offboard_pads": offboard_hits[:12],
                },
                separators=(",", ":"),
            )
    except Exception:
        deferred_offboard_tps = set()

    # Enforce project DRC floors from .kicad_pro / .kicad_dru / netclasses:
    # - clearance uses strictest of requested & NetClass/board minimum (KiCad DRC enforces NetClass clearance)
    # - track width uses board minimum track width floor
    # - via size/drill use board DRC floor (min_via_diameter, min_via_drill, drill + 2*min_annular),
    #   NOT the interactive Default NetClass diameter (fixes sd2iec 0.8/0.4 & cogless 0.6/0.3 clamp bugs!)
    proj_rules = load_project_rules_dict(board)
    net_rules = [resolve_net_rule(proj_rules, n) for n in net_names]
    eff_clearance = round(max(float(clearance_mm), *(float(r["clearance_mm"]) for r in net_rules)), 4)
    eff_width = round(max(float(track_width_mm), float(proj_rules["rules"]["min_track_width_mm"])), 4)
    eff_via_size, eff_via_drill, clamped_rules = _resolve_routing_via_floor(proj_rules, via_size_mm, via_drill_mm)
    if eff_clearance > float(clearance_mm) + 1e-6:
        clamped_rules["clearance_mm"] = {"requested": round(float(clearance_mm), 4), "clamped_to": eff_clearance}
    if eff_width > float(track_width_mm) + 1e-6:
        clamped_rules["track_width_mm"] = {"requested": round(float(track_width_mm), 4), "clamped_to": eff_width}

    # Resolve exact + glob-matched target nets (including {slash} <-> / normalization)
    from tools.ipc_client import normalize_net_name, resolve_net_name
    all_board_net_names = [n.name for n in board.get_nets() if n and n.name]
    allowed_nets: set[str] = set()
    resolved_cli_nets: list[str] = []
    expanded_ordered: list[str] = []
    any_unmatched_glob = False
    for pat in net_names:
        if any(ch in pat for ch in "*?["):
            matched_any = False
            pat_norm = normalize_net_name(pat)
            for bn in all_board_net_names:
                if fnmatch.fnmatchcase(bn.lower(), pat.lower()) or fnmatch.fnmatchcase(normalize_net_name(bn), pat_norm):
                    allowed_nets.add(bn)
                    matched_any = True
                    if bn not in expanded_ordered:
                        expanded_ordered.append(bn)
            if not matched_any:
                any_unmatched_glob = True
            resolved_cli_nets.append(pat)
        else:
            canon = resolve_net_name(all_board_net_names, pat)
            allowed_nets.add(canon)
            resolved_cli_nets.append(canon)
            if canon not in expanded_ordered:
                expanded_ordered.append(canon)

    def _stable_param_hash(obj: Any) -> str:
        if obj is None:
            return ""
        raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    params_key = _route_params_key(
        w=eff_width,
        c=eff_clearance,
        vs=eff_via_size,
        vd=eff_via_drill,
        layers=layers,
        rip=rip_existing,
        bus=bus,
        via_cost=via_cost,
        pn=power_nets,
        pw=power_widths_mm,
        shove=allow_blocker_shove,
        esc=allow_escalation,
        body=body_keepouts,
        fast=fast,
        emi=bool(emi_avoidance),
        bundle=bool(bundle_buses),
        in_proc=in_process,
        vip=bool(allow_via_in_pad),
        req_w=bool(respect_explicit_width),
        neg=bool(negotiate),
        cspz=_stable_param_hash(custom_soft_penalty_zones),
        lc=_stable_param_hash(layer_costs),
        psub=_stable_param_hash(pad_subsets),
    )

    t0 = time.perf_counter()
    fp0 = _live_copper_fingerprint(board)
    _tick("fingerprint", t0)

    # Fail-fast: nets that already failed on this exact copper with these exact params are not re-searched.
    memo_failed = _fail_memo_get(fp0, params_key)
    skipped_unchanged: list[str] = sorted(n for n in allowed_nets if n.lower() in memo_failed)
    if skipped_unchanged and not any_unmatched_glob:
        if len(skipped_unchanged) == len(allowed_nets):
            return json.dumps(
                {
                    "status": "unchanged_failure",
                    "nets": net_names,
                    "failed_nets": skipped_unchanged,
                    "failed_count": len(skipped_unchanged),
                    "segments_added": 0,
                    "vias_added": 0,
                    "hint": (
                        "These nets already failed on the identical board copper with identical parameters; "
                        "re-running the Rust A* search would fail again. Move/rotate a blocking part, change "
                        "layers/width/clearance/via_cost, rip a blocker, or retry with allow_blocker_shove=True."
                    ),
                    "elapsed_s": _elapsed(),
                },
                separators=(",", ":"),
            )
        skip_low = {n.lower() for n in skipped_unchanged}
        allowed_nets = {n for n in allowed_nets if n.lower() not in skip_low}
        expanded_ordered = [n for n in expanded_ordered if n.lower() not in skip_low]
        resolved_cli_nets = list(expanded_ordered)
    else:
        skipped_unchanged = []

    # Power-trunk-first ordering: when wide trunks are mixed with signals, hand route.py an explicit
    # trunk-first list with `--ordering original` (otherwise route.py's MPS crossing-conflict order is kept).
    ordering_used = "mps"
    if len(expanded_ordered) > 1 and not bus and not any_unmatched_glob:
        ordered = order_nets_for_routing(expanded_ordered, proj_rules)
        try:
            ow = [float(resolve_net_rule(proj_rules, n).get("track_width_mm", 0.0) or 0.0) for n in ordered]
        except Exception:
            ow = []
        base_w = min(ow) if ow else 0.0
        n_trunks = sum(
            1 for n, w in zip(ordered, ow) if (w > base_w + 0.01) or _POWER_NET_RE.match(n.strip())
        ) if ow else 0
        if 0 < n_trunks < len(ordered):
            resolved_cli_nets = ordered
            ordering_used = "power_trunks_first"

    # Refill stale copper zones BEFORE snapshotting so moved footprints don't sit on stale fills
    # (prevents false-positive in_shorts AND prevents stale F.Cu pours from forcing unnecessary vias).
    # Skipped entirely in fast mode, and skipped when copper is unchanged since the last refill.
    has_zones = False
    # Skip redundant pre-route zone refill (Rust router routes from pads/tracks, not zone fills;
    # post-route refill handles zone updates once after copper is committed).
    zones_refilled_pre = False
    try:
        has_zones = bool(board.get_zones())
    except Exception:
        has_zones = False
    should_refill_zones = (not bool(fast)) if refill_zones is None else bool(refill_zones)
    run_copper_gate = True if verify_drc is None else bool(verify_drc)
    zones_fresh = (not has_zones) or (bool(fp0) and _ROUTE_CACHE["last_refill_fp"] == fp0)
    need_islands = has_zones and should_refill_zones and not fast

    eff_layers = list(layers) if layers else _auto_signal_layers(board)
    poured_plane_layers = _detect_poured_plane_layers(board)
    is_two_layer = int(board.get_copper_layer_count()) <= 2
    eff_layer_costs: list[float] | None = None
    if layer_costs is not None:
        eff_layer_costs = [float(x) for x in layer_costs]
    elif any(lyr in poured_plane_layers for lyr in eff_layers) and any(lyr not in poured_plane_layers for lyr in eff_layers):
        # Strongly penalize routing signals through poured inner power/GND planes (e.g. cogless In1.Cu +BATT)
        eff_layer_costs = [6.0 if lyr in poured_plane_layers else 1.0 for lyr in eff_layers]
    elif is_two_layer and "B.Cu" in poured_plane_layers and eff_layers == ["F.Cu", "B.Cu"]:
        # On 2-layer boards with a B.Cu ground plane, prefer F.Cu while avoiding pointless 2-via hops back to F.Cu
        eff_layer_costs = [1.0, 1.5]

    # Auto-inherit declared KiCad NetClass track widths for every target net (enforces consistent net widths!)
    # Skipped when caller explicitly passes `respect_explicit_width=True` with a `track_width_mm`.
    eff_power_nets: list[str] = list(power_nets or [])
    eff_power_widths: list[float] = [float(w) for w in (power_widths_mm or [])]
    if len(eff_power_nets) != len(eff_power_widths):
        eff_power_nets, eff_power_widths = [], []
    explicit_pwr_lower = {p.lower() for p in eff_power_nets}
    inherited_netclass_widths: dict[str, float] = {}
    min_board_w_nc = float(proj_rules["rules"]["min_track_width_mm"])
    if not (respect_explicit_width and track_width_mm is not None):
        for target_n in sorted(allowed_nets):
            if target_n.lower() in explicit_pwr_lower:
                continue
            orig_nc_w = round(float(resolve_net_rule(proj_rules, target_n).get("track_width_mm", eff_width)), 4)
            nc_w = orig_nc_w
            net_pitch = _min_target_pad_pitch_mm(board, {target_n})
            capped_by_pitch = False
            if net_pitch is not None and net_pitch <= 0.85:
                pitch_cap = round(max(min_board_w_nc, net_pitch - eff_clearance - 0.10), 4)
                if pitch_cap < nc_w - 0.005:
                    nc_w = pitch_cap
                    capped_by_pitch = True
            if orig_nc_w > min_board_w_nc + 0.01 and (nc_w >= eff_width - 0.01 or capped_by_pitch):
                eff_power_nets.append(target_n)
                eff_power_widths.append(nc_w)
                inherited_netclass_widths[target_n] = nc_w

    min_pad_pitch = _min_target_pad_pitch_mm(board, allowed_nets)
    grid_step_mm = 0.05 if (min_pad_pitch is not None and min_pad_pitch <= 0.85) else 0.1
    same_net_pad_clr = 0.25 if grid_step_mm <= 0.05 else 0.35

    # Add 0.015 mm smoothing/45°-diagonal grid-quantization clearance guardband so 0.05 mm grids never fall 4 µm short of DRC
    guardband_mm = 0.015
    route_clearance = round(eff_clearance + guardband_mm, 4)

    # Snapshot pre-route live copper on allowed_nets so post-merge DRC regressions roll back atomically!
    allowed_lower = {n.lower() for n in allowed_nets}
    pre_route_tracks = [
        (tr.net.name, int(tr.layer), to_mm(tr.width), to_mm(tr.start.x), to_mm(tr.start.y), to_mm(tr.end.x), to_mm(tr.end.y))
        for tr in board.get_tracks()
        if isinstance(tr, Track) and tr.net and tr.net.name.lower() in allowed_lower
    ]
    pre_route_vias = [
        (v.net.name, to_mm(v.position.x), to_mm(v.position.y), to_mm(v.diameter), to_mm(v.drill_diameter))
        for v in board.get_vias()
        if v.net and v.net.name.lower() in allowed_lower
    ]

    # Component-body geometry (keepouts + via-in-pad guard) — one footprint pass
    t0 = time.perf_counter()
    body_infos: list[dict[str, Any]] = []
    smd_pads: list[dict[str, Any]] = []
    try:
        body_infos, smd_pads = _collect_body_infos(board)
    except Exception:
        body_infos, smd_pads = [], []
    keepouts: list[dict[str, Any]] = []
    if body_keepouts and body_infos:
        try:
            keepouts = compute_body_keepouts(
                body_infos,
                allowed_lower,
                copper_layers=eff_layers,
                target_vias=_target_via_points(board, allowed_lower),
                pad_margin_mm=round(eff_clearance + eff_width / 2.0 + 0.1, 3),
            )
        except Exception:
            keepouts = []
    _tick("keepouts", t0)

    # Automatic EMI / noise-zone soft keepouts for sensitive signal nets
    per_net_emi_zones: dict[str, list[dict[str, Any]]] = {}
    emi_protection: dict[str, Any] = {
        "noisy_components": [],
        "sensitive_nets": [],
        "emi_soft_zones": 0,
    }
    if emi_avoidance and body_infos:
        try:
            from tools.emi_rules import build_per_net_emi_soft_zones

            per_net_emi_zones, emi_protection = build_per_net_emi_soft_zones(
                expanded_ordered or resolved_cli_nets,
                body_infos,
                eff_layers,
            )
        except Exception:
            per_net_emi_zones = {}

    via_in_pad_rejected: list[dict[str, Any]] = []
    keepout_relaxed_nets: list[str] = []
    gate_cache_hit = False
    in_zone_islands: dict[tuple[str, str], list[dict[str, Any]]] = {}
    t0 = time.perf_counter()
    with temp_board_snapshot(board) as in_pcb:
        out_pcb = in_pcb.parent / f"routed_{in_pcb.name}"
        before_segs, before_vias = _parse_pcb_segments_and_vias(in_pcb)
        _tick("snapshot", t0)

        t0 = time.perf_counter()
        if not run_copper_gate:
            in_shorts = in_crossings = in_clearances = 0
            in_unconn_by_net = {}
        else:
            cached_gate = _gate_cache_get(fp0, fast, zones_fresh, need_islands)
            if cached_gate is not None:
                gate_cache_hit = True
                in_shorts = cached_gate["shorts"]
                in_crossings = cached_gate["crossings"]
                in_clearances = cached_gate["clearances"]
                in_unconn_by_net = dict(cached_gate["unconn_by_net"])
                in_zone_islands = cached_gate.get("zone_islands") or {}
            else:
                in_shorts, in_crossings, in_clearances, in_unconn_by_net, _ = _snapshot_copper_gate(
                    in_pcb, ignore_zone_items=fast
                )
                if need_islands:
                    try:
                        from tools.zones_and_3d import summarize_zone_islands
                        in_zone_islands, _, _ = summarize_zone_islands(in_pcb)
                    except Exception:
                        in_zone_islands = {}
                _gate_cache_put(
                    fp0, fast, zones_fresh, in_shorts, in_crossings, in_clearances, in_unconn_by_net,
                    in_zone_islands if need_islands else None,
                )
        _tick("drc_pre", t0)

        route_engine = "route_py"
        session_frontier_diags: dict[str, Any] = {}
        session_soft_zones_count = 0
        session_fallback_error: str | None = None
        session_stage2_recovered: list[str] = []
        use_in_process = (
            bool(in_process)
            if in_process is not None
            else (
                not allow_blocker_shove
                and not allow_escalation
                and (KRT_PY_ROUTER / "router_session.py").exists()
                and subprocess.run is _ORIG_SUBPROCESS_RUN
            )
        )

        used_session_only = False
        session_after_segs: list[tuple[str, str, float, float, float, float, float]] = []
        session_after_vias: list[tuple[str, float, float, float, float]] = []
        session_routed_nets: list[str] = []
        proc = subprocess.CompletedProcess([], returncode=0, stdout="", stderr="")
        route_summary: dict[str, Any] = {"failed": 0, "failed_nets": [], "failed_single": []}

        if use_in_process:
            t0 = time.perf_counter()
            try:
                soft_zones = (
                    build_soft_penalty_zones_from_body_infos(body_infos, eff_layers)
                    if (body_keepouts and body_infos)
                    else []
                )
                stage2_soft_zones = (
                    build_soft_penalty_zones_from_body_infos(body_infos, eff_layers, tiers=("magnetic",))
                    if (body_keepouts and body_infos)
                    else []
                )
                eff_per_net_zones: dict[str, list[dict[str, Any]]] = {
                    k: list(v) for k, v in per_net_emi_zones.items()
                }
                for cz in custom_soft_penalty_zones or []:
                    if not isinstance(cz, dict):
                        continue
                    cz_targets: list[str] = []
                    if cz.get("nets"):
                        cz_targets = [str(n) for n in cz["nets"] if n]
                    elif cz.get("net"):
                        cz_targets = [str(cz["net"])]
                    if cz_targets:
                        for tn in cz_targets:
                            eff_per_net_zones.setdefault(tn, []).append(cz)
                    else:
                        soft_zones.append(cz)
                        stage2_soft_zones.append(cz)
                session_soft_zones_count = len(soft_zones)
                pw_map = {
                    str(n): float(w)
                    for n, w in zip(eff_power_nets or [], eff_power_widths or [])
                }
                with contextlib.redirect_stdout(io.StringIO()):
                    s_res = route_nets_via_session(
                        in_pcb,
                        resolved_cli_nets,
                        layers=eff_layers,
                        track_width_mm=eff_width,
                        clearance_mm=route_clearance,
                        via_size_mm=eff_via_size,
                        via_drill_mm=eff_via_drill,
                        grid_step_mm=grid_step_mm,
                        via_cost=via_cost,
                        rip_existing=rip_existing,
                        net_widths=pw_map,
                        soft_penalty_zones=soft_zones,
                        per_net_soft_penalty_zones=eff_per_net_zones or None,
                        bundle_buses=bool(bundle_buses or bus),
                        no_via_in_smd_pad=not bool(allow_via_in_pad),
                        neckdown_radius_mm=0.8,
                        cleanup=True,
                        layer_costs=eff_layer_costs,
                        pad_subsets=pad_subsets,
                        negotiate=negotiate,
                        stage2_soft_penalty_zones=stage2_soft_zones,
                        stage2_retry_failed=True,
                    )
                session_routed_nets = list(s_res.get("routed") or [])
                session_failed = list(s_res.get("failed") or [])
                session_frontier_diags = dict(s_res.get("diagnostics") or {})
                session_stage2_recovered = list(s_res.get("stage2_recovered_nets") or [])
                if session_stage2_recovered:
                    for rnet in session_stage2_recovered:
                        if rnet not in keepout_relaxed_nets:
                            keepout_relaxed_nets.append(rnet)

                routed_set_lower = {n.lower() for n in session_routed_nets}
                # Start from before_segs/before_vias (stripping ripped nets if rip_existing)
                session_after_segs = [
                    s for s in before_segs
                    if not (rip_existing and s[0].lower() in routed_set_lower)
                ]
                session_after_vias = [
                    v for v in before_vias
                    if not (rip_existing and v[0].lower() in routed_set_lower)
                ]
                for seg in s_res.get("segments") or []:
                    session_after_segs.append(
                        _canonical_seg_tuple(
                            str(seg["net"]),
                            str(seg["layer"]),
                            float(seg["width_mm"]),
                            float(seg["start_mm"][0]),
                            float(seg["start_mm"][1]),
                            float(seg["end_mm"][0]),
                            float(seg["end_mm"][1]),
                        )
                    )
                for via in s_res.get("vias") or []:
                    session_after_vias.append(
                        _canonical_via_tuple(
                            str(via["net"]),
                            float(via["x_mm"]),
                            float(via["y_mm"]),
                            float(via["size_mm"]),
                            float(via["drill_mm"]),
                        )
                    )

                if (not session_failed) or (fast and not allow_blocker_shove and not allow_escalation):
                    used_session_only = True
                    route_engine = "router_session"
                    route_summary = {
                        "failed": len(session_failed),
                        "failed_nets": list(session_failed),
                        "failed_single": list(session_failed),
                    }
                    proc = subprocess.CompletedProcess(
                        ["RouterSession"],
                        returncode=0,
                        stdout=(
                            f"RouterSession v0.25 routed {len(session_routed_nets)}/{len(resolved_cli_nets)} nets "
                            f"in {s_res.get('elapsed_ms', 0)}ms (cache_hit={s_res.get('session_cache_hit')}, "
                            f"soft_zones={session_soft_zones_count}, failed={len(session_failed)})"
                        ),
                        stderr="",
                    )
                    _tick("route", t0)
                else:
                    # Surgical fallback: let route.py try ONLY the remaining failed net(s), preserving
                    # everything RouterSession already routed in milliseconds!
                    route_engine = "router_session+route_py_fallback"
                    resolved_cli_nets = [n for n in session_failed if n.lower() in allowed_lower] or session_failed
                    # Inject session-routed copper into a staged input PCB so route.py routes around it!
                    if session_routed_nets and (s_res.get("segments") or s_res.get("vias")):
                        try:
                            from kicad_writer import generate_segment_sexpr, generate_via_sexpr  # type: ignore

                            base_txt = in_pcb.read_text(encoding="utf-8", errors="replace")
                            end_i = base_txt.rfind(")")
                            # Map net name -> id from S-expr `(net N "name")`
                            nid_map = {
                                m.group(2): int(m.group(1))
                                for m in re.finditer(r'\(net\s+(\d+)\s+"([^"]+)"\)', base_txt)
                            }
                            extra_blocks = []
                            for seg in s_res.get("segments") or []:
                                extra_blocks.append(
                                    generate_segment_sexpr(
                                        (seg["start_mm"][0], seg["start_mm"][1]),
                                        (seg["end_mm"][0], seg["end_mm"][1]),
                                        seg["width_mm"],
                                        seg["layer"],
                                        nid_map.get(seg["net"], 0),
                                    )
                                )
                            for via in s_res.get("vias") or []:
                                extra_blocks.append(
                                    generate_via_sexpr(
                                        via["x_mm"],
                                        via["y_mm"],
                                        via["size_mm"],
                                        via["drill_mm"],
                                        [eff_layers[0], eff_layers[-1]],
                                        nid_map.get(via["net"], 0),
                                    )
                                )
                            staged_pcb = in_pcb.parent / f"session_staged_{in_pcb.name}"
                            staged_pcb.write_text(
                                base_txt[:end_i] + "\n" + "\n".join(extra_blocks) + "\n)\n",
                                encoding="utf-8",
                            )
                            in_pcb = staged_pcb
                        except Exception as stage_exc:
                            session_fallback_error = f"staging_{type(stage_exc).__name__}: {stage_exc}"
            except Exception as exc:
                session_fallback_error = f"{type(exc).__name__}: {exc}"
                used_session_only = False
                route_engine = "route_py"

        if not used_session_only:
            route_in_pcb = in_pcb
            body_pcb = in_pcb.parent / f"body_guarded_{in_pcb.name}"
            if (keepouts or deferred_offboard_tps) and _write_body_keepout_copy(
                in_pcb, body_pcb, keepouts, strip_refs=deferred_offboard_tps
            ):
                route_in_pcb = body_pcb

            def _build_cmd(src: Path, dst: Path, nets: list[str], with_rip: bool, ordering: str) -> list[str]:
                pwr_lower = {p.lower() for p in eff_power_nets}
                has_pwr_in_call = any(n.lower() in pwr_lower for n in nets)
                allow_esc = bool(allow_escalation) and not has_pwr_in_call
                c = [
                    sys.executable,
                    str(KRT_PY_ROUTER / "route.py"),
                    str(src),
                    "--output",
                    str(dst),
                    "--nets",
                    *nets,
                    "--track-width",
                    str(round(eff_width, 4)),
                    "--clearance",
                    str(route_clearance),
                    "--via-size",
                    str(round(eff_via_size, 4)),
                    "--via-drill",
                    str(round(eff_via_drill, 4)),
                    "--grid-step",
                    str(grid_step_mm),
                    "--via-cost",
                    str(via_cost),
                    "--same-net-pad-clearance",
                    str(same_net_pad_clr),
                    "--turn-cost",
                    "2000",
                    "--quick",
                    "1",
                    "--max-ripup",
                    "2",
                    "--smoothing",
                    "--keep-input-copper",
                    "--escalation",
                    "board" if allow_esc else "off",
                    "--no-fix-drc-settings",
                    "--neckdown-taper-length",
                    "0",
                    "--layers",
                    *eff_layers,
                ]
                if ordering == "power_trunks_first":
                    c.extend(["--ordering", "original"])
                if eff_layer_costs:
                    c.extend(["--layer-costs", *[str(lc) for lc in eff_layer_costs]])
                if with_rip:
                    c.extend(["--rip-existing-nets", *net_names, "--force-reroute"])
                if bus:
                    c.extend(["--bus", "--bus-attraction-bonus", "3000"])
                if eff_power_nets and eff_power_widths and len(eff_power_nets) == len(eff_power_widths):
                    c.extend(["--power-nets", *eff_power_nets])
                    c.extend(["--power-nets-widths", *[str(w) for w in eff_power_widths]])
                return c

            cmd = _build_cmd(route_in_pcb, out_pcb, resolved_cli_nets, rip_existing, ordering_used)

            # Strictly prevent route.py from silently ripping/regrading unrelated pre-existing board nets
            # and disable slow multi-lap rescue/escalation/improvement-gate DRC overhead (we run our own post-merge DRC gate!).
            route_env = os.environ.copy()
            route_env["KICAD_RIP_PREEXISTING"] = "0"
            route_env["KICAD_FINALIZE_RIP"] = "0"
            route_env["KICAD_IMPROVEMENT_GATE"] = "0"
            route_env["KICAD_NET_RESCUE"] = "0"
            route_env["KICAD_TERMINAL_ESCALATION"] = "0"
            if is_two_layer:
                route_env["KICAD_PLANE_FRAGILITY_COST"] = "0"
                route_env["KICAD_POUR_GUARD"] = "0"

            t0 = time.perf_counter()
            # Hard wall-clock budget across primary + retries so a physically blocked net never stalls 3x120s!
            # In fast wave mode, tighten fallback cap from 38s -> 14s so blocked nets return promptly.
            if fast:
                max_route_wall_s = 14.0
            else:
                max_route_wall_s = 55.0 if len(allowed_nets) >= 8 else 38.0
            route_deadline = t0 + max_route_wall_s
            timed_out_budget = False
            primary_min_t = 10.0 if fast else 18.0
            retry_min_t = 6.0 if fast else 10.0
            retry_rem_min = 6.0 if fast else 10.0

            def _run_krt(run_cmd: list[str], run_env: dict[str, str], min_timeout_s: float = 12.0) -> subprocess.CompletedProcess:
                nonlocal timed_out_budget
                rem = route_deadline - time.perf_counter()
                if rem < 4.0:
                    timed_out_budget = True
                    return subprocess.CompletedProcess(run_cmd, returncode=124, stdout="", stderr="wall_budget_exhausted")
                eff_timeout = min(max_route_wall_s, max(min_timeout_s, rem))
                try:
                    return subprocess.run(
                        run_cmd,
                        cwd=str(KRT_ROOT),
                        env=run_env,
                        capture_output=True,
                        text=True,
                        timeout=eff_timeout,
                    )
                except subprocess.TimeoutExpired:
                    timed_out_budget = True
                    return subprocess.CompletedProcess(run_cmd, returncode=124, stdout="", stderr="router_timeout")

            proc = _run_krt(cmd, route_env, min_timeout_s=primary_min_t)
            # If fine-pitch/rotated pads choked on the smoothing guardband or oversized track width, retry cleanly
            # ONLY if we still have >= retry_rem_min left in our wall-clock budget.
            min_board_w = float(proj_rules["rules"]["min_track_width_mm"])
            had_failure = '"failed": 0' not in (proc.stdout or "")
            if out_pcb.exists() and had_failure and not timed_out_budget and (route_deadline - time.perf_counter()) >= retry_rem_min:
                retry_cmd = list(cmd)
                changed_retry = False
                if not respect_explicit_width and min_pad_pitch is not None and min_pad_pitch <= 0.85 and eff_width > min_board_w + 0.01:
                    neck_w = round(max(min_board_w, min(eff_width, min_pad_pitch - eff_clearance - 0.10)), 4)
                    eff_pw_low = {p.lower() for p in eff_power_nets} if eff_power_nets and eff_power_widths else set()
                    if eff_pw_low and all(n.lower() in eff_pw_low for n in allowed_nets):
                        neck_w = round(max(neck_w, min(float(w) for w in eff_power_widths)), 4)
                    if neck_w < eff_width - 0.005:
                        w_idx = retry_cmd.index("--track-width") + 1
                        retry_cmd[w_idx] = str(neck_w)
                        eff_width = neck_w
                        clamped_rules["track_width_mm"] = {
                            "requested": round(float(track_width_mm), 4),
                            "adjusted_to": neck_w,
                            "reason": f"fine_pitch_escape(pitch={min_pad_pitch}mm)",
                        }
                        changed_retry = True
                elif route_clearance > eff_clearance:
                    c_idx = retry_cmd.index("--clearance") + 1
                    retry_cmd[c_idx] = str(round(eff_clearance, 4))
                    route_clearance = round(eff_clearance, 4)
                    changed_retry = True
                if changed_retry:
                    proc = _run_krt(retry_cmd, route_env, min_timeout_s=retry_min_t)
            if not out_pcb.exists():
                _tick("route", t0)
                unr_diag = _diagnose_unrouted_endpoints(
                    board, target_nets=set(allowed_nets), clearance_mm=eff_clearance, via_diam_mm=eff_via_size
                )
                return json.dumps(
                    {
                        "status": "timeout" if timed_out_budget else "error",
                        "returncode": proc.returncode,
                        "timed_out": timed_out_budget,
                        "failed_nets": sorted(allowed_nets),
                        "unrouted_diagnostics": unr_diag,
                        **({"frontier_diagnostics": session_frontier_diags} if session_frontier_diags else {}),
                        **({"session_fallback_error": session_fallback_error} if session_fallback_error else {}),
                        "next_step": "Inspect unrouted_diagnostics and shove/move the blocking trace/component or route manually — do NOT blindly re-call autoroute_nets on the same blocked net.",
                        "stdout_tail": (proc.stdout or "")[-800:],
                        "stderr_tail": (proc.stderr or "")[-800:],
                        "elapsed_s": _elapsed(),
                    },
                    separators=(",", ":"),
                )

            route_summary = _parse_router_summary(proc.stdout or "")

            # Graceful keepout fallback: nets that failed under full body keepouts get ONE retry (failed nets only,
            # starting from the first pass's output so successful copper is kept) with magnetics-only keepouts,
            # ONLY if >= 10s remain in our wall-clock budget.
            first_failed = _router_failed_nets(route_summary)
            if route_in_pcb != in_pcb and first_failed and not timed_out_budget and (route_deadline - time.perf_counter()) >= retry_rem_min:
                relaxed = [k for k in keepouts if k.get("tier") == "magnetic"]
                try:
                    out_txt = out_pcb.read_text(encoding="utf-8", errors="replace")
                    relax_in = in_pcb.parent / f"relaxed_{in_pcb.name}"
                    relax_in.write_text(_inject_keepouts_into_pcb_text(out_txt, relaxed), encoding="utf-8")
                    relax_out = in_pcb.parent / f"relaxed_routed_{in_pcb.name}"
                    retry_nets = [n for n in first_failed if n.lower() in allowed_lower] or first_failed
                    rcmd = _build_cmd(relax_in, relax_out, retry_nets, False, "mps")
                    c_idx = rcmd.index("--clearance") + 1
                    rcmd[c_idx] = str(route_clearance)
                    w_idx = rcmd.index("--track-width") + 1
                    rcmd[w_idx] = str(round(eff_width, 4))
                    rproc = _run_krt(rcmd, route_env, min_timeout_s=retry_min_t)
                    if relax_out.exists():
                        r_summary = _parse_router_summary(rproc.stdout or "")
                        still_failed = set(_router_failed_nets(r_summary))
                        keepout_relaxed_nets = [n for n in retry_nets if n not in still_failed]
                        route_summary["failed_nets"] = sorted(still_failed)
                        route_summary["failed_single"] = sorted(still_failed)
                        route_summary["failed"] = len(still_failed)
                        out_pcb = relax_out
                        proc = rproc
                except Exception:
                    pass
            _tick("route", t0)

        t0 = time.perf_counter()
        # Skip injecting orphan partial copper for nets that completely failed in failed_single
        failed_single_set = {str(n).lower() for n in (route_summary.get("failed_single") or [])}
        inject_allowed = {n for n in allowed_nets if n.lower() not in failed_single_set}

        if used_session_only:
            after_segs, after_vias = session_after_segs, session_after_vias
        else:
            after_segs, after_vias = _parse_pcb_segments_and_vias(out_pcb)

        # Via-in-pad guard: never inject a net whose new via drill lands inside an SMD pad (unless allow_via_in_pad=True).
        if smd_pads and not allow_via_in_pad:
            new_vias = _new_vias_for_nets(before_vias, after_vias, {n.lower() for n in inject_allowed})
            via_in_pad_rejected = find_vias_in_smd_pads(new_vias, smd_pads)
            if via_in_pad_rejected:
                bad_nets = {str(h["net"]).lower() for h in via_in_pad_rejected}
                inject_allowed = {n for n in inject_allowed if n.lower() not in bad_nets}

        rip_set = set(inject_allowed) if rip_existing else set()
        segs_added, vias_added, removed, bystander_ignored = _inject_routed_diff_into_live_board(
            board,
            before_segs,
            before_vias,
            after_segs,
            after_vias,
            rip_set,
            f"KiCad Pilot Rust A*: route {', '.join(net_names[:3])}",
            allowed_nets=inject_allowed,
        )
        new_s_nets = {
            str(s[0]).lower()
            for s in (collections.Counter(after_segs) - collections.Counter(before_segs)).elements()
            if s and s[0]
        }
        new_v_nets = {
            str(v[0]).lower()
            for v in (collections.Counter(after_vias) - collections.Counter(before_vias)).elements()
            if v and v[0]
        }
        routed_lower = (
            ((new_s_nets | new_v_nets) & {n.lower() for n in inject_allowed})
            or ({n.lower() for n in inject_allowed} if (segs_added or vias_added) else set())
        )
        _tick("inject", t0)
        copper_changed = bool(segs_added or vias_added or removed)
        zones_refilled_post = False
        if has_zones and should_refill_zones and copper_changed:
            t0 = time.perf_counter()
            try:
                board.refill_zones()
                zones_refilled_post = True
            except Exception:
                pass
            _tick("refill", t0)

    # Post-merge live DRC + plane/pour continuity gate: checks the ACTUAL merged board (after zone refill!),
    # catching shorts, crossings, bystander clearance collisions, AND bystander plane bisections (e.g. +BATT
    # splitting on In1.Cu) and atomically rolling back if triggered!
    zone_split_warnings: list[dict[str, Any]] = []
    partial_rolled_back: list[str] = []
    fp_after = fp0
    post_unconn_by_net: dict[str, int] | None = None
    if copper_changed and not run_copper_gate:
        fp_after = _live_copper_fingerprint(board)
        if zones_refilled_post:
            _ROUTE_CACHE["last_refill_fp"] = fp_after or None
    elif copper_changed:
        t0 = time.perf_counter()
        fp1 = _live_copper_fingerprint(board)
        if zones_refilled_post:
            _ROUTE_CACHE["last_refill_fp"] = fp1 or None
        zones_fresh_post = (not has_zones) or (bool(fp1) and _ROUTE_CACHE["last_refill_fp"] == fp1)
        with temp_board_snapshot(board) as post_pcb:
            post_shorts, post_crossings, post_clearances, post_unconn_by_net, bad_samples = _snapshot_copper_gate(
                post_pcb, ignore_zone_items=fast
            )
            post_zone_islands: dict[tuple[str, str], list[dict[str, Any]]] = {}
            if need_islands:
                try:
                    from tools.zones_and_3d import summarize_zone_islands
                    post_zone_islands, _, _ = summarize_zone_islands(post_pcb)
                except Exception:
                    post_zone_islands = {}
        clearance_regressed = post_clearances > in_clearances
        # Detect bystander / existing plane nets whose unconnected airwires increased (e.g. +BATT bisected on In1.Cu!)
        bystander_unconn_regressed: list[dict[str, Any]] = []
        for unet, post_cnt in post_unconn_by_net.items():
            if unet.lower() in allowed_lower or unet.upper() == "GND":
                continue
            pre_cnt = int(in_unconn_by_net.get(unet, 0))
            if post_cnt > pre_cnt:
                bystander_unconn_regressed.append({"net": unet, "unconnected_before": pre_cnt, "unconnected_after": post_cnt})

        # Detect non-GND copper pours that newly fractured into extra disconnected polygon islands (e.g. VSW severed!)
        if need_islands and post_zone_islands:
            for (znet, lyr), post_polys in post_zone_islands.items():
                if znet.upper() == "GND":
                    continue
                in_polys = in_zone_islands.get((znet, lyr)) or []
                if len(post_polys) > max(len(in_polys), 1):
                    ordered_p = sorted(post_polys, key=lambda d: d["area_mm2"])
                    if ordered_p[-1]["area_mm2"] >= 6.0:
                        zone_split_warnings.append(
                            {
                                "net": znet,
                                "layer": lyr,
                                "islands_before": len(in_polys),
                                "islands_after": len(post_polys),
                                "smallest_island_mm2": ordered_p[0]["area_mm2"],
                                "smallest_center_mm": ordered_p[0]["center_mm"],
                                "smallest_bbox_mm": ordered_p[0]["bbox_mm"],
                            }
                        )
        _tick("drc_post", t0)

        def _restore_net_subset(target_lower: set[str], label: str) -> None:
            cur_rm = [
                tr for tr in board.get_tracks()
                if isinstance(tr, Track) and tr.net and tr.net.name.lower() in target_lower
            ] + [
                v for v in board.get_vias()
                if v.net and v.net.name.lower() in target_lower
            ]
            restore_items: list[Any] = []
            nc_r: dict[str, Any] = {}
            for nname, lyr, w, sx, sy, ex, ey in pre_route_tracks:
                if nname.lower() not in target_lower:
                    continue
                if nname not in nc_r:
                    nc_r[nname] = resolve_net(board, nname)
                if nc_r[nname] is None:
                    continue
                tr_r = Track()
                tr_r.net = nc_r[nname]
                tr_r.layer = lyr
                tr_r.width = from_mm(w)
                tr_r.start = Vector2.from_xy_mm(sx, sy)
                tr_r.end = Vector2.from_xy_mm(ex, ey)
                restore_items.append(tr_r)
            for nname, vx, vy, vd, vdr in pre_route_vias:
                if nname.lower() not in target_lower:
                    continue
                if nname not in nc_r:
                    nc_r[nname] = resolve_net(board, nname)
                if nc_r[nname] is None:
                    continue
                v_r = Via()
                v_r.type = ViaType.VT_THROUGH
                v_r.net = nc_r[nname]
                v_r.position = Vector2.from_xy_mm(vx, vy)
                v_r.diameter = from_mm(vd)
                v_r.drill_diameter = from_mm(vdr)
                restore_items.append(v_r)
            with live_commit(board, label):
                if cur_rm:
                    board.remove_items(cur_rm)
                if restore_items:
                    board.create_items(restore_items)

        need_rollback = (
            post_shorts > in_shorts
            or post_crossings > in_crossings
            or clearance_regressed
            or bool(bystander_unconn_regressed)
        )
        if need_rollback and not bystander_unconn_regressed and routed_lower:
            lower_to_orig = {n.lower(): n for n in allowed_nets}
            offending_lower: set[str] = set()
            for bs in (bad_samples or []):
                for item_s in (bs.get("items") or []):
                    for m_net in re.findall(r"\[([^\]]+)\]", str(item_s)):
                        nl = m_net.strip().lower()
                        if nl in routed_lower:
                            offending_lower.add(nl)
            if 0 < len(offending_lower) < len(routed_lower):
                _restore_net_subset(
                    offending_lower,
                    f"KiCad Pilot: partial rollback on {', '.join(sorted(offending_lower)[:3])}",
                )
                with temp_board_snapshot(board) as re_pcb:
                    re_shorts, re_crossings, re_clearances, re_unconn_by_net, re_samples = _snapshot_copper_gate(
                        re_pcb, ignore_zone_items=fast
                    )
                if re_shorts <= in_shorts and re_crossings <= in_crossings and re_clearances <= in_clearances:
                    partial_rolled_back = sorted(lower_to_orig.get(nl, nl) for nl in offending_lower)
                    post_shorts, post_crossings, post_clearances = re_shorts, re_crossings, re_clearances
                    post_unconn_by_net, bad_samples = re_unconn_by_net, re_samples
                    fp1 = _live_copper_fingerprint(board)
                    zones_fresh_post = (not has_zones) or (bool(fp1) and _ROUTE_CACHE["last_refill_fp"] == fp1)
                    need_rollback = False

        if need_rollback:
            # Atomic rollback of allowed_nets copper to exact pre-route state
            _restore_net_subset(allowed_lower, f"KiCad Pilot: rollback colliding autoroute on {', '.join(net_names[:3])}")
            if has_zones and should_refill_zones:
                try:
                    board.refill_zones()
                except Exception:
                    pass
            fp_rb = _live_copper_fingerprint(board)
            if fp_rb and fp_rb == fp0:
                if has_zones and should_refill_zones:
                    _ROUTE_CACHE["last_refill_fp"] = fp_rb
                _gate_cache_put(
                    fp_rb, fast, (not has_zones) or _ROUTE_CACHE["last_refill_fp"] == fp_rb, in_shorts, in_crossings,
                    in_clearances, in_unconn_by_net, in_zone_islands if need_islands else None,
                )
            return json.dumps(
                {
                    "status": "error",
                    "error": (
                        f"Rolled back routed copper: post-merge live DRC detected net-new copper collisions or plane splits "
                        f"(shorting_items {in_shorts}->{post_shorts}, tracks_crossing {in_crossings}->{post_crossings}, "
                        f"clearance {in_clearances}->{post_clearances}, "
                        f"bystander_unconnected_regressed={len(bystander_unconn_regressed)}). Live board was restored untouched."
                    ),
                    "nets": net_names,
                    **({"session_fallback_error": session_fallback_error} if session_fallback_error else {}),
                    **({"bystander_nets_ignored": bystander_ignored} if (bystander_ignored or verbose) else {}),
                    **({"bystander_unconnected_regressed": bystander_unconn_regressed} if bystander_unconn_regressed else {}),
                    **({"zone_split_warnings": zone_split_warnings} if zone_split_warnings else {}),
                    **({"via_in_pad_rejected": via_in_pad_rejected} if via_in_pad_rejected else {}),
                    "drc_samples": bad_samples,
                    "elapsed_s": _elapsed(),
                },
                separators=(",", ":"),
            )
        # Accepted: this post-route gate becomes the next call's pre-route gate (same fingerprint)
        _gate_cache_put(
            fp1, fast, zones_fresh_post, post_shorts, post_crossings, post_clearances, post_unconn_by_net,
            post_zone_islands if need_islands else None,
        )
        fp_after = fp1

    # Check BOTH route.py's failed_nets AND the DRC unconnected map so partial-stub skips never go unnoticed!
    # (Reuses the post/pre gate's per-net unconnected counts instead of a 3rd snapshot + DRC.)
    failed_nets = list(route_summary.get("failed_nets") or [])
    req_lower = {n.lower() for n in net_names} | allowed_lower
    unconn_map = post_unconn_by_net if post_unconn_by_net is not None else in_unconn_by_net
    if unconn_map is not None:
        for un_s, cnt in unconn_map.items():
            if cnt > 0 and un_s.lower() in req_lower and un_s not in failed_nets:
                failed_nets.append(un_s)
    else:
        try:
            live_u = json.loads(get_unrouted_nets())
            for un in live_u.get("unrouted_nets") or []:
                un_s = str(un.get("net") if isinstance(un, dict) else un).strip()
                if un_s.lower() in req_lower and un_s not in failed_nets:
                    failed_nets.append(un_s)
        except Exception:
            pass
    for h in via_in_pad_rejected:
        if h["net"] not in failed_nets:
            failed_nets.append(h["net"])
    for prb in partial_rolled_back:
        if prb not in failed_nets:
            failed_nets.append(prb)

    shoved_blockers: list[str] = []
    shove_rolled_back = False
    extra_copper_changed = False
    # Human-style blocker shove (gated by atomic rollback!): if a signal net is still unrouted because a neighboring
    # signal trace blocks via escape, co-route that blocker alongside the failed net — and ROLL BACK automatically
    # if shoving introduces ANY new DRC error or fails to reduce failed_nets!
    if allow_blocker_shove and failed_nets:
        _pwr_re = re.compile(r"^(\+?3\.?3v|\+?5v|\+?12v|\+?24v|\+?batt|vcc|vdd|vbat|vbus|vin|vout|gnd.*|agnd|dgnd|pgnd|vss)$", re.IGNORECASE)
        _dp_re = re.compile(r"(usb|can|rs485|lvds|eth|mipi|hdmi|pcie|diff)", re.IGNORECASE)
        failed_set = {str(n) for n in failed_nets if n and not _pwr_re.match(str(n))}
        if failed_set:
            fail_pad_pts: list[tuple[float, float]] = []
            for fp in board.get_footprints():
                if not fp.definition:
                    continue
                for p in fp.definition.pads:
                    if p.net and p.net.name in failed_set:
                        fail_pad_pts.append((to_mm(p.position.x), to_mm(p.position.y)))
            blocker_scores: dict[str, float] = {}
            for tr in board.get_tracks():
                if not isinstance(tr, Track) or not tr.net or not tr.net.name:
                    continue
                bn = tr.net.name
                if bn in failed_set or bn in net_names or _pwr_re.match(bn) or _dp_re.search(bn):
                    continue
                if to_mm(tr.width) >= 0.8:
                    continue
                sx, sy, ex, ey = to_mm(tr.start.x), to_mm(tr.start.y), to_mm(tr.end.x), to_mm(tr.end.y)
                for px, py in fail_pad_pts:
                    d = _pt_seg_dist(px, py, sx, sy, ex, ey)
                    if d < 2.0 and (bn not in blocker_scores or d < blocker_scores[bn]):
                        blocker_scores[bn] = d
            shoved_blockers = [b for b, _ in sorted(blocker_scores.items(), key=lambda kv: kv[1])[:2]]
            if shoved_blockers:
                shove_scope = failed_set | set(shoved_blockers)
                # Snapshot pre-shove copper on shove_scope + pre-shove DRC so bad shoves roll back atomically!
                pre_shove_drc = snapshot_drc_signatures(board)
                pre_shove_tracks = [
                    (tr.net.name, int(tr.layer), to_mm(tr.width), to_mm(tr.start.x), to_mm(tr.start.y), to_mm(tr.end.x), to_mm(tr.end.y))
                    for tr in board.get_tracks()
                    if isinstance(tr, Track) and tr.net and tr.net.name in shove_scope
                ]
                pre_shove_vias = [
                    (v.net.name, to_mm(v.position.x), to_mm(v.position.y), to_mm(v.diameter), to_mm(v.drill_diameter))
                    for v in board.get_vias()
                    if v.net and v.net.name in shove_scope
                ]
                shove_res = json.loads(
                    autoroute_nets(
                        net_names=sorted(shove_scope),
                        track_width_mm=eff_width,
                        clearance_mm=eff_clearance,
                        via_size_mm=eff_via_size,
                        via_drill_mm=eff_via_drill,
                        layers=layers,
                        rip_existing=True,
                        bus=True,
                        via_cost=min(via_cost, 300),
                        allow_blocker_shove=False,
                        body_keepouts=body_keepouts,
                        fast=fast,
                        emi_avoidance=emi_avoidance,
                        bundle_buses=bundle_buses,
                        respect_explicit_width=respect_explicit_width,
                        allow_via_in_pad=allow_via_in_pad,
                        layer_costs=layer_costs,
                        custom_soft_penalty_zones=custom_soft_penalty_zones,
                        negotiate=negotiate,
                        refill_zones=refill_zones,
                        verify_drc=verify_drc,
                    )
                )
                extra_copper_changed = True
                post_shove_drc = snapshot_drc_signatures(board)
                post_failed = shove_res.get("failed_nets") or []
                drc_worsened = int(post_shove_drc.get("error_count", 0)) > int(pre_shove_drc.get("error_count", 0))
                blocker_broken = any(b in post_failed for b in shoved_blockers)
                no_progress = len([n for n in post_failed if n in failed_set]) >= len(failed_set)
                if shove_res.get("status") != "ok" or drc_worsened or blocker_broken or no_progress:
                    # Roll back shove_scope copper to exact pre-shove state so bystander nets stay 100% untouched!
                    cur_rm = [
                        tr for tr in board.get_tracks()
                        if isinstance(tr, Track) and tr.net and tr.net.name in shove_scope
                    ] + [
                        v for v in board.get_vias()
                        if v.net and v.net.name in shove_scope
                    ]
                    restore_items = []
                    nc_r = {}
                    for nname, lyr, w, sx, sy, ex, ey in pre_shove_tracks:
                        if nname not in nc_r:
                            nc_r[nname] = resolve_net(board, nname)
                        if nc_r[nname] is None:
                            continue
                        tr_r = Track()
                        tr_r.net = nc_r[nname]
                        tr_r.layer = lyr
                        tr_r.width = from_mm(w)
                        tr_r.start = Vector2.from_xy_mm(sx, sy)
                        tr_r.end = Vector2.from_xy_mm(ex, ey)
                        restore_items.append(tr_r)
                    for nname, vx, vy, vd, vdr in pre_shove_vias:
                        if nname not in nc_r:
                            nc_r[nname] = resolve_net(board, nname)
                        if nc_r[nname] is None:
                            continue
                        v_r = Via()
                        v_r.type = ViaType.VT_THROUGH
                        v_r.net = nc_r[nname]
                        v_r.position = Vector2.from_xy_mm(vx, vy)
                        v_r.diameter = from_mm(vd)
                        v_r.drill_diameter = from_mm(vdr)
                        restore_items.append(v_r)
                    with live_commit(board, f"KiCad Pilot: rollback failed blocker shove ({', '.join(shoved_blockers)})"):
                        if cur_rm:
                            board.remove_items(cur_rm)
                        if restore_items:
                            board.create_items(restore_items)
                    if has_zones and should_refill_zones:
                        try:
                            board.refill_zones()
                        except Exception:
                            pass
                    shove_rolled_back = True
                    shoved_blockers = []
                else:
                    segs_added += int(shove_res.get("segments_added", 0))
                    vias_added += int(shove_res.get("vias_added", 0))
                    removed += int(shove_res.get("items_ripped", 0))
                    failed_nets = post_failed
                    route_summary["failed"] = int(shove_res.get("failed_count", 0))

    # If any requested signal net STILL has an open airwire, compute read-only X-ray diagnostics;
    # only inject automatic escape stubs + vias when caller opted into allow_blocker_shove=True.
    unrouted_diags: list[dict[str, Any]] = []
    escape_stubs_added: list[dict[str, Any]] = []
    if failed_nets:
        try:
            unrouted_diags = _diagnose_unrouted_endpoints(
                board, target_nets=set(failed_nets), clearance_mm=eff_clearance, via_diam_mm=eff_via_size
            )
        except Exception:
            unrouted_diags = []
    if failed_nets and allow_blocker_shove and unrouted_diags:
        try:
            esc_ko_polys: list[dict[str, Any]] = []
            with temp_board_snapshot(board) as esc_ko_snap:
                esc_ko_polys = _extract_keepout_polys(esc_ko_snap.read_text(encoding="utf-8", errors="replace"))
            from tools.routing_and_rules import seg_to_obb_dist

            esc_pad_obs: list[tuple[str, float, float, float, float, float, set[str]]] = []
            for fp in board.get_footprints():
                if not fp.definition:
                    continue
                fp_deg_e = float(fp.orientation.degrees) if hasattr(fp.orientation, "degrees") else float(fp.orientation)
                try:
                    fp_lyr_e = board.get_layer_name(int(fp.layer))
                except Exception:
                    fp_lyr_e = "F.Cu"
                for p in fp.definition.pads:
                    pn_e = p.net.name.lower() if p.net and p.net.name else ""
                    px_e, py_e = to_mm(p.position.x), to_mm(p.position.y)
                    try:
                        sz_e = p.padstack.copper_layers[0].size
                        hx_e, hy_e = to_mm(sz_e.x) * 0.5, to_mm(sz_e.y) * 0.5
                    except Exception:
                        hx_e, hy_e = 0.4, 0.4
                    p_ori_e = getattr(p, "orientation", None)
                    p_deg_e = float(p_ori_e.degrees) if (p_ori_e is not None and hasattr(p_ori_e, "degrees")) else fp_deg_e
                    is_tht_e = "TH" in str(getattr(p, "pad_type", "")).upper()
                    plyrs_e = {"F.Cu", "B.Cu"} if is_tht_e else {fp_lyr_e}
                    esc_pad_obs.append((pn_e, px_e, py_e, hx_e, hy_e, p_deg_e, plyrs_e))
            pw_width_map = {pn.lower(): float(pw) for pn, pw in zip(eff_power_nets, eff_power_widths)}
            to_create_esc: list[Any] = []
            esc_nets: list[str] = []
            reserved_vias: list[tuple[float, float]] = []
            min_via_sep = eff_via_size + eff_clearance + 0.10
            for diag in unrouted_diags:
                dnet = diag.get("net") or ""
                if not dnet:
                    continue
                net_obj = resolve_net(board, dnet)
                if net_obj is None:
                    continue
                dnet_l = dnet.lower()
                stub_w = pw_width_map.get(dnet_l, eff_width)
                for ep in diag.get("endpoints") or []:
                    ex0, ey0 = ep["pos_mm"]
                    pad_lyr = str(ep.get("pad_layer", "F.Cu") or "F.Cu")
                    sites = ep.get("open_via_escape_sites") or []
                    chosen_site = None
                    for cand in sites:
                        cvx, cvy = float(cand["x_mm"]), float(cand["y_mm"])
                        if not all(math.hypot(cvx - rvx, cvy - rvy) >= min_via_sep for rvx, rvy in reserved_vias):
                            continue
                        # Never drop an escape via into an SMD pad (unless allow_via_in_pad=True)
                        if smd_pads and not allow_via_in_pad and find_vias_in_smd_pads([(dnet, cvx, cvy, eff_via_size, eff_via_drill)], smd_pads):
                            continue
                        if esc_ko_polys and (
                            _via_hits_keepouts(cvx, cvy, eff_via_size * 0.5, esc_ko_polys)
                            or _seg_hits_keepouts((ex0, ey0), (cvx, cvy), pad_lyr, stub_w * 0.5, esc_ko_polys)
                        ):
                            continue
                        # Reject escape stub if its copper touches/violates clearance to any foreign pad on pad_lyr
                        pad_clr_need = stub_w * 0.5 + eff_clearance + 0.02
                        if any(
                            pn_e != dnet_l
                            and pad_lyr in plyrs_e
                            and seg_to_obb_dist(ex0, ey0, cvx, cvy, px_e, py_e, hx_e, hy_e, p_deg_e) < pad_clr_need
                            for pn_e, px_e, py_e, hx_e, hy_e, p_deg_e, plyrs_e in esc_pad_obs
                        ):
                            continue
                        chosen_site = cand
                        break
                    if not chosen_site:
                        continue
                    vx, vy = float(chosen_site["x_mm"]), float(chosen_site["y_mm"])
                    reserved_vias.append((vx, vy))
                    tr_e = Track()
                    tr_e.net = net_obj
                    tr_e.layer = resolve_layer(board, pad_lyr)
                    tr_e.width = from_mm(stub_w)
                    tr_e.start = Vector2.from_xy_mm(ex0, ey0)
                    tr_e.end = Vector2.from_xy_mm(vx, vy)
                    v_e = Via()
                    v_e.type = ViaType.VT_THROUGH
                    v_e.net = net_obj
                    v_e.position = Vector2.from_xy_mm(vx, vy)
                    v_e.diameter = from_mm(eff_via_size)
                    v_e.drill_diameter = from_mm(eff_via_drill)
                    to_create_esc.extend([tr_e, v_e])
                    escape_stubs_added.append({"net": dnet, "from_mm": [ex0, ey0], "via_mm": [vx, vy]})
                    if dnet not in esc_nets:
                        esc_nets.append(dnet)
                    break  # 1 clean non-overlapping escape stub per failed net
            if to_create_esc and esc_nets:
                with temp_board_snapshot(board) as esc_pre_snap:
                    esc_base_s, esc_base_x, esc_base_c, _, _ = _snapshot_copper_gate(esc_pre_snap, ignore_zone_items=fast)
                created_esc: list[Any] = []
                with live_commit(board, f"KiCad Pilot: add escape stub + via on {', '.join(esc_nets[:3])}"):
                    created_esc = board.create_items(to_create_esc) or []
                with temp_board_snapshot(board) as esc_post_snap:
                    esc_post_s, esc_post_x, esc_post_c, _, _ = _snapshot_copper_gate(esc_post_snap, ignore_zone_items=fast)
                if esc_post_s > esc_base_s or esc_post_x > esc_base_x or esc_post_c > esc_base_c:
                    rm_esc = created_esc if created_esc else to_create_esc
                    with live_commit(board, f"KiCad Pilot: rollback colliding escape stub(s) on {', '.join(esc_nets[:3])}"):
                        board.remove_items(rm_esc)
                    escape_stubs_added = []
                    esc_nets = []
                else:
                    extra_copper_changed = True
                    esc_res = json.loads(
                        autoroute_nets(
                            net_names=esc_nets,
                            track_width_mm=eff_width,
                            clearance_mm=eff_clearance,
                            via_size_mm=eff_via_size,
                            via_drill_mm=eff_via_drill,
                            layers=layers,
                            rip_existing=False,
                            bus=len(esc_nets) >= 2,
                            via_cost=min(via_cost, 300),
                            power_nets=eff_power_nets or None,
                            power_widths_mm=eff_power_widths or None,
                            allow_blocker_shove=False,
                            body_keepouts=body_keepouts,
                            fast=fast,
                            emi_avoidance=emi_avoidance,
                            bundle_buses=bundle_buses,
                            respect_explicit_width=respect_explicit_width,
                            allow_via_in_pad=allow_via_in_pad,
                            layer_costs=layer_costs,
                            custom_soft_penalty_zones=custom_soft_penalty_zones,
                            negotiate=negotiate,
                            refill_zones=refill_zones,
                            verify_drc=verify_drc,
                        )
                    )
                    if esc_res.get("status") == "ok":
                        segs_added += int(esc_res.get("segments_added", 0)) + len(escape_stubs_added)
                        vias_added += int(esc_res.get("vias_added", 0)) + len(escape_stubs_added)
                        failed_nets = esc_res.get("failed_nets") or []
                        route_summary["failed"] = int(esc_res.get("failed_count", 0))
                        unrouted_diags = (
                            _diagnose_unrouted_endpoints(
                                board, target_nets=set(failed_nets), clearance_mm=eff_clearance, via_diam_mm=eff_via_size
                            )
                            if failed_nets
                            else []
                        )
        except Exception:
            pass

    # Fail-fast memo: remember nets that are still failing on the resulting copper with these params
    if failed_nets:
        if extra_copper_changed:
            fp_after = _live_copper_fingerprint(board)
        _fail_memo_put(fp_after, params_key, failed_nets)

    failed_low = {str(n).lower() for n in failed_nets}
    routed_count = max(0, len(allowed_nets) - sum(1 for n in allowed_lower if n in failed_low))

    eff_rules_out: dict[str, Any] = {
        "track_width_mm": round(eff_width, 4),
        "clearance_mm": round(eff_clearance, 4),
        "via_size_mm": round(eff_via_size, 4),
        "via_drill_mm": round(eff_via_drill, 4),
        "grid_step_mm": grid_step_mm,
    }
    if clamped_rules or verbose:
        eff_rules_out["clamped_rules"] = clamped_rules

    ko_refs_all = [f"{k['ref']}:{k['tier']}:{k['mode']}" for k in keepouts]
    body_ko_out: dict[str, Any] = {
        "enabled": bool(body_keepouts),
        "count": len(keepouts),
    }
    if verbose:
        body_ko_out["refs"] = ko_refs_all[:40]
        body_ko_out["relaxed_retry_nets"] = keepout_relaxed_nets
    else:
        if ko_refs_all:
            # Prioritize magnetic keepouts first, capping to 5 entries in compact mode
            mag_refs = [r for r in ko_refs_all if ":magnetic:" in r]
            other_refs = [r for r in ko_refs_all if ":magnetic:" not in r]
            short_refs = (mag_refs + other_refs)[:5]
            body_ko_out["refs"] = short_refs
            if len(ko_refs_all) > len(short_refs):
                body_ko_out["refs_truncated"] = len(ko_refs_all) - len(short_refs)
        if keepout_relaxed_nets:
            body_ko_out["relaxed_retry_nets"] = keepout_relaxed_nets

    emi_active = bool(
        emi_protection.get("emi_soft_zones", 0)
        or emi_protection.get("noisy_components")
        or emi_protection.get("sensitive_nets")
    )

    payload: dict[str, Any] = {
        "status": "ok",
        "engine": route_engine,
        "nets": net_names,
        "routed_count": routed_count,
        "failed_count": len(failed_nets),
        "failed_nets": failed_nets,
        "segments_added": segs_added,
        "vias_added": vias_added,
        "layers_used": eff_layers,
        "effective_rules": eff_rules_out,
        "body_keepouts": body_ko_out,
        "fast_mode": bool(fast),
        "zones_refilled": bool(zones_refilled_pre or zones_refilled_post),
        "zone_refill_skipped_unchanged": bool(has_zones and should_refill_zones and not zones_refilled_pre),
        "gate_cache_hit": gate_cache_hit,
        "elapsed_s": _elapsed(),
        "undoable": True,
    }
    if session_stage2_recovered:
        payload["stage2_recovered_nets"] = session_stage2_recovered
    if proc.returncode != 0 or verbose:
        payload["returncode"] = proc.returncode
    if removed > 0 or verbose:
        payload["items_ripped"] = removed
    if eff_layer_costs is not None or verbose:
        payload["layer_costs_used"] = eff_layer_costs
    if ordering_used != "mps" or verbose:
        payload["net_ordering"] = ordering_used
    if emi_active or verbose:
        payload["emi_protection"] = emi_protection
    if shoved_blockers or verbose:
        payload["shoved_blocker_nets"] = shoved_blockers
    if shove_rolled_back or verbose:
        payload["shove_rolled_back"] = shove_rolled_back
    if escape_stubs_added or verbose:
        payload["escape_stubs_added"] = escape_stubs_added
    if via_in_pad_rejected or verbose:
        payload["via_in_pad_rejected"] = via_in_pad_rejected
    if partial_rolled_back:
        payload["partially_rolled_back_nets"] = partial_rolled_back
    if deferred_offboard_tps:
        payload["deferred_offboard_tps_ignored"] = sorted(deferred_offboard_tps)
    if skipped_unchanged or verbose:
        payload["skipped_unchanged_failures"] = skipped_unchanged
    if zone_split_warnings or verbose:
        payload["zone_split_warnings"] = zone_split_warnings
    if bystander_ignored or verbose:
        payload["bystander_nets_ignored"] = bystander_ignored
    if unrouted_diags or verbose:
        payload["unrouted_diagnostics"] = unrouted_diags
    if (failed_nets and session_frontier_diags) or (verbose and session_frontier_diags):
        payload["frontier_diagnostics"] = session_frontier_diags
    if session_fallback_error:
        payload["session_fallback_error"] = session_fallback_error
    if verbose or failed_nets:
        payload["router_summary"] = "\n".join((proc.stdout or "").splitlines()[-8:])
    if failed_nets:
        payload["next_step"] = (
            "Blocked net(s) detected: inspect unrouted_diagnostics and shove/move the blocking trace or component, "
            "or route an escape via route_segments_batch — do NOT blindly re-call autoroute_nets on the same blocked net."
        )
    elif fast:
        payload["next_step"] = "Wave mode: call refill_zones once and run a full DRC after the last fast autoroute call."

    return json.dumps(payload, separators=(",", ":"))


def _build_body_avoidance_pcb_copy(
    in_pcb: Path,
    board: Any,
    target_nets_lower: set[str],
    out_path: Path,
    copper_layers: list[str] | None = None,
    tiers: tuple[str, ...] = _BODY_TIERS_ALL,
) -> int:
    """Create a temp copy of `in_pcb` with temporary keepout rule areas over unrelated component bodies.

    Prevents routes (e.g. USBD+/USBD-) from tunneling under switching inductors (all layers), slicing
    through IC/LDO/power-diode bodies on their own side, or dropping vias under ICs and larger passives.
    Returns the number of keepout zones written (0 = no copy written).
    """
    infos, _smd = _collect_body_infos(board)
    tl = {str(n).lower() for n in (target_nets_lower or set())}
    kos = compute_body_keepouts(
        infos,
        tl,
        copper_layers=copper_layers or ["F.Cu", "B.Cu"],
        target_vias=_target_via_points(board, tl) if hasattr(board, "get_vias") else [],
        tiers=tiers,
    )
    if not _write_body_keepout_copy(in_pcb, out_path, kos):
        return 0
    return len(kos)


def _find_diff_pair_pretzel_nets(
    before_segs: list[tuple[str, str, float, float, float, float, float]],
    after_segs: list[tuple[str, str, float, float, float, float, float]],
    target_nets_lower: set[str],
) -> list[dict[str, Any]]:
    """Pure 2D geometric guard: detect same-net same-layer self-crossings or tight closed Dubins
    spiral loops (< 6 mm diameter) introduced by the diff-pair router on any board."""
    before_counts: collections.Counter = collections.Counter(before_segs)
    new_by_nl: dict[tuple[str, str], list[tuple[float, float, float, float]]] = collections.defaultdict(list)
    for seg in after_segs:
        if before_counts.get(seg, 0) > 0:
            before_counts[seg] -= 1
            continue
        net, layer, _w, x1, y1, x2, y2 = seg
        if target_nets_lower and net.lower() not in target_nets_lower:
            continue
        if math.hypot(x2 - x1, y2 - y1) < 1e-4:
            continue
        new_by_nl[(net, layer)].append((x1, y1, x2, y2))

    def _ccw(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
        return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)

    def _proper_cross(s1: tuple[float, float, float, float], s2: tuple[float, float, float, float]) -> bool:
        x1, y1, x2, y2 = s1
        x3, y3, x4, y4 = s2
        # Skip segments sharing an endpoint (normal polyline corners)
        for px, py in ((x1, y1), (x2, y2)):
            for qx, qy in ((x3, y3), (x4, y4)):
                if math.hypot(px - qx, py - qy) <= 0.05:
                    return False
        if max(x1, x2) < min(x3, x4) or max(x3, x4) < min(x1, x2):
            return False
        if max(y1, y2) < min(y3, y4) or max(y3, y4) < min(y1, y2):
            return False
        d1 = _ccw(x3, y3, x4, y4, x1, y1)
        d2 = _ccw(x3, y3, x4, y4, x2, y2)
        d3 = _ccw(x1, y1, x2, y2, x3, y3)
        d4 = _ccw(x1, y1, x2, y2, x4, y4)
        return ((d1 > 1e-6 and d2 < -1e-6) or (d1 < -1e-6 and d2 > 1e-6)) and (
            (d3 > 1e-6 and d4 < -1e-6) or (d3 < -1e-6 and d4 > 1e-6)
        )

    hits: list[dict[str, Any]] = []
    seen_nets: set[str] = set()
    for (net, layer), segs in new_by_nl.items():
        if net in seen_nets or len(segs) < 3:
            continue
        # 1) Same-net same-layer self-crossing (pretzel / figure-8)
        crossed = False
        for i in range(len(segs)):
            for j in range(i + 2, len(segs)):
                if _proper_cross(segs[i], segs[j]):
                    crossed = True
                    break
            if crossed:
                break
        if crossed:
            seen_nets.add(net)
            hits.append({"net": net, "layer": layer, "reason": "self_crossing_pretzel"})
            continue

        # 2) Tight closed cycle (< 6.0 mm pocket) on a single net & layer (Dubins spiral loop)
        adj: dict[tuple[int, int], set[tuple[int, int]]] = collections.defaultdict(set)
        for x1, y1, x2, y2 in segs:
            u = (round(x1 * 20), round(y1 * 20))
            v = (round(x2 * 20), round(y2 * 20))
            if u != v:
                adj[u].add(v)
                adj[v].add(u)
        # Peel degree <= 1 leaves; any remaining core is a cycle!
        deg = {u: len(nbs) for u, nbs in adj.items()}
        q = collections.deque(u for u, d in deg.items() if d <= 1)
        alive = set(adj.keys())
        while q:
            u = q.popleft()
            if u not in alive:
                continue
            alive.remove(u)
            for nb in adj[u]:
                if nb in alive:
                    deg[nb] -= 1
                    if deg[nb] <= 1:
                        q.append(nb)
        if len(alive) >= 3:
            xs = [u[0] / 20.0 for u in alive]
            ys = [u[1] / 20.0 for u in alive]
            span = max(max(xs) - min(xs), max(ys) - min(ys))
            if span <= 6.0:
                seen_nets.add(net)
                hits.append({"net": net, "layer": layer, "reason": f"tight_closed_loop_{span:.1f}mm"})
    return hits


def autoroute_diff_pairs(
    net_patterns: list[str],
    track_width_mm: float = 0.2,
    clearance_mm: float = 0.2,
    via_size_mm: float = 0.6,
    via_drill_mm: float = 0.3,
    layers: list[str] | None = None,
    via_cost: int = 500,
    same_net_pad_clearance_mm: float = 0.25,
    turn_cost: int = 2000,
    rip_existing: bool = False,
    allow_escalation: bool = False,
    body_keepouts: bool = True,
    emi_avoidance: bool = True,
    in_process: bool | None = None,
    fast: bool = False,
    refill_zones: bool | None = None,
    verbose: bool = False,
) -> str:
    """Route coupled differential pairs via Rust Dubins pose router (`route_diff.py`) LIVE into KiCad (never saves to disk).

    body_keepouts (default True): unrelated component bodies become temporary router keepouts — inductors and
    switching regulators block the pair on ALL copper layers (courtyard +0.5 mm), ICs/power diodes/crystals block
    their own side + vias, larger passives block vias. If the pair fails, it is retried with magnetics-only
    keepouts (never routed under L*/switchers). Routed vias landing inside SMD pads are rejected.
    fast (default False): wave mode — skips post-route zone refill and ignores stale zone fills in short/crossing gate.
    refill_zones (default True): when False, skips zone refill so multiple diff pairs can be batched before refilling once.
    """
    t_start = time.perf_counter()
    timings: dict[str, float] = {}

    def _tick(phase: str, t0: float) -> None:
        timings[phase] = round(timings.get(phase, 0.0) + (time.perf_counter() - t0), 3)

    def _elapsed() -> dict[str, float]:
        out = dict(timings)
        out["total"] = round(time.perf_counter() - t_start, 3)
        return out

    if not net_patterns:
        return json.dumps({"status": "error", "error": "Provide differential pair net_patterns."}, separators=(",", ":"))
    krt_err = _ensure_krt_available()
    if krt_err:
        return json.dumps({"status": "error", "error": krt_err}, separators=(",", ":"))

    _, board = connect()
    deferred_offboard_tps, _offboard_dp_hits = _scan_offboard_pads(board, net_patterns)
    proj_rules = load_project_rules_dict(board)
    net_rules = [resolve_net_rule(proj_rules, n) for n in net_patterns]
    eff_clearance = max(clearance_mm, *(float(r["clearance_mm"]) for r in net_rules))
    eff_width = max(track_width_mm, float(proj_rules["rules"]["min_track_width_mm"]))
    eff_gap = max(eff_clearance, *(float(r["diff_pair_gap_mm"]) for r in net_rules))
    eff_via_size, eff_via_drill, _ = _resolve_routing_via_floor(proj_rules, via_size_mm, via_drill_mm)

    # Check whether board has copper zones (refill only AFTER copper is actually added)
    has_zones = False
    try:
        has_zones = bool(board.get_zones())
    except Exception:
        pass
    eff_layers = list(layers) if layers else _auto_signal_layers(board)
    is_two_layer = int(board.get_copper_layer_count()) <= 2
    route_clearance = round(eff_clearance + 0.015, 4)

    # Expand patterns against live board nets (including {slash} <-> / normalization)
    from tools.ipc_client import normalize_net_name, resolve_net_name
    all_board_net_names = [n.name for n in board.get_nets() if n and n.name]
    matched_diff_nets: set[str] = set()
    for pat in net_patterns:
        pat_norm = normalize_net_name(pat)
        if any(ch in pat for ch in "*?["):
            for bn in all_board_net_names:
                if fnmatch.fnmatchcase(bn.lower(), pat.lower()) or fnmatch.fnmatchcase(normalize_net_name(bn), pat_norm):
                    matched_diff_nets.add(bn)
        else:
            canon = resolve_net_name(all_board_net_names, pat)
            for bn in all_board_net_names:
                if bn.lower() == canon.lower() or pat_norm in normalize_net_name(bn):
                    matched_diff_nets.add(bn)
            matched_diff_nets.add(canon)
    matched_lower = {n.lower() for n in matched_diff_nets}

    t0 = time.perf_counter()
    body_infos: list[dict[str, Any]] = []
    smd_pads: list[dict[str, Any]] = []
    try:
        body_infos, smd_pads = _collect_body_infos(board)
    except Exception:
        pass
    keepouts: list[dict[str, Any]] = []
    if body_keepouts and body_infos:
        try:
            keepouts = compute_body_keepouts(
                body_infos,
                matched_lower,
                copper_layers=eff_layers,
                target_vias=_target_via_points(board, matched_lower),
                pad_margin_mm=round(eff_clearance + eff_width / 2.0 + 0.1, 3),
            )
        except Exception:
            keepouts = []
    _tick("keepouts", t0)

    # Automatic EMI soft keepouts for sensitive differential pairs
    per_net_emi_zones: dict[str, list[dict[str, Any]]] = {}
    emi_protection: dict[str, Any] = {
        "noisy_components": [],
        "sensitive_nets": [],
        "emi_soft_zones": 0,
    }
    if emi_avoidance and body_infos:
        try:
            from tools.emi_rules import build_per_net_emi_soft_zones

            per_net_emi_zones, emi_protection = build_per_net_emi_soft_zones(
                sorted(matched_diff_nets) or list(net_patterns),
                body_infos,
                eff_layers,
            )
        except Exception:
            per_net_emi_zones = {}

    via_in_pad_rejected: list[dict[str, Any]] = []
    keepouts_relaxed = False
    dp_engine = "route_diff_py"
    dp_skew_mm: dict[str, float] = {}
    session_fallback_error: str | None = None
    dp_session_failed_pairs: list[str] = []
    dp_session_diags: dict[str, Any] = {}
    should_refill_zones = (not bool(fast)) if refill_zones is None else bool(refill_zones)
    t0 = time.perf_counter()
    with temp_board_snapshot(board) as in_pcb:
        out_pcb = in_pcb.parent / f"diff_{in_pcb.name}"
        before_segs, before_vias = _parse_pcb_segments_and_vias(in_pcb)
        _tick("snapshot", t0)

        use_in_process_dp = (
            bool(in_process)
            if in_process is not None
            else (
                not allow_escalation
                and (KRT_PY_ROUTER / "router_session.py").exists()
                and subprocess.run is _ORIG_SUBPROCESS_RUN
            )
        )

        used_dp_session_only = False
        session_dp_after_segs: list[tuple[str, str, float, float, float, float, float]] = []
        session_dp_after_vias: list[tuple[str, float, float, float, float]] = []
        proc = subprocess.CompletedProcess([], returncode=0, stdout="", stderr="")
        fallback_patterns = list(net_patterns)
        staged_in_pcb = in_pcb

        if use_in_process_dp:
            t0 = time.perf_counter()
            try:
                dp_soft_zones = (
                    build_soft_penalty_zones_from_body_infos(body_infos, eff_layers)
                    if (body_keepouts and body_infos)
                    else []
                )
                dp_pair_input = sorted(matched_diff_nets) if matched_diff_nets else list(net_patterns)
                dp_min_pitch = _min_target_pad_pitch_mm(board, matched_diff_nets) if matched_diff_nets else None
                dp_grid_step = 0.05 if (dp_min_pitch is not None and dp_min_pitch <= 0.85) else 0.1
                with contextlib.redirect_stdout(io.StringIO()):
                    dp_res = route_diff_pairs_via_session(
                        in_pcb,
                        dp_pair_input,
                        layers=eff_layers,
                        track_width_mm=eff_width,
                        diff_pair_gap_mm=eff_gap,
                        clearance_mm=route_clearance,
                        via_size_mm=eff_via_size,
                        via_drill_mm=eff_via_drill,
                        grid_step_mm=dp_grid_step,
                        via_cost=via_cost,
                        turn_cost=turn_cost,
                        same_net_pad_clearance_mm=same_net_pad_clearance_mm,
                        rip_existing=rip_existing,
                        soft_penalty_zones=dp_soft_zones,
                        per_net_soft_penalty_zones=per_net_emi_zones or None,
                        no_via_in_smd_pad=True,
                    )
                dp_routed_pairs = list(dp_res.get("routed") or [])
                dp_routed_nets = list(dp_res.get("routed_nets") or [])
                dp_failed_pairs = list(dp_res.get("failed") or [])
                dp_segs_all = list(dp_res.get("segments") or [])
                dp_vias_all = list(dp_res.get("vias") or [])
                dp_skew_mm = dict(dp_res.get("skew_mm") or {})
                dp_session_diags = dict(dp_res.get("diagnostics") or {})

                # Fast Stage-2 in-process retry with magnetic-only soft zones when full body keepouts blocked a pair
                if dp_failed_pairs and dp_soft_zones and body_infos:
                    mag_soft = build_soft_penalty_zones_from_body_infos(body_infos, eff_layers, tiers=("magnetic",))
                    if len(mag_soft) < len(dp_soft_zones):
                        retry_in = in_pcb
                        if dp_segs_all or dp_vias_all:
                            st_p = in_pcb.parent / f"dp_s1_{in_pcb.name}"
                            if _write_session_copper_to_pcb(in_pcb, st_p, dp_segs_all, dp_vias_all, eff_layers):
                                retry_in = st_p
                        retry_nets = [
                            n for n in dp_pair_input
                            if any(n.lower().startswith(fp.lower()) for fp in dp_failed_pairs)
                        ] or [f"{fp}*" for fp in dp_failed_pairs]
                        with contextlib.redirect_stdout(io.StringIO()):
                            dp_res2 = route_diff_pairs_via_session(
                                retry_in,
                                retry_nets,
                                layers=eff_layers,
                                track_width_mm=eff_width,
                                diff_pair_gap_mm=eff_gap,
                                clearance_mm=route_clearance,
                                via_size_mm=eff_via_size,
                                via_drill_mm=eff_via_drill,
                                grid_step_mm=dp_grid_step,
                                via_cost=via_cost,
                                turn_cost=turn_cost,
                                same_net_pad_clearance_mm=same_net_pad_clearance_mm,
                                rip_existing=rip_existing,
                                soft_penalty_zones=mag_soft,
                                per_net_soft_penalty_zones=per_net_emi_zones or None,
                                no_via_in_smd_pad=True,
                            )
                        r2_pairs = list(dp_res2.get("routed") or [])
                        if r2_pairs:
                            keepouts_relaxed = True
                            dp_routed_pairs.extend(p for p in r2_pairs if p not in dp_routed_pairs)
                            dp_routed_nets.extend(n for n in (dp_res2.get("routed_nets") or []) if n not in dp_routed_nets)
                            dp_segs_all.extend(dp_res2.get("segments") or [])
                            dp_vias_all.extend(dp_res2.get("vias") or [])
                            dp_skew_mm.update(dp_res2.get("skew_mm") or {})
                        dp_failed_pairs = list(dp_res2.get("failed") or [])
                        dp_session_diags.update(dp_res2.get("diagnostics") or {})

                dp_session_failed_pairs = list(dp_failed_pairs)

                if (dp_routed_pairs and not dp_failed_pairs) or (fast and not allow_escalation):
                    routed_low = {n.lower() for n in dp_routed_nets}
                    session_dp_after_segs = [
                        s for s in before_segs
                        if not (rip_existing and s[0].lower() in routed_low)
                    ]
                    session_dp_after_vias = [
                        v for v in before_vias
                        if not (rip_existing and v[0].lower() in routed_low)
                    ]
                    for seg in dp_segs_all:
                        session_dp_after_segs.append(
                            _canonical_seg_tuple(
                                str(seg["net"]),
                                str(seg["layer"]),
                                float(seg["width_mm"]),
                                float(seg["start_mm"][0]),
                                float(seg["start_mm"][1]),
                                float(seg["end_mm"][0]),
                                float(seg["end_mm"][1]),
                            )
                        )
                    for via in dp_vias_all:
                        session_dp_after_vias.append(
                            _canonical_via_tuple(
                                str(via["net"]),
                                float(via["x_mm"]),
                                float(via["y_mm"]),
                                float(via["size_mm"]),
                                float(via["drill_mm"]),
                            )
                        )
                    wrote_ok = (not dp_segs_all and not dp_vias_all) or _write_session_copper_to_pcb(
                        in_pcb, out_pcb, dp_segs_all, dp_vias_all, eff_layers
                    )
                    if wrote_ok:
                        used_dp_session_only = True
                        dp_engine = "router_session_diff"
                        proc = subprocess.CompletedProcess(
                            ["RouterSession.route_diff_pairs"],
                            returncode=0,
                            stdout=(
                                f"RouterSession routed {len(dp_routed_pairs)} diff pair(s) in "
                                f"{dp_res.get('elapsed_ms', 0)}ms (skew_mm={dp_skew_mm}, failed={len(dp_failed_pairs)})"
                            ),
                            stderr="",
                        )
                        _tick("route", t0)
                elif dp_routed_pairs and dp_failed_pairs:
                    # Partial success (non-fast mode): stage routed pair copper and let route_diff.py retry only failed pairs
                    dp_engine = "router_session_diff+route_diff_py_fallback"
                    staged_path = in_pcb.parent / f"dp_session_staged_{in_pcb.name}"
                    if _write_session_copper_to_pcb(
                        in_pcb, staged_path, dp_segs_all, dp_vias_all, eff_layers
                    ):
                        staged_in_pcb = staged_path
                        fallback_patterns = [f"{p}*" for p in dp_failed_pairs]
            except Exception as exc:
                session_fallback_error = f"{type(exc).__name__}: {exc}"
                used_dp_session_only = False
                dp_engine = "route_diff_py"

        if not used_dp_session_only:
            body_in_pcb = in_pcb.parent / f"body_guarded_{in_pcb.name}"
            route_in_pcb = (
                body_in_pcb
                if ((keepouts or deferred_offboard_tps) and _write_body_keepout_copy(staged_in_pcb, body_in_pcb, keepouts, strip_refs=deferred_offboard_tps))
                else staged_in_pcb
            )

            cmd = [
                sys.executable,
                str(KRT_PY_ROUTER / "route_diff.py"),
                str(route_in_pcb),
                "--output",
                str(out_pcb),
                "--nets",
                *fallback_patterns,
                "--track-width",
                str(round(eff_width, 4)),
                "--diff-pair-gap",
                str(round(eff_gap, 4)),
                "--clearance",
                str(route_clearance),
                "--via-size",
                str(round(eff_via_size, 4)),
                "--via-drill",
                str(round(eff_via_drill, 4)),
                "--via-cost",
                str(via_cost),
                "--same-net-pad-clearance",
                str(round(same_net_pad_clearance_mm, 4)),
                "--turn-cost",
                str(turn_cost),
                "--keep-input-copper",
                "--escalation",
                "board" if allow_escalation else "off",
                "--no-fix-drc-settings",
                "--layers",
                *eff_layers,
            ]

            route_env = os.environ.copy()
            route_env["KICAD_RIP_PREEXISTING"] = "0"
            route_env["KICAD_FINALIZE_RIP"] = "0"
            if is_two_layer:
                route_env["KICAD_PLANE_FRAGILITY_COST"] = "0"
                route_env["KICAD_POUR_GUARD"] = "0"

            def _any_failure(stdout_s: str) -> bool:
                return any(
                    (f'"{k}": [' in stdout_s and f'"{k}": []' not in stdout_s)
                    for k in ("failed_single", "failed_diff_pairs", "member_incomplete_pairs")
                )

            t0 = time.perf_counter()
            dp_max_wall_s = 14.0 if fast else 45.0
            dp_deadline = t0 + dp_max_wall_s
            dp_timed_out = False
            dp_primary_min_t = 10.0 if fast else 18.0
            dp_retry_min_t = 6.0 if fast else 10.0
            dp_retry_rem_min = 6.0 if fast else 10.0

            def _run_dp(run_cmd: list[str], run_env: dict[str, str], min_t: float = 12.0) -> subprocess.CompletedProcess:
                nonlocal dp_timed_out
                rem = dp_deadline - time.perf_counter()
                if rem < 4.0:
                    dp_timed_out = True
                    return subprocess.CompletedProcess(run_cmd, returncode=124, stdout="", stderr="wall_budget_exhausted")
                eff_t = min(dp_max_wall_s, max(min_t, rem))
                try:
                    return subprocess.run(
                        run_cmd, cwd=str(KRT_ROOT), env=run_env, capture_output=True, text=True, timeout=eff_t
                    )
                except subprocess.TimeoutExpired:
                    dp_timed_out = True
                    return subprocess.CompletedProcess(run_cmd, returncode=124, stdout="", stderr="router_timeout")

            proc = _run_dp(cmd, route_env, min_t=dp_primary_min_t)
            # If route.py's improvement_gate reverted all copper (0 added) on a valid reroute, retry once with gate off
            if out_pcb.exists() and not dp_timed_out and '"improvement_gate": "reverted"' in (proc.stdout or "") and (dp_deadline - time.perf_counter()) >= dp_retry_rem_min:
                retry_env = route_env.copy()
                retry_env["KICAD_IMPROVEMENT_GATE"] = "0"
                proc = _run_dp(cmd, retry_env, min_t=dp_retry_min_t)
            # If full body avoidance caused a failure, retry with magnetics-only keepouts (the pair must NEVER run
            # under a switching inductor / switcher on any layer); no keepouts at all only if none are magnetic.
            has_any_failure = _any_failure(proc.stdout or "")
            if route_in_pcb != staged_in_pcb and not dp_timed_out and (not out_pcb.exists() or has_any_failure) and (dp_deadline - time.perf_counter()) >= dp_retry_rem_min:
                relaxed = [k for k in keepouts if k.get("tier") == "magnetic"]
                relaxed_pcb = in_pcb.parent / f"body_relaxed_{in_pcb.name}"
                relaxed_src = (
                    relaxed_pcb
                    if ((relaxed or deferred_offboard_tps) and _write_body_keepout_copy(staged_in_pcb, relaxed_pcb, relaxed, strip_refs=deferred_offboard_tps))
                    else staged_in_pcb
                )
                fallback_cmd = list(cmd)
                fallback_cmd[2] = str(relaxed_src)
                proc = _run_dp(fallback_cmd, route_env, min_t=dp_retry_min_t)
                has_any_failure = _any_failure(proc.stdout or "")
                cmd = fallback_cmd
                keepouts_relaxed = True
            # If fine-pitch/rotated pads choked on the +0.015 mm smoothing guardband, retry once at exact eff_clearance
            if out_pcb.exists() and not dp_timed_out and route_clearance > eff_clearance and has_any_failure and (dp_deadline - time.perf_counter()) >= dp_retry_rem_min:
                exact_cmd = list(cmd)
                c_idx = exact_cmd.index("--clearance") + 1
                exact_cmd[c_idx] = str(round(eff_clearance, 4))
                proc = _run_dp(exact_cmd, route_env, min_t=dp_retry_min_t)
            _tick("route", t0)
            if not out_pcb.exists():
                dp_unr_diag: list[dict[str, Any]] = []
                try:
                    dp_unr_diag = _diagnose_unrouted_endpoints(
                        board, target_nets=set(matched_diff_nets) or None, clearance_mm=eff_clearance, via_diam_mm=eff_via_size
                    )
                except Exception:
                    dp_unr_diag = []
                return json.dumps(
                    {
                        "status": "timeout" if dp_timed_out else "error",
                        "returncode": proc.returncode,
                        **({"timed_out": True} if dp_timed_out else {}),
                        "unrouted_diagnostics": dp_unr_diag,
                        **({"session_diagnostics": dp_session_diags} if dp_session_diags else {}),
                        **({"session_fallback_error": session_fallback_error} if session_fallback_error else {}),
                        "stdout_tail": (proc.stdout or "")[-800:],
                        "stderr_tail": (proc.stderr or "")[-800:],
                        "elapsed_s": _elapsed(),
                    },
                    separators=(",", ":"),
                )

        if used_dp_session_only:
            after_segs, after_vias = session_dp_after_segs, session_dp_after_vias
        else:
            after_segs, after_vias = _parse_pcb_segments_and_vias(out_pcb)
        inject_nets = set(matched_diff_nets)
        pretzel_rejected = _find_diff_pair_pretzel_nets(before_segs, after_segs, matched_lower)
        if pretzel_rejected:
            bad_p = {str(h["net"]).lower() for h in pretzel_rejected}
            bad_p_bases = {b[:-1] for b in bad_p if b}
            inject_nets = {n for n in inject_nets if n.lower() not in bad_p and n.lower()[:-1] not in bad_p_bases}
        if smd_pads:
            new_vias = _new_vias_for_nets(before_vias, after_vias, matched_lower)
            via_in_pad_rejected = find_vias_in_smd_pads(new_vias, smd_pads)
            if via_in_pad_rejected:
                # Reject the whole pair (both members) so we never inject a half-coupled pair.
                bad = {str(h["net"]).lower() for h in via_in_pad_rejected}
                bad_bases = {b[:-1] for b in bad if b}
                inject_nets = {n for n in inject_nets if n.lower() not in bad and n.lower()[:-1] not in bad_bases}
        copper_changed = (after_segs != before_segs) or (after_vias != before_vias)
        segs_added, vias_added = 0, 0
        if copper_changed and inject_nets:
            t0 = time.perf_counter()
            if fast:
                in_shorts, in_crossings, _, _, _ = _snapshot_copper_gate(in_pcb, ignore_zone_items=True)
            else:
                in_shorts, in_crossings, _ = _count_short_cross_drc(in_pcb)
            _tick("drc_pre", t0)
            t0 = time.perf_counter()
            if fast:
                out_shorts, out_crossings, _, _, bad_samples = _snapshot_copper_gate(out_pcb, ignore_zone_items=True)
            else:
                out_shorts, out_crossings, bad_samples = _count_short_cross_drc(out_pcb)
            _tick("drc_post", t0)
            if out_shorts > in_shorts or out_crossings > in_crossings:
                return json.dumps(
                    {
                        "status": "error",
                        "error": (
                            f"Refused to inject diff-pair copper: router output introduced net-new copper shorts/crossings "
                            f"(shorting_items {in_shorts}->{out_shorts}, tracks_crossing {in_crossings}->{out_crossings}). "
                            f"Live board was NOT modified."
                        ),
                        "net_patterns": net_patterns,
                        "drc_samples": bad_samples,
                        **({"via_in_pad_rejected": via_in_pad_rejected} if via_in_pad_rejected else {}),
                        **({"session_fallback_error": session_fallback_error} if session_fallback_error else {}),
                        "elapsed_s": _elapsed(),
                    },
                    separators=(",", ":"),
                )

            t0 = time.perf_counter()
            rip_set = set(inject_nets) if rip_existing else set()
            segs_added, vias_added, _, _bystander_ignored = _inject_routed_diff_into_live_board(
                board,
                before_segs,
                before_vias,
                after_segs,
                after_vias,
                rip_set,
                f"KiCad Pilot Dubins Diff-Pair: {', '.join(net_patterns[:2])}",
                allowed_nets=inject_nets,
            )
            _tick("inject", t0)

        zones_refilled = False
        if has_zones and should_refill_zones and (segs_added or vias_added):
            t0 = time.perf_counter()
            try:
                board.refill_zones()
                zones_refilled = True
                fp_now = _live_copper_fingerprint(board)
                if fp_now:
                    _ROUTE_CACHE["last_refill_fp"] = fp_now
            except Exception:
                pass
            _tick("refill", t0)

    diff_summary = _parse_router_summary(proc.stdout or "")
    failed_pairs = list(diff_summary.get("failed_diff_pairs", []) or [])
    partial_pairs = list(diff_summary.get("partial_diff_pairs", []) or [])
    incomplete_pairs = list(diff_summary.get("member_incomplete_pairs", []) or [])
    if not failed_pairs and dp_session_failed_pairs and (used_dp_session_only or segs_added == 0):
        failed_pairs = list(dp_session_failed_pairs)

    if pretzel_rejected:
        for h in pretzel_rejected:
            nb = str(h["net"])[:-1]
            if nb and nb not in failed_pairs:
                failed_pairs.append(nb)

    any_dp_failed = bool(
        failed_pairs or partial_pairs or incomplete_pairs or via_in_pad_rejected or pretzel_rejected
        or (segs_added == 0 and vias_added == 0 and bool(matched_diff_nets))
    )
    dp_unrouted_diags: list[dict[str, Any]] = []
    if any_dp_failed:
        try:
            dp_unrouted_diags = _diagnose_unrouted_endpoints(
                board,
                target_nets=set(matched_diff_nets) or None,
                clearance_mm=eff_clearance,
                via_diam_mm=eff_via_size,
            )
        except Exception:
            dp_unrouted_diags = []

    dp_ko_refs = [f"{k['ref']}:{k['tier']}:{k['mode']}" for k in keepouts]
    dp_body_ko: dict[str, Any] = {
        "enabled": bool(body_keepouts),
        "count": len(keepouts),
    }
    if verbose:
        dp_body_ko["refs"] = dp_ko_refs[:40]
        dp_body_ko["relaxed_to_magnetics_only"] = keepouts_relaxed
    else:
        if dp_ko_refs:
            mag_refs = [r for r in dp_ko_refs if ":magnetic:" in r]
            other_refs = [r for r in dp_ko_refs if ":magnetic:" not in r]
            short_refs = (mag_refs + other_refs)[:5]
            dp_body_ko["refs"] = short_refs
            if len(dp_ko_refs) > len(short_refs):
                dp_body_ko["refs_truncated"] = len(dp_ko_refs) - len(short_refs)
        if keepouts_relaxed:
            dp_body_ko["relaxed_to_magnetics_only"] = True

    dp_emi_active = bool(
        emi_protection.get("emi_soft_zones", 0)
        or emi_protection.get("noisy_components")
        or emi_protection.get("sensitive_nets")
    )

    dp_payload: dict[str, Any] = {
        "status": "ok",
        "engine": dp_engine,
        "net_patterns": net_patterns,
        "layers_used": eff_layers,
        "effective_rules": {
            "track_width_mm": round(eff_width, 4),
            "clearance_mm": round(eff_clearance, 4),
            "via_size_mm": round(eff_via_size, 4),
            "via_drill_mm": round(eff_via_drill, 4),
        },
        "fast_mode": bool(fast),
        "zones_refilled": zones_refilled,
        "segments_added": segs_added,
        "vias_added": vias_added,
        "skew_mm": dp_skew_mm,
        "failed_pairs": failed_pairs,
        "failed_count": len(failed_pairs),
        "body_keepouts": dp_body_ko,
        "elapsed_s": _elapsed(),
        "undoable": True,
    }
    if partial_pairs or verbose:
        dp_payload["partial_pairs"] = partial_pairs
    if incomplete_pairs or verbose:
        dp_payload["incomplete_pairs"] = incomplete_pairs
    if dp_emi_active or verbose:
        dp_payload["emi_protection"] = emi_protection
    if via_in_pad_rejected or verbose:
        dp_payload["via_in_pad_rejected"] = via_in_pad_rejected
    if pretzel_rejected:
        dp_payload["pretzel_self_loop_rejected"] = pretzel_rejected
    if any_dp_failed or verbose:
        dp_payload["unrouted_diagnostics"] = dp_unrouted_diags
    if dp_session_diags and (any_dp_failed or verbose):
        dp_payload["session_diagnostics"] = dp_session_diags
    if session_fallback_error:
        dp_payload["session_fallback_error"] = session_fallback_error
    if verbose or any_dp_failed:
        dp_payload["router_summary"] = "\n".join((proc.stdout or "").splitlines()[-8:])

    return json.dumps(dp_payload, separators=(",", ":"))


# ---------------------------------------------------------------------------
# 3-Stage Smart Group Move & Re-Route Helpers
# ---------------------------------------------------------------------------

def _pt_seg_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 < 1e-9:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _is_axis_aligned(sx: float, sy: float, ex: float, ey: float, horizontal: bool) -> bool:
    dx, dy = abs(ex - sx), abs(ey - sy)
    if horizontal:
        return dx >= 0.25 and dy <= 0.03
    return dy >= 0.25 and dx <= 0.03


def _pair_diff_nets(net_names: list[str]) -> tuple[list[tuple[str, str]], list[str]]:
    """Auto-detect differential pairs (+ / -, _P / _N, _DP / _DN) from a list of net names."""
    remaining = list(net_names)
    pairs: list[tuple[str, str]] = []
    used: set[str] = set()

    def _base(n: str) -> tuple[str, str] | None:
        for pos_s, neg_s in (("+", "-"), ("_P", "_N"), ("_DP", "_DN"), ("P", "N")):
            if n.endswith(pos_s) and len(n) > len(pos_s):
                return (n[: -len(pos_s)], "+")
            if n.endswith(neg_s) and len(n) > len(neg_s):
                return (n[: -len(neg_s)], "-")
        return None

    by_base: dict[str, dict[str, str]] = {}
    for n in remaining:
        b = _base(n)
        if b:
            by_base.setdefault(b[0], {})[b[1]] = n
    for base, sides in by_base.items():
        if "+" in sides and "-" in sides:
            pairs.append((sides["+"], sides["-"]))
            used.add(sides["+"])
            used.add(sides["-"])
    singles = [n for n in remaining if n not in used]
    return pairs, singles


def _seg_intersects_box(ax: float, ay: float, bx: float, by: float, box: tuple[float, float, float, float]) -> bool:
    """Return True if segment AB intersects or lies inside axis-aligned box (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = box
    if max(ax, bx) < x0 or min(ax, bx) > x1 or max(ay, by) < y0 or min(ay, by) > y1:
        return False
    # Sample 9 points along AB (fast and exact enough for short PCB segments)
    for k in range(9):
        t = k / 8.0
        px = ax + t * (bx - ax)
        py = ay + t * (by - ay)
        if x0 <= px <= x1 and y0 <= py <= y1:
            return True
    return False


def _segs_intersect(
    a1: tuple[float, float], a2: tuple[float, float], b1: tuple[float, float], b2: tuple[float, float]
) -> bool:
    """Return True if closed 2D line segments a1-a2 and b1-b2 intersect."""
    def _orient(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    o1, o2 = _orient(a1, a2, b1), _orient(a1, a2, b2)
    o3, o4 = _orient(b1, b2, a1), _orient(b1, b2, a2)
    if (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0):
        return True
    return False


def _seg_seg_clearance_ok(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
    min_dist: float,
) -> bool:
    if _segs_intersect(a1, a2, b1, b2):
        return False
    if (
        _pt_seg_dist(a1[0], a1[1], b1[0], b1[1], b2[0], b2[1]) < min_dist
        or _pt_seg_dist(a2[0], a2[1], b1[0], b1[1], b2[0], b2[1]) < min_dist
        or _pt_seg_dist(b1[0], b1[1], a1[0], a1[1], a2[0], a2[1]) < min_dist
        or _pt_seg_dist(b2[0], b2[1], a1[0], a1[1], a2[0], a2[1]) < min_dist
    ):
        return False
    return True


def _plan_stage1_slide(
    net_name: str,
    moved_pads: list[tuple[float, float]],
    net_tracks: list[Track],
    dx_mm: float,
    dy_mm: float,
    foreign_obstacles: list[tuple[float, float, float]],  # (ox, oy, min_clearance_mm)
    moved_fp_boxes_after: list[tuple[float, float, float, float]],
    moved_fp_boxes_before: list[tuple[float, float, float, float]],
    foreign_segs_by_layer: dict[int, list[tuple[float, float, float, float, float]]] | None = None,
    clearance_mm: float = 0.2,
) -> dict[str, tuple[tuple[float, float], tuple[float, float]]] | None:
    """Stage 1: Attempt clean collinear slide/extend for all moved pads on `net_name`.

    - Treats short lead-out stubs inside a moved footprint's own body as rigid (never stretches
      an internal pad-exit stub straight across an IC's other pads!).
    - Checks shifted & stretched segments against POST-MOVE foreign pads & vias using true
      pad-radius + half-track-width + clearance margins.
    """
    horiz = abs(dy_mm) < 0.02 and abs(dx_mm) >= 0.02
    vert = abs(dx_mm) < 0.02 and abs(dy_mm) >= 0.02
    if not (horiz or vert):
        return None

    eps = 0.08
    coords: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {
        tr.id.value: ((to_mm(tr.start.x), to_mm(tr.start.y)), (to_mm(tr.end.x), to_mm(tr.end.y)))
        for tr in net_tracks
    }
    widths: dict[str, float] = {tr.id.value: to_mm(tr.width) for tr in net_tracks}
    layers_by_tid: dict[str, int] = {tr.id.value: int(tr.layer) for tr in net_tracks}
    planned: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}

    def _inside_any_box(pt: tuple[float, float], boxes: list[tuple[float, float, float, float]]) -> bool:
        return any(b[0] <= pt[0] <= b[2] and b[1] <= pt[1] <= b[3] for b in boxes)

    # Track which segment ID is the newly-stretched outer collinear segment (only check THAT
    # stretched span against foreign obstacles — original rigid lead-out stubs inside the
    # footprint's own pin pitch were already legally connected before the move).
    stretched_tids: set[str] = set()

    for px, py in moved_pads:
        cur_pt = (px, py)
        visited: set[str] = set()
        chain: list[tuple[str, str]] = []
        found_collinear = False

        for _hop in range(7):
            candidates = []
            for tid, (s_pt, e_pt) in coords.items():
                if tid in visited:
                    continue
                if math.hypot(s_pt[0] - cur_pt[0], s_pt[1] - cur_pt[1]) <= eps:
                    candidates.append((tid, "s", e_pt))
                elif math.hypot(e_pt[0] - cur_pt[0], e_pt[1] - cur_pt[1]) <= eps:
                    candidates.append((tid, "e", s_pt))
            if len(candidates) != 1:
                break
            tid, near_end, far_pt = candidates[0]
            visited.add(tid)
            s_pt, e_pt = coords[tid]
            seg_len = math.hypot(e_pt[0] - s_pt[0], e_pt[1] - s_pt[1])

            far_inside_fp = _inside_any_box(far_pt, moved_fp_boxes_before)

            if not far_inside_fp and _is_axis_aligned(s_pt[0], s_pt[1], e_pt[0], e_pt[1], horizontal=horiz):
                near_pt = s_pt if near_end == "s" else e_pt
                new_near = (near_pt[0] + dx_mm, near_pt[1] + dy_mm)
                old_vec = (far_pt[0] - near_pt[0], far_pt[1] - near_pt[1])
                new_vec = (far_pt[0] - new_near[0], far_pt[1] - new_near[1])
                dot = old_vec[0] * new_vec[0] + old_vec[1] * new_vec[1]
                new_len = math.hypot(*new_vec)
                if dot <= 0 or new_len < 0.35:
                    return None
                for stid, _ in chain:
                    ss, se = planned.get(stid, coords[stid])
                    planned[stid] = ((ss[0] + dx_mm, ss[1] + dy_mm), (se[0] + dx_mm, se[1] + dy_mm))
                cur_s, cur_e = planned.get(tid, coords[tid])
                planned[tid] = (new_near, cur_e) if near_end == "s" else (cur_s, new_near)
                stretched_tids.add(tid)
                found_collinear = True
                break
            else:
                if seg_len > 6.0:
                    return None
                chain.append((tid, near_end))
                cur_pt = far_pt

        if not found_collinear:
            return None

    # Verify ALL moved/stretched segments don't collide with ANY post-move foreign pad, via, OR same-layer track!
    for tid, (ns, ne) in planned.items():
        half_w = widths.get(tid, 0.25) / 2.0
        if tid in stretched_tids:
            for ox, oy, obs_rad in foreign_obstacles:
                if _pt_seg_dist(ox, oy, ns[0], ns[1], ne[0], ne[1]) < (obs_rad + half_w + clearance_mm):
                    return None
        if foreign_segs_by_layer:
            t_lyr = layers_by_tid.get(tid, 0)
            for fsx, fsy, fex, fey, fhw in foreign_segs_by_layer.get(t_lyr) or []:
                if not _seg_seg_clearance_ok(ns, ne, (fsx, fsy), (fex, fey), fhw + half_w + clearance_mm):
                    return None

    return planned


def _pad_copper_radius_mm(pad) -> float:
    """Return conservative copper-hit radius (mm) around a pad center so edge-terminated traces count as connected."""
    try:
        ps = getattr(pad, "padstack", None)
        if ps and getattr(ps, "copper_layers", None):
            best = 0.0
            for cl in ps.copper_layers:
                sz = getattr(cl, "size", None)
                if sz is not None:
                    r = math.hypot(to_mm(sz.x) / 2.0, to_mm(sz.y) / 2.0)
                    if r > best:
                        best = r
            if best > 0.05:
                return max(best + 0.15, 0.85)
    except Exception:
        pass
    return 0.95


def _smooth_unnatural_jogs(board, net_names: list[str], clearance_mm: float = 0.2) -> int:
    """Straighten acute hairpins & short V-dips (like sharp pad-entry hooks) when the direct chord is obstacle-free."""
    if not net_names:
        return 0
    _pwr_re = re.compile(r"^(\+?3\.?3v|\+?5v|\+?12v|\+?24v|vcc|vdd|vbat|vbus|vin|vout|gnd.*)$", re.IGNORECASE)
    net_set = {n.lower() for n in net_names if n and not _pwr_re.match(n.strip())}
    if not net_set:
        return 0
    all_trks = [t for t in board.get_tracks() if isinstance(t, Track)]
    all_vias = list(board.get_vias())

    # Collect pad/via anchors (protected endpoints) & foreign obstacles per net
    pad_pts: set[tuple[int, int]] = set()
    pads_list: list[tuple[str, float, float, float]] = []
    for fp in board.get_footprints():
        if not fp.definition:
            continue
        for p in fp.definition.pads:
            px, py = to_mm(p.position.x), to_mm(p.position.y)
            pad_pts.add((round(px * 20), round(py * 20)))
            pads_list.append(((p.net.name if p.net else "").lower(), px, py, max(0.45, _pad_copper_radius_mm(p) - 0.15)))
    vias_list: list[tuple[str, float, float, float]] = []
    for v in all_vias:
        vx, vy = to_mm(v.position.x), to_mm(v.position.y)
        pad_pts.add((round(vx * 20), round(vy * 20)))
        vias_list.append(((v.net.name if v.net else "").lower(), vx, vy, max(0.3, to_mm(v.diameter) / 2.0)))

    def _k(pt: tuple[float, float]) -> tuple[int, int]:
        return (round(pt[0] * 20), round(pt[1] * 20))

    groups: dict[tuple[str, int, float], list[Track]] = {}
    for tr in all_trks:
        nlow = (tr.net.name if tr.net else "").lower()
        if nlow in net_set:
            groups.setdefault((nlow, int(tr.layer), round(to_mm(tr.width), 3)), []).append(tr)

    to_remove: list[Track] = []
    to_create: list[Track] = []
    smoothed = 0

    for (nlow, layer_id, w_mm), trks in groups.items():
        if len(trks) < 2:
            continue
        foreign_obs = [(x, y, r) for on, x, y, r in pads_list if on != nlow] + [
            (x, y, r) for on, x, y, r in vias_list if on != nlow
        ]
        foreign_segs = [
            (to_mm(t.start.x), to_mm(t.start.y), to_mm(t.end.x), to_mm(t.end.y), to_mm(t.width) / 2.0)
            for t in all_trks
            if int(t.layer) == layer_id and (t.net.name if t.net else "").lower() != nlow
        ]

        def _chord_clear(a: tuple[float, float], b: tuple[float, float]) -> bool:
            half_w = w_mm / 2.0
            for ox, oy, orad in foreign_obs:
                if _pt_seg_dist(ox, oy, a[0], a[1], b[0], b[1]) < (orad + half_w + clearance_mm + 0.05):
                    return False
            for fsx, fsy, fex, fey, fhw in foreign_segs:
                if not _seg_seg_clearance_ok(a, b, (fsx, fsy), (fex, fey), fhw + half_w + clearance_mm + 0.05):
                    return False
            return True

        segs: dict[str, tuple[tuple[float, float], tuple[float, float], Track]] = {
            tr.id.value: ((to_mm(tr.start.x), to_mm(tr.start.y)), (to_mm(tr.end.x), to_mm(tr.end.y)), tr)
            for tr in trks
        }
        vsegs = dict(segs)
        replaced: set[str] = set()

        changed = True
        while changed:
            changed = False
            adj: dict[tuple[int, int], list[str]] = {}
            for sid, (s, e, _) in vsegs.items():
                adj.setdefault(_k(s), []).append(sid)
                adj.setdefault(_k(e), []).append(sid)
            for pk, sids in list(adj.items()):
                if len(sids) != 2 or pk in pad_pts:
                    continue
                id1, id2 = sids[0], sids[1]
                if id1 not in vsegs or id2 not in vsegs:
                    continue
                s1, e1, proto = vsegs[id1]
                s2, e2, _ = vsegs[id2]
                a, mid = (e1, s1) if _k(s1) == pk else (s1, e1)
                b = e2 if _k(s2) == pk else s2
                l1 = math.hypot(mid[0] - a[0], mid[1] - a[1])
                l2 = math.hypot(b[0] - mid[0], b[1] - mid[1])
                lc = math.hypot(b[0] - a[0], b[1] - a[1])
                if l1 < 1e-4 or l2 < 1e-4:
                    continue
                # Incoming vector (a->mid) dot outgoing (mid->b): < 0.25 means sharp >75 deg turn / acute hairpin!
                dot = ((mid[0] - a[0]) * (b[0] - mid[0]) + (mid[1] - a[1]) * (b[1] - mid[1])) / (l1 * l2)
                is_hairpin_or_dip = (dot < 0.25 and min(l1, l2) <= 3.0) or (
                    l1 <= 2.4 and l2 <= 2.4 and (l1 + l2 - lc) >= 0.2
                )
                if is_hairpin_or_dip and _chord_clear(a, b):
                    if id1 in segs:
                        replaced.add(id1)
                    if id2 in segs:
                        replaced.add(id2)
                    vsegs.pop(id1)
                    vsegs.pop(id2)
                    vsegs[f"sm_{smoothed}"] = (a, b, proto)
                    smoothed += 1
                    changed = True
                    break

        for oid in replaced:
            to_remove.append(segs[oid][2])
        for sid, (a, b, proto) in vsegs.items():
            if sid.startswith("sm_"):
                nt = Track()
                nt.net = proto.net
                nt.layer = proto.layer
                nt.width = from_mm(w_mm)
                nt.start = Vector2.from_xy_mm(a[0], a[1])
                nt.end = Vector2.from_xy_mm(b[0], b[1])
                to_create.append(nt)

    if to_remove or to_create:
        with live_commit(board, f"KiCad Pilot: smooth {smoothed} sharp jog(s)"):
            if to_remove:
                board.remove_items(to_remove)
            if to_create:
                board.create_items(to_create)
    return smoothed


def _prune_dangling_stubs(board, net_names: list[str]) -> int:
    """Remove dead-end copper stubs (degree-1 endpoints touching no pad/via/other segment) on partially ripped nets."""
    if not net_names:
        return 0
    _pwr_re = re.compile(r"^(\+?3\.?3v|\+?5v|\+?12v|\+?24v|vcc|vdd|vbat|vbus|vin|vout|gnd.*)$", re.IGNORECASE)
    net_set = {n.lower() for n in net_names if n and not _pwr_re.match(n.strip())}
    if not net_set:
        return 0
    seg_eps = 0.12

    # Collect pads (with real copper hit radius!) & vias per net
    anchors_by_net: dict[str, list[tuple[float, float, float]]] = {}
    for fp in board.get_footprints():
        if not fp.definition:
            continue
        for p in fp.definition.pads:
            if p.net and p.net.name and p.net.name.lower() in net_set:
                anchors_by_net.setdefault(p.net.name.lower(), []).append(
                    (to_mm(p.position.x), to_mm(p.position.y), _pad_copper_radius_mm(p))
                )
    for v in board.get_vias():
        if v.net and v.net.name and v.net.name.lower() in net_set:
            vrad = max(0.35, to_mm(v.diameter) / 2.0 + 0.12)
            anchors_by_net.setdefault(v.net.name.lower(), []).append(
                (to_mm(v.position.x), to_mm(v.position.y), vrad)
            )

    tracks = [
        tr for tr in board.get_tracks()
        if isinstance(tr, Track) and tr.net and tr.net.name and tr.net.name.lower() in net_set
    ]
    if not tracks:
        return 0

    alive = {tr.id.value: tr for tr in tracks}
    endpoints = {
        tr.id.value: (
            tr.net.name.lower(),
            int(tr.layer),
            (to_mm(tr.start.x), to_mm(tr.start.y)),
            (to_mm(tr.end.x), to_mm(tr.end.y)),
        )
        for tr in tracks
    }

    removed: list[Track] = []
    while True:
        pruned_this_pass = []
        for tid, (nlow, layer, sp, ep) in list(endpoints.items()):
            if tid not in alive:
                continue
            anchors = anchors_by_net.get(nlow) or []

            def _is_connected(pt: tuple[float, float]) -> bool:
                if any(math.hypot(pt[0] - ax, pt[1] - ay) <= arad for ax, ay, arad in anchors):
                    return True
                for otid, (onlow, olayer, osp, oep) in endpoints.items():
                    if otid == tid or otid not in alive or onlow != nlow or olayer != layer:
                        continue
                    if (
                        math.hypot(pt[0] - osp[0], pt[1] - osp[1]) <= seg_eps
                        or math.hypot(pt[0] - oep[0], pt[1] - oep[1]) <= seg_eps
                        or _pt_seg_dist(pt[0], pt[1], osp[0], osp[1], oep[0], oep[1]) <= seg_eps
                    ):
                        return True
                return False

            if not _is_connected(sp) or not _is_connected(ep):
                pruned_this_pass.append(tid)

        if not pruned_this_pass:
            break
        for tid in pruned_this_pass:
            removed.append(alive.pop(tid))

    if removed:
        with live_commit(board, f"KiCad Pilot: prune {len(removed)} dangling stub(s)"):
            board.remove_items(removed)
    return len(removed)


def _pad_is_through_hole(pad) -> bool:
    try:
        ps = getattr(pad, "padstack", None)
        if ps is None:
            return False
        if getattr(ps, "type", None) == 1:
            return True
        dr = getattr(ps, "drill", None)
        if dr and getattr(dr, "diameter", None) and to_mm(dr.diameter.x) > 0.05:
            return True
    except Exception:
        pass
    return False


def _local_net_width_and_layer(
    board,
    net_name: str,
    ntrs: list[Track],
    anchor_pts: list[tuple[float, float]],
    local_box: tuple[float, float, float, float],
    proj_rules: dict[str, Any],
) -> tuple[float, str]:
    """Preserve the ACTUAL local fat width of tracks touching the moved pads (never neck down a 2.0mm power bus!)."""
    nc = resolve_net_rule(proj_rules, net_name)
    nc_w = float(nc["track_width_mm"])
    if not ntrs:
        return (round(max(nc_w, 0.25), 3), "F.Cu")

    near_pad_trks: list[Track] = []
    in_box_trks: list[Track] = []
    for t in ntrs:
        sx, sy = to_mm(t.start.x), to_mm(t.start.y)
        ex, ey = to_mm(t.end.x), to_mm(t.end.y)
        if anchor_pts and any(
            min(math.hypot(sx - ax, sy - ay), math.hypot(ex - ax, ey - ay)) <= 3.5
            for ax, ay in anchor_pts
        ):
            near_pad_trks.append(t)
        if (local_box[0] <= sx <= local_box[2] and local_box[1] <= sy <= local_box[3]) or (
            local_box[0] <= ex <= local_box[2] and local_box[1] <= ey <= local_box[3]
        ):
            in_box_trks.append(t)

    # Prefer tracks touching the moved pad(s), then local_box, then full net; use MAX for fat power traces!
    sample = near_pad_trks or in_box_trks or ntrs
    max_local_w = max(to_mm(t.width) for t in sample)
    med_local_w = statistics.median(to_mm(t.width) for t in sample)
    chosen_w = max_local_w if max_local_w >= 0.6 else med_local_w
    eff_w = round(max(chosen_w, nc_w), 3)

    layer_counts: dict[str, int] = {}
    for t in sample:
        ln = board.get_layer_name(t.layer)
        layer_counts[ln] = layer_counts.get(ln, 0) + 1
    primary_layer = max(layer_counts, key=layer_counts.get)
    return (eff_w, primary_layer)


def move_group_and_reroute(
    references: list[str],
    dx_mm: float = 0.0,
    dy_mm: float = 0.0,
    reroute_external: bool = True,
    clearance_mm: float = 0.2,
    via_size_mm: float = 0.6,
    via_drill_mm: float = 0.3,
    verify_drc: bool | None = None,
    abort_on_collision: bool = False,
    auto_nudge: bool = True,
    refill_zones: bool = True,
    auto_stitch_gnd: bool = True,
    dry_run: bool = False,
) -> str:
    """3-Stage Smart Group Move & Re-Route (DRC-rule-aware, high-current-safe, through-hole-collision-aware).

    - Checks post-move courtyard collisions against stationary footprints (reports all collisions; aborts if `abort_on_collision=True`).
    - Automatically detects foreign tracks/vias colliding with moved pads (including ALL layers for through-hole connectors!)
      and rips & cleanly reroutes them around the moved component.
    - Preserves local pad-attached MAX track widths + `.kicad_pro` netclasses so fat power buses (e.g. `+12V` 2.0mm)
      NEVER neck down to thin traces!
    - Routes high-current traces (`>= 0.6mm`) FIRST with planar-layer preference (`layers=[orig_layer]`) and scaled
      high-current vias (`0.9-1.0mm / 0.5-0.6mm`) if a layer jump is unavoidable.
    - Explicit overrides: `auto_nudge=False` locks exact mechanical coordinates, `refill_zones=False` skips zone refills,
      `auto_stitch_gnd=False` skips automatic GND island stitching, and `dry_run=True` previews collisions/plan without mutating.
    """
    if not references:
        return json.dumps({"status": "error", "error": "Provide at least one footprint reference."}, separators=(",", ":"))

    _, board = connect()
    proj_rules = load_project_rules_dict(board)
    clearance_mm = max(clearance_mm, float(proj_rules["rules"]["min_clearance_mm"]))
    via_size_mm = max(via_size_mm, float(proj_rules["rules"]["min_via_diameter_mm"]))
    via_drill_mm = max(via_drill_mm, float(proj_rules["rules"]["min_via_drill_mm"]))
    run_verify_drc = False if dry_run else (auto_drc_enabled() if verify_drc is None else bool(verify_drc))
    before_drc = snapshot_drc_signatures(board) if run_verify_drc else None

    by_ref = fp_by_ref(board)
    group_fps = [by_ref[r] for r in references if r in by_ref]
    missing = [r for r in references if r not in by_ref]
    if not group_fps:
        return json.dumps({"status": "error", "error": "None of the specified references were found.", "missing": missing}, separators=(",", ":"))

    group_set = {fp.reference_field.text.value for fp in group_fps if fp.reference_field}

    def _fp_box(fp) -> tuple[float, float, float, float]:
        """Return physical courtyard bounding box (ignoring oversized antenna keepouts/floating silkscreen like U3!)."""
        pad_box = None
        if fp.definition and fp.definition.pads:
            pxs, pys = [], []
            for p in fp.definition.pads:
                px, py = to_mm(p.position.x), to_mm(p.position.y)
                pr = max(0.35, _pad_copper_radius_mm(p) - 0.15)
                pxs.extend([px - pr, px + pr])
                pys.extend([py - pr, py + pr])
            if pxs and pys:
                pad_box = (min(pxs) - 0.5, min(pys) - 0.5, max(pxs) + 0.5, max(pys) + 0.5)
        try:
            bb = board.get_item_bounding_box(fp, include_text=False)
            if bb is not None and to_mm(bb.size.x) > 0.1 and to_mm(bb.size.y) > 0.1:
                x0, y0 = to_mm(bb.pos.x), to_mm(bb.pos.y)
                x1, y1 = x0 + to_mm(bb.size.x), y0 + to_mm(bb.size.y)
                if pad_box is not None:
                    # Clamp out giant antenna keepout zones / User.Drawings (> 6mm beyond actual pads on any side)
                    pw = pad_box[2] - pad_box[0]
                    ph = pad_box[3] - pad_box[1]
                    if (x1 - x0) > pw + 8.0 or (y1 - y0) > ph + 8.0:
                        return pad_box
                return (x0, y0, x1, y1)
        except Exception:
            pass
        if pad_box is not None:
            return pad_box
        cx, cy = to_mm(fp.position.x), to_mm(fp.position.y)
        return (cx - 1.2, cy - 1.2, cx + 1.2, cy + 1.2)

    # Pre-move courtyard collision check against stationary footprints (both layers if either is through-hole!)
    courtyard_collisions: list[dict[str, Any]] = []
    for mfp in group_fps:
        mref = mfp.reference_field.text.value
        m_th = any(_pad_is_through_hole(p) for p in (mfp.definition.pads if mfp.definition else []))
        mx0, my0, mx1, my1 = _fp_box(mfp)
        nmx0, nmy0, nmx1, nmy1 = mx0 + dx_mm, my0 + dy_mm, mx1 + dx_mm, my1 + dy_mm
        for sref, sfp in by_ref.items():
            if sref in group_set:
                continue
            s_th = any(_pad_is_through_hole(p) for p in (sfp.definition.pads if sfp.definition else []))
            if not (m_th or s_th or mfp.layer == sfp.layer):
                continue
            sx0, sy0, sx1, sy1 = _fp_box(sfp)
            ox = min(nmx1, sx1) - max(nmx0, sx0)
            oy = min(nmy1, sy1) - max(nmy0, sy0)
            if ox > 0.35 and oy > 0.35:
                courtyard_collisions.append(
                    {
                        "moved": mref,
                        "collides_with": sref,
                        "overlap_mm": [round(ox, 2), round(oy, 2)],
                        "through_hole_involved": bool(m_th or s_th),
                    }
                )

    if abort_on_collision and courtyard_collisions:
        return json.dumps(
            {
                "status": "blocked_by_collision",
                "courtyard_collisions": courtyard_collisions,
                "message": "Move aborted because destination courtyard overlaps existing component(s). Adjust dx_mm/dy_mm or pass abort_on_collision=False.",
            },
            separators=(",", ":"),
        )

    # Auto-nudge off foreign opposite-layer tracks / wide power buses when a moved PTH pad would land on them
    auto_nudge_result: dict[str, Any] | None = None
    _pre_tracks = [tr for tr in board.get_tracks() if isinstance(tr, Track) and tr.net and tr.net.name]
    _moved_th_pads: list[tuple[str, float, float, float, int]] = []
    for mfp in group_fps:
        if not mfp.definition:
            continue
        for p in mfp.definition.pads:
            if _pad_is_through_hole(p):
                pn = p.net.name if p.net and p.net.name else ""
                _moved_th_pads.append((pn, to_mm(p.position.x), to_mm(p.position.y), max(0.65, _pad_copper_radius_mm(p)), int(mfp.layer)))

    if auto_nudge and _moved_th_pads and _pre_tracks:
        def _count_pth_track_hits(cdx: float, cdy: float) -> list[str]:
            hits: list[str] = []
            for pn, px, py, pr, fp_lyr in _moved_th_pads:
                npx, npy = px + cdx, py + cdy
                for tr in _pre_tracks:
                    tn = tr.net.name
                    if tn == pn:
                        continue
                    # Focus on opposite-layer tracks or wide buses (>= 0.45 mm) that shouldn't be ripped
                    tw = to_mm(tr.width)
                    if int(tr.layer) == fp_lyr and tw < 0.45:
                        continue
                    sx, sy = to_mm(tr.start.x), to_mm(tr.start.y)
                    ex, ey = to_mm(tr.end.x), to_mm(tr.end.y)
                    if _pt_seg_dist(npx, npy, sx, sy, ex, ey) < (pr + tw * 0.5 + clearance_mm + 0.15):
                        hits.append(tn)
                        break
            return hits

        init_hits = _count_pth_track_hits(dx_mm, dy_mm)
        if init_hits:
            from tools.placement import _get_board_edge_bbox
            _eb = _get_board_edge_bbox(board)
            # Prefer nudging orthogonal to the primary move axis first
            cand_nudges: list[tuple[float, float]] = []
            if abs(dx_mm) >= abs(dy_mm):
                for d in (0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 2.0, -2.0, 2.5, -2.5):
                    cand_nudges.append((0.0, d))
                for d in (0.5, -0.5, 1.0, -1.0):
                    cand_nudges.append((d, 0.0))
            else:
                for d in (0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 2.0, -2.0, 2.5, -2.5):
                    cand_nudges.append((d, 0.0))
                for d in (0.5, -0.5, 1.0, -1.0):
                    cand_nudges.append((0.0, d))

            stat_boxes = [
                (_fp_box(sfp), any(_pad_is_through_hole(p) for p in (sfp.definition.pads if sfp.definition else [])), sfp.layer)
                for sref, sfp in by_ref.items()
                if sref not in group_set
            ]
            for ndx, ndy in cand_nudges:
                tdx, tdy = round(dx_mm + ndx, 3), round(dy_mm + ndy, 3)
                if _count_pth_track_hits(tdx, tdy):
                    continue
                # Verify zero courtyard collisions & inside Edge.Cuts
                ok_nudge = True
                for mfp in group_fps:
                    mx0, my0, mx1, my1 = _fp_box(mfp)
                    nmx0, nmy0, nmx1, nmy1 = mx0 + tdx, my0 + tdy, mx1 + tdx, my1 + tdy
                    if _eb is not None and not (_eb[0] + 0.5 <= nmx0 and nmx1 <= _eb[2] - 0.5 and _eb[1] + 0.5 <= nmy0 and nmy1 <= _eb[3] - 0.5):
                        ok_nudge = False
                        break
                    m_th = any(_pad_is_through_hole(p) for p in (mfp.definition.pads if mfp.definition else []))
                    for (sx0, sy0, sx1, sy1), s_th, s_lyr in stat_boxes:
                        if not (m_th or s_th or mfp.layer == s_lyr):
                            continue
                        if (min(nmx1, sx1) - max(nmx0, sx0)) > 0.35 and (min(nmy1, sy1) - max(nmy0, sy0)) > 0.35:
                            ok_nudge = False
                            break
                    if not ok_nudge:
                        break
                if ok_nudge:
                    auto_nudge_result = {
                        "requested_delta_mm": [dx_mm, dy_mm],
                        "nudge_mm": [ndx, ndy],
                        "applied_delta_mm": [tdx, tdy],
                        "cleared_foreign_tracks": sorted(set(init_hits)),
                    }
                    dx_mm, dy_mm = tdx, tdy
                    break

    # Gather net connectivity, moved pad coords, and POST-MOVE obstacle positions (with real pad/via radii!)
    net_to_refs: dict[str, set[str]] = {}
    moved_pads_by_net: dict[str, list[tuple[float, float]]] = {}
    moved_pads_after_info: list[tuple[str, float, float, float, bool, int]] = []
    post_pads_by_net: dict[str, list[tuple[float, float, float]]] = {}
    post_vias_by_net: dict[str, list[tuple[float, float, float]]] = {}
    moved_fp_boxes_before: list[tuple[float, float, float, float]] = []
    moved_fp_boxes_after: list[tuple[float, float, float, float]] = []

    for fp in board.get_footprints():
        ref = fp.reference_field.text.value if fp.reference_field else ""
        if not ref or not fp.definition:
            continue
        is_moved = ref in group_set
        if is_moved:
            bx0, by0, bx1, by1 = _fp_box(fp)
            moved_fp_boxes_before.append((bx0, by0, bx1, by1))
            moved_fp_boxes_after.append((bx0 + dx_mm, by0 + dy_mm, bx1 + dx_mm, by1 + dy_mm))
        for p in fp.definition.pads:
            nname = p.net.name if p.net and p.net.name else ""
            px, py = to_mm(p.position.x), to_mm(p.position.y)
            is_th = _pad_is_through_hole(p)
            pad_r = max(0.65, _pad_copper_radius_mm(p) - 0.15)
            post_px = px + dx_mm if is_moved else px
            post_py = py + dy_mm if is_moved else py
            post_pads_by_net.setdefault(nname, []).append((post_px, post_py, pad_r))
            if nname:
                net_to_refs.setdefault(nname, set()).add(ref)
                if is_moved:
                    moved_pads_by_net.setdefault(nname, []).append((px, py))
            if is_moved:
                moved_pads_after_info.append((nname, post_px, post_py, pad_r, is_th, int(fp.layer)))

    all_vias = list(board.get_vias())
    for v in all_vias:
        vn = v.net.name if v.net else ""
        vr = max(0.3, to_mm(v.diameter) / 2.0)
        post_vias_by_net.setdefault(vn, []).append((to_mm(v.position.x), to_mm(v.position.y), vr))

    group_nets = {n for n, refs in net_to_refs.items() if refs & group_set}
    internal_nets = {n for n in group_nets if net_to_refs[n].issubset(group_set)}
    zone_nets = {z.net.name for z in board.get_zones() if z.net and z.net.name}
    plane_group_nets = {n for n in (group_nets - internal_nets) if n in zone_nets}
    external_signal_nets = sorted(group_nets - internal_nets - plane_group_nets)

    all_tracks = [tr for tr in board.get_tracks() if isinstance(tr, Track)]
    tracks_by_net: dict[str, list[Track]] = {}
    for tr in all_tracks:
        if tr.net and tr.net.name:
            tracks_by_net.setdefault(tr.net.name, []).append(tr)

    # Carry GND/plane fanout stubs + leaf via rigidly with moved footprints (e.g. D4 Pin 2 GND via!)
    plane_stub_track_ids: set[str] = set()
    plane_leaf_via_ids: set[str] = set()
    eps = 0.08
    for pnet in plane_group_nets:
        p_tracks = tracks_by_net.get(pnet) or []
        p_vias = [v for v in all_vias if v.net and v.net.name == pnet]
        for px, py in moved_pads_by_net.get(pnet) or []:
            cur = (px, py)
            chain_tids: list[str] = []
            visited_t: set[str] = set()
            leaf_vid: str | None = None
            for _hop in range(5):
                hits = []
                for tr in p_tracks:
                    tid = tr.id.value
                    if tid in visited_t:
                        continue
                    sx, sy = to_mm(tr.start.x), to_mm(tr.start.y)
                    ex, ey = to_mm(tr.end.x), to_mm(tr.end.y)
                    if math.hypot(sx - cur[0], sy - cur[1]) <= eps:
                        hits.append((tid, (ex, ey), math.hypot(ex - sx, ey - sy)))
                    elif math.hypot(ex - cur[0], ey - cur[1]) <= eps:
                        hits.append((tid, (sx, sy), math.hypot(ex - sx, ey - sy)))
                if len(hits) != 1 or hits[0][2] > 6.0:
                    break
                tid, nxt, _ = hits[0]
                visited_t.add(tid)
                chain_tids.append(tid)
                cur = nxt
                # Check if cur lands on a leaf via (a via with no other tracks attached)
                for v in p_vias:
                    vx, vy = to_mm(v.position.x), to_mm(v.position.y)
                    if math.hypot(vx - cur[0], vy - cur[1]) <= eps:
                        # Count other tracks touching this via
                        other_touches = sum(
                            1
                            for tr in p_tracks
                            if tr.id.value not in visited_t
                            and (
                                math.hypot(to_mm(tr.start.x) - vx, to_mm(tr.start.y) - vy) <= eps
                                or math.hypot(to_mm(tr.end.x) - vx, to_mm(tr.end.y) - vy) <= eps
                            )
                        )
                        if other_touches == 0:
                            leaf_vid = v.id.value
                        break
                if leaf_vid:
                    break
            if chain_tids and leaf_vid:
                # Verify shifted leaf via won't collide with any foreign post-move pad/via
                lv = next(v for v in p_vias if v.id.value == leaf_vid)
                nvx, nvy = to_mm(lv.position.x) + dx_mm, to_mm(lv.position.y) + dy_mm
                clear = True
                for onet, pts in post_pads_by_net.items():
                    if onet != pnet:
                        for ox, oy, orad in pts:
                            if math.hypot(nvx - ox, nvy - oy) < (orad + 0.45):
                                clear = False
                                break
                    if not clear:
                        break
                if clear:
                    plane_stub_track_ids.update(chain_tids)
                    plane_leaf_via_ids.add(leaf_vid)

    # Compute local bounding box around OLD + NEW positions of moved footprints (padded 6mm) for Stage 2
    xs, ys = [], []
    for bx0, by0, bx1, by1 in moved_fp_boxes_before + moved_fp_boxes_after:
        xs.extend([bx0, bx1])
        ys.extend([by0, by1])
    for fp in group_fps:
        fx, fy = to_mm(fp.position.x), to_mm(fp.position.y)
        xs.extend([fx, fx + dx_mm])
        ys.extend([fy, fy + dy_mm])
    pad_m = 6.0
    local_box = (min(xs) - pad_m, min(ys) - pad_m, max(xs) + pad_m, max(ys) + pad_m)

    def _in_local_box(px: float, py: float) -> bool:
        return local_box[0] <= px <= local_box[2] and local_box[1] <= py <= local_box[3]

    # Record each external net's ORIGINAL local pad-attached width (MAX for power!) & primary layer BEFORE any edits
    orig_net_width: dict[str, float] = {}
    orig_net_layer: dict[str, str] = {}
    for n in external_signal_nets:
        orig_net_width[n], orig_net_layer[n] = _local_net_width_and_layer(
            board, n, tracks_by_net.get(n) or [], moved_pads_by_net.get(n) or [], local_box, proj_rules
        )

    # Detect FOREIGN tracks/vias that collide with the moved footprint(s)' NEW pad/drill/courtyard positions!
    # (Crucial when moving through-hole connectors like J3 onto areas with existing signal traces!)
    foreign_colliding_nets: set[str] = set()
    if reroute_external:
        for tr in all_tracks:
            fn = tr.net.name if tr.net and tr.net.name else ""
            if not fn or fn in group_nets or fn in plane_group_nets or fn in zone_nets:
                continue
            sx, sy = to_mm(tr.start.x), to_mm(tr.start.y)
            ex, ey = to_mm(tr.end.x), to_mm(tr.end.y)
            half_w = to_mm(tr.width) / 2.0
            tr_layer = int(tr.layer)
            hit = False
            for pad_net, px, py, pad_r, is_th, fp_layer in moved_pads_after_info:
                if pad_net == fn:
                    continue
                if not is_th and tr_layer != fp_layer:
                    continue
                if _pt_seg_dist(px, py, sx, sy, ex, ey) < (pad_r + half_w + clearance_mm + 0.15):
                    hit = True
                    break
            # Also check if a foreign F.Cu/B.Cu trace runs straight through a moved through-hole connector's body box
            if not hit:
                for mfp, mbox in zip(group_fps, moved_fp_boxes_after):
                    m_th = any(_pad_is_through_hole(p) for p in (mfp.definition.pads if mfp.definition else []))
                    if m_th and _seg_intersects_box(sx, sy, ex, ey, mbox):
                        hit = True
                        break
            if hit:
                foreign_colliding_nets.add(fn)

        for v in all_vias:
            fn = v.net.name if v.net and v.net.name else ""
            if not fn or fn in group_nets or fn in plane_group_nets or fn in zone_nets:
                continue
            vx, vy = to_mm(v.position.x), to_mm(v.position.y)
            vr = max(0.3, to_mm(v.diameter) / 2.0)
            for pad_net, px, py, pad_r, _is_th, _fp_layer in moved_pads_after_info:
                if pad_net != fn and math.hypot(vx - px, vy - py) < (pad_r + vr + clearance_mm + 0.15):
                    foreign_colliding_nets.add(fn)
                    break

        for fn in sorted(foreign_colliding_nets):
            orig_net_width[fn], orig_net_layer[fn] = _local_net_width_and_layer(
                board, fn, tracks_by_net.get(fn) or [], [], local_box, proj_rules
            )

    # Stage 1: Try clean slide/extend on every external signal net
    stage1_slid_nets: list[str] = []
    stage2_nets: list[str] = []
    slid_track_updates: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}

    if reroute_external:
        # Build post-move foreign track segments per layer (including rigidly shifted internal tracks!)
        post_segs_by_net_layer: dict[tuple[str, int], list[tuple[float, float, float, float, float]]] = {}
        for tr in all_tracks:
            tn = tr.net.name if tr.net and tr.net.name else ""
            if not tn:
                continue
            sx, sy = to_mm(tr.start.x), to_mm(tr.start.y)
            ex, ey = to_mm(tr.end.x), to_mm(tr.end.y)
            if tn in internal_nets or tr.id.value in plane_stub_track_ids:
                sx, sy, ex, ey = sx + dx_mm, sy + dy_mm, ex + dx_mm, ey + dy_mm
            post_segs_by_net_layer.setdefault((tn, int(tr.layer)), []).append((sx, sy, ex, ey, to_mm(tr.width) * 0.5))

        for n in external_signal_nets:
            foreign_obs: list[tuple[float, float, float]] = []
            for onet, pts in post_pads_by_net.items():
                if onet != n:
                    foreign_obs.extend(pts)
            for onet, pts in post_vias_by_net.items():
                if onet != n:
                    foreign_obs.extend(pts)

            foreign_segs_by_layer: dict[int, list[tuple[float, float, float, float, float]]] = {}
            for (onet, lyr), segs in post_segs_by_net_layer.items():
                if onet != n:
                    foreign_segs_by_layer.setdefault(lyr, []).extend(segs)

            plan = _plan_stage1_slide(
                n,
                moved_pads_by_net.get(n) or [],
                tracks_by_net.get(n) or [],
                dx_mm,
                dy_mm,
                foreign_obs,
                moved_fp_boxes_after,
                moved_fp_boxes_before,
                foreign_segs_by_layer=foreign_segs_by_layer,
                clearance_mm=clearance_mm,
            )
            if plan is not None:
                stage1_slid_nets.append(n)
                slid_track_updates.update(plan)
            else:
                stage2_nets.append(n)

        # Include any displaced foreign signal nets in Stage 2/3 so they cleanly reroute AROUND the moved part!
        for fn in sorted(foreign_colliding_nets):
            if fn not in stage2_nets:
                stage2_nets.append(fn)

    if dry_run:
        return json.dumps(
            {
                "status": "dry_run",
                "dry_run": True,
                "board_modified": False,
                "references": sorted(group_set),
                "delta_mm": [dx_mm, dy_mm],
                "auto_nudge": auto_nudge_result,
                "courtyard_collisions": courtyard_collisions,
                "internal_nets_preserved_rigidly": sorted(internal_nets),
                "stage1_slid_cleanly_zero_vias": stage1_slid_nets,
                "stage2_local_ripped_nets": stage2_nets,
                "foreign_nets_displaced_and_rerouted": sorted(foreign_colliding_nets),
                "preserved_widths_mm": {n: orig_net_width[n] for n in stage2_nets if n in orig_net_width},
                "saved_to_disk": False,
                "missing": missing,
            },
            separators=(",", ":"),
        )

    # Apply rigid group move + internal copper + GND fanout stubs + Stage 1 slid tracks + Stage 2 local rip
    to_update: list[Any] = []
    for fp in group_fps:
        fp.position = Vector2.from_xy_mm(to_mm(fp.position.x) + dx_mm, to_mm(fp.position.y) + dy_mm)
        to_update.append(fp)

    internal_tracks_moved = 0
    internal_vias_moved = 0
    for tr in all_tracks:
        tid = tr.id.value
        if (tr.net and tr.net.name in internal_nets) or tid in plane_stub_track_ids:
            tr.start = Vector2.from_xy_mm(to_mm(tr.start.x) + dx_mm, to_mm(tr.start.y) + dy_mm)
            tr.end = Vector2.from_xy_mm(to_mm(tr.end.x) + dx_mm, to_mm(tr.end.y) + dy_mm)
            to_update.append(tr)
            internal_tracks_moved += 1
        elif tid in slid_track_updates:
            ns, ne = slid_track_updates[tid]
            tr.start = Vector2.from_xy_mm(*ns)
            tr.end = Vector2.from_xy_mm(*ne)
            to_update.append(tr)

    for v in all_vias:
        if (v.net and v.net.name in internal_nets) or v.id.value in plane_leaf_via_ids:
            v.position = Vector2.from_xy_mm(to_mm(v.position.x) + dx_mm, to_mm(v.position.y) + dy_mm)
            to_update.append(v)
            internal_vias_moved += 1

    # Stage 2: Rip ONLY nets that failed Stage 1 slide.
    # For 2-pad differential pairs (e.g. USBD+/USBD- between R5/R6 and U3), rip the full pair cleanly
    # so `route_diff.py` routes a continuous coupled pad-to-pad pair instead of getting stuck on mid-air stubs.
    # For multi-pad single-ended nets, rip only inside `local_box` to preserve the rest of the board.
    to_remove: list[Any] = []
    stage2_diff_pairs, stage2_single_nets = _pair_diff_nets(stage2_nets) if (reroute_external and stage2_nets) else ([], [])
    full_rip_nets: set[str] = set()
    for p_net, n_net in stage2_diff_pairs:
        if len(net_to_refs.get(p_net) or set()) <= 2 and len(net_to_refs.get(n_net) or set()) <= 2:
            full_rip_nets.add(p_net)
            full_rip_nets.add(n_net)

    if reroute_external and stage2_nets:
        s2_set = set(stage2_nets)
        for tr in all_tracks:
            if tr.net and tr.net.name in s2_set:
                if tr.net.name in full_rip_nets:
                    to_remove.append(tr)
                else:
                    sx, sy = to_mm(tr.start.x), to_mm(tr.start.y)
                    ex, ey = to_mm(tr.end.x), to_mm(tr.end.y)
                    if _in_local_box(sx, sy) or _in_local_box(ex, ey):
                        to_remove.append(tr)
        for v in all_vias:
            if v.net and v.net.name in s2_set:
                if v.net.name in full_rip_nets or _in_local_box(to_mm(v.position.x), to_mm(v.position.y)):
                    to_remove.append(v)

    # Clear free-floating GND / plane stitching vias in the moved corridor (`local_box`) OR colliding with moved pads!
    # Differential pairs, power traces, and signal routes ALWAYS have priority over standalone GND stitching vias
    # (any genuinely isolated GND island gets cleanly re-stitched after zone refill!).
    stitching_vias_relocated = 0
    stitching_vias_removed = 0
    stitch_update_vias: list[Any] = []
    stitch_remove_vias: list[Any] = []
    for v in all_vias:
        if v.id.value in plane_leaf_via_ids:
            continue
        vn = v.net.name if v.net and v.net.name else ""
        if vn not in zone_nets and "gnd" not in vn.lower():
            continue
        vx, vy = to_mm(v.position.x), to_mm(v.position.y)
        vr = max(0.3, to_mm(v.diameter) / 2.0)
        # Check if this via is a free-floating stitching via (0 tracks touching it)
        has_track = any(
            (tr.net and tr.net.name == vn)
            and (
                math.hypot(to_mm(tr.start.x) - vx, to_mm(tr.start.y) - vy) <= 0.15
                or math.hypot(to_mm(tr.end.x) - vx, to_mm(tr.end.y) - vy) <= 0.15
            )
            for tr in all_tracks
        )
        if has_track:
            continue
        collides = any(
            pad_net != vn and math.hypot(vx - px, vy - py) < (pad_r + vr + clearance_mm + 0.35)
            for pad_net, px, py, pad_r, _is_th, _fp_layer in moved_pads_after_info
        )
        if collides:
            stitch_remove_vias.append(v)
            stitching_vias_removed += 1

    to_update.extend(stitch_update_vias)
    to_remove.extend(stitch_remove_vias)

    with live_commit(board, f"KiCad Pilot: 3-stage move {', '.join(sorted(group_set)[:4])} ({dx_mm:+.2f}, {dy_mm:+.2f} mm)"):
        if to_remove:
            board.remove_items(to_remove)
        board.update_items(to_update)

    # Stage 3: Width-, layer-, & diff-pair-aware reconnect (non-destructive snapshot, NEVER calls board.save)
    stage3_reports: list[dict[str, Any]] = []
    if reroute_external and stage2_nets:
        fallback_bus_nets: list[str] = []
        for p_net, n_net in stage2_diff_pairs:
            w = max(orig_net_width.get(p_net, 0.2), orig_net_width.get(n_net, 0.2))
            rep = json.loads(
                autoroute_diff_pairs(
                    net_patterns=[p_net, n_net],
                    track_width_mm=w,
                    clearance_mm=clearance_mm,
                    via_size_mm=via_size_mm,
                    via_drill_mm=via_drill_mm,
                    via_cost=15000,
                    refill_zones=False,
                )
            )
            stage3_reports.append({"mode": "diff_pair", "pair": [p_net, n_net], "width_mm": w, "result": rep})
            # Check if route_diff.py failed or left open airwires — if so, fall back to laminar bus Rust A*
            if (
                rep.get("status") != "ok"
                or rep.get("segments_added", 0) == 0
                or rep.get("failed_pairs")
                or rep.get("partial_pairs")
                or rep.get("incomplete_pairs")
            ):
                fallback_bus_nets.extend([p_net, n_net])

        if fallback_bus_nets:
            base_w = min(orig_net_width.get(n, 0.2) for n in fallback_bus_nets)
            fb_rep = json.loads(
                autoroute_nets(
                    net_names=fallback_bus_nets,
                    track_width_mm=base_w,
                    clearance_mm=clearance_mm,
                    via_size_mm=via_size_mm,
                    via_drill_mm=via_drill_mm,
                    rip_existing=True,
                    bus=True,
                    via_cost=12000,
                    fast=not refill_zones,
                    refill_zones=False,
                )
            )
            stage3_reports.append({"mode": "diff_pair_bus_fallback", "nets": fallback_bus_nets, "result": fb_rep})

        if stage2_single_nets:
            # 1) Route HIGH-CURRENT / POWER nets (>= 0.6mm) FIRST with exact explicit `--track-width`
            #    and planar-layer preference (`layers=[orig_layer]`), falling back to scaled power vias only if needed!
            high_current_nets = [n for n in stage2_single_nets if orig_net_width.get(n, 0.25) >= 0.6]
            signal_nets = [n for n in stage2_single_nets if orig_net_width.get(n, 0.25) < 0.6]

            # Group high-current nets by (rounded_width, primary_layer), widest first!
            hc_groups: dict[tuple[float, str], list[str]] = {}
            for n in high_current_nets:
                key = (round(orig_net_width[n], 2), orig_net_layer.get(n, "F.Cu"))
                hc_groups.setdefault(key, []).append(n)

            for (hc_w, hc_layer), hc_nets in sorted(hc_groups.items(), key=lambda kv: -kv[0][0]):
                pwr_drill = max(via_drill_mm, min(0.6, round(hc_w * 0.35, 2)))
                pwr_via = max(via_size_mm, round(pwr_drill + 0.4, 2))
                # Only lock to single planar layer if ALL ripped segments of hc_nets were on hc_layer (avoid stranding B.Cu stubs!)
                ripped_layers = {
                    board.get_layer_name(tr.layer)
                    for tr in to_remove
                    if isinstance(tr, Track) and tr.net and tr.net.name in hc_nets
                }
                single_layer_safe = len(ripped_layers) <= 1
                planar_failed = True
                if single_layer_safe:
                    planar_rep = json.loads(
                        autoroute_nets(
                            net_names=hc_nets,
                            track_width_mm=hc_w,
                            clearance_mm=clearance_mm,
                            via_size_mm=pwr_via,
                            via_drill_mm=pwr_drill,
                            layers=[hc_layer],
                            rip_existing=False,
                            via_cost=40000,
                            fast=not refill_zones,
                            refill_zones=False,
                        )
                    )
                    planar_failed = (
                        planar_rep.get("status") != "ok"
                        or planar_rep.get("segments_added", 0) == 0
                        or planar_rep.get("failed_count", 0) > 0
                    )
                    if not planar_failed:
                        stage3_reports.append(
                            {
                                "mode": "high_current_planar",
                                "layer": hc_layer,
                                "width_mm": hc_w,
                                "nets": hc_nets,
                                "result": planar_rep,
                            }
                        )
                if planar_failed:
                    # Pass B: 2-layer fallback with strong via penalty & scaled high-current vias
                    fb_rep = json.loads(
                        autoroute_nets(
                            net_names=hc_nets,
                            track_width_mm=hc_w,
                            clearance_mm=clearance_mm,
                            via_size_mm=pwr_via,
                            via_drill_mm=pwr_drill,
                            rip_existing=False,
                            via_cost=40000,
                            fast=not refill_zones,
                            refill_zones=False,
                        )
                    )
                    stage3_reports.append(
                        {
                            "mode": "high_current_scaled_vias",
                            "width_mm": hc_w,
                            "via_mm": [pwr_via, pwr_drill],
                            "nets": hc_nets,
                            "result": fb_rep,
                        }
                    )

            # 2) Route standard signal nets (including any foreign traces displaced around a moved connector!)
            if signal_nets:
                base_w = min(orig_net_width.get(n, 0.25) for n in signal_nets)
                wider_nets = [n for n in signal_nets if orig_net_width.get(n, 0.25) > base_w + 0.04]
                wider_widths = [orig_net_width[n] for n in wider_nets]
                rep = json.loads(
                    autoroute_nets(
                        net_names=signal_nets,
                        track_width_mm=base_w,
                        clearance_mm=clearance_mm,
                        via_size_mm=via_size_mm,
                        via_drill_mm=via_drill_mm,
                        rip_existing=False,
                        via_cost=15000,
                        power_nets=wider_nets or None,
                        power_widths_mm=wider_widths or None,
                        fast=not refill_zones,
                        refill_zones=False,
                    )
                )
                stage3_reports.append(
                    {
                        "mode": "single_ended_width_preserved",
                        "nets": signal_nets,
                        "widths_mm": {n: orig_net_width[n] for n in signal_nets},
                        "result": rep,
                    }
                )

    # Prune any dead-end leftover stubs ONLY on partially-ripped nets (freshly full-ripped pairs have 0 stubs!)
    partial_rip_nets = [n for n in stage2_nets if n not in full_rip_nets]
    stubs_pruned = _prune_dangling_stubs(board, partial_rip_nets) if (reroute_external and partial_rip_nets) else 0

    # Smooth any unnatural acute hairpins / V-dips introduced at pad entries during Stage 3 routing
    jogs_smoothed = _smooth_unnatural_jogs(board, stage2_nets, clearance_mm) if (reroute_external and stage2_nets) else 0

    # Refill copper zones live and auto-stitch any isolated GND pour islands cleanly out of the way of routed traces
    zones_refilled = False
    if refill_zones:
        zones_refilled = any(
            bool((r.get("result") or {}).get("zones_refilled")) for r in stage3_reports
        )
        if (not zones_refilled) or stubs_pruned > 0 or jogs_smoothed > 0:
            try:
                if board.get_zones():
                    board.refill_zones()
                    zones_refilled = True
            except Exception:
                pass
    if auto_stitch_gnd:
        try:
            from tools.codesign import _auto_stitch_isolated_gnd_pads
            _auto_stitch_isolated_gnd_pads(board)
        except Exception:
            pass

    drc_delta = None
    if run_verify_drc and before_drc is not None:
        try:
            after_drc = snapshot_drc_signatures(board)
            drc_delta = compute_drc_delta(before_drc, after_drc)
        except Exception as exc:
            drc_delta = {"verdict": "UNDECIDED", "error": str(exc)}

    return json.dumps(
        {
            "status": "ok",
            "moved_footprints": [fp_to_dict(fp, board) for fp in group_fps],
            "delta_mm": [dx_mm, dy_mm],
            "auto_nudge": auto_nudge_result,
            "internal_nets_preserved_rigidly": sorted(internal_nets),
            "internal_tracks_shifted": internal_tracks_moved,
            "plane_fanout_stubs_shifted": len(plane_stub_track_ids),
            "plane_leaf_vias_shifted": len(plane_leaf_via_ids),
            "stitching_vias_relocated": stitching_vias_relocated,
            "stitching_vias_removed": stitching_vias_removed,
            "stage1_slid_cleanly_zero_vias": stage1_slid_nets,
            "stage2_local_ripped_nets": stage2_nets,
            "foreign_nets_displaced_and_rerouted": sorted(foreign_colliding_nets),
            "courtyard_collisions": courtyard_collisions,
            "preserved_widths_mm": {n: orig_net_width[n] for n in stage2_nets if n in orig_net_width},
            "stage2_local_items_ripped": len(to_remove),
            "stage3_reconnect": stage3_reports,
            "dangling_stubs_pruned": stubs_pruned,
            "jogs_smoothed": jogs_smoothed,
            "zones_refilled": zones_refilled,
            "project_rules_enforced": {
                "clearance_mm": clearance_mm,
                "via_size_mm": via_size_mm,
                "via_drill_mm": via_drill_mm,
            },
            "drc_delta": drc_delta,
            "saved_to_disk": False,
            "missing": missing,
            "undoable": True,
        },
        separators=(",", ":"),
    )


AUTOROUTE_TOOLS = [
    get_unrouted_nets,
    diagnose_unrouted_net,
    autoroute_nets,
    autoroute_diff_pairs,
    move_group_and_reroute,
]
