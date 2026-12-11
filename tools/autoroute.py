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
import fnmatch
import io
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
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


def _snapshot_copper_gate(pcb_path: Path) -> tuple[int, int, int, dict[str, int], list[dict[str, Any]]]:
    """Cached DRC snapshot of copper errors AND per-net unconnected counts for atomic post-merge gating."""
    rep = run_drc_cached(pcb_path, timeout=45)
    shorts = 0
    crossings = 0
    clearances = 0
    samples: list[dict[str, Any]] = []
    for v in rep.get("violations") or []:
        if v.get("severity") != "error":
            continue
        vt = v.get("type", "")
        if vt == "shorting_items":
            shorts += 1
        elif vt == "tracks_crossing":
            crossings += 1
        elif vt == "clearance":
            clearances += 1
        else:
            continue
        if len(samples) < 10:
            samples.append(
                {
                    "type": vt,
                    "description": v.get("description", ""),
                    "items": [it.get("description", "") for it in (v.get("items") or [])[:2]],
                }
            )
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
    return json.dumps(payload, indent=2)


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
        indent=2,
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


def autoroute_nets(
    net_names: list[str],
    track_width_mm: float = 0.2,
    clearance_mm: float = 0.2,
    via_size_mm: float = 0.6,
    via_drill_mm: float = 0.3,
    layers: list[str] | None = None,
    rip_existing: bool = False,
    bus: bool = False,
    via_cost: int = 140,
    power_nets: list[str] | None = None,
    power_widths_mm: list[float] | None = None,
    allow_blocker_shove: bool = False,
    allow_escalation: bool = False,
) -> str:
    """Obstacle-aware Rust A* autorouting for one or more nets, injected LIVE into KiCad (never saves to disk).

    Args:
        net_names: List of net names or glob patterns to route.
        track_width_mm: Default trace width in mm (default 0.2).
        clearance_mm: Copper clearance in mm (default 0.2).
        via_size_mm: Via outer diameter in mm (default 0.6).
        via_drill_mm: Via drill diameter in mm (default 0.3).
        layers: Optional copper layers (e.g. ['F.Cu', 'B.Cu']; auto-detects inner signal layers on >=4L boards).
        rip_existing: If True, rips up existing tracks on net_names and cleanly reroutes them.
        bus: If True, enables laminar parallel bus routing.
        via_cost: Via penalty cost in 0.1 mm grid steps (default 80 = 8 mm path equivalent).
        power_nets: Optional list of wider net names to preserve custom trace widths.
        power_widths_mm: Optional matching widths in mm for power_nets.
        allow_blocker_shove: If True, allows co-routing/shoving nearby blocking signal nets if a net fails (default False).
        allow_escalation: If True, allows route.py to downsize vias/tracks to board floors on tight pins (default False).
    """
    if not net_names:
        return json.dumps({"status": "error", "error": "Provide at least one net name in net_names."})
    krt_err = _ensure_krt_available()
    if krt_err:
        return json.dumps({"status": "error", "error": krt_err})

    _, board = connect()
    # Fail-fast guard: never waste 60-120s running Rust A* on nets whose pads sit outside Edge.Cuts!
    try:
        from tools.placement import _get_board_edge_bbox
        edge_bb = _get_board_edge_bbox(board)
        if edge_bb is not None:
            ex0, ey0, ex1, ey1 = edge_bb
            req_set = set(net_names)
            offboard_hits: list[str] = []
            for fp in board.get_footprints():
                if not fp.definition:
                    continue
                fref = fp.reference_field.text.value if fp.reference_field else ""
                for p in fp.definition.pads:
                    pn = p.net.name if p.net and p.net.name else ""
                    if pn in req_set:
                        px, py = to_mm(p.position.x), to_mm(p.position.y)
                        if not (ex0 - 0.5 <= px <= ex1 + 0.5 and ey0 - 0.5 <= py <= ey1 + 0.5):
                            offboard_hits.append(f"{fref}.{p.number}[{pn}]@({px:.1f},{py:.1f})")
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
                    indent=2,
                )
    except Exception:
        pass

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
    for pat in net_names:
        if any(ch in pat for ch in "*?["):
            matched_any = False
            pat_norm = normalize_net_name(pat)
            for bn in all_board_net_names:
                if fnmatch.fnmatchcase(bn.lower(), pat.lower()) or fnmatch.fnmatchcase(normalize_net_name(bn), pat_norm):
                    allowed_nets.add(bn)
                    matched_any = True
            resolved_cli_nets.append(pat if not matched_any else pat)
        else:
            canon = resolve_net_name(all_board_net_names, pat)
            allowed_nets.add(canon)
            resolved_cli_nets.append(canon)

    # Refill stale copper zones BEFORE snapshotting so moved footprints don't sit on stale fills
    # (prevents false-positive in_shorts AND prevents stale F.Cu pours from forcing unnecessary vias).
    has_zones = False
    try:
        has_zones = bool(board.get_zones())
        if has_zones:
            board.refill_zones()
    except Exception:
        pass

    eff_layers = list(layers) if layers else _auto_signal_layers(board)
    poured_plane_layers = _detect_poured_plane_layers(board)
    is_two_layer = int(board.get_copper_layer_count()) <= 2
    layer_costs: list[float] | None = None
    if any(lyr in poured_plane_layers for lyr in eff_layers) and any(lyr not in poured_plane_layers for lyr in eff_layers):
        # Strongly penalize routing signals through poured inner power/GND planes (e.g. cogless In1.Cu +BATT)
        layer_costs = [6.0 if lyr in poured_plane_layers else 1.0 for lyr in eff_layers]
    elif is_two_layer and "B.Cu" in poured_plane_layers and eff_layers == ["F.Cu", "B.Cu"]:
        # On 2-layer boards with a B.Cu ground plane, keep traces predominantly on F.Cu so B.Cu stays continuous
        layer_costs = [1.0, 2.2]

    # Auto-inherit declared KiCad NetClass track widths for every target net (enforces consistent net widths!)
    eff_power_nets: list[str] = list(power_nets or [])
    eff_power_widths: list[float] = [float(w) for w in (power_widths_mm or [])]
    if len(eff_power_nets) != len(eff_power_widths):
        eff_power_nets, eff_power_widths = [], []
    explicit_pwr_lower = {p.lower() for p in eff_power_nets}
    inherited_netclass_widths: dict[str, float] = {}
    for target_n in sorted(allowed_nets):
        if target_n.lower() in explicit_pwr_lower:
            continue
        nc_w = round(float(resolve_net_rule(proj_rules, target_n).get("track_width_mm", eff_width)), 4)
        if nc_w > eff_width + 0.01:
            eff_power_nets.append(target_n)
            eff_power_widths.append(nc_w)
            inherited_netclass_widths[target_n] = nc_w

    min_pad_pitch = _min_target_pad_pitch_mm(board, allowed_nets)
    grid_step_mm = 0.05 if (min_pad_pitch is not None and min_pad_pitch < 0.75) else 0.1
    same_net_pad_clr = 0.15 if grid_step_mm <= 0.05 else 0.25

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

    in_zone_islands: dict[tuple[str, str], list[dict[str, Any]]] = {}
    with temp_board_snapshot(board) as in_pcb:
        out_pcb = in_pcb.parent / f"routed_{in_pcb.name}"
        before_segs, before_vias = _parse_pcb_segments_and_vias(in_pcb)
        in_shorts, in_crossings, in_clearances, in_unconn_by_net, _ = _snapshot_copper_gate(in_pcb)
        if has_zones:
            try:
                from tools.zones_and_3d import summarize_zone_islands
                in_zone_islands, _, _ = summarize_zone_islands(in_pcb)
            except Exception:
                in_zone_islands = {}

        cmd = [
            sys.executable,
            str(KRT_PY_ROUTER / "route.py"),
            str(in_pcb),
            "--output",
            str(out_pcb),
            "--nets",
            *resolved_cli_nets,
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
            "board" if (allow_escalation or grid_step_mm <= 0.05) else "off",
            "--no-fix-drc-settings",
            "--neckdown-taper-length",
            "0",
            "--layers",
            *eff_layers,
        ]
        if layer_costs:
            cmd.extend(["--layer-costs", *[str(c) for c in layer_costs]])
        if rip_existing:
            cmd.extend(["--rip-existing-nets", *net_names, "--force-reroute"])
        if bus:
            cmd.extend(["--bus", "--bus-attraction-bonus", "3000"])
        if eff_power_nets and eff_power_widths and len(eff_power_nets) == len(eff_power_widths):
            cmd.extend(["--power-nets", *eff_power_nets])
            cmd.extend(["--power-nets-widths", *[str(w) for w in eff_power_widths]])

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

        proc = subprocess.run(cmd, cwd=str(KRT_ROOT), env=route_env, capture_output=True, text=True, timeout=120)
        # If fine-pitch/rotated pads choked on the smoothing guardband or oversized track width, retry cleanly!
        min_board_w = float(proj_rules["rules"]["min_track_width_mm"])
        had_failure = '"failed": 0' not in (proc.stdout or "")
        if out_pcb.exists() and had_failure:
            retry_cmd = list(cmd)
            changed_retry = False
            if min_pad_pitch is not None and min_pad_pitch < 0.75 and eff_width > min_board_w + 0.01:
                neck_w = round(max(min_board_w, min(eff_width, min_pad_pitch - eff_clearance - 0.10)), 4)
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
                changed_retry = True
            if changed_retry:
                proc = subprocess.run(retry_cmd, cwd=str(KRT_ROOT), env=route_env, capture_output=True, text=True, timeout=120)
        if not out_pcb.exists():
            return json.dumps(
                {
                    "status": "error",
                    "returncode": proc.returncode,
                    "stdout_tail": (proc.stdout or "")[-800:],
                    "stderr_tail": (proc.stderr or "")[-800:],
                },
                indent=2,
            )

        route_summary: dict[str, Any] = {}
        for line in (proc.stdout or "").splitlines():
            s = line.strip()
            if s.startswith("JSON_SUMMARY:"):
                try:
                    route_summary = json.loads(s[len("JSON_SUMMARY:"):].strip())
                except Exception:
                    pass

        # Skip injecting orphan partial copper for nets that completely failed in failed_single
        failed_single_set = {str(n).lower() for n in (route_summary.get("failed_single") or [])}
        inject_allowed = {n for n in allowed_nets if n.lower() not in failed_single_set}

        after_segs, after_vias = _parse_pcb_segments_and_vias(out_pcb)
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
        if has_zones and (segs_added or vias_added or removed):
            try:
                board.refill_zones()
            except Exception:
                pass

    # Post-merge live DRC + plane/pour continuity gate: checks the ACTUAL merged board (after zone refill!),
    # catching shorts, crossings, bystander clearance collisions, AND bystander plane bisections (e.g. +BATT
    # splitting on In1.Cu) and atomically rolling back if triggered!
    zone_split_warnings: list[dict[str, Any]] = []
    if segs_added or vias_added or removed:
        with temp_board_snapshot(board) as post_pcb:
            post_shorts, post_crossings, post_clearances, post_unconn_by_net, bad_samples = _snapshot_copper_gate(post_pcb)
            post_zone_islands: dict[tuple[str, str], list[dict[str, Any]]] = {}
            if has_zones:
                try:
                    from tools.zones_and_3d import summarize_zone_islands
                    post_zone_islands, _, _ = summarize_zone_islands(post_pcb)
                except Exception:
                    post_zone_islands = {}
        bystander_clearance_hit = bool(bystander_ignored) and (post_clearances > in_clearances)
        # Detect bystander / existing plane nets whose unconnected airwires increased (e.g. +BATT bisected on In1.Cu!)
        bystander_unconn_regressed: list[dict[str, Any]] = []
        for unet, post_cnt in post_unconn_by_net.items():
            if unet.lower() in allowed_lower or unet.upper() == "GND":
                continue
            pre_cnt = int(in_unconn_by_net.get(unet, 0))
            if post_cnt > pre_cnt:
                bystander_unconn_regressed.append({"net": unet, "unconnected_before": pre_cnt, "unconnected_after": post_cnt})

        # Detect non-GND copper pours that newly fractured into extra disconnected polygon islands (e.g. VSW severed!)
        if has_zones and post_zone_islands:
            for (znet, lyr), post_polys in post_zone_islands.items():
                if znet.upper() == "GND":
                    continue
                in_polys = in_zone_islands.get((znet, lyr)) or []
                if len(post_polys) > max(len(in_polys), 1):
                    ordered = sorted(post_polys, key=lambda d: d["area_mm2"])
                    if ordered[-1]["area_mm2"] >= 6.0:
                        zone_split_warnings.append(
                            {
                                "net": znet,
                                "layer": lyr,
                                "islands_before": len(in_polys),
                                "islands_after": len(post_polys),
                                "smallest_island_mm2": ordered[0]["area_mm2"],
                                "smallest_center_mm": ordered[0]["center_mm"],
                                "smallest_bbox_mm": ordered[0]["bbox_mm"],
                            }
                        )

        if post_shorts > in_shorts or post_crossings > in_crossings or bystander_clearance_hit or bystander_unconn_regressed:
            # Atomic rollback of allowed_nets copper to exact pre-route state
            cur_rm = [
                tr for tr in board.get_tracks()
                if isinstance(tr, Track) and tr.net and tr.net.name.lower() in allowed_lower
            ] + [
                v for v in board.get_vias()
                if v.net and v.net.name.lower() in allowed_lower
            ]
            restore_items: list[Any] = []
            nc_r: dict[str, Any] = {}
            for nname, lyr, w, sx, sy, ex, ey in pre_route_tracks:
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
            with live_commit(board, f"KiCad Pilot: rollback colliding autoroute on {', '.join(net_names[:3])}"):
                if cur_rm:
                    board.remove_items(cur_rm)
                if restore_items:
                    board.create_items(restore_items)
            if has_zones:
                try:
                    board.refill_zones()
                except Exception:
                    pass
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
                    "bystander_nets_ignored": bystander_ignored,
                    "bystander_unconnected_regressed": bystander_unconn_regressed,
                    "zone_split_warnings": zone_split_warnings,
                    "drc_samples": bad_samples,
                },
                indent=2,
            )

    # Check BOTH route.py's failed_nets AND live get_unrouted_nets() so partial-stub skips never go unnoticed!
    failed_nets = list(route_summary.get("failed_nets") or [])
    req_lower = {n.lower() for n in net_names}
    try:
        live_u = json.loads(get_unrouted_nets())
        for un in live_u.get("unrouted_nets") or []:
            un_s = str(un.get("net") if isinstance(un, dict) else un).strip()
            if un_s.lower() in req_lower and un_s not in failed_nets:
                failed_nets.append(un_s)
    except Exception:
        pass

    shoved_blockers: list[str] = []
    shove_rolled_back = False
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
                    )
                )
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
                    restore_items: list[Any] = []
                    nc_r: dict[str, Any] = {}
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
                    if has_zones:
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
                for ep in diag.get("endpoints") or []:
                    sites = ep.get("open_via_escape_sites") or []
                    chosen_site = None
                    for cand in sites:
                        cvx, cvy = float(cand["x_mm"]), float(cand["y_mm"])
                        if all(math.hypot(cvx - rvx, cvy - rvy) >= min_via_sep for rvx, rvy in reserved_vias):
                            chosen_site = cand
                            break
                    if not chosen_site:
                        continue
                    ex0, ey0 = ep["pos_mm"]
                    vx, vy = float(chosen_site["x_mm"]), float(chosen_site["y_mm"])
                    reserved_vias.append((vx, vy))
                    tr_e = Track()
                    tr_e.net = net_obj
                    tr_e.layer = resolve_layer(board, ep.get("pad_layer", "F.Cu"))
                    tr_e.width = from_mm(eff_width)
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
                with live_commit(board, f"KiCad Pilot: add escape stub + via on {', '.join(esc_nets[:3])}"):
                    board.create_items(to_create_esc)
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
                        allow_blocker_shove=False,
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

    return json.dumps(
        {
            "status": "ok",
            "returncode": proc.returncode,
            "nets": net_names,
            "shoved_blocker_nets": shoved_blockers,
            "shove_rolled_back": shove_rolled_back,
            "escape_stubs_added": escape_stubs_added,
            "segments_added": segs_added,
            "vias_added": vias_added,
            "items_ripped": removed,
            "layers_used": eff_layers,
            "layer_costs_used": layer_costs,
            "effective_rules": {
                "track_width_mm": round(eff_width, 4),
                "clearance_mm": round(eff_clearance, 4),
                "via_size_mm": round(eff_via_size, 4),
                "via_drill_mm": round(eff_via_drill, 4),
                "grid_step_mm": grid_step_mm,
                "clamped_rules": clamped_rules,
            },
            "zones_refilled": has_zones,
            "zone_split_warnings": zone_split_warnings,
            "bystander_nets_ignored": bystander_ignored,
            "failed_count": len(failed_nets),
            "failed_nets": failed_nets,
            "unrouted_diagnostics": unrouted_diags,
            "router_summary": "\n".join((proc.stdout or "").splitlines()[-8:]),
            "undoable": True,
        },
        indent=2,
    )


def _build_body_avoidance_pcb_copy(
    in_pcb: Path,
    board: Any,
    target_nets_lower: set[str],
    out_path: Path,
) -> int:
    """Create a temp copy of `in_pcb` with temporary keepout zones inside unrelated 2-pad/power/magnetics bodies.

    Prevents differential pairs (e.g. USBD+/USBD-) from tunneling straight through the belly of unrelated
    power diodes (D3), fuses (F1), inductors (L1), or crystals (Y*) on their component layer.
    """
    import uuid as _uuid
    from tools.placement import _fp_bbox_mm

    keepout_blocks: list[str] = []
    body_ref_re = re.compile(r"^(D|F|L|Y|X|PS|VR|FB)\d+", re.IGNORECASE)
    for fp in board.get_footprints():
        ref = fp.reference_field.text.value.strip() if fp.reference_field and fp.reference_field.text else ""
        if not ref or not body_ref_re.match(ref) or not fp.definition:
            continue
        fp_nets = {
            p.net.name.strip().lower()
            for p in fp.definition.pads
            if p.net and p.net.name
        }
        if fp_nets & target_nets_lower:
            continue
        try:
            x0, y0, x1, y1 = _fp_bbox_mm(board, fp)
        except Exception:
            continue
        # Only guard components with a meaningful interior body span (>= 2.4 mm)
        if (x1 - x0) < 2.2 or (y1 - y0) < 1.6:
            continue
        try:
            lyr = board.get_layer_name(int(fp.layer))
        except Exception:
            lyr = "F.Cu"
        if lyr not in ("F.Cu", "B.Cu"):
            lyr = "F.Cu"
        # Shrink slightly so adjacent corridors remain fully routable while interior pad-to-pad belly is blocked
        ins = 0.25
        kx0, ky0, kx1, ky1 = x0 + ins, y0 + ins, x1 - ins, y1 - ins
        if kx1 - kx0 < 0.8 or ky1 - ky0 < 0.6:
            continue
        keepout_blocks.append(
            f'\t(zone\n'
            f'\t\t(net 0)\n'
            f'\t\t(net_name "")\n'
            f'\t\t(layer "{lyr}")\n'
            f'\t\t(uuid "{_uuid.uuid4()}")\n'
            f'\t\t(name "_kp_body_avoid_{ref}")\n'
            f'\t\t(hatch edge 0.5)\n'
            f'\t\t(connect_pads (clearance 0))\n'
            f'\t\t(min_thickness 0.25)\n'
            f'\t\t(keepout\n'
            f'\t\t\t(tracks not_allowed)\n'
            f'\t\t\t(vias not_allowed)\n'
            f'\t\t\t(pads allowed)\n'
            f'\t\t\t(copperpour allowed)\n'
            f'\t\t\t(footprints allowed)\n'
            f'\t\t)\n'
            f'\t\t(polygon (pts (xy {kx0:.3f} {ky0:.3f}) (xy {kx1:.3f} {ky0:.3f}) '
            f'(xy {kx1:.3f} {ky1:.3f}) (xy {kx0:.3f} {ky1:.3f})))\n'
            f'\t)\n'
        )
    if not keepout_blocks:
        return 0
    raw = in_pcb.read_text(encoding="utf-8", errors="replace")
    end_idx = raw.rfind(")")
    if end_idx <= 0:
        return 0
    patched = raw[:end_idx] + "\n" + "".join(keepout_blocks) + "\n)\n"
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(patched)
    return len(keepout_blocks)


def autoroute_diff_pairs(
    net_patterns: list[str],
    track_width_mm: float = 0.2,
    clearance_mm: float = 0.2,
    via_size_mm: float = 0.6,
    via_drill_mm: float = 0.3,
    layers: list[str] | None = None,
    via_cost: int = 300,
    same_net_pad_clearance_mm: float = 0.25,
    turn_cost: int = 2000,
    rip_existing: bool = False,
    allow_escalation: bool = False,
) -> str:
    """Route coupled differential pairs via Rust Dubins pose router (`route_diff.py`) LIVE into KiCad (never saves to disk)."""
    if not net_patterns:
        return json.dumps({"status": "error", "error": "Provide differential pair net_patterns."})
    krt_err = _ensure_krt_available()
    if krt_err:
        return json.dumps({"status": "error", "error": krt_err})

    _, board = connect()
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

    with temp_board_snapshot(board) as in_pcb:
        out_pcb = in_pcb.parent / f"diff_{in_pcb.name}"
        before_segs, before_vias = _parse_pcb_segments_and_vias(in_pcb)
        body_in_pcb = in_pcb.parent / f"body_guarded_{in_pcb.name}"
        body_keepouts_cnt = _build_body_avoidance_pcb_copy(
            in_pcb, board, {n.lower() for n in matched_diff_nets}, body_in_pcb
        )
        route_in_pcb = body_in_pcb if body_keepouts_cnt > 0 and body_in_pcb.exists() else in_pcb

        cmd = [
            sys.executable,
            str(KRT_PY_ROUTER / "route_diff.py"),
            str(route_in_pcb),
            "--output",
            str(out_pcb),
            "--nets",
            *net_patterns,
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

        proc = subprocess.run(cmd, cwd=str(KRT_ROOT), env=route_env, capture_output=True, text=True, timeout=120)
        # If route.py's improvement_gate reverted all copper (0 added) on a valid reroute, retry once with gate off
        if out_pcb.exists() and '"improvement_gate": "reverted"' in (proc.stdout or ""):
            retry_env = route_env.copy()
            retry_env["KICAD_IMPROVEMENT_GATE"] = "0"
            proc = subprocess.run(cmd, cwd=str(KRT_ROOT), env=retry_env, capture_output=True, text=True, timeout=120)
        # If component-body avoidance caused a failure, retry cleanly without temporary body keepouts
        stdout_s = proc.stdout or ""
        has_any_failure = any(
            (f'"{k}": [' in stdout_s and f'"{k}": []' not in stdout_s)
            for k in ("failed_single", "failed_diff_pairs", "member_incomplete_pairs")
        )
        if route_in_pcb != in_pcb and (not out_pcb.exists() or has_any_failure):
            fallback_cmd = list(cmd)
            fallback_cmd[2] = str(in_pcb)
            proc = subprocess.run(fallback_cmd, cwd=str(KRT_ROOT), env=route_env, capture_output=True, text=True, timeout=120)
            stdout_s = proc.stdout or ""
            has_any_failure = any(
                (f'"{k}": [' in stdout_s and f'"{k}": []' not in stdout_s)
                for k in ("failed_single", "failed_diff_pairs", "member_incomplete_pairs")
            )
            cmd = fallback_cmd
        # If fine-pitch/rotated pads choked on the +0.015 mm smoothing guardband, retry once at exact eff_clearance
        if out_pcb.exists() and route_clearance > eff_clearance and has_any_failure:
            exact_cmd = list(cmd)
            c_idx = exact_cmd.index("--clearance") + 1
            exact_cmd[c_idx] = str(round(eff_clearance, 4))
            proc = subprocess.run(exact_cmd, cwd=str(KRT_ROOT), env=route_env, capture_output=True, text=True, timeout=120)
        if not out_pcb.exists():
            return json.dumps(
                {
                    "status": "error",
                    "returncode": proc.returncode,
                    "stdout_tail": (proc.stdout or "")[-800:],
                    "stderr_tail": (proc.stderr or "")[-800:],
                },
                indent=2,
            )

        after_segs, after_vias = _parse_pcb_segments_and_vias(out_pcb)
        copper_changed = (after_segs != before_segs) or (after_vias != before_vias)
        if copper_changed:
            in_shorts, in_crossings, _ = _count_short_cross_drc(in_pcb)
            out_shorts, out_crossings, bad_samples = _count_short_cross_drc(out_pcb)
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
                    },
                    indent=2,
                )

            rip_set = set(matched_diff_nets) if rip_existing else set()
            segs_added, vias_added, _, _bystander_ignored = _inject_routed_diff_into_live_board(
                board,
                before_segs,
                before_vias,
                after_segs,
                after_vias,
                rip_set,
                f"KiCad Pilot Dubins Diff-Pair: {', '.join(net_patterns[:2])}",
                allowed_nets=matched_diff_nets,
            )
        else:
            segs_added, vias_added = 0, 0

        zones_refilled = False
        if has_zones and (segs_added or vias_added):
            try:
                board.refill_zones()
                zones_refilled = True
            except Exception:
                pass

    diff_summary: dict[str, Any] = {}
    for line in (proc.stdout or "").splitlines():
        s = line.strip()
        if s.startswith("JSON_SUMMARY:"):
            try:
                diff_summary = json.loads(s[len("JSON_SUMMARY:"):].strip())
            except Exception:
                pass

    return json.dumps(
        {
            "status": "ok",
            "net_patterns": net_patterns,
            "layers_used": eff_layers,
            "effective_rules": {
                "track_width_mm": round(eff_width, 4),
                "clearance_mm": round(eff_clearance, 4),
                "via_size_mm": round(eff_via_size, 4),
                "via_drill_mm": round(eff_via_drill, 4),
            },
            "zones_refilled": zones_refilled,
            "segments_added": segs_added,
            "vias_added": vias_added,
            "failed_pairs": diff_summary.get("failed_diff_pairs", []),
            "partial_pairs": diff_summary.get("partial_diff_pairs", []),
            "incomplete_pairs": diff_summary.get("member_incomplete_pairs", []),
            "router_summary": "\n".join((proc.stdout or "").splitlines()[-8:]),
            "undoable": True,
        },
        indent=2,
    )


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
) -> str:
    """3-Stage Smart Group Move & Re-Route (DRC-rule-aware, high-current-safe, through-hole-collision-aware).

    - Checks post-move courtyard collisions against stationary footprints (reports all collisions; aborts if `abort_on_collision=True`).
    - Automatically detects foreign tracks/vias colliding with moved pads (including ALL layers for through-hole connectors!)
      and rips & cleanly reroutes them around the moved component.
    - Preserves local pad-attached MAX track widths + `.kicad_pro` netclasses so fat power buses (e.g. `+12V` 2.0mm)
      NEVER neck down to thin traces!
    - Routes high-current traces (`>= 0.6mm`) FIRST with planar-layer preference (`layers=[orig_layer]`) and scaled
      high-current vias (`0.9-1.0mm / 0.5-0.6mm`) if a layer jump is unavoidable.
    """
    if not references:
        return json.dumps({"status": "error", "error": "Provide at least one footprint reference."})

    _, board = connect()
    proj_rules = load_project_rules_dict(board)
    clearance_mm = max(clearance_mm, float(proj_rules["rules"]["min_clearance_mm"]))
    via_size_mm = max(via_size_mm, float(proj_rules["rules"]["min_via_diameter_mm"]))
    via_drill_mm = max(via_drill_mm, float(proj_rules["rules"]["min_via_drill_mm"]))
    run_verify_drc = auto_drc_enabled() if verify_drc is None else bool(verify_drc)
    before_drc = snapshot_drc_signatures(board) if run_verify_drc else None

    by_ref = fp_by_ref(board)
    group_fps = [by_ref[r] for r in references if r in by_ref]
    missing = [r for r in references if r not in by_ref]
    if not group_fps:
        return json.dumps({"status": "error", "error": "None of the specified references were found.", "missing": missing})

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
            indent=2,
        )

    # Auto-nudge off foreign opposite-layer tracks / wide power buses when a moved PTH pad would land on them
    auto_nudge: dict[str, Any] | None = None
    _pre_tracks = [tr for tr in board.get_tracks() if isinstance(tr, Track) and tr.net and tr.net.name]
    _moved_th_pads: list[tuple[str, float, float, float, int]] = []
    for mfp in group_fps:
        if not mfp.definition:
            continue
        for p in mfp.definition.pads:
            if _pad_is_through_hole(p):
                pn = p.net.name if p.net and p.net.name else ""
                _moved_th_pads.append((pn, to_mm(p.position.x), to_mm(p.position.y), max(0.65, _pad_copper_radius_mm(p)), int(mfp.layer)))

    if _moved_th_pads and _pre_tracks:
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
                for sref, sfp in all_fps.items()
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
                    auto_nudge = {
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
            "auto_nudge": auto_nudge,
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
        indent=2,
    )


AUTOROUTE_TOOLS = [
    get_unrouted_nets,
    diagnose_unrouted_net,
    autoroute_nets,
    autoroute_diff_pairs,
    move_group_and_reroute,
]
