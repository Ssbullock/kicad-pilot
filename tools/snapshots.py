"""Synchronous KiCad 10 IPC board snapshot, diff, journal, and exact per-change revert engine.

Snapshots are captured synchronously INSIDE the MCP server immediately BEFORE and AFTER
every mutating tool runs (zero async race conditions with streaming CLIs).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from kipy.board_types import BoardLayer, LockedState, Track, Via, ViaType
from kipy.geometry import Angle, Vector2
from kipy.util.units import from_mm, to_mm

from tools.ipc_client import connect, fp_by_ref, get_board_file_path, live_commit, resolve_net, update_footprint_pads
from tools.sch_guard import SchematicGuardError, file_hash, restore_schematic_files

_REPO_BASE = Path(__file__).resolve().parent.parent
_DATA_ENV = os.environ.get("KICAD_PILOT_DATA_DIR", "").strip()
_DATA_BASE = (
    Path(_DATA_ENV).expanduser()
    if _DATA_ENV
    else ((Path.home() / ".kicad-pilot") if (_REPO_BASE.name == "backend" or "3rdparty" in _REPO_BASE.parts) else _REPO_BASE)
)
JOURNAL_FILE = _DATA_BASE / ".change_journal.jsonl"

MUTATING_KICAD_TOOLS = {
    "move_footprints",
    "move_with_connected_tracks",
    "place_near_pin",
    "place_offboard_parts",
    "optimize_orientations",
    "optimize_cluster_layout",
    "place_test_points",
    "replicate_channel",
    "align_and_distribute",
    "snap_components_near",
    "lock_footprints",
    "set_net_class",
    "set_net_classes",
    "resize_net_tracks_and_vias",
    "route_net_segments",
    "route_segments_batch",
    "add_vias",
    "push_tracks_and_vias",
    "delete_tracks_and_vias",
    "autoroute_nets",
    "autoroute_diff_pairs",
    "move_group_and_reroute",
    "flip_footprints",
    "swap_tracks_layer_with_vias",
    "set_values_visibility",
    "move_reference_text",
    "tidy_silkscreen",
    "tune_trace_length",
    "fanout_ic",
    "apply_teardrops",
    "round_tracks",
    "add_keepout_zone",
    "add_copper_pour",
    "split_power_plane",
    "delete_zones",
    "set_board_outline",
    "add_board_cutout",
    "stitch_gnd_vias",
    "fix_gnd_islands_and_thermals",
    "set_3d_model",
    "apply_pin_swaps",
    "semantic_block_sync",
    "pack_cluster",
    "simplify_traces",
    "duplicate_schematic_circuit",
    "move_schematic_circuit",
    "delete_schematic_items",
    "add_schematic_symbol",
    "add_schematic_wire_and_label",
    "add_schematic_wires_batch",
    "rename_schematic_net_labels",
    "update_schematic_symbol_property",
    "rollback_board",
    # Consolidated MCP surface mutating dispatchers
    "place_parts",
    "optimize_placement",
    "route_manual",
    "edit_tracks",
    "autoroute",
    "polish_traces",
    "manage_zones",
    "stitch_ground",
    "manage_silkscreen",
    "manage_3d_models",
    "edit_board_outline",
    "add_schematic_wires",
    "edit_footprints",
    "pin_swaps",
}

MUTATING_SCHEMATIC_TOOLS = {
    "duplicate_schematic_circuit",
    "move_schematic_circuit",
    "delete_schematic_items",
    "add_schematic_symbol",
    "add_schematic_wire_and_label",
    "add_schematic_wires_batch",
    "add_schematic_wires",
    "rename_schematic_net_labels",
    "update_schematic_symbol_property",
    "apply_pin_swaps",
    "pin_swaps",
}


def capture_schematic_snapshot() -> dict[str, str]:
    """Capture exact text of all project `.kicad_sch` files for synchronous Review Changes rollback."""
    try:
        from tools.schematic import _find_project_schematics

        _, sheets = _find_project_schematics()
        return {str(s): s.read_text(encoding="utf-8") for s in sheets if s.exists()}
    except Exception:
        return {}


def compute_schematic_revert(before: dict[str, str], after: dict[str, str]) -> dict[str, str]:
    return {p: btxt for p, btxt in before.items() if after.get(p) != btxt}


def capture_board_snapshot(board: Any = None) -> dict[str, Any] | None:
    """Capture a fast (~15ms) snapshot of all footprint poses, tracks, vias, and zone IDs."""
    try:
        if board is None:
            _, board = connect()
        fps: dict[str, list[Any]] = {}
        pad_nets: dict[str, dict[str, str]] = {}
        for fp in board.get_footprints():
            if not fp.reference_field:
                continue
            ref = fp.reference_field.text.value
            fps[ref] = [
                round(to_mm(fp.position.x), 4),
                round(to_mm(fp.position.y), 4),
                round(fp.orientation.degrees, 3),
                bool(fp.locked),
                int(getattr(fp, "layer", BoardLayer.BL_F_Cu)),
            ]
            if fp.definition and fp.definition.pads:
                pad_nets[ref] = {
                    str(p.number): (p.net.name if p.net and p.net.name else "")
                    for p in fp.definition.pads
                }
        tracks: dict[str, list[Any]] = {}
        all_track_ids: list[str] = []
        for tr in board.get_tracks():
            tid = tr.id.value
            all_track_ids.append(tid)
            if isinstance(tr, Track):
                tracks[tid] = [
                    tr.net.name if tr.net else "",
                    int(tr.layer),
                    round(to_mm(tr.width), 4),
                    round(to_mm(tr.start.x), 4),
                    round(to_mm(tr.start.y), 4),
                    round(to_mm(tr.end.x), 4),
                    round(to_mm(tr.end.y), 4),
                ]
        vias: dict[str, list[Any]] = {}
        for v in board.get_vias():
            vias[v.id.value] = [
                v.net.name if v.net else "",
                round(to_mm(v.position.x), 4),
                round(to_mm(v.position.y), 4),
                round(to_mm(v.diameter), 4),
                round(to_mm(v.drill_diameter), 4),
            ]
        zone_ids = [z.id.value for z in board.get_zones()]
        shape_ids = [sh.id.value for sh in board.get_shapes()]
        bp = get_board_file_path(board)
        board_path = str(bp) if bp else ""
        board_mtime_ns = 0
        if bp and bp.exists():
            try:
                board_mtime_ns = int(bp.stat().st_mtime_ns)
            except Exception:
                board_mtime_ns = 0
        return {
            "board_path": board_path,
            "board_mtime_ns": board_mtime_ns,
            "fps": fps,
            "pad_nets": pad_nets,
            "tracks": tracks,
            "all_track_ids": all_track_ids,
            "vias": vias,
            "zone_ids": zone_ids,
            "shape_ids": shape_ids,
        }
    except Exception:
        return None


def compute_revert_payload(before: dict[str, Any] | None, after: dict[str, Any] | None) -> dict[str, Any]:
    """Diff before/after snapshots into a compact, exact-revert payload."""
    if not before or not after:
        return {}
    fp_restore = {
        ref: bpose
        for ref, bpose in before["fps"].items()
        if ref in after["fps"] and after["fps"][ref] != bpose
    }
    pad_net_restore: dict[str, dict[str, str]] = {}
    pad_net_swaps: dict[str, list[dict[str, str]]] = {}
    b_pns = before.get("pad_nets") or {}
    a_pns = after.get("pad_nets") or {}
    for ref, bmap in b_pns.items():
        amap = a_pns.get(ref) or {}
        changed_pads = {pnum: bnet for pnum, bnet in bmap.items() if amap.get(pnum) != bnet}
        if changed_pads:
            pad_net_restore[ref] = changed_pads
            old_pin_by_net: dict[str, str] = {}
            new_pin_by_net: dict[str, str] = {}
            for pnum in changed_pads:
                bn = bmap.get(pnum, "")
                an = amap.get(pnum, "")
                if bn and bn not in old_pin_by_net:
                    old_pin_by_net[bn] = str(pnum)
                if an and an not in new_pin_by_net:
                    new_pin_by_net[an] = str(pnum)
            entries: list[dict[str, str]] = []
            for pnum in sorted(changed_pads.keys(), key=lambda x: (0, int(x)) if str(x).isdigit() else (1, str(x))):
                old_net = bmap.get(pnum, "")
                new_net = amap.get(pnum, "")
                entries.append(
                    {
                        "ref": ref,
                        "pin": str(pnum),
                        "old_net": old_net,
                        "new_net": new_net,
                        "from_pin": old_pin_by_net.get(new_net, ""),
                        "to_pin": new_pin_by_net.get(old_net, ""),
                    }
                )
            pad_net_swaps[ref] = entries
    created_track_ids = sorted(set(after["all_track_ids"]) - set(before["all_track_ids"]))
    created_via_ids = sorted(set(after["vias"].keys()) - set(before["vias"].keys()))
    created_zone_ids = sorted(set(after["zone_ids"]) - set(before["zone_ids"]))
    created_shape_ids = sorted(set(after.get("shape_ids") or []) - set(before.get("shape_ids") or []))
    created_ids = created_track_ids + created_via_ids + created_zone_ids + created_shape_ids

    created_by_net: dict[str, dict[str, list[str]]] = {}
    for tid in created_track_ids:
        tval = after["tracks"].get(tid)
        nname = tval[0] if tval else ""
        created_by_net.setdefault(nname, {"tracks": [], "vias": []})["tracks"].append(tid)
    for vid in created_via_ids:
        vval = after["vias"].get(vid)
        nname = vval[0] if vval else ""
        created_by_net.setdefault(nname, {"tracks": [], "vias": []})["vias"].append(vid)

    track_restore: dict[str, list[Any]] = {}
    deleted_tracks: list[list[Any]] = []
    deleted_track_ids: list[str] = []
    for tid, bval in before["tracks"].items():
        if tid not in after["tracks"]:
            deleted_tracks.append(bval)
            deleted_track_ids.append(tid)
        elif after["tracks"][tid] != bval:
            track_restore[tid] = bval

    via_restore: dict[str, list[Any]] = {}
    deleted_vias: list[list[Any]] = []
    deleted_via_ids: list[str] = []
    for vid, bval in before["vias"].items():
        if vid not in after["vias"]:
            deleted_vias.append(bval)
            deleted_via_ids.append(vid)
        elif after["vias"][vid] != bval:
            via_restore[vid] = bval

    return {
        "board_path": after.get("board_path") or before.get("board_path") or "",
        "board_mtime_ns": int(after.get("board_mtime_ns") or before.get("board_mtime_ns") or 0),
        "fp_restore": fp_restore,
        "pad_net_restore": pad_net_restore,
        "pad_net_swaps": pad_net_swaps,
        "created_ids": created_ids,
        "created_zone_ids": created_zone_ids,
        "created_shape_ids": created_shape_ids,
        "created_by_net": created_by_net,
        "track_restore": track_restore,
        "via_restore": via_restore,
        "deleted_tracks": deleted_tracks,
        "deleted_track_ids": deleted_track_ids,
        "deleted_vias": deleted_vias,
        "deleted_via_ids": deleted_via_ids,
    }


def has_revert_data(rev: dict[str, Any] | None) -> bool:
    if not rev:
        return False
    return bool(
        any(
            rev.get(k)
            for k in (
                "fp_restore",
                "pad_net_restore",
                "created_ids",
                "track_restore",
                "via_restore",
                "deleted_tracks",
                "deleted_vias",
                "schematic_files",
            )
        )
    )


def _group_diff_pair_nets(net_names: list[str]) -> list[list[str]]:
    """Group +/- or _P/_N nets into 2-element diff-pair buckets, keeping other nets as 1-element buckets."""
    def _base(n: str) -> tuple[str, str] | None:
        for pos_s, neg_s in (("+", "-"), ("_P", "_N"), ("_DP", "_DN")):
            if n.endswith(pos_s) and len(n) > len(pos_s):
                return (n[: -len(pos_s)], "+")
            if n.endswith(neg_s) and len(n) > len(neg_s):
                return (n[: -len(neg_s)], "-")
        return None

    by_base: dict[str, dict[str, str]] = {}
    for n in net_names:
        b = _base(n)
        if b:
            by_base.setdefault(b[0], {})[b[1]] = n
    used: set[str] = set()
    groups: list[list[str]] = []
    for sides in by_base.values():
        if "+" in sides and "-" in sides:
            groups.append([sides["+"], sides["-"]])
            used.add(sides["+"])
            used.add(sides["-"])
    for n in net_names:
        if n not in used:
            groups.append([n])
    return groups


def _lookup_schematic_pin_names(refs: list[str]) -> dict[str, dict[str, str]]:
    """Best-effort lookup of schematic pin names (e.g. '17' -> 'IO9') for swapped symbols."""
    if not refs:
        return {}
    wanted = set(refs)
    out: dict[str, dict[str, str]] = {}
    try:
        from tools.schematic import _extract_schematic_data, _find_project_schematics

        _, sheets = _find_project_schematics()
        for sh in sheets:
            data = _extract_schematic_data(sh)
            lib_pins = data.get("lib_pins") or {}
            for sym in data.get("symbols") or []:
                ref = str(sym.get("reference") or "")
                if ref in wanted and ref not in out:
                    out[ref] = {
                        str(p["number"]): str(p["name"])
                        for p in lib_pins.get(sym.get("lib_id", ""), [])
                    }
            if len(out) >= len(wanted):
                break
    except Exception:
        pass
    return out


def decompose_revert_into_changes(tool_name: str, rev: dict[str, Any]) -> list[dict[str, Any]]:
    """Split a board diff into granular, individually highlightable & individually revertable Review Changes.

    Produces clean logical rows:
      1. MOVE   — Component footprint pose changes (refs)
      2. SHIFT  — Shifted / slid / resized existing tracks & vias (grouped per net/pair)
      3. DEL    — Deleted tracks & vias (grouped cleanly so Reject recreates them)
      4. ROUTE  — Newly routed tracks & vias (1 row per net or differential pair!)
      5. ZONE   — Newly created keepouts / copper pours
    """
    import uuid

    rows: list[dict[str, Any]] = []
    now = time.time()

    board_path = str(rev.get("board_path") or "")
    board_mtime_ns = int(rev.get("board_mtime_ns") or 0)

    def _mk(
        badge: str,
        label: str,
        refs: list[str],
        nets: list[str],
        sub_rev: dict[str, Any],
        pins: list[dict[str, Any]] | None = None,
        swap_entries: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "id": str(uuid.uuid4())[:8],
            "tool": tool_name,
            "badge": badge,
            "label": label,
            "refs": refs,
            "nets": nets,
            "status": "pending",
            "board_path": board_path,
            "board_mtime_ns": board_mtime_ns,
            "revert": sub_rev,
            "can_revert": has_revert_data(sub_rev),
            "timestamp": now,
        }
        if pins:
            rec["pins"] = pins
        if swap_entries:
            rec["swap_entries"] = swap_entries
        return rec

    # 1. Footprint moves / rotations / locks
    fp_restore = rev.get("fp_restore") or {}
    if fp_restore:
        refs = sorted(fp_restore.keys())
        label = f"Moved {', '.join(refs[:5])}" + (f" (+{len(refs) - 5})" if len(refs) > 5 else "")
        rows.append(_mk("Move", label, refs, [], {"fp_restore": fp_restore}))

    # 2. Shifted / slid / resized existing tracks & vias
    track_restore = rev.get("track_restore") or {}
    via_restore = rev.get("via_restore") or {}
    if track_restore or via_restore:
        tr_by_net: dict[str, dict[str, list[Any]]] = {}
        vi_by_net: dict[str, dict[str, list[Any]]] = {}
        for tid, tval in track_restore.items():
            tr_by_net.setdefault(tval[0] or "unassigned", {})[tid] = tval
        for vid, vval in via_restore.items():
            vi_by_net.setdefault(vval[0] or "unassigned", {})[vid] = vval

        mod_nets = sorted(set(tr_by_net.keys()) | set(vi_by_net.keys()))
        # Group internal auto-generated nets (Net-(...)) together, keep named signal nets distinct
        named_nets = [n for n in mod_nets if not n.startswith("Net-(")]
        auto_nets = [n for n in mod_nets if n.startswith("Net-(")]

        for grp in _group_diff_pair_nets(named_nets):
            sub_tr = {}
            sub_vi = {}
            for n in grp:
                sub_tr.update(tr_by_net.get(n) or {})
                sub_vi.update(vi_by_net.get(n) or {})
            cnt = len(sub_tr) + len(sub_vi)
            verb = "Resized" if tool_name == "resize_net_tracks_and_vias" else "Slid/shifted"
            rows.append(
                _mk(
                    "Track",
                    f"{verb} {', '.join(grp)} ({cnt})",
                    [],
                    grp,
                    {"track_restore": sub_tr, "via_restore": sub_vi},
                )
            )
        if auto_nets:
            sub_tr = {}
            sub_vi = {}
            for n in auto_nets:
                sub_tr.update(tr_by_net.get(n) or {})
                sub_vi.update(vi_by_net.get(n) or {})
            cnt = len(sub_tr) + len(sub_vi)
            net_lbl = auto_nets[0] if len(auto_nets) == 1 else f"{len(auto_nets)} internal nets"
            rows.append(
                _mk(
                    "Track",
                    f"Shifted {net_lbl} ({cnt} segs)",
                    [],
                    auto_nets,
                    {"track_restore": sub_tr, "via_restore": sub_vi},
                )
            )

    # 3. Deleted tracks & vias (grouped per diff-pair / net, or single row if many)
    del_tracks = rev.get("deleted_tracks") or []
    del_track_ids = rev.get("deleted_track_ids") or []
    del_vias = rev.get("deleted_vias") or []
    del_via_ids = rev.get("deleted_via_ids") or []
    if del_tracks or del_vias:
        has_dt_ids = len(del_track_ids) == len(del_tracks) and bool(del_track_ids)
        has_dv_ids = len(del_via_ids) == len(del_vias) and bool(del_via_ids)
        dt_by_net: dict[str, list[tuple[list[Any], str]]] = {}
        dv_by_net: dict[str, list[tuple[list[Any], str]]] = {}
        for idx, dt in enumerate(del_tracks):
            tid = str(del_track_ids[idx]) if has_dt_ids else ""
            dt_by_net.setdefault(dt[0] or "unassigned", []).append((dt, tid))
        for idx, dv in enumerate(del_vias):
            vid = str(del_via_ids[idx]) if has_dv_ids else ""
            dv_by_net.setdefault(dv[0] or "unassigned", []).append((dv, vid))
        del_nets = sorted(set(dt_by_net.keys()) | set(dv_by_net.keys()))
        if len(del_nets) <= 4:
            for grp in _group_diff_pair_nets(del_nets):
                sub_dt_pairs = [x for n in grp for x in dt_by_net.get(n, [])]
                sub_dv_pairs = [x for n in grp for x in dv_by_net.get(n, [])]
                sub_dt = [p[0] for p in sub_dt_pairs]
                sub_dv = [p[0] for p in sub_dv_pairs]
                sub_rev: dict[str, Any] = {"deleted_tracks": sub_dt, "deleted_vias": sub_dv}
                if has_dt_ids and sub_dt:
                    sub_rev["deleted_track_ids"] = [p[1] for p in sub_dt_pairs]
                if has_dv_ids and sub_dv:
                    sub_rev["deleted_via_ids"] = [p[1] for p in sub_dv_pairs]
                parts = []
                if sub_dt:
                    parts.append(f"{len(sub_dt)} trk")
                if sub_dv:
                    parts.append(f"{len(sub_dv)} via")
                rows.append(
                    _mk(
                        "Del",
                        f"Deleted {', '.join(grp)} ({', '.join(parts)})",
                        [],
                        grp,
                        sub_rev,
                    )
                )
        else:
            sub_rev_all: dict[str, Any] = {"deleted_tracks": del_tracks, "deleted_vias": del_vias}
            if has_dt_ids:
                sub_rev_all["deleted_track_ids"] = list(del_track_ids)
            if has_dv_ids:
                sub_rev_all["deleted_via_ids"] = list(del_via_ids)
            rows.append(
                _mk(
                    "Del",
                    f"Deleted {len(del_tracks)} tracks, {len(del_vias)} vias ({len(del_nets)} nets)",
                    [],
                    del_nets,
                    sub_rev_all,
                )
            )

    # 4. Newly created tracks & vias (1 clean row per diff-pair or net!)
    created_by_net = rev.get("created_by_net") or {}
    if created_by_net:
        routed_nets = sorted(created_by_net.keys())
        for grp in _group_diff_pair_nets(routed_nets):
            t_ids: list[str] = []
            v_ids: list[str] = []
            for n in grp:
                t_ids.extend(created_by_net[n].get("tracks") or [])
                v_ids.extend(created_by_net[n].get("vias") or [])
            if not t_ids and not v_ids:
                continue
            detail = []
            if t_ids:
                detail.append(f"{len(t_ids)} segs")
            if v_ids:
                detail.append(f"{len(v_ids)} via" + ("s" if len(v_ids) != 1 else ""))
            badge = "Diff" if len(grp) == 2 else ("Via" if not t_ids else "Route")
            verb = "Routed" if t_ids else "Added vias on"
            rows.append(
                _mk(
                    badge,
                    f"{verb} {', '.join(grp)} ({', '.join(detail)})",
                    [],
                    [n for n in grp if n],
                    {"created_ids": t_ids + v_ids},
                )
            )

    # 5. Newly created zones / keepouts / Edge.Cuts shapes
    created_zone_ids = rev.get("created_zone_ids") or []
    if created_zone_ids:
        rows.append(_mk("Zone", f"Added {len(created_zone_ids)} zone/keepout", [], [], {"created_ids": created_zone_ids}))

    created_shape_ids = rev.get("created_shape_ids") or []
    if created_shape_ids:
        rows.append(_mk("Edge", f"Updated Edge.Cuts ({len(created_shape_ids)} shape{'s' if len(created_shape_ids) != 1 else ''})", [], [], {"created_ids": created_shape_ids}))

    # 6. Pad-net swaps & Schematic `.kicad_sch` edits (independent Reject restores BOTH PCB pad nets AND exact `.kicad_sch`!)
    pad_net_restore = rev.get("pad_net_restore") or {}
    pad_net_swaps = rev.get("pad_net_swaps") or {}
    sch_files = rev.get("schematic_files") or {}
    sch_hashes = rev.get("schematic_after_hashes") or {}

    def _build_swap_entries(refs: list[str]) -> list[dict[str, str]]:
        pin_names_by_ref = _lookup_schematic_pin_names(refs)
        out: list[dict[str, str]] = []
        for r in refs:
            pnames = pin_names_by_ref.get(r) or {}
            for entry in pad_net_swaps.get(r) or []:
                pin = str(entry.get("pin") or "")
                out.append(
                    {
                        "ref": r,
                        "pin": pin,
                        "pin_name": pnames.get(pin, str(entry.get("pin_name") or "")),
                        "old_net": str(entry.get("old_net") or ""),
                        "new_net": str(entry.get("new_net") or ""),
                        "from_pin": str(entry.get("from_pin") or ""),
                        "to_pin": str(entry.get("to_pin") or ""),
                    }
                )
        return out

    if pad_net_restore and sch_files:
        swap_refs = sorted(pad_net_restore.keys())
        swap_entries = _build_swap_entries(swap_refs)
        swap_nets = sorted(
            {n for pmap in pad_net_restore.values() for n in pmap.values() if n}
            | {e["new_net"] for e in swap_entries if e.get("new_net")}
        )
        swap_pins = [{"ref": r, "pins": sorted(pmap.keys())} for r, pmap in sorted(pad_net_restore.items())]
        n_pads = sum(len(pmap) for pmap in pad_net_restore.values())
        sub_swap: dict[str, Any] = {"pad_net_restore": pad_net_restore, "schematic_files": sch_files}
        if sch_hashes:
            sub_swap["schematic_after_hashes"] = sch_hashes
        rows.append(
            _mk(
                "Swap",
                f"Swapped {n_pads} pins on {', '.join(swap_refs[:3])} (PCB + SCH)",
                swap_refs,
                swap_nets,
                sub_swap,
                pins=swap_pins,
                swap_entries=swap_entries or None,
            )
        )
    elif pad_net_restore:
        swap_refs = sorted(pad_net_restore.keys())
        swap_entries = _build_swap_entries(swap_refs)
        swap_nets = sorted(
            {n for pmap in pad_net_restore.values() for n in pmap.values() if n}
            | {e["new_net"] for e in swap_entries if e.get("new_net")}
        )
        swap_pins = [{"ref": r, "pins": sorted(pmap.keys())} for r, pmap in sorted(pad_net_restore.items())]
        n_pads = sum(len(pmap) for pmap in pad_net_restore.values())
        is_staged_sch = tool_name == "apply_pin_swaps" and bool(swap_entries)
        lbl = (
            f"Swapped {n_pads} pins on {', '.join(swap_refs[:3])} (PCB · SCH staged)"
            if is_staged_sch
            else f"Swapped {n_pads} pad nets on {', '.join(swap_refs[:3])}"
        )
        row = _mk(
            "Swap",
            lbl,
            swap_refs,
            swap_nets,
            {"pad_net_restore": pad_net_restore},
            pins=swap_pins,
            swap_entries=swap_entries or None,
        )
        if is_staged_sch:
            staged_list = []
            for r in swap_refs:
                nmap = {
                    e["old_net"]: e["new_net"]
                    for e in swap_entries
                    if e.get("ref") == r and e.get("old_net") and e.get("new_net")
                }
                if nmap:
                    staged_list.append({"ref": r, "net_swap_map": nmap})
            if staged_list:
                row["staged_schematic_sync"] = staged_list
        rows.append(row)
    elif sch_files:
        import re as _re

        names = [Path(p).name for p in sch_files.keys()]
        # Extract changed symbol refs between before/after `.kicad_sch` so clicking highlights them in KiCad!
        hl_refs: set[str] = set()
        for fpath_str, before_txt in sch_files.items():
            try:
                cur_txt = Path(fpath_str).read_text(encoding="utf-8")
                b_refs = set(_re.findall(r'\(property\s+"Reference"\s+"([^"#]+)"', before_txt))
                a_refs = set(_re.findall(r'\(property\s+"Reference"\s+"([^"#]+)"', cur_txt))
                hl_refs.update((a_refs - b_refs) | (b_refs - a_refs))
            except Exception:
                pass
        sch_verb = {
            "duplicate_schematic_circuit": "Duplicated schematic circuit",
            "move_schematic_circuit": "Moved schematic circuit",
            "delete_schematic_items": "Deleted schematic items",
            "add_schematic_symbol": "Added schematic symbol",
            "add_schematic_wire_and_label": "Added schematic wire/label",
            "rename_schematic_net_labels": "Renamed schematic net labels",
            "update_schematic_symbol_property": "Updated schematic property",
            "apply_pin_swaps": "Synced pin swaps in schematic",
        }.get(tool_name, "Edited schematic")
        rows.append(
            _mk(
                "SCH",
                f"{sch_verb} ({', '.join(names[:2])})",
                sorted(hl_refs)[:8],
                [],
                {"schematic_files": sch_files, **({"schematic_after_hashes": sch_hashes} if sch_hashes else {})},
            )
        )

    return rows


def append_journal_entry(tool_name: str, revert_payload: dict[str, Any]) -> None:
    """Append a synchronous before/after revert record from inside mcp_server.py."""
    try:
        rec = {"ts": time.time(), "tool": tool_name, "revert": revert_payload}
        with JOURNAL_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception:
        pass


def pop_latest_journal_revert(tool_name: str, since_ts: float) -> dict[str, Any]:
    """Read and consume the matching synchronous revert record written by mcp_server.py."""
    if not JOURNAL_FILE.exists():
        return {}
    try:
        lines = JOURNAL_FILE.read_text(encoding="utf-8").splitlines()
    except Exception:
        return {}
    matched_idx = -1
    matched_rev: dict[str, Any] = {}
    for idx in range(len(lines) - 1, -1, -1):
        try:
            rec = json.loads(lines[idx])
        except Exception:
            continue
        if rec.get("tool") == tool_name and float(rec.get("ts", 0)) >= since_ts - 2.0:
            matched_idx = idx
            matched_rev = rec.get("revert") or {}
            break
    if matched_idx >= 0:
        remaining = [l for i, l in enumerate(lines) if i != matched_idx][-50:]
        try:
            JOURNAL_FILE.write_text("\n".join(remaining) + ("\n" if remaining else ""), encoding="utf-8")
        except Exception:
            pass
    return matched_rev


def apply_revert_on_board(change: dict[str, Any], refill_zones: bool = True) -> dict[str, Any]:
    """Revert a single Review Change live on the KiCad PCB and/or `.kicad_sch` schematic."""
    rev = change.get("revert") or {}
    if not has_revert_data(rev):
        return {"ok": False, "error": "No revert snapshot available (use Cmd+Z in KiCad)."}

    # Restore `.kicad_sch` files first if this change includes schematic edits. All-or-nothing and
    # refused (before touching the PCB) if the editor has unsaved edits or the file changed since.
    sch_files = rev.get("schematic_files") or {}
    sch_restored = 0
    if sch_files:
        try:
            sch_restored = restore_schematic_files(sch_files, rev.get("schematic_after_hashes") or {})
        except SchematicGuardError as exc:
            return {"ok": False, "error": str(exc), "code": exc.code}

    has_pcb_rev = any(
        rev.get(k)
        for k in ("fp_restore", "pad_net_restore", "created_ids", "track_restore", "via_restore", "deleted_tracks", "deleted_vias")
    )
    if not has_pcb_rev:
        return {"ok": True, "schematic_files_restored": sch_restored}

    _, board = connect()
    to_update: list[Any] = []
    to_remove: list[Any] = []
    to_create: list[Any] = []

    pad_net_restore = rev.get("pad_net_restore") or {}
    if pad_net_restore:
        by_ref = fp_by_ref(board)
        for ref, pmap in pad_net_restore.items():
            fp = by_ref.get(ref)
            if fp is None or not fp.definition:
                continue
            pads_to_fix = []
            for p in fp.definition.pads:
                pnum = str(p.number)
                if pnum in pmap:
                    net_obj = resolve_net(board, pmap[pnum]) if pmap[pnum] else None
                    if net_obj is not None:
                        p.net = net_obj
                        pads_to_fix.append(p)
            if pads_to_fix:
                with live_commit(board, f"KiCad Pilot: revert pad nets on {ref}"):
                    update_footprint_pads(board, fp, pads_to_fix)

    fp_restore = rev.get("fp_restore") or {}
    if fp_restore:
        by_ref = fp_by_ref(board)
        to_flip_rev: list[tuple[Any, int]] = []
        fp_rev_pairs: list[tuple[Any, list[Any]]] = []
        for ref, pose in fp_restore.items():
            fp = by_ref.get(ref)
            if fp is None:
                continue
            if len(pose) >= 5:
                want_lid = int(pose[4])
                cur_lid = int(getattr(fp, "layer", BoardLayer.BL_F_Cu))
                if cur_lid != want_lid:
                    to_flip_rev.append((fp, want_lid))
            fp_rev_pairs.append((fp, pose))
        if to_flip_rev:
            flipped_ok = False
            if hasattr(board, "flip_items"):
                try:
                    flipped_ok = bool(board.flip_items([f for f, _ in to_flip_rev]))
                except Exception:
                    flipped_ok = False
            if not flipped_ok:
                for fp, want_lid in to_flip_rev:
                    try:
                        fp.layer = want_lid
                    except Exception:
                        pass
        for fp, pose in fp_rev_pairs:
            fp.position = Vector2.from_xy_mm(float(pose[0]), float(pose[1]))
            fp.orientation = Angle.from_degrees(float(pose[2]))
            fp.locked = bool(pose[3])
            to_update.append(fp)

    created_ids = set(rev.get("created_ids") or [])
    track_restore = rev.get("track_restore") or {}
    via_restore = rev.get("via_restore") or {}

    if created_ids or track_restore:
        for tr in board.get_tracks():
            tid = tr.id.value
            if tid in created_ids:
                to_remove.append(tr)
            elif tid in track_restore and isinstance(tr, Track):
                vals = track_restore[tid]
                tr.width = from_mm(float(vals[2]))
                tr.start = Vector2.from_xy_mm(float(vals[3]), float(vals[4]))
                tr.end = Vector2.from_xy_mm(float(vals[5]), float(vals[6]))
                to_update.append(tr)

    if created_ids or via_restore:
        for v in board.get_vias():
            vid = v.id.value
            if vid in created_ids:
                to_remove.append(v)
            elif vid in via_restore:
                vals = via_restore[vid]
                v.position = Vector2.from_xy_mm(float(vals[1]), float(vals[2]))
                v.diameter = from_mm(float(vals[3]))
                v.drill_diameter = from_mm(float(vals[4]))
                to_update.append(v)

    if created_ids:
        for z in board.get_zones():
            if z.id.value in created_ids:
                to_remove.append(z)
        for sh in board.get_shapes():
            if sh.id.value in created_ids:
                to_remove.append(sh)

    for dt in rev.get("deleted_tracks") or []:
        tr = Track()
        net = resolve_net(board, dt[0]) if dt[0] else None
        if net:
            tr.net = net
        tr.layer = int(dt[1])
        tr.width = from_mm(float(dt[2]))
        tr.start = Vector2.from_xy_mm(float(dt[3]), float(dt[4]))
        tr.end = Vector2.from_xy_mm(float(dt[5]), float(dt[6]))
        to_create.append(tr)

    for dv in rev.get("deleted_vias") or []:
        v = Via()
        v.type = ViaType.VT_THROUGH
        net = resolve_net(board, dv[0]) if dv[0] else None
        if net:
            v.net = net
        v.position = Vector2.from_xy_mm(float(dv[1]), float(dv[2]))
        v.diameter = from_mm(float(dv[3]))
        v.drill_diameter = from_mm(float(dv[4]))
        to_create.append(v)

    with live_commit(board, f"KiCad Pilot: revert '{change.get('label', 'change')}'"):
        if to_remove:
            board.remove_items(to_remove)
        if to_update:
            board.update_items(to_update)
        if to_create:
            board.create_items(to_create)

    zones_refilled = False
    if refill_zones and (to_remove or to_update or to_create or pad_net_restore):
        try:
            if board.get_zones():
                board.refill_zones()
                zones_refilled = True
        except Exception:
            pass

    return {
        "ok": True,
        "updated": len(to_update),
        "removed": len(to_remove),
        "recreated": len(to_create),
        "schematic_files_restored": sch_restored,
        "zones_refilled": zones_refilled,
    }


def build_batch_revert_context(targets: list[dict[str, Any]]) -> dict[str, Any]:
    """Precompute cross-step UUID relationships for safe multi-step fallback Reject All.

    When a later step in the same rejected batch deleted tracks/vias that an earlier step in
    the batch created (e.g., `autoroute_nets` rip-and-reroute or `simplify_traces`), recreating
    those deleted items during reverse replay would assign brand-new KiCad UUIDs that the
    earlier step's `created_ids` cannot find — leaving orphaned traces behind.
    """
    batch_created_ids: set[str] = set()
    earliest_track_restore: dict[str, list[Any]] = {}
    earliest_via_restore: dict[str, list[Any]] = {}
    for ch in targets:
        rev = ch.get("revert") or {}
        batch_created_ids.update(str(cid) for cid in (rev.get("created_ids") or []) if cid)
        for tid, vals in (rev.get("track_restore") or {}).items():
            if tid not in earliest_track_restore:
                earliest_track_restore[tid] = vals
        for vid, vals in (rev.get("via_restore") or {}).items():
            if vid not in earliest_via_restore:
                earliest_via_restore[vid] = vals
    return {
        "batch_created_ids": batch_created_ids,
        "earliest_track_restore": earliest_track_restore,
        "earliest_via_restore": earliest_via_restore,
    }


def filter_change_for_batch_revert(change: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of `change` whose revert payload skips recreating batch-internal items."""
    rev = change.get("revert") or {}
    if not rev:
        return change
    batch_created_ids: set[str] = ctx.get("batch_created_ids") or set()
    earliest_tr: dict[str, list[Any]] = ctx.get("earliest_track_restore") or {}
    earliest_vi: dict[str, list[Any]] = ctx.get("earliest_via_restore") or {}

    new_rev = dict(rev)
    changed = False

    del_tracks = rev.get("deleted_tracks") or []
    del_track_ids = rev.get("deleted_track_ids") or []
    if del_tracks and len(del_track_ids) == len(del_tracks):
        kept_dt: list[list[Any]] = []
        kept_dt_ids: list[str] = []
        for dt, tid in zip(del_tracks, del_track_ids):
            tid_s = str(tid)
            if tid_s in batch_created_ids:
                changed = True
                continue
            if tid_s in earliest_tr:
                kept_dt.append(earliest_tr[tid_s])
                changed = True
            else:
                kept_dt.append(dt)
            kept_dt_ids.append(tid_s)
        if changed:
            new_rev["deleted_tracks"] = kept_dt
            new_rev["deleted_track_ids"] = kept_dt_ids

    del_vias = rev.get("deleted_vias") or []
    del_via_ids = rev.get("deleted_via_ids") or []
    if del_vias and len(del_via_ids) == len(del_vias):
        kept_dv: list[list[Any]] = []
        kept_dv_ids: list[str] = []
        dv_changed = False
        for dv, vid in zip(del_vias, del_via_ids):
            vid_s = str(vid)
            if vid_s in batch_created_ids:
                dv_changed = True
                continue
            if vid_s in earliest_vi:
                kept_dv.append(earliest_vi[vid_s])
                dv_changed = True
            else:
                kept_dv.append(dv)
            kept_dv_ids.append(vid_s)
        if dv_changed:
            new_rev["deleted_vias"] = kept_dv
            new_rev["deleted_via_ids"] = kept_dv_ids
            changed = True

    tr_restore = rev.get("track_restore") or {}
    if tr_restore and batch_created_ids:
        kept_tr = {tid: vals for tid, vals in tr_restore.items() if str(tid) not in batch_created_ids}
        if len(kept_tr) != len(tr_restore):
            new_rev["track_restore"] = kept_tr
            changed = True

    vi_restore = rev.get("via_restore") or {}
    if vi_restore and batch_created_ids:
        kept_vi = {vid: vals for vid, vals in vi_restore.items() if str(vid) not in batch_created_ids}
        if len(kept_vi) != len(vi_restore):
            new_rev["via_restore"] = kept_vi
            changed = True

    if not changed:
        return change
    return {**change, "revert": new_rev}


def refill_live_board_zones() -> bool:
    """Refill copper pours once on the live KiCad board (used after batch Reject All)."""
    try:
        _, board = connect()
        if board.get_zones():
            board.refill_zones()
            return True
    except Exception:
        pass
    return False


def has_pcb_revert_data(change: dict[str, Any]) -> bool:
    rev = change.get("revert") or {}
    return any(
        rev.get(k)
        for k in ("fp_restore", "pad_net_restore", "created_ids", "track_restore", "via_restore", "deleted_tracks", "deleted_vias")
    )


def _norm_track_sig(vals: list[Any]) -> tuple[str, int, float, float, float, float]:
    """Order-independent rounded track signature (net, layer, x1, y1, x2, y2) at 0.05mm grid."""
    net = str(vals[0] or "")
    layer = int(vals[1])
    p1 = (round(float(vals[3]) * 20) / 20.0, round(float(vals[4]) * 20) / 20.0)
    p2 = (round(float(vals[5]) * 20) / 20.0, round(float(vals[6]) * 20) / 20.0)
    if p2 < p1:
        p1, p2 = p2, p1
    return (net, layer, p1[0], p1[1], p2[0], p2[1])


def _norm_via_sig(vals: list[Any]) -> tuple[str, float, float]:
    return (str(vals[0] or ""), round(float(vals[1]) * 20) / 20.0, round(float(vals[2]) * 20) / 20.0)


def is_change_reverted_on_board(change: dict[str, Any], live_snap: dict[str, Any] | None) -> bool:
    """Return True iff ALL PCB edits in `change['revert']` are back to their pre-change state on `live_snap`.

    Used to automatically mark pending Review Changes as rejected when the user discards changes
    in KiCad, closes without saving, reverts, or hits Cmd+Z. Never falsely triggers on saved edits.
    """
    if not live_snap or change.get("status", "pending") != "pending":
        return False
    rev = change.get("revert") or {}
    if not has_pcb_revert_data(change):
        return False

    # Do not compare changes belonging to a different board file
    ch_bp = str(change.get("board_path") or "")
    live_bp = str(live_snap.get("board_path") or "")
    if ch_bp and live_bp and Path(ch_bp).resolve() != Path(live_bp).resolve():
        return False

    checked_any = False

    # 1. Footprint moves/rotations/locks
    fp_restore = rev.get("fp_restore") or {}
    if fp_restore:
        checked_any = True
        live_fps = live_snap.get("fps") or {}
        for ref, orig in fp_restore.items():
            cur = live_fps.get(ref)
            if cur is None:
                return False
            rot_diff = abs((float(cur[2]) - float(orig[2]) + 180.0) % 360.0 - 180.0)
            if (
                abs(float(cur[0]) - float(orig[0])) > 0.02
                or abs(float(cur[1]) - float(orig[1])) > 0.02
                or rot_diff > 0.2
                or bool(cur[3]) != bool(orig[3])
            ):
                return False

    # 2. Swapped pad nets
    pad_net_restore = rev.get("pad_net_restore") or {}
    if pad_net_restore:
        checked_any = True
        live_pns = live_snap.get("pad_nets") or {}
        for ref, orig_map in pad_net_restore.items():
            cur_map = live_pns.get(ref) or {}
            for pnum, orig_net in orig_map.items():
                if cur_map.get(str(pnum), "") != orig_net:
                    return False

    # 3. Newly created tracks/vias/zones/shapes — if ANY created UUID still exists live, NOT discarded
    created_ids = rev.get("created_ids") or []
    if created_ids:
        checked_any = True
        live_ids = (
            set(live_snap.get("all_track_ids") or [])
            | set((live_snap.get("vias") or {}).keys())
            | set(live_snap.get("zone_ids") or [])
            | set(live_snap.get("shape_ids") or [])
        )
        if any(cid in live_ids for cid in created_ids):
            return False

    # 4. Modified existing tracks/vias
    live_tracks = live_snap.get("tracks") or {}
    live_track_sigs: set[tuple[str, int, float, float, float, float]] | None = None
    track_restore = rev.get("track_restore") or {}
    if track_restore:
        checked_any = True
        for tid, orig in track_restore.items():
            cur = live_tracks.get(tid)
            if cur is not None:
                if (
                    abs(float(cur[2]) - float(orig[2])) > 0.02
                    or abs(float(cur[3]) - float(orig[3])) > 0.02
                    or abs(float(cur[4]) - float(orig[4])) > 0.02
                    or abs(float(cur[5]) - float(orig[5])) > 0.02
                    or abs(float(cur[6]) - float(orig[6])) > 0.02
                ):
                    return False
            else:
                if live_track_sigs is None:
                    live_track_sigs = {_norm_track_sig(v) for v in live_tracks.values()}
                if _norm_track_sig(orig) not in live_track_sigs:
                    return False

    live_vias = live_snap.get("vias") or {}
    live_via_sigs: set[tuple[str, float, float]] | None = None
    via_restore = rev.get("via_restore") or {}
    if via_restore:
        checked_any = True
        for vid, orig in via_restore.items():
            cur = live_vias.get(vid)
            if cur is not None:
                if (
                    abs(float(cur[1]) - float(orig[1])) > 0.02
                    or abs(float(cur[2]) - float(orig[2])) > 0.02
                    or abs(float(cur[3]) - float(orig[3])) > 0.02
                    or abs(float(cur[4]) - float(orig[4])) > 0.02
                ):
                    return False
            else:
                if live_via_sigs is None:
                    live_via_sigs = {_norm_via_sig(v) for v in live_vias.values()}
                if _norm_via_sig(orig) not in live_via_sigs:
                    return False

    # 5. Deleted tracks/vias — must be back on the live board to prove Discard/Undo
    deleted_tracks = rev.get("deleted_tracks") or []
    if deleted_tracks:
        checked_any = True
        if live_track_sigs is None:
            live_track_sigs = {_norm_track_sig(v) for v in live_tracks.values()}
        restored_cnt = sum(1 for dt in deleted_tracks if _norm_track_sig(dt) in live_track_sigs)
        if restored_cnt < len(deleted_tracks):
            return False

    deleted_vias = rev.get("deleted_vias") or []
    if deleted_vias:
        checked_any = True
        if live_via_sigs is None:
            live_via_sigs = {_norm_via_sig(v) for v in live_vias.values()}
        restored_cnt = sum(1 for dv in deleted_vias if _norm_via_sig(dv) in live_via_sigs)
        if restored_cnt < len(deleted_vias):
            return False

    return checked_any


def restore_discarded_schematic_if_unmodified(change: dict[str, Any], *, raise_on_guard: bool = False) -> int:
    """If a discarded combined PCB+SCH change wrote `.kicad_sch` and the file wasn't later edited, restore it.

    With ``raise_on_guard=True`` (explicit user Reject) a refusal because the Schematic Editor has
    unsaved edits is raised instead of silently skipped, so the change can stay pending.
    """
    rev = change.get("revert") or {}
    sch_files = rev.get("schematic_files") or {}
    sch_hashes = rev.get("schematic_after_hashes") or {}
    if not sch_files or not sch_hashes or not has_pcb_revert_data(change):
        return 0
    restored = 0
    for fpath_str, before_text in sch_files.items():
        expected_after_hash = sch_hashes.get(fpath_str)
        if not expected_after_hash:
            continue
        p = Path(fpath_str)
        if not p.exists():
            continue
        try:
            if file_hash(p) == expected_after_hash:
                restore_schematic_files({fpath_str: before_text}, {fpath_str: expected_after_hash}, reason="discarded")
                restored += 1
        except SchematicGuardError:
            if raise_on_guard:
                raise
            # automatic reconcile: editor holds unsaved edits, leave the file alone
        except Exception:
            pass
    return restored


# ---------------------------------------------------------------------------
# Agent-Callable In-Memory Transactional Checkpoints (Zero Disk Writes)
# ---------------------------------------------------------------------------

_MAX_AGENT_CHECKPOINTS = 20
_AGENT_CHECKPOINTS: dict[str, dict[str, Any]] = {}


def _norm_checkpoint_label(label: str) -> str:
    return str(label or "default").strip() or "default"


def checkpoint_board(label: str = "default") -> str:
    """Save a named in-memory snapshot of the live KiCad board (footprints, tracks, vias, zones).

    Zero disk writes; keeps up to 20 LRU checkpoints in RAM so you can inspect deltas with
    `diff_since_checkpoint` or atomically revert via `rollback_board` before risky edits.
    """
    lbl = _norm_checkpoint_label(label)
    _, board = connect()
    snap = capture_board_snapshot(board)
    if snap is None:
        return json.dumps(
            {"status": "error", "error": "Failed to capture live board snapshot."},
            separators=(",", ":"),
        )
    _AGENT_CHECKPOINTS.pop(lbl, None)
    _AGENT_CHECKPOINTS[lbl] = snap
    while len(_AGENT_CHECKPOINTS) > _MAX_AGENT_CHECKPOINTS:
        _AGENT_CHECKPOINTS.pop(next(iter(_AGENT_CHECKPOINTS)))
    return json.dumps(
        {
            "status": "ok",
            "label": lbl,
            "footprints": len(snap.get("fps") or {}),
            "tracks": len(snap.get("all_track_ids") or snap.get("tracks") or {}),
            "vias": len(snap.get("vias") or {}),
            "zones": len(snap.get("zone_ids") or []),
            "checkpoints": list(_AGENT_CHECKPOINTS.keys()),
        },
        separators=(",", ":"),
    )


def diff_since_checkpoint(label: str = "default") -> str:
    """Compare the live KiCad board against a stored checkpoint without modifying the board."""
    lbl = _norm_checkpoint_label(label)
    before = _AGENT_CHECKPOINTS.get(lbl)
    if before is None:
        return json.dumps(
            {
                "status": "error",
                "error": f"Checkpoint '{lbl}' not found.",
                "checkpoints": list(_AGENT_CHECKPOINTS.keys()),
            },
            separators=(",", ":"),
        )
    _, board = connect()
    after = capture_board_snapshot(board)
    if after is None:
        return json.dumps(
            {"status": "error", "error": "Failed to capture live board snapshot."},
            separators=(",", ":"),
        )
    rev = compute_revert_payload(before, after)
    tracks_added = len(set(after.get("all_track_ids") or []) - set(before.get("all_track_ids") or []))
    vias_added = len(set((after.get("vias") or {}).keys()) - set((before.get("vias") or {}).keys()))
    footprints_moved = sorted((rev.get("fp_restore") or {}).keys())
    tracks_removed = len(rev.get("deleted_tracks") or [])
    tracks_modified = len(rev.get("track_restore") or {})
    vias_removed = len(rev.get("deleted_vias") or [])
    vias_modified = len(rev.get("via_restore") or {})
    zones_added = len(rev.get("created_zone_ids") or [])
    pad_nets_changed = sorted((rev.get("pad_net_restore") or {}).keys())
    return json.dumps(
        {
            "status": "ok",
            "label": lbl,
            "changed": has_revert_data(rev),
            "footprints_moved": footprints_moved,
            "tracks_added": tracks_added,
            "tracks_removed": tracks_removed,
            "tracks_modified": tracks_modified,
            "vias_added": vias_added,
            "vias_removed": vias_removed,
            "vias_modified": vias_modified,
            "zones_added": zones_added,
            "pad_nets_changed": pad_nets_changed,
        },
        separators=(",", ":"),
    )


def rollback_board(label: str = "default", keep_checkpoint: bool = True) -> str:
    """Atomically restore the live KiCad board back to a stored checkpoint via live IPC (zero disk writes)."""
    lbl = _norm_checkpoint_label(label)
    before = _AGENT_CHECKPOINTS.get(lbl)
    if before is None:
        return json.dumps(
            {
                "status": "error",
                "error": f"Checkpoint '{lbl}' not found.",
                "checkpoints": list(_AGENT_CHECKPOINTS.keys()),
            },
            separators=(",", ":"),
        )
    _, board = connect()
    after = capture_board_snapshot(board)
    if after is None:
        return json.dumps(
            {"status": "error", "error": "Failed to capture live board snapshot."},
            separators=(",", ":"),
        )
    b_path = str(before.get("board_path") or "")
    a_path = str(after.get("board_path") or "")
    if b_path and a_path and Path(b_path).resolve() != Path(a_path).resolve():
        return json.dumps(
            {
                "status": "error",
                "error": f"Checkpoint '{lbl}' belongs to '{Path(b_path).name}', not active board '{Path(a_path).name}'.",
            },
            separators=(",", ":"),
        )
    rev = compute_revert_payload(before, after)
    if not has_revert_data(rev):
        if not keep_checkpoint:
            _AGENT_CHECKPOINTS.pop(lbl, None)
        return json.dumps(
            {
                "status": "ok",
                "label": lbl,
                "restored": False,
                "updated": 0,
                "removed": 0,
                "recreated": 0,
                "zones_refilled": False,
                "checkpoints": list(_AGENT_CHECKPOINTS.keys()),
            },
            separators=(",", ":"),
        )
    res = apply_revert_on_board({"label": f"checkpoint '{lbl}'", "revert": rev}, refill_zones=True)
    if not res.get("ok"):
        return json.dumps(
            {"status": "error", "label": lbl, "error": res.get("error") or "Rollback failed."},
            separators=(",", ":"),
        )
    if not keep_checkpoint:
        _AGENT_CHECKPOINTS.pop(lbl, None)
    return json.dumps(
        {
            "status": "ok",
            "label": lbl,
            "restored": True,
            "updated": int(res.get("updated", 0)),
            "removed": int(res.get("removed", 0)),
            "recreated": int(res.get("recreated", 0)),
            "zones_refilled": bool(res.get("zones_refilled", False)),
            "checkpoints": list(_AGENT_CHECKPOINTS.keys()),
        },
        separators=(",", ":"),
    )


CHECKPOINT_TOOLS = [
    checkpoint_board,
    diff_since_checkpoint,
    rollback_board,
]
