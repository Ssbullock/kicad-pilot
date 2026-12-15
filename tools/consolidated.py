"""Consolidated MCP Tool Surface (~51–55 orthogonal tools replacing the 107-tool legacy surface).

Every tool in `CONSOLIDATED_TOOLS` is a thin, strongly-typed dispatcher delegating directly to the
battle-tested implementations in `tools/*.py` with zero duplicated business logic and lean docstrings
(<= 450 chars each) to minimize MCP schema token overhead.
"""

from __future__ import annotations

import functools
import importlib
import json
from typing import Any, Callable

from tools import (
    autoroute as _autoroute,
    codesign as _codesign,
    datasheets as _datasheets,
    design_review as _design_review,
    design_rules as _design_rules,
    parametric_solver as _parametric_solver,
    pcb_advanced as _pcb_advanced,
    placement as _placement,
    placement_audit as _placement_audit,
    planning as _planning,
    routing_and_rules as _routing_and_rules,
    schematic as _schematic,
    schematic_edit as _schematic_edit,
    schematic_quality as _schematic_quality,
    snapshots as _snapshots,
    spatial_and_vision as _spatial_and_vision,
    spatial_solvers as _spatial_solvers,
    split_plane as _split_plane,
    zones_and_3d as _zones_and_3d,
)


def _json_err(msg: str) -> str:
    return json.dumps({"status": "error", "error": msg}, separators=(",", ":"))


def _parse_json_safe(raw: Any) -> Any:
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except ValueError:
            return {"raw": raw}
    return raw


def _bbox_from_polygon(polygon_mm: list[list[float]]) -> tuple[float, float, float, float] | None:
    pts = [(float(p[0]), float(p[1])) for p in polygon_mm if p is not None and len(p) >= 2]
    if not pts:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def _lean_wrap(module: Any, attr_name: str, doc: str) -> Callable:
    """Create a thin pass-through wrapper with a lean docstring while preserving exact signature."""
    orig = getattr(module, attr_name)

    @functools.wraps(orig)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        return getattr(module, attr_name)(*args, **kwargs)

    wrapper.__doc__ = doc.strip()
    return wrapper


# =============================================================================
# Cluster 1 — Placement & Moves (11 -> 4)
# =============================================================================


def move_footprints(
    moves: list[dict[str, Any]] | None = None,
    references: list[str] | None = None,
    dx_mm: float = 0.0,
    dy_mm: float = 0.0,
    mode: str = "raw",
    auto_nudge: bool = True,
    refill_zones: bool = True,
    dry_run: bool = False,
) -> str:
    """Move or rotate footprints on the live board.

    Args:
        mode: 'raw' (direct move/rotate), 'rubberband' (stretch attached tracks), or 'reroute' (smart group move + reroute).
        moves: List of dicts ({reference, x_mm|dx_mm, y_mm|dy_mm, rotation_deg}).
        references: Refs to shift by (dx_mm, dy_mm) for 'reroute', 'rubberband', or 'raw'.
    """
    m = mode.strip().lower()
    if m == "raw":
        move_list = list(moves) if moves else [
            {"reference": r, "dx_mm": dx_mm, "dy_mm": dy_mm} for r in (references or [])
        ]
        if not move_list:
            return _json_err("Provide `moves` or `references` for mode='raw'.")
        return _placement.move_footprints(moves=move_list)

    if m == "rubberband":
        items: list[dict[str, Any]] = []
        if moves:
            items = list(moves)
        elif references:
            items = [{"reference": r, "dx_mm": dx_mm, "dy_mm": dy_mm} for r in references]
        if not items:
            return _json_err("Provide `references` or `moves` for mode='rubberband'.")
        if len(items) == 1:
            it = items[0]
            return _placement.move_with_connected_tracks(
                reference=str(it["reference"]),
                dx_mm=float(it.get("dx_mm", dx_mm)),
                dy_mm=float(it.get("dy_mm", dy_mm)),
                x_mm=it.get("x_mm"),
                y_mm=it.get("y_mm"),
            )
        results = [
            _parse_json_safe(
                _placement.move_with_connected_tracks(
                    reference=str(it["reference"]),
                    dx_mm=float(it.get("dx_mm", dx_mm)),
                    dy_mm=float(it.get("dy_mm", dy_mm)),
                    x_mm=it.get("x_mm"),
                    y_mm=it.get("y_mm"),
                )
            )
            for it in items
        ]
        return json.dumps({"status": "ok", "mode": "rubberband", "results": results}, separators=(",", ":"))

    if m == "reroute":
        refs = list(references) if references else [str(it["reference"]) for it in (moves or []) if "reference" in it]
        if not refs:
            return _json_err("Provide `references` or `moves` for mode='reroute'.")
        eff_dx, eff_dy = dx_mm, dy_mm
        if eff_dx == 0.0 and eff_dy == 0.0 and moves:
            eff_dx = float(moves[0].get("dx_mm", 0.0))
            eff_dy = float(moves[0].get("dy_mm", 0.0))
        return _autoroute.move_group_and_reroute(
            references=refs,
            dx_mm=eff_dx,
            dy_mm=eff_dy,
            auto_nudge=auto_nudge,
            refill_zones=refill_zones,
            dry_run=dry_run,
        )

    return _json_err(f"Unknown move_footprints mode '{mode}'. Use 'raw', 'rubberband', or 'reroute'.")


def place_parts(
    mode: str = "offboard",
    references: list[str] | None = None,
    anchor_ref: str | None = None,
    target_pin: str | None = None,
    distance_mm: float | None = None,
    angle_deg: float | None = None,
    region_box_mm: list[float] | None = None,
    alignment: str | None = None,
    axis: str | None = None,
    spacing_mm: float | None = None,
    net_names: list[str] | None = None,
    route_after: bool = False,
    refill_zones: bool = True,
) -> str:
    """Auto-place footprints using geometry or ratsnest gravity.

    Args:
        mode: 'offboard', 'near_pin', 'snap_near', 'pack_cluster', 'align', or 'test_points'.
        references: Target refs to place. anchor_ref: Reference IC for near_pin/snap_near/pack_cluster.
        distance_mm: Gap/offset/clearance/stub distance. alignment: Side ('auto','left','right','top','bottom').
    """
    _ = angle_deg  # Reserved for caller compatibility; underlying solvers optimize orientation.
    m = mode.strip().lower()

    if m == "offboard":
        kwargs: dict[str, Any] = {
            "references": references,
            "region_box_mm": region_box_mm,
            "route_after": route_after,
            "refill_zones": refill_zones,
        }
        if distance_mm is not None:
            kwargs["clearance_mm"] = distance_mm
        return _placement.place_offboard_parts(**kwargs)

    if m == "near_pin":
        if not anchor_ref or not references:
            return _json_err("mode='near_pin' requires `anchor_ref` and `references`.")
        pin_or_net = target_pin or (net_names[0] if net_names else "")
        gap = distance_mm if distance_mm is not None else 1.2
        side = alignment or "auto"
        if len(references) == 1:
            return _placement.place_near_pin(
                target_ref=references[0],
                anchor_ref=anchor_ref,
                pin_or_net=pin_or_net,
                gap_mm=gap,
                side=side,
            )
        results = [
            _parse_json_safe(
                _placement.place_near_pin(
                    target_ref=ref,
                    anchor_ref=anchor_ref,
                    pin_or_net=pin_or_net,
                    gap_mm=gap,
                    side=side,
                )
            )
            for ref in references
        ]
        return json.dumps({"status": "ok", "mode": "near_pin", "results": results}, separators=(",", ":"))

    if m == "snap_near":
        if not anchor_ref or not references:
            return _json_err("mode='snap_near' requires `anchor_ref` and `references`.")
        return _placement.snap_components_near(
            anchor_ref=anchor_ref,
            target_refs=references,
            offset_mm=distance_mm if distance_mm is not None else 1.5,
            side=alignment or "right",
        )

    if m == "pack_cluster":
        if not anchor_ref or not references:
            return _json_err("mode='pack_cluster' requires `anchor_ref` and `references`.")
        return _spatial_solvers.pack_cluster(
            anchor_ref=anchor_ref,
            target_refs=references,
            gap_mm=distance_mm if distance_mm is not None else 0.6,
        )

    if m == "align":
        if not references:
            return _json_err("mode='align' requires `references`.")
        eff_axis = axis or alignment or "horizontal"
        eff_spacing = spacing_mm if spacing_mm is not None else (distance_mm if distance_mm is not None else 2.5)
        return _placement.align_and_distribute(
            references=references,
            axis=eff_axis,
            spacing_mm=eff_spacing,
        )

    if m == "test_points":
        kwargs = {"refs": references}
        if distance_mm is not None:
            kwargs["max_stub_mm"] = distance_mm
        if spacing_mm is not None:
            kwargs["min_clearance_mm"] = spacing_mm
        return _placement.place_test_points(**kwargs)

    return _json_err(
        f"Unknown place_parts mode '{mode}'. Use 'offboard', 'near_pin', 'snap_near', 'pack_cluster', 'align', or 'test_points'."
    )


def optimize_placement(
    mode: str = "cluster",
    refs: list[str] | None = None,
    anchor_ref: str | None = None,
    allow_translate: bool = True,
    move_test_points_to_perimeter: bool = True,
    max_shift_mm: float = 4.0,
    dry_run: bool = False,
) -> str:
    """Optimize footprint rotations, swaps, and local cluster positions to cut ratsnest length and crossings.

    Args:
        mode: 'cluster' (joint rotate/swap/translate around anchor_ref) or 'orientations' (fast 2/3-pad passive rotation + swap).
        refs: Optional subset of refs. dry_run: Preview without committing.
    """
    m = mode.strip().lower()
    if m == "cluster":
        return _placement.optimize_cluster_layout(
            refs=refs,
            anchor_ref=anchor_ref,
            allow_translate=allow_translate,
            move_test_points_to_perimeter=move_test_points_to_perimeter,
            max_shift_mm=max_shift_mm,
            dry_run=dry_run,
        )
    if m == "orientations":
        return _placement.optimize_orientations(refs=refs, dry_run=dry_run)
    return _json_err(f"Unknown optimize_placement mode '{mode}'. Use 'cluster' or 'orientations'.")


replicate_channel = _lean_wrap(
    _placement,
    "replicate_channel",
    """Clone relative layout (and optional routing) from source_refs onto repeated target_refs channels.

    Omit anchor_offset_mm to auto-stack cleanly inside Edge.Cuts.""",
)


# =============================================================================
# Cluster 2 — Board & Spatial Inspection (9 -> 4)
# =============================================================================


def get_board_summary(
    include_outline: bool = True,
    include_spatial_map: bool = False,
) -> str:
    """Return high-level board stats (counts, layers, nets) with optional Edge.Cuts outline and 2D occupancy grid.

    Args:
        include_outline: Append board Edge.Cuts bounding box and dimensions (default True).
        include_spatial_map: Append coarse ASCII/grid spatial occupancy map (default False).
    """
    summary = _parse_json_safe(_placement.get_board_summary())
    if not isinstance(summary, dict):
        summary = {"summary": summary}
    if include_outline:
        summary["outline"] = _parse_json_safe(_zones_and_3d.get_board_outline())
    if include_spatial_map:
        summary["spatial_map"] = _parse_json_safe(_spatial_and_vision.inspect_spatial_map())
    return json.dumps(summary, separators=(",", ":"))


def find_footprints(
    query: str = "",
    references: list[str] | None = None,
    selected_only: bool = False,
    include_pads: bool = False,
    limit: int = 60,
) -> str:
    """List or search footprints on the live board, or inspect the currently selected footprints.

    Args:
        query: Case-insensitive substring matching ref, value, or footprint name.
        references: Exact list of refs to fetch. selected_only: Return only KiCad-selected footprints.
    """
    if selected_only:
        return _placement.get_selected_footprints(include_pads=include_pads)
    return _placement.find_footprints(
        query=query,
        include_pads=include_pads,
        references=references,
        limit=limit,
    )


def inspect_context(
    references: list[str] | None = None,
    focus_ref: str | None = None,
    center_uv: list[float] | None = None,
    radius_mm: float = 18.0,
    include_pads: bool = False,
    include_zones: bool = False,
    limit: int = 40,
) -> str:
    """Single-call subcircuit bundle (pads, nets, DRC floors, nearby obstacles/zones/vias) or spatial region query.

    Args:
        references: Subcircuit refs — returns all pads, connected nets, and neighbors in 1 call (prefer over serial find_footprints).
        focus_ref: Single center ref for spatial region query. center_uv: Normalized [u, v] in 0..100.
    """
    if references:
        return _placement.inspect_subcircuit_context(references=references, margin_mm=radius_mm)
    return _spatial_and_vision.inspect_region(
        focus_ref=focus_ref or "",
        center_uv=center_uv,
        radius_mm=radius_mm,
        include_pads=include_pads,
        include_zones=include_zones,
        limit=limit,
    )


get_net_connections = _lean_wrap(
    _placement,
    "get_net_connections",
    """List connected pads and coordinates per net, filtered by net_query substring or footprint references.""",
)


# =============================================================================
# Cluster 3 — Verification (3 -> 1)
# =============================================================================


def run_verification(
    scope: str = "pcb",
    focus_refs: list[str] | None = None,
    focus_nets: list[str] | None = None,
    compact: bool = True,
    select_offending: bool = False,
) -> str:
    """Run live KiCad DRC and/or schematic ERC checks.

    Args:
        scope: 'pcb' (live DRC; scoped if focus_refs/focus_nets given), 'schematic' (ERC), or 'both' (DRC + ERC).
        compact: Return concise grouped violations (default True). select_offending: Highlight DRC items on canvas.
    """
    s = scope.strip().lower()
    if s == "pcb":
        if focus_refs or focus_nets:
            return _design_rules.verify_drc_and_erc(
                focus_refs=focus_refs,
                focus_nets=focus_nets,
                include_erc=False,
                compact=compact,
            )
        return _spatial_and_vision.run_live_drc(
            select_offending=select_offending,
            compact=compact,
        )
    if s == "schematic":
        return _schematic.run_schematic_erc()
    if s == "both":
        return _design_rules.verify_drc_and_erc(
            focus_refs=focus_refs,
            focus_nets=focus_nets,
            include_erc=True,
            compact=compact,
        )
    return _json_err(f"Unknown run_verification scope '{scope}'. Use 'pcb', 'schematic', or 'both'.")


# =============================================================================
# Cluster 4 — Design Rules & NetClasses (4 -> 2)
# =============================================================================


def get_design_rules(
    net_names: list[str] | None = None,
    include_net_classes: bool = True,
) -> str:
    """Read project DRC rules (.kicad_pro/.kicad_dru) and active net classes.

    Args:
        net_names: Optional list of nets to resolve effective width/clearance/via rules for.
        include_net_classes: Append live KiCad net classes table (default True).
    """
    rules = _parse_json_safe(_design_rules.get_project_design_rules(net_names=net_names))
    if not isinstance(rules, dict):
        rules = {"rules": rules}
    if include_net_classes:
        rules["live_net_classes"] = _parse_json_safe(_routing_and_rules.get_net_classes())
    return json.dumps(rules, separators=(",", ":"))


def set_net_classes(
    classes: list[dict[str, Any]] | None = None,
    name: str | None = None,
    track_width_mm: float | None = None,
    clearance_mm: float | None = None,
    via_diameter_mm: float | None = None,
    via_drill_mm: float | None = None,
    diff_pair_width_mm: float | None = None,
    diff_pair_gap_mm: float | None = None,
    diff_pair_via_gap_mm: float | None = None,
    net_patterns: list[str] | None = None,
) -> str:
    """Create or update one or many KiCad net classes (width, clearance, via, diff-pair, net_patterns).

    Pass `classes=[{name, track_width_mm, clearance_mm, net_patterns, ...}]` for batch updates,
    or `name` + rule fields directly for a single class.
    """
    if classes is not None:
        cls_list = [classes] if isinstance(classes, dict) else list(classes)
        return _routing_and_rules.set_net_classes(classes=cls_list)
    if name:
        return _routing_and_rules.set_net_class(
            name=name,
            track_width_mm=track_width_mm,
            clearance_mm=clearance_mm,
            via_diameter_mm=via_diameter_mm,
            via_drill_mm=via_drill_mm,
            diff_pair_width_mm=diff_pair_width_mm,
            diff_pair_gap_mm=diff_pair_gap_mm,
            diff_pair_via_gap_mm=diff_pair_via_gap_mm,
            net_patterns=net_patterns,
        )
    return _json_err("Provide `classes` (list of class dicts) or `name` (single net class).")


# =============================================================================
# Cluster 5 — Manual Routing & Track Edits (7 -> 3)
# =============================================================================


def route_manual(
    routes: list[dict[str, Any]] | None = None,
    vias: list[dict[str, Any]] | None = None,
    check_collisions: bool = True,
    refill_zones: bool = False,
) -> str:
    """Atomically add manual track polylines and/or vias with collision checking.

    Args:
        routes: List of {net_name, waypoints_mm: [[x,y],...], layer?, width_mm?}.
        vias: List of {net_name, positions_mm: [[x,y],...] | x_mm/y_mm, diameter_mm?, drill_mm?}.
    """
    if routes:
        return _routing_and_rules.route_segments_batch(
            routes=routes,
            vias=vias,
            check_collisions=check_collisions,
            refill_zones=refill_zones,
        )
    if vias:
        results: list[Any] = []
        for spec in vias:
            net_name = str(spec.get("net_name") or "")
            positions = spec.get("positions_mm")
            if not positions and "x_mm" in spec and "y_mm" in spec:
                positions = [[float(spec["x_mm"]), float(spec["y_mm"])]]
            res = _routing_and_rules.add_vias(
                net_name=net_name,
                positions_mm=positions or [],
                diameter_mm=float(spec.get("diameter_mm", 0.6)),
                drill_mm=float(spec.get("drill_mm", 0.3)),
                check_collisions=check_collisions,
            )
            if len(vias) == 1 and not refill_zones:
                return res
            results.append(_parse_json_safe(res))
        if refill_zones:
            _zones_and_3d.refill_zones()
        return json.dumps({"status": "ok", "via_batches": results}, separators=(",", ":"))
    return _json_err("Provide at least one entry in `routes` or `vias`.")


def edit_tracks(
    action: str = "push",
    net_name: str | None = None,
    layer: str | None = None,
    dx_mm: float = 0.0,
    dy_mm: float = 0.0,
    track_width_mm: float | None = None,
    via_diameter_mm: float | None = None,
    via_drill_mm: float | None = None,
    target_layer: str | None = None,
    item_ids: list[str] | None = None,
    selected_only: bool = False,
) -> str:
    """Modify existing tracks and vias in place.

    Args:
        action: 'push' (nudge by dx_mm/dy_mm), 'swap_layer' (move to target_layer with vias), or 'resize' (update width/via size).
        net_name: Target net filter. selected_only: Operate on KiCad selection.
    """
    a = action.strip().lower()
    if a == "push":
        return _routing_and_rules.push_tracks_and_vias(
            dx_mm=dx_mm,
            dy_mm=dy_mm,
            net_name=net_name or "",
            selected_only=selected_only,
            item_ids=item_ids,
        )
    if a == "swap_layer":
        return _pcb_advanced.swap_tracks_layer_with_vias(
            target_layer=target_layer or layer or "B.Cu",
            net_name=net_name or "",
            selected_only=selected_only,
            via_diameter_mm=via_diameter_mm if via_diameter_mm is not None else 0.6,
            via_drill_mm=via_drill_mm if via_drill_mm is not None else 0.3,
        )
    if a == "resize":
        return _routing_and_rules.resize_net_tracks_and_vias(
            net_name=net_name or "",
            selected_only=selected_only,
            track_width_mm=track_width_mm,
            via_diameter_mm=via_diameter_mm,
            via_drill_mm=via_drill_mm,
            layer=layer or "",
        )
    return _json_err(f"Unknown edit_tracks action '{action}'. Use 'push', 'swap_layer', or 'resize'.")


delete_tracks_and_vias = _lean_wrap(
    _routing_and_rules,
    "delete_tracks_and_vias",
    """Delete tracks and/or vias filtered by net_names, selected_only, layer, box_mm/box_uv, or item_ids.""",
)


# =============================================================================
# Cluster 6 — Autorouting & Unrouted Diagnostics (4 -> 2)
# =============================================================================


def inspect_unrouted(net_name: str = "", diagnose: bool = False) -> str:
    """List unrouted airwires or diagnose why a specific net failed to route.

    Args:
        net_name: Net to diagnose (non-empty triggers detailed obstacle/escape diagnosis).
        diagnose: Force detailed unrouted net diagnostics even without a specific net_name.
    """
    if diagnose or net_name.strip():
        return _autoroute.diagnose_unrouted_net(net_name=net_name)
    return _autoroute.get_unrouted_nets()


def autoroute(
    net_names: list[str] | None = None,
    diff_pairs: list[str] | None = None,
    layers: list[str] | None = None,
    track_width_mm: float | None = None,
    clearance_mm: float | None = None,
    via_size_mm: float | None = None,
    via_drill_mm: float | None = None,
    diff_pair_gap_mm: float | None = None,
    power_nets: list[str] | None = None,
    power_widths_mm: list[float] | None = None,
    emi_avoidance: bool = True,
    bundle_buses: bool = True,
    negotiate: bool = True,
    fast: bool = False,
    rip_existing: bool = False,
    respect_explicit_width: bool = False,
    allow_via_in_pad: bool = False,
    pad_subsets: dict[str, list[str]] | None = None,
    custom_soft_penalty_zones: list[dict[str, Any]] | None = None,
    layer_costs: list[float] | None = None,
    refill_zones: bool | None = None,
) -> str:
    """Run Rust A* autorouter for single-ended nets or coupled differential pairs (never pass GND pours).

    Pass `diff_pairs` (net patterns like ['*USB*']) for differential pairs, or `net_names` for standard nets.
    With `fast=True`, `refill_zones` defaults to False so intermediate waves skip redundant zone refills.
    """
    eff_refill = (not bool(fast)) if refill_zones is None else bool(refill_zones)
    if diff_pairs:
        kwargs: dict[str, Any] = {
            "net_patterns": diff_pairs,
            "layers": layers,
            "rip_existing": rip_existing,
            "emi_avoidance": emi_avoidance,
            "fast": fast,
            "refill_zones": eff_refill,
        }
        if track_width_mm is not None:
            kwargs["track_width_mm"] = track_width_mm
        if clearance_mm is not None:
            kwargs["clearance_mm"] = clearance_mm
        if via_size_mm is not None:
            kwargs["via_size_mm"] = via_size_mm
        if via_drill_mm is not None:
            kwargs["via_drill_mm"] = via_drill_mm
        if diff_pair_gap_mm is not None:
            kwargs["same_net_pad_clearance_mm"] = diff_pair_gap_mm
        return _autoroute.autoroute_diff_pairs(**kwargs)

    if not net_names:
        return _json_err("Provide `net_names` or `diff_pairs` to autoroute.")

    kwargs = {
        "net_names": net_names,
        "layers": layers,
        "rip_existing": rip_existing,
        "power_nets": power_nets,
        "power_widths_mm": power_widths_mm,
        "fast": fast,
        "emi_avoidance": emi_avoidance,
        "bundle_buses": bundle_buses,
        "respect_explicit_width": respect_explicit_width,
        "allow_via_in_pad": allow_via_in_pad,
        "layer_costs": layer_costs,
        "custom_soft_penalty_zones": custom_soft_penalty_zones,
        "pad_subsets": pad_subsets,
        "negotiate": negotiate,
        "refill_zones": eff_refill,
    }
    if track_width_mm is not None:
        kwargs["track_width_mm"] = track_width_mm
    if clearance_mm is not None:
        kwargs["clearance_mm"] = clearance_mm
    if via_size_mm is not None:
        kwargs["via_size_mm"] = via_size_mm
    if via_drill_mm is not None:
        kwargs["via_drill_mm"] = via_drill_mm
    return _autoroute.autoroute_nets(**kwargs)


# =============================================================================
# Cluster 7 — Measure & Trace Polish (5 -> 2)
# =============================================================================


def measure_nets(
    net_names: list[str] | None = None,
    diff_pairs: list[list[str]] | None = None,
    max_skew_mm: float = 0.5,
) -> str:
    """Measure routed copper trace lengths or check differential-pair length skew.

    Args:
        net_names: Nets to measure total copper length.
        diff_pairs: List of [positive_net, negative_net] pairs to check skew against max_skew_mm.
    """
    if diff_pairs:
        if len(diff_pairs) == 2 and isinstance(diff_pairs[0], str) and isinstance(diff_pairs[1], str):
            return _routing_and_rules.check_diff_pair_skew(
                positive_net=diff_pairs[0],
                negative_net=diff_pairs[1],
                max_skew_mm=max_skew_mm,
            )
        if len(diff_pairs) == 1 and isinstance(diff_pairs[0], (list, tuple)) and len(diff_pairs[0]) == 2:
            return _routing_and_rules.check_diff_pair_skew(
                positive_net=str(diff_pairs[0][0]),
                negative_net=str(diff_pairs[0][1]),
                max_skew_mm=max_skew_mm,
            )
        results = [
            _parse_json_safe(
                _routing_and_rules.check_diff_pair_skew(
                    positive_net=str(pair[0]),
                    negative_net=str(pair[1]),
                    max_skew_mm=max_skew_mm,
                )
            )
            for pair in diff_pairs
            if isinstance(pair, (list, tuple)) and len(pair) == 2
        ]
        return json.dumps({"status": "ok", "diff_pairs": results}, separators=(",", ":"))

    if not net_names:
        return _json_err("Provide `net_names` or `diff_pairs`.")
    return _routing_and_rules.measure_net_length(net_names=net_names)


def polish_traces(
    action: str = "simplify",
    net_names: list[str] | None = None,
    radius_mm: float = 0.5,
    refill_zones: bool = True,
) -> str:
    """Clean up routed traces via jog simplification, pad teardrops, or corner fillet rounding.

    Args:
        action: 'simplify' (remove jogs/short via hops), 'teardrops' (enable pad teardrops), or 'round' (arc fillets).
        net_names: Optional net filter. radius_mm: Fillet radius for action='round'.
    """
    a = action.strip().lower()
    if a == "simplify":
        return _spatial_solvers.simplify_traces(net_names=net_names, refill_zones=refill_zones)
    if a == "teardrops":
        return _routing_and_rules.apply_teardrops(enabled=True, selected_only=False, refill_zones=refill_zones)
    if a == "round":
        if not net_names:
            return _routing_and_rules.round_tracks(net_name="", selected_only=True, fillet_mm=radius_mm)
        if len(net_names) == 1:
            return _routing_and_rules.round_tracks(net_name=net_names[0], selected_only=False, fillet_mm=radius_mm)
        results = [
            _parse_json_safe(_routing_and_rules.round_tracks(net_name=n, selected_only=False, fillet_mm=radius_mm))
            for n in net_names
        ]
        return json.dumps({"status": "ok", "action": "round", "results": results}, separators=(",", ":"))
    return _json_err(f"Unknown polish_traces action '{action}'. Use 'simplify', 'teardrops', or 'round'.")


# =============================================================================
# Cluster 8 — Zones, Ground & Split Planes (8 -> 3)
# =============================================================================


def manage_zones(
    action: str = "list",
    net_name: str | None = None,
    layer: str | None = None,
    polygon_mm: list[list[float]] | None = None,
    clearance_mm: float = 0.25,
    keepout_tracks: bool = True,
    keepout_vias: bool = True,
    keepout_copper_pour: bool = True,
    zone_ids: list[str] | None = None,
) -> str:
    """Inspect, create, delete, or refill copper pour and keepout zones.

    Args:
        action: 'list', 'add_pour', 'add_keepout', 'delete', or 'refill'.
        polygon_mm: Optional [[x,y],...] vertices defining keepout bounding box. zone_ids: Zone name filters for delete.
    """
    a = action.strip().lower()
    if a == "list":
        return _zones_and_3d.get_zones(net_query=net_name or "", layer=layer or "")
    if a == "add_pour":
        return _zones_and_3d.add_copper_pour(
            net_name=net_name or "GND",
            layer=layer or "B.Cu",
            clearance_mm=clearance_mm,
        )
    if a == "add_keepout":
        bbox = _bbox_from_polygon(polygon_mm) if polygon_mm else None
        if bbox is None:
            return _json_err("action='add_keepout' requires `polygon_mm` with >= 2 [x, y] points.")
        x0, y0, x1, y1 = bbox
        return _zones_and_3d.add_keepout_zone(
            x_mm=(x0 + x1) / 2.0,
            y_mm=(y0 + y1) / 2.0,
            width_mm=max(0.1, x1 - x0),
            height_mm=max(0.1, y1 - y0),
            layers=layer or "all_copper",
            no_copper=keepout_copper_pour,
            no_vias=keepout_vias,
            no_tracks=keepout_tracks,
        )
    if a == "delete":
        if zone_ids and len(zone_ids) > 1:
            results = [
                _parse_json_safe(_zones_and_3d.delete_zones(name_query=zid, net_name=net_name or ""))
                for zid in zone_ids
            ]
            return json.dumps({"status": "ok", "action": "delete", "results": results}, separators=(",", ":"))
        return _zones_and_3d.delete_zones(
            name_query=zone_ids[0] if zone_ids else "",
            net_name=net_name or "",
        )
    if a == "refill":
        return _zones_and_3d.refill_zones()
    return _json_err(
        f"Unknown manage_zones action '{action}'. Use 'list', 'add_pour', 'add_keepout', 'delete', or 'refill'."
    )


def stitch_ground(
    mode: str = "fix_islands_and_thermals",
    net_names: list[str] | None = None,
    grid_mm: float = 5.0,
    via_diameter_mm: float = 0.6,
    via_drill_mm: float = 0.3,
    refill_zones: bool = True,
) -> str:
    """Repair isolated ground islands/starved thermals or lay down a regular GND stitching via grid.

    Args:
        mode: 'fix_islands_and_thermals' (smart island + pad thermal stitching) or 'grid' (uniform via array).
        net_names: Target pour nets (defaults to GND). grid_mm: Pitch for mode='grid'.
    """
    m = mode.strip().lower()
    if m == "fix_islands_and_thermals":
        return _zones_and_3d.fix_gnd_islands_and_thermals(
            net_names=net_names,
            via_diameter_mm=via_diameter_mm,
            via_drill_mm=via_drill_mm,
            refill_before=refill_zones,
        )
    if m == "grid":
        return _zones_and_3d.stitch_gnd_vias(
            net_name=net_names[0] if net_names else "GND",
            grid_pitch_mm=grid_mm,
            via_diameter_mm=via_diameter_mm,
            via_drill_mm=via_drill_mm,
            refill_zones=refill_zones,
        )
    return _json_err(f"Unknown stitch_ground mode '{mode}'. Use 'fix_islands_and_thermals' or 'grid'.")


split_power_plane = _lean_wrap(
    _split_plane,
    "split_power_plane",
    """Partition an internal power plane layer (e.g. In2.Cu) into non-overlapping Voronoi copper pour zones for multiple rail_nets.""",
)


# =============================================================================
# Cluster 9 — Unified Design Audit (8 -> 1)
# =============================================================================


def _optional_module(module_name: str) -> Any | None:
    try:
        return importlib.import_module(module_name)
    except Exception:
        return None


def run_design_audit(
    checks: list[str] | None = None,
    focus_refs: list[str] | None = None,
    max_decap_distance_mm: float = 5.0,
) -> str:
    """Run one or more read-only PCB/schematic engineering audits and return a merged report.

    Args:
        checks: Subset of ['placement','decoupling','power_rails','pullups_and_buses','bom_health',
            'routability','congestion','schematic_legibility','reference_planes'] or ['all']. Defaults to core PCB set.
        focus_refs: Optional refs for routability check. max_decap_distance_mm: Decoupling cap threshold.
    """
    dispatch: dict[str, Callable[[], str]] = {
        "placement": lambda: _placement_audit.audit_placement(),
        "decoupling": lambda: _design_review.audit_decoupling(max_distance_mm=max_decap_distance_mm),
        "power_rails": lambda: _design_review.audit_power_rails(),
        "pullups_and_buses": lambda: _design_review.audit_pullups_and_buses(),
        "bom_health": lambda: _design_review.audit_bom_health(),
        "routability": lambda: _placement_audit.check_local_routability(references=focus_refs),
        "congestion": lambda: _spatial_solvers.check_routing_congestion(),
        "schematic_legibility": lambda: _schematic_quality.check_schematic_legibility(),
    }

    si_mod = _optional_module("tools.stackup_and_si")
    if si_mod is not None and callable(getattr(si_mod, "audit_reference_planes", None)):
        dispatch["reference_planes"] = lambda: si_mod.audit_reference_planes()

    default_checks = ["placement", "decoupling", "power_rails", "pullups_and_buses", "routability", "congestion"]
    if "reference_planes" in dispatch:
        default_checks.append("reference_planes")

    if not checks:
        selected = default_checks
    elif any(str(c).strip().lower() == "all" for c in checks):
        selected = list(dispatch.keys())
    else:
        selected = [str(c).strip().lower() for c in checks]

    results: dict[str, Any] = {}
    unknown: list[str] = []
    for name in selected:
        fn = dispatch.get(name)
        if fn is None:
            unknown.append(name)
            continue
        try:
            results[name] = _parse_json_safe(fn())
        except Exception as exc:
            results[name] = {"status": "error", "error": str(exc)}

    payload: dict[str, Any] = {"status": "ok", "checks_run": list(results.keys()), "results": results}
    if unknown:
        payload["unknown_checks"] = unknown
    return json.dumps(payload, separators=(",", ":"))


# =============================================================================
# Cluster 10 — Micro-Clusters (25 -> 10)
# =============================================================================


def manage_silkscreen(
    action: str = "tidy",
    references: list[str] | None = None,
    visible: bool | None = None,
    x_mm: float | None = None,
    y_mm: float | None = None,
    rotation_deg: float | None = None,
) -> str:
    """Clean up board silkscreen labels, move a reference designator, or toggle value text visibility.

    Args:
        action: 'tidy' (auto-place & size refs), 'move_ref' (reposition references[0]), or 'set_values_visibility'.
        references: Target footprint refs. visible: Visibility flag (defaults False for set_values_visibility).
    """
    a = action.strip().lower()
    if a == "tidy":
        return _pcb_advanced.tidy_silkscreen(references=references)
    if a == "move_ref":
        if not references:
            return _json_err("action='move_ref' requires `references` with a target ref.")
        return _pcb_advanced.move_reference_text(
            reference=references[0],
            x_mm=x_mm,
            y_mm=y_mm,
            angle_deg=rotation_deg,
            visible=visible,
        )
    if a == "set_values_visibility":
        return _pcb_advanced.set_values_visibility(
            visible=bool(visible) if visible is not None else False,
            references=references,
        )
    return _json_err(
        f"Unknown manage_silkscreen action '{action}'. Use 'tidy', 'move_ref', or 'set_values_visibility'."
    )


def manage_3d_models(
    action: str = "list",
    reference: str | None = None,
    model_path: str | None = None,
    offset_mm: list[float] | None = None,
    rotation_deg: list[float] | None = None,
) -> str:
    """Inspect, find missing, or assign/adjust footprint 3D STEP/WRL models.

    Args:
        action: 'list' (inspect models), 'find_missing' (list footprints without 3D models), or 'set' (attach/adjust).
        reference: Ref filter ('list') or target footprint ('set'). model_path: STEP/WRL path.
    """
    a = action.strip().lower()
    if a == "list":
        return _zones_and_3d.inspect_3d_models(query=reference or "")
    if a == "find_missing":
        return _zones_and_3d.find_missing_3d_models()
    if a == "set":
        if not reference:
            return _json_err("action='set' requires `reference`.")
        return _zones_and_3d.set_3d_model(
            reference=reference,
            filename=model_path,
            offset_mm=offset_mm,
            rotation_deg=rotation_deg,
        )
    return _json_err(f"Unknown manage_3d_models action '{action}'. Use 'list', 'find_missing', or 'set'.")


def highlight_in_kicad(
    references: list[str] | None = None,
    net_names: list[str] | None = None,
    layer: str | None = None,
    width_mm: float | None = None,
) -> str:
    """Highlight/select footprints and/or tracks live on the KiCad PCB canvas (non-mutating).

    Args:
        references: Footprints to select. net_names: Nets whose tracks to select.
        layer: Optional copper layer filter. width_mm: Optional max track width filter in mm.
    """
    if not references and not net_names and not layer and width_mm is None:
        return _json_err("Provide `references`, `net_names`, `layer`, or `width_mm` to highlight.")

    fp_res = None
    if references:
        fp_res = _placement.select_footprints(references=references, clear_existing=True)
        if not net_names and not layer and width_mm is None:
            return fp_res

    track_results: list[Any] = []
    clear_first = fp_res is None
    if net_names:
        for idx, net in enumerate(net_names):
            res = _placement.select_tracks(
                net_query=net,
                layer=layer or "",
                max_width_mm=width_mm or 0.0,
                clear_existing=clear_first and idx == 0,
            )
            if fp_res is None and len(net_names) == 1:
                return res
            track_results.append(_parse_json_safe(res))
    elif layer or width_mm is not None:
        res = _placement.select_tracks(
            net_query="",
            layer=layer or "",
            max_width_mm=width_mm or 0.0,
            clear_existing=clear_first,
        )
        if fp_res is None:
            return res
        track_results.append(_parse_json_safe(res))

    payload: dict[str, Any] = {"status": "ok"}
    if fp_res is not None:
        payload["footprints"] = _parse_json_safe(fp_res)
    if track_results:
        payload["tracks"] = track_results
    return json.dumps(payload, separators=(",", ":"))


def edit_board_outline(
    action: str = "set_outline",
    polygon_mm: list[list[float]] | None = None,
    width_mm: float | None = None,
    height_mm: float | None = None,
) -> str:
    """Create/resize the Edge.Cuts board outline or add an interior cutout/slot.

    Args:
        action: 'set_outline' (rectangular board outline) or 'add_cutout' (interior Edge.Cuts cutout).
        polygon_mm: Corner points [[x,y],...] (or single center point for cutout). width_mm/height_mm: Dimensions in mm.
    """
    a = action.strip().lower()
    if a == "set_outline":
        origin_x: float | None = None
        origin_y: float | None = None
        w, h = width_mm, height_mm
        if polygon_mm:
            bbox = _bbox_from_polygon(polygon_mm)
            if bbox is not None:
                x0, y0, x1, y1 = bbox
                origin_x, origin_y = x0, y0
                if w is None:
                    w = x1 - x0
                if h is None:
                    h = y1 - y0
        if w is None or h is None:
            return _json_err("action='set_outline' requires `width_mm` & `height_mm` or `polygon_mm`.")
        return _zones_and_3d.set_board_outline(
            width_mm=float(w),
            height_mm=float(h),
            origin_x_mm=origin_x,
            origin_y_mm=origin_y,
        )

    if a == "add_cutout":
        if not polygon_mm:
            return _json_err("action='add_cutout' requires `polygon_mm` (center [[cx,cy]] or corner points).")
        bbox = _bbox_from_polygon(polygon_mm)
        if bbox is None:
            return _json_err("Invalid `polygon_mm` points for cutout.")
        x0, y0, x1, y1 = bbox
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        w = float(width_mm) if width_mm is not None else max(0.5, x1 - x0 if x1 > x0 else 5.0)
        h = float(height_mm) if height_mm is not None else max(0.5, y1 - y0 if y1 > y0 else 5.0)
        return _zones_and_3d.add_board_cutout(x_mm=cx, y_mm=cy, width_mm=w, height_mm=h)

    return _json_err(f"Unknown edit_board_outline action '{action}'. Use 'set_outline' or 'add_cutout'.")


def render_board(
    view: str = "2d",
    side: str = "front",
    focus_ref: str | None = None,
    box_mm: list[float] | None = None,
    show_airwires: bool = True,
    show_net_labels: bool = True,
    width_px: int = 1200,
) -> list[Any]:
    """Render a live 2D gridded PCB PNG (full board or zoomed viewport) or photorealistic 3D view.

    Args:
        view: '2d' (gridded copper/pads/airwires) or '3d' (kicad-cli raytraced render).
        side: 3D camera side ('front','back','top','bottom','left','right','iso'). focus_ref/box_mm: 2D zoom target.
    """
    v = view.strip().lower()
    if v == "3d":
        height_px = max(256, int(round(width_px * 0.75)))
        return _spatial_and_vision.render_3d_view(side=side, width=width_px, height=height_px)
    if v == "2d":
        return _spatial_and_vision.render_board_view(
            focus_ref=focus_ref or "",
            box_mm=box_mm,
            show_airwires=show_airwires,
            show_net_labels=show_net_labels,
            max_size=width_px,
        )
    return [_json_err(f"Unknown render_board view '{view}'. Use '2d' or '3d'.")]


def add_schematic_wires(
    wires: list[dict[str, Any]],
    sheet_name: str | None = None,
) -> str:
    """Add one or more wires (and optional net labels) to a KiCad schematic sheet in one atomic write.

    Args:
        wires: List of {x1_mm, y1_mm, x2_mm, y2_mm, label_name?, label_kind?}. sheet_name: Optional sub-sheet.
    """
    return _schematic_edit.add_schematic_wires_batch(wires=wires, sheet_name=sheet_name)


def board_plan(
    action: str = "analyze",
    plan_json: dict[str, Any] | None = None,
    phase_id: str | None = None,
    status: str | None = None,
    clear: bool = False,
) -> Any:
    """Whole-board floorplan workflow (Plan Mode safe: never modifies copper, footprints, or schematics).

    Args:
        action: 'analyze', 'save', 'get', 'update_phase', 'render' (2D mockup PNG), or 'overlay' (canvas preview).
        plan_json: Plan dict for 'save' ({zones, board_size_mm?, phases?, ...}). clear: Clear overlay if True.
    """
    a = action.strip().lower()
    if a == "analyze":
        return _planning.analyze_board_for_planning()
    if a == "save":
        spec = _parse_json_safe(plan_json) if isinstance(plan_json, str) else plan_json
        if not isinstance(spec, dict) or "zones" not in spec:
            return _json_err("action='save' requires `plan_json` dict containing `zones`.")
        allowed = {
            "zones",
            "board_size_mm",
            "origin_mm",
            "edge_assignments",
            "keepouts",
            "phases",
            "stackup",
            "assembly_side",
            "routing_rules",
            "notes",
        }
        kwargs = {k: v for k, v in spec.items() if k in allowed}
        return _planning.save_board_plan(**kwargs)
    if a == "get":
        return _planning.get_board_plan()
    if a == "update_phase":
        return _planning.update_plan_phase(phase_id=phase_id or "", status=status or "done")
    if a == "render":
        return _planning.render_floorplan_plan()
    if a == "overlay":
        return _planning.preview_floorplan_overlay(action="clear" if clear else "draw")
    return _json_err(
        f"Unknown board_plan action '{action}'. Use 'analyze', 'save', 'get', 'update_phase', 'render', or 'overlay'."
    )


def get_datasheet(
    reference: str = "",
    mode: str = "summary",
    url: str | None = None,
) -> str:
    """Fetch component datasheet pinout/layout guidance, MCU pin constraints, or sync all project datasheets.

    Args:
        reference: Component ref (e.g. 'U1'). mode: 'summary', 'mcu_constraints', or 'sync'.
        url: Optional direct PDF URL override for mode='summary'.
    """
    m = mode.strip().lower()
    if m == "summary":
        if not reference:
            return _json_err("mode='summary' requires `reference`.")
        return _datasheets.get_component_datasheet(reference=reference, datasheet_url=url or "")
    if m == "mcu_constraints":
        if not reference:
            return _json_err("mode='mcu_constraints' requires `reference`.")
        return _datasheets.get_mcu_pin_constraints(reference=reference)
    if m == "sync":
        return _datasheets.sync_project_datasheets(references=[reference] if reference else None)
    return _json_err(f"Unknown get_datasheet mode '{mode}'. Use 'summary', 'mcu_constraints', or 'sync'.")


def edit_footprints(
    action: str = "lock",
    references: list[str] | None = None,
    locked: bool = True,
) -> str:
    """Lock/unlock footprints or flip them between F.Cu and B.Cu.

    Args:
        action: 'lock' (set locked state) or 'flip' (toggle front/back copper side).
        references: Target footprint refs. locked: Desired lock state for action='lock'.
    """
    a = action.strip().lower()
    if not references:
        return _json_err("Provide `references` for edit_footprints.")
    if a == "lock":
        return _placement.lock_footprints(references=references, locked=locked)
    if a == "flip":
        return _pcb_advanced.flip_footprints(references=references)
    return _json_err(f"Unknown edit_footprints action '{action}'. Use 'lock' or 'flip'.")


def pin_swaps(
    action: str = "analyze",
    mcu_ref: str | None = None,
    swaps: list[dict[str, str]] | None = None,
    target_nets: list[str] | None = None,
    update_schematic: bool = True,
) -> str:
    """Analyze legal MCU/header pin swaps to untangle crossings, or apply swaps to PCB and schematic.

    Args:
        action: 'analyze' (read-only suggestion) or 'apply' (commit swaps).
        mcu_ref: Target MCU/header ref. swaps: List of {pin, new_net} dicts for 'apply'. target_nets: Scoped nets for 'analyze'.
    """
    a = action.strip().lower()
    if not mcu_ref:
        return _json_err("Provide `mcu_ref` for pin_swaps.")
    if a == "analyze":
        return _codesign.analyze_pin_swaps(reference=mcu_ref, target_nets=target_nets)
    if a == "apply":
        if not swaps:
            return _json_err("action='apply' requires `swaps` list.")
        return _codesign.apply_pin_swaps(
            reference=mcu_ref,
            pin_reassignments=swaps,
            update_schematic=update_schematic,
        )
    return _json_err(f"Unknown pin_swaps action '{action}'. Use 'analyze' or 'apply'.")


# =============================================================================
# Cluster 11 — Orthogonal Core Tools (kept direct with lean docstrings)
# =============================================================================

get_tracks_and_vias = _lean_wrap(
    _routing_and_rules,
    "get_tracks_and_vias",
    """Inspect tracks and vias filtered by net_query, layer, focus_ref, radius_mm, box_mm, or selected_only.""",
)
checkpoint_board = _lean_wrap(
    _snapshots,
    "checkpoint_board",
    """Save a named in-memory board checkpoint (footprints, tracks, vias) for fast diff or rollback.""",
)
diff_since_checkpoint = _lean_wrap(
    _snapshots,
    "diff_since_checkpoint",
    """Compare current live board state against a saved checkpoint label.""",
)
rollback_board = _lean_wrap(
    _snapshots,
    "rollback_board",
    """Restore live KiCad board footprints, tracks, and vias back to a saved checkpoint label.""",
)
fanout_ic = _lean_wrap(
    _pcb_advanced,
    "fanout_ic",
    """Generate clean escape stubs and fanout vias for one or more fine-pitch ICs (reference: str or list[str]).""",
)
tune_trace_length = _lean_wrap(
    _pcb_advanced,
    "tune_trace_length",
    """Insert DRC-checked serpentine meanders on net_name to add_length_mm or match target_length_mm.""",
)
export_jlcpcb_fab = _lean_wrap(
    _pcb_advanced,
    "export_jlcpcb_fab",
    """Export JLCPCB-ready Gerbers, Excellon drills, BOM CSV, and CPL centroid CSV to output_dir.""",
)
sync_firmware_pinout = _lean_wrap(
    _schematic_quality,
    "sync_firmware_pinout",
    """Extract MCU pinout from schematic/PCB and optionally write firmware pin definition header (write_files=True).""",
)
semantic_block_sync = _lean_wrap(
    _parametric_solver,
    "semantic_block_sync",
    """Inspect, register, or sync layout geometry across semantically identical circuit blocks.""",
)
solve_component_values = _lean_wrap(
    _parametric_solver,
    "solve_component_values",
    """Compute standard E-series resistor/capacitor values for a circuit topology (divider, rc_filter, buck_fb, etc.).""",
)
get_schematic_summary = _lean_wrap(
    _schematic,
    "get_schematic_summary",
    """Summarize project schematic sheets, symbol counts, and net connectivity.""",
)
inspect_schematic_part = _lean_wrap(
    _schematic,
    "inspect_schematic_part",
    """Inspect a schematic symbol's properties, pins, connected nets, and sheet location.""",
)
find_schematic_pcb_mismatches = _lean_wrap(
    _schematic,
    "find_schematic_pcb_mismatches",
    """Diff schematic symbols/values/nets against the live PCB to find missing parts or net mismatches.""",
)
update_schematic_symbol_property = _lean_wrap(
    _schematic,
    "update_schematic_symbol_property",
    """Update a property (Value, Footprint, MPN, etc.) on a schematic symbol.""",
)
duplicate_schematic_circuit = _lean_wrap(
    _schematic_edit,
    "duplicate_schematic_circuit",
    """Clone schematic symbols, wires, power symbols, and labels with optional net_rename_map and value_overrides.""",
)
move_schematic_circuit = _lean_wrap(
    _schematic_edit,
    "move_schematic_circuit",
    """Translate schematic symbols and attached wires/labels by (dx_mm, dy_mm).""",
)
delete_schematic_items = _lean_wrap(
    _schematic_edit,
    "delete_schematic_items",
    """Delete schematic symbols (and optionally their connected wires) by reference list.""",
)
add_schematic_symbol = _lean_wrap(
    _schematic_edit,
    "add_schematic_symbol",
    """Place a new schematic symbol cloned from template_ref at (x_mm, y_mm) with optional reference/value/footprint.""",
)
rename_schematic_net_labels = _lean_wrap(
    _schematic_edit,
    "rename_schematic_net_labels",
    """Rename matching schematic net labels from old_net to new_net (optionally scoped near_references).""",
)


# =============================================================================
# Optional Sprint C Hooks (auto-attached when sibling modules exist)
# =============================================================================

_OPTIONAL_HOOK_SPECS: list[tuple[str, str, str]] = [
    (
        "tools.stackup_and_si",
        "analyze_stackup_and_impedance",
        "Compute PCB layer stackup and single-ended/differential controlled-impedance widths.",
    ),
    (
        "tools.stackup_and_si",
        "audit_reference_planes",
        "Audit high-speed traces for split-plane crossings, missing ground return vias, and reference continuity.",
    ),
    (
        "tools.library_lookup",
        "search_kicad_libraries",
        "Search installed KiCad symbol and footprint libraries by keyword, package, or pin count.",
    ),
    (
        "tools.library_lookup",
        "inspect_library_symbol",
        "Inspect pins, properties, and default footprint of a KiCad library symbol.",
    ),
]


def _load_optional_tools() -> list[Callable]:
    loaded: list[Callable] = []
    for mod_name, fn_name, lean_doc in _OPTIONAL_HOOK_SPECS:
        mod = _optional_module(mod_name)
        if mod is not None and callable(getattr(mod, fn_name, None)):
            loaded.append(_lean_wrap(mod, fn_name, lean_doc))
    return loaded


_OPTIONAL_TOOLS: list[Callable] = _load_optional_tools()


# =============================================================================
# Consolidated Registry & Safety Sets
# =============================================================================

CONSOLIDATED_TOOLS: list[Callable] = [
    # Cluster 1 — Placement & Moves (4)
    move_footprints,
    place_parts,
    optimize_placement,
    replicate_channel,
    # Cluster 2 — Board & Spatial Inspection (4)
    get_board_summary,
    find_footprints,
    inspect_context,
    get_net_connections,
    # Cluster 3 — Verification (1)
    run_verification,
    # Cluster 4 — Design Rules & NetClasses (2)
    get_design_rules,
    set_net_classes,
    # Cluster 5 — Manual Routing & Track Edits (3)
    route_manual,
    edit_tracks,
    delete_tracks_and_vias,
    # Cluster 6 — Autorouting & Unrouted Diagnostics (2)
    inspect_unrouted,
    autoroute,
    # Cluster 7 — Measure & Trace Polish (2)
    measure_nets,
    polish_traces,
    # Cluster 8 — Zones, Ground & Split Planes (3)
    manage_zones,
    stitch_ground,
    split_power_plane,
    # Cluster 9 — Unified Design Audit (1)
    run_design_audit,
    # Cluster 10 — Micro-Clusters (10)
    manage_silkscreen,
    manage_3d_models,
    highlight_in_kicad,
    edit_board_outline,
    render_board,
    add_schematic_wires,
    board_plan,
    get_datasheet,
    edit_footprints,
    pin_swaps,
    # Cluster 11 — Orthogonal Core Tools (19)
    get_tracks_and_vias,
    checkpoint_board,
    diff_since_checkpoint,
    rollback_board,
    fanout_ic,
    tune_trace_length,
    export_jlcpcb_fab,
    sync_firmware_pinout,
    semantic_block_sync,
    solve_component_values,
    get_schematic_summary,
    inspect_schematic_part,
    find_schematic_pcb_mismatches,
    update_schematic_symbol_property,
    duplicate_schematic_circuit,
    move_schematic_circuit,
    delete_schematic_items,
    add_schematic_symbol,
    rename_schematic_net_labels,
    # Optional Sprint C hooks (0–4)
    *_OPTIONAL_TOOLS,
]

CONSOLIDATED_MUTATING_SCHEMATIC_TOOLS: set[str] = {
    "add_schematic_wires",
    "pin_swaps",
    "update_schematic_symbol_property",
    "duplicate_schematic_circuit",
    "move_schematic_circuit",
    "delete_schematic_items",
    "add_schematic_symbol",
    "rename_schematic_net_labels",
}

CONSOLIDATED_MUTATING_TOOLS: set[str] = {
    # Cluster 1
    "move_footprints",
    "place_parts",
    "optimize_placement",
    "replicate_channel",
    # Cluster 4
    "set_net_classes",
    # Cluster 5
    "route_manual",
    "edit_tracks",
    "delete_tracks_and_vias",
    # Cluster 6
    "autoroute",
    # Cluster 7
    "polish_traces",
    # Cluster 8
    "manage_zones",
    "stitch_ground",
    "split_power_plane",
    # Cluster 10
    "manage_silkscreen",
    "manage_3d_models",
    "edit_board_outline",
    "edit_footprints",
    # Cluster 11 (PCB)
    "rollback_board",
    "fanout_ic",
    "tune_trace_length",
    "semantic_block_sync",
    # Schematic-mutating tools
    *CONSOLIDATED_MUTATING_SCHEMATIC_TOOLS,
}

CONSOLIDATED_PLANNING_SAFE_TOOLS: set[str] = {
    # Cluster 2
    "get_board_summary",
    "find_footprints",
    "inspect_context",
    "get_net_connections",
    # Cluster 3
    "run_verification",
    # Cluster 4
    "get_design_rules",
    # Cluster 6
    "inspect_unrouted",
    # Cluster 7
    "measure_nets",
    # Cluster 9
    "run_design_audit",
    # Cluster 10
    "highlight_in_kicad",
    "render_board",
    "board_plan",
    "get_datasheet",
    # Cluster 11 (read-only / non-mutating)
    "get_tracks_and_vias",
    "checkpoint_board",
    "diff_since_checkpoint",
    "export_jlcpcb_fab",
    "sync_firmware_pinout",
    "solve_component_values",
    "get_schematic_summary",
    "inspect_schematic_part",
    "find_schematic_pcb_mismatches",
    # Optional Sprint C read-only hooks
    *{fn.__name__ for fn in _OPTIONAL_TOOLS},
}

__all__ = [
    "CONSOLIDATED_TOOLS",
    "CONSOLIDATED_MUTATING_TOOLS",
    "CONSOLIDATED_MUTATING_SCHEMATIC_TOOLS",
    "CONSOLIDATED_PLANNING_SAFE_TOOLS",
]
