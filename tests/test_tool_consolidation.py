"""Tests for Sprint C: Consolidated MCP Tool Surface (~51–55 orthogonal tools)."""

from __future__ import annotations

import asyncio
import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mcp_server
from tools import consolidated as ct
from tools.consolidated import (
    CONSOLIDATED_MUTATING_SCHEMATIC_TOOLS,
    CONSOLIDATED_MUTATING_TOOLS,
    CONSOLIDATED_PLANNING_SAFE_TOOLS,
    CONSOLIDATED_TOOLS,
)

BASELINE_LIST_TOOLS_CHARS = 135_103


def _new_temp_mcp():
    try:
        from mcp.server.mcpserver import MCPServer as _S
    except ImportError:
        from mcp.server.fastmcp import FastMCP as _S
    return _S("kicad-pilot-consolidated-test")


# ---------------------------------------------------------------------------
# 1. Count, Schema Size, Hygiene & Docstring Discipline
# ---------------------------------------------------------------------------


def test_consolidated_tool_count_and_uniqueness() -> None:
    assert 45 <= len(CONSOLIDATED_TOOLS) <= 58, f"Expected 45..58 tools, got {len(CONSOLIDATED_TOOLS)}"
    names = [fn.__name__ for fn in CONSOLIDATED_TOOLS]
    assert len(names) == len(set(names)), "Duplicate tool names in CONSOLIDATED_TOOLS"


def test_consolidated_schema_size_and_hygiene() -> None:
    srv = _new_temp_mcp()
    for fn in CONSOLIDATED_TOOLS:
        try:
            srv.tool(structured_output=False)(fn)
        except TypeError:
            srv.tool()(fn)

    mcp_server._slim_registered_tools(srv)
    tools = asyncio.run(srv.list_tools())
    assert len(tools) == len(CONSOLIDATED_TOOLS)

    dumped = [t.model_dump(by_alias=True, exclude_none=True) for t in tools]
    serialized = json.dumps(dumped)
    reduction_pct = (1.0 - len(serialized) / BASELINE_LIST_TOOLS_CHARS) * 100.0

    assert len(serialized) <= 60_000, f"Schema too large: {len(serialized)} chars (> 60,000)"
    assert reduction_pct > 55.0, f"Expected >55% reduction vs 135,103 baseline, got {reduction_pct:.1f}%"

    # Verify zero outputSchema, zero redundant title metadata, zero anyOf null wrappers
    output_schemas: list[str] = []
    redundant_titles: list[str] = []
    null_anyofs: list[str] = []

    def _walk(node, path: str) -> None:
        if isinstance(node, dict):
            if "title" in node and isinstance(node["title"], str):
                redundant_titles.append(path)
            any_of = node.get("anyOf")
            if isinstance(any_of, list) and {"type": "null"} in any_of:
                null_anyofs.append(path)
            for k, v in node.items():
                if k == "properties" and isinstance(v, dict):
                    for pk, pv in v.items():
                        _walk(pv, f"{path}.properties.{pk}")
                else:
                    _walk(v, f"{path}.{k}")
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                _walk(item, f"{path}[{idx}]")

    for td in dumped:
        if "outputSchema" in td:
            output_schemas.append(td["name"])
        _walk(td.get("inputSchema", {}), td["name"])

    assert output_schemas == []
    assert redundant_titles == []
    assert null_anyofs == []


def test_consolidated_docstrings_are_lean() -> None:
    oversized = [
        (fn.__name__, len(inspect.cleandoc(fn.__doc__ or "")))
        for fn in CONSOLIDATED_TOOLS
        if len(inspect.cleandoc(fn.__doc__ or "")) > 450
    ]
    assert oversized == [], f"Consolidated docstrings exceed 450 chars: {oversized}"


# ---------------------------------------------------------------------------
# 2. Mutating vs Planning-Safe Disjoint Partition
# ---------------------------------------------------------------------------


def test_mutating_and_planning_safe_sets_disjoint_and_complete() -> None:
    tool_names = {fn.__name__ for fn in CONSOLIDATED_TOOLS}

    overlap = CONSOLIDATED_MUTATING_TOOLS & CONSOLIDATED_PLANNING_SAFE_TOOLS
    assert overlap == set(), f"Tools in BOTH mutating and planning-safe sets: {overlap}"

    covered = CONSOLIDATED_MUTATING_TOOLS | CONSOLIDATED_PLANNING_SAFE_TOOLS
    missing = tool_names - covered
    extra = covered - tool_names
    assert missing == set(), f"Unclassified tools in CONSOLIDATED_TOOLS: {missing}"
    assert extra == set(), f"Unknown tool names in safety sets: {extra}"
    assert CONSOLIDATED_MUTATING_SCHEMATIC_TOOLS <= CONSOLIDATED_MUTATING_TOOLS

    # Spot-check critical Plan Mode invariants
    for must_be_safe in (
        "board_plan",
        "checkpoint_board",
        "diff_since_checkpoint",
        "highlight_in_kicad",
        "render_board",
        "get_board_summary",
        "run_verification",
        "run_design_audit",
        "get_datasheet",
    ):
        assert must_be_safe in CONSOLIDATED_PLANNING_SAFE_TOOLS

    for must_be_mutating in (
        "move_footprints",
        "place_parts",
        "optimize_placement",
        "set_net_classes",
        "route_manual",
        "edit_tracks",
        "delete_tracks_and_vias",
        "autoroute",
        "polish_traces",
        "manage_zones",
        "stitch_ground",
        "split_power_plane",
        "manage_silkscreen",
        "manage_3d_models",
        "edit_board_outline",
        "add_schematic_wires",
        "edit_footprints",
        "pin_swaps",
        "rollback_board",
    ):
        assert must_be_mutating in CONSOLIDATED_MUTATING_TOOLS


# ---------------------------------------------------------------------------
# 3. Mock-Dispatch Unit Tests for Every Consolidated Router
# ---------------------------------------------------------------------------


def test_dispatch_move_footprints() -> None:
    with mock.patch("tools.placement.move_footprints", return_value='{"ok":"raw"}') as m_raw:
        out = ct.move_footprints(moves=[{"reference": "R1", "x_mm": 10, "y_mm": 20}], mode="raw")
        assert out == '{"ok":"raw"}'
        m_raw.assert_called_once_with(moves=[{"reference": "R1", "x_mm": 10, "y_mm": 20}])

    with mock.patch("tools.placement.move_with_connected_tracks", return_value='{"ok":"rb"}') as m_rb:
        out = ct.move_footprints(references=["R2"], dx_mm=1.5, dy_mm=-2.0, mode="rubberband")
        assert out == '{"ok":"rb"}'
        m_rb.assert_called_once_with(reference="R2", dx_mm=1.5, dy_mm=-2.0, x_mm=None, y_mm=None)

    with mock.patch("tools.autoroute.move_group_and_reroute", return_value='{"ok":"rr"}') as m_rr:
        out = ct.move_footprints(
            references=["U1", "C1"], dx_mm=3.0, dy_mm=4.0, mode="reroute", auto_nudge=False, refill_zones=False, dry_run=True
        )
        assert out == '{"ok":"rr"}'
        m_rr.assert_called_once_with(
            references=["U1", "C1"], dx_mm=3.0, dy_mm=4.0, auto_nudge=False, refill_zones=False, dry_run=True
        )

    assert json.loads(ct.move_footprints(mode="invalid"))["status"] == "error"


def test_dispatch_place_parts() -> None:
    with mock.patch("tools.placement.place_offboard_parts", return_value='{"m":"off"}') as m:
        assert ct.place_parts(mode="offboard", references=["R1"], region_box_mm=[0, 0, 50, 50], route_after=True) == '{"m":"off"}'
        m.assert_called_once_with(references=["R1"], region_box_mm=[0, 0, 50, 50], route_after=True, refill_zones=True)

    with mock.patch("tools.placement.place_near_pin", return_value='{"m":"pin"}') as m:
        assert ct.place_parts(mode="near_pin", references=["C1"], anchor_ref="U1", target_pin="VDD", distance_mm=1.0, alignment="left") == '{"m":"pin"}'
        m.assert_called_once_with(target_ref="C1", anchor_ref="U1", pin_or_net="VDD", gap_mm=1.0, side="left")

    with mock.patch("tools.placement.snap_components_near", return_value='{"m":"snap"}') as m:
        assert ct.place_parts(mode="snap_near", references=["C1", "C2"], anchor_ref="U1", distance_mm=2.0, alignment="top") == '{"m":"snap"}'
        m.assert_called_once_with(anchor_ref="U1", target_refs=["C1", "C2"], offset_mm=2.0, side="top")

    with mock.patch("tools.spatial_solvers.pack_cluster", return_value='{"m":"pack"}') as m:
        assert ct.place_parts(mode="pack_cluster", references=["R1", "C1"], anchor_ref="U1", distance_mm=0.8) == '{"m":"pack"}'
        m.assert_called_once_with(anchor_ref="U1", target_refs=["R1", "C1"], gap_mm=0.8)

    with mock.patch("tools.placement.align_and_distribute", return_value='{"m":"align"}') as m:
        assert ct.place_parts(mode="align", references=["R1", "R2"], axis="vertical", spacing_mm=3.0) == '{"m":"align"}'
        m.assert_called_once_with(references=["R1", "R2"], axis="vertical", spacing_mm=3.0)

    with mock.patch("tools.placement.place_test_points", return_value='{"m":"tp"}') as m:
        assert ct.place_parts(mode="test_points", references=["TP1"], distance_mm=4.0, spacing_mm=1.5) == '{"m":"tp"}'
        m.assert_called_once_with(refs=["TP1"], max_stub_mm=4.0, min_clearance_mm=1.5)


def test_dispatch_optimize_placement() -> None:
    with mock.patch("tools.placement.optimize_cluster_layout", return_value='{"opt":"cluster"}') as m:
        assert ct.optimize_placement(mode="cluster", refs=["R1", "C1"], anchor_ref="U1", dry_run=True) == '{"opt":"cluster"}'
        m.assert_called_once_with(
            refs=["R1", "C1"],
            anchor_ref="U1",
            allow_translate=True,
            move_test_points_to_perimeter=True,
            max_shift_mm=4.0,
            dry_run=True,
        )

    with mock.patch("tools.placement.optimize_orientations", return_value='{"opt":"orient"}') as m:
        assert ct.optimize_placement(mode="orientations", refs=["R1"], dry_run=True) == '{"opt":"orient"}'
        m.assert_called_once_with(refs=["R1"], dry_run=True)


def test_dispatch_board_and_spatial_inspection() -> None:
    with (
        mock.patch("tools.placement.get_board_summary", return_value='{"footprints":12}') as m_sum,
        mock.patch("tools.zones_and_3d.get_board_outline", return_value='{"width_mm":100}') as m_out,
        mock.patch("tools.spatial_and_vision.inspect_spatial_map", return_value='{"grid":"..."}') as m_map,
    ):
        res = json.loads(ct.get_board_summary(include_outline=True, include_spatial_map=True))
        assert res["footprints"] == 12
        assert res["outline"]["width_mm"] == 100
        assert res["spatial_map"]["grid"] == "..."
        m_sum.assert_called_once()
        m_out.assert_called_once()
        m_map.assert_called_once()

    with mock.patch("tools.placement.get_selected_footprints", return_value='{"sel":1}') as m_sel:
        assert ct.find_footprints(selected_only=True, include_pads=True) == '{"sel":1}'
        m_sel.assert_called_once_with(include_pads=True)

    with mock.patch("tools.placement.find_footprints", return_value='{"found":2}') as m_find:
        assert ct.find_footprints(query="ESP32", limit=10) == '{"found":2}'
        m_find.assert_called_once_with(query="ESP32", include_pads=False, references=None, limit=10)

    with mock.patch("tools.placement.inspect_subcircuit_context", return_value='{"sub":1}') as m_sub:
        assert ct.inspect_context(references=["U1", "C1"], radius_mm=10.0) == '{"sub":1}'
        m_sub.assert_called_once_with(references=["U1", "C1"], margin_mm=10.0)

    with mock.patch("tools.spatial_and_vision.inspect_region", return_value='{"reg":1}') as m_reg:
        assert ct.inspect_context(focus_ref="U1", radius_mm=12.0, include_pads=True) == '{"reg":1}'
        m_reg.assert_called_once_with(
            focus_ref="U1", center_uv=None, radius_mm=12.0, include_pads=True, include_zones=False, limit=40
        )


def test_dispatch_run_verification() -> None:
    with mock.patch("tools.spatial_and_vision.run_live_drc", return_value='{"drc":0}') as m:
        assert ct.run_verification(scope="pcb", select_offending=True, compact=False) == '{"drc":0}'
        m.assert_called_once_with(select_offending=True, compact=False)

    with mock.patch("tools.design_rules.verify_drc_and_erc", return_value='{"scoped":0}') as m:
        assert ct.run_verification(scope="pcb", focus_refs=["U1"], compact=True) == '{"scoped":0}'
        m.assert_called_once_with(focus_refs=["U1"], focus_nets=None, include_erc=False, compact=True)

    with mock.patch("tools.schematic.run_schematic_erc", return_value='{"erc":0}') as m:
        assert ct.run_verification(scope="schematic") == '{"erc":0}'
        m.assert_called_once()

    with mock.patch("tools.design_rules.verify_drc_and_erc", return_value='{"both":0}') as m:
        assert ct.run_verification(scope="both", focus_nets=["GND"]) == '{"both":0}'
        m.assert_called_once_with(focus_refs=None, focus_nets=["GND"], include_erc=True, compact=True)


def test_dispatch_design_rules_and_net_classes() -> None:
    with (
        mock.patch("tools.design_rules.get_project_design_rules", return_value='{"min_clearance_mm":0.2}') as m_r,
        mock.patch("tools.routing_and_rules.get_net_classes", return_value='{"classes":["Default"]}') as m_nc,
    ):
        out = json.loads(ct.get_design_rules(net_names=["3V3"], include_net_classes=True))
        assert out["min_clearance_mm"] == 0.2
        assert out["live_net_classes"]["classes"] == ["Default"]
        m_r.assert_called_once_with(net_names=["3V3"])
        m_nc.assert_called_once()

    with mock.patch("tools.routing_and_rules.set_net_classes", return_value='{"batch":2}') as m_b:
        assert ct.set_net_classes(classes=[{"name": "Power", "track_width_mm": 0.8}]) == '{"batch":2}'
        m_b.assert_called_once_with(classes=[{"name": "Power", "track_width_mm": 0.8}])

    with mock.patch("tools.routing_and_rules.set_net_class", return_value='{"single":1}') as m_s:
        assert ct.set_net_classes(name="Power", track_width_mm=0.8, net_patterns=["+12V"]) == '{"single":1}'
        m_s.assert_called_once()


def test_dispatch_route_manual_and_edit_tracks() -> None:
    routes = [{"net_name": "SDA", "waypoints_mm": [[0, 0], [10, 0]]}]
    vias = [{"net_name": "GND", "positions_mm": [[5, 5]]}]

    with mock.patch("tools.routing_and_rules.route_segments_batch", return_value='{"batch":1}') as m:
        assert ct.route_manual(routes=routes, vias=vias, check_collisions=True, refill_zones=True) == '{"batch":1}'
        m.assert_called_once_with(routes=routes, vias=vias, check_collisions=True, refill_zones=True)

    with mock.patch("tools.routing_and_rules.add_vias", return_value='{"vias":1}') as m:
        assert ct.route_manual(vias=vias, check_collisions=False) == '{"vias":1}'
        m.assert_called_once_with(
            net_name="GND", positions_mm=[[5, 5]], diameter_mm=0.6, drill_mm=0.3, check_collisions=False
        )

    with mock.patch("tools.routing_and_rules.push_tracks_and_vias", return_value='{"pushed":1}') as m:
        assert ct.edit_tracks(action="push", net_name="SDA", dx_mm=0.5, dy_mm=-0.5, selected_only=True) == '{"pushed":1}'
        m.assert_called_once_with(dx_mm=0.5, dy_mm=-0.5, net_name="SDA", selected_only=True, item_ids=None)

    with mock.patch("tools.pcb_advanced.swap_tracks_layer_with_vias", return_value='{"swapped":1}') as m:
        assert ct.edit_tracks(action="swap_layer", net_name="SDA", target_layer="B.Cu") == '{"swapped":1}'
        m.assert_called_once_with(
            target_layer="B.Cu", net_name="SDA", selected_only=False, via_diameter_mm=0.6, via_drill_mm=0.3
        )

    with mock.patch("tools.routing_and_rules.resize_net_tracks_and_vias", return_value='{"resized":1}') as m:
        assert ct.edit_tracks(action="resize", net_name="3V3", track_width_mm=0.5, layer="F.Cu") == '{"resized":1}'
        m.assert_called_once_with(
            net_name="3V3",
            selected_only=False,
            track_width_mm=0.5,
            via_diameter_mm=None,
            via_drill_mm=None,
            layer="F.Cu",
        )


def test_dispatch_inspect_unrouted_and_autoroute() -> None:
    with mock.patch("tools.autoroute.get_unrouted_nets", return_value='{"unrouted":3}') as m:
        assert ct.inspect_unrouted() == '{"unrouted":3}'
        m.assert_called_once()

    with mock.patch("tools.autoroute.diagnose_unrouted_net", return_value='{"diag":"ok"}') as m:
        assert ct.inspect_unrouted(net_name="SPI_CLK") == '{"diag":"ok"}'
        m.assert_called_once_with(net_name="SPI_CLK")

    with mock.patch("tools.autoroute.autoroute_nets", return_value='{"routed":2}') as m:
        assert ct.autoroute(net_names=["SDA", "SCL"], track_width_mm=0.25, fast=True) == '{"routed":2}'
        m.assert_called_once()
        assert m.call_args.kwargs["net_names"] == ["SDA", "SCL"]
        assert m.call_args.kwargs["track_width_mm"] == 0.25
        assert m.call_args.kwargs["fast"] is True

    with mock.patch("tools.autoroute.autoroute_diff_pairs", return_value='{"diff":1}') as m:
        assert ct.autoroute(diff_pairs=["*USB*"], track_width_mm=0.2, refill_zones=False) == '{"diff":1}'
        m.assert_called_once()
        assert m.call_args.kwargs["net_patterns"] == ["*USB*"]
        assert m.call_args.kwargs["refill_zones"] is False


def test_dispatch_measure_nets_and_polish_traces() -> None:
    with mock.patch("tools.routing_and_rules.measure_net_length", return_value='{"len":12.3}') as m:
        assert ct.measure_nets(net_names=["CLK"]) == '{"len":12.3}'
        m.assert_called_once_with(net_names=["CLK"])

    with mock.patch("tools.routing_and_rules.check_diff_pair_skew", return_value='{"skew":0.1}') as m:
        assert ct.measure_nets(diff_pairs=[["USB_P", "USB_N"]], max_skew_mm=0.3) == '{"skew":0.1}'
        m.assert_called_once_with(positive_net="USB_P", negative_net="USB_N", max_skew_mm=0.3)

    with mock.patch("tools.spatial_solvers.simplify_traces", return_value='{"simp":1}') as m:
        assert ct.polish_traces(action="simplify", net_names=["SDA"]) == '{"simp":1}'
        m.assert_called_once_with(net_names=["SDA"], refill_zones=True)

    with mock.patch("tools.routing_and_rules.apply_teardrops", return_value='{"td":1}') as m:
        assert ct.polish_traces(action="teardrops", refill_zones=False) == '{"td":1}'
        m.assert_called_once_with(enabled=True, selected_only=False, refill_zones=False)

    with mock.patch("tools.routing_and_rules.round_tracks", return_value='{"rnd":1}') as m:
        assert ct.polish_traces(action="round", net_names=["SDA"], radius_mm=0.4) == '{"rnd":1}'
        m.assert_called_once_with(net_name="SDA", selected_only=False, fillet_mm=0.4)


def test_dispatch_manage_zones_and_stitch_ground() -> None:
    with mock.patch("tools.zones_and_3d.get_zones", return_value='{"zones":[]}') as m:
        assert ct.manage_zones(action="list", net_name="GND", layer="B.Cu") == '{"zones":[]}'
        m.assert_called_once_with(net_query="GND", layer="B.Cu")

    with mock.patch("tools.zones_and_3d.add_copper_pour", return_value='{"pour":1}') as m:
        assert ct.manage_zones(action="add_pour", net_name="GND", layer="B.Cu", clearance_mm=0.3) == '{"pour":1}'
        m.assert_called_once_with(net_name="GND", layer="B.Cu", clearance_mm=0.3)

    with mock.patch("tools.zones_and_3d.add_keepout_zone", return_value='{"ko":1}') as m:
        assert (
            ct.manage_zones(
                action="add_keepout",
                polygon_mm=[[10, 10], [20, 30]],
                layer="front",
                keepout_tracks=True,
                keepout_vias=False,
                keepout_copper_pour=True,
            )
            == '{"ko":1}'
        )
        m.assert_called_once_with(
            x_mm=15.0, y_mm=20.0, width_mm=10.0, height_mm=20.0, layers="front", no_copper=True, no_vias=False, no_tracks=True
        )

    with mock.patch("tools.zones_and_3d.delete_zones", return_value='{"del":1}') as m:
        assert ct.manage_zones(action="delete", zone_ids=["Pour_GND"], net_name="GND") == '{"del":1}'
        m.assert_called_once_with(name_query="Pour_GND", net_name="GND")

    with mock.patch("tools.zones_and_3d.refill_zones", return_value='{"refill":1}') as m:
        assert ct.manage_zones(action="refill") == '{"refill":1}'
        m.assert_called_once()

    with mock.patch("tools.zones_and_3d.fix_gnd_islands_and_thermals", return_value='{"fixed":2}') as m:
        assert ct.stitch_ground(mode="fix_islands_and_thermals", net_names=["GND"]) == '{"fixed":2}'
        m.assert_called_once_with(net_names=["GND"], via_diameter_mm=0.6, via_drill_mm=0.3, refill_before=True)

    with mock.patch("tools.zones_and_3d.stitch_gnd_vias", return_value='{"stitched":20}') as m:
        assert ct.stitch_ground(mode="grid", net_names=["GND"], grid_mm=4.0) == '{"stitched":20}'
        m.assert_called_once_with(
            net_name="GND", grid_pitch_mm=4.0, via_diameter_mm=0.6, via_drill_mm=0.3, refill_zones=True
        )


def test_dispatch_run_design_audit_and_optional_si_hook() -> None:
    fake_si = SimpleNamespace(audit_reference_planes=mock.Mock(return_value='{"splits":0}'))
    with (
        mock.patch("tools.placement_audit.audit_placement", return_value='{"issues":0}') as m_p,
        mock.patch("tools.design_review.audit_decoupling", return_value='{"caps_ok":5}') as m_d,
        mock.patch("tools.placement_audit.check_local_routability", return_value='{"ok":true}') as m_r,
        mock.patch("tools.consolidated._optional_module", return_value=fake_si),
    ):
        res = json.loads(
            ct.run_design_audit(
                checks=["placement", "decoupling", "routability", "reference_planes"],
                focus_refs=["U1"],
                max_decap_distance_mm=4.0,
            )
        )
        assert res["status"] == "ok"
        assert set(res["checks_run"]) == {"placement", "decoupling", "routability", "reference_planes"}
        assert res["results"]["decoupling"]["caps_ok"] == 5
        assert res["results"]["reference_planes"]["splits"] == 0
        m_p.assert_called_once()
        m_d.assert_called_once_with(max_distance_mm=4.0)
        m_r.assert_called_once_with(references=["U1"])
        fake_si.audit_reference_planes.assert_called_once()


def test_dispatch_micro_clusters() -> None:
    # manage_silkscreen
    with mock.patch("tools.pcb_advanced.tidy_silkscreen", return_value='{"tidy":1}') as m:
        assert ct.manage_silkscreen(action="tidy", references=["R1"]) == '{"tidy":1}'
        m.assert_called_once_with(references=["R1"])
    with mock.patch("tools.pcb_advanced.move_reference_text", return_value='{"moved":1}') as m:
        assert ct.manage_silkscreen(action="move_ref", references=["R1"], x_mm=10.0, y_mm=20.0, rotation_deg=90.0) == '{"moved":1}'
        m.assert_called_once_with(reference="R1", x_mm=10.0, y_mm=20.0, angle_deg=90.0, visible=None)
    with mock.patch("tools.pcb_advanced.set_values_visibility", return_value='{"vis":1}') as m:
        assert ct.manage_silkscreen(action="set_values_visibility", visible=False) == '{"vis":1}'
        m.assert_called_once_with(visible=False, references=None)

    # manage_3d_models
    with mock.patch("tools.zones_and_3d.inspect_3d_models", return_value='{"m":1}') as m:
        assert ct.manage_3d_models(action="list", reference="U1") == '{"m":1}'
        m.assert_called_once_with(query="U1")
    with mock.patch("tools.zones_and_3d.find_missing_3d_models", return_value='{"miss":0}') as m:
        assert ct.manage_3d_models(action="find_missing") == '{"miss":0}'
        m.assert_called_once()
    with mock.patch("tools.zones_and_3d.set_3d_model", return_value='{"set":1}') as m:
        assert ct.manage_3d_models(action="set", reference="U1", model_path="a.step", offset_mm=[0, 0, 1]) == '{"set":1}'
        m.assert_called_once_with(reference="U1", filename="a.step", offset_mm=[0, 0, 1], rotation_deg=None)

    # highlight_in_kicad
    with mock.patch("tools.placement.select_footprints", return_value='{"fp":1}') as m:
        assert ct.highlight_in_kicad(references=["U1"]) == '{"fp":1}'
        m.assert_called_once_with(references=["U1"], clear_existing=True)
    with mock.patch("tools.placement.select_tracks", return_value='{"tr":1}') as m:
        assert ct.highlight_in_kicad(net_names=["GND"], layer="B.Cu", width_mm=0.5) == '{"tr":1}'
        m.assert_called_once_with(net_query="GND", layer="B.Cu", max_width_mm=0.5, clear_existing=True)

    # edit_board_outline
    with mock.patch("tools.zones_and_3d.set_board_outline", return_value='{"out":1}') as m:
        assert ct.edit_board_outline(action="set_outline", width_mm=80.0, height_mm=60.0) == '{"out":1}'
        m.assert_called_once_with(width_mm=80.0, height_mm=60.0, origin_x_mm=None, origin_y_mm=None)
    with mock.patch("tools.zones_and_3d.add_board_cutout", return_value='{"cut":1}') as m:
        assert ct.edit_board_outline(action="add_cutout", polygon_mm=[[20, 20], [30, 25]]) == '{"cut":1}'
        m.assert_called_once_with(x_mm=25.0, y_mm=22.5, width_mm=10.0, height_mm=5.0)

    # render_board
    with mock.patch("tools.spatial_and_vision.render_board_view", return_value=["img2d"]) as m:
        assert ct.render_board(view="2d", focus_ref="U1", width_px=1000) == ["img2d"]
        m.assert_called_once_with(
            focus_ref="U1", box_mm=None, show_airwires=True, show_net_labels=True, max_size=1000
        )
    with mock.patch("tools.spatial_and_vision.render_3d_view", return_value=["img3d"]) as m:
        assert ct.render_board(view="3d", side="iso", width_px=800) == ["img3d"]
        m.assert_called_once_with(side="iso", width=800, height=600)

    # add_schematic_wires
    with mock.patch("tools.schematic_edit.add_schematic_wires_batch", return_value='{"w":1}') as m:
        w = [{"x1_mm": 0, "y1_mm": 0, "x2_mm": 10, "y2_mm": 0}]
        assert ct.add_schematic_wires(wires=w) == '{"w":1}'
        m.assert_called_once_with(wires=w, sheet_name=None)

    # board_plan
    with mock.patch("tools.planning.analyze_board_for_planning", return_value='{"a":1}') as m:
        assert ct.board_plan(action="analyze") == '{"a":1}'
        m.assert_called_once()
    with mock.patch("tools.planning.save_board_plan", return_value='{"s":1}') as m:
        assert ct.board_plan(action="save", plan_json={"zones": [{"name": "MCU"}], "stackup": "4-layer"}) == '{"s":1}'
        m.assert_called_once_with(zones=[{"name": "MCU"}], stackup="4-layer")
    with mock.patch("tools.planning.get_board_plan", return_value='{"g":1}') as m:
        assert ct.board_plan(action="get") == '{"g":1}'
        m.assert_called_once()
    with mock.patch("tools.planning.update_plan_phase", return_value='{"u":1}') as m:
        assert ct.board_plan(action="update_phase", phase_id="p1", status="done") == '{"u":1}'
        m.assert_called_once_with(phase_id="p1", status="done")
    with mock.patch("tools.planning.render_floorplan_plan", return_value=["plan_img"]) as m:
        assert ct.board_plan(action="render") == ["plan_img"]
        m.assert_called_once()
    with mock.patch("tools.planning.preview_floorplan_overlay", return_value='{"ov":1}') as m:
        assert ct.board_plan(action="overlay", clear=True) == '{"ov":1}'
        m.assert_called_once_with(action="clear")

    # get_datasheet
    with mock.patch("tools.datasheets.get_component_datasheet", return_value='{"ds":1}') as m:
        assert ct.get_datasheet(reference="U1", mode="summary", url="https://example.com/u1.pdf") == '{"ds":1}'
        m.assert_called_once_with(reference="U1", datasheet_url="https://example.com/u1.pdf")
    with mock.patch("tools.datasheets.get_mcu_pin_constraints", return_value='{"mcu":1}') as m:
        assert ct.get_datasheet(reference="U3", mode="mcu_constraints") == '{"mcu":1}'
        m.assert_called_once_with(reference="U3")
    with mock.patch("tools.datasheets.sync_project_datasheets", return_value='{"sync":1}') as m:
        assert ct.get_datasheet(mode="sync") == '{"sync":1}'
        m.assert_called_once_with(references=None)

    # edit_footprints
    with mock.patch("tools.placement.lock_footprints", return_value='{"lock":1}') as m:
        assert ct.edit_footprints(action="lock", references=["U1"], locked=True) == '{"lock":1}'
        m.assert_called_once_with(references=["U1"], locked=True)
    with mock.patch("tools.pcb_advanced.flip_footprints", return_value='{"flip":1}') as m:
        assert ct.edit_footprints(action="flip", references=["C1"]) == '{"flip":1}'
        m.assert_called_once_with(references=["C1"])

    # pin_swaps
    with mock.patch("tools.codesign.analyze_pin_swaps", return_value='{"an":1}') as m:
        assert ct.pin_swaps(action="analyze", mcu_ref="U3", target_nets=["LED1"]) == '{"an":1}'
        m.assert_called_once_with(reference="U3", target_nets=["LED1"])
    with mock.patch("tools.codesign.apply_pin_swaps", return_value='{"ap":1}') as m:
        swaps = [{"pin": "12", "new_net": "LED2"}]
        assert ct.pin_swaps(action="apply", mcu_ref="U3", swaps=swaps, update_schematic=False) == '{"ap":1}'
        m.assert_called_once_with(reference="U3", pin_reassignments=swaps, update_schematic=False)
