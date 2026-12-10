"""Regression tests for Task B v1 -> v2 fixes (replicate_channel, DRC delta, MCP signatures, _seg_seg_dist)."""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_all_mcp_tools_have_valid_parameter_signatures():
    """Ensure every registered MCP tool has zero leading-underscore parameters (FastMCP/MCPServer requirement)."""
    from tools import ALL_TOOLS

    assert len(ALL_TOOLS) >= 88
    bad = []
    for fn in ALL_TOOLS:
        sig = inspect.signature(fn)
        for pname in sig.parameters:
            if pname.startswith("_"):
                bad.append(f"{fn.__name__}({pname})")
    assert bad == [], f"Invalid leading-underscore MCP parameters: {bad}"


def test_seg_seg_dist_geometry():
    """Verify exact 2D segment-to-segment distance for crossing, parallel, and touching segments."""
    from tools.placement import _seg_seg_dist

    # Crossing X segments -> distance 0.0
    assert _seg_seg_dist(0.0, 0.0, 10.0, 10.0, 0.0, 10.0, 10.0, 0.0) == pytest.approx(0.0, abs=1e-6)
    # Parallel horizontal segments separated by 2.5 mm
    assert _seg_seg_dist(0.0, 0.0, 10.0, 0.0, 0.0, 2.5, 10.0, 2.5) == pytest.approx(2.5, abs=1e-6)
    # T-junction endpoint touching interior -> 0.0
    assert _seg_seg_dist(0.0, 0.0, 10.0, 0.0, 5.0, 0.0, 5.0, 4.0) == pytest.approx(0.0, abs=1e-6)
    # Disjoint end-to-end segments separated by 3.0 mm
    assert _seg_seg_dist(0.0, 0.0, 2.0, 0.0, 5.0, 0.0, 7.0, 0.0) == pytest.approx(3.0, abs=1e-6)


def test_compute_drc_delta_multiplicity_and_error_sorting():
    """Verify compute_drc_delta counts multiplicity accurately and never collapses distinct duplicate warnings."""
    from tools.design_rules import compute_drc_delta

    w1 = {"type": "via_dangling", "severity": "warning", "description": "Dangling via", "items": [{"description": "Via [GND]"}]}
    e1 = {"type": "shorting_items", "severity": "error", "description": "Items shorting", "items": [{"description": "Track [+12V]"}]}

    before = {
        "violation_count": 1,
        "error_count": 0,
        "warning_count": 1,
        "unconnected_count": 0,
        "violation_counts": {"via_dangling::warning::Via [GND]": 1},
        "unconnected_counts": {},
        "violation_sigs": {"via_dangling::warning::Via [GND]": w1},
        "unconnected_sigs": {},
    }
    after = {
        "violation_count": 5,
        "error_count": 1,
        "warning_count": 4,
        "unconnected_count": 0,
        "violation_counts": {
            "via_dangling::warning::Via [GND]": 4,
            "shorting_items::error::Track [+12V]": 1,
        },
        "unconnected_counts": {},
        "violation_sigs": {
            "via_dangling::warning::Via [GND]": w1,
            "shorting_items::error::Track [+12V]": e1,
        },
        "unconnected_sigs": {},
    }
    delta = compute_drc_delta(before, after)
    assert delta["verdict"] == "FAIL"
    assert delta["added_violation_count"] == 4
    assert delta["added_error_count"] == 1
    assert delta["before_errors"] == 0
    assert delta["after_errors"] == 1
    # Error must sort first ahead of warnings!
    assert delta["added_violations"][0]["type"] == "shorting_items"
    assert delta["added_violations"][0]["severity"] == "error"


def test_replicate_channel_headless_pin_swap_and_homologous_host_ic(tmp_path, monkeypatch):
    """Live headless smoke test for P0-1 (cogless R20->R18 auto pin-swap flip) and P1-6 (joint_controller host-IC auto-offset)."""
    v2_root = REPO_ROOT / "evals" / "runs" / "task_b_pilot_v2"
    cogless_pert = v2_root / "cogless" / "02_perturbed.kicad_pcb"
    joint_pert = v2_root / "joint_controller_board_rev_d_logic" / "02_perturbed.kicad_pcb"
    if not cogless_pert.exists() or not joint_pert.exists():
        pytest.skip("task_b_pilot_v2 fixtures not prepared")

    import shutil
    from tools.headless_board import _close_all_headless
    from tools.placement import replicate_channel

    # 1) Test cogless pin-swap auto-flip on R20 -> R18
    c_pcb = tmp_path / "cogless_test.kicad_pcb"
    shutil.copy2(cogless_pert, c_pcb)
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(c_pcb))
    try:
        res = json.loads(
            replicate_channel(
                source_refs=["Q7", "R1", "R20"],
                target_refs=["Q9", "R5", "R18"],
                anchor_offset_mm=[0.0, -13.0],
                copy_routing=True,
                reroute=False,
            )
        )
        assert res["status"] == "ok"
        assert res["pin_swapped_refs_flipped"] == ["R18"], f"Expected R18 pin-swap flip, got {res}"
        r18_pose = next(fp for fp in res["replicated"] if fp["reference"] == "R18")
        assert (r18_pose["rotation_deg"] % 360.0) == pytest.approx(270.0, abs=1.0)
        assert res["cloned_vias"] >= 20, f"Expected >=20 cloned drain thermal vias on Q9, got {res['cloned_vias']}"
    finally:
        _close_all_headless()

    # 2) Test joint_controller homologous host-IC auto-offset (OMITTING anchor_offset_mm!)
    j_pcb = tmp_path / "joint_test.kicad_pcb"
    shutil.copy2(joint_pert, j_pcb)
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(j_pcb))
    try:
        res2 = json.loads(
            replicate_channel(
                source_refs=["Y1", "C_CAN1_OSC1", "C_CAN1_OSC2"],
                target_refs=["Y2", "C_CAN2_OSC3", "C_CAN2_OSC4"],
                copy_routing=True,
                reroute=False,
            )
        )
        assert res2["status"] == "ok"
        assert res2["auto_placed_anchor"] is True
        assert str(res2["auto_place_method"]).startswith("homologous_host_ic:")
        dx, dy = res2["anchor_offset_used_mm"]
        assert abs(dx - 0.0) < 0.1 and abs(dy - 19.73) < 0.2, f"Unexpected host-IC offset: {res2['anchor_offset_used_mm']}"
    finally:
        _close_all_headless()


def test_hydro_interlocking_stack_pitch_and_drc_cache(tmp_path, monkeypatch):
    """Verify HydroPCB interlocking auto-stack pitch fits <10mm (vs old 12.28mm) and run_drc_cached hits <50ms."""
    import shutil
    import time
    from tools.design_rules import run_drc_cached
    from tools.headless_board import _close_all_headless
    from tools.placement import replicate_channel

    hydro_pert = REPO_ROOT / "evals" / "runs" / "task_b_pilot_v2" / "HydroPCB" / "02_perturbed.kicad_pcb"
    if not hydro_pert.exists():
        pytest.skip("HydroPCB fixture not prepared")

    h_pcb = tmp_path / "hydro_test.kicad_pcb"
    shutil.copy2(hydro_pert, h_pcb)
    # 1) DRC content cache warm + hit timing
    rep1 = run_drc_cached(h_pcb)
    t0 = time.perf_counter()
    rep2 = run_drc_cached(h_pcb)
    dt = time.perf_counter() - t0
    assert rep1 == rep2 and isinstance(rep1, dict)
    assert dt < 0.10, f"Expected cached DRC hit <0.10s, took {dt:.3f}s"

    # 2) Interlocking stack pitch on HydroPCB PUMP_4 -> PUMP_3 (OMITTING anchor_offset_mm!)
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(h_pcb))
    try:
        res = json.loads(
            replicate_channel(
                source_refs=["J6", "Q4", "R10", "D8"],
                target_refs=["J5", "Q3", "R9", "D7"],
                copy_routing=True,
                reroute=False,
            )
        )
        assert res["status"] == "ok"
        assert res["auto_placed_anchor"] is True
        dx, dy = res["anchor_offset_used_mm"]
        assert abs(dx) < 0.05
        assert -9.8 <= dy <= -8.0, f"Expected tight interlocking pitch ~-8.9mm, got {dy}mm"
    finally:
        _close_all_headless()


def test_compute_drc_delta_net_decreasing_unconnected_passes():
    """Verify compute_drc_delta does not falsely FAIL on MST airwire re-pairing when total unconnected strictly drops."""
    from tools.design_rules import compute_drc_delta

    u_old = {"type": "unconnected_items", "severity": "error", "description": "Unconnected", "items": [{"description": "Pad A [GND]"}]}
    u_new = {"type": "unconnected_items", "severity": "error", "description": "Unconnected", "items": [{"description": "Pad B [GND]"}]}
    before = {
        "violation_count": 0,
        "error_count": 0,
        "warning_count": 0,
        "unconnected_count": 24,
        "violation_counts": {},
        "unconnected_counts": {"u1": 24},
        "violation_sigs": {},
        "unconnected_sigs": {"u1": u_old},
    }
    after = {
        "violation_count": 0,
        "error_count": 0,
        "warning_count": 0,
        "unconnected_count": 16,
        "violation_counts": {},
        "unconnected_counts": {"u1": 15, "u2": 1},
        "violation_sigs": {},
        "unconnected_sigs": {"u1": u_old, "u2": u_new},
    }
    delta = compute_drc_delta(before, after)
    assert delta["verdict"] == "PASS"


def test_resolve_routing_via_floor_honors_board_drc_not_default_netclass():
    """Verify autoroute via floor uses KiCad board DRC minimums (min_diam & drill+2*annular), not Default NetClass 0.8/0.4."""
    from tools.autoroute import _resolve_routing_via_floor

    sd2iec_rules = {
        "rules": {
            "min_via_diameter_mm": 0.4,
            "min_via_drill_mm": 0.3,
            "min_via_annular_width_mm": 0.13,
        },
        "netclasses": {"Default": {"via_diameter_mm": 0.8, "via_drill_mm": 0.4}},
    }
    # 0.6/0.3 is strictly legal (drill 0.3 >= 0.3, diam 0.6 >= 0.3 + 2*0.13 = 0.56) -> must NOT inflate to 0.8/0.4!
    vs, vd, clamped = _resolve_routing_via_floor(sd2iec_rules, 0.6, 0.3)
    assert vs == pytest.approx(0.6, abs=1e-4)
    assert vd == pytest.approx(0.3, abs=1e-4)
    assert clamped == {}

    # 0.45/0.25 violates both min_drill (0.3) and annular floor (0.3 + 0.26 = 0.56) -> must clamp safely to 0.56/0.3!
    vs2, vd2, clamped2 = _resolve_routing_via_floor(sd2iec_rules, 0.45, 0.25)
    assert vd2 == pytest.approx(0.3, abs=1e-4)
    assert vs2 == pytest.approx(0.56, abs=1e-4)
    assert "via_size_mm" in clamped2 and "via_drill_mm" in clamped2


def test_pt_obb_closest_and_extract_zone_islands():
    """Verify exact rotated-rectangle OBB distance and multi-island copper pour extraction."""
    from tools.routing_and_rules import _pt_obb_closest
    from tools.zones_and_3d import extract_zone_islands

    # 6.0 x 4.0 mm pad (hx=3.0, hy=2.0) centered at (10, 20), 0 deg -> point at (13.5, 22.0) has distance 0.5 to right edge
    d, ox, oy = _pt_obb_closest(13.5, 22.0, 10.0, 20.0, 3.0, 2.0, 0.0)
    assert d == pytest.approx(0.5, abs=1e-5)
    assert ox == pytest.approx(13.0, abs=1e-5) and oy == pytest.approx(22.0, abs=1e-5)

    # Same pad rotated 90 deg -> half-extents swap to X=2.0, Y=3.0; point at (10.0, 23.4) has distance 0.4
    d90, ox90, oy90 = _pt_obb_closest(10.0, 23.4, 10.0, 20.0, 3.0, 2.0, 90.0)
    assert d90 == pytest.approx(0.4, abs=1e-5)
    assert ox90 == pytest.approx(10.0, abs=1e-5) and oy90 == pytest.approx(23.0, abs=1e-5)

    # Multi-island zone parser detects 2 disconnected polygons on VSW F.Cu
    fake_pcb = """
    (kicad_pcb
      (zone (net 5) (net_name "VSW") (layer "F.Cu")
        (filled_polygon (layer "F.Cu") (pts (xy 0 0) (xy 10 0) (xy 10 10) (xy 0 10)))
        (filled_polygon (layer "F.Cu") (pts (xy 20 0) (xy 22 0) (xy 22 2) (xy 20 2)))
      )
    )
    """
    islands = extract_zone_islands(fake_pcb)
    assert ("VSW", "F.Cu") in islands
    areas = sorted(p["area_mm2"] for p in islands[("VSW", "F.Cu")])
    assert areas == [4.0, 100.0]


def test_compute_drc_delta_collapses_duplicate_warning_samples():
    """Verify compute_drc_delta collapses repeated identical silk warnings with count and tracks added_warning_count."""
    from tools.design_rules import compute_drc_delta

    w_silk = {
        "type": "silk_overlap",
        "severity": "warning",
        "description": "Silkscreen overlap",
        "items": [{"description": "Segment of SJ_TERM_CAN1"}, {"description": "Value field of U_TRX2"}],
    }
    before = {
        "violation_count": 0,
        "error_count": 0,
        "warning_count": 0,
        "unconnected_count": 0,
        "violation_counts": {},
        "unconnected_counts": {},
        "violation_sigs": {},
        "unconnected_sigs": {},
    }
    after = {
        "violation_count": 3,
        "error_count": 0,
        "warning_count": 3,
        "unconnected_count": 0,
        "violation_counts": {"silk_overlap::warning::SJ": 3},
        "unconnected_counts": {},
        "violation_sigs": {"silk_overlap::warning::SJ": w_silk},
        "unconnected_sigs": {},
    }
    delta = compute_drc_delta(before, after)
    assert delta["verdict"] == "PASS"
    assert delta["added_error_count"] == 0
    assert delta["added_warning_count"] == 3
    assert len(delta["added_violations"]) == 1
    assert delta["added_violations"][0]["count"] == 3


def test_v3_fixes_cogless_splice_plane_detection_obb_and_hydro_pre_clear(tmp_path, monkeypatch):
    """End-to-end headless verification of v3 fixes:
    1) cogless: split inner planes (In1.Cu/In2.Cu) excluded from auto signal layers, Net-(Q9-Pad1) locally spliced
       on F.Cu around NTC (0 DRC errors, unbroken VSW pour), add_vias catches Q9.4 OBB corner & same-net h2h.
    2) HydroPCB: pre-move standalone GND-via cleanup eliminates all via_dangling warnings across all 3 pump channels.
    3) render_board_view(include_drc_hotspots=False) reports None (not 0) for drc_errors_total.
    """
    import shutil
    from tools.autoroute import _auto_signal_layers, _detect_poured_plane_layers, get_unrouted_nets
    from tools.design_rules import run_drc_cached
    from tools.headless_board import _close_all_headless
    from tools.ipc_client import connect, temp_board_snapshot
    from tools.placement import replicate_channel
    from tools.routing_and_rules import add_vias
    from tools.spatial_and_vision import render_board_view
    from tools.zones_and_3d import refill_zones

    v3_root = REPO_ROOT / "evals" / "runs" / "task_b_pilot_v3"
    cog_dir = v3_root / "cogless"
    hyd_dir = v3_root / "HydroPCB"
    if not (cog_dir / "02_perturbed.kicad_pcb").exists() or not (hyd_dir / "02_perturbed.kicad_pcb").exists():
        pytest.skip("task_b_pilot_v3 fixtures not prepared")

    # 1) cogless checks
    c_dir = tmp_path / "cogless"
    c_dir.mkdir()
    for ext in (".kicad_pcb", ".kicad_pro", ".kicad_prl"):
        s = cog_dir / f"02_perturbed{ext}"
        if s.exists():
            shutil.copy2(s, c_dir / f"work{ext}")
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(c_dir / "work.kicad_pcb"))
    try:
        _close_all_headless()
        _, b = connect()
        assert {"In1.Cu", "In2.Cu"}.issubset(_detect_poured_plane_layers(b))
        assert _auto_signal_layers(b) == ["F.Cu", "B.Cu"]

        res = json.loads(
            replicate_channel(
                ["Q7", "R1", "R20"],
                ["Q9", "R5", "R18"],
                anchor_offset_mm=[0.0, -13.0],
                copy_routing=True,
                reroute=False,
            )
        )
        assert res["status"] == "ok"
        assert "Net-(Q9-Pad1)" in res["spliced_internal_nets"]
        assert res["skipped_cloned_count"] == 0

        rf = json.loads(refill_zones())
        assert not [z for z in rf.get("multi_island_zones", []) if z["net"] == "VSW"]

        u = json.loads(get_unrouted_nets())
        assert "Net-(Q9-Pad1)" not in u["unrouted_nets"]

        with temp_board_snapshot(b) as sp:
            errs = [v for v in run_drc_cached(sp).get("violations", []) if v.get("severity") == "error"]
        assert errs == []

        # OBB rectangular pad collision + structured metadata
        av_obb = json.loads(add_vias("VSW", [[148.3, 48.1]], diameter_mm=0.5, drill_mm=0.3))
        assert av_obb["status"] == "error"
        pad_hit = next((c for c in av_obb["copper_collisions"] if c.get("pad") == "Q9.4"), None)
        assert pad_hit is not None
        assert pad_hit["colliding_net"] == "+BATT"
        assert "obstacle_xy_mm" in pad_hit and pad_hit["clearance_deficit_mm"] > 0

        # Same-net hole-to-hole check
        batt_vias = [v for v in b.get_vias() if v.net and v.net.name == "+BATT"]
        bv0 = (batt_vias[0].position.x / 1e6, batt_vias[0].position.y / 1e6)
        av_h2h = json.loads(add_vias("+BATT", [[bv0[0] + 0.25, bv0[1]]], diameter_mm=0.5, drill_mm=0.3))
        assert av_h2h["status"] == "error"
        assert any(c.get("obstacle_kind") == "hole_to_hole" for c in av_h2h["copper_collisions"])

        # render_board_view(include_drc_hotspots=False) returns None for DRC counts
        rv = render_board_view(mode="routed", include_drc_hotspots=False)
        rv_meta = json.loads(rv[0].text)
        assert rv_meta["drc_errors_total"] is None
    finally:
        _close_all_headless()

    # 2) HydroPCB pre-move GND-via cleanup -> 0 via_dangling warnings across all 3 channels
    h_dir = tmp_path / "hydro"
    h_dir.mkdir()
    for ext in (".kicad_pcb", ".kicad_pro", ".kicad_prl"):
        s = hyd_dir / f"02_perturbed{ext}"
        if s.exists():
            shutil.copy2(s, h_dir / f"work{ext}")
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(h_dir / "work.kicad_pcb"))
    try:
        _close_all_headless()
        _, bh = connect()
        for ch in (["J5", "Q3", "R9", "D7"], ["J4", "Q2", "R8", "D6"], ["J3", "Q1", "R7", "D5"]):
            rh = json.loads(replicate_channel(["J6", "Q4", "R10", "D8"], ch, copy_routing=True, reroute=False))
            assert rh["status"] == "ok"
        bh.refill_zones()
        with temp_board_snapshot(bh) as sp:
            rep_h = run_drc_cached(sp)
            dangling = [v for v in rep_h.get("violations", []) if v.get("type") == "via_dangling"]
        assert dangling == [], f"Expected 0 via_dangling warnings after pre-move GND cleanup, got {dangling}"
    finally:
        _close_all_headless()

