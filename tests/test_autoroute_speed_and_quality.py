"""Regression tests for autoroute wall-clock cap, via-cost/pad-standoff tuning, and Plan Mode routing order."""

from __future__ import annotations

import inspect
import json
import subprocess
from pathlib import Path
from unittest import mock

from tools.autoroute import autoroute_diff_pairs, autoroute_nets


def test_via_cost_defaults_prevent_cheap_double_via_hops():
    sig_single = inspect.signature(autoroute_nets)
    sig_diff = inspect.signature(autoroute_diff_pairs)
    assert sig_single.parameters["via_cost"].default >= 250
    assert sig_diff.parameters["via_cost"].default >= 450


def test_autoroute_nets_handles_timeout_gracefully_with_diagnostics(tmp_path: Path, monkeypatch):
    """When the Rust router exceeds the wall-clock budget, autoroute_nets returns structured timeout + diagnostics instead of crashing."""
    pcb = tmp_path / "timeout_test.kicad_pcb"
    pcb.write_text(
        """(kicad_pcb
\t(version 20241229)
\t(layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
\t(net 0 "")
\t(net 1 "SIG_A")
\t(gr_rect (start 100 100) (end 120 120) (stroke (width 0.1) (type solid)) (fill none) (layer "Edge.Cuts"))
\t(footprint "R_0603" (layer "F.Cu") (at 105 110) (property "Reference" "R1" (at 0 -1.5))
\t\t(pad "1" smd roundrect (at -0.8 0) (size 0.8 0.9) (layers "F.Cu" "F.Mask") (net 1 "SIG_A")))
\t(footprint "R_0603" (layer "F.Cu") (at 115 110) (property "Reference" "R2" (at 0 -1.5))
\t\t(pad "1" smd roundrect (at -0.8 0) (size 0.8 0.9) (layers "F.Cu" "F.Mask") (net 1 "SIG_A")))
)
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb))

    def _raise_timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=args[0] if args else ["route.py"], timeout=kwargs.get("timeout", 38.0))

    with (
        mock.patch("tools.autoroute._ensure_krt_available", return_value=None),
        mock.patch("tools.autoroute.subprocess.run", side_effect=_raise_timeout),
    ):
        res = json.loads(autoroute_nets(net_names=["SIG_A"], fast=True))

    assert res["status"] == "timeout"
    assert res["timed_out"] is True
    assert "SIG_A" in res["failed_nets"]
    assert "unrouted_diagnostics" in res
    assert "do NOT blindly re-call" in res["next_step"]


def test_planning_routing_order_puts_diff_and_local_analog_before_power():
    from tools.planning import build_routing_guidance

    fp_info = {
        "U3": {"value": "ESP32-S3", "footprint": "ESP32"},
        "J8": {"value": "BNC", "footprint": "BNC"},
        "J3": {"value": "Pump", "footprint": "JST"},
    }
    net_to_refs = {
        "USBD+": {"U3"},
        "USBD-": {"U3"},
        "+3.3V": {"U3"},
        "GND": {"U3"},
        "PH+": {"J8"},
        "GND_ISO_PH": {"J8"},
        "+12V": {"J3"},
        "Dosing_1": {"J3", "U3"},
    }
    net_widths = {"+12V": 1.5, "+3.3V": 0.4, "USBD+": 0.2, "USBD-": 0.2, "PH+": 0.2, "Dosing_1": 0.3}
    plan = build_routing_guidance(fp_info, net_to_refs, net_widths)
    cats = [step["category"] for step in plan["routing_order"]]
    assert cats.index("diff_pairs") < cats.index("power_trunks")
    assert cats.index("sensitive_analog") < cats.index("power_trunks")
    guidance_blob = " ".join(plan["routing_guidance"]).lower()
    assert "guard ring" in guidance_blob
    assert "symmetric" in guidance_blob


def test_body_keepouts_block_12v_under_mcu_and_allow_ldo_tab_bridge():
    from tools.autoroute import compute_body_keepouts

    mcu = {
        "ref": "U3",
        "value": "ESP32-S3-WROOM-1-N8",
        "footprint": "RF_Module:ESP32-S3-WROOM-1",
        "layer": "F.Cu",
        "bbox": (100.0, 100.0, 120.0, 120.0),
        "pads": [{"number": "2", "net": "+3.3V", "x": 100.5, "y": 105.0, "hw": 0.6, "hh": 0.4, "smd": True}],
    }
    kos_12v = compute_body_keepouts([mcu], {"+12v"}, copper_layers=["F.Cu", "B.Cu"])
    assert len(kos_12v) == 1
    assert set(kos_12v[0]["layers"]) == {"F.Cu", "B.Cu"}
    assert kos_12v[0]["block_tracks"] is True

    ldo = {
        "ref": "U2",
        "value": "AMS1117-3.3",
        "footprint": "Package_TO_SOT_SMD:SOT-223-3_TabPin2",
        "layer": "F.Cu",
        "bbox": (130.0, 100.0, 137.0, 107.0),
        "pads": [
            {"number": "1", "net": "GND", "x": 131.0, "y": 106.0, "hw": 0.5, "hh": 0.7, "smd": True},
            {"number": "2", "net": "+3.3V", "x": 133.5, "y": 106.0, "hw": 0.5, "hh": 0.7, "smd": True},
            {"number": "2", "net": "+3.3V", "x": 133.5, "y": 101.0, "hw": 1.6, "hh": 0.9, "smd": True},
        ],
    }
    kos_ldo = compute_body_keepouts([ldo], {"+3.3v"}, copper_layers=["F.Cu", "B.Cu"])
    assert len(kos_ldo) == 1
    assert kos_ldo[0]["block_tracks"] is False


def test_simplify_traces_prunes_zombie_single_layer_vias(tmp_path: Path, monkeypatch):
    from tools.spatial_solvers import simplify_traces

    pcb = tmp_path / "zombie_via.kicad_pcb"
    pcb.write_text(
        """(kicad_pcb
\t(version 20241229)
\t(layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
\t(net 0 "")
\t(net 1 "PH_SCL")
\t(segment (start 100 100) (end 105 100) (width 0.2) (layer "F.Cu") (net 1))
\t(segment (start 105 100) (end 110 100) (width 0.2) (layer "F.Cu") (net 1))
\t(via (at 105 100) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 1))
)
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb))
    res = json.loads(simplify_traces(refill_zones=False))
    assert res["status"] == "ok"
    assert res["zombie_vias_removed"] == 1


def test_optimize_orientations_fixes_power_over_gnd_loop_and_facing_12v_caps(tmp_path: Path, monkeypatch):
    """Reproduces Screenshots 2 (C8 next to U3) and 5 (C1/C2 bulk 12V caps):
    - C8 backwards (+3.3V left, GND right) next to U3 (+3.3V on right) must rotate so +3.3V doesn't loop over GND.
    - C2 (+12V left, GND right) + C1 (GND left, +12V right) must rotate so their +12V pads face each other.
    """
    from kipy.util.units import to_mm
    from tools.headless_board import HeadlessBoard
    from tools.placement import optimize_orientations

    pcb = tmp_path / "orient_polarity.kicad_pcb"
    pcb.write_text(
        """(kicad_pcb
\t(version 20241229)
\t(layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
\t(net 0 "")
\t(net 1 "GND")
\t(net 2 "+3.3V")
\t(net 3 "+12V")
\t(gr_rect (start 100 100) (end 160 150) (stroke (width 0.1) (type solid)) (fill none) (layer "Edge.Cuts"))
\t(footprint "U_MCU" (locked yes) (layer "F.Cu") (at 120 115) (property "Reference" "U3" (at 0 -4))
\t\t(pad "1" smd rect (at -3 -2) (size 1.0 0.8) (layers "F.Cu" "F.Mask") (net 1 "GND"))
\t\t(pad "2" smd rect (at -3 0) (size 1.0 0.8) (layers "F.Cu" "F.Mask") (net 2 "+3.3V")))
\t(footprint "C_0603" (layer "F.Cu") (at 113 115 0) (property "Reference" "C8" (at 0 -1.5))
\t\t(pad "1" smd roundrect (at -0.8 0) (size 0.8 0.9) (layers "F.Cu" "F.Mask") (net 2 "+3.3V"))
\t\t(pad "2" smd roundrect (at 0.8 0) (size 0.8 0.9) (layers "F.Cu" "F.Mask") (net 1 "GND")))
\t(footprint "C_Elec" (layer "F.Cu") (at 115 135 0) (property "Reference" "C2" (at 0 -5))
\t\t(pad "1" smd rect (at -2.5 0) (size 1.8 1.8) (layers "F.Cu" "F.Mask") (net 3 "+12V"))
\t\t(pad "2" smd rect (at 2.5 0) (size 1.8 1.8) (layers "F.Cu" "F.Mask") (net 1 "GND")))
\t(footprint "C_Elec" (layer "F.Cu") (at 130 135 0) (property "Reference" "C1" (at 0 -5))
\t\t(pad "2" smd rect (at -2.5 0) (size 1.8 1.8) (layers "F.Cu" "F.Mask") (net 1 "GND"))
\t\t(pad "1" smd rect (at 2.5 0) (size 1.8 1.8) (layers "F.Cu" "F.Mask") (net 3 "+12V")))
)
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb))
    res = json.loads(optimize_orientations(refs=["C8", "C2", "C1"]))
    assert res["status"] == "ok"

    b = HeadlessBoard(pcb)
    fps = {fp.reference_field.text.value: fp for fp in b.get_footprints() if fp.reference_field}
    # C8's +3.3V pad (pad 1) must now be closer to U3.2 (+3.3V at x=117) than C8's GND pad (pad 2)
    c8_pads = {p.number: to_mm(p.position.x) for p in fps["C8"].definition.pads}
    assert c8_pads["1"] > c8_pads["2"], f"C8 should have rotated so +3.3V faces U3 on right: {c8_pads}"
    # C2 and C1 +12V pads (pad 1) must now be closer to each other (< 12 mm apart vs 20 mm initially!)
    c2_12v = next(to_mm(p.position.x) for p in fps["C2"].definition.pads if p.number == "1")
    c1_12v = next(to_mm(p.position.x) for p in fps["C1"].definition.pads if p.number == "1")
    assert abs(c1_12v - c2_12v) < 12.0, f"C1/C2 +12V pads should face each other, got x={c2_12v} and x={c1_12v}"


