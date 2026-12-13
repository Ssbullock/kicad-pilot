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

    with mock.patch("tools.autoroute.subprocess.run", side_effect=_raise_timeout):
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
