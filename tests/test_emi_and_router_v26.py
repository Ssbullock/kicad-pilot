"""Comprehensive unit and integration tests for v26 Router & EMI upgrades:
- Automatic EMI / noise-zone classification & per-net soft keepouts (tools/emi_rules.py)
- Rust GridObstacleMap guide corridor discounts & clear_soft_penalties
- RouterSession EMI detouring, bus bundling, and in-process Dubins diff-pair routing
- End-to-end autoroute_nets & autoroute_diff_pairs in-process integration
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import tools.autoroute as ar
from tools.emi_rules import (
    build_emi_soft_penalty_zones,
    build_per_net_emi_soft_zones,
    classify_noisy_components,
    classify_sensitive_nets,
)


def _ensure_krt_imports() -> None:
    if not (ar.KRT_PY_ROUTER / "router_session.py").exists():
        pytest.skip("KiCadRoutingTools RouterSession not installed on this host")
    for p in (str(ar.KRT_PY_ROUTER), str(ar.KRT_ROOT / "rust_router")):
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        import grid_router  # noqa: F401
    except Exception:
        pytest.skip("kicad_grid_router Rust wheel not installed on this host")


def _seg_intersects_rect(x0: float, y0: float, x1: float, y1: float, rx0: float, ry0: float, rx1: float, ry1: float) -> bool:
    """Return True if segment (x0,y0)-(x1,y1) enters interior of rectangle [rx0,rx1] x [ry0,ry1]."""
    # Liang-Barsky clipping
    dx = x1 - x0
    dy = y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, x0 - rx0),
        (dx, rx1 - x0),
        (-dy, y0 - ry0),
        (dy, ry1 - y0),
    ):
        if abs(p) < 1e-9:
            if q < 0:
                return False
        else:
            r = q / p
            if p < 0:
                if r > t1:
                    return False
                t0 = max(t0, r)
            else:
                if r < t0:
                    return False
                t1 = min(t1, r)
    return t0 <= t1


# ---------------------------------------------------------------------------
# 1. EMI Classification & Per-Net Soft Zone Tests
# ---------------------------------------------------------------------------

def test_emi_classify_noisy_components_and_sensitive_nets() -> None:
    footprints = [
        {
            "ref": "U1",
            "value": "TPS54331",
            "footprint": "Package_SO:SOIC-8",
            "layer": "F.Cu",
            "bbox": (10.0, 10.0, 16.0, 15.0),
            "pads": [{"number": "1", "net": "+12V"}, {"number": "2", "net": "SW_BUCK"}, {"number": "3", "net": "GND"}],
        },
        {
            "ref": "U9",
            "value": "CUSTOM_REG",
            "footprint": "Package_DFN:QFN-10",
            "layer": "F.Cu",
            "bbox": (20.0, 10.0, 24.0, 14.0),
            "pads": [{"number": "1", "net": "+12V"}, {"number": "2", "net": "LX"}, {"number": "3", "net": "GND"}],
        },
        {
            "ref": "L1",
            "value": "22uH",
            "footprint": "Inductor_SMD:L_6x6",
            "layer": "F.Cu",
            "bbox": (17.0, 10.0, 23.0, 16.0),
            "pads": [{"number": "1", "net": "LX"}, {"number": "2", "net": "+5V"}],
        },
        {
            "ref": "U2",
            "value": "AMS1117-3.3",
            "footprint": "Package_TO_SOT_SMD:SOT-223-3_TabPin2",
            "layer": "F.Cu",
            "bbox": (30.0, 10.0, 36.0, 16.0),
            "pads": [
                {"number": "1", "net": "GND"},
                {"number": "2", "net": "+3.3V"},
                {"number": "3", "net": "+5V"},
            ],
        },
        {
            "ref": "U7",
            "value": "REG_GENERIC",
            "footprint": "Package_TO_SOT_SMD:SOT-23-5",
            "layer": "F.Cu",
            "bbox": (40.0, 10.0, 43.0, 13.0),
            "pads": [
                {"number": "1", "net": "+5V"},
                {"number": "2", "net": "GND"},
                {"number": "3", "net": "EN"},
                {"number": "5", "net": "+3.3V"},
            ],
        },
        {
            "ref": "Q1",
            "value": "AO3400A",
            "footprint": "Package_TO_SOT_SMD:SOT-23",
            "layer": "F.Cu",
            "bbox": (50.0, 10.0, 53.0, 13.0),
            "pads": [
                {"number": "1", "net": "Dosing_1"},
                {"number": "2", "net": "GND"},
                {"number": "3", "net": "PUMP_1_DRAIN"},
            ],
        },
        {
            "ref": "K1",
            "value": "SRD-05VDC",
            "footprint": "Relay_THT:Relay_SPDT",
            "layer": "F.Cu",
            "bbox": (60.0, 10.0, 75.0, 25.0),
            "pads": [{"number": "1", "net": "+5V"}, {"number": "2", "net": "RLY_DRV"}],
        },
        {
            "ref": "U8",
            "value": "DRV8833",
            "footprint": "Package_SO:HTSSOP-16",
            "layer": "F.Cu",
            "bbox": (80.0, 10.0, 86.0, 16.0),
            "pads": [{"number": "1", "net": "+12V"}, {"number": "2", "net": "MOTOR_A"}],
        },
        # Benign analog op-amp on PH_SENSE (no inductor on PH_SENSE!) -> must NOT be noisy
        {
            "ref": "U5",
            "value": "TLC2272",
            "footprint": "Package_SO:SOIC-8",
            "layer": "F.Cu",
            "bbox": (10.0, 30.0, 15.0, 35.0),
            "pads": [
                {"number": "1", "net": "PH_SENSE"},
                {"number": "2", "net": "VREF"},
                {"number": "4", "net": "GND"},
                {"number": "8", "net": "+3.3V"},
            ],
        },
        # Benign small resistor -> must NOT be noisy
        {
            "ref": "R1",
            "value": "10k",
            "footprint": "Resistor_SMD:R_0603",
            "layer": "F.Cu",
            "bbox": (20.0, 30.0, 22.0, 31.0),
            "pads": [{"number": "1", "net": "I2C_SDA"}, {"number": "2", "net": "+3.3V"}],
        },
    ]

    noisy = classify_noisy_components(footprints)
    by_ref = {c["ref"]: c["category"] for c in noisy}

    assert by_ref["U1"] == "switching_regulator"
    assert by_ref["U9"] == "switching_regulator"
    assert by_ref["L1"] == "power_inductor"
    assert by_ref["U2"] == "ldo"
    assert by_ref["U7"] == "ldo"
    assert by_ref["Q1"] == "power_switch"
    assert by_ref["K1"] == "power_switch"
    assert by_ref["U8"] == "power_switch"
    assert "U5" not in by_ref
    assert "R1" not in by_ref

    net_pool = [
        "USBD+",
        "USBD-",
        "CAN_H",
        "ETH_TXP",
        "RMII_REF_CLK",
        "SWDIO",
        "JTAG_TCK",
        "XTAL_IN",
        "OSC_OUT",
        "I2C_SDA",
        "I2C_SCL",
        "SPI_MOSI",
        "SPI_MISO",
        "SPI_SCK",
        "ADC0",
        "AIN1",
        "VREF",
        "PH_SENSE",
        "EC_OUT",
        "TEMP_1",
        "HUMID_DATA",
        "THERM1",
        "MIC_IN",
        "AUDIO_L",
        "DAC_OUT",
        # Non-sensitive controls
        "GND",
        "+3.3V",
        "+5V",
        "+12V",
        "Dosing_1",
        "LED_STATUS",
        "ENABLE",
        "RESET",
        "BTN_1",
    ]
    sensitive = set(classify_sensitive_nets(net_pool))
    for expected in (
        "USBD+", "USBD-", "CAN_H", "ETH_TXP", "RMII_REF_CLK", "SWDIO", "JTAG_TCK",
        "XTAL_IN", "OSC_OUT", "I2C_SDA", "I2C_SCL", "SPI_MOSI", "SPI_MISO", "SPI_SCK",
        "ADC0", "AIN1", "VREF", "PH_SENSE", "EC_OUT", "TEMP_1", "HUMID_DATA",
        "THERM1", "MIC_IN", "AUDIO_L", "DAC_OUT",
    ):
        assert expected in sensitive, f"Expected {expected} to be sensitive"

    for non_sensitive in ("GND", "+3.3V", "+5V", "+12V", "Dosing_1", "LED_STATUS", "ENABLE", "RESET", "BTN_1"):
        assert non_sensitive not in sensitive, f"Did not expect {non_sensitive} to be sensitive"


def test_emi_soft_zones_exclude_own_endpoint_components() -> None:
    body_infos = [
        {
            "ref": "U2",
            "value": "AMS1117-3.3",
            "footprint": "SOT-223",
            "layer": "F.Cu",
            "bbox": (20.0, 20.0, 26.0, 26.0),
            "pads": [
                {"number": "1", "net": "GND"},
                {"number": "2", "net": "VREF"},  # U2 directly drives VREF
                {"number": "3", "net": "+5V"},
            ],
        },
        {
            "ref": "L1",
            "value": "22uH",
            "footprint": "L_6x6",
            "layer": "F.Cu",
            "bbox": (40.0, 20.0, 46.0, 26.0),
            "pads": [{"number": "1", "net": "SW"}, {"number": "2", "net": "+5V"}],
        },
    ]

    # Direct build_emi_soft_penalty_zones check
    noisy = classify_noisy_components(body_infos)
    zones_all = build_emi_soft_penalty_zones(
        noisy, body_infos, layers=["F.Cu", "B.Cu"], margin_mm=0.8, same_layer_penalty=8000, other_layer_penalty=2500
    )
    assert len(zones_all) == 4  # 2 noisy components x 2 layers
    u2_f = next(z for z in zones_all if z["ref"] == "U2" and z["layer"] == "F.Cu")
    u2_b = next(z for z in zones_all if z["ref"] == "U2" and z["layer"] == "B.Cu")
    assert u2_f["x_min"] == 19.2 and u2_f["x_max"] == 26.8
    assert u2_f["penalty"] == 8000
    assert u2_b["penalty"] == 2500

    # Per-net builder: I2C_SDA gets U2 + L1; VREF excludes U2 (its own endpoint!) and keeps L1; LED_1 gets none
    per_net, summary = build_per_net_emi_soft_zones(
        ["I2C_SDA", "VREF", "LED_1"], body_infos, layers=["F.Cu", "B.Cu"]
    )
    assert "LED_1" not in per_net
    assert {z["ref"] for z in per_net["I2C_SDA"]} == {"U2", "L1"}
    assert {z["ref"] for z in per_net["VREF"]} == {"L1"}  # U2 excluded because VREF connects to U2!
    assert len(summary["noisy_components"]) == 2
    assert summary["sensitive_nets"] == ["I2C_SDA", "VREF"]
    assert summary["emi_soft_zones"] == 4


# ---------------------------------------------------------------------------
# 2. Rust GridObstacleMap Guide Corridor & Clear Soft Penalties Tests
# ---------------------------------------------------------------------------

def test_rust_guide_corridor_and_clear_soft_penalties_never_loop() -> None:
    _ensure_krt_imports()
    import grid_router

    obs = grid_router.GridObstacleMap(2)
    assert hasattr(obs, "add_guide_corridor")
    assert hasattr(obs, "add_guide_corridor_box")
    assert hasattr(obs, "clear_guide_corridors")
    assert hasattr(obs, "get_guide_corridor_discount")
    assert hasattr(obs, "clear_soft_penalties")

    # Verify guide corridor clamping & clearing
    obs.add_guide_corridor_box(0, 5, 30, 5, 0, 999_999)
    assert obs.get_guide_corridor_discount(10, 5, 0) <= 350
    assert obs.get_guide_corridor_discount(10, 5, 0) > 0
    assert obs.get_guide_corridor_discount(10, 5, 1) == 0

    # Verify A* with maximum guide corridor discount terminates cleanly with finite positive-cost path
    router_w = grid_router.GridRouter(8000, 1.9, 500)
    path, iters, _diag = router_w.route_with_diagnostics(obs, [(0, 5, 0)], [(30, 5, 0)], 50_000)
    assert path is not None
    assert len(path) >= 31
    assert iters < 5000

    # Verify guide corridor deterministically steers A* to hug the guided parallel lane
    # around a symmetric central obstacle (blocking x=12..18, y=5..11)
    obs.clear_guide_corridors()
    assert obs.get_guide_corridor_discount(10, 5, 0) == 0
    for gx in range(12, 19):
        for gy in range(5, 12):
            obs.add_blocked_cell(gx, gy, 0)
    router_opt = grid_router.GridRouter(8000, 1.0, 200)

    # Guide corridor on upper detour (y=13) -> pulls route over the top (y >= 12)
    obs.add_guide_corridor_box(8, 12, 22, 14, 0, 220)
    path_top, _, _ = router_opt.route_with_diagnostics(obs, [(4, 8, 0)], [(26, 8, 0)], 50_000)
    assert path_top is not None
    assert any(pt[1] >= 12 for pt in path_top) and not any(pt[1] <= 4 for pt in path_top)

    # Swap guide corridor to lower detour (y=3) -> pulls route underneath (y <= 4)
    obs.clear_guide_corridors()
    obs.add_guide_corridor_box(8, 2, 22, 4, 0, 220)
    path_bot, _, _ = router_opt.route_with_diagnostics(obs, [(4, 8, 0)], [(26, 8, 0)], 50_000)
    assert path_bot is not None
    assert any(pt[1] <= 4 for pt in path_bot) and not any(pt[1] >= 12 for pt in path_bot)

    # Verify clear_soft_penalties alias
    obs.add_soft_penalty_zone(10, 10, 20, 20, 1, 8000, 0)
    assert obs.get_soft_penalty_cost(15, 15, 0) == 8000
    obs.clear_soft_penalties()
    assert obs.get_soft_penalty_cost(15, 15, 0) == 0


# ---------------------------------------------------------------------------
# 3. RouterSession: Sensitive Net Detours Around EMI Zone
# ---------------------------------------------------------------------------

def test_router_session_sensitive_net_detours_around_emi_zone(tmp_path: Path) -> None:
    _ensure_krt_imports()
    from router_session import RouterSession

    pcb_file = tmp_path / "emi_detour.kicad_pcb"
    pcb_file.write_text(
        """(kicad_pcb (version 20240108) (generator "test")
  (general (thickness 1.6))
  (layers
    (0 "F.Cu" signal)
    (31 "B.Cu" signal)
    (44 "Edge.Cuts" user)
  )
  (net 0 "")
  (net 1 "I2C_SDA")
  (net 2 "LED_1")
  (net 3 "+12V")
  (net 4 "+5V")
  (gr_rect (start 0 0) (end 40 32) (layer "Edge.Cuts") (stroke (width 0.1)))
  (footprint "Resistor_SMD:R_0603" (layer "F.Cu") (at 4 16)
    (property "Reference" "R1" (at 0 0) (layer "F.SilkS"))
    (pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 1 "I2C_SDA"))
  )
  (footprint "Resistor_SMD:R_0603" (layer "F.Cu") (at 34 16)
    (property "Reference" "R2" (at 0 0) (layer "F.SilkS"))
    (pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 1 "I2C_SDA"))
  )
  (footprint "Resistor_SMD:R_0603" (layer "F.Cu") (at 4 24)
    (property "Reference" "R3" (at 0 0) (layer "F.SilkS"))
    (pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 2 "LED_1"))
  )
  (footprint "Resistor_SMD:R_0603" (layer "F.Cu") (at 34 24)
    (property "Reference" "R4" (at 0 0) (layer "F.SilkS"))
    (pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 2 "LED_1"))
  )
  (footprint "Package_SO:SOIC-8" (layer "F.Cu") (at 19 16)
    (property "Reference" "U2" (at 0 0) (layer "F.SilkS"))
    (property "Value" "TPS54331" (at 0 1) (layer "F.Fab"))
    (pad "1" smd rect (at -2 -3.5) (size 0.8 0.8) (layers "F.Cu") (net 3 "+12V"))
    (pad "2" smd rect (at 2 -3.5) (size 0.8 0.8) (layers "F.Cu") (net 4 "+5V"))
  )
)
""",
        encoding="utf-8",
    )

    body_infos = [
        {
            "ref": "U2",
            "value": "TPS54331",
            "footprint": "Package_SO:SOIC-8",
            "layer": "F.Cu",
            "bbox": (15.0, 14.0, 23.0, 18.0),
            "pads": [{"number": "1", "net": "+12V"}, {"number": "2", "net": "+5V"}],
        }
    ]
    per_net_emi, summary = build_per_net_emi_soft_zones(
        ["I2C_SDA", "LED_1"], body_infos, layers=["F.Cu", "B.Cu"]
    )
    assert "I2C_SDA" in per_net_emi and "LED_1" not in per_net_emi
    assert summary["emi_soft_zones"] == 2

    session = RouterSession.from_pcb_file(
        str(pcb_file),
        layers=["F.Cu", "B.Cu"],
        track_width=0.2,
        clearance=0.2,
        grid_step=0.2,
        via_cost=300,
    )
    res = session.route_batch(
        ["I2C_SDA", "LED_1"],
        per_net_soft_penalty_zones=per_net_emi,
        bundle_buses=True,
    )
    assert res["ok"] is True
    assert set(res["routed"]) == {"I2C_SDA", "LED_1"}

    # Verify I2C_SDA detoured around U2's noisy core [15.2..22.8] x [14.2..17.8] on F.Cu
    sda_f_segs = [s for s in res["segments"] if s["net"] == "I2C_SDA" and s["layer"] == "F.Cu"]
    assert sda_f_segs
    for seg in sda_f_segs:
        assert not _seg_intersects_rect(
            seg["start_mm"][0], seg["start_mm"][1], seg["end_mm"][0], seg["end_mm"][1],
            15.2, 14.2, 22.8, 17.8,
        ), f"Sensitive I2C_SDA sliced through noisy U2 EMI zone: {seg}"


# ---------------------------------------------------------------------------
# 4. RouterSession: In-Process Differential Pair Routing + autoroute_diff_pairs
# ---------------------------------------------------------------------------

def _write_diff_pair_pcb(pcb_file: Path) -> None:
    pcb_file.write_text(
        """(kicad_pcb (version 20240108) (generator "test")
  (general (thickness 1.6))
  (layers
    (0 "F.Cu" signal)
    (31 "B.Cu" signal)
    (44 "Edge.Cuts" user)
  )
  (net 0 "")
  (net 1 "USBD+")
  (net 2 "USBD-")
  (net 3 "+5V")
  (net 4 "GND")
  (gr_rect (start 0 0) (end 45 30) (layer "Edge.Cuts") (stroke (width 0.1)))
  (footprint "Connector_USB:USB_C" (layer "F.Cu") (at 6 15)
    (property "Reference" "J1" (at 0 -3) (layer "F.SilkS"))
    (property "Value" "USB_C" (at 0 3) (layer "F.Fab"))
    (pad "1" smd rect (at 0 -0.5) (size 0.6 0.4) (layers "F.Cu" "F.Mask") (net 1 "USBD+"))
    (pad "2" smd rect (at 0 0.5) (size 0.6 0.4) (layers "F.Cu" "F.Mask") (net 2 "USBD-"))
  )
  (footprint "Package_QFP:MCU" (layer "F.Cu") (at 36 15)
    (property "Reference" "U1" (at 0 -3) (layer "F.SilkS"))
    (property "Value" "ESP32-S3" (at 0 3) (layer "F.Fab"))
    (pad "1" smd rect (at 0 -0.5) (size 0.6 0.4) (layers "F.Cu" "F.Mask") (net 1 "USBD+"))
    (pad "2" smd rect (at 0 0.5) (size 0.6 0.4) (layers "F.Cu" "F.Mask") (net 2 "USBD-"))
  )
  (footprint "Package_TO_SOT_SMD:SOT-223-3_TabPin2" (layer "F.Cu") (at 21 6)
    (property "Reference" "U2" (at 0 -2) (layer "F.SilkS"))
    (property "Value" "AMS1117-3.3" (at 0 2) (layer "F.Fab"))
    (pad "1" smd rect (at -1.5 0) (size 0.8 0.8) (layers "F.Cu" "F.Mask") (net 4 "GND"))
    (pad "2" smd rect (at 1.5 0) (size 0.8 0.8) (layers "F.Cu" "F.Mask") (net 3 "+5V"))
  )
)
""",
        encoding="utf-8",
    )


def test_router_session_diff_pair_in_process_clean(tmp_path: Path, monkeypatch) -> None:
    _ensure_krt_imports()
    from router_session import RouterSession

    pcb_file = tmp_path / "usb_dp.kicad_pcb"
    _write_diff_pair_pcb(pcb_file)

    session = RouterSession.from_pcb_file(
        str(pcb_file),
        layers=["F.Cu", "B.Cu"],
        track_width=0.2,
        clearance=0.2,
        grid_step=0.1,
    )
    res = session.route_diff_pairs(
        [("USBD+", "USBD-")],
        track_width=0.2,
        diff_pair_gap=0.2,
        clearance=0.2,
        via_cost=500,
    )
    assert res["ok"] is True, res
    assert res["routed"] == ["USBD"]
    assert res["failed"] == []
    assert "USBD" in res["skew_mm"]
    assert res["skew_mm"]["USBD"] < 1.5

    p_segs = [s for s in res["segments"] if s["net"] == "USBD+"]
    n_segs = [s for s in res["segments"] if s["net"] == "USBD-"]
    assert len(p_segs) >= 1 and len(n_segs) >= 1

    # Verify zero same-layer clearance violations between P and N segments
    for ps in p_segs:
        for ns in n_segs:
            if ps["layer"] != ns["layer"]:
                continue
            assert ar._seg_seg_clearance_ok(
                (ps["start_mm"][0], ps["start_mm"][1]),
                (ps["end_mm"][0], ps["end_mm"][1]),
                (ns["start_mm"][0], ns["start_mm"][1]),
                (ns["end_mm"][0], ns["end_mm"][1]),
                0.35,  # width 0.2 + gap 0.2 = 0.40 mm center-to-center; > 0.35 mm proves no short/overlap
            ), f"P/N segments too close or crossing: {ps} vs {ns}"

    # End-to-end headless autoroute_diff_pairs uses RouterSession in-process!
    pcb_file2 = tmp_path / "usb_dp_tool.kicad_pcb"
    _write_diff_pair_pcb(pcb_file2)
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb_file2))
    ar.reset_autoroute_caches()
    tool_res = json.loads(
        ar.autoroute_diff_pairs(["USBD*"], track_width_mm=0.2, clearance_mm=0.2, body_keepouts=True)
    )
    assert tool_res["status"] == "ok", tool_res
    assert tool_res["engine"] == "router_session_diff"
    assert tool_res["segments_added"] >= 2
    assert "USBD" in tool_res["skew_mm"]
    assert any(c["ref"] == "U2" for c in tool_res["emi_protection"]["noisy_components"])
    assert set(tool_res["emi_protection"]["sensitive_nets"]) == {"USBD+", "USBD-"}


# ---------------------------------------------------------------------------
# 5. RouterSession: Bus Bundling Parallel Lanes
# ---------------------------------------------------------------------------

def test_router_session_bus_bundling_parallel_lanes(tmp_path: Path) -> None:
    _ensure_krt_imports()
    from router_session import RouterSession

    pcb_file = tmp_path / "bus_bundle.kicad_pcb"
    pcb_file.write_text(
        """(kicad_pcb (version 20240108) (generator "test")
  (general (thickness 1.6))
  (layers
    (0 "F.Cu" signal)
    (31 "B.Cu" signal)
    (44 "Edge.Cuts" user)
  )
  (net 0 "")
  (net 1 "Dosing_1")
  (net 2 "Dosing_2")
  (net 3 "Dosing_3")
  (net 4 "Dosing_4")
  (net 5 "OBS")
  (gr_rect (start 0 0) (end 45 30) (layer "Edge.Cuts") (stroke (width 0.1)))
  (footprint "Connector:PinHeader_1x04" (layer "F.Cu") (at 6 15)
    (property "Reference" "U1" (at 0 -6) (layer "F.SilkS"))
    (pad "1" smd rect (at 0 -3.0) (size 0.8 0.6) (layers "F.Cu") (net 1 "Dosing_1"))
    (pad "2" smd rect (at 0 -1.0) (size 0.8 0.6) (layers "F.Cu") (net 2 "Dosing_2"))
    (pad "3" smd rect (at 0  1.0) (size 0.8 0.6) (layers "F.Cu") (net 3 "Dosing_3"))
    (pad "4" smd rect (at 0  3.0) (size 0.8 0.6) (layers "F.Cu") (net 4 "Dosing_4"))
  )
  (footprint "Connector:PinHeader_1x04" (layer "F.Cu") (at 38 15)
    (property "Reference" "J1" (at 0 -6) (layer "F.SilkS"))
    (pad "1" smd rect (at 0 -3.0) (size 0.8 0.6) (layers "F.Cu") (net 1 "Dosing_1"))
    (pad "2" smd rect (at 0 -1.0) (size 0.8 0.6) (layers "F.Cu") (net 2 "Dosing_2"))
    (pad "3" smd rect (at 0  1.0) (size 0.8 0.6) (layers "F.Cu") (net 3 "Dosing_3"))
    (pad "4" smd rect (at 0  3.0) (size 0.8 0.6) (layers "F.Cu") (net 4 "Dosing_4"))
  )
  (footprint "Resistor_SMD:R_0805" (layer "F.Cu") (at 22 15)
    (property "Reference" "R99" (at 0 0) (layer "F.SilkS"))
    (pad "1" smd rect (at 0 0) (size 2.0 3.0) (layers "F.Cu") (net 5 "OBS"))
  )
)
""",
        encoding="utf-8",
    )

    session = RouterSession.from_pcb_file(
        str(pcb_file),
        layers=["F.Cu", "B.Cu"],
        track_width=0.2,
        clearance=0.2,
        grid_step=0.2,
        via_cost=400,
    )
    res = session.route_batch(
        ["Dosing_4", "Dosing_2", "Dosing_1", "Dosing_3"],
        bundle_buses=True,
    )
    assert res["ok"] is True, res
    assert set(res["routed"]) == {"Dosing_1", "Dosing_2", "Dosing_3", "Dosing_4"}
    assert "prefix:dosing" in res["bus_groups"]
    assert res["bus_groups"]["prefix:dosing"] == ["Dosing_1", "Dosing_2", "Dosing_3", "Dosing_4"]

    # Every routed bus net must stay on F.Cu (0 unnecessary vias) and not cross any sibling net
    assert len(res["vias"]) == 0
    by_net: dict[str, list[dict]] = {}
    for seg in res["segments"]:
        by_net.setdefault(seg["net"], []).append(seg)
    names = ["Dosing_1", "Dosing_2", "Dosing_3", "Dosing_4"]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            for sa in by_net[names[i]]:
                for sb in by_net[names[j]]:
                    if sa["layer"] == sb["layer"]:
                        assert ar._seg_seg_clearance_ok(
                            (sa["start_mm"][0], sa["start_mm"][1]),
                            (sa["end_mm"][0], sa["end_mm"][1]),
                            (sb["start_mm"][0], sb["start_mm"][1]),
                            (sb["end_mm"][0], sb["end_mm"][1]),
                            0.30,
                        ), f"Bus nets {names[i]} and {names[j]} crossed/violated clearance!"


# ---------------------------------------------------------------------------
# 6. End-to-End autoroute_nets EMI Protection Reporting
# ---------------------------------------------------------------------------

def test_autoroute_nets_reports_emi_protection_in_process(tmp_path: Path, monkeypatch) -> None:
    _ensure_krt_imports()
    pcb_file = tmp_path / "emi_e2e.kicad_pcb"
    pcb_file.write_text(
        """(kicad_pcb (version 20241229) (generator "test")
  (general (thickness 1.6))
  (layers
    (0 "F.Cu" signal)
    (31 "B.Cu" signal)
    (44 "Edge.Cuts" user)
  )
  (net 0 "")
  (net 1 "I2C_SDA")
  (net 2 "GPIO_1")
  (net 3 "+5V")
  (net 4 "+3.3V")
  (net 5 "GND")
  (gr_rect (start 0 0) (end 40 30) (layer "Edge.Cuts") (stroke (width 0.1)))
  (footprint "Resistor_SMD:R_0603" (layer "F.Cu") (at 5 15)
    (property "Reference" "R1" (at 0 -1.5) (layer "F.SilkS"))
    (pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu" "F.Mask") (net 1 "I2C_SDA"))
  )
  (footprint "Resistor_SMD:R_0603" (layer "F.Cu") (at 35 15)
    (property "Reference" "R2" (at 0 -1.5) (layer "F.SilkS"))
    (pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu" "F.Mask") (net 1 "I2C_SDA"))
  )
  (footprint "Resistor_SMD:R_0603" (layer "F.Cu") (at 5 24)
    (property "Reference" "R3" (at 0 -1.5) (layer "F.SilkS"))
    (pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu" "F.Mask") (net 2 "GPIO_1"))
  )
  (footprint "Resistor_SMD:R_0603" (layer "F.Cu") (at 35 24)
    (property "Reference" "R4" (at 0 -1.5) (layer "F.SilkS"))
    (pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu" "F.Mask") (net 2 "GPIO_1"))
  )
  (footprint "Package_TO_SOT_SMD:SOT-223-3_TabPin2" (layer "F.Cu") (at 20 15)
    (property "Reference" "U2" (at 0 -2) (layer "F.SilkS"))
    (property "Value" "AMS1117-3.3" (at 0 2) (layer "F.Fab"))
    (pad "1" smd rect (at -2.3 -2.0) (size 0.9 1.2) (layers "F.Cu" "F.Mask") (net 5 "GND"))
    (pad "2" smd rect (at 0.0 -2.0) (size 0.9 1.2) (layers "F.Cu" "F.Mask") (net 4 "+3.3V"))
    (pad "3" smd rect (at 2.3 -2.0) (size 0.9 1.2) (layers "F.Cu" "F.Mask") (net 3 "+5V"))
  )
)
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb_file))
    ar.reset_autoroute_caches()

    res = json.loads(ar.autoroute_nets(["I2C_SDA", "GPIO_1"], fast=True, emi_avoidance=True))
    assert res["status"] == "ok", res
    assert res["engine"] == "router_session"
    assert res["failed_count"] == 0
    assert res["segments_added"] >= 2
    emi = res["emi_protection"]
    assert any(c["ref"] == "U2" and c["category"] == "ldo" for c in emi["noisy_components"])
    assert emi["sensitive_nets"] == ["I2C_SDA"]
    assert emi["emi_soft_zones"] >= 2
