"""Tests for Sprint C: Stackup parser, Impedance & IPC-2152 solvers, Reference-Plane Audit,
and Multi-Layer / MST Airwire Congestion Solver.
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace
from typing import Any

import pytest
from kipy.board_types import BoardLayer, Net, Track, Via, Zone, ZoneType
from kipy.proto.board import board_types_pb2
from kipy.util.units import from_mm

from tools import spatial_solvers, stackup_and_si
from tools.stackup_and_si import (
    STACKUP_SI_TOOLS,
    analyze_stackup_and_impedance,
    audit_reference_planes,
    microstrip_impedance_ohms,
    parse_board_stackup,
    solve_edge_coupled_diff_pair_mm,
    solve_ipc2152_trace_width_mm,
    solve_microstrip_width_mm,
    solve_stripline_width_mm,
    stripline_impedance_ohms,
)


# ---------------------------------------------------------------------------
# Lightweight fake board helpers using genuine kipy Track/Via/Net/Zone objects
# ---------------------------------------------------------------------------

_LAYER_ID_TO_NAME = {
    int(BoardLayer.BL_F_Cu): "F.Cu",
    int(BoardLayer.BL_In1_Cu): "In1.Cu",
    int(BoardLayer.BL_In2_Cu): "In2.Cu",
    int(BoardLayer.BL_B_Cu): "B.Cu",
    int(BoardLayer.BL_Edge_Cuts): "Edge.Cuts",
}
_NAME_TO_LAYER_ID = {v: k for k, v in _LAYER_ID_TO_NAME.items()}


def _make_net(code: int, name: str) -> Net:
    pb = board_types_pb2.Net()
    pb.code.value = code
    pb.name = name
    return Net(pb)


def _make_track(
    sx: float,
    sy: float,
    ex: float,
    ey: float,
    layer_name: str,
    net_name: str,
    width_mm: float = 0.2,
    net_code: int = 1,
) -> Track:
    pb = board_types_pb2.Track()
    pb.start.x_nm = from_mm(sx)
    pb.start.y_nm = from_mm(sy)
    pb.end.x_nm = from_mm(ex)
    pb.end.y_nm = from_mm(ey)
    pb.width.value_nm = from_mm(width_mm)
    pb.layer = _NAME_TO_LAYER_ID[layer_name]
    pb.net.name = net_name
    pb.net.code.value = net_code
    return Track(pb)


def _make_via(x: float, y: float, net_name: str, drill_mm: float = 0.3, dia_mm: float = 0.6, net_code: int = 1) -> Via:
    pb = board_types_pb2.Via()
    pb.position.x_nm = from_mm(x)
    pb.position.y_nm = from_mm(y)
    pb.pad_stack.drill.diameter.x_nm = from_mm(drill_mm)
    pb.pad_stack.drill.diameter.y_nm = from_mm(drill_mm)
    cl = pb.pad_stack.copper_layers.add()
    cl.layer = BoardLayer.BL_F_Cu
    cl.size.x_nm = from_mm(dia_mm)
    cl.size.y_nm = from_mm(dia_mm)
    pb.net.name = net_name
    pb.net.code.value = net_code
    return Via(pb)


def _make_zone(net_name: str, layers: list[str], rule_area: bool = False) -> Zone:
    pb = board_types_pb2.Zone()
    pb.name = f"zone_{net_name}"
    if rule_area:
        pb.type = board_types_pb2.ZoneType.ZT_RULE_AREA
    else:
        pb.type = board_types_pb2.ZoneType.ZT_COPPER
        pb.copper_settings.net.name = net_name
    for lyr in layers:
        pb.layers.append(_NAME_TO_LAYER_ID[lyr])
    return Zone(pb)


def _make_fp_with_pads(
    ref: str,
    x: float,
    y: float,
    pads_spec: list[tuple[str, float, float, str, bool]],
    layer_name: str = "F.Cu",
) -> Any:
    """Create lightweight footprint stub compatible with check_routing_congestion."""
    pads = []
    for pnum, px, py, net_name, is_pth in pads_spec:
        pads.append(
            SimpleNamespace(
                number=pnum,
                position=SimpleNamespace(x=from_mm(px), y=from_mm(py)),
                net=SimpleNamespace(name=net_name),
                pad_type=(
                    board_types_pb2.PadType.PT_PTH if is_pth else board_types_pb2.PadType.PT_SMD
                ),
                padstack=SimpleNamespace(
                    copper_layers=[SimpleNamespace(size=SimpleNamespace(x=from_mm(0.8), y=from_mm(0.8)))]
                ),
            )
        )
    return SimpleNamespace(
        position=SimpleNamespace(x=from_mm(x), y=from_mm(y)),
        layer=_NAME_TO_LAYER_ID[layer_name],
        definition=SimpleNamespace(pads=pads),
        reference_field=SimpleNamespace(text=SimpleNamespace(value=ref)),
    )


class _FakeBoard:
    def __init__(
        self,
        *,
        pcb_text: str = "",
        copper_layers: int | None = 4,
        tracks: list[Track] | None = None,
        vias: list[Via] | None = None,
        footprints: list[Any] | None = None,
        zones: list[Zone] | None = None,
        nets: list[Net] | None = None,
        bounds_mm: tuple[float, float, float, float] = (0.0, 0.0, 80.0, 60.0),
    ) -> None:
        self._pcb_text = pcb_text
        self._copper_layers = copper_layers
        self._tracks = tracks or []
        self._vias = vias or []
        self._footprints = footprints or []
        self._zones = zones or []
        self._nets = nets or []
        self._bounds = bounds_mm

    def get_as_string(self) -> str:
        return self._pcb_text

    def get_copper_layer_count(self) -> int:
        if self._copper_layers is None:
            raise AttributeError("not supported")
        return self._copper_layers

    def get_layer_name(self, layer_id: int) -> str:
        return _LAYER_ID_TO_NAME.get(int(layer_id), str(layer_id))

    def get_tracks(self) -> list[Track]:
        return list(self._tracks)

    def get_vias(self) -> list[Via]:
        return list(self._vias)

    def get_footprints(self) -> list[Any]:
        return list(self._footprints)

    def get_zones(self) -> list[Zone]:
        return list(self._zones)

    def get_nets(self) -> list[Net]:
        return list(self._nets)

    def get_shapes(self) -> list[Any]:
        return []


EXPLICIT_4L_STACKUP_PCB = """(kicad_pcb
\t(version 20260206)
\t(general (thickness 1.6))
\t(layers
\t\t(0 "F.Cu" signal)
\t\t(1 "In1.Cu" power)
\t\t(2 "In2.Cu" power)
\t\t(31 "B.Cu" signal)
\t)
\t(setup
\t\t(stackup
\t\t\t(layer "F.Mask" (type "Top Solder Mask") (thickness 0.01))
\t\t\t(layer "F.Cu" (type "copper") (thickness 0.035))
\t\t\t(layer "dielectric 1" (type "prepreg") (thickness 0.21) (material "FR4") (epsilon_r 4.4) (loss_tangent 0.02))
\t\t\t(layer "In1.Cu" (type "copper") (thickness 0.0175))
\t\t\t(layer "dielectric 2" (type "core") (thickness 1.065) (material "FR4") (epsilon_r 4.5) (loss_tangent 0.02))
\t\t\t(layer "In2.Cu" (type "copper") (thickness 0.0175))
\t\t\t(layer "dielectric 3" (type "prepreg") (thickness 0.105) (material "FR4") (epsilon_r 4.4)
\t\t\t\t(addsublayer (thickness 0.105) (material "FR4") (epsilon_r 4.4))
\t\t\t)
\t\t\t(layer "B.Cu" (type "copper") (thickness 0.035))
\t\t\t(layer "B.Mask" (type "Bottom Solder Mask") (thickness 0.01))
\t\t)
\t)
)
"""


# ---------------------------------------------------------------------------
# 1. Stackup Parser Tests
# ---------------------------------------------------------------------------

def test_parse_board_stackup_explicit_4l_with_sublayer() -> None:
    res = parse_board_stackup(EXPLICIT_4L_STACKUP_PCB, copper_layers=4)
    assert res["stackup_source"] == "board_file"
    assert res["copper_layer_count"] == 4
    assert res["copper_layers"] == ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
    assert res["outer_copper_mm"] == pytest.approx(0.035, abs=1e-4)
    assert res["outer_copper_oz"] == pytest.approx(1.0, abs=1e-3)
    assert res["inner_copper_mm"] == pytest.approx(0.0175, abs=1e-4)
    assert res["inner_copper_oz"] == pytest.approx(0.5, abs=1e-3)
    assert 1.55 <= res["total_thickness_mm"] <= 1.65

    f_cu = res["copper_layer_info"]["F.Cu"]
    assert f_cu["topology"] == "microstrip"
    assert f_cu["h_mm"] == pytest.approx(0.21, abs=1e-4)
    assert f_cu["epsilon_r"] == pytest.approx(4.4, abs=1e-3)
    assert f_cu["primary_ref_layer"] == "In1.Cu"

    b_cu = res["copper_layer_info"]["B.Cu"]
    assert b_cu["topology"] == "microstrip"
    # Multi-sublayer prepreg (0.105 + 0.105 = 0.21 mm)
    assert b_cu["h_mm"] == pytest.approx(0.21, abs=1e-4)
    assert b_cu["epsilon_r"] == pytest.approx(4.4, abs=1e-3)
    assert b_cu["primary_ref_layer"] == "In2.Cu"

    in1 = res["copper_layer_info"]["In1.Cu"]
    assert in1["topology"] == "stripline"
    assert in1["dielectric_above_mm"] == pytest.approx(0.21, abs=1e-4)
    assert in1["dielectric_below_mm"] == pytest.approx(1.065, abs=1e-4)


def test_parse_board_stackup_fallbacks_2l_and_4l() -> None:
    res_2l = parse_board_stackup("(kicad_pcb (version 20241229))", copper_layers=2)
    assert res_2l["stackup_source"] == "default_jlcpcb_2l"
    assert res_2l["copper_layer_count"] == 2
    assert res_2l["copper_layers"] == ["F.Cu", "B.Cu"]
    assert res_2l["inner_copper_mm"] is None
    assert res_2l["copper_layer_info"]["F.Cu"]["h_mm"] > 1.4
    assert res_2l["copper_layer_info"]["F.Cu"]["primary_ref_layer"] == "B.Cu"

    res_4l = parse_board_stackup("(kicad_pcb (version 20241229))", copper_layers=4)
    assert res_4l["stackup_source"] == "default_jlcpcb_4l"
    assert res_4l["copper_layer_count"] == 4
    assert res_4l["copper_layers"] == ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
    assert 0.20 <= res_4l["copper_layer_info"]["F.Cu"]["h_mm"] <= 0.22

    # Auto-detect 4 layers from (layers ...) even if caller passes default copper_layers=2
    pcb_4l_no_stackup = '(kicad_pcb (layers (0 "F.Cu" signal) (1 "In1.Cu" signal) (2 "In2.Cu" signal) (31 "B.Cu" signal)))'
    res_auto = parse_board_stackup(pcb_4l_no_stackup)
    assert res_auto["stackup_source"] == "default_jlcpcb_4l"
    assert res_auto["copper_layer_count"] == 4


# ---------------------------------------------------------------------------
# 2. Controlled-Impedance & IPC-2152 Physics Sanity Tests
# ---------------------------------------------------------------------------

def test_microstrip_50_ohm_and_diff_pairs_jlc_4l() -> None:
    # JLC 4L 0.21mm prepreg, er=4.4, 1oz copper -> 50 ohm microstrip is ~0.35-0.42 mm
    w50 = solve_microstrip_width_mm(50.0, h_mm=0.21, t_mm=0.035, er=4.4)
    assert 0.35 <= w50 <= 0.42, f"Expected 0.35..0.42 mm, got {w50}"
    z50_check = microstrip_impedance_ohms(w50, h_mm=0.21, t_mm=0.035, er=4.4)
    assert abs(z50_check - 50.0) < 0.1

    # 90 ohm USB differential pair at 0.15 mm gap
    d90 = solve_edge_coupled_diff_pair_mm(90.0, h_mm=0.21, gap_mm=0.15, t_mm=0.035, er=4.4, stripline=False)
    assert 0.22 <= d90["width_mm"] <= 0.33
    assert abs(d90["zdiff_ohms"] - 90.0) < 0.1
    assert d90["width_mm"] < w50

    # 100 ohm ETH/MIPI/LVDS differential pair at 0.15 mm gap -> narrower than 90 ohm
    d100 = solve_edge_coupled_diff_pair_mm(100.0, h_mm=0.21, gap_mm=0.15, t_mm=0.035, er=4.4, stripline=False)
    assert 0.17 <= d100["width_mm"] <= 0.26
    assert abs(d100["zdiff_ohms"] - 100.0) < 0.1
    assert d100["width_mm"] < d90["width_mm"]


def test_stripline_se_and_diff_pair() -> None:
    # Symmetric stripline h1=h2=0.25mm, 0.5oz copper, er=4.4 -> 50 ohm
    w50_sym = solve_stripline_width_mm(50.0, h1_mm=0.25, h2_mm=0.25, t_mm=0.0175, er=4.4)
    assert 0.16 <= w50_sym <= 0.26
    z_sym = stripline_impedance_ohms(w50_sym, 0.25, 0.25, t_mm=0.0175, er=4.4)
    assert abs(z_sym - 50.0) < 0.1

    # Offset stripline (JLC 4L inner layer: h1=0.21, h2=1.065) -> wider than symmetric h=0.21
    w50_off = solve_stripline_width_mm(50.0, h1_mm=0.21, h2_mm=1.065, t_mm=0.0175, er=4.4)
    z_off = stripline_impedance_ohms(w50_off, 0.21, 1.065, t_mm=0.0175, er=4.4)
    assert abs(z_off - 50.0) < 0.1
    assert w50_off > w50_sym

    # Edge-coupled 100 ohm stripline diff pair
    d100_sl = solve_edge_coupled_diff_pair_mm(
        100.0, h_mm=0.25, gap_mm=0.15, t_mm=0.0175, er=4.4, stripline=True, h2_mm=0.25
    )
    assert d100_sl["topology"] == "stripline"
    assert abs(d100_sl["zdiff_ohms"] - 100.0) < 0.1
    assert 0.10 <= d100_sl["width_mm"] <= 0.22


def test_ipc2152_outer_vs_inner_and_via_counts() -> None:
    out_1a = solve_ipc2152_trace_width_mm(1.0, copper_oz=1.0, temp_rise_c=10.0, internal=False)
    out_3a = solve_ipc2152_trace_width_mm(3.0, copper_oz=1.0, temp_rise_c=10.0, internal=False)
    out_5a = solve_ipc2152_trace_width_mm(5.0, copper_oz=1.0, temp_rise_c=10.0, internal=False)

    assert 0.25 <= out_1a["width_mm"] <= 0.36
    assert 1.25 <= out_3a["width_mm"] <= 1.50
    assert 2.60 <= out_5a["width_mm"] <= 2.95
    assert out_1a["min_vias_03mm"] == 1
    assert out_3a["min_vias_03mm"] == 2
    assert out_5a["min_vias_03mm"] == 4

    in_1a = solve_ipc2152_trace_width_mm(1.0, copper_oz=1.0, temp_rise_c=10.0, internal=True)
    in_3a = solve_ipc2152_trace_width_mm(3.0, copper_oz=1.0, temp_rise_c=10.0, internal=True)
    # Internal layers dissipate less heat (k=0.024 vs 0.048 -> ~2.6x wider for same oz)
    assert in_1a["width_mm"] > 2.4 * out_1a["width_mm"]
    assert in_3a["width_mm"] > 2.4 * out_3a["width_mm"]


def test_analyze_stackup_and_impedance_tool_compact_json(monkeypatch) -> None:
    fake_board = _FakeBoard(pcb_text=EXPLICIT_4L_STACKUP_PCB, copper_layers=4)
    monkeypatch.setattr(stackup_and_si, "connect", lambda: (None, fake_board))

    raw = analyze_stackup_and_impedance(
        target_se_ohms=50.0,
        target_diff_ohms=90.0,
        diff_gap_mm=0.15,
        current_amps=2.5,
        temp_rise_c=10.0,
    )
    assert "\n" not in raw and ": " not in raw  # compact JSON
    res = json.loads(raw)
    assert res["status"] == "ok"
    assert res["stackup_source"] == "board_file"
    assert res["copper_layer_count"] == 4
    assert 0.35 <= res["impedance_by_layer"]["F.Cu"]["se_50_ohm_width_mm"] <= 0.42
    assert res["impedance_by_layer"]["In1.Cu"]["topology"] == "stripline"
    assert any(row["current_amps"] == 2.5 for row in res["ipc2152_table"])
    assert res["custom_current"]["outer"]["min_vias_03mm"] == 2
    assert set(STACKUP_SI_TOOLS) == {analyze_stackup_and_impedance, audit_reference_planes}


# ---------------------------------------------------------------------------
# 3. Reference-Plane Split & Return-Via Audit Tests
# ---------------------------------------------------------------------------

def _make_split_in1_gnd_pcb(gap_x0: float = 48.0, gap_x1: float = 52.0) -> str:
    """4L PCB S-expr with two In1.Cu GND filled_polygons separated by a split [gap_x0, gap_x1]."""
    return f"""(kicad_pcb
\t(version 20260206)
\t(layers (0 "F.Cu" signal) (1 "In1.Cu" power) (2 "In2.Cu" power) (31 "B.Cu" signal))
\t(setup
\t\t(stackup
\t\t\t(layer "F.Cu" (type "copper") (thickness 0.035))
\t\t\t(layer "dielectric 1" (type "prepreg") (thickness 0.21) (epsilon_r 4.4))
\t\t\t(layer "In1.Cu" (type "copper") (thickness 0.0175))
\t\t\t(layer "dielectric 2" (type "core") (thickness 1.065) (epsilon_r 4.5))
\t\t\t(layer "In2.Cu" (type "copper") (thickness 0.0175))
\t\t\t(layer "dielectric 3" (type "prepreg") (thickness 0.21) (epsilon_r 4.4))
\t\t\t(layer "B.Cu" (type "copper") (thickness 0.035))
\t\t)
\t)
\t(zone (net 1) (net_name "GND") (layer "In1.Cu")
\t\t(filled_polygon (layer "In1.Cu")
\t\t\t(pts (xy 0 0) (xy {gap_x0} 0) (xy {gap_x0} 60) (xy 0 60))
\t\t)
\t\t(filled_polygon (layer "In1.Cu")
\t\t\t(pts (xy {gap_x1} 0) (xy 100 0) (xy 100 60) (xy {gap_x1} 60))
\t\t)
\t)
)
"""


def test_audit_reference_planes_flags_split_crossing_and_missing_return_via(monkeypatch) -> None:
    pcb_text = _make_split_in1_gnd_pcb(48.0, 52.0)  # 4 mm split in In1.Cu GND
    tracks = [
        # High-speed USB_DP trace on F.Cu crossing the 4mm In1.Cu GND split at y=30
        _make_track(30.0, 30.0, 70.0, 30.0, "F.Cu", "USB_DP", net_code=2),
        # Continuation on B.Cu after via at (70, 30)
        _make_track(70.0, 30.0, 80.0, 30.0, "B.Cu", "USB_DP", net_code=2),
    ]
    vias = [
        # Signal via at (70, 30) with distant GND via 12mm away -> FAIL
        _make_via(70.0, 30.0, "USB_DP", net_code=2),
        _make_via(82.0, 30.0, "GND", net_code=1),
    ]
    fake_board = _FakeBoard(
        pcb_text=pcb_text,
        copper_layers=4,
        tracks=tracks,
        vias=vias,
        nets=[_make_net(1, "GND"), _make_net(2, "USB_DP")],
    )
    monkeypatch.setattr(stackup_and_si, "connect", lambda: (None, fake_board))

    raw = audit_reference_planes(return_via_radius_mm=2.5)
    assert "\n" not in raw and ": " not in raw  # compact JSON
    res = json.loads(raw)

    assert res["verdict"] == "FAIL"
    assert "USB_DP" in res["checked_nets"]
    assert res["void_crossing_count"] == 1
    vc = res["void_crossings"][0]
    assert vc["net"] == "USB_DP"
    assert vc["layer"] == "F.Cu"
    assert vc["ref_layer"] == "In1.Cu"
    assert vc["void_span_mm"] == pytest.approx(4.0, abs=0.05)
    assert vc["pos_mm"] == [pytest.approx(50.0, abs=0.1), pytest.approx(30.0, abs=0.1)]

    assert res["missing_return_via_count"] == 1
    mv = res["missing_return_vias"][0]
    assert mv["net"] == "USB_DP"
    assert mv["pos_mm"] == [70.0, 30.0]
    assert mv["nearest_gnd_via_mm"] == pytest.approx(12.0, abs=0.05)


def test_audit_reference_planes_passes_over_solid_plane_with_nearby_gnd_via(monkeypatch) -> None:
    pcb_text = _make_split_in1_gnd_pcb(48.0, 52.0)
    tracks = [
        # Stays completely on the left side (x: 10..40) over solid In1.Cu GND plane
        _make_track(10.0, 20.0, 40.0, 20.0, "F.Cu", "USB_DP", net_code=2),
    ]
    vias = [
        _make_via(40.0, 20.0, "USB_DP", net_code=2),
        # Return-path GND via within 1.5 mm -> PASS
        _make_via(41.2, 20.5, "GND", net_code=1),
    ]
    fake_board = _FakeBoard(
        pcb_text=pcb_text,
        copper_layers=4,
        tracks=tracks,
        vias=vias,
        nets=[_make_net(1, "GND"), _make_net(2, "USB_DP")],
    )
    monkeypatch.setattr(stackup_and_si, "connect", lambda: (None, fake_board))

    res = json.loads(audit_reference_planes(return_via_radius_mm=2.5))
    assert res["verdict"] == "PASS"
    assert res["void_crossing_count"] == 0
    assert res["missing_return_via_count"] == 0


def test_audit_reference_planes_ignores_tiny_sub_08mm_void(monkeypatch) -> None:
    # 0.5 mm anti-pad clearance should NOT trigger >= 0.8 mm split crossing
    pcb_text = _make_split_in1_gnd_pcb(49.75, 50.25)
    tracks = [_make_track(30.0, 30.0, 70.0, 30.0, "F.Cu", "SPI_CLK", net_code=2)]
    fake_board = _FakeBoard(
        pcb_text=pcb_text,
        copper_layers=4,
        tracks=tracks,
        vias=[],
        nets=[_make_net(1, "GND"), _make_net(2, "SPI_CLK")],
    )
    monkeypatch.setattr(stackup_and_si, "connect", lambda: (None, fake_board))

    res = json.loads(audit_reference_planes())
    assert res["verdict"] == "PASS"
    assert res["void_crossing_count"] == 0


# ---------------------------------------------------------------------------
# 4. Upgraded check_routing_congestion Tests
# ---------------------------------------------------------------------------

def _setup_congestion_board(
    monkeypatch,
    *,
    copper_layers: int | None,
    tracks: list[Track] | None = None,
    vias: list[Via] | None = None,
    zones: list[Zone] | None = None,
) -> dict[str, Any]:
    # 4 footprints creating an X crossing between SIG_A and SIG_B, plus GND pads (skipped when GND zone exists)
    fps = [
        _make_fp_with_pads("U1", 10.0, 10.0, [("1", 10.0, 10.0, "SIG_A", False), ("2", 12.0, 10.0, "GND", False)]),
        _make_fp_with_pads("U2", 70.0, 50.0, [("1", 70.0, 50.0, "SIG_A", False), ("2", 68.0, 50.0, "GND", False)]),
        _make_fp_with_pads("U3", 10.0, 50.0, [("1", 10.0, 50.0, "SIG_B", False), ("2", 12.0, 50.0, "GND", False)]),
        _make_fp_with_pads("U4", 70.0, 10.0, [("1", 70.0, 10.0, "SIG_B", False), ("2", 68.0, 10.0, "GND", False)]),
    ]
    board = _FakeBoard(
        copper_layers=copper_layers,
        tracks=tracks or [],
        vias=vias or [],
        footprints=fps,
        zones=zones or [],
        bounds_mm=(0.0, 0.0, 80.0, 60.0),
    )
    monkeypatch.setattr(spatial_solvers, "connect", lambda: (None, board))
    monkeypatch.setattr(
        spatial_solvers,
        "load_project_rules_dict",
        lambda _b: {"rules": {"min_track_width_mm": 0.2, "min_clearance_mm": 0.2}},
    )
    monkeypatch.setattr(spatial_solvers, "get_board_bounds_mm", lambda _b: (0.0, 0.0, 80.0, 60.0))
    monkeypatch.setattr(
        spatial_solvers,
        "mm_to_uv",
        lambda _b, x, y: (round(100.0 * x / 80.0, 2), round(100.0 * y / 60.0, 2)),
    )
    raw = spatial_solvers.check_routing_congestion(grid_cols=4, grid_rows=3)
    assert "\n" not in raw and ": " not in raw  # compact JSON
    return json.loads(raw)


def test_check_routing_congestion_counts_crossed_mst_airwires_and_skips_gnd_zone(monkeypatch) -> None:
    gnd_zone = _make_zone("GND", ["In1.Cu"])
    res = _setup_congestion_board(monkeypatch, copper_layers=4, zones=[gnd_zone])

    # Legacy keys preserved
    for key in ("verdict", "grid", "cell_size_mm", "rule_pitch_mm", "peak_utilization_pct", "hotspots"):
        assert key in res

    assert res["copper_layers"] == 4
    # SIG_A (1 airwire) + SIG_B (1 airwire); GND skipped because GND zone exists
    assert res["unrouted_airwires"] == 2
    assert res["airwire_crossings"] >= 1
    assert res["top_crossing_net_pairs"]
    assert res["top_crossing_net_pairs"][0]["nets"] == ["SIG_A", "SIG_B"]
    assert res["top_crossing_net_pairs"][0]["crossings"] == 1
    # Hotspots reflect airwire demand even before any tracks are routed!
    assert any(h["airwires"] >= 1 for h in res["hotspots"])
    assert res["peak_utilization_pct"] > 0.0


def test_check_routing_congestion_uses_real_4l_capacity_vs_2l(monkeypatch) -> None:
    gnd_zone = _make_zone("GND", ["In1.Cu"])
    res_2l = _setup_congestion_board(monkeypatch, copper_layers=2, zones=[gnd_zone])
    res_4l = _setup_congestion_board(monkeypatch, copper_layers=4, zones=[gnd_zone])

    assert res_2l["copper_layers"] == 2
    assert res_4l["copper_layers"] == 4
    # 4-layer board has 2x the routing channel capacity of 2-layer -> ~half the utilization
    assert res_4l["peak_utilization_pct"] < res_2l["peak_utilization_pct"]
    ratio = res_2l["peak_utilization_pct"] / max(res_4l["peak_utilization_pct"], 1e-6)
    assert 1.8 <= ratio <= 2.2, f"Expected ~2x capacity ratio between 2L and 4L, got {ratio}"


def test_check_routing_congestion_clears_airwires_once_routed(monkeypatch) -> None:
    gnd_zone = _make_zone("GND", ["In1.Cu"])
    routed_tracks = [
        _make_track(10.0, 10.0, 70.0, 50.0, "F.Cu", "SIG_A", net_code=2),
        _make_track(10.0, 50.0, 70.0, 10.0, "B.Cu", "SIG_B", net_code=3),
    ]
    # Without vias, B.Cu track cannot connect F.Cu SMD pads -> SIG_B still unrouted
    res_no_vias = _setup_congestion_board(monkeypatch, copper_layers=4, tracks=routed_tracks, zones=[gnd_zone])
    assert res_no_vias["unrouted_airwires"] == 1

    # With vias bridging F.Cu SMD pads to B.Cu track -> fully routed (0 airwires)
    sig_b_vias = [
        _make_via(10.0, 50.0, "SIG_B", net_code=3),
        _make_via(70.0, 10.0, "SIG_B", net_code=3),
    ]
    res = _setup_congestion_board(
        monkeypatch, copper_layers=4, tracks=routed_tracks, vias=sig_b_vias, zones=[gnd_zone]
    )
    assert res["unrouted_airwires"] == 0
    assert res["airwire_crossings"] == 0
    assert res["top_crossing_net_pairs"] == []
    assert any(h["tracks"] >= 1 for h in res["hotspots"])


def test_check_routing_congestion_fallback_layer_count_when_api_missing(monkeypatch) -> None:
    # Simulate a board without get_copper_layer_count(): infers 4 layers from tracks/zones
    tracks = [
        _make_track(10.0, 10.0, 20.0, 10.0, "F.Cu", "SIG_A"),
        _make_track(10.0, 50.0, 20.0, 50.0, "B.Cu", "SIG_B"),
    ]
    zones = [
        _make_zone("GND", ["In1.Cu"]),
        _make_zone("+3.3V", ["In2.Cu"]),
    ]
    res = _setup_congestion_board(monkeypatch, copper_layers=None, tracks=tracks, zones=zones)
    assert res["copper_layers"] == 4
