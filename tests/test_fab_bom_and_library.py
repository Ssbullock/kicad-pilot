"""Unit & end-to-end tests for Sprint C: JLCPCB BOM generation, CPL rotation offsets, and KiCad library lookup.

Runs 100% deterministically on CI runners without KiCad installed by using synthetic
`.kicad_pcb`, `.kicad_sch`, `.kicad_sym`, `.pretty/*.kicad_mod`, and `sym-lib-table` fixtures.
"""

from __future__ import annotations

import csv
import json
import zipfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import library_lookup, pcb_advanced


# ---------------------------------------------------------------------------
# 1. JLCPCB BOM Grouping, Natural Sorting, LCSC Extraction & Exclusions
# ---------------------------------------------------------------------------

def test_bom_grouping_natural_sorting_lcsc_and_exclusions() -> None:
    parts = [
        {
            "ref": "C10",
            "value": "100nF",
            "footprint": "Capacitor_SMD:C_0603_1608Metric",
            "properties": {"LCSC": "C14663"},
        },
        {
            "ref": "C2",
            "value": "100nF",
            "footprint": "Capacitor_SMD:C_0603_1608Metric",
            "properties": {"LCSC Part #": "c14663"},  # lowercase normalized
        },
        {
            "ref": "C1",
            "value": "100nF",
            "footprint": "Capacitor_SMD:C_0603_1608Metric",
            "properties": {"LCSC_Part": "C14663"},
        },
        {
            "ref": "R1",
            "value": "10k",
            "footprint": "Resistor_SMD:R_0603_1608Metric",
            "properties": {"JLC": "C25804"},
        },
        {
            "ref": "R2",
            "value": "4.7k",
            "footprint": "Resistor_SMD:R_0603_1608Metric",
            "properties": {"LCSC": "N/A", "MPN": "RC0603FR-074K7L"},  # invalid LCSC -> missing!
        },
        {
            "ref": "U1",
            "value": "AMS1117-3.3",
            "footprint": "Package_TO_SOT_SMD:SOT-223-3_TabPin2",
            "properties": {"PartNumber": "C6186"},
        },
        {
            "ref": "U2",
            "value": "ESP32-S3",
            "footprint": "RF_Module:ESP32-S3-WROOM-1",
            "properties": {},  # missing LCSC
        },
        # Excluded mechanical / non-BOM / DNP items
        {
            "ref": "H1",
            "value": "MountingHole",
            "footprint": "MountingHole:MountingHole_3.2mm_M3",
            "properties": {},
        },
        {
            "ref": "MH2",
            "value": "M3",
            "footprint": "Custom:Hole_3.2mm",
            "properties": {},
        },
        {
            "ref": "TP1",
            "value": "3V3",
            "footprint": "TestPoint:TestPoint_Pad_D1.5mm",
            "properties": {},
        },
        {
            "ref": "FID1",
            "value": "Fiducial",
            "footprint": "Fiducial:Fiducial_1mm_Mask2mm",
            "properties": {},
        },
        {
            "ref": "LOGO1",
            "value": "OSHW",
            "footprint": "Symbol:OSHW-Logo_SilkScreen",
            "properties": {},
        },
        {
            "ref": "R99",
            "value": "0R",
            "footprint": "Resistor_SMD:R_0603_1608Metric",
            "dnp": True,
            "properties": {"LCSC": "C21189"},
        },
        {
            "ref": "C99",
            "value": "10uF DNP",
            "footprint": "Capacitor_SMD:C_0805_2012Metric",
            "properties": {},
        },
        {
            "ref": "J9",
            "value": "DebugHdr",
            "footprint": "Connector_PinHeader_2.54mm:PinHeader_1x04",
            "exclude_from_bom": True,
            "properties": {},
        },
    ]

    res = pcb_advanced.build_jlcpcb_bom_rows(parts)
    assert res["bom_unique_lines"] == 5
    assert res["bom_total_parts"] == 7
    assert res["missing_lcsc_refs"] == ["R2", "U2"]
    assert res["excluded_non_bom_refs"] == ["C99", "FID1", "H1", "J9", "LOGO1", "MH2", "R99", "TP1"]

    by_designator = {r["Designator"]: r for r in res["rows"]}
    assert "C1,C2,C10" in by_designator
    assert by_designator["C1,C2,C10"] == {
        "Comment": "100nF",
        "Designator": "C1,C2,C10",
        "Footprint": "C_0603_1608Metric",
        "LCSC Part #": "C14663",
        "_qty": 3,
    }
    assert by_designator["R1"]["LCSC Part #"] == "C25804"
    assert by_designator["U1"]["LCSC Part #"] == "C6186"
    assert by_designator["R2"]["LCSC Part #"] == ""


def test_parse_pcb_footprints_extracts_attrs_and_lcsc_properties() -> None:
    sample_pcb = """(kicad_pcb (version 20240108)
  (footprint "Resistor_SMD:R_0603_1608Metric"
    (layer "F.Cu")
    (attr smd)
    (property "Reference" "R1" (at 0 0 0))
    (property "Value" "10k" (at 0 0 0))
    (property "LCSC Part #" "C25804" (at 0 0 0))
  )
  (footprint "Resistor_SMD:R_0603_1608Metric"
    (layer "F.Cu")
    (attr smd dnp)
    (property "Reference" "R2" (at 0 0 0))
    (property "Value" "0R" (at 0 0 0))
  )
  (footprint "MountingHole:MountingHole_3.2mm_M3"
    (layer "F.Cu")
    (attr exclude_from_pos_files exclude_from_bom)
    (property "Reference" "H1" (at 0 0 0))
    (property "Value" "M3" (at 0 0 0))
  )
)"""
    parsed = pcb_advanced._parse_pcb_footprints_for_bom(sample_pcb)
    by_ref = {p["ref"]: p for p in parsed}
    assert set(by_ref) == {"R1", "R2", "H1"}
    assert by_ref["R1"]["dnp"] is False
    assert by_ref["R1"]["properties"]["LCSC Part #"] == "C25804"
    assert by_ref["R2"]["dnp"] is True
    assert by_ref["H1"]["exclude_from_bom"] is True


# ---------------------------------------------------------------------------
# 2. JLCPCB CPL Rotation Offsets & Bottom-Layer Mirroring
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("footprint", "kicad_rot", "layer", "expected_rot", "expected_offset"),
    [
        ("Package_TO_SOT_SMD:SOT-23", 0.0, "Top", 180.0, 180),
        ("Package_TO_SOT_SMD:SOT-23-5", 90.0, "Top", 270.0, 180),
        ("Package_TO_SOT_SMD:SOT-223-3_TabPin2", 180.0, "Top", 0.0, 180),
        ("Package_SO:SOIC-8_3.9x4.9mm_P1.27mm", 0.0, "Top", 270.0, 270),
        ("Package_SO:TSSOP-16_4.4x5mm_P0.65mm", 90.0, "Top", 0.0, 270),
        ("Package_QFP:LQFP-48_7x7mm_P0.5mm", 180.0, "Top", 90.0, 270),
        ("Package_DFN_QFN:QFN-32-1EP_5x5mm_P0.5mm", 0.0, "Top", 270.0, 270),
        ("Diode_SMD:D_SOD-123", 90.0, "Top", 270.0, 180),
        ("Diode_SMD:D_SMA", 0.0, "Top", 180.0, 180),
        ("LED_SMD:LED_0805_2012Metric", 90.0, "Top", 270.0, 180),
        ("Connector_USB:USB_C_Receptacle_HRO_TYPE-C-31-M-12", 0.0, "Top", 180.0, 180),
        ("Resistor_SMD:R_0603_1608Metric", 90.0, "Top", 90.0, 0),
        ("Capacitor_SMD:C_0805_2012Metric", 0.0, "Top", 0.0, 0),
        # Bottom-layer mirroring normalization (-rot) % 360 + offset
        ("Resistor_SMD:R_0603_1608Metric", 90.0, "Bottom", 270.0, 0),
        ("Package_TO_SOT_SMD:SOT-23", 90.0, "Bottom", 90.0, 180),
        ("Package_SO:SOIC-8_3.9x4.9mm_P1.27mm", 90.0, "Bottom", 180.0, 270),
    ],
)
def test_cpl_rotation_offsets_and_bottom_layer(
    footprint: str,
    kicad_rot: float,
    layer: str,
    expected_rot: float,
    expected_offset: int,
) -> None:
    rot, offset = pcb_advanced.compute_jlcpcb_cpl_rotation(footprint, kicad_rot, layer)
    assert offset == expected_offset
    assert rot == pytest.approx(expected_rot)


# ---------------------------------------------------------------------------
# 3. KiCad Library Lookup: Discovery, Search & Symbol Inspection w/ (extends)
# ---------------------------------------------------------------------------

_DEVICE_SYM = """(kicad_symbol_lib (version 20231120) (generator "kicad_symbol_editor")
  (symbol "R" (pin_numbers hide) (pin_names (offset 0)) (in_bom yes) (on_board yes)
    (property "Reference" "R" (at 2.032 0 90))
    (property "Value" "R" (at 0 0 90))
    (property "Footprint" "" (at -1.778 0 90))
    (property "Datasheet" "~" (at 0 0 0))
    (property "Description" "Resistor" (at 0 0 0))
    (property "ki_keywords" "R res resistor" (at 0 0 0))
    (symbol "R_0_1"
      (rectangle (start -1.016 -2.54) (end 1.016 2.54))
    )
    (symbol "R_1_1"
      (pin passive line (at 0 3.81 270) (length 1.27)
        (name "~" (effects (font (size 1.27 1.27))))
        (number "1" (effects (font (size 1.27 1.27))))
      )
      (pin passive line (at 0 -3.81 90) (length 1.27)
        (name "~" (effects (font (size 1.27 1.27))))
        (number "2" (effects (font (size 1.27 1.27))))
      )
    )
  )
  (symbol "C" (in_bom yes) (on_board yes)
    (property "Reference" "C" (at 0.635 2.54 0))
    (property "Value" "C" (at 0.635 -2.54 0))
    (property "Footprint" "" (at 0 0 0))
    (property "Datasheet" "~" (at 0 0 0))
    (property "Description" "Unpolarized capacitor" (at 0 0 0))
    (property "ki_keywords" "cap capacitor" (at 0 0 0))
    (symbol "C_1_1"
      (pin passive line (at 0 3.81 270) (length 2.794) (name "~") (number "1"))
      (pin passive line (at 0 -3.81 90) (length 2.794) (name "~") (number "2"))
    )
  )
)
"""

_REGULATOR_SYM = """(kicad_symbol_lib (version 20231120) (generator "kicad_symbol_editor")
  (symbol "AP1117-15" (in_bom yes) (on_board yes)
    (property "Reference" "U" (at -3.81 3.175 0))
    (property "Value" "AP1117-15" (at 0 3.175 0))
    (property "Footprint" "Package_TO_SOT_SMD:SOT-223-3_TabPin2" (at 0 5.08 0))
    (property "Datasheet" "https://example.com/ap1117.pdf" (at 0 0 0))
    (property "Description" "1A Low Dropout regulator, positive, 1.5V fixed output, SOT-223" (at 0 0 0))
    (property "ki_keywords" "linear regulator ldo fixed positive" (at 0 0 0))
    (property "BaseOnlyProp" "InheritedVal" (at 0 0 0))
    (symbol "AP1117-15_0_1"
      (rectangle (start -5.08 -2.54) (end 5.08 2.54))
    )
    (symbol "AP1117-15_1_1"
      (pin power_in line (at 0 -7.62 90) (length 2.54) (name "GND") (number "1"))
      (pin power_out line (at 7.62 0 180) (length 2.54) (name "VO") (number "2"))
      (pin power_in line (at -7.62 0 0) (length 2.54) (name "VI") (number "3"))
    )
  )
  (symbol "AMS1117-3.3"
    (extends "AP1117-15")
    (property "Reference" "U" (at -3.81 3.175 0))
    (property "Value" "AMS1117-3.3" (at 0 3.175 0))
    (property "Footprint" "Package_TO_SOT_SMD:SOT-223-3_TabPin2" (at 0 5.08 0))
    (property "Datasheet" "https://example.com/ams1117.pdf" (at 0 0 0))
    (property "Description" "1A Low Dropout regulator, positive, 3.3V fixed output (SOT-223)" (at 0 0 0))
    (property "ki_keywords" "linear regulator ldo 3.3v fixed positive" (at 0 0 0))
  )
)
"""

_PROJECT_CUSTOM_SYM = """(kicad_symbol_lib (version 20231120)
  (symbol "HydroSensor_Custom" (in_bom yes) (on_board yes)
    (property "Reference" "U" (at 0 0 0))
    (property "Value" "HydroSensor_Custom" (at 0 0 0))
    (property "Footprint" "LocalFP:Sensor_Module_4Pin" (at 0 0 0))
    (property "Datasheet" "https://example.com/hydro.pdf" (at 0 0 0))
    (property "Description" "Custom hydroponics EC/pH front-end" (at 0 0 0))
    (symbol "HydroSensor_Custom_1_1"
      (pin power_in line (at -5.08 2.54 0) (length 2.54) (name "VCC") (number "1"))
      (pin output line (at 5.08 2.54 180) (length 2.54) (name "OUT") (number "2"))
    )
  )
)
"""


@pytest.fixture()
def synthetic_kicad_libs(tmp_path: Path, monkeypatch):
    sym_dir = tmp_path / "sys_symbols"
    fp_dir = tmp_path / "sys_footprints"
    proj_dir = tmp_path / "project"
    sym_dir.mkdir()
    fp_dir.mkdir()
    proj_dir.mkdir()

    (sym_dir / "Device.kicad_sym").write_text(_DEVICE_SYM, encoding="utf-8")
    (sym_dir / "Regulator_Linear.kicad_sym").write_text(_REGULATOR_SYM, encoding="utf-8")

    res_pretty = fp_dir / "Resistor_SMD.pretty"
    res_pretty.mkdir()
    (res_pretty / "R_0603_1608Metric.kicad_mod").write_text("(footprint \"R_0603_1608Metric\")\n", encoding="utf-8")
    (res_pretty / "R_0805_2012Metric.kicad_mod").write_text("(footprint \"R_0805_2012Metric\")\n", encoding="utf-8")

    sot_pretty = fp_dir / "Package_TO_SOT_SMD.pretty"
    sot_pretty.mkdir()
    (sot_pretty / "SOT-223-3_TabPin2.kicad_mod").write_text("(footprint \"SOT-223-3_TabPin2\")\n", encoding="utf-8")

    # Project-local sym-lib-table & fp-lib-table using ${KIPRJMOD}
    local_libs = proj_dir / "local_libs"
    local_libs.mkdir()
    (local_libs / "custom_parts.kicad_sym").write_text(_PROJECT_CUSTOM_SYM, encoding="utf-8")
    local_fp = local_libs / "SensorFP.pretty"
    local_fp.mkdir()
    (local_fp / "Sensor_Module_4Pin.kicad_mod").write_text("(footprint \"Sensor_Module_4Pin\")\n", encoding="utf-8")

    (proj_dir / "sym-lib-table").write_text(
        '(sym_lib_table\n'
        '  (lib (name "ProjectCustom")(type "KiCad")(uri "${KIPRJMOD}/local_libs/custom_parts.kicad_sym"))\n'
        '  (lib (name "DisabledLib")(type "KiCad")(uri "${KIPRJMOD}/local_libs/custom_parts.kicad_sym")(disabled))\n'
        ')\n',
        encoding="utf-8",
    )
    (proj_dir / "fp-lib-table").write_text(
        '(fp_lib_table\n'
        '  (lib (name "LocalFP")(type "KiCad")(uri "${KIPRJMOD}/local_libs/SensorFP.pretty"))\n'
        ')\n',
        encoding="utf-8",
    )

    real_discover = library_lookup.discover_kicad_library_dirs
    monkeypatch.setattr(
        library_lookup,
        "discover_kicad_library_dirs",
        lambda **kw: real_discover(
            project_dir=proj_dir,
            extra_symbol_dirs=[sym_dir],
            extra_footprint_dirs=[fp_dir],
            include_system=False,
        ),
    )
    return SimpleNamespace(sym_dir=sym_dir, fp_dir=fp_dir, proj_dir=proj_dir)


def test_search_kicad_libraries_symbols_footprints_and_project_tables(synthetic_kicad_libs) -> None:
    # 1. Exact lib_id search
    raw = library_lookup.search_kicad_libraries("Device:R", kind="both", limit=10)
    assert ": " not in raw  # compact JSON
    res = json.loads(raw)
    assert res["status"] == "ok"
    assert res["symbols"][0]["lib_id"] == "Device:R"
    assert res["symbols"][0]["pin_count"] == 2
    assert res["symbols"][0]["description"] == "Resistor"
    assert len(res["library_roots_searched"]) >= 2

    # 2. Multi-token search hitting Description/ki_keywords + inherited pin_count on (extends) symbol
    res_ldo = json.loads(library_lookup.search_kicad_libraries("ldo 3.3v", kind="symbol"))
    assert res_ldo["footprints"] == []
    assert len(res_ldo["symbols"]) == 1
    ams = res_ldo["symbols"][0]
    assert ams["lib_id"] == "Regulator_Linear:AMS1117-3.3"
    assert ams["pin_count"] == 3  # inherited from AP1117-15!
    assert ams["footprint"] == "Package_TO_SOT_SMD:SOT-223-3_TabPin2"

    # 3. Footprint-only search
    res_fp = json.loads(library_lookup.search_kicad_libraries("0603", kind="footprint"))
    assert res_fp["symbols"] == []
    assert [f["fp_id"] for f in res_fp["footprints"]] == ["Resistor_SMD:R_0603_1608Metric"]
    assert Path(res_fp["footprints"][0]["path"]).is_file()

    # 4. Project-local sym-lib-table / fp-lib-table entries discovered, disabled skipped
    res_proj = json.loads(library_lookup.search_kicad_libraries("HydroSensor"))
    assert [s["lib_id"] for s in res_proj["symbols"]] == ["ProjectCustom:HydroSensor_Custom"]
    res_lfp = json.loads(library_lookup.search_kicad_libraries("Sensor_Module", kind="footprint"))
    assert [f["fp_id"] for f in res_lfp["footprints"]] == ["LocalFP:Sensor_Module_4Pin"]


def test_inspect_library_symbol_base_and_extends_inheritance(synthetic_kicad_libs) -> None:
    # Base symbol without extends
    raw_r = library_lookup.inspect_library_symbol("Device:R", include_sexpr=True)
    assert ": " not in raw_r  # compact JSON
    r = json.loads(raw_r)
    assert r["status"] == "ok"
    assert r["lib_id"] == "Device:R"
    assert r["extends"] is None
    assert r["pin_count"] == 2
    assert r["pins"] == [
        {"number": "1", "name": "~", "type": "passive", "x_mm": 0.0, "y_mm": 3.81, "angle_deg": 270.0},
        {"number": "2", "name": "~", "type": "passive", "x_mm": 0.0, "y_mm": -3.81, "angle_deg": 90.0},
    ]
    assert r["properties"]["Reference"] == "R"
    assert '(symbol "R"' in r["sexpr"]

    # Derived symbol using (extends "AP1117-15")
    ams = json.loads(library_lookup.inspect_library_symbol("Regulator_Linear:AMS1117-3.3", include_sexpr=True))
    assert ams["status"] == "ok"
    assert ams["extends"] == "AP1117-15"
    assert ams["pin_count"] == 3
    assert [(p["number"], p["name"], p["type"]) for p in ams["pins"]] == [
        ("1", "GND", "power_in"),
        ("2", "VO", "power_out"),
        ("3", "VI", "power_in"),
    ]
    assert ams["pins"][0]["x_mm"] == 0.0 and ams["pins"][0]["y_mm"] == -7.62 and ams["pins"][0]["angle_deg"] == 90.0
    # Child properties override base while base-only properties are inherited
    assert ams["properties"]["Value"] == "AMS1117-3.3"
    assert ams["properties"]["Datasheet"] == "https://example.com/ams1117.pdf"
    assert "3.3V" in ams["properties"]["Description"]
    assert ams["properties"]["BaseOnlyProp"] == "InheritedVal"
    # Flattened sexpr is self-contained (no `(extends ...)`, sub-units renamed to AMS1117-3.3_*)
    assert "(extends" not in ams["sexpr"]
    assert '(symbol "AMS1117-3.3"' in ams["sexpr"]
    assert '(symbol "AMS1117-3.3_0_1"' in ams["sexpr"]
    assert '(symbol "AMS1117-3.3_1_1"' in ams["sexpr"]
    assert '(symbol "AP1117-15_' not in ams["sexpr"]

    # Error handling
    assert json.loads(library_lookup.inspect_library_symbol("NoColon"))["status"] == "error"
    assert json.loads(library_lookup.inspect_library_symbol("MissingLib:Foo"))["status"] == "error"
    assert json.loads(library_lookup.inspect_library_symbol("Device:NoSuchPart"))["status"] == "error"


# ---------------------------------------------------------------------------
# 4. End-to-End export_jlcpcb_fab on Mocked Synthetic Board + Schematic
# ---------------------------------------------------------------------------

def test_export_jlcpcb_fab_end_to_end_bom_and_cpl_rotations(tmp_path: Path, monkeypatch) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    pcb_path = proj / "demo.kicad_pcb"
    sch_path = proj / "demo.kicad_sch"

    pcb_text = """(kicad_pcb (version 20240108)
  (footprint "Capacitor_SMD:C_0603_1608Metric"
    (layer "F.Cu") (attr smd)
    (property "Reference" "C10" (at 0 0 0))
    (property "Value" "100nF" (at 0 0 0))
    (property "LCSC" "C14663" (at 0 0 0))
  )
  (footprint "Capacitor_SMD:C_0603_1608Metric"
    (layer "F.Cu") (attr smd)
    (property "Reference" "C2" (at 0 0 0))
    (property "Value" "100nF" (at 0 0 0))
    (property "LCSC" "C14663" (at 0 0 0))
  )
  (footprint "Capacitor_SMD:C_0603_1608Metric"
    (layer "F.Cu") (attr smd)
    (property "Reference" "C1" (at 0 0 0))
    (property "Value" "100nF" (at 0 0 0))
    (property "LCSC" "C14663" (at 0 0 0))
  )
  (footprint "Package_SO:SOIC-8_3.9x4.9mm_P1.27mm"
    (layer "F.Cu") (attr smd)
    (property "Reference" "U1" (at 0 0 0))
    (property "Value" "LM358" (at 0 0 0))
  )
  (footprint "Package_TO_SOT_SMD:SOT-23"
    (layer "F.Cu") (attr smd)
    (property "Reference" "Q1" (at 0 0 0))
    (property "Value" "2N7002" (at 0 0 0))
    (property "LCSC Part" "C8545" (at 0 0 0))
  )
  (footprint "Resistor_SMD:R_0603_1608Metric"
    (layer "F.Cu") (attr smd)
    (property "Reference" "R1" (at 0 0 0))
    (property "Value" "10k" (at 0 0 0))
    (property "LCSC" "C25804" (at 0 0 0))
  )
  (footprint "Resistor_SMD:R_0603_1608Metric"
    (layer "B.Cu") (attr smd)
    (property "Reference" "R2" (at 0 0 0))
    (property "Value" "4.7k" (at 0 0 0))
  )
  (footprint "MountingHole:MountingHole_3.2mm_M3"
    (layer "F.Cu") (attr exclude_from_bom exclude_from_pos_files)
    (property "Reference" "H1" (at 0 0 0))
    (property "Value" "M3" (at 0 0 0))
  )
  (footprint "TestPoint:TestPoint_Pad_D1.5mm"
    (layer "F.Cu") (attr smd)
    (property "Reference" "TP1" (at 0 0 0))
    (property "Value" "GND" (at 0 0 0))
  )
  (footprint "Resistor_SMD:R_0603_1608Metric"
    (layer "F.Cu") (attr smd dnp)
    (property "Reference" "R9" (at 0 0 0))
    (property "Value" "0R" (at 0 0 0))
  )
)
"""
    # Schematic provides LCSC code for U1 (not present on PCB!)
    sch_text = """(kicad_sch (version 20231120)
  (symbol (lib_id "Amplifier_Operational:LM358") (at 10 10 0)
    (property "Reference" "U1" (at 10 10 0))
    (property "Value" "LM358" (at 10 12 0))
    (property "Footprint" "Package_SO:SOIC-8_3.9x4.9mm_P1.27mm" (at 10 14 0))
    (property "LCSC Part #" "C7950" (at 10 16 0))
  )
)
"""
    pcb_path.write_text(pcb_text, encoding="utf-8")
    sch_path.write_text(sch_text, encoding="utf-8")

    class _FakeBoard:
        name = "demo.kicad_pcb"

        def get_copper_layer_count(self) -> int:
            return 2

        def get_footprints(self) -> list:
            return []

    fake_board = _FakeBoard()

    @contextmanager
    def _fake_snapshot(_board):
        yield pcb_path

    def _fake_subprocess_run(cmd, capture_output=True, text=True, timeout=60):
        subcmd = cmd[3]
        out_arg = cmd[cmd.index("-o") + 1]
        if subcmd == "gerbers":
            gdir = Path(out_arg)
            (gdir / "demo-F_Cu.gtl").write_text("G04 fake gerber*\n", encoding="utf-8")
            (gdir / "demo-B_Cu.gbl").write_text("G04 fake gerber*\n", encoding="utf-8")
            (gdir / "demo-Edge_Cuts.gm1").write_text("G04 fake edge*\n", encoding="utf-8")
        elif subcmd == "drill":
            gdir = Path(out_arg)
            (gdir / "demo-PTH.drl").write_text("M48\n%\n", encoding="utf-8")
        elif subcmd == "pos":
            pos_path = Path(out_arg)
            with pos_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["Ref", "Val", "Package", "PosX", "PosY", "Rot", "Side"])
                w.writerow(["R1", "10k", "R_0603_1608Metric", "10.0", "20.0", "90", "top"])
                w.writerow(["R2", "4.7k", "R_0603_1608Metric", "15.0", "20.0", "90", "bottom"])
                w.writerow(["U1", "LM358", "SOIC-8_3.9x4.9mm_P1.27mm", "30.0", "25.0", "0", "top"])
                w.writerow(["Q1", "2N7002", "SOT-23", "40.0", "25.0", "90", "top"])
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(pcb_advanced, "connect", lambda: (None, fake_board))
    monkeypatch.setattr(pcb_advanced, "get_board_file_path", lambda _b: pcb_path)
    monkeypatch.setattr(pcb_advanced, "temp_board_snapshot", _fake_snapshot)
    monkeypatch.setattr(pcb_advanced.subprocess, "run", _fake_subprocess_run)
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb_path))

    out_dir = tmp_path / "fab_rot_on"
    raw_resp = pcb_advanced.export_jlcpcb_fab(output_dir=str(out_dir), apply_cpl_rotations=True)
    assert ": " not in raw_resp  # compact JSON
    res = json.loads(raw_resp)

    assert res["status"] == "ok"
    assert res["cpl_ok"] is True
    assert res["cpl_rotations_applied"] is True
    assert res["gerber_dir"] == str(out_dir / "gerbers")
    assert res["gerber_zip"] == res["gerbers_zip"]
    assert res["cpl_csv"] == res["cpl_path"]

    # Zip contains all gerber & drill files
    with zipfile.ZipFile(res["gerber_zip"], "r") as zf:
        assert sorted(zf.namelist()) == sorted(res["gerber_and_drill_files"])

    # Verify BOM CSV content & schematic LCSC enrichment
    bom_path = Path(res["bom_path"])
    assert bom_path.name == "bom_jlcpcb.csv" and bom_path.exists()
    with bom_path.open("r", encoding="utf-8", newline="") as f:
        bom_rows = list(csv.reader(f))
    assert bom_rows[0] == ["Comment", "Designator", "Footprint", "LCSC Part #"]
    bom_map = {r[1]: r for r in bom_rows[1:]}
    assert bom_map["C1,C2,C10"] == ["100nF", "C1,C2,C10", "C_0603_1608Metric", "C14663"]
    assert bom_map["U1"] == ["LM358", "U1", "SOIC-8_3.9x4.9mm_P1.27mm", "C7950"]  # enriched from schematic!
    assert bom_map["Q1"] == ["2N7002", "Q1", "SOT-23", "C8545"]
    assert bom_map["R2"] == ["4.7k", "R2", "R_0603_1608Metric", ""]
    assert res["bom_unique_lines"] == 5
    assert res["bom_total_parts"] == 7
    assert res["missing_lcsc_refs"] == ["R2"]
    assert res["excluded_non_bom_refs"] == ["H1", "R9", "TP1"]

    # Verify CPL CSV headers, offsets & bottom-layer mirroring
    with Path(res["cpl_csv"]).open("r", encoding="utf-8", newline="") as f:
        cpl_rows = list(csv.reader(f))
    assert cpl_rows[0] == ["Designator", "Mid X", "Mid Y", "Layer", "Rotation"]
    cpl_by_ref = {r[0]: r for r in cpl_rows[1:]}
    assert cpl_by_ref["R1"][3:] == ["Top", "90"]       # R_0603 untouched
    assert cpl_by_ref["R2"][3:] == ["Bottom", "270"]   # Bottom mirrored (-90) % 360 = 270
    assert cpl_by_ref["U1"][3:] == ["Top", "270"]      # SOIC-8: 0 + 270 = 270
    assert cpl_by_ref["Q1"][3:] == ["Top", "270"]      # SOT-23: 90 + 180 = 270

    adj_by_ref = {a["ref"]: a for a in res["cpl_rotation_adjustments"]}
    assert "R1" not in adj_by_ref
    assert adj_by_ref["U1"]["offset_deg"] == 270 and adj_by_ref["U1"]["jlcpcb_rot"] == 270.0
    assert adj_by_ref["Q1"]["offset_deg"] == 180 and adj_by_ref["Q1"]["jlcpcb_rot"] == 270.0
    assert adj_by_ref["R2"]["offset_deg"] == 0 and adj_by_ref["R2"]["jlcpcb_rot"] == 270.0

    # Verify apply_cpl_rotations=False leaves rotations untouched
    out_dir_off = tmp_path / "fab_rot_off"
    res_off = json.loads(pcb_advanced.export_jlcpcb_fab(output_dir=str(out_dir_off), apply_cpl_rotations=False))
    assert res_off["cpl_rotations_applied"] is False
    assert res_off["cpl_rotation_adjustments"] == []
    with Path(res_off["cpl_csv"]).open("r", encoding="utf-8", newline="") as f:
        cpl_off = {r[0]: r for r in list(csv.reader(f))[1:]}
    assert cpl_off["U1"][4] == "0"
    assert cpl_off["Q1"][4] == "90"
    assert cpl_off["R2"][4] == "90"
