"""Regression tests for Task L (#8 — Hardware Design-Review Audits & Solvers)."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest

from tools.design_review import audit_bom_health, audit_decoupling, audit_pullups_and_buses
from tools.parametric_solver import solve_component_values
from tools.placement_audit import audit_placement
from tools.schematic_quality import sync_firmware_pinout

REPO_ROOT = Path(__file__).resolve().parent.parent
HYDRO_CLEAN_PCB = REPO_ROOT / "evals" / "runs" / "task_h_pilot_v1" / "HydroPCB_antenna_keepout" / "01_clean.kicad_pcb"
HYDRO_CLEAN_SCH = REPO_ROOT / "evals" / "runs" / "task_g_pilot_v1" / "HydroPCB_dosing_tangle" / "01_clean.kicad_sch"
TASK_L_V1 = REPO_ROOT / "evals" / "runs" / "task_l_pilot_v1"


def _copy_board(src: Path, dst_dir: Path, sch: Path | None = None) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / "work.kicad_pcb"
    shutil.copy2(src, dst)
    for ext in (".kicad_pro", ".kicad_dru"):
        sib = src.with_suffix(ext)
        if sib.exists():
            shutil.copy2(sib, dst_dir / f"work{ext}")
    if sch and sch.exists():
        shutil.copy2(sch, dst_dir / "work.kicad_sch")
    return dst


@pytest.mark.skipif(not (TASK_L_V1 / "decoupling_defect_audit" / "02_perturbed.kicad_pcb").exists(), reason="Task L fixture missing")
def test_audit_decoupling_detects_displaced_caps_and_ps_modules(tmp_path: Path, monkeypatch):
    pcb = _copy_board(TASK_L_V1 / "decoupling_defect_audit" / "02_perturbed.kicad_pcb", tmp_path)
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb))
    res = json.loads(audit_decoupling(max_distance_mm=8.0))
    assert res["verdict"] == "FAIL"
    assert res["ics_checked"] >= 10  # includes PS1 in addition to U*
    orphan_refs = {o["cap"] for o in res["orphaned_decoupling_caps"]}
    assert "C8" in orphan_refs and "C5" in orphan_refs


@pytest.mark.skipif(not HYDRO_CLEAN_PCB.exists(), reason="HydroPCB clean fixture missing")
def test_audit_pullups_skips_unconnected_and_checks_kicad_en_nets(tmp_path: Path, monkeypatch):
    pcb = _copy_board(HYDRO_CLEAN_PCB, tmp_path)
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb))
    res = json.loads(audit_pullups_and_buses())
    nets = {d["net"] for d in res["details"]}
    assert not any(n.lower().startswith("unconnected-") for n in nets)
    assert "Net-(U3-EN)" in nets


def test_audit_bom_health_pcb_only_flags_placeholder_values(tmp_path: Path, monkeypatch):
    pcb = tmp_path / "bom.kicad_pcb"
    pcb.write_text(
        """(kicad_pcb
\t(version 20241229)
\t(layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
\t(net 0 "")
\t(footprint "R_0603" (layer "F.Cu") (at 110 110)
\t\t(property "Reference" "R16" (at 0 -1.5))
\t\t(property "Value" "TBD" (at 0 1.5))
\t\t(pad "1" smd roundrect (at -0.8 0) (size 0.8 0.9) (layers "F.Cu" "F.Mask")))
)
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb))
    res = json.loads(audit_bom_health())
    assert res["audit_scope"] == "pcb_only"
    assert res["verdict"] == "FAIL"
    assert res["placeholder_value_count"] == 1
    assert any(i["ref"] == "R16" for i in res["issues"])


@pytest.mark.skipif(not (TASK_L_V1 / "placement_and_bom_audit" / "02_perturbed.kicad_pcb").exists(), reason="Task L fixture missing")
def test_audit_placement_flags_tall_tht_dfa_with_enum_pad_type(tmp_path: Path, monkeypatch):
    pcb = _copy_board(TASK_L_V1 / "placement_and_bom_audit" / "02_perturbed.kicad_pcb", tmp_path)
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb))
    res = json.loads(audit_placement())
    tht_pairs = {(w["smt_ref"], w["tall_tht_ref"]) for w in res["tall_tht_dfa_warnings"]}
    assert ("R1", "J1") in tht_pairs, f"Expected (R1, J1) in tall_tht_dfa_warnings, got {tht_pairs}"


@pytest.mark.skipif(not (HYDRO_CLEAN_PCB.exists() and HYDRO_CLEAN_SCH.exists()), reason="HydroPCB fixtures missing")
def test_sync_firmware_pinout_no_duplicate_macros_and_deduped_rows(tmp_path: Path, monkeypatch):
    pcb = _copy_board(HYDRO_CLEAN_PCB, tmp_path, sch=HYDRO_CLEAN_SCH)
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb))
    res = json.loads(sync_firmware_pinout(mcu_ref="U3", write_files=True))
    assert res["status"] == "ok"
    assert res["total_pins"] == 41  # deduplicated logical pins (no blank rows, no 13x pad 41)
    hdr = (tmp_path / "pinout_generated.h").read_text(encoding="utf-8")
    macros = re.findall(r"^#define\s+(\S+)\s+", hdr, re.MULTILINE)
    assert len(macros) == len(set(macros)), f"Duplicate macros found: {macros}"
    assert "PIN_EC_P" in macros and "PIN_EC_N" in macros
    assert "PIN_DOSING_PH_P" in macros and "PIN_DOSING_PH_N" in macros


def test_solve_component_values_three_topologies():
    fb = json.loads(solve_component_values("fb_divider", 3.3, {"vfb": 0.8}, tolerance_pct=1.0, series="E24"))
    led = json.loads(solve_component_values("led_resistor", 10.0, {"vin": 5.0, "vf": 2.0}, tolerance_pct=1.0, series="E24"))
    rc = json.loads(solve_component_values("rc_filter", 1000.0, {}, tolerance_pct=1.0, series="E24"))
    assert fb["status"] == "ok" and abs(fb["solutions"][0]["nominal_v"] - 3.3) < 0.02
    assert led["status"] == "ok" and abs(led["solutions"][0]["nominal_ma"] - 10.0) < 0.5
    assert rc["status"] == "ok" and abs(rc["solutions"][0]["nominal_fc_hz"] - 1000.0) < 20.0
