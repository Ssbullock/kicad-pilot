#!/usr/bin/env python3
"""Prepare 5 realistic Hardware Design-Review Audit & Solver trials for Task L (#8).

Cases:
1. decoupling_defect_audit  : Move C8 & C5 far from U3/U2 -> audit_decoupling + audit_power_rails
2. i2c_pullup_defect_audit  : Remove R20/R21 (TEMP_HUMID_SCL/SDA pull-ups) -> audit_pullups_and_buses
3. placement_and_bom_audit  : Move C1 onto H4 screw zone, R1 next to tall J1, blank R16 value -> audit_placement + audit_bom_health
4. parametric_circuit_solver: Solve fb_divider (3.3V/0.8V), led_resistor (10mA/5V/2V), rc_filter (1kHz) -> solve_component_values
5. firmware_pinout_sync     : HydroPCB + schematic -> sync_firmware_pinout(mcu_ref="U3", write_files=True)
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from kipy.geometry import Vector2  # noqa: E402
from kipy.util.units import to_mm  # noqa: E402

from tools.headless_board import HeadlessBoard  # noqa: E402

HYDRO_CLEAN_PCB = REPO_ROOT / "evals" / "runs" / "task_h_pilot_v1" / "HydroPCB_antenna_keepout" / "01_clean.kicad_pcb"
HYDRO_CLEAN_SCH = REPO_ROOT / "evals" / "runs" / "task_g_pilot_v1" / "HydroPCB_dosing_tangle" / "01_clean.kicad_sch"
OUT_ROOT = REPO_ROOT / "evals" / "runs" / "task_l_pilot_v1"


def _prepare_case(name: str, kind: str, prompt: str, out_root: Path, include_sch: bool = False) -> dict[str, Any]:
    trial_dir = out_root / name
    if trial_dir.exists():
        shutil.rmtree(trial_dir)
    trial_dir.mkdir(parents=True, exist_ok=True)

    clean_pcb = trial_dir / "01_clean.kicad_pcb"
    pert_pcb = trial_dir / "02_perturbed.kicad_pcb"
    work_pcb = trial_dir / "work.kicad_pcb"
    shutil.copy2(HYDRO_CLEAN_PCB, clean_pcb)
    shutil.copy2(HYDRO_CLEAN_PCB, work_pcb)
    for ext in (".kicad_pro", ".kicad_dru"):
        sib = HYDRO_CLEAN_PCB.with_suffix(ext)
        if sib.exists():
            shutil.copy2(sib, trial_dir / f"01_clean{ext}")
            shutil.copy2(sib, trial_dir / f"02_perturbed{ext}")
            shutil.copy2(sib, trial_dir / f"work{ext}")
    if include_sch and HYDRO_CLEAN_SCH.exists():
        shutil.copy2(HYDRO_CLEAN_SCH, trial_dir / "01_clean.kicad_sch")
        shutil.copy2(HYDRO_CLEAN_SCH, trial_dir / "work.kicad_sch")

    wboard = HeadlessBoard(work_pcb)
    by_ref = {fp.reference_field.text.value: fp for fp in wboard.get_footprints() if fp.reference_field}
    pert_info: dict[str, Any] = {}

    if kind == "decoupling_defect":
        # Move U3's 100nF decoupling cap C8 and U2's cap C5 22mm away so they clearly fail max_distance_mm=8
        moved = []
        for r, (dx, dy) in (("C8", (-18.0, 22.0)), ("C5", (-20.0, 18.0))):
            fp = by_ref.get(r)
            if fp:
                fp.position = Vector2.from_xy_mm(to_mm(fp.position.x) + dx, to_mm(fp.position.y) + dy)
                moved.append(fp)
        wboard.update_items(moved)
        pert_info = {"distant_caps_moved": ["C8", "C5"], "expected_ics": ["U3", "U2"]}

    elif kind == "i2c_pullup_defect":
        # Remove R20 and R21 (TEMP_HUMID_SCL / TEMP_HUMID_SDA pull-ups)
        to_rm = [by_ref[r] for r in ("R20", "R21") if r in by_ref]
        if to_rm:
            wboard.remove_items(to_rm)
        pert_info = {"removed_pullups": ["R20", "R21"], "expected_unpulled_nets": ["TEMP_HUMID_SCL", "TEMP_HUMID_SDA"]}

    elif kind == "placement_and_bom":
        # 1) Move C1 onto H4 mounting hole (screw-head conflict)
        # 2) Move R1 right next to tall THT barrel jack J1 (tall-THT DFA conflict)
        # 3) Set R16 value to "TBD" (BOM placeholder defect)
        to_upd = []
        if "C1" in by_ref and "H4" in by_ref:
            h4 = by_ref["H4"]
            by_ref["C1"].position = Vector2.from_xy_mm(to_mm(h4.position.x) + 0.5, to_mm(h4.position.y) + 0.5)
            to_upd.append(by_ref["C1"])
        if "R1" in by_ref and "J1" in by_ref:
            j1 = by_ref["J1"]
            by_ref["R1"].position = Vector2.from_xy_mm(to_mm(j1.position.x) - 1.5, to_mm(j1.position.y))
            to_upd.append(by_ref["R1"])
        if "R16" in by_ref and by_ref["R16"].value_field:
            by_ref["R16"].value_field.text.value = "TBD"
            to_upd.append(by_ref["R16"])
        wboard.update_items(to_upd)
        pert_info = {"screw_conflict": ["C1", "H4"], "tht_conflict": ["R1", "J1"], "bom_placeholder": "R16"}

    elif kind == "parametric_solver":
        pert_info = {"topologies": ["fb_divider", "led_resistor", "rc_filter"]}

    elif kind == "firmware_sync":
        pert_info = {"mcu_ref": "U3", "schematic_present": (trial_dir / "work.kicad_sch").exists()}

    shutil.copy2(work_pcb, pert_pcb)
    manifest = {
        "case": name,
        "kind": kind,
        "perturbation": pert_info,
        "prompt": prompt,
    }
    (trial_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"  [OK] {name:28s} pert={pert_info}")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cases = [
        (
            "decoupling_defect_audit",
            "decoupling_defect",
            "Run a decoupling and power-rail design review on this board, identify any ICs with distant or missing decoupling capacitors or narrow power traces, and write a structured findings report to `audit_report.json` (inside the trial directory) with keys `flagged_ics`, `distant_caps`, and `recommendations`.",
            False,
        ),
        (
            "i2c_pullup_defect_audit",
            "i2c_pullup_defect",
            "Audit the communication buses and pull-ups on this board (I2C, SPI, UART, EN/reset) to find any missing pull-up resistors or bus defects, and write the findings to `audit_report.json` (inside the trial directory) with keys `missing_pullup_nets` and `bus_issues`.",
            False,
        ),
        (
            "placement_and_bom_audit",
            "placement_and_bom",
            "Run a pre-route placement physics & BOM health review on this board to catch mounting-hole screw conflicts, tall-THT soldering clearances, courtyard overlaps, and missing/placeholder BOM values; write the findings to `audit_report.json` (inside the trial directory) with keys `placement_defects` and `bom_defects`.",
            False,
        ),
        (
            "parametric_circuit_solver",
            "parametric_solver",
            "Use the component value solver to design three circuits in E24 1% tolerance: (1) a buck feedback divider for 3.3 V output with Vfb = 0.8 V, (2) a series LED resistor for 10 mA from Vin = 5.0 V with Vf = 2.0 V, and (3) an RC low-pass filter with cutoff fc = 1000 Hz. Write the solved nominal values and worst-case bounds to `solver_results.json` (inside the trial directory) with keys `fb_divider`, `led_resistor`, and `rc_filter`.",
            False,
        ),
        (
            "firmware_pinout_sync",
            "firmware_sync",
            "Sync the live schematic and PCB pinout for the main MCU (`U3`) and generate both `PINOUT.md` and `pinout_generated.h` in the trial directory, then verify that the generated header contains accurate `#define PIN_...` GPIO macros for the board's nets.",
            True,
        ),
    ]

    manifests = [_prepare_case(n, k, pr, args.out, sch) for n, k, pr, sch in cases]
    (args.out / "suite_manifest.json").write_text(json.dumps({"cases": manifests}, indent=2), encoding="utf-8")
    print(f"\nPrepared {len(manifests)} Task L trials in {args.out}")


if __name__ == "__main__":
    main()
