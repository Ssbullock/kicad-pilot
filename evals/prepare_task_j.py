#!/usr/bin/env python3
"""Prepare 5 realistic Schematic Authoring & Circuit Duplication trials for Task J.

Cases (all built on isolated copies of the frozen clean HydroPCB schematic + PCB):
1. dup_dosing_ch5        : Duplicate dosing channel 4 (Q4/R10/D8/J6) -> channel 5 + rename net to Dosing_5
2. add_status_led        : Add Device:LED + 1k Device:R_US wired to STATUS_LED and GND via batch wiring
3. move_ultrasonic_block : Un-overlap J10 ultrasonic block that was crowded onto U9 humidity sensor
4. delete_led_block      : Cleanly remove D10/R23 (LED_5V_ISO) subcircuit with zero dangling wires/labels
5. refactor_i2c_pullups  : Rename TEMP_HUMID_SDA/SCL -> SHT40_SDA/SCL and update R20/R21 values to 2.2k
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tools.ipc_client import KICAD_CLI  # noqa: E402
from tools.schematic import _extract_schematic_data  # noqa: E402
from tools.schematic_edit import move_schematic_circuit  # noqa: E402

FROZEN_DIR = REPO_ROOT / "evals" / "runs" / "task_g_pilot_v1" / "HydroPCB_dosing_tangle"
SRC_SCH = FROZEN_DIR / "01_clean.kicad_sch"
SRC_PCB = FROZEN_DIR / "01_clean.kicad_pcb"
OUT_ROOT = REPO_ROOT / "evals" / "runs" / "task_j_pilot_v1"


def run_erc_detailed(sch_path: Path) -> dict[str, Any]:
    out_json = sch_path.parent / "_erc_tmp.json"
    subprocess.run(
        [KICAD_CLI, "sch", "erc", "--format", "json", "--output", str(out_json), str(sch_path)],
        capture_output=True, text=True, timeout=60,
    )
    if not out_json.exists():
        return {"errors": -1, "warnings": -1, "by_type": {}}
    data = json.loads(out_json.read_text(encoding="utf-8"))
    out_json.unlink(missing_ok=True)
    errs = warns = 0
    by_type: dict[str, int] = {}
    for sh in data.get("sheets") or []:
        for v in sh.get("violations") or []:
            sev = str(v.get("severity", "")).lower()
            vtype = str(v.get("type", "unknown"))
            if sev == "error":
                errs += 1
                by_type[vtype] = by_type.get(vtype, 0) + 1
            elif sev == "warning":
                warns += 1
    return {"errors": errs, "warnings": warns, "by_type": by_type}


def render_sch_png(sch_path: Path, out_png: Path) -> bool:
    """Export schematic to SVG via kicad-cli and rasterize to PNG via rsvg-convert (if installed)."""
    tmp_dir = out_png.parent / f"_svg_{out_png.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            [KICAD_CLI, "sch", "export", "svg", "--output", str(tmp_dir), str(sch_path)],
            capture_output=True, text=True, timeout=60,
        )
        svgs = sorted(tmp_dir.glob("*.svg"))
        if not svgs:
            return False
        rsvg = shutil.which("rsvg-convert")
        if rsvg:
            subprocess.run([rsvg, "-w", "1400", "-o", str(out_png), str(svgs[0])], capture_output=True, timeout=30)
            return out_png.exists()
        return False
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def check_uuid_and_ref_integrity(sch_path: Path) -> dict[str, Any]:
    raw = sch_path.read_text(encoding="utf-8", errors="replace")
    uuids = re.findall(r'\(uuid\s+"([^"]+)"\)', raw)
    dup_uuids = sorted({u for u in uuids if uuids.count(u) > 1})
    sdata = _extract_schematic_data(sch_path)
    refs = [s["reference"] for s in (sdata.get("symbols") or []) if s["reference"] and not s["reference"].startswith("#")]
    dup_refs = sorted({r for r in refs if refs.count(r) > 1})
    return {"dup_uuids": dup_uuids, "dup_refs": dup_refs, "symbol_count": len(refs)}


CASES: list[dict[str, Any]] = [
    {
        "name": "dup_dosing_ch5",
        "kind": "duplicate_channel",
        "prompt": (
            "Add a 5th dosing pump driver channel on the schematic matching the existing dosing channels "
            "(like Q4/R10/D8/J6), place it cleanly in open space without overlapping anything, rename its "
            "control net label to `Dosing_5`, and verify zero new ERC errors and clean legibility."
        ),
    },
    {
        "name": "add_status_led",
        "kind": "add_subcircuit",
        "prompt": (
            "Add a new status indicator LED (`Device:LED`, value `LED_STATUS`) in series with a 1 kΩ "
            "current-limiting resistor (`Device:R_US`, value `1k`) in open schematic space, driven by a "
            "net label `STATUS_LED` on one end and connected to `GND` on the other. Wire it cleanly on-grid "
            "using batch wiring, and verify zero new ERC errors."
        ),
    },
    {
        "name": "move_ultrasonic_block",
        "kind": "move_subcircuit",
        "prompt": (
            "The ultrasonic sensor block (`J10` / `A02YYUW_UART`) is overlapping the `U9` (`SHT40`) humidity "
            "sensor block on the schematic. Move the ultrasonic subcircuit cleanly into open space below `U9` "
            "while keeping all its wires and labels attached, and verify zero new ERC errors and clean legibility."
        ),
    },
    {
        "name": "delete_led_block",
        "kind": "delete_subcircuit",
        "prompt": (
            "Remove the deprecated `D10` / `R23` (`LED_5V_ISO`) indicator LED subcircuit cleanly from the "
            "schematic — make sure no leftover dangling wires, floating labels, or new ERC errors remain."
        ),
    },
    {
        "name": "refactor_i2c_pullups",
        "kind": "refactor_nets_and_props",
        "prompt": (
            "Rename the schematic net labels `TEMP_HUMID_SDA` to `SHT40_SDA` and `TEMP_HUMID_SCL` to "
            "`SHT40_SCL`, update pull-up resistors `R20` and `R21` to value `2.2k`, and verify zero new "
            "ERC errors and clean legibility."
        ),
    },
]


def _prepare_one(case: dict[str, Any], out_root: Path) -> dict[str, Any]:
    name = case["name"]
    trial_dir = out_root / name
    if trial_dir.exists():
        shutil.rmtree(trial_dir)
    trial_dir.mkdir(parents=True, exist_ok=True)

    clean_sch = trial_dir / "01_clean.kicad_sch"
    pert_sch = trial_dir / "02_input.kicad_sch"
    work_sch = trial_dir / "work.kicad_sch"
    work_pcb = trial_dir / "work.kicad_pcb"

    shutil.copy2(SRC_SCH, clean_sch)
    shutil.copy2(SRC_SCH, work_sch)
    shutil.copy2(SRC_PCB, work_pcb)
    for ext in (".kicad_pro", ".kicad_dru"):
        sib = FROZEN_DIR / f"work{ext}"
        if sib.exists():
            shutil.copy2(sib, trial_dir / f"work{ext}")

    baseline_erc = run_erc_detailed(clean_sch)
    baseline_int = check_uuid_and_ref_integrity(clean_sch)

    # Apply perturbation for move_ultrasonic_block: shift J10 right onto U9!
    if case["kind"] == "move_subcircuit":
        os.environ["KICAD_PILOT_HEADLESS_PCB"] = str(work_pcb)
        mv = json.loads(move_schematic_circuit(["J10"], dx_mm=10.16, dy_mm=-41.91))
        assert mv.get("status") == "ok", f"Failed to crowd J10: {mv}"

    shutil.copy2(work_sch, pert_sch)
    input_erc = run_erc_detailed(pert_sch)
    render_sch_png(clean_sch, trial_dir / "01_clean.png")
    render_sch_png(pert_sch, trial_dir / "02_input.png")

    manifest = {
        "case": name,
        "kind": case["kind"],
        "prompt": case["prompt"],
        "baseline_erc": baseline_erc,
        "input_erc": input_erc,
        "baseline_integrity": baseline_int,
    }
    (trial_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"  [OK] {name:24s} syms={baseline_int['symbol_count']} erc={baseline_erc['errors']}->{input_erc['errors']} (warn={input_erc['warnings']})")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifests = [_prepare_one(c, args.out) for c in CASES]
    (args.out / "suite_manifest.json").write_text(json.dumps({"cases": manifests}, indent=2), encoding="utf-8")
    print(f"\nPrepared {len(manifests)} Task J schematic trials in {args.out}")


if __name__ == "__main__":
    main()
