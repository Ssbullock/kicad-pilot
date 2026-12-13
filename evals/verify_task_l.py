#!/usr/bin/env python3
"""Verify Task L (Hardware Design-Review Audits & Solvers) trial outcomes."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def _load_tool_log(trial_dir: Path) -> tuple[int, float]:
    log = trial_dir / "tool_calls.jsonl"
    if not log.exists():
        return 0, 0.0
    lines = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines() if l.strip()]
    return len(lines), round(sum(float(x.get("elapsed_s", 0.0)) for x in lines), 1)


def verify_case(trial_dir: Path) -> dict[str, Any]:
    manifest = json.loads((trial_dir / "manifest.json").read_text(encoding="utf-8"))
    kind = manifest["kind"]
    calls, wall = _load_tool_log(trial_dir)
    passed = False
    detail = ""

    if kind == "decoupling_defect":
        rp = trial_dir / "audit_report.json"
        if rp.exists():
            blob = rp.read_text(encoding="utf-8")
            has_u3 = "U3" in blob
            has_u2 = "U2" in blob
            has_c8_or_c5 = ("C8" in blob) or ("C5" in blob)
            passed = has_u3 and (has_u2 or has_c8_or_c5)
            detail = f"U3={has_u3} U2={has_u2} C8/C5={has_c8_or_c5}"
        else:
            detail = "missing audit_report.json"

    elif kind == "i2c_pullup_defect":
        rp = trial_dir / "audit_report.json"
        if rp.exists():
            blob = rp.read_text(encoding="utf-8").upper()
            has_scl = "TEMP_HUMID_SCL" in blob
            has_sda = "TEMP_HUMID_SDA" in blob
            passed = has_scl and has_sda
            detail = f"SCL={has_scl} SDA={has_sda}"
        else:
            detail = "missing audit_report.json"

    elif kind == "placement_and_bom":
        rp = trial_dir / "audit_report.json"
        if rp.exists():
            blob = rp.read_text(encoding="utf-8").upper()
            has_c1_h4 = ("C1" in blob and "H4" in blob)
            has_r16 = "R16" in blob
            has_r1_j1 = ("R1" in blob and "J1" in blob)
            passed = has_c1_h4 and has_r16
            detail = f"C1/H4={has_c1_h4} R1/J1={has_r1_j1} R16={has_r16}"
        else:
            detail = "missing audit_report.json"

    elif kind == "parametric_solver":
        sp = trial_dir / "solver_results.json"
        if sp.exists():
            d = json.loads(sp.read_text(encoding="utf-8"))
            ok_fb = "fb_divider" in d and bool(d["fb_divider"])
            ok_led = "led_resistor" in d and bool(d["led_resistor"])
            ok_rc = "rc_filter" in d and bool(d["rc_filter"])
            passed = ok_fb and ok_led and ok_rc
            detail = f"fb={ok_fb} led={ok_led} rc={ok_rc}"
        else:
            detail = "missing solver_results.json"

    elif kind == "firmware_sync":
        md = trial_dir / "PINOUT.md"
        hdr = trial_dir / "pinout_generated.h"
        if md.exists() and hdr.exists():
            htxt = hdr.read_text(encoding="utf-8")
            n_defs = sum(1 for l in htxt.splitlines() if l.strip().startswith("#define PIN_"))
            passed = md.stat().st_size > 200 and n_defs >= 8
            detail = f"PINOUT.md={md.stat().st_size}B defines={n_defs}"
        else:
            detail = f"PINOUT.md={md.exists()} pinout_generated.h={hdr.exists()}"

    tag = "PASS" if passed else "FAIL"
    print(f"[{tag}] {manifest['case']:28s} {detail:35s} calls={calls:2d} wall={wall:5.1f}s")
    return {"case": manifest["case"], "passed": passed, "detail": detail, "calls": calls, "wall_s": wall}


def main() -> None:
    suite_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("evals/runs/task_l_pilot_v1")
    results = []
    for sub in sorted(suite_dir.iterdir()):
        if sub.is_dir() and (sub / "manifest.json").exists():
            results.append(verify_case(sub))
    n_pass = sum(1 for r in results if r["passed"])
    print(f"\nTask L Summary: {n_pass}/{len(results)} PASS")


if __name__ == "__main__":
    main()
