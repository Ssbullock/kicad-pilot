#!/usr/bin/env python3
"""Verify Task J (Schematic Authoring & Circuit Duplication) results."""

from __future__ import annotations

import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from evals.prepare_task_j import check_uuid_and_ref_integrity, render_sch_png, run_erc_detailed  # noqa: E402
from tools.schematic import _extract_schematic_data  # noqa: E402
from tools.schematic_quality import check_schematic_legibility  # noqa: E402


def verify_one(trial_dir: Path) -> dict[str, Any]:
    m = json.loads((trial_dir / "manifest.json").read_text(encoding="utf-8"))
    work_sch = trial_dir / "work.kicad_sch"
    work_pcb = trial_dir / "work.kicad_pcb"
    os.environ["KICAD_PILOT_HEADLESS_PCB"] = str(work_pcb)

    raw = work_sch.read_text(encoding="utf-8", errors="replace")
    sdata = _extract_schematic_data(work_sch)
    syms = {s["reference"]: s for s in (sdata.get("symbols") or []) if s["reference"] and not s["reference"].startswith("#")}
    labels = [lb["name"] for lb in (sdata.get("labels") or [])]

    after_erc = run_erc_detailed(work_sch)
    added_erc_err = max(0, after_erc["errors"] - m["baseline_erc"]["errors"])
    integ = check_uuid_and_ref_integrity(work_sch)
    integ_ok = len(integ["dup_uuids"]) == 0 and len(integ["dup_refs"]) == 0

    leg = json.loads(check_schematic_legibility())
    leg_issues = int(leg.get("issue_count", leg.get("total_issues", 0)) or 0)

    kind = m["kind"]
    goal_ok = True
    notes: list[str] = []

    if kind == "duplicate_channel":
        # Expect >= 4 new non-power symbols (Q*, R*, D*, J*) AND label Dosing_5 present, plus Q4/R10/D8/J6 intact
        added_syms = integ["symbol_count"] - m["baseline_integrity"]["symbol_count"]
        has_dosing5 = any(lb == "Dosing_5" for lb in labels)
        ch4_intact = all(r in syms for r in ("Q4", "R10", "D8", "J6"))
        if added_syms < 4:
            goal_ok = False
            notes.append(f"added_syms={added_syms}<4")
        if not has_dosing5:
            goal_ok = False
            notes.append("missing_Dosing_5_label")
        if not ch4_intact:
            goal_ok = False
            notes.append("ch4_damaged")
        if goal_ok:
            notes.append(f"+{added_syms} syms, Dosing_5 ok")

    elif kind == "add_subcircuit":
        led_syms = [s for s in syms.values() if s["value"] == "LED_STATUS" or ("LED" in s["lib_id"] and s["reference"] not in ("D10", "D11"))]
        has_status = any(lb == "STATUS_LED" for lb in labels)
        added_syms = integ["symbol_count"] - m["baseline_integrity"]["symbol_count"]
        if not led_syms or added_syms < 2:
            goal_ok = False
            notes.append(f"added_syms={added_syms}, leds={len(led_syms)}")
        if not has_status:
            goal_ok = False
            notes.append("missing_STATUS_LED")
        if goal_ok:
            notes.append(f"+{added_syms} syms, STATUS_LED wired")

    elif kind == "move_subcircuit":
        j10 = syms.get("J10")
        u9 = syms.get("U9")
        if not j10 or not u9:
            goal_ok = False
            notes.append("missing_J10_or_U9")
        else:
            dist = math.hypot(j10["at_mm"][0] - u9["at_mm"][0], j10["at_mm"][1] - u9["at_mm"][1])
            if dist < 20.0:
                goal_ok = False
                notes.append(f"J10_still_too_close_to_U9({dist:.1f}mm)")
            else:
                notes.append(f"J10-U9 dist={dist:.1f}mm")

    elif kind == "delete_subcircuit":
        still_present = [r for r in ("D10", "R23") if r in syms]
        if still_present:
            goal_ok = False
            notes.append(f"not_deleted={still_present}")
        else:
            notes.append("D10+R23 deleted")

    elif kind == "refactor_nets_and_props":
        old_left = [lb for lb in labels if lb in ("TEMP_HUMID_SDA", "TEMP_HUMID_SCL")]
        new_ok = ("SHT40_SDA" in labels) and ("SHT40_SCL" in labels)
        r20_v = (syms.get("R20") or {}).get("value", "")
        r21_v = (syms.get("R21") or {}).get("value", "")
        if old_left or not new_ok:
            goal_ok = False
            notes.append(f"old_left={old_left}, new_ok={new_ok}")
        if r20_v != "2.2k" or r21_v != "2.2k":
            goal_ok = False
            notes.append(f"R20={r20_v}, R21={r21_v}")
        if goal_ok:
            notes.append("SHT40_SDA/SCL + R20/R21=2.2k")

    render_sch_png(work_sch, trial_dir / "03_solved.png")

    trace_path = trial_dir / "trace.jsonl"
    calls = err_calls = 0
    wall_s = 0.0
    if trace_path.exists():
        rows = [json.loads(line) for line in trace_path.read_text().splitlines() if line.strip()]
        calls = len(rows)
        err_calls = sum(1 for r in rows if not r.get("ok", True))
        if len(rows) >= 2:
            wall_s = float(rows[-1].get("ts", 0.0)) - float(rows[0].get("ts", 0.0))

    passed = added_erc_err == 0 and integ_ok and goal_ok
    rec = {
        "case": m["case"],
        "passed": passed,
        "added_erc_errors": added_erc_err,
        "erc_after": after_erc,
        "integ_ok": integ_ok,
        "dup_uuids": integ["dup_uuids"],
        "dup_refs": integ["dup_refs"],
        "legibility_issues": leg_issues,
        "goal_ok": goal_ok,
        "notes": notes,
        "calls": calls,
        "err_calls": err_calls,
        "wall_s": round(wall_s, 1),
    }
    print(
        f"[{'PASS' if passed else 'FAIL'}] {m['case']:24s} +erc={added_erc_err} (tot={after_erc['errors']},w={after_erc['warnings']}) "
        f"integ={integ_ok} leg={leg_issues} goal={goal_ok}({'; '.join(notes)}) calls={calls:2d} wall={wall_s:5.1f}s"
    )
    return rec


def main() -> None:
    suite_dir = Path(sys.argv[1])
    suite = json.loads((suite_dir / "suite_manifest.json").read_text(encoding="utf-8"))
    results = [verify_one(suite_dir / c["case"]) for c in suite["cases"]]
    passed = sum(1 for r in results if r["passed"])
    (suite_dir / "results.json").write_text(json.dumps({"passed": passed, "total": len(results), "results": results}, indent=2), encoding="utf-8")
    print(f"\nTask J Summary: {passed}/{len(results)} PASS")


if __name__ == "__main__":
    main()
