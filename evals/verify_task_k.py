#!/usr/bin/env python3
"""Verify Task K (Layout Polish & Fab Prep) results."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from evals.prepare_task_a import render_board_and_zoom, run_drc_metrics  # noqa: E402
from tools.headless_board import HeadlessBoard  # noqa: E402


def verify_one(trial_dir: Path) -> dict[str, Any]:
    m = json.loads((trial_dir / "manifest.json").read_text(encoding="utf-8"))
    work_pcb = trial_dir / "work.kicad_pcb"
    pert_pcb = trial_dir / "02_perturbed.kicad_pcb"

    board = HeadlessBoard(work_pcb)
    pboard = HeadlessBoard(pert_pcb)
    after_drc = run_drc_metrics(work_pcb)
    added_err = max(0, after_drc["errors"] - m["baseline_drc"]["errors"])
    kind = m["kind"]

    goal_ok = True
    notes: list[str] = []

    if kind == "silkscreen_tidy":
        vis_vals = sum(1 for fp in board.get_footprints() if fp.value_field and fp.value_field.visible)
        if vis_vals > 0:
            goal_ok = False
            notes.append(f"visible_values={vis_vals}")
        else:
            notes.append("all_values_hidden")
        if after_drc["warnings"] > m["baseline_drc"]["warnings"] + 2:
            goal_ok = False
            notes.append(f"warn={after_drc['warnings']}>{m['baseline_drc']['warnings']}")

    elif kind == "ic_fanout":
        vias_added = len(board.get_vias()) - len(pboard.get_vias())
        if vias_added < 3:
            goal_ok = False
            notes.append(f"+vias={vias_added}<3")
        else:
            notes.append(f"+vias={vias_added}")

    elif kind == "simplify_traces":
        segs_before = len(pboard.get_tracks())
        segs_after = len(board.get_tracks())
        reduced = segs_before - segs_after
        if reduced < 6:
            goal_ok = False
            notes.append(f"segs {segs_before}->{segs_after} (reduced={reduced}<6)")
        else:
            notes.append(f"segs {segs_before}->{segs_after} (-{reduced})")

    elif kind == "pack_cluster":
        if after_drc["unrouted"] > 0:
            goal_ok = False
            notes.append(f"unr={after_drc['unrouted']}")
        else:
            notes.append("packed+routed 0 unr")

    elif kind == "jlcpcb_fab":
        fab_dir = trial_dir / "fab_output"
        gerber_dir = fab_dir / "gerbers"
        gbrs = list(gerber_dir.glob("*.g*")) if gerber_dir.is_dir() else []
        drls = list(gerber_dir.glob("*.drl")) if gerber_dir.is_dir() else []
        cpls = list(fab_dir.glob("*cpl*.csv")) if fab_dir.is_dir() else []
        if len(gbrs) < 4 or len(drls) < 1 or len(cpls) < 1 or any(p.stat().st_size == 0 for p in cpls):
            goal_ok = False
            notes.append(f"gbr={len(gbrs)},drl={len(drls)},cpl={len(cpls)}")
        else:
            notes.append(f"gbr={len(gbrs)},drl={len(drls)},cpl={len(cpls)}")

    trace_path = trial_dir / "trace.jsonl"
    calls = err_calls = 0
    wall_s = 0.0
    if trace_path.exists():
        rows = [json.loads(line) for line in trace_path.read_text().splitlines() if line.strip()]
        calls = len(rows)
        err_calls = sum(1 for r in rows if not r.get("ok", True))
        if len(rows) >= 2:
            wall_s = float(rows[-1].get("ts", 0.0)) - float(rows[0].get("ts", 0.0))

    unr_ok = True if kind == "ic_fanout" else (after_drc["unrouted"] == 0)
    passed = added_err == 0 and unr_ok and goal_ok
    edge_bb = tuple(m["edge_bbox_mm"])
    render_board_and_zoom(work_pcb, trial_dir / "03_solved_full.png", trial_dir / "03_solved_zoom.png", edge_bb, edge_bb, title=f"{m['case']} — AI Solved")

    rec = {
        "case": m["case"],
        "passed": passed,
        "unrouted": after_drc["unrouted"],
        "added_errors": added_err,
        "warnings": after_drc["warnings"],
        "goal_ok": goal_ok,
        "notes": notes,
        "calls": calls,
        "err_calls": err_calls,
        "wall_s": round(wall_s, 1),
    }
    print(
        f"[{'PASS' if passed else 'FAIL'}] {m['case']:28s} unr={after_drc['unrouted']} +err={added_err} w={after_drc['warnings']} "
        f"goal={goal_ok}({'; '.join(notes)}) calls={calls:2d} wall={wall_s:5.1f}s"
    )
    return rec


def main() -> None:
    suite_dir = Path(sys.argv[1])
    suite = json.loads((suite_dir / "suite_manifest.json").read_text(encoding="utf-8"))
    results = [verify_one(suite_dir / c["case"]) for c in suite["cases"]]
    passed = sum(1 for r in results if r["passed"])
    (suite_dir / "results.json").write_text(json.dumps({"passed": passed, "total": len(results), "results": results}, indent=2), encoding="utf-8")
    print(f"\nTask K Summary: {passed}/{len(results)} PASS")


if __name__ == "__main__":
    main()
