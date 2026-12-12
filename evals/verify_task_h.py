#!/usr/bin/env python3
"""Verify Task H (Copper Pours, Power Integrity & Live Highlighting) results."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
FINE_TUNE = Path(os.environ.get("KICAD_PILOT_EVAL_DIR", "~/Fine Tune")).expanduser()
if FINE_TUNE.is_dir():
    sys.path.insert(0, str(FINE_TUNE))

from kipy.board_types import Track, ZoneType  # noqa: E402
from kipy.util.units import to_mm  # noqa: E402

from evals.prepare_task_a import render_board_and_zoom, run_drc_metrics  # noqa: E402
from evals.prepare_task_h import _standalone_gnd_vias  # noqa: E402
from tools.headless_board import HeadlessBoard  # noqa: E402


def _make_triptych(p1: Path, p2: Path, p3: Path, out: Path) -> None:
    imgs = [Image.open(p).convert("RGB") for p in (p1, p2, p3)]
    h = max(im.height for im in imgs)
    resized = [im.resize((int(im.width * h / im.height), h), Image.Resampling.LANCZOS) for im in imgs]
    w = sum(im.width for im in resized) + 16
    canvas = Image.new("RGB", (w, h + 34), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    x = 0
    for lbl, im in zip(("CLEAN REFERENCE", "PERTURBED INPUT", "AI SOLVED"), resized):
        draw.text((x + 8, 8), lbl, fill=(230, 230, 235))
        canvas.paste(im, (x, 34))
        x += im.width + 8
    canvas.save(out)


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
    goal_notes: list[str] = []

    if kind == "gnd_pour":
        gnd_zones = [z for z in board.get_zones() if z.net and z.net.name.upper() == "GND"]
        vias_added = len(_standalone_gnd_vias(board)) - len(_standalone_gnd_vias(pboard))
        if len(gnd_zones) < m.get("expect_gnd_zones_min", 2):
            goal_ok = False
            goal_notes.append(f"gnd_zones={len(gnd_zones)}<2")
        if vias_added < m.get("expect_gnd_vias_added_min", 4):
            goal_ok = False
            goal_notes.append(f"gnd_vias_added={vias_added}<4")
        else:
            goal_notes.append(f"zones={len(gnd_zones)},+vias={vias_added}")

    elif kind == "antenna_keepout":
        keepouts = [z for z in board.get_zones() if getattr(z, "type", None) == ZoneType.ZT_RULE_AREA]
        if len(keepouts) < m.get("expect_keepout_min", 1):
            goal_ok = False
            goal_notes.append("no_keepout_zone_added")
        else:
            goal_notes.append(f"keepouts={len(keepouts)}")

    elif kind == "gnd_islands":
        vias_added = len(_standalone_gnd_vias(board)) - len(_standalone_gnd_vias(pboard))
        goal_notes.append(f"+gnd_vias={vias_added}")

    elif kind in ("power_widen", "power_stitch_4l"):
        pnet = m["power_net"]
        min_req = m["min_width_mm"]
        widths = sorted(
            round(to_mm(tr.width), 3)
            for tr in board.get_tracks()
            if isinstance(tr, Track) and tr.net and tr.net.name.lower() == pnet.lower()
        )
        min_w = widths[0] if widths else 0.0
        med_w = widths[len(widths) // 2] if widths else 0.0
        # Allow fine-pitch pin-escape neckdowns on 4L boards as long as median trunk width >= min_req and 0 DRC errors
        check_w = med_w if kind == "power_stitch_4l" else min_w
        if not widths or check_w < min_req:
            goal_ok = False
            goal_notes.append(f"{pnet}_w={check_w:.3f}<{min_req}")
        else:
            goal_notes.append(f"{pnet}_med={med_w:.3f}mm(min={min_w:.3f})")
        if kind == "power_stitch_4l":
            vias_added = len(_standalone_gnd_vias(board)) - len(_standalone_gnd_vias(pboard))
            if vias_added < m.get("expect_gnd_vias_added_min", 4):
                goal_ok = False
                goal_notes.append(f"+gnd_vias={vias_added}<4")
            else:
                goal_notes.append(f"+gnd_vias={vias_added}")

    trace_path = trial_dir / "trace.jsonl"
    calls = err_calls = 0
    wall_s = 0.0
    if trace_path.exists():
        rows = [json.loads(line) for line in trace_path.read_text().splitlines() if line.strip()]
        calls = len(rows)
        err_calls = sum(1 for r in rows if not r.get("ok", True))
        if len(rows) >= 2:
            wall_s = float(rows[-1].get("ts", 0.0)) - float(rows[0].get("ts", 0.0))

    passed = after_drc["unrouted"] == 0 and added_err == 0 and goal_ok
    edge_bb = tuple(m["edge_bbox_mm"])
    render_board_and_zoom(
        work_pcb,
        trial_dir / "03_solved_full.png",
        trial_dir / "03_solved_zoom.png",
        edge_bb,
        edge_bb,
        title=f"{m['board']} — AI Solved (unr={after_drc['unrouted']}, +err={added_err})",
    )
    _make_triptych(
        trial_dir / "01_clean_zoom.png",
        trial_dir / "02_perturbed_zoom.png",
        trial_dir / "03_solved_zoom.png",
        trial_dir / "04_compare.png",
    )

    rec = {
        "board": m["board"],
        "passed": passed,
        "unrouted": after_drc["unrouted"],
        "added_errors": added_err,
        "goal_ok": goal_ok,
        "goal_notes": goal_notes,
        "calls": calls,
        "err_calls": err_calls,
        "wall_s": round(wall_s, 1),
    }
    print(
        f"[{'PASS' if passed else 'FAIL'}] {m['board']:26s} unr={after_drc['unrouted']} +err={added_err} "
        f"goal={goal_ok}({'; '.join(goal_notes)}) calls={calls:2d} wall={wall_s:5.1f}s"
    )
    return rec


def main() -> None:
    suite_dir = Path(sys.argv[1])
    suite = json.loads((suite_dir / "suite_manifest.json").read_text(encoding="utf-8"))
    results = [verify_one(suite_dir / b["board"]) for b in suite["boards"]]
    passed = sum(1 for r in results if r["passed"])
    (suite_dir / "results.json").write_text(json.dumps({"passed": passed, "total": len(results), "results": results}, indent=2), encoding="utf-8")
    print(f"\nTask H Summary: {passed}/{len(results)} PASS")


if __name__ == "__main__":
    main()
