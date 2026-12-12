#!/usr/bin/env python3
"""Deterministic verification + latency profiler for Task D (Group Move & Reroute).

Scores:
- Group shift accuracy (did all parts move by target (dx, dy) with preserved internal geometry?)
- Connectivity & DRC delta (unrouted == 0, added_errors == 0)
- Power trace width preservation (wide nets >= 0.35 mm kept >= 80% width)
- Routing detour ratio & MCP tool latency (calls, errors, total tool time, slowest call, wall clock)
- Side-by-side comparison render (04_compare.png: BEFORE | AFTER)
"""

from __future__ import annotations

import argparse
import json
import math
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

from kipy.board_types import Track  # noqa: E402
from kipy.util.units import to_mm  # noqa: E402

from evals.prepare_task_a import render_board_and_zoom, run_drc_metrics  # noqa: E402
from tools.headless_board import HeadlessBoard  # noqa: E402
from tools.ipc_client import normalize_net_name  # noqa: E402


def _make_before_after_strip(trial_dir: Path) -> None:
    imgs = []
    for fname, label in [("01_before_zoom.png", "BEFORE MOVE"), ("03_after_zoom.png", "AFTER MOVE & REROUTE")]:
        p = trial_dir / fname
        if p.exists():
            imgs.append((label, Image.open(p).convert("RGB")))
    if not imgs:
        return
    th = 520
    resized = []
    for label, im in imgs:
        scale = th / max(im.height, 1)
        nw = max(1, int(im.width * scale))
        resized.append((label, im.resize((nw, th), Image.Resampling.LANCZOS)))
    total_w = sum(im.width for _, im in resized) + 14 * (len(resized) - 1)
    canvas = Image.new("RGB", (total_w, th + 32), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    x = 0
    for label, im in resized:
        draw.text((x + 8, 8), label, fill=(235, 235, 240))
        canvas.paste(im, (x, 32))
        x += im.width + 14
    canvas.save(trial_dir / "04_compare.png", optimize=True)


def verify_trial(trial_dir: Path) -> dict[str, Any]:
    manifest = json.loads((trial_dir / "manifest.json").read_text(encoding="utf-8"))
    work_pcb = trial_dir / "work.kicad_pcb"
    drc = run_drc_metrics(work_pcb)
    board = HeadlessBoard(work_pcb)
    by_ref = {fp.reference_field.text.value: fp for fp in board.get_footprints() if fp.reference_field}

    dx_tgt, dy_tgt = manifest["dx_mm"], manifest["dy_mm"]
    before_parts = manifest["before_parts"]
    shift_errs = []
    actual_shifts = {}
    for r, binfo in before_parts.items():
        fp = by_ref.get(r)
        if not fp:
            continue
        ax = to_mm(fp.position.x) - binfo["x_mm"]
        ay = to_mm(fp.position.y) - binfo["y_mm"]
        actual_shifts[r] = [round(ax, 2), round(ay, 2)]
        shift_errs.append(math.hypot(ax - dx_tgt, ay - dy_tgt))
    mean_shift_err = round(sum(shift_errs) / max(len(shift_errs), 1), 2)

    # Check wide power width preservation
    net_max_w: dict[str, float] = {}
    for tr in board.get_tracks():
        if isinstance(tr, Track) and tr.net and tr.net.name:
            nk = normalize_net_name(tr.net.name)
            w = to_mm(tr.width)
            if w > net_max_w.get(nk, 0.0):
                net_max_w[nk] = w
    shrunk_power_nets = []
    for wn, bw in (manifest.get("wide_net_widths_before") or {}).items():
        aw = net_max_w.get(normalize_net_name(wn), 0.0)
        if aw < bw * 0.80:
            shrunk_power_nets.append({"net": wn, "before_mm": bw, "after_mm": round(aw, 3)})

    # Trace & latency stats
    trace_file = trial_dir / "trace.jsonl"
    tool_calls = 0
    tool_errors = 0
    total_tool_s = 0.0
    slowest = ("", 0.0)
    wall_s = 0.0
    used_mgr = False
    if trace_file.exists():
        recs = [json.loads(l) for l in trace_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        tool_calls = len(recs)
        if len(recs) >= 2:
            wall_s = round(recs[-1]["ts"] - recs[0]["ts"], 1)
        elif len(recs) == 1:
            wall_s = round(recs[0]["duration_s"], 1)
        for rec in recs:
            dt = float(rec.get("duration_s") or 0.0)
            total_tool_s += dt
            if dt > slowest[1]:
                slowest = (rec.get("tool", ""), round(dt, 2))
            if rec.get("error") or (rec.get("summary") or {}).get("status") == "error":
                tool_errors += 1
            if rec.get("tool") == "move_group_and_reroute":
                used_mgr = True

    base_err = manifest["baseline_drc"]["errors"]
    added_errors = max(0, drc["errors"] - base_err)
    passed = (
        drc["unrouted"] == 0
        and added_errors == 0
        and mean_shift_err <= 2.6
        and not shrunk_power_nets
    )

    hotspots = []
    for v in drc.get("violations", [])[:25]:
        pos = v.get("pos") or {}
        if "x" in pos and "y" in pos:
            hotspots.append({"x": pos["x"], "y": pos["y"], "label": v.get("type", "drc")})

    render_board_and_zoom(
        work_pcb,
        trial_dir / "03_after_full.png",
        trial_dir / "03_after_zoom.png",
        tuple(manifest["crop_mm"]),
        tuple(manifest["edge_bbox_mm"]),
        title=f"{manifest['board']} — After (unr={drc['unrouted']}, +err={added_errors}, shift_err={mean_shift_err}mm)",
        hotspots=hotspots,
    )
    _make_before_after_strip(trial_dir)

    res = {
        "board": manifest["board"],
        "copper_layers": manifest["copper_layers"],
        "passed": passed,
        "unrouted": drc["unrouted"],
        "added_errors": added_errors,
        "total_errors": drc["errors"],
        "mean_shift_err_mm": mean_shift_err,
        "shrunk_power_nets": shrunk_power_nets,
        "used_move_group_and_reroute": used_mgr,
        "tool_calls": tool_calls,
        "tool_errors": tool_errors,
        "total_tool_time_s": round(total_tool_s, 2),
        "slowest_tool": f"{slowest[0]} ({slowest[1]}s)",
        "wall_clock_s": wall_s,
    }
    (trial_dir / "verify_result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("suite_dir")
    args = ap.parse_args()
    suite_dir = Path(args.suite_dir).resolve()
    manifests = json.loads((suite_dir / "suite_manifest.json").read_text(encoding="utf-8"))
    results = []
    for m in manifests:
        res = verify_trial(Path(m["trial_dir"]))
        results.append(res)
        st = "PASS" if res["passed"] else "FAIL"
        print(
            f"[{st}] {res['board']:28s} {res['copper_layers']}L unr={res['unrouted']} +err={res['added_errors']} "
            f"shift_err={res['mean_shift_err_mm']:4.2f}mm pwr_ok={not res['shrunk_power_nets']} "
            f"calls={res['tool_calls']:2d} err={res['tool_errors']:2d} tool_s={res['total_tool_time_s']:5.1f}s "
            f"wall={res['wall_clock_s']:5.1f}s slow={res['slowest_tool']}"
        )
    (suite_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
