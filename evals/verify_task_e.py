#!/usr/bin/env python3
"""Deterministic verification + latency profiler for Task E (Blocked-Route Reasoning, Shove & Escape-Stubs)."""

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


def _make_strip(trial_dir: Path) -> None:
    imgs = []
    for fname, label in [("02_blocked_zoom.png", "BLOCKED (UNROUTED)"), ("03_solved_zoom.png", "SOLVED")]:
        p = trial_dir / fname
        if p.exists():
            imgs.append((label, Image.open(p).convert("RGB")))
    if not imgs:
        return
    th = 500
    resized = []
    for label, im in imgs:
        scale = th / max(im.height, 1)
        resized.append((label, im.resize((max(1, int(im.width * scale)), th), Image.Resampling.LANCZOS)))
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

    tnet_norm = normalize_net_name(manifest["target_net"])
    routed_len = 0.0
    segs = 0
    vias = 0
    for tr in board.get_tracks():
        if isinstance(tr, Track) and tr.net and normalize_net_name(tr.net.name) == tnet_norm:
            routed_len += math.hypot(to_mm(tr.end.x) - to_mm(tr.start.x), to_mm(tr.end.y) - to_mm(tr.start.y))
            segs += 1
    for v in board.get_vias():
        if v.net and normalize_net_name(v.net.name) == tnet_norm:
            vias += 1

    px0, py0 = manifest["blocked_pad_xy"]
    px1, py1 = manifest["other_pad_xy"]
    manhattan = abs(px1 - px0) + abs(py1 - py0)
    detour = round(routed_len / max(manhattan, 1.0), 2) if routed_len > 0 else 0.0

    trace_file = trial_dir / "trace.jsonl"
    tool_calls = 0
    tool_errors = 0
    total_tool_s = 0.0
    wall_s = 0.0
    used_diag = False
    if trace_file.exists():
        recs = [json.loads(l) for l in trace_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        tool_calls = len(recs)
        if len(recs) >= 2:
            wall_s = round(recs[-1]["ts"] - recs[0]["ts"], 1)
        elif len(recs) == 1:
            wall_s = round(recs[0]["duration_s"], 1)
        for rec in recs:
            total_tool_s += float(rec.get("duration_s") or 0.0)
            if rec.get("error") or (rec.get("summary") or {}).get("status") == "error":
                tool_errors += 1
            if rec.get("tool") == "diagnose_unrouted_net":
                used_diag = True

    added_errors = max(0, drc["errors"] - manifest["baseline_drc"]["errors"])
    passed = drc["unrouted"] == 0 and added_errors == 0 and detour <= 2.2 and segs > 0

    hotspots = [
        {"x": v["pos"]["x"], "y": v["pos"]["y"], "label": v.get("type", "drc")}
        for v in drc.get("violations", [])[:25]
        if isinstance(v.get("pos"), dict) and "x" in v["pos"] and "y" in v["pos"]
    ]
    render_board_and_zoom(
        work_pcb,
        trial_dir / "03_solved_full.png",
        trial_dir / "03_solved_zoom.png",
        tuple(manifest["crop_mm"]),
        tuple(manifest["edge_bbox_mm"]),
        title=f"{manifest['board']} — Solved {manifest['target_net']} (unr={drc['unrouted']}, +err={added_errors}, detour={detour}x)",
        hotspots=hotspots,
    )
    _make_strip(trial_dir)

    res = {
        "board": manifest["board"],
        "copper_layers": manifest["copper_layers"],
        "target_net": manifest["target_net"],
        "passed": passed,
        "unrouted": drc["unrouted"],
        "added_errors": added_errors,
        "segs": segs,
        "vias": vias,
        "detour_ratio": detour,
        "used_diagnose": used_diag,
        "tool_calls": tool_calls,
        "tool_errors": tool_errors,
        "total_tool_time_s": round(total_tool_s, 2),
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
            f"[{st}] {res['board']:24s} {res['copper_layers']}L net={res['target_net']:18s} "
            f"unr={res['unrouted']} +err={res['added_errors']} detour={res['detour_ratio']:4.2f}x "
            f"segs={res['segs']:2d} vias={res['vias']} calls={res['tool_calls']:2d} err={res['tool_errors']} "
            f"tool_s={res['total_tool_time_s']:4.1f}s wall={res['wall_clock_s']:5.1f}s"
        )
    (suite_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
