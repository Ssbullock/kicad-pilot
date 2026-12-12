#!/usr/bin/env python3
"""Deterministic verification + latency profiler for Task F (Differential-Pair Routing & Length/Skew Tuning)."""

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
    for fname, label in [
        ("01_clean_zoom.png", "HUMAN REFERENCE"),
        ("02_unrouted_zoom.png", "UNROUTED"),
        ("03_solved_zoom.png", "AI SOLVED"),
    ]:
        p = trial_dir / fname
        if p.exists():
            imgs.append((label, Image.open(p).convert("RGB")))
    if not imgs:
        return
    th = 480
    resized = []
    for label, im in imgs:
        scale = th / max(im.height, 1)
        resized.append((label, im.resize((max(1, int(im.width * scale)), th), Image.Resampling.LANCZOS)))
    total_w = sum(im.width for _, im in resized) + 12 * (len(resized) - 1)
    canvas = Image.new("RGB", (total_w, th + 32), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    x = 0
    for label, im in resized:
        draw.text((x + 8, 8), label, fill=(235, 235, 240))
        canvas.paste(im, (x, 32))
        x += im.width + 12
    canvas.save(trial_dir / "04_compare.png", optimize=True)


def verify_trial(trial_dir: Path) -> dict[str, Any]:
    manifest = json.loads((trial_dir / "manifest.json").read_text(encoding="utf-8"))
    work_pcb = trial_dir / "work.kicad_pcb"
    drc = run_drc_metrics(work_pcb)
    board = HeadlessBoard(work_pcb)

    pn = normalize_net_name(manifest["p_net"])
    nn = normalize_net_name(manifest["n_net"])
    len_p = len_n = 0.0
    vias_p = vias_n = 0
    for tr in board.get_tracks():
        if isinstance(tr, Track) and tr.net and tr.net.name:
            nk = normalize_net_name(tr.net.name)
            seg_l = math.hypot(to_mm(tr.end.x) - to_mm(tr.start.x), to_mm(tr.end.y) - to_mm(tr.start.y))
            if nk == pn:
                len_p += seg_l
            elif nk == nn:
                len_n += seg_l
    for v in board.get_vias():
        if v.net and v.net.name:
            nk = normalize_net_name(v.net.name)
            if nk == pn:
                vias_p += 1
            elif nk == nn:
                vias_n += 1

    skew_mm = round(abs(len_p - len_n), 3)
    detour = round(0.5 * (len_p + len_n) / max(manifest["span_mm"], 1.0), 2)

    trace_file = trial_dir / "trace.jsonl"
    tool_calls = tool_errors = 0
    total_tool_s = wall_s = 0.0
    used_diff = used_skew = used_tune = False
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
            tn = rec.get("tool", "")
            if tn == "autoroute_diff_pairs":
                used_diff = True
            elif tn == "check_diff_pair_skew":
                used_skew = True
            elif tn == "tune_trace_length":
                used_tune = True

    added_errors = max(0, drc["errors"] - manifest["baseline_drc"]["errors"])
    passed = drc["unrouted"] == 0 and added_errors == 0 and skew_mm <= 0.55 and len_p > 0 and len_n > 0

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
        title=f"{manifest['board']} — Solved (unr={drc['unrouted']}, +err={added_errors}, skew={skew_mm:.2f}mm)",
        hotspots=hotspots,
    )
    _make_strip(trial_dir)

    res = {
        "board": manifest["board"],
        "copper_layers": manifest["copper_layers"],
        "pair": f"{manifest['p_net']} / {manifest['n_net']}",
        "passed": passed,
        "unrouted": drc["unrouted"],
        "added_errors": added_errors,
        "len_p_mm": round(len_p, 2),
        "len_n_mm": round(len_n, 2),
        "skew_mm": skew_mm,
        "human_skew_mm": manifest["human_skew_mm"],
        "vias_p_n": [vias_p, vias_n],
        "detour_ratio": detour,
        "used_diff": used_diff,
        "used_skew": used_skew,
        "used_tune": used_tune,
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
            f"[{st}] {res['board']:24s} {res['copper_layers']}L {res['pair']:28s} "
            f"unr={res['unrouted']} +err={res['added_errors']} skew={res['skew_mm']:5.2f}mm (hum={res['human_skew_mm']:.2f}) "
            f"vias={res['vias_p_n']} calls={res['tool_calls']:2d} err={res['tool_errors']} "
            f"tool_s={res['total_tool_time_s']:4.1f}s wall={res['wall_clock_s']:5.1f}s"
        )
    (suite_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
