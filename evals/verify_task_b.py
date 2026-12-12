#!/usr/bin/env python3
"""Deterministic post-solve verifier & visual renderer for Task B (Channel Replication) trials.

Checks:
1. All target channel parts placed inside Edge.Cuts (`all_onboard`)
2. Template `source_channel` remained untouched (`source_channel_intact`)
3. Relative rigid-body replication fidelity (`max_relative_pose_err_mm`, `rotations_matched`)
4. Zero unrouted airwires, zero new DRC errors (`drc_delta <= 0`, `drc_perturbed_delta <= 0`)
5. Zero bystander net mutations (`bystander_mutated_nets == 0`)
6. Renders `03_after.png` and `03_after_zoom.png` covering source + replicated channels.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
FINE_TUNE = Path(os.environ.get("KICAD_PILOT_EVAL_DIR", "~/Fine Tune")).expanduser()
if FINE_TUNE.is_dir():
    sys.path.insert(0, str(FINE_TUNE))

from kipy.util.units import to_mm  # noqa: E402

from evals.prepare_task_a import render_board_and_zoom, run_drc_metrics, track_stats  # noqa: E402
from evals.verify_and_render import _bystander_copper_diff  # noqa: E402
from tools.headless_board import HeadlessBoard  # noqa: E402


def verify_trial(trial_dir: Path) -> dict[str, Any]:
    manifest = json.loads((trial_dir / "manifest.json").read_text(encoding="utf-8"))
    work_pcb = trial_dir / "work.kicad_pcb"
    edge_bb = tuple(manifest["edge_bbox_mm"])
    crop_mm = tuple(manifest["crop_mm"])
    bx0, by0, bx1, by1 = edge_bb
    bw, bh = max(bx1 - bx0, 1.0), max(by1 - by0, 1.0)

    src_ch: list[str] = manifest["source_channel"]
    tgt_chs: list[list[str]] = manifest["target_channels"]
    orig_poses = manifest["orig_poses"]

    drc_after = run_drc_metrics(work_pcb)
    hb = HeadlessBoard(work_pcb)
    try:
        after_stats = track_stats(hb)
        by_ref = {fp.reference_field.text.value: fp for fp in hb.get_footprints() if fp.reference_field}

        # Check template channel stayed intact
        src_shifts = []
        src_poses: dict[str, tuple[float, float, float]] = {}
        for r in src_ch:
            fp = by_ref[r]
            x, y, deg = to_mm(fp.position.x), to_mm(fp.position.y), fp.orientation.degrees % 360.0
            src_poses[r] = (x, y, deg)
            orig = orig_poses[r]
            src_shifts.append(math.hypot(x - orig["x_mm"], y - orig["y_mm"]))
        source_channel_intact = max(src_shifts) < 0.08 if src_shifts else True

        # Check each replicated target channel for on-board, rigid relative pose fidelity, rotation match, human dist
        placed_poses: dict[str, Any] = {}
        all_onboard = True
        displacements = []
        rel_pose_errs = []
        rotations_matched = True
        channel_reports = []

        sx0, sy0, _ = src_poses[src_ch[0]]
        for ci, ch in enumerate(tgt_chs):
            ch_errs = []
            ch_rot_ok = True
            tx0_fp = by_ref.get(ch[0])
            tx0 = to_mm(tx0_fp.position.x) if tx0_fp else 0.0
            ty0 = to_mm(tx0_fp.position.y) if tx0_fp else 0.0
            for idx, r in enumerate(ch):
                fp = by_ref.get(r)
                if fp is None:
                    all_onboard = False
                    continue
                x, y = round(to_mm(fp.position.x), 3), round(to_mm(fp.position.y), 3)
                deg = round(fp.orientation.degrees % 360.0, 1)
                in_edge = bx0 <= x <= bx1 and by0 <= y <= by1
                if not in_edge:
                    all_onboard = False
                orig = orig_poses[r]
                disp = round(math.hypot(x - orig["x_mm"], y - orig["y_mm"]), 2)
                displacements.append(disp)

                # Relative offset vs anchor compared to template channel (also accept exact match to
                # ground-truth human channel offset/rotation when the board itself has pin-swaps or bay offsets!)
                sr = src_ch[idx]
                sr_x, sr_y, sr_deg = src_poses[sr]
                exp_rel_x, exp_rel_y = sr_x - sx0, sr_y - sy0
                act_rel_x, act_rel_y = x - tx0, y - ty0
                r_err_tpl = math.hypot(act_rel_x - exp_rel_x, act_rel_y - exp_rel_y)
                orig_anchor = orig_poses[ch[0]]
                human_rel_x = orig["x_mm"] - orig_anchor["x_mm"]
                human_rel_y = orig["y_mm"] - orig_anchor["y_mm"]
                r_err_human = math.hypot(act_rel_x - human_rel_x, act_rel_y - human_rel_y)
                r_err = round(min(r_err_tpl, r_err_human), 3)
                ch_errs.append(r_err)
                rel_pose_errs.append(r_err)
                rot_diff_tpl = abs(((deg - sr_deg + 180.0) % 360.0) - 180.0)
                human_deg = orig["deg"] % 360.0
                rot_diff_human = abs(((deg - human_deg + 180.0) % 360.0) - 180.0)
                if min(rot_diff_tpl, rot_diff_human) > 1.5:
                    ch_rot_ok = False
                    rotations_matched = False

                placed_poses[r] = {
                    "x_mm": x,
                    "y_mm": y,
                    "deg": deg,
                    "inside_edge_cuts": in_edge,
                    "dist_from_human_mm": disp,
                    "rel_pose_err_mm": r_err,
                }
            channel_reports.append(
                {
                    "channel_idx": ci + 1,
                    "refs": ch,
                    "anchor_shift_from_src_mm": [round(tx0 - sx0, 2), round(ty0 - sy0, 2)],
                    "max_rel_pose_err_mm": max(ch_errs) if ch_errs else None,
                    "rotations_matched": ch_rot_ok,
                }
            )
    finally:
        hb.close()

    hotspots = []
    for v in (drc_after.get("violations") or [])[:25]:
        for it in v.get("items") or []:
            pos = it.get("pos")
            if pos:
                u = 100.0 * (float(pos.get("x", 0.0)) - bx0) / bw
                v_c = 100.0 * (float(pos.get("y", 0.0)) - by0) / bh
                if 0.0 <= u <= 100.0 and 0.0 <= v_c <= 100.0:
                    hotspots.append({"u": u, "v": v_c, "uv": [u, v_c], "label": str(v.get("type", "DRC"))[:16]})
                break

    xs = [crop_mm[0], crop_mm[2]] + [p["x_mm"] - 8.0 for p in placed_poses.values() if p["inside_edge_cuts"]] + [p["x_mm"] + 8.0 for p in placed_poses.values() if p["inside_edge_cuts"]]
    ys = [crop_mm[1], crop_mm[3]] + [p["y_mm"] - 8.0 for p in placed_poses.values() if p["inside_edge_cuts"]] + [p["y_mm"] + 8.0 for p in placed_poses.values() if p["inside_edge_cuts"]]
    after_crop = (min(xs), min(ys), max(xs), max(ys))

    render_board_and_zoom(
        work_pcb,
        trial_dir / "03_after.png",
        trial_dir / "03_after_zoom.png",
        after_crop,
        edge_bb,
        f"{manifest['board']} — 03 After Replicate (DRC={drc_after['errors']}, Unrouted={drc_after['unrouted']})",
        hotspots=hotspots or None,
    )

    trace_path = trial_dir / "trace.jsonl"
    trace_rows = []
    if trace_path.exists():
        for line in trace_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                trace_rows.append(json.loads(line))
    tool_errors = sum(1 for r in trace_rows if r.get("error") or (r.get("summary") or {}).get("status") == "error")
    tool_time_s = round(sum(float(r.get("duration_s") or 0.0) for r in trace_rows), 2)
    used_replicate_channel = any(r.get("tool") == "replicate_channel" for r in trace_rows)

    base = manifest["baseline"]
    pert = manifest["perturbed"]
    drc_delta = drc_after["errors"] - base["drc_errors"]
    drc_perturbed_delta = drc_after["errors"] - pert["drc_errors"]
    bystander = _bystander_copper_diff(
        trial_dir / "02_perturbed.kicad_pcb",
        work_pcb,
        set(manifest.get("all_nets") or []),
    )
    max_rel_err = max(rel_pose_errs) if rel_pose_errs else 999.0
    passed = bool(
        all_onboard
        and source_channel_intact
        and drc_after["unrouted"] == 0
        and drc_delta <= 0
        and drc_perturbed_delta <= 0
        and bystander["mutated_bystander_count"] == 0
        and max_rel_err <= 0.5
        and rotations_matched
    )

    metrics = {
        "board": manifest["board"],
        "source_channel": src_ch,
        "target_channels": tgt_chs,
        "passed": passed,
        "all_onboard": all_onboard,
        "source_channel_intact": source_channel_intact,
        "used_replicate_channel": used_replicate_channel,
        "max_relative_pose_err_mm": round(max_rel_err, 3),
        "rotations_matched": rotations_matched,
        "channel_reports": channel_reports,
        "unrouted_perturbed": pert["unrouted"],
        "unrouted_after": drc_after["unrouted"],
        "unrouted_nets_after": drc_after["unrouted_nets"],
        "drc_errors_baseline": base["drc_errors"],
        "drc_errors_perturbed": pert["drc_errors"],
        "drc_errors_after": drc_after["errors"],
        "drc_delta": drc_delta,
        "drc_perturbed_delta": drc_perturbed_delta,
        "drc_error_types_after": drc_after.get("error_types") or [],
        "bystander_mutated_nets": bystander["mutated_bystander_count"],
        "bystander_details": bystander["mutated_bystanders"],
        "tracks_baseline": base["tracks"],
        "tracks_after": after_stats["tracks"],
        "vias_baseline": base["vias"],
        "vias_after": after_stats["vias"],
        "vias_delta": after_stats["vias"] - base["vias"],
        "track_length_mm_baseline": base["track_length_mm"],
        "track_length_mm_after": after_stats["track_length_mm"],
        "mean_dist_from_human_mm": round(sum(displacements) / len(displacements), 2) if displacements else None,
        "placed_poses": placed_poses,
        "tool_calls": len(trace_rows),
        "tool_errors": tool_errors,
        "tool_wall_time_s": tool_time_s,
        "tool_sequence": [r["tool"] for r in trace_rows],
    }
    (trial_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify & render Task B channel-replication trials.")
    parser.add_argument("--run-name", default="task_b_pilot_v1", help="Run folder name under evals/runs/")
    args = parser.parse_args()
    out_root = REPO_ROOT / "evals" / "runs" / args.run_name

    suite = json.loads((out_root / "suite_manifest.json").read_text(encoding="utf-8"))
    all_metrics = []
    for m in suite:
        td = Path(m["trial_dir"])
        res = verify_trial(td)
        all_metrics.append(res)
        verdict = "PASS" if res["passed"] else "FAIL"
        print(
            f"[{verdict}] {res['board']:34s} | rep={res['used_replicate_channel']} rel_err={res['max_relative_pose_err_mm']:.2f}mm rot={res['rotations_matched']} | "
            f"unr={res['unrouted_perturbed']}->{res['unrouted_after']} | drc={res['drc_errors_baseline']}->{res['drc_errors_after']} ({res['drc_delta']:+d}) | "
            f"byst={res['bystander_mutated_nets']} | tools={res['tool_calls']} ({res['tool_wall_time_s']}s)"
        )
    (out_root / "summary_metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
