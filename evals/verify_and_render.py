#!/usr/bin/env python3
"""Deterministic post-solve verifier & visual renderer for Task A pilot trials.

For every trial in evals/runs/task_a_pilot_v1/:
1. Runs kicad-cli pcb drc on work.kicad_pcb (03_after)
2. Computes exact deltas vs 01_clean & 02_perturbed (drc_delta, unrouted_after,
   on_board_check, displacement_mm from original human placement, track/via deltas,
   tool call count & wall time from trace.jsonl)
3. Renders 03_after.png + 03_after_zoom.png (with DRC hotspot overlay if any!)
4. Writes metrics.json per trial and summary_metrics.json for the suite.
"""

from __future__ import annotations

import argparse
import collections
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
from tools.autoroute import _parse_pcb_segments_and_vias  # noqa: E402
from tools.headless_board import HeadlessBoard  # noqa: E402
from evals.prepare_task_a import OUT_ROOT, render_board_and_zoom, run_drc_metrics, track_stats  # noqa: E402


def _bystander_copper_diff(pert_pcb: Path, work_pcb: Path, allowed_nets: set[str]) -> dict[str, Any]:
    """Verify whether any untargeted bystander net had tracks or vias mutated between perturbed and after."""
    allow_low = {n.lower() for n in allowed_nets}
    b_segs, b_vias = _parse_pcb_segments_and_vias(pert_pcb)
    a_segs, a_vias = _parse_pcb_segments_and_vias(work_pcb)
    diff_segs = (collections.Counter(a_segs) - collections.Counter(b_segs)) + (collections.Counter(b_segs) - collections.Counter(a_segs))
    diff_vias = (collections.Counter(a_vias) - collections.Counter(b_vias)) + (collections.Counter(b_vias) - collections.Counter(a_vias))
    mutated: dict[str, dict[str, int]] = {}
    for s, cnt in diff_segs.items():
        if s[0] and s[0].lower() not in allow_low:
            mutated.setdefault(s[0], {"seg_diffs": 0, "via_diffs": 0})["seg_diffs"] += cnt
    for v, cnt in diff_vias.items():
        if v[0] and v[0].lower() not in allow_low:
            mutated.setdefault(v[0], {"seg_diffs": 0, "via_diffs": 0})["via_diffs"] += cnt
    return {"mutated_bystander_count": len(mutated), "mutated_bystanders": mutated}


def verify_trial(trial_dir: Path) -> dict[str, Any]:
    manifest = json.loads((trial_dir / "manifest.json").read_text(encoding="utf-8"))
    work_pcb = trial_dir / "work.kicad_pcb"
    edge_bb = tuple(manifest["edge_bbox_mm"])
    crop_mm = tuple(manifest["crop_mm"])
    bx0, by0, bx1, by1 = edge_bb
    bw, bh = max(bx1 - bx0, 1.0), max(by1 - by0, 1.0)

    drc_after = run_drc_metrics(work_pcb)
    hb = HeadlessBoard(work_pcb)
    try:
        after_stats = track_stats(hb)
        by_ref = {fp.reference_field.text.value: fp for fp in hb.get_footprints() if fp.reference_field}
        placed_poses: dict[str, Any] = {}
        all_onboard = True
        displacements = []
        for r in manifest["target_refs"]:
            fp = by_ref.get(r)
            if fp is None:
                all_onboard = False
                continue
            x, y = round(to_mm(fp.position.x), 3), round(to_mm(fp.position.y), 3)
            deg = round(fp.orientation.degrees, 1)
            in_edge = (bx0 <= x <= bx1 and by0 <= y <= by1)
            if not in_edge:
                all_onboard = False
            orig = manifest["orig_poses"][r]
            disp = round(math.hypot(x - orig["x_mm"], y - orig["y_mm"]), 2)
            displacements.append(disp)
            placed_poses[r] = {"x_mm": x, "y_mm": y, "deg": deg, "inside_edge_cuts": in_edge, "dist_from_human_mm": disp}
    finally:
        hb.close()

    # Build hotspot UV markers for any DRC errors
    hotspots = []
    for v in (drc_after.get("violations") or [])[:25]:
        for it in v.get("items") or []:
            pos = it.get("pos")
            if pos:
                u = 100.0 * (float(pos.get("x", 0.0)) - bx0) / bw
                v_c = 100.0 * (float(pos.get("y", 0.0)) - by0) / bh
                if 0.0 <= u <= 100.0 and 0.0 <= v_c <= 100.0:
                    hotspots.append({"uv": [u, v_c], "label": str(v.get("type", "DRC"))[:16]})
                break

    # Expand zoom crop to include both original cluster area AND newly placed parts
    xs = [crop_mm[0], crop_mm[2]] + [p["x_mm"] - 8.0 for p in placed_poses.values() if p["inside_edge_cuts"]] + [p["x_mm"] + 8.0 for p in placed_poses.values() if p["inside_edge_cuts"]]
    ys = [crop_mm[1], crop_mm[3]] + [p["y_mm"] - 8.0 for p in placed_poses.values() if p["inside_edge_cuts"]] + [p["y_mm"] + 8.0 for p in placed_poses.values() if p["inside_edge_cuts"]]
    after_crop = (min(xs), min(ys), max(xs), max(ys))

    render_board_and_zoom(
        work_pcb,
        trial_dir / "03_after.png",
        trial_dir / "03_after_zoom.png",
        after_crop,
        edge_bb,
        f"{manifest['board']} — 03 After Agent (DRC={drc_after['errors']}, Unrouted={drc_after['unrouted']})",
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

    base = manifest["baseline"]
    pert = manifest["perturbed"]
    drc_delta = drc_after["errors"] - base["drc_errors"]
    drc_perturbed_delta = drc_after["errors"] - pert["drc_errors"]
    bystander = _bystander_copper_diff(
        trial_dir / "02_perturbed.kicad_pcb",
        work_pcb,
        set(manifest.get("all_nets") or []),
    )
    passed = bool(
        all_onboard
        and drc_after["unrouted"] == 0
        and drc_delta <= 0
        and drc_perturbed_delta <= 0
        and bystander["mutated_bystander_count"] == 0
    )

    metrics = {
        "board": manifest["board"],
        "target_refs": manifest["target_refs"],
        "passed": passed,
        "all_onboard": all_onboard,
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
    parser = argparse.ArgumentParser(description="Verify & render Task A pilot trials.")
    parser.add_argument("--run-name", default="task_a_pilot_v1", help="Run folder name under evals/runs/")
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
            f"[{verdict}] {res['board']:24s} | onboard={res['all_onboard']} | "
            f"unrouted={res['unrouted_perturbed']}->{res['unrouted_after']} | "
            f"drc={res['drc_errors_baseline']}->{res['drc_errors_after']} (delta={res['drc_delta']:+d}) | "
            f"bystander={res['bystander_mutated_nets']} | vias_delta={res['vias_delta']:+d} | "
            f"tools={res['tool_calls']} ({res['tool_wall_time_s']}s)"
        )
    (out_root / "summary_metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
