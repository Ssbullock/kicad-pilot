#!/usr/bin/env python3
"""Deterministic verification + visual comparison for Task C (Edge-Connector + Support Subcircuit Ratsnest).

Measures:
- unrouted airwires & DRC delta (errors, warnings, hole_clearance, starved_thermal, courtyard)
- connector edge alignment (distance to target Edge.Cuts edge) & rotation error (catches sideways/backwards USB-C!)
- subcircuit placement distance vs human & cluster spread ratio (catches scattered R5/R6!)
- routing detour ratio (routed length / Manhattan length) to catch boomerang loops
- renders 03_solved_zoom.png + 04_compare.png (Human | Perturbed | Solved)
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

from kipy.util.units import to_mm  # noqa: E402

from evals.prepare_task_a import render_board_and_zoom, run_drc_metrics  # noqa: E402
from tools.headless_board import HeadlessBoard  # noqa: E402
from tools.ipc_client import normalize_net_name  # noqa: E402
from tools.placement import _fp_bbox_mm  # noqa: E402


def _ang_diff(a: float, b: float) -> float:
    d = abs((a - b) % 360.0)
    return min(d, 360.0 - d)


def _edge_distance_mm(bb: tuple[float, float, float, float], edge_bb: list[float], edge: str) -> float:
    bx0, by0, bx1, by1 = edge_bb
    if edge == "left":
        return abs(bb[0] - bx0)
    if edge == "right":
        return abs(bx1 - bb[2])
    if edge == "top":
        return abs(bb[1] - by0)
    return abs(by1 - bb[3])


def _cluster_spread(coords: list[tuple[float, float]]) -> float:
    if len(coords) < 2:
        return 0.0
    cx = sum(x for x, _ in coords) / len(coords)
    cy = sum(y for _, y in coords) / len(coords)
    return sum(math.hypot(x - cx, y - cy) for x, y in coords) / len(coords)


def _compute_detour_metrics(board: HeadlessBoard, signal_nets: list[str]) -> dict[str, Any]:
    sig_norm = {normalize_net_name(n) for n in signal_nets}
    net_len: dict[str, float] = {}
    net_segs: dict[str, int] = {}
    net_vias: dict[str, int] = {}
    for tr in board.get_tracks():
        nn = tr.net.name if tr.net and tr.net.name else ""
        nk = normalize_net_name(nn)
        if nk in sig_norm:
            sx, sy = to_mm(tr.start.x), to_mm(tr.start.y)
            ex, ey = to_mm(tr.end.x), to_mm(tr.end.y)
            net_len[nk] = net_len.get(nk, 0.0) + math.hypot(ex - sx, ey - sy)
            net_segs[nk] = net_segs.get(nk, 0) + 1
    for v in board.get_vias():
        nn = v.net.name if v.net and v.net.name else ""
        nk = normalize_net_name(nn)
        if nk in sig_norm:
            net_vias[nk] = net_vias.get(nk, 0) + 1

    # Estimate Manhattan span per signal net from pad positions
    pad_pts: dict[str, list[tuple[float, float]]] = {}
    for fp in board.get_footprints():
        if fp.definition:
            for p in fp.definition.pads:
                nn = p.net.name if p.net and p.net.name else ""
                nk = normalize_net_name(nn)
                if nk in sig_norm:
                    pad_pts.setdefault(nk, []).append((to_mm(p.position.x), to_mm(p.position.y)))

    detours: dict[str, float] = {}
    for nk, pts in pad_pts.items():
        if len(pts) < 2 or nk not in net_len:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        span = (max(xs) - min(xs)) + (max(ys) - min(ys))
        if span >= 2.0:
            detours[nk] = round(net_len[nk] / span, 2)

    max_detour = max(detours.values()) if detours else 1.0
    return {
        "total_signal_segments": sum(net_segs.values()),
        "total_signal_vias": sum(net_vias.values()),
        "total_signal_length_mm": round(sum(net_len.values()), 2),
        "max_detour_ratio": round(max_detour, 2),
        "detour_by_net": detours,
    }


def _make_comparison_strip(trial_dir: Path) -> None:
    imgs = []
    for fname, label in [
        ("01_clean_zoom.png", "HUMAN REFERENCE"),
        ("02_perturbed_zoom.png", "PERTURBED (OFF-BOARD)"),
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
        nw = max(1, int(im.width * scale))
        resized.append((label, im.resize((nw, th), Image.Resampling.LANCZOS)))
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
    by_ref = {fp.reference_field.text.value: fp for fp in board.get_footprints() if fp.reference_field}

    edge_bb = manifest["edge_bbox_mm"]
    bx0, by0, bx1, by1 = edge_bb
    conn_ref = manifest["connector_ref"]
    conn_edge = manifest["connector_edge"]
    human_parts = manifest["human_parts"]

    # Connector orientation & edge check
    conn_fp = by_ref.get(conn_ref)
    conn_bb = _fp_bbox_mm(board, conn_fp) if conn_fp else (0, 0, 0, 0)
    conn_rot = float(conn_fp.orientation.degrees if hasattr(conn_fp.orientation, "degrees") else conn_fp.orientation) % 360.0 if conn_fp else 0.0
    conn_rot_err = _ang_diff(conn_rot, human_parts[conn_ref]["rotation_deg"])
    conn_edge_dist = _edge_distance_mm(conn_bb, edge_bb, conn_edge)

    # Placement accuracy & spread
    pos_errs = []
    solved_coords = []
    human_coords = []
    offboard_remaining = []
    for r, hinfo in human_parts.items():
        fp = by_ref.get(r)
        if not fp:
            continue
        px, py = to_mm(fp.position.x), to_mm(fp.position.y)
        pos_errs.append(math.hypot(px - hinfo["x_mm"], py - hinfo["y_mm"]))
        solved_coords.append((px, py))
        human_coords.append((hinfo["x_mm"], hinfo["y_mm"]))
        if not (bx0 <= px <= bx1 and by0 <= py <= by1):
            offboard_remaining.append(r)

    human_spread = _cluster_spread(human_coords)
    solved_spread = _cluster_spread(solved_coords)
    spread_ratio = round(solved_spread / max(human_spread, 1.0), 2)

    routing = _compute_detour_metrics(board, manifest["signal_nets"])

    # Trace stats
    trace_file = trial_dir / "trace.jsonl"
    tool_calls = 0
    tool_errors = 0
    used_render = False
    if trace_file.exists():
        for line in trace_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            tool_calls += 1
            if rec.get("error") or (rec.get("summary") or {}).get("status") == "error":
                tool_errors += 1
            if rec.get("tool") == "render_board_view":
                used_render = True

    base_err = manifest["baseline_drc"]["errors"]
    added_errors = max(0, drc["errors"] - base_err)
    passed = (
        drc["unrouted"] == 0
        and added_errors == 0
        and not offboard_remaining
        and conn_rot_err <= 5.0
        and conn_edge_dist <= 3.0
    )

    hotspots = []
    for v in drc.get("violations", [])[:25]:
        pos = v.get("pos") or {}
        if "x" in pos and "y" in pos:
            hotspots.append({"x": pos["x"], "y": pos["y"], "label": v.get("type", "drc")})

    render_board_and_zoom(
        work_pcb,
        trial_dir / "03_solved_full.png",
        trial_dir / "03_solved_zoom.png",
        tuple(manifest["crop_mm"]),
        tuple(edge_bb),
        title=f"{manifest['board']} — Solved (unr={drc['unrouted']}, +err={added_errors}, rot_err={conn_rot_err:.0f}°)",
        hotspots=hotspots,
    )
    _make_comparison_strip(trial_dir)

    result = {
        "board": manifest["board"],
        "passed": passed,
        "unrouted": drc["unrouted"],
        "added_errors": added_errors,
        "total_errors": drc["errors"],
        "error_types": drc.get("error_types", []),
        "offboard_remaining": offboard_remaining,
        "connector_rot_err_deg": round(conn_rot_err, 1),
        "connector_edge_dist_mm": round(conn_edge_dist, 2),
        "mean_pos_err_mm": round(sum(pos_errs) / max(len(pos_errs), 1), 2),
        "spread_ratio_vs_human": spread_ratio,
        "routing": routing,
        "tool_calls": tool_calls,
        "tool_errors": tool_errors,
        "used_render_board_view": used_render,
    }
    (trial_dir / "verify_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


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
        status = "PASS" if res["passed"] else "FAIL"
        print(
            f"[{status}] {res['board']:26s} unr={res['unrouted']} +err={res['added_errors']} "
            f"rot_err={res['connector_rot_err_deg']:5.1f}° edge={res['connector_edge_dist_mm']:4.2f}mm "
            f"spread={res['spread_ratio_vs_human']:4.2f}x detour={res['routing']['max_detour_ratio']:4.2f}x "
            f"calls={res['tool_calls']:2d} err={res['tool_errors']:2d} vis={res['used_render_board_view']}"
        )
    (suite_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
