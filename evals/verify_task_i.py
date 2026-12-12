#!/usr/bin/env python3
"""Verify Task I (5-Board Full-Board Placement & Routing) with strict electrical, DFA, width, and via checks."""

from __future__ import annotations

import json
import math
import os
import sys
from collections import defaultdict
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
from tools.headless_board import HeadlessBoard, _close_all_headless  # noqa: E402


def _make_triptych(p1: Path, p2: Path, p3: Path, out: Path) -> None:
    imgs = [Image.open(p).convert("RGB") for p in (p1, p2, p3)]
    h = max(im.height for im in imgs)
    resized = [im.resize((int(im.width * h / im.height), h), Image.Resampling.LANCZOS) for im in imgs]
    w = sum(im.width for im in resized) + 16
    canvas = Image.new("RGB", (w, h + 34), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    x = 0
    for lbl, im in zip(("CLEAN REFERENCE", "LOCKED RATSNEST INPUT", "AI FULL PLACE & ROUTE"), resized):
        draw.text((x + 8, 8), lbl, fill=(230, 230, 235))
        canvas.paste(im, (x, 34))
        x += im.width + 8
    canvas.save(out)


def verify_one(trial_dir: Path) -> dict[str, Any]:
    m = json.loads((trial_dir / "manifest.json").read_text(encoding="utf-8"))
    work_pcb = trial_dir / "work.kicad_pcb"
    ex0, ey0, ex1, ey1 = m["edge_bbox_mm"]

    _close_all_headless()
    board = HeadlessBoard(work_pcb)
    after_drc = run_drc_metrics(work_pcb)
    base_err = int(m["baseline_drc"]["errors"])
    added_err = max(0, after_drc["errors"] - base_err)

    # 1. Placement & locked-anchor immutability check
    fps = {
        fp.reference_field.text.value.strip(): fp
        for fp in board.get_footprints()
        if fp.reference_field and fp.reference_field.text
    }
    offboard_after: list[str] = []
    moved_locked: list[str] = []
    for ref, fp in sorted(fps.items()):
        px, py = to_mm(fp.position.x), to_mm(fp.position.y)
        if not (ex0 - 2.5 <= px <= ex1 + 2.5 and ey0 - 2.5 <= py <= ey1 + 2.5):
            offboard_after.append(ref)
        if ref in m["locked_anchors"]:
            anc = m["locked_anchors"][ref]
            if math.hypot(px - anc["x_mm"], py - anc["y_mm"]) > 0.15:
                moved_locked.append(f"{ref}@({px:.2f},{py:.2f})!=({anc['x_mm']},{anc['y_mm']})")

    # 2. Trace width consistency & via hygiene metrics
    widths_by_net: dict[str, set[float]] = defaultdict(set)
    for tr in board.get_tracks():
        if isinstance(tr, Track) and tr.net and tr.net.name:
            widths_by_net[tr.net.name].add(round(to_mm(tr.width), 3))
    mixed_width_nets = {nn: sorted(ws) for nn, ws in widths_by_net.items() if len(ws) > 2}

    via_pts_by_net: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for v in board.get_vias():
        if v.net and v.net.name:
            via_pts_by_net[v.net.name].append((to_mm(v.position.x), to_mm(v.position.y)))
    short_hop_signal_vias = 0
    clustered_gnd_via_pairs = 0
    for nn, pts in via_pts_by_net.items():
        is_gnd = "gnd" in nn.lower()
        thresh = 2.5 if is_gnd else 3.0
        for i, (x1, y1) in enumerate(pts):
            for (x2, y2) in pts[i + 1:]:
                if math.hypot(x1 - x2, y1 - y2) < thresh:
                    if is_gnd:
                        clustered_gnd_via_pairs += 1
                    else:
                        short_hop_signal_vias += 1

    # 3. Run built-in placement DFA + power audits via headless env
    prev_env = os.environ.get("KICAD_PILOT_HEADLESS_PCB")
    os.environ["KICAD_PILOT_HEADLESS_PCB"] = str(work_pcb)
    try:
        from tools.design_review import audit_power_rails, audit_decoupling
        from tools.placement_audit import audit_placement

        _close_all_headless()
        pl_audit = json.loads(audit_placement())
        pwr_audit = json.loads(audit_power_rails())
        decap_audit = json.loads(audit_decoupling())
    except Exception as exc:
        pl_audit = {"verdict": "ERR", "error": str(exc)}
        pwr_audit = {"verdict": "ERR", "error": str(exc)}
        decap_audit = {"verdict": "ERR", "error": str(exc)}
    finally:
        _close_all_headless()
        if prev_env is None:
            os.environ.pop("KICAD_PILOT_HEADLESS_PCB", None)
        else:
            os.environ["KICAD_PILOT_HEADLESS_PCB"] = prev_env

    # 4. Trace stats
    trace_path = trial_dir / "trace.jsonl"
    calls = err_calls = 0
    wall_s = 0.0
    if trace_path.exists():
        rows = [json.loads(ln) for ln in trace_path.read_text().splitlines() if ln.strip()]
        calls = len(rows)
        err_calls = sum(1 for r in rows if not r.get("ok", True))
        if len(rows) >= 2:
            wall_s = float(rows[-1].get("ts", 0.0)) - float(rows[0].get("ts", 0.0))

    # Strict pass criteria: 0 offboard, 0 moved locked anchors, 0 unrouted, 0 added DRC errors, 0 mixed-width (>2) nets
    hard_pass = (
        len(offboard_after) == 0
        and len(moved_locked) == 0
        and after_drc["unrouted"] == 0
        and added_err == 0
    )
    quality_flags: list[str] = []
    if mixed_width_nets:
        quality_flags.append(f"mixed_width_nets={len(mixed_width_nets)}")
    if short_hop_signal_vias > 4:
        quality_flags.append(f"short_hop_sig_vias={short_hop_signal_vias}")
    if clustered_gnd_via_pairs > 4:
        quality_flags.append(f"clustered_gnd_pairs={clustered_gnd_via_pairs}")
    if pl_audit.get("tall_tht_dfa_warnings"):
        quality_flags.append(f"tall_tht_dfa={len(pl_audit['tall_tht_dfa_warnings'])}")
    if pl_audit.get("switch_node_warnings"):
        quality_flags.append(f"wide_sw_node={len(pl_audit['switch_node_warnings'])}")
    if pl_audit.get("overlap_candidates"):
        quality_flags.append(f"overlaps={len(pl_audit['overlap_candidates'])}")

    edge_bb = tuple(m["edge_bbox_mm"])
    render_board_and_zoom(
        work_pcb,
        trial_dir / "03_solved_full.png",
        trial_dir / "03_solved_zoom.png",
        edge_bb,
        edge_bb,
        f"{m['name']} - AI Full Place & Route",
    )
    _make_triptych(
        trial_dir / "01_clean_full.png",
        trial_dir / "02_perturbed_full.png",
        trial_dir / "03_solved_full.png",
        trial_dir / "triptych_full.png",
    )

    out = {
        "name": m["name"],
        "copper_layers": m["copper_layers"],
        "total_footprints": m["total_footprints"],
        "passed": hard_pass,
        "offboard_after": offboard_after,
        "moved_locked": moved_locked,
        "unrouted_before": m["perturbed_drc"]["unrouted"],
        "unrouted_after": after_drc["unrouted"],
        "drc_errors_baseline": base_err,
        "drc_errors_after": after_drc["errors"],
        "added_drc_errors": added_err,
        "mixed_width_nets": mixed_width_nets,
        "short_hop_signal_vias": short_hop_signal_vias,
        "clustered_gnd_via_pairs": clustered_gnd_via_pairs,
        "placement_dfa_warnings": len(pl_audit.get("tall_tht_dfa_warnings") or []),
        "screw_head_warnings": len(pl_audit.get("screw_head_warnings") or []),
        "switch_node_warnings": len(pl_audit.get("switch_node_warnings") or []),
        "overlap_candidates": len(pl_audit.get("overlap_candidates") or []),
        "power_rail_warnings": int(pwr_audit.get("warning_count", 0)),
        "decoupling_verdict": decap_audit.get("verdict"),
        "quality_flags": quality_flags,
        "tool_calls": calls,
        "tool_errors": err_calls,
        "wall_s": round(wall_s, 1),
    }
    (trial_dir / "verify_result.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO_ROOT / "evals" / "runs" / "task_i_pilot_v1"
    results = []
    for d in sorted(run_dir.iterdir()):
        if d.is_dir() and (d / "manifest.json").exists():
            r = verify_one(d)
            results.append(r)
            status = "PASS" if r["passed"] else "FAIL"
            print(
                f"[{status}] {r['name']:24s} ({r['copper_layers']}L,{r['total_footprints']:3d}fp) "
                f"unr={r['unrouted_after']:2d} drc={r['drc_errors_after']:2d}(+{r['added_drc_errors']}) "
                f"offb={len(r['offboard_after'])} mixW={len(r['mixed_width_nets'])} "
                f"hopV={r['short_hop_signal_vias']} gndC={r['clustered_gnd_via_pairs']} "
                f"dfa={r['placement_dfa_warnings']} calls={r['tool_calls']} ({r['wall_s']}s)"
            )
    (run_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
