#!/usr/bin/env python3
"""Prepare 5 multi-channel PCB trials for Task B (Ratsnest Channel Replication).

On each board:
1. Keeps 1 complete template channel (`source_channel`) 100% intact (placement + routing).
2. Rips local copper on the target channel(s) (`target_channels`) and drags their
   components off-board (left of Edge.Cuts) into the ratsnest.
3. Copies sibling `.kicad_pro`/`.kicad_dru` files and normalizes baseline KiCad 10 zone
   fills so baseline DRC == perturbed DRC.
4. Saves `01_clean.*`, `02_perturbed.*`, `work.*`, `manifest.json`, and full/zoom renders.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
FINE_TUNE = Path(os.environ.get("KICAD_PILOT_EVAL_DIR", "~/Fine Tune")).expanduser()
if FINE_TUNE.is_dir():
    sys.path.insert(0, str(FINE_TUNE))

from kipy.board_types import Track  # noqa: E402
from kipy.geometry import Vector2  # noqa: E402
from kipy.util.units import to_mm  # noqa: E402

from evals.prepare_task_a import (  # noqa: E402
    CORPUS_DIR,
    _copy_project_sidecars,
    render_board_and_zoom,
    run_drc_metrics,
    track_stats,
)
from tools.headless_board import HeadlessBoard  # noqa: E402
from tools.placement import _fp_bbox_mm, _get_board_edge_bbox  # noqa: E402

_PWR_RE = re.compile(
    r"^(\+?3\.?3v|\+?5v|\+?12v|\+?24v|\+?batt|vcc|vdd|vbat|vbus|vin|vout|gnd.*|agnd|dgnd|pgnd|vss)$",
    re.IGNORECASE,
)

HYDRO_PCB = Path(os.environ.get("KICAD_PILOT_HYDRO_DIR", "~/Hydropinics/HydroPCB")).expanduser() / "HydroPCB.kicad_pcb"

# Curated 5-board multi-channel benchmark (1 intact template channel -> 1..3 off-board target channels)
TASK_B_SPECS: list[dict[str, Any]] = [
    {
        "board": "HydroPCB",
        "pcb_path": HYDRO_PCB,
        "description": "4-channel 12V MOSFET dosing pump driver (PUMP_4 intact -> replicate onto PUMP_3, PUMP_2, PUMP_1)",
        "source_channel": ["J6", "Q4", "R10", "D8"],
        "target_channels": [
            ["J5", "Q3", "R9", "D7"],
            ["J4", "Q2", "R8", "D6"],
            ["J3", "Q1", "R7", "D5"],
        ],
    },
    {
        "board": "sd2iec",
        "pcb_path": CORPUS_DIR / "sd2iec.kicad_pcb",
        "description": "3-channel horizontal BJT IEC bus driver (CH1 intact -> replicate onto CH2, CH3)",
        "source_channel": ["Q1", "R4", "R5"],
        "target_channels": [
            ["Q2", "R8", "R9"],
            ["Q3", "R12", "R13"],
        ],
    },
    {
        "board": "projeto_final",
        "pcb_path": CORPUS_DIR / "projeto_final.kicad_pcb",
        "description": "3-channel vertical RC-debounced switch array (SW3 intact -> replicate onto SW4, SW5)",
        "source_channel": ["SW3", "R9", "C14"],
        "target_channels": [
            ["SW4", "R13", "C18"],
            ["SW5", "R10", "C15"],
        ],
    },
    {
        "board": "joint_controller_board_rev_d_logic",
        "pcb_path": CORPUS_DIR / "joint_controller_board_rev_d_logic.kicad_pcb",
        "description": "Dual CAN crystal oscillator channels (Y1 intact -> replicate onto Y2)",
        "source_channel": ["Y1", "C_CAN1_OSC1", "C_CAN1_OSC2"],
        "target_channels": [
            ["Y2", "C_CAN2_OSC3", "C_CAN2_OSC4"],
        ],
    },
    {
        "board": "cogless",
        "pcb_path": CORPUS_DIR / "cogless.kicad_pcb",
        "description": "3-phase high-side BLDC MOSFET + gate resistor stages (Phase U Q7 intact -> replicate onto Phase W Q9, Phase V Q8)",
        "source_channel": ["Q7", "R1", "R20"],
        "target_channels": [
            ["Q9", "R5", "R18"],
            ["Q8", "R3", "R19"],
        ],
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Task B multi-channel ratsnest replication trials.")
    parser.add_argument("--run-name", default="task_b_pilot_v1", help="Run folder name under evals/runs/")
    parser.add_argument("--boards", nargs="*", default=None, help="Optional subset of board names")
    args = parser.parse_args()

    out_root = REPO_ROOT / "evals" / "runs" / args.run_name
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    specs = TASK_B_SPECS
    if args.boards:
        wanted = {b.lower() for b in args.boards}
        specs = [s for s in TASK_B_SPECS if s["board"].lower() in wanted]

    selected_manifests: list[dict[str, Any]] = []
    for spec in specs:
        bname = spec["board"]
        src_pcb = Path(spec["pcb_path"])
        if not src_pcb.exists():
            print(f"SKIP {bname}: PCB not found at {src_pcb}")
            continue

        trial_dir = out_root / bname
        trial_dir.mkdir(parents=True, exist_ok=True)
        clean_pcb = trial_dir / "01_clean.kicad_pcb"
        shutil.copy2(src_pcb, clean_pcb)
        _copy_project_sidecars(src_pcb, clean_pcb)

        # Normalize baseline zone fills in KiCad 10 so clean & after use identical zone engine
        hb_clean = HeadlessBoard(clean_pcb)
        try:
            if hb_clean.get_zones():
                hb_clean.refill_zones()
        finally:
            hb_clean.close()

        drc_clean = run_drc_metrics(clean_pcb)
        pert_pcb = trial_dir / "02_perturbed.kicad_pcb"
        shutil.copy2(clean_pcb, pert_pcb)
        _copy_project_sidecars(src_pcb, pert_pcb)

        src_ch: list[str] = spec["source_channel"]
        tgt_chs: list[list[str]] = spec["target_channels"]
        all_tgt_refs: list[str] = [r for ch in tgt_chs for r in ch]
        all_tgt_set = set(all_tgt_refs)
        src_set = set(src_ch)

        hb = HeadlessBoard(pert_pcb)
        try:
            edge_bb = _get_board_edge_bbox(hb)
            assert edge_bb is not None, f"No Edge.Cuts on {bname}"
            clean_stats = track_stats(hb)
            by_ref = {fp.reference_field.text.value: fp for fp in hb.get_footprints() if fp.reference_field}

            orig_poses: dict[str, dict[str, Any]] = {}
            all_ch_boxes = []
            tgt_pad_pts: list[tuple[float, float, str]] = []
            keep_pad_pts: list[tuple[float, float, str]] = []
            tgt_sig_nets: set[str] = set()
            tgt_all_nets: set[str] = set()

            keep_pad_boxes: list[tuple[float, float, float, str]] = []
            for r, fp in by_ref.items():
                if r in src_set or r in all_tgt_set:
                    orig_poses[r] = {
                        "x_mm": round(to_mm(fp.position.x), 3),
                        "y_mm": round(to_mm(fp.position.y), 3),
                        "deg": round(fp.orientation.degrees, 1),
                    }
                    all_ch_boxes.append(_fp_bbox_mm(hb, fp))
                if fp.definition:
                    for p in fp.definition.pads:
                        pn = p.net.name if p.net and p.net.name else ""
                        px, py = to_mm(p.position.x), to_mm(p.position.y)
                        pt = (px, py, pn)
                        if r in all_tgt_set:
                            tgt_pad_pts.append(pt)
                            if pn:
                                tgt_all_nets.add(pn)
                                if not _PWR_RE.match(pn) and not pn.lower().startswith("unconnected-"):
                                    tgt_sig_nets.add(pn)
                        else:
                            keep_pad_pts.append(pt)
                            try:
                                sz = p.padstack.copper_layers[0].size
                                prad = max(to_mm(sz.x), to_mm(sz.y)) * 0.5
                            except Exception:
                                prad = 0.6
                            keep_pad_boxes.append((px, py, prad, pn))

            # Compute per-target-channel bounding boxes (for cleanly ripping local target power stubs only)
            tgt_ch_boxes: list[tuple[float, float, float, float]] = []
            for ch in tgt_chs:
                bs = [_fp_bbox_mm(hb, by_ref[r]) for r in ch]
                tgt_ch_boxes.append((
                    min(b[0] for b in bs) - 1.5,
                    min(b[1] for b in bs) - 1.5,
                    max(b[2] for b in bs) + 1.5,
                    max(b[3] for b in bs) + 1.5,
                ))

            src_boxes = [_fp_bbox_mm(hb, by_ref[r]) for r in src_ch]
            src_bb = (
                min(b[0] for b in src_boxes) - 1.0,
                min(b[1] for b in src_boxes) - 1.0,
                max(b[2] for b in src_boxes) + 1.0,
                max(b[3] for b in src_boxes) + 1.0,
            )

            def _in_any_tgt_box(x: float, y: float) -> bool:
                return any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in tgt_ch_boxes)

            def _in_src_box(x: float, y: float) -> bool:
                return src_bb[0] <= x <= src_bb[2] and src_bb[1] <= y <= src_bb[3]

            # Rip ONLY:
            # 1) All tracks & vias on target channels' non-power signal nets
            # 2) Local power/GND stubs touching a target pad (or fully inside a target channel box)
            #    WITHOUT touching source_channel or non-target kept footprints (protects main power trunks!)
            to_remove = []
            for tr in hb.get_tracks():
                if not isinstance(tr, Track) or not tr.net:
                    continue
                tn = tr.net.name
                sx, sy = to_mm(tr.start.x), to_mm(tr.start.y)
                ex, ey = to_mm(tr.end.x), to_mm(tr.end.y)
                if tn in tgt_sig_nets:
                    to_remove.append(tr)
                    continue
                if tn in tgt_all_nets and not (_in_src_box(sx, sy) or _in_src_box(ex, ey)):
                    touches_keep = any(
                        pn == tn and (math.hypot(sx - px, sy - py) < 0.8 or math.hypot(ex - px, ey - py) < 0.8)
                        for px, py, pn in keep_pad_pts
                    )
                    touches_tgt = any(
                        pn == tn and (math.hypot(sx - px, sy - py) < 0.9 or math.hypot(ex - px, ey - py) < 0.9)
                        for px, py, pn in tgt_pad_pts
                    )
                    both_in_tgt = _in_any_tgt_box(sx, sy) and _in_any_tgt_box(ex, ey)
                    # Avoid ripping thick (>1.4 mm) board-wide main power bus trunks unless fully inside target stub
                    w_mm = to_mm(tr.width)
                    if not touches_keep and (both_in_tgt or (touches_tgt and w_mm <= 1.4)):
                        to_remove.append(tr)

            for v in hb.get_vias():
                if not v.net:
                    continue
                vn = v.net.name
                vx, vy = to_mm(v.position.x), to_mm(v.position.y)
                # Preserve pad-embedded thermal/power vias sitting inside NON-target kept footprints (e.g. Q10/Q11 drains)!
                in_kept_pad = any(
                    pn == vn and math.hypot(vx - px, vy - py) <= (prad + 0.15)
                    for px, py, prad, pn in keep_pad_boxes
                )
                if in_kept_pad:
                    continue
                if vn in tgt_sig_nets:
                    to_remove.append(v)
                elif vn in tgt_all_nets and _in_any_tgt_box(vx, vy) and not _in_src_box(vx, vy):
                    if vn.upper() != "GND":
                        to_remove.append(v)

            if to_remove:
                hb.remove_items(to_remove)

            # Move all target channels off-board to the left of Edge.Cuts into ratsnest rows!
            bx0, by0, bx1, by1 = edge_bb
            mid_y = 0.5 * (by0 + by1)
            to_move = []
            offboard_poses: dict[str, dict[str, Any]] = {}
            for ci, ch in enumerate(tgt_chs):
                row_y = round(mid_y + (ci - 0.5 * (len(tgt_chs) - 1)) * 14.0, 2)
                for pi, r in enumerate(ch):
                    fp = by_ref[r]
                    ox = round(bx0 - 14.0 - pi * 7.5, 2)
                    oy = row_y
                    fp.position = Vector2.from_xy_mm(ox, oy)
                    to_move.append(fp)
                    offboard_poses[r] = {"x_mm": ox, "y_mm": oy, "deg": round(fp.orientation.degrees, 1)}
            hb.update_items(to_move)
            if hb.get_zones():
                hb.refill_zones()
            pert_stats = track_stats(hb)

            crop_mm = (
                min(b[0] for b in all_ch_boxes) - 10.0,
                min(b[1] for b in all_ch_boxes) - 10.0,
                max(b[2] for b in all_ch_boxes) + 10.0,
                max(b[3] for b in all_ch_boxes) + 10.0,
            )
        finally:
            hb.close()

        drc_pert = run_drc_metrics(pert_pcb)
        work_pcb = trial_dir / "work.kicad_pcb"
        shutil.copy2(pert_pcb, work_pcb)
        _copy_project_sidecars(src_pcb, work_pcb)

        render_board_and_zoom(
            clean_pcb,
            trial_dir / "01_clean.png",
            trial_dir / "01_clean_zoom.png",
            crop_mm,
            edge_bb,
            f"{bname} — 01 Clean Baseline (DRC={drc_clean['errors']}, Unrouted=0)",
        )
        render_board_and_zoom(
            pert_pcb,
            trial_dir / "02_perturbed.png",
            trial_dir / "02_perturbed_zoom.png",
            crop_mm,
            edge_bb,
            f"{bname} — 02 Perturbed ({len(tgt_chs)} ch off-board, Unrouted={drc_pert['unrouted']})",
        )

        prompt = (
            f"This board ({bname}.kicad_pcb — {spec['description']}) has ONE complete, intact template channel "
            f"{src_ch} already placed and routed on the board. The matching target channel(s) {tgt_chs} "
            f"were dragged off-board into the ratsnest and their connections were ripped up "
            f"({drc_pert['unrouted']} open airwires across nets {drc_pert['unrouted_nets']}). "
            f"Replicate the template channel {src_ch} (relative placement, rotations, and internal channel routing) "
            f"onto the off-board target channel(s) {tgt_chs} cleanly inside Edge.Cuts using `replicate_channel` "
            f"(leaving the template channel {src_ch} intact!), finish routing all remaining open connections "
            f"(including power/GND taps), refill copper zones, visually verify your final layout, and confirm "
            f"0 unrouted airwires and 0 new DRC errors."
        )
        manifest = {
            "task": "task_b_channel_replication",
            "board": bname,
            "description": spec["description"],
            "source_pcb": str(src_pcb),
            "trial_dir": str(trial_dir),
            "edge_bbox_mm": [round(v, 3) for v in edge_bb],
            "crop_mm": [round(v, 3) for v in crop_mm],
            "source_channel": src_ch,
            "target_channels": tgt_chs,
            "target_refs": all_tgt_refs,
            "signal_nets": sorted(tgt_sig_nets),
            "all_nets": sorted(tgt_all_nets),
            "orig_poses": orig_poses,
            "offboard_poses": offboard_poses,
            "baseline": {
                **clean_stats,
                "drc_errors": drc_clean["errors"],
                "drc_warnings": drc_clean["warnings"],
                "unrouted": drc_clean["unrouted"],
            },
            "perturbed": {
                **pert_stats,
                "drc_errors": drc_pert["errors"],
                "unrouted": drc_pert["unrouted"],
                "unrouted_nets": drc_pert["unrouted_nets"],
            },
            "prompt": prompt,
        }
        (trial_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        selected_manifests.append(manifest)
        print(
            f"READY [{len(selected_manifests)}/{len(specs)}] {bname:34s} | src={src_ch} -> {len(tgt_chs)} tgt ch(s) | "
            f"drc={drc_clean['errors']}->{drc_pert['errors']} | pert_unrouted={drc_pert['unrouted']}"
        )

    (out_root / "suite_manifest.json").write_text(json.dumps(selected_manifests, indent=2), encoding="utf-8")
    print(f"\nPrepared {len(selected_manifests)} Task B channel-replication trials in {out_root}")


if __name__ == "__main__":
    main()
