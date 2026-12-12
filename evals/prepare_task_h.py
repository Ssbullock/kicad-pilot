#!/usr/bin/env python3
"""Prepare 5 diverse Copper Pour, Keepout, Thermal/Island, Stitching & Power-Rail trials for Task H.

Cases:
1. blackpill_tft_gnd_pour   (2L): Strip GND zones + stitching vias -> add_copper_pour + stitch_gnd_vias
2. HydroPCB_antenna_keepout (2L): Strip U3 antenna keepout zone -> add_keepout_zone + refill_zones
3. HydroPCB_gnd_islands     (2L): Strip standalone GND stitching vias -> fix_gnd_islands_and_thermals
4. HydroPCB_power_widen     (2L): Narrow +12V tracks to 0.15mm -> resize_net_tracks_and_vias + select_tracks
5. audio_4l_power_stitch    (4L): Narrow +5V tracks to 0.15mm + strip GND stitching vias -> resize + stitch + select
"""

from __future__ import annotations

import argparse
import json
import math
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

from kipy.board_types import Track, ZoneType  # noqa: E402
from kipy.util.units import from_mm, to_mm  # noqa: E402

from evals.prepare_task_a import render_board_and_zoom, run_drc_metrics  # noqa: E402
from tools.headless_board import HeadlessBoard  # noqa: E402
from tools.placement import _get_board_edge_bbox  # noqa: E402

CORPUS_DIR = FINE_TUNE / "corpus" / "boards_scraped_set1"
HYDRO_PCB = Path(os.environ.get("KICAD_PILOT_HYDRO_DIR", "~/Hydropinics/HydroPCB")).expanduser() / "HydroPCB.kicad_pcb"
OUT_ROOT = REPO_ROOT / "evals" / "runs" / "task_h_pilot_v1"


def _standalone_gnd_vias(board: HeadlessBoard) -> list[Any]:
    gnd_pts = []
    for tr in board.get_tracks():
        if isinstance(tr, Track) and tr.net and tr.net.name.upper() == "GND":
            gnd_pts.append((to_mm(tr.start.x), to_mm(tr.start.y)))
            gnd_pts.append((to_mm(tr.end.x), to_mm(tr.end.y)))
    out = []
    for v in board.get_vias():
        if v.net and v.net.name.upper() == "GND":
            vx, vy = to_mm(v.position.x), to_mm(v.position.y)
            if not any(math.hypot(vx - tx, vy - ty) <= 0.35 for tx, ty in gnd_pts):
                out.append(v)
    return out


def _prepare_case(
    name: str,
    src_pcb: Path,
    kind: str,
    prompt: str,
    out_root: Path,
    extra_meta: dict[str, Any],
) -> dict[str, Any]:
    trial_dir = out_root / name
    if trial_dir.exists():
        shutil.rmtree(trial_dir)
    trial_dir.mkdir(parents=True, exist_ok=True)

    clean_pcb = trial_dir / "01_clean.kicad_pcb"
    pert_pcb = trial_dir / "02_perturbed.kicad_pcb"
    work_pcb = trial_dir / "work.kicad_pcb"
    shutil.copy2(src_pcb, clean_pcb)
    for ext in (".kicad_pro", ".kicad_dru"):
        sib = src_pcb.with_suffix(ext)
        if sib.exists():
            shutil.copy2(sib, trial_dir / f"01_clean{ext}")
            shutil.copy2(sib, trial_dir / f"02_perturbed{ext}")
            shutil.copy2(sib, trial_dir / f"work{ext}")

    cboard = HeadlessBoard(clean_pcb)
    edge_bb = _get_board_edge_bbox(cboard)
    baseline_drc = run_drc_metrics(clean_pcb)
    copper_layers = int(cboard.get_copper_layer_count())

    shutil.copy2(clean_pcb, work_pcb)
    wboard = HeadlessBoard(work_pcb)
    pert_info: dict[str, Any] = {}

    if kind == "gnd_pour":
        # Remove all GND zones and standalone GND stitching vias
        gnd_zones = [z for z in wboard.get_zones() if z.net and z.net.name.upper() == "GND"]
        gnd_vias = _standalone_gnd_vias(wboard)
        if gnd_zones or gnd_vias:
            wboard.remove_items(gnd_zones + gnd_vias)
        if wboard.get_zones():
            wboard.refill_zones()
        pert_info = {"removed_gnd_zones": len(gnd_zones), "removed_gnd_vias": len(gnd_vias)}

    elif kind == "antenna_keepout":
        # Remove existing rule-area keepout zones on HydroPCB and refill pours so copper floods antenna
        keepouts = [z for z in wboard.get_zones() if getattr(z, "type", None) == ZoneType.ZT_RULE_AREA]
        if keepouts:
            wboard.remove_items(keepouts)
        if wboard.get_zones():
            wboard.refill_zones()
        pert_info = {"removed_keepouts": len(keepouts)}

    elif kind == "gnd_islands":
        # Remove standalone GND stitching vias so GND islands/pads become disconnected
        gnd_vias = _standalone_gnd_vias(wboard)
        if gnd_vias:
            wboard.remove_items(gnd_vias)
        if wboard.get_zones():
            wboard.refill_zones()
        pert_info = {"removed_gnd_vias": len(gnd_vias)}

    elif kind == "power_widen":
        target_net = extra_meta["power_net"]
        tracks = [
            tr for tr in wboard.get_tracks()
            if isinstance(tr, Track) and tr.net and tr.net.name.lower() == target_net.lower()
        ]
        for tr in tracks:
            tr.width = from_mm(0.15)
        if tracks:
            wboard.update_items(tracks)
        if wboard.get_zones():
            wboard.refill_zones()
        pert_info = {"narrowed_tracks": len(tracks), "narrowed_to_mm": 0.15}

    elif kind == "power_stitch_4l":
        target_net = extra_meta["power_net"]
        tracks = [
            tr for tr in wboard.get_tracks()
            if isinstance(tr, Track) and tr.net and tr.net.name.lower() == target_net.lower()
        ]
        for tr in tracks:
            tr.width = from_mm(0.15)
        if tracks:
            wboard.update_items(tracks)
        gnd_vias = _standalone_gnd_vias(wboard)
        if gnd_vias:
            wboard.remove_items(gnd_vias)
        if wboard.get_zones():
            wboard.refill_zones()
        pert_info = {"narrowed_tracks": len(tracks), "removed_gnd_vias": len(gnd_vias)}

    shutil.copy2(work_pcb, pert_pcb)
    pert_drc = run_drc_metrics(pert_pcb)

    render_board_and_zoom(
        clean_pcb,
        trial_dir / "01_clean_full.png",
        trial_dir / "01_clean_zoom.png",
        edge_bb,
        edge_bb,
        title=f"{name} — Clean",
    )
    render_board_and_zoom(
        pert_pcb,
        trial_dir / "02_perturbed_full.png",
        trial_dir / "02_perturbed_zoom.png",
        edge_bb,
        edge_bb,
        title=f"{name} — Perturbed (unr={pert_drc['unrouted']})",
    )

    manifest = {
        "board": name,
        "kind": kind,
        "copper_layers": copper_layers,
        "edge_bbox_mm": list(edge_bb),
        "baseline_drc": baseline_drc,
        "perturbed_drc": pert_drc,
        "perturbation": pert_info,
        "prompt": prompt,
        **extra_meta,
    }
    (trial_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"  [OK] {name:26s} ({copper_layers}L) pert={pert_info}  unr={baseline_drc['unrouted']}->{pert_drc['unrouted']}  err={baseline_drc['errors']}->{pert_drc['errors']}")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cases = [
        (
            "avaja_gnd_pour",
            CORPUS_DIR / "avaja.kicad_pcb",
            "gnd_pour",
            "The board is missing its GND copper pours and stitching vias. Add full-board GND copper pours on F.Cu and B.Cu with clean edge clearance, stitch them together safely with GND vias, and verify zero unrouted GND pads and zero new DRC errors.",
            {"expect_gnd_zones_min": 2, "expect_gnd_vias_added_min": 4},
        ),
        (
            "HydroPCB_antenna_keepout",
            HYDRO_PCB,
            "antenna_keepout",
            "The RF keepout zone over the ESP32-S3 module's PCB antenna (U3) is missing and copper is pouring under the antenna. Add a copper/via/track keepout zone over U3's antenna region across all copper layers, refill zones, and verify zero unrouted nets and zero new DRC errors.",
            {"expect_keepout_min": 1},
        ),
        (
            "HydroPCB_gnd_islands",
            HYDRO_PCB,
            "gnd_islands",
            "Several GND copper pour islands and SMD GND pads are disconnected or have starved thermals. Repair all GND connectivity and thermal relief issues cleanly with zero new DRC errors.",
            {},
        ),
        (
            "HydroPCB_power_widen",
            HYDRO_PCB,
            "power_widen",
            "The +12V power rail traces are currently way too thin (0.15 mm) for our load current. Widen all +12V tracks to at least 0.6 mm (and bump any undersized +12V vias to 0.8 mm / 0.4 mm drill) without introducing any new DRC clearance errors, then select/highlight the +12V tracks.",
            {"power_net": "+12V", "min_width_mm": 0.58},
        ),
        (
            "audio_4l_power_stitch",
            CORPUS_DIR / "audio_processing_hw_v1_0.kicad_pcb",
            "power_stitch_4l",
            "Improve power integrity on this 4-layer board: widen the +5V power rail traces to at least 0.4 mm without causing DRC clearance errors, add GND stitching vias safely across the board without violating clearances, and select/highlight the +5V tracks.",
            {"power_net": "+5V", "min_width_mm": 0.38, "expect_gnd_vias_added_min": 4},
        ),
    ]

    manifests = [_prepare_case(name, pcb, kind, prompt, args.out, meta) for name, pcb, kind, prompt, meta in cases]
    (args.out / "suite_manifest.json").write_text(json.dumps({"boards": manifests}, indent=2), encoding="utf-8")
    print(f"\nPrepared {len(manifests)} Task H trials in {args.out}")


if __name__ == "__main__":
    main()
