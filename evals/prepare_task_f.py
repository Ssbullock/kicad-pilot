#!/usr/bin/env python3
"""Prepare 5 diverse 2L/4L boards for Task F: Differential-Pair Routing & Length/Skew Tuning.

Selects clean boards with real USB, Ethernet, CAN, LVDS/RF, or HDMI differential pairs
(2-pad point-to-point pairs with span >= 10 mm), rips both legs cleanly (0 stale stubs),
and records human reference lengths/skew for exact verification.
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

from kipy.board_types import Track  # noqa: E402
from kipy.util.units import to_mm  # noqa: E402

from evals.prepare_task_a import render_board_and_zoom, run_drc_metrics  # noqa: E402
from tools.headless_board import HeadlessBoard  # noqa: E402
from tools.placement import _get_board_edge_bbox  # noqa: E402

CORPUS_DIR = FINE_TUNE / "corpus" / "boards_scraped_set1"
HYDRO_PCB = Path(os.environ.get("KICAD_PILOT_HYDRO_DIR", "~/Hydropinics/HydroPCB")).expanduser() / "HydroPCB.kicad_pcb"
OUT_ROOT = REPO_ROOT / "evals" / "runs" / "task_f_pilot_v1"

CANDIDATES = [
    ("HydroPCB", HYDRO_PCB),
    ("aeonlabs_ai_volvo_mkii_open_hardware_rem", CORPUS_DIR / "aeonlabs_ai_volvo_mkii_open_hardware_rem.kicad_pcb"),
    ("amalthea", CORPUS_DIR / "amalthea.kicad_pcb"),
    ("custom_carrier", CORPUS_DIR / "custom_carrier.kicad_pcb"),
    ("esp32_c6_wroom1_board", CORPUS_DIR / "esp32_c6_wroom1_board.kicad_pcb"),
    ("esp32_p4_devkit_rev_b", CORPUS_DIR / "esp32_p4_devkit_rev_b.kicad_pcb"),
    ("audio_processing_hw_v1_0", CORPUS_DIR / "audio_processing_hw_v1_0.kicad_pcb"),
    ("avaja", CORPUS_DIR / "avaja.kicad_pcb"),
    ("bicep", CORPUS_DIR / "bicep.kicad_pcb"),
    ("esp32", CORPUS_DIR / "esp32.kicad_pcb"),
    ("dji_fcc", CORPUS_DIR / "dji_fcc.kicad_pcb"),
]


def _find_best_diff_pair(board: HeadlessBoard) -> dict[str, Any] | None:
    net_pads: dict[str, list[tuple[str, str, float, float]]] = {}
    for fp in board.get_footprints():
        if not fp.definition:
            continue
        fref = fp.reference_field.text.value if fp.reference_field else ""
        for p in fp.definition.pads:
            pn = p.net.name if p.net and p.net.name else ""
            if pn:
                net_pads.setdefault(pn, []).append((fref, str(p.number), to_mm(p.position.x), to_mm(p.position.y)))

    net_len: dict[str, float] = {}
    net_segs: dict[str, int] = {}
    for tr in board.get_tracks():
        if isinstance(tr, Track) and tr.net and tr.net.name:
            n = tr.net.name
            net_len[n] = net_len.get(n, 0.0) + math.hypot(to_mm(tr.end.x) - to_mm(tr.start.x), to_mm(tr.end.y) - to_mm(tr.start.y))
            net_segs[n] = net_segs.get(n, 0) + 1

    nets = set(net_pads.keys())
    best = None
    for p_net in sorted(nets):
        for p_suf, n_suf in (("+", "-"), ("_P", "_N"), ("P", "N"), ("H", "L"), ("_H", "_L")):
            if not (p_net.endswith(p_suf) and len(p_net) >= 3):
                continue
            base = p_net[:-len(p_suf)]
            if not any(k in base.upper() for k in ("USB", "CAN", "ETH", "TX", "RX", "LVDS", "HDMI", "MIPI")):
                continue
            n_net = base + n_suf
            if n_net not in nets:
                continue
            pp = net_pads.get(p_net) or []
            np = net_pads.get(n_net) or []
            if len(pp) != 2 or len(np) != 2:
                continue
            if net_segs.get(p_net, 0) < 2 or net_segs.get(n_net, 0) < 2:
                continue
            span_p = math.hypot(pp[1][2] - pp[0][2], pp[1][3] - pp[0][3])
            span_n = math.hypot(np[1][2] - np[0][2], np[1][3] - np[0][3])
            span = 0.5 * (span_p + span_n)
            if not (10.0 <= span <= 95.0):
                continue
            score = span + (10.0 if any(k in base.upper() for k in ("ETH", "HDMI", "LVDS", "TX", "RX")) else 0.0)
            cand = {
                "p_net": p_net,
                "n_net": n_net,
                "p_pads": [[r, pn, round(x, 3), round(y, 3)] for r, pn, x, y in pp],
                "n_pads": [[r, pn, round(x, 3), round(y, 3)] for r, pn, x, y in np],
                "span_mm": round(span, 2),
                "human_len_p_mm": round(net_len.get(p_net, 0.0), 2),
                "human_len_n_mm": round(net_len.get(n_net, 0.0), 2),
                "human_skew_mm": round(abs(net_len.get(p_net, 0.0) - net_len.get(n_net, 0.0)), 2),
            }
            if best is None or score > best[0]:
                best = (score, cand)
            break
    return best[1] if best else None


def _prepare_one(name: str, src_pcb: Path, out_root: Path) -> dict[str, Any] | None:
    trial_dir = out_root / name
    trial_dir.mkdir(parents=True, exist_ok=True)
    clean_pcb = trial_dir / "01_clean.kicad_pcb"
    pert_pcb = trial_dir / "02_unrouted.kicad_pcb"
    work_pcb = trial_dir / "work.kicad_pcb"
    shutil.copy2(src_pcb, clean_pcb)
    for ext in (".kicad_pro", ".kicad_dru"):
        sib = src_pcb.with_suffix(ext)
        if sib.exists():
            shutil.copy2(sib, trial_dir / f"01_clean{ext}")
            shutil.copy2(sib, trial_dir / f"02_unrouted{ext}")
            shutil.copy2(sib, trial_dir / f"work{ext}")

    drc_clean = run_drc_metrics(clean_pcb)
    if not drc_clean["ok"] or drc_clean["unrouted"] > 0:
        shutil.rmtree(trial_dir, ignore_errors=True)
        print(f"  [skip] {name}: baseline unrouted={drc_clean['unrouted']}")
        return None

    board = HeadlessBoard(clean_pcb)
    edge_bb = _get_board_edge_bbox(board)
    if edge_bb is None:
        shutil.rmtree(trial_dir, ignore_errors=True)
        return None

    dp = _find_best_diff_pair(board)
    if dp is None:
        shutil.rmtree(trial_dir, ignore_errors=True)
        print(f"  [skip] {name}: no suitable 2-pad diff pair (span >= 10 mm)")
        return None

    shutil.copy2(clean_pcb, pert_pcb)
    pboard = HeadlessBoard(pert_pcb)
    pair_set = {dp["p_net"], dp["n_net"]}
    to_rm = [tr for tr in pboard.get_tracks() if tr.net and tr.net.name in pair_set]
    to_rm += [v for v in pboard.get_vias() if v.net and v.net.name in pair_set]
    if to_rm:
        pboard.remove_items(to_rm)
    try:
        if pboard.get_zones():
            pboard.refill_zones()
    except Exception:
        pass

    drc_pert = run_drc_metrics(pert_pcb)
    if drc_pert["unrouted"] != 2:
        shutil.rmtree(trial_dir, ignore_errors=True)
        print(f"  [skip] {name}: expected exactly 2 unrouted airwires, got {drc_pert['unrouted']}")
        return None

    shutil.copy2(pert_pcb, work_pcb)

    all_pts = dp["p_pads"] + dp["n_pads"]
    xs = [p[2] for p in all_pts]
    ys = [p[3] for p in all_pts]
    bx0, by0, bx1, by1 = edge_bb
    crop_mm = (
        max(bx0 - 2.0, min(xs) - 8.0),
        max(by0 - 2.0, min(ys) - 8.0),
        min(bx1 + 2.0, max(xs) + 8.0),
        min(by1 + 2.0, max(ys) + 8.0),
    )

    render_board_and_zoom(
        clean_pcb,
        trial_dir / "01_clean_full.png",
        trial_dir / "01_clean_zoom.png",
        crop_mm,
        edge_bb,
        title=f"{name} — Human ({dp['p_net']}/{dp['n_net']}, skew={dp['human_skew_mm']}mm)",
    )
    render_board_and_zoom(
        pert_pcb,
        trial_dir / "02_unrouted_full.png",
        trial_dir / "02_unrouted_zoom.png",
        crop_mm,
        edge_bb,
        title=f"{name} — Unrouted Diff Pair ({dp['p_net']}/{dp['n_net']})",
    )

    manifest = {
        "board": name,
        "copper_layers": int(board.get_copper_layer_count()),
        "source_pcb": str(src_pcb),
        "trial_dir": str(trial_dir),
        "edge_bbox_mm": [round(v, 3) for v in edge_bb],
        "crop_mm": [round(v, 3) for v in crop_mm],
        **dp,
        "baseline_drc": {
            "errors": drc_clean["errors"],
            "warnings": drc_clean["warnings"],
            "unrouted": drc_clean["unrouted"],
        },
    }
    (trial_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"  [OK] {name} ({manifest['copper_layers']}L): {dp['p_net']} / {dp['n_net']} "
        f"(span={dp['span_mm']}mm, human_skew={dp['human_skew_mm']}mm, unr={drc_pert['unrouted']})"
    )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_ROOT))
    ap.add_argument("--count", type=int, default=5)
    args = ap.parse_args()

    out_root = Path(args.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    manifests = []
    for name, src in CANDIDATES:
        if len(manifests) >= args.count:
            break
        if not src.exists():
            continue
        m = _prepare_one(name, src, out_root)
        if m:
            manifests.append(m)
    (out_root / "suite_manifest.json").write_text(json.dumps(manifests, indent=2), encoding="utf-8")
    print(f"\nPrepared {len(manifests)} Task F boards in {out_root}")


if __name__ == "__main__":
    main()
