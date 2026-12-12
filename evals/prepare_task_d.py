#!/usr/bin/env python3
"""Prepare 5 diverse 2L/4L boards for Task D: Group Move & Reroute (`move_group_and_reroute`).

Selects a routed 3-5 component functional block on each clean board (with >=3 external routed
nets and nearby bystander copper) and finds a clean 4-7 mm cardinal shift into open board space
inside Edge.Cuts. Generates a natural, non-hyper-specific user prompt for each board.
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
from kipy.util.units import to_mm  # noqa: E402

from evals.prepare_task_a import render_board_and_zoom, run_drc_metrics  # noqa: E402
from tools.headless_board import HeadlessBoard  # noqa: E402
from tools.placement import _fp_bbox_mm, _get_board_edge_bbox  # noqa: E402

CORPUS_DIR = FINE_TUNE / "corpus" / "boards_scraped_set1"
HYDRO_PCB = Path(os.environ.get("KICAD_PILOT_HYDRO_DIR", "~/Hydropinics/HydroPCB")).expanduser() / "HydroPCB.kicad_pcb"
OUT_ROOT = REPO_ROOT / "evals" / "runs" / "task_d_pilot_v1"

_GND_RE = re.compile(r"^(gnd.*|agnd|dgnd|pgnd|vss|unconnected-.*)$", re.IGNORECASE)

CANDIDATES = [
    ("10x_esc_v1", CORPUS_DIR / "10x_esc_v1.kicad_pcb"),
    ("10_channel_equalizer", CORPUS_DIR / "10_channel_equalizer.kicad_pcb"),
    ("1802_mini_spi_dma", CORPUS_DIR / "1802_mini_spi_dma.kicad_pcb"),
    ("411_1", CORPUS_DIR / "411_1.kicad_pcb"),
    ("12v_5a_isolated_flyback_smps", CORPUS_DIR / "12v_5a_isolated_flyback_smps.kicad_pcb"),
    ("canbob_mage_canbob_003", CORPUS_DIR / "canbob_mage_canbob_003.kicad_pcb"),
    ("blackpill_tft", CORPUS_DIR / "blackpill_tft.kicad_pcb"),
    ("avaja", CORPUS_DIR / "avaja.kicad_pcb"),
    ("breakout_board", CORPUS_DIR / "breakout_board.kicad_pcb"),
    ("bench_psu_monitor", CORPUS_DIR / "bench_psu_monitor.kicad_pcb"),
    ("closed_loop_driver", CORPUS_DIR / "closed_loop_driver.kicad_pcb"),
]


def _fp_ref(fp) -> str:
    return fp.reference_field.text.value if fp.reference_field else ""


def _fp_val(fp) -> str:
    return fp.value_field.text.value if fp.value_field else ""


def _boxes_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float], pad: float = 0.6) -> bool:
    return not (a[2] + pad <= b[0] or a[0] - pad >= b[2] or a[3] + pad <= b[1] or a[1] - pad >= b[3])


def _find_movable_group(board: HeadlessBoard, edge_bb: tuple[float, float, float, float]) -> dict[str, Any] | None:
    bx0, by0, bx1, by1 = edge_bb
    by_ref = {_fp_ref(fp): fp for fp in board.get_footprints() if _fp_ref(fp)}
    bboxes = {r: _fp_bbox_mm(board, fp) for r, fp in by_ref.items()}

    # Build net -> footprint map
    net_to_refs: dict[str, set[str]] = {}
    ref_to_nets: dict[str, set[str]] = {}
    for r, fp in by_ref.items():
        if not fp.definition:
            continue
        for p in fp.definition.pads:
            n = p.net.name if p.net and p.net.name else ""
            if n and not _GND_RE.match(n):
                net_to_refs.setdefault(n, set()).add(r)
                ref_to_nets.setdefault(r, set()).add(n)

    # Track widths per net
    net_max_width: dict[str, float] = {}
    for tr in board.get_tracks():
        if isinstance(tr, Track) and tr.net and tr.net.name:
            w = to_mm(tr.width)
            if w > net_max_width.get(tr.net.name, 0.0):
                net_max_width[tr.net.name] = w

    best: tuple[float, dict[str, Any]] | None = None

    # Candidate anchors: medium ICs / transistors / op-amps / drivers (3..20 pads) inside Edge.Cuts
    for anchor_ref, afp in sorted(by_ref.items()):
        pads = list(afp.definition.pads) if afp.definition else []
        if not (3 <= len(pads) <= 20):
            continue
        if re.match(r"^(H|MH|FID|TP|J|P)\d+", anchor_ref, re.I):
            continue
        ax, ay = to_mm(afp.position.x), to_mm(afp.position.y)
        if not (bx0 + 3.0 <= ax <= bx1 - 3.0 and by0 + 3.0 <= ay <= by1 - 3.0):
            continue

        anets = ref_to_nets.get(anchor_ref, set())
        if len(anets) < 2:
            continue

        # Gather 2-4 directly connected small passives (<=3 pads) within 13 mm
        neighbors = []
        for n in anets:
            for nr in net_to_refs.get(n, ()):
                if nr == anchor_ref:
                    continue
                nfp = by_ref[nr]
                npads = list(nfp.definition.pads) if nfp.definition else []
                if len(npads) > 3:
                    continue
                dist = math.hypot(to_mm(nfp.position.x) - ax, to_mm(nfp.position.y) - ay)
                if dist <= 13.0:
                    neighbors.append((dist, nr))
        neighbors = sorted(set(neighbors))
        support = [nr for _, nr in neighbors[:4]]
        if len(support) < 2:
            continue

        group = [anchor_ref] + support
        group_set = set(group)

        # External nets leaving the group (routed to other parts outside the group)
        ext_nets = set()
        for r in group:
            for n in ref_to_nets.get(r, ()):
                if (net_to_refs.get(n, set()) - group_set) and n in net_max_width:
                    ext_nets.add(n)
        if len(ext_nets) < 2:
            continue

        # Test cardinal shifts (5.0, 4.0, 3.0 mm) in 4 directions for a collision-free open destination
        other_bbs = [bb for r, bb in bboxes.items() if r not in group_set]
        for dist_mm in (5.0, 4.0, 3.0):
            for dir_name, (ux, uy) in (("east", (1, 0)), ("west", (-1, 0)), ("south", (0, 1)), ("north", (0, -1))):
                dx, dy = ux * dist_mm, uy * dist_mm
                ok = True
                for r in group:
                    b = bboxes[r]
                    sb = (b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy)
                    if not (bx0 + 1.0 <= sb[0] and sb[2] <= bx1 - 1.0 and by0 + 1.0 <= sb[1] and sb[3] <= by1 - 1.0):
                        ok = False
                        break
                    if any(_boxes_overlap(sb, ob, pad=0.45) for ob in other_bbs):
                        ok = False
                        break
                if not ok:
                    continue

                wide_nets = {n: round(net_max_width[n], 3) for n in ext_nets if net_max_width.get(n, 0.0) >= 0.35}
                score = len(ext_nets) * 2.0 + len(wide_nets) * 3.0 + (1.0 if dist_mm == 5.0 else 0.0) + len(group) * 0.5
                cand = {
                    "anchor_ref": anchor_ref,
                    "group_refs": group,
                    "dx_mm": dx,
                    "dy_mm": dy,
                    "direction": dir_name,
                    "distance_mm": dist_mm,
                    "external_nets": sorted(ext_nets),
                    "wide_net_widths_before": wide_nets,
                }
                if best is None or score > best[0]:
                    best = (score, cand)
    return best[1] if best else None


def _prepare_one(name: str, src_pcb: Path, out_root: Path) -> dict[str, Any] | None:
    trial_dir = out_root / name
    trial_dir.mkdir(parents=True, exist_ok=True)
    before_pcb = trial_dir / "01_before.kicad_pcb"
    work_pcb = trial_dir / "work.kicad_pcb"
    shutil.copy2(src_pcb, before_pcb)
    shutil.copy2(src_pcb, work_pcb)
    for ext in (".kicad_pro", ".kicad_dru"):
        sib = src_pcb.with_suffix(ext)
        if sib.exists():
            shutil.copy2(sib, trial_dir / f"01_before{ext}")
            shutil.copy2(sib, trial_dir / f"work{ext}")

    drc_before = run_drc_metrics(before_pcb)
    if not drc_before["ok"] or drc_before["unrouted"] > 0:
        shutil.rmtree(trial_dir, ignore_errors=True)
        print(f"  [skip] {name}: baseline unrouted={drc_before['unrouted']}")
        return None

    board = HeadlessBoard(before_pcb)
    edge_bb = _get_board_edge_bbox(board)
    if edge_bb is None:
        shutil.rmtree(trial_dir, ignore_errors=True)
        return None

    grp = _find_movable_group(board, edge_bb)
    if grp is None:
        shutil.rmtree(trial_dir, ignore_errors=True)
        print(f"  [skip] {name}: no clean movable 3-5 part routed group found")
        return None

    by_ref = {_fp_ref(fp): fp for fp in board.get_footprints() if _fp_ref(fp)}
    before_parts = {}
    xs, ys = [], []
    for r in grp["group_refs"]:
        fp = by_ref[r]
        bb = _fp_bbox_mm(board, fp)
        before_parts[r] = {
            "x_mm": round(to_mm(fp.position.x), 3),
            "y_mm": round(to_mm(fp.position.y), 3),
            "value": _fp_val(fp),
        }
        xs.extend([bb[0], bb[2], bb[0] + grp["dx_mm"], bb[2] + grp["dx_mm"]])
        ys.extend([bb[1], bb[3], bb[1] + grp["dy_mm"], bb[3] + grp["dy_mm"]])

    bx0, by0, bx1, by1 = edge_bb
    crop_mm = (
        max(bx0 - 3.0, min(xs) - 10.0),
        max(by0 - 3.0, min(ys) - 10.0),
        min(bx1 + 3.0, max(xs) + 10.0),
        min(by1 + 3.0, max(ys) + 10.0),
    )

    render_board_and_zoom(
        before_pcb,
        trial_dir / "01_before_full.png",
        trial_dir / "01_before_zoom.png",
        crop_mm,
        edge_bb,
        title=f"{name} — Before Move ({', '.join(grp['group_refs'])})",
    )

    manifest = {
        "board": name,
        "copper_layers": int(board.get_copper_layer_count()),
        "source_pcb": str(src_pcb),
        "trial_dir": str(trial_dir),
        "edge_bbox_mm": [round(v, 3) for v in edge_bb],
        "crop_mm": [round(v, 3) for v in crop_mm],
        **grp,
        "before_parts": before_parts,
        "baseline_drc": {
            "errors": drc_before["errors"],
            "warnings": drc_before["warnings"],
            "unrouted": drc_before["unrouted"],
        },
        "user_prompt": (
            f"Move the {', '.join(grp['group_refs'])} circuit section about {grp['distance_mm']:g} mm "
            f"to the {grp['direction']} to open up space, keeping all traces cleanly routed, "
            f"power widths preserved, and zero new DRC errors."
        ),
    }
    (trial_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"  [OK] {name} ({manifest['copper_layers']}L): group={grp['group_refs']} "
        f"shift=({grp['dx_mm']:+g},{grp['dy_mm']:+g})mm {grp['direction']}, "
        f"ext_nets={len(grp['external_nets'])}, wide={len(grp['wide_net_widths_before'])}"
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
    # Include HydroPCB + prioritized candidates + broader corpus scan for 2L/4L diversity
    seen = set()
    all_cands = [("HydroPCB", HYDRO_PCB)] + CANDIDATES
    for pcb in sorted(CORPUS_DIR.glob("*.kicad_pcb")):
        if 80_000 <= pcb.stat().st_size <= 2_000_000:
            all_cands.append((pcb.stem, pcb))
    for name, src in all_cands:
        if name in seen:
            continue
        seen.add(name)
        if len(manifests) >= args.count:
            break
        if not src.exists():
            continue
        m = _prepare_one(name, src, out_root)
        if m:
            manifests.append(m)

    (out_root / "suite_manifest.json").write_text(json.dumps(manifests, indent=2), encoding="utf-8")
    print(f"\nPrepared {len(manifests)} Task D boards in {out_root}")


if __name__ == "__main__":
    main()
