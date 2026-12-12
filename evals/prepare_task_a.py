#!/usr/bin/env python3
"""Prepare 5 diverse corpus boards for Task A (Off-board Ratsnest Place & Route) pilot eval.

For each selected clean board:
1. Verifies clean Edge.Cuts and 0 baseline unrouted airwires via kicad-cli DRC.
2. Selects a connected 2-3 component cluster with >=2 non-GND signal nets.
3. Rips ONLY tracks/vias touching those components' pads and moves the components
   off-board (outside Edge.Cuts left edge) into the ratsnest, then refills zones.
4. Saves 01_clean.kicad_pcb, 02_perturbed.kicad_pcb, work.kicad_pcb, manifest.json,
   plus full-board and zoomed-cluster renders (01_clean.png, 02_perturbed.png).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
FINE_TUNE = Path(os.environ.get("KICAD_PILOT_EVAL_DIR", "~/Fine Tune")).expanduser()
if FINE_TUNE.is_dir():
    sys.path.insert(0, str(FINE_TUNE))

from kipy.board_types import Track  # noqa: E402
from kipy.geometry import Vector2  # noqa: E402
from kipy.util.units import to_mm  # noqa: E402

from tools.headless_board import HeadlessBoard  # noqa: E402
from tools.ipc_client import KICAD_CLI  # noqa: E402
from tools.placement import _fp_bbox_mm, _get_board_edge_bbox  # noqa: E402

CORPUS_DIR = FINE_TUNE / "corpus" / "boards_scraped_set1"
OUT_ROOT = REPO_ROOT / "evals" / "runs" / "task_a_pilot_v1"

_PWR_RE = re.compile(r"^(\+?3\.?3v|\+?5v|\+?12v|\+?24v|vcc|vdd|vbat|vbus|vin|vout|gnd.*|agnd|dgnd|pgnd|vss)$", re.IGNORECASE)


def run_drc_metrics(pcb_path: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="eval_drc_") as td:
        out_json = Path(td) / "drc.json"
        subprocess.run(
            [KICAD_CLI, "pcb", "drc", "--format", "json", "--severity-all", "--output", str(out_json), str(pcb_path)],
            capture_output=True,
            text=True,
            timeout=45,
        )
        if not out_json.exists():
            return {"ok": False, "errors": -1, "warnings": -1, "unrouted": -1, "unrouted_nets": [], "violations": []}
        data = json.loads(out_json.read_text(encoding="utf-8"))
        viols = data.get("violations") or []
        unconn = data.get("unconnected_items") or []
        errs = [v for v in viols if v.get("severity") == "error"]
        warns = [v for v in viols if v.get("severity") == "warning"]
        unets: set[str] = set()
        for u in unconn:
            for it in u.get("items") or []:
                sd = it.get("description", "")
                if "[" in sd and "]" in sd:
                    unets.add(sd.split("[")[-1].split("]")[0].strip())
        return {
            "ok": True,
            "errors": len(errs),
            "warnings": len(warns),
            "unrouted": len(unconn),
            "unrouted_nets": sorted(unets),
            "error_types": sorted({v.get("type", "") for v in errs}),
            "violations": errs[:40],
        }


def render_board_and_zoom(
    pcb_path: Path,
    out_full: Path,
    out_zoom: Path,
    crop_mm: tuple[float, float, float, float],
    edge_bb: tuple[float, float, float, float],
    title: str,
    hotspots: list[dict[str, Any]] | None = None,
) -> None:
    import vlm_board_renderer as vbr

    vbr.render_routed_board_with_grid(
        pcb_path,
        out_full,
        max_size=1280,
        show_grid=True,
        hotspots=hotspots or None,
        title=title,
    )
    # Build zoomed crop around the perturbed cluster + nearby anchors using UV mapping
    im = Image.open(out_full)
    w, h = im.size
    bx0, by0, bx1, by1 = edge_bb
    bw = max(bx1 - bx0, 1.0)
    bh = max(by1 - by0, 1.0)
    cx0, cy0, cx1, cy1 = crop_mm
    u0 = max(0.0, min(0.95, (cx0 - bx0) / bw))
    v0 = max(0.0, min(0.95, (cy0 - by0) / bh))
    u1 = max(u0 + 0.05, min(1.0, (cx1 - bx0) / bw))
    v1 = max(v0 + 0.05, min(1.0, (cy1 - by0) / bh))
    # Account roughly for vlm_board_renderer chrome margins (~6-10%)
    px0 = max(0, int((0.05 + u0 * 0.90) * w) - 40)
    py0 = max(0, int((0.08 + v0 * 0.86) * h) - 40)
    px1 = min(w, int((0.05 + u1 * 0.90) * w) + 40)
    py1 = min(h, int((0.08 + v1 * 0.86) * h) + 40)
    if px1 - px0 >= 120 and py1 - py0 >= 120:
        im.crop((px0, py0, px1, py1)).save(out_zoom, optimize=True)
    else:
        im.save(out_zoom, optimize=True)


def pick_cluster(board: HeadlessBoard, edge_bb: tuple[float, float, float, float]) -> dict[str, Any] | None:
    """Pick a clean 2-3 component cluster inside Edge.Cuts with >=2 routable non-GND signal nets."""
    bx0, by0, bx1, by1 = edge_bb
    fps = board.get_footprints()
    by_ref = {}
    sig_nets_by_ref: dict[str, set[str]] = {}
    all_nets_by_ref: dict[str, set[str]] = {}
    refs_by_sig_net: dict[str, set[str]] = {}

    for fp in fps:
        ref = fp.reference_field.text.value if fp.reference_field else ""
        if not ref or fp.locked:
            continue
        x, y = to_mm(fp.position.x), to_mm(fp.position.y)
        if not (bx0 + 3.0 <= x <= bx1 - 3.0 and by0 + 3.0 <= y <= by1 - 3.0):
            continue
        pads = list(fp.definition.pads) if fp.definition else []
        if not (2 <= len(pads) <= 8):
            continue
        bb = _fp_bbox_mm(board, fp)
        if (bb[2] - bb[0]) > 14.0 or (bb[3] - bb[1]) > 14.0:
            continue
        # Avoid connectors/mounting holes/switches pinned to enclosure geometry
        if ref.startswith(("H", "MH", "J", "P", "USB", "SW", "BT", "TP")):
            continue
        by_ref[ref] = fp
        snets: set[str] = set()
        anets: set[str] = set()
        for p in pads:
            pn = p.net.name if p.net and p.net.name else ""
            if pn:
                anets.add(pn)
                if not _PWR_RE.match(pn) and not pn.lower().startswith("unconnected-"):
                    snets.add(pn)
                    refs_by_sig_net.setdefault(pn, set()).add(ref)
        sig_nets_by_ref[ref] = snets
        all_nets_by_ref[ref] = anets

    # Score candidate 2-3 part connected clusters sharing a signal net and close spatially (<18mm)
    best_cand = None
    best_score = -1.0
    for seed_ref, seed_fp in sorted(by_ref.items()):
        snets = sig_nets_by_ref.get(seed_ref) or set()
        if not snets:
            continue
        sx, sy = to_mm(seed_fp.position.x), to_mm(seed_fp.position.y)
        neighbors: list[tuple[float, str]] = []
        for n in snets:
            for other in refs_by_sig_net.get(n) or set():
                if other == seed_ref or other not in by_ref:
                    continue
                ox, oy = to_mm(by_ref[other].position.x), to_mm(by_ref[other].position.y)
                d = math.hypot(ox - sx, oy - sy)
                if d <= 18.0:
                    neighbors.append((d, other))
        neighbors.sort()
        cluster = [seed_ref]
        for _, oref in neighbors:
            if oref not in cluster:
                cluster.append(oref)
            if len(cluster) >= 3:
                break
        if len(cluster) < 2:
            continue
        # Must have >=2 distinct signal nets AND connect to at least 1 external on-board anchor
        c_snets = set().union(*(sig_nets_by_ref[r] for r in cluster))
        if len(c_snets) < 2 or len(c_snets) > 6:
            continue
        # Count external pads on these signal nets across ALL board footprints
        cluster_set = set(cluster)
        ext_anchors = 0
        for fp in fps:
            r = fp.reference_field.text.value if fp.reference_field else ""
            if r in cluster_set or not fp.definition:
                continue
            for p in fp.definition.pads:
                if p.net and p.net.name in c_snets:
                    ext_anchors += 1
        if ext_anchors < 2:
            continue
        # Prefer 3-part clusters with 1 active/small IC/transistor/LED + passives
        has_active = any(r.startswith(("Q", "U", "D", "L")) for r in cluster)
        score = len(cluster) * 3.0 + len(c_snets) * 2.0 + (2.5 if has_active else 0.0) - 0.1 * len(c_snets)
        if score > best_score:
            best_score = score
            best_cand = {
                "refs": sorted(cluster),
                "signal_nets": sorted(c_snets),
                "all_nets": sorted(set().union(*(all_nets_by_ref[r] for r in cluster))),
            }
    return best_cand


def track_stats(board: HeadlessBoard) -> dict[str, Any]:
    trks = [t for t in board.get_tracks() if isinstance(t, Track)]
    vias = board.get_vias()
    tot_len = sum(
        math.hypot(to_mm(t.end.x) - to_mm(t.start.x), to_mm(t.end.y) - to_mm(t.start.y))
        for t in trks
    )
    return {"tracks": len(trks), "vias": len(vias), "track_length_mm": round(tot_len, 2)}


def _copy_project_sidecars(src_pcb: Path, dst_pcb: Path) -> None:
    """Copy sibling .kicad_pro / .kicad_dru files alongside a trial PCB so DRC uses authentic board rules."""
    for ext in (".kicad_pro", ".kicad_dru"):
        sib = src_pcb.with_suffix(ext)
        if sib.exists():
            shutil.copy2(sib, dst_pcb.with_suffix(ext))


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Task A off-board ratsnest eval trials.")
    parser.add_argument("--run-name", default="task_a_pilot_v1", help="Run folder name under evals/runs/")
    parser.add_argument("--boards", nargs="*", default=None, help="Explicit board stems to include (e.g. bench_psu_monitor breakout_board)")
    args = parser.parse_args()
    out_root = REPO_ROOT / "evals" / "runs" / args.run_name

    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    # Curated diverse candidate list from scraped set 1 (medium 150-500 KB boards)
    if args.boards:
        preferred = [b if b.endswith(".kicad_pcb") else f"{b}.kicad_pcb" for b in args.boards]
    else:
        preferred = [
            "bench_psu_monitor.kicad_pcb",
            "blackpill_tft.kicad_pcb",
            "closed_loop_driver.kicad_pcb",
            "custom_microcontroller.kicad_pcb",
            "breakout_board.kicad_pcb",
            "bledeck.kicad_pcb",
            "amalthea.kicad_pcb",
            "amogusrp2040.kicad_pcb",
            "10_channel_equalizer.kicad_pcb",
            "blossom.kicad_pcb",
            "catsink.kicad_pcb",
            "a1_lan.kicad_pcb",
        ]
    cands = [CORPUS_DIR / n for n in preferred if (CORPUS_DIR / n).exists()]
    selected_manifests: list[dict[str, Any]] = []

    for src_pcb in cands:
        if len(selected_manifests) >= 5:
            break
        bname = src_pcb.stem
        trial_dir = out_root / bname
        trial_dir.mkdir(parents=True, exist_ok=True)
        clean_pcb = trial_dir / "01_clean.kicad_pcb"
        shutil.copy2(src_pcb, clean_pcb)
        _copy_project_sidecars(src_pcb, clean_pcb)

        # Normalize baseline copper zone fills in KiCad 10 so baseline & post-solve DRC use identical zone engine
        hb_clean = HeadlessBoard(clean_pcb)
        try:
            if hb_clean.get_zones():
                hb_clean.refill_zones()
        finally:
            hb_clean.close()

        drc_clean = run_drc_metrics(clean_pcb)
        if not drc_clean["ok"] or drc_clean["unrouted"] != 0 or drc_clean["errors"] > 25:
            print(f"SKIP {bname}: clean drc={drc_clean['errors']} unrouted={drc_clean['unrouted']}")
            shutil.rmtree(trial_dir)
            continue

        pert_pcb = trial_dir / "02_perturbed.kicad_pcb"
        shutil.copy2(clean_pcb, pert_pcb)
        _copy_project_sidecars(src_pcb, pert_pcb)
        hb = HeadlessBoard(pert_pcb)
        try:
            edge_bb = _get_board_edge_bbox(hb)
            if edge_bb is None:
                print(f"SKIP {bname}: no Edge.Cuts")
                shutil.rmtree(trial_dir)
                continue
            bw, bh = edge_bb[2] - edge_bb[0], edge_bb[3] - edge_bb[1]
            if not (25.0 <= bw <= 200.0 and 20.0 <= bh <= 200.0):
                print(f"SKIP {bname}: board size {bw:.1f}x{bh:.1f}")
                shutil.rmtree(trial_dir)
                continue

            cluster = pick_cluster(hb, edge_bb)
            if not cluster:
                print(f"SKIP {bname}: no suitable 2-3 part cluster")
                shutil.rmtree(trial_dir)
                continue

            clean_stats = track_stats(hb)
            by_ref = {fp.reference_field.text.value: fp for fp in hb.get_footprints() if fp.reference_field}
            target_refs = cluster["refs"]
            orig_poses = {}
            pad_pts: list[tuple[float, float, str]] = []
            c_boxes = []
            for r in target_refs:
                fp = by_ref[r]
                orig_poses[r] = {
                    "x_mm": round(to_mm(fp.position.x), 3),
                    "y_mm": round(to_mm(fp.position.y), 3),
                    "deg": round(fp.orientation.degrees, 1),
                }
                c_boxes.append(_fp_bbox_mm(hb, fp))
                if fp.definition:
                    for p in fp.definition.pads:
                        pn = p.net.name if p.net and p.net.name else ""
                        pad_pts.append((to_mm(p.position.x), to_mm(p.position.y), pn))

            crop_mm = (
                min(b[0] for b in c_boxes) - 12.0,
                min(b[1] for b in c_boxes) - 12.0,
                max(b[2] for b in c_boxes) + 12.0,
                max(b[3] for b in c_boxes) + 12.0,
            )

            # Rip ONLY tracks on cluster signal nets (and local stubs touching cluster pads)
            sig_set = set(cluster["signal_nets"])
            to_remove = []
            for tr in hb.get_tracks():
                if not isinstance(tr, Track) or not tr.net:
                    continue
                tn = tr.net.name
                sx, sy = to_mm(tr.start.x), to_mm(tr.start.y)
                ex, ey = to_mm(tr.end.x), to_mm(tr.end.y)
                if tn in sig_set:
                    to_remove.append(tr)
                elif any(
                    pn == tn and (math.hypot(sx - px, sy - py) < 1.2 or math.hypot(ex - px, ey - py) < 1.2)
                    for px, py, pn in pad_pts
                ):
                    to_remove.append(tr)
            for v in hb.get_vias():
                if v.net and v.net.name in sig_set:
                    to_remove.append(v)
            if to_remove:
                hb.remove_items(to_remove)

            # Move target_refs off-board to the left of Edge.Cuts into the ratsnest!
            bx0, by0, bx1, by1 = edge_bb
            mid_y = 0.5 * (by0 + by1)
            to_move = []
            offboard_poses = {}
            for idx, r in enumerate(target_refs):
                fp = by_ref[r]
                ox = round(bx0 - 14.0, 2)
                oy = round(mid_y + (idx - 0.5 * (len(target_refs) - 1)) * 8.0, 2)
                fp.position = Vector2.from_xy_mm(ox, oy)
                to_move.append(fp)
                offboard_poses[r] = {"x_mm": ox, "y_mm": oy, "deg": round(fp.orientation.degrees, 1)}
            hb.update_items(to_move)
            hb.refill_zones()
            pert_stats = track_stats(hb)
        finally:
            hb.close()

        drc_pert = run_drc_metrics(pert_pcb)
        if drc_pert["unrouted"] < 2:
            print(f"SKIP {bname}: perturbation only created {drc_pert['unrouted']} airwires")
            shutil.rmtree(trial_dir)
            continue

        # Copy perturbed board + project sidecars as solver's mutable work.kicad_pcb
        work_pcb = trial_dir / "work.kicad_pcb"
        shutil.copy2(pert_pcb, work_pcb)
        _copy_project_sidecars(src_pcb, work_pcb)

        # Render clean & perturbed visuals (full + zoomed crop)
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
            f"{bname} — 02 Perturbed Off-Board ({', '.join(target_refs)}, Unrouted={drc_pert['unrouted']})",
        )

        prompt = (
            f"The components {target_refs} on this board ({bname}.kicad_pcb) were dragged off-board "
            f"into the ratsnest and their connections were ripped up ({drc_pert['unrouted']} open airwires "
            f"across nets {drc_pert['unrouted_nets']}). "
            f"Place {target_refs} cleanly back inside the board outline (Edge.Cuts) near their ratsnest "
            f"connections without courtyard overlaps or DRC regressions, route all open nets cleanly, "
            f"refill copper zones, and verify 0 unrouted airwires and no new DRC errors."
        )
        manifest = {
            "board": bname,
            "source_pcb": str(src_pcb),
            "trial_dir": str(trial_dir),
            "edge_bbox_mm": [round(v, 3) for v in edge_bb],
            "crop_mm": [round(v, 3) for v in crop_mm],
            "target_refs": target_refs,
            "signal_nets": cluster["signal_nets"],
            "all_nets": cluster["all_nets"],
            "orig_poses": orig_poses,
            "offboard_poses": offboard_poses,
            "baseline": {**clean_stats, "drc_errors": drc_clean["errors"], "drc_warnings": drc_clean["warnings"], "unrouted": drc_clean["unrouted"]},
            "perturbed": {**pert_stats, "drc_errors": drc_pert["errors"], "unrouted": drc_pert["unrouted"], "unrouted_nets": drc_pert["unrouted_nets"]},
            "prompt": prompt,
        }
        (trial_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        selected_manifests.append(manifest)
        print(
            f"READY [{len(selected_manifests)}/5] {bname}: refs={target_refs}, sig_nets={cluster['signal_nets']}, "
            f"clean_drc={drc_clean['errors']}, pert_unrouted={drc_pert['unrouted']}"
        )

    (out_root / "suite_manifest.json").write_text(json.dumps(selected_manifests, indent=2), encoding="utf-8")
    print(f"\nPrepared {len(selected_manifests)} Task A pilot trials in {out_root}")


if __name__ == "__main__":
    main()
