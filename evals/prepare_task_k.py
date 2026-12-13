#!/usr/bin/env python3
"""Prepare 5 realistic Layout Polish & Fab Prep trials for Task K.

Cases:
1. silkscreen_and_values_tidy : Make all values visible & drop 10 refs onto pads -> set_values_visibility + tidy_silkscreen
2. ic_fanout_escape           : Rip 6 signal nets on U1 (blackpill_tft) -> fanout_ic with 0 new DRC errors
3. simplify_and_polish_traces : Subdivide 6 straight tracks into collinear micro-segments -> simplify_traces + apply_teardrops
4. flip_and_pack_cluster      : Scatter R1/R2/C7/C8 near U3 + rip local tracks -> pack_cluster (+ flip if needed) + route
5. jlcpcb_fab_export          : Clean HydroPCB -> export_jlcpcb_fab (Gerbers + Excellon drill + CPL CSV)
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from kipy.board_types import Track  # noqa: E402
from kipy.geometry import Vector2  # noqa: E402
from kipy.util.units import from_mm, to_mm  # noqa: E402

from evals.prepare_task_a import render_board_and_zoom, run_drc_metrics  # noqa: E402
from tools.headless_board import HeadlessBoard  # noqa: E402
from tools.placement import _get_board_edge_bbox  # noqa: E402

HYDRO_CLEAN = REPO_ROOT / "evals" / "runs" / "task_h_pilot_v1" / "HydroPCB_antenna_keepout" / "01_clean.kicad_pcb"
CORPUS_DIR = Path("/Users/simon/Fine Tune/corpus/boards_scraped_set1")
BLACKPILL_PCB = CORPUS_DIR / "blackpill_tft.kicad_pcb"
OUT_ROOT = REPO_ROOT / "evals" / "runs" / "task_k_pilot_v1"


def _prepare_case(name: str, src_pcb: Path, kind: str, prompt: str, out_root: Path, extra: dict[str, Any]) -> dict[str, Any]:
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

    shutil.copy2(clean_pcb, work_pcb)
    wboard = HeadlessBoard(work_pcb)
    pert_info: dict[str, Any] = {}

    if kind == "silkscreen_tidy":
        fps = list(wboard.get_footprints())
        to_upd = []
        moved_refs = []
        for idx, fp in enumerate(fps):
            if fp.value_field:
                fp.value_field.visible = True
            if idx < 10 and fp.reference_field and fp.definition and fp.definition.pads:
                p0 = fp.definition.pads[0]
                fp.reference_field.text.position = Vector2.from_xy_mm(to_mm(p0.position.x), to_mm(p0.position.y))
                fp.reference_field.visible = True
                moved_refs.append(fp.reference_field.text.value)
            to_upd.append(fp)
        wboard.update_items(to_upd)
        pert_info = {"values_made_visible": len(to_upd), "refs_placed_on_pads": moved_refs}

    elif kind == "ic_fanout":
        target_nets = {n.lower() for n in extra["fanout_nets"]}
        to_rm = [t for t in wboard.get_tracks() if isinstance(t, Track) and t.net and t.net.name.lower() in target_nets]
        to_rm += [v for v in wboard.get_vias() if v.net and v.net.name.lower() in target_nets]
        if to_rm:
            wboard.remove_items(to_rm)
        pert_info = {"ripped_items": len(to_rm), "target_nets": extra["fanout_nets"]}

    elif kind == "simplify_traces":
        # Subdivide 6 long straight signal tracks into 4 collinear micro-segments each (+18 redundant segments)
        cands = [
            t for t in wboard.get_tracks()
            if isinstance(t, Track) and t.net and t.net.name not in ("", "GND", "+12V", "+5V", "+3.3V")
            and math.hypot(to_mm(t.end.x) - to_mm(t.start.x), to_mm(t.end.y) - to_mm(t.start.y)) >= 8.0
        ]
        cands.sort(key=lambda t: math.hypot(to_mm(t.end.x) - to_mm(t.start.x), to_mm(t.end.y) - to_mm(t.start.y)), reverse=True)
        picked = cands[:6]
        new_segs = []
        for tr in picked:
            sx, sy = to_mm(tr.start.x), to_mm(tr.start.y)
            ex, ey = to_mm(tr.end.x), to_mm(tr.end.y)
            for k in range(4):
                t0, t1 = k / 4.0, (k + 1) / 4.0
                nt = Track()
                nt.net = tr.net
                nt.layer = tr.layer
                nt.width = tr.width
                nt.start = Vector2.from_xy_mm(sx + (ex - sx) * t0, sy + (ey - sy) * t0)
                nt.end = Vector2.from_xy_mm(sx + (ex - sx) * t1, sy + (ey - sy) * t1)
                new_segs.append(nt)
        wboard.remove_items(picked)
        wboard.create_items(new_segs)
        pert_info = {"tracks_split": len(picked), "segments_added": len(new_segs) - len(picked), "total_tracks_after_split": len(wboard.get_tracks())}

    elif kind == "pack_cluster":
        refs = extra["cluster_refs"]
        offsets = [(0.0, -7.0), (6.0, -7.0), (-6.0, -6.0), (5.0, -5.0)]
        by_ref = {fp.reference_field.text.value: fp for fp in wboard.get_footprints() if fp.reference_field}
        local_nets = set()
        to_upd = []
        for r, (dx, dy) in zip(refs, offsets):
            fp = by_ref.get(r)
            if not fp:
                continue
            fp.position = Vector2.from_xy_mm(to_mm(fp.position.x) + dx, to_mm(fp.position.y) + dy)
            to_upd.append(fp)
            if fp.definition:
                for p in fp.definition.pads:
                    if p.net and p.net.name and p.net.name not in ("GND", "+3.3V", "+5V", "+12V"):
                        local_nets.add(p.net.name.lower())
        wboard.update_items(to_upd)
        to_rm = [t for t in wboard.get_tracks() if isinstance(t, Track) and t.net and t.net.name.lower() in local_nets]
        if to_rm:
            wboard.remove_items(to_rm)
        if wboard.get_zones():
            wboard.refill_zones()
        pert_info = {"scattered_refs": refs, "ripped_tracks": len(to_rm)}

    elif kind == "jlcpcb_fab":
        pert_info = {"clean_production_board": True}

    shutil.copy2(work_pcb, pert_pcb)
    pert_drc = run_drc_metrics(pert_pcb)

    render_board_and_zoom(clean_pcb, trial_dir / "01_clean_full.png", trial_dir / "01_clean_zoom.png", edge_bb, edge_bb, title=f"{name} — Clean")
    render_board_and_zoom(pert_pcb, trial_dir / "02_perturbed_full.png", trial_dir / "02_perturbed_zoom.png", edge_bb, edge_bb, title=f"{name} — Perturbed")

    manifest = {
        "case": name,
        "kind": kind,
        "edge_bbox_mm": list(edge_bb),
        "baseline_drc": baseline_drc,
        "perturbed_drc": pert_drc,
        "perturbation": pert_info,
        "prompt": prompt,
        **extra,
    }
    (trial_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"  [OK] {name:28s} pert={pert_info}  unr={baseline_drc['unrouted']}->{pert_drc['unrouted']}  err={baseline_drc['errors']}->{pert_drc['errors']}  warn={baseline_drc['warnings']}->{pert_drc['warnings']}")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cases = [
        (
            "silkscreen_and_values_tidy",
            HYDRO_CLEAN,
            "silkscreen_tidy",
            "Clean up the silkscreen on this board: hide footprint value text on silkscreen, tidy all reference designators so none overlap copper pads or other text, and verify zero new DRC errors or silkscreen warnings.",
            {},
        ),
        (
            "ic_fanout_escape",
            BLACKPILL_PCB,
            "ic_fanout",
            "Fan out the unrouted SMD pads on the main MCU IC (`U1`) cleanly with radial escape stubs and vias (respecting all clearances and skipping NC/already-connected pads), and verify zero new DRC errors.",
            {"ic_ref": "U1", "fanout_nets": ["/PB12", "/PB13", "/PB14", "/PB15", "/PA8", "/PA9"]},
        ),
        (
            "simplify_and_polish_traces",
            HYDRO_CLEAN,
            "simplify_traces",
            "Clean up the redundant collinear/fragmented signal trace segments on this board using trace simplification, apply teardrops for fab reliability, and verify zero unrouted nets and zero new DRC errors.",
            {},
        ),
        (
            "flip_and_pack_cluster",
            HYDRO_CLEAN,
            "pack_cluster",
            "Pack the scattered support passives (`R1`, `R2`, `C7`, `C8`) cleanly near their parent IC `U3` without courtyard overlaps (flipping to B.Cu only if needed), route them cleanly, and verify zero unrouted nets and zero new DRC errors.",
            {"parent_ref": "U3", "cluster_refs": ["R1", "R2", "C7", "C8"]},
        ),
        (
            "jlcpcb_fab_export",
            HYDRO_CLEAN,
            "jlcpcb_fab",
            "Export a turnkey JLCPCB fabrication package (Gerbers, Excellon drill files, and CPL pick-and-place CSV) into `fab_output` for this board, and verify all generated files are present and non-empty.",
            {},
        ),
    ]

    manifests = [_prepare_case(n, p, k, pr, args.out, ex) for n, p, k, pr, ex in cases]
    (args.out / "suite_manifest.json").write_text(json.dumps({"cases": manifests}, indent=2), encoding="utf-8")
    print(f"\nPrepared {len(manifests)} Task K trials in {args.out}")


if __name__ == "__main__":
    main()
