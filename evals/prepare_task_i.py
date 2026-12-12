#!/usr/bin/env python3
"""Prepare Task I: 5-Board Full-Board Placement & Routing Eval Suite (Locked Connectors + Full Ratsnest).

Boards (3 two-layer + 2 four-layer, 26 to 101 footprints):
1. HydroPCB                (2L, 101 fps) — ESP32-S3 + 12V buck + 3.3V LDO + 4x dosing pumps + USB-C + isolated pH/EC
2. val4evr_esp32_devboard  (2L,  34 fps) — ESP32 + USB + LDO + headers (0 baseline DRC)
3. can_crusher             (2L,  26 fps) — 2L industrial CAN/power controller with 8 connectors & 4 ICs
4. esp32s3_devboard        (4L,  28 fps) — 4L ESP32-S3 + USB-C + power devboard (0 baseline DRC)
5. atmega_board            (4L,  29 fps) — 4L ATmega controller with 10 connectors & crystal/power

For each board:
- Keeps Edge.Cuts, existing zones/keepouts (unfilled), and locks mechanical anchors (connectors J*/P*/CN*/USB*,
  mounting holes H*/MH*/FID*, and any already-locked board anchors such as HydroPCB's U3+J1..J10).
- Strips ALL copper tracks and vias.
- Moves all remaining unlocked components neatly off-board into an ordered ratsnest staging grid to the East of Edge.Cuts.
- Captures baseline renders & manifests for parallel subagent execution and automated verification.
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

from kipy.geometry import Vector2  # noqa: E402
from kipy.util.units import to_mm  # noqa: E402

from evals.prepare_task_a import render_board_and_zoom, run_drc_metrics  # noqa: E402
from tools.headless_board import HeadlessBoard, _close_all_headless  # noqa: E402
from tools.placement import _fp_bbox_mm, _get_board_edge_bbox  # noqa: E402

CORPUS_DIR = FINE_TUNE / "corpus" / "boards_scraped_set1"
HYDRO_LIVE_PCB = Path(os.environ.get("KICAD_PILOT_HYDRO_DIR", "~/Hydropinics/HydroPCB")).expanduser() / "HydroPCB.kicad_pcb"
HYDRO_CLEAN_REF = REPO_ROOT / "evals" / "runs" / "task_b_pilot_v3" / "HydroPCB" / "01_clean.kicad_pcb"
OUT_ROOT = REPO_ROOT / "evals" / "runs" / "task_i_pilot_v1"

_LOCK_ANCHOR_RE = re.compile(r"^(J|P|CN|CON|USB|H|MH|FID)\d*", re.IGNORECASE)
_LOCK_VAL_RE = re.compile(r"(conn|header|usb|type-?c|barrel|jack|terminal|screw|bnc|mounting|fiducial|jst)", re.IGNORECASE)


def _is_connector_or_mech(fp) -> bool:
    ref = fp.reference_field.text.value.strip() if fp.reference_field and fp.reference_field.text else ""
    val = fp.value_field.text.value.strip() if fp.value_field and fp.value_field.text else ""
    fpn = str(fp.definition.id.name) if (fp.definition and fp.definition.id) else ""
    if _LOCK_ANCHOR_RE.match(ref):
        return True
    if _LOCK_VAL_RE.search(f"{val} {fpn}"):
        return True
    return False


def _prepare_one(
    name: str,
    src_pcb: Path,
    clean_ref_pcb: Path,
    out_root: Path,
    preserve_existing_ratsnest: bool = False,
    extra_notes: str = "",
) -> dict[str, Any]:
    trial_dir = out_root / name
    if trial_dir.exists():
        shutil.rmtree(trial_dir)
    trial_dir.mkdir(parents=True, exist_ok=True)

    clean_pcb = trial_dir / "01_clean.kicad_pcb"
    pert_pcb = trial_dir / "02_perturbed.kicad_pcb"
    work_pcb = trial_dir / "work.kicad_pcb"

    shutil.copy2(clean_ref_pcb, clean_pcb)
    shutil.copy2(src_pcb, work_pcb)
    for ext in (".kicad_pro", ".kicad_dru"):
        for base_src, dst_stem in ((clean_ref_pcb, "01_clean"), (src_pcb, "02_perturbed"), (src_pcb, "work")):
            sib = base_src.with_suffix(ext)
            if sib.exists():
                shutil.copy2(sib, trial_dir / f"{dst_stem}{ext}")

    baseline_drc = run_drc_metrics(clean_pcb)

    _close_all_headless()
    wboard = HeadlessBoard(work_pcb)
    edge_bb = _get_board_edge_bbox(wboard)
    assert edge_bb is not None, f"{name}: missing Edge.Cuts outline!"
    bx0, by0, bx1, by1 = edge_bb
    copper_layers = int(wboard.get_copper_layer_count())

    # Strip all tracks & vias so the board starts 100% unrouted
    all_tracks = list(wboard.get_tracks())
    all_vias = list(wboard.get_vias())
    if all_tracks or all_vias:
        wboard.remove_items(all_tracks + all_vias)

    fps = list(wboard.get_footprints())
    locked_anchors: dict[str, dict[str, Any]] = {}
    moved_offboard: list[str] = []
    to_update = []

    if preserve_existing_ratsnest:
        # HydroPCB already has 11 locked anchors on-board (U3, J1-J10) and 90 parts off-board; ensure anchors are locked
        for fp in fps:
            ref = fp.reference_field.text.value.strip() if fp.reference_field and fp.reference_field.text else ""
            if not ref:
                continue
            px, py = to_mm(fp.position.x), to_mm(fp.position.y)
            on_board = (bx0 <= px <= bx1 and by0 <= py <= by1)
            if on_board and (fp.locked or _is_connector_or_mech(fp)):
                fp.locked = True
                to_update.append(fp)
                locked_anchors[ref] = {
                    "x_mm": round(px, 3),
                    "y_mm": round(py, 3),
                    "rot_deg": round(float(fp.orientation.degrees) % 360.0, 2),
                }
            else:
                fp.locked = False
                to_update.append(fp)
                moved_offboard.append(ref)
    else:
        # Lock all on-board connectors & mounting holes; stage every other component in a neat off-board grid to the East
        offboard_fps = []
        for fp in fps:
            ref = fp.reference_field.text.value.strip() if fp.reference_field and fp.reference_field.text else ""
            if not ref:
                continue
            px, py = to_mm(fp.position.x), to_mm(fp.position.y)
            on_board = (bx0 - 2.0 <= px <= bx1 + 2.0 and by0 - 2.0 <= py <= by1 + 2.0)
            if on_board and _is_connector_or_mech(fp):
                fp.locked = True
                to_update.append(fp)
                locked_anchors[ref] = {
                    "x_mm": round(px, 3),
                    "y_mm": round(py, 3),
                    "rot_deg": round(float(fp.orientation.degrees) % 360.0, 2),
                }
            else:
                fp.locked = False
                offboard_fps.append((ref, fp))

        # Place offboard parts in a tidy non-overlapping grid starting 15 mm East of Edge.Cuts
        offboard_fps.sort(key=lambda kv: kv[0])
        cur_x = bx1 + 15.0
        cur_y = by0 + 4.0
        row_h = 0.0
        max_row_w = max(50.0, (bx1 - bx0) * 0.9)
        for ref, fp in offboard_fps:
            bb = _fp_bbox_mm(wboard, fp)
            w = max(2.0, bb[2] - bb[0])
            h = max(2.0, bb[3] - bb[1])
            if (cur_x + w) > (bx1 + 15.0 + max_row_w) and row_h > 0:
                cur_x = bx1 + 15.0
                cur_y += row_h + 3.5
                row_h = 0.0
            fp.position = Vector2.from_xy_mm(round(cur_x + w * 0.5, 2), round(cur_y + h * 0.5, 2))
            to_update.append(fp)
            moved_offboard.append(ref)
            cur_x += w + 3.5
            row_h = max(row_h, h)

    if to_update:
        wboard.update_items(to_update)
    if wboard.get_zones():
        try:
            wboard.refill_zones()
        except Exception:
            pass
    wboard.save()
    _close_all_headless()

    shutil.copy2(work_pcb, pert_pcb)
    pert_drc = run_drc_metrics(pert_pcb)

    render_board_and_zoom(
        clean_pcb,
        trial_dir / "01_clean_full.png",
        trial_dir / "01_clean_zoom.png",
        edge_bb,
        edge_bb,
        f"{name} - Clean Reference",
    )
    render_board_and_zoom(
        pert_pcb,
        trial_dir / "02_perturbed_full.png",
        trial_dir / "02_perturbed_zoom.png",
        edge_bb,
        edge_bb,
        f"{name} - Locked Ratsnest Input",
    )

    locked_list = ", ".join(sorted(locked_anchors.keys()))
    prompt = (
        f"Perform a complete, production-grade full-board placement and routing on `{name}` "
        f"({copper_layers}-layer, {bx1 - bx0:.1f} x {by1 - by0:.1f} mm, {len(fps)} total parts, "
        f"{len(moved_offboard)} off-board ratsnest parts). "
        f"Do NOT move locked mechanical/connector anchors ({locked_list}). "
        f"Workflow: "
        f"(1) Run `analyze_board_for_planning()` to understand blocks, power rails, diff pairs, repeated channels, and zone hazards; "
        f"(2) Configure consistent KiCad NetClasses FIRST via `set_net_class` (power rails >= 0.5-1.5 mm, diff pairs, signals 0.2 mm) and save a floorplan via `save_board_plan`; "
        f"(3) Place ALL {len(moved_offboard)} off-board parts cleanly inside Edge.Cuts (pack decoupling caps < 5 mm from IC/LDO pins, tight buck switch-node loops, pin-aligned pull-ups, >= 1.5 mm DFA gap from tall THT connectors/electrolytics, >= 3.2 mm clear of M3 mounting holes, and use `replicate_channel` for any repeated channels); "
        f"(4) Run `audit_placement` + `audit_decoupling` BEFORE routing and fix any DFA/overlap/cap-distance issues; "
        f"(5) Route differential pairs via `autoroute_diff_pairs` (avoiding component bodies) and signal/power nets via `autoroute_nets` / `route_segments_batch` (preserving continuous GND plane on B.Cu for 2L boards, zero mixed widths); "
        f"(6) Run `simplify_traces` (collapse short-hop via doglegs), add/refill GND pours, `fix_gnd_islands_and_thermals`, deduplicated `stitch_gnd_vias`, `tidy_silkscreen`, `audit_power_rails`, and `verify_drc_and_erc(include_erc=False)` until 0 unrouted airwires and 0 added DRC errors (including 0 starved_thermal & 0 items_not_allowed). "
        f"{extra_notes}"
    ).strip()

    manifest = {
        "name": name,
        "copper_layers": copper_layers,
        "total_footprints": len(fps),
        "locked_anchors": locked_anchors,
        "offboard_refs": sorted(moved_offboard),
        "edge_bbox_mm": [round(v, 3) for v in edge_bb],
        "board_size_mm": [round(bx1 - bx0, 2), round(by1 - by0, 2)],
        "baseline_drc": baseline_drc,
        "perturbed_drc": pert_drc,
        "prompt": prompt,
    }
    (trial_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_ROOT))
    args = ap.parse_args()
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    cases = [
        (
            "HydroPCB",
            HYDRO_LIVE_PCB,
            HYDRO_CLEAN_REF if HYDRO_CLEAN_REF.exists() else HYDRO_LIVE_PCB,
            True,
            "HydroPCB specifics: keep 2-layer F.Cu+B.Cu; fix Edge.Cuts antenna keepout -> copper keepout; keep U1 LM2596 C2/D2/L1 buck loop ultra-tight; keep U5 inside PH+ driven guard shield; keep PS1/U8 cleanly straddling isolation moat with 0 items_not_allowed & 0 starved_thermal; keep C16 < 5mm from U4 MCP1700; place F1 >= 1.5mm from J1 with straight polarity; route 1.5mm +12V bus straight along D5-D8 Pad 1; replicate 4x pump channels cleanly.",
        ),
        (
            "val4evr_esp32_devboard",
            CORPUS_DIR / "val4evr_esp32_devboard.kicad_pcb",
            CORPUS_DIR / "val4evr_esp32_devboard.kicad_pcb",
            False,
            "Keep 2-layer stackup, keep ESP32 RF antenna clear of copper, pack decoupling & USB/LDO parts cleanly inside Edge.Cuts.",
        ),
        (
            "can_crusher",
            CORPUS_DIR / "can_crusher.kicad_pcb",
            CORPUS_DIR / "can_crusher.kicad_pcb",
            False,
            "Keep 2-layer stackup, group CAN transceiver / MCU / power blocks cleanly near their locked connectors with wide power rails.",
        ),
        (
            "esp32s3_devboard",
            CORPUS_DIR / "esp32s3_devboard.kicad_pcb",
            CORPUS_DIR / "esp32s3_devboard.kicad_pcb",
            False,
            "4-layer board: route USB diff pair cleanly first, pack ESP32-S3 + LDO + USB-C ESD in signal order, maintain unbroken inner GND plane.",
        ),
        (
            "atmega_board",
            CORPUS_DIR / "atmega_board.kicad_pcb",
            CORPUS_DIR / "atmega_board.kicad_pcb",
            False,
            "4-layer board: place crystal + load caps tightly & symmetrically beside ATmega XTAL pins (< 10 mm), pack decoupling & power near locked connectors.",
        ),
    ]

    summary = []
    for name, src, ref, keep_rats, notes in cases:
        m = _prepare_one(name, src, ref, out_root, preserve_existing_ratsnest=keep_rats, extra_notes=notes)
        print(
            f"[PREPARED] {name:24s} {m['copper_layers']}L fps={m['total_footprints']:3d} "
            f"locked={len(m['locked_anchors']):2d} offboard={len(m['offboard_refs']):2d} "
            f"pert_unrouted={m['perturbed_drc']['unrouted']:3d} base_err={m['baseline_drc']['errors']:2d}"
        )
        summary.append(m)

    (out_root / "suite_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
