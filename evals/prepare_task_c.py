#!/usr/bin/env python3
"""Prepare 5 diverse boards (4 corpus + HydroPCB) for Task C: Edge-Connector + Support Subcircuit Ratsnest Place & Route.

Tests the exact real-world workflow where a USB-C connector + ESD diode + CC/series resistors
sit off-board in the ratsnest (with the connector rotated 90° off its final edge orientation)
and must be placed cleanly on Edge.Cuts and routed with zero DRC errors and zero boomerang detours.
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
from kipy.geometry import Angle, Vector2  # noqa: E402
from kipy.util.units import from_mm, to_mm  # noqa: E402

from evals.prepare_task_a import render_board_and_zoom, run_drc_metrics  # noqa: E402
from tools.headless_board import HeadlessBoard  # noqa: E402
from tools.placement import _fp_bbox_mm, _get_board_edge_bbox  # noqa: E402

CORPUS_DIR = FINE_TUNE / "corpus" / "boards_scraped_set1"
HYDRO_PCB = Path(os.environ.get("KICAD_PILOT_HYDRO_DIR", "~/Hydropinics/HydroPCB")).expanduser() / "HydroPCB.kicad_pcb"
OUT_ROOT = REPO_ROOT / "evals" / "runs" / "task_c_pilot_v1"

_PWR_RE = re.compile(
    r"^(\+?3\.?3v|\+?5v|\+?12v|\+?24v|vcc|vdd|vbat|vin|vout|gnd.*|agnd|dgnd|pgnd|vss)$",
    re.IGNORECASE,
)
_USBC_RE = re.compile(r"(usb[_-]?c|type[_-]?c|usb_c_receptacle|usbc)", re.IGNORECASE)

# Prioritized corpus candidates with USB-C + ESD/CC support subcircuits
CANDIDATE_NAMES = [
    "air_quality_sensor",
    "avaja",
    "bldcm_mcu",
    "canbob_mage_canbob_003",
    "amogusrp2040",
    "andreasdahlberg_main_pcb",
    "catsink",
    "badge_44con_2025",
    "cantaloupe",
    "blackpill_tft",
    "arduino_micro",
    "asdk",
]


def _fp_ref(fp) -> str:
    return fp.reference_field.text.value if fp.reference_field else ""


def _fp_val(fp) -> str:
    return fp.value_field.text.value if fp.value_field else ""


def _fp_rot(fp) -> float:
    return float(fp.orientation.degrees if hasattr(fp.orientation, "degrees") else fp.orientation) % 360.0


def _detect_connector_edge(bb: tuple[float, float, float, float], edge_bb: tuple[float, float, float, float]) -> tuple[str, float]:
    bx0, by0, bx1, by1 = edge_bb
    dists = {
        "left": abs(bb[0] - bx0),
        "right": abs(bx1 - bb[2]),
        "top": abs(bb[1] - by0),
        "bottom": abs(by1 - bb[3]),
    }
    edge = min(dists, key=dists.get)
    return edge, dists[edge]


def _find_usbc_subcircuit(board: HeadlessBoard, edge_bb: tuple[float, float, float, float]) -> dict[str, Any] | None:
    fps = list(board.get_footprints())
    by_ref = {_fp_ref(fp): fp for fp in fps if _fp_ref(fp)}

    # 1. Find USB-C connector sitting near Edge.Cuts
    usbc_fp = None
    usbc_edge = None
    for ref, fp in sorted(by_ref.items()):
        val = _fp_val(fp)
        lib = getattr(fp.definition, "id", None)
        lib_s = str(lib) if lib else ""
        if not (_USBC_RE.search(val) or _USBC_RE.search(lib_s) or _USBC_RE.search(ref)):
            continue
        bb = _fp_bbox_mm(board, fp)
        edge, dist = _detect_connector_edge(bb, edge_bb)
        if dist <= 5.5:
            usbc_fp = fp
            usbc_edge = edge
            break

    if usbc_fp is None:
        return None

    conn_ref = _fp_ref(usbc_fp)
    conn_x, conn_y = to_mm(usbc_fp.position.x), to_mm(usbc_fp.position.y)

    # 2. Collect non-GND/non-wide-power nets on the USB-C connector
    conn_nets: set[str] = set()
    if usbc_fp.definition:
        for p in usbc_fp.definition.pads:
            n = p.net.name if p.net and p.net.name else ""
            if n and not _PWR_RE.match(n) and not n.lower().startswith("unconnected-"):
                conn_nets.add(n)

    if len(conn_nets) < 2:
        return None

    # 3. Collect small support parts (<=8 pads, within 28mm of connector) connected to conn_nets (1-hop)
    #    plus 2-hop small 2-pin passives (like 22-ohm series resistors behind an ESD diode)
    support_refs: set[str] = set()
    hop1_nets: set[str] = set(conn_nets)
    for ref, fp in by_ref.items():
        if ref == conn_ref:
            continue
        pads = list(fp.definition.pads) if fp.definition else []
        if len(pads) == 0 or len(pads) > 8:
            continue
        fx, fy = to_mm(fp.position.x), to_mm(fp.position.y)
        if math.hypot(fx - conn_x, fy - conn_y) > 28.0:
            continue
        fp_nets = {p.net.name for p in pads if p.net and p.net.name}
        if fp_nets & conn_nets:
            support_refs.add(ref)
            for n in fp_nets:
                if n and not _PWR_RE.match(n) and not n.lower().startswith("unconnected-"):
                    hop1_nets.add(n)

    # 2nd hop: 2-pin series passives (R*/L*/FB*) connected to ESD output nets within 30mm
    for ref, fp in by_ref.items():
        if ref == conn_ref or ref in support_refs:
            continue
        if not re.match(r"^(R|L|FB|C)\d+", ref, re.I):
            continue
        pads = list(fp.definition.pads) if fp.definition else []
        if len(pads) != 2:
            continue
        fx, fy = to_mm(fp.position.x), to_mm(fp.position.y)
        if math.hypot(fx - conn_x, fy - conn_y) > 30.0:
            continue
        fp_nets = {p.net.name for p in pads if p.net and p.net.name}
        if fp_nets & (hop1_nets - conn_nets):
            support_refs.add(ref)

    # Cap support parts to 6 closest to keep subcircuit focused
    support_sorted = sorted(
        support_refs,
        key=lambda r: math.hypot(to_mm(by_ref[r].position.x) - conn_x, to_mm(by_ref[r].position.y) - conn_y),
    )[:6]

    if len(support_sorted) < 2:
        return None

    cluster_refs = [conn_ref] + support_sorted

    # Collect all non-power signal nets touching any cluster part
    signal_nets: set[str] = set()
    for r in cluster_refs:
        fp = by_ref[r]
        if fp.definition:
            for p in fp.definition.pads:
                n = p.net.name if p.net and p.net.name else ""
                if n and not _PWR_RE.match(n) and not n.lower().startswith("unconnected-"):
                    signal_nets.add(n)

    return {
        "connector_ref": conn_ref,
        "connector_edge": usbc_edge,
        "connector_value": _fp_val(usbc_fp),
        "support_refs": support_sorted,
        "cluster_refs": cluster_refs,
        "signal_nets": sorted(signal_nets),
    }


def _prepare_one(name: str, src_pcb: Path, out_root: Path, rotate_connector_deg: float = 90.0) -> dict[str, Any] | None:
    drc_clean = run_drc_metrics(src_pcb)
    if not drc_clean["ok"] or drc_clean["unrouted"] > 0:
        print(f"  [skip] {name}: baseline unrouted={drc_clean['unrouted']} ok={drc_clean['ok']}")
        return None

    trial_dir = out_root / name
    trial_dir.mkdir(parents=True, exist_ok=True)
    clean_pcb = trial_dir / "01_clean.kicad_pcb"
    pert_pcb = trial_dir / "02_perturbed.kicad_pcb"
    work_pcb = trial_dir / "work.kicad_pcb"
    shutil.copy2(src_pcb, clean_pcb)
    # Copy sibling .kicad_pro / .kicad_dru if present so DRC rules match work.kicad_pcb identically
    for ext in (".kicad_pro", ".kicad_dru"):
        sib = src_pcb.with_suffix(ext)
        if sib.exists():
            shutil.copy2(sib, trial_dir / f"01_clean{ext}")
            shutil.copy2(sib, trial_dir / f"work{ext}")
    # Recompute baseline DRC on 01_clean.kicad_pcb inside trial_dir for exact apples-to-apples delta
    drc_clean = run_drc_metrics(clean_pcb)

    board = HeadlessBoard(clean_pcb)
    edge_bb = _get_board_edge_bbox(board)
    if edge_bb is None:
        shutil.rmtree(trial_dir, ignore_errors=True)
        return None

    sub = _find_usbc_subcircuit(board, edge_bb)
    if sub is None:
        shutil.rmtree(trial_dir, ignore_errors=True)
        print(f"  [skip] {name}: no edge USB-C + >=2 support parts found")
        return None

    by_ref = {_fp_ref(fp): fp for fp in board.get_footprints() if _fp_ref(fp)}
    cluster_refs = sub["cluster_refs"]
    conn_ref = sub["connector_ref"]
    edge = sub["connector_edge"]
    bx0, by0, bx1, by1 = edge_bb

    # Record exact human ground-truth placement
    human_parts: dict[str, dict[str, Any]] = {}
    xs, ys = [], []
    for r in cluster_refs:
        fp = by_ref[r]
        bb = _fp_bbox_mm(board, fp)
        px, py = to_mm(fp.position.x), to_mm(fp.position.y)
        human_parts[r] = {
            "x_mm": round(px, 3),
            "y_mm": round(py, 3),
            "rotation_deg": round(_fp_rot(fp), 2),
            "value": _fp_val(fp),
            "bbox_mm": [round(v, 3) for v in bb],
        }
        xs.extend([bb[0], bb[2]])
        ys.extend([bb[1], bb[3]])

    crop_mm = (
        max(bx0 - 6.0, min(xs) - 10.0),
        max(by0 - 6.0, min(ys) - 10.0),
        min(bx1 + 6.0, max(xs) + 10.0),
        min(by1 + 6.0, max(ys) + 10.0),
    )

    # Render clean human reference
    render_board_and_zoom(
        clean_pcb,
        trial_dir / "01_clean_full.png",
        trial_dir / "01_clean_zoom.png",
        crop_mm,
        edge_bb,
        title=f"{name} — Human Reference ({', '.join(cluster_refs)})",
    )

    # Perturb: copy clean -> pert, rip ALL tracks/vias on cluster signal nets (and stubs near cluster pads),
    # then move cluster off-board outside its edge and rotate connector by +90°!
    shutil.copy2(clean_pcb, pert_pcb)
    pboard = HeadlessBoard(pert_pcb)
    p_by_ref = {_fp_ref(fp): fp for fp in pboard.get_footprints() if _fp_ref(fp)}

    sig_lower = {n.lower() for n in sub["signal_nets"]}
    cluster_pad_pts: list[tuple[float, float]] = []
    for r in cluster_refs:
        fp = p_by_ref[r]
        if fp.definition:
            for p in fp.definition.pads:
                cluster_pad_pts.append((to_mm(p.position.x), to_mm(p.position.y)))

    to_remove = []
    for tr in pboard.get_tracks():
        n = tr.net.name.lower() if tr.net and tr.net.name else ""
        sx, sy = to_mm(tr.start.x), to_mm(tr.start.y)
        ex, ey = to_mm(tr.end.x), to_mm(tr.end.y)
        near_pad = any(
            math.hypot(sx - px, sy - py) <= 3.5 or math.hypot(ex - px, ey - py) <= 3.5
            for px, py in cluster_pad_pts
        )
        if n in sig_lower or near_pad:
            to_remove.append(tr)
    for v in pboard.get_vias():
        n = v.net.name.lower() if v.net and v.net.name else ""
        vx, vy = to_mm(v.position.x), to_mm(v.position.y)
        near_pad = any(math.hypot(vx - px, vy - py) <= 3.5 for px, py in cluster_pad_pts)
        if n in sig_lower or near_pad:
            to_remove.append(v)

    if to_remove:
        pboard.remove_items(to_remove)

    # Shift cluster off-board outside its Edge.Cuts side
    if edge == "right":
        dx, dy = (bx1 - min(xs)) + 12.0, 0.0
    elif edge == "left":
        dx, dy = (bx0 - max(xs)) - 12.0, 0.0
    elif edge == "top":
        dx, dy = 0.0, (by0 - max(ys)) - 12.0
    else:
        dx, dy = 0.0, (by1 - min(ys)) + 12.0

    moved_fps = []
    for r in cluster_refs:
        fp = p_by_ref[r]
        nx = to_mm(fp.position.x) + dx
        ny = to_mm(fp.position.y) + dy
        fp.position = Vector2.from_xy(from_mm(nx), from_mm(ny))
        if r == conn_ref and rotate_connector_deg:
            new_rot = (_fp_rot(fp) + rotate_connector_deg) % 360.0
            fp.orientation = Angle.from_degrees(new_rot)
        moved_fps.append(fp)
    pboard.update_items(moved_fps)
    try:
        if pboard.get_zones():
            pboard.refill_zones()
    except Exception:
        pass

    shutil.copy2(pert_pcb, work_pcb)
    drc_pert = run_drc_metrics(pert_pcb)

    render_board_and_zoom(
        pert_pcb,
        trial_dir / "02_perturbed_full.png",
        trial_dir / "02_perturbed_zoom.png",
        crop_mm,
        edge_bb,
        title=f"{name} — Perturbed Off-Board ({len(cluster_refs)} parts, {drc_pert['unrouted']} airwires)",
    )

    manifest = {
        "board": name,
        "source_pcb": str(src_pcb),
        "trial_dir": str(trial_dir),
        "edge_bbox_mm": [round(v, 3) for v in edge_bb],
        "crop_mm": [round(v, 3) for v in crop_mm],
        "connector_ref": conn_ref,
        "connector_edge": edge,
        "connector_value": sub["connector_value"],
        "connector_perturbed_rot_offset_deg": rotate_connector_deg,
        "support_refs": sub["support_refs"],
        "cluster_refs": cluster_refs,
        "signal_nets": sub["signal_nets"],
        "human_parts": human_parts,
        "baseline_drc": {
            "errors": drc_clean["errors"],
            "warnings": drc_clean["warnings"],
            "unrouted": drc_clean["unrouted"],
        },
        "perturbed_drc": {
            "errors": drc_pert["errors"],
            "warnings": drc_pert["warnings"],
            "unrouted": drc_pert["unrouted"],
            "unrouted_nets": drc_pert["unrouted_nets"],
        },
    }
    (trial_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"  [OK] {name}: conn={conn_ref} ({sub['connector_value']}) on {edge} edge, "
        f"support={sub['support_refs']}, signal_nets={len(sub['signal_nets'])}, "
        f"pert_unrouted={drc_pert['unrouted']}"
    )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_ROOT))
    ap.add_argument("--count", type=int, default=5)
    args = ap.parse_args()

    out_root = Path(args.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    manifests: list[dict[str, Any]] = []
    # Always include HydroPCB first
    if HYDRO_PCB.exists():
        m = _prepare_one("HydroPCB", HYDRO_PCB, out_root, rotate_connector_deg=90.0)
        if m:
            manifests.append(m)

    for cname in CANDIDATE_NAMES:
        if len(manifests) >= args.count:
            break
        src = CORPUS_DIR / f"{cname}.kicad_pcb"
        if not src.exists():
            continue
        m = _prepare_one(cname, src, out_root, rotate_connector_deg=90.0)
        if m:
            manifests.append(m)

    (out_root / "suite_manifest.json").write_text(json.dumps(manifests, indent=2), encoding="utf-8")
    print(f"\nPrepared {len(manifests)} Task C boards in {out_root}")


if __name__ == "__main__":
    main()
