#!/usr/bin/env python3
"""Prepare 5 diverse boards for Task E: Blocked-Route Reasoning, Shove & Escape-Stubs.

For each clean board:
1. Finds a routed non-power signal net T with at least one SMD pad surrounded by nearby copper.
2. Rips T's tracks & vias cleanly (no stale stubs).
3. Drops 2-3 DRC-legal blocking GND vias (0.6/0.3 mm) right in front of T's primary SMD pad
   along its direct ratsnest vector (verified 0 new DRC errors!) so naive routing is genuinely
   pinched/blocked and requires `diagnose_unrouted_net` + escape stub, blocker shove, or via clearing.
4. Saves 01_clean.kicad_pcb, 02_blocked.kicad_pcb, work.kicad_pcb, manifest.json, and renders.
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

from kipy.board_types import Track, Via  # noqa: E402
from kipy.geometry import Vector2  # noqa: E402
from kipy.proto.board.board_types_pb2 import PadType as _PbPadType, ViaType  # noqa: E402
from kipy.util.units import from_mm, to_mm  # noqa: E402

from evals.prepare_task_a import render_board_and_zoom, run_drc_metrics  # noqa: E402
from tools.autoroute import _pt_seg_dist  # noqa: E402
from tools.headless_board import HeadlessBoard  # noqa: E402
from tools.ipc_client import normalize_net_name, resolve_net  # noqa: E402
from tools.placement import _get_board_edge_bbox  # noqa: E402
from tools.routing_and_rules import pt_to_obb_dist  # noqa: E402

CORPUS_DIR = FINE_TUNE / "corpus" / "boards_scraped_set1"
HYDRO_PCB = Path(os.environ.get("KICAD_PILOT_HYDRO_DIR", "~/Hydropinics/HydroPCB")).expanduser() / "HydroPCB.kicad_pcb"
OUT_ROOT = REPO_ROOT / "evals" / "runs" / "task_e_pilot_v1"

_PWR_RE = re.compile(
    r"^(\+?3\.?3v|\+?5v|\+?12v|\+?24v|vcc|vdd|vbat|vbus|vin|vout|gnd.*|agnd|dgnd|pgnd|vss|unconnected-.*)$",
    re.IGNORECASE,
)

CANDIDATES = [
    ("HydroPCB", HYDRO_PCB),
    ("10x_esc_v1", CORPUS_DIR / "10x_esc_v1.kicad_pcb"),
    ("411_1", CORPUS_DIR / "411_1.kicad_pcb"),
    ("canbob_mage_canbob_003", CORPUS_DIR / "canbob_mage_canbob_003.kicad_pcb"),
    ("blackpill_tft", CORPUS_DIR / "blackpill_tft.kicad_pcb"),
    ("avaja", CORPUS_DIR / "avaja.kicad_pcb"),
    ("breakout_board", CORPUS_DIR / "breakout_board.kicad_pcb"),
    ("bench_psu_monitor", CORPUS_DIR / "bench_psu_monitor.kicad_pcb"),
    ("closed_loop_driver", CORPUS_DIR / "closed_loop_driver.kicad_pcb"),
]


def _pick_target_net_and_blockers(board: HeadlessBoard, edge_bb: tuple[float, float, float, float]) -> dict[str, Any] | None:
    bx0, by0, bx1, by1 = edge_bb
    gnd_net = resolve_net(board, "GND")
    if gnd_net is None:
        return None
    gnd_norm = normalize_net_name(gnd_net.name)

    # Map nets -> pads (with SMD flag)
    net_pads: dict[str, list[dict[str, Any]]] = {}
    all_pads: list[tuple[str, float, float, float, float, float, float]] = []
    for fp in board.get_footprints():
        if not fp.definition:
            continue
        fref = fp.reference_field.text.value if fp.reference_field else ""
        fp_deg = float(fp.orientation.degrees) if hasattr(fp.orientation, "degrees") else float(fp.orientation)
        for p in fp.definition.pads:
            pn = p.net.name if p.net and p.net.name else ""
            px, py = to_mm(p.position.x), to_mm(p.position.y)
            ptype = getattr(getattr(p, "_proto", None), "type", None)
            is_smd = ptype not in (_PbPadType.PT_PTH, _PbPadType.PT_NPTH)
            try:
                sz = p.padstack.copper_layers[0].size
                hx, hy = to_mm(sz.x) * 0.5, to_mm(sz.y) * 0.5
            except Exception:
                hx, hy = 0.4, 0.4
            dr = 0.0
            try:
                dsz = p.padstack.drill.diameter
                dr = max(to_mm(dsz.x), to_mm(dsz.y)) * 0.5
            except Exception:
                pass
            p_ori = getattr(p, "orientation", None)
            p_deg = float(p_ori.degrees) if (p_ori is not None and hasattr(p_ori, "degrees")) else fp_deg
            all_pads.append((normalize_net_name(pn), px, py, max(hx, dr), max(hy, dr), dr, p_deg))
            if pn and not _PWR_RE.match(pn):
                net_pads.setdefault(pn, []).append({
                    "ref": fref,
                    "pad": str(p.number),
                    "x": px,
                    "y": py,
                    "is_smd": is_smd,
                    "hx": hx,
                    "hy": hy,
                })

    all_tracks = [tr for tr in board.get_tracks() if isinstance(tr, Track) and tr.net and tr.net.name]
    all_vias = [v for v in board.get_vias() if v.net and v.net.name]

    # Pick a 2-3 pad signal net with span 8..45 mm where we can place 2-3 DRC-legal blocking GND vias
    # directly across the primary SMD pad's ratsnest exit cone!
    best = None
    for net_name, pads in sorted(net_pads.items()):
        if not (2 <= len(pads) <= 3):
            continue
        smd_pads = [p for p in pads if p["is_smd"]]
        if not smd_pads:
            continue
        # Must currently have routed tracks
        net_tracks = [tr for tr in all_tracks if tr.net.name == net_name]
        if len(net_tracks) < 2:
            continue

        p0 = smd_pads[0]
        others = [p for p in pads if p is not p0]
        p1 = min(others, key=lambda o: math.hypot(o["x"] - p0["x"], o["y"] - p0["y"]))
        span = math.hypot(p1["x"] - p0["x"], p1["y"] - p0["y"])
        if not (7.0 <= span <= 48.0):
            continue

        # Direction vector from p0 toward p1
        ux = (p1["x"] - p0["x"]) / span
        uy = (p1["y"] - p0["y"]) / span
        nx, ny = -uy, ux  # perpendicular

        # Try placing 2-3 legal GND blocker vias at ~1.05..1.35 mm ahead of p0 along (ux, uy) fanning left/center/right
        v_rad = 0.30
        v_drill = 0.15
        other_tracks = [tr for tr in all_tracks if tr.net.name != net_name]
        other_vias = [v for v in all_vias if v.net.name != net_name]

        def _blocker_via_legal(vx: float, vy: float, placed: list[tuple[float, float]]) -> bool:
            if not (bx0 + 1.2 <= vx <= bx1 - 1.2 and by0 + 1.2 <= vy <= by1 - 1.2):
                return False
            for ox, oy in placed:
                if math.hypot(vx - ox, vy - oy) < 0.85:
                    return False
            for pn, opx, opy, ohx, ohy, odr, odeg in all_pads:
                if odr > 0.05 and math.hypot(vx - opx, vy - opy) < (odr + v_drill + 0.35):
                    return False
                if pt_to_obb_dist(vx, vy, opx, opy, ohx, ohy, odeg) < (v_rad + 0.28):
                    return False
            for tr in other_tracks:
                if normalize_net_name(tr.net.name) == gnd_norm:
                    continue
                if _pt_seg_dist(vx, vy, to_mm(tr.start.x), to_mm(tr.start.y), to_mm(tr.end.x), to_mm(tr.end.y)) < (
                    to_mm(tr.width) * 0.5 + v_rad + 0.28
                ):
                    return False
            for ov in other_vias:
                if math.hypot(vx - to_mm(ov.position.x), vy - to_mm(ov.position.y)) < (
                    to_mm(ov.diameter) * 0.5 + v_rad + 0.28
                ):
                    return False
            return True

        blocker_pts: list[tuple[float, float]] = []
        # Fan of 3 blocker vias across the direct exit cone of p0
        for fwd, lat in ((1.15, 0.0), (1.15, 0.95), (1.15, -0.95), (1.45, 0.0), (1.45, 1.0), (1.45, -1.0)):
            vx = round(p0["x"] + ux * fwd + nx * lat, 3)
            vy = round(p0["y"] + uy * fwd + ny * lat, 3)
            if _blocker_via_legal(vx, vy, blocker_pts):
                blocker_pts.append((vx, vy))
                if len(blocker_pts) >= 3:
                    break

        if len(blocker_pts) < 2:
            continue

        # Prefer nets with nearby foreign signal tracks (denser corridors)
        nearby_foreign = len({
            tr.net.name
            for tr in other_tracks
            if not _PWR_RE.match(tr.net.name)
            and _pt_seg_dist(p0["x"], p0["y"], to_mm(tr.start.x), to_mm(tr.start.y), to_mm(tr.end.x), to_mm(tr.end.y)) <= 4.0
        })
        score = len(blocker_pts) * 3.0 + nearby_foreign * 2.0 + (1.0 if 10.0 <= span <= 30.0 else 0.0)
        cand = {
            "target_net": net_name,
            "blocked_pad": f"{p0['ref']}.{p0['pad']}",
            "blocked_pad_xy": [round(p0["x"], 3), round(p0["y"], 3)],
            "other_pad": f"{p1['ref']}.{p1['pad']}",
            "other_pad_xy": [round(p1["x"], 3), round(p1["y"], 3)],
            "span_mm": round(span, 2),
            "blocker_via_positions": [[x, y] for x, y in blocker_pts],
            "nearby_foreign_nets": nearby_foreign,
        }
        if best is None or score > best[0]:
            best = (score, cand)

    return best[1] if best else None


def _prepare_one(name: str, src_pcb: Path, out_root: Path) -> dict[str, Any] | None:
    trial_dir = out_root / name
    trial_dir.mkdir(parents=True, exist_ok=True)
    clean_pcb = trial_dir / "01_clean.kicad_pcb"
    blocked_pcb = trial_dir / "02_blocked.kicad_pcb"
    work_pcb = trial_dir / "work.kicad_pcb"
    shutil.copy2(src_pcb, clean_pcb)
    for ext in (".kicad_pro", ".kicad_dru"):
        sib = src_pcb.with_suffix(ext)
        if sib.exists():
            shutil.copy2(sib, trial_dir / f"01_clean{ext}")
            shutil.copy2(sib, trial_dir / f"02_blocked{ext}")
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

    sel = _pick_target_net_and_blockers(board, edge_bb)
    if sel is None:
        shutil.rmtree(trial_dir, ignore_errors=True)
        print(f"  [skip] {name}: no suitable blocked-route target net found")
        return None

    # Create perturbed board: rip target_net tracks/vias and drop DRC-legal GND blocker vias
    shutil.copy2(clean_pcb, blocked_pcb)
    pboard = HeadlessBoard(blocked_pcb)
    tnet = sel["target_net"]
    to_rm = [tr for tr in pboard.get_tracks() if tr.net and tr.net.name == tnet]
    to_rm += [v for v in pboard.get_vias() if v.net and v.net.name == tnet]
    if to_rm:
        pboard.remove_items(to_rm)

    gnd_net = resolve_net(pboard, "GND")
    new_vias = []
    for vx, vy in sel["blocker_via_positions"]:
        v = Via()
        v.type = ViaType.VT_THROUGH
        v.position = Vector2.from_xy_mm(vx, vy)
        v.diameter = from_mm(0.6)
        v.drill_diameter = from_mm(0.3)
        v.net = gnd_net
        new_vias.append(v)
    pboard.create_items(new_vias)
    try:
        if pboard.get_zones():
            pboard.refill_zones()
    except Exception:
        pass

    drc_blocked = run_drc_metrics(blocked_pcb)
    if drc_blocked["unrouted"] == 0 or drc_blocked["errors"] > drc_clean["errors"]:
        shutil.rmtree(trial_dir, ignore_errors=True)
        print(
            f"  [skip] {name}: blocked board invalid (unr={drc_blocked['unrouted']}, "
            f"err={drc_blocked['errors']} vs clean={drc_clean['errors']})"
        )
        return None

    shutil.copy2(blocked_pcb, work_pcb)

    bx0, by0, bx1, by1 = edge_bb
    px0, py0 = sel["blocked_pad_xy"]
    px1, py1 = sel["other_pad_xy"]
    crop_mm = (
        max(bx0 - 2.0, min(px0, px1) - 8.0),
        max(by0 - 2.0, min(py0, py1) - 8.0),
        min(bx1 + 2.0, max(px0, px1) + 8.0),
        min(by1 + 2.0, max(py0, py1) + 8.0),
    )

    render_board_and_zoom(
        blocked_pcb,
        trial_dir / "02_blocked_full.png",
        trial_dir / "02_blocked_zoom.png",
        crop_mm,
        edge_bb,
        title=f"{name} — Blocked Net {tnet} ({len(sel['blocker_via_positions'])} blocker vias)",
    )

    manifest = {
        "board": name,
        "copper_layers": int(board.get_copper_layer_count()),
        "source_pcb": str(src_pcb),
        "trial_dir": str(trial_dir),
        "edge_bbox_mm": [round(v, 3) for v in edge_bb],
        "crop_mm": [round(v, 3) for v in crop_mm],
        **sel,
        "baseline_drc": {
            "errors": drc_clean["errors"],
            "warnings": drc_clean["warnings"],
            "unrouted": drc_clean["unrouted"],
        },
        "blocked_drc": {
            "errors": drc_blocked["errors"],
            "warnings": drc_blocked["warnings"],
            "unrouted": drc_blocked["unrouted"],
            "unrouted_nets": drc_blocked["unrouted_nets"],
        },
    }
    (trial_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"  [OK] {name} ({manifest['copper_layers']}L): net={tnet} ({sel['blocked_pad']}->{sel['other_pad']}, "
        f"span={sel['span_mm']}mm, {len(sel['blocker_via_positions'])} blockers, unr={drc_blocked['unrouted']})"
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
    print(f"\nPrepared {len(manifests)} Task E boards in {out_root}")


if __name__ == "__main__":
    main()
