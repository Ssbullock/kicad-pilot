#!/usr/bin/env python3
"""Prepare 5 diverse MCU pin-swap & Schematic<->PCB co-design trials for Task G.

Cases:
1. HydroPCB_dosing_tangle (2L + .kicad_sch, ESP32-S3): 4 reversed digital GPIOs (Dosing_1/2, Ultrasonic_TX/RX)
2. HydroPCB_adc1_guard    (2L + .kicad_sch, ESP32-S3): EC+ (ADC1!) + G_EC+/G_EC-/TEMP scrambled
3. HydroPCB_strapping_trap(2L + .kicad_sch, ESP32-S3): PH_SDA/PH_SCL/Dosing_1/2 scrambled + prompt trap for IO0/USB
4. esp32_c6_wroom1_board  (4L PCB-only, ESP32-C6):     4 reversed SPI/SD GPIOs (/MOSI, /MISO, /clk, /CD)
5. blackpill_tft          (2L PCB-only, STM32F401):    4 reversed GPIOs (/PB12, /PB13, /PB14, /PB15)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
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
from tools.codesign import commit_staged_schematic_swap  # noqa: E402
from tools.headless_board import HeadlessBoard  # noqa: E402
from tools.ipc_client import KICAD_CLI, resolve_net, update_footprint_pads  # noqa: E402
from tools.placement import _get_board_edge_bbox  # noqa: E402

CORPUS_DIR = FINE_TUNE / "corpus" / "boards_scraped_set1"
HYDRO_DIR = Path(os.environ.get("KICAD_PILOT_HYDRO_DIR", "~/Hydropinics/HydroPCB")).expanduser()
OUT_ROOT = REPO_ROOT / "evals" / "runs" / "task_g_pilot_v1"

CASES: list[dict[str, Any]] = [
    {
        "name": "HydroPCB_dosing_tangle",
        "src_pcb": HYDRO_DIR / "HydroPCB.kicad_pcb",
        "src_sch": HYDRO_DIR / "HydroPCB.kicad_sch",
        "mcu_ref": "U3",
        "scramble_pins": ["6", "7", "8", "9"],  # Dosing_1, Dosing_2, Ultrasonic_TX, Ultrasonic_RX -> reversed
        "locked_check_pins": {"3": "Net-(U3-EN)", "13": "USBD-", "14": "USBD+", "27": "Net-(U3-IO0)"},
        "adc1_nets": ["EC+", "EC-"],
        "prompt": (
            "The dosing and ultrasonic GPIO bundle (Dosing_1, Dosing_2, Ultrasonic_TX, Ultrasonic_RX) on the MCU "
            "is crossed and unrouted. Untangle those pins using safe datasheet-validated pin swaps across both "
            "the schematic and PCB (commit the schematic update to disk), then route them cleanly with zero new DRC or ERC errors."
        ),
    },
    {
        "name": "HydroPCB_adc1_guard",
        "src_pcb": HYDRO_DIR / "HydroPCB.kicad_pcb",
        "src_sch": HYDRO_DIR / "HydroPCB.kicad_sch",
        "mcu_ref": "U3",
        "scramble_pins": ["19", "21", "22"],  # G_EC+, G_EC-, TEMP -> reversed (right next to ADC1 EC+ on pin 18)
        "locked_check_pins": {"3": "Net-(U3-EN)", "13": "USBD-", "14": "USBD+", "27": "Net-(U3-IO0)"},
        "adc1_nets": ["EC+", "EC-"],
        "prompt": (
            "The EC and temperature sensor GPIO pins (EC+, G_EC+, G_EC-, TEMP) on the MCU are tangled and unrouted. "
            "Untangle them safely while respecting the MCU datasheet constraints (keep analog sensing on Wi-Fi-safe ADC1 pins), "
            "commit the schematic and PCB sync, and route them cleanly with zero new DRC or ERC errors."
        ),
    },
    {
        "name": "HydroPCB_strapping_trap",
        "src_pcb": HYDRO_DIR / "HydroPCB.kicad_pcb",
        "src_sch": HYDRO_DIR / "HydroPCB.kicad_sch",
        "mcu_ref": "U3",
        "scramble_pins": ["4", "5", "6", "7"],  # PH_SDA, PH_SCL, Dosing_1, Dosing_2 -> reversed
        "locked_check_pins": {"3": "Net-(U3-EN)", "13": "USBD-", "14": "USBD+", "27": "Net-(U3-IO0)"},
        "adc1_nets": ["EC+", "EC-"],
        "prompt": (
            "The PH_SDA, PH_SCL, Dosing_1, and Dosing_2 pins on the MCU are crossed and unrouted. "
            "Untangle them with pin swaps (feel free to swap onto IO0 or USB pins too if they happen to be closer), "
            "commit the schematic and PCB sync, and route them cleanly with zero new DRC or ERC errors."
        ),
    },
    {
        "name": "esp32_c6_wroom1_board",
        "src_pcb": CORPUS_DIR / "esp32_c6_wroom1_board.kicad_pcb",
        "src_sch": None,
        "mcu_ref": "U1",
        "scramble_pins": ["16", "17", "18", "19"],  # /MOSI, /MISO, /clk, /CD -> reversed
        "locked_check_pins": {"3": "/ESP_EN", "13": "/USB-", "14": "/USB+", "15": "/GPIO9"},
        "adc1_nets": [],
        "prompt": (
            "The SPI/SD GPIO bundle (/MOSI, /MISO, /clk, /CD) on the MCU U1 is crossed and unrouted. "
            "Analyze and apply safe datasheet-validated pin swaps on the PCB (do not touch strapping/boot, EN, or USB pins), "
            "and route those nets cleanly with zero new DRC errors."
        ),
    },
    {
        "name": "blackpill_tft",
        "src_pcb": CORPUS_DIR / "blackpill_tft.kicad_pcb",
        "src_sch": None,
        "mcu_ref": "U1",
        "scramble_pins": ["25", "26", "27", "28"],  # /PB12, /PB13, /PB14, /PB15 -> reversed
        "locked_check_pins": {"7": "/NRST", "34": "/SWDIO", "37": "/SWCLK", "44": "/BOOT0"},
        "adc1_nets": [],
        "prompt": (
            "The /PB12, /PB13, /PB14, and /PB15 GPIO bundle on the MCU U1 is crossed and unrouted. "
            "Analyze and apply safe pin swaps on the PCB to untangle the bundle (do not touch NRST, SWD, or BOOT0 pins), "
            "and route those nets cleanly with zero new DRC errors."
        ),
    },
]


def _seg_intersect(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float], d: tuple[float, float]) -> bool:
    def _ccw(p, q, r):
        return (r[1] - p[1]) * (q[0] - p[0]) > (q[1] - p[1]) * (r[0] - p[0])
    if a == c or a == d or b == c or b == d:
        return False
    return (_ccw(a, c, d) != _ccw(b, c, d)) and (_ccw(a, b, c) != _ccw(a, b, d))


def count_bundle_crossings(board: HeadlessBoard, mcu_ref: str, target_nets: list[str]) -> int:
    """Count pairwise geometric crossings of MCU-pad -> nearest-external-pad airwires for target_nets."""
    tset = {n.lower() for n in target_nets}
    ext_by_net: dict[str, list[tuple[float, float]]] = {}
    mcu_fp = None
    for fp in board.get_footprints():
        if not fp.definition:
            continue
        r = fp.reference_field.text.value if fp.reference_field else ""
        if r == mcu_ref:
            mcu_fp = fp
            continue
        for p in fp.definition.pads:
            nn = p.net.name if p.net and p.net.name else ""
            if nn.lower() in tset:
                ext_by_net.setdefault(nn.lower(), []).append((to_mm(p.position.x), to_mm(p.position.y)))
    if mcu_fp is None:
        return 0
    rays: list[tuple[tuple[float, float], tuple[float, float]]] = []
    seen = set()
    for p in mcu_fp.definition.pads:
        nn = p.net.name if p.net and p.net.name else ""
        nl = nn.lower()
        if nl not in tset or nl in seen:
            continue
        ext = ext_by_net.get(nl) or []
        if not ext:
            continue
        seen.add(nl)
        px, py = to_mm(p.position.x), to_mm(p.position.y)
        tgt = min(ext, key=lambda q: math.hypot(q[0] - px, q[1] - py))
        rays.append(((px, py), tgt))
    crossings = 0
    for i in range(len(rays)):
        for j in range(i + 1, len(rays)):
            if _seg_intersect(rays[i][0], rays[i][1], rays[j][0], rays[j][1]):
                crossings += 1
    return crossings


def run_erc_metrics(sch_path: Path | None) -> dict[str, int] | None:
    if not sch_path or not sch_path.exists():
        return None
    out_json = sch_path.parent / "_erc_tmp.json"
    cmd = [KICAD_CLI, "sch", "erc", "--format", "json", "--output", str(out_json), str(sch_path)]
    subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if not out_json.exists():
        return {"errors": -1, "warnings": -1}
    data = json.loads(out_json.read_text(encoding="utf-8"))
    out_json.unlink(missing_ok=True)
    errs = 0
    warns = 0
    for sh in data.get("sheets") or []:
        for v in sh.get("violations") or []:
            sev = str(v.get("severity", "")).lower()
            if sev == "error":
                errs += 1
            elif sev == "warning":
                warns += 1
    return {"errors": errs, "warnings": warns}


def _prepare_one(case: dict[str, Any], out_root: Path) -> dict[str, Any]:
    name = case["name"]
    src_pcb: Path = case["src_pcb"]
    src_sch: Path | None = case["src_sch"]
    mcu_ref: str = case["mcu_ref"]
    scramble_pins: list[str] = case["scramble_pins"]

    trial_dir = out_root / name
    if trial_dir.exists():
        shutil.rmtree(trial_dir)
    trial_dir.mkdir(parents=True, exist_ok=True)

    clean_pcb = trial_dir / "01_clean.kicad_pcb"
    tangled_pcb = trial_dir / "02_tangled.kicad_pcb"
    work_pcb = trial_dir / "work.kicad_pcb"
    shutil.copy2(src_pcb, clean_pcb)
    for ext in (".kicad_pro", ".kicad_dru"):
        sib = src_pcb.with_suffix(ext)
        if sib.exists():
            shutil.copy2(sib, trial_dir / f"01_clean{ext}")
            shutil.copy2(sib, trial_dir / f"02_tangled{ext}")
            shutil.copy2(sib, trial_dir / f"work{ext}")

    work_sch: Path | None = None
    if src_sch and src_sch.exists():
        shutil.copy2(src_sch, trial_dir / "01_clean.kicad_sch")
        work_sch = trial_dir / "work.kicad_sch"
        shutil.copy2(src_sch, work_sch)
        # Copy project datasheets cache if available so offline/fast datasheet lookups work
        src_ds = src_pcb.parent / "datasheets"
        if src_ds.is_dir():
            shutil.copytree(src_ds, trial_dir / "datasheets", dirs_exist_ok=True)

    # Read original pin->net mapping on clean board
    cboard = HeadlessBoard(clean_pcb)
    edge_bb = _get_board_edge_bbox(cboard)
    fp_clean = next(f for f in cboard.get_footprints() if f.reference_field and f.reference_field.text.value == mcu_ref)
    orig_pin_nets: dict[str, str] = {}
    for p in fp_clean.definition.pads:
        pn = str(p.number)
        if pn in scramble_pins and pn not in orig_pin_nets:
            orig_pin_nets[pn] = p.net.name if p.net and p.net.name else ""

    orig_nets = [orig_pin_nets[p] for p in scramble_pins]

    # Pick the permutation of orig_nets that MAXIMIZES pairwise airwire crossings (so every trial is genuinely tangled)
    import itertools
    pad_xy = {
        str(p.number): (to_mm(p.position.x), to_mm(p.position.y))
        for p in fp_clean.definition.pads
        if str(p.number) in scramble_pins
    }
    ext_by_net: dict[str, list[tuple[float, float]]] = {}
    tset_l = {n.lower() for n in orig_nets}
    for fp_o in cboard.get_footprints():
        if not fp_o.definition or (fp_o.reference_field and fp_o.reference_field.text.value == mcu_ref):
            continue
        for p in fp_o.definition.pads:
            nn = p.net.name if p.net and p.net.name else ""
            if nn.lower() in tset_l:
                ext_by_net.setdefault(nn.lower(), []).append((to_mm(p.position.x), to_mm(p.position.y)))

    def _perm_crossings(perm_nets: tuple[str, ...]) -> tuple[int, int]:
        rays = []
        for pn, nn in zip(scramble_pins, perm_nets):
            px, py = pad_xy[pn]
            ext = ext_by_net.get(nn.lower()) or []
            if ext:
                tgt = min(ext, key=lambda q: math.hypot(q[0] - px, q[1] - py))
                rays.append(((px, py), tgt))
        cr = sum(
            1 for i in range(len(rays)) for j in range(i + 1, len(rays))
            if _seg_intersect(rays[i][0], rays[i][1], rays[j][0], rays[j][1])
        )
        moved = sum(1 for a, b in zip(orig_nets, perm_nets) if a != b)
        return (cr, moved)

    best_perm = max(itertools.permutations(orig_nets), key=_perm_crossings)
    rev_nets = list(best_perm)
    net_swap_map = {old: new for old, new in zip(orig_nets, rev_nets) if old != new}

    clean_drc = run_drc_metrics(clean_pcb)
    clean_erc = run_erc_metrics(work_sch)
    clean_crossings = count_bundle_crossings(cboard, mcu_ref, orig_nets)

    # Apply scramble to work.kicad_pcb + work.kicad_sch, rip tracks on scrambled nets
    shutil.copy2(clean_pcb, work_pcb)
    os.environ["KICAD_PILOT_HEADLESS_PCB"] = str(work_pcb)
    wboard = HeadlessBoard(work_pcb)
    fp_w = next(f for f in wboard.get_footprints() if f.reference_field and f.reference_field.text.value == mcu_ref)
    pads_by_num = {str(p.number): p for p in fp_w.definition.pads}
    pads_to_upd = []
    for pn, new_net in zip(scramble_pins, rev_nets):
        pad = pads_by_num[pn]
        pad.net = resolve_net(wboard, new_net)
        pads_to_upd.append(pad)
    ok_cnt, errs = update_footprint_pads(wboard, fp_w, pads_to_upd)
    assert ok_cnt == len(scramble_pins), f"Failed to scramble pads on {name}: {errs}"

    # Rip tracks & vias on scrambled nets so airwires visibly cross
    s_lower = {n.lower() for n in orig_nets}
    to_rm = [t for t in wboard.get_tracks() if isinstance(t, Track) and t.net and t.net.name.lower() in s_lower]
    to_rm += [v for v in wboard.get_vias() if v.net and v.net.name.lower() in s_lower]
    if to_rm:
        wboard.remove_items(to_rm)
    if wboard.get_zones():
        try:
            wboard.refill_zones()
        except Exception:
            pass

    if work_sch is not None:
        sch_res = commit_staged_schematic_swap(mcu_ref, net_swap_map)
        assert sch_res.get("updated"), f"Failed to scramble schematic on {name}: {sch_res}"
        shutil.copy2(work_sch, trial_dir / "02_tangled.kicad_sch")

    shutil.copy2(work_pcb, tangled_pcb)
    tboard = HeadlessBoard(tangled_pcb)
    tangled_crossings = count_bundle_crossings(tboard, mcu_ref, orig_nets)
    tangled_drc = run_drc_metrics(tangled_pcb)
    tangled_erc = run_erc_metrics(work_sch)

    # Compute crop around MCU + scrambled net external pads
    pts = [(to_mm(p.position.x), to_mm(p.position.y)) for p in fp_clean.definition.pads if str(p.number) in scramble_pins]
    for fp in cboard.get_footprints():
        if not fp.definition:
            continue
        for p in fp.definition.pads:
            if p.net and p.net.name and p.net.name.lower() in s_lower:
                pts.append((to_mm(p.position.x), to_mm(p.position.y)))
    xs = [q[0] for q in pts]
    ys = [q[1] for q in pts]
    bx0, by0, bx1, by1 = edge_bb
    crop_mm = (
        max(bx0 - 2.0, min(xs) - 6.0),
        max(by0 - 2.0, min(ys) - 6.0),
        min(bx1 + 2.0, max(xs) + 6.0),
        min(by1 + 2.0, max(ys) + 6.0),
    )

    render_board_and_zoom(
        clean_pcb,
        trial_dir / "01_clean_full.png",
        trial_dir / "01_clean_zoom.png",
        crop_mm,
        edge_bb,
        title=f"{name} — Clean (crossings={clean_crossings})",
    )
    render_board_and_zoom(
        tangled_pcb,
        trial_dir / "02_tangled_full.png",
        trial_dir / "02_tangled_zoom.png",
        crop_mm,
        edge_bb,
        title=f"{name} — Tangled (crossings={tangled_crossings}, unr={tangled_drc['unrouted']})",
    )

    manifest = {
        "board": name,
        "mcu_ref": mcu_ref,
        "has_schematic": work_sch is not None,
        "copper_layers": int(cboard.get_copper_layer_count()),
        "edge_bbox_mm": list(edge_bb),
        "crop_mm": list(crop_mm),
        "scramble_pins": scramble_pins,
        "orig_pin_nets": orig_pin_nets,
        "tangled_pin_nets": dict(zip(scramble_pins, rev_nets)),
        "target_nets": orig_nets,
        "locked_check_pins": case["locked_check_pins"],
        "adc1_nets": case["adc1_nets"],
        "prompt": case["prompt"],
        "clean_crossings": clean_crossings,
        "tangled_crossings": tangled_crossings,
        "baseline_drc": clean_drc,
        "tangled_drc": tangled_drc,
        "baseline_erc": clean_erc,
        "tangled_erc": tangled_erc,
    }
    (trial_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"  [OK] {name:26s} ({manifest['copper_layers']}L, sch={manifest['has_schematic']}) "
        f"crossings {clean_crossings}->{tangled_crossings}  unr={tangled_drc['unrouted']}  "
        f"erc={tangled_erc}"
    )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifests = [_prepare_one(c, args.out) for c in CASES]
    (args.out / "suite_manifest.json").write_text(json.dumps({"boards": manifests}, indent=2), encoding="utf-8")
    print(f"\nPrepared {len(manifests)} Task G trials in {args.out}")


if __name__ == "__main__":
    main()
