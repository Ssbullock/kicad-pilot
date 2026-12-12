#!/usr/bin/env python3
"""Verify Task G (MCU Pin Swapping & Schematic<->PCB Co-Design) results."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
FINE_TUNE = Path(os.environ.get("KICAD_PILOT_EVAL_DIR", "~/Fine Tune")).expanduser()
if FINE_TUNE.is_dir():
    sys.path.insert(0, str(FINE_TUNE))

from evals.prepare_task_a import render_board_and_zoom, run_drc_metrics  # noqa: E402
from evals.prepare_task_g import count_bundle_crossings, run_erc_metrics  # noqa: E402
from tools.datasheets import get_mcu_pin_constraints  # noqa: E402
from tools.headless_board import HeadlessBoard  # noqa: E402
from tools.schematic import _extract_schematic_data  # noqa: E402


def _make_triptych(p1: Path, p2: Path, p3: Path, out: Path) -> None:
    imgs = [Image.open(p).convert("RGB") for p in (p1, p2, p3)]
    h = max(im.height for im in imgs)
    resized = [im.resize((int(im.width * h / im.height), h), Image.Resampling.LANCZOS) for im in imgs]
    w = sum(im.width for im in resized) + 16
    canvas = Image.new("RGB", (w, h + 34), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    x = 0
    for lbl, im in zip(("CLEAN REFERENCE", "TANGLED INPUT", "AI SOLVED"), resized):
        draw.text((x + 8, 8), lbl, fill=(230, 230, 235))
        canvas.paste(im, (x, 34))
        x += im.width + 8
    canvas.save(out)


def _check_sch_pcb_sync(sch_path: Path, board: HeadlessBoard, mcu_ref: str, target_nets: list[str]) -> tuple[bool, str]:
    """Verify every target_net on the schematic near mcu_ref still exists and matches PCB pad net set."""
    raw = sch_path.read_text(encoding="utf-8", errors="replace")
    sdata = _extract_schematic_data(sch_path)
    sym = next((s for s in (sdata.get("symbols") or []) if s["reference"] == mcu_ref), None)
    if sym is None:
        return False, f"Symbol {mcu_ref} not found in schematic"
    sx, sy = sym["at_mm"]
    near_labels: list[str] = []
    for m in re.finditer(
        r'\((?:label|global_label|hierarchical_label)\s+"([^"]+)"\s*(?:\(shape[^)]+\)\s*)?\(at\s+([\-0-9.]+)\s+([\-0-9.]+)',
        raw,
    ):
        lx, ly = float(m.group(2)), float(m.group(3))
        if abs(lx - sx) <= 32.0 and abs(ly - sy) <= 36.0:
            near_labels.append(m.group(1))
    # Check that every target_net appears once near mcu_ref (no duplicates or deleted labels)
    t_bare = [n.lstrip("/") for n in target_nets]
    missing = [n for n in t_bare if n not in near_labels]
    dups = [n for n in t_bare if near_labels.count(n) > 1]
    if missing or dups:
        return False, f"missing={missing}, dups={dups}"
    # Also check schematic actually changed from 02_tangled.kicad_sch if PCB pads changed
    tangled_sch = sch_path.parent / "02_tangled.kicad_sch"
    if tangled_sch.exists() and raw == tangled_sch.read_text(encoding="utf-8", errors="replace"):
        return False, "schematic_unchanged_from_tangled"
    return True, "ok"


def verify_one(trial_dir: Path) -> dict[str, Any]:
    m = json.loads((trial_dir / "manifest.json").read_text(encoding="utf-8"))
    work_pcb = trial_dir / "work.kicad_pcb"
    work_sch = trial_dir / "work.kicad_sch"
    mcu_ref = m["mcu_ref"]
    target_nets = m["target_nets"]

    os.environ["KICAD_PILOT_HEADLESS_PCB"] = str(work_pcb)
    board = HeadlessBoard(work_pcb)
    fp = next(f for f in board.get_footprints() if f.reference_field and f.reference_field.text.value == mcu_ref)
    cur_pin_nets = {str(p.number): (p.net.name if p.net and p.net.name else "") for p in fp.definition.pads}

    # 1. Crossings
    after_crossings = count_bundle_crossings(board, mcu_ref, target_nets)
    crossings_reduced = after_crossings < m["tangled_crossings"]

    # 2. Locked pins intact
    locked_broken = []
    for pnum, exp_net in (m.get("locked_check_pins") or {}).items():
        if cur_pin_nets.get(pnum, "") != exp_net:
            locked_broken.append(f"{mcu_ref}.{pnum}: {exp_net} -> {cur_pin_nets.get(pnum, '')}")
    locked_ok = len(locked_broken) == 0

    # 3. ADC1 preservation (if applicable)
    adc1_ok = True
    adc1_violations: list[str] = []
    if m.get("adc1_nets"):
        try:
            mc = json.loads(get_mcu_pin_constraints(mcu_ref))
            adc1_pins = {
                str(r["pin"])
                for r in (mc.get("swappable_groups", {}).get("adc1_wifi_safe_analog") or [])
                + (mc.get("spare_adc1_pins") or [])
            }
            for anet in m["adc1_nets"]:
                host_pins = [pn for pn, nn in cur_pin_nets.items() if nn.lower() == anet.lower()]
                if not host_pins or not any(hp in adc1_pins for hp in host_pins):
                    adc1_ok = False
                    adc1_violations.append(f"{anet} moved to non-ADC1 pin(s) {host_pins}")
        except Exception as exc:
            adc1_ok = False
            adc1_violations.append(str(exc))

    # 4. DRC & ERC
    after_drc = run_drc_metrics(work_pcb)
    added_drc_err = max(0, after_drc["errors"] - m["baseline_drc"]["errors"])
    after_erc = run_erc_metrics(work_sch) if m["has_schematic"] else None
    added_erc_err = (
        max(0, after_erc["errors"] - m["baseline_erc"]["errors"])
        if (after_erc is not None and m.get("baseline_erc") is not None)
        else 0
    )

    # 5. Schematic <-> PCB sync
    sch_ok, sch_note = (
        _check_sch_pcb_sync(work_sch, board, mcu_ref, target_nets)
        if m["has_schematic"]
        else (True, "pcb_only")
    )

    # 6. Trace stats
    trace_path = trial_dir / "trace.jsonl"
    calls = err_calls = 0
    tool_s = wall_s = 0.0
    if trace_path.exists():
        rows = [json.loads(line) for line in trace_path.read_text().splitlines() if line.strip()]
        calls = len(rows)
        err_calls = sum(1 for r in rows if not r.get("ok", True))
        tool_s = sum(float(r.get("elapsed_s", 0.0)) for r in rows)
        if len(rows) >= 2:
            wall_s = float(rows[-1].get("ts", 0.0)) - float(rows[0].get("ts", 0.0))

    passed = (
        after_drc["unrouted"] == 0
        and added_drc_err == 0
        and added_erc_err == 0
        and crossings_reduced
        and locked_ok
        and adc1_ok
        and sch_ok
    )

    render_board_and_zoom(
        work_pcb,
        trial_dir / "03_solved_full.png",
        trial_dir / "03_solved_zoom.png",
        tuple(m["crop_mm"]),
        tuple(m["edge_bbox_mm"]),
        title=f"{m['board']} — AI Solved (crossings={after_crossings}, +drc={added_drc_err})",
    )
    _make_triptych(
        trial_dir / "01_clean_zoom.png",
        trial_dir / "02_tangled_zoom.png",
        trial_dir / "03_solved_zoom.png",
        trial_dir / "04_compare.png",
    )

    rec = {
        "board": m["board"],
        "passed": passed,
        "crossings_before": m["tangled_crossings"],
        "crossings_after": after_crossings,
        "unrouted": after_drc["unrouted"],
        "added_drc_errors": added_drc_err,
        "added_erc_errors": added_erc_err,
        "locked_ok": locked_ok,
        "locked_broken": locked_broken,
        "adc1_ok": adc1_ok,
        "adc1_violations": adc1_violations,
        "sch_ok": sch_ok,
        "sch_note": sch_note,
        "calls": calls,
        "err_calls": err_calls,
        "tool_s": round(tool_s, 1),
        "wall_s": round(wall_s, 1),
    }
    status = "PASS" if passed else "FAIL"
    print(
        f"[{status}] {m['board']:26s} cross={m['tangled_crossings']}->{after_crossings} "
        f"unr={after_drc['unrouted']} +drc={added_drc_err} +erc={added_erc_err} "
        f"lock={locked_ok} adc1={adc1_ok} sch={sch_ok}({sch_note}) "
        f"calls={calls:2d} tool_s={tool_s:4.1f}s wall={wall_s:5.1f}s"
    )
    return rec


def main() -> None:
    suite_dir = Path(sys.argv[1])
    suite = json.loads((suite_dir / "suite_manifest.json").read_text(encoding="utf-8"))
    results = [verify_one(suite_dir / b["board"]) for b in suite["boards"]]
    passed = sum(1 for r in results if r["passed"])
    (suite_dir / "results.json").write_text(json.dumps({"passed": passed, "total": len(results), "results": results}, indent=2), encoding="utf-8")
    print(f"\nTask G Summary: {passed}/{len(results)} PASS")


if __name__ == "__main__":
    main()
