"""Regression tests for Task K — Layout Polish & Fab Prep tools.

Covers:
1. tidy_silkscreen: preserves clean labels, uses real padstack sizes + footprint body boxes,
   relocates colliding labels without regressing silk_overlap / silk_over_copper warnings.
2. fanout_ic: handles rotated QFN ICs (e.g. 135 deg STM32F401) using footprint-local outward
   normals + staggered/splayed 2-segment escape with zero new DRC errors.
3. pack_cluster: computes exact footprint bounding boxes via board.get_item_bounding_box(fp)
   (never placing passives inside asymmetric IC bodies or RF antenna keepouts).
4. simplify_traces & apply_teardrops: auto-refill zones and preserve connectivity (no dangling stubs).
5. export_jlcpcb_fab: filters Gerber layers to JLCPCB fab layers, creates gerbers.zip, formats CPL
   with JLCPCB headers (Designator,Mid X,Mid Y,Layer,Rotation), and returns gerber_dir.
"""

from __future__ import annotations

import csv
import json
import shutil
import zipfile
from pathlib import Path

import pytest

from evals.prepare_task_a import run_drc_metrics
from tools.headless_board import HeadlessBoard

REPO_ROOT = Path(__file__).resolve().parent.parent
HYDRO_CLEAN = REPO_ROOT / "evals" / "runs" / "task_h_pilot_v1" / "HydroPCB_antenna_keepout" / "01_clean.kicad_pcb"
TASK_K_V1 = REPO_ROOT / "evals" / "runs" / "task_k_pilot_v1"


def _copy_board(src: Path, dst_dir: Path) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / "work.kicad_pcb"
    shutil.copy2(src, dst)
    for ext in (".kicad_pro", ".kicad_dru"):
        sib = src.with_suffix(ext)
        if sib.exists():
            shutil.copy2(sib, dst_dir / f"work{ext}")
    return dst


@pytest.mark.skipif(not (TASK_K_V1 / "silkscreen_and_values_tidy" / "02_perturbed.kicad_pcb").exists(), reason="Task K v1 fixture not present")
def test_tidy_silkscreen_fixes_pad_collisions_without_regressions(tmp_path: Path, monkeypatch):
    from tools.pcb_advanced import tidy_silkscreen

    pcb = _copy_board(TASK_K_V1 / "silkscreen_and_values_tidy" / "02_perturbed.kicad_pcb", tmp_path)
    before = run_drc_metrics(pcb)
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb))
    res = json.loads(tidy_silkscreen(hide_values=True))
    assert res["status"] == "ok"
    assert res["values_hidden"] == 101
    assert res["labels_kept_clean"] >= 60
    after = run_drc_metrics(pcb)
    assert after["errors"] <= before["errors"]
    assert after["warnings"] < before["warnings"], f"Expected warnings to drop: {before['warnings']} -> {after['warnings']}"
    assert after["warnings"] <= 6, f"Too many silkscreen warnings left: {after['warnings']}"


@pytest.mark.skipif(not (TASK_K_V1 / "ic_fanout_escape" / "02_perturbed.kicad_pcb").exists(), reason="Task K v1 fixture not present")
def test_fanout_ic_handles_rotated_qfn(tmp_path: Path, monkeypatch):
    from tools.pcb_advanced import fanout_ic

    pcb = _copy_board(TASK_K_V1 / "ic_fanout_escape" / "02_perturbed.kicad_pcb", tmp_path)
    before = run_drc_metrics(pcb)
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb))
    res = json.loads(fanout_ic(reference="U1"))
    assert res["status"] == "ok", f"fanout_ic returned {res}"
    assert res["fanout_vias"] >= 4, f"Expected >=4 fanout vias on rotated U1, got {res}"
    after = run_drc_metrics(pcb)
    assert after["errors"] <= before["errors"], f"New DRC errors after fanout_ic: {before['errors']} -> {after['errors']}"


@pytest.mark.skipif(not (TASK_K_V1 / "flip_and_pack_cluster" / "02_perturbed.kicad_pcb").exists(), reason="Task K v1 fixture not present")
def test_pack_cluster_avoids_asymmetric_ic_body_and_keepout(tmp_path: Path, monkeypatch):
    from tools.spatial_solvers import _fp_bbox_mm, pack_cluster

    pcb = _copy_board(TASK_K_V1 / "flip_and_pack_cluster" / "02_perturbed.kicad_pcb", tmp_path)
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb))
    res = json.loads(pack_cluster(anchor_ref="U3", target_refs=["R1", "R2", "C7", "C8"], gap_mm=0.6))
    assert res["status"] == "ok"
    assert res["packed_count"] == 4

    # Reload and verify NONE of R1, R2, C7, C8 overlap U3's real bounding box
    board2 = HeadlessBoard(pcb)
    fps = {fp.reference_field.text.value: fp for fp in board2.get_footprints() if fp.reference_field}
    ux0, uy0, ux1, uy1 = _fp_bbox_mm(board2, fps["U3"])
    assert (ux1 - ux0) > 15.0 and (uy1 - uy0) > 15.0, "U3 bbox should reflect real ESP32-S3 module size"
    for ref in ("R1", "R2", "C7", "C8"):
        rx0, ry0, rx1, ry1 = _fp_bbox_mm(board2, fps[ref])
        overlaps_u3 = rx0 < ux1 and rx1 > ux0 and ry0 < uy1 and ry1 > uy0
        assert not overlaps_u3, f"{ref} box {(rx0, ry0, rx1, ry1)} overlaps U3 {(ux0, uy0, ux1, uy1)}"


@pytest.mark.skipif(not (TASK_K_V1 / "simplify_and_polish_traces" / "02_perturbed.kicad_pcb").exists(), reason="Task K v1 fixture not present")
def test_simplify_traces_and_teardrops_refill_zones_cleanly(tmp_path: Path, monkeypatch):
    from tools.routing_and_rules import apply_teardrops
    from tools.spatial_solvers import simplify_traces

    pcb = _copy_board(TASK_K_V1 / "simplify_and_polish_traces" / "02_perturbed.kicad_pcb", tmp_path)
    before = run_drc_metrics(pcb)
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb))
    s_res = json.loads(simplify_traces())
    t_res = json.loads(apply_teardrops(enabled=True))
    assert s_res["status"] == "ok"
    assert s_res["net_reduction"] >= 18
    assert s_res["zones_refilled"] is True
    assert t_res["status"] == "ok"
    assert t_res["zones_refilled"] is True
    after = run_drc_metrics(pcb)
    assert after["unrouted"] == 0
    assert after["errors"] <= before["errors"]
    assert after["warnings"] <= before["warnings"], f"Unexpected new warnings: {before['warnings']} -> {after['warnings']}"


@pytest.mark.skipif(not HYDRO_CLEAN.exists(), reason="HydroPCB clean fixture not present")
def test_export_jlcpcb_fab_filters_layers_zips_and_formats_cpl(tmp_path: Path, monkeypatch):
    from tools.pcb_advanced import export_jlcpcb_fab

    pcb = _copy_board(HYDRO_CLEAN, tmp_path)
    out_dir = tmp_path / "fab_output"
    monkeypatch.setenv("KICAD_PILOT_HEADLESS_PCB", str(pcb))
    res = json.loads(export_jlcpcb_fab(output_dir=str(out_dir)))
    assert res["status"] == "ok"
    assert res["cpl_ok"] is True
    assert res["gerber_dir"] == str(out_dir / "gerbers")
    # Non-fab layers like Courtyard/User_1 must NOT be exported
    files = res["gerber_and_drill_files"]
    assert not any("Courtyard" in f or "User_1" in f or "Adhesive" in f for f in files), f"Unexpected non-fab layers: {files}"
    assert any(f.endswith(".drl") for f in files)
    assert any("F_Cu" in f for f in files)
    # Zip archive present and non-empty
    zpath = Path(res["gerber_zip"])
    assert zpath.exists() and zpath.stat().st_size > 1000
    with zipfile.ZipFile(zpath, "r") as zf:
        assert len(zf.namelist()) == len(files)
    # JLCPCB CPL header verified
    with Path(res["cpl_csv"]).open("r", encoding="utf-8") as f:
        header = next(csv.reader(f))
    assert header == ["Designator", "Mid X", "Mid Y", "Layer", "Rotation"]
