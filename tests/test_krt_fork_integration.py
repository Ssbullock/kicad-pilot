"""Integration tests verifying kicad-pilot <-> Ssbullock/KiCadRoutingTools v0.25+ fork."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import tools.autoroute as ar


def test_krt_fork_discovery_and_abi3_wheel_symbols() -> None:
    """Verify kicad-pilot discovers our upgraded KiCadRoutingTools fork & v0.25+ Rust symbols."""
    assert (ar.KRT_PY_ROUTER / "router_session.py").exists(), (
        f"Expected router_session.py in {ar.KRT_PY_ROUTER}"
    )
    import grid_router

    assert hasattr(grid_router, "cleanup_grid_path")
    assert hasattr(grid_router, "prune_zombie_vias")
    obs = grid_router.GridObstacleMap(2)
    assert hasattr(obs, "add_soft_penalty_zone")
    assert hasattr(obs, "add_smd_pad_via_keepout_rect")
    router = grid_router.GridRouter(8000, 1.5)
    assert hasattr(router, "route_with_diagnostics")


def test_build_soft_penalty_zones_from_body_infos() -> None:
    body_infos = [
        {"ref": "L1", "value": "22uH", "footprint": "L_6x6", "pads": [{}, {}], "side": "F.Cu", "bbox": [10, 10, 16, 16]},
        {"ref": "U2", "value": "AMS1117", "footprint": "SOT-223", "pads": [{}, {}, {}, {}], "side": "F.Cu", "bbox": [20, 10, 26, 15]},
        {"ref": "R1", "value": "10k", "footprint": "R_1206", "pads": [{}, {}], "side": "F.Cu", "bbox": [30, 10, 33, 12]},
    ]
    zones = ar.build_soft_penalty_zones_from_body_infos(body_infos, copper_layers=["F.Cu", "B.Cu"])
    by_ref = {z["owner_refs"][0]: z for z in zones}
    assert by_ref["L1"]["track_cost"] == 15000
    assert by_ref["L1"]["layers"] == ["F.Cu", "B.Cu"]
    assert by_ref["L1"]["via_cost"] == "block"
    assert by_ref["U2"]["track_cost"] == 6000
    assert by_ref["U2"]["layers"] == ["F.Cu"]
    assert by_ref["R1"]["track_cost"] == 3000
    assert by_ref["R1"]["via_cost"] == "block"


def test_route_nets_via_session_on_real_pcb_file(tmp_path: Path) -> None:
    """Smoke-test in-process persistent RouterSession on a minimal real .kicad_pcb file."""
    pcb_file = tmp_path / "mini.kicad_pcb"
    pcb_file.write_text(
        """(kicad_pcb (version 20240108) (generator "test")
  (general (thickness 1.6))
  (layers
    (0 "F.Cu" signal)
    (31 "B.Cu" signal)
    (44 "Edge.Cuts" user)
  )
  (net 0 "")
  (net 1 "SIG_1")
  (net 2 "+12V")
  (gr_rect (start 0 0) (end 40 30) (layer "Edge.Cuts") (stroke (width 0.1)))
  (footprint "Resistor_SMD:R_0603" (layer "F.Cu") (at 5 15)
    (property "Reference" "R1" (at 0 0) (layer "F.SilkS"))
    (pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 1 "SIG_1"))
  )
  (footprint "Resistor_SMD:R_0603" (layer "F.Cu") (at 25 15)
    (property "Reference" "R2" (at 0 0) (layer "F.SilkS"))
    (pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 1 "SIG_1"))
  )
  (footprint "Connector:Pin" (layer "F.Cu") (at 5 6)
    (property "Reference" "J1" (at 0 0) (layer "F.SilkS"))
    (pad "1" thru_hole circle (at 0 0) (size 1.6 1.6) (drill 0.8) (layers "*.Cu") (net 2 "+12V"))
  )
  (footprint "IC:Fine" (layer "F.Cu") (at 25 6)
    (property "Reference" "U1" (at 0 0) (layer "F.SilkS"))
    (pad "1" smd rect (at 0 0) (size 0.25 0.6) (layers "F.Cu") (net 2 "+12V"))
  )
)
""",
        encoding="utf-8",
    )

    soft_zones = [
        {"min_x": 11.0, "min_y": 12.0, "max_x": 19.0, "max_y": 18.0, "layers": ["F.Cu"], "track_cost": 8000, "via_cost": "block", "owner_refs": ["U99"]}
    ]
    res1 = ar.route_nets_via_session(
        pcb_file,
        ["SIG_1"],
        layers=["F.Cu", "B.Cu"],
        track_width_mm=0.2,
        clearance_mm=0.15,
        grid_step_mm=0.2,
        soft_penalty_zones=soft_zones,
    )
    assert res1["ok"] is True and res1["routed"] == ["SIG_1"]
    assert res1["session_cache_hit"] is False
    assert len(res1["segments"]) >= 1

    # Second call on same board reuses persistent in-memory RouterSession (cache hit!)
    res2 = ar.route_nets_via_session(
        pcb_file,
        ["+12V"],
        layers=["F.Cu", "B.Cu"],
        track_width_mm=0.2,
        clearance_mm=0.15,
        grid_step_mm=0.2,
        net_widths={"+12V": 0.6},
        neckdown_radius_mm=0.8,
    )
    assert res2["ok"] is True and res2["routed"] == ["+12V"]
    assert res2["session_cache_hit"] is True
    widths = {round(s["width_mm"], 3) for s in res2["segments"]}
    assert 0.6 in widths
    assert any(w <= 0.251 for w in widths)


def test_grid_router_thread_pool_safety() -> None:
    """Regression test: grid_router cdylib must never SIGSEGV across ephemeral/concurrent worker threads (mimalloc TLS bug)."""
    import concurrent.futures
    import threading

    def _worker(idx: int) -> int:
        import grid_router

        obs = grid_router.GridObstacleMap(2)
        obs.add_blocked_cell(idx, idx, 0)
        obs.add_soft_penalty_zone(0, 0, 4, 4, 1, 500, 0)
        obs.add_guide_corridor(2, 2, 0, 100)
        _r = grid_router.GridRouter(1000, 1.5)
        _p = grid_router.PoseRouter(1000, 1.5, 500, 3.0)
        return idx

    # Sequential ephemeral threads (exact FastMCP/anyio reproducer that crashed on Thread #2 with mimalloc)
    errors: list[BaseException] = []

    def _run_seq(i: int) -> None:
        try:
            _worker(i)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    for i in range(10):
        t = threading.Thread(target=_run_seq, args=(i,))
        t.start()
        t.join()
    assert not errors, f"Sequential worker thread error: {errors}"

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_worker, range(16)))
    assert results == list(range(16))
