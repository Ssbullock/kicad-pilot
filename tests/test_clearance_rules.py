"""Per-net-pair clearance: net class clearances, Default-class floor, and simple `.kicad_dru` NetClass rules."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.design_rules import load_project_rules_dict, net_pair_clearance_mm  # noqa: E402
from tools.headless_board import HeadlessBoard  # noqa: E402

_PRO = {
    "board": {"design_settings": {"rules": {"min_clearance": 0.0}}},
    "net_settings": {
        "classes": [
            {"name": "Default", "clearance": 0.2, "track_width": 0.3},
            {"name": "DET", "clearance": 0.2, "track_width": 0.4},
            {"name": "HV", "clearance": 0.2, "track_width": 0.4},
        ],
        "netclass_assignments": {"DET_A": ["DET"]},
        "netclass_patterns": [{"netclass": "HV", "pattern": "SPARK_IN"}, {"netclass": "HV", "pattern": "HV_*"}],
    },
}

_DRU = """(version 1)
(rule hv_to_others
  (condition "A.NetClass == 'HV' && B.NetClass == 'Default'")
  (constraint clearance (min 1.0mm)))
(rule "det_to_others"
  (condition "B.NetClass == 'Default' && A.NetClass == 'DET'")
  (constraint clearance (min 0.4mm)))
(rule diffpair_gap
  (condition "A.inDiffPair('*')")
  (constraint clearance (min 0.3mm)))
"""

# J1 pad 1 (SPARK_IN, 2.6 mm square) at (105.5, 108.46); pad bottom edge at y=109.76
_PCB = """(kicad_pcb
\t(version 20241229)
\t(layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
\t(net 0 "")
\t(net 1 "GND")
\t(net 2 "SPARK_IN")
\t(gr_rect (start 90 90) (end 120 120) (stroke (width 0.1) (type solid)) (fill none) (layer "Edge.Cuts"))
\t(footprint "Test:Term" (layer "F.Cu") (at 105.5 108.46)
\t\t(property "Reference" "J1" (at 0 0 0) (layer "F.SilkS"))
\t\t(pad "1" smd rect (at 0 0) (size 2.6 2.6) (layers "F.Cu") (net 2 "SPARK_IN"))
\t)
)
"""


def _project(tmp_path: Path, pro: dict | None = None) -> Path:
    pcb = tmp_path / "work.kicad_pcb"
    pcb.write_text(_PCB, encoding="utf-8")
    (tmp_path / "work.kicad_pro").write_text(json.dumps(pro or _PRO), encoding="utf-8")
    (tmp_path / "work.kicad_dru").write_text(_DRU, encoding="utf-8")
    return pcb


def test_net_pair_clearance_from_netclasses_and_dru(tmp_path: Path):
    bundle = load_project_rules_dict(HeadlessBoard(_project(tmp_path)))
    # min_clearance 0 in .kicad_pro -> Default net class clearance is the floor, not the 0.15 fallback
    assert bundle["rules"]["min_clearance_mm"] == 0.2
    assert net_pair_clearance_mm(bundle, "SPARK_IN", "GND") == 1.0
    assert net_pair_clearance_mm(bundle, "GND", "HV_MID") == 1.0  # either order, pattern match
    assert net_pair_clearance_mm(bundle, "DET_A", "GND") == 0.4  # explicit assignment, B/A written reversed
    assert net_pair_clearance_mm(bundle, "SPARK_IN", "DET_A") == 0.2
    assert net_pair_clearance_mm(bundle, "GND", "VCC") == 0.2
    names = [r["name"] for r in bundle["clearance_rules"]["enforced"]]
    assert names == ["hv_to_others", "det_to_others"]
    assert [r["name"] for r in bundle["clearance_rules"]["not_enforced"]] == ["diffpair_gap"]


def test_explicit_min_clearance_is_kept(tmp_path: Path):
    pro = json.loads(json.dumps(_PRO))
    pro["board"]["design_settings"]["rules"]["min_clearance"] = 0.25
    bundle = load_project_rules_dict(HeadlessBoard(_project(tmp_path, pro)))
    assert bundle["rules"]["min_clearance_mm"] == 0.25
    assert net_pair_clearance_mm(bundle, "GND", "VCC") == 0.25


def test_route_segments_batch_enforces_hv_clearance(tmp_path: Path):
    from tools.routing_and_rules import route_segments_batch

    pcb = _project(tmp_path)

    def _route(y: float) -> dict:
        route = {"net_name": "GND", "waypoints_mm": [[104.5, y], [106.5, y]], "width_mm": 0.3}
        with mock.patch.dict(os.environ, {"KICAD_PILOT_HEADLESS_PCB": str(pcb)}):
            return json.loads(route_segments_batch([route]))

    # 0.5 mm edge gap to the HV pad (needs 1.0 mm): rejected
    res = _route(109.76 + 0.5 + 0.15)
    assert res["status"] == "error"
    assert res["collisions"][0]["kind"] == "track_vs_pad"
    # 1.5 mm edge gap: accepted
    assert _route(109.76 + 1.5 + 0.15)["status"] == "ok"
