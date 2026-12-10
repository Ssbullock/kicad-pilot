"""Regression tests for KiCad {slash} net normalization, find_footprints(references=...), and visual self-check preamble."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import server  # noqa: E402
from tools.ipc_client import normalize_net_name, resolve_net, resolve_net_name  # noqa: E402
from tools.placement import find_footprints  # noqa: E402


def test_normalize_and_resolve_slash_net_names() -> None:
    board_nets = [
        "GND",
        "Net-(D4-I{slash}O1-Pad6)",
        "Net-(D4-I{slash}O2-Pad4)",
        "Net-(J2-CC1)",
    ]
    assert normalize_net_name("Net-(D4-I/O1-Pad6)") == normalize_net_name("Net-(D4-I{slash}O1-Pad6)")
    assert resolve_net_name(board_nets, "Net-(D4-I/O1-Pad6)") == "Net-(D4-I{slash}O1-Pad6)"
    assert resolve_net_name(board_nets, "net-(d4-i/o2-pad4)") == "Net-(D4-I{slash}O2-Pad4)"
    assert resolve_net_name(board_nets, "Net-(D4-I{slash}O1-Pad6)") == "Net-(D4-I{slash}O1-Pad6)"

    fake_board = SimpleNamespace(get_nets=lambda: [SimpleNamespace(name=n) for n in board_nets])
    matched = resolve_net(fake_board, "Net-(D4-I/O1-Pad6)")
    assert matched is not None
    assert matched.name == "Net-(D4-I{slash}O1-Pad6)"


def test_find_footprints_accepts_references_list() -> None:
    def _mk_fp(ref: str, val: str):
        return SimpleNamespace(
            reference_field=SimpleNamespace(text=SimpleNamespace(value=ref)),
            value_field=SimpleNamespace(text=SimpleNamespace(value=val)),
        )

    fake_board = SimpleNamespace(get_footprints=lambda: [_mk_fp("J2", "TYPE-C"), _mk_fp("D4", "USBLC6"), _mk_fp("U1", "LM2596")])
    with (
        mock.patch("tools.placement.connect", return_value=(None, fake_board)),
        mock.patch("tools.placement.fp_to_dict", side_effect=lambda fp, _b, include_pads=False: {"ref": fp.reference_field.text.value}),
    ):
        res = json.loads(find_footprints(references=["J2", "D4"]))
    assert res["count"] == 2
    assert [m["ref"] for m in res["matches"]] == ["J2", "D4"]


def test_system_preamble_requires_visual_self_check() -> None:
    assert "render_board_view" in server.KICAD_SYSTEM_PREAMBLE
    assert "autoroute_diff_pairs" in server.KICAD_SYSTEM_PREAMBLE
    assert "hole_clearance" in server.KICAD_SYSTEM_PREAMBLE
