"""Regression tests for KiCad wx.Timer teardown safety and Discard Changes -> Auto-Reject."""

from __future__ import annotations

import hashlib
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.snapshots import (
    is_change_reverted_on_board,
    restore_discarded_schematic_if_unmodified,
)
import server


def test_plugin_no_owned_wx_timers() -> None:
    import ast

    plugin_path = ROOT / "plugin" / "kicad_ai_chat_plugin.py"
    src = plugin_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    owned_timers = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "Timer"
            and (node.args or node.keywords)
        ):
            owned_timers.append(f"line {node.lineno}")
    assert not owned_timers, f"Found unsafe owned wx.Timer(owner) calls: {owned_timers}"
    assert "class _SafeCallbackTimer(wx.Timer):" in src
    assert "EVT_WINDOW_DESTROY" in src
    assert "evt.GetEventObject() is not self" in src
    assert "/board/lifecycle" in src


def test_live_board_reconciliation() -> None:
    board_a = "/tmp/fake_project/DemoBoard.kicad_pcb"
    board_b = "/tmp/other_project/Other.kicad_pcb"

    live_reverted = {
        "board_path": board_a,
        "board_mtime_ns": 1000,
        "fps": {"J3": [157.7, 134.1, 0.0, False]},
        "pad_nets": {"U3": {"18": "EC+", "19": "G_EC+"}},
        "tracks": {
            "trk-old-1": ["+12V", 0, 2.0, 10.0, 20.0, 30.0, 20.0],
        },
        "all_track_ids": ["trk-old-1"],
        "vias": {"via-old-1": ["GND", 15.0, 25.0, 0.8, 0.4]},
        "zone_ids": ["zone-1"],
        "shape_ids": [],
    }

    live_edited = {
        "board_path": board_a,
        "board_mtime_ns": 1000,
        "fps": {"J3": [157.7, 128.1, 0.0, False]},
        "pad_nets": {"U3": {"18": "G_EC+", "19": "EC+"}},
        "tracks": {
            "trk-new-1": ["+12V", 0, 2.0, 10.0, 20.0, 30.0, 14.0],
        },
        "all_track_ids": ["trk-new-1"],
        "vias": {},
        "zone_ids": ["zone-1"],
        "shape_ids": [],
    }

    ch_move = {
        "id": "m1",
        "status": "pending",
        "board_path": board_a,
        "revert": {"fp_restore": {"J3": [157.7, 134.1, 0.0, False]}},
    }
    ch_route = {
        "id": "r1",
        "status": "pending",
        "board_path": board_a,
        "revert": {"created_ids": ["trk-new-1"]},
    }
    ch_del = {
        "id": "d1",
        "status": "pending",
        "board_path": board_a,
        "revert": {
            "deleted_tracks": [["+12V", 0, 2.0, 30.0, 20.0, 10.0, 20.0]],  # reversed endpoints!
            "deleted_vias": [["GND", 15.0, 25.0, 0.8, 0.4]],
        },
    }
    ch_swap = {
        "id": "s1",
        "status": "pending",
        "board_path": board_a,
        "revert": {"pad_net_restore": {"U3": {"18": "EC+", "19": "G_EC+"}}},
    }
    ch_other_board = {**ch_move, "board_path": board_b}

    # On edited board -> NONE should be marked reverted
    for ch in (ch_move, ch_route, ch_del, ch_swap):
        assert not is_change_reverted_on_board(ch, live_edited), f"Falsely marked edited change reverted: {ch['id']}"

    # On reverted/discarded board -> ALL matching board_a changes must be detected as reverted
    for ch in (ch_move, ch_route, ch_del, ch_swap):
        assert is_change_reverted_on_board(ch, live_reverted), f"Failed to detect discarded change: {ch['id']}"

    # Change from a different project board must NEVER be marked reverted
    assert not is_change_reverted_on_board(ch_other_board, live_reverted)


def test_discard_vs_save_and_schematic_rollback() -> None:
    orig_convos = server._conversations
    orig_active = server._active_local_id
    orig_save = server._save_history
    orig_broadcast = server._broadcast_event
    broadcasts = []

    with tempfile.TemporaryDirectory() as td:
        pcb_path = str(Path(td) / "DemoBoard.kicad_pcb")
        Path(pcb_path).write_text("(kicad_pcb)", encoding="utf-8")

        sch_unmod = Path(td) / "unmod.kicad_sch"
        before_sch = "(kicad_sch (label \"EC+\"))"
        after_sch = "(kicad_sch (label \"G_EC+\"))"
        sch_unmod.write_text(after_sch, encoding="utf-8")
        after_hash = hashlib.sha256(after_sch.encode("utf-8")).hexdigest()

        sch_hand_edited = Path(td) / "edited.kicad_sch"
        sch_hand_edited.write_text("(kicad_sch (label \"USER_MANUAL_EDIT\"))", encoding="utf-8")

        try:
            server._save_history = lambda: None
            server._broadcast_event = lambda ev: broadcasts.append(ev)
            server._active_local_id = "c1"
            server._conversations = {
                "c1": {
                    "local_id": "c1",
                    "title": "Test",
                    "messages": [{"id": "m1", "role": "assistant", "text": "done"}],
                    "changes": [
                        {
                            "id": "saved_before_close",
                            "msg_id": "m1",
                            "status": "pending",
                            "board_path": pcb_path,
                            "board_mtime_ns": 1000,
                            "revert": {"fp_restore": {"R1": [10.0, 10.0, 0.0, False]}},
                        },
                        {
                            "id": "discarded_swap",
                            "msg_id": "m1",
                            "status": "pending",
                            "board_path": pcb_path,
                            "board_mtime_ns": 2000,
                            "revert": {
                                "pad_net_restore": {"U3": {"18": "EC+"}},
                                "schematic_files": {
                                    str(sch_unmod): before_sch,
                                    str(sch_hand_edited): before_sch,
                                },
                                "schematic_after_hashes": {
                                    str(sch_unmod): after_hash,
                                    str(sch_hand_edited): after_hash,
                                },
                            },
                        },
                        {
                            "id": "fallback_pcb_change",
                            "msg_id": "m1",
                            "tool": "autoroute_nets",
                            "badge": "Auto",
                            "status": "pending",
                            "board_path": pcb_path,
                            "board_mtime_ns": 2000,
                            "revert": {},
                        },
                        {
                            "id": "sch_only_change",
                            "msg_id": "m1",
                            "tool": "duplicate_schematic_circuit",
                            "badge": "SCH",
                            "status": "pending",
                            "board_path": pcb_path,
                            "board_mtime_ns": 2000,
                            "revert": {"schematic_files": {"/tmp/x.kicad_sch": "(kicad_sch)"}},
                        },
                    ],
                }
            }

            # 1) Closing with saved=True must NOT reject anything
            res_saved = server._mark_discarded_on_board_close(pcb_path, 3000, saved=True)
            assert res_saved["marked"] == 0
            assert all(ch["status"] == "pending" for ch in server._conversations["c1"]["changes"])

            # 2) Closing with saved=False at mtime=2000:
            #    - saved_before_close (mtime 1000 < 2000) stays pending!
            #    - discarded_swap + fallback_pcb_change (mtime 2000 == 2000) are marked rejected!
            #    - sch_only_change stays pending (pure schematic edit, not PCB)!
            res_disc = server._mark_discarded_on_board_close(pcb_path, 2000, saved=False)
            assert res_disc["marked"] == 2
            assert res_disc["schematic_restored"] == 1
            chs = {ch["id"]: ch for ch in server._conversations["c1"]["changes"]}
            assert chs["saved_before_close"]["status"] == "pending"
            assert chs["sch_only_change"]["status"] == "pending"
            assert chs["fallback_pcb_change"]["status"] == "rejected"
            assert chs["discarded_swap"]["status"] == "rejected"
            assert chs["discarded_swap"]["rejected_reason"] == "Discarded in KiCad"
            assert chs["discarded_swap"]["revert"] == {}
            assert sch_unmod.read_text(encoding="utf-8") == before_sch
            assert sch_hand_edited.read_text(encoding="utf-8") == "(kicad_sch (label \"USER_MANUAL_EDIT\"))"
            assert any(ev.get("type") == "changes_updated" for ev in broadcasts)
        finally:
            server._conversations = orig_convos
            server._active_local_id = orig_active
            server._save_history = orig_save
            server._broadcast_event = orig_broadcast


def test_no_fake_review_changes_on_noop() -> None:
    # Failed / no-op tools must NEVER emit fake Review Changes cards!
    assert server._collect_changes_for_tool("apply_pin_swaps", {"reference": "U3"}, {}) == []
    assert server._collect_changes_for_tool("autoroute_nets", {"net_names": ["EC+"]}, {}) == []
    assert server._collect_changes_for_tool("move_group_and_reroute", {"references": ["J3"]}, {}) == []
    # Real diffs must still emit granular rows
    real_rev = {"pad_net_restore": {"U3": {"18": "EC+", "19": "G_EC+"}}}
    rows = server._collect_changes_for_tool("apply_pin_swaps", {"reference": "U3"}, real_rev)
    assert len(rows) == 1 and rows[0]["badge"] == "Swap" and rows[0]["can_revert"] is True
    # Metadata-only tools (not tracked in geometry snapshot) still record a row
    meta = server._collect_changes_for_tool("set_net_class", {"name": "Power"}, {})
    assert len(meta) == 1 and meta[0]["badge"] == "Rule"


def test_swap_entries_and_router_drc_guards() -> None:
    from tools import snapshots

    # 1) Structured swap_entries must trace old_net -> new_net, from_pin, to_pin and survive _public_change
    before = {
        "board_path": "/tmp/test.kicad_pcb",
        "board_mtime_ns": 100,
        "fps": {"U3": [0.0, 0.0, 0.0, True]},
        "pad_nets": {"U3": {"4": "PH_SDA", "5": "PH_SCL", "6": "Dosing_1"}},
        "tracks": {},
        "all_track_ids": [],
        "vias": {},
        "zone_ids": [],
        "shape_ids": [],
    }
    after = {
        **before,
        "pad_nets": {"U3": {"4": "Dosing_1", "5": "PH_SDA", "6": "PH_SCL"}},
    }
    rev = snapshots.compute_revert_payload(before, after)
    rows = snapshots.decompose_revert_into_changes("apply_pin_swaps", rev)
    assert len(rows) == 1 and rows[0]["badge"] == "Swap"
    pub = server._public_change(rows[0])
    assert "revert" not in pub
    entries = pub.get("swap_entries") or []
    assert len(entries) == 3
    by_pin = {e["pin"]: e for e in entries}
    assert by_pin["4"]["old_net"] == "PH_SDA" and by_pin["4"]["new_net"] == "Dosing_1"
    assert by_pin["4"]["from_pin"] == "6" and by_pin["4"]["to_pin"] == "5"
    assert by_pin["5"]["from_pin"] == "4" and by_pin["5"]["to_pin"] == "6"
    assert by_pin["6"]["from_pin"] == "5" and by_pin["6"]["to_pin"] == "4"

    # 2) autoroute.py must clamp route.py escalation strictly to board DRC minimums
    auto_src = (ROOT / "tools" / "autoroute.py").read_text(encoding="utf-8")
    assert auto_src.count('"--escalation"') >= 2
    assert auto_src.count('"board"') >= 2
    assert auto_src.count('"--no-fix-drc-settings"') >= 2

    # 3) codesign.py polygon parser + point-in-poly for isolated GND islands
    from tools.codesign import _extract_gnd_filled_polygons, _point_in_poly

    sample_pcb = '''(kicad_pcb
      (zone (net "GND") (layer "F.Cu")
        (filled_polygon (layer "F.Cu") (pts (xy 0 0) (xy 10 0) (xy 10 10) (xy 0 10)))
      )
      (zone (net "PH+") (layer "F.Cu")
        (filled_polygon (layer "F.Cu") (pts (xy 20 20) (xy 30 20) (xy 30 30) (xy 20 30)))
      )
    )'''
    polys = _extract_gnd_filled_polygons(sample_pcb)
    assert len(polys.get("F.Cu") or []) == 1
    assert _point_in_poly(5.0, 5.0, polys["F.Cu"][0]) is True
    assert _point_in_poly(15.0, 5.0, polys["F.Cu"][0]) is False

    # 4) ui.html exposes the interactive color-coded swap diff & single-net cross-prober
    ui_src = (ROOT / "ui.html").read_text(encoding="utf-8")
    for token in ("SWAP_PALETTE", "renderSwapDiffPanel", "focusSwapSignal", "swap-diff-panel", "swap-svg"):
        assert token in ui_src, f"Missing {token} in ui.html"


def test_linux_plugin_env_and_webview_guards() -> None:
    """Regression test for GitHub Issue #4: inherited PYTHONPATH/PYTHONHOME, server.log, and missing wx.html2."""
    plugin_src = (ROOT / "plugin" / "kicad_ai_chat_plugin.py").read_text(encoding="utf-8")
    # 1) Must strip KiCad's inherited PYTHONPATH / PYTHONHOME / VIRTUAL_ENV before spawning .venv server.py
    assert '"PYTHONPATH"' in plugin_src and '"PYTHONHOME"' in plugin_src
    assert "def _build_server_env(" in plugin_src
    assert "env=_build_server_env()" in plugin_src
    # 2) Must log backend output to ~/.kicad-pilot/server.log instead of silently discarding to DEVNULL
    assert "server.log" in plugin_src
    assert "SERVER_LOG_PATH" in plugin_src
    # 3) Must guard wx.html2 import so missing python3-wxgtk-webview4.0 doesn't silently hide the plugin
    assert "import wx.html2 as _wx_html2" in plugin_src
    assert "python3-wxgtk-webview4.0" in plugin_src
    # 4) Verify _build_server_env behavior directly by extracting & evaluating its strip list
    ns: dict = {"os": __import__("os")}
    m = re.search(r"(_STRIPPED_ENV_KEYS\s*=.*?\n\n\ndef _build_server_env.*?return env)", plugin_src, re.S)
    assert m, "Could not locate _build_server_env in plugin"
    exec(m.group(1), ns)
    cleaned = ns["_build_server_env"](
        {"PATH": "/usr/bin", "PYTHONPATH": "/usr/lib/python3/dist-packages", "PYTHONHOME": "/usr", "VIRTUAL_ENV": "/bad", "HOME": "/home/u"}
    )
    assert "PYTHONPATH" not in cleaned
    assert "PYTHONHOME" not in cleaned
    assert "VIRTUAL_ENV" not in cleaned
    assert cleaned["PATH"] == "/usr/bin"
    assert cleaned["PYTHONUNBUFFERED"] == "1"


if __name__ == "__main__":
    test_plugin_no_owned_wx_timers()
    test_live_board_reconciliation()
    test_discard_vs_save_and_schematic_rollback()
    test_no_fake_review_changes_on_noop()
    test_swap_entries_and_router_drc_guards()
    test_linux_plugin_env_and_webview_guards()
    print("ALL_REGRESSION_TESTS_PASSED")
