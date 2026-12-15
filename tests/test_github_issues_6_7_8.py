"""Regression tests for GitHub Issues #6 (stream errors), #7 (auto-DRC opt-out & standing rules), and #8 (select_tracks)."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import server  # noqa: E402


def _parse_sse(chunks: list[str]) -> list[dict]:
    events = []
    for c in chunks:
        for line in c.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return events


def _run_fake_cli_stream(
    tmp_path: Path,
    script_body: str,
    runner_name: str,
    extra_patches: dict | None = None,
) -> tuple[list[dict], dict]:
    fake_cli = tmp_path / f"fake_{runner_name}.py"
    fake_cli.write_text(script_body, encoding="utf-8")
    real_exec = asyncio.create_subprocess_exec

    async def _wrapped_exec(*cmd, **kwargs):
        return await real_exec(sys.executable, str(fake_cli), **{k: v for k, v in kwargs.items()})

    async def _run():
        convo: dict = {"id": "test-convo", "messages": [], "changes": []}
        assistant_msg: dict = {"role": "assistant", "text": "", "steps": []}
        chunks: list[str] = []
        patches = {
            "CLAUDE_BIN": "fake-claude",
            "AGY_BIN": "fake-agy",
            "CODEX_BIN": "fake-codex",
        }
        if extra_patches:
            patches.update(extra_patches)

        with (
            mock.patch.object(server, "CLAUDE_BIN", patches["CLAUDE_BIN"]),
            mock.patch.object(server, "AGY_BIN", patches["AGY_BIN"]),
            mock.patch.object(server, "CODEX_BIN", patches["CODEX_BIN"]),
            mock.patch.object(server, "_ensure_runtime_mcp_config"),
            mock.patch.object(server, "_resolve_workspace_cwd", return_value=str(tmp_path)),
            mock.patch.object(server, "_capture_board_snapshot", return_value=None),
            mock.patch.object(server, "_cancel_requested", False),
            mock.patch.object(server.asyncio, "create_subprocess_exec", side_effect=_wrapped_exec),
        ):
            if runner_name == "claude":
                gen = server._stream_claude(convo, assistant_msg, "test", "sonnet")
            elif runner_name == "agy":
                gen = server._stream_agy(convo, assistant_msg, "test", "gemini")
            else:
                gen = server._stream_codex(convo, assistant_msg, "test")
            async for ch in gen:
                chunks.append(ch)
        return _parse_sse(chunks), assistant_msg

    return asyncio.run(_run())


# ---------------------------------------------------------------------------
# Issue #6: Stream error surfacing (Claude, Antigravity, Codex)
# ---------------------------------------------------------------------------


def test_claude_mid_turn_usage_limit_error_surfaces_result_message(tmp_path: Path) -> None:
    """Mid-turn Claude usage-limit hit (streamed_any=True, empty stderr, exit 1) must show limit message, not 'claude exited (1)'."""
    script = (
        "import json, sys\n"
        'print(json.dumps({"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Partial answer..."}}}), flush=True)\n'
        'print(json.dumps({"type": "result", "is_error": True, "result": "You\'ve hit your 5-hour limit · resets 2pm"}), flush=True)\n'
        "sys.exit(1)\n"
    )
    events, msg = _run_fake_cli_stream(tmp_path, script, "claude")
    assert msg["text"] == "Partial answer..."
    errs = [e for e in events if e.get("type") == "error"]
    assert len(errs) == 1
    assert "5-hour limit" in errs[0]["text"]
    assert "claude exited" not in errs[0]["text"]


def test_claude_start_of_turn_is_error_not_emitted_as_assistant_token(tmp_path: Path) -> None:
    """Turn-start is_error=True with streamed_any=False must emit ONLY an error event, never pollute assistant tokens."""
    script = (
        "import json, sys\n"
        'print(json.dumps({"type": "result", "is_error": True, "result": "", "errors": ["API overloaded — retry shortly"]}), flush=True)\n'
        "sys.exit(1)\n"
    )
    events, msg = _run_fake_cli_stream(tmp_path, script, "claude")
    assert msg["text"] == ""
    assert not [e for e in events if e.get("type") == "token"]
    errs = [e for e in events if e.get("type") == "error"]
    assert len(errs) == 1
    assert "API overloaded" in errs[0]["text"]


def test_agy_mid_turn_result_error_and_no_duplicate_error_banner(tmp_path: Path) -> None:
    """_stream_agy must surface mid-turn result.error and avoid duplicate error banners after an explicit error event."""
    # Case 1: mid-turn result error after streaming tokens
    script1 = (
        "import json, sys\n"
        'print(json.dumps({"event": "step_update", "step_update": {"step_type": "text", "step_index": 0, "text_delta": "Starting..."}}), flush=True)\n'
        'print(json.dumps({"event": "result", "result": {"is_error": True, "error": "Quota exhausted"}}), flush=True)\n'
        "sys.exit(1)\n"
    )
    events1, msg1 = _run_fake_cli_stream(tmp_path, script1, "agy")
    assert msg1["text"] == "Starting..."
    errs1 = [e for e in events1 if e.get("type") == "error"]
    assert len(errs1) == 1 and "Quota exhausted" in errs1[0]["text"]

    # Case 2: explicit error event followed by exit(1) -> must NOT yield a second 'agy exited (1)' error!
    script2 = (
        "import json, sys\n"
        'print(json.dumps({"event": "error", "message": "Auth expired"}), flush=True)\n'
        "sys.exit(1)\n"
    )
    events2, _ = _run_fake_cli_stream(tmp_path, script2, "agy")
    errs2 = [e for e in events2 if e.get("type") == "error"]
    assert len(errs2) == 1 and errs2[0]["text"] == "Auth expired"


def test_agy_auth_prompt_on_stderr_aborts_immediately_with_clear_error(tmp_path: Path) -> None:
    """If agy CLI needs re-login and prompts for an OAuth code on stderr, abort fast instead of hanging 60s."""
    script = (
        "import sys, time\n"
        'print("Authentication required. Please visit the URL to log in:", file=sys.stderr, flush=True)\n'
        'print("Or, paste the authorization code here and press Enter:", file=sys.stderr, flush=True)\n'
        "time.sleep(30)\n"
    )
    events, _ = _run_fake_cli_stream(tmp_path, script, "agy")
    errs = [e for e in events if e.get("type") == "error"]
    assert len(errs) == 1
    assert "agy login" in errs[0]["text"]


def test_codex_turn_failed_surfaces_error(tmp_path: Path) -> None:
    """_stream_codex must surface turn.failed / error events instead of silently dropping them."""
    script = (
        "import json, sys\n"
        'print(json.dumps({"type": "turn.failed", "error": {"message": "Codex rate limit reached"}}), flush=True)\n'
        "sys.exit(1)\n"
    )
    events, _ = _run_fake_cli_stream(tmp_path, script, "codex")
    errs = [e for e in events if e.get("type") == "error"]
    assert len(errs) == 1 and "Codex rate limit reached" in errs[0]["text"]


# ---------------------------------------------------------------------------
# Issue #7: KICAD_PILOT_AUTO_DRC toggle + standing user/project instructions
# ---------------------------------------------------------------------------


def test_auto_drc_mode_and_preamble_builder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify KICAD_PILOT_AUTO_DRC modes and project-local KICAD_PILOT.md standing instructions."""
    from tools.design_rules import auto_drc_enabled, auto_drc_mode

    monkeypatch.delenv("KICAD_PILOT_AUTO_DRC", raising=False)
    assert auto_drc_mode() == "auto"
    assert auto_drc_enabled() is True

    monkeypatch.setenv("KICAD_PILOT_AUTO_DRC", "0")
    assert auto_drc_mode() == "off"
    assert auto_drc_enabled() is False

    # Write a project-local rules file and ensure it appends cleanly to the preamble
    (tmp_path / "KICAD_PILOT.md").write_text("Never refill zones unless asked.\n", encoding="utf-8")
    fake_home = tmp_path / "fake_home"
    fake_home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    preamble_off = server._build_system_preamble(str(tmp_path))
    assert "AUTO-DRC DISABLED" in preamble_off
    assert "Never refill zones unless asked." in preamble_off
    assert "highlight_in_kicad" in preamble_off

    monkeypatch.setenv("KICAD_PILOT_AUTO_DRC", "1")
    assert auto_drc_mode() == "always"
    preamble_strict = server._build_system_preamble(str(tmp_path))
    assert "AUTO-DRC STRICT" in preamble_strict
    assert "AUTO-DRC DISABLED" not in preamble_strict

    # MCP config forwarding when KICAD_PILOT_AUTO_DRC is set
    cfg_file = tmp_path / "mcp_cfg.json"
    monkeypatch.setattr(server, "MCP_CONFIG_FILE", cfg_file)
    monkeypatch.setenv("KICAD_PILOT_AUTO_DRC", "0")
    server._ensure_runtime_mcp_config()
    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert cfg["mcpServers"]["kicad-pilot"]["env"]["KICAD_PILOT_AUTO_DRC"] == "0"


def test_move_group_and_reroute_skips_drc_when_auto_drc_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """When KICAD_PILOT_AUTO_DRC=0 and verify_drc is omitted, move_group_and_reroute must not spawn snapshot_drc_signatures."""
    from tools import autoroute

    monkeypatch.setenv("KICAD_PILOT_AUTO_DRC", "0")
    fake_board = SimpleNamespace(name="dummy.kicad_pcb")
    fake_rules = {"rules": {"min_clearance_mm": 0.2, "min_via_diameter_mm": 0.5, "min_via_drill_mm": 0.3}}

    with (
        mock.patch.object(autoroute, "connect", return_value=(None, fake_board)),
        mock.patch.object(autoroute, "load_project_rules_dict", return_value=fake_rules),
        mock.patch.object(autoroute, "fp_by_ref", return_value={}),
        mock.patch.object(autoroute, "snapshot_drc_signatures", side_effect=AssertionError("DRC should not run!")) as mock_drc,
    ):
        res = json.loads(autoroute.move_group_and_reroute(["R_MISSING"], dx_mm=1.0))
        assert res["status"] == "error"
        mock_drc.assert_not_called()


# ---------------------------------------------------------------------------
# Issue #8: select_tracks live copper highlighting tool
# ---------------------------------------------------------------------------


def _mk_pt(x_mm: float, y_mm: float):
    return SimpleNamespace(x=int(round(x_mm * 1_000_000)), y=int(round(y_mm * 1_000_000)))


def _mk_track(net: str, layer_id: int, w_mm: float, x0: float, y0: float, x1: float, y1: float, mid=None):
    obj = SimpleNamespace(
        net=SimpleNamespace(name=net),
        layer=layer_id,
        width=int(round(w_mm * 1_000_000)),
        start=_mk_pt(x0, y0),
        end=_mk_pt(x1, y1),
    )
    if mid is not None:
        obj.mid = _mk_pt(mid[0], mid[1])
    return obj


def _mk_via(net: str, x_mm: float, y_mm: float, diam_mm: float = 0.6, drill_mm: float = 0.3):
    return SimpleNamespace(
        net=SimpleNamespace(name=net),
        position=_mk_pt(x_mm, y_mm),
        diameter=int(round(diam_mm * 1_000_000)),
        drill_diameter=int(round(drill_mm * 1_000_000)),
    )


def test_select_tracks_filters_slash_nets_arcs_widths_vias_and_empty_guard() -> None:
    """Verify select_tracks handles {slash} nets, narrow-segment filtering, ArcTrack midpoints, vias, and empty-filter guard."""
    from tools import placement

    # 1) Empty filter guard refuses accidental full-board selection
    err_res = json.loads(placement.select_tracks())
    assert err_res["status"] == "error"

    t_narrow = _mk_track("PROTECTED_PACK_PLUS", 0, 0.25, 10.0, 10.0, 20.0, 10.0)
    t_wide = _mk_track("PROTECTED_PACK_PLUS", 0, 1.50, 20.0, 10.0, 30.0, 10.0)
    t_slash = _mk_track("{slash}USB_D+", 31, 0.20, 5.0, 5.0, 15.0, 5.0)
    # Arc bends up to midpoint (50, 55) even though chord (45, 50)-(55, 50) is 5 mm away from (50, 55)
    t_arc = _mk_track("CURVED_SIG", 0, 0.25, 45.0, 50.0, 55.0, 50.0, mid=(50.0, 55.0))
    v_pwr = _mk_via("PROTECTED_PACK_PLUS", 15.0, 10.0)

    selection: list = []

    class _FakeBoard:
        def get_tracks(self):
            return [t_narrow, t_wide, t_slash, t_arc]

        def get_vias(self):
            return [v_pwr]

        def get_layer_name(self, lid: int) -> str:
            return {0: "F.Cu", 31: "B.Cu"}.get(lid, str(lid))

        def clear_selection(self):
            selection.clear()

        def add_to_selection(self, items):
            selection.extend(items)

    with mock.patch.object(placement, "connect", return_value=(None, _FakeBoard())):
        # 2) Narrow power segment selection (@60north's exact use case)
        r1 = json.loads(placement.select_tracks(net_query="PROTECTED_PACK_PLUS", max_width_mm=0.5))
        assert r1["status"] == "ok"
        assert r1["selected_count"] == 1
        assert r1["segments"][0]["width_mm"] == 0.25
        assert selection == [t_narrow]

        # 3) KiCad 10 {slash} hierarchical net normalization + case-insensitive layer filter
        r2 = json.loads(placement.select_tracks(net_query="/USB_D+", layer="b.cu"))
        assert r2["selected_count"] == 1
        assert r2["segments"][0]["net"] == "{slash}USB_D+"
        assert selection == [t_slash]

        # 4) ArcTrack midpoint spatial matching (near (50, 55.2) within 0.5 mm)
        r3 = json.loads(placement.select_tracks(near_mm=[50.0, 55.2], radius_mm=0.5))
        assert r3["selected_count"] == 1
        assert r3["segments"][0]["kind"] == "arc"
        assert r3["segments"][0]["mid_mm"] == [50.0, 55.0]
        assert selection == [t_arc]

        # 5) include_vias=True + clear_existing=False appends cleanly
        r4 = json.loads(
            placement.select_tracks(
                net_query="PROTECTED_PACK_PLUS",
                min_width_mm=1.0,
                include_vias=True,
                clear_existing=False,
            )
        )
        assert r4["selected_tracks_count"] == 1
        assert r4["selected_vias_count"] == 1
        assert r4["selected_count"] == 2
        assert selection == [t_arc, t_wide, v_pwr]

    # 6) UI activity verb label wired in server.py
    lbl = server._tool_verb_label("select_tracks", {"net_query": "PROTECTED_PACK_PLUS"})
    assert "Highlighting tracks" in lbl and "PROTECTED_PACK_PLUS" in lbl
