"""Tests for Cursor-style Cmd+K inline command bar, Ghost Tab endpoints, UI controls, and KiCad plugin hotkeys."""

from __future__ import annotations

import ast
import http.client
import json
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import uvicorn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import agent_runner  # noqa: E402
import server  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers: loopback HTTP client + ephemeral live uvicorn server
# ---------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _req(
    port: int,
    method: str,
    path: str,
    headers: dict[str, str] | None = None,
    body: str | None = None,
) -> tuple[int, dict[str, str], str]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    hdrs = dict(headers or {})
    skip_host = any(k.lower() == "host" for k in hdrs)
    conn.putrequest(method, path, skip_host=skip_host)
    for k, v in hdrs.items():
        conn.putheader(k, v)
    data = body.encode("utf-8") if body is not None else b""
    if body is not None and not any(k.lower() == "content-length" for k in hdrs):
        conn.putheader("Content-Length", str(len(data)))
    conn.endheaders(data if body is not None else None)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8", errors="replace")
    resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
    conn.close()
    return resp.status, resp_hdrs, raw


def _parse_sse(raw: str) -> list[dict]:
    events: list[dict] = []
    for line in raw.splitlines():
        s = line.strip()
        if s.startswith("data:"):
            events.append(json.loads(s[5:].strip()))
    return events


@pytest.fixture()
def live_server():
    port = _free_port()
    orig_port = server.PORT
    orig_convos = server._conversations
    orig_active = server._active_local_id
    orig_save = server._save_history
    orig_save_base = server._save_turn_baselines

    server.PORT = port
    server._conversations = {
        "testconvo": {
            "local_id": "testconvo",
            "agy_conversation_id": None,
            "claude_session_id": None,
            "codex_thread_id": None,
            "title": "CmdK Test",
            "archived": False,
            "updated_at": time.time(),
            "messages": [],
            "changes": [],
        }
    }
    server._active_local_id = "testconvo"
    server._save_history = lambda: None
    server._save_turn_baselines = lambda: None

    cfg = uvicorn.Config(server.app, host="127.0.0.1", port=port, log_level="error")
    srv = uvicorn.Server(cfg)
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    try:
        for _ in range(50):
            if srv.started:
                break
            time.sleep(0.05)
        assert srv.started, "Ephemeral uvicorn test server failed to start"
        yield port, f"127.0.0.1:{port}", server.SESSION_TOKEN
    finally:
        srv.should_exit = True
        t.join(timeout=3)
        server.PORT = orig_port
        server._conversations = orig_convos
        server._active_local_id = orig_active
        server._save_history = orig_save
        server._save_turn_baselines = orig_save_base


# ---------------------------------------------------------------------------
# 1. Security middleware enforcement across /cmdk and /ghost/*
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path,payload",
    [
        ("/cmdk", {"prompt": "align C5 and C7", "selected_refs": ["C5", "C7"]}),
        ("/ghost/predict", {"selected_refs": ["U2"], "draw_overlay": True}),
        ("/ghost/accept", {"suggestion_id": "g1", "route": True}),
        ("/ghost/dismiss", {"suggestion_id": "g1"}),
        ("/tab/cycle", {"suggestion_id": "g1"}),
        ("/tab/route-preview", {"suggestion_id": "g1"}),
        ("/tab/commit", {"suggestion_id": "g1"}),
        ("/settings/style", {"preset": "balanced"}),
    ],
)
def test_cmdk_and_ghost_endpoints_enforce_security(live_server, path: str, payload: dict) -> None:
    port, host_hdr, tok = live_server
    body = json.dumps(payload)

    # Missing session token -> 401
    st, _, _ = _req(port, "POST", path, {"Host": host_hdr, "Content-Type": "application/json"}, body)
    assert st == 401, f"Expected 401 without token on {path}, got {st}"

    # Wrong session token -> 401
    st, _, _ = _req(
        port,
        "POST",
        path,
        {"Host": host_hdr, "Content-Type": "application/json", server.TOKEN_HEADER: "bad-token"},
        body,
    )
    assert st == 401, f"Expected 401 with bad token on {path}, got {st}"

    # Bad Origin -> 403 (even with valid token)
    st, hdrs, _ = _req(
        port,
        "POST",
        path,
        {
            "Host": host_hdr,
            "Origin": "https://evil.example",
            "Content-Type": "application/json",
            server.TOKEN_HEADER: tok,
        },
        body,
    )
    assert st == 403, f"Expected 403 on bad Origin for {path}, got {st}"
    assert "access-control-allow-origin" not in hdrs

    # Spoofed Host -> 403
    st, _, _ = _req(
        port,
        "POST",
        path,
        {
            "Host": f"evil.example:{port}",
            "Content-Type": "application/json",
            server.TOKEN_HEADER: tok,
        },
        body,
    )
    assert st == 403, f"Expected 403 on spoofed Host for {path}, got {st}"

    # Non-JSON Content-Type -> 415
    st, _, _ = _req(
        port,
        "POST",
        path,
        {"Host": host_hdr, "Content-Type": "text/plain", server.TOKEN_HEADER: tok},
        body,
    )
    assert st == 415, f"Expected 415 on text/plain POST to {path}, got {st}"


# ---------------------------------------------------------------------------
# 2. POST /cmdk selection context, SSE streaming, Review Changes & CLI fallback
# ---------------------------------------------------------------------------


def test_cmdk_selection_context_sse_and_review_changes(live_server) -> None:
    port, host_hdr, tok = live_server
    headers = {"Host": host_hdr, "Content-Type": "application/json", server.TOKEN_HEADER: tok}

    # Empty prompt -> 400
    st, _, raw = _req(port, "POST", "/cmdk", headers, json.dumps({"prompt": "   "}))
    assert st == 400 and json.loads(raw)["ok"] is False

    captured: dict = {}

    async def _fake_stream_direct_api(
        convo,
        assistant_msg,
        prompt,
        model=None,
        *,
        system_prompt="",
        data_dir=None,
        is_cancelled=None,
        on_board_change=None,
        max_turns=20,
        tool_verb_label=None,
        tools=None,
    ):
        captured["prompt"] = prompt
        captured["system_prompt"] = system_prompt
        captured["model"] = model
        captured["max_turns"] = max_turns
        captured["tools"] = tools
        captured["prior_msgs_len"] = len(convo.get("messages") or [])

        yield f"data: {json.dumps({'type': 'step', 'tool': 'move_footprints', 'label': 'Moving C5', 'status': 'done'})}\n\n"
        if on_board_change is not None:
            rev = {"fp_restore": {"C5": [10.0, 20.0, 0.0, False]}}
            pub = on_board_change("move_footprints", {"moves": [{"reference": "C5", "x_mm": 12.0, "y_mm": 20.0}]}, rev)
            yield f"data: {json.dumps({'type': 'changes_updated', 'local_id': convo.get('local_id'), 'changes': pub})}\n\n"
        assistant_msg["text"] = "Aligned C5 2mm east of U2."
        yield f"data: {json.dumps({'type': 'token', 'text': assistant_msg['text']})}\n\n"

    fake_ctx = json.dumps({"footprints": [{"ref": "U2", "x": 10.0, "y": 20.0}, {"ref": "C5", "x": 14.0, "y": 20.0}]})

    with (
        mock.patch.object(agent_runner, "get_public_provider_config", return_value={"provider": "anthropic", "model": "claude-sonnet-4-20250514", "has_key": True, "base_url": "https://api.anthropic.com/v1"}),
        mock.patch.object(agent_runner, "stream_direct_api", side_effect=_fake_stream_direct_api),
        mock.patch("tools.placement.inspect_subcircuit_context", return_value=fake_ctx) as mock_ctx,
        mock.patch.object(server, "_capture_board_snapshot", return_value=None),
    ):
        st, hdrs, raw = _req(
            port,
            "POST",
            "/cmdk",
            headers,
            json.dumps({"prompt": "move C5 2mm closer to U2", "selected_refs": ["U2", "C5"]}),
        )

    assert st == 200
    assert "text/event-stream" in hdrs.get("content-type", "")
    mock_ctx.assert_called_once_with(references=["U2", "C5"])
    assert "[Cmd+K Selection: U2, C5]" in captured["prompt"]
    assert "Turn-0 Subcircuit Context" in captured["prompt"]
    assert '"ref": "U2"' in captured["prompt"]
    assert captured["system_prompt"] == server.CMDK_SYSTEM_PREAMBLE
    assert captured["max_turns"] == 4
    assert captured["prior_msgs_len"] == 0
    assert captured["tools"] is not None and len(captured["tools"]) <= 10

    events = _parse_sse(raw)
    ev_types = [e["type"] for e in events]
    assert "cmdk_context" in ev_types
    assert "step" in ev_types
    assert "token" in ev_types
    assert "done" in ev_types

    ctx_ev = next(e for e in events if e["type"] == "cmdk_context")
    assert ctx_ev["selected_refs"] == ["U2", "C5"]
    assert ctx_ev["has_context"] is True

    done_ev = next(e for e in events if e["type"] == "done")
    assert len(done_ev["change_ids"]) == 1
    assert "Aligned C5" in done_ev["summary"]
    assert len(server._conversations["testconvo"]["changes"]) == 1
    assert server._conversations["testconvo"]["changes"][0]["status"] == "pending"


def test_cmdk_reads_live_board_selection_when_refs_omitted(live_server) -> None:
    port, host_hdr, tok = live_server
    headers = {"Host": host_hdr, "Content-Type": "application/json", server.TOKEN_HEADER: tok}

    fake_fp = SimpleNamespace(reference_field=SimpleNamespace(text=SimpleNamespace(value="R7")))
    fake_board = SimpleNamespace(get_selection=lambda: [fake_fp])
    seen_prompt = {}

    async def _fake_stream_direct_api(convo, assistant_msg, prompt, model=None, **kwargs):
        seen_prompt["prompt"] = prompt
        assistant_msg["text"] = "Done."
        yield f"data: {json.dumps({'type': 'token', 'text': 'Done.'})}\n\n"

    with (
        mock.patch.object(agent_runner, "get_public_provider_config", return_value={"provider": "anthropic", "model": "claude-sonnet-4-20250514", "has_key": True, "base_url": "https://api.anthropic.com/v1"}),
        mock.patch.object(agent_runner, "stream_direct_api", side_effect=_fake_stream_direct_api),
        mock.patch.object(server, "connect", return_value=(None, fake_board)),
        mock.patch("tools.placement.inspect_subcircuit_context", return_value='{"ref":"R7"}') as mock_ctx,
        mock.patch.object(server, "_capture_board_snapshot", return_value=None),
    ):
        st, _, raw = _req(
            port,
            "POST",
            "/cmdk",
            headers,
            json.dumps({"prompt": "rotate R7 90 deg", "selected_refs": None}),
        )

    assert st == 200
    mock_ctx.assert_called_once_with(references=["R7"])
    assert "[Cmd+K Selection: R7]" in seen_prompt["prompt"]
    events = _parse_sse(raw)
    ctx_ev = next(e for e in events if e["type"] == "cmdk_context")
    assert ctx_ev["selected_refs"] == ["R7"]


def test_cmdk_falls_back_to_cli_agent_when_no_byok_key(live_server) -> None:
    port, host_hdr, tok = live_server
    headers = {"Host": host_hdr, "Content-Type": "application/json", server.TOKEN_HEADER: tok}
    cli_calls: list[dict] = []

    async def _fake_stream_claude(convo, assistant_msg, prompt_text, model_id, effort=None, *, system_preamble=None):
        cli_calls.append({"prompt": prompt_text, "model": model_id, "preamble": system_preamble})
        assistant_msg["text"] = "Routed via Claude CLI."
        yield f"data: {json.dumps({'type': 'token', 'text': assistant_msg['text']})}\n\n"

    with (
        mock.patch.object(agent_runner, "get_public_provider_config", return_value={"provider": "anthropic", "model": "claude-sonnet-4-20250514", "has_key": False, "base_url": "https://api.anthropic.com/v1"}),
        mock.patch.object(server, "_stream_claude", side_effect=_fake_stream_claude),
        mock.patch.object(server, "_capture_board_snapshot", return_value=None),
    ):
        st, _, raw = _req(
            port,
            "POST",
            "/cmdk",
            headers,
            json.dumps({"prompt": "tidy R1", "selected_refs": [], "agent": "claude:haiku"}),
        )

    assert st == 200
    assert len(cli_calls) == 1
    assert cli_calls[0]["model"] == "haiku"
    assert cli_calls[0]["preamble"] == server.CMDK_SYSTEM_PREAMBLE
    events = _parse_sse(raw)
    assert any(e["type"] == "done" and "Routed via Claude CLI" in e["summary"] for e in events)


# ---------------------------------------------------------------------------
# 3. Ghost Tab endpoints (/ghost/predict, /ghost/accept, /ghost/dismiss)
# ---------------------------------------------------------------------------


def test_ghost_predict_graceful_when_module_unavailable(live_server) -> None:
    port, host_hdr, tok = live_server
    headers = {"Host": host_hdr, "Content-Type": "application/json", server.TOKEN_HEADER: tok}

    with mock.patch.dict(sys.modules, {"tools.ghost_tab": None}):
        st, _, raw = _req(
            port,
            "POST",
            "/ghost/predict",
            headers,
            json.dumps({"selected_refs": ["U2"], "draw_overlay": True}),
        )

    assert st == 200
    data = json.loads(raw)
    assert data["has_suggestion"] is False


def test_ghost_predict_accept_records_review_change_and_dismiss(live_server) -> None:
    port, host_hdr, tok = live_server
    headers = {"Host": host_hdr, "Content-Type": "application/json", server.TOKEN_HEADER: tok}

    calls: dict[str, list] = {"predict": [], "accept": [], "dismiss": []}

    fake_ghost_mod = types.ModuleType("tools.ghost_tab")

    def _predict(selected_refs=None, draw_overlay=True):
        calls["predict"].append((selected_refs, draw_overlay))
        return {
            "has_suggestion": True,
            "suggestion_id": "gh_42",
            "summary": "Place C5 decoupling cap 1.2mm from U2.VCC",
            "refs": ["C5"],
        }

    def _accept(suggestion_id=None, route=True):
        calls["accept"].append((suggestion_id, route))
        return {
            "status": "ok",
            "suggestion_id": suggestion_id,
            "summary": "Placed C5 near U2.VCC",
            "refs": ["C5"],
        }

    def _dismiss(suggestion_id=None):
        calls["dismiss"].append(suggestion_id)
        return {"status": "ok", "dismissed": True, "suggestion_id": suggestion_id}

    fake_ghost_mod.predict_ghost_suggestion = _predict  # type: ignore[attr-defined]
    fake_ghost_mod.accept_ghost_suggestion = _accept  # type: ignore[attr-defined]
    fake_ghost_mod.dismiss_ghost_suggestion = _dismiss  # type: ignore[attr-defined]

    before_snap = {
        "board_path": "/tmp/fake.kicad_pcb",
        "board_mtime_ns": 100,
        "fps": {"C5": [50.0, 50.0, 0.0, False]},
        "pad_nets": {},
        "tracks": {},
        "all_track_ids": [],
        "vias": {},
        "zone_ids": [],
        "shape_ids": [],
    }
    after_snap = {
        "board_path": "/tmp/fake.kicad_pcb",
        "board_mtime_ns": 100,
        "fps": {"C5": [11.2, 20.0, 0.0, False]},
        "pad_nets": {},
        "tracks": {},
        "all_track_ids": [],
        "vias": {},
        "zone_ids": [],
        "shape_ids": [],
    }

    import tools as _tools_pkg

    with (
        mock.patch.dict(sys.modules, {"tools.ghost_tab": fake_ghost_mod}),
        mock.patch.object(_tools_pkg, "ghost_tab", fake_ghost_mod, create=True),
    ):
        # 1) Predict
        st, _, raw = _req(
            port,
            "POST",
            "/ghost/predict",
            headers,
            json.dumps({"selected_refs": ["U2"], "draw_overlay": True}),
        )
        assert st == 200
        pred = json.loads(raw)
        assert pred["has_suggestion"] is True
        assert pred["suggestion_id"] == "gh_42"
        assert calls["predict"] == [(["U2"], True)]

        # 2) Accept -> captures before/after snapshot and records Review Change entry!
        with mock.patch.object(server, "_capture_board_snapshot", side_effect=[before_snap, after_snap]):
            st, _, raw = _req(
                port,
                "POST",
                "/ghost/accept",
                headers,
                json.dumps({"suggestion_id": "gh_42", "route": True}),
            )
        assert st == 200
        acc = json.loads(raw)
        assert acc["ok"] is True
        assert calls["accept"] == [("gh_42", True)]
        assert len(acc["change_ids"]) == 1
        recorded = server._conversations["testconvo"]["changes"]
        assert len(recorded) == 1
        assert recorded[0]["badge"] == "Ghost"
        assert recorded[0]["can_revert"] is True
        assert "C5" in (recorded[0]["revert"].get("fp_restore") or {})

        # 3) Dismiss
        st, _, raw = _req(
            port,
            "POST",
            "/ghost/dismiss",
            headers,
            json.dumps({"suggestion_id": "gh_42"}),
        )
        assert st == 200
        dis = json.loads(raw)
        assert dis["ok"] is True and dis["dismissed"] is True
        assert calls["dismiss"] == ["gh_42"]


# ---------------------------------------------------------------------------
# 4. KiCad Plugin AST & wiring checks
# ---------------------------------------------------------------------------


def test_plugin_ast_cmdk_dialog_and_ghost_tab_wiring() -> None:
    plugin_path = ROOT / "plugin" / "kicad_ai_chat_plugin.py"
    src = plugin_path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    class_names = {n.name for n in tree.body if isinstance(n, ast.ClassDef)}
    assert "CmdKDialog" in class_names
    assert "AIChatCmdKPlugin" in class_names

    # Ensure zero owned wx.Timer(owner) calls were introduced
    owned_timers = [
        node.lineno
        for node in ast.walk(tree)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "Timer"
            and (node.args or node.keywords)
        )
    ]
    assert not owned_timers, f"Unsafe owned wx.Timer calls: {owned_timers}"

    for expected in (
        "/cmdk",
        "/ghost/predict",
        "/tab/cycle",
        "/tab/route-preview",
        "/tab/commit",
        "/tab/step",
        "/tab/duplicate",
        "/tab/smart",
        "/tab/place",
        "/tab/route",
        "/tab/cancel",
        "_cycle_tab_candidate",
        "_preview_route_candidate",
        "_commit_tab_preview",
        "_poll_ghost_tab_if_enabled",
        "EVT_CHAR_HOOK",
        "Ask KiCad Pilot to edit selection... (Enter to run, Esc to close)",
        "X-KiCad-Pilot-Token",
    ):
        assert expected in src, f"Missing expected plugin wiring: {expected}"


# ---------------------------------------------------------------------------
# 5. ui.html JS syntax (`node --check`) & Cmd+K / Ghost Tab UI controls
# ---------------------------------------------------------------------------


def test_ui_html_script_valid_js_and_cmdk_ghost_controls() -> None:
    ui_path = ROOT / "ui.html"
    html = ui_path.read_text(encoding="utf-8")

    for marker in (
        'id="cmdkBtn"',
        'id="cmdkOverlay"',
        'id="cmdkInput"',
        'id="cmdkAcceptBtn"',
        'id="cmdkRejectBtn"',
        'id="ghostTabToggle"',
        'id="ghostBanner"',
        'id="ghostAcceptBtn"',
        'id="tabCommitBtn"',
        'id="tabRouteBtn"',
        'id="tabStyleBtn"',
        'id="tabStylePanel"',
        'id="ghostDismissBtn"',
        'id="tabDupBtn"',
        "kicad_ghost_tab_enabled",
        "kicad_plan_hidden_ver",
        "planHideBtn",
        "'/cmdk'",
        "'/ghost/predict'",
        "'/tab/cycle'",
        "'/tab/route-preview'",
        "'/tab/commit'",
        "'/settings/style'",
        "'/tab/preview'",
        "'/tab/place'",
        "'/tab/route'",
        "'/tab/duplicate'",
        "'/tab/cancel'",
        "kp-tab-spinner",
    ):
        assert marker in html, f"Missing UI marker in ui.html: {marker}"

    # Guard against accidental reintroduction of lightning bolts in the Tab Assist banner
    banner_idx = html.find('id="ghostBanner"')
    assert banner_idx != -1
    banner_chunk = html[banner_idx : banner_idx + 2500]
    assert "⚡" not in banner_chunk, "Tab Assist UI must remain clean monochrome without lightning bolts"

    m = re.search(r"<script>(.*)</script>", html, re.DOTALL)
    assert m is not None, "Could not locate <script> tag in ui.html"
    node_bin = shutil.which("node")
    if node_bin:
        with tempfile.NamedTemporaryFile(suffix=".js", mode="w", encoding="utf-8") as tf:
            tf.write(m.group(1))
            tf.flush()
            res = subprocess.run([node_bin, "--check", tf.name], capture_output=True, text=True)
            assert res.returncode == 0, f"ui.html JS syntax error:\n{res.stderr}"
