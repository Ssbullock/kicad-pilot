"""Tests for Direct API / BYOK AgentRunner, /settings/provider security, Plan Mode gating,
all 3 LLM wire formats (Anthropic, OpenAI/OpenAI-compatible, Gemini), cancellation, Codex parity,
and ui.html syntax/controls.
"""

from __future__ import annotations

import asyncio
import http.client
import json
import os
import re
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
import requests
import uvicorn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import agent_runner  # noqa: E402
import server  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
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
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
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


def _parse_sse(chunks: list[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for c in chunks:
        for line in c.splitlines():
            if line.startswith("data:"):
                out.append(json.loads(line[5:].strip()))
    return out


class _FakeHTTPResp:
    def __init__(self, status_code: int, body: dict[str, Any] | str) -> None:
        self.status_code = status_code
        self._body = body
        self.text = body if isinstance(body, str) else json.dumps(body)

    def json(self) -> Any:
        if isinstance(self._body, str):
            return json.loads(self._body)
        return self._body


def _sim_snap(x_mm: float) -> dict[str, Any]:
    return {
        "board_path": "/tmp/sim/test.kicad_pcb",
        "board_mtime_ns": 1000,
        "fps": {"R1": [x_mm, 50.0, 0.0, False]},
        "pad_nets": {"R1": {"1": "GND", "2": "+3.3V"}},
        "tracks": {},
        "all_track_ids": [],
        "vias": {},
        "zone_ids": [],
        "shape_ids": [],
    }


@pytest.fixture()
def isolated_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    d = tmp_path / "kp_data"
    d.mkdir()
    monkeypatch.setattr(server, "DATA_DIR", d)
    for env_k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENROUTER_API_KEY", "TRUSTEDROUTER_API_KEY"):
        monkeypatch.delenv(env_k, raising=False)
    monkeypatch.setattr(agent_runner, "_MODEL_LIST_CACHE", {})
    return d


@pytest.fixture()
def live_server(isolated_data_dir: Path):
    port = _free_port()
    orig_port = server.PORT
    server.PORT = port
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
        yield port, f"127.0.0.1:{port}", server.SESSION_TOKEN, isolated_data_dir
    finally:
        srv.should_exit = True
        t.join(timeout=3)
        server.PORT = orig_port


# ---------------------------------------------------------------------------
# 1. /settings/provider security, persistence, redaction, 0600 & env fallback
# ---------------------------------------------------------------------------


def test_settings_provider_security_redaction_and_permissions(live_server) -> None:
    port, host_hdr, tok, data_dir = live_server
    auth_get = {"Host": host_hdr, server.TOKEN_HEADER: tok}
    auth_post = {"Host": host_hdr, "Content-Type": "application/json", server.TOKEN_HEADER: tok}
    secret_key = "sk-ant-api03-SUPERSECRETKEY9876543210"

    # Unauthenticated GET & POST -> 401
    st, _, _ = _req(port, "GET", "/settings/provider", {"Host": host_hdr})
    assert st == 401
    st, _, _ = _req(
        port,
        "POST",
        "/settings/provider",
        {"Host": host_hdr, "Content-Type": "application/json"},
        json.dumps({"provider": "anthropic", "api_key": secret_key}),
    )
    assert st == 401

    # Bad Origin -> 403 even with valid token
    st, _, _ = _req(port, "GET", "/settings/provider", {**auth_get, "Origin": "https://evil.example"})
    assert st == 403
    st, _, _ = _req(
        port,
        "POST",
        "/settings/provider",
        {**auth_post, "Origin": "https://evil.example"},
        json.dumps({"provider": "anthropic", "api_key": secret_key}),
    )
    assert st == 403

    # Non-JSON Content-Type -> 415
    st, _, _ = _req(
        port,
        "POST",
        "/settings/provider",
        {"Host": host_hdr, "Content-Type": "text/plain", server.TOKEN_HEADER: tok},
        json.dumps({"provider": "anthropic"}),
    )
    assert st == 415

    # Initial GET -> no key configured
    st, _, raw = _req(port, "GET", "/settings/provider", auth_get)
    assert st == 200
    body = json.loads(raw)
    assert body["ok"] is True
    assert body["has_key"] is False
    assert body["key_source"] == "none"
    assert "api_key" not in body
    assert "anthropic" in body["presets"]

    # Save key -> 200, never leaks raw key, persists 0600 file on POSIX
    st, _, raw = _req(
        port,
        "POST",
        "/settings/provider",
        auth_post,
        json.dumps({"provider": "anthropic", "api_key": secret_key, "model": "claude-sonnet-4-20250514"}),
    )
    assert st == 200
    assert secret_key not in raw
    saved = json.loads(raw)
    assert saved["ok"] is True
    assert saved["has_key"] is True
    assert saved["key_source"] == "saved"
    assert saved["key_hint"] == "sk-a...3210"
    assert "api_key" not in saved

    cfg_path = data_dir / agent_runner.PROVIDER_CONFIG_FILENAME
    assert cfg_path.is_file()
    if os.name == "posix":
        mode = stat.S_IMODE(os.stat(cfg_path).st_mode)
        assert mode == 0o600, f"Expected 0600 on .provider_config.json, got {oct(mode)}"

    # Subsequent GET never leaks raw key
    st, _, raw = _req(port, "GET", "/settings/provider", auth_get)
    assert st == 200
    assert secret_key not in raw
    got = json.loads(raw)
    assert got["has_key"] is True
    assert got["key_hint"] == "sk-a...3210"
    assert "api_key" not in got

    # Updating model without re-sending api_key preserves saved key
    st, _, raw = _req(
        port,
        "POST",
        "/settings/provider",
        auth_post,
        json.dumps({"provider": "anthropic", "model": "claude-opus-4-20250514"}),
    )
    assert st == 200
    upd = json.loads(raw)
    assert upd["model"] == "claude-opus-4-20250514"
    assert upd["has_key"] is True
    assert secret_key not in raw

    # Clear key removes saved key cleanly
    st, _, raw = _req(
        port,
        "POST",
        "/settings/provider",
        auth_post,
        json.dumps({"provider": "anthropic", "clear_key": True}),
    )
    assert st == 200
    cleared = json.loads(raw)
    assert cleared["has_key"] is False
    assert cleared["key_source"] == "none"
    assert cleared["key_hint"] == ""

    # Invalid provider / bad base_url scheme rejected with 400
    st, _, _ = _req(
        port,
        "POST",
        "/settings/provider",
        auth_post,
        json.dumps({"provider": "nonexistent"}),
    )
    assert st == 400
    st, _, _ = _req(
        port,
        "POST",
        "/settings/provider",
        auth_post,
        json.dumps({"provider": "openai_compatible", "base_url": "file:///etc/passwd"}),
    )
    assert st == 400


def test_env_var_fallback_and_agents_zero_cli_selectable(isolated_data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Env fallback when no saved key exists
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-env-1234567890")
    pub = agent_runner.get_public_provider_config(isolated_data_dir)
    assert pub["has_key"] is True
    assert pub["key_source"] == "env"
    assert pub["key_hint"] == "sk-a...7890"
    assert "api_key" not in pub

    # Clear env and simulate zero external CLIs installed -> GET /agents exposes direct_api as default & selectable
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(server, "CLAUDE_BIN", None)
    monkeypatch.setattr(server, "CODEX_BIN", None)
    monkeypatch.setattr(server, "AGY_BIN", None)

    resp = asyncio.run(server.list_agents(None))
    data = json.loads(resp.body)
    assert data["default"].startswith("direct_api")
    da = next(a for a in data["agents"] if a["id"] == "direct_api")
    assert da["label"] == "Direct API (BYOK)"
    assert da["configurable"] is True
    assert da["available"] is False
    assert da["selectable"] is True
    assert "anthropic" in da["models"]
    dp = next(p for p in data["providers"] if p["id"] == "direct_api")
    assert dp["available"] is True
    assert dp["has_key"] is False


# ---------------------------------------------------------------------------
# 2. All 3 wire formats end-to-end tool-calling loop
# ---------------------------------------------------------------------------


def _make_demo_tools(state_box: dict[str, Any]):
    def get_board_summary() -> str:
        """Read current board summary."""
        state_box["reads"] += 1
        return json.dumps({"status": "ok", "footprints": 1, "r1_x": state_box["r1_x"]})

    def move_footprints(reference: str, x_mm: float) -> str:
        """Move a footprint on the live PCB."""
        state_box["moves"].append((reference, x_mm))
        state_box["r1_x"] = x_mm
        return json.dumps({"status": "ok", "moved": reference, "x_mm": x_mm})

    return [get_board_summary, move_footprints]


def test_agent_runner_anthropic_multi_step_tool_loop_and_changes(isolated_data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KICAD_PILOT_PLAN_STATE_FILE", str(isolated_data_dir / "plan_state.json"))
    agent_runner.save_provider_config(
        {"provider": "anthropic", "api_key": "sk-ant-test-key-123456", "model": "claude-sonnet-4-20250514"},
        data_dir=isolated_data_dir,
    )
    box = {"reads": 0, "moves": [], "r1_x": 10.0}
    demo_tools = _make_demo_tools(box)
    seen_payloads: list[dict[str, Any]] = []

    responses = [
        _FakeHTTPResp(
            200,
            {
                "content": [
                    {"type": "tool_use", "id": "tu_1", "name": "get_board_summary", "input": {}},
                    {"type": "tool_use", "id": "tu_2", "name": "move_footprints", "input": {"reference": "R1", "x_mm": 25.0}},
                ],
                "stop_reason": "tool_use",
            },
        ),
        _FakeHTTPResp(
            200,
            {
                "content": [{"type": "text", "text": "Moved R1 to X=25.0 mm."}],
                "stop_reason": "end_turn",
            },
        ),
    ]

    def fake_post(url, headers=None, params=None, json=None, timeout=None):
        assert url == "https://api.anthropic.com/v1/messages"
        assert headers["x-api-key"] == "sk-ant-test-key-123456"
        assert headers["anthropic-version"] == "2023-06-01"
        seen_payloads.append(json)
        return responses.pop(0)

    convo: dict[str, Any] = {"local_id": "c1", "messages": [], "changes": []}
    msg: dict[str, Any] = {"id": "m1", "role": "assistant", "text": "", "reasoning": "", "steps": []}

    with (
        mock.patch.object(agent_runner.requests, "post", side_effect=fake_post),
        mock.patch.object(agent_runner, "capture_board_snapshot", side_effect=lambda: _sim_snap(box["r1_x"])),
    ):
        async def _run():
            chunks = []
            async for ch in agent_runner.stream_direct_api(
                convo,
                msg,
                "Move R1 to 25mm",
                data_dir=isolated_data_dir,
                system_prompt="Be concise.",
                tools=demo_tools,
            ):
                chunks.append(ch)
            return chunks

        events = _parse_sse(asyncio.run(_run()))

    assert box["reads"] == 1
    assert box["moves"] == [("R1", 25.0)]
    assert msg["text"] == "Moved R1 to X=25.0 mm."
    assert len(seen_payloads) == 2
    # Turn 2 must send back tool_result blocks for both tool calls
    turn2_user = seen_payloads[1]["messages"][-1]
    assert turn2_user["role"] == "user"
    assert [b["tool_use_id"] for b in turn2_user["content"]] == ["tu_1", "tu_2"]
    # Verify SSE events include step, changes_updated, and token
    types = [e["type"] for e in events]
    assert "step" in types
    assert "changes_updated" in types
    assert "token" in types
    assert len(convo["changes"]) == 1
    assert convo["changes"][0]["can_revert"] is True


def test_agent_runner_openai_compatible_tool_loop(isolated_data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KICAD_PILOT_PLAN_STATE_FILE", str(isolated_data_dir / "plan_state.json"))
    agent_runner.save_provider_config(
        {
            "provider": "openai_compatible",
            "api_key": "sk-or-test-key-999999",
            "model": "anthropic/claude-sonnet-4",
            "base_url": "https://openrouter.ai/api/v1",
        },
        data_dir=isolated_data_dir,
    )
    box = {"reads": 0, "moves": [], "r1_x": 10.0}
    demo_tools = _make_demo_tools(box)
    seen_payloads: list[dict[str, Any]] = []

    responses = [
        _FakeHTTPResp(
            200,
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "get_board_summary",
                                        "arguments": "{}",
                                    },
                                }
                            ],
                        },
                    }
                ]
            },
        ),
        _FakeHTTPResp(
            200,
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Board has 1 footprint at X=10.0 mm."},
                    }
                ]
            },
        ),
    ]

    def fake_post(url, headers=None, params=None, json=None, timeout=None):
        assert url == "https://openrouter.ai/api/v1/chat/completions"
        assert headers["Authorization"] == "Bearer sk-or-test-key-999999"
        seen_payloads.append(json)
        return responses.pop(0)

    convo: dict[str, Any] = {"local_id": "c2", "messages": [], "changes": []}
    msg: dict[str, Any] = {"id": "m2", "role": "assistant", "text": "", "reasoning": "", "steps": []}

    with mock.patch.object(agent_runner.requests, "post", side_effect=fake_post):
        async def _run():
            return [
                ch
                async for ch in agent_runner.stream_direct_api(
                    convo,
                    msg,
                    "Inspect board",
                    data_dir=isolated_data_dir,
                    system_prompt="System.",
                    tools=demo_tools,
                )
            ]

        events = _parse_sse(asyncio.run(_run()))

    assert box["reads"] == 1
    assert msg["text"] == "Board has 1 footprint at X=10.0 mm."
    # Turn 2 must contain role="tool" message with tool_call_id="call_1"
    tool_msgs = [m for m in seen_payloads[1]["messages"] if m.get("role") == "tool"]
    assert len(tool_msgs) == 1 and tool_msgs[0]["tool_call_id"] == "call_1"
    assert any(e["type"] == "step" and e["tool"] == "get_board_summary" for e in events)
    assert any(e["type"] == "token" and "1 footprint" in e["text"] for e in events)


def test_agent_runner_trustedrouter_tool_loop(isolated_data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KICAD_PILOT_PLAN_STATE_FILE", str(isolated_data_dir / "plan_state.json"))
    monkeypatch.setenv("TRUSTEDROUTER_API_KEY", "sk-tr-test-key-777777")
    # A key saved for another provider must not follow the switch.
    agent_runner.save_provider_config(
        {"provider": "openai_compatible", "api_key": "sk-or-test-key-999999", "base_url": "http://localhost:11434/v1"},
        data_dir=isolated_data_dir,
    )
    pub = agent_runner.save_provider_config({"provider": "trustedrouter"}, data_dir=isolated_data_dir)
    assert pub["key_source"] == "env"
    assert pub["model"] == "anthropic/claude-sonnet-5.5"
    assert pub["base_url"] == "https://api.trustedrouter.com/v1"

    box = {"reads": 0, "moves": [], "r1_x": 10.0}
    seen: list[dict[str, Any]] = []
    call = {"id": "call_1", "type": "function", "function": {"name": "get_board_summary", "arguments": "{}"}}
    replies = [
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "assistant", "content": "Board has 1 footprint."},
    ]

    def fake_post(url, headers=None, params=None, json=None, timeout=None):
        seen.append({"url": url, "headers": headers, "json": json})
        return _FakeHTTPResp(200, {"choices": [{"message": replies.pop(0)}]})

    convo: dict[str, Any] = {"local_id": "c-tr", "messages": [], "changes": []}
    msg: dict[str, Any] = {"id": "m-tr", "role": "assistant", "text": "", "reasoning": "", "steps": []}

    async def _run() -> None:
        async for _ in agent_runner.stream_direct_api(
            convo,
            msg,
            "Inspect board",
            data_dir=isolated_data_dir,
            system_prompt="System.",
            tools=_make_demo_tools(box),
        ):
            pass

    with mock.patch.object(agent_runner.requests, "post", side_effect=fake_post):
        asyncio.run(_run())

    assert box["reads"] == 1
    assert msg["text"] == "Board has 1 footprint."
    assert {s["url"] for s in seen} == {"https://api.trustedrouter.com/v1/chat/completions"}
    headers = seen[0]["headers"]
    assert headers["Authorization"] == "Bearer sk-tr-test-key-777777"
    assert headers["X-Title"] == "KiCad Pilot"
    assert headers["X-TrustedRouter-Lenient"] == "true"
    assert "HTTP-Referer" not in headers
    assert seen[0]["json"]["tools"][0]["type"] == "function"
    assert [m["tool_call_id"] for m in seen[1]["json"]["messages"] if m["role"] == "tool"] == ["call_1"]


def test_agent_runner_martllm_tool_loop(isolated_data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KICAD_PILOT_PLAN_STATE_FILE", str(isolated_data_dir / "plan_state.json"))
    monkeypatch.setenv("MARTLLM_API_KEY", "mart_test-key-555555")
    pub = agent_runner.save_provider_config({"provider": "martllm"}, data_dir=isolated_data_dir)
    assert pub["key_source"] == "env"
    assert pub["model"] == "google/gemini-3.8-flash"
    assert pub["base_url"] == "https://api.martllm.com/v1"

    box = {"reads": 0, "moves": [], "r1_x": 10.0}
    seen: list[dict[str, Any]] = []
    call = {"id": "call_1", "type": "function", "function": {"name": "get_board_summary", "arguments": "{}"}}
    replies = [
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "assistant", "content": "Board has 1 footprint."},
    ]

    def fake_post(url, headers=None, params=None, json=None, timeout=None):
        seen.append({"url": url, "headers": headers, "json": json})
        return _FakeHTTPResp(200, {"choices": [{"message": replies.pop(0)}]})

    convo: dict[str, Any] = {"local_id": "c-mart", "messages": [], "changes": []}
    msg: dict[str, Any] = {"id": "m-mart", "role": "assistant", "text": "", "reasoning": "", "steps": []}

    async def _run() -> None:
        async for _ in agent_runner.stream_direct_api(
            convo,
            msg,
            "Inspect board",
            data_dir=isolated_data_dir,
            system_prompt="System.",
            tools=_make_demo_tools(box),
        ):
            pass

    with mock.patch.object(agent_runner.requests, "post", side_effect=fake_post):
        asyncio.run(_run())

    assert box["reads"] == 1
    assert msg["text"] == "Board has 1 footprint."
    assert {s["url"] for s in seen} == {"https://api.martllm.com/v1/chat/completions"}
    headers = seen[0]["headers"]
    assert headers["Authorization"] == "Bearer mart_test-key-555555"
    assert headers["X-Title"] == "KiCad Pilot"
    assert "X-TrustedRouter-Lenient" not in headers
    assert seen[0]["json"]["tools"][0]["type"] == "function"


def test_martllm_model_list_uses_display_name(isolated_data_dir: Path) -> None:
    rows = [
        {"id": "google/gemini-3.8-flash", "display_name": "Gemini 3.8 Flash", "supported_parameters": ["tool_choice", "tools"]},
        {"id": "lab/no-tools", "display_name": "No tools", "supported_parameters": ["max_tokens"]},
    ]
    with mock.patch.object(agent_runner.requests, "get", return_value=_FakeHTTPResp(200, {"data": rows})) as fake_get:
        models = agent_runner.list_provider_models("martllm")
    assert models == [{"id": "google/gemini-3.8-flash", "label": "Gemini 3.8 Flash"}]
    assert fake_get.call_args.args == ("https://api.martllm.com/v1/models",)
    assert "Authorization" not in fake_get.call_args.kwargs["headers"]


def test_provider_models_endpoint_lists_live_tool_models_without_key(live_server) -> None:
    port, host_hdr, tok, data_dir = live_server
    auth = {"Host": host_hdr, server.TOKEN_HEADER: tok}
    path = "/settings/provider/models?provider="
    agent_runner.save_provider_config(
        {"provider": "trustedrouter", "api_key": "sk-tr-test-key-777777"}, data_dir=data_dir
    )
    rows = [{"id": f"lab/model-{i}", "name": f"Model {i}", "supported_parameters": ["tools"]} for i in range(600)]
    rows.append({"id": "lab/no-tools", "name": "No tools", "supported_parameters": ["max_tokens"]})
    replies = [_FakeHTTPResp(503, "busy"), _FakeHTTPResp(200, {"data": rows})]

    with mock.patch.object(agent_runner.requests, "get", side_effect=lambda *a, **k: replies.pop(0)) as fake_get:
        assert _req(port, "GET", path + "trustedrouter", {"Host": host_hdr})[0] == 401
        assert json.loads(_req(port, "GET", path + "anthropic", auth)[2])["models"] == []
        assert fake_get.call_count == 0

        assert _req(port, "GET", path + "trustedrouter", auth)[0] == 502
        for _ in range(2):  # a failure is not kept, a list is
            st, _, raw = _req(port, "GET", path + "trustedrouter", auth)
            models = json.loads(raw)["models"]
            assert st == 200 and len(models) == 600
            assert models[0] == {"id": "lab/model-0", "label": "Model 0"}
        assert fake_get.call_count == 2

    assert fake_get.call_args.args == ("https://api.trustedrouter.com/v1/models?output_modalities=text",)
    assert fake_get.call_args.kwargs["headers"] == {"X-Title": "KiCad Pilot"}


def test_agent_runner_gemini_tool_loop(isolated_data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KICAD_PILOT_PLAN_STATE_FILE", str(isolated_data_dir / "plan_state.json"))
    agent_runner.save_provider_config(
        {"provider": "gemini", "api_key": "AIzaSyTestGeminiKey12345", "model": "gemini-2.5-pro"},
        data_dir=isolated_data_dir,
    )
    box = {"reads": 0, "moves": [], "r1_x": 10.0}
    demo_tools = _make_demo_tools(box)
    seen_payloads: list[dict[str, Any]] = []

    responses = [
        _FakeHTTPResp(
            200,
            {
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "role": "model",
                            "parts": [{"functionCall": {"name": "get_board_summary", "args": {}}}],
                        },
                    }
                ]
            },
        ),
        _FakeHTTPResp(
            200,
            {
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "role": "model",
                            "parts": [{"text": "Gemini checked the board summary."}],
                        },
                    }
                ]
            },
        ),
    ]

    def fake_post(url, headers=None, params=None, json=None, timeout=None):
        assert url == "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent"
        assert params == {"key": "AIzaSyTestGeminiKey12345"}
        seen_payloads.append(json)
        return responses.pop(0)

    convo: dict[str, Any] = {"local_id": "c3", "messages": [], "changes": []}
    msg: dict[str, Any] = {"id": "m3", "role": "assistant", "text": "", "reasoning": "", "steps": []}

    with mock.patch.object(agent_runner.requests, "post", side_effect=fake_post):
        async def _run():
            return [
                ch
                async for ch in agent_runner.stream_direct_api(
                    convo,
                    msg,
                    "Check board",
                    data_dir=isolated_data_dir,
                    system_prompt="System.",
                    tools=demo_tools,
                )
            ]

        events = _parse_sse(asyncio.run(_run()))

    assert box["reads"] == 1
    assert msg["text"] == "Gemini checked the board summary."
    # Turn 1 tools must use Gemini functionDeclarations format
    decls = seen_payloads[0]["tools"][0]["functionDeclarations"]
    assert {d["name"] for d in decls} == {"get_board_summary", "move_footprints"}
    # Turn 2 must contain functionResponse part
    last_user_parts = seen_payloads[1]["contents"][-1]["parts"]
    assert last_user_parts[0]["functionResponse"]["name"] == "get_board_summary"
    assert last_user_parts[0]["functionResponse"]["response"]["footprints"] == 1
    assert any(e["type"] == "token" and "Gemini checked" in e["text"] for e in events)


# ---------------------------------------------------------------------------
# 3. Plan Mode filtering, schema hygiene & hard write-lock
# ---------------------------------------------------------------------------


def test_plan_mode_filters_schemas_and_hard_blocks_mutating_calls(
    isolated_data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools.planning import set_plan_mode_state

    monkeypatch.setenv("KICAD_PILOT_PLAN_STATE_FILE", str(isolated_data_dir / "plan_state.json"))
    set_plan_mode_state(True, project_dir=str(isolated_data_dir))
    agent_runner.save_provider_config(
        {"provider": "openai", "api_key": "sk-openai-test-12345678", "model": "gpt-4o"},
        data_dir=isolated_data_dir,
    )

    box = {"reads": 0, "moves": [], "r1_x": 10.0}
    demo_tools = _make_demo_tools(box)

    # 1) Schema builder filters out mutating tools in Plan Mode & strips titles/outputSchema
    all_schemas = agent_runner.build_tool_schemas(demo_tools, plan_mode=False, wire_format="openai")
    plan_schemas = agent_runner.build_tool_schemas(demo_tools, plan_mode=True, wire_format="openai")
    assert {t["function"]["name"] for t in all_schemas} == {"get_board_summary", "move_footprints"}
    assert {t["function"]["name"] for t in plan_schemas} == {"get_board_summary"}
    serialized = json.dumps(all_schemas)
    assert '"title"' not in serialized
    assert '"outputSchema"' not in serialized

    # 2) Even if LLM hallucinates calling `move_footprints` in Plan Mode, hard write-lock blocks it!
    sent_payloads: list[dict[str, Any]] = []
    responses = [
        _FakeHTTPResp(
            200,
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_mut",
                                    "type": "function",
                                    "function": {
                                        "name": "move_footprints",
                                        "arguments": json.dumps({"reference": "R1", "x_mm": 99.0}),
                                    },
                                }
                            ],
                        },
                    }
                ]
            },
        ),
        _FakeHTTPResp(
            200,
            {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Understood, Plan Mode is read-only."}}]},
        ),
    ]

    def fake_post(url, headers=None, params=None, json=None, timeout=None):
        sent_payloads.append(json)
        return responses.pop(0)

    convo: dict[str, Any] = {"local_id": "cp", "messages": [], "changes": []}
    msg: dict[str, Any] = {"id": "mp", "role": "assistant", "text": "", "reasoning": "", "steps": []}

    with mock.patch.object(agent_runner.requests, "post", side_effect=fake_post):
        async def _run():
            return [
                ch
                async for ch in agent_runner.stream_direct_api(
                    convo,
                    msg,
                    "Try moving R1",
                    data_dir=isolated_data_dir,
                    tools=demo_tools,
                )
            ]

        asyncio.run(_run())

    # LLM only received read-only tools in request payload
    assert [t["function"]["name"] for t in sent_payloads[0]["tools"]] == ["get_board_summary"]
    # Mutating tool was NEVER executed
    assert box["moves"] == []
    assert box["r1_x"] == 10.0
    # Tool result sent back to LLM reported blocked_in_plan_mode
    tool_msg = next(m for m in sent_payloads[1]["messages"] if m.get("role") == "tool")
    assert json.loads(tool_msg["content"])["status"] == "blocked_in_plan_mode"


# ---------------------------------------------------------------------------
# 4. Mid-loop cancellation & error handling (with secret redaction)
# ---------------------------------------------------------------------------


def test_agent_runner_mid_loop_cancellation(isolated_data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KICAD_PILOT_PLAN_STATE_FILE", str(isolated_data_dir / "plan_state.json"))
    agent_runner.save_provider_config(
        {"provider": "anthropic", "api_key": "sk-ant-cancel-12345678", "model": "claude-sonnet-4-20250514"},
        data_dir=isolated_data_dir,
    )
    box = {"reads": 0, "moves": [], "r1_x": 10.0}
    demo_tools = _make_demo_tools(box)
    cancel_flag = {"cancelled": False}
    http_calls = {"count": 0}

    def fake_post(url, headers=None, params=None, json=None, timeout=None):
        http_calls["count"] += 1
        # Simulate user clicking Stop right after turn 1 LLM response arrives
        cancel_flag["cancelled"] = True
        return _FakeHTTPResp(
            200,
            {
                "content": [{"type": "tool_use", "id": "tu_c", "name": "get_board_summary", "input": {}}],
                "stop_reason": "tool_use",
            },
        )

    convo: dict[str, Any] = {"local_id": "cc", "messages": [], "changes": []}
    msg: dict[str, Any] = {"id": "mc", "role": "assistant", "text": "", "reasoning": "", "steps": []}

    with mock.patch.object(agent_runner.requests, "post", side_effect=fake_post):
        async def _run():
            return [
                ch
                async for ch in agent_runner.stream_direct_api(
                    convo,
                    msg,
                    "Inspect",
                    data_dir=isolated_data_dir,
                    is_cancelled=lambda: cancel_flag["cancelled"],
                    tools=demo_tools,
                )
            ]

        events = _parse_sse(asyncio.run(_run()))

    assert http_calls["count"] == 1
    assert box["reads"] == 0  # cancelled before tool execution
    assert not any(e["type"] == "error" for e in events)


def test_agent_runner_error_surfacing_and_secret_redaction(isolated_data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KICAD_PILOT_PLAN_STATE_FILE", str(isolated_data_dir / "plan_state.json"))
    secret = "AIzaSyLEAKCHECKSECRET999999"
    agent_runner.save_provider_config(
        {"provider": "gemini", "api_key": secret, "model": "gemini-2.5-pro"},
        data_dir=isolated_data_dir,
    )
    box = {"reads": 0, "moves": [], "r1_x": 10.0}
    demo_tools = _make_demo_tools(box)

    # Case 1: Network exception containing secret in URL -> redacted cleanly
    def boom_conn(*a, **k):
        raise requests.ConnectionError(f"Failed connecting to https://example.com?key={secret}")

    convo: dict[str, Any] = {"local_id": "ce", "messages": [], "changes": []}
    msg: dict[str, Any] = {"id": "me", "role": "assistant", "text": "", "reasoning": "", "steps": []}
    with mock.patch.object(agent_runner.requests, "post", side_effect=boom_conn):
        async def _run1():
            return [
                ch
                async for ch in agent_runner.stream_direct_api(
                    convo, msg, "Hi", data_dir=isolated_data_dir, tools=demo_tools
                )
            ]

        evs1 = _parse_sse(asyncio.run(_run1()))
    errs1 = [e for e in evs1 if e["type"] == "error"]
    assert len(errs1) == 1
    assert secret not in errs1[0]["text"]
    assert "[REDACTED]" in errs1[0]["text"]

    # Case 2: HTTP 401 -> clear actionable auth error
    with mock.patch.object(
        agent_runner.requests,
        "post",
        return_value=_FakeHTTPResp(401, {"error": {"message": "API key not valid"}}),
    ):
        async def _run2():
            return [
                ch
                async for ch in agent_runner.stream_direct_api(
                    convo, msg, "Hi", data_dir=isolated_data_dir, tools=demo_tools
                )
            ]

        evs2 = _parse_sse(asyncio.run(_run2()))
    errs2 = [e for e in evs2 if e["type"] == "error"]
    assert len(errs2) == 1
    assert "401" in errs2[0]["text"]
    assert secret not in errs2[0]["text"]


# ---------------------------------------------------------------------------
# 5. Codex Review Changes parity & ui.html checks
# ---------------------------------------------------------------------------


def test_codex_stream_records_board_diff_for_review_changes(tmp_path: Path) -> None:
    fake_codex = tmp_path / "fake_codex.py"
    fake_codex.write_text(
        'import json\nprint(json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "Done"}}), flush=True)\n',
        encoding="utf-8",
    )
    real_exec = asyncio.create_subprocess_exec
    snaps = [_sim_snap(10.0), _sim_snap(42.5)]

    async def _wrapped_exec(*_cmd, **kwargs):
        return await real_exec(sys.executable, str(fake_codex), **kwargs)

    convo: dict[str, Any] = {"local_id": "codex1", "messages": [], "changes": []}
    msg: dict[str, Any] = {"id": "cm1", "role": "assistant", "text": "", "steps": []}

    with (
        mock.patch.object(server, "CODEX_BIN", "fake-codex"),
        mock.patch.object(server, "_resolve_workspace_cwd", return_value=str(tmp_path)),
        mock.patch.object(server, "_capture_board_snapshot", side_effect=lambda: snaps.pop(0)),
        mock.patch.object(server, "_save_history"),
        mock.patch.object(server, "_cancel_requested", False),
        mock.patch.object(server.asyncio, "create_subprocess_exec", side_effect=_wrapped_exec),
    ):
        async def _run():
            return [ch async for ch in server._stream_codex(convo, msg, "Move R1")]

        events = _parse_sse(asyncio.run(_run()))

    assert msg["text"] == "Done"
    assert len(convo["changes"]) >= 1
    assert convo["changes"][0]["msg_id"] == "cm1"
    assert convo["changes"][0]["can_revert"] is True
    assert any(e["type"] == "changes_updated" and len(e["changes"]) >= 1 for e in events)


def test_ui_html_script_passes_node_check_and_has_byok_controls() -> None:
    html = (ROOT / "ui.html").read_text(encoding="utf-8")
    for needle in (
        'id="apiSettingsBtn"',
        'id="apiSettingsModal"',
        'id="apiProviderSelect"',
        'id="apiKeyInput"',
        'id="apiClearKeyBtn"',
        'id="apiModelInput"',
        'id="apiBaseUrlInput"',
        'id="byokBanner"',
        'id="apiModelList"',
        "/settings/provider",
        "/settings/provider/models",
    ):
        assert needle in html, f"Missing expected BYOK UI element {needle} in ui.html"
    select = html.split('id="apiProviderSelect"', 1)[1].split("</select>", 1)[0]
    assert re.findall(r'<option value="(\w+)"', select) == list(agent_runner.VALID_PROVIDERS)

    m = re.search(r"<script>([\s\S]*?)</script>", html)
    assert m is not None
    with tempfile.NamedTemporaryFile(suffix=".js", mode="w", encoding="utf-8") as f:
        f.write(m.group(1))
        f.flush()
        proc = subprocess.run(["node", "--check", f.name], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"node --check failed:\n{proc.stderr}"


def test_post_chat_dispatches_direct_api_over_http(live_server, monkeypatch: pytest.MonkeyPatch) -> None:
    port, host_hdr, tok, data_dir = live_server
    monkeypatch.setenv("KICAD_PILOT_PLAN_STATE_FILE", str(data_dir / "plan_state.json"))
    agent_runner.save_provider_config(
        {"provider": "openai", "api_key": "sk-openai-http-test-9999", "model": "gpt-4o"},
        data_dir=data_dir,
    )

    def fake_post(url, headers=None, params=None, json=None, timeout=None):
        return _FakeHTTPResp(
            200,
            {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Direct API HTTP OK"}}]},
        )

    with (
        mock.patch.object(agent_runner.requests, "post", side_effect=fake_post),
        mock.patch.object(server, "_capture_board_snapshot", return_value=None),
        mock.patch.object(server, "_resolve_workspace_cwd", return_value=str(data_dir)),
        mock.patch.object(server, "_save_history"),
    ):
        st, hdrs, raw = _req(
            port,
            "POST",
            "/chat",
            {"Host": host_hdr, "Content-Type": "application/json", server.TOKEN_HEADER: tok},
            json.dumps({"message": "hello", "agent": "direct_api"}),
        )

    assert st == 200
    assert "text/event-stream" in hdrs.get("content-type", "")
    events = _parse_sse([raw])
    assert any(e.get("type") == "token" and e.get("text") == "Direct API HTTP OK" for e in events)
    assert any(e.get("type") == "done" for e in events)


def test_real_tool_suite_schema_diet_and_plan_mode_filtering() -> None:
    all_s = agent_runner.build_tool_schemas(plan_mode=False, wire_format="openai")
    plan_s = agent_runner.build_tool_schemas(plan_mode=True, wire_format="openai")
    gemini_s = agent_runner.build_tool_schemas(plan_mode=False, wire_format="gemini")

    assert len(all_s) > 0 and len(gemini_s) == len(all_s)
    assert len(plan_s) < len(all_s)
    assert len(json.dumps(plan_s)) < len(json.dumps(all_s))
    # Verify no mutating tool appears in Plan Mode schema list
    plan_names = {t["function"]["name"] for t in plan_s}
    assert "move_footprints" not in plan_names
    assert "delete_tracks_and_vias" not in plan_names
    assert "outputSchema" not in json.dumps(all_s)

