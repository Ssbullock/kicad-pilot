"""Model/effort selection, CLI model discovery parsing and Codex resume argv."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import server  # noqa: E402

CODEX_SAMPLE = {
    "models": [
        {"slug": "gpt-a", "display_name": "GPT A", "description": "d", "default_reasoning_level": "medium",
         "visibility": "list",
         "supported_reasoning_levels": [{"effort": "low"}, {"effort": "medium"}, {"effort": "ultra"}]},
        {"slug": "gpt-hidden", "display_name": "Hidden", "visibility": "hide",
         "supported_reasoning_levels": [{"effort": "low"}]},
        {"slug": "--evil", "display_name": "Evil", "visibility": "list", "supported_reasoning_levels": []},
    ]
}


def test_parse_codex_models() -> None:
    models = server._parse_codex_models(CODEX_SAMPLE)
    assert [m["id"] for m in models] == ["default", "gpt-a"]
    a = models[1]
    assert a["label"] == "GPT A" and a["default_effort"] == "medium"
    assert a["efforts"] == ["low", "medium"]  # "ultra" is outside the allowed set


AGY_SAMPLE = (
    "Fetching available models...\n"
    "gemini-4-neon-high\tGemini 4 Neon (High)\ngemini-4-neon-xhigh\tGemini 4 Neon (XHigh)\n"
    "gemini-4-neon-low\tGemini 4 Neon (Low)\ngemini-4-neon-medium\tGemini 4 Neon (Medium)\n"
    "gemini-4-carbon-high\tGemini 4 Carbon (High)\ngemini-4-carbon-low\tGemini 4 Carbon (Low)\n"
    "gemini-pro-orchestrator\tOrchestrator (Carbon)\ngemini-pro-orchestrator-neon\tOrchestrator (Neon)\n"
)


def test_parse_agy_models_groups_efforts() -> None:
    out = {m["id"]: m for m in server._parse_agy_models(AGY_SAMPLE)}
    assert list(out) == ["gemini-4-neon", "gemini-4-carbon", "gemini-pro-orchestrator", "gemini-pro-orchestrator-neon"]
    neon = out["gemini-4-neon"]
    assert neon["label"] == "Gemini 4 Neon" and neon["efforts"] == ["low", "medium", "high", "xhigh"]
    assert neon["default_effort"] == "medium"
    assert out["gemini-4-carbon"]["efforts"] == ["low", "high"] and out["gemini-4-carbon"]["default_effort"] == "high"
    assert out["gemini-pro-orchestrator"]["efforts"] == [] and out["gemini-pro-orchestrator"]["default_effort"] is None


def test_agy_model_args() -> None:
    with mock.patch.dict(server._discovered, {"agy": server._parse_agy_models(AGY_SAMPLE)}):
        assert server._agy_model_args("gemini-4-neon", "high") == ("gemini-4-neon-high", None)
        assert server._agy_model_args("gemini-4-neon", None) == ("gemini-4-neon-medium", None)
        assert server._agy_model_args("gemini-4-carbon", "max") == ("gemini-4-carbon-high", None)  # unsupported -> default
        assert server._agy_model_args("gemini-pro-orchestrator", "low") == ("gemini-pro-orchestrator", "low")
        assert server._agy_model_args("custom-model", None) == ("custom-model", None)
    assert server._agy_model_args("gemini-4-hydrogen", "xhigh") == ("gemini-4-hydrogen-xhigh", None)  # static fallback


def _write_cache(path: Path, data) -> None:
    path.write_text(json.dumps(data))


def test_models_cache_guarded_and_used_at_startup(tmp_path: Path) -> None:
    good = server._m("gpt-a", "A", efforts=["low"], default_effort="low")
    cache = tmp_path / "c.json"
    _write_cache(cache, {"codex": [good, {"id": "--x", "efforts": []}, "junk", {**good, "id": "b", "efforts": ["bogus"]}],
                         "agy": "nope"})
    with mock.patch.object(server, "MODELS_CACHE_FILE", cache), mock.patch.dict(server._discovered, clear=True), \
            mock.patch.dict(server.os.environ, {"KICAD_PILOT_SKIP_MODEL_DISCOVERY": ""}), \
            mock.patch("threading.Thread"):
        server._start_model_discovery()
        assert server._discovered == {"codex": [good]}
    _write_cache(cache, ["not", "a", "dict"])
    with mock.patch.object(server, "MODELS_CACHE_FILE", cache):
        assert server._load_models_cache() == {}


def test_providers_payload_shape() -> None:
    ps = {p["id"]: p for p in server._providers_payload()}
    assert set(ps) == {"claude", "codex", "agy"}
    assert [m["id"] for m in ps["claude"]["models"]] == ["fable", "opus", "sonnet", "haiku"]
    assert all(m["default_effort"] is None for m in ps["claude"]["models"])
    assert ps["codex"]["models"][0]["id"] == "default"


def test_parse_agent_valid_and_legacy() -> None:
    assert server._parse_agent("claude:opus", "high") == ("claude", "opus", "high")
    assert server._parse_agent("claude:claude-opus-4-1", None) == ("claude", "claude-opus-4-1", None)
    assert server._parse_agent("codex:gpt-a:x", "MAX") == ("codex", "gpt-a:x", "max")  # split on first colon
    assert server._parse_agent("codex:default", None) == ("codex", "", None)
    assert server._parse_agent("agy:smart", None) == ("agy", "gemini-4-neon-medium", None)
    assert server._parse_agent("deep", None) == ("agy", "gemini-4-neon-high", None)
    assert server._parse_agent("fast", None)[1] == "gemini-4-hydrogen-low"
    assert server._parse_agent("agy:gemini-4-neon", "high") == ("agy", "gemini-4-neon", "high")  # grouped form
    assert server._parse_agent("agy:gemini-4-neon-medium", None) == ("agy", "gemini-4-neon-medium", None)  # old full id


def test_agents_endpoint_legacy_map() -> None:
    import json as _json
    body = _json.loads(asyncio.run(server.list_agents(None)).body)
    leg = body["legacy"]
    assert leg["agy:smart"] == {"agent": "agy:gemini-4-neon", "effort": "medium"}
    assert leg["agy:deep"] == {"agent": "agy:gemini-4-neon", "effort": "high"}
    assert leg["agy:fast"] == {"agent": "agy:gemini-4-hydrogen", "effort": "low"}
    assert leg["claude:opus"] == {"agent": "claude:opus", "effort": None}
    assert leg["codex:default"] == {"agent": "codex:default", "effort": None}


def test_parse_agent_rejects_injection() -> None:
    assert server._parse_agent("claude:--dangerously-skip-permissions", None) == ("claude", "sonnet", None)
    assert server._parse_agent("agy:-x", None)[1] == "gemini-4-neon"
    assert server._parse_agent("codex:--oss", None)[1] == ""
    assert server._parse_agent("evil:model", None)[0] == server.PROFILE_BY_ID[server.DEFAULT_PROFILE_ID]["provider"]
    assert server._parse_agent("claude:a b", None)[1] == "sonnet"
    assert server._parse_agent("claude:sonnet", "extreme")[2] is None
    assert server._parse_agent("claude:sonnet", ["high"])[2] is None


def _run_stream(gen_fn, convo: dict, tmp_path: Path, events: list[dict] | None = None):
    """Run a _stream_* generator against a fake CLI; return (argv captured, convo)."""
    captured: list[str] = []
    fake = tmp_path / "fake.py"
    fake.write_text(
        "import json\n"
        + "".join(f"print(json.dumps({e!r}), flush=True)\n" for e in (events or []))
    )
    real_exec = asyncio.create_subprocess_exec

    async def _exec(*cmd, **kw):
        captured.extend(cmd)
        return await real_exec(sys.executable, str(fake), **kw)

    async def _go():
        msg = {"role": "assistant", "text": "", "steps": []}
        with (
            mock.patch.object(server, "CLAUDE_BIN", "claude"), mock.patch.object(server, "CODEX_BIN", "codex"),
            mock.patch.object(server, "AGY_BIN", "agy"), mock.patch.object(server, "_ensure_runtime_mcp_config"),
            mock.patch.object(server, "_resolve_workspace_cwd", return_value=str(tmp_path)),
            mock.patch.object(server.asyncio, "create_subprocess_exec", side_effect=_exec),
        ):
            async for _ in gen_fn(convo, msg):
                pass

    asyncio.run(_go())
    return captured


def test_claude_and_agy_argv_effort(tmp_path: Path) -> None:
    argv = _run_stream(lambda c, m: server._stream_claude(c, m, "hi", "opus", "high"), {"claude_session_id": "S"}, tmp_path)
    assert argv[argv.index("--model") + 1] == "opus"
    assert argv[argv.index("--effort") + 1] == "high"
    assert "--resume" in argv
    argv = _run_stream(lambda c, m: server._stream_claude(c, m, "hi", "opus", None), {}, tmp_path)
    assert "--effort" not in argv
    argv = _run_stream(lambda c, m: server._stream_agy(c, m, "hi", "gemini-x", "low"), {}, tmp_path)
    assert argv[argv.index("--model") + 1] == "gemini-x" and argv[argv.index("--effort") + 1] == "low"
    argv = _run_stream(lambda c, m: server._stream_agy(c, m, "hi", "gemini-4-neon", "high"), {}, tmp_path)
    assert argv[argv.index("--model") + 1] == "gemini-4-neon-high" and "--effort" not in argv


def test_codex_argv_new_and_resume() -> None:
    new = server._codex_argv("codex", "P", "gpt-a", "high", None, False)
    assert new == ["codex", "exec", "--sandbox", "read-only", "-m", "gpt-a", "-c", "model_reasoning_effort=high", "--json", "--", "P"]
    assert "-m" not in server._codex_argv("codex", "P", "", None, None, False)
    res = server._codex_argv("codex", "P", "", "low", "T1", False)
    assert res[:5] == ["codex", "exec", "--sandbox", "read-only", "resume"] and res[-3:] == ["--", "T1", "P"]
    assert "--sandbox" not in server._codex_argv("codex", "P", "", None, "T1", True)


def _resume_stream(tmp_path: Path, events: list[dict], cancel: bool = False) -> dict:
    convo = {"codex_thread_id": "abc-123"}
    with mock.patch.object(server, "_cancel_requested", cancel):
        _run_stream(lambda c, m: server._stream_codex(c, m, "hi", "", None), convo, tmp_path, events)
    return convo


def test_codex_thread_id_captured_and_resumed(tmp_path: Path) -> None:
    convo: dict = {}
    _run_stream(lambda c, m: server._stream_codex(c, m, "hi", "", None), convo, tmp_path,
                [{"type": "thread.started", "thread_id": "abc-123"},
                 {"type": "item.completed", "item": {"type": "agent_message", "text": "ok"}}])
    assert convo["codex_thread_id"] == "abc-123"
    argv = _run_stream(lambda c, m: server._stream_codex(c, m, "hi", "", None), convo, tmp_path,
                       [{"type": "item.completed", "item": {"type": "agent_message", "text": "ok"}}])
    assert "resume" in argv and "abc-123" in argv


def test_codex_thread_id_cleared_only_when_session_gone(tmp_path: Path) -> None:
    assert _resume_stream(tmp_path, [{"type": "error", "message": "no rollout found for thread id abc-123"}])["codex_thread_id"] is None
    assert _resume_stream(tmp_path, [{"type": "error", "message": "No saved session found with ID abc"}])["codex_thread_id"] is None


def test_codex_thread_id_kept_on_transient_error_and_cancel(tmp_path: Path) -> None:
    assert _resume_stream(tmp_path, [{"type": "error", "message": "429 Too Many Requests"}])["codex_thread_id"] == "abc-123"
    assert _resume_stream(tmp_path, [])["codex_thread_id"] == "abc-123"  # (fake exits 0, nothing to clear)
    # cancelled run that also reports a not-found style error must still keep the id
    assert _resume_stream(tmp_path, [{"type": "error", "message": "thread not found"}], cancel=True)["codex_thread_id"] == "abc-123"


def test_refresh_models_groups_and_caches(tmp_path: Path) -> None:
    cache = tmp_path / "c.json"
    if sys.platform.startswith("win"):
        fake = tmp_path / "agy.cmd"
        fake.write_text(
            f'@echo off\r\n"{sys.executable}" -c "print(\'m-low\\tM (Low)\\nm-high\\tM (High)\')"\r\n',
            encoding="utf-8",
        )
    else:
        fake = tmp_path / "agy"
        fake.write_text("#!/bin/sh\nprintf 'm-low\\tM (Low)\\nm-high\\tM (High)\\n'\n", encoding="utf-8")
        fake.chmod(0o755)
    with mock.patch.object(server, "MODELS_CACHE_FILE", cache), mock.patch.object(server, "AGY_BIN", str(fake)), \
            mock.patch.object(server, "CODEX_BIN", None), mock.patch.dict(server._discovered, clear=True):
        server._refresh_models_sync()
        assert server._discovered["agy"][0]["efforts"] == ["low", "high"]
        assert json.loads(cache.read_text(encoding="utf-8"))["agy"][0]["id"] == "m"
