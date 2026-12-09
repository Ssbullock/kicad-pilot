"""Regression tests for Issue #5: asyncio StreamReader 64 KiB line limit on large stream-json lines."""

from __future__ import annotations

import ast
import asyncio
import json
import sys
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import server  # noqa: E402


def test_all_subprocess_exec_calls_pass_stream_limit() -> None:
    """Every asyncio.create_subprocess_exec in server.py must set limit=SUBPROCESS_STREAM_LIMIT."""
    src = (ROOT / "server.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    calls = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "create_subprocess_exec"
        ):
            calls.append(node)

    assert len(calls) == 3, f"Expected 3 create_subprocess_exec call sites, found {len(calls)}"
    assert server.SUBPROCESS_STREAM_LIMIT >= 64 * 1024 * 1024

    for call in calls:
        limit_kw = next((kw for kw in call.keywords if kw.arg == "limit"), None)
        assert limit_kw is not None, f"Line {call.lineno}: missing limit= kwarg"
        assert (
            isinstance(limit_kw.value, ast.Name) and limit_kw.value.id == "SUBPROCESS_STREAM_LIMIT"
        ), f"Line {call.lineno}: expected limit=SUBPROCESS_STREAM_LIMIT"


def test_stream_claude_handles_line_exceeding_64kib(tmp_path: Path) -> None:
    """_stream_claude must read single stream-json lines well over asyncio's 64 KiB default."""
    # Emit a >256 KiB single-line JSON event (like a full .kicad_sch tool result), then a final result.
    big_payload = "X" * (256 * 1024)
    fake_cli = tmp_path / "fake_claude.py"
    fake_cli.write_text(
        "import json, sys\n"
        f"big = {big_payload!r}\n"
        'print(json.dumps({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "content": big}]}}), flush=True)\n'
        'print(json.dumps({"type": "result", "result": "Sheet reviewed cleanly."}), flush=True)\n',
        encoding="utf-8",
    )

    # Create a tiny wrapper executable so create_subprocess_exec(*cmd) runs python3 fake_cli.py
    real_exec = asyncio.create_subprocess_exec

    async def _wrapped_exec(*cmd, **kwargs):
        assert kwargs.get("limit") == server.SUBPROCESS_STREAM_LIMIT
        return await real_exec(sys.executable, str(fake_cli), **{k: v for k, v in kwargs.items()})

    async def _run() -> list[str]:
        convo: dict = {"id": "test-convo", "messages": []}
        assistant_msg: dict = {"role": "assistant", "text": "", "steps": []}
        chunks: list[str] = []
        with (
            mock.patch.object(server, "CLAUDE_BIN", "fake-claude"),
            mock.patch.object(server, "_ensure_runtime_mcp_config"),
            mock.patch.object(server, "_resolve_workspace_cwd", return_value=str(tmp_path)),
            mock.patch.object(server.asyncio, "create_subprocess_exec", side_effect=_wrapped_exec),
        ):
            async for chunk in server._stream_claude(convo, assistant_msg, "review sheet", "sonnet"):
                chunks.append(chunk)
        return chunks

    chunks = asyncio.run(_run())
    assert any("Sheet reviewed cleanly." in c for c in chunks), f"Unexpected chunks: {chunks}"
    assert not any("Separator is found" in c for c in chunks)
