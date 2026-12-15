"""Security regression tests for LocalSecurityMiddleware and least-privilege CLI execution.

Tests real HTTP requests over a loopback TCP socket (via stdlib http.client + uvicorn) so the exact
wire-level Host, Origin, Referer, Sec-Fetch-Site, Content-Type, cookie, and session token checks are
verified end-to-end with zero extra test dependencies.
"""

from __future__ import annotations

import asyncio
import http.client
import json
import os
import socket
import stat
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import uvicorn  # noqa: E402
import server  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _req(port: int, method: str, path: str, headers: dict[str, str] | None = None, body: str | None = None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    hdrs = dict(headers or {})
    # Pass skip_host=True when caller supplies a spoofed Host header so http.client sends it verbatim on the wire!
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
    set_cookies = [v for k, v in resp.getheaders() if k.lower() == "set-cookie"]
    conn.close()
    return resp.status, resp_hdrs, set_cookies, raw


def _run_with_live_server() -> None:
    port = _free_port()
    orig_port = server.PORT
    server.PORT = port
    cfg = uvicorn.Config(server.app, host="127.0.0.1", port=port, log_level="error")
    srv = uvicorn.Server(cfg)
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    try:
        for _ in range(40):
            if srv.started:
                break
            time.sleep(0.05)
        assert srv.started, "Ephemeral uvicorn test server failed to start"

        tok = server.SESSION_TOKEN
        host_hdr = f"127.0.0.1:{port}"
        valid_json = {"Host": host_hdr, "Content-Type": "application/json", server.TOKEN_HEADER: tok}
        payload = json.dumps({"message": "pwn"})

        # 1. Spoofed Host (DNS rebinding) -> 403 even with valid token
        st, _, _, _ = _req(port, "POST", "/chat", {**valid_json, "Host": f"evil.com:{port}"}, payload)
        assert st == 403, f"Expected 403 on spoofed Host, got {st}"

        # 2. Spoofed Origin (cross-origin browser fetch) -> 403 and NO CORS header
        st, hdrs, _, _ = _req(port, "POST", "/chat", {**valid_json, "Origin": "https://evil.com"}, payload)
        assert st == 403, f"Expected 403 on spoofed Origin, got {st}"
        assert "access-control-allow-origin" not in hdrs

        # 3. Null Origin (sandboxed iframe) -> 403
        st, _, _, _ = _req(port, "POST", "/chat", {**valid_json, "Origin": "null"}, payload)
        assert st == 403, f"Expected 403 on Origin: null, got {st}"

        # 4. Spoofed Referer -> 403
        st, _, _, _ = _req(port, "POST", "/chat", {**valid_json, "Referer": "https://evil.com/exploit.html"}, payload)
        assert st == 403, f"Expected 403 on spoofed Referer, got {st}"

        # 5. Cross-site Sec-Fetch-Site -> 403
        st, _, _, _ = _req(port, "POST", "/chat", {**valid_json, "Sec-Fetch-Site": "cross-site"}, payload)
        assert st == 403, f"Expected 403 on Sec-Fetch-Site: cross-site, got {st}"

        # 6. OPTIONS CORS preflight -> 403
        st, hdrs, _, _ = _req(port, "OPTIONS", "/chat", {"Host": host_hdr, "Origin": "https://evil.com"})
        assert st == 403 and "access-control-allow-origin" not in hdrs

        # 7. Unauthenticated POST /chat -> 401
        st, _, _, _ = _req(port, "POST", "/chat", {"Host": host_hdr, "Content-Type": "application/json"}, payload)
        assert st == 401, f"Expected 401 without token, got {st}"

        # 8. Cookie-only POST /chat and GET /agents -> 401 (no cookies accepted on 127.0.0.1)
        st, _, _, _ = _req(
            port,
            "POST",
            "/chat",
            {"Host": host_hdr, "Content-Type": "application/json", "Cookie": f"kicad_pilot_session={tok}"},
            payload,
        )
        assert st == 401, f"Expected 401 on cookie-only POST, got {st}"
        st, _, _, _ = _req(
            port,
            "GET",
            "/agents",
            {"Host": host_hdr, "Cookie": f"kicad_pilot_session={tok}"},
        )
        assert st == 401, f"Expected 401 on cookie-only GET /agents, got {st}"

        # 9. Non-JSON Content-Type (text/plain simple CSRF) -> 415
        st, _, _, _ = _req(
            port,
            "POST",
            "/chat",
            {"Host": host_hdr, "Content-Type": "text/plain", server.TOKEN_HEADER: tok},
            payload,
        )
        assert st == 415, f"Expected 415 on text/plain POST, got {st}"

        # 10. Unauthenticated GET /, /ui, /agents, /conversations, /mentions -> 401
        for path in ("/", "/ui", "/agents", "/conversations", "/mentions"):
            st, hdrs, cookies, raw = _req(port, "GET", path, {"Host": host_hdr})
            assert st == 401, f"Expected 401 on unauthenticated GET {path}, got {st}"
            assert tok not in raw, f"Session token leaked in 401 body for {path}"
            assert not cookies, f"Expected zero cookies on 401 for {path}"
            if path in ("/", "/ui"):
                assert 'id="tokInput"' in raw, f"Expected token paste input in 401 HTML for {path}"
                assert hdrs.get("x-frame-options") == "DENY"
                assert hdrs.get("cache-control") == "no-store"
        # JSON clients asking for /ui still get JSON 401
        st, _, _, raw = _req(port, "GET", "/ui", {"Host": host_hdr, "Accept": "application/json"})
        assert st == 401 and json.loads(raw).get("ok") is False

        # 11. GET /health returns ONLY minimal liveness payload + code mtime header for stale-server reload
        st, hdrs, _, raw = _req(port, "GET", "/health", {"Host": host_hdr})
        assert st == 200 and json.loads(raw) == {"ok": True, "ready": True}
        assert int(hdrs.get("x-kicad-pilot-code-mtime", "0")) > 0

        # 11b. POST /admin/shutdown requires valid token & Origin
        st, _, _, _ = _req(port, "POST", "/admin/shutdown", {"Host": host_hdr, "Content-Type": "application/json"}, "{}")
        assert st == 401
        st, _, _, _ = _req(
            port,
            "POST",
            "/admin/shutdown",
            {"Host": host_hdr, "Origin": "https://evil.example", "Content-Type": "application/json", server.TOKEN_HEADER: tok},
            "{}",
        )
        assert st == 403
        st, _, _, raw = _req(
            port,
            "POST",
            "/admin/shutdown",
            {"Host": host_hdr, "Content-Type": "application/json", server.TOKEN_HEADER: tok},
            "{}",
        )
        assert st == 200 and json.loads(raw).get("ok") is True

        # 12. Authenticated GET /ui?token=<tok> -> 200, injects meta token, sets ZERO cookies (127.0.0.1 port-sharing safety)
        st, hdrs, cookies, raw = _req(port, "GET", f"/ui?token={tok}", {"Host": host_hdr})
        assert st == 200
        assert f'name="kicad-pilot-token" content="{tok}"' in raw
        assert not cookies, f"Expected zero Set-Cookie headers on 127.0.0.1, got {cookies}"
        assert hdrs.get("x-frame-options") == "DENY"
        assert hdrs.get("x-content-type-options") == "nosniff"
        assert hdrs.get("cache-control") == "no-store"

        # 13. Oversized /attachments/upload -> 413 Payload Too Large
        big_b64 = "A" * (int(server.MAX_UPLOAD_BYTES * 1.45) + 256)
        st, _, _, _ = _req(
            port,
            "POST",
            "/attachments/upload",
            valid_json,
            json.dumps({"name": "huge.png", "data_url": f"data:image/png;base64,{big_b64}"}),
        )
        assert st == 413, f"Expected 413 on oversized upload, got {st}"

        # 14. Attachment path confinement: arbitrary host path rejected, real .attachments file allowed
        assert server._safe_attachment_path("/etc/passwd") is None
        assert server._safe_attachment_path(str(server.BASE_DIR / "server.py")) is None
        tmp_att = server.ATTACHMENTS_DIR / "_sec_test.png"
        tmp_att.write_bytes(b"\x89PNG\r\n\x1a\n")
        try:
            assert server._safe_attachment_path(str(tmp_att)) == tmp_att.resolve()
            st, _, _, _ = _req(port, "GET", "/attachments/_sec_test.png", {"Host": host_hdr})
            assert st == 401, f"Expected 401 on unauthenticated attachment GET, got {st}"
            st, _, _, _ = _req(port, "GET", f"/attachments/_sec_test.png?token={tok}", {"Host": host_hdr})
            assert st == 200, f"Expected 200 on token-authenticated attachment GET, got {st}"
        finally:
            tmp_att.unlink(missing_ok=True)

        # 15. Authenticated GET /agents and POST /chat/cancel -> 200
        st, _, _, raw = _req(port, "GET", "/agents", {"Host": host_hdr, server.TOKEN_HEADER: tok})
        assert st == 200 and "agents" in json.loads(raw)

        st, _, _, raw = _req(port, "POST", "/chat/cancel", {"Host": host_hdr, server.TOKEN_HEADER: tok})
        assert st == 200 and json.loads(raw).get("ok") is True
    finally:
        srv.should_exit = True
        t.join(timeout=3)
        server.PORT = orig_port


def test_session_token_file_permissions() -> None:
    if os.name == "posix":
        st = os.stat(server.BASE_DIR / ".session_token")
        mode = stat.S_IMODE(st.st_mode)
        assert mode == 0o600, f"Expected 0600 on .session_token, got {oct(mode)}"


def test_no_unsafe_permission_bypass_by_default() -> None:
    assert server.ALLOW_UNSAFE_PERMISSIONS is False, "ALLOW_UNSAFE_PERMISSIONS must default to False!"

    captured_cmds: list[list[str]] = []

    class _FakeStream:
        def __aiter__(self):
            return self
        async def __anext__(self):
            raise StopAsyncIteration
        async def read(self):
            return b""

    class _FakeProc:
        stdout = _FakeStream()
        stderr = _FakeStream()
        returncode = 0
        async def wait(self):
            return 0

    orig_exec = asyncio.create_subprocess_exec
    orig_claude, orig_agy, orig_codex = server.CLAUDE_BIN, server.AGY_BIN, server.CODEX_BIN
    orig_snap = server._capture_board_snapshot

    async def _fake_exec(*cmd, **kwargs):
        captured_cmds.append(list(cmd))
        return _FakeProc()

    try:
        asyncio.create_subprocess_exec = _fake_exec  # type: ignore[assignment]
        server.CLAUDE_BIN = "/usr/bin/fake-claude"
        server.AGY_BIN = "/usr/bin/fake-agy"
        server.CODEX_BIN = "/usr/bin/fake-codex"
        server._capture_board_snapshot = lambda: None

        async def _run():
            convo = {"local_id": "t", "messages": [], "changes": []}
            msg = {"id": "m1", "role": "assistant", "text": "", "steps": []}
            async for _ in server._stream_claude(convo, msg, "check drc", "sonnet"):
                pass
            async for _ in server._stream_agy(convo, msg, "check drc", "gemini-4-hydrogen-low"):
                pass
            async for _ in server._stream_codex(convo, msg, "check drc"):
                pass

        asyncio.run(_run())
    finally:
        asyncio.create_subprocess_exec = orig_exec
        server.CLAUDE_BIN, server.AGY_BIN, server.CODEX_BIN = orig_claude, orig_agy, orig_codex
        server._capture_board_snapshot = orig_snap

    assert len(captured_cmds) == 3, f"Expected 3 subprocess calls, got {len(captured_cmds)}"
    claude_cmd, agy_cmd, codex_cmd = captured_cmds

    for name, cmd in (("claude", claude_cmd), ("agy", agy_cmd), ("codex", codex_cmd)):
        assert "--dangerously-skip-permissions" not in cmd, f"{name} MUST NOT pass --dangerously-skip-permissions by default!"

    assert "--tools" in claude_cmd and "Read" in claude_cmd
    assert "--allowedTools" in claude_cmd and "mcp__kicad-pilot__*" in claude_cmd
    assert "--disallowedTools" in claude_cmd and "Bash" in claude_cmd
    assert "--sandbox" in agy_cmd
    assert "--sandbox" in codex_cmd and "read-only" in codex_cmd


if __name__ == "__main__":
    _run_with_live_server()
    test_session_token_file_permissions()
    test_no_unsafe_permission_bypass_by_default()
    print("ALL_WIRE_SECURITY_TESTS_PASSED")
