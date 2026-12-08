"""Tests for the LocalOnlyGuard (Host / Origin / token) protecting the agent launcher."""

from __future__ import annotations

import asyncio
import os
import stat
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from security import TOKEN_COOKIE, LocalOnlyGuard, load_or_create_token  # noqa: E402

TOKEN = "t" * 43
PORT = 8765


class _Recorder:
    """Downstream ASGI app that records whether it was reached (i.e. agent would launch)."""

    def __init__(self) -> None:
        self.calls = 0

    async def __call__(self, scope, receive, send):
        self.calls += 1
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/plain")]})
        await send({"type": "http.response.body", "body": b"ok"})


def _request(guard, path="/chat", method="POST", headers=None, query=b""):
    sent: list[dict] = []

    async def receive():
        return {"type": "http.request", "body": b"{}", "more_body": False}

    async def send(msg):
        sent.append(msg)

    scope = {
        "type": "http",
        "method": method,
        "path": path,
        "query_string": query,
        "headers": [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()],
    }
    asyncio.run(guard(scope, receive, send))
    start = next(m for m in sent if m["type"] == "http.response.start")
    return start["status"], dict((k.decode(), v.decode()) for k, v in start["headers"])


def _guard():
    app = _Recorder()
    return LocalOnlyGuard(app, token=TOKEN, port=PORT, extra_hosts=[], extra_origins=[]), app


GOOD = {"Host": f"127.0.0.1:{PORT}", "X-KiCad-Pilot-Token": TOKEN}


def test_reported_attack_foreign_origin_and_host_is_rejected() -> None:
    guard, app = _guard()
    status, _ = _request(guard, headers={"Host": "evil.example:8765", "Origin": "https://evil.example"})
    assert status == 403
    assert app.calls == 0


def test_dns_rebinding_host_rejected_even_with_token() -> None:
    guard, app = _guard()
    status, _ = _request(guard, headers={**GOOD, "Host": "rebind.attacker.test:8765"})
    assert status == 403 and app.calls == 0


def test_cross_origin_rejected_even_with_token() -> None:
    guard, app = _guard()
    for origin in ("https://evil.example", "null", "http://127.0.0.1:3000", "http://localhost:8766"):
        status, _ = _request(guard, headers={**GOOD, "Origin": origin})
        assert status == 403, origin
    assert app.calls == 0


def test_fetch_metadata_cross_site_rejected() -> None:
    guard, app = _guard()
    for site in ("cross-site", "same-site"):
        status, _ = _request(guard, headers={**GOOD, "Sec-Fetch-Site": site})
        assert status == 403, site
    assert app.calls == 0


def test_missing_or_wrong_token_rejected() -> None:
    guard, app = _guard()
    assert _request(guard, headers={"Host": f"127.0.0.1:{PORT}"})[0] == 401
    assert _request(guard, headers={**GOOD, "X-KiCad-Pilot-Token": "wrong"})[0] == 401
    assert app.calls == 0


def test_valid_local_requests_pass() -> None:
    guard, app = _guard()
    # Plugin (urllib): no Origin, token header.
    assert _request(guard, headers=GOOD)[0] == 200
    # UI (same-origin fetch from WebView).
    for host in (f"127.0.0.1:{PORT}", f"localhost:{PORT}", f"[::1]:{PORT}"):
        origin = f"http://{host}"
        h = {"Host": host, "Origin": origin, "Sec-Fetch-Site": "same-origin", "X-KiCad-Pilot-Token": TOKEN}
        assert _request(guard, headers=h)[0] == 200, host
    # Cookie (images / EventSource).
    h = {"Host": f"127.0.0.1:{PORT}", "Cookie": f"other=1; {TOKEN_COOKIE}={TOKEN}"}
    assert _request(guard, path="/attachments/x.png", method="GET", headers=h)[0] == 200
    assert app.calls == 5


def test_ui_with_query_token_sets_strict_httponly_cookie() -> None:
    guard, _ = _guard()
    status, headers = _request(
        guard, path="/ui", method="GET", headers={"Host": f"127.0.0.1:{PORT}"}, query=f"theme=dark&token={TOKEN}".encode()
    )
    assert status == 200
    cookie = headers["set-cookie"]
    assert cookie.startswith(f"{TOKEN_COOKIE}={TOKEN}")
    assert "HttpOnly" in cookie and "SameSite=Strict" in cookie
    assert headers["referrer-policy"] == "no-referrer"


def test_ui_without_token_rejected() -> None:
    guard, app = _guard()
    assert _request(guard, path="/ui", method="GET", headers={"Host": f"127.0.0.1:{PORT}"})[0] == 401
    assert app.calls == 0


def test_health_is_public_but_still_host_checked() -> None:
    guard, app = _guard()
    assert _request(guard, path="/health", method="GET", headers={"Host": f"127.0.0.1:{PORT}"})[0] == 200
    assert _request(guard, path="/health", method="GET", headers={"Host": "evil.example"})[0] == 403
    assert app.calls == 1


def test_token_file_created_private_and_reused(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("KICAD_PILOT_TOKEN", raising=False)
    p = tmp_path / ".server_token"
    t1 = load_or_create_token(p)
    assert len(t1) >= 32
    assert load_or_create_token(p) == t1
    if os.name == "posix":
        assert stat.S_IMODE(p.stat().st_mode) == 0o600


def test_server_and_clients_are_wired() -> None:
    server_src = (ROOT / "server.py").read_text(encoding="utf-8")
    assert "Middleware(LocalOnlyGuard, token=API_TOKEN, port=PORT)" in server_src
    plugin_src = (ROOT / "plugin" / "kicad_ai_chat_plugin.py").read_text(encoding="utf-8")
    assert "_auth_headers()" in plugin_src and "&token=" in plugin_src
    assert "urllib.request.urlopen(f\"{SERVER_URL}" not in plugin_src
    ui_src = (ROOT / "ui.html").read_text(encoding="utf-8")
    assert "X-KiCad-Pilot-Token" in ui_src
    assert "new EventSource('/events')" not in ui_src
