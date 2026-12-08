"""Tests for the LocalOnlyGuard (Host / Origin / token) protecting the agent launcher."""

from __future__ import annotations

import asyncio
import os
import stat
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from security import LocalOnlyGuard, load_or_create_token  # noqa: E402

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
    # Query token (<img src>, EventSource).
    h = {"Host": f"127.0.0.1:{PORT}"}
    assert _request(guard, path="/attachments/x.png", method="GET", headers=h, query=f"token={TOKEN}".encode())[0] == 200
    assert app.calls == 5


def test_ui_with_query_token_no_cookie_and_no_referrer() -> None:
    guard, _ = _guard()
    status, headers = _request(
        guard, path="/ui", method="GET", headers={"Host": f"127.0.0.1:{PORT}"}, query=f"theme=dark&token={TOKEN}".encode()
    )
    assert status == 200
    assert "set-cookie" not in headers
    assert headers["referrer-policy"] == "no-referrer"
    assert headers["cache-control"] == "no-store"


def test_cookie_is_not_a_credential() -> None:
    # Cookies on 127.0.0.1 are shared across ports -> must never authenticate.
    guard, app = _guard()
    h = {"Host": f"127.0.0.1:{PORT}", "Cookie": f"kicad_pilot_token={TOKEN}"}
    assert _request(guard, headers=h)[0] == 401
    assert app.calls == 0


def test_any_matching_token_source_is_accepted() -> None:
    # A stale header/query value must not shadow a valid one.
    guard, _ = _guard()
    h = {"Host": f"127.0.0.1:{PORT}", "X-KiCad-Pilot-Token": "stale"}
    assert _request(guard, headers=h, query=f"token=old&token={TOKEN}".encode())[0] == 200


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
    assert not list(tmp_path.glob("*.tmp"))


def test_truncated_token_file_is_replaced(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("KICAD_PILOT_TOKEN", raising=False)
    p = tmp_path / ".server_token"
    p.write_text("short", encoding="utf-8")
    tok = load_or_create_token(p)
    assert len(tok) >= 32 and p.read_text(encoding="utf-8").strip() == tok


def test_concurrent_first_start_agrees_on_one_token(tmp_path, monkeypatch) -> None:
    # PCB and Schematic panels may both spawn server.py on first run.
    import subprocess

    monkeypatch.delenv("KICAD_PILOT_TOKEN", raising=False)
    p = tmp_path / ".server_token"
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); from pathlib import Path;"
        "from security import load_or_create_token; print(load_or_create_token(Path(sys.argv[2])))"
    )
    env = {k: v for k, v in os.environ.items() if k != "KICAD_PILOT_TOKEN"}
    procs = [
        subprocess.Popen([sys.executable, "-c", code, str(ROOT), str(p)], stdout=subprocess.PIPE, text=True, env=env)
        for _ in range(8)
    ]
    tokens = {pr.communicate(timeout=30)[0].strip() for pr in procs}
    assert len(tokens) == 1
    assert tokens == {p.read_text(encoding="utf-8").strip()}


def test_server_and_clients_are_wired() -> None:
    server_src = (ROOT / "server.py").read_text(encoding="utf-8")
    assert "Middleware(LocalOnlyGuard, token=API_TOKEN, port=PORT)" in server_src
    plugin_src = (ROOT / "plugin" / "kicad_ai_chat_plugin.py").read_text(encoding="utf-8")
    assert "_auth_headers()" in plugin_src and "&token=" in plugin_src
    assert '_open_url(f"{SERVER_URL}/dock-bridge/heartbeat' in plugin_src
    # /health is public: never send the token to whatever happens to own the port.
    assert 'urlopen(f"{SERVER_URL}/health"' in plugin_src
    ui_src = (ROOT / "ui.html").read_text(encoding="utf-8")
    assert "X-KiCad-Pilot-Token" in ui_src
    assert "new EventSource('/events')" not in ui_src
    assert "esc(a.url)" not in ui_src and "authUrl(a.url)" in ui_src
    assert "html.escape(API_TOKEN" in server_src
