"""Local-only access guard for the KiCad Pilot HTTP server.

The chat backend can spawn coding agents (Claude Code / Antigravity) with
``--dangerously-skip-permissions``.  Binding to 127.0.0.1 is NOT enough to keep
that away from the outside world: any web page open in the user's browser can
send requests to ``http://127.0.0.1:<port>`` (CSRF), and a malicious DNS name
that re-binds to 127.0.0.1 can even read the responses (DNS rebinding).

This module provides a dependency-free ASGI middleware that enforces three
independent checks on every HTTP/WebSocket request:

1. **Host allow-list** – the ``Host`` header must name a loopback address
   (``127.0.0.1``, ``localhost``, ``[::1]``) on our port.  Defeats DNS rebinding.
2. **Origin / Fetch-Metadata** – if the browser reports an ``Origin`` it must
   be our own origin; ``Sec-Fetch-Site`` must be ``same-origin`` or ``none``.
   Defeats classic CSRF from other sites and from other localhost ports.
3. **Secret token** – every endpoint except ``/health`` requires a random
   per-install token, delivered as ``X-KiCad-Pilot-Token`` header, an
   ``HttpOnly; SameSite=Strict`` cookie, or a ``token`` query parameter.
   The token lives in a 0600 file next to ``server.py`` that only the
   KiCad plugin (same user) reads.  Defense in depth for browsers that do not
   send Origin / Fetch-Metadata headers and for other local users.
"""

from __future__ import annotations

import hmac
import json
import os
import secrets
from http.cookies import SimpleCookie
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable
from urllib.parse import parse_qs

TOKEN_HEADER = "x-kicad-pilot-token"
TOKEN_COOKIE = "kicad_pilot_token"
TOKEN_QUERY = "token"
TOKEN_ENV = "KICAD_PILOT_TOKEN"

LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "[::1]")
# Endpoints reachable without the token (still subject to Host/Origin checks).
PUBLIC_PATHS = frozenset({"/health"})
# Fetch-Metadata values that are acceptable for this single-origin app.
ALLOWED_FETCH_SITES = frozenset({"same-origin", "none"})

Scope = dict[str, Any]
Receive = Callable[[], Awaitable[dict[str, Any]]]
Send = Callable[[dict[str, Any]], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


# ---------------------------------------------------------------------------
# Token storage
# ---------------------------------------------------------------------------

def _write_private_file(path: Path, text: str) -> None:
    """Create/overwrite ``path`` with owner-only permissions (0600 on POSIX)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    fd = os.open(str(tmp), flags, 0o600)
    try:
        os.write(fd, text.encode("utf-8"))
    finally:
        os.close(fd)
    os.replace(str(tmp), str(path))
    try:
        os.chmod(str(path), 0o600)
    except OSError:
        pass


def load_or_create_token(path: Path) -> str:
    """Return the API token: ``$KICAD_PILOT_TOKEN`` > existing file > newly generated."""
    env_tok = os.environ.get(TOKEN_ENV, "").strip()
    if env_tok:
        return env_tok
    try:
        existing = path.read_text(encoding="utf-8").strip()
        if len(existing) >= 32:
            return existing
    except OSError:
        pass
    token = secrets.token_urlsafe(32)
    _write_private_file(path, token)
    return token


# ---------------------------------------------------------------------------
# Allow-lists
# ---------------------------------------------------------------------------

def _split_env_list(name: str) -> list[str]:
    return [p.strip().lower() for p in os.environ.get(name, "").split(",") if p.strip()]


def build_allowed_hosts(port: int, extra: Iterable[str] = ()) -> frozenset[str]:
    hosts: set[str] = set()
    for h in LOOPBACK_HOSTS:
        hosts.add(h)
        hosts.add(f"{h}:{port}")
    for h in extra:
        hosts.add(h.lower())
    return frozenset(hosts)


def build_allowed_origins(port: int, extra: Iterable[str] = ()) -> frozenset[str]:
    origins = {f"http://{h}:{port}" for h in LOOPBACK_HOSTS}
    if port == 80:
        origins |= {f"http://{h}" for h in LOOPBACK_HOSTS}
    for o in extra:
        origins.add(o.lower().rstrip("/"))
    return frozenset(origins)


# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------

def _headers(scope: Scope) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in scope.get("headers") or []:
        key = k.decode("latin-1").lower()
        # Duplicate security headers are suspicious; keep the first, mark conflict.
        if key in out and out[key] != v.decode("latin-1"):
            out[key] = "\x00conflict"
        else:
            out.setdefault(key, v.decode("latin-1"))
    return out


def _consteq(a: str, b: str) -> bool:
    return bool(a) and bool(b) and hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


class LocalOnlyGuard:
    """Pure-ASGI middleware enforcing Host, Origin/Fetch-Metadata and token checks.

    Usage with Starlette::

        Starlette(routes=..., middleware=[Middleware(LocalOnlyGuard, token=TOKEN, port=PORT)])
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        token: str,
        port: int,
        extra_hosts: Iterable[str] | None = None,
        extra_origins: Iterable[str] | None = None,
        public_paths: Iterable[str] = PUBLIC_PATHS,
    ) -> None:
        if not token or len(token) < 16:
            raise ValueError("LocalOnlyGuard requires a non-trivial token")
        self.app = app
        self.token = token
        self.port = int(port)
        if extra_hosts is None:
            extra_hosts = _split_env_list("KICAD_PILOT_ALLOWED_HOSTS")
        if extra_origins is None:
            extra_origins = _split_env_list("KICAD_PILOT_ALLOWED_ORIGINS")
        self.allowed_hosts = build_allowed_hosts(self.port, extra_hosts)
        self.allowed_origins = build_allowed_origins(self.port, extra_origins)
        self.public_paths = frozenset(public_paths)

    # -- checks ---------------------------------------------------------------

    def _check_host(self, headers: dict[str, str]) -> str | None:
        host = headers.get("host", "").strip().lower()
        if not host or host not in self.allowed_hosts:
            return "Forbidden: unexpected Host header"
        return None

    def _check_origin(self, headers: dict[str, str]) -> str | None:
        origin = headers.get("origin")
        if origin is not None:
            # "null" (sandboxed iframes, file://, data:) is never acceptable.
            if origin.strip().lower().rstrip("/") not in self.allowed_origins:
                return "Forbidden: cross-origin request"
        site = headers.get("sec-fetch-site")
        if site is not None and site.strip().lower() not in ALLOWED_FETCH_SITES:
            return "Forbidden: cross-site request"
        return None

    def _token_from_request(self, scope: Scope, headers: dict[str, str]) -> tuple[str, str]:
        """Return (token, source) where source is header|cookie|query|''."""
        hdr = headers.get(TOKEN_HEADER, "")
        if hdr:
            return hdr.strip(), "header"
        raw_cookie = headers.get("cookie", "")
        if raw_cookie:
            try:
                c = SimpleCookie()
                c.load(raw_cookie)
                if TOKEN_COOKIE in c:
                    return c[TOKEN_COOKIE].value, "cookie"
            except Exception:
                pass
        qs = scope.get("query_string") or b""
        if qs:
            vals = parse_qs(qs.decode("latin-1")).get(TOKEN_QUERY)
            if vals:
                return vals[0], "query"
        return "", ""

    # -- ASGI -----------------------------------------------------------------

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        headers = _headers(scope)
        err = self._check_host(headers) or self._check_origin(headers)
        if err:
            await self._deny(scope, receive, send, 403, err)
            return

        path = scope.get("path") or "/"
        supplied, source = self._token_from_request(scope, headers)
        authed = _consteq(supplied, self.token)
        if not authed and path not in self.public_paths:
            await self._deny(scope, receive, send, 401, "Unauthorized: missing or invalid KiCad Pilot token")
            return

        set_cookie = authed and source in ("query", "header") and scope.get("type") == "http"

        async def send_wrapper(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                hdrs = list(message.get("headers") or [])
                hdrs.append((b"referrer-policy", b"no-referrer"))
                hdrs.append((b"x-content-type-options", b"nosniff"))
                hdrs.append((b"x-frame-options", b"DENY"))
                hdrs.append((b"cross-origin-resource-policy", b"same-origin"))
                if set_cookie:
                    cookie = f"{TOKEN_COOKIE}={self.token}; Path=/; HttpOnly; SameSite=Strict"
                    hdrs.append((b"set-cookie", cookie.encode("latin-1")))
                message = {**message, "headers": hdrs}
            await send(message)

        await self.app(scope, receive, send_wrapper)

    @staticmethod
    async def _deny(scope: Scope, receive: Receive, send: Send, status: int, reason: str) -> None:
        if scope.get("type") == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        body = json.dumps({"ok": False, "error": reason}).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                    (b"cache-control", b"no-store"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


def is_loopback_bind(host: str) -> bool:
    return host.strip().lower() in ("127.0.0.1", "localhost", "::1", "[::1]")
