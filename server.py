"""KiCad Pilot — Fast local HTTP + SSE backend bridging KiCad's docked AI Chat panel to ANY agent.

Features:
- BYO Agent Switcher: Claude Code (`claude`), OpenAI Codex (`codex`), and Antigravity (`agy`)
- Live KiCad 9/10 IPC + Schematic + Datasheet + Spatial Vision + Rust A* Autorouting MCP tools
- Live `@mentions` API (`GET /mentions`) returning board footprints, nets, `@DRC`, `@unrouted`
- True Cursor-style Review Changes: click to highlight live, Approve/Reject/Accept All/Reject All
  with exact before/after live IPC board & schematic snapshots
- Persistent conversation history (`.conversations.json`)
"""

from __future__ import annotations

import asyncio
import atexit
import base64
import contextlib
import hmac
import inspect
import json
import math
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any, AsyncIterator

import uvicorn
import agent_runner
from kipy.util.units import to_mm
from tools.ipc_client import (
    KICAD_CLI,
    connect,
    fp_by_ref,
    get_board_file_path,
    highlight_items_on_pcb_and_schematic,
    normalize_net_name,
    resolve_net_name,
    temp_board_snapshot,
)
from tools.snapshots import (
    MUTATING_KICAD_TOOLS,
    MUTATING_SCHEMATIC_TOOLS,
    apply_revert_on_board as _apply_revert_on_board,
    build_batch_revert_context as _build_batch_revert_context,
    capture_board_snapshot as _capture_board_snapshot,
    compute_revert_payload as _compute_revert_payload,
    decompose_revert_into_changes as _decompose_revert_into_changes,
    filter_change_for_batch_revert as _filter_change_for_batch_revert,
    has_pcb_revert_data as _has_pcb_revert_data,
    has_revert_data as _has_revert_data,
    is_change_reverted_on_board as _is_change_reverted_on_board,
    pop_latest_journal_revert as _pop_latest_journal_revert,
    refill_live_board_zones as _refill_live_board_zones,
    restore_discarded_schematic_if_unmodified as _restore_discarded_schematic_if_unmodified,
)
from tools.planning import (
    get_plan_mode_state,
    preview_floorplan_overlay,
    render_floorplan_plan,
    set_plan_mode_state,
)
from tools.sch_guard import SchematicGuardError, check_schematic_writable, restore_schematic_files

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route

HOST = os.environ.get("KICAD_PILOT_HOST", "127.0.0.1")
PORT = int(os.environ.get("KICAD_PILOT_PORT", "8765"))
ALLOW_UNSAFE_PERMISSIONS = (
    os.environ.get("KICAD_PILOT_ALLOW_UNSAFE_PERMISSIONS", "0").strip().lower() in ("1", "true", "yes")
)
BASE_DIR = Path(__file__).resolve().parent
_IS_PCM_BACKEND = BASE_DIR.name == "backend" or "3rdparty" in BASE_DIR.parts
_DATA_DIR_ENV = os.environ.get("KICAD_PILOT_DATA_DIR", "").strip()
DATA_DIR = (
    Path(_DATA_DIR_ENV).expanduser()
    if _DATA_DIR_ENV
    else ((Path.home() / ".kicad-pilot") if _IS_PCM_BACKEND else BASE_DIR)
)
DATA_DIR.mkdir(parents=True, exist_ok=True)
UI_HTML_FILE = BASE_DIR / "ui.html"
MCP_CONFIG_FILE = DATA_DIR / ".mcp_runtime_config.json"
HISTORY_FILE = DATA_DIR / ".conversations.json"
TURN_BASELINES_FILE = DATA_DIR / ".turn_baselines.json"
ATTACHMENTS_DIR = DATA_DIR / ".attachments"
ATTACHMENTS_DIR.mkdir(parents=True, exist_ok=True)

TOKEN_HEADER = "X-KiCad-Pilot-Token"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MiB cap on screenshot uploads
SUBPROCESS_STREAM_LIMIT = 64 * 1024 * 1024  # 64 MiB line buffer for large stream-json tool results
TOKEN_FILE = Path(os.environ.get("KICAD_PILOT_TOKEN_FILE", str(Path.home() / ".kicad-pilot" / ".session_token"))).expanduser()


def _create_or_load_session_token() -> str:
    """Race-safe per-launch 256-bit token persisted with strict 0600 permissions.

    Uses atomic O_CREAT|O_EXCL so PCB and Schematic panels racing to boot server.py
    simultaneously settle on the exact same secret instead of overwriting each other.
    """
    env_tok = os.environ.get("KICAD_PILOT_TOKEN", "").strip()
    if env_tok:
        tok = env_tok
    else:
        tok = secrets.token_urlsafe(32)
        try:
            TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(TOKEN_FILE), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(tok)
            try:
                os.chmod(str(TOKEN_FILE), 0o600)
            except Exception:
                pass
        except FileExistsError:
            try:
                existing = TOKEN_FILE.read_text(encoding="utf-8").strip()
                if len(existing) >= 32:
                    tok = existing
            except Exception:
                pass
        except Exception:
            pass

    # Mirror to both TOKEN_FILE (if env override) and BASE_DIR/.session_token (0600)
    for target in (TOKEN_FILE, BASE_DIR / ".session_token"):
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and target.read_text(encoding="utf-8").strip() == tok:
                continue
            tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
            fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(tok)
            os.replace(str(tmp), str(target))
            try:
                os.chmod(str(target), 0o600)
            except Exception:
                pass
        except Exception:
            pass
    return tok


SESSION_TOKEN = _create_or_load_session_token()

_CODE_WATCH_FILES = (
    "server.py",
    "ui.html",
    "agent_runner.py",
    os.path.join("tools", "ghost_tab.py"),
    os.path.join("tools", "smart_tab.py"),
)


def _compute_code_mtime_ns() -> int:
    latest = 0
    for rel in _CODE_WATCH_FILES:
        try:
            st = (BASE_DIR / rel).stat()
            if st.st_mtime_ns > latest:
                latest = int(st.st_mtime_ns)
        except OSError:
            continue
    return latest


_CODE_MTIME_NS = _compute_code_mtime_ns()


def _cleanup_session_token_file() -> None:
    for target in (TOKEN_FILE, BASE_DIR / ".session_token"):
        try:
            if target.exists() and target.read_text(encoding="utf-8").strip() == SESSION_TOKEN:
                target.unlink(missing_ok=True)
        except Exception:
            pass


def _allowed_hosts() -> set[str]:
    hosts = {
        f"127.0.0.1:{PORT}",
        f"localhost:{PORT}",
        f"[::1]:{PORT}",
        f"{HOST}:{PORT}",
    }
    if PORT == 80:
        hosts.update({"127.0.0.1", "localhost", "[::1]", HOST})
    return {h.lower() for h in hosts}


def _allowed_origins() -> set[str]:
    origins = {
        f"http://127.0.0.1:{PORT}",
        f"http://localhost:{PORT}",
        f"http://[::1]:{PORT}",
        f"http://{HOST}:{PORT}",
    }
    if PORT == 80:
        origins.update({"http://127.0.0.1", "http://localhost", "http://[::1]", f"http://{HOST}"})
    return {o.lower() for o in origins}


def _token_matches(candidate: str | None) -> bool:
    if not candidate:
        return False
    return hmac.compare_digest(candidate.strip(), SESSION_TOKEN)


def _render_token_gate_html(theme: str = "dark", had_invalid_token: bool = False) -> str:
    """Return a clean self-contained 401 HTML screen allowing the user to paste their session token.

    Never embeds SESSION_TOKEN, sets zero cookies, and safely auto-recovers reloads inside the same
    origin/tab via sessionStorage (which, unlike cookies, is strictly isolated per localhost port).
    """
    is_light = theme.strip().lower() == "light"
    bg = "#ffffff" if is_light else "#18181b"
    card = "#f6f8fa" if is_light else "#202124"
    border = "#d0d7de" if is_light else "#34363c"
    fg = "#1f2328" if is_light else "#e8eaed"
    muted = "#656d76" if is_light else "#9aa0a6"
    inp_bg = "#ffffff" if is_light else "#141518"
    err_html = (
        '<div class="err">Invalid or expired session token. Paste the current token below or reopen AI Chat from KiCad.</div>'
        if had_invalid_token
        else ""
    )
    tok_path = str(TOKEN_FILE).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    had_inv_js = "true" if had_invalid_token else "false"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>KiCad Pilot — Session Token</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; min-height: 100vh; display: flex; align-items: center; justify-content: center;
    background: {bg}; color: {fg}; padding: 18px;
    font: 13px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  .card {{
    width: 100%; max-width: 390px; background: {card}; border: 1px solid {border};
    border-radius: 12px; padding: 20px; box-shadow: 0 10px 30px rgba(0,0,0,0.22);
  }}
  h1 {{ margin: 0 0 6px; font-size: 15px; font-weight: 600; }}
  p {{ margin: 0 0 14px; color: {muted}; font-size: 12.5px; }}
  .err {{
    margin: 0 0 12px; padding: 8px 10px; border-radius: 8px; font-size: 12px;
    background: rgba(239,68,68,0.14); border: 1px solid rgba(239,68,68,0.45); color: #f87171;
  }}
  .row {{ display: flex; gap: 6px; margin-bottom: 10px; }}
  input {{
    flex: 1; min-width: 0; padding: 8px 10px; border-radius: 8px;
    border: 1px solid {border}; background: {inp_bg}; color: {fg};
    font: 12.5px ui-monospace, "SF Mono", Menlo, monospace; outline: none;
  }}
  input:focus {{ border-color: #3b82f6; }}
  .btn {{
    padding: 8px 12px; border-radius: 8px; border: 1px solid {border};
    background: transparent; color: {fg}; cursor: pointer; font-size: 12px; font-weight: 500;
  }}
  .btn-primary {{
    width: 100%; padding: 9px 14px; border: none; border-radius: 8px;
    background: #2563eb; color: #fff; font-size: 13px; font-weight: 600; cursor: pointer;
  }}
  .btn-primary:hover {{ background: #1d4ed8; }}
  .hint {{
    margin-top: 14px; padding-top: 12px; border-top: 1px solid {border};
    color: {muted}; font-size: 11.5px;
  }}
  code {{
    display: inline-block; padding: 2px 5px; border-radius: 4px;
    background: rgba(128,128,128,0.16); color: {fg};
    font: 11px ui-monospace, "SF Mono", Menlo, monospace; word-break: break-all;
  }}
</style>
</head>
<body>
  <div class="card">
    <h1>Session Token Required</h1>
    <p>Open AI Chat from KiCad to unlock automatically, or paste your local session token below.</p>
    {err_html}
    <form id="tokForm">
      <div class="row">
        <input id="tokInput" type="password" placeholder="Paste session token..." autocomplete="off" spellcheck="false" autofocus />
        <button type="button" id="toggleVis" class="btn">Show</button>
      </div>
      <button type="submit" class="btn-primary">Unlock AI Chat</button>
    </form>
    <div class="hint">
      Token file:<br /><code>{tok_path}</code><br /><br />
      Quick copy in terminal:<br /><code>pbcopy &lt; ~/.kicad-pilot/.session_token</code>
    </div>
  </div>
<script>
(function() {{
  const hadInvalid = {had_inv_js};
  function buildTargetUrl(tok) {{
    const u = new URL('/ui', window.location.origin);
    const cur = new URLSearchParams(window.location.search);
    cur.forEach((v, k) => {{ if (k !== 'token') u.searchParams.set(k, v); }});
    u.searchParams.set('token', tok);
    return u.pathname + u.search;
  }}
  if (hadInvalid) {{
    try {{ sessionStorage.removeItem('kp_session_token'); sessionStorage.removeItem('kp_token_retry'); }} catch (_) {{}}
  }} else {{
    try {{
      const saved = (sessionStorage.getItem('kp_session_token') || '').trim();
      if (saved && sessionStorage.getItem('kp_token_retry') !== '1') {{
        sessionStorage.setItem('kp_token_retry', '1');
        window.location.replace(buildTargetUrl(saved));
        return;
      }}
      sessionStorage.removeItem('kp_token_retry');
    }} catch (_) {{}}
  }}
  const inp = document.getElementById('tokInput');
  const visBtn = document.getElementById('toggleVis');
  visBtn.addEventListener('click', () => {{
    const isPw = inp.type === 'password';
    inp.type = isPw ? 'text' : 'password';
    visBtn.textContent = isPw ? 'Hide' : 'Show';
    inp.focus();
  }});
  document.getElementById('tokForm').addEventListener('submit', (e) => {{
    e.preventDefault();
    const tok = (inp.value || '').trim();
    if (!tok) {{ inp.focus(); return; }}
    try {{ sessionStorage.setItem('kp_session_token', tok); sessionStorage.removeItem('kp_token_retry'); }} catch (_) {{}}
    window.location.assign(buildTargetUrl(tok));
  }});
}})();
</script>
</body>
</html>"""


class LocalSecurityMiddleware(BaseHTTPMiddleware):
    """Defense-in-depth protection against localhost CSRF, DNS rebinding, and unauthorized callers.

    1. Strict `Host` header allowlist (blocks DNS rebinding such as evil.com -> 127.0.0.1).
    2. Strict `Origin`, `Referer`, and `Sec-Fetch-Site` enforcement + zero CORS (blocks cross-origin browsers).
    3. Constant-time per-launch session token (`X-KiCad-Pilot-Token` required on every POST route;
       token/HttpOnly SameSite=Strict cookie required on all non-health GET routes).
    4. Strict `Content-Type: application/json` enforcement on JSON POST routes (blocks text/plain CSRF).
    """

    async def dispatch(self, request: Request, call_next) -> Response:
        # 1. Host header validation (anti-DNS-rebinding)
        host_hdr = (request.headers.get("host") or "").strip().lower()
        if not host_hdr or host_hdr not in _allowed_hosts():
            return JSONResponse({"ok": False, "error": "Forbidden: invalid Host header."}, status_code=403)

        # 2. Reject CORS preflights outright
        if request.method == "OPTIONS":
            return JSONResponse({"ok": False, "error": "Forbidden: cross-origin preflight rejected."}, status_code=403)

        # 3. Origin / Referer / Sec-Fetch-Site validation (anti-CSRF)
        allowed_orig = _allowed_origins()
        origin = (request.headers.get("origin") or "").strip().lower()
        if origin and origin not in allowed_orig:
            return JSONResponse({"ok": False, "error": "Forbidden: invalid Origin header."}, status_code=403)

        referer = (request.headers.get("referer") or "").strip()
        if referer:
            parsed = urllib.parse.urlsplit(referer)
            ref_origin = f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"
            if ref_origin not in allowed_orig:
                return JSONResponse({"ok": False, "error": "Forbidden: invalid Referer header."}, status_code=403)

        sec_fetch = (request.headers.get("sec-fetch-site") or "").strip().lower()
        if sec_fetch and sec_fetch not in ("same-origin", "none"):
            return JSONResponse({"ok": False, "error": "Forbidden: cross-site request rejected."}, status_code=403)

        path = request.url.path
        hdr_tok = request.headers.get(TOKEN_HEADER)
        query_tok = request.query_params.get("token")

        # 4. Token authentication (no cookies on 127.0.0.1: browsers share cookies across all localhost ports!)
        if path == "/health" and request.method == "GET":
            pass  # minimal liveness check only (no sensitive metadata returned)
        elif request.method in ("POST", "PUT", "PATCH", "DELETE"):
            # All state-changing routes MUST present the custom token header.
            if not _token_matches(hdr_tok):
                return JSONResponse({"ok": False, "error": "Unauthorized: missing or invalid session token."}, status_code=401)
            # Block simple-request non-JSON Content-Type CSRF attempts on all JSON POST endpoints
            ctype = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
            clen = int(request.headers.get("content-length") or "0") if (request.headers.get("content-length") or "").isdigit() else 0
            if (ctype and ctype != "application/json") or (clen > 0 and ctype != "application/json"):
                return JSONResponse({"ok": False, "error": "Unsupported Media Type: expected application/json."}, status_code=415)
        elif path in ("/", "/ui", "/events", "/plan/preview") or path.startswith("/attachments/"):
            if not (_token_matches(hdr_tok) or _token_matches(query_tok)):
                accept = (request.headers.get("accept") or "").lower()
                wants_json = "application/json" in accept and "text/html" not in accept
                if path in ("/", "/ui") and not wants_json:
                    resp = HTMLResponse(
                        _render_token_gate_html(
                            theme=request.query_params.get("theme", "dark"),
                            had_invalid_token=bool(query_tok or hdr_tok),
                        ),
                        status_code=401,
                    )
                    resp.headers["X-Content-Type-Options"] = "nosniff"
                    resp.headers["X-Frame-Options"] = "DENY"
                    resp.headers["Cache-Control"] = "no-store"
                    resp.headers["Referrer-Policy"] = "no-referrer"
                    return resp
                return JSONResponse({"ok": False, "error": "Unauthorized: open AI Chat from KiCad or provide session token."}, status_code=401)
        else:
            if not _token_matches(hdr_tok):
                return JSONResponse({"ok": False, "error": "Unauthorized: missing or invalid session token."}, status_code=401)

        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Cache-Control", "no-store")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response


def _ensure_runtime_mcp_config() -> Path:
    """Write a portable runtime MCP config pointing to this exact Python venv and mcp_server.py."""
    srv: dict[str, Any] = {
        "command": sys.executable,
        "args": [str(BASE_DIR / "mcp_server.py")],
    }
    auto_drc_env = os.environ.get("KICAD_PILOT_AUTO_DRC", "").strip()
    if auto_drc_env:
        srv["env"] = {"KICAD_PILOT_AUTO_DRC": auto_drc_env}
    cfg = {"mcpServers": {"kicad-pilot": srv}}
    try:
        MCP_CONFIG_FILE.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    except Exception:
        pass
    return MCP_CONFIG_FILE


_ensure_runtime_mcp_config()

# Real-time shared SSE broadcast bus (keeps PCB + Schematic panels 100% synced in <5ms)
_event_subscribers: set[asyncio.Queue] = set()
_shared_selection: dict[str, Any] = {"refs": [], "copper": [], "source": "pcb", "updated_at": 0.0}


def _broadcast_event(payload: dict[str, Any]) -> None:
    msg = f"data: {json.dumps(payload)}\n\n"
    dead: list[asyncio.Queue] = []
    for q in list(_event_subscribers):
        try:
            q.put_nowait(msg)
        except asyncio.QueueFull:
            dead.append(q)
        except Exception:
            dead.append(q)
    for q in dead:
        _event_subscribers.discard(q)

def _resolve_workspace_cwd() -> str:
    """Resolve the active project directory dynamically: env var -> live KiCad board folder -> cwd."""
    for env_key in ("KICAD_PILOT_CWD", "KICAD_AI_CWD", "KICAD_AGY_CWD"):
        val = os.environ.get(env_key, "").strip()
        if val and Path(val).expanduser().is_dir():
            return str(Path(val).expanduser())
    try:
        _, board = connect()
        bp = get_board_file_path(board)
        if bp and bp.parent.is_dir():
            return str(bp.parent)
    except Exception:
        pass
    return str(BASE_DIR)


def _find_bin(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    home = Path.home()
    candidates = [
        home / ".local" / "bin" / name,
        home / ".npm-global" / "bin" / name,
        Path("/opt/homebrew/bin") / name,
        Path("/usr/local/bin") / name,
    ]
    if sys.platform.startswith("win"):
        candidates.extend([
            home / ".local" / "bin" / f"{name}.exe",
            home / "AppData" / "Roaming" / "npm" / f"{name}.cmd",
        ])
    for c in candidates:
        if c.exists():
            return str(c)
    return None


AGY_BIN = _find_bin("agy")
CLAUDE_BIN = _find_bin("claude")
CODEX_BIN = _find_bin("codex")

AGENT_PROFILES = [
    {"id": "claude:sonnet", "provider": "claude", "model": "sonnet", "label": "◈ Claude Code · Sonnet", "available": bool(CLAUDE_BIN)},
    {"id": "claude:haiku", "provider": "claude", "model": "haiku", "label": "◈ Claude Code · Haiku", "available": bool(CLAUDE_BIN)},
    {"id": "claude:opus", "provider": "claude", "model": "opus", "label": "◈ Claude Code · Opus", "available": bool(CLAUDE_BIN)},
    {"id": "codex:default", "provider": "codex", "model": "", "label": "◎ Codex CLI", "available": bool(CODEX_BIN)},
    {"id": "agy:smart", "provider": "agy", "model": "gemini-4-neon-medium", "label": "✦ Antigravity · Balanced", "available": bool(AGY_BIN)},
    {"id": "agy:deep", "provider": "agy", "model": "gemini-4-neon-high", "label": "✦ Antigravity · Deep", "available": bool(AGY_BIN)},
    {"id": "agy:fast", "provider": "agy", "model": "gemini-4-hydrogen-low", "label": "✦ Antigravity · Fast", "available": bool(AGY_BIN)},
]
PROFILE_BY_ID = {p["id"]: p for p in AGENT_PROFILES}
DEFAULT_PROFILE_ID = next((p["id"] for p in AGENT_PROFILES if p["available"]), "claude:sonnet")

# --- Model / effort selection -------------------------------------------------
EFFORTS = ("low", "medium", "high", "xhigh", "max")
_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/\[\]-]{0,99}$")  # no leading "-": never parsed as a flag
_PROVIDER_DEFAULT_MODEL = {"claude": "sonnet", "codex": "", "agy": "gemini-4-neon"}
_AGY_SUFFIX_RE = re.compile(r"^(.+)-(low|medium|high|xhigh|max)$")
MODELS_CACHE_FILE = Path(os.environ.get("KICAD_PILOT_MODELS_CACHE", str(Path.home() / ".kicad-pilot" / "models_cache.json"))).expanduser()


def _m(mid: str, label: str, desc: str = "", efforts: list[str] | None = None, default_effort: str | None = None) -> dict[str, Any]:
    return {"id": mid, "label": label, "description": desc, "efforts": list(EFFORTS) if efforts is None else efforts, "default_effort": default_effort}


# Claude aliases always track the latest model of that family; no CLI call needed.
_CLAUDE_MODELS = [
    _m("fable", "Fable", "Latest Fable model"),
    _m("opus", "Opus", "Latest Opus: strongest reasoning"),
    _m("sonnet", "Sonnet", "Latest Sonnet: balanced speed and quality"),
    _m("haiku", "Haiku", "Latest Haiku: fastest"),  # verified: --effort accepted
]
_CODEX_FALLBACK = [_m("default", "Default", "Codex CLI default model")]
_AGY_FALLBACK = [
    _m("gemini-4-neon", "Gemini 4 Neon", efforts=["low", "medium", "high", "xhigh"], default_effort="medium"),
    _m("gemini-4-hydrogen", "Gemini 4 Hydrogen", efforts=["low", "medium", "high", "xhigh"], default_effort="medium"),
]
_discovered: dict[str, list[dict[str, Any]]] = {}


def _parse_codex_models(data: Any) -> list[dict[str, Any]]:
    """`codex debug models` JSON -> model list (hidden entries skipped, efforts limited to EFFORTS)."""
    out = [_CODEX_FALLBACK[0]]
    for m in (data or {}).get("models") or []:
        if not isinstance(m, dict) or m.get("visibility") in ("hide", "hidden") or not _MODEL_RE.match(str(m.get("slug") or "")):
            continue
        effs = [e.get("effort") for e in m.get("supported_reasoning_levels") or [] if isinstance(e, dict)]
        dflt = m.get("default_reasoning_level")
        out.append(_m(m["slug"], str(m.get("display_name") or m["slug"]), str(m.get("description") or ""),
                      [e for e in EFFORTS if e in effs], dflt if dflt in EFFORTS else None))
    return out


def _parse_agy_models(text: str) -> list[dict[str, Any]]:
    """`agy models` prints `<id>\t<label>` lines with the effort baked into the id (`<base>-<effort>`).
    Those are grouped into one model per base with `efforts`; unsuffixed ids stay single models."""
    out: dict[str, dict[str, Any]] = {}
    for line in text.splitlines():
        mid, _, label = line.partition("\t")
        mid, label = mid.strip(), label.strip()
        if not label or not _MODEL_RE.match(mid):
            continue
        sm = _AGY_SUFFIX_RE.match(mid)
        if not sm:
            out[mid] = _m(mid, label, efforts=[])
            continue
        g = out.setdefault(sm[1], _m(sm[1], re.sub(r"\s*\([^)]*\)$", "", label), efforts=[]))
        g["efforts"].append(sm[2])
    for g in out.values():
        g["efforts"] = [e for e in EFFORTS if e in g["efforts"]]
        if g["efforts"]:
            g["default_effort"] = "medium" if "medium" in g["efforts"] else g["efforts"][len(g["efforts"]) // 2]
    return list(out.values())


def _agy_model_args(model: str, effort: str | None) -> tuple[str, str | None]:
    """(--model, --effort) for agy: grouped bases fold the effort into the model id; others pass through."""
    g = next((m for m in (_discovered.get("agy") or _AGY_FALLBACK) if m["id"] == model and m["efforts"]), None)
    if g is None:
        return model, effort
    return f"{model}-{effort if effort in g['efforts'] else g['default_effort']}", None


def _load_models_cache() -> dict[str, list[dict[str, Any]]]:
    """Cache file -> {provider: models}; anything with the wrong shape is dropped."""
    try:
        raw = json.loads(MODELS_CACHE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    def ok(m: Any) -> bool:
        return (isinstance(m, dict) and isinstance(m.get("id"), str) and bool(_MODEL_RE.match(m["id"]))
                and isinstance(m.get("efforts"), list) and all(e in EFFORTS for e in m["efforts"])
                and m.get("default_effort") in (None, *EFFORTS))
    out = {}
    for k in ("codex", "agy"):
        good = [m for m in raw[k] if ok(m)] if isinstance(raw.get(k), list) else []
        if good:
            out[k] = good
    return out


def _kill_process_tree(p: subprocess.Popen[Any]) -> None:
    """Terminate a spawned subprocess and its children on both POSIX and Windows."""
    if sys.platform.startswith("win"):
        with contextlib.suppress(Exception):
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(p.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                timeout=3,
            )
        with contextlib.suppress(Exception):
            p.kill()
    else:
        with contextlib.suppress(Exception):
            os.killpg(p.pid, signal.SIGKILL)


def _refresh_models_sync() -> None:
    """Query the CLIs (slow: runs in a background thread) and cache the result."""
    def run(bin_: str | None, *args: str) -> str | None:
        if not bin_:
            return None
        # New session/group so a timeout can kill grandchildren that would keep the pipe open.
        popen_kwargs: dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.DEVNULL,
            "stdin": subprocess.DEVNULL,
            "text": True,
        }
        if sys.platform.startswith("win"):
            popen_kwargs["creationflags"] = (
                getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                | getattr(subprocess, "CREATE_NO_WINDOW", 0)
            )
        else:
            popen_kwargs["start_new_session"] = True
        p = subprocess.Popen([bin_, *args], **popen_kwargs)
        try:
            out, _ = p.communicate(timeout=10)
            return out if p.returncode == 0 else None
        except Exception:
            _kill_process_tree(p)
            with contextlib.suppress(Exception):
                p.communicate(timeout=2)
            return None
    fresh: dict[str, list[dict[str, Any]]] = {}
    try:
        fresh["codex"] = _parse_codex_models(json.loads(run(CODEX_BIN, "debug", "models") or ""))
    except Exception:
        pass
    fresh["agy"] = _parse_agy_models(run(AGY_BIN, "models") or "")
    fresh = {k: v for k, v in fresh.items() if len(v) > (1 if k == "codex" else 0)}
    _discovered.update(fresh)
    if fresh:
        try:
            MODELS_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
            with open(MODELS_CACHE_FILE, "w", encoding="utf-8") as fh:
                json.dump({**_load_models_cache(), **fresh}, fh)
        except Exception:
            pass


def _start_model_discovery() -> None:
    if os.environ.get("KICAD_PILOT_SKIP_MODEL_DISCOVERY"):
        return
    import threading
    _discovered.update(_load_models_cache())  # instant: stale-but-useful until the CLIs answer
    threading.Thread(target=_refresh_models_sync, daemon=True, name="model-discovery").start()


@contextlib.asynccontextmanager
async def _lifespan(_app: Any) -> AsyncIterator[None]:
    _start_model_discovery()
    yield


def _providers_payload() -> list[dict[str, Any]]:
    return [
        {"id": "claude", "name": "Claude Code", "available": bool(CLAUDE_BIN), "default_model": "sonnet",
         "allow_custom_model": True, "models": _CLAUDE_MODELS},
        {"id": "codex", "name": "Codex", "available": bool(CODEX_BIN), "default_model": "default",
         "allow_custom_model": True, "models": _discovered.get("codex") or _CODEX_FALLBACK},
        {"id": "agy", "name": "Antigravity", "available": bool(AGY_BIN), "default_model": _PROVIDER_DEFAULT_MODEL["agy"],
         "allow_custom_model": True, "models": _discovered.get("agy") or _AGY_FALLBACK},
    ]


def _parse_agent(agent: Any, effort: Any = None) -> tuple[str, str, str | None]:
    """Untrusted body fields -> (provider, model, effort). Never raises; bad input falls back to defaults."""
    agent = str(agent or "").strip()
    eff = str(effort).strip().lower() if isinstance(effort, str) else None
    valid_eff = eff if eff in EFFORTS else None
    if agent == "direct_api":
        return "direct_api", "", valid_eff
    if agent.startswith("direct_api:"):
        raw_m = agent.split(":", 1)[1].strip()
        model = raw_m if _MODEL_RE.match(raw_m) else ""
        return "direct_api", model, valid_eff
    if agent in ("fast", "smart", "deep"):
        agent = f"agy:{agent}"
    prof = PROFILE_BY_ID.get(agent)  # legacy ids and full agy ids (`agy:gemini-4-neon-medium`) pass through as-is
    if prof is None:
        provider, _, model = agent.partition(":")
        if provider not in _PROVIDER_DEFAULT_MODEL:
            prof = PROFILE_BY_ID[DEFAULT_PROFILE_ID]
        elif model == "default" and provider == "codex":
            prof = PROFILE_BY_ID["codex:default"]
        else:
            model = model if _MODEL_RE.match(model) else _PROVIDER_DEFAULT_MODEL[provider]
            prof = {"provider": provider, "model": model}
    return prof["provider"], prof["model"], valid_eff


def _codex_argv(bin_: str, prompt: str, model: str, effort: str | None, thread_id: str | None, unsafe: bool) -> list[str]:
    cmd = [bin_, "exec"]
    if not unsafe:
        cmd.extend(["--sandbox", "read-only"])  # before `resume`: the subcommand has no --sandbox of its own
    if thread_id:
        cmd.append("resume")
    if model:
        cmd.extend(["-m", model])
    if effort:
        cmd.extend(["-c", f"model_reasoning_effort={effort}"])
    cmd.extend(["--json", "--"])
    cmd.extend([thread_id, prompt] if thread_id else [prompt])
    return cmd

_turn_lock = asyncio.Lock()
_active_local_id: str | None = None
_conversations: dict[str, dict[str, Any]] = {}
_turn_baseline_snaps: dict[str, dict[str, Any]] = {}
_active_proc: asyncio.subprocess.Process | None = None
_cancel_requested: bool = False


METADATA_ONLY_MUTATING_TOOLS = {
    "set_net_class",
    "set_values_visibility",
    "move_reference_text",
    "tidy_silkscreen",
    "apply_teardrops",
    "set_3d_model",
}


def _collect_changes_for_tool(fn: str, args: dict[str, Any], rev: dict[str, Any]) -> list[dict[str, Any]]:
    """Build Review Changes rows ONLY when actual PCB/Schematic edits occurred (never on failed no-ops!)."""
    if _has_revert_data(rev):
        decomposed = _decompose_revert_into_changes(fn, rev)
        return decomposed if decomposed else [_make_change_record(fn, args, rev)]
    if fn in METADATA_ONLY_MUTATING_TOOLS:
        return [_make_change_record(fn, args, rev)]
    return []


def _load_turn_baselines() -> None:
    global _turn_baseline_snaps
    if TURN_BASELINES_FILE.exists():
        try:
            data = json.loads(TURN_BASELINES_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                _turn_baseline_snaps = {str(k): v for k, v in data.items() if isinstance(v, dict)}
        except Exception:
            _turn_baseline_snaps = {}


def _save_turn_baselines() -> None:
    try:
        while len(_turn_baseline_snaps) > 20:
            oldest_k = next(iter(_turn_baseline_snaps))
            _turn_baseline_snaps.pop(oldest_k, None)
        tmp = TURN_BASELINES_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(_turn_baseline_snaps), encoding="utf-8")
        os.replace(tmp, TURN_BASELINES_FILE)
    except Exception:
        pass


def _load_history() -> None:
    global _conversations, _active_local_id
    _load_turn_baselines()
    if HISTORY_FILE.exists():
        try:
            data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                _conversations = data.get("conversations") or {}
                _active_local_id = data.get("active_id")
                # Prune legacy empty no-op ghost review rows (e.g. failed tool calls with can_revert=False)
                pruned = False
                for c in _conversations.values():
                    orig_chs = c.get("changes") or []
                    kept = [
                        ch for ch in orig_chs
                        if not (
                            ch.get("status", "pending") == "pending"
                            and not ch.get("can_revert")
                            and not _has_revert_data(ch.get("revert"))
                            and ch.get("tool") not in METADATA_ONLY_MUTATING_TOOLS
                        )
                    ]
                    if len(kept) != len(orig_chs):
                        c["changes"] = kept
                        pruned = True
                if pruned:
                    _save_history()
        except Exception:
            _conversations = {}
            _active_local_id = None


def _save_history() -> None:
    try:
        HISTORY_FILE.write_text(
            json.dumps({"active_id": _active_local_id, "conversations": _conversations}, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass


def _ensure_active_convo() -> dict[str, Any]:
    global _active_local_id
    if _active_local_id and _active_local_id in _conversations:
        c = _conversations[_active_local_id]
        c.setdefault("changes", [])
        c.setdefault("claude_session_id", None)
        c.setdefault("codex_thread_id", None)
        c.setdefault("archived", False)
        return c
    new_id = str(uuid.uuid4())[:8]
    convo = {
        "local_id": new_id,
        "agy_conversation_id": None,
        "claude_session_id": None,
        "codex_thread_id": None,
        "title": "New chat",
        "archived": False,
        "updated_at": time.time(),
        "messages": [],
        "changes": [],
    }
    _conversations[new_id] = convo
    _active_local_id = new_id
    _save_history()
    return convo


def _tool_verb_label(fn: str, args: dict[str, Any]) -> str:
    verb_map = {
        "get_board_summary": "Inspecting board summary",
        "checkpoint_board": f"Saving board checkpoint '{args.get('label', 'default')}'",
        "diff_since_checkpoint": f"Diffing board vs checkpoint '{args.get('label', 'default')}'",
        "rollback_board": f"Rolling back board to '{args.get('label', 'default')}'",
        "get_selected_footprints": "Reading selected footprints",
        "find_footprints": f"Finding {args.get('query', 'footprints')}",
        "get_net_connections": f"Tracing net {args.get('net_query', '')}",
        "select_footprints": f"Highlighting {', '.join((args.get('references') or [])[:4])}",
        "select_tracks": f"Highlighting tracks {args.get('net_query', '') or args.get('layer', '')}".strip(),
        "analyze_board_for_planning": "Analyzing board for floorplan",
        "save_board_plan": "Saving board floorplan",
        "get_board_plan": "Reading saved board plan",
        "update_plan_phase": f"Updating phase {args.get('phase_id', '')} ({args.get('status', 'done')})".strip(),
        "render_floorplan_plan": "Rendering 2D floorplan mockup",
        "preview_floorplan_overlay": (
            f"{'Clearing' if str(args.get('action', 'draw')).lower() == 'clear' else 'Projecting'} "
            f"floorplan overlay on {args.get('layer', 'User.Drawings')}"
        ),
        "move_footprints": "Moving footprints",
        "move_with_connected_tracks": f"Moving {args.get('reference', 'part')} with tracks",
        "place_near_pin": f"Placing {args.get('target_ref', '')} near {args.get('anchor_ref', '')}",
        "place_offboard_parts": f"Placing off-board ratsnest parts",
        "replicate_channel": f"Replicating → {', '.join((args.get('target_refs') or [])[:3])}",
        "align_and_distribute": f"Aligning {', '.join((args.get('references') or [])[:4])}",
        "snap_components_near": f"Snapping caps near {args.get('anchor_ref', '')}",
        "get_net_classes": "Reading netclass rules",
        "set_net_class": f"Updating netclass {args.get('name', '')}",
        "get_tracks_and_vias": f"Inspecting tracks {args.get('net_query', '')}".strip(),
        "resize_net_tracks_and_vias": f"Resizing tracks on {args.get('net_name', 'selection')}",
        "route_net_segments": f"Routing {args.get('net_name', 'net')} ({args.get('layer', 'F.Cu')})",
        "add_vias": f"Adding vias on {args.get('net_name', '')}",
        "push_tracks_and_vias": "Pushing tracks & vias",
        "delete_tracks_and_vias": f"Deleting tracks ({', '.join((args.get('net_names') or ['selection'])[:2])})",
        "get_unrouted_nets": "Checking unrouted airwires",
        "diagnose_unrouted_net": f"Diagnosing blocked route {args.get('net_name', '')}".strip(),
        "autoroute_nets": f"Rust A* routing {', '.join((args.get('net_names') or [])[:3])}",
        "autoroute_diff_pairs": f"Dubins diff-pair routing {', '.join((args.get('net_patterns') or [])[:2])}",
        "move_group_and_reroute": f"Moving & rerouting {', '.join((args.get('references') or [])[:4])}",
        "measure_net_length": "Measuring trace lengths",
        "check_diff_pair_skew": "Checking diff-pair skew",
        "apply_teardrops": "Applying teardrops",
        "round_tracks": "Rounding track corners",
        "add_keepout_zone": f"Adding keepout {args.get('name', '')}".strip(),
        "add_copper_pour": f"Pouring {args.get('net_name', '')} on {args.get('layer', '')}",
        "delete_zones": "Deleting zones",
        "get_board_outline": "Reading Edge.Cuts outline",
        "set_board_outline": f"Setting Edge.Cuts {args.get('width_mm', '')}x{args.get('height_mm', '')}mm",
        "add_board_cutout": f"Adding Edge.Cuts {args.get('shape', 'rect')} cutout",
        "refill_zones": "Refilling copper zones",
        "stitch_gnd_vias": f"Stitching {args.get('net_name', 'GND')} vias",
        "inspect_3d_models": "Inspecting 3D models",
        "find_missing_3d_models": "Auditing missing 3D models",
        "set_3d_model": f"Updating 3D model on {args.get('reference', '')}",
        "flip_footprints": f"Flipping {', '.join((args.get('references') or [])[:4])}",
        "swap_tracks_layer_with_vias": f"Moving tracks to {args.get('target_layer', 'B.Cu')}",
        "set_values_visibility": f"{'Showing' if args.get('visible') else 'Hiding'} footprint values",
        "move_reference_text": f"Adjusting ref silkscreen {args.get('reference', '')}",
        "tidy_silkscreen": "Tidying board silkscreen",
        "tune_trace_length": f"Length-tuning {args.get('net_name', '')}",
        "fanout_ic": f"Fanning out {args.get('reference', '')}",
        "export_jlcpcb_fab": "Exporting JLCPCB Gerbers/drill/CPL",
        "get_schematic_summary": "Reading project schematics",
        "inspect_schematic_part": f"Inspecting schematic symbol {args.get('reference', '')}",
        "find_schematic_pcb_mismatches": "Checking Schematic vs PCB sync",
        "update_schematic_symbol_property": f"Updating schematic {args.get('reference', '')}.{args.get('property_name', '')}",
        "run_schematic_erc": "Running live Schematic ERC",
        "duplicate_schematic_circuit": f"Duplicating schematic {', '.join((args.get('references') or [])[:4])}",
        "move_schematic_circuit": f"Moving schematic {', '.join((args.get('references') or [])[:4])}",
        "delete_schematic_items": f"Deleting schematic {', '.join((args.get('references') or [])[:4])}",
        "add_schematic_symbol": f"Adding schematic symbol from {args.get('template_ref', '')}",
        "add_schematic_wire_and_label": f"Wiring schematic {args.get('label_name', '')}".strip(),
        "rename_schematic_net_labels": f"Renaming schematic net {args.get('old_net', '')} -> {args.get('new_net', '')}",
        "get_project_design_rules": "Reading project DRC/netclass rules",
        "verify_drc_and_erc": "Verifying live PCB DRC & Schematic ERC",
        "audit_decoupling": "Auditing IC decoupling distances",
        "audit_pullups_and_buses": "Auditing I2C/reset pull-ups",
        "audit_power_rails": "Auditing power rails & GND domains",
        "audit_bom_health": "Auditing BOM & MPN health",
        "get_component_datasheet": f"Reading datasheet for {args.get('reference', '')}".strip(),
        "get_mcu_pin_constraints": f"Checking datasheet pin constraints on {args.get('reference', '')}".strip(),
        "sync_project_datasheets": "Syncing project component datasheets",
        "inspect_pin_sides": f"Inspecting pin sides on {args.get('reference', '')}",
        "analyze_pin_swaps": f"Optimizing pin swaps on {args.get('reference', '')}",
        "apply_pin_swaps": f"Co-design pin-swap on {args.get('reference', '')}",
        "check_local_routability": "Checking pin-escape routability",
        "audit_placement": "Auditing placement physics & clearances",
        "check_schematic_legibility": "Checking schematic text/wire legibility",
        "sync_firmware_pinout": f"Syncing firmware pinout ({args.get('mcu_ref', 'U3')})",
        "solve_component_values": f"Solving {args.get('topology', 'circuit')} values",
        "semantic_block_sync": f"Semantic block {args.get('action', 'inspect')} {args.get('block_name', '')}".strip(),
        "check_routing_congestion": "Mapping routing congestion mesh",
        "pack_cluster": f"Packing cluster around {args.get('anchor_ref', '')}",
        "simplify_traces": "Simplifying routed traces",
        "inspect_spatial_map": "Scanning spatial board map",
        "inspect_region": f"Zooming region {args.get('focus_ref', '')}".strip(),
        "propose_sections": "Partitioning layout sections",
        "run_live_drc": "Running live KiCad DRC",
        "render_board_view": f"Rendering board view ({args.get('mode', 'routed')})",
        "render_3d_view": f"Rendering 3D view ({args.get('side', 'top')})",
        "ghost_tab_accept": "Applying Ghost Tab suggestion",
    }
    return verb_map.get(fn, fn)


def _make_change_record(fn: str, args: dict[str, Any], revert_payload: dict[str, Any]) -> dict[str, Any]:
    refs: list[str] = []
    nets: list[str] = []
    label = fn
    badge = "Edit"

    if fn == "move_footprints":
        refs = [m.get("reference") for m in (args.get("moves") or []) if isinstance(m, dict) and m.get("reference")]
        label = f"Moved {', '.join(refs[:4])}" + ("..." if len(refs) > 4 else "")
        badge = "Move"
    elif fn == "move_with_connected_tracks":
        r = args.get("reference")
        refs = [r] if r else []
        label = f"Moved {r} + tracks"
        badge = "Move"
    elif fn == "place_near_pin":
        refs = [x for x in (args.get("target_ref"), args.get("anchor_ref")) if x]
        label = f"Placed {args.get('target_ref')} near {args.get('anchor_ref')}"
        badge = "Place"
    elif fn == "replicate_channel":
        refs = list(args.get("target_refs") or [])
        label = f"Replicated {', '.join(refs[:4])}"
        badge = "Clone"
    elif fn == "align_and_distribute":
        refs = list(args.get("references") or [])
        label = f"Aligned {', '.join(refs[:4])}"
        badge = "Align"
    elif fn == "snap_components_near":
        refs = list(args.get("target_refs") or [])
        if args.get("anchor_ref"):
            refs.insert(0, args["anchor_ref"])
        label = f"Snapped caps near {args.get('anchor_ref', '')}"
        badge = "Place"
    elif fn == "lock_footprints":
        refs = list(args.get("references") or [])
        label = f"{'Locked' if args.get('locked', True) else 'Unlocked'} {', '.join(refs[:4])}"
        badge = "Lock"
    elif fn == "route_net_segments":
        n = args.get("net_name", "")
        nets = [n] if n else []
        label = f"Routed {n} ({args.get('layer', 'F.Cu')})"
        badge = "Route"
    elif fn == "autoroute_nets":
        nets = list(args.get("net_names") or [])
        label = f"Rust A* routed {', '.join(nets[:3])}"
        badge = "Auto"
    elif fn == "autoroute_diff_pairs":
        nets = list(args.get("net_patterns") or [])
        label = f"Diff-pair routed {', '.join(nets[:2])}"
        badge = "Diff"
    elif fn == "move_group_and_reroute":
        refs = list(args.get("references") or [])
        label = f"Moved & rerouted {', '.join(refs[:4])}"
        badge = "Move+"
    elif fn == "add_vias":
        n = args.get("net_name", "")
        nets = [n] if n else []
        label = f"Added vias on {n}"
        badge = "Via"
    elif fn == "push_tracks_and_vias":
        n = args.get("net_name", "")
        nets = [n] if n else []
        label = f"Pushed tracks ({args.get('dx_mm', 0)}, {args.get('dy_mm', 0)} mm)"
        badge = "Push"
    elif fn == "delete_tracks_and_vias":
        nets = list(args.get("net_names") or [])
        label = f"Deleted tracks ({', '.join(nets[:3]) or 'selection'})"
        badge = "Del"
    elif fn == "resize_net_tracks_and_vias":
        n = args.get("net_name", "")
        nets = [n] if n else []
        label = f"Resized tracks ({n or 'selection'})"
        badge = "Width"
    elif fn == "set_net_class":
        label = f"NetClass {args.get('name', '')}"
        badge = "Rule"
    elif fn == "add_keepout_zone":
        label = f"Keepout {args.get('name', 'zone')}"
        badge = "Zone"
    elif fn == "add_copper_pour":
        n = args.get("net_name", "")
        nets = [n] if n else []
        label = f"Poured {n} ({args.get('layer', 'B.Cu')})"
        badge = "Pour"
    elif fn == "delete_zones":
        label = f"Deleted zones ({args.get('name_query') or args.get('net_name') or 'keepouts'})"
        badge = "Del"
    elif fn == "stitch_gnd_vias":
        n = args.get("net_name", "GND")
        nets = [n]
        label = f"Stitched {n} vias"
        badge = "Vias"
    elif fn == "set_3d_model":
        r = args.get("reference")
        refs = [r] if r else []
        label = f"3D model on {r}"
        badge = "3D"
    elif fn == "round_tracks":
        n = args.get("net_name", "")
        nets = [n] if n else []
        label = f"Rounded tracks ({n or 'selection'})"
        badge = "Arc"
    elif fn == "apply_teardrops":
        label = "Applied teardrops"
        badge = "Via"
    elif fn == "ghost_tab_accept":
        refs = [str(r) for r in (args.get("refs") or []) if r]
        summ = str(args.get("summary") or "").strip()
        label = f"Ghost Tab: {summ}" if summ else (f"Ghost Tab ({', '.join(refs[:4])})" if refs else "Ghost Tab suggestion")
        badge = "Ghost"

    if not refs and revert_payload.get("fp_restore"):
        refs = list(revert_payload["fp_restore"].keys())

    return {
        "id": str(uuid.uuid4())[:8],
        "tool": fn,
        "badge": badge,
        "label": label,
        "refs": refs,
        "nets": nets,
        "status": "pending",
        "board_path": str(revert_payload.get("board_path") or ""),
        "board_mtime_ns": int(revert_payload.get("board_mtime_ns") or 0),
        "revert": revert_payload,
        "can_revert": bool(
            any(
                revert_payload.get(k)
                for k in ("fp_restore", "pad_net_restore", "created_ids", "track_restore", "via_restore", "deleted_tracks", "deleted_vias", "schematic_files")
            )
        ),
        "timestamp": time.time(),
    }


def _public_change(ch: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in ch.items() if k != "revert"}
    out.setdefault("status", "pending")
    return out


def _mark_change_resolved(ch: dict[str, Any], status: str, reason: str | None = None) -> None:
    ch["status"] = status
    ch["resolved_at"] = time.time()
    if reason:
        ch["rejected_reason"] = reason
    ch["revert"] = {}
    ch["can_revert"] = False


_last_reconcile_ts: float = 0.0


def _reconcile_pending_changes_sync(force: bool = False) -> dict[str, Any]:
    """Compare pending PCB changes across conversations against live KiCad board state.

    Any pending change whose PCB edits are completely absent / back to pre-change state
    (due to Discard Changes, Revert, crash recovery, or Cmd+Z) is automatically marked
    `status = "rejected"` with `rejected_reason = "Discarded in KiCad"`.
    """
    global _last_reconcile_ts
    now = time.time()
    if not force and (now - _last_reconcile_ts) < 1.5:
        return {"ok": True, "marked": 0, "skipped": True}
    # Fast check: are there ANY pending PCB changes across any conversation?
    has_any = any(
        ch.get("status", "pending") == "pending" and _has_pcb_revert_data(ch)
        for c in _conversations.values()
        for ch in (c.get("changes") or [])
    )
    if not has_any:
        return {"ok": True, "marked": 0}
    _last_reconcile_ts = now
    live_snap = _capture_board_snapshot()
    if live_snap is None:
        return {"ok": False, "marked": 0, "reason": "board_unavailable"}
    marked = 0
    sch_restored = 0
    for c in _conversations.values():
        for ch in c.get("changes") or []:
            if ch.get("status", "pending") != "pending":
                continue
            if _is_change_reverted_on_board(ch, live_snap):
                sch_restored += _restore_discarded_schematic_if_unmodified(ch)
                _mark_change_resolved(ch, "rejected", reason="Discarded in KiCad")
                marked += 1
    if marked > 0:
        _save_history()
        active = _conversations.get(_active_local_id) if _active_local_id else None
        if active is not None:
            _broadcast_event(
                {
                    "type": "changes_updated",
                    "local_id": active["local_id"],
                    "changes": [_public_change(ch) for ch in (active.get("changes") or [])],
                    "auto_rejected": marked,
                }
            )
    return {"ok": True, "marked": marked, "schematic_restored": sch_restored}


def _is_pcb_change(ch: dict[str, Any]) -> bool:
    if _has_pcb_revert_data(ch):
        return True
    rev = ch.get("revert") or {}
    if rev.get("schematic_files") or ch.get("badge") == "SCH":
        return False
    return str(ch.get("tool") or "") not in (MUTATING_SCHEMATIC_TOOLS - {"apply_pin_swaps"})


def _mark_discarded_on_board_close(board_path: str, current_mtime_ns: int, saved: bool) -> dict[str, Any]:
    """Immediately mark unsaved pending PCB changes as rejected when PCB Editor closes with Discard Changes."""
    if saved:
        return {"ok": True, "marked": 0, "reason": "saved"}
    target_bp = str(Path(board_path).resolve()) if board_path else ""
    marked = 0
    sch_restored = 0
    for c in _conversations.values():
        for ch in c.get("changes") or []:
            if ch.get("status", "pending") != "pending":
                continue
            if not _is_pcb_change(ch):
                continue
            ch_bp = str(ch.get("board_path") or "")
            if target_bp and ch_bp:
                try:
                    if str(Path(ch_bp).resolve()) != target_bp:
                        continue
                except Exception:
                    pass
            # If the board file on disk was saved AFTER this change was created, it was NOT discarded!
            ch_mtime = int(ch.get("board_mtime_ns") or 0)
            if ch_mtime > 0 and current_mtime_ns > 0 and current_mtime_ns > ch_mtime:
                continue
            sch_restored += _restore_discarded_schematic_if_unmodified(ch)
            _mark_change_resolved(ch, "rejected", reason="Discarded in KiCad")
            marked += 1
    if marked > 0:
        _save_history()
        active = _conversations.get(_active_local_id) if _active_local_id else None
        if active is not None:
            _broadcast_event(
                {
                    "type": "changes_updated",
                    "local_id": active["local_id"],
                    "changes": [_public_change(ch) for ch in (active.get("changes") or [])],
                    "auto_rejected": marked,
                }
            )
    return {"ok": True, "marked": marked, "schematic_restored": sch_restored}


_load_history()


# ---------------------------------------------------------------------------
# HTTP Routes
# ---------------------------------------------------------------------------

async def serve_ui(_request: Request) -> HTMLResponse:
    html_text = UI_HTML_FILE.read_text(encoding="utf-8") if UI_HTML_FILE.exists() else "<h1>ui.html missing</h1>"
    meta_tag = f'<meta name="kicad-pilot-token" content="{SESSION_TOKEN}" />'
    if "</head>" in html_text:
        html_text = html_text.replace("</head>", f"  {meta_tag}\n</head>", 1)
    else:
        html_text = meta_tag + html_text
    # No cookies on 127.0.0.1: browsers share cookies across all localhost ports.
    return HTMLResponse(html_text)


async def health(_request: Request) -> JSONResponse:
    resp = JSONResponse({"ok": True, "ready": True})
    resp.headers["X-KiCad-Pilot-Code-Mtime"] = str(_CODE_MTIME_NS)
    return resp


async def admin_shutdown(_request: Request) -> JSONResponse:
    """Graceful token-authenticated loopback shutdown used by the KiCad plugin to auto-reload stale servers."""
    def _exit_soon() -> None:
        if sys.platform.startswith("win"):
            os._exit(0)
        try:
            os.kill(os.getpid(), signal.SIGTERM)
        except Exception:
            os._exit(0)

    if "pytest" not in sys.modules:
        loop = asyncio.get_running_loop()
        loop.call_later(0.15, _exit_soon)
    return JSONResponse({"ok": True, "restarting": True})


async def get_provider_settings(_request: Request) -> JSONResponse:
    """Return safe public BYOK Direct API provider settings (never leaks raw API keys)."""
    return JSONResponse({"ok": True, **agent_runner.get_public_provider_config(DATA_DIR)})


async def update_provider_settings(request: Request) -> JSONResponse:
    """Validate and save BYOK Direct API provider settings (0600 on POSIX, delegated to agent_runner)."""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"ok": False, "error": "Invalid JSON body."}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"ok": False, "error": "JSON body must be an object."}, status_code=400)
    try:
        pub = agent_runner.save_provider_config(body, data_dir=DATA_DIR)
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    return JSONResponse({"ok": True, **pub})


async def get_provider_models(request: Request) -> JSONResponse:
    """Return the live model list of a Direct API provider (empty for providers without a public list)."""
    provider = str(request.query_params.get("provider") or "").strip().lower()
    try:
        models = await asyncio.to_thread(agent_runner.list_provider_models, provider)
    except agent_runner.ProviderAPIError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=502)
    return JSONResponse({"ok": True, "provider": provider, "models": models})


async def list_agents(_request: Request) -> JSONResponse:
    legacy = {}
    for p in AGENT_PROFILES:
        m = _AGY_SUFFIX_RE.match(p["model"]) if p["provider"] == "agy" else None
        legacy[p["id"]] = {"agent": f"agy:{m[1]}", "effort": m[2]} if m else {"agent": p["id"], "effort": None}

    direct_cfg = agent_runner.get_public_provider_config(DATA_DIR)
    has_key = bool(direct_cfg.get("has_key"))
    any_cli = bool(CLAUDE_BIN or CODEX_BIN or AGY_BIN)
    active_api_provider = str(direct_cfg.get("provider") or "anthropic")
    active_model = str(direct_cfg.get("model") or "")
    presets_map = direct_cfg.get("presets") or {}
    active_preset = presets_map.get(active_api_provider) or {}
    direct_models = [
        _m(m["id"], m.get("label") or m["id"], m.get("description") or "", efforts=[])
        for m in (active_preset.get("models") or [])
        if isinstance(m, dict) and m.get("id")
    ]
    if active_model and not any(m["id"] == active_model for m in direct_models):
        direct_models.insert(0, _m(active_model, active_model, "Configured model", efforts=[]))

    default_direct_model = active_model or (direct_models[0]["id"] if direct_models else "")
    direct_agent_entry = {
        "id": "direct_api",
        "provider": "direct_api",
        "model": default_direct_model,
        "label": "Direct API (BYOK)",
        "available": has_key,
        "selectable": has_key or (not any_cli),
        "configurable": True,
        "has_key": has_key,
        "api_provider": active_api_provider,
        "models": presets_map,
    }
    direct_provider_entry = {
        "id": "direct_api",
        "name": "Direct API",
        "label": "Direct API (BYOK)",
        "available": has_key or (not any_cli),
        "has_key": has_key,
        "configurable": True,
        "api_provider": active_api_provider,
        "default_model": default_direct_model,
        "allow_custom_model": True,
        "models": direct_models,
    }

    agents = list(AGENT_PROFILES) + [direct_agent_entry]
    providers = list(_providers_payload()) + [direct_provider_entry]
    default_id = (
        DEFAULT_PROFILE_ID
        if any_cli
        else (f"direct_api:{default_direct_model}" if default_direct_model else "direct_api")
    )
    return JSONResponse({"default": default_id, "agents": agents, "providers": providers, "legacy": legacy})


import re


def _nat_key(text: str) -> list[Any]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


_BOARD_ENTITIES_TTL_CONNECTED = 10.0
_BOARD_ENTITIES_TTL_DISCONNECTED = 2.0
_board_entities_cache: dict[str, Any] = {
    "ts": 0.0,
    "connected": False,
    "refs": [],
    "nets": [],
}


def _invalidate_board_entities_cache() -> None:
    _board_entities_cache["ts"] = 0.0


def _get_board_entities_sync(force: bool = False) -> dict[str, Any]:
    """Fetch naturally sorted board refs and non-empty net names via KiCad IPC with TTL caching."""
    now = time.monotonic()
    ttl = _BOARD_ENTITIES_TTL_CONNECTED if _board_entities_cache["connected"] else _BOARD_ENTITIES_TTL_DISCONNECTED
    if not force and _board_entities_cache["ts"] > 0.0 and (now - _board_entities_cache["ts"]) < ttl:
        return {
            "connected": bool(_board_entities_cache["connected"]),
            "refs": list(_board_entities_cache["refs"]),
            "nets": list(_board_entities_cache["nets"]),
        }
    try:
        _, board = connect()
        refs_set: set[str] = set()
        for fp in board.get_footprints():
            rfield = getattr(fp, "reference_field", None)
            rtext = getattr(rfield, "text", None) if rfield is not None else None
            ref = str(getattr(rtext, "value", "") or "").strip()
            if ref:
                refs_set.add(ref)
        nets_set: set[str] = set()
        for n in board.get_nets():
            nname = str(getattr(n, "name", "") or "").strip()
            if nname:
                nets_set.add(nname)
        refs_sorted = sorted(refs_set, key=_nat_key)
        nets_sorted = sorted(nets_set, key=_nat_key)
        _board_entities_cache.update(
            {"ts": now, "connected": True, "refs": refs_sorted, "nets": nets_sorted}
        )
        return {"connected": True, "refs": refs_sorted, "nets": nets_sorted}
    except Exception:
        _board_entities_cache.update({"ts": now, "connected": False, "refs": [], "nets": []})
        return {"connected": False, "refs": [], "nets": []}


async def get_board_entities(request: Request) -> JSONResponse:
    """Return lightweight cached active board refs and net names for chat entity linkification."""
    force = str(request.query_params.get("refresh") or "").strip().lower() in ("1", "true", "yes")
    res = await asyncio.to_thread(_get_board_entities_sync, force)
    return JSONResponse(res)


async def get_mentions(_request: Request) -> JSONResponse:
    """Return naturally sorted live board footprints, nets, and special tokens for `@` autocomplete."""
    parts: list[dict[str, str]] = []
    nets: list[dict[str, str]] = []
    specials: list[dict[str, str]] = [
        {"token": "DRC", "kind": "special", "detail": "Live DRC violations"},
        {"token": "unrouted", "kind": "special", "detail": "Open unrouted airwires"},
        {"token": "selection", "kind": "special", "detail": "Currently highlighted items"},
    ]
    try:
        _, board = connect()
        for fp in board.get_footprints():
            ref = fp.reference_field.text.value if fp.reference_field else ""
            val = fp.value_field.text.value if fp.value_field else ""
            if ref:
                parts.append({"token": ref, "kind": "part", "detail": val[:26]})
        seen_nets: set[str] = set()
        for n in board.get_nets():
            if n.name and n.name not in seen_nets:
                seen_nets.add(n.name)
                nets.append({"token": n.name, "kind": "net", "detail": "net"})
    except Exception:
        pass
    parts.sort(key=lambda it: _nat_key(it["token"]))
    nets.sort(key=lambda it: _nat_key(it["token"]))
    return JSONResponse({"items": parts + nets + specials})


async def list_conversations(_request: Request) -> JSONResponse:
    items = sorted(_conversations.values(), key=lambda c: c.get("updated_at", 0), reverse=True)
    return JSONResponse(
        {
            "active_local_id": _active_local_id,
            "conversations": [
                {
                    "local_id": c["local_id"],
                    "title": c.get("title") or "New chat",
                    "archived": bool(c.get("archived", False)),
                    "message_count": len(c.get("messages") or []),
                    "change_count": sum(1 for ch in (c.get("changes") or []) if ch.get("status", "pending") == "pending"),
                    "updated_at": c.get("updated_at", 0),
                }
                for c in items
            ],
        }
    )


async def rename_conversation(request: Request) -> JSONResponse:
    body = await request.json()
    local_id = body.get("local_id")
    title = (body.get("title") or "").strip()
    if local_id not in _conversations:
        return JSONResponse({"error": "Not found"}, status_code=404)
    if not title:
        return JSONResponse({"error": "Title cannot be empty"}, status_code=400)
    _conversations[local_id]["title"] = title[:80]
    _conversations[local_id]["updated_at"] = time.time()
    _save_history()
    return JSONResponse({"ok": True, "local_id": local_id, "title": _conversations[local_id]["title"]})


async def archive_conversation(request: Request) -> JSONResponse:
    global _active_local_id
    body = await request.json()
    local_id = body.get("local_id")
    archived = bool(body.get("archived", True))
    if local_id not in _conversations:
        return JSONResponse({"error": "Not found"}, status_code=404)
    _conversations[local_id]["archived"] = archived
    if archived and _active_local_id == local_id:
        non_archived = [
            c for c in sorted(_conversations.values(), key=lambda x: x.get("updated_at", 0), reverse=True)
            if not c.get("archived", False)
        ]
        if non_archived:
            _active_local_id = non_archived[0]["local_id"]
        else:
            _active_local_id = None
            _ensure_active_convo()
    _save_history()
    _broadcast_event({"type": "convo_changed", "active_local_id": _active_local_id})
    return JSONResponse({"ok": True, "active_local_id": _active_local_id})


async def delete_conversation(request: Request) -> JSONResponse:
    global _active_local_id
    body = await request.json()
    local_id = body.get("local_id")
    if local_id not in _conversations:
        return JSONResponse({"error": "Not found"}, status_code=404)
    del _conversations[local_id]
    if _active_local_id == local_id:
        non_archived = [
            c for c in sorted(_conversations.values(), key=lambda x: x.get("updated_at", 0), reverse=True)
            if not c.get("archived", False)
        ]
        if non_archived:
            _active_local_id = non_archived[0]["local_id"]
        else:
            _active_local_id = None
            _ensure_active_convo()
    _save_history()
    _broadcast_event({"type": "convo_changed", "active_local_id": _active_local_id})
    return JSONResponse({"ok": True, "active_local_id": _active_local_id})


def _hydrate_convo_msg_ids(convo: dict[str, Any]) -> None:
    """Ensure every assistant message has a stable `id` and legacy untagged changes attach to the latest assistant msg."""
    last_ai_id = None
    for idx, m in enumerate(convo.get("messages") or []):
        if m.get("role") == "assistant":
            if not m.get("id"):
                m["id"] = f"m_{idx}"
            last_ai_id = m["id"]
    if last_ai_id:
        for ch in convo.get("changes") or []:
            if not ch.get("msg_id"):
                ch["msg_id"] = last_ai_id


async def get_conversation(request: Request) -> JSONResponse:
    local_id = request.path_params["local_id"]
    c = _conversations.get(local_id)
    if not c:
        return JSONResponse({"error": "Not found"}, status_code=404)
    _hydrate_convo_msg_ids(c)
    if any(ch.get("status", "pending") == "pending" and _has_pcb_revert_data(ch) for ch in (c.get("changes") or [])):
        await asyncio.to_thread(_reconcile_pending_changes_sync, False)
    out = dict(c)
    out["changes"] = [_public_change(ch) for ch in (c.get("changes") or [])]
    return JSONResponse(out)


async def select_conversation(request: Request) -> JSONResponse:
    global _active_local_id
    body = await request.json()
    local_id = body.get("local_id")
    if local_id not in _conversations:
        return JSONResponse({"error": "Conversation not found"}, status_code=404)
    _active_local_id = local_id
    c = _conversations[local_id]
    _hydrate_convo_msg_ids(c)
    if any(ch.get("status", "pending") == "pending" and _has_pcb_revert_data(ch) for ch in (c.get("changes") or [])):
        await asyncio.to_thread(_reconcile_pending_changes_sync, False)
    _save_history()
    out = dict(c)
    out["changes"] = [_public_change(ch) for ch in (c.get("changes") or [])]
    _broadcast_event({"type": "convo_changed", "active_local_id": _active_local_id})
    return JSONResponse(out)


async def new_conversation(_request: Request) -> JSONResponse:
    global _active_local_id
    if _active_local_id and _active_local_id in _conversations:
        cur = _conversations[_active_local_id]
        if not cur.get("messages"):
            out = dict(cur)
            out["changes"] = [_public_change(ch) for ch in (cur.get("changes") or [])]
            return JSONResponse(out)
    _active_local_id = None
    convo = _ensure_active_convo()
    _broadcast_event({"type": "convo_changed", "active_local_id": convo["local_id"]})
    return JSONResponse(convo)


def _commit_staged_schematic_sync(ch: dict[str, Any]) -> list[dict[str, Any]]:
    """Write any staged pin-swap schematic edits to `.kicad_sch` on disk when the user clicks Accept."""
    staged = ch.get("staged_schematic_sync") or []
    if not staged:
        return []
    from tools.codesign import commit_staged_schematic_swap
    from tools.schematic import _find_project_schematics

    # Refuse up front (keeping the change pending and staged) if the editor has unsaved edits.
    try:
        _, sheets = _find_project_schematics()
        check_schematic_writable(sheets)
    except SchematicGuardError as exc:
        return [{"blocked": True, "updated": False, "error": str(exc), "code": exc.code}]

    results: list[dict[str, Any]] = []
    remaining: list[dict[str, Any]] = []
    any_ok = False
    for item in staged:
        ref = str(item.get("ref") or "")
        nmap = item.get("net_swap_map") or {}
        if ref and nmap:
            try:
                res = commit_staged_schematic_swap(ref, nmap)
            except SchematicGuardError as exc:
                res = {"blocked": True, "updated": False, "error": str(exc), "code": exc.code}
                remaining.append(item)  # keep for the next Accept
            results.append({"ref": ref, **res})
            if res.get("updated"):
                any_ok = True
    if remaining:
        ch["staged_schematic_sync"] = remaining
    else:
        if any_ok:
            ch["label"] = str(ch.get("label") or "").replace("(PCB · SCH staged)", "(PCB + SCH synced)")
        ch.pop("staged_schematic_sync", None)
    return results


async def approve_change(request: Request) -> JSONResponse:
    body = await request.json()
    cid = body.get("id")
    convo = _ensure_active_convo()
    sch_synced: list[dict[str, Any]] = []
    for ch in convo.get("changes") or []:
        if ch.get("id") == cid and ch.get("status", "pending") == "pending":
            if ch.get("staged_schematic_sync"):
                sch_synced = await asyncio.to_thread(_commit_staged_schematic_sync, ch)
                blocked = next((r for r in sch_synced if r.get("blocked")), None)
                if blocked:  # keep pending; un-committed swaps stay staged
                    _save_history()
                    return JSONResponse(
                        {
                            "ok": False,
                            "error": blocked.get("error"),
                            "code": blocked.get("code"),
                            "schematic_synced": sch_synced,
                            "changes": [_public_change(c) for c in convo["changes"]],
                        },
                        status_code=409,
                    )
            _mark_change_resolved(ch, "accepted")
            break
    _save_history()
    pub = [_public_change(ch) for ch in convo["changes"]]
    _broadcast_event({"type": "changes_updated", "local_id": convo["local_id"], "changes": pub})
    return JSONResponse({"ok": True, "schematic_synced": sch_synced, "changes": pub})


async def accept_all_changes(request: Request) -> JSONResponse:
    msg_id = None
    try:
        body = await request.json()
        if isinstance(body, dict):
            msg_id = body.get("msg_id")
    except Exception:
        pass
    convo = _ensure_active_convo()
    _hydrate_convo_msg_ids(convo)
    accepted = 0
    sch_synced: list[dict[str, Any]] = []
    blocked_errors: list[str] = []
    for ch in convo.get("changes") or []:
        if ch.get("status", "pending") != "pending":
            continue
        if msg_id and ch.get("msg_id") != msg_id:
            continue
        if ch.get("staged_schematic_sync"):
            res_list = await asyncio.to_thread(_commit_staged_schematic_sync, ch)
            sch_synced.extend(res_list)
            if any(r.get("blocked") for r in res_list):
                blocked_errors.append(next(r.get("error") for r in res_list if r.get("blocked")))
                continue  # keep this change pending + staged
        _mark_change_resolved(ch, "accepted")
        accepted += 1
    if msg_id and not blocked_errors and msg_id in _turn_baseline_snaps:
        _turn_baseline_snaps.pop(msg_id, None)
        _save_turn_baselines()
    _save_history()
    pub = [_public_change(ch) for ch in convo["changes"]]
    _broadcast_event({"type": "changes_updated", "local_id": convo["local_id"], "changes": pub})
    return JSONResponse(
        {
            "ok": not blocked_errors,
            "accepted": accepted,
            "schematic_synced": sch_synced,
            "errors": blocked_errors,
            "changes": pub,
        }
    )


async def reject_change(request: Request) -> JSONResponse:
    body = await request.json()
    cid = body.get("id")
    convo = _ensure_active_convo()
    target = next(
        (ch for ch in convo.get("changes", []) if ch.get("id") == cid and ch.get("status", "pending") == "pending"),
        None,
    )
    if target is None:
        return JSONResponse({"ok": False, "error": "Pending change not found"}, status_code=404)
    # If already reverted/discarded on the live board, mark cleanly rejected without re-mutating!
    live_snap = await asyncio.to_thread(_capture_board_snapshot) if _has_pcb_revert_data(target) else None
    if live_snap is not None and _is_change_reverted_on_board(target, live_snap):
        try:
            _restore_discarded_schematic_if_unmodified(target, raise_on_guard=True)
        except SchematicGuardError as exc:
            pub = [_public_change(ch) for ch in convo["changes"]]
            return JSONResponse({"ok": False, "error": str(exc), "code": exc.code, "changes": pub}, status_code=409)
        _mark_change_resolved(target, "rejected", reason="Discarded in KiCad")
        _save_history()
        res: dict[str, Any] = {"ok": True, "already_reverted": True}
    else:
        res = await asyncio.to_thread(_apply_revert_on_board, target)
        if res.get("ok"):
            _mark_change_resolved(target, "rejected", reason="Rejected")
            _save_history()
    pub = [_public_change(ch) for ch in convo["changes"]]
    _broadcast_event({"type": "changes_updated", "local_id": convo["local_id"], "changes": pub})
    return JSONResponse({**res, "changes": pub})


async def reject_all_changes(request: Request) -> JSONResponse:
    msg_id = None
    try:
        body = await request.json()
        if isinstance(body, dict):
            msg_id = body.get("msg_id")
    except Exception:
        pass
    convo = _ensure_active_convo()
    _hydrate_convo_msg_ids(convo)
    all_cur = list(convo.get("changes") or [])
    targets = [
        ch for ch in all_cur
        if ch.get("status", "pending") == "pending" and (not msg_id or ch.get("msg_id") == msg_id)
    ]
    reverted = 0
    pcb_reverted = 0
    errors = []
    has_pcb_targets = any(_has_pcb_revert_data(c) for c in targets)

    # Atomic turn-level exact revert: if rejecting an entire response that has a saved pre-turn baseline snapshot
    # (and no individual row in that response was already accepted), diff pre-turn baseline vs live board in ONE shot!
    # This eliminates multi-step UUID mismatches and false "Discarded in KiCad" skips completely.
    eff_msg_id = msg_id
    if not eff_msg_id and targets:
        target_msg_ids = {c.get("msg_id") for c in targets if c.get("msg_id")}
        if len(target_msg_ids) == 1:
            eff_msg_id = next(iter(target_msg_ids))
    all_msg_rows = [c for c in all_cur if eff_msg_id and c.get("msg_id") == eff_msg_id]
    any_accepted_in_msg = any(c.get("status") == "accepted" for c in all_msg_rows)
    base_snap = _turn_baseline_snaps.get(eff_msg_id) if (eff_msg_id and not any_accepted_in_msg) else None

    if base_snap is not None and has_pcb_targets and targets:
        # 1) Restore earliest pre-turn `.kicad_sch` snapshots if any schematic files were edited.
        #    Validated first (unsaved editor edits / file changed since the agent's last write) so a
        #    refusal leaves both schematic and PCB untouched.
        earliest_sch: dict[str, str] = {}
        latest_hashes: dict[str, str] = {}
        for ch in targets:
            r = ch.get("revert") or {}
            for fpath_str, btxt in (r.get("schematic_files") or {}).items():
                if fpath_str not in earliest_sch:
                    earliest_sch[fpath_str] = btxt
            for fpath_str, hval in (r.get("schematic_after_hashes") or {}).items():
                latest_hashes[fpath_str] = hval
        if earliest_sch:
            try:
                await asyncio.to_thread(restore_schematic_files, earliest_sch, latest_hashes)
            except SchematicGuardError as exc:
                return JSONResponse(
                    {
                        "ok": False,
                        "reverted": 0,
                        "error": str(exc),
                        "code": exc.code,
                        "errors": [str(exc)],
                        "changes": [_public_change(c) for c in convo["changes"]],
                    },
                    status_code=409,
                )
            except Exception as exc:
                errors.append(f"schematic restore: {exc}")

        # 2) Compute exact net PCB diff from pre-turn baseline to current live board and revert atomically!
        live_snap = await asyncio.to_thread(_capture_board_snapshot)
        net_rev = _compute_revert_payload(base_snap, live_snap)
        zones_refilled = False
        if _has_revert_data(net_rev):
            res = await asyncio.to_thread(
                _apply_revert_on_board, {"label": f"revert response {eff_msg_id}", "revert": net_rev}, True
            )
            if res.get("ok"):
                zones_refilled = bool(res.get("zones_refilled"))
                pcb_reverted = len(targets)
            else:
                errors.append(str(res.get("error") or "Atomic board revert failed"))
        if not errors:
            for ch in targets:
                _mark_change_resolved(ch, "rejected", reason="Rejected")
                reverted += 1
            _turn_baseline_snaps.pop(eff_msg_id, None)
            _save_turn_baselines()
        _save_history()
        pub = [_public_change(ch) for ch in convo["changes"]]
        _broadcast_event({"type": "changes_updated", "local_id": convo["local_id"], "changes": pub})
        return JSONResponse(
            {
                "ok": len(errors) == 0,
                "reverted": reverted,
                "atomic_baseline_revert": True,
                "zones_refilled": zones_refilled,
                "errors": errors,
                "changes": pub,
            }
        )

    # Fallback: per-row reverse replay (only skip via live_snap when rejecting a single isolated change).
    # Precompute cross-step UUID relationships so recreating tracks/vias that were created and later
    # ripped/simplified within the same rejected batch never leaves orphaned new-UUID items behind.
    batch_ctx = _build_batch_revert_context(targets) if len(targets) > 1 else None
    live_snap = await asyncio.to_thread(_capture_board_snapshot) if (len(targets) == 1 and has_pcb_targets) else None
    for ch in reversed(targets):
        if live_snap is not None and _is_change_reverted_on_board(ch, live_snap):
            try:
                _restore_discarded_schematic_if_unmodified(ch, raise_on_guard=True)
            except SchematicGuardError as exc:
                errors.append(f"{ch.get('label')}: {exc}")
                continue
            _mark_change_resolved(ch, "rejected", reason="Discarded in KiCad")
            reverted += 1
            continue
        is_pcb = _has_pcb_revert_data(ch)
        eff_ch = _filter_change_for_batch_revert(ch, batch_ctx) if batch_ctx is not None else ch
        if batch_ctx is not None and not _has_revert_data(eff_ch.get("revert")):
            _mark_change_resolved(ch, "rejected", reason="Rejected")
            reverted += 1
            continue
        res = await asyncio.to_thread(_apply_revert_on_board, eff_ch, False)
        if res.get("ok"):
            _mark_change_resolved(ch, "rejected", reason="Rejected")
            reverted += 1
            if is_pcb:
                pcb_reverted += 1
        else:
            errors.append(f"{ch.get('label')}: {res.get('error')}")
    zones_refilled = False
    if pcb_reverted > 0:
        zones_refilled = await asyncio.to_thread(_refill_live_board_zones)
    _save_history()
    pub = [_public_change(ch) for ch in convo["changes"]]
    _broadcast_event({"type": "changes_updated", "local_id": convo["local_id"], "changes": pub})
    return JSONResponse(
        {
            "ok": len(errors) == 0,
            "reverted": reverted,
            "zones_refilled": zones_refilled,
            "errors": errors,
            "changes": pub,
        }
    )


async def board_lifecycle(request: Request) -> JSONResponse:
    """Receive KiCad PCB/Schematic editor open & close events (detects Discard Changes vs Save)."""
    body = await request.json()
    ev = str(body.get("event") or "").lower()
    editor = str(body.get("editor") or "pcb").lower()
    board_path = str(body.get("board_path") or "")
    board_mtime_ns = int(body.get("board_mtime_ns") or 0)
    saved = bool(body.get("saved", False))

    if editor == "pcb" and ev == "closed":
        _invalidate_board_entities_cache()
        res = _mark_discarded_on_board_close(board_path, board_mtime_ns, saved)
        return JSONResponse(res)
    if editor == "pcb" and ev == "opened":
        _invalidate_board_entities_cache()
        res = await asyncio.to_thread(_reconcile_pending_changes_sync, True)
        return JSONResponse(res)
    return JSONResponse({"ok": True, "marked": 0})


async def reconcile_changes_endpoint(_request: Request) -> JSONResponse:
    res = await asyncio.to_thread(_reconcile_pending_changes_sync, True)
    active = _conversations.get(_active_local_id) if _active_local_id else None
    pub = [_public_change(ch) for ch in (active.get("changes") or [])] if active else []
    return JSONResponse({**res, "changes": pub})


_COORD_STR_RE = re.compile(
    r"^\s*\(?\s*([+-]?\d+(?:\.\d+)?)\s*(?:mm)?\s*,\s*([+-]?\d+(?:\.\d+)?)\s*(?:mm)?\s*\)?\s*$",
    re.IGNORECASE,
)


def _parse_coord_value(val: Any) -> tuple[float, float] | None:
    """Parse [x_mm, y_mm] or '182.4, 114.2' (optional parens/'mm') into finite (x_mm, y_mm)."""
    if isinstance(val, (list, tuple)) and len(val) == 2:
        if isinstance(val[0], bool) or isinstance(val[1], bool):
            return None
        try:
            x, y = float(val[0]), float(val[1])
        except (TypeError, ValueError):
            return None
        if math.isfinite(x) and math.isfinite(y):
            return (x, y)
        return None
    if isinstance(val, str):
        m = _COORD_STR_RE.match(val)
        if m:
            x, y = float(m.group(1)), float(m.group(2))
            if math.isfinite(x) and math.isfinite(y):
                return (x, y)
    return None


def _pt_seg_dist_mm(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq <= 1e-12:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / seg_len_sq))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _try_run_kicad_action(board: Any, action_name: str) -> bool:
    """Best-effort KiCad UI action (e.g. common.Control.zoomFitSelection / cross-probe); never raises."""
    try:
        from kipy.proto.common.commands import RunAction, RunActionResponse

        low_client = getattr(board, "_kicad", None)
        if low_client is not None and hasattr(low_client, "send"):
            cmd = RunAction()
            cmd.action = action_name
            resp = low_client.send(cmd, RunActionResponse)
            return int(getattr(resp, "status", 0)) == 1
        high_client = getattr(board, "_ag_kicad_client", None)
        if high_client is not None:
            if hasattr(high_client, "run_action"):
                high_client.run_action(action_name)
                return True
            inner = getattr(high_client, "_client", None)
            if inner is not None and hasattr(inner, "send"):
                cmd = RunAction()
                cmd.action = action_name
                resp = inner.send(cmd, RunActionResponse)
                return int(getattr(resp, "status", 0)) == 1
        return False
    except Exception:
        return False


def _zoom_selection_comfortably(board: Any, item_for_size: Any = None) -> None:
    """Zoom to selection and back out slightly so the component is centered in its subcircuit neighborhood."""
    if not _try_run_kicad_action(board, "common.Control.zoomFitSelection"):
        return
    steps = 3
    if item_for_size is not None:
        try:
            bb = board.get_item_bounding_box(item_for_size)
            if bb is not None:
                span = max(to_mm(bb.size.x), to_mm(bb.size.y))
                if span < 5.0:
                    steps = 4
                elif span < 15.0:
                    steps = 3
                elif span < 30.0:
                    steps = 2
                else:
                    steps = 1
        except Exception:
            steps = 3
    for _ in range(steps):
        if not _try_run_kicad_action(board, "common.Control.zoomOutCenter"):
            _try_run_kicad_action(board, "common.Control.zoomOut")
            break


def _highlight_entity_sync(kind: str, value: Any) -> dict[str, Any]:
    """Select and pan/zoom to a footprint ref, net, or (x, y) board coordinate in KiCad IPC."""
    try:
        _, board = connect()
    except Exception:
        return {"ok": False, "error": "KiCad IPC not connected"}

    if kind == "ref":
        ref = str(value).strip()
        by_ref = fp_by_ref(board)
        matched_ref = ref if ref in by_ref else next((k for k in by_ref if k.lower() == ref.lower()), None)
        if matched_ref is None:
            return {
                "ok": True,
                "kind": "ref",
                "value": ref,
                "selected": 0,
                "pos_mm": None,
                "message": f"Component {ref} not found on active board",
            }
        fp = by_ref[matched_ref]
        pos_mm: list[float] | None = None
        try:
            pos_mm = [round(to_mm(fp.position.x), 2), round(to_mm(fp.position.y), 2)]
        except Exception:
            pos_mm = None
        board.clear_selection()
        board.add_to_selection([fp])
        _try_run_kicad_action(board, "pcbnew.InteractiveSelection.SelectOnSchematic")
        _zoom_selection_comfortably(board, fp)
        msg = f"Highlighted {matched_ref}"
        return {
            "ok": True,
            "kind": "ref",
            "value": matched_ref,
            "selected": 1,
            "pos_mm": pos_mm,
            "message": msg,
        }

    if kind == "net":
        raw_net = str(value).strip()
        try:
            all_net_names = [n.name for n in board.get_nets() if getattr(n, "name", None)]
        except Exception:
            all_net_names = []
        resolved = resolve_net_name(all_net_names, raw_net)
        target_norm = normalize_net_name(resolved)
        display_net = resolved.replace("{slash}", "/")

        matched_tracks: list[Any] = []
        for tr in board.get_tracks():
            tnet = tr.net.name if getattr(tr, "net", None) and getattr(tr.net, "name", None) else ""
            if tnet and normalize_net_name(tnet) == target_norm:
                matched_tracks.append(tr)
        matched_vias: list[Any] = []
        for v in board.get_vias():
            vnet = v.net.name if getattr(v, "net", None) and getattr(v.net, "name", None) else ""
            if vnet and normalize_net_name(vnet) == target_norm:
                matched_vias.append(v)

        to_select: list[Any] = matched_tracks + matched_vias
        n_pads = 0
        if not to_select:
            for fp in board.get_footprints():
                defn = getattr(fp, "definition", None)
                if not defn:
                    continue
                for pad in getattr(defn, "pads", None) or []:
                    pnet = pad.net.name if getattr(pad, "net", None) and getattr(pad.net, "name", None) else ""
                    if pnet and normalize_net_name(pnet) == target_norm:
                        to_select.append(pad)
                        n_pads += 1

        board.clear_selection()
        if to_select:
            board.add_to_selection(to_select)
            _try_run_kicad_action(board, "pcbnew.EditorControl.highlightNetSelection")
            _zoom_selection_comfortably(board, None)

        n_tr, n_v = len(matched_tracks), len(matched_vias)
        if n_tr or n_v:
            t_lbl = "track" if n_tr == 1 else "tracks"
            v_lbl = "via" if n_v == 1 else "vias"
            msg = f"Highlighted net {display_net} ({n_tr} {t_lbl}, {n_v} {v_lbl})"
        elif n_pads:
            p_lbl = "pad" if n_pads == 1 else "pads"
            msg = f"Highlighted net {display_net} ({n_pads} {p_lbl}, 0 tracks, 0 vias)"
        else:
            msg = f"No tracks or vias found on net {display_net}"
        return {
            "ok": True,
            "kind": "net",
            "value": resolved,
            "selected": len(to_select),
            "tracks": n_tr,
            "vias": n_v,
            "message": msg,
        }

    # kind == "coord"
    x_mm, y_mm = value
    radius_mm = 3.5
    fallback_radius_mm = 8.0
    near_fps: list[tuple[float, str, Any]] = []
    closest_fp: tuple[float, str, Any] | None = None
    for fp in board.get_footprints():
        rfield = getattr(fp, "reference_field", None)
        rtext = getattr(rfield, "text", None) if rfield is not None else None
        ref = str(getattr(rtext, "value", "") or "").strip()
        try:
            fx = to_mm(fp.position.x)
            fy = to_mm(fp.position.y)
        except Exception:
            continue
        dist = math.hypot(fx - x_mm, fy - y_mm)
        if dist <= radius_mm:
            near_fps.append((dist, ref, fp))
        if dist <= fallback_radius_mm and (closest_fp is None or dist < closest_fp[0]):
            closest_fp = (dist, ref, fp)
    near_fps.sort(key=lambda item: item[0])
    if not near_fps and closest_fp is not None:
        near_fps = [closest_fp]

    near_tracks: list[Any] = []
    for tr in board.get_tracks():
        try:
            sx, sy = to_mm(tr.start.x), to_mm(tr.start.y)
            ex, ey = to_mm(tr.end.x), to_mm(tr.end.y)
            d = _pt_seg_dist_mm(x_mm, y_mm, sx, sy, ex, ey)
            if d <= radius_mm:
                near_tracks.append(tr)
        except Exception:
            continue

    near_vias: list[Any] = []
    for v in board.get_vias():
        try:
            vx, vy = to_mm(v.position.x), to_mm(v.position.y)
            if math.hypot(vx - x_mm, vy - y_mm) <= radius_mm:
                near_vias.append(v)
        except Exception:
            continue

    nearest_ref = next((ref for _, ref, _ in near_fps if ref), None)
    to_select = [fp for _, _, fp in near_fps] + near_tracks + near_vias
    board.clear_selection()
    if to_select:
        board.add_to_selection(to_select)
        _zoom_selection_comfortably(board, near_fps[0][2] if near_fps else None)

    if nearest_ref:
        msg = f"Highlighted {nearest_ref} near ({x_mm:.1f}, {y_mm:.1f} mm)"
    elif to_select:
        lbl = "item" if len(to_select) == 1 else "items"
        msg = f"Highlighted {len(to_select)} copper {lbl} near ({x_mm:.1f}, {y_mm:.1f} mm)"
    else:
        msg = f"No footprints or tracks found near ({x_mm:.1f}, {y_mm:.1f} mm)"
    return {
        "ok": True,
        "kind": "coord",
        "value": [round(x_mm, 3), round(y_mm, 3)],
        "nearest_ref": nearest_ref,
        "selected": len(to_select),
        "message": msg,
    }


async def highlight_on_pcb(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"ok": False, "error": "Invalid JSON body."}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"ok": False, "error": "JSON body must be an object."}, status_code=400)

    if "kind" in body:
        kind = str(body.get("kind") or "").strip().lower()
        if kind not in ("ref", "net", "coord"):
            return JSONResponse(
                {"ok": False, "error": f"Invalid highlight kind: {kind!r}. Expected 'ref', 'net', or 'coord'."},
                status_code=400,
            )
        raw_val = body.get("value")
        if kind in ("ref", "net"):
            if not isinstance(raw_val, str) or not raw_val.strip():
                return JSONResponse(
                    {"ok": False, "error": f"Highlight value for kind '{kind}' must be a non-empty string."},
                    status_code=400,
                )
            parsed_val: Any = raw_val.strip()
        else:
            parsed_coord = _parse_coord_value(raw_val)
            if parsed_coord is None:
                return JSONResponse(
                    {"ok": False, "error": "Invalid coordinate value; expected [x_mm, y_mm] or 'x, y'."},
                    status_code=400,
                )
            parsed_val = parsed_coord
        res = await asyncio.to_thread(_highlight_entity_sync, kind, parsed_val)
        return JSONResponse(res)

    if any(k in body for k in ("refs", "nets", "pins")):
        refs = [str(r) for r in (body.get("refs") or []) if r]
        nets = [str(n) for n in (body.get("nets") or []) if n]
        pins = [p for p in (body.get("pins") or []) if isinstance(p, dict) and p.get("ref")]

        def _do_hl() -> dict[str, Any]:
            try:
                _, board = connect()
            except Exception:
                return {"ok": False, "error": "KiCad IPC not connected"}
            return highlight_items_on_pcb_and_schematic(board, refs=refs, nets=nets, pins=pins)

        res = await asyncio.to_thread(_do_hl)
        return JSONResponse(res)

    return JSONResponse(
        {"ok": False, "error": "Missing required 'kind' field ('ref', 'net', or 'coord')."},
        status_code=400,
    )


# ---------------------------------------------------------------------------
# Pluggable Agent Streaming Runners (Antigravity / Claude Code / Codex)
# ---------------------------------------------------------------------------

KICAD_SYSTEM_PREAMBLE = (
    "[KiCad AI Chat] Live KiCad 9/10 PCB + Schematic session via `kicad-pilot` MCP tools.\n"
    "WORKFLOW & QUALITY RULES:\n"
    "1. DISCOVERY & CHECKPOINTS: Start subcircuit edits with `inspect_context(references=[...])` (NEVER shell out to "
    "python scripts to parse `.kicad_pcb` when MCP tools provide the data). Before risky multi-step refactors or "
    "trace rips, save a `checkpoint_board(label)` to verify with `diff_since_checkpoint` or revert via `rollback_board`.\n"
    "2. FAST SUBCIRCUIT EXECUTION: For single-subcircuit tasks (USB, LDO, buck, sensor, channel), skip checklist/plan "
    "calls (`update_steps`/`board_plan`), inspect once, place parts in 1 call, batch all subcircuit signal/diff-pair "
    "nets into 1-2 `autoroute(..., fast=True)` calls, then finish with 1 `stitch_ground` + at most 1 cropped "
    "`render_board(view='2d', box_mm=[...])` check. Use `move_footprints(mode='reroute')` for routed clusters and "
    "batch manual stubs/vias into one `route_manual` call. Run `run_verification(scope='pcb')` once at the end.\n"
    "3. HIGHLIGHTING & ATTACHMENTS: Whenever pointing the user at parts or copper (narrow tracks, stubs, parts to "
    "move), highlight them live with `highlight_in_kicad`. Inspect attached screenshot paths with `read_file`.\n"
    "4. FULL-BOARD P&R ORDER:\n"
    "   (a) Configure all NetClasses in ONE `set_net_classes(classes=[...])` call so `autoroute` and `route_manual` "
    "inherit consistent widths.\n"
    "   (b) Place parts via `place_parts(mode='offboard')` (defer `TP*` test points), preserve isolated ground islands "
    "and guard rings (>= 4 mm bridge clearance), align symmetric pairs, and run `optimize_placement` per zone. Run "
    "`run_design_audit(checks=['placement','decoupling'])` before routing.\n"
    "   (c) Route in priority order: coupled diff pairs (`autoroute(diff_pairs=[...])`) and short local analog/"
    "subcircuit nets FIRST -> power trunks along clean corridors away from analog/sensor zones -> general signals "
    "(batch 10-20 nets per `autoroute(net_names=[...], fast=True)`). Keep I2C/USB/analog away from switchers/inductors.\n"
    "   (d) Finish with `place_parts(mode='test_points')`, `polish_traces`, `manage_zones(action='refill')`, "
    "`stitch_ground`, `run_design_audit(checks=['power_rails'])`, and `manage_silkscreen`.\n"
    "5. VISUAL SIGN-OFF & CONCISE REPLIES: After multi-step placement/routing, visually check one cropped "
    "`render_board(view='2d', box_mm=[...])` for alignment, diff-pair coupling, and zero `hole_clearance` / "
    "`starved_thermal` / `items_not_allowed` / `unrouted` errors, fixing issues before finishing. Keep your final "
    "reply to 3-6 crisp bullets naming clickable component refs (`R6`, `D4`) and nets (`USBD+`), what changed, "
    "and DRC/unrouted status. STRICTLY FORBIDDEN in your reply text: raw `(x, y)` coordinates, `mm` placement "
    "positions, rotation angles unless asked, or internal `.renders/*.png` filenames / `file://` image links — "
    "the user is looking directly at live KiCad."
)

KICAD_FOLLOWUP_REMINDER = (
    "[KiCad Pilot Rules] Fast path: use MCP tools directly — NO `update_steps`/checklists and NO "
    "`run_command`/python scripts for subcircuit edits; batch nets with `autoroute(..., fast=True)`. "
    "Final reply: 3–5 crisp bullets naming clickable component refs (`R6`, `D4`) and nets (`USBD+`) only. "
    "STRICTLY FORBIDDEN in your reply: raw `(x, y)` coordinates, `mm` placement positions, rotation angles "
    "(unless explicitly asked), or `.renders/*.png` filenames."
)

_MAX_CUSTOM_RULES_CHARS = 4096


def _load_custom_instructions(work_cwd: str | None = None) -> str:
    """Load optional persistent user/project rules that survive updates without editing server.py.

    Checks `~/.kicad-pilot/instructions.md` (global) and `<project>/KICAD_PILOT.md` or
    `<project>/.kicad-pilot-rules.md` (project-local), capping each file at 4 KiB.
    """
    candidates: list[tuple[str, Path]] = [("user", Path.home() / ".kicad-pilot" / "instructions.md")]
    if work_cwd:
        proj_dir = Path(work_cwd)
        for fname in ("KICAD_PILOT.md", ".kicad-pilot-rules.md"):
            cand = proj_dir / fname
            if cand.is_file():
                candidates.append(("project", cand))
                break

    parts: list[str] = []
    for scope, path in candidates:
        try:
            if not path.is_file():
                continue
            txt = path.read_text(encoding="utf-8", errors="replace").strip()
            if not txt:
                continue
            if len(txt) > _MAX_CUSTOM_RULES_CHARS:
                txt = txt[:_MAX_CUSTOM_RULES_CHARS] + "\n...[truncated]"
            parts.append(f"[{scope} rules: {path.name}]\n{txt}")
        except OSError:
            continue
    return "\n\n".join(parts)


def _build_system_preamble(work_cwd: str | None = None) -> str:
    """Assemble the system preamble respecting KICAD_PILOT_AUTO_DRC (auto|1|0) and standing user/project rules."""
    from tools.design_rules import auto_drc_mode

    preamble = KICAD_SYSTEM_PREAMBLE
    mode = auto_drc_mode()
    if mode == "off":
        preamble += (
            "\n\n[AUTO-DRC DISABLED — KICAD_PILOT_AUTO_DRC=0]: "
            "Do NOT call `run_live_drc`, `verify_drc_and_erc`, `run_schematic_erc`, or `render_board_view(..., include_drc_hotspots=True)` "
            "unless the user explicitly asks you to run DRC/ERC in their message. Use `include_drc_hotspots=False` when rendering views "
            "and rely on cheap local collision checks during edits."
        )
    elif mode == "always":
        preamble += (
            "\n\n[AUTO-DRC STRICT — KICAD_PILOT_AUTO_DRC=1]: "
            "Always verify edits with `verify_drc_and_erc` (or `run_live_drc`) after placement/routing changes and report any new violations."
        )

    custom = _load_custom_instructions(work_cwd)
    if custom:
        preamble += f"\n\n[User / Project Standing Rules]\n{custom}"
    return preamble


async def _stream_agy(
    convo: dict[str, Any],
    assistant_msg: dict[str, Any],
    prompt_text: str,
    model_id: str,
    effort: str | None = None,
    *,
    system_preamble: str | None = None,
) -> AsyncIterator[str]:
    if not AGY_BIN:
        yield f"data: {json.dumps({'type': 'error', 'text': 'Antigravity CLI (agy) not found.'})}\n\n"
        return

    agy_cid = convo.get("agy_conversation_id")
    model_id, effort = _agy_model_args(model_id, effort)
    cmd = [
        AGY_BIN,
        "--model",
        model_id,
        "--output-format",
        "stream-json",
        "--disable-slash-commands",
    ]
    if effort:
        cmd.extend(["--effort", effort])
    if ALLOW_UNSAFE_PERMISSIONS:
        cmd.append("--dangerously-skip-permissions")
    else:
        # Keep terminal sandbox enabled while allowing KiCad Pilot MCP tools in non-interactive print mode.
        agy_settings = json.dumps({
            "permissions": {
                "allow": [
                    "mcp(kicad-pilot/*)",
                    "mcp(kicad-ipc/*)",
                    "mcp(kicad-pilot)",
                    "mcp(kicad-ipc)",
                ]
            }
        })
        cmd.extend(["--sandbox", "--settings", agy_settings])
    work_cwd = await asyncio.to_thread(_resolve_workspace_cwd)
    if agy_cid:
        rem = system_preamble if system_preamble is not None else KICAD_FOLLOWUP_REMINDER
        cmd.extend(["--conversation", agy_cid, "-p", f"{rem}\n\nUser: {prompt_text}"])
    else:
        pre = system_preamble if system_preamble is not None else _build_system_preamble(work_cwd)
        cmd.extend(["-p", f"{pre}\n\nUser: {prompt_text}"])

    global _active_proc
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=work_cwd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        limit=SUBPROCESS_STREAM_LIMIT,
    )
    _active_proc = proc
    streamed_any = False
    result_error = ""
    emitted_error = False
    auth_required = False
    stderr_lines: list[str] = []
    step_slots: dict[int, int] = {}
    before_snaps: dict[int, dict[str, Any] | None] = {}
    turn_start_ts = time.time()
    rolling_snap = await asyncio.to_thread(_capture_board_snapshot)
    assert proc.stdout is not None

    async def _watch_agy_stderr() -> None:
        nonlocal auth_required
        if not proc.stderr:
            return
        try:
            async for raw_err in proc.stderr:
                s = raw_err.decode("utf-8", errors="replace").strip()
                if not s:
                    continue
                stderr_lines.append(s)
                low = s.lower()
                if (
                    "authentication required" in low
                    or "please sign in" in low
                    or "paste the authorization code" in low
                ):
                    auth_required = True
                    try:
                        proc.terminate()
                    except Exception:
                        pass
        except Exception:
            pass

    stderr_task = asyncio.create_task(_watch_agy_stderr())

    async for raw_line in proc.stdout:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue

        ev_type = ev.get("event")
        if ev_type == "init":
            if ev.get("conversation_id"):
                convo["agy_conversation_id"] = ev["conversation_id"]
                _save_history()
        elif ev_type == "step_update":
            su = ev.get("step_update") or {}
            step_type = su.get("step_type", "")
            step_idx = int(su.get("step_index", -1))
            delta = su.get("text_delta", "")
            thought_delta = su.get("thinking_delta") or su.get("thought_delta") or (
                delta if step_type in ("thought", "thinking", "reasoning", "planner") else ""
            )
            if thought_delta:
                assistant_msg["reasoning"] = (assistant_msg.get("reasoning") or "") + thought_delta
                snippet = thought_delta.strip().splitlines()[-1][:70] if thought_delta.strip() else "Reasoning..."
                yield f"data: {json.dumps({'type': 'reasoning', 'text': thought_delta, 'current': f'Thinking: {snippet}'})}\n\n"
            elif delta:
                streamed_any = True
                assistant_msg["text"] += delta
                yield f"data: {json.dumps({'type': 'token', 'text': delta})}\n\n"
            elif step_type == "tool":
                tinfo = su.get("tool_info") or {}
                params = tinfo.get("parameters") or {}
                tname = su.get("tool_name") or ""
                is_kicad = tname == "call_mcp_tool" and params.get("ServerName") in ("kicad-pilot", "kicad-ipc")
                fn = params.get("ToolName") or ""
                args = params.get("Arguments") or {}
                is_mut = is_kicad and fn in MUTATING_KICAD_TOOLS
                done = su.get("state") == "DONE"
                dur = su.get("duration_seconds")
                dur_s = f" ({dur:.1f}s)" if (done and isinstance(dur, (int, float))) else ""

                if is_mut and not done and step_idx not in before_snaps:
                    before_snaps[step_idx] = await asyncio.to_thread(_capture_board_snapshot)

                if is_kicad:
                    label = f"{_tool_verb_label(fn, args)}{dur_s}"
                elif tname in ("view_file", "read_file"):
                    p = Path(str(params.get("Path") or params.get("AbsolutePath") or "file")).name
                    label = (f"Inspecting board image{dur_s}" if p.endswith(".png") else f"Reading {p}{dur_s}")
                else:
                    label = f"{tname or 'Working...'}{dur_s}"

                if step_idx in step_slots:
                    assistant_msg["steps"][step_slots[step_idx]] = label
                else:
                    step_slots[step_idx] = len(assistant_msg["steps"])
                    assistant_msg["steps"].append(label)
                yield f"data: {json.dumps({'type': 'activity', 'current': label, 'steps': assistant_msg['steps']})}\n\n"

                if is_mut and done:
                    rev = _pop_latest_journal_revert(fn, turn_start_ts)
                    after_snap = await asyncio.to_thread(_capture_board_snapshot)
                    if not _has_revert_data(rev):
                        bsnap = before_snaps.pop(step_idx, None) or rolling_snap
                        rev = _compute_revert_payload(bsnap, after_snap)
                    else:
                        before_snaps.pop(step_idx, None)
                    if after_snap is not None:
                        rolling_snap = after_snap
                    new_changes = _collect_changes_for_tool(fn, args, rev)
                    if new_changes:
                        for ch in new_changes:
                            ch["msg_id"] = assistant_msg.get("id")
                            convo["changes"].append(ch)
                            yield f"data: {json.dumps({'type': 'change', 'change': _public_change(ch)})}\n\n"
                        _save_history()

        elif ev_type == "result":
            res = ev.get("result") or {}
            if res.get("conversation_id"):
                convo["agy_conversation_id"] = res["conversation_id"]
            if res.get("is_error") or res.get("error"):
                # Usage-limit and API errors arrive in the result event (even mid-turn), not on stderr.
                result_error = str(res.get("error") or res.get("response") or res.get("message") or "").strip() or "agy error"
            elif not streamed_any and res.get("response"):
                assistant_msg["text"] = res["response"]
                yield f"data: {json.dumps({'type': 'token', 'text': res['response']})}\n\n"
        elif ev_type == "error":
            err_msg = str(ev.get("error") or ev.get("message") or ev).strip()
            result_error = result_error or err_msg
            emitted_error = True
            yield f"data: {json.dumps({'type': 'error', 'text': err_msg})}\n\n"

    await proc.wait()
    await stderr_task
    if _active_proc is proc:
        _active_proc = None
    if auth_required and not _cancel_requested and not emitted_error:
        msg = (
            "Antigravity CLI (`agy`) needs to sign in again (its OAuth session expired). "
            "Open Terminal and run `agy login` once — or switch the model dropdown below to Claude / Codex — then resend."
        )
        yield f"data: {json.dumps({'type': 'error', 'text': msg})}\n\n"
    elif (proc.returncode != 0 or result_error) and not _cancel_requested and not emitted_error:
        err = "\n".join(stderr_lines).strip()
        yield f"data: {json.dumps({'type': 'error', 'text': result_error or err or f'agy exited ({proc.returncode})'})}\n\n"


async def _stream_claude(
    convo: dict[str, Any],
    assistant_msg: dict[str, Any],
    prompt_text: str,
    model_id: str,
    effort: str | None = None,
    *,
    system_preamble: str | None = None,
) -> AsyncIterator[str]:
    if not CLAUDE_BIN:
        yield f"data: {json.dumps({'type': 'error', 'text': 'Claude Code CLI (claude) not found on PATH.'})}\n\n"
        return

    _ensure_runtime_mcp_config()
    cmd = [
        CLAUDE_BIN,
        "-p",
        "--output-format",
        "stream-json",
        "--verbose",
        "--include-partial-messages",
        "--strict-mcp-config",
        "--mcp-config",
        str(MCP_CONFIG_FILE),
        "--model",
        model_id or "sonnet",
    ]
    if effort:
        cmd.extend(["--effort", effort])
    if ALLOW_UNSAFE_PERMISSIONS:
        cmd.append("--dangerously-skip-permissions")
    else:
        # Least-privilege sandbox: allow ONLY kicad-pilot MCP tools + read-only Read (for screenshots/datasheets);
        # explicitly remove shell execution and arbitrary file-write tools (Bash/Write/Edit/WebFetch).
        cmd.extend([
            "--tools", "Read",
            "--allowedTools", "mcp__kicad-pilot__*", "Read",
            "--disallowedTools", "Bash", "Write", "Edit", "MultiEdit", "NotebookEdit", "WebFetch", "WebSearch",
        ])
    work_cwd = await asyncio.to_thread(_resolve_workspace_cwd)
    sess_id = convo.get("claude_session_id")
    if sess_id:
        rem = system_preamble if system_preamble is not None else KICAD_FOLLOWUP_REMINDER
        cmd.extend(["--resume", sess_id, "--", f"{rem}\n\nUser: {prompt_text}"])
    else:
        pre = system_preamble if system_preamble is not None else _build_system_preamble(work_cwd)
        cmd.extend(["--append-system-prompt", pre, "--", prompt_text])

    global _active_proc
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=work_cwd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        limit=SUBPROCESS_STREAM_LIMIT,
    )
    _active_proc = proc
    streamed_any = False
    result_error = ""
    turn_start_ts = time.time()
    pending_tools: dict[str, tuple[str, dict[str, Any], dict[str, Any] | None]] = {}
    assert proc.stdout is not None

    async for raw_line in proc.stdout:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue

        etype = ev.get("type")
        if etype == "system" and ev.get("session_id"):
            convo["claude_session_id"] = ev["session_id"]
            _save_history()

        elif etype == "stream_event":
            inner = ev.get("event") or {}
            if inner.get("type") == "content_block_delta":
                delta = inner.get("delta") or {}
                if delta.get("type") == "text_delta" and delta.get("text"):
                    streamed_any = True
                    assistant_msg["text"] += delta["text"]
                    yield f"data: {json.dumps({'type': 'token', 'text': delta['text']})}\n\n"

        elif etype == "assistant":
            msg = ev.get("message") or {}
            for block in msg.get("content") or []:
                if block.get("type") == "tool_use":
                    tid = block.get("id") or ""
                    raw_name = block.get("name") or ""
                    args = block.get("input") or {}
                    fn = raw_name.split("__")[-1] if "__" in raw_name else raw_name
                    is_mut = fn in MUTATING_KICAD_TOOLS
                    snap = await asyncio.to_thread(_capture_board_snapshot) if is_mut else None
                    pending_tools[tid] = (fn, args, snap)
                    label = _tool_verb_label(fn, args)
                    assistant_msg["steps"].append(label)
                    yield f"data: {json.dumps({'type': 'activity', 'current': label, 'steps': assistant_msg['steps']})}\n\n"

        elif etype == "user":
            msg = ev.get("message") or {}
            for block in msg.get("content") or []:
                if block.get("type") == "tool_result":
                    tid = block.get("tool_use_id") or ""
                    if tid in pending_tools:
                        fn, args, bsnap = pending_tools.pop(tid)
                        if fn in MUTATING_KICAD_TOOLS:
                            rev = _pop_latest_journal_revert(fn, turn_start_ts)
                            if not _has_revert_data(rev):
                                asnap = await asyncio.to_thread(_capture_board_snapshot)
                                rev = _compute_revert_payload(bsnap, asnap)
                            new_changes = _collect_changes_for_tool(fn, args, rev)
                            if new_changes:
                                for ch in new_changes:
                                    ch["msg_id"] = assistant_msg.get("id")
                                    convo["changes"].append(ch)
                                    yield f"data: {json.dumps({'type': 'change', 'change': _public_change(ch)})}\n\n"
                                _save_history()

        elif etype == "result":
            if ev.get("session_id"):
                convo["claude_session_id"] = ev["session_id"]
            if ev.get("is_error"):
                # Usage-limit and API errors arrive in the result event, not on stderr.
                err_list = [str(x).strip() for x in (ev.get("errors") or []) if x]
                result_error = (
                    str(ev.get("result") or "").strip()
                    or "; ".join(err_list)
                    or str(ev.get("subtype") or "claude error")
                )
            elif not streamed_any and ev.get("result"):
                assistant_msg["text"] = ev["result"]
                yield f"data: {json.dumps({'type': 'token', 'text': ev['result']})}\n\n"

    await proc.wait()
    if _active_proc is proc:
        _active_proc = None
    if (proc.returncode != 0 or result_error) and not _cancel_requested:
        err = (await proc.stderr.read()).decode("utf-8", errors="replace").strip() if proc.stderr else ""
        yield f"data: {json.dumps({'type': 'error', 'text': result_error or err or f'claude exited ({proc.returncode})'})}\n\n"


# What `codex exec resume <id>` prints when the id is unknown (strings from the codex binary).
_CODEX_SESSION_GONE_RE = re.compile(r"no saved session found|session not found|thread not found|no rollout found|no conversation found", re.I)


async def _stream_codex(
    convo: dict[str, Any],
    assistant_msg: dict[str, Any],
    prompt_text: str,
    model_id: str = "",
    effort: str | None = None,
    *,
    system_preamble: str | None = None,
) -> AsyncIterator[str]:
    if not CODEX_BIN:
        yield f"data: {json.dumps({'type': 'error', 'text': 'Codex CLI not installed on this machine (npm i -g @openai/codex).'})}\n\n"
        return
    work_cwd = await asyncio.to_thread(_resolve_workspace_cwd)
    thread_id = convo.get("codex_thread_id")
    pre = system_preamble if system_preamble is not None else _build_system_preamble(work_cwd)
    rem = system_preamble if system_preamble is not None else KICAD_FOLLOWUP_REMINDER
    cmd = _codex_argv(
        CODEX_BIN,
        f"{rem}\n\nUser: {prompt_text}" if thread_id else f"{pre}\n\nUser: {prompt_text}",
        model_id, effort, thread_id, ALLOW_UNSAFE_PERMISSIONS,
    )
    try:
        before_snap = await asyncio.to_thread(_capture_board_snapshot)
    except Exception:
        before_snap = None
    global _active_proc
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=work_cwd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        limit=SUBPROCESS_STREAM_LIMIT,
    )
    _active_proc = proc
    result_error = ""
    assert proc.stdout is not None
    async for raw_line in proc.stdout:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        ev_t = ev.get("type")
        if ev_t == "thread.started" and ev.get("thread_id"):
            convo["codex_thread_id"] = ev["thread_id"]
            continue
        if ev_t in ("error", "turn.failed"):
            err_obj = ev.get("error")
            msg = err_obj.get("message") if isinstance(err_obj, dict) else (ev.get("message") or err_obj)
            if msg:
                result_error = str(msg).strip()
            continue
        item = ev.get("item") or {}
        if item.get("type") == "agent_message" and item.get("text"):
            assistant_msg["text"] += item["text"]
            yield f"data: {json.dumps({'type': 'token', 'text': item['text']})}\n\n"
    await proc.wait()
    if _active_proc is proc:
        _active_proc = None
    # Review Changes parity for Codex CLI: capture post-turn board diff so Approve/Reject All works identically.
    if before_snap is not None:
        try:
            after_snap = await asyncio.to_thread(_capture_board_snapshot)
            if after_snap is not None:
                rev = _compute_revert_payload(before_snap, after_snap)
                if _has_revert_data(rev):
                    new_changes = _collect_changes_for_tool("codex_edit", {}, rev)
                    if new_changes:
                        convo.setdefault("changes", [])
                        for ch in new_changes:
                            ch["msg_id"] = assistant_msg.get("id")
                            convo["changes"].append(ch)
                        _save_history()
                        pub = [_public_change(ch) for ch in convo["changes"]]
                        yield f"data: {json.dumps({'type': 'changes_updated', 'local_id': convo.get('local_id'), 'changes': pub})}\n\n"
        except Exception:
            pass
    if (proc.returncode != 0 or result_error) and not _cancel_requested:
        err = (await proc.stderr.read()).decode("utf-8", errors="replace").strip() if proc.stderr else ""
        if thread_id and not assistant_msg["text"] and _CODEX_SESSION_GONE_RE.search(f"{result_error}\n{err}"):
            convo["codex_thread_id"] = None  # session gone: next turn starts a fresh thread (not on cancel/429/network)
        yield f"data: {json.dumps({'type': 'error', 'text': result_error or err or f'codex exited ({proc.returncode})'})}\n\n"


async def events_stream(request: Request) -> StreamingResponse:
    """Persistent real-time SSE bus keeping PCB & Schematic docked panels 100% synced."""
    q: asyncio.Queue = asyncio.Queue(maxsize=256)
    _event_subscribers.add(q)

    async def gen() -> AsyncIterator[str]:
        try:
            # Push current shared selection immediately on connect
            if _shared_selection.get("refs") or _shared_selection.get("copper"):
                yield f"data: {json.dumps({'type': 'selection', 'refs': _shared_selection['refs'], 'copper': _shared_selection['copper'], 'source': _shared_selection.get('source', 'pcb')})}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=15.0)
                    yield msg
                except asyncio.TimeoutError:
                    yield ": ping\n\n"
        finally:
            _event_subscribers.discard(q)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def update_selection(request: Request) -> JSONResponse:
    """Receive live selection from PCB or Schematic editor and broadcast to all open panels."""
    body = await request.json()
    refs = [str(r) for r in (body.get("refs") or []) if r]
    copper = [c for c in (body.get("copper") or []) if isinstance(c, dict) and c.get("net")]
    source = str(body.get("source") or "pcb")
    _shared_selection.update({"refs": refs, "copper": copper, "source": source, "updated_at": time.time()})
    _broadcast_event({"type": "selection", "refs": refs, "copper": copper, "source": source})
    # Event-driven dirty-cluster route pre-warmer: wakes ONLY when PCB selection changes & idle!
    if source == "pcb" and refs and not _turn_lock.locked():
        def _kick_prewarm() -> None:
            try:
                import tools.ghost_tab as _gt

                _gt.start_board_route_prewarmer(focus_refs=refs, data_dir=DATA_DIR, min_interval_s=3.0)
            except Exception:
                pass

        asyncio.get_running_loop().run_in_executor(None, _kick_prewarm)
    return JSONResponse({"ok": True})


def _safe_attachment_path(raw_path: Any) -> Path | None:
    """Ensure attachment paths passed to /chat stay strictly inside ATTACHMENTS_DIR."""
    if not raw_path:
        return None
    try:
        base = ATTACHMENTS_DIR.resolve()
        cand = Path(str(raw_path)).resolve()
        cand.relative_to(base)
        if cand.is_file():
            return cand
    except Exception:
        pass
    return None


async def upload_attachment(request: Request) -> JSONResponse:
    """Accept pasted/dropped/selected screenshot as base64 data URL and persist to .attachments/."""
    body = await request.json()
    data_url = str(body.get("data_url") or "")
    orig_name = str(body.get("name") or "screenshot.png")
    # Guard before base64 decoding (base64 expands bytes by ~4/3)
    if len(data_url) > int(MAX_UPLOAD_BYTES * 1.4) + 128:
        return JSONResponse({"ok": False, "error": f"Attachment exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit."}, status_code=413)
    m = re.match(r"^data:image/([a-zA-Z0-9+.\-]+);base64,(.+)$", data_url, re.DOTALL)
    if not m:
        return JSONResponse({"ok": False, "error": "Invalid image data URL"}, status_code=400)
    ext = m.group(1).lower().replace("jpeg", "jpg")
    if ext not in ("png", "jpg", "webp", "gif"):
        ext = "png"
    try:
        raw = base64.b64decode(m.group(2), validate=True)
    except Exception:
        return JSONResponse({"ok": False, "error": "Invalid base64 image payload"}, status_code=400)
    if len(raw) > MAX_UPLOAD_BYTES:
        return JSONResponse({"ok": False, "error": f"Attachment exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit."}, status_code=413)
    att_id = uuid.uuid4().hex[:10]
    fname = f"shot_{att_id}.{ext}"
    fpath = ATTACHMENTS_DIR / fname
    fpath.write_bytes(raw)
    return JSONResponse(
        {
            "ok": True,
            "attachment": {
                "id": att_id,
                "name": orig_name[:40],
                "url": f"/attachments/{fname}",
                "path": str(fpath),
            },
        }
    )


async def serve_attachment(request: Request):
    fname = Path(request.path_params["filename"]).name
    fpath = ATTACHMENTS_DIR / fname
    if not fpath.exists():
        return JSONResponse({"error": "Not found"}, status_code=404)
    return FileResponse(fpath)


def _capture_editor_snapshot_sync(editor: str) -> dict[str, Any]:
    att_id = uuid.uuid4().hex[:10]
    fname = f"cap_{editor}_{att_id}.png"
    out_png = ATTACHMENTS_DIR / fname
    if editor == "schematic":
        # Find active .kicad_sch from live PCB project or fallback workspace search
        sch_path: Path | None = None
        try:
            _, board = connect()
            bp = get_board_file_path(board)
            if bp and bp.with_suffix(".kicad_sch").exists():
                sch_path = bp.with_suffix(".kicad_sch")
        except Exception:
            pass
        if sch_path is None:
            found = sorted(Path(_resolve_workspace_cwd()).rglob("*.kicad_sch"))
            if found:
                sch_path = found[0]
        if sch_path is None:
            return {"ok": False, "error": "No .kicad_sch file found to capture."}
        with tempfile.TemporaryDirectory(prefix="ag_sch_cap_") as td:
            subprocess.run(
                [KICAD_CLI, "sch", "export", "svg", "-o", td, str(sch_path)],
                check=False,
                capture_output=True,
                timeout=30,
            )
            svgs = sorted(Path(td).glob("*.svg"))
            if not svgs:
                return {"ok": False, "error": "kicad-cli schematic SVG export produced no output."}
            rsvg = shutil.which("rsvg-convert") or (
                "/opt/homebrew/bin/rsvg-convert" if sys.platform == "darwin" else ""
            )
            if rsvg and os.path.exists(rsvg):
                subprocess.run(
                    [rsvg, "-w", "1600", "-b", "#ffffff", "-o", str(out_png), str(svgs[0])],
                    check=True,
                    capture_output=True,
                    timeout=30,
                )
            else:
                try:
                    import cairosvg  # type: ignore

                    cairosvg.svg2png(url=str(svgs[0]), write_to=str(out_png), output_width=1600, background_color="#ffffff")
                except Exception:
                    return {
                        "ok": False,
                        "error": "Neither rsvg-convert nor cairosvg found for schematic PNG conversion.",
                    }
        return {
            "ok": True,
            "attachment": {
                "id": att_id,
                "name": f"{sch_path.stem} (SCH)",
                "url": f"/attachments/{fname}",
                "path": str(out_png),
            },
        }

    # PCB live view via non-destructive temp_board_snapshot + vlm_board_renderer
    from tools.spatial_and_vision import _render_board_png_to_path

    ok, err = _render_board_png_to_path(out_png)
    if not ok:
        return {"ok": False, "error": err or "Could not capture PCB view."}
    return {
        "ok": True,
        "attachment": {
            "id": att_id,
            "name": "PCB View",
            "url": f"/attachments/{fname}",
            "path": str(out_png),
        },
    }


async def capture_canvas(request: Request) -> JSONResponse:
    body = await request.json()
    editor = str(body.get("editor") or "pcb").lower()
    res = await asyncio.to_thread(_capture_editor_snapshot_sync, editor)
    return JSONResponse(res, status_code=200 if res.get("ok") else 500)


async def cancel_chat(_request: Request) -> JSONResponse:
    """Immediately stop the currently running agent subprocess (Stop button)."""
    global _cancel_requested, _active_proc
    _cancel_requested = True
    proc = _active_proc
    killed = False
    if proc is not None and proc.returncode is None:
        try:
            proc.terminate()
            killed = True
            try:
                await asyncio.wait_for(proc.wait(), timeout=1.2)
            except asyncio.TimeoutError:
                proc.kill()
        except Exception:
            pass
    _broadcast_event({"type": "cancelled"})
    return JSONResponse({"ok": True, "cancelled": True, "terminated_process": killed})


async def chat(request: Request) -> StreamingResponse:
    body = await request.json()
    message = (body.get("message") or "").strip()
    selected_refs = [str(r) for r in (body.get("selected_refs") or []) if r]
    selected_copper = [c for c in (body.get("selected_copper") or []) if isinstance(c, dict) and c.get("net")]
    attachments = []
    for a in body.get("attachments") or []:
        if isinstance(a, dict) and a.get("path"):
            safe_p = _safe_attachment_path(a.get("path"))
            if safe_p is not None:
                attachments.append({**a, "path": str(safe_p), "url": f"/attachments/{safe_p.name}"})
    editor = (body.get("editor") or "pcb").strip().lower()
    client_id = str(body.get("client_id") or "")
    req_mode = str(body.get("mode") or "").strip().lower()
    provider, model, effort = _parse_agent(body.get("agent") or body.get("model") or DEFAULT_PROFILE_ID, body.get("effort"))

    if not message and not attachments:
        return JSONResponse({"error": "Empty message"}, status_code=400)
    if not message and attachments:
        message = "Inspect the attached screenshot(s) and help me with this."

    async def event_stream() -> AsyncIterator[str]:
        async with _turn_lock:
            convo = _ensure_active_convo()
            chat_mode = req_mode if req_mode in ("plan", "agent") else str(convo.get("mode") or "agent").strip().lower()
            if chat_mode not in ("plan", "agent"):
                chat_mode = "agent"
            convo["mode"] = chat_mode
            if not convo.get("messages"):
                convo["title"] = (message[:34] + "...") if len(message) > 34 else message
            work_cwd_turn = await asyncio.to_thread(_resolve_workspace_cwd)
            set_plan_mode_state(active=(chat_mode == "plan"), project_dir=work_cwd_turn)
            plan_file_turn = Path(work_cwd_turn) / ".kicad-pilot" / "board_plan.json"
            plan_mtime_before = plan_file_turn.stat().st_mtime if plan_file_turn.is_file() else 0.0
            user_msg = {
                "role": "user",
                "text": message,
                "refs": selected_refs,
                "copper": selected_copper,
                "attachments": [{"id": a.get("id"), "name": a.get("name"), "url": a.get("url")} for a in attachments],
                "steps": [],
            }
            convo["messages"].append(user_msg)
            assistant_msg_id = uuid.uuid4().hex[:8]
            assistant_msg: dict[str, Any] = {"id": assistant_msg_id, "role": "assistant", "text": "", "reasoning": "", "steps": []}
            convo["messages"].append(assistant_msg)
            convo["updated_at"] = time.time()
            _save_history()

            # Broadcast immediately so sibling editor (PCB <-> Schematic) sees user msg & live reasoning in <5ms!
            _broadcast_event(
                {
                    "type": "turn_start",
                    "sender_id": client_id,
                    "local_id": convo["local_id"],
                    "title": convo["title"],
                    "user_msg": user_msg,
                    "assistant_msg_id": assistant_msg_id,
                }
            )

            sel_lines = []
            if chat_mode == "plan":
                sel_lines.append(
                    "[MODE: BOARD PLANNING MODE (READ-ONLY LOCK ACTIVE) — All mutating PCB/schematic tools are blocked. "
                    "Do NOT attempt to move parts or route copper. Instead: "
                    "(1) Call `analyze_board_for_planning()` first (and `get_component_datasheet` for key ICs/RF modules) to inspect outline, area density, functional blocks, repeated channels, edge-bound parts, and `zone_hazards`; "
                    "(2) If ANY core constraints are unstated (stackup 2L vs 4L, board WxH if missing, assembly side, connector edges, NetClass widths), ASK the user 1 crisp round of questions and STOP YOUR TURN — do NOT call `save_board_plan` in the same turn before the user replies! "
                    "(3) Once the user answers (or explicitly says 'draft it now'), call `save_board_plan(...)` (including `routing_rules` NetClasses) to persist `.kicad-pilot/board_plan.json` + feasibility checks and call `render_floorplan_plan()` to show a 2D visual floorplan mockup in chat (optionally `preview_floorplan_overlay(action='draw')` if the user wants live `User.Drawings` boxes in KiCad). "
                    "Wait for the user's feedback or Execute approval before any board edits.]"
                )
            elif plan_file_turn.is_file():
                sel_lines.append(
                    "[MODE: AGENT / EXECUTE — A saved board plan exists at `.kicad-pilot/board_plan.json`. "
                    "If executing planned phases, call `get_board_plan()`, respect each zone's `box_mm` using `place_offboard_parts(references=..., region_box_mm=...)` / `pack_cluster` / `replicate_channel`, "
                    "and call `update_plan_phase(phase_id, 'done', summary)` as each phase finishes.]"
                )
            if editor == "schematic":
                sel_lines.append("[Active window: KiCad Schematic Editor (cross-linked with live PCB Editor)]")
            if selected_refs:
                sel_lines.append(f"[Highlighted footprints/symbols in KiCad: {', '.join(selected_refs)}]")
            if selected_copper:
                parts = []
                sig_nets = []
                _pwr_re = re.compile(r"^(gnd|gnd_.*|\+?3\.?3v|\+?5v|\+?12v|vcc|vdd|vss|vbat|vbus)$", re.IGNORECASE)
                for c in selected_copper:
                    bits = []
                    if c.get("tracks"):
                        bits.append(f"{c['tracks']} trk")
                    if c.get("vias"):
                        bits.append(f"{c['vias']} via")
                    parts.append(f"{c['net']} ({', '.join(bits)})" if bits else c["net"])
                    if c.get("net") and not _pwr_re.match(str(c["net"]).strip()):
                        sig_nets.append(str(c["net"]).strip())
                sel_lines.append(f"[Highlighted nets/tracks/vias in KiCad: {', '.join(parts)}]")
                if sig_nets:
                    sel_lines.append(
                        f"[TARGETED NET SELECTION: User selected signal nets {sig_nets}. "
                        f"If calling analyze_pin_swaps, you MUST pass target_nets={sig_nets} so ONLY these nets are swapped (do NOT shuffle unselected GPIOs). "
                        f"You may nudge/shove blocking tracks or GND vias using push_tracks_and_vias if needed for cleaner routing.]"
                    )
            if attachments:
                att_paths = ", ".join(str(a["path"]) for a in attachments)
                sel_lines.append(
                    f"[User attached screenshot image(s) — call read_file on these exact path(s) to inspect visually: {att_paths}]"
                )
            sel_prefix = ("\n".join(sel_lines) + "\n") if sel_lines else ""
            full_prompt = sel_prefix + message
            t0 = time.time()

            def _emit(payload: dict[str, Any]) -> str:
                _broadcast_event({**payload, "sender_id": client_id, "local_id": convo["local_id"]})
                return f"data: {json.dumps(payload)}\n\n"

            yield _emit({"type": "activity", "current": "Reasoning...", "steps": [], "msg_id": assistant_msg_id})

            async def _relay(gen_iter: AsyncIterator[str]) -> AsyncIterator[str]:
                async for raw_chunk in gen_iter:
                    if raw_chunk.startswith("data:"):
                        try:
                            ev_obj = json.loads(raw_chunk[5:].strip())
                            _broadcast_event({**ev_obj, "sender_id": client_id, "local_id": convo["local_id"]})
                        except Exception:
                            pass
                    yield raw_chunk

            # Capture exact pre-turn board snapshot so "Reject" restores the entire response atomically in 1 step!
            try:
                pre_turn_snap = await asyncio.to_thread(_capture_board_snapshot)
                if pre_turn_snap is not None:
                    _turn_baseline_snaps[assistant_msg_id] = pre_turn_snap
                    _save_turn_baselines()
            except Exception:
                pass

            global _cancel_requested
            _cancel_requested = False
            try:
                if provider == "claude":
                    async for chunk in _relay(_stream_claude(convo, assistant_msg, full_prompt, model, effort)):
                        yield chunk
                elif provider == "codex":
                    async for chunk in _relay(_stream_codex(convo, assistant_msg, full_prompt, model, effort)):
                        yield chunk
                elif provider == "direct_api":
                    def _on_direct_board_change(fn_name: str, fn_args: dict[str, Any], rev: dict[str, Any]) -> list[dict[str, Any]]:
                        new_chs = _collect_changes_for_tool(fn_name, fn_args, rev)
                        if new_chs:
                            for ch in new_chs:
                                ch["msg_id"] = assistant_msg_id
                                convo["changes"].append(ch)
                            _save_history()
                        return [_public_change(ch) for ch in convo["changes"]]

                    async for chunk in _relay(
                        agent_runner.stream_direct_api(
                            convo,
                            assistant_msg,
                            full_prompt,
                            model or None,
                            system_prompt=_build_system_preamble(work_cwd_turn),
                            data_dir=DATA_DIR,
                            is_cancelled=lambda: _cancel_requested,
                            on_board_change=_on_direct_board_change,
                            tool_verb_label=_tool_verb_label,
                        )
                    ):
                        yield chunk
                else:
                    async for chunk in _relay(_stream_agy(convo, assistant_msg, full_prompt, model, effort)):
                        yield chunk
                yield _emit({"type": "elapsed", "seconds": round(time.time() - t0, 1)})
            except Exception as exc:
                convo["messages"].append({"role": "error", "text": str(exc), "steps": []})
                yield _emit({"type": "error", "text": str(exc)})
            finally:
                was_cancelled = _cancel_requested
                _cancel_requested = False
                if was_cancelled and not (assistant_msg.get("text") or "").strip():
                    assistant_msg["text"] = "_Stopped._"
                # Consolidate multi-step intermediate PCB changes into ONE clean deduplicated net diff for this turn!
                try:
                    msg_chs = [
                        c for c in (convo.get("changes") or [])
                        if c.get("msg_id") == assistant_msg_id and c.get("status", "pending") == "pending"
                    ]
                    base_snap = _turn_baseline_snaps.get(assistant_msg_id)
                    if len(msg_chs) > 1 and base_snap is not None and any(_has_pcb_revert_data(c) for c in msg_chs):
                        post_snap = await asyncio.to_thread(_capture_board_snapshot)
                        if post_snap is not None:
                            net_rev = _compute_revert_payload(base_snap, post_snap)
                            earliest_sch: dict[str, str] = {}
                            latest_hashes: dict[str, str] = {}
                            for c in msg_chs:
                                r = c.get("revert") or {}
                                for fp_s, btxt in (r.get("schematic_files") or {}).items():
                                    if fp_s not in earliest_sch:
                                        earliest_sch[fp_s] = btxt
                                for fp_s, hval in (r.get("schematic_after_hashes") or {}).items():
                                    latest_hashes[fp_s] = hval
                            if earliest_sch:
                                net_rev["schematic_files"] = earliest_sch
                            if latest_hashes:
                                net_rev["schematic_after_hashes"] = latest_hashes
                            primary_tool = next(
                                (c.get("tool") for c in msg_chs if c.get("tool") == "apply_pin_swaps"),
                                msg_chs[-1].get("tool") or "edit",
                            )
                            consolidated = _decompose_revert_into_changes(primary_tool, net_rev) if _has_revert_data(net_rev) else []
                            if consolidated:
                                for c in consolidated:
                                    c["msg_id"] = assistant_msg_id
                                keep_others = [c for c in (convo.get("changes") or []) if c.get("msg_id") != assistant_msg_id]
                                convo["changes"] = keep_others + consolidated
                                pub = [_public_change(ch) for ch in convo["changes"]]
                                yield _emit({"type": "changes_updated", "local_id": convo["local_id"], "changes": pub})
                except Exception:
                    pass
                convo["updated_at"] = time.time()
                _save_history()
                try:
                    if plan_file_turn.is_file():
                        new_mtime = plan_file_turn.stat().st_mtime
                        if new_mtime > plan_mtime_before:
                            latest_plan = json.loads(plan_file_turn.read_text(encoding="utf-8"))
                            yield _emit({"type": "plan_updated", "plan": latest_plan, "mode": chat_mode})
                except Exception:
                    pass
                _invalidate_board_entities_cache()
                yield _emit({"type": "done", "local_id": convo["local_id"], "title": convo["title"]})

    return StreamingResponse(event_stream(), media_type="text/event-stream")


_dock_bridge_last_seen: float = 0.0
_dock_bridge_has_schematic: bool = False
_dock_schematic_seq: int = 0
_dock_schematic_consumed: int = 0
_dock_reload_sch_seq: int = 0
_dock_reload_sch_consumed: int = 0


async def dock_bridge_heartbeat(request: Request) -> JSONResponse:
    global _dock_bridge_last_seen, _dock_bridge_has_schematic, _dock_schematic_consumed, _dock_reload_sch_consumed
    _dock_bridge_last_seen = time.time()
    _dock_bridge_has_schematic = request.query_params.get("has_sch") == "1"
    pending = _dock_schematic_seq > _dock_schematic_consumed
    if pending:
        _dock_schematic_consumed = _dock_schematic_seq
    reload_sch = _dock_reload_sch_seq > _dock_reload_sch_consumed
    if reload_sch:
        _dock_reload_sch_consumed = _dock_reload_sch_seq
    return JSONResponse({"ok": True, "toggle_schematic": pending, "reload_schematic": reload_sch})


async def dock_bridge_request_schematic(_request: Request) -> JSONResponse:
    global _dock_schematic_seq
    alive = (time.time() - _dock_bridge_last_seen) < 4.5 and _dock_bridge_has_schematic
    if alive:
        _dock_schematic_seq += 1
    return JSONResponse({"ok": True, "in_process_alive": alive, "seq": _dock_schematic_seq})


_sch_preview_cache: dict[str, dict[str, Any]] = {}


def _build_schematic_preview_sync(ch: dict[str, Any]) -> dict[str, Any]:
    cid = str(ch.get("id") or "")
    if cid in _sch_preview_cache:
        return _sch_preview_cache[cid]

    from tools.codesign import _swap_labels_in_schematic
    from tools.schematic import _find_project_schematics, render_schematic_preview_svgs

    staged = ch.get("staged_schematic_sync") or []
    rev_sch = (ch.get("revert") or {}).get("schematic_files") or {}
    focus_refs = [str(r) for r in (ch.get("refs") or []) if r]

    before_text = ""
    after_text = ""
    sheet_name = "schematic.kicad_sch"

    if staged:
        _, sheets = _find_project_schematics()
        if not sheets:
            return {"ok": False, "error": "No project .kicad_sch file found."}
        target_sheet = sheets[0]
        sheet_name = target_sheet.name
        before_text = target_sheet.read_text(encoding="utf-8")
        # Apply staged swap ONLY on a temporary copy in /tmp — real schematic untouched!
        with tempfile.TemporaryDirectory(prefix="kicad_sch_stage_") as td:
            tmp_sch = Path(td) / target_sheet.name
            tmp_sch.write_text(before_text, encoding="utf-8")
            for item in staged:
                ref = str(item.get("ref") or "")
                nmap = item.get("net_swap_map") or {}
                if ref and nmap:
                    _swap_labels_in_schematic(tmp_sch, nmap, ref, guarded=False)
                    if ref not in focus_refs:
                        focus_refs.append(ref)
            after_text = tmp_sch.read_text(encoding="utf-8")
    elif rev_sch:
        fpath_str, btxt = next(iter(rev_sch.items()))
        p = Path(fpath_str)
        sheet_name = p.name
        before_text = btxt
        after_text = p.read_text(encoding="utf-8") if p.exists() else btxt
    else:
        return {"ok": False, "error": "No schematic diff available for this change."}

    res = render_schematic_preview_svgs(before_text, after_text, focus_refs=focus_refs, sheet_name=sheet_name)
    res["staged"] = bool(staged)
    if res.get("ok") and cid:
        _sch_preview_cache[cid] = res
    return res


def _build_msg_schematic_preview_sync(msg_changes: list[dict[str, Any]], cache_key: str) -> dict[str, Any]:
    if cache_key in _sch_preview_cache:
        return _sch_preview_cache[cache_key]

    from tools.codesign import _swap_labels_in_schematic
    from tools.schematic import _find_project_schematics, render_schematic_preview_svgs

    focus_refs: list[str] = []
    staged_all: list[dict[str, Any]] = []
    earliest_before: dict[str, str] = {}

    for ch in msg_changes:
        for r in ch.get("refs") or []:
            if r and str(r) not in focus_refs:
                focus_refs.append(str(r))
        for st in ch.get("staged_schematic_sync") or []:
            staged_all.append(st)
        for fpath_str, btxt in ((ch.get("revert") or {}).get("schematic_files") or {}).items():
            # Keep the EARLIEST before_text in this response so all changes in the turn are diffed together!
            if fpath_str not in earliest_before:
                earliest_before[fpath_str] = btxt

    before_text = ""
    after_text = ""
    sheet_name = "schematic.kicad_sch"

    if earliest_before:
        fpath_str, before_text = next(iter(earliest_before.items()))
        p = Path(fpath_str)
        sheet_name = p.name
        after_text = p.read_text(encoding="utf-8") if p.exists() else before_text
    elif staged_all:
        _, sheets = _find_project_schematics()
        if not sheets:
            return {"ok": False, "error": "No project .kicad_sch file found."}
        target_sheet = sheets[0]
        sheet_name = target_sheet.name
        before_text = target_sheet.read_text(encoding="utf-8")
        after_text = before_text
    else:
        return {"ok": False, "error": "No schematic changes in this response."}

    if staged_all:
        with tempfile.TemporaryDirectory(prefix="kicad_sch_stage_") as td:
            tmp_sch = Path(td) / sheet_name
            tmp_sch.write_text(after_text, encoding="utf-8")
            for item in staged_all:
                ref = str(item.get("ref") or "")
                nmap = item.get("net_swap_map") or {}
                if ref and nmap:
                    _swap_labels_in_schematic(tmp_sch, nmap, ref, guarded=False)
                    if ref not in focus_refs:
                        focus_refs.append(ref)
            after_text = tmp_sch.read_text(encoding="utf-8")

    res = render_schematic_preview_svgs(before_text, after_text, focus_refs=focus_refs, sheet_name=sheet_name)
    res["staged"] = bool(staged_all)
    if res.get("ok") and cache_key:
        _sch_preview_cache[cache_key] = res
    return res


async def get_msg_schematic_preview(request: Request) -> JSONResponse:
    mid = str(request.path_params.get("msg_id") or "")
    convo = _ensure_active_convo()
    _hydrate_convo_msg_ids(convo)
    msg_chs = [ch for ch in (convo.get("changes") or []) if ch.get("msg_id") == mid]
    if not msg_chs:
        return JSONResponse({"ok": False, "error": "No changes found for this response"}, status_code=404)
    cache_key = f"msg:{mid}:" + ",".join(str(c.get("id") or "") + ":" + str(c.get("status") or "") for c in msg_chs)
    res = await asyncio.to_thread(_build_msg_schematic_preview_sync, msg_chs, cache_key)
    return JSONResponse(res, status_code=200 if res.get("ok") else 400)


async def get_change_schematic_preview(request: Request) -> JSONResponse:
    cid = str(request.path_params.get("change_id") or "")
    convo = _ensure_active_convo()
    target = next((ch for ch in (convo.get("changes") or []) if ch.get("id") == cid), None)
    if target is None:
        return JSONResponse({"ok": False, "error": "Change not found"}, status_code=404)
    res = await asyncio.to_thread(_build_schematic_preview_sync, target)
    return JSONResponse(res, status_code=200 if res.get("ok") else 400)


_SCH_RELOAD_NOTICES = {
    "menu_not_found": (
        "The agent changed the schematic, but KiCad Pilot could not reload the Schematic Editor "
        "(File -> Revert menu item not found, e.g. non-English KiCad UI). Use File -> Revert in the "
        "Schematic Editor now; saving it before that would overwrite the agent's change."
    ),
    "skipped_unsaved": (
        "The agent changed the schematic while the Schematic Editor had (new) unsaved edits, so it was "
        "not reloaded. Its canvas shows the old version: saving it will overwrite the agent's change. "
        "Discard your edits with File -> Revert, or Reject the agent's change."
    ),
}


async def dock_bridge_sch_reload_status(request: Request) -> JSONResponse:
    """Plugin reports problems with the automatic Schematic Editor reload after an agent write."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    status = str(body.get("status") or "")
    text = _SCH_RELOAD_NOTICES.get(status)
    if text:
        _broadcast_event({"type": "notice", "level": "warning", "code": f"sch_reload_{status}", "text": text})
    return JSONResponse({"ok": True})


def _read_active_board_plan_sync() -> dict[str, Any] | None:
    """Load `<project>/.kicad-pilot/board_plan.json` for the active workspace if present."""
    work_cwd = _resolve_workspace_cwd()
    p = Path(work_cwd) / ".kicad-pilot" / "board_plan.json"
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


async def get_plan_endpoint(_request: Request) -> JSONResponse:
    """Return active chat mode (`plan` | `agent`) and saved board floorplan JSON (if any)."""
    convo = _ensure_active_convo()
    plan = await asyncio.to_thread(_read_active_board_plan_sync)
    st = get_plan_mode_state()
    mode = str(convo.get("mode") or ("plan" if st.get("active") else "agent")).strip().lower()
    if mode not in ("plan", "agent"):
        mode = "agent"
    ver = plan.get("version") if isinstance(plan, dict) else None
    return JSONResponse(
        {
            "ok": True,
            "mode": mode,
            "plan": plan,
            "preview_url": f"/plan/preview?v={ver}" if ver is not None else None,
        }
    )


async def set_plan_mode_endpoint(request: Request) -> JSONResponse:
    """Toggle between `plan` (hard read-only lock) and `agent` (full editing) modes and sync all docked panes."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    mode = str(body.get("mode") or "agent").strip().lower()
    if mode not in ("plan", "agent"):
        return JSONResponse({"ok": False, "error": "mode must be 'plan' or 'agent'."}, status_code=400)
    client_id = str(body.get("client_id") or "")
    convo = _ensure_active_convo()
    convo["mode"] = mode
    _save_history()
    work_cwd = await asyncio.to_thread(_resolve_workspace_cwd)
    set_plan_mode_state(active=(mode == "plan"), project_dir=work_cwd)
    _broadcast_event({"type": "mode_changed", "mode": mode, "sender_id": client_id, "local_id": convo["local_id"]})
    return JSONResponse({"ok": True, "mode": mode})


async def plan_overlay_endpoint(request: Request) -> JSONResponse:
    """1-click toggle to draw or clear non-copper floorplan zone boxes on KiCad's User.Drawings layer."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    action = str(body.get("action") or "draw").strip().lower()
    layer = str(body.get("layer") or "User.Drawings").strip()
    try:
        raw = await asyncio.to_thread(preview_floorplan_overlay, action=action, layer=layer)
        res = json.loads(raw)
        ok = res.get("status") == "ok"
        return JSONResponse({"ok": ok, **res}, status_code=200 if ok else 400)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)


async def plan_preview_image_endpoint(_request: Request) -> Response:
    """Render and serve the saved board floorplan as a crisp 2D PNG for the UI Plan Card."""
    try:
        items = await asyncio.to_thread(render_floorplan_plan, 1000)
        meta = json.loads(items[0].text)
        img_path = Path(str(meta.get("image_path") or ""))
        if meta.get("status") != "ok" or not img_path.is_file():
            return JSONResponse({"ok": False, "error": meta.get("error", "No plan preview available")}, status_code=404)
        return FileResponse(str(img_path), media_type="image/png")
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)


async def dock_bridge_reload_schematic(_request: Request) -> JSONResponse:
    global _dock_reload_sch_seq
    alive = (time.time() - _dock_bridge_last_seen) < 4.5 and _dock_bridge_has_schematic
    if alive:
        _dock_reload_sch_seq += 1
    return JSONResponse({"ok": True, "in_process_alive": alive, "seq": _dock_reload_sch_seq})


# ---------------------------------------------------------------------------
# Cmd+K Fast Inline Command Bar & Ghost Tab Predictive Endpoints
# ---------------------------------------------------------------------------

CMDK_SYSTEM_PREAMBLE = (
    "[KiCad Pilot Cmd+K — Fast Selection-Scoped Inline Edit]\n"
    "1. Turn-0 selection pad coordinates, nets, and nearby obstacles are already provided below — skip discovery calls.\n"
    "2. Execute immediately in 1–3 tool calls; NO planning essays, NO update_steps, keep fast=True and refill_zones=False unless explicitly requested.\n"
    "3. Reply with one crisp sentence naming refs/nets and what changed — never dump raw (x, y) coordinates or render filenames."
)

CMDK_FAST_TOOL_NAMES = frozenset(
    {
        "move_footprints",
        "place_parts",
        "optimize_placement",
        "route_manual",
        "edit_tracks",
        "autoroute",
        "polish_traces",
        "edit_footprints",
        "inspect_context",
        "highlight_in_kicad",
    }
)
_CMDK_MAX_CONTEXT_CHARS = 6000


def _get_cmdk_scoped_tools() -> list[Any]:
    """Return the surgical 10-tool subset for fast Cmd+K direct API turns."""
    try:
        from tools.consolidated import CONSOLIDATED_TOOLS

        scoped = [fn for fn in CONSOLIDATED_TOOLS if getattr(fn, "__name__", "") in CMDK_FAST_TOOL_NAMES]
        if scoped:
            return scoped
    except Exception:
        pass
    try:
        from tools import ALL_TOOLS

        return [fn for fn in ALL_TOOLS if getattr(fn, "__name__", "") in CMDK_FAST_TOOL_NAMES]
    except Exception:
        return []


def _extract_selected_refs_from_board(board: Any) -> list[str]:
    """Read live selected footprint references from a KiCad IPC board."""
    refs: list[str] = []
    seen: set[str] = set()
    try:
        sel = board.get_selection() or []
    except Exception:
        sel = []
    for item in sel:
        ref = ""
        rfield = getattr(item, "reference_field", None)
        if rfield is not None:
            rtext = getattr(rfield, "text", None)
            ref = str(getattr(rtext, "value", "") or "").strip()
        if not ref:
            raw_r = getattr(item, "reference", None)
            if isinstance(raw_r, str):
                ref = raw_r.strip()
        if ref and ref not in seen:
            seen.add(ref)
            refs.append(ref)
    return refs


def _gather_cmdk_selection_context_sync(selected_refs: list[str] | None) -> tuple[list[str], str]:
    """Gather live selection refs (if omitted) + concise Turn-0 subcircuit context in a worker thread."""
    refs: list[str] = []
    if selected_refs is None:
        try:
            _, board = connect()
            refs = _extract_selected_refs_from_board(board)
        except Exception:
            refs = []
        if not refs:
            refs = [str(r).strip() for r in (_shared_selection.get("refs") or []) if str(r).strip()]
    else:
        seen: set[str] = set()
        for r in selected_refs:
            s = str(r or "").strip()
            if s and s not in seen:
                seen.add(s)
                refs.append(s)

    ctx_text = ""
    if refs:
        try:
            from tools.placement import inspect_subcircuit_context

            raw_ctx = inspect_subcircuit_context(references=refs[:24])
            if isinstance(raw_ctx, dict):
                ctx_text = json.dumps(raw_ctx, separators=(",", ":"))
            else:
                ctx_text = str(raw_ctx or "").strip()
            if len(ctx_text) > _CMDK_MAX_CONTEXT_CHARS:
                ctx_text = ctx_text[:_CMDK_MAX_CONTEXT_CHARS] + "...[truncated]"
        except Exception:
            ctx_text = ""
    return refs, ctx_text


def _resolve_cmdk_dispatch(req_agent: Any, req_model: Any) -> tuple[str, str]:
    """Choose direct_api (when BYOK key is configured or requested) else active CLI agent."""
    direct_cfg = agent_runner.get_public_provider_config(DATA_DIR)
    has_byok = bool(direct_cfg.get("has_key")) or (
        str(direct_cfg.get("provider") or "") == "openai_compatible"
        and agent_runner._is_localhost_url(str(direct_cfg.get("base_url") or ""))
    )

    agent_str = str(req_agent or "").strip()
    model_str = str(req_model or "").strip()
    clean_model = model_str if (model_str and _MODEL_RE.match(model_str)) else ""

    if agent_str:
        prov, parsed_model, _ = _parse_agent(agent_str)
        if prov == "direct_api":
            return "direct_api", clean_model or parsed_model
        return prov, clean_model or parsed_model

    if has_byok:
        return "direct_api", clean_model or str(direct_cfg.get("model") or "")

    prov, parsed_model, _ = _parse_agent(DEFAULT_PROFILE_ID)
    return prov, clean_model or parsed_model


async def cmdk_endpoint(request: Request) -> Response:
    """Selection-scoped fast inline Cmd+K command bar endpoint (SSE streaming + Review Changes)."""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"ok": False, "error": "Invalid JSON body."}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"ok": False, "error": "JSON body must be an object."}, status_code=400)

    prompt = str(body.get("prompt") or "").strip()
    if not prompt:
        return JSONResponse({"ok": False, "error": "Empty prompt."}, status_code=400)

    raw_refs_val = body.get("selected_refs")
    if raw_refs_val is not None and not isinstance(raw_refs_val, list):
        return JSONResponse({"ok": False, "error": "selected_refs must be a list or null."}, status_code=400)
    raw_refs: list[str] | None = (
        [str(r) for r in raw_refs_val if r is not None] if isinstance(raw_refs_val, list) else None
    )

    conversation_id = str(body.get("conversation_id") or "").strip() or None
    req_agent = body.get("agent")
    req_model = body.get("model")
    client_id = str(body.get("client_id") or "")
    provider, model = _resolve_cmdk_dispatch(req_agent, req_model)

    async def event_stream() -> AsyncIterator[str]:
        async with _turn_lock:
            convo = (
                _conversations[conversation_id]
                if (conversation_id and conversation_id in _conversations)
                else _ensure_active_convo()
            )
            convo.setdefault("changes", [])
            cmdk_msg_id = f"cmdk_{uuid.uuid4().hex[:8]}"
            cmdk_msg: dict[str, Any] = {
                "id": cmdk_msg_id,
                "role": "assistant",
                "text": "",
                "reasoning": "",
                "steps": [],
            }
            # Ephemeral message list avoids dragging full chat history into fast Cmd+K turns,
            # while sharing `convo["changes"]` so Accept/Reject lands directly in Review Changes.
            cmdk_convo: dict[str, Any] = {
                "local_id": convo["local_id"],
                "messages": [],
                "changes": convo["changes"],
            }
            t0 = time.time()

            def _emit(payload: dict[str, Any]) -> str:
                return f"data: {json.dumps(payload)}\n\n"

            refs, ctx_json = await asyncio.to_thread(_gather_cmdk_selection_context_sync, raw_refs)
            yield _emit(
                {
                    "type": "cmdk_context",
                    "selected_refs": refs,
                    "has_context": bool(ctx_json),
                    "msg_id": cmdk_msg_id,
                    "provider": provider,
                }
            )
            yield _emit(
                {
                    "type": "activity",
                    "current": f"Editing {', '.join(refs[:4])}..." if refs else "Executing Cmd+K...",
                    "steps": [],
                    "msg_id": cmdk_msg_id,
                }
            )

            scope_line = (
                f"[Cmd+K Selection: {', '.join(refs)}]"
                if refs
                else "[Cmd+K Scope: Board-wide (no footprints selected)]"
            )
            ctx_block = f"\n[Turn-0 Subcircuit Context]\n{ctx_json}" if ctx_json else ""
            full_prompt = f"{scope_line}{ctx_block}\n\nInstruction: {prompt}"

            pre_turn_snap = None
            try:
                pre_turn_snap = await asyncio.to_thread(_capture_board_snapshot)
                if pre_turn_snap is not None:
                    _turn_baseline_snaps[cmdk_msg_id] = pre_turn_snap
                    _save_turn_baselines()
            except Exception:
                pre_turn_snap = None

            global _cancel_requested
            _cancel_requested = False

            def _on_cmdk_board_change(fn_name: str, fn_args: dict[str, Any], rev: dict[str, Any]) -> list[dict[str, Any]]:
                new_chs = _collect_changes_for_tool(fn_name, fn_args, rev)
                if new_chs:
                    for ch in new_chs:
                        ch["msg_id"] = cmdk_msg_id
                        convo["changes"].append(ch)
                    _save_history()
                    pub = [_public_change(ch) for ch in convo["changes"]]
                    _broadcast_event(
                        {
                            "type": "changes_updated",
                            "sender_id": client_id,
                            "local_id": convo["local_id"],
                            "changes": pub,
                        }
                    )
                    return pub
                return [_public_change(ch) for ch in convo["changes"]]

            try:
                if provider == "direct_api":
                    target_fn = getattr(agent_runner.stream_direct_api, "side_effect", None)
                    sig_target = target_fn if callable(target_fn) else agent_runner.stream_direct_api
                    sig_params = inspect.signature(sig_target).parameters
                    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
                    call_kwargs: dict[str, Any] = {
                        "system_prompt": CMDK_SYSTEM_PREAMBLE,
                        "data_dir": DATA_DIR,
                        "is_cancelled": lambda: _cancel_requested,
                        "on_board_change": _on_cmdk_board_change,
                        "tool_verb_label": _tool_verb_label,
                    }
                    if "max_turns" in sig_params or has_var_kw:
                        call_kwargs["max_turns"] = 4
                    if "fast_mode" in sig_params:
                        call_kwargs["fast_mode"] = True
                    scoped_tools = _get_cmdk_scoped_tools()
                    if ("tools" in sig_params or has_var_kw) and scoped_tools:
                        call_kwargs["tools"] = scoped_tools
                    if "tool_allowlist" in sig_params:
                        call_kwargs["tool_allowlist"] = sorted(CMDK_FAST_TOOL_NAMES)
                    if not has_var_kw:
                        call_kwargs = {k: v for k, v in call_kwargs.items() if k in sig_params}

                    async for chunk in agent_runner.stream_direct_api(
                        cmdk_convo,
                        cmdk_msg,
                        full_prompt,
                        model or None,
                        **call_kwargs,
                    ):
                        yield chunk
                elif provider == "claude":
                    async for chunk in _stream_claude(
                        cmdk_convo, cmdk_msg, full_prompt, model, system_preamble=CMDK_SYSTEM_PREAMBLE
                    ):
                        yield chunk
                elif provider == "codex":
                    async for chunk in _stream_codex(
                        cmdk_convo, cmdk_msg, full_prompt, model, system_preamble=CMDK_SYSTEM_PREAMBLE
                    ):
                        yield chunk
                else:
                    async for chunk in _stream_agy(
                        cmdk_convo, cmdk_msg, full_prompt, model, system_preamble=CMDK_SYSTEM_PREAMBLE
                    ):
                        yield chunk
                yield _emit({"type": "elapsed", "seconds": round(time.time() - t0, 1)})
            except Exception as exc:
                yield _emit({"type": "error", "text": str(exc)})
            finally:
                _cancel_requested = False
                # Reconcile / consolidate net board diff for this Cmd+K turn so Accept/Reject is atomic
                try:
                    msg_chs = [
                        c
                        for c in (convo.get("changes") or [])
                        if c.get("msg_id") == cmdk_msg_id and c.get("status", "pending") == "pending"
                    ]
                    if pre_turn_snap is not None:
                        post_snap = await asyncio.to_thread(_capture_board_snapshot)
                        if post_snap is not None:
                            net_rev = _compute_revert_payload(pre_turn_snap, post_snap)
                            if _has_revert_data(net_rev) and (not msg_chs or len(msg_chs) > 1):
                                primary_tool = (msg_chs[-1].get("tool") if msg_chs else None) or "cmdk_edit"
                                consolidated = _decompose_revert_into_changes(primary_tool, net_rev)
                                if not consolidated:
                                    consolidated = [_make_change_record(primary_tool, {"refs": refs}, net_rev)]
                                for c in consolidated:
                                    c["msg_id"] = cmdk_msg_id
                                keep_others = [c for c in (convo.get("changes") or []) if c.get("msg_id") != cmdk_msg_id]
                                convo["changes"] = keep_others + consolidated
                                pub = [_public_change(ch) for ch in convo["changes"]]
                                _broadcast_event(
                                    {
                                        "type": "changes_updated",
                                        "sender_id": client_id,
                                        "local_id": convo["local_id"],
                                        "changes": pub,
                                    }
                                )
                                yield _emit({"type": "changes_updated", "local_id": convo["local_id"], "changes": pub})
                except Exception:
                    pass
                convo["updated_at"] = time.time()
                _save_history()
                _invalidate_board_entities_cache()
                cmdk_change_ids = [
                    c["id"]
                    for c in (convo.get("changes") or [])
                    if c.get("msg_id") == cmdk_msg_id and c.get("status", "pending") == "pending"
                ]
                yield _emit(
                    {
                        "type": "done",
                        "local_id": convo["local_id"],
                        "msg_id": cmdk_msg_id,
                        "change_ids": cmdk_change_ids,
                        "summary": (cmdk_msg.get("text") or "").strip(),
                        "elapsed": round(time.time() - t0, 1),
                    }
                )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _coerce_ghost_result(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return {}


def _call_with_supported_kwargs(fn: Any, candidate_kwargs: dict[str, Any]) -> Any:
    """Invoke a lazily-imported helper passing only kwargs accepted by its signature."""
    try:
        sig = inspect.signature(fn)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if has_var_kw:
            return fn(**candidate_kwargs)
        filtered = {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}
        return fn(**filtered)
    except Exception:
        return fn(**candidate_kwargs)


def _ghost_predict_sync(selected_refs: list[str] | None, draw_overlay: bool) -> dict[str, Any]:
    try:
        import tools.ghost_tab as ghost_tab
    except Exception:
        return {"ok": True, "has_suggestion": False, "reason": "ghost_tab_unavailable"}
    fn = getattr(ghost_tab, "predict_ghost_suggestion", None)
    if not callable(fn):
        return {"ok": True, "has_suggestion": False, "reason": "ghost_tab_unavailable"}
    try:
        raw = _call_with_supported_kwargs(
            fn,
            {"selected_refs": selected_refs, "draw_overlay": bool(draw_overlay)},
        )
        res = _coerce_ghost_result(raw)
        res.setdefault("has_suggestion", False)
        res.setdefault("ok", True)
        return res
    except Exception as exc:
        return {"ok": True, "has_suggestion": False, "error": str(exc)}


async def ghost_predict_endpoint(request: Request) -> JSONResponse:
    """Predict next placement/routing ghost suggestion for the active KiCad selection."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        return JSONResponse({"ok": False, "error": "JSON body must be an object."}, status_code=400)

    raw_refs = body.get("selected_refs")
    if raw_refs is not None and not isinstance(raw_refs, list):
        return JSONResponse({"ok": False, "error": "selected_refs must be a list or null."}, status_code=400)
    refs: list[str] | None = (
        [str(r).strip() for r in raw_refs if str(r or "").strip()] if isinstance(raw_refs, list) else None
    )
    draw_overlay = bool(body.get("draw_overlay", True))

    res = await asyncio.to_thread(_ghost_predict_sync, refs, draw_overlay)
    return JSONResponse(res)


def _ghost_accept_sync(suggestion_id: str | None, route: bool) -> tuple[dict[str, Any], dict[str, Any], bool]:
    try:
        import tools.ghost_tab as ghost_tab
    except Exception:
        return {"ok": False, "error": "Ghost Tab module unavailable."}, {}, False
    fn = getattr(ghost_tab, "accept_ghost_suggestion", None)
    if not callable(fn):
        return {"ok": False, "error": "Ghost Tab accept handler unavailable."}, {}, False

    before_snap = None
    try:
        before_snap = _capture_board_snapshot()
    except Exception:
        before_snap = None

    try:
        raw = _call_with_supported_kwargs(
            fn,
            {"suggestion_id": suggestion_id, "route": bool(route)},
        )
        res = _coerce_ghost_result(raw)
    except Exception as exc:
        return {"ok": False, "error": str(exc)}, {}, False

    after_snap = None
    try:
        after_snap = _capture_board_snapshot()
    except Exception:
        after_snap = None

    rev: dict[str, Any] = {}
    if before_snap is not None and after_snap is not None:
        try:
            rev = _compute_revert_payload(before_snap, after_snap)
        except Exception:
            rev = {}

    status_str = str(res.get("status") or "").strip().lower()
    accepted_ok = bool(res.get("ok", status_str not in ("error", "none", "expired", "not_found")))
    if status_str in ("error", "none", "expired", "not_found"):
        accepted_ok = False
    res["ok"] = accepted_ok
    return res, rev, accepted_ok


async def ghost_accept_endpoint(request: Request) -> JSONResponse:
    """Accept an active Ghost Tab suggestion, capture before/after snapshot, and record Review Change."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        return JSONResponse({"ok": False, "error": "JSON body must be an object."}, status_code=400)

    suggestion_id = str(body.get("suggestion_id") or "").strip() or None
    route = bool(body.get("route", True))
    conversation_id = str(body.get("conversation_id") or "").strip() or None

    async with _turn_lock:
        res, rev, accepted_ok = await asyncio.to_thread(_ghost_accept_sync, suggestion_id, route)
        if not accepted_ok:
            status_code = 503 if "unavailable" in str(res.get("error") or "").lower() else 400
            return JSONResponse(res, status_code=status_code)

        convo = (
            _conversations[conversation_id]
            if (conversation_id and conversation_id in _conversations)
            else _ensure_active_convo()
        )
        convo.setdefault("changes", [])

        added_changes: list[dict[str, Any]] = []
        summary = str(res.get("summary") or res.get("message") or "").strip()
        res_refs = [
            str(r)
            for r in (res.get("refs") or res.get("moved_refs") or res.get("placed_refs") or [])
            if r
        ]
        if _has_revert_data(rev):
            decomposed = _decompose_revert_into_changes("ghost_tab_accept", rev)
            if decomposed:
                for ch in decomposed:
                    ch["badge"] = "Ghost"
                    if summary and len(decomposed) == 1:
                        ch["label"] = f"Ghost Tab: {summary}"
                added_changes = decomposed
            else:
                added_changes = [
                    _make_change_record(
                        "ghost_tab_accept",
                        {"suggestion_id": suggestion_id, "summary": summary, "refs": res_refs},
                        rev,
                    )
                ]
        else:
            added_changes = [
                _make_change_record(
                    "ghost_tab_accept",
                    {"suggestion_id": suggestion_id, "summary": summary, "refs": res_refs},
                    rev,
                )
            ]

        ghost_msg_id = f"ghost_{uuid.uuid4().hex[:8]}"
        for ch in added_changes:
            ch["msg_id"] = ghost_msg_id
            convo["changes"].append(ch)
        convo["updated_at"] = time.time()
        _save_history()
        _invalidate_board_entities_cache()

        pub = [_public_change(ch) for ch in convo["changes"]]
        _broadcast_event({"type": "changes_updated", "local_id": convo["local_id"], "changes": pub})
        _broadcast_event({"type": "ghost_cleared", "suggestion_id": suggestion_id})

        return JSONResponse(
            {
                **res,
                "ok": True,
                "change_ids": [c["id"] for c in added_changes],
                "changes": pub,
            }
        )


def _ghost_dismiss_sync(suggestion_id: str | None) -> dict[str, Any]:
    try:
        import tools.ghost_tab as ghost_tab
    except Exception:
        return {"ok": True, "dismissed": True, "reason": "ghost_tab_unavailable"}
    fn = getattr(ghost_tab, "dismiss_ghost_suggestion", None)
    if not callable(fn):
        return {"ok": True, "dismissed": True, "reason": "ghost_tab_unavailable"}
    try:
        raw = _call_with_supported_kwargs(fn, {"suggestion_id": suggestion_id})
        res = _coerce_ghost_result(raw)
        res.setdefault("ok", True)
        res.setdefault("dismissed", True)
        return res
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


async def ghost_dismiss_endpoint(request: Request) -> JSONResponse:
    """Dismiss active Ghost Tab suggestion and clear its canvas overlay."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        return JSONResponse({"ok": False, "error": "JSON body must be an object."}, status_code=400)

    suggestion_id = str(body.get("suggestion_id") or "").strip() or None
    res = await asyncio.to_thread(_ghost_dismiss_sync, suggestion_id)
    _broadcast_event({"type": "ghost_cleared", "suggestion_id": suggestion_id})
    return JSONResponse(res, status_code=200 if res.get("ok", True) else 500)


_tab_preview_before_snaps: dict[str, Any] = {}


def _record_tab_changes(
    convo: dict[str, Any],
    *,
    action_key: str,
    badge: str,
    label_prefix: str,
    suggestion_id: str | None,
    res: dict[str, Any],
    rev: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    convo.setdefault("changes", [])
    added_changes: list[dict[str, Any]] = []
    summary = str(res.get("summary") or res.get("message") or "").strip()
    res_refs = [
        str(r)
        for r in (res.get("refs") or res.get("parts") or res.get("moved_refs") or [])
        if r
    ]
    if _has_revert_data(rev):
        decomposed = _decompose_revert_into_changes(action_key, rev)
        if decomposed:
            for ch in decomposed:
                ch["badge"] = badge
                if summary and len(decomposed) == 1:
                    ch["label"] = f"{label_prefix}: {summary}"
            added_changes = decomposed
        else:
            ch = _make_change_record(
                action_key,
                {"suggestion_id": suggestion_id, "summary": summary, "refs": res_refs},
                rev,
            )
            ch["badge"] = badge
            added_changes = [ch]
    if added_changes:
        msg_id = f"tab_{uuid.uuid4().hex[:8]}"
        for ch in added_changes:
            ch["msg_id"] = msg_id
            convo["changes"].append(ch)
        convo["updated_at"] = time.time()
        _save_history()
        _invalidate_board_entities_cache()
    pub = [_public_change(ch) for ch in convo["changes"]]
    if added_changes:
        _broadcast_event({"type": "changes_updated", "local_id": convo["local_id"], "changes": pub})
    return added_changes, pub


def _tab_stage_call_sync(
    fn_name: str,
    suggestion_id: str | None,
    *,
    capture_before: bool = False,
    capture_after: bool = False,
    prior_before_snap: Any = None,
) -> tuple[dict[str, Any], Any, dict[str, Any], bool]:
    try:
        import tools.ghost_tab as ghost_tab
    except Exception:
        return {"ok": False, "error": "Tab Assist module unavailable."}, None, {}, False
    fn = getattr(ghost_tab, fn_name, None)
    if not callable(fn):
        return {"ok": False, "error": f"Tab Assist handler '{fn_name}' unavailable."}, None, {}, False

    before_snap = prior_before_snap
    if capture_before and before_snap is None:
        try:
            before_snap = _capture_board_snapshot()
        except Exception:
            before_snap = None

    try:
        raw = _call_with_supported_kwargs(fn, {"suggestion_id": suggestion_id})
        res = _coerce_ghost_result(raw)
    except Exception as exc:
        return {"ok": False, "error": str(exc)}, before_snap, {}, False

    rev: dict[str, Any] = {}
    if capture_after and before_snap is not None:
        try:
            after_snap = _capture_board_snapshot()
            rev = _compute_revert_payload(before_snap, after_snap)
        except Exception:
            rev = {}

    ok = bool(res.get("ok", True))
    res["ok"] = ok
    return res, before_snap, rev, ok


async def tab_preview_endpoint(request: Request) -> JSONResponse:
    """Stage 1 (1st Tab): Move real footprints into preview positions & highlight them in KiCad."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        return JSONResponse({"ok": False, "error": "JSON body must be an object."}, status_code=400)
    suggestion_id = str(body.get("suggestion_id") or "").strip() or None

    _broadcast_event({"type": "tab_status", "busy": True, "action": "preview", "message": "Previewing placement…"})
    async with _turn_lock:
        res, before_snap, _, ok = await asyncio.to_thread(
            _tab_stage_call_sync,
            "preview_tab_suggestion",
            suggestion_id,
            capture_before=True,
            capture_after=False,
        )
        sid = str(res.get("suggestion_id") or suggestion_id or "")
        if ok and sid and before_snap is not None:
            _tab_preview_before_snaps[sid] = before_snap
            while len(_tab_preview_before_snaps) > 16:
                _tab_preview_before_snaps.pop(next(iter(_tab_preview_before_snaps)), None)
        if ok:
            sugg = {
                "has_suggestion": True,
                "suggestion_id": sid,
                "stage": res.get("stage", "previewed"),
                "kind": res.get("kind"),
                "summary": res.get("summary"),
                "anchor_ref": res.get("anchor_ref"),
                "parts": res.get("parts") or [],
                "local_nets": res.get("local_nets") or [],
            }
            _broadcast_event({"type": "tab_status", "busy": False, "action": "preview", "suggestion": sugg})
            return JSONResponse(res)
        _broadcast_event({"type": "tab_status", "busy": False, "action": "preview", "error": res.get("error")})
        return JSONResponse(res, status_code=400)


async def tab_place_endpoint(request: Request) -> JSONResponse:
    """Stage 2 (2nd Tab): Confirm footprint placement (records Review Change) and ready Stage 3 routing."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        return JSONResponse({"ok": False, "error": "JSON body must be an object."}, status_code=400)
    suggestion_id = str(body.get("suggestion_id") or "").strip() or None
    conversation_id = str(body.get("conversation_id") or "").strip() or None

    _broadcast_event({"type": "tab_status", "busy": True, "action": "place", "message": "Placing footprints…"})
    async with _turn_lock:
        prior_snap = _tab_preview_before_snaps.pop(suggestion_id, None) if suggestion_id else None
        res, _, rev, ok = await asyncio.to_thread(
            _tab_stage_call_sync,
            "place_tab_suggestion",
            suggestion_id,
            capture_before=(prior_snap is None),
            capture_after=True,
            prior_before_snap=prior_snap,
        )
        if not ok:
            _broadcast_event({"type": "tab_status", "busy": False, "action": "place", "error": res.get("error")})
            return JSONResponse(res, status_code=400)

        convo = (
            _conversations[conversation_id]
            if (conversation_id and conversation_id in _conversations)
            else _ensure_active_convo()
        )
        added_changes, pub = _record_tab_changes(
            convo,
            action_key="move_footprints",
            badge="Place",
            label_prefix="Tab Place",
            suggestion_id=suggestion_id,
            res=res,
            rev=rev,
        )
        sid = str(res.get("suggestion_id") or suggestion_id or "")
        next_stage = str(res.get("stage") or "done")
        next_sugg = (
            {
                "has_suggestion": True,
                "suggestion_id": sid,
                "stage": "placed",
                "kind": res.get("kind"),
                "summary": res.get("summary"),
                "anchor_ref": res.get("anchor_ref"),
                "parts": res.get("parts") or [],
                "local_nets": res.get("local_nets") or [],
            }
            if next_stage == "placed"
            else None
        )
        _broadcast_event({"type": "tab_status", "busy": False, "action": "place", "suggestion": next_sugg})
        return JSONResponse(
            {
                **res,
                "ok": True,
                "change_ids": [c["id"] for c in added_changes],
                "changes": pub,
            }
        )


async def tab_route_endpoint(request: Request) -> JSONResponse:
    """Stage 3 (3rd Tab): Route placed cluster via obstacle-aware Rust A* `autoroute_nets`."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        return JSONResponse({"ok": False, "error": "JSON body must be an object."}, status_code=400)
    suggestion_id = str(body.get("suggestion_id") or "").strip() or None
    conversation_id = str(body.get("conversation_id") or "").strip() or None

    _broadcast_event({"type": "tab_status", "busy": True, "action": "route", "message": "Routing cluster nets…"})
    async with _turn_lock:
        res, _, rev, ok = await asyncio.to_thread(
            _tab_stage_call_sync,
            "route_tab_suggestion",
            suggestion_id,
            capture_before=True,
            capture_after=True,
        )
        if not ok:
            _broadcast_event({"type": "tab_status", "busy": False, "action": "route", "error": res.get("error")})
            return JSONResponse(res, status_code=400)

        convo = (
            _conversations[conversation_id]
            if (conversation_id and conversation_id in _conversations)
            else _ensure_active_convo()
        )
        added_changes, pub = _record_tab_changes(
            convo,
            action_key="autoroute_nets",
            badge="Route",
            label_prefix="Tab Route",
            suggestion_id=suggestion_id,
            res=res,
            rev=rev,
        )
        _broadcast_event({"type": "tab_status", "busy": False, "action": "route", "suggestion": None})
        return JSONResponse(
            {
                **res,
                "ok": True,
                "change_ids": [c["id"] for c in added_changes],
                "changes": pub,
            }
        )


async def tab_cancel_endpoint(request: Request) -> JSONResponse:
    """Cancel/dismiss active Tab suggestion (reverts unconfirmed previewed footprints back to original poses)."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        return JSONResponse({"ok": False, "error": "JSON body must be an object."}, status_code=400)
    suggestion_id = str(body.get("suggestion_id") or "").strip() or None
    async with _turn_lock:
        if suggestion_id:
            _tab_preview_before_snaps.pop(suggestion_id, None)
        res = await asyncio.to_thread(_ghost_dismiss_sync, suggestion_id)
        _broadcast_event({"type": "tab_status", "busy": False, "action": "cancel", "suggestion": None})
        _broadcast_event({"type": "ghost_cleared", "suggestion_id": suggestion_id})
        return JSONResponse(res, status_code=200 if res.get("ok", True) else 500)


async def tab_step_endpoint(request: Request) -> JSONResponse:
    """Unified instant Tab stepper: never drops a Tab press even before background polling finishes.

    - If a suggestion is `previewed` -> Place (Stage 2)
    - If a suggestion is `placed` -> Route (Stage 3)
    - If a suggestion is `ready` -> Preview (Stage 1, highlighted footprints)
    - Otherwise predicts on-the-spot from `selected_refs` (or live KiCad selection) and immediately
      enters Preview (if unplaced parts exist), jumps straight to Route (if parts are already placed
      with unrouted local nets), or returns a clear `noop` message (never silent nothing!).
    """
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        return JSONResponse({"ok": False, "error": "JSON body must be an object."}, status_code=400)

    raw_refs = body.get("selected_refs")
    refs: list[str] | None = (
        [str(r).strip() for r in raw_refs if str(r or "").strip()] if isinstance(raw_refs, list) else None
    )
    suggestion_id = str(body.get("suggestion_id") or "").strip() or None
    conversation_id = str(body.get("conversation_id") or "").strip() or None

    _broadcast_event({"type": "tab_status", "busy": True, "action": "step", "message": "Working…"})
    async with _turn_lock:
        import tools.ghost_tab as ghost_tab

        def _decide_and_predict() -> tuple[str, str | None, dict[str, Any] | None]:
            # Check active staged suggestion first — ONLY reuse it if selection still belongs to it!
            sugg = ghost_tab._ACTIVE_GHOST.get(suggestion_id) if suggestion_id else None
            sid = suggestion_id if sugg is not None else None
            if sugg is None:
                staged = ghost_tab._find_staged_suggestion()
                if staged is not None:
                    sid, sugg = staged
            if sugg is not None:
                st = str(sugg.get("stage") or "ready")
                cluster_refs = {str(sugg.get("anchor_ref") or "")} | {str(r) for r in (sugg.get("parts") or [])}
                cluster_refs.discard("")
                sel_set = set(refs or ())
                if not sel_set:
                    matches_staged = True
                elif sugg.get("kind") == "multiselect_route":
                    matches_staged = sel_set == cluster_refs
                else:
                    matches_staged = sel_set.issubset(cluster_refs)

                if matches_staged:
                    if st == "previewed":
                        return "place", sid, sugg
                    if st == "placed":
                        return "route", sid, sugg
                    if st == "ready" and (not refs or sel_set == set(sugg.get("selection_key") or ())):
                        return "preview", sid, sugg
                else:
                    # User switched selection to a different part/cluster -> revert unconfirmed preview & predict fresh!
                    if st == "previewed":
                        try:
                            _, _b = connect()
                            ghost_tab._restore_preview_poses(_b, sugg)
                        except Exception:
                            pass
                    if sid:
                        ghost_tab._ACTIVE_GHOST.pop(sid, None)
                        _tab_preview_before_snaps.pop(sid, None)

            # Predict on-the-spot (zero debounce lag; explicit Tab press always ignores prior Esc dismissal!)
            pred = ghost_tab.predict_ghost_suggestion(
                selected_refs=refs,
                draw_overlay=False,
                ignore_dismissals=True,
            )
            if not pred.get("has_suggestion"):
                return "noop", None, pred
            new_sid = pred.get("suggestion_id")
            if pred.get("stage") == "placed":
                return "route", new_sid, pred
            return "preview", new_sid, pred

        try:
            action, sid, meta = await asyncio.to_thread(_decide_and_predict)
        except Exception as exc:
            err_msg = f"KiCad not connected: {exc}" if "IPC" in str(exc) else str(exc)
            _broadcast_event({"type": "tab_status", "busy": False, "action": "step", "error": err_msg})
            _broadcast_event({"type": "tab_toast", "message": "KiCad IPC not connected", "is_error": True})
            return JSONResponse({"ok": False, "stage": "error", "error": err_msg}, status_code=503)

        if action == "noop":
            live_label = ", ".join(refs[:3]) if refs else ""
            if not live_label:
                try:
                    _, _b = connect()
                    _sel = ghost_tab._resolve_selected_refs(_b, None)
                    live_label = ", ".join(_sel[:3]) if _sel else ""
                except Exception:
                    live_label = ""
            msg = f"{live_label}: already placed & routed" if live_label else "Select a footprint to use Tab"
            _broadcast_event({"type": "tab_status", "busy": False, "action": "noop", "suggestion": None})
            _broadcast_event({"type": "tab_toast", "message": msg, "is_error": False})
            return JSONResponse({"ok": True, "stage": "noop", "message": msg})

        if action == "preview":
            _broadcast_event({"type": "tab_status", "busy": True, "action": "preview", "message": "Previewing placement…"})
            res, before_snap, _, ok = await asyncio.to_thread(
                _tab_stage_call_sync,
                "preview_tab_suggestion",
                sid,
                capture_before=True,
                capture_after=False,
            )
            eff_sid = str(res.get("suggestion_id") or sid or "")
            if ok and eff_sid and before_snap is not None:
                _tab_preview_before_snaps[eff_sid] = before_snap
                while len(_tab_preview_before_snaps) > 16:
                    _tab_preview_before_snaps.pop(next(iter(_tab_preview_before_snaps)), None)
            if ok:
                sugg_pub = {
                    "has_suggestion": True,
                    "suggestion_id": eff_sid,
                    "stage": res.get("stage", "previewed"),
                    "kind": res.get("kind"),
                    "summary": res.get("summary"),
                    "anchor_ref": res.get("anchor_ref"),
                    "parts": res.get("parts") or [],
                    "local_nets": res.get("local_nets") or [],
                }
                _broadcast_event({"type": "tab_status", "busy": False, "action": "preview", "suggestion": sugg_pub})
                return JSONResponse({**res, "action": "preview"})
            _broadcast_event({"type": "tab_status", "busy": False, "action": "preview", "error": res.get("error")})
            return JSONResponse(res, status_code=400)

        convo = (
            _conversations[conversation_id]
            if (conversation_id and conversation_id in _conversations)
            else _ensure_active_convo()
        )

        if action == "place":
            _broadcast_event({"type": "tab_status", "busy": True, "action": "place", "message": "Placing footprints…"})
            prior_snap = _tab_preview_before_snaps.pop(sid, None) if sid else None
            res, _, rev, ok = await asyncio.to_thread(
                _tab_stage_call_sync,
                "place_tab_suggestion",
                sid,
                capture_before=(prior_snap is None),
                capture_after=True,
                prior_before_snap=prior_snap,
            )
            if not ok:
                _broadcast_event({"type": "tab_status", "busy": False, "action": "place", "error": res.get("error")})
                return JSONResponse(res, status_code=400)
            added_changes, pub = _record_tab_changes(
                convo,
                action_key="move_footprints",
                badge="Place",
                label_prefix="Tab Place",
                suggestion_id=sid,
                res=res,
                rev=rev,
            )
            eff_sid = str(res.get("suggestion_id") or sid or "")
            next_stage = str(res.get("stage") or "done")
            next_sugg = (
                {
                    "has_suggestion": True,
                    "suggestion_id": eff_sid,
                    "stage": "placed",
                    "kind": res.get("kind"),
                    "summary": res.get("summary"),
                    "anchor_ref": res.get("anchor_ref"),
                    "parts": res.get("parts") or [],
                    "local_nets": res.get("local_nets") or [],
                }
                if next_stage == "placed"
                else None
            )
            _broadcast_event({"type": "tab_status", "busy": False, "action": "place", "suggestion": next_sugg})
            return JSONResponse(
                {**res, "ok": True, "action": "place", "change_ids": [c["id"] for c in added_changes], "changes": pub}
            )

        # action == "route"
        anchor = (meta or {}).get("anchor_ref") or ""
        nets_n = len((meta or {}).get("local_nets") or [])
        r_msg = f"Routing {nets_n or ''} nets{(' around ' + anchor) if anchor else ''}…".replace("  ", " ")
        _broadcast_event({"type": "tab_status", "busy": True, "action": "route", "message": r_msg})
        res, _, rev, ok = await asyncio.to_thread(
            _tab_stage_call_sync,
            "route_tab_suggestion",
            sid,
            capture_before=True,
            capture_after=True,
        )
        if not ok:
            _broadcast_event({"type": "tab_status", "busy": False, "action": "route", "error": res.get("error")})
            return JSONResponse(res, status_code=400)
        added_changes, pub = _record_tab_changes(
            convo,
            action_key="autoroute_nets",
            badge="Route",
            label_prefix="Tab Route",
            suggestion_id=sid,
            res=res,
            rev=rev,
        )
        _broadcast_event({"type": "tab_status", "busy": False, "action": "route", "suggestion": None})
        return JSONResponse(
            {**res, "ok": True, "action": "route", "change_ids": [c["id"] for c in added_changes], "changes": pub}
        )


async def tab_duplicate_endpoint(request: Request) -> JSONResponse:
    """Explicit `Tab+D` channel duplication: detect isomorphic sibling channels & enter Stage-1 Preview."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        return JSONResponse({"ok": False, "error": "JSON body must be an object."}, status_code=400)

    raw_refs = body.get("selected_refs")
    refs: list[str] | None = (
        [str(r).strip() for r in raw_refs if str(r or "").strip()] if isinstance(raw_refs, list) else None
    )
    _broadcast_event({"type": "tab_status", "busy": True, "action": "duplicate", "message": "Finding sibling channels…"})
    async with _turn_lock:
        def _run_dup() -> tuple[dict[str, Any], Any]:
            import tools.ghost_tab as ghost_tab

            before_snap = None
            try:
                before_snap = _capture_board_snapshot()
            except Exception:
                before_snap = None
            res = ghost_tab.duplicate_tab_suggestion(selected_refs=refs)
            return res, before_snap

        try:
            res, before_snap = await asyncio.to_thread(_run_dup)
        except Exception as exc:
            err_msg = f"KiCad not connected: {exc}" if "IPC" in str(exc) else str(exc)
            _broadcast_event({"type": "tab_status", "busy": False, "action": "duplicate", "error": err_msg})
            _broadcast_event({"type": "tab_toast", "message": "KiCad IPC not connected", "is_error": True})
            return JSONResponse({"ok": False, "stage": "error", "error": err_msg}, status_code=503)

        if not res.get("ok"):
            err_msg = str(res.get("error") or "Channel duplication failed")
            _broadcast_event({"type": "tab_status", "busy": False, "action": "duplicate", "error": err_msg})
            _broadcast_event({"type": "tab_toast", "message": err_msg, "is_error": True})
            return JSONResponse(res, status_code=400)

        if res.get("stage") == "noop":
            msg = str(res.get("message") or "No repeatable sibling channel found")
            _broadcast_event({"type": "tab_status", "busy": False, "action": "noop", "suggestion": None})
            _broadcast_event({"type": "tab_toast", "message": msg, "is_error": False})
            return JSONResponse(res)

        sid = str(res.get("suggestion_id") or "")
        if sid and before_snap is not None and res.get("stage") == "previewed":
            _tab_preview_before_snaps[sid] = before_snap
            while len(_tab_preview_before_snaps) > 16:
                _tab_preview_before_snaps.pop(next(iter(_tab_preview_before_snaps)), None)

        sugg_pub = _build_tab_sugg_pub(res, sid)
        _broadcast_event({"type": "tab_status", "busy": False, "action": "duplicate", "suggestion": sugg_pub})
        return JSONResponse(res)


async def tab_smart_endpoint(request: Request) -> JSONResponse:
    """Smart Tab (Space+Tab): single-shot fast LLM Smart Place (before placement) OR Smart Route (when placed)."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        return JSONResponse({"ok": False, "error": "JSON body must be an object."}, status_code=400)

    raw_refs = body.get("selected_refs")
    refs: list[str] | None = (
        [str(r).strip() for r in raw_refs if str(r or "").strip()] if isinstance(raw_refs, list) else None
    )
    suggestion_id = str(body.get("suggestion_id") or "").strip() or None
    conversation_id = str(body.get("conversation_id") or "").strip() or None
    preferred_provider = str(body.get("preferred_provider") or "").strip() or None

    # Detect whether active staged suggestion is already placed -> Smart Route instead of Smart Place
    import tools.ghost_tab as _gt_check

    staged_sugg = _gt_check._ACTIVE_GHOST.get(suggestion_id) if suggestion_id else None
    if staged_sugg is None:
        st_pair = _gt_check._find_staged_suggestion()
        if st_pair is not None:
            st_cl = {str(st_pair[1].get("anchor_ref") or "")} | {str(r) for r in (st_pair[1].get("parts") or [])}
            st_cl.discard("")
            if not refs or set(refs).issubset(st_cl):
                staged_sugg = st_pair[1]
    is_route_stage = bool(staged_sugg and staged_sugg.get("stage") in ("placed", "route_previewed"))
    busy_msg = "Smart routing cluster…" if is_route_stage else "Smart placing / routing…"
    _broadcast_event({"type": "tab_status", "busy": True, "action": "smart", "message": busy_msg})

    async with _turn_lock:
        def _run_smart() -> tuple[dict[str, Any], Any, dict[str, Any]]:
            from tools.smart_tab import smart_preview_tab_suggestion, smart_route_tab_suggestion
            import tools.ghost_tab as _gt

            before_snap = None
            try:
                before_snap = _capture_board_snapshot()
            except Exception:
                before_snap = None
            route_now = is_route_stage
            if not route_now and refs:
                # If nothing is unplaced for this selection but unrouted nets exist, jump straight to Smart Route!
                try:
                    probe = _gt.predict_ghost_suggestion(selected_refs=refs, draw_overlay=False, ignore_dismissals=True)
                    if probe.get("has_suggestion") and probe.get("stage") == "placed":
                        route_now = True
                except Exception:
                    pass
            if route_now:
                res = _gt.preview_route_candidate(
                    selected_refs=refs,
                    suggestion_id=suggestion_id,
                    mode_id="smart",
                    data_dir=DATA_DIR,
                    preferred_provider=preferred_provider,
                )
            else:
                res = smart_preview_tab_suggestion(
                    selected_refs=refs,
                    suggestion_id=suggestion_id,
                    data_dir=DATA_DIR,
                    preferred_provider=preferred_provider,
                )
            rev: dict[str, Any] = {}
            if res.get("ok") and res.get("stage") == "done" and before_snap is not None:
                try:
                    after_snap = _capture_board_snapshot()
                    rev = _compute_revert_payload(before_snap, after_snap)
                except Exception:
                    rev = {}
            return res, before_snap, rev

        try:
            res, before_snap, rev = await asyncio.to_thread(_run_smart)
        except Exception as exc:
            err_msg = f"KiCad not connected: {exc}" if "IPC" in str(exc) else str(exc)
            _broadcast_event({"type": "tab_status", "busy": False, "action": "smart", "error": err_msg})
            _broadcast_event({"type": "tab_toast", "message": "KiCad IPC not connected", "is_error": True})
            return JSONResponse({"ok": False, "stage": "error", "error": err_msg}, status_code=503)

        if not res.get("ok"):
            err_msg = str(res.get("error") or "Smart Tab unavailable")
            _broadcast_event({"type": "tab_status", "busy": False, "action": "smart", "error": err_msg})
            _broadcast_event({"type": "tab_toast", "message": err_msg, "is_error": True})
            return JSONResponse(res, status_code=400)

        sid = str(res.get("suggestion_id") or suggestion_id or "")
        if res.get("action") == "smart_route" or res.get("stage") == "done":
            convo = (
                _conversations[conversation_id]
                if (conversation_id and conversation_id in _conversations)
                else _ensure_active_convo()
            )
            added_changes, pub = _record_tab_changes(
                convo,
                action_key="autoroute_nets",
                badge="Route",
                label_prefix="Smart Route",
                suggestion_id=sid,
                res=res,
                rev=rev,
            )
            _broadcast_event({"type": "tab_status", "busy": False, "action": "smart_route", "suggestion": None})
            return JSONResponse(
                {
                    **res,
                    "ok": True,
                    "change_ids": [c["id"] for c in added_changes],
                    "changes": pub,
                }
            )

        if sid and before_snap is not None and res.get("stage") in ("previewed", "route_previewed"):
            _tab_preview_before_snaps[sid] = before_snap
            while len(_tab_preview_before_snaps) > 16:
                _tab_preview_before_snaps.pop(next(iter(_tab_preview_before_snaps)), None)
        sugg_pub = _build_tab_sugg_pub(res, sid)
        _broadcast_event({"type": "tab_status", "busy": False, "action": "smart", "suggestion": sugg_pub})
        return JSONResponse(res)


def _build_tab_sugg_pub(res: dict[str, Any], sid: str) -> dict[str, Any]:
    pub: dict[str, Any] = {
        "has_suggestion": True,
        "suggestion_id": sid,
        "stage": res.get("stage", "previewed"),
        "kind": res.get("kind"),
        "summary": res.get("summary"),
        "anchor_ref": res.get("anchor_ref"),
        "parts": res.get("parts") or [],
        "moves": res.get("moves") or [],
        "local_nets": res.get("local_nets") or [],
    }
    for k in (
        "candidate_index",
        "candidate_count",
        "candidate_mode",
        "candidate_label",
        "candidate_hint",
        "archetype",
        "cursor_attach",
        "snap_anchors",
        "anchor_pose",
        "remaining_channels",
        "channel_index",
        "total_channels",
        "has_channel_duplicate",
        "stamped_summary",
        "toast_message",
        "routed_nets",
        "failed_nets",
        "tracks_created",
        "vias_created",
        "mode",
    ):
        if res.get(k) is not None:
            pub[k] = res[k]
    return pub


async def tab_cycle_endpoint(request: Request) -> JSONResponse:
    """Tab key: Preview Candidate #1 or cycle through Pareto candidates (1/3 -> 2/3 -> 3/3) cleanly."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        return JSONResponse({"ok": False, "error": "JSON body must be an object."}, status_code=400)

    raw_refs = body.get("selected_refs")
    refs: list[str] | None = (
        [str(r).strip() for r in raw_refs if str(r or "").strip()] if isinstance(raw_refs, list) else None
    )
    suggestion_id = str(body.get("suggestion_id") or "").strip() or None
    preferred_provider = str(body.get("preferred_provider") or "").strip() or None

    _broadcast_event({"type": "tab_status", "busy": True, "action": "cycle", "message": "Cycling candidate…"})
    async with _turn_lock:
        def _run_cycle() -> tuple[dict[str, Any], Any]:
            import tools.ghost_tab as ghost_tab

            # Only capture before_snap when NOT already previewing this suggestion
            before_snap = None
            existing = ghost_tab._ACTIVE_GHOST.get(suggestion_id) if suggestion_id else None
            if existing is None:
                st_p = ghost_tab._find_staged_suggestion()
                if st_p is not None:
                    existing = st_p[1]
            if not (existing and existing.get("stage") in ("previewed", "route_previewed")):
                try:
                    before_snap = _capture_board_snapshot()
                except Exception:
                    before_snap = None
            res = ghost_tab.cycle_tab_candidate(
                suggestion_id=suggestion_id,
                selected_refs=refs,
                preferred_provider=preferred_provider,
                data_dir=DATA_DIR,
            )
            return res, before_snap

        try:
            res, before_snap = await asyncio.to_thread(_run_cycle)
        except Exception as exc:
            err_msg = f"KiCad not connected: {exc}" if "IPC" in str(exc) else str(exc)
            _broadcast_event({"type": "tab_status", "busy": False, "action": "cycle", "error": err_msg})
            _broadcast_event({"type": "tab_toast", "message": "KiCad IPC not connected", "is_error": True})
            return JSONResponse({"ok": False, "stage": "error", "error": err_msg}, status_code=503)

        if not res.get("ok"):
            err_msg = str(res.get("error") or "Tab preview unavailable")
            _broadcast_event({"type": "tab_status", "busy": False, "action": "cycle", "error": err_msg})
            return JSONResponse(res, status_code=400)

        if res.get("stage") == "noop":
            msg = str(res.get("message") or "Already placed & routed")
            _broadcast_event({"type": "tab_status", "busy": False, "action": "noop", "suggestion": None})
            _broadcast_event({"type": "tab_toast", "message": msg, "is_error": False})
            return JSONResponse(res)

        sid = str(res.get("suggestion_id") or suggestion_id or "")
        if sid and before_snap is not None and sid not in _tab_preview_before_snaps:
            _tab_preview_before_snaps[sid] = before_snap
            while len(_tab_preview_before_snaps) > 16:
                _tab_preview_before_snaps.pop(next(iter(_tab_preview_before_snaps)), None)
        sugg_pub = _build_tab_sugg_pub(res, sid)
        _broadcast_event({"type": "tab_status", "busy": False, "action": "cycle", "suggestion": sugg_pub})
        return JSONResponse(res)


async def tab_route_preview_endpoint(request: Request) -> JSONResponse:
    """Shift+Tab key: Preview & cycle Routing Pareto candidates (Planar -> Shortest -> 3W Clear -> Smart Route)."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        return JSONResponse({"ok": False, "error": "JSON body must be an object."}, status_code=400)

    raw_refs = body.get("selected_refs")
    refs: list[str] | None = (
        [str(r).strip() for r in raw_refs if str(r or "").strip()] if isinstance(raw_refs, list) else None
    )
    suggestion_id = str(body.get("suggestion_id") or "").strip() or None
    mode_id = str(body.get("mode_id") or "").strip() or None
    preferred_provider = str(body.get("preferred_provider") or "").strip() or None

    _broadcast_event({"type": "tab_status", "busy": True, "action": "route_preview", "message": "Previewing route…"})
    async with _turn_lock:
        def _run_rp() -> tuple[dict[str, Any], Any]:
            import tools.ghost_tab as ghost_tab

            before_snap = None
            existing = ghost_tab._ACTIVE_GHOST.get(suggestion_id) if suggestion_id else None
            if existing is None:
                st_p = ghost_tab._find_staged_suggestion()
                if st_p is not None:
                    existing = st_p[1]
            if not (existing and existing.get("stage") == "route_previewed"):
                try:
                    before_snap = _capture_board_snapshot()
                except Exception:
                    before_snap = None
            res = ghost_tab.preview_route_candidate(
                selected_refs=refs,
                suggestion_id=suggestion_id,
                mode_id=mode_id,
                preferred_provider=preferred_provider,
                data_dir=DATA_DIR,
            )
            return res, before_snap

        try:
            res, before_snap = await asyncio.to_thread(_run_rp)
        except Exception as exc:
            err_msg = f"KiCad not connected: {exc}" if "IPC" in str(exc) else str(exc)
            _broadcast_event({"type": "tab_status", "busy": False, "action": "route_preview", "error": err_msg})
            _broadcast_event({"type": "tab_toast", "message": "KiCad IPC not connected", "is_error": True})
            return JSONResponse({"ok": False, "stage": "error", "error": err_msg}, status_code=503)

        if not res.get("ok"):
            err_msg = str(res.get("error") or "Route preview failed")
            _broadcast_event({"type": "tab_status", "busy": False, "action": "route_preview", "error": err_msg})
            return JSONResponse(res, status_code=400)

        if res.get("stage") == "noop":
            msg = str(res.get("message") or "No unrouted nets found")
            _broadcast_event({"type": "tab_status", "busy": False, "action": "noop", "suggestion": None})
            _broadcast_event({"type": "tab_toast", "message": msg, "is_error": False})
            return JSONResponse(res)

        sid = str(res.get("suggestion_id") or suggestion_id or "")
        if sid and before_snap is not None and sid not in _tab_preview_before_snaps:
            _tab_preview_before_snaps[sid] = before_snap
            while len(_tab_preview_before_snaps) > 16:
                _tab_preview_before_snaps.pop(next(iter(_tab_preview_before_snaps)), None)
        sugg_pub = _build_tab_sugg_pub(res, sid)
        _broadcast_event({"type": "tab_status", "busy": False, "action": "route_preview", "suggestion": sugg_pub})
        return JSONResponse(res)


async def tab_commit_endpoint(request: Request) -> JSONResponse:
    """Enter key: Commit the currently previewed Placement, Duplicate, Heal, or Route candidate."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        return JSONResponse({"ok": False, "error": "JSON body must be an object."}, status_code=400)

    suggestion_id = str(body.get("suggestion_id") or "").strip() or None
    conversation_id = str(body.get("conversation_id") or "").strip() or None
    raw_final_poses = body.get("final_poses")
    final_poses = raw_final_poses if isinstance(raw_final_poses, list) else None

    _broadcast_event({"type": "tab_status", "busy": True, "action": "commit", "message": "Committing…"})
    async with _turn_lock:
        prior_snap = _tab_preview_before_snaps.pop(suggestion_id, None) if suggestion_id else None

        def _run_commit() -> tuple[dict[str, Any], dict[str, Any]]:
            import tools.ghost_tab as ghost_tab

            eff_prior = prior_snap
            if eff_prior is None:
                st_p = ghost_tab._find_staged_suggestion()
                if st_p is not None:
                    eff_prior = _tab_preview_before_snaps.pop(st_p[0], None)
            if eff_prior is None:
                try:
                    eff_prior = _capture_board_snapshot()
                except Exception:
                    eff_prior = None
            res = ghost_tab.commit_tab_preview(
                suggestion_id=suggestion_id,
                data_dir=DATA_DIR,
                final_poses=final_poses,
            )
            rev: dict[str, Any] = {}
            if res.get("ok") and eff_prior is not None:
                try:
                    after_snap = _capture_board_snapshot()
                    rev = _compute_revert_payload(eff_prior, after_snap)
                except Exception:
                    rev = {}
            return res, rev

        res, rev = await asyncio.to_thread(_run_commit)
        if not res.get("ok"):
            _broadcast_event({"type": "tab_status", "busy": False, "action": "commit", "error": res.get("error")})
            return JSONResponse(res, status_code=400)

        convo = (
            _conversations[conversation_id]
            if (conversation_id and conversation_id in _conversations)
            else _ensure_active_convo()
        )
        is_stamp = res.get("action") in ("stamp_and_chain", "stamp_complete")
        is_route = (not is_stamp) and (res.get("action") == "commit_route" or res.get("stage") == "done")
        is_heal = res.get("kind") == "elastic_heal"
        added_changes, pub = _record_tab_changes(
            convo,
            action_key="replicate_channel" if is_stamp else ("autoroute_nets" if is_route else "move_footprints"),
            badge="Duplicate" if is_stamp else ("Heal" if is_heal else ("Route" if is_route else "Place")),
            label_prefix="Channel Stamp" if is_stamp else ("Elastic Heal" if is_heal else ("Tab Route" if is_route else "Tab Place")),
            suggestion_id=res.get("suggestion_id") or suggestion_id,
            res=res,
            rev=rev,
        )
        sid = str(res.get("suggestion_id") or suggestion_id or "")
        next_stage = str(res.get("stage") or "done")
        next_sugg = _build_tab_sugg_pub(res, sid) if next_stage in ("placed", "previewed") else None
        _broadcast_event({"type": "tab_status", "busy": False, "action": res.get("action") or "commit", "suggestion": next_sugg})
        if res.get("toast_message"):
            _broadcast_event({"type": "tab_toast", "message": str(res["toast_message"]), "is_error": False})
        return JSONResponse(
            {
                **res,
                "ok": True,
                "change_ids": [c["id"] for c in added_changes],
                "changes": pub,
            }
        )


async def get_style_settings(request: Request) -> JSONResponse:
    from tools.style_profile import public_style_payload

    return JSONResponse(public_style_payload(DATA_DIR))


async def update_style_settings(request: Request) -> JSONResponse:
    from tools.style_profile import public_style_payload, save_style_profile

    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"ok": False, "error": "Invalid JSON body."}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"ok": False, "error": "JSON body must be an object."}, status_code=400)
    save_style_profile(body, DATA_DIR)
    return JSONResponse(public_style_payload(DATA_DIR))


app = Starlette(
    lifespan=_lifespan,
    middleware=[Middleware(LocalSecurityMiddleware)],
    routes=[
        Route("/", serve_ui, methods=["GET"]),
        Route("/ui", serve_ui, methods=["GET"]),
        Route("/health", health, methods=["GET"]),
        Route("/admin/shutdown", admin_shutdown, methods=["POST"]),
        Route("/events", events_stream, methods=["GET"]),
        Route("/selection", update_selection, methods=["POST"]),
        Route("/attachments/upload", upload_attachment, methods=["POST"]),
        Route("/attachments/{filename}", serve_attachment, methods=["GET"]),
        Route("/capture", capture_canvas, methods=["POST"]),
        Route("/dock-bridge/heartbeat", dock_bridge_heartbeat, methods=["GET", "POST"]),
        Route("/dock-bridge/request-schematic", dock_bridge_request_schematic, methods=["POST"]),
        Route("/dock-bridge/reload-schematic", dock_bridge_reload_schematic, methods=["POST"]),
        Route("/dock-bridge/sch-reload-status", dock_bridge_sch_reload_status, methods=["POST"]),
        Route("/agents", list_agents, methods=["GET"]),
        Route("/settings/provider", get_provider_settings, methods=["GET"]),
        Route("/settings/provider", update_provider_settings, methods=["POST"]),
        Route("/settings/provider/models", get_provider_models, methods=["GET"]),
        Route("/settings/style", get_style_settings, methods=["GET"]),
        Route("/settings/style", update_style_settings, methods=["POST"]),
        Route("/mentions", get_mentions, methods=["GET"]),
        Route("/conversations", list_conversations, methods=["GET"]),
        Route("/conversations/new", new_conversation, methods=["POST"]),
        Route("/conversations/select", select_conversation, methods=["POST"]),
        Route("/conversations/rename", rename_conversation, methods=["POST"]),
        Route("/conversations/archive", archive_conversation, methods=["POST"]),
        Route("/conversations/delete", delete_conversation, methods=["POST"]),
        Route("/conversations/{local_id}", get_conversation, methods=["GET"]),
        Route("/changes/approve", approve_change, methods=["POST"]),
        Route("/changes/reject", reject_change, methods=["POST"]),
        Route("/changes/accept_all", accept_all_changes, methods=["POST"]),
        Route("/changes/reject_all", reject_all_changes, methods=["POST"]),
        Route("/changes/reconcile", reconcile_changes_endpoint, methods=["POST"]),
        Route("/changes/{change_id}/schematic-preview", get_change_schematic_preview, methods=["GET"]),
        Route("/messages/{msg_id}/schematic-preview", get_msg_schematic_preview, methods=["GET"]),
        Route("/changes/clear", accept_all_changes, methods=["POST"]),
        Route("/board/lifecycle", board_lifecycle, methods=["POST"]),
        Route("/board/entities", get_board_entities, methods=["GET"]),
        Route("/highlight", highlight_on_pcb, methods=["POST"]),
        Route("/reset", new_conversation, methods=["POST"]),
        Route("/plan", get_plan_endpoint, methods=["GET"]),
        Route("/plan/mode", set_plan_mode_endpoint, methods=["POST"]),
        Route("/plan/overlay", plan_overlay_endpoint, methods=["POST"]),
        Route("/plan/preview", plan_preview_image_endpoint, methods=["GET"]),
        Route("/chat", chat, methods=["POST"]),
        Route("/chat/cancel", cancel_chat, methods=["POST"]),
        Route("/cmdk", cmdk_endpoint, methods=["POST"]),
        Route("/ghost/predict", ghost_predict_endpoint, methods=["POST"]),
        Route("/ghost/accept", ghost_accept_endpoint, methods=["POST"]),
        Route("/ghost/dismiss", ghost_dismiss_endpoint, methods=["POST"]),
        Route("/tab/preview", tab_preview_endpoint, methods=["POST"]),
        Route("/tab/place", tab_place_endpoint, methods=["POST"]),
        Route("/tab/route", tab_route_endpoint, methods=["POST"]),
        Route("/tab/step", tab_step_endpoint, methods=["POST"]),
        Route("/tab/cycle", tab_cycle_endpoint, methods=["POST"]),
        Route("/tab/route-preview", tab_route_preview_endpoint, methods=["POST"]),
        Route("/tab/commit", tab_commit_endpoint, methods=["POST"]),
        Route("/tab/duplicate", tab_duplicate_endpoint, methods=["POST"]),
        Route("/tab/smart", tab_smart_endpoint, methods=["POST"]),
        Route("/tab/cancel", tab_cancel_endpoint, methods=["POST"]),
    ],
)


if __name__ == "__main__":
    atexit.register(_cleanup_session_token_file)
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
