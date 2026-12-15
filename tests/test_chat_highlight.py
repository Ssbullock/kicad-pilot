"""Tests for Upgrade #7: Clickable Refdes / Nets / Coordinates in Chat -> Live Pan & Highlight in KiCad."""

from __future__ import annotations

import http.client
import json
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import uvicorn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import server  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers: loopback HTTP client + lightweight fake KiCad IPC board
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


def _nm(mm: float) -> int:
    return int(round(mm * 1_000_000))


def _make_fp(ref: str, x_mm: float, y_mm: float, pad_nets: list[str] | None = None):
    pads = [
        SimpleNamespace(number=str(i + 1), net=SimpleNamespace(name=n))
        for i, n in enumerate(pad_nets or [])
    ]
    return SimpleNamespace(
        reference_field=SimpleNamespace(text=SimpleNamespace(value=ref)),
        value_field=SimpleNamespace(text=SimpleNamespace(value="VAL")),
        position=SimpleNamespace(x=_nm(x_mm), y=_nm(y_mm)),
        definition=SimpleNamespace(pads=pads),
    )


def _make_track(net: str, x1: float, y1: float, x2: float, y2: float):
    return SimpleNamespace(
        net=SimpleNamespace(name=net),
        start=SimpleNamespace(x=_nm(x1), y=_nm(y1)),
        end=SimpleNamespace(x=_nm(x2), y=_nm(y2)),
    )


def _make_via(net: str, x: float, y: float):
    return SimpleNamespace(
        net=SimpleNamespace(name=net),
        position=SimpleNamespace(x=_nm(x), y=_nm(y)),
    )


class _FakeKicadClient:
    def __init__(self, fail_actions: bool = False):
        self.fail_actions = fail_actions
        self.actions: list[str] = []

    def send(self, cmd, _resp_cls):
        act = getattr(cmd, "action", "")
        self.actions.append(act)
        if self.fail_actions:
            raise RuntimeError("RunAction unsupported")
        return SimpleNamespace(status=1)


class _FakeBoard:
    def __init__(self, fail_actions: bool = False):
        self._kicad = _FakeKicadClient(fail_actions=fail_actions)
        self._fps = [
            _make_fp("U2", 185.2, 120.4, pad_nets=["+3.3V", "GND"]),
            _make_fp("U9", 182.0, 114.0, pad_nets=["GND", "{slash}USBD+"]),
            _make_fp("R10", 100.0, 50.0, pad_nets=["+3.3V"]),
            _make_fp("C2", 106.0, 50.0, pad_nets=["+3.3V", "GND"]),
            _make_fp("R2", 20.0, 20.0, pad_nets=["+3.3V_ANA"]),
        ]
        self._nets = [
            SimpleNamespace(name=""),
            SimpleNamespace(name="+3.3V"),
            SimpleNamespace(name="+3.3V_ANA"),
            SimpleNamespace(name="GND"),
            SimpleNamespace(name="{slash}USBD+"),
        ]
        self._tracks = [
            _make_track("+3.3V", 100.0, 50.0, 110.0, 50.0),
            _make_track("+3.3V", 110.0, 50.0, 120.0, 50.0),
            _make_track("+3.3V_ANA", 20.0, 20.0, 25.0, 20.0),
            _make_track("{slash}USBD+", 180.0, 114.0, 184.0, 114.0),
        ]
        self._vias = [
            _make_via("+3.3V", 110.0, 50.0),
            _make_via("{slash}USBD+", 183.0, 114.0),
        ]
        self.selected: list[object] = []
        self.clear_count = 0

    def get_footprints(self):
        return list(self._fps)

    def get_nets(self):
        return list(self._nets)

    def get_tracks(self):
        return list(self._tracks)

    def get_vias(self):
        return list(self._vias)

    def clear_selection(self):
        self.clear_count += 1
        self.selected = []

    def add_to_selection(self, items):
        self.selected.extend(items)


@pytest.fixture()
def live_server():
    port = _free_port()
    orig_port = server.PORT
    server.PORT = port
    server._invalidate_board_entities_cache()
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
        server._invalidate_board_entities_cache()


# ---------------------------------------------------------------------------
# 1. Security middleware tests on /board/entities and /highlight
# ---------------------------------------------------------------------------

def test_entities_and_highlight_security_auth_and_origin(live_server) -> None:
    port, host_hdr, tok = live_server
    auth_get = {"Host": host_hdr, server.TOKEN_HEADER: tok}
    auth_post = {"Host": host_hdr, "Content-Type": "application/json", server.TOKEN_HEADER: tok}
    hl_body = json.dumps({"kind": "ref", "value": "U2"})

    # Missing token -> 401
    st, _, _ = _req(port, "GET", "/board/entities", {"Host": host_hdr})
    assert st == 401
    st, _, _ = _req(port, "POST", "/highlight", {"Host": host_hdr, "Content-Type": "application/json"}, hl_body)
    assert st == 401

    # Wrong token -> 401
    st, _, _ = _req(port, "GET", "/board/entities", {"Host": host_hdr, server.TOKEN_HEADER: "wrong-token"})
    assert st == 401
    st, _, _ = _req(
        port,
        "POST",
        "/highlight",
        {"Host": host_hdr, "Content-Type": "application/json", server.TOKEN_HEADER: "wrong-token"},
        hl_body,
    )
    assert st == 401

    # Bad Origin -> 403 (even with valid token)
    st, hdrs, _ = _req(port, "GET", "/board/entities", {**auth_get, "Origin": "https://evil.example"})
    assert st == 403
    assert "access-control-allow-origin" not in hdrs

    st, hdrs, _ = _req(port, "POST", "/highlight", {**auth_post, "Origin": "https://evil.example"}, hl_body)
    assert st == 403
    assert "access-control-allow-origin" not in hdrs

    # Non-JSON Content-Type on POST /highlight -> 415
    st, _, _ = _req(
        port,
        "POST",
        "/highlight",
        {"Host": host_hdr, "Content-Type": "text/plain", server.TOKEN_HEADER: tok},
        hl_body,
    )
    assert st == 415


# ---------------------------------------------------------------------------
# 2. GET /board/entities behavior + 10s TTL caching + disconnected fallback
# ---------------------------------------------------------------------------

def test_board_entities_connected_cached_and_disconnected(live_server) -> None:
    port, host_hdr, tok = live_server
    auth_get = {"Host": host_hdr, server.TOKEN_HEADER: tok}
    fake_board = _FakeBoard()
    connect_calls = 0

    def _fake_connect():
        nonlocal connect_calls
        connect_calls += 1
        return (None, fake_board)

    with mock.patch.object(server, "connect", side_effect=_fake_connect):
        st, _, raw = _req(port, "GET", "/board/entities", auth_get)
        assert st == 200
        data = json.loads(raw)
        assert data["connected"] is True
        assert data["refs"] == ["C2", "R2", "R10", "U2", "U9"]
        assert data["nets"] == ["+3.3V", "+3.3V_ANA", "GND", "{slash}USBD+"]
        assert connect_calls == 1

        # Second call within 10s TTL must hit cache (zero extra IPC calls)
        st2, _, raw2 = _req(port, "GET", "/board/entities", auth_get)
        assert st2 == 200
        assert json.loads(raw2) == data
        assert connect_calls == 1

    # Disconnected KiCad -> graceful connected=False (no 500)
    server._invalidate_board_entities_cache()
    with mock.patch.object(server, "connect", side_effect=RuntimeError("No KiCad IPC socket")):
        st3, _, raw3 = _req(port, "GET", "/board/entities", auth_get)
        assert st3 == 200
        assert json.loads(raw3) == {"connected": False, "refs": [], "nets": []}


# ---------------------------------------------------------------------------
# 3. POST /highlight: ref, net, coord, invalid kind/value, disconnected KiCad
# ---------------------------------------------------------------------------

def test_highlight_ref_net_coord_and_errors(live_server) -> None:
    port, host_hdr, tok = live_server
    auth_post = {"Host": host_hdr, "Content-Type": "application/json", server.TOKEN_HEADER: tok}
    fake_board = _FakeBoard()

    with mock.patch.object(server, "connect", return_value=(None, fake_board)):
        # kind="ref" (found)
        st, _, raw = _req(port, "POST", "/highlight", auth_post, json.dumps({"kind": "ref", "value": "U2"}))
        assert st == 200
        res = json.loads(raw)
        assert res["ok"] is True
        assert res["kind"] == "ref"
        assert res["value"] == "U2"
        assert res["selected"] == 1
        assert res["pos_mm"] == [185.2, 120.4]
        assert "U2" in res["message"]
        assert len(fake_board.selected) == 1
        assert "common.Control.zoomFitSelection" in fake_board._kicad.actions
        assert "common.Control.zoomOutCenter" in fake_board._kicad.actions

        # kind="ref" (not found)
        st, _, raw = _req(port, "POST", "/highlight", auth_post, json.dumps({"kind": "ref", "value": "U999"}))
        assert st == 200
        res = json.loads(raw)
        assert res["ok"] is True and res["selected"] == 0 and res["pos_mm"] is None

        # kind="net" (exact match: +3.3V must NOT select +3.3V_ANA)
        st, _, raw = _req(port, "POST", "/highlight", auth_post, json.dumps({"kind": "net", "value": "+3.3V"}))
        assert st == 200
        res = json.loads(raw)
        assert res["ok"] is True
        assert res["kind"] == "net"
        assert res["value"] == "+3.3V"
        assert res["selected"] == 3
        assert res["tracks"] == 2 and res["vias"] == 1
        assert "2 tracks" in res["message"] and "1 via" in res["message"]
        assert len(fake_board.selected) == 3

        # kind="net" with normalized slash name "/USBD+" -> resolves to "{slash}USBD+"
        st, _, raw = _req(port, "POST", "/highlight", auth_post, json.dumps({"kind": "net", "value": "/USBD+"}))
        assert st == 200
        res = json.loads(raw)
        assert res["ok"] is True and res["selected"] == 2 and res["tracks"] == 1 and res["vias"] == 1

        # kind="net" pour-only / pad fallback ("GND")
        st, _, raw = _req(port, "POST", "/highlight", auth_post, json.dumps({"kind": "net", "value": "GND"}))
        assert st == 200
        res = json.loads(raw)
        assert res["ok"] is True and res["selected"] == 3 and res["tracks"] == 0 and res["vias"] == 0

        # kind="coord" list form within 3.5mm of U9 + tracks/via
        st, _, raw = _req(port, "POST", "/highlight", auth_post, json.dumps({"kind": "coord", "value": [182.4, 114.2]}))
        assert st == 200
        res = json.loads(raw)
        assert res["ok"] is True
        assert res["kind"] == "coord"
        assert res["value"] == [182.4, 114.2]
        assert res["nearest_ref"] == "U9"
        assert res["selected"] >= 2
        assert "U9" in res["message"]

        # kind="coord" string form + 8.0mm fallback (6.0mm away from R10 at (100,50), 0mm from C2 at (106,50) -> test (94.0, 50.0) which is 6.0mm from R10)
        st, _, raw = _req(port, "POST", "/highlight", auth_post, json.dumps({"kind": "coord", "value": "94.0, 50.0"}))
        assert st == 200
        res = json.loads(raw)
        assert res["ok"] is True
        assert res["nearest_ref"] == "R10"
        assert res["selected"] == 1

        # kind="coord" far away from everything
        st, _, raw = _req(port, "POST", "/highlight", auth_post, json.dumps({"kind": "coord", "value": [400.0, 400.0]}))
        assert st == 200
        res = json.loads(raw)
        assert res["ok"] is True and res["nearest_ref"] is None and res["selected"] == 0

        # Legacy Review Changes payload still works
        st, _, raw = _req(port, "POST", "/highlight", auth_post, json.dumps({"refs": ["U2"], "nets": [], "pins": []}))
        assert st == 200
        assert json.loads(raw)["ok"] is True

    # RunAction error is swallowed cleanly (zoom failure must not break selection!)
    failing_action_board = _FakeBoard(fail_actions=True)
    with mock.patch.object(server, "connect", return_value=(None, failing_action_board)):
        st, _, raw = _req(port, "POST", "/highlight", auth_post, json.dumps({"kind": "ref", "value": "U2"}))
        assert st == 200
        res = json.loads(raw)
        assert res["ok"] is True and res["selected"] == 1

    # Invalid kind / payload -> HTTP 400
    for bad_payload in (
        {"kind": "polygon", "value": "P1"},
        {"kind": "ref", "value": ""},
        {"kind": "net", "value": "   "},
        {"kind": "coord", "value": "not-a-coord"},
        {"kind": "coord", "value": [1.0]},
        {"value": "U2"},
    ):
        st, _, raw = _req(port, "POST", "/highlight", auth_post, json.dumps(bad_payload))
        assert st == 400, f"Expected 400 for {bad_payload}, got {st}: {raw}"
        assert json.loads(raw)["ok"] is False

    # Disconnected KiCad -> HTTP 200 with ok=False (clean UI toast, no 500 crash)
    with mock.patch.object(server, "connect", side_effect=RuntimeError("KiCad not open")):
        st, _, raw = _req(port, "POST", "/highlight", auth_post, json.dumps({"kind": "ref", "value": "U2"}))
        assert st == 200
        res = json.loads(raw)
        assert res["ok"] is False
        assert "not connected" in res["error"].lower()


# ---------------------------------------------------------------------------
# 4. Frontend JS syntax (`node --check`) & `linkifyBoardEntities` unit tests
# ---------------------------------------------------------------------------

def _extract_ui_scripts() -> list[str]:
    html = (ROOT / "ui.html").read_text(encoding="utf-8")
    scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, re.S)
    assert scripts, "ui.html must contain at least one <script> block"
    return scripts


def test_ui_html_js_syntax_valid() -> None:
    scripts = _extract_ui_scripts()
    for idx, src in enumerate(scripts):
        with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
            tf.write(src)
            tmp_path = Path(tf.name)
        try:
            proc = subprocess.run(["node", "--check", str(tmp_path)], capture_output=True, text=True)
            assert proc.returncode == 0, f"ui.html <script> #{idx} failed node --check:\n{proc.stderr}"
        finally:
            tmp_path.unlink(missing_ok=True)


def test_linkify_board_entities_in_node() -> None:
    ui_script = _extract_ui_scripts()[-1]
    # Extract `esc` and the board-entity linkify block cleanly using a tiny Node VM harness
    start_marker = "function esc(s) {"
    end_marker = "window.linkifyBoardEntities = linkifyBoardEntities;"
    s_idx = ui_script.index(start_marker)
    e_idx = ui_script.index(end_marker) + len(end_marker)
    snippet = ui_script[s_idx:e_idx]

    harness = f"""
const assert = require('assert');
const window = {{}};
{snippet}

const entities = {{
  refs: new Set(['U2', 'R14', 'C10', 'H1']),
  nets: new Set(['+3.3V', 'USBD+', 'I2C_SDA', 'GND', '{{slash}}USB_DP']),
}};

// 1. Known refs + inline code nets + coordinates linkified properly
const html1 = '<p>Move U2 and <strong>R14</strong> near (182.4, 114.2 mm) on <code>+3.3V</code> and <code>/USB_DP</code>, ignoring H2 and (1, 2).</p>';
const out1 = linkifyBoardEntities(html1, entities);
assert(out1.includes('class="kp-entity-chip kp-entity-ref" data-kind="ref" data-value="U2"'), 'U2 should be a ref chip: ' + out1);
assert(out1.includes('<strong><button type="button" class="kp-entity-chip kp-entity-ref" data-kind="ref" data-value="R14"'), 'R14 inside <strong> should be linkified: ' + out1);
assert(out1.includes('class="kp-entity-chip kp-entity-coord" data-kind="coord" data-value="182.4,114.2"'), 'coord should be linkified: ' + out1);
assert(out1.includes('class="kp-entity-chip kp-entity-net" data-kind="net" data-value="+3.3V"'), '+3.3V net should be linkified: ' + out1);
assert(out1.includes('class="kp-entity-chip kp-entity-net" data-kind="net" data-value="{{slash}}USB_DP"'), '/USB_DP should map to canonical net: ' + out1);
assert(!out1.includes('data-value="H2"'), 'Unknown H2 must NOT be linkified when refs are known: ' + out1);
assert(out1.includes('ignoring H2 and (1, 2).</p>'), 'Plain integer pair (1, 2) must NOT be linkified: ' + out1);

// 2. Known H1 IS linkified when explicitly in refs; unknown code spans are preserved
const html2 = '<p>Mounting hole H1 connects to <code>GND</code>, call <code>autoroute_nets</code> and check <code>U2</code>.</p>';
const out2 = linkifyBoardEntities(html2, entities);
assert(out2.includes('data-kind="ref" data-value="H1"'), 'Known H1 should be linkified: ' + out2);
assert(out2.includes('data-kind="net" data-value="GND"'), 'GND net should be linkified: ' + out2);
assert(out2.includes('<code>autoroute_nets</code>'), 'Unknown inline code must stay untouched: ' + out2);
assert(out2.includes('data-kind="ref" data-value="U2"'), 'Inline code known ref U2 should be linkified: ' + out2);

// 3. Fallback mode (empty refs): safe refdes matched, H1/H2/ESP32-S3/STM32F4 NOT matched
const html3 = '<p>Place U2, SW1, TP4 and FB2 on ESP32-S3 / STM32F4 under H1 and H2 at (182.4mm, 114.2mm) or (2000.5, 10.0).</p>';
const out3 = linkifyBoardEntities(html3, {{ refs: new Set(), nets: new Set() }});
for (const ref of ['U2', 'SW1', 'TP4', 'FB2']) {{
  assert(out3.includes(`data-kind="ref" data-value="${{ref}}"`), `Fallback ref ${{ref}} missing: ` + out3);
}}
for (const bad of ['H1', 'H2', 'S3', 'F4']) {{
  assert(!out3.includes(`data-value="${{bad}}"`), `False positive ${{bad}} should NOT match: ` + out3);
}}
assert(out3.includes('data-kind="coord" data-value="182.4,114.2"'), 'mm-unit coord should match: ' + out3);
assert(!out3.includes('data-value="2000.5,10"'), 'Out-of-range coord must NOT match: ' + out3);

// 4. NEVER corrupt <pre>, <a>, or HTML tag attributes!
const html4 = '<div class="U2" data-pos="(182.4, 114.2)"><pre><code>Move U2 to (182.4, 114.2) on +3.3V</code></pre><a href="https://ex.com/U2">See U2 at (182.4, 114.2)</a><span>Check U2</span></div>';
const out4 = linkifyBoardEntities(html4, entities);
assert(out4.startsWith('<div class="U2" data-pos="(182.4, 114.2)">'), 'Tag attributes corrupted: ' + out4);
assert(out4.includes('<pre><code>Move U2 to (182.4, 114.2) on +3.3V</code></pre>'), '<pre> block corrupted: ' + out4);
assert(out4.includes('<a href="https://ex.com/U2">See U2 at (182.4, 114.2)</a>'), '<a> block corrupted: ' + out4);
assert(out4.includes('<span>Check <button type="button" class="kp-entity-chip kp-entity-ref" data-kind="ref" data-value="U2"'), 'Text outside pre/a should still linkify: ' + out4);

// 5. Idempotency: running twice does not double-wrap existing <button> chips
const out1Again = linkifyBoardEntities(out1, entities);
assert.strictEqual(out1Again, out1, 'linkifyBoardEntities must be idempotent');

console.log('ALL_NODE_LINKIFY_TESTS_PASSED');
"""

    proc = subprocess.run(["node", "-e", harness], capture_output=True, text=True)
    assert proc.returncode == 0, f"Node linkify test failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert "ALL_NODE_LINKIFY_TESTS_PASSED" in proc.stdout
