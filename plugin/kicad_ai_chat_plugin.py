"""Native Docked AI Chat Panel for BOTH KiCad 9/10 PCB Editor AND Schematic Editor.

- Embeds a native WebView (`wx.html2.WebView`) inside KiCad's `wxAuiManager`
- Auto-docks into the Schematic Editor (`Eeschema`) too when opened in the same KiCad session,
  sharing the exact same live conversation & cross-probing between Schematic and PCB!
- Crash-safe timer & window teardown (uses ownerless `wx.Timer` subclasses + `EVT_WINDOW_DESTROY`
  + `EVT_CLOSE` guards so closing / discarding changes in KiCad NEVER dereferences freed C++ frames)
- Detects PCB Editor close with Discard Changes vs Save (comparing `.kicad_pcb` disk mtime) and
  notifies the AI Chat backend so discarded changes are automatically marked rejected in chat.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request

import pcbnew
import wx
import wx.aui

try:
    import wx.html2 as _wx_html2
    _HAS_WEBVIEW = True
except ImportError:
    _wx_html2 = None
    _HAS_WEBVIEW = False

SERVER_URL = os.environ.get("KICAD_PILOT_URL", "http://127.0.0.1:8765")
SERVER_LOG_PATH = os.path.join(os.path.expanduser("~"), ".kicad-pilot", "server.log")
PCB_PANE_NAME = "KiCadAIChatPane"
SCH_PANE_NAME = "KiCadAIChatSchPane"
GHOST_TAB_ENABLED = os.environ.get("KICAD_PILOT_GHOST_TAB", "1").strip().lower() not in ("0", "false", "no")

_MISSING_WEBVIEW_MSG = (
    "KiCad's Python environment is missing wx.html2 (WebView), which is required for the docked AI Chat panel.\n\n"
    "On Debian / Ubuntu, install it with:\n"
    "  sudo apt install python3-wxgtk-webview4.0\n\n"
    "On Fedora:\n"
    "  sudo dnf install python3-wxpython4-webview\n\n"
    "Then restart KiCad."
)


def _resolve_install_dir() -> str:
    """Locate the KiCad Pilot installation directory across macOS, Linux, Windows, and KiCad PCM."""
    env_dir = os.environ.get("KICAD_PILOT_DIR", "").strip()
    if env_dir and os.path.isfile(os.path.join(os.path.expanduser(env_dir), "server.py")):
        return os.path.expanduser(env_dir)

    here = os.path.dirname(os.path.abspath(__file__))
    # PCM package bundles server.py inside sibling `backend/` directory — prefer it when present!
    pcm_backend = os.path.join(here, "backend")
    if os.path.isfile(os.path.join(pcm_backend, "server.py")):
        return pcm_backend

    cfg_path = os.path.join(os.path.expanduser("~"), ".kicad-pilot", "config.json")
    if os.path.isfile(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8") as fh:
                cfg = json.load(fh)
            idir = os.path.expanduser(str(cfg.get("install_dir") or ""))
            if idir and os.path.isfile(os.path.join(idir, "server.py")):
                return idir
        except Exception:
            pass

    for cand in (
        os.path.dirname(here),
        os.path.join(os.path.expanduser("~"), "kicad-pilot"),
        os.path.join(os.path.expanduser("~"), ".kicad-pilot"),
    ):
        if os.path.isfile(os.path.join(cand, "server.py")):
            return cand
    return os.path.dirname(here)


def _is_pcm_install(install_dir: str) -> bool:
    parts = os.path.normpath(install_dir).split(os.sep)
    return os.path.basename(install_dir) == "backend" or "3rdparty" in parts


def _resolve_data_dir(install_dir: str) -> str:
    env_data = os.environ.get("KICAD_PILOT_DATA_DIR", "").strip()
    if env_data:
        return os.path.expanduser(env_data)
    if _is_pcm_install(install_dir):
        return os.path.join(os.path.expanduser("~"), ".kicad-pilot")
    return install_dir


def _pcm_venv_dir() -> str:
    return os.path.join(os.path.expanduser("~"), ".kicad-pilot", ".venv")


def _venv_python_in(venv_dir: str) -> str:
    if sys.platform.startswith("win"):
        return os.path.join(venv_dir, "Scripts", "python.exe")
    return os.path.join(venv_dir, "bin", "python")


def _resolve_venv_python(install_dir: str) -> str:
    if _is_pcm_install(install_dir):
        pcm_py = _venv_python_in(_pcm_venv_dir())
        if os.path.isfile(pcm_py):
            return pcm_py
    cfg_path = os.path.join(os.path.expanduser("~"), ".kicad-pilot", "config.json")
    if os.path.isfile(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8") as fh:
                py = os.path.expanduser(str(json.load(fh).get("python") or ""))
            if py and os.path.isfile(py):
                return py
        except Exception:
            pass
    cand = _venv_python_in(os.path.join(install_dir, ".venv"))
    if os.path.isfile(cand):
        return cand
    pcm_py = _venv_python_in(_pcm_venv_dir())
    if os.path.isfile(pcm_py):
        return pcm_py
    return sys.executable


def _find_host_python_for_venv() -> list[str]:
    """Find a Python 3.9+ interpreter suitable for creating `~/.kicad-pilot/.venv`."""
    if sys.platform.startswith("win"):
        for cand in (shutil.which("python"), shutil.which("python3")):
            if cand and os.path.isfile(cand):
                return [cand]
        py_launcher = shutil.which("py")
        if py_launcher:
            return [py_launcher, "-3"]
        return [sys.executable]
    for cand in (
        shutil.which("python3"),
        "/opt/homebrew/bin/python3",
        "/usr/local/bin/python3",
        "/usr/bin/python3",
        sys.executable,
    ):
        if cand and os.path.isfile(cand):
            return [cand]
    return [sys.executable]


def _krt_abi3_wheel_url(install_dir: str) -> str | None:
    """Resolve the matching prebuilt cp39-abi3 `kicad-grid-router` wheel URL from router.lock."""
    lock_path = os.path.join(install_dir, "router.lock")
    if not os.path.isfile(lock_path):
        return None
    lock: dict[str, str] = {}
    try:
        with open(lock_path, "r", encoding="utf-8") as fh:
            for line in fh:
                m = re.match(r"^\s*(KRT_[A-Z_]+)\s*=\s*(.+?)\s*$", line)
                if m:
                    lock[m.group(1)] = m.group(2)
    except Exception:
        return None
    tag = lock.get("KRT_TAG", "").strip()
    if not tag:
        return None
    ver = tag.lstrip("v")
    repo_url = lock.get("KRT_REPO", "https://github.com/Ssbullock/KiCadRoutingTools.git").strip()
    m_repo = re.search(r"github\.com[:/]([^/]+/[^/.]+)", repo_url)
    gh_repo = m_repo.group(1) if m_repo else "Ssbullock/KiCadRoutingTools"

    mach = platform.machine().lower()
    if sys.platform.startswith("win"):
        plat_tag = "win_amd64"
    elif sys.platform == "darwin":
        plat_tag = "macosx_11_0_arm64" if mach in ("arm64", "aarch64") else "macosx_10_12_x86_64"
    else:
        plat_tag = "manylinux_2_28_x86_64" if mach in ("x86_64", "amd64") else ""
    if not plat_tag:
        return None
    wheel_name = f"kicad_grid_router-{ver}-cp39-abi3-{plat_tag}.whl"
    return f"https://github.com/{gh_repo}/releases/download/{tag}/{wheel_name}"


def _bootstrap_stamp_for(install_dir: str) -> str:
    h = hashlib.sha256()
    for fname in ("requirements.txt", "router.lock"):
        fpath = os.path.join(install_dir, fname)
        if os.path.isfile(fpath):
            try:
                with open(fpath, "rb") as fh:
                    h.update(fh.read())
            except Exception:
                pass
    return h.hexdigest()


def _bootstrap_pcm_venv_if_needed(install_dir: str) -> str | None:
    """First-launch / post-upgrade auto-setup for PCM installs (creates ~/.kicad-pilot/.venv)."""
    if not _is_pcm_install(install_dir):
        return None
    venv_dir = _pcm_venv_dir()
    venv_py = _venv_python_in(venv_dir)
    stamp_path = os.path.join(os.path.expanduser("~"), ".kicad-pilot", ".bootstrap_stamp")
    want_stamp = _bootstrap_stamp_for(install_dir)
    if os.path.isfile(venv_py) and os.path.isfile(stamp_path):
        try:
            with open(stamp_path, "r", encoding="utf-8") as fh:
                if fh.read().strip() == want_stamp:
                    return venv_py
        except Exception:
            pass

    kwargs: dict = {}
    if sys.platform.startswith("win"):
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    env = _build_server_env()
    os.makedirs(os.path.dirname(stamp_path), exist_ok=True)
    log_fh = None
    try:
        log_fh = open(SERVER_LOG_PATH, "a", encoding="utf-8")
        log_fh.write(f"\n--- KiCad Pilot PCM bootstrap ({time.strftime('%Y-%m-%d %H:%M:%S')}) ---\n")
        log_fh.flush()
        if not os.path.isfile(venv_py):
            host_py = _find_host_python_for_venv()
            subprocess.run(
                [*host_py, "-m", "venv", venv_dir],
                check=True,
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                timeout=120,
                **kwargs,
            )
        req_file = os.path.join(install_dir, "requirements.txt")
        if os.path.isfile(req_file):
            subprocess.run(
                [venv_py, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "-r", req_file],
                check=True,
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                timeout=300,
                **kwargs,
            )
        wheel_url = _krt_abi3_wheel_url(install_dir)
        if wheel_url:
            subprocess.run(
                [venv_py, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", wheel_url],
                check=False,
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                timeout=180,
                **kwargs,
            )
        with open(stamp_path, "w", encoding="utf-8") as fh:
            fh.write(want_stamp)
        return venv_py if os.path.isfile(venv_py) else None
    except Exception:
        return venv_py if os.path.isfile(venv_py) else None
    finally:
        if log_fh is not None:
            try:
                log_fh.close()
            except Exception:
                pass


INSTALL_DIR = _resolve_install_dir()
DATA_DIR = _resolve_data_dir(INSTALL_DIR)
VENV_PYTHON = _resolve_venv_python(INSTALL_DIR)
SERVER_SCRIPT = os.path.join(INSTALL_DIR, "server.py")

# Schematic write guard bridge (see tools/sch_guard.py): publish whether the Schematic Editor has
# unsaved edits so agent tools refuse to write `.kicad_sch` underneath it, and reload it after writes.
EDITOR_STATE_DIRNAME = ".editor_state"  # one <pid>.json per KiCad process
SCH_RELOAD_REQUEST_NAME = ".sch_reload_request.json"
AUTO_RELOAD_SCH = os.environ.get("KICAD_PILOT_AUTO_RELOAD_SCH", "1").strip() not in ("0", "false", "no")


def _editor_state_path() -> str:
    return os.path.join(DATA_DIR, EDITOR_STATE_DIRNAME, f"{os.getpid()}.json")


def _remove_editor_state() -> None:
    try:
        os.remove(_editor_state_path())
    except Exception:
        pass


def _write_json_atomic(path: str, data: dict) -> None:
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
    except Exception:
        pass
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh)
        os.replace(tmp, path)
    except Exception:
        try:
            os.remove(tmp)
        except Exception:
            pass


def _sch_frame_title(frame) -> str:
    try:
        return str(frame.GetTitle() or "")
    except Exception:
        return ""


def _is_sch_title_dirty(title: str) -> bool:
    """KiCad prefixes the editor window title with '*' while the document has unsaved changes."""
    return title.lstrip().startswith("*")


def _read_reload_request() -> tuple[str, list]:
    """(request id, paths) of the latest reload request written by tools/sch_guard.py."""
    try:
        with open(os.path.join(DATA_DIR, SCH_RELOAD_REQUEST_NAME), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        rid = str(data.get("id") or data.get("at") or "")
        return rid, [str(p) for p in (data.get("paths") or [])]
    except Exception:
        return "", []


def _ui_is_busy() -> bool:
    """True while a modal dialog is up or a mouse button is held (drag/move in progress)."""
    try:
        for win in wx.GetTopLevelWindows():
            if isinstance(win, wx.Dialog) and win.IsShown() and win.IsModal():
                return True
    except Exception:
        pass
    try:
        ms = wx.GetMouseState()
        if ms.LeftIsDown() or ms.RightIsDown() or ms.MiddleIsDown():
            return True
    except Exception:
        pass
    return False


def _paths_in_project(paths: list, project_dir: str | None) -> bool:
    if not project_dir:
        return True
    root = os.path.normcase(os.path.abspath(project_dir))
    for p in paths:
        ap = os.path.normcase(os.path.abspath(p))
        if ap == root or ap.startswith(root + os.sep):
            return True
    return False

_server_proc = None
_sch_watcher_timer = None
_active_timers = set()
_app_exiting = False


def _is_wx_alive(win) -> bool:
    """Return True iff a wxPython wrapper still points to a live, non-deleting C++ window."""
    if win is None:
        return False
    try:
        if not bool(win):
            return False
        if hasattr(win, "IsBeingDeleted") and win.IsBeingDeleted():
            return False
        return True
    except Exception:
        return False


def _stat_mtime_ns(path: str | None) -> int:
    if not path:
        return 0
    try:
        return int(os.stat(path).st_mtime_ns)
    except Exception:
        return 0


TOKEN_HEADER = "X-KiCad-Pilot-Token"


def _read_session_token() -> str:
    """Read the per-launch 0600 session token written by server.py."""
    env_tok = os.environ.get("KICAD_PILOT_TOKEN", "").strip()
    if env_tok:
        return env_tok
    candidates = [
        os.path.join(os.path.expanduser("~"), ".kicad-pilot", ".session_token"),
        os.path.join(INSTALL_DIR, ".session_token"),
    ]
    for p in candidates:
        try:
            if os.path.isfile(p):
                with open(p, "r", encoding="utf-8") as fh:
                    tok = fh.read().strip()
                if tok:
                    return tok
        except Exception:
            pass
    return ""


def _post_json(endpoint: str, payload: dict, timeout: float = 0.45, blocking: bool = False) -> None:
    def _send():
        try:
            body = json.dumps(payload).encode("utf-8")
            headers = {"Content-Type": "application/json"}
            tok = _read_session_token()
            if tok:
                headers[TOKEN_HEADER] = tok
            req = urllib.request.Request(
                f"{SERVER_URL}{endpoint}",
                data=body,
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                resp.read()
        except Exception:
            pass

    if blocking:
        _send()
    else:
        threading.Thread(target=_send, daemon=True).start()


def _post_json_response(endpoint: str, payload: dict, timeout: float = 2.0) -> dict | None:
    """Synchronous JSON POST returning parsed dict (ALWAYS call from a background thread)."""
    try:
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        tok = _read_session_token()
        if tok:
            headers[TOKEN_HEADER] = tok
        req = urllib.request.Request(
            f"{SERVER_URL}{endpoint}",
            data=body,
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw) if raw.strip() else {}
            return data if isinstance(data, dict) else {}
    except Exception:
        return None


def _get_live_selected_refs() -> list[str]:
    """Read currently selected footprint refs from live KiCad PCB without raising."""
    refs: set[str] = set()
    try:
        board = _safe_get_board()
        if board is None:
            return []
        for fp in board.GetFootprints():
            fref = fp.GetReference() or ""
            if not fref:
                continue
            if fp.IsSelected():
                refs.add(fref)
                continue
            for pad in fp.Pads():
                if pad.IsSelected():
                    refs.add(fref)
                    break
    except Exception:
        pass
    return sorted(refs)


class _SafeCallbackTimer(wx.Timer):
    """Ownerless wx.Timer subclass that NEVER sends events to a C++ wxEvtHandler pointer.

    In wxWidgets/wxPython, `wx.Timer(frame)` stores a raw C++ `m_owner` pointer. If `frame`
    (e.g. `PcbFrame` or a child `wx.Panel`) is destroyed on close/discard before Python stops
    the timer, macOS CoreFoundation fires `sipwxTimer::Notify -> wxEvtHandler::SafelyProcessEvent`
    on freed memory (SIGSEGV). Subclassing `wx.Timer` with no owner (`m_owner == nullptr`) and
    explicitly stopping on destroy eliminates that use-after-free completely.
    """

    def __init__(self, callback) -> None:
        super().__init__()
        self._callback = callback
        self._stopped = False
        _active_timers.add(self)

    def stop_safely(self) -> None:
        self._stopped = True
        self._callback = None
        _active_timers.discard(self)
        try:
            if self.IsRunning():
                self.Stop()
        except Exception:
            pass

    def Notify(self) -> None:
        if self._stopped or _app_exiting:
            self.stop_safely()
            return
        try:
            app = wx.GetApp()
            if app is None or not app.IsMainLoopRunning():
                self.stop_safely()
                return
        except Exception:
            self.stop_safely()
            return
        cb = self._callback
        if cb is None:
            self.stop_safely()
            return
        try:
            cb()
        except Exception:
            pass


def _stop_all_timers() -> None:
    global _app_exiting, _sch_watcher_timer
    _app_exiting = True
    for t in list(_active_timers):
        try:
            t.stop_safely()
        except Exception:
            pass
    _active_timers.clear()
    _sch_watcher_timer = None


atexit.register(_stop_all_timers)
atexit.register(_remove_editor_state)


_CODE_WATCH_FILES = (
    "server.py",
    "ui.html",
    "agent_runner.py",
    os.path.join("tools", "ghost_tab.py"),
    os.path.join("tools", "smart_tab.py"),
    os.path.join("tools", "style_profile.py"),
)


def _local_code_mtime_ns(install_dir: str) -> int:
    latest = 0
    for rel in _CODE_WATCH_FILES:
        mt = _stat_mtime_ns(os.path.join(install_dir, rel))
        if mt > latest:
            latest = mt
    return latest


def _server_health_info() -> tuple[bool, int]:
    """Return `(is_up, running_code_mtime_ns)` from `GET /health`."""
    try:
        with urllib.request.urlopen(f"{SERVER_URL}/health", timeout=0.8) as resp:
            if resp.status != 200:
                return False, 0
            hdr = resp.headers.get("X-KiCad-Pilot-Code-Mtime") or "0"
            try:
                return True, int(hdr.strip())
            except ValueError:
                return True, 0
    except Exception:
        return False, 0


def _is_server_up() -> bool:
    up, _ = _server_health_info()
    return up


_STRIPPED_ENV_KEYS = ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "__PYVENV_LAUNCHER__")


def _build_server_env(base_env: dict | None = None) -> dict:
    """Strip KiCad's inherited Python paths so the plugin's .venv resolves its own site-packages."""
    src = os.environ if base_env is None else base_env
    env = {k: v for k, v in src.items() if k not in _STRIPPED_ENV_KEYS}
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _ensure_server_running() -> bool:
    global _server_proc, INSTALL_DIR, DATA_DIR, VENV_PYTHON, SERVER_SCRIPT
    INSTALL_DIR = _resolve_install_dir()
    up, running_mtime = _server_health_info()
    if up:
        local_mtime = _local_code_mtime_ns(INSTALL_DIR)
        if not local_mtime or running_mtime >= local_mtime:
            return True
        # Running server is older than local code on disk -> request clean authenticated restart!
        _post_json_response("/admin/shutdown", {}, timeout=1.0)
        restarted_down = False
        for _ in range(12):
            time.sleep(0.15)
            if not _is_server_up():
                restarted_down = True
                break
        if not restarted_down:
            if _server_proc is not None and _server_proc.poll() is None:
                try:
                    _server_proc.terminate()
                    _server_proc.wait(timeout=2.0)
                except Exception:
                    pass
                if _is_server_up():
                    return True
            else:
                return True
    DATA_DIR = _resolve_data_dir(INSTALL_DIR)
    boot_py = _bootstrap_pcm_venv_if_needed(INSTALL_DIR)
    VENV_PYTHON = boot_py or _resolve_venv_python(INSTALL_DIR)
    SERVER_SCRIPT = os.path.join(INSTALL_DIR, "server.py")
    if not os.path.isfile(SERVER_SCRIPT):
        return False
    kwargs = {}
    if sys.platform.startswith("win"):
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    log_fh = None
    try:
        os.makedirs(os.path.dirname(SERVER_LOG_PATH), exist_ok=True)
        log_fh = open(SERVER_LOG_PATH, "a", encoding="utf-8")
        log_fh.write(f"\n--- KiCad Pilot server start ({time.strftime('%Y-%m-%d %H:%M:%S')}) ---\n")
        log_fh.flush()
    except Exception:
        log_fh = None
    try:
        _server_proc = subprocess.Popen(
            [VENV_PYTHON, SERVER_SCRIPT],
            cwd=INSTALL_DIR,
            env=_build_server_env(),
            stdout=log_fh if log_fh is not None else subprocess.DEVNULL,
            stderr=subprocess.STDOUT if log_fh is not None else subprocess.DEVNULL,
            **kwargs,
        )
    finally:
        if log_fh is not None:
            try:
                log_fh.close()
            except Exception:
                pass
    for _ in range(40):
        time.sleep(0.25)
        if _is_server_up():
            return True
    return False


def _is_dark_mode(win: wx.Window | None) -> bool:
    try:
        if wx.SystemSettings.GetAppearance().IsDark():
            return True
    except Exception:
        pass
    try:
        if _is_wx_alive(win):
            bg = win.GetBackgroundColour()
            return (0.299 * bg.Red() + 0.587 * bg.Green() + 0.114 * bg.Blue()) < 128
    except Exception:
        pass
    return True


def _find_frame_by_kind(kind: str):
    try:
        if kind == "pcb":
            frame = wx.FindWindowByName("PcbFrame")
            if _is_wx_alive(frame):
                return frame
            for win in wx.GetTopLevelWindows():
                if _is_wx_alive(win) and "PCB Editor" in (win.GetTitle() or ""):
                    return win
            return None
        # Schematic Editor frame in KiCad 9/10
        for name in ("SchematicFrame", "SchEditFrame"):
            frame = wx.FindWindowByName(name)
            if _is_wx_alive(frame):
                return frame
        for win in wx.GetTopLevelWindows():
            if _is_wx_alive(win) and "Schematic Editor" in (win.GetTitle() or ""):
                return win
    except Exception:
        pass
    return None


def _safe_get_board():
    """Return pcbnew.GetBoard() ONLY when PcbFrame is live and not being deleted."""
    pcb_frame = _find_frame_by_kind("pcb")
    if not _is_wx_alive(pcb_frame):
        return None
    try:
        return pcbnew.GetBoard()
    except Exception:
        return None


def _get_live_board_path() -> str | None:
    board = _safe_get_board()
    if board is None:
        return None
    try:
        fname = board.GetFileName() or ""
        return fname if fname else None
    except Exception:
        return None


def _create_webview(parent: wx.Window):
    """Create a wx.html2.WebView using Edge/WebView2 on Windows (avoiding legacy IE11)."""
    if sys.platform.startswith("win"):
        edge_backend = getattr(_wx_html2, "WebViewBackendEdge", None)
        if edge_backend is not None:
            try:
                if _wx_html2.WebView.IsBackendAvailable(edge_backend):
                    return _wx_html2.WebView.New(parent, backend=edge_backend)
            except Exception:
                pass
    return _wx_html2.WebView.New(parent)


_active_cmdk_dialog = None


class CmdKDialog(wx.Dialog):
    """Lightweight Cursor-style floating Cmd+K inline command bar centered near top of PCB Editor."""

    def __init__(self, parent: wx.Window | None, selected_refs: list[str] | None = None) -> None:
        style = wx.CAPTION | wx.CLOSE_BOX | wx.STAY_ON_TOP | wx.RESIZE_BORDER
        super().__init__(parent, title="KiCad Pilot — Cmd+K", style=style, size=(540, 148))
        self._closed = False
        self._running = False
        self._selected_refs = list(selected_refs) if selected_refs is not None else _get_live_selected_refs()
        self._change_ids: list[str] = []
        self._summary_buf: list[str] = []
        self._dark = _is_dark_mode(parent)

        bg = wx.Colour(27, 29, 34) if self._dark else wx.Colour(246, 248, 250)
        inp_bg = wx.Colour(17, 19, 23) if self._dark else wx.Colour(255, 255, 255)
        fg = wx.Colour(232, 234, 237) if self._dark else wx.Colour(31, 35, 40)
        muted = wx.Colour(154, 160, 166) if self._dark else wx.Colour(87, 96, 106)
        badge_bg = wx.Colour(38, 52, 74) if self._dark else wx.Colour(221, 234, 254)
        badge_fg = wx.Colour(147, 197, 253) if self._dark else wx.Colour(29, 78, 216)

        self.SetBackgroundColour(bg)
        root = wx.BoxSizer(wx.VERTICAL)

        hdr = wx.BoxSizer(wx.HORIZONTAL)
        title_lbl = wx.StaticText(self, label="⌘K Inline Edit")
        title_lbl.SetForegroundColour(fg)
        try:
            f = title_lbl.GetFont()
            f.MakeBold()
            title_lbl.SetFont(f)
        except Exception:
            pass
        hdr.Add(title_lbl, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)

        badge_text = self._format_selection_badge(self._selected_refs)
        self._badge = wx.StaticText(self, label=f" {badge_text} ")
        self._badge.SetBackgroundColour(badge_bg)
        self._badge.SetForegroundColour(badge_fg)
        hdr.Add(self._badge, 0, wx.ALIGN_CENTER_VERTICAL)
        hdr.AddStretchSpacer(1)
        root.Add(hdr, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 10)

        row = wx.BoxSizer(wx.HORIZONTAL)
        self._input = wx.TextCtrl(self, style=wx.TE_PROCESS_ENTER)
        self._input.SetBackgroundColour(inp_bg)
        self._input.SetForegroundColour(fg)
        try:
            self._input.SetHint("Ask KiCad Pilot to edit selection... (Enter to run, Esc to close)")
        except Exception:
            pass
        row.Add(self._input, 1, wx.EXPAND | wx.RIGHT, 6)

        self._run_btn = wx.Button(self, label="Run", size=(64, -1))
        row.Add(self._run_btn, 0, wx.ALIGN_CENTER_VERTICAL)
        root.Add(row, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 10)

        foot = wx.BoxSizer(wx.HORIZONTAL)
        self._status = wx.StaticText(self, label="Ready — Enter to run on selection, Esc to close")
        self._status.SetForegroundColour(muted)
        foot.Add(self._status, 1, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)

        self._accept_btn = wx.Button(self, label="Accept", size=(70, -1))
        self._reject_btn = wx.Button(self, label="Reject", size=(70, -1))
        self._accept_btn.Hide()
        self._reject_btn.Hide()
        foot.Add(self._accept_btn, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4)
        foot.Add(self._reject_btn, 0, wx.ALIGN_CENTER_VERTICAL)
        root.Add(foot, 0, wx.EXPAND | wx.ALL, 10)

        self.SetSizer(root)
        self.SetMinSize((420, 138))
        self._position_near_top(parent)

        self._input.Bind(wx.EVT_TEXT_ENTER, self._on_submit)
        self._run_btn.Bind(wx.EVT_BUTTON, self._on_submit)
        self._accept_btn.Bind(wx.EVT_BUTTON, self._on_accept)
        self._reject_btn.Bind(wx.EVT_BUTTON, self._on_reject)
        self.Bind(wx.EVT_CHAR_HOOK, self._on_char_hook)
        self.Bind(wx.EVT_CLOSE, self._on_close)
        self.Bind(wx.EVT_WINDOW_DESTROY, self._on_destroy)

        try:
            self._input.SetFocus()
        except Exception:
            pass

    @staticmethod
    def _format_selection_badge(refs: list[str]) -> str:
        if not refs:
            return "Board-wide"
        shown = ", ".join(refs[:6])
        if len(refs) > 6:
            shown += f" +{len(refs) - 6}"
        return f"Selected: {shown}"

    def _position_near_top(self, parent: wx.Window | None) -> None:
        try:
            if _is_wx_alive(parent):
                px, py = parent.GetScreenPosition()
                pw, _ = parent.GetSize()
                dw, _ = self.GetSize()
                tx = max(20, px + (pw - dw) // 2)
                ty = max(20, py + 72)
                self.SetPosition((tx, ty))
            else:
                self.CentreOnScreen()
        except Exception:
            pass

    def refresh_selection(self, refs: list[str] | None = None) -> None:
        if self._closed or not _is_wx_alive(self):
            return
        self._selected_refs = list(refs) if refs is not None else _get_live_selected_refs()
        try:
            self._badge.SetLabel(f" {self._format_selection_badge(self._selected_refs)} ")
            self.Layout()
            self._input.SetFocus()
        except Exception:
            pass

    def _set_status(self, text: str) -> None:
        if self._closed or not _is_wx_alive(self):
            return
        try:
            compact = " ".join(str(text or "").split())
            if len(compact) > 95:
                compact = compact[:92] + "..."
            self._status.SetLabel(compact)
            self.Layout()
        except Exception:
            pass

    def _on_char_hook(self, evt) -> None:
        try:
            if evt.GetKeyCode() == wx.WXK_ESCAPE:
                self.Close()
                return
        except Exception:
            pass
        evt.Skip()

    def _on_close(self, evt) -> None:
        self._closed = True
        try:
            self.Destroy()
        except Exception:
            pass

    def _on_destroy(self, evt) -> None:
        global _active_cmdk_dialog
        if evt.GetEventObject() is self:
            self._closed = True
            if _active_cmdk_dialog is self:
                _active_cmdk_dialog = None
        evt.Skip()

    def _on_submit(self, _evt) -> None:
        if self._running or self._closed:
            return
        prompt_text = (self._input.GetValue() or "").strip()
        if not prompt_text:
            return
        self._running = True
        self._change_ids = []
        self._summary_buf = []
        try:
            self._run_btn.Disable()
            self._accept_btn.Hide()
            self._reject_btn.Hide()
            self._set_status("Running Cmd+K...")
        except Exception:
            pass
        threading.Thread(target=self._run_cmdk_worker, args=(prompt_text,), daemon=True).start()

    def _run_cmdk_worker(self, prompt_text: str) -> None:
        try:
            if not _ensure_server_running():
                wx.CallAfter(self._on_stream_event, {"type": "error", "text": "KiCad Pilot server not reachable."})
                return
            payload = {
                "prompt": prompt_text,
                "selected_refs": self._selected_refs if self._selected_refs else None,
            }
            body = json.dumps(payload).encode("utf-8")
            headers = {"Content-Type": "application/json"}
            tok = _read_session_token()
            if tok:
                headers[TOKEN_HEADER] = tok
            req = urllib.request.Request(
                f"{SERVER_URL}/cmdk",
                data=body,
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                for raw_line in resp:
                    if self._closed or _app_exiting:
                        break
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    try:
                        ev = json.loads(line[5:].strip())
                    except Exception:
                        continue
                    wx.CallAfter(self._on_stream_event, ev)
        except Exception as exc:
            wx.CallAfter(self._on_stream_event, {"type": "error", "text": f"Cmd+K failed: {exc}"})
        finally:
            wx.CallAfter(self._finish_run)

    def _on_stream_event(self, ev: dict) -> None:
        if self._closed or not _is_wx_alive(self) or not isinstance(ev, dict):
            return
        etype = ev.get("type")
        if etype == "cmdk_context":
            refs = ev.get("selected_refs")
            if isinstance(refs, list):
                self._selected_refs = refs
                try:
                    self._badge.SetLabel(f" {self._format_selection_badge(refs)} ")
                except Exception:
                    pass
        elif etype == "activity":
            self._set_status(ev.get("current") or "Working...")
        elif etype == "step":
            self._set_status(ev.get("label") or ev.get("tool") or "Applying edit...")
        elif etype == "token":
            txt = str(ev.get("text") or "")
            if txt:
                self._summary_buf.append(txt)
                self._set_status("".join(self._summary_buf))
        elif etype == "change" and isinstance(ev.get("change"), dict):
            cid = str(ev["change"].get("id") or "")
            if cid and cid not in self._change_ids:
                self._change_ids.append(cid)
        elif etype == "changes_updated" and isinstance(ev.get("changes"), list):
            pending_ids = [
                str(c.get("id") or "")
                for c in ev["changes"]
                if isinstance(c, dict) and c.get("status", "pending") == "pending" and c.get("id")
            ]
            if pending_ids:
                self._change_ids = pending_ids[-6:]
        elif etype == "error":
            self._set_status(f"Error: {ev.get('text') or 'Cmd+K failed'}")
        elif etype == "done":
            cids = ev.get("change_ids")
            if isinstance(cids, list) and cids:
                self._change_ids = [str(c) for c in cids if c]
            summ = str(ev.get("summary") or "").strip() or "".join(self._summary_buf).strip()
            el = ev.get("elapsed")
            el_s = f" ({el}s)" if el is not None else ""
            if summ:
                self._set_status(f"Done{el_s}: {summ}")
            elif self._change_ids:
                self._set_status(f"Done{el_s} — {len(self._change_ids)} pending change(s). Accept or Reject.")
            else:
                self._set_status(f"Done{el_s}")
            if self._change_ids:
                try:
                    self._accept_btn.Enable()
                    self._reject_btn.Enable()
                    self._accept_btn.Show()
                    self._reject_btn.Show()
                    self.Layout()
                except Exception:
                    pass

    def _finish_run(self) -> None:
        self._running = False
        if self._closed or not _is_wx_alive(self):
            return
        try:
            self._run_btn.Enable()
            self.Layout()
        except Exception:
            pass

    def _apply_review_action(self, endpoint: str, done_label: str) -> None:
        ids = list(self._change_ids)
        if not ids:
            self.Close()
            return
        try:
            self._accept_btn.Disable()
            self._reject_btn.Disable()
            self._set_status(f"{done_label}...")
        except Exception:
            pass

        def _worker():
            for cid in ids:
                _post_json_response(endpoint, {"id": cid}, timeout=5.0)
            wx.CallAfter(self._after_review_action, done_label)

        threading.Thread(target=_worker, daemon=True).start()

    def _after_review_action(self, done_label: str) -> None:
        if self._closed or not _is_wx_alive(self):
            return
        self._change_ids = []
        try:
            self._accept_btn.Hide()
            self._reject_btn.Hide()
            self._set_status(done_label)
            self._input.SetValue("")
            self._input.SetFocus()
            self.Layout()
        except Exception:
            pass

    def _on_accept(self, _evt) -> None:
        self._apply_review_action("/changes/approve", "Accepted")

    def _on_reject(self, _evt) -> None:
        self._apply_review_action("/changes/reject", "Rejected")


def _open_cmdk_dialog(parent: wx.Window | None = None, selected_refs: list[str] | None = None) -> None:
    """Open or focus the floating Cmd+K inline command bar over KiCad PCB Editor."""
    global _active_cmdk_dialog
    if _app_exiting:
        return
    if parent is None:
        parent = _find_frame_by_kind("pcb")
    if _is_wx_alive(_active_cmdk_dialog):
        try:
            _active_cmdk_dialog.refresh_selection(selected_refs)
            _active_cmdk_dialog.Show()
            _active_cmdk_dialog.Raise()
            return
        except Exception:
            _active_cmdk_dialog = None
    try:
        dlg = CmdKDialog(parent if _is_wx_alive(parent) else None, selected_refs=selected_refs)
        _active_cmdk_dialog = dlg
        dlg.Show()
        dlg.Raise()
    except Exception:
        pass


class AIChatWebPanel(wx.Panel):
    """Native WebView panel synced to KiCad's theme, board mentions, lifecycle, and live selection."""

    def __init__(self, parent: wx.Window, editor: str = "pcb") -> None:
        super().__init__(parent)
        self._editor = editor
        self._loaded = False
        self._destroyed = False
        self._last_sel = None
        self._board_path: str | None = None
        self._pre_close_mtime_ns: int = 0
        self._closing_ts: float = 0.0
        self._lifecycle_notified_close = False
        self._ghost_enabled: bool = GHOST_TAB_ENABLED
        self._active_ghost: dict | None = None
        self._tab_busy: bool = False
        self._last_char_hook_key: tuple[int, float] = (0, 0.0)
        self._app_char_hook_bound: bool = False
        self._app_mouse_hooks_bound: bool = False
        self._bound_canvas_wins: list[Any] = []
        self._ghost_pending_refs: list[str] | None = None
        self._ghost_pending_at: float = 0.0
        self._ghost_req_seq: int = 0
        self._cursor_attach: dict | None = None
        self._cursor_live_poses: list[dict] | None = None
        self._preview_started_ts: float = 0.0
        self._last_right_cancel_ts: float = 0.0
        self._last_sel_push_ts: float = 0.0

        owner = wx.GetTopLevelParent(parent) or parent
        self._owner_frame = owner
        self._initial_dark = _is_dark_mode(owner)

        if self._editor == "pcb":
            self._board_path = _get_live_board_path()

        sizer = wx.BoxSizer(wx.VERTICAL)
        self._web = _create_webview(self)
        sizer.Add(self._web, 1, wx.EXPAND)
        self.SetSizer(sizer)

        self._web.Bind(_wx_html2.EVT_WEBVIEW_LOADED, self._on_loaded)
        try:
            self._web.Bind(_wx_html2.EVT_WEBVIEW_TITLE_CHANGED, self._on_webview_title)
        except Exception:
            pass
        self.Bind(wx.EVT_SYS_COLOUR_CHANGED, self._on_theme_changed)
        self.Bind(wx.EVT_SIZE, self._on_size)
        self.Bind(wx.EVT_WINDOW_DESTROY, self._on_destroy)
        try:
            self.Bind(wx.EVT_CHAR_HOOK, self._on_char_hook)
        except Exception:
            pass

        # Hook owner frame's EVT_CLOSE & EVT_CHAR_HOOK (always calling evt.Skip() unless handled).
        if _is_wx_alive(owner):
            try:
                owner.Bind(wx.EVT_CLOSE, self._on_owner_frame_close)
            except Exception:
                pass
            if self._editor == "pcb":
                try:
                    owner.Bind(wx.EVT_CHAR_HOOK, self._on_char_hook)
                except Exception:
                    pass
                try:
                    app_inst = wx.GetApp()
                    if app_inst is not None:
                        app_inst.Bind(wx.EVT_CHAR_HOOK, self._on_char_hook)
                        self._app_char_hook_bound = True
                        app_inst.Bind(wx.EVT_LEFT_DOWN, self._on_canvas_left_down)
                        app_inst.Bind(wx.EVT_RIGHT_DOWN, self._on_canvas_right_down)
                        self._app_mouse_hooks_bound = True
                except Exception:
                    pass
                try:
                    wx.CallAfter(self._ensure_canvas_hooks)
                except Exception:
                    pass

        # Ownerless crash-safe 300ms timer (NEVER dereferences a freed wxPanel / PcbFrame!)
        self._sel_timer = _SafeCallbackTimer(self._poll_selection)
        self._sel_timer.Start(300)

        threading.Thread(target=self._boot_and_load, daemon=True).start()

    def _on_owner_frame_close(self, evt) -> None:
        """Record pre-close disk mtime before KiCad shows Save / Discard Changes / Cancel."""
        if not self._destroyed:
            self._closing_ts = time.time()
            if self._editor == "pcb":
                bp = _get_live_board_path() or self._board_path
                if bp:
                    self._board_path = bp
                    self._pre_close_mtime_ns = _stat_mtime_ns(bp)
        evt.Skip()

    def _on_destroy(self, evt) -> None:
        """Stop all timers immediately before C++ destroys this panel, and notify backend on discard."""
        if evt.GetEventObject() is not self:
            evt.Skip()
            return
        try:
            self._sel_timer.stop_safely()
        except Exception:
            pass
        if _is_wx_alive(self._owner_frame):
            try:
                self._owner_frame.Unbind(wx.EVT_CLOSE, handler=self._on_owner_frame_close)
            except Exception:
                pass
            if self._editor == "pcb":
                try:
                    self._owner_frame.Unbind(wx.EVT_CHAR_HOOK, handler=self._on_char_hook)
                except Exception:
                    pass
        if self._app_char_hook_bound:
            self._app_char_hook_bound = False
            try:
                app_inst = wx.GetApp()
                if app_inst is not None:
                    app_inst.Unbind(wx.EVT_CHAR_HOOK, handler=self._on_char_hook)
            except Exception:
                pass
        if self._app_mouse_hooks_bound:
            self._app_mouse_hooks_bound = False
            try:
                app_inst = wx.GetApp()
                if app_inst is not None:
                    app_inst.Unbind(wx.EVT_LEFT_DOWN, handler=self._on_canvas_left_down)
                    app_inst.Unbind(wx.EVT_RIGHT_DOWN, handler=self._on_canvas_right_down)
            except Exception:
                pass
        for cw in list(self._bound_canvas_wins):
            if _is_wx_alive(cw):
                for ev_type, hfn in (
                    (wx.EVT_CHAR_HOOK, self._on_char_hook),
                    (wx.EVT_KEY_DOWN, self._on_char_hook),
                    (wx.EVT_LEFT_DOWN, self._on_canvas_left_down),
                    (wx.EVT_RIGHT_DOWN, self._on_canvas_right_down),
                    (wx.EVT_RIGHT_UP, self._on_canvas_right_up),
                ):
                    try:
                        cw.Unbind(ev_type, handler=hfn)
                    except Exception:
                        pass
        self._bound_canvas_wins.clear()
        if not self._destroyed:
            self._destroyed = True
            self._loaded = False
            if self._editor == "pcb" and not self._lifecycle_notified_close:
                self._lifecycle_notified_close = True
                bp = self._board_path
                post_mtime = _stat_mtime_ns(bp)
                saved = bool(self._pre_close_mtime_ns and post_mtime and post_mtime > self._pre_close_mtime_ns)
                # Blocking 0.3s localhost POST completes in ~1-2ms so it lands BEFORE KiCad.app exits!
                _post_json(
                    "/board/lifecycle",
                    {
                        "event": "closed",
                        "editor": "pcb",
                        "board_path": bp,
                        "board_mtime_ns": post_mtime,
                        "pre_close_mtime_ns": self._pre_close_mtime_ns,
                        "saved": saved,
                        "discarded": not saved,
                        "pid": os.getpid(),
                    },
                    timeout=0.30,
                    blocking=True,
                )
            elif self._editor == "schematic" and not self._lifecycle_notified_close:
                self._lifecycle_notified_close = True
                _post_json(
                    "/board/lifecycle",
                    {"event": "closed", "editor": "schematic", "pid": os.getpid()},
                    timeout=0.25,
                    blocking=True,
                )
        evt.Skip()

    def _boot_and_load(self) -> None:
        ok = _ensure_server_running()
        if self._destroyed or _app_exiting:
            return
        wx.CallAfter(self._finish_load, ok, self._initial_dark)

    def _finish_load(self, ok: bool, dark: bool) -> None:
        if self._destroyed or not _is_wx_alive(self) or not _is_wx_alive(self._web):
            return
        theme = "dark" if dark else "light"
        try:
            if ok:
                tok = _read_session_token()
                tok_q = f"&token={urllib.parse.quote(tok)}" if tok else ""
                self._web.LoadURL(f"{SERVER_URL}/ui?theme={theme}&editor={self._editor}{tok_q}")
            else:
                bg = "#1e1e1e" if dark else "#ffffff"
                fg = "#e0e0e0" if dark else "#1f2328"
                self._web.SetPage(
                    f"<html><body style='background:{bg};color:{fg};font-family:-apple-system,Segoe UI,sans-serif;padding:16px;font-size:13px;'>"
                    "<b>AI Chat backend failed to start.</b><br><br>"
                    f"Check <code>{SERVER_LOG_PATH}</code> for the exact error.<br><br>"
                    "Run <code>./install.sh</code> (macOS/Linux) or <code>./install.ps1</code> (Windows) in your "
                    "<code>kicad-pilot</code> directory, or start <code>server.py</code> manually.</body></html>",
                    SERVER_URL,
                )
        except Exception:
            pass

    def _on_loaded(self, _evt) -> None:
        if self._destroyed or not _is_wx_alive(self) or not _is_wx_alive(self._web):
            return
        self._loaded = True
        self._push_theme()
        self._push_board_mentions()
        self._push_selection(force=True)
        if self._editor == "pcb":
            bp = _get_live_board_path() or self._board_path
            if bp:
                self._board_path = bp
            _post_json(
                "/board/lifecycle",
                {
                    "event": "opened",
                    "editor": "pcb",
                    "board_path": self._board_path,
                    "board_mtime_ns": _stat_mtime_ns(self._board_path),
                    "pid": os.getpid(),
                },
                timeout=0.5,
                blocking=False,
            )

    def _push_board_mentions(self) -> None:
        if self._destroyed or not self._loaded or not _is_wx_alive(self._web):
            return
        try:
            board = _safe_get_board()
            if board is None:
                return
            fname = board.GetFileName() or ""
            if fname:
                self._board_path = fname

            def _nat(s):
                return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]

            parts = []
            for fp in board.GetFootprints():
                ref = fp.GetReference() or ""
                val = fp.GetValue() or ""
                if ref:
                    parts.append({"token": ref, "kind": "part", "detail": val[:26]})
            parts.sort(key=lambda it: _nat(it["token"]))

            nets = []
            seen = set()
            for net_info in board.GetNetsByName().values():
                nname = net_info.GetNetname() or ""
                if nname and nname not in seen:
                    seen.add(nname)
                    nets.append({"token": nname, "kind": "net", "detail": "net"})
            nets.sort(key=lambda it: _nat(it["token"]))

            specials = [
                {"token": "DRC", "kind": "special", "detail": "Live DRC violations"},
                {"token": "ERC", "kind": "special", "detail": "Schematic ERC check"},
                {"token": "unrouted", "kind": "special", "detail": "Open unrouted airwires"},
                {"token": "selection", "kind": "special", "detail": "Currently highlighted items"},
            ]
            payload = parts + nets + specials
            self._web.RunScript(
                f"window.setBoardMentions && window.setBoardMentions({json.dumps(payload)});"
            )
        except Exception:
            pass

    def _on_theme_changed(self, evt) -> None:
        self._push_theme()
        evt.Skip()

    def _on_size(self, evt) -> None:
        if not self._destroyed and _is_wx_alive(self):
            self.Layout()
        evt.Skip()

    def _push_theme(self) -> None:
        if self._destroyed or not self._loaded or not _is_wx_alive(self) or not _is_wx_alive(self._web):
            return
        dark = _is_dark_mode(self._owner_frame if _is_wx_alive(self._owner_frame) else self)
        try:
            self._web.RunScript(f"window.setTheme && window.setTheme({'true' if dark else 'false'});")
        except Exception:
            pass

    def _on_webview_title(self, evt) -> None:
        """Sync Tab preview state from ui.html (`KP_TAB:{...}`) so canvas Enter/Click/Right-Click stay 100% synced."""
        try:
            title = str(evt.GetString() or "")
            if title.startswith("KP_TAB:"):
                raw = title[len("KP_TAB:") :]
                if raw == "null":
                    self._stop_cursor_attach()
                    self._active_ghost = None
                else:
                    obj = json.loads(raw)
                    if isinstance(obj, dict) and obj.get("stage"):
                        self._active_ghost = obj
                        st = str(obj.get("stage") or "")
                        is_dup_carry = (
                            st == "previewed"
                            and obj.get("kind") == "channel_replication"
                            and bool(obj.get("cursor_attach", False))
                            and bool(obj.get("moves"))
                        )
                        if is_dup_carry:
                            self._start_cursor_attach(
                                obj.get("moves") or [],
                                immediate=True,
                                snap_anchors=obj.get("snap_anchors") or [],
                                anchor_pose=obj.get("anchor_pose"),
                            )
                        elif st in ("previewed", "route_previewed"):
                            self._stop_cursor_attach()
                            self._preview_started_ts = time.monotonic()
                        else:
                            self._stop_cursor_attach()
        except Exception:
            pass
        evt.Skip()

    def _read_kicad_cursor_mm(self) -> tuple[float, float] | None:
        """Parse live PCB cursor coordinates `(x_mm, y_mm)` from KiCad's status bar."""
        try:
            if not _is_wx_alive(self._owner_frame):
                return None
            sb = self._owner_frame.GetStatusBar() if hasattr(self._owner_frame, "GetStatusBar") else None
            if not _is_wx_alive(sb):
                return None
            texts = []
            for i in range(sb.GetFieldsCount()):
                t = sb.GetStatusText(i) or ""
                if t:
                    texts.append(t)
            blob = " | ".join(texts)
            m = re.search(r"\bX\s+(-?\d+(?:\.\d+)?)\s+Y\s+(-?\d+(?:\.\d+)?)", blob)
            if not m:
                return None
            x_val = float(m.group(1))
            y_val = float(m.group(2))
            if re.search(r"\b(?:in|inch|inches)\b", blob, re.IGNORECASE) and not re.search(r"\bmm\b", blob, re.IGNORECASE):
                x_val *= 25.4
                y_val *= 25.4
            elif re.search(r"\bmil(?:s)?\b", blob, re.IGNORECASE) and not re.search(r"\bmm\b", blob, re.IGNORECASE):
                x_val *= 0.0254
                y_val *= 0.0254
            return (x_val, y_val)
        except Exception:
            return None

    def _is_pcb_canvas_target(self, win) -> bool:
        """True ONLY when a mouse event landed on KiCad's PCB drawing canvas (not chat webview, toolbar, or dialog)."""
        try:
            if not _is_wx_alive(win) or not _is_wx_alive(self._owner_frame):
                return False
            if hasattr(self._owner_frame, "IsActive") and not self._owner_frame.IsActive():
                return False
            if isinstance(
                win,
                (
                    wx.Button,
                    wx.ToolBar,
                    wx.TextCtrl,
                    wx.ComboBox,
                    wx.CheckBox,
                    wx.Slider,
                    wx.StatusBar,
                    wx.TreeCtrl,
                    wx.ListCtrl,
                    wx.Notebook,
                ),
            ):
                return False
            # Reject anything inside our AI Chat panel or its WebView
            w = win
            in_owner = False
            while _is_wx_alive(w):
                if w is self or w is self._web:
                    return False
                if w is self._owner_frame:
                    in_owner = True
                    break
                if isinstance(w, wx.Dialog):
                    return False
                w = w.GetParent()
            if not in_owner:
                return False
            cls = (win.GetClassName() or "").upper() if hasattr(win, "GetClassName") else ""
            # KiCad's GAL canvas is typically EDA_DRAW_PANEL_GAL / wxGLCanvas / wxPanel inside PcbFrame
            if any(bad in cls for bad in ("TOOLBAR", "STATUSBAR", "MENUBAR", "WEBVIEW", "AUITAB", "TREE", "LIST", "BUTTON", "TEXT", "CHOICE", "SPIN", "SCROLL")):
                return False
            return True
        except Exception:
            return False

    def _start_cursor_attach(
        self,
        moves: list[dict],
        *,
        immediate: bool = False,
        snap_anchors: list[dict] | None = None,
        anchor_pose: dict | None = None,
    ) -> None:
        """Attach previewed channel footprints to the KiCad cursor for smooth live carry,
        magnetic snap-to-locked-anchor, R rotate, F flip, and Left-Click stamp."""
        if not moves:
            self._stop_cursor_attach()
            return
        base_poses: list[dict] = []
        for m in moves:
            if not isinstance(m, dict) or not m.get("ref"):
                continue
            base_poses.append(
                {
                    "ref": str(m["ref"]),
                    "x_mm": float(m["x_mm"]),
                    "y_mm": float(m["y_mm"]),
                    "rotation_deg": float(m.get("rotation_deg", 0.0)) % 360.0,
                    "layer": str(m.get("layer") or "F.Cu"),
                }
            )
        if not base_poses:
            self._stop_cursor_attach()
            return
        cx = sum(p["x_mm"] for p in base_poses) / len(base_poses)
        cy = sum(p["y_mm"] for p in base_poses) / len(base_poses)
        ap = dict(anchor_pose) if isinstance(anchor_pose, dict) else None
        pivot_x = float(ap["x_mm"]) if (ap and "x_mm" in ap) else cx
        pivot_y = float(ap["y_mm"]) if (ap and "y_mm" in ap) else cy
        cur = self._read_kicad_cursor_mm()
        self._cursor_attach = {
            "base_poses": base_poses,
            "centroid": (cx, cy),
            "pivot": (pivot_x, pivot_y),
            "anchor_pose": ap,
            "snap_anchors": [dict(a) for a in (snap_anchors or []) if isinstance(a, dict) and a.get("ref")],
            "snapped_ref": None,
            "start_cursor": cur,
            "immediate": bool(immediate),
            "engaged": bool(immediate and cur is not None),
            "rot_offset_deg": 0.0,
            "flipped": False,
            "last_dx": 0.0,
            "last_dy": 0.0,
            "last_rot": 0.0,
            "last_flipped": False,
        }
        self._cursor_live_poses = [dict(p) for p in base_poses]
        self._preview_started_ts = time.monotonic()
        try:
            self._sel_timer.Start(45)
        except Exception:
            pass

    def _stop_cursor_attach(self) -> None:
        was_active = self._cursor_attach is not None
        self._cursor_attach = None
        self._cursor_live_poses = None
        if was_active:
            try:
                self._sel_timer.Start(300)
            except Exception:
                pass

    def _rotate_cursor_preview_90(self) -> None:
        """Rotate cursor-attached channel group 90 deg CCW around its pivot (R key while carrying)."""
        st = self._cursor_attach
        if not st:
            return
        st["rot_offset_deg"] = (float(st.get("rot_offset_deg") or 0.0) + 90.0) % 360.0
        st["engaged"] = True
        self._tick_cursor_attach(force=True)

    def _flip_cursor_preview(self) -> None:
        """Mirror/flip cursor-attached channel group between F.Cu and B.Cu (F key while carrying)."""
        st = self._cursor_attach
        if not st:
            return
        st["flipped"] = not bool(st.get("flipped", False))
        st["engaged"] = True
        self._tick_cursor_attach(force=True)
        side_lbl = "B.Cu (flipped)" if st["flipped"] else "F.Cu"
        self._set_kicad_status(f"KiCad Pilot: Channel on {side_lbl} — Click/Enter stamp · R rotate · F flip · Esc cancel")

    def _tick_cursor_attach(self, force: bool = False) -> None:
        """Translate/rotate/flip previewed footprints smoothly in-process with magnetic snap-to-anchor."""
        st = self._cursor_attach
        if not st or self._tab_busy or not isinstance(self._active_ghost, dict):
            return
        if self._active_ghost.get("stage") != "previewed":
            self._stop_cursor_attach()
            return
        cur = self._read_kicad_cursor_mm()
        if cur is None and not force:
            return
        px, py = st["pivot"]
        cx, cy = st["centroid"]
        if cur is not None:
            if st["immediate"]:
                st["engaged"] = True
                dx = round((cur[0] - cx) * 10.0) / 10.0
                dy = round((cur[1] - cy) * 10.0) / 10.0
            else:
                sc = st.get("start_cursor")
                if sc is None:
                    st["start_cursor"] = cur
                    if not force:
                        return
                    dx, dy = 0.0, 0.0
                else:
                    raw_dx = cur[0] - sc[0]
                    raw_dy = cur[1] - sc[1]
                    if not st["engaged"]:
                        if (raw_dx * raw_dx + raw_dy * raw_dy) < 1.44 and not force:
                            return
                        st["engaged"] = True
                    dx = round(raw_dx * 10.0) / 10.0
                    dy = round(raw_dy * 10.0) / 10.0
        else:
            dx, dy = float(st.get("last_dx") or 0.0), float(st.get("last_dy") or 0.0)

        # Magnetic snap-to-locked-anchor (6.5 mm capture radius, 8.0 mm sticky release hysteresis)
        snapped_now: str | None = None
        snap_anchors = st.get("snap_anchors") or []
        if snap_anchors and cur is not None:
            import math as _math_s

            prev_snap = st.get("snapped_ref")
            best_sa = None
            best_d = 1e9
            for sa in snap_anchors:
                sx_a, sy_a = float(sa["x_mm"]), float(sa["y_mm"])
                # Compare cursor against both anchor center and snapped group centroid!
                d_anchor = _math_s.hypot(cur[0] - sx_a, cur[1] - sy_a)
                d_cent = _math_s.hypot((cx + dx) - cx, (cy + dy) - cy) if (st.get("anchor_pose") and st["anchor_pose"].get("ref") == sa["ref"]) else 1e9
                d = min(d_anchor, d_cent)
                thresh = 8.0 if prev_snap == sa["ref"] else 6.5
                if d <= thresh and d < best_d:
                    best_d = d
                    best_sa = sa
            if best_sa is not None:
                snapped_now = str(best_sa["ref"])
                dx = round(float(best_sa["x_mm"]) - px, 3)
                dy = round(float(best_sa["y_mm"]) - py, 3)
                st["engaged"] = True
        if snapped_now != st.get("snapped_ref"):
            st["snapped_ref"] = snapped_now
            if snapped_now:
                self._set_kicad_status(
                    f"KiCad Pilot: Snapped to {snapped_now} — Left-Click/Enter stamp · R rotate · F flip · Right-Click/Esc cancel"
                )
            else:
                self._set_kicad_status(
                    "KiCad Pilot: Carrying channel — Left-Click/Enter stamp · R rotate · F flip · Right-Click/Esc cancel"
                )

        rot_off = float(st.get("rot_offset_deg") or 0.0)
        flipped = bool(st.get("flipped", False))
        if (
            not force
            and abs(dx - st["last_dx"]) < 0.05
            and abs(dy - st["last_dy"]) < 0.05
            and abs(rot_off - st["last_rot"]) < 0.5
            and flipped == bool(st.get("last_flipped", False))
        ):
            return
        st["last_dx"] = dx
        st["last_dy"] = dy
        st["last_rot"] = rot_off
        st["last_flipped"] = flipped

        board = _safe_get_board()
        if board is None:
            return
        import math as _math

        rad = _math.radians(-rot_off)  # KiCad CCW rotation in screen Y-down coords
        cos_r, sin_r = _math.cos(rad), _math.sin(rad)
        fp_map = {}
        try:
            for fp in board.GetFootprints():
                r = fp.GetReference() or ""
                if r:
                    fp_map[r] = fp
        except Exception:
            return

        new_live: list[dict] = []
        moved_any = False
        for bp in st["base_poses"]:
            ref = bp["ref"]
            ox = bp["x_mm"] - px
            oy = bp["y_mm"] - py
            if flipped:
                ox = -ox
            rx = ox * cos_r - oy * sin_r
            ry = ox * sin_r + oy * cos_r
            nx = round(px + rx + dx, 3)
            ny = round(py + ry + dy, 3)
            base_rot = float(bp["rotation_deg"])
            if flipped:
                base_rot = (180.0 - base_rot) % 360.0
            nrot = round((base_rot + rot_off) % 360.0, 2)
            base_lyr = str(bp.get("layer") or "F.Cu")
            nlyr = ("B.Cu" if base_lyr == "F.Cu" else "F.Cu") if flipped else base_lyr
            rec = {"ref": ref, "x_mm": nx, "y_mm": ny, "rotation_deg": nrot, "layer": nlyr}
            new_live.append(rec)
            fp = fp_map.get(ref)
            if fp is not None:
                try:
                    want_back = nlyr == "B.Cu"
                    if hasattr(fp, "IsFlipped") and hasattr(fp, "Flip") and bool(fp.IsFlipped()) != want_back:
                        fp.Flip(fp.GetPosition(), False)
                    fp.SetPosition(pcbnew.VECTOR2I(pcbnew.FromMM(nx), pcbnew.FromMM(ny)))
                    fp.SetOrientationDegrees(nrot)
                    moved_any = True
                except Exception:
                    pass
        self._cursor_live_poses = new_live
        if moved_any:
            try:
                pcbnew.Refresh()
            except Exception:
                pass

    def _ensure_canvas_hooks(self) -> None:
        """Bind key & mouse hooks DIRECTLY on KiCad's PCB drawing canvas (`EDA_DRAW_PANEL_GAL` / `wxGLCanvas`).

        In wxWidgets, mouse events (`EVT_LEFT_DOWN`/`EVT_RIGHT_DOWN`) do NOT propagate to `wx.App`,
        and `EDA_DRAW_PANEL_GAL` intercepts `Esc` and `Enter` directly before `owner_frame` sees them.
        Binding directly on the canvas window puts our handler FIRST in wx's event stack while
        calling `evt.Skip()` immediately whenever no Tab preview is active.
        """
        if self._destroyed or _app_exiting or self._editor != "pcb" or not _is_wx_alive(self._owner_frame):
            return
        # Prune any destroyed windows
        self._bound_canvas_wins = [w for w in self._bound_canvas_wins if _is_wx_alive(w)]
        already = {id(w) for w in self._bound_canvas_wins}
        stack = [self._owner_frame]
        while stack:
            w = stack.pop()
            if not _is_wx_alive(w) or w is self or w is self._web:
                continue
            try:
                children = list(w.GetChildren())
            except Exception:
                children = []
            for ch in children:
                if not _is_wx_alive(ch) or ch is self or ch is self._web:
                    continue
                stack.append(ch)
                if id(ch) in already:
                    continue
                if not self._is_pcb_canvas_target(ch):
                    continue
                cls = (ch.GetClassName() or "").upper() if hasattr(ch, "GetClassName") else ""
                try:
                    sz = ch.GetSize()
                    big_enough = sz.GetWidth() >= 180 and sz.GetHeight() >= 180
                except Exception:
                    big_enough = False
                is_canvas_cls = any(tok in cls for tok in ("GAL", "GLCANVAS", "DRAW_PANEL", "CANVAS"))
                if is_canvas_cls or (big_enough and "PANEL" in cls):
                    try:
                        ch.Bind(wx.EVT_CHAR_HOOK, self._on_char_hook)
                        ch.Bind(wx.EVT_KEY_DOWN, self._on_char_hook)
                        ch.Bind(wx.EVT_LEFT_DOWN, self._on_canvas_left_down)
                        ch.Bind(wx.EVT_RIGHT_DOWN, self._on_canvas_right_down)
                        ch.Bind(wx.EVT_RIGHT_UP, self._on_canvas_right_up)
                        self._bound_canvas_wins.append(ch)
                        already.add(id(ch))
                    except Exception:
                        pass

    def _on_canvas_left_down(self, evt) -> None:
        """Left-click on PCB canvas while previewing -> COMMIT/SELECT (placements, routes, AND replicates)!"""
        try:
            if (
                not self._destroyed
                and not _app_exiting
                and not self._tab_busy
                and self._editor == "pcb"
                and self._ghost_enabled
                and isinstance(self._active_ghost, dict)
                and self._active_ghost.get("stage") in ("previewed", "route_previewed")
                and (time.monotonic() - self._preview_started_ts) > 0.18
                and self._is_pcb_canvas_target(evt.GetEventObject())
            ):
                poses = (
                    list(self._cursor_live_poses)
                    if (self._cursor_attach is not None and self._cursor_attach.get("engaged") and self._cursor_live_poses)
                    else None
                )
                self._stop_cursor_attach()
                self._commit_tab_preview(final_poses=poses)
                return  # Swallow click so KiCad doesn't deselect or drag underneath!
        except Exception:
            pass
        evt.Skip()

    def _on_canvas_right_down(self, evt) -> None:
        """Right-click on PCB canvas while previewing -> ESCAPE/CANCEL & revert cleanly (no context menu)."""
        try:
            if (
                not self._destroyed
                and not _app_exiting
                and not self._tab_busy
                and self._editor == "pcb"
                and self._ghost_enabled
                and isinstance(self._active_ghost, dict)
                and self._active_ghost.get("stage") in ("previewed", "route_previewed")
                and self._is_pcb_canvas_target(evt.GetEventObject())
            ):
                self._last_right_cancel_ts = time.monotonic()
                self._stop_cursor_attach()
                self._dismiss_active_ghost()
                return  # Swallow right-click so KiCad's context menu doesn't pop up!
        except Exception:
            pass
        evt.Skip()

    def _on_canvas_right_up(self, evt) -> None:
        """Swallow matching EVT_RIGHT_UP right after a Right-Click cancel so KiCad's context menu stays closed."""
        try:
            if (time.monotonic() - self._last_right_cancel_ts) < 0.45:
                return
        except Exception:
            pass
        evt.Skip()

    def _poll_selection(self) -> None:
        if self._destroyed or not _is_wx_alive(self) or not _is_wx_alive(self._web):
            self._sel_timer.stop_safely()
            return
        if not _is_wx_alive(self._owner_frame):
            self._sel_timer.stop_safely()
            return
        # Briefly pause board polling while the Save / Discard modal dialog is closing the frame
        if self._closing_ts and (time.time() - self._closing_ts) < 1.2:
            return
        if not self._bound_canvas_wins and self._editor == "pcb":
            self._ensure_canvas_hooks()
        if self._cursor_attach is not None:
            self._tick_cursor_attach()
            # Throttle heavy selection scan to ~300ms while ticking cursor-attach at 45ms
            now_m = time.monotonic()
            if (now_m - self._last_sel_push_ts) < 0.30:
                return
            self._last_sel_push_ts = now_m
        self._push_selection(force=False)
        # Debounced Ghost Tab prediction trigger (uses existing ownerless timer — zero extra timers!)
        if (
            self._ghost_pending_refs is not None
            and self._ghost_pending_at > 0.0
            and (time.time() - self._ghost_pending_at) >= 0.35
        ):
            pending = self._ghost_pending_refs
            self._ghost_pending_refs = None
            self._ghost_pending_at = 0.0
            self._poll_ghost_tab_if_enabled(pending)

    def _is_focus_in_text_or_webview(self) -> bool:
        try:
            focused = wx.Window.FindFocus()
            if not _is_wx_alive(focused):
                return False
            if isinstance(focused, (wx.TextCtrl, wx.ComboBox)):
                return True
            if _HAS_WEBVIEW and _wx_html2 is not None and isinstance(focused, _wx_html2.WebView):
                return True
            w = focused
            while _is_wx_alive(w):
                if w is self._web:
                    return True
                w = w.GetParent()
        except Exception:
            pass
        return False

    def _on_char_hook(self, evt) -> None:
        """Handle Cmd+K / Ctrl+K floating bar and Tab / Esc Ghost Tab accelerators safely."""
        try:
            if self._destroyed or _app_exiting or not _is_wx_alive(self._owner_frame):
                evt.Skip()
                return
            if hasattr(self._owner_frame, "IsActive") and not self._owner_frame.IsActive():
                evt.Skip()
                return
            code = evt.GetKeyCode()
            # Cmd+K (macOS) / Ctrl+K (Windows/Linux) -> open floating Cmd+K bar over PCB Editor
            if (
                self._editor == "pcb"
                and evt.CmdDown()
                and not evt.AltDown()
                and not evt.ShiftDown()
                and code in (ord("K"), ord("k"))
                and not self._is_focus_in_text_or_webview()
                and not _ui_is_busy()
            ):
                wx.CallAfter(_open_cmdk_dialog, self._owner_frame, None)
                return

            # Tab Assist:
            # - Plain Tab: Preview Candidate #1 & cycle through Pareto candidates (1/3 -> 2/3 -> 3/3)
            # - Enter (ONLY while previewing): Commit/accept the active previewed candidate!
            # - Shift+Tab: Route & cycle Routing Pareto candidates (Planar -> Shortest -> 3W -> Smart Route)
            # - Space+Tab: Jump straight to Smart Place / Smart Route
            # - Esc: Cancel preview & restore exact pre-preview footprints/copper
            # Leaves KiCad's Ctrl+Tab layer switcher and plain D (Drag) completely untouched!
            if (
                self._editor == "pcb"
                and self._ghost_enabled
                and not self._is_focus_in_text_or_webview()
                and not _ui_is_busy()
            ):
                is_ctrl = bool(
                    evt.RawControlDown() if hasattr(evt, "RawControlDown") else evt.ControlDown()
                )
                now_ts = time.monotonic()
                # Deduplicate when both owner frame and wx.GetApp() see the same keypress
                if code == self._last_char_hook_key[0] and (now_ts - self._last_char_hook_key[1]) < 0.06:
                    return
                # Note: macOS Cocoa sends BackTab (25) for Shift+Tab in addition to WXK_TAB + ShiftDown!
                if code in (wx.WXK_TAB, 25) and not evt.CmdDown() and not evt.AltDown() and not is_ctrl:
                    self._last_char_hook_key = (code, now_ts)
                    live_refs = _get_live_selected_refs()
                    if evt.ShiftDown() or code == 25:
                        self._stop_cursor_attach()
                        self._preview_route_candidate(live_refs)
                    else:
                        space_held = False
                        try:
                            space_held = bool(wx.GetKeyState(wx.WXK_SPACE))
                        except Exception:
                            space_held = False
                        if space_held:
                            self._stop_cursor_attach()
                            self._run_smart_tab(live_refs)
                        else:
                            self._cycle_tab_candidate(live_refs)
                    return
                # Shift+D -> Replicate sibling channel (100% free in KiCad 10; leaves D=Drag and Cmd+D=Duplicate untouched!)
                if (
                    code in (ord("D"), ord("d"))
                    and evt.ShiftDown()
                    and not evt.CmdDown()
                    and not evt.AltDown()
                    and not is_ctrl
                ):
                    self._last_char_hook_key = (code, now_ts)
                    live_refs = _get_live_selected_refs()
                    self._run_duplicate_tab(live_refs)
                    return
                if (
                    code in (ord("R"), ord("r"))
                    and self._cursor_attach is not None
                    and isinstance(self._active_ghost, dict)
                    and self._active_ghost.get("stage") == "previewed"
                    and not evt.CmdDown()
                    and not evt.AltDown()
                    and not is_ctrl
                ):
                    self._last_char_hook_key = (code, now_ts)
                    self._rotate_cursor_preview_90()
                    return
                if (
                    code in (ord("F"), ord("f"))
                    and self._cursor_attach is not None
                    and isinstance(self._active_ghost, dict)
                    and self._active_ghost.get("stage") == "previewed"
                    and not evt.CmdDown()
                    and not evt.AltDown()
                    and not is_ctrl
                ):
                    self._last_char_hook_key = (code, now_ts)
                    self._flip_cursor_preview()
                    return
                ukey = 0
                try:
                    ukey = int(evt.GetUnicodeKey())
                except Exception:
                    ukey = 0
                if (
                    (code in (wx.WXK_RETURN, wx.WXK_NUMPAD_ENTER, 13, 10) or ukey in (13, 10))
                    and isinstance(self._active_ghost, dict)
                    and self._active_ghost.get("stage") in ("previewed", "route_previewed")
                    and not evt.CmdDown()
                    and not evt.AltDown()
                    and not evt.ShiftDown()
                    and not is_ctrl
                ):
                    self._last_char_hook_key = (code, now_ts)
                    poses = list(self._cursor_live_poses) if (self._cursor_attach and self._cursor_attach.get("engaged") and self._cursor_live_poses) else None
                    self._stop_cursor_attach()
                    self._commit_tab_preview(final_poses=poses)
                    return
                is_cmd_dot = code == ord(".") and evt.CmdDown() and not evt.ShiftDown() and not evt.AltDown()
                if is_cmd_dot:
                    self._last_char_hook_key = (code, now_ts)
                    live_refs = _get_live_selected_refs()
                    self._stop_cursor_attach()
                    self._run_smart_tab(live_refs)
                    return
                if (
                    code == wx.WXK_ESCAPE
                    and self._active_ghost
                    and not evt.CmdDown()
                    and not evt.AltDown()
                    and not evt.ShiftDown()
                ):
                    self._last_char_hook_key = (code, now_ts)
                    self._stop_cursor_attach()
                    self._dismiss_active_ghost()
                    return
        except Exception:
            pass
        evt.Skip()

    def _set_kicad_status(self, text: str) -> None:
        try:
            if not self._destroyed and _is_wx_alive(self._owner_frame) and hasattr(self._owner_frame, "SetStatusText"):
                self._owner_frame.SetStatusText(text)
        except Exception:
            pass

    def _poll_ghost_tab_if_enabled(self, selected_refs: list[str]) -> None:
        """Off-thread debounced Tab Assist prediction poll via POST /ghost/predict (zero canvas clutter)."""
        if self._destroyed or _app_exiting or not self._ghost_enabled or self._editor != "pcb" or self._tab_busy:
            return
        # NEVER overwrite or race an active unconfirmed placement/route preview!
        if isinstance(self._active_ghost, dict) and self._active_ghost.get("stage") in ("previewed", "route_previewed"):
            return
        self._ghost_req_seq += 1
        seq = self._ghost_req_seq
        if not selected_refs:
            if self._active_ghost:
                self._dismiss_active_ghost()
            return

        def _worker():
            data = _post_json_response(
                "/ghost/predict",
                {"selected_refs": selected_refs, "draw_overlay": False},
                timeout=1.5,
            )
            if self._destroyed or _app_exiting or self._tab_busy or seq != self._ghost_req_seq:
                return
            if isinstance(data, dict) and data.get("has_suggestion"):
                self._active_ghost = data
                wx.CallAfter(self._push_ghost_to_webview, data)
            else:
                self._active_ghost = None
                wx.CallAfter(self._push_ghost_to_webview, None)

        threading.Thread(target=_worker, daemon=True).start()

    def _push_ghost_to_webview(self, data: dict | None) -> None:
        if self._destroyed or not self._loaded or not _is_wx_alive(self._web):
            return
        try:
            self._web.RunScript(
                f"window.setGhostSuggestion && window.setGhostSuggestion({json.dumps(data)});"
            )
        except Exception:
            pass

    def _cycle_tab_candidate(self, selected_refs: list[str] | None = None) -> None:
        """Tab key: Preview Candidate #1 or cycle through Pareto placement/route candidates (Enter to accept)."""
        if self._tab_busy:
            return
        ghost = self._active_ghost if isinstance(self._active_ghost, dict) else None
        refs = list(selected_refs) if selected_refs else _get_live_selected_refs()
        # While a preview (`previewed` / `route_previewed`) is actively staged, NEVER drop `ghost` due to
        # KiCad's temporary selection shift (e.g. highlighted preview tracks/vias or B.Cu flip)!
        if ghost and refs and ghost.get("stage") not in ("previewed", "route_previewed"):
            cluster_refs = {str(ghost.get("anchor_ref") or "")} | {str(r) for r in (ghost.get("parts") or [])}
            cluster_refs.discard("")
            sel_set = set(refs)
            matches = (sel_set == cluster_refs) if ghost.get("kind") == "multiselect_route" else sel_set.issubset(cluster_refs)
            if not matches:
                ghost = None
        sid = (ghost.get("suggestion_id") or ghost.get("id")) if ghost else None
        stage = str(ghost.get("stage") or "auto") if ghost else "auto"
        anchor = str((ghost or {}).get("anchor_ref") or (refs[0] if refs else ""))
        busy_msg = (
            "Next route candidate…"
            if stage == "route_previewed"
            else ("Next candidate…" if stage == "previewed" else f"Previewing{(' around ' + anchor) if anchor else ''}…")
        )
        self._tab_busy = True
        wx.CallAfter(self._set_kicad_status, f"KiCad Pilot: {busy_msg}")
        wx.CallAfter(self._push_ghost_to_webview, {"processing": True, "message": busy_msg})

        def _worker():
            try:
                data = _post_json_response(
                    "/tab/cycle",
                    {"suggestion_id": sid, "selected_refs": refs or None},
                    timeout=28.0,
                )
            finally:
                self._tab_busy = False
            if self._destroyed or _app_exiting:
                return
            if not isinstance(data, dict) or not data.get("ok"):
                wx.CallAfter(self._push_ghost_to_webview, ghost)
                wx.CallAfter(self._set_kicad_status, "KiCad Pilot: Tab preview unavailable")
                return
            if data.get("stage") == "noop":
                self._stop_cursor_attach()
                self._active_ghost = None
                msg = str(data.get("message") or "Nothing unplaced nearby")
                wx.CallAfter(self._push_ghost_to_webview, {"noop": True, "message": msg})
                wx.CallAfter(self._set_kicad_status, f"KiCad Pilot: {msg}")
                return
            nxt = {
                **(ghost or {}),
                **data,
                "cursor_attach": bool(data.get("cursor_attach", False)) and (data.get("kind") == "channel_replication"),
                "has_suggestion": True,
                "suggestion_id": data.get("suggestion_id") or sid,
            }
            self._active_ghost = nxt
            if nxt.get("stage") == "previewed" and nxt.get("moves") and nxt.get("cursor_attach"):
                wx.CallAfter(
                    self._start_cursor_attach,
                    list(nxt.get("moves") or []),
                    immediate=True,
                    snap_anchors=list(nxt.get("snap_anchors") or []),
                    anchor_pose=nxt.get("anchor_pose"),
                )
            elif nxt.get("stage") in ("previewed", "route_previewed"):
                wx.CallAfter(self._stop_cursor_attach)
                self._preview_started_ts = time.monotonic()
            if data.get("no_more_candidates"):
                msg = str(data.get("message") or "Only 1 layout option — press Enter to place or Esc to cancel")
                wx.CallAfter(self._push_ghost_to_webview, {**nxt, "toast_message": msg})
                wx.CallAfter(self._set_kicad_status, f"KiCad Pilot: {msg}")
                return
            wx.CallAfter(self._push_ghost_to_webview, nxt)
            lbl = data.get("candidate_label") or ""
            idx = int(data.get("candidate_index") or 0) + 1
            cnt = int(data.get("candidate_count") or 1)
            wx.CallAfter(
                self._set_kicad_status,
                f"KiCad Pilot: {idx}/{cnt} {lbl} — Tab cycle · Left-Click/Enter place · Right-Click/Esc cancel",
            )

        threading.Thread(target=_worker, daemon=True).start()

    def _preview_route_candidate(self, selected_refs: list[str] | None = None) -> None:
        """Shift+Tab key: Preview & cycle Routing Pareto candidates (Planar -> Shortest -> 3W -> Smart Route)."""
        if self._tab_busy:
            return
        ghost = self._active_ghost if isinstance(self._active_ghost, dict) else None
        refs = list(selected_refs) if selected_refs else _get_live_selected_refs()
        if ghost and refs and ghost.get("stage") not in ("previewed", "route_previewed"):
            cluster_refs = {str(ghost.get("anchor_ref") or "")} | {str(r) for r in (ghost.get("parts") or [])}
            cluster_refs.discard("")
            if not set(refs).issubset(cluster_refs):
                ghost = None
        sid = (ghost.get("suggestion_id") or ghost.get("id")) if ghost else None
        anchor = str((ghost or {}).get("anchor_ref") or (refs[0] if refs else ""))
        busy_msg = f"Previewing route{(' around ' + anchor) if anchor else ''}…"
        self._tab_busy = True
        wx.CallAfter(self._set_kicad_status, f"KiCad Pilot: {busy_msg}")
        wx.CallAfter(self._push_ghost_to_webview, {"processing": True, "message": busy_msg})

        def _worker():
            try:
                data = _post_json_response(
                    "/tab/route-preview",
                    {"suggestion_id": sid, "selected_refs": refs or None},
                    timeout=28.0,
                )
            finally:
                self._tab_busy = False
            if self._destroyed or _app_exiting:
                return
            if not isinstance(data, dict) or not data.get("ok"):
                wx.CallAfter(self._push_ghost_to_webview, ghost)
                wx.CallAfter(self._set_kicad_status, "KiCad Pilot: Route preview failed")
                return
            if data.get("stage") == "noop":
                self._stop_cursor_attach()
                self._active_ghost = None
                msg = str(data.get("message") or "No unrouted nets found")
                wx.CallAfter(self._push_ghost_to_webview, {"noop": True, "message": msg})
                wx.CallAfter(self._set_kicad_status, f"KiCad Pilot: {msg}")
                return
            nxt = {
                **(ghost or {}),
                **data,
                "has_suggestion": True,
                "suggestion_id": data.get("suggestion_id") or sid,
            }
            self._active_ghost = nxt
            self._preview_started_ts = time.monotonic()
            wx.CallAfter(self._stop_cursor_attach)
            wx.CallAfter(self._push_ghost_to_webview, nxt)
            lbl = data.get("candidate_label") or "Route"
            idx = int(data.get("candidate_index") or 0) + 1
            cnt = int(data.get("candidate_count") or 1)
            wx.CallAfter(
                self._set_kicad_status,
                f"KiCad Pilot: Route {idx}/{cnt} ({lbl}) — Shift+Tab to cycle, Click/Enter to accept, Right-Click/Esc to cancel",
            )

        threading.Thread(target=_worker, daemon=True).start()

    def _commit_tab_preview(self, final_poses: list[dict] | None = None) -> None:
        """Enter / Left-Click: Commit whichever Placement, Duplicate, Heal, or Route candidate is previewed."""
        if self._tab_busy:
            return
        ghost = self._active_ghost if isinstance(self._active_ghost, dict) else None
        if not ghost:
            return
        sid = ghost.get("suggestion_id") or ghost.get("id")
        is_route = ghost.get("stage") == "route_previewed"
        busy_msg = "Committing route…" if is_route else "Committing placement…"
        self._stop_cursor_attach()
        self._tab_busy = True
        wx.CallAfter(self._set_kicad_status, f"KiCad Pilot: {busy_msg}")
        wx.CallAfter(self._push_ghost_to_webview, {"processing": True, "message": busy_msg})

        def _worker():
            try:
                body = {"suggestion_id": sid}
                if final_poses:
                    body["final_poses"] = final_poses
                data = _post_json_response("/tab/commit", body, timeout=10.0)
            finally:
                self._tab_busy = False
            if self._destroyed or _app_exiting:
                return
            if not isinstance(data, dict) or not data.get("ok"):
                wx.CallAfter(self._push_ghost_to_webview, ghost)
                wx.CallAfter(self._set_kicad_status, "KiCad Pilot: Commit failed")
                return
            if data.get("stage") == "previewed" and data.get("action") == "stamp_and_chain":
                # Auto-chain: previous channel stamped + routed; immediately attach NEXT sibling channel to cursor!
                nxt = {
                    **data,
                    "has_suggestion": True,
                    "suggestion_id": data.get("suggestion_id"),
                    "stage": "previewed",
                    "kind": "channel_replication",
                    "cursor_attach": True,
                }
                self._active_ghost = nxt
                self._preview_started_ts = time.monotonic()
                if nxt.get("moves"):
                    wx.CallAfter(
                        self._start_cursor_attach,
                        list(nxt.get("moves") or []),
                        immediate=True,
                        snap_anchors=list(nxt.get("snap_anchors") or []),
                        anchor_pose=nxt.get("anchor_pose"),
                    )
                wx.CallAfter(self._push_ghost_to_webview, nxt)
                rem_left = int(nxt.get("remaining_channels") or 0) + 1
                stamped_s = str(data.get("stamped_summary") or "Stamped channel")
                wx.CallAfter(
                    self._set_kicad_status,
                    f"KiCad Pilot: {stamped_s} — carrying next ({rem_left} left) · Click/Enter stamp · R rotate · F flip · Esc finish",
                )
            elif data.get("stage") == "placed":
                nxt = {
                    **(ghost or {}),
                    **data,
                    "has_suggestion": True,
                    "suggestion_id": data.get("suggestion_id") or sid,
                    "stage": "placed",
                }
                self._active_ghost = nxt
                wx.CallAfter(self._push_ghost_to_webview, nxt)
                wx.CallAfter(self._set_kicad_status, "KiCad Pilot: Placed — Shift+Tab to route candidates")
            else:
                self._active_ghost = None
                toast_msg = str(data.get("toast_message") or "")
                wx.CallAfter(self._push_ghost_to_webview, {"noop": True, "message": toast_msg} if toast_msg else None)
                rn = len(data.get("routed_nets") or [])
                if data.get("action") == "stamp_complete":
                    wx.CallAfter(self._set_kicad_status, f"KiCad Pilot: {toast_msg or 'All sibling channels stamped!'}")
                else:
                    wx.CallAfter(self._set_kicad_status, f"KiCad Pilot: Committed ({rn} nets routed)" if is_route else "KiCad Pilot: Placement committed")

        threading.Thread(target=_worker, daemon=True).start()

    def _accept_active_ghost(self, selected_refs: list[str] | None = None) -> None:
        """Advance 3-stage Tab Assist via unified /tab/step (Preview -> Place -> Route, zero dead Tabs)."""
        if self._tab_busy:
            return
        ghost = self._active_ghost if isinstance(self._active_ghost, dict) else None
        refs = list(selected_refs) if selected_refs else _get_live_selected_refs()
        if ghost and refs:
            cluster_refs = {str(ghost.get("anchor_ref") or "")} | {str(r) for r in (ghost.get("parts") or [])}
            cluster_refs.discard("")
            sel_set = set(refs)
            if ghost.get("kind") == "multiselect_route":
                matches = sel_set == cluster_refs
            else:
                matches = sel_set.issubset(cluster_refs)
            if not matches:
                ghost = None
        sid = (ghost.get("suggestion_id") or ghost.get("id")) if ghost else None
        stage = str(ghost.get("stage") or "auto") if ghost else "auto"
        anchor = str((ghost or {}).get("anchor_ref") or (refs[0] if refs else ""))
        parts_n = len((ghost or {}).get("parts") or [])
        nets_n = len((ghost or {}).get("local_nets") or [])

        if stage == "previewed":
            endpoint = "/tab/place"
            busy_msg = f"Placing {parts_n or ''} parts{(' around ' + anchor) if anchor else ''}…"
            timeout_s = 6.0
        elif stage == "placed":
            endpoint = "/tab/route"
            busy_msg = f"Routing {nets_n or ''} nets{(' around ' + anchor) if anchor else ''}…"
            timeout_s = 15.0
        else:
            endpoint = "/tab/step"
            busy_msg = f"Previewing{(' around ' + anchor) if anchor else ''}…"
            timeout_s = 15.0

        self._tab_busy = True
        wx.CallAfter(self._set_kicad_status, f"KiCad Pilot: {busy_msg}")
        wx.CallAfter(self._push_ghost_to_webview, {"processing": True, "message": busy_msg})

        def _worker():
            try:
                data = _post_json_response(
                    endpoint,
                    {"suggestion_id": sid, "selected_refs": refs or None},
                    timeout=timeout_s,
                )
            finally:
                self._tab_busy = False
            if self._destroyed or _app_exiting:
                return
            if not isinstance(data, dict) or not data.get("ok"):
                self._active_ghost = None
                wx.CallAfter(self._push_ghost_to_webview, None)
                wx.CallAfter(self._set_kicad_status, "KiCad Pilot: Tab action failed")
                return

            st = str(data.get("stage") or "")
            if st == "noop":
                self._active_ghost = None
                wx.CallAfter(self._push_ghost_to_webview, None)
                wx.CallAfter(self._set_kicad_status, f"KiCad Pilot: {data.get('message') or 'Already placed & routed'}")
                return

            if st == "previewed":
                nxt = {
                    **(ghost or {}),
                    "has_suggestion": True,
                    "suggestion_id": data.get("suggestion_id") or sid,
                    "stage": "previewed",
                    "anchor_ref": data.get("anchor_ref") or anchor,
                    "summary": data.get("summary") or (ghost or {}).get("summary") or "",
                    "parts": data.get("parts") or (ghost or {}).get("parts") or [],
                    "local_nets": data.get("local_nets") or (ghost or {}).get("local_nets") or [],
                }
                self._active_ghost = nxt
                wx.CallAfter(self._push_ghost_to_webview, nxt)
                wx.CallAfter(self._set_kicad_status, "KiCad Pilot: Previewing highlighted footprints — Tab to place, Esc to cancel")
            elif st == "placed":
                nxt = {
                    **(ghost or {}),
                    "has_suggestion": True,
                    "suggestion_id": data.get("suggestion_id") or sid,
                    "stage": "placed",
                    "anchor_ref": data.get("anchor_ref") or anchor,
                    "summary": data.get("summary") or (ghost or {}).get("summary") or "",
                    "parts": data.get("parts") or (ghost or {}).get("parts") or [],
                    "local_nets": data.get("local_nets") or [],
                }
                self._active_ghost = nxt
                wx.CallAfter(self._push_ghost_to_webview, nxt)
                wx.CallAfter(self._set_kicad_status, f"KiCad Pilot: Placed {data.get('moved', parts_n)} parts — Tab to route")
            else:
                self._active_ghost = None
                wx.CallAfter(self._push_ghost_to_webview, None)
                rn = len(data.get("routed_nets") or [])
                status = f"KiCad Pilot: Routed {rn} nets" if (endpoint == "/tab/route" or data.get("action") == "route") else "KiCad Pilot: Placement complete"
                wx.CallAfter(self._set_kicad_status, status)

        threading.Thread(target=_worker, daemon=True).start()

    def _run_duplicate_tab(self, selected_refs: list[str] | None = None) -> None:
        """Trigger Tab+D channel duplication preview via POST /tab/duplicate."""
        if self._tab_busy:
            return
        refs = list(selected_refs) if selected_refs else _get_live_selected_refs()
        anchor = refs[0] if refs else ""
        busy_msg = f"Finding sibling channels{(' for ' + anchor) if anchor else ''}…"
        self._tab_busy = True
        wx.CallAfter(self._set_kicad_status, f"KiCad Pilot: {busy_msg}")
        wx.CallAfter(self._push_ghost_to_webview, {"processing": True, "message": busy_msg})

        def _worker():
            try:
                data = _post_json_response(
                    "/tab/duplicate",
                    {"selected_refs": refs or None},
                    timeout=10.0,
                )
            finally:
                self._tab_busy = False
            if self._destroyed or _app_exiting:
                return
            if not isinstance(data, dict) or not data.get("ok"):
                self._active_ghost = None
                wx.CallAfter(self._push_ghost_to_webview, None)
                wx.CallAfter(self._set_kicad_status, "KiCad Pilot: Channel duplication unavailable")
                return
            if data.get("stage") == "noop":
                self._stop_cursor_attach()
                self._active_ghost = None
                msg = str(data.get("message") or "No repeatable sibling channel")
                wx.CallAfter(self._push_ghost_to_webview, {"noop": True, "message": msg})
                wx.CallAfter(self._set_kicad_status, f"KiCad Pilot: {msg}")
                return
            nxt = {
                "has_suggestion": True,
                "suggestion_id": data.get("suggestion_id"),
                "stage": data.get("stage") or "previewed",
                "kind": data.get("kind") or "channel_replication",
                "anchor_ref": data.get("anchor_ref") or anchor,
                "summary": data.get("summary") or "",
                "parts": data.get("parts") or [],
                "moves": data.get("moves") or [],
                "snap_anchors": data.get("snap_anchors") or [],
                "anchor_pose": data.get("anchor_pose"),
                "remaining_channels": data.get("remaining_channels"),
                "channel_index": data.get("channel_index"),
                "total_channels": data.get("total_channels"),
                "cursor_attach": True,
                "local_nets": data.get("local_nets") or [],
            }
            self._active_ghost = nxt
            if nxt.get("moves"):
                wx.CallAfter(
                    self._start_cursor_attach,
                    list(nxt["moves"]),
                    immediate=True,
                    snap_anchors=list(nxt.get("snap_anchors") or []),
                    anchor_pose=nxt.get("anchor_pose"),
                )
            wx.CallAfter(self._push_ghost_to_webview, nxt)
            rem_left = int(nxt.get("remaining_channels") or 0) + 1
            wx.CallAfter(
                self._set_kicad_status,
                f"KiCad Pilot: Carrying 1 channel ({rem_left} left) — Left-Click/Enter stamp · R rotate · F flip · Right-Click/Esc cancel",
            )

        threading.Thread(target=_worker, daemon=True).start()

    def _run_smart_tab(self, selected_refs: list[str] | None = None) -> None:
        """Trigger Smart Tab (Space+Tab): Smart Place (before placement) OR Smart Route (when placed)."""
        if self._tab_busy:
            return
        ghost = self._active_ghost if isinstance(self._active_ghost, dict) else None
        refs = list(selected_refs) if selected_refs else _get_live_selected_refs()
        if ghost and refs:
            cl = {str(ghost.get("anchor_ref") or "")} | {str(r) for r in (ghost.get("parts") or [])}
            cl.discard("")
            if not set(refs).issubset(cl):
                ghost = None
        sid = (ghost.get("suggestion_id") or ghost.get("id")) if ghost else None
        anchor = str((ghost or {}).get("anchor_ref") or (refs[0] if refs else ""))
        is_route = bool(ghost and ghost.get("stage") == "placed")
        busy_msg = f"Smart {'routing' if is_route else 'placing'}{(' around ' + anchor) if anchor else ''}…"
        self._tab_busy = True
        wx.CallAfter(self._set_kicad_status, f"KiCad Pilot: {busy_msg}")
        wx.CallAfter(self._push_ghost_to_webview, {"processing": True, "message": busy_msg})

        def _worker():
            try:
                data = _post_json_response(
                    "/tab/smart",
                    {"suggestion_id": sid, "selected_refs": refs or None},
                    timeout=35.0,
                )
            finally:
                self._tab_busy = False
            if self._destroyed or _app_exiting:
                return
            if not isinstance(data, dict) or not data.get("ok"):
                err_txt = str((data or {}).get("error") or "Smart Tab unavailable")
                wx.CallAfter(self._push_ghost_to_webview, ghost)
                wx.CallAfter(self._set_kicad_status, f"KiCad Pilot: {err_txt}")
                return
            if data.get("action") == "smart_route" or data.get("stage") == "done":
                self._active_ghost = None
                wx.CallAfter(self._push_ghost_to_webview, None)
                rn = len(data.get("routed_nets") or [])
                wx.CallAfter(self._set_kicad_status, f"KiCad Pilot: Smart routed {rn} nets")
                return
            nxt = {
                **(ghost or {}),
                **data,
                "cursor_attach": False,
                "has_suggestion": True,
                "suggestion_id": data.get("suggestion_id") or sid,
                "stage": data.get("stage") or "previewed",
                "anchor_ref": data.get("anchor_ref") or anchor,
                "summary": data.get("summary") or "",
                "parts": data.get("parts") or [],
                "local_nets": data.get("local_nets") or [],
                "mode": data.get("mode") or "smart_llm",
            }
            self._active_ghost = nxt
            self._preview_started_ts = time.monotonic()
            wx.CallAfter(self._push_ghost_to_webview, nxt)
            wx.CallAfter(self._set_kicad_status, "KiCad Pilot: Smart preview ready — Enter to place, Esc/Click to cancel")

        threading.Thread(target=_worker, daemon=True).start()

    def _dismiss_active_ghost(self) -> None:
        if self._tab_busy:
            return
        ghost = self._active_ghost
        self._active_ghost = None
        sid = (ghost.get("suggestion_id") or ghost.get("id")) if isinstance(ghost, dict) else None
        wx.CallAfter(self._push_ghost_to_webview, None)

        def _worker():
            _post_json_response("/tab/cancel", {"suggestion_id": sid}, timeout=8.0)

        threading.Thread(target=_worker, daemon=True).start()

    def _read_schematic_ui_selection(self):
        """Inspect SchematicFrame status bar / inspector widgets for selected symbol refs & net names."""
        sch_refs = set()
        sch_nets = set()
        try:
            sch_frame = _find_frame_by_kind("schematic")
            if not _is_wx_alive(sch_frame):
                return sch_refs, sch_nets
            texts = []
            sb = sch_frame.GetStatusBar() if hasattr(sch_frame, "GetStatusBar") else None
            if _is_wx_alive(sb):
                for i in range(sb.GetFieldsCount()):
                    t = sb.GetStatusText(i) or ""
                    if t:
                        texts.append(t)
            for child in sch_frame.GetChildren():
                if not _is_wx_alive(child):
                    continue
                cls = child.GetClassName() if hasattr(child, "GetClassName") else ""
                if "MsgPanel" in cls or "StatusBar" in cls:
                    lbl = child.GetLabel() if hasattr(child, "GetLabel") else ""
                    if lbl:
                        texts.append(lbl)
            blob = " | ".join(texts)
            for m in re.finditer(r"\bReference[:\s]+([A-Za-z]+[0-9]+[A-Za-z0-9_]*)", blob):
                sch_refs.add(m.group(1))
            for m in re.finditer(r"\bNet[:\s]+([^\s|,;]+)", blob):
                n = m.group(1).strip("'\"")
                if n and n != "<no net>":
                    sch_nets.add(n)
        except Exception:
            pass
        return sch_refs, sch_nets

    def _push_selection(self, force: bool = False) -> None:
        if self._destroyed or not self._loaded or not _is_wx_alive(self._web):
            return
        try:
            refs_set = set()
            copper_by_net = {}
            board = _safe_get_board()

            if board is not None:
                if self._editor == "pcb" and not self._board_path:
                    fname = board.GetFileName() or ""
                    if fname:
                        self._board_path = fname
                # 1) Selected footprints & selected pads (captures BOTH PCB clicks AND Schematic pin/label cross-probing!)
                for fp in board.GetFootprints():
                    fref = fp.GetReference() or ""
                    if fp.IsSelected() and fref:
                        refs_set.add(fref)
                    for pad in fp.Pads():
                        if pad.IsSelected():
                            if fref:
                                refs_set.add(fref)
                            pnet = pad.GetNetname() or ""
                            if pnet and pnet not in copper_by_net:
                                copper_by_net[pnet] = [1, 0]
                # 2) Selected tracks & vias
                for item in board.GetTracks():
                    if not item.IsSelected():
                        continue
                    nname = item.GetNetname() or "unassigned"
                    rec = copper_by_net.setdefault(nname, [0, 0])
                    if isinstance(item, pcbnew.PCB_VIA):
                        rec[1] += 1
                    else:
                        rec[0] += 1
                # 3) Highlighted nets (captures Schematic wire/net cross-probing & ` net highlight!)
                try:
                    hl_codes = []
                    if hasattr(board, "GetHighLightNetCodes"):
                        hl_codes = list(board.GetHighLightNetCodes() or [])
                    elif hasattr(board, "GetHighLightNetCode"):
                        c = board.GetHighLightNetCode()
                        if c and c > 0:
                            hl_codes = [c]
                    net_info = board.GetNetInfo() if hl_codes else None
                    for code in hl_codes:
                        if code <= 0:
                            continue
                        ni = net_info.GetNetItem(code) if net_info else None
                        nname = ni.GetNetname() if ni else ""
                        if nname and nname not in copper_by_net:
                            copper_by_net[nname] = [1, 0]
                except Exception:
                    pass

            # 4) Schematic-native status bar / message panel fallback for schematic-only selections
            sch_refs, sch_nets = self._read_schematic_ui_selection()
            refs_set.update(sch_refs)
            for sn in sch_nets:
                if sn not in copper_by_net:
                    copper_by_net[sn] = [1, 0]

            refs = tuple(sorted(refs_set))
            copper_key = tuple(
                (net, cnts[0], cnts[1])
                for net, cnts in sorted(copper_by_net.items(), key=lambda kv: (-(kv[1][0] + kv[1][1]), kv[0]))
            )
            sig = (refs, copper_key)
            if not force and sig == self._last_sel:
                return
            self._last_sel = sig
            payload = {
                "refs": list(refs),
                "copper": [{"net": n, "tracks": t, "vias": v} for n, t, v in copper_key],
                "source": self._editor,
            }
            if not self._destroyed and _is_wx_alive(self._web):
                self._web.RunScript(
                    f"window.setSelectedItems && window.setSelectedItems({json.dumps(payload)});"
                )
            _post_json("/selection", payload, timeout=0.5, blocking=False)
            # Clear local cached suggestion when selection leaves the active cluster —
            # NEVER wipe an active unconfirmed placement or route preview (`previewed` / `route_previewed`)!
            if self._active_ghost:
                st_cur = str(self._active_ghost.get("stage") or "")
                if st_cur not in ("previewed", "route_previewed"):
                    cluster = {str(self._active_ghost.get("anchor_ref") or "")} | {
                        str(r) for r in (self._active_ghost.get("parts") or [])
                    }
                    if not refs_set or not refs_set.issubset(cluster):
                        self._active_ghost = None
        except Exception:
            pass


def _dock_in_frame(frame, pane_name: str, editor: str, toggle: bool = True) -> bool:
    if not _is_wx_alive(frame):
        return False
    aui_mgr = wx.aui.AuiManager.GetManager(frame)
    if aui_mgr is None:
        if toggle:
            win = wx.Frame(frame, title=f"AI Chat ({editor.upper()})", size=(360, 640))
            AIChatWebPanel(win, editor=editor)
            win.Show()
            return True
        return False

    pane = aui_mgr.GetPane(pane_name)
    if pane.IsOk():
        if toggle:
            showing = not pane.IsShown()
            pane.Show(showing)
            aui_mgr.Update()
            if showing and isinstance(pane.window, AIChatWebPanel):
                pane.window._finish_load(_is_server_up(), pane.window._initial_dark)
        return True

    panel = AIChatWebPanel(frame, editor=editor)
    pane_info = (
        wx.aui.AuiPaneInfo()
        .Name(pane_name)
        .Caption("AI Chat")
        .Left()
        .Layer(1)
        .Position(1)
        .BestSize(wx.Size(340, 620))
        .MinSize(wx.Size(220, 260))
        .Resizable(True)
        .CloseButton(True)
        .MaximizeButton(False)
        .Dockable(True)
        .Floatable(True)
    )
    aui_mgr.AddPane(panel, pane_info)
    aui_mgr.Update()
    return True


def _start_schematic_auto_docker(owner_frame=None) -> None:
    """Watch for Schematic/PCB Editor open & close transitions + bridge signals.

    Uses an ownerless `_SafeCallbackTimer` so closing `PcbFrame` or `SchematicFrame`
    (including clicking Discard Changes) can NEVER crash KiCad via a dangling timer owner!
    """
    global _sch_watcher_timer
    if _sch_watcher_timer is not None and not _sch_watcher_timer._stopped:
        return

    _state = {
        "auto_docked": False,
        "had_pcb": False,
        "last_board_path": None,
        "last_board_mtime_ns": 0,
        # Ignore reload requests that predate this KiCad session.
        "reload_id": _read_reload_request()[0],
        "editor_state_sig": None,
        "editor_state_written_at": 0.0,
    }

    def _publish_editor_state(sch_frame, has_sch: bool) -> bool:
        """Write .editor_state.json (on change, and every ~2 s as a liveness heartbeat). Returns dirty."""
        title = _sch_frame_title(sch_frame) if has_sch else ""
        dirty = bool(has_sch and _is_sch_title_dirty(title))
        bp = _state.get("last_board_path")
        project_dir = os.path.dirname(bp) if bp else None
        sig = (has_sch, dirty, title, project_dir)
        now = time.time()
        if sig != _state["editor_state_sig"] or now - _state["editor_state_written_at"] > 2.0:
            _write_json_atomic(
                _editor_state_path(),
                {
                    "version": 1,
                    "updated_at": now,
                    "pid": os.getpid(),
                    "project_dir": project_dir,
                    "schematic": {"open": has_sch, "dirty": dirty, "title": title},
                },
            )
            _state["editor_state_sig"] = sig
            _state["editor_state_written_at"] = now
        return dirty

    def _report_reload(status: str) -> None:
        _post_json("/dock-bridge/sch-reload-status", {"status": status, "pid": os.getpid()}, timeout=0.4)

    def _reload_and_report() -> None:
        if _trigger_schematic_revert() is False:
            _report_reload("menu_not_found")

    def _maybe_auto_reload(has_sch: bool, dirty: bool) -> None:
        """After an agent write/reject, reload the Schematic Editor — only when it has no unsaved edits."""
        rid, paths = _read_reload_request()
        if not rid or rid == _state["reload_id"]:
            return
        bp = _state.get("last_board_path")
        in_project = _paths_in_project(paths, os.path.dirname(bp) if bp else None)
        if not (AUTO_RELOAD_SCH and has_sch and in_project):
            _state["reload_id"] = rid
            return
        if dirty:
            # Edited between the agent's write and now: reloading would drop those edits.
            _state["reload_id"] = rid
            _report_reload("skipped_unsaved")
            return
        if _ui_is_busy():
            return  # retry on the next tick (request stays pending)
        _state["reload_id"] = rid
        wx.CallAfter(_reload_and_report)

    def _trigger_schematic_revert():
        """Invoke Schematic Editor's native File -> Revert menu item when explicitly requested by user."""
        # Returns True if Revert was dispatched, False if the menu item was not found, None if N/A.
        if _app_exiting:
            return None
        sch_f = _find_frame_by_kind("schematic")
        if not _is_wx_alive(sch_f):
            return None
        try:
            mb = sch_f.GetMenuBar() if hasattr(sch_f, "GetMenuBar") else None
            if mb is None:
                return False
            for i in range(mb.GetMenuCount()):
                menu = mb.GetMenu(i)
                for item in menu.GetMenuItems():
                    lbl = (item.GetItemLabelText() or "").strip().lower()
                    if lbl == "revert" or lbl.startswith("revert"):
                        evt = wx.CommandEvent(wx.wxEVT_MENU, item.GetId())
                        sch_f.GetEventHandler().ProcessEvent(evt)
                        return True
        except Exception:
            pass
        return False

    def _poll_bridge(has_sch: bool):
        if _app_exiting:
            return
        try:
            q = "1" if has_sch else "0"
            headers = {}
            tok = _read_session_token()
            if tok:
                headers[TOKEN_HEADER] = tok
            req = urllib.request.Request(f"{SERVER_URL}/dock-bridge/heartbeat?has_sch={q}", headers=headers)
            with urllib.request.urlopen(req, timeout=0.4) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                if data.get("toggle_schematic") and not _app_exiting:
                    def _do_toggle():
                        if _app_exiting:
                            return
                        sch_f = _find_frame_by_kind("schematic")
                        if _is_wx_alive(sch_f):
                            _dock_in_frame(sch_f, SCH_PANE_NAME, editor="schematic", toggle=True)
                    wx.CallAfter(_do_toggle)
                if data.get("reload_schematic") and not _app_exiting:
                    wx.CallAfter(_trigger_schematic_revert)
        except Exception:
            pass

    def _check():
        if _app_exiting:
            return
        try:
            if not wx.GetTopLevelWindows():
                _stop_all_timers()
                return
        except Exception:
            _stop_all_timers()
            return

        # Track PCB Editor lifecycle even if the user didn't dock the AI Chat pane in PCB Editor!
        pcb_frame = _find_frame_by_kind("pcb")
        has_pcb = _is_wx_alive(pcb_frame)
        if has_pcb:
            bp = _get_live_board_path()
            if bp:
                _state["last_board_path"] = bp
                _state["last_board_mtime_ns"] = _stat_mtime_ns(bp)
            if not _state["had_pcb"]:
                _state["had_pcb"] = True
                _post_json(
                    "/board/lifecycle",
                    {
                        "event": "opened",
                        "editor": "pcb",
                        "board_path": _state["last_board_path"],
                        "board_mtime_ns": _state["last_board_mtime_ns"],
                        "pid": os.getpid(),
                    },
                    timeout=0.4,
                    blocking=False,
                )
        elif _state["had_pcb"]:
            _state["had_pcb"] = False
            bp = _state["last_board_path"]
            cur_mtime = _stat_mtime_ns(bp)
            prev_mtime = _state["last_board_mtime_ns"]
            saved = bool(prev_mtime and cur_mtime and cur_mtime > prev_mtime)
            _post_json(
                "/board/lifecycle",
                {
                    "event": "closed",
                    "editor": "pcb",
                    "board_path": bp,
                    "board_mtime_ns": cur_mtime,
                    "pre_close_mtime_ns": prev_mtime,
                    "saved": saved,
                    "discarded": not saved,
                    "pid": os.getpid(),
                },
                timeout=0.4,
                blocking=False,
            )

        sch_frame = _find_frame_by_kind("schematic")
        has_sch = _is_wx_alive(sch_frame) and sch_frame.IsShown()
        if _HAS_WEBVIEW and has_sch and not _state["auto_docked"]:
            _state["auto_docked"] = True
            _dock_in_frame(sch_frame, SCH_PANE_NAME, editor="schematic", toggle=False)
        elif not _is_wx_alive(sch_frame):
            _state["auto_docked"] = False
        try:
            sch_dirty = _publish_editor_state(sch_frame, has_sch)
            _maybe_auto_reload(has_sch, sch_dirty)
        except Exception:
            pass
        threading.Thread(target=_poll_bridge, args=(has_sch,), daemon=True).start()

    _sch_watcher_timer = _SafeCallbackTimer(_check)
    _sch_watcher_timer.Start(800)


class AIChatDockPlugin(pcbnew.ActionPlugin):
    def defaults(self) -> None:
        self.name = "AI Chat"
        self.category = "AI Chat"
        self.description = "Dock the AI Chat panel inside KiCad PCB Editor (and auto-dock in Schematic Editor)"
        self.show_toolbar_button = True
        icon_cand = os.path.join(os.path.dirname(os.path.abspath(__file__)), "icon.png")
        if os.path.isfile(icon_cand):
            self.icon_file_name = icon_cand

    def Run(self) -> None:
        if not _HAS_WEBVIEW:
            wx.MessageBox(_MISSING_WEBVIEW_MSG, "AI Chat — Missing wx.html2", wx.OK | wx.ICON_WARNING)
            return
        pcb_frame = _find_frame_by_kind("pcb")
        if not _is_wx_alive(pcb_frame):
            wx.MessageBox("Could not locate KiCad PCB Editor window.", "AI Chat")
            return
        _dock_in_frame(pcb_frame, PCB_PANE_NAME, editor="pcb", toggle=True)
        _start_schematic_auto_docker(pcb_frame)
        sch_frame = _find_frame_by_kind("schematic")
        if _is_wx_alive(sch_frame):
            _dock_in_frame(sch_frame, SCH_PANE_NAME, editor="schematic", toggle=False)


class AIChatSchematicDockPlugin(pcbnew.ActionPlugin):
    def defaults(self) -> None:
        self.name = "AI Chat (Toggle Schematic Dock)"
        self.category = "AI Chat"
        self.description = "Dock or toggle the shared AI Chat panel inside KiCad's Schematic Editor"
        self.show_toolbar_button = False

    def Run(self) -> None:
        if not _HAS_WEBVIEW:
            wx.MessageBox(_MISSING_WEBVIEW_MSG, "AI Chat — Missing wx.html2", wx.OK | wx.ICON_WARNING)
            return
        sch_frame = _find_frame_by_kind("schematic")
        if not _is_wx_alive(sch_frame):
            wx.MessageBox(
                "Open KiCad's Schematic Editor first, then click this again (or it will auto-dock once opened).",
                "AI Chat",
            )
            return
        _dock_in_frame(sch_frame, SCH_PANE_NAME, editor="schematic", toggle=True)


class AIChatCmdKPlugin(pcbnew.ActionPlugin):
    """Tool helper for launching the floating Cmd+K inline command bar across macOS, Windows, and Linux."""

    def defaults(self) -> None:
        self.name = "AI Chat: Cmd+K Inline Edit"
        self.category = "AI Chat"
        self.description = "Open the fast selection-scoped Cmd+K inline command bar over KiCad PCB Editor"
        self.show_toolbar_button = False

    def Run(self) -> None:
        pcb_frame = _find_frame_by_kind("pcb")
        _open_cmdk_dialog(pcb_frame if _is_wx_alive(pcb_frame) else None, _get_live_selected_refs())


AIChatDockPlugin().register()
AIChatSchematicDockPlugin().register()
AIChatCmdKPlugin().register()
try:
    wx.CallAfter(_start_schematic_auto_docker)
except Exception:
    pass
