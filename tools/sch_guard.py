"""Guard for writing `.kicad_sch` files while KiCad's Schematic Editor may have them open.

Schematic tools edit `.kicad_sch` text on disk, but Eeschema keeps its own in-memory copy.
Writing underneath an editor that has unsaved edits loses work either way:

* the agent edits the stale on-disk version, so a later File -> Revert throws away the
  user's unsaved edits, or
* the user saves (Ctrl+S) and silently overwrites the agent's edit.

Every KiCad instance running the KiCad Pilot plugin publishes its Schematic Editor state to
``.editor_state/<pid>.json`` in the install directory (open / unsaved, derived from the
``*`` KiCad puts in the window title, plus the active project directory). This module:

* refuses schematic writes while any instance covering the file reports unsaved changes,
  or while an instance that had the schematic open stopped reporting but is still alive
  (UI frozen; state unknown) -> ``SchematicBusyError``;
* when no instance covers the file (plugin not running, e.g. MCP from a plain CLI), falls
  back to KiCad's autosave file as evidence of unsaved edits, otherwise allows the write
  with a warning;
* refuses Reject/restore writes when the file no longer matches what the agent wrote
  (``SchematicConflictError``), so edits saved later are never clobbered;
* records successful writes in ``.sch_reload_request.json`` so the plugin can reload the
  (clean) editor automatically.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Iterable, Mapping

INSTALL_DIR = Path(__file__).resolve().parent.parent
_DATA_DIR_ENV = os.environ.get("KICAD_PILOT_DATA_DIR", "").strip()
DATA_DIR = (
    Path(_DATA_DIR_ENV).expanduser()
    if _DATA_DIR_ENV
    else ((Path.home() / ".kicad-pilot") if (INSTALL_DIR.name == "backend" or "3rdparty" in INSTALL_DIR.parts) else INSTALL_DIR)
)
STATE_DIR = DATA_DIR / ".editor_state"
RELOAD_REQUEST_FILE = DATA_DIR / ".sch_reload_request.json"
# The plugin refreshes its state every ~0.8-2 s; older data is not trusted.
STATE_MAX_AGE_S = 6.0
# Beyond this, a silent instance is treated as gone even if its PID exists (crash + PID reuse).
STATE_DEAD_AFTER_S = 120.0

SAVE_HINT = (
    "Save the schematic in KiCad's Schematic Editor (Ctrl+S) or discard your edits there, then retry."
)


class SchematicGuardError(RuntimeError):
    """Base class: a schematic write was refused to protect the user's work."""

    code = "schematic_guard"


class SchematicBusyError(SchematicGuardError):
    code = "schematic_unsaved_in_editor"


class SchematicConflictError(SchematicGuardError):
    code = "schematic_changed_since_agent_edit"


def guard_error_payload(exc: SchematicGuardError) -> dict:
    return {"status": "error", "error": str(exc), "code": exc.code}


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------

def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_hash(path: Path) -> str | None:
    """Hash of the file as read in text mode (same convention as the change journal)."""
    try:
        return text_hash(Path(path).read_text(encoding="utf-8"))
    except OSError:
        return None


# ---------------------------------------------------------------------------
# Editor state (one file per KiCad process)
# ---------------------------------------------------------------------------

def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform.startswith("win"):
        # NB: os.kill(pid, 0) on Windows sends CTRL_C_EVENT, never use it as a probe.
        try:
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.restype = wintypes.HANDLE
            handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
            if not handle:
                return ctypes.get_last_error() == 5  # ACCESS_DENIED -> exists
            try:
                code = wintypes.DWORD()
                if kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                    return code.value == 259  # STILL_ACTIVE
                return True
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return True  # cannot tell: assume alive (safer)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def read_editor_states(max_age_s: float = STATE_MAX_AGE_S) -> list[dict]:
    """All published editor states, each annotated with ``_fresh`` and ``_alive``."""
    out: list[dict] = []
    try:
        files = list(STATE_DIR.glob("*.json"))
    except OSError:
        return out
    now = time.time()
    for f in files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or not isinstance(data.get("schematic"), dict):
            continue
        try:
            age = now - float(data.get("updated_at") or 0)
            pid = int(data.get("pid") or 0)
        except (TypeError, ValueError):
            continue
        data["_fresh"] = -5 <= age <= max_age_s
        data["_alive"] = data["_fresh"] or (age <= STATE_DEAD_AFTER_S and _pid_alive(pid))
        out.append(data)
    return out


def _covers(state: dict, path: Path) -> bool:
    root = state.get("project_dir")
    if not root:
        return True  # project unknown: be conservative
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
        return True
    except (ValueError, OSError):
        return False


def _autosave_newer_than(path: Path) -> Path | None:
    """KiCad (6-9) writes `_autosave-<name>` next to the file when unsaved edits were auto-saved."""
    p = Path(path)
    cand = p.with_name(f"_autosave-{p.name}")
    try:
        if cand.exists() and cand.stat().st_mtime > p.stat().st_mtime:
            return cand
    except OSError:
        pass
    return None


def check_schematic_writable(paths: Iterable[Path | str]) -> list[str]:
    """Raise SchematicBusyError if writing ``paths`` could clobber unsaved editor work.

    Returns human-readable warnings for the (allowed) write.
    """
    paths = [Path(p) for p in paths]
    if not paths:
        return []
    states = read_editor_states()
    warnings: list[str] = []
    uncovered: list[Path] = []
    for p in paths:
        covering = [s for s in states if s["_alive"] and _covers(s, p)]
        if not any(s["_fresh"] for s in covering):
            uncovered.append(p)
        for s in covering:
            sch = s["schematic"]
            if not sch.get("open"):
                continue
            if not s["_fresh"]:
                raise SchematicBusyError(
                    "KiCad is running with the Schematic Editor open but is not responding, so it cannot be "
                    f"verified that {p.name} has no unsaved edits. The agent did not write to it; retry in a moment."
                )
            if sch.get("dirty"):
                raise SchematicBusyError(
                    "KiCad's Schematic Editor has unsaved changes, so the agent did not write to the "
                    f"schematic (it would overwrite or lose them). {SAVE_HINT}"
                )
            note = "Schematic Editor is open; KiCad Pilot reloads it (File -> Revert) to show the change."
            if note not in warnings:
                warnings.append(note)

    for p in uncovered:
        auto = _autosave_newer_than(p)
        if auto is not None:
            raise SchematicBusyError(
                f"{p.name} has newer unsaved edits in KiCad (found {auto.name}), so the agent did not write "
                f"to it. {SAVE_HINT}"
            )
    if uncovered:
        warnings.append(
            "Could not verify whether KiCad's Schematic Editor has unsaved changes (KiCad Pilot plugin not "
            "running for this project). If the schematic is open, save it before further edits and use "
            "File -> Revert to reload."
        )
    return warnings


# ---------------------------------------------------------------------------
# Writes
# ---------------------------------------------------------------------------

def _atomic_write_text(path: Path, text: str) -> None:
    """Write via temp file + replace so Eeschema never reads a half-written file.

    Follows symlinks, refuses read-only files (like ``write_text`` would), keeps mode bits,
    and retries ``os.replace`` briefly on Windows sharing violations (AV, sync clients).
    """
    target = Path(os.path.realpath(path))
    if target.exists() and not os.access(target, os.W_OK):
        raise PermissionError(f"{target} is read-only")
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:6]}.tmp")
    try:
        # Text mode on purpose: identical newline handling to the previous `write_text` calls.
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
        if target.exists():
            try:
                shutil.copymode(target, tmp)
            except OSError:
                pass
        for attempt in range(10):
            try:
                os.replace(tmp, target)
                break
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.05)
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def request_editor_reload(paths: Iterable[Path | str], reason: str = "agent_write") -> None:
    """Ask the plugin to reload the Schematic Editor (it only does so when the editor is clean)."""
    payload = {
        "id": uuid.uuid4().hex,
        "paths": [str(p) for p in paths],
        "reason": reason,
        "at": time.time(),
    }
    try:
        _atomic_write_text(RELOAD_REQUEST_FILE, json.dumps(payload))
    except OSError:
        pass


def write_schematic(path: Path | str, text: str, *, check: bool = True, notify: bool = True) -> list[str]:
    """Guarded replacement for ``Path.write_text`` on project `.kicad_sch` files."""
    p = Path(path)
    warnings = check_schematic_writable([p]) if check else []
    _atomic_write_text(p, text)
    if notify:
        request_editor_reload([p])
    return warnings


def restore_schematic_files(
    before_texts: Mapping[str, str],
    expected_after_hashes: Mapping[str, str] | None = None,
    *,
    reason: str = "reject",
) -> int:
    """Reject/undo: write ``before_texts`` back, all-or-nothing.

    Every file is validated first: the editor must not have unsaved changes, and if an
    expected post-agent hash is known the file on disk must still match it.  Files without a
    recorded hash (older journals) are restored as before.  If a write fails midway, files
    already written are rolled back.
    """
    if not before_texts:
        return 0
    expected_after_hashes = expected_after_hashes or {}
    paths = [Path(p) for p in before_texts]
    check_schematic_writable(paths)
    conflicts: list[str] = []
    for p in paths:
        want = expected_after_hashes.get(str(p))
        if not want or not p.exists():
            continue
        cur = file_hash(p)
        if cur != want and cur != text_hash(before_texts[str(p)]):
            conflicts.append(p.name)
    if conflicts:
        raise SchematicConflictError(
            f"{', '.join(conflicts)} changed after the agent's edit (saved in KiCad or edited by another "
            "change), so it was not reverted to avoid overwriting that work. Revert it manually from "
            ".sch_backups/ or reject the later changes first."
        )
    originals: dict[Path, str | None] = {}
    for p in paths:
        try:
            originals[p] = p.read_text(encoding="utf-8") if p.exists() else None
        except OSError:
            originals[p] = None
    written: list[Path] = []
    try:
        for p in paths:
            _atomic_write_text(p, before_texts[str(p)])
            written.append(p)
    except Exception:
        for p in written:
            if originals.get(p) is not None:
                try:
                    _atomic_write_text(p, originals[p])  # type: ignore[arg-type]
                except Exception:
                    pass
        raise
    request_editor_reload(paths, reason=reason)
    return len(paths)
