"""Regression tests: schematic tools must not write `.kicad_sch` under an Eeschema with unsaved edits,
and Reject must not clobber edits saved after the agent's change."""

from __future__ import annotations

import hashlib
import importlib
import importlib.abc
import importlib.machinery
import json
import sys
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Provide permissive stub modules for optional heavy deps that are not installed."""

    PREFIXES = ("kipy", "mcp", "scipy", "shapely")

    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in self.PREFIXES:
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        mod = _AnyModule(spec.name)
        mod.__path__ = []
        return mod

    def exec_module(self, module):
        pass


class _AnyMeta(type):
    """Class-level permissive stub: attribute access, calls, iteration, arithmetic all succeed."""

    def __getattr__(cls, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _make_any(name)

    def __call__(cls, *a, **k):
        if len(a) == 1 and callable(a[0]) and not k:
            return a[0]  # decorator usage
        return super().__call__()

    def __iter__(cls):
        return iter(())

    def __or__(cls, other):
        return cls

    __ror__ = __or__


def _make_any(name: str = "Any"):
    return _AnyMeta(name, (_AnyBase,), {})


class _AnyBase:
    def __init__(self, *a, **k):
        pass

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _make_any(name)()

    def __call__(self, *a, **k):
        return _make_any()()

    def __iter__(self):
        return iter(())

    def __bool__(self):
        return False

    def _num(self, *a):
        return 0.0

    __add__ = __radd__ = __sub__ = __rsub__ = __mul__ = __rmul__ = __truediv__ = __rtruediv__ = _num
    __float__ = _num

    def __int__(self):
        return 0


class _AnyModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _make_any(name)



def _install_stubs_for_missing_heavy_deps() -> None:
    """Without KiCad/MCP deps installed (e.g. CI lint box) stub them so project modules import."""
    missing = []
    for name in _StubFinder.PREFIXES:
        try:
            importlib.import_module(name)
        except Exception:
            missing.append(name)
    if missing:
        finder = _StubFinder()
        finder.PREFIXES = tuple(missing)
        sys.meta_path.insert(0, finder)


_install_stubs_for_missing_heavy_deps()

from tools import sch_guard  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@pytest.fixture()
def guard_env(tmp_path, monkeypatch):
    state_dir = tmp_path / ".editor_state"
    reload_req = tmp_path / ".sch_reload_request.json"
    monkeypatch.setattr(sch_guard, "STATE_DIR", state_dir)
    monkeypatch.setattr(sch_guard, "RELOAD_REQUEST_FILE", reload_req)
    proj = tmp_path / "proj"
    proj.mkdir()
    sch = proj / "board.kicad_sch"
    sch.write_text("(kicad_sch (version 1))\n", encoding="utf-8")

    def set_state(open_=True, dirty=False, project_dir=str(proj), age=0.0, pid=None):
        import os

        pid = os.getpid() if pid is None else pid
        state_dir.mkdir(exist_ok=True)
        (state_dir / f"{pid}.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "updated_at": time.time() - age,
                    "pid": pid,
                    "project_dir": project_dir,
                    "schematic": {"open": open_, "dirty": dirty, "title": ("*" if dirty else "") + "board"},
                }
            ),
            encoding="utf-8",
        )

    return types.SimpleNamespace(state_dir=state_dir, reload=reload_req, proj=proj, sch=sch, set_state=set_state)


def _seq(path: Path) -> int:
    """Number of distinct reload requests observed so far (tracked via request ids)."""
    try:
        rid = json.loads(path.read_text(encoding="utf-8"))["id"]
    except OSError:
        return 0
    _seen_ids.setdefault(str(path), [])
    if rid not in _seen_ids[str(path)]:
        _seen_ids[str(path)].append(rid)
    return len(_seen_ids[str(path)])


_seen_ids: dict = {}


def _h(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# sch_guard: writes
# ---------------------------------------------------------------------------

def test_write_refused_when_editor_has_unsaved_changes(guard_env) -> None:
    guard_env.set_state(dirty=True)
    before = guard_env.sch.read_text(encoding="utf-8")
    with pytest.raises(sch_guard.SchematicBusyError):
        sch_guard.write_schematic(guard_env.sch, "(kicad_sch (agent))\n")
    assert guard_env.sch.read_text(encoding="utf-8") == before
    assert _seq(guard_env.reload) == 0


def test_write_allowed_when_editor_open_and_saved_and_requests_reload(guard_env) -> None:
    guard_env.set_state(dirty=False)
    warnings = sch_guard.write_schematic(guard_env.sch, "(kicad_sch (agent))\n")
    assert guard_env.sch.read_text(encoding="utf-8") == "(kicad_sch (agent))\n"
    assert any("reload" in w for w in warnings)
    assert _seq(guard_env.reload) == 1
    sch_guard.write_schematic(guard_env.sch, "(kicad_sch (agent2))\n")
    assert _seq(guard_env.reload) == 2


def test_dirty_editor_for_other_project_does_not_block(guard_env, tmp_path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    guard_env.set_state(dirty=True, project_dir=str(other))
    sch_guard.write_schematic(guard_env.sch, "(kicad_sch (agent))\n")
    assert "agent" in guard_env.sch.read_text(encoding="utf-8")


def test_stale_state_falls_back_to_autosave_evidence(guard_env) -> None:
    guard_env.set_state(dirty=True, age=60, pid=2**22 + 12345)  # stale + dead process -> ignored
    warnings = sch_guard.write_schematic(guard_env.sch, "(kicad_sch (agent))\n")
    assert any("Could not verify" in w for w in warnings)

    autosave = guard_env.sch.with_name(f"_autosave-{guard_env.sch.name}")
    autosave.write_text("(kicad_sch (user unsaved))\n", encoding="utf-8")
    newer = guard_env.sch.stat().st_mtime + 5
    import os

    os.utime(autosave, (newer, newer))
    with pytest.raises(sch_guard.SchematicBusyError):
        sch_guard.write_schematic(guard_env.sch, "(kicad_sch (agent2))\n")


def test_write_keeps_text_mode_newline_semantics(guard_env, tmp_path) -> None:
    guard_env.set_state(dirty=False)
    text = "(kicad_sch\n\t(a)\n)\n"
    ref = tmp_path / "ref.kicad_sch"
    ref.write_text(text, encoding="utf-8")
    sch_guard.write_schematic(guard_env.sch, text)
    assert guard_env.sch.read_bytes() == ref.read_bytes()
    assert not list(guard_env.proj.glob("*.tmp"))


# ---------------------------------------------------------------------------
# sch_guard: Reject / restore
# ---------------------------------------------------------------------------

def test_restore_when_file_still_matches_agent_write(guard_env) -> None:
    guard_env.set_state(dirty=False)
    before, after = "(kicad_sch (before))\n", "(kicad_sch (after))\n"
    guard_env.sch.write_text(after, encoding="utf-8")
    n = sch_guard.restore_schematic_files({str(guard_env.sch): before}, {str(guard_env.sch): _h(after)})
    assert n == 1 and guard_env.sch.read_text(encoding="utf-8") == before
    assert _seq(guard_env.reload) == 1


def test_restore_refused_when_user_saved_later_all_or_nothing(guard_env) -> None:
    guard_env.set_state(dirty=False)
    sch2 = guard_env.proj / "sub.kicad_sch"
    before, after = "(kicad_sch (before))\n", "(kicad_sch (after))\n"
    guard_env.sch.write_text(after, encoding="utf-8")
    sch2.write_text("(kicad_sch (user saved later))\n", encoding="utf-8")
    with pytest.raises(sch_guard.SchematicConflictError) as ei:
        sch_guard.restore_schematic_files(
            {str(guard_env.sch): before, str(sch2): before},
            {str(guard_env.sch): _h(after), str(sch2): _h(after)},
        )
    assert "sub.kicad_sch" in str(ei.value)
    # Nothing written, not even the file that would have matched.
    assert guard_env.sch.read_text(encoding="utf-8") == after
    assert "user saved later" in sch2.read_text(encoding="utf-8")


def test_restore_refused_when_editor_dirty(guard_env) -> None:
    guard_env.set_state(dirty=True)
    after = "(kicad_sch (after))\n"
    guard_env.sch.write_text(after, encoding="utf-8")
    with pytest.raises(sch_guard.SchematicBusyError):
        sch_guard.restore_schematic_files({str(guard_env.sch): "(b)\n"}, {str(guard_env.sch): _h(after)})
    assert guard_env.sch.read_text(encoding="utf-8") == after


def test_restore_is_idempotent_and_backward_compatible(guard_env) -> None:
    guard_env.set_state(dirty=False)
    before = "(kicad_sch (before))\n"
    guard_env.sch.write_text(before, encoding="utf-8")
    # Already reverted: current == before -> accepted.
    sch_guard.restore_schematic_files({str(guard_env.sch): before}, {str(guard_env.sch): _h("(x)\n")})
    # Old journal entries without hashes are restored as before.
    guard_env.sch.write_text("(kicad_sch (whatever))\n", encoding="utf-8")
    sch_guard.restore_schematic_files({str(guard_env.sch): before}, {})
    assert guard_env.sch.read_text(encoding="utf-8") == before


def test_stale_state_of_live_process_with_open_editor_refuses(guard_env) -> None:
    # KiCad UI frozen (> STATE_MAX_AGE_S) but process alive: cannot verify -> refuse.
    guard_env.set_state(dirty=False, age=30)  # our own pid is alive
    with pytest.raises(sch_guard.SchematicBusyError):
        sch_guard.write_schematic(guard_env.sch, "(kicad_sch (agent))\n")


def test_very_old_state_is_ignored_even_if_pid_alive(guard_env) -> None:
    guard_env.set_state(dirty=True, age=sch_guard.STATE_DEAD_AFTER_S + 30)  # crash + pid reuse
    warnings = sch_guard.write_schematic(guard_env.sch, "(kicad_sch (agent))\n")
    assert any("Could not verify" in w for w in warnings)


def test_any_instance_with_unsaved_edits_blocks(guard_env) -> None:
    import os

    guard_env.set_state(dirty=False, pid=os.getpid())
    guard_env.set_state(dirty=True, pid=os.getppid())  # second KiCad on the same project
    with pytest.raises(sch_guard.SchematicBusyError):
        sch_guard.write_schematic(guard_env.sch, "(kicad_sch (agent))\n")


def test_instance_on_other_project_does_not_cover_file(guard_env, tmp_path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    guard_env.set_state(dirty=False, project_dir=str(other))
    autosave = guard_env.sch.with_name(f"_autosave-{guard_env.sch.name}")
    autosave.write_text("x", encoding="utf-8")
    import os

    newer = guard_env.sch.stat().st_mtime + 5
    os.utime(autosave, (newer, newer))
    # Not covered by a fresh state -> autosave fallback still applies.
    with pytest.raises(sch_guard.SchematicBusyError):
        sch_guard.write_schematic(guard_env.sch, "(kicad_sch (agent))\n")


def test_write_follows_symlink_and_refuses_read_only(guard_env, tmp_path) -> None:
    import os
    import stat

    guard_env.set_state(dirty=False)
    if os.name == "posix":
        link = guard_env.proj / "link.kicad_sch"
        link.symlink_to(guard_env.sch)
        sch_guard.write_schematic(link, "(kicad_sch (via link))\n")
        assert link.is_symlink() and "via link" in guard_env.sch.read_text(encoding="utf-8")
        if os.geteuid() != 0:
            guard_env.sch.chmod(stat.S_IRUSR)
            try:
                with pytest.raises(PermissionError):
                    sch_guard.write_schematic(guard_env.sch, "(kicad_sch (ro))\n")
            finally:
                guard_env.sch.chmod(stat.S_IRUSR | stat.S_IWUSR)


def test_restore_rolls_back_on_midway_failure(guard_env, monkeypatch) -> None:
    guard_env.set_state(dirty=False)
    sch2 = guard_env.proj / "sub.kicad_sch"
    guard_env.sch.write_text("(a after)\n", encoding="utf-8")
    sch2.write_text("(b after)\n", encoding="utf-8")
    real = sch_guard._atomic_write_text
    calls = {"n": 0}

    def flaky(path, text):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("disk full")
        return real(path, text)

    monkeypatch.setattr(sch_guard, "_atomic_write_text", flaky)
    with pytest.raises(OSError):
        sch_guard.restore_schematic_files({str(guard_env.sch): "(a before)\n", str(sch2): "(b before)\n"})
    assert guard_env.sch.read_text(encoding="utf-8") == "(a after)\n"
    assert sch2.read_text(encoding="utf-8") == "(b after)\n"


# ---------------------------------------------------------------------------
# Integration with mcp_server wrapper and snapshots (heavy deps stubbed if absent)
# ---------------------------------------------------------------------------

@pytest.fixture()
def heavy_modules():
    try:
        snapshots = importlib.import_module("tools.snapshots")
        mcp_server = importlib.import_module("mcp_server")
    except Exception as exc:  # pragma: no cover - environment specific
        pytest.skip(f"cannot import project modules here: {exc}")
    return types.SimpleNamespace(snapshots=snapshots, mcp_server=mcp_server)


def _wrapped(mcp_server, monkeypatch, guard_env, fn):
    calls = {"tool": 0, "journal": []}

    def tool(*a, **k):
        calls["tool"] += 1
        return fn(*a, **k)

    tool.__name__ = fn.__name__
    tool.__signature__ = __import__("inspect").signature(fn)
    sheets = {str(guard_env.sch): guard_env.sch.read_text(encoding="utf-8")}
    monkeypatch.setattr(mcp_server, "capture_schematic_snapshot", lambda: {
        p: Path(p).read_text(encoding="utf-8") for p in sheets
    })
    monkeypatch.setenv("KICAD_PILOT_PLAN_STATE_FILE", str(guard_env.state_dir / "plan_state.json"))
    monkeypatch.setattr(mcp_server, "capture_board_snapshot", lambda: None)
    monkeypatch.setattr(mcp_server, "append_journal_entry", lambda name, rev: calls["journal"].append((name, rev)))
    return mcp_server._wrap_with_journal(tool), calls


def test_wrapper_refuses_before_running_tool_when_dirty(heavy_modules, guard_env, monkeypatch) -> None:
    guard_env.set_state(dirty=True)

    def move_schematic_circuit(references: list, dx_mm: float = 0.0) -> str:
        sch_guard.write_schematic(guard_env.sch, "(kicad_sch (moved))\n")
        return json.dumps({"status": "ok"})

    wrapped, calls = _wrapped(heavy_modules.mcp_server, monkeypatch, guard_env, move_schematic_circuit)
    out = json.loads(wrapped(references=["R1"]))
    assert out["status"] == "error" and out["code"] == "schematic_unsaved_in_editor"
    assert calls["tool"] == 0 and calls["journal"] == []
    assert "moved" not in guard_env.sch.read_text(encoding="utf-8")


def test_wrapper_runs_and_journals_when_clean(heavy_modules, guard_env, monkeypatch) -> None:
    guard_env.set_state(dirty=False)

    def move_schematic_circuit(references: list, dx_mm: float = 0.0) -> str:
        sch_guard.write_schematic(guard_env.sch, "(kicad_sch (moved))\n")
        return json.dumps({"status": "ok"})

    wrapped, calls = _wrapped(heavy_modules.mcp_server, monkeypatch, guard_env, move_schematic_circuit)
    out = json.loads(wrapped(references=["R1"]))
    assert out["status"] == "ok" and out["schematic_editor_notes"]
    (name, rev), = calls["journal"]
    assert rev["schematic_after_hashes"][str(guard_env.sch)] == _h("(kicad_sch (moved))\n")


def test_wrapper_lets_staged_pin_swaps_through_but_blocks_direct_write(heavy_modules, guard_env, monkeypatch) -> None:
    guard_env.set_state(dirty=True)

    def apply_pin_swaps(reference: str, pin_reassignments: list, update_schematic: bool = True,
                        update_pcb: bool = True, reroute: bool = True, allow_locked_override: bool = False,
                        stage_schematic: bool = True) -> str:
        return json.dumps({"status": "ok"})

    wrapped, calls = _wrapped(heavy_modules.mcp_server, monkeypatch, guard_env, apply_pin_swaps)
    assert json.loads(wrapped(reference="U1", pin_reassignments=[]))["status"] == "ok"
    assert calls["tool"] == 1
    out = json.loads(wrapped(reference="U1", pin_reassignments=[], stage_schematic=False))
    assert out["code"] == "schematic_unsaved_in_editor" and calls["tool"] == 1


def test_wrapper_turns_midway_guard_error_into_json_and_still_journals(heavy_modules, guard_env, monkeypatch) -> None:
    guard_env.set_state(dirty=False)

    def rename_schematic_net_labels(old_net: str, new_net: str) -> str:
        sch_guard.write_schematic(guard_env.sch, "(kicad_sch (renamed))\n")
        guard_env.set_state(dirty=True)  # user starts editing mid-tool
        sch_guard.write_schematic(guard_env.sch, "(kicad_sch (renamed2))\n")
        return "unreachable"

    wrapped, calls = _wrapped(heavy_modules.mcp_server, monkeypatch, guard_env, rename_schematic_net_labels)
    out = json.loads(wrapped(old_net="A", new_net="B"))
    assert out["code"] == "schematic_unsaved_in_editor"
    assert calls["journal"], "partial write must still be journaled so it can be rejected"


def test_reject_conflict_is_refused_before_touching_pcb(heavy_modules, guard_env, monkeypatch) -> None:
    snapshots = heavy_modules.snapshots
    guard_env.set_state(dirty=False)
    guard_env.sch.write_text("(kicad_sch (user saved later))\n", encoding="utf-8")

    def boom():
        raise AssertionError("PCB must not be touched")

    monkeypatch.setattr(snapshots, "connect", boom)
    change = {
        "revert": {
            "schematic_files": {str(guard_env.sch): "(kicad_sch (before))\n"},
            "schematic_after_hashes": {str(guard_env.sch): _h("(kicad_sch (agent))\n")},
            "pad_net_restore": {"U1": {"1": "GND"}},
        }
    }
    res = snapshots.apply_revert_on_board(change)
    assert res["ok"] is False and res["code"] == "schematic_changed_since_agent_edit"
    assert "user saved later" in guard_env.sch.read_text(encoding="utf-8")


def test_discarded_restore_raises_only_for_explicit_reject(heavy_modules, guard_env, monkeypatch) -> None:
    snapshots = heavy_modules.snapshots
    guard_env.set_state(dirty=True)
    after = "(kicad_sch (agent))\n"
    guard_env.sch.write_text(after, encoding="utf-8")
    change = {
        "revert": {
            "schematic_files": {str(guard_env.sch): "(kicad_sch (before))\n"},
            "schematic_after_hashes": {str(guard_env.sch): _h(after)},
            "pad_net_restore": {"U1": {"1": "GND"}},
        }
    }
    assert snapshots.restore_discarded_schematic_if_unmodified(change) == 0  # auto reconcile: silent
    with pytest.raises(sch_guard.SchematicBusyError):
        snapshots.restore_discarded_schematic_if_unmodified(change, raise_on_guard=True)
    assert guard_env.sch.read_text(encoding="utf-8") == after


def test_preview_swap_on_temp_copy_is_unguarded(heavy_modules, guard_env, tmp_path, monkeypatch) -> None:
    codesign = importlib.import_module("tools.codesign")
    guard_env.set_state(dirty=True, project_dir=None)  # would block any guarded write
    tmp_sch = tmp_path / "preview" / "board.kicad_sch"
    tmp_sch.parent.mkdir()
    tmp_sch.write_text('(kicad_sch (label "A" (at 1 1 0)))\n', encoding="utf-8")
    monkeypatch.setattr(codesign, "_extract_schematic_data", lambda p: {"symbols": [{"reference": "U1", "at_mm": [1, 1]}]})
    def fake_erc(cmd, *a, **k):
        out = cmd[cmd.index("-o") + 1] if "-o" in cmd else None
        if out:
            Path(out).write_text(json.dumps({"sheets": []}), encoding="utf-8")

    monkeypatch.setattr(codesign.subprocess, "run", fake_erc)
    res = codesign._swap_labels_in_schematic(tmp_sch, {"A": "B"}, "U1", guarded=False)
    assert res.get("updated") is True
    assert '"B"' in tmp_sch.read_text(encoding="utf-8")
    assert not guard_env.reload.exists()
    assert not (tmp_sch.parent / ".sch_backups").exists()
    with pytest.raises(sch_guard.SchematicBusyError):
        codesign._swap_labels_in_schematic(tmp_sch, {"B": "A"}, "U1")


def test_sch_review_rows_keep_after_hashes(heavy_modules) -> None:
    snapshots = heavy_modules.snapshots
    rows = snapshots.decompose_revert_into_changes(
        "move_schematic_circuit",
        {"schematic_files": {"/x/a.kicad_sch": "(b)"}, "schematic_after_hashes": {"/x/a.kicad_sch": "h"}},
    )
    sch_rows = [r for r in rows if (r.get("revert") or {}).get("schematic_files")]
    assert sch_rows and all(r["revert"].get("schematic_after_hashes") == {"/x/a.kicad_sch": "h"} for r in sch_rows)


# ---------------------------------------------------------------------------
# Static wiring checks
# ---------------------------------------------------------------------------

def test_no_unguarded_schematic_writes_left() -> None:
    """Every `.write_text(` in tools/ and server.py must be a known non-project-schematic write."""
    import re

    allowed = {
        # temp copies / previews / non-schematic files
        ("schematic.py", "b_sch.write_text("),
        ("schematic.py", "a_sch.write_text("),
        ("codesign.py", "sch_path.write_text(new_text, encoding=\"utf-8\")  # temp preview copy only"),
        ("server.py", "tmp_sch.write_text("),
        ("server.py", "MCP_CONFIG_FILE.write_text("),
        ("server.py", "HISTORY_FILE.write_text("),
        ("server.py", "tmp.write_text(json.dumps(_turn_baseline_snaps)"),
        ("datasheets.py", "index_path.write_text("),
        ("ipc_client.py", "snap_pcb.write_text("),
        ("parametric_solver.py", "sfile.write_text("),
        ("schematic_quality.py", "md_path.write_text("),
        ("schematic_quality.py", "h_path.write_text("),
        ("snapshots.py", "JOURNAL_FILE.write_text("),
        ("design_rules.py", "tmp_c.write_text("),  # temp DRC JSON cache in /tmp
        ("planning.py", "tmp.write_text("),  # atomic .plan_mode_state.json lock file
        ("planning.py", "plan_json_path.write_text("),  # .kicad-pilot/board_plan.json
        ("planning.py", "plan_md_path.write_text("),  # .kicad-pilot/BOARD_PLAN.md
        ("planning.py", "overlay_meta_path.write_text("),  # .kicad-pilot/.overlay_boxes.json
        ("autoroute.py", "out_path.write_text(_inject_keepouts_into_pcb_text("),
        ("autoroute.py", "relax_in.write_text(_inject_keepouts_into_pcb_text("),
        ("autoroute.py", "staged_pcb.write_text("),
        ("autoroute.py", "out_pcb.write_text("),
        ("datasheets.py", "dest.write_bytes("),
        ("server.py", "fpath.write_bytes(raw)"),  # chat screenshot attachments
        ("style_profile.py", "path.write_text(json.dumps(prof, indent=2)"),  # ~/.kicad-pilot/style_profile.json
        ("ghost_tab.py", "snap_path.write_text(pcb_text"),  # /tmp read-only background route precompute snapshot
        ("telemetry.py", "id_path.write_text("),  # ~/.kicad-pilot/.telemetry_id
    }
    offenders = []
    for py in [*(ROOT / "tools").glob("*.py"), ROOT / "server.py"]:
        if py.name == "sch_guard.py":
            continue
        for i, line in enumerate(py.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"\.write_(text|bytes)\(", line) and not line.lstrip().startswith("#"):
                if not any(py.name == f and frag in line for f, frag in allowed):
                    offenders.append(f"{py.name}:{i}: {line.strip()}")
    assert not offenders, offenders


def test_plugin_publishes_state_and_reloads_only_when_clean() -> None:
    src = (ROOT / "plugin" / "kicad_ai_chat_plugin.py").read_text(encoding="utf-8")
    assert '".editor_state"' in src and ".sch_reload_request.json" in src
    assert "if _ui_is_busy():" in src and '_report_reload("skipped_unsaved")' in src
    assert '_report_reload("menu_not_found")' in src
    assert 'title.lstrip().startswith("*")' in src
