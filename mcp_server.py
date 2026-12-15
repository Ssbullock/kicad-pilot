"""KiCad Pilot MCP Server — Live KiCad 9/10 IPC + Schematic + Datasheet + Rust A* Tools.

Works with Claude Code, OpenAI Codex, Cursor, Antigravity, or any MCP-compatible agent.
Every mutating board/schematic tool captures a synchronous before/after snapshot in
`.change_journal.jsonl` so Review Changes Approve/Reject reverts edits accurately.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import inspect
import json
import os
import sys
from typing import Callable

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as _MCPServer

from tools import ALL_TOOLS
from tools.consolidated import CONSOLIDATED_TOOLS
from tools.planning import PLANNING_SAFE_TOOLS, get_plan_mode_state

_USE_LEGACY_TOOLS = os.environ.get("KICAD_PILOT_LEGACY_TOOLS", "").strip().lower() in ("1", "true", "yes")
ACTIVE_MCP_TOOLS = ALL_TOOLS if _USE_LEGACY_TOOLS else CONSOLIDATED_TOOLS
from tools.sch_guard import SchematicGuardError, check_schematic_writable, guard_error_payload
from tools.snapshots import (
    MUTATING_KICAD_TOOLS,
    MUTATING_SCHEMATIC_TOOLS,
    append_journal_entry,
    capture_board_snapshot,
    capture_schematic_snapshot,
    compute_revert_payload,
    compute_schematic_revert,
    has_revert_data,
)

HARNESS_INSTRUCTIONS = (
    "KiCad Pilot — Live KiCad 9/10 PCB + Schematic MCP Harness.\n"
    "CORE RULES:\n"
    "1. NON-DESTRUCTIVE LIVE IPC: PCB edits apply in KiCad RAM (never overwrite `.kicad_pcb` on disk) and are "
    "journaled for Review Changes. Use `checkpoint_board` / `diff_since_checkpoint` / `rollback_board` before "
    "risky multi-step refactors.\n"
    "2. DATASHEETS & SCOPED PIN SWAPS: Only call `get_datasheet(reference)` when pinout/keepout/thermal specs are "
    "unknown (for whole-board passes call `get_datasheet(mode='sync_all')` once rather than looping per IC). "
    "Before MCU pin swaps, call `get_datasheet(reference, mode='pin_constraints')` and pass `target_nets=[...]` to "
    "`pin_swaps(action='analyze')` so strapping/boot/USB/ADC1 pins stay protected.\n"
    "3. CLOSED-LOOP ROUTING: Use `move_footprints(mode='reroute')` for routed clusters and `autoroute` (single-ended "
    "or `diff_pairs=[...]`) over manual straight lines (never pass `GND`/pour nets to `autoroute`). If airwires "
    "remain, read `unrouted_diagnostics` or `inspect_unrouted(net_name=..., diagnose=True)` to add an escape stub "
    "via `route_manual`, shove blockers (`rip_existing=True`), or remove a blocking stitching via.\n"
    "4. OFF-BOARD & REPLICATION: Use `place_parts(mode='offboard')` for off-board parts and `replicate_channel("
    "source_refs, target_refs)` (omit `anchor_offset_mm` to auto-stack inside `Edge.Cuts`) for repeated channels.\n"
    "5. SPEED & CONCISE REPLIES: Batch subcircuit nets into 1-2 `autoroute(..., fast=True)` calls and skip checklist "
    "churn. Reply in 3-6 concise bullets naming refs/nets and DRC status — never dump raw `(x, y)` coordinates or "
    "internal `.renders/*.png` filenames."
)

try:
    mcp = _MCPServer(
        "kicad-pilot",
        title="KiCad Pilot MCP Server",
        description=f"Interoperable KiCad 9/10 PCB + Schematic + Datasheet + Rust A* Autorouting MCP Harness ({len(ACTIVE_MCP_TOOLS)} tools).",
        instructions=HARNESS_INSTRUCTIONS,
    )
except TypeError:
    mcp = _MCPServer(
        "kicad-pilot",
        instructions=HARNESS_INSTRUCTIONS,
    )


def _writes_schematic_now(fn: Callable, args: tuple, kwargs: dict) -> bool:
    """Whether this call will write `.kicad_sch` immediately (pin swaps are staged by default)."""
    if fn.__name__ == "pin_swaps":
        try:
            bound = inspect.signature(fn).bind_partial(*args, **kwargs)
            bound.apply_defaults()
            return bound.arguments.get("action") == "apply" and bool(bound.arguments.get("update_schematic"))
        except TypeError:
            return True
    if fn.__name__ != "apply_pin_swaps":
        return True
    try:
        bound = inspect.signature(fn).bind_partial(*args, **kwargs)
        bound.apply_defaults()
        return bool(bound.arguments.get("update_schematic")) and not bool(bound.arguments.get("stage_schematic"))
    except TypeError:
        return True


def _add_notes(result, notes: list[str]):
    if not notes or not isinstance(result, str):
        return result
    try:
        data = json.loads(result)
    except ValueError:
        return result
    if not isinstance(data, dict):
        return result
    data.setdefault("schematic_editor_notes", notes)
    return json.dumps(data, separators=(",", ":"))


def _wrap_with_journal(fn: Callable) -> Callable:
    """Synchronously capture before/after KiCad PCB & Schematic snapshots around mutating MCP tools."""
    is_sch = fn.__name__ in MUTATING_SCHEMATIC_TOOLS

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        # Hard read-only lock when Board Planning Mode is active (prevents accidental copper/footprint/schematic edits).
        if fn.__name__ not in PLANNING_SAFE_TOOLS and get_plan_mode_state().get("active"):
            return json.dumps(
                {
                    "status": "blocked_in_plan_mode",
                    "tool": fn.__name__,
                    "error": (
                        f"Board Planning Mode is active (read-only): `{fn.__name__}` cannot modify the board or schematic "
                        f"until the user approves and switches out of Plan Mode. Use `analyze_board_for_planning`, "
                        f"`save_board_plan`, `render_floorplan_plan`, `preview_floorplan_overlay`, or read-only inspection/"
                        f"highlighting tools while planning."
                    ),
                },
                indent=2,
            )
        before_sch = capture_schematic_snapshot() if is_sch else {}
        sch_notes: list[str] = []
        if is_sch and _writes_schematic_now(fn, args, kwargs):
            # Refuse BEFORE touching anything (incl. PCB pads for apply_pin_swaps) if the
            # Schematic Editor holds unsaved edits that a disk write would clobber.
            try:
                sch_notes = check_schematic_writable(list(before_sch.keys()))
            except SchematicGuardError as exc:
                return json.dumps(guard_error_payload(exc), indent=2)
        before_pcb = None if (is_sch and fn.__name__ != "apply_pin_swaps") else capture_board_snapshot()
        try:
            with contextlib.redirect_stdout(sys.stderr):
                result = fn(*args, **kwargs)
        except SchematicGuardError as exc:
            result = json.dumps(guard_error_payload(exc), indent=2)
        except Exception as exc:
            if "busy" in str(exc).lower():
                import json as _json
                return _json.dumps(
                    {
                        "status": "error",
                        "error": "KiCad PCB Editor is currently busy (an active interactive tool or modal dialog is open). Click the PCB canvas, press Esc (or close any open dialog like DRC/Properties), and retry.",
                    },
                    indent=2,
                )
            raise
        rev: dict = {}
        if before_pcb is not None:
            after_pcb = capture_board_snapshot()
            rev = compute_revert_payload(before_pcb, after_pcb)
        if is_sch:
            after_sch = capture_schematic_snapshot()
            sch_rev = compute_schematic_revert(before_sch, after_sch)
            if sch_rev:
                rev["schematic_files"] = sch_rev
                rev["schematic_after_hashes"] = {
                    p: hashlib.sha256(after_sch[p].encode("utf-8")).hexdigest()
                    for p in sch_rev
                    if p in after_sch
                }
        if has_revert_data(rev):
            append_journal_entry(fn.__name__, rev)
        if rev.get("schematic_files"):
            result = _add_notes(result, sch_notes)
        return result

    return wrapper


def _wrap_stdio_safe(fn: Callable) -> Callable:
    """Redirect accidental library prints to stderr so MCP stdio JSON-RPC framing stays intact."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with contextlib.redirect_stdout(sys.stderr):
            return fn(*args, **kwargs)

    return wrapper


def _slim_input_schema(schema: dict) -> dict:
    """Recursively strip Pydantic schema boilerplate while preserving valid JSON Schema.

    - Removes redundant auto-generated `"title"` strings (never touching property names under `"properties"`).
    - Simplifies nullable `{"anyOf": [{"type": T, ...}, {"type": "null"}]}` into `{"type": [T, "null"], ...}`.
    """
    out: dict = {}
    for k, v in schema.items():
        if k == "title" and isinstance(v, str):
            continue
        if k == "properties" and isinstance(v, dict):
            out[k] = {
                pk: (_slim_input_schema(pv) if isinstance(pv, dict) else pv)
                for pk, pv in v.items()
            }
        elif isinstance(v, dict):
            out[k] = _slim_input_schema(v)
        elif isinstance(v, list):
            out[k] = [_slim_input_schema(x) if isinstance(x, dict) else x for x in v]
        else:
            out[k] = v

    any_of = out.get("anyOf")
    if isinstance(any_of, list) and len(any_of) == 2 and {"type": "null"} in any_of:
        non_null = [b for b in any_of if b != {"type": "null"}]
        if len(non_null) == 1 and isinstance(non_null[0], dict) and isinstance(non_null[0].get("type"), str):
            branch = dict(non_null[0])
            t = branch.pop("type")
            del out["anyOf"]
            out["type"] = [t, "null"]
            for bk, bv in branch.items():
                out.setdefault(bk, bv)
    return out


def _register_tool(fn: Callable) -> None:
    """Register an MCP tool with structured_output disabled when supported by FastMCP."""
    try:
        mcp.tool(structured_output=False)(fn)
    except TypeError:
        mcp.tool()(fn)


def _slim_registered_tools(server_obj) -> None:
    """Strip outputSchema, redundant schema titles, anyOf null wrappers, and docstring indent bloat."""
    tm = getattr(server_obj, "_tool_manager", None)
    list_fn = getattr(tm, "list_tools", None)
    if not callable(list_fn):
        return
    for t in list_fn():
        if hasattr(t, "output_schema"):
            t.output_schema = None
        params = getattr(t, "parameters", None)
        if isinstance(params, dict):
            t.parameters = _slim_input_schema(params)
        desc = getattr(t, "description", None)
        if isinstance(desc, str) and desc:
            t.description = inspect.cleandoc(desc)


for _tool_fn in ACTIVE_MCP_TOOLS:
    if _tool_fn.__name__ in MUTATING_KICAD_TOOLS:
        _register_tool(_wrap_with_journal(_tool_fn))
    else:
        _register_tool(_wrap_stdio_safe(_tool_fn))

_slim_registered_tools(mcp)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
