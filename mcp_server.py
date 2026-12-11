"""KiCad Pilot MCP Server — 88 Live KiCad 9/10 IPC + Schematic + Datasheet + Rust A* Tools.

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
import sys
from typing import Callable

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as _MCPServer

from tools import ALL_TOOLS
from tools.planning import PLANNING_SAFE_TOOLS, get_plan_mode_state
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
    "KiCad Pilot — Interoperable KiCad 9/10 MCP Engineering Harness (works with Claude Code, Codex, Cursor, and Antigravity).\n"
    "MANDATORY ENGINEERING RULES:\n"
    "1. DATASHEET-FIRST RULE FOR ACTIVE COMPONENTS: Before modifying, moving, swapping pins on, or routing "
    "around ANY IC, MCU, power converter, regulator, isolator, op-amp, or active device (U*, PS*, VR*, IC*), "
    "ALWAYS call `get_component_datasheet(reference)` (and `get_mcu_pin_constraints(reference)` before any pin swap) "
    "to inspect its official PDF datasheet cached in `<project>/datasheets/` and `~/.kicad-mcp/datasheets/`. "
    "Never guess strapping pins, ADC1/ADC2 Wi-Fi conflicts, keepout zones, or thermal requirements.\n"
    "2. SCOPED PIN SWAPPING: When untangling highlighted nets on an MCU/IC, pass `target_nets=[...]` to "
    "`analyze_pin_swaps` so only the targeted tangled nets are optimized while datasheet-locked pins "
    "(strapping/boot, USB, EN/RST, switches, unlabeled wires) and ADC1 analog domains stay strictly protected.\n"
    "3. DRC/ERC-SAFE MOVES & ROUTING: Use `move_group_and_reroute` for moving component clusters with connected "
    "tracks; prefer `autoroute_nets` / `autoroute_diff_pairs` over manual straight-line segments; verify with "
    "`verify_drc_and_erc` and report any `drc_delta` or `unrouted` regressions honestly.\n"
    "4. CLOSED-LOOP HUMAN-STYLE ROUTING: Never stop with open airwires (`unrouted > 0`) after routing, moving, or "
    "replicating. Inspect `unrouted_diagnostics` (or call `diagnose_unrouted_net`) to see exact blocking tracks/vias "
    "and clear 2-layer `open_via_escape_sites`, then execute the cleanest fix: (a) draw a short `F.Cu` escape stub to "
    "an open via site (`route_net_segments` + `add_vias`) and finish with `autoroute_nets`, (b) shove/co-route the "
    "blocking signal trace (`autoroute_nets([net, blocker], rip_existing=True, bus=True)`), or (c) remove a blocking "
    "standalone GND stitching via. Re-verify `get_unrouted_nets()` == 0 and `drc_delta.verdict == 'PASS'`. "
    "5. OFF-BOARD / RATSNEST PLACEMENT & CHANNEL REPLICATION: When components sit outside `Edge.Cuts` in the "
    "ratsnest, use `place_offboard_parts` to auto-place them inside the board near their ratsnest gravity centers "
    "(avoiding existing footprints and keepouts). For repeated channels whose targets are off-board, call "
    "`replicate_channel(source_refs, target_refs)` directly (omit `anchor_offset_mm` to auto-stack cleanly inside "
    "`Edge.Cuts` next to the source channel, clone copper, tap power rails locally, and route). Never pass "
    "board-wide power rails (`+12V`, `+5V`, `+3.3V`, `GND`) to `autoroute_nets`.\n"
    "6. NON-DESTRUCTIVE LIVE IPC: Never overwrite the user's saved `.kicad_pcb` on disk from tools; all PCB edits "
    "apply live in RAM via KiCad IPC and are atomically journaled for Review Changes Accept/Reject."
)

try:
    mcp = _MCPServer(
        "kicad-pilot",
        title="KiCad Pilot MCP Server",
        description="Interoperable KiCad 9/10 PCB + Schematic + Datasheet + Rust A* Autorouting MCP Harness (88 tools).",
        instructions=HARNESS_INSTRUCTIONS,
    )
except TypeError:
    mcp = _MCPServer(
        "kicad-pilot",
        instructions=HARNESS_INSTRUCTIONS,
    )


def _writes_schematic_now(fn: Callable, args: tuple, kwargs: dict) -> bool:
    """Whether this call will write `.kicad_sch` immediately (pin swaps are staged by default)."""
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
    return json.dumps(data, indent=2)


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


for _tool_fn in ALL_TOOLS:
    if _tool_fn.__name__ in MUTATING_KICAD_TOOLS:
        mcp.tool()(_wrap_with_journal(_tool_fn))
    else:
        mcp.tool()(_wrap_stdio_safe(_tool_fn))


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
