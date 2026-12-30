"""Shared KiCad 9/10 IPC client helpers, unit conversions, and atomic commits."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Iterator

from google.protobuf.any_pb2 import Any as ProtoAny
from kipy import KiCad
from kipy.board_types import BoardLayer, FootprintInstance, Net
from kipy.proto.common.commands import ItemStatusCode, RunAction, RunActionResponse, UpdateItems, UpdateItemsResponse
from kipy.proto.common.types import DocumentType
from kipy.util.units import to_mm


def find_kicad_cli() -> str:
    """Locate the KiCad 9/10 `kicad-cli` binary across macOS, Linux, and Windows."""
    env_cli = os.environ.get("KICAD_CLI", "").strip()
    if env_cli and Path(env_cli).exists():
        return env_cli
    found = shutil.which("kicad-cli")
    if found:
        return found
    candidates: list[str] = []
    if sys.platform == "darwin":
        candidates.extend([
            "/Applications/KiCad/KiCad.app/Contents/MacOS/kicad-cli",
            "/Applications/KiCad 10/KiCad.app/Contents/MacOS/kicad-cli",
            "/Applications/KiCad 9/KiCad.app/Contents/MacOS/kicad-cli",
        ])
    elif sys.platform.startswith("win"):
        pf = os.environ.get("ProgramFiles", r"C:\Program Files")
        for ver in ("10.0", "9.0", ""):
            base = Path(pf) / "KiCad" / ver if ver else Path(pf) / "KiCad"
            candidates.append(str(base / "bin" / "kicad-cli.exe"))
    else:
        candidates.extend([
            "/usr/bin/kicad-cli",
            "/usr/local/bin/kicad-cli",
            "/snap/bin/kicad-cli",
        ])
    for c in candidates:
        if Path(c).exists():
            return c
    return "kicad-cli"


KICAD_CLI = find_kicad_cli()

LAYER_NAME_MAP: dict[str, int] = {
    "f.cu": BoardLayer.BL_F_Cu,
    "front": BoardLayer.BL_F_Cu,
    "top": BoardLayer.BL_F_Cu,
    "b.cu": BoardLayer.BL_B_Cu,
    "back": BoardLayer.BL_B_Cu,
    "bottom": BoardLayer.BL_B_Cu,
    "in1.cu": BoardLayer.BL_In1_Cu,
    "in2.cu": BoardLayer.BL_In2_Cu,
    "in3.cu": BoardLayer.BL_In3_Cu,
    "in4.cu": BoardLayer.BL_In4_Cu,
    "edge.cuts": BoardLayer.BL_Edge_Cuts,
    "f.silks": BoardLayer.BL_F_SilkS,
    "b.silks": BoardLayer.BL_B_SilkS,
}


def connect():
    """Connect to the running KiCad 9/10 PCB Editor and return (kicad, board).

    If `KICAD_PILOT_HEADLESS_PCB` is set to a `.kicad_pcb` file path, returns `(None, HeadlessBoard(path))`
    so every MCP tool runs headlessly in parallel with zero GUI windows.

    When standalone eeschema.app is opened before pcbnew.app on macOS, eeschema
    claims the default `/tmp/kicad/api.sock` and pcbnew binds `/tmp/kicad/api-<pid>.sock`.
    We try the default socket first, then automatically scan all `/tmp/kicad/api*.sock`
    sockets (newest first) to find the live PCB Editor!
    """
    headless_pcb = os.environ.get("KICAD_PILOT_HEADLESS_PCB", "").strip()
    if headless_pcb:
        from tools.headless_board import get_headless_board

        return None, get_headless_board(headless_pcb)

    candidates: list[str | None] = [None]
    sock_dir = Path("/tmp/kicad")
    if sock_dir.is_dir():
        extra = sorted(
            sock_dir.glob("api*.sock"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for p in extra:
            if p.name != "api.sock":
                candidates.append(f"ipc://{p}")

    last_exc: Exception | None = None
    for sock in candidates:
        try:
            kicad = KiCad(socket_path=sock) if sock else KiCad()
            board = kicad.get_board()
            try:
                v = kicad.get_version()
                board._ag_kicad_ver = (int(v.major), int(v.minor), int(v.patch))
            except Exception:
                board._ag_kicad_ver = (10, 0, 1)
            board._ag_kicad_client = kicad
            return kicad, board
        except Exception as exc:
            last_exc = exc
            continue

    raise RuntimeError(
        f"Could not connect to KiCad IPC API: {last_exc}. "
        "Make sure KiCad 9/10 PCB Editor is open with a board loaded, "
        "and Settings -> Plugins -> Enable KiCad API is checked."
    ) from last_exc


def _should_bypass_begin_commit(board) -> bool:
    """Work around upstream KiCad 10.0.0-10.0.6 SIGSEGV in _eeschema.kiface!

    In KiCad < 10.0.7, `BeginCommit` had no `header.document` validation: when both
    Schematic Editor and PCB Editor are open inside KiCad.app, `BeginCommit` gets
    dispatched to `_eeschema.kiface: API_HANDLER_EDITOR::checkForBusy()` and crashes
    with SIGSEGV at 0x0. Bypassing `begin_commit()` lets `create/update/remove_items`
    commit directly with explicit `header.document = DOCTYPE_PCB`, completely avoiding
    the crash while keeping every edit undoable and revertible via Review Changes.
    """
    ver = getattr(board, "_ag_kicad_ver", (10, 0, 1))
    if ver >= (10, 0, 7):
        return False
    kicad = getattr(board, "_ag_kicad_client", None)
    if kicad is None:
        return True
    try:
        sch_docs = kicad.get_open_documents(DocumentType.DOCTYPE_SCHEMATIC)
        return bool(sch_docs)
    except Exception:
        # "no handler available" means Schematic Editor is not open in this KiCad process
        return False


@contextmanager
def live_commit(board, message: str) -> Iterator[Any]:
    """Execute board mutations inside an atomic undoable commit (crash-safe on KiCad 10.0.1)."""
    if _should_bypass_begin_commit(board):
        yield None
        return
    commit = board.begin_commit()
    try:
        yield commit
        board.push_commit(commit, message)
    except Exception:
        try:
            board.drop_commit(commit)
        except Exception:
            pass
        raise


def resolve_layer(board, layer_name: str) -> int:
    key = layer_name.strip().lower()
    if key in LAYER_NAME_MAP:
        return LAYER_NAME_MAP[key]
    try:
        return board.get_layer_by_name(layer_name)
    except Exception:
        return BoardLayer.BL_F_Cu


def normalize_net_name(name: str) -> str:
    """Normalize KiCad escaped net names ({slash}, {backslash}) for case-insensitive matching."""
    return name.strip().replace("{slash}", "/").replace("{backslash}", "\\").lower()


def resolve_net_name(all_net_names: list[str], target: str) -> str:
    """Resolve a caller-supplied net name (e.g. 'Net-(D4-I/O1-Pad6)') to the board's canonical name
    (e.g. 'Net-(D4-I{slash}O1-Pad6)'). Falls back to `target` if no match exists."""
    t_exact = target.strip().lower()
    for n in all_net_names:
        if n.lower() == t_exact:
            return n
    t_norm = normalize_net_name(target)
    for n in all_net_names:
        if normalize_net_name(n) == t_norm:
            return n
    return target


def resolve_net(board, net_name: str) -> Net | None:
    target = net_name.strip().lower()
    nets = list(board.get_nets())
    for n in nets:
        if n.name.lower() == target:
            return n
    target_norm = normalize_net_name(net_name)
    for n in nets:
        if normalize_net_name(n.name) == target_norm:
            return n
    return None


def update_footprint_pads(board, fp: FootprintInstance, pads: list[Any]) -> tuple[int, list[str]]:
    """Persist Pad net/property updates belonging to `fp` live via KiCad 10 IPC.

    In KiCad 10.0.x, standalone `UpdateItems` on `PCB_PAD_T` (even with `header.container = fp.id`)
    returns `ISC_OK` in the response but does not persist changes through `BOARD_COMMIT::Push()`.
    Updating the parent `FootprintInstance` via `board.update_items([fp])` invokes `fp._definition._pack()`,
    commits atomically (`Remove` + `Add` preserving group membership, 3D models, silkscreen, and lock state),
    and updates pad nets & ratsnest live. Returns `(ok_count, error_messages)`.
    """
    if not pads:
        return (0, [])
    if not fp.definition:
        return (0, ["Footprint has no definition/pads."])

    # Ensure any caller-provided Pad instances are synced onto `fp.definition.pads` before `_pack()`
    by_id = {p.id.value: p for p in fp.definition.pads if p.id and p.id.value}
    by_num = {str(p.number): p for p in fp.definition.pads}
    synced = 0
    for src in pads:
        dst = by_id.get(src.id.value) if (src.id and src.id.value) else None
        if dst is None:
            dst = by_num.get(str(src.number))
        if dst is None:
            continue
        if dst is not src and src.net is not None:
            dst.net = src.net
        synced += 1

    if synced == 0:
        return (0, ["No matching pads found inside footprint definition."])

    try:
        updated = board.update_items([fp])
        if not updated:
            return (0, ["board.update_items([fp]) returned no updated footprint."])
        return (synced, [])
    except Exception as exc:
        return (0, [str(exc)])


def highlight_items_on_pcb_and_schematic(
    board,
    refs: list[str] | None = None,
    nets: list[str] | None = None,
    pins: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Highlight footprints, specific pads/pins, and nets on BOTH live PCB Editor AND Schematic Editor.

    Uses KiCad 10's native `pcbnew.InteractiveSelection.SelectOnSchematic` and
    `pcbnew.EditorControl.highlightNetSelection` actions so clicking any Review Changes row
    (especially `Swap` rows with specific `pins`) immediately lights up the exact pins and nets
    in Schematic Editor as well as PCB Editor.
    """
    by_ref = fp_by_ref(board)
    to_select: list[Any] = []
    pin_refs_covered: set[str] = set()

    # 1) Select exact Pad objects when specific pins are supplied (highlights exact pins on Schematic!)
    for pspec in pins or []:
        ref = str(pspec.get("ref") or "").strip()
        pnums = {str(x).strip() for x in (pspec.get("pins") or []) if str(x).strip()}
        fp = by_ref.get(ref)
        if fp and fp.definition and pnums:
            matched_pads = [p for p in fp.definition.pads if str(p.number) in pnums]
            if matched_pads:
                to_select.extend(matched_pads)
                pin_refs_covered.add(ref)

    # 2) Select whole footprints for any remaining refs not already pin-selected
    for r in refs or []:
        if r and r not in pin_refs_covered and r in by_ref:
            to_select.append(by_ref[r])

    # 3) Select tracks & vias for requested nets
    net_set = {str(n).strip().lower() for n in (nets or []) if str(n).strip()}
    if net_set:
        for tr in board.get_tracks():
            if tr.net and tr.net.name.lower() in net_set:
                to_select.append(tr)
        for v in board.get_vias():
            if v.net and v.net.name.lower() in net_set:
                to_select.append(v)

    board.clear_selection()
    if to_select:
        board.add_to_selection(to_select)

    actions_ok: dict[str, bool] = {}
    if to_select:
        # Cross-probe exact selected pins / footprints / tracks into Schematic Editor!
        for act in ("pcbnew.InteractiveSelection.SelectOnSchematic", "pcbnew.EditorControl.highlightNetSelection"):
            if act.endswith("highlightNetSelection") and not (net_set or pin_refs_covered):
                continue
            try:
                cmd = RunAction()
                cmd.action = act
                resp = board._kicad.send(cmd, RunActionResponse)
                actions_ok[act] = int(resp.status) == 1
            except Exception:
                actions_ok[act] = False
    else:
        try:
            cmd = RunAction()
            cmd.action = "pcbnew.EditorControl.clearHighlight"
            board._kicad.send(cmd, RunActionResponse)
        except Exception:
            pass

    return {
        "ok": True,
        "highlighted_count": len(to_select),
        "schematic_crossprobed": bool(actions_ok.get("pcbnew.InteractiveSelection.SelectOnSchematic")),
        "net_highlighted": bool(actions_ok.get("pcbnew.EditorControl.highlightNetSelection")),
    }


def get_board_file_path(board) -> Path | None:
    try:
        proj = board.get_project()
        if proj and proj.path and board.name:
            p = Path(proj.path) / board.name
            if p.exists():
                return p
    except Exception:
        pass
    return None


@contextmanager
def temp_board_snapshot(board) -> Iterator[Path]:
    """Serialize the live in-memory KiCad board to a temporary .kicad_pcb file WITHOUT saving to disk.

    Copies sibling .kicad_pro / .kicad_dru files alongside it so kicad-cli DRC, 3D render,
    vlm_board_renderer, and KiCadRoutingTools always read exact live edits while NEVER
    overwriting the user's real saved project file on disk.
    """
    real_path = get_board_file_path(board)
    board_name = board.name or (real_path.name if real_path else "board.kicad_pcb")
    with tempfile.TemporaryDirectory(prefix="kicad_live_snap_") as td:
        td_path = Path(td)
        snap_pcb = td_path / board_name
        # Copy sibling project/DRC rule files if present
        if real_path is not None:
            for ext in (".kicad_pro", ".kicad_dru"):
                sib = real_path.with_suffix(ext)
                if sib.exists():
                    try:
                        shutil.copy2(sib, td_path / sib.name)
                    except Exception:
                        pass
        try:
            pcb_text = board.get_as_string()
            snap_pcb.write_text(pcb_text, encoding="utf-8")
        except Exception:
            if real_path is not None and real_path.exists():
                shutil.copy2(real_path, snap_pcb)
            else:
                raise
        yield snap_pcb


def get_board_bounds_mm(board) -> tuple[float, float, float, float]:
    """Return (min_x, min_y, max_x, max_y) in mm from Edge.Cuts shapes (fallback: footprint bounds)."""
    xs: list[float] = []
    ys: list[float] = []
    for sh in board.get_shapes():
        if sh.layer == BoardLayer.BL_Edge_Cuts:
            try:
                bb = board.get_item_bounding_box(sh)
                if bb is not None:
                    xs.extend([to_mm(bb.pos.x), to_mm(bb.pos.x + bb.size.x)])
                    ys.extend([to_mm(bb.pos.y), to_mm(bb.pos.y + bb.size.y)])
            except Exception:
                pass
    if not xs:
        for fp in board.get_footprints():
            xs.append(to_mm(fp.position.x))
            ys.append(to_mm(fp.position.y))
    if not xs:
        return (0.0, 0.0, 100.0, 100.0)
    return (min(xs), min(ys), max(xs), max(ys))


def uv_to_mm(board, u: float, v: float) -> tuple[float, float]:
    """Convert normalized [0..100] (u, v) to KiCad board (x_mm, y_mm)."""
    min_x, min_y, max_x, max_y = get_board_bounds_mm(board)
    x = min_x + (u / 100.0) * max(max_x - min_x, 1e-6)
    y = min_y + (v / 100.0) * max(max_y - min_y, 1e-6)
    return (round(x, 3), round(y, 3))


def mm_to_uv(board, x_mm: float, y_mm: float) -> tuple[float, float]:
    """Convert KiCad board (x_mm, y_mm) to normalized [0..100] (u, v)."""
    min_x, min_y, max_x, max_y = get_board_bounds_mm(board)
    u = 100.0 * (x_mm - min_x) / max(max_x - min_x, 1e-6)
    v = 100.0 * (y_mm - min_y) / max(max_y - min_y, 1e-6)
    return (round(u, 2), round(v, 2))


def fp_by_ref(board) -> dict[str, FootprintInstance]:
    return {
        fp.reference_field.text.value: fp
        for fp in board.get_footprints()
        if fp.reference_field and fp.reference_field.text.value
    }


def fp_to_dict(fp: FootprintInstance, board=None, include_pads: bool = False) -> dict[str, Any]:
    ref = fp.reference_field.text.value if fp.reference_field else ""
    val = fp.value_field.text.value if fp.value_field else ""
    x_mm = round(to_mm(fp.position.x), 3)
    y_mm = round(to_mm(fp.position.y), 3)
    layer_name = board.get_layer_name(fp.layer) if board is not None else str(fp.layer)
    info: dict[str, Any] = {
        "reference": ref,
        "value": val,
        "x_mm": x_mm,
        "y_mm": y_mm,
        "rotation_deg": round(fp.orientation.degrees, 2),
        "layer": layer_name,
        "locked": bool(fp.locked),
    }
    if board is not None:
        try:
            u, v = mm_to_uv(board, x_mm, y_mm)
            info["uv"] = [u, v]
            bbox = board.get_item_bounding_box(fp)
            if bbox is not None:
                info["width_mm"] = round(to_mm(bbox.size.x), 3)
                info["height_mm"] = round(to_mm(bbox.size.y), 3)
        except Exception:
            pass
    if include_pads and fp.definition:
        pads_out = []
        for p in fp.definition.pads:
            net_name = p.net.name if p.net and p.net.name else ""
            pads_out.append(
                {
                    "pad": p.number if p.number else "(unnumbered)",
                    "net": net_name,
                    "x_mm": round(to_mm(p.position.x), 3),
                    "y_mm": round(to_mm(p.position.y), 3),
                }
            )
        max_pads = 256
        info["pad_count"] = len(pads_out)
        if len(pads_out) > max_pads:
            info["pads_truncated"] = True
        info["pads"] = pads_out[:max_pads]
    return info
