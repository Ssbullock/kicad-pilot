"""Board Planning Mode: Whole-Board Analysis, Persistent Floorplan Specs, Feasibility Checks & Visual Floorplan Preview.

Supports full-board placement from scratch via an interactive Plan -> Approve -> Execute workflow:
- `analyze_board_for_planning`: Single-call whole-board brief (outline/no-outline safe, netlist graph + schematic
  sub-sheet clustering, repeated channel detection, edge-bound parts, area density, missing human decisions).
- `save_board_plan`: Persists `<project>/.kicad-pilot/board_plan.json` + `BOARD_PLAN.md` with deterministic
  area/overlap/bounds/coverage feasibility checks (zero edits to `.kicad_pcb` or `.kicad_sch`).
- `get_board_plan` / `update_plan_phase`: Read and track phase-by-phase execution progress.
- `render_floorplan_plan`: Renders a clean 2D architectural floorplan mockup PNG directly in chat (works even
  before `Edge.Cuts` is drawn, with zero KiCad edits).
- `preview_floorplan_overlay`: Optional non-copper `User.Drawings` / `Eco1.User` zone rectangle & label overlay
  on the live KiCad canvas (`action="draw"` / `"clear"`).
"""

from __future__ import annotations

import json
import math
import os
import re
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from kipy.board_types import BoardRectangle, BoardText
from kipy.geometry import Vector2
from kipy.util.units import from_mm, to_mm
from mcp import types as mtypes
try:
    from mcp.server.mcpserver import Image as MCPImage
except ImportError:
    from mcp.server.fastmcp import Image as MCPImage

from tools.ipc_client import (
    connect,
    fp_by_ref,
    get_board_file_path,
    live_commit,
    normalize_net_name,
    resolve_layer,
)
from tools.placement import _fp_bbox_mm, _get_board_edge_bbox

REPO_ROOT = Path(__file__).resolve().parent.parent
PLAN_TAG_PREFIX = "[KP-PLAN]"
ALLOWED_OVERLAY_LAYERS = ("User.Drawings", "User.Comments", "Eco1.User", "Eco2.User")

# Explicit allowlist of planning tools permitted while Plan Mode's hard write-lock is active.
PLANNING_SAFE_TOOLS: frozenset[str] = frozenset(
    {
        "analyze_board_for_planning",
        "save_board_plan",
        "get_board_plan",
        "update_plan_phase",
        "render_floorplan_plan",
        "preview_floorplan_overlay",
        # Consolidated MCP surface read-only & planning dispatchers
        "board_plan",
        "inspect_context",
        "run_verification",
        "get_design_rules",
        "inspect_unrouted",
        "measure_nets",
        "run_design_audit",
        "highlight_in_kicad",
        "render_board",
        "get_datasheet",
        "checkpoint_board",
        "diff_since_checkpoint",
        "analyze_stackup_and_impedance",
        "audit_reference_planes",
        "search_kicad_libraries",
        "inspect_library_symbol",
    }
)

_GLOBAL_POWER_RE = re.compile(
    r"^/?(\+?3\.?3v|\+?3v3|\+?5v|\+?12v|\+?24v|\+?1\.?8v|\+?2\.?5v|\+?batt|vcc|vdd\d*|vss|vbat|vbus|vsys|vin|vout|ext_5v|"
    r"gnd.*|agnd|dgnd|pgnd|earth|pwr_.*|unconnected-.*)$",
    re.IGNORECASE,
)
_DIFF_PAIR_RE = re.compile(
    r"(usb.*[\+\-]|d[\+\-]$|dp$|dm$|can[_]?[hl]$|eth.*[\+\-]|lvds|mipi|hdmi|pcie|_[pn]$|[\+\-]$)",
    re.IGNORECASE,
)
_MOUNTING_RE = re.compile(r"^(H|MH|FID)\d*$", re.IGNORECASE)
_EDGE_REF_RE = re.compile(r"^(J|P|CN|CON|USB|SW|BTN|KEY|LED|DISP|OLED|LCD|ANT|SMA|UFL)\d*", re.IGNORECASE)
_EDGE_VAL_RE = re.compile(
    r"(usb|type-?c|rj45|ethernet|hdmi|barrel|jack|header|conn|terminal|screw|switch|button|tact|"
    r"led|display|oled|lcd|antenna|sma|u\.?fl|wroom|wrover|sd_?card|microsd|sim|can_?conn)",
    re.IGNORECASE,
)
_IC_REF_RE = re.compile(r"^(U|IC|PS|VR|MOD)\d*", re.IGNORECASE)


def _plan_state_file() -> Path:
    env_p = os.environ.get("KICAD_PILOT_PLAN_STATE_FILE", "").strip()
    if env_p:
        return Path(env_p).expanduser()
    return REPO_ROOT / ".plan_mode_state.json"


def get_plan_mode_state() -> dict[str, Any]:
    """Read current Plan Mode lock state written by server.py (read dynamically by mcp_server.py)."""
    p = _plan_state_file()
    if not p.is_file():
        return {"active": False, "updated_at": 0.0, "project_dir": ""}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {
                "active": bool(data.get("active", False)),
                "updated_at": float(data.get("updated_at", 0.0)),
                "project_dir": str(data.get("project_dir") or ""),
            }
    except Exception:
        pass
    return {"active": False, "updated_at": 0.0, "project_dir": ""}


def set_plan_mode_state(active: bool, project_dir: str = "") -> dict[str, Any]:
    """Persist Plan Mode lock state atomically so MCP server enforces hard read-only gating without restart."""
    state = {
        "active": bool(active),
        "updated_at": round(time.time(), 3),
        "project_dir": str(project_dir or ""),
    }
    p = _plan_state_file()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".tmp_{os.getpid()}_{p.name}")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        os.replace(tmp, p)
    except Exception:
        pass
    return state


def _resolve_plan_dir(board=None) -> Path:
    """Resolve `<project>/.kicad-pilot` directory for saving board_plan.json & BOARD_PLAN.md."""
    if board is not None:
        try:
            bp = get_board_file_path(board)
            if bp and bp.parent.is_dir():
                return bp.parent / ".kicad-pilot"
        except Exception:
            pass
    for env_k in ("KICAD_PILOT_CWD", "KICAD_PILOT_HEADLESS_PCB"):
        val = os.environ.get(env_k, "").strip()
        if val:
            vp = Path(val).expanduser()
            base = vp.parent if vp.is_file() else vp
            if base.is_dir():
                return base / ".kicad-pilot"
    st = get_plan_mode_state()
    if st.get("project_dir") and Path(st["project_dir"]).is_dir():
        return Path(st["project_dir"]) / ".kicad-pilot"
    return REPO_ROOT / ".kicad-pilot"


def _extract_schematic_sheet_groups(board) -> dict[str, list[str]]:
    """If a sibling hierarchical `.kicad_sch` exists, extract sub-sheet name -> component refs."""
    try:
        bp = get_board_file_path(board)
        if not bp:
            return {}
        root_sch = bp.with_suffix(".kicad_sch")
        if not root_sch.is_file():
            return {}
        root_txt = root_sch.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return {}

    groups: dict[str, list[str]] = {}
    sheet_re = re.compile(
        r'\(sheet\b[\s\S]*?\(property\s+"Sheetname"\s+"([^"]+)"[\s\S]*?\(property\s+"Sheetfile"\s+"([^"]+)"',
        re.MULTILINE,
    )
    ref_re = re.compile(r'\(property\s+"Reference"\s+"([^"#][^"]*)"')
    for sm in sheet_re.finditer(root_txt):
        sname = sm.group(1).strip()
        sfile = sm.group(2).strip()
        sub_path = (root_sch.parent / sfile).resolve()
        if not sub_path.is_file():
            continue
        try:
            stxt = sub_path.read_text(encoding="utf-8", errors="replace")
            refs = sorted({m.group(1).strip() for m in ref_re.finditer(stxt) if not m.group(1).startswith("#")})
            if refs:
                groups[sname] = refs
        except Exception:
            continue
    return groups


def _fp_footprint_name(fp) -> str:
    try:
        if fp.definition and fp.definition.id:
            return str(fp.definition.id.name or "")
    except Exception:
        pass
    return ""


def _fp_size_and_area(board, fp) -> tuple[float, float, float]:
    """Return (width_mm, height_mm, area_mm2) for a footprint safely (even without Edge.Cuts)."""
    try:
        bb = _fp_bbox_mm(board, fp)
        w = max(0.5, float(bb[2] - bb[0]))
        h = max(0.5, float(bb[3] - bb[1]))
        return (round(w, 2), round(h, 2), round(w * h, 2))
    except Exception:
        pass
    if fp.definition and fp.definition.pads:
        xs = [to_mm(p.position.x) for p in fp.definition.pads]
        ys = [to_mm(p.position.y) for p in fp.definition.pads]
        w = max(1.0, (max(xs) - min(xs)) + 1.0)
        h = max(1.0, (max(ys) - min(ys)) + 1.0)
        return (round(w, 2), round(h, 2), round(w * h, 2))
    return (2.0, 2.0, 4.0)


# ---------------------------------------------------------------------------
# Plan-dir cache (avoids an IPC reconnect on every update_plan_phase call)
# ---------------------------------------------------------------------------

_LAST_PLAN_DIR: Path | None = None


def _remember_plan_dir(plan_dir: Path | None) -> None:
    global _LAST_PLAN_DIR
    if plan_dir is not None:
        _LAST_PLAN_DIR = Path(plan_dir)


def _cached_plan_dir() -> Path | None:
    """Return the last resolved plan dir if it still holds a board_plan.json (no IPC needed)."""
    p = _LAST_PLAN_DIR
    if p is not None and (p / "board_plan.json").is_file():
        return p
    return None


# ---------------------------------------------------------------------------
# Test-point deferral & routing-order guidance
# ---------------------------------------------------------------------------

_TP_REF_RE = re.compile(r"^TP\d+[A-Za-z]?$", re.IGNORECASE)
_HIGH_CURRENT_NET_RE = re.compile(r"(48v|36v|24v|12v|vin|vbat|batt|vmot|vpump|pump|motor|vsys|vraw|vdc|vm$)", re.IGNORECASE)
_MID_CURRENT_NET_RE = re.compile(r"(vbus|5v|ext_5v)", re.IGNORECASE)
_LOAD_PART_RE = re.compile(r"(pump|motor|valve|solenoid|relay|heater|fan|peristaltic|mosfet|load)", re.IGNORECASE)
_ANALOG_NET_RE = re.compile(
    r"(adc|ain\d*|analog|_an\d|sens|probe|(^|[/_\-\s])ph([_\-\s]|\d|$)|(^|[/_\-\s])ec([_\-\s]|\d|$)|orp|tds|ntc|therm|"
    r"temp|vref|aref|_a$|bnc)",
    re.IGNORECASE,
)
_ANALOG_CONN_RE = re.compile(r"(bnc|probe|\bph\b|\bec\b|orp|tds|sensor|thermistor|ntc|electrode|\bdo\b)", re.IGNORECASE)
_SWITCHER_RE = re.compile(
    r"(buck|boost|dc-?dc|smps|lm259\d|lm2576|mp\d{4}|tps5\d|tps6\d|xl\d{4}|ap63\d|sy8\d|mt36\d|lmr\d|lm2675|tps54|"
    r"rt\d{4}|aoz\d|mp2\d{3}|switching)",
    re.IGNORECASE,
)
_POWERISH_NET_RE = re.compile(r"^/?[+\-]?(\d+v\d*|\d+\.\d+v|v(in|bat|bus|mot|sys|cc|dd|pump|raw|dc))", re.IGNORECASE)
_BUS_NET_RE = re.compile(r"(sda|scl|i2c|usb|(^|[/_\-])d[\+\-]$|_dp$|_dm$)", re.IGNORECASE)


def _is_ground_like(net: str) -> bool:
    n = normalize_net_name(net)
    return n.startswith("gnd") or n in ("agnd", "dgnd", "pgnd", "earth", "vss") or n.startswith("unconnected-")


def build_routing_guidance(
    fp_info: dict[str, dict[str, Any]],
    net_to_refs: dict[str, set[str] | list[str]],
    net_widths: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Pure helper: derive deferred test points, a priority routing order and noise-isolation notes.

    Args:
        fp_info: ref -> {"value": str, "footprint": str}.
        net_to_refs: net name -> refs touching it.
        net_widths: Optional net name -> resolved netclass track width (mm), used to rank power trunks.

    Returns:
        {"deferred_test_points": [...], "routing_order": [...], "routing_guidance": [...]}
    """
    net_widths = net_widths or {}
    tps = sorted((r for r in fp_info if _TP_REF_RE.match(r)), key=lambda r: (len(r), r))

    def _txt(ref: str) -> str:
        rec = fp_info.get(ref) or {}
        return f"{rec.get('value', '')} {rec.get('footprint', '')}".replace("_", " ")

    load_refs = {r for r in fp_info if _LOAD_PART_RE.search(_txt(r))}
    analog_conns = sorted(
        (r for r in fp_info if re.match(r"^(J|P|CN|CON|X)\d", r, re.IGNORECASE) and _ANALOG_CONN_RE.search(_txt(r))),
        key=lambda r: (len(r), r),
    )
    inductors = sorted((r for r in fp_info if re.match(r"^L\d", r, re.IGNORECASE)), key=lambda r: (len(r), r))
    switchers = sorted(
        (r for r in fp_info if re.match(r"^(U|IC|PS|VR)\d", r, re.IGNORECASE) and _SWITCHER_RE.search(_txt(r))),
        key=lambda r: (len(r), r),
    )

    power, diff, analog, general, buses = [], [], [], [], []
    for net, refs in net_to_refs.items():
        if not net or _is_ground_like(net):
            continue
        refs_s = set(refs or ())
        if refs_s and refs_s <= set(tps):
            continue  # nets only touching test points
        nn = normalize_net_name(net)
        if _GLOBAL_POWER_RE.match(nn) or _POWERISH_NET_RE.match(nn):
            power.append(net)
        elif _DIFF_PAIR_RE.search(nn):
            diff.append(net)
        elif _ANALOG_NET_RE.search(nn) or (refs_s & set(analog_conns)):
            analog.append(net)
        else:
            general.append(net)
        if _BUS_NET_RE.search(nn):
            buses.append(net)

    def _power_rank(net: str) -> tuple[float, int, str]:
        nn = normalize_net_name(net)
        feeds_load = bool(set(net_to_refs.get(net) or ()) & load_refs)
        if _HIGH_CURRENT_NET_RE.search(nn) or feeds_load:
            tier = 0
        elif _MID_CURRENT_NET_RE.search(nn):
            tier = 1
        else:
            tier = 2
        return (-float(net_widths.get(net, 0.0) or 0.0), tier, nn)

    power.sort(key=_power_rank)
    diff.sort(key=normalize_net_name)
    analog.sort(key=normalize_net_name)
    general.sort(key=normalize_net_name)

    def _step(n: int, cat: str, nets: list[str], note: str, cap: int = 12) -> dict[str, Any]:
        d: dict[str, Any] = {"step": n, "category": cat, "count": len(nets), "nets": nets[:cap], "note": note}
        if len(nets) > cap:
            d["more"] = len(nets) - cap
        return d

    order = [
        _step(1, "diff_pairs", diff, "Route coupled differential pairs first (autoroute_diff_pairs): continuous reference plane, no 2-via under-pad hops."),
        _step(2, "sensitive_analog", analog, "Route short local analog/sensor/decoupling connections (e.g. transistor-to-bias passive, connector-to-series passive/AFE, IC-to-pull-up/feedback network) BEFORE wide global power trunks so power buses never wall off local subcircuits."),
        _step(3, "power_trunks", power, "Widest netclasses (high-current input/supply -> intermediate -> logic rails); route as clean straight buses outside local analog/sensor corridors."),
        _step(4, "general_signals", general, "Remaining digital/control signals (batch with autoroute_nets, then run simplify_traces).", cap=8),
    ]

    guidance: list[str] = [
        "Routing order: diff pairs & critical local analog/decoupling -> power trunks -> general signals; finish with simplify_traces, pours/stitching, tidy_silkscreen, and DRC.",
        "Preserve existing isolated ground islands & driven guard rings (never delete a guard ring or cram parts onto its moat border); keep >= 4 mm clearance between isolation bridges and neighboring ICs/pull-ups.",
        "Keep symmetric subcircuit pairs (e.g. dual FETs, bus pull-ups, multi-channel diode/connector arrays) aligned with matching orientation and power-pin polarity so buses stay straight and planar.",
    ]
    hc_nets = [n for n in power if _power_rank(n)[1] == 0][:6]
    if analog_conns:
        guidance.append(
            f"Keep noisy/high-current trunks ({', '.join(hc_nets) or 'high-current supply'}) away from analog connectors/sensor inputs "
            f"({', '.join(analog_conns[:8])}): do NOT run them along the board edge under/behind these connectors; keep >= 3 mm "
            "separation and cross analog lines at 90 degrees."
        )
    else:
        guidance.append(
            "Keep noisy/high-current trunks (e.g. motor/actuator supply rails) away from analog connectors and sensitive sensor inputs; "
            "never run them along the board edge under those connectors."
        )
    noisy = inductors + [s for s in switchers if s not in inductors]
    if noisy and buses:
        guidance.append(
            f"Keep I2C/USB nets ({', '.join(sorted(buses, key=normalize_net_name)[:6])}) away from switching regulators/inductors "
            f"({', '.join(noisy[:8])}); never route them under an inductor or across the switch node (SW/VSW) copper."
        )
    else:
        guidance.append("Keep I2C/USB nets away from switching regulators and inductors; never route under an inductor or across switch-node copper.")
    if tps:
        guidance.append(
            f"{len(tps)} test point(s) ({', '.join(tps[:10])}{'...' if len(tps) > 10 else ''}) are deferred: place them AFTER routing with `place_test_points`."
        )
    return {"deferred_test_points": tps, "routing_order": order, "routing_guidance": guidance}


def _collect_net_info(board) -> tuple[dict[str, dict[str, Any]], dict[str, set[str]]]:
    """ref -> {value, footprint} and net -> refs from the live board (exception-safe)."""
    fp_info: dict[str, dict[str, Any]] = {}
    net_to_refs: dict[str, set[str]] = defaultdict(set)
    try:
        fps = list(board.get_footprints())
    except Exception:
        return fp_info, net_to_refs
    for fp in fps:
        try:
            ref = fp.reference_field.text.value.strip()
        except Exception:
            continue
        if not ref:
            continue
        try:
            val = fp.value_field.text.value.strip()
        except Exception:
            val = ""
        fp_info[ref] = {"value": val, "footprint": _fp_footprint_name(fp)}
        for p in (fp.definition.pads if getattr(fp, "definition", None) else []):
            pn = p.net.name.strip() if getattr(p, "net", None) and p.net.name else ""
            if pn:
                net_to_refs[pn].add(ref)
    return fp_info, net_to_refs


def _net_track_widths(board, nets: list[str]) -> dict[str, float]:
    """Resolve per-net netclass track widths from project rules (best effort, empty on failure)."""
    out: dict[str, float] = {}
    try:
        from tools.design_rules import load_project_rules_dict, resolve_net_rule

        rules = load_project_rules_dict(board)
        for n in nets:
            try:
                out[n] = float(resolve_net_rule(rules, n).get("track_width_mm") or 0.0)
            except Exception:
                continue
    except Exception:
        pass
    return out


def analyze_board_for_planning() -> str:
    """Inspect the entire board & schematic in one read-only call to prepare a full-board placement plan.

    Works on both partially-placed boards AND fresh netlist imports with NO `Edge.Cuts` outline yet.
    Returns board dimensions/density, locked mechanical anchors, edge-bound components, active ICs,
    schematic/netlist-clustered functional blocks, repeated channel candidates for `replicate_channel`,
    critical signal nets, and concrete unstated design questions to clarify with the user.
    """
    _, board = connect()
    edge_bb = _get_board_edge_bbox(board)
    has_outline = edge_bb is not None
    if edge_bb is not None:
        bx0, by0, bx1, by1 = edge_bb
        board_w, board_h = round(bx1 - bx0, 2), round(by1 - by0, 2)
        board_area = max(board_w * board_h, 1.0)
    else:
        bx0 = by0 = bx1 = by1 = 0.0
        board_w = board_h = 0.0
        board_area = 0.0

    try:
        copper_layers = int(board.get_copper_layer_count())
    except Exception:
        copper_layers = 2

    all_fps = list(board.get_footprints())
    fp_records: dict[str, dict[str, Any]] = {}
    net_to_refs: dict[str, set[str]] = defaultdict(set)
    ref_to_nets: dict[str, set[str]] = defaultdict(set)
    locked_anchors: list[dict[str, Any]] = []
    mounting_holes: list[dict[str, Any]] = []
    edge_bound_parts: list[dict[str, Any]] = []
    active_ics: list[dict[str, Any]] = []
    crystals: list[str] = []
    inductors: list[str] = []
    diff_pair_nets: set[str] = set()
    power_nets: set[str] = set()
    offboard_count = 0
    total_fp_area = 0.0
    tp_refs: set[str] = set()

    for fp in all_fps:
        ref = fp.reference_field.text.value.strip() if fp.reference_field and fp.reference_field.text else ""
        if not ref:
            continue
        if _TP_REF_RE.match(ref):
            tp_refs.add(ref)
        val = fp.value_field.text.value.strip() if fp.value_field and fp.value_field.text else ""
        fp_name = _fp_footprint_name(fp)
        px, py = round(to_mm(fp.position.x), 2), round(to_mm(fp.position.y), 2)
        deg = round(float(fp.orientation.degrees), 1)
        try:
            lyr = board.get_layer_name(int(fp.layer))
        except Exception:
            lyr = "F.Cu"
        locked = bool(fp.locked)
        n_pads = len(fp.definition.pads) if fp.definition else 0
        w_mm, h_mm, area_mm2 = _fp_size_and_area(board, fp)
        on_board = bool(has_outline and (bx0 <= px <= bx1 and by0 <= py <= by1))
        if not on_board:
            offboard_count += 1

        is_mech = bool(_MOUNTING_RE.match(ref) or "mountinghole" in fp_name.lower() or "fiducial" in fp_name.lower())
        if not is_mech:
            total_fp_area += area_mm2

        rec = {
            "ref": ref,
            "value": val,
            "footprint": fp_name,
            "pads": n_pads,
            "size_mm": [w_mm, h_mm],
            "area_mm2": area_mm2,
            "pos_mm": [px, py],
            "rotation_deg": deg,
            "layer": lyr,
            "locked": locked,
            "on_board": on_board,
            "is_mechanical": is_mech,
        }
        fp_records[ref] = rec

        if locked:
            locked_anchors.append({"ref": ref, "value": val, "pos_mm": [px, py], "rotation_deg": deg, "layer": lyr})
        if is_mech:
            mounting_holes.append({"ref": ref, "value": val, "pos_mm": [px, py], "on_board": on_board})
        elif _EDGE_REF_RE.match(ref) or _EDGE_VAL_RE.search(f"{val} {fp_name}"):
            edge_bound_parts.append({"ref": ref, "value": val, "footprint": fp_name, "size_mm": [w_mm, h_mm], "locked": locked})
        if _IC_REF_RE.match(ref) and n_pads >= 4:
            active_ics.append({"ref": ref, "value": val, "footprint": fp_name, "pads": n_pads, "size_mm": [w_mm, h_mm]})
        if (
            (re.match(r"^(Y|X)\d+$", ref, re.IGNORECASE) and not re.search(r"(fuse|holder|conn|blade|jack|term|header)", f"{val} {fp_name}", re.IGNORECASE))
            or "crystal" in val.lower()
            or "mhz" in val.lower()
        ):
            crystals.append(ref)
        if re.match(r"^L\d+$", ref, re.IGNORECASE):
            inductors.append(ref)

        if fp.definition:
            for p in fp.definition.pads:
                pn_raw = p.net.name.strip() if p.net and p.net.name else ""
                if not pn_raw:
                    continue
                pn = normalize_net_name(pn_raw)
                ref_to_nets[ref].add(pn_raw)
                net_to_refs[pn_raw].add(ref)
                if _GLOBAL_POWER_RE.match(pn):
                    if not pn.startswith("unconnected-"):
                        power_nets.add(pn_raw)
                elif _DIFF_PAIR_RE.search(pn):
                    diff_pair_nets.add(pn_raw)

    # 1) Schematic hierarchical sheet groups (highest fidelity if present)
    sheet_groups = _extract_schematic_sheet_groups(board)
    assigned_by_sheet: set[str] = set()
    functional_blocks: list[dict[str, Any]] = []
    for sname, srefs in sorted(sheet_groups.items()):
        present = [r for r in srefs if r in fp_records and not fp_records[r]["is_mechanical"] and r not in tp_refs]
        if not present:
            continue
        assigned_by_sheet.update(present)
        blk_area = round(sum(fp_records[r]["area_mm2"] for r in present), 2)
        anchors = sorted(present, key=lambda r: (-fp_records[r]["pads"], -fp_records[r]["area_mm2"]))[:3]
        functional_blocks.append(
            {
                "name": sname,
                "source": "schematic_sheet",
                "count": len(present),
                "total_fp_area_mm2": blk_area,
                "min_zone_area_mm2": round(blk_area / 0.50, 1),
                "key_parts": [f"{r} ({fp_records[r]['value']})" for r in anchors],
                "refs": present,
            }
        )

    # 2) Non-power signal connectivity graph clustering for remaining non-mechanical parts
    remaining = [
        r for r, rec in fp_records.items() if not rec["is_mechanical"] and r not in assigned_by_sheet and r not in tp_refs
    ]
    adj: dict[str, set[str]] = defaultdict(set)
    for net_name, refs_on_net in net_to_refs.items():
        if _GLOBAL_POWER_RE.match(normalize_net_name(net_name)):
            continue
        valid_refs = [r for r in refs_on_net if r in remaining]
        # Skip global high-fanout buses (>10 parts) so they don't collapse the whole board into 1 mega-component
        if 2 <= len(valid_refs) <= 10:
            for i, ra in enumerate(valid_refs):
                for rb in valid_refs[i + 1:]:
                    adj[ra].add(rb)
                    adj[rb].add(ra)

    # Partition remaining parts into hub-centered clusters if a connected component is huge (>14 parts)
    visited: set[str] = set()
    raw_clusters: list[list[str]] = []
    for r in sorted(remaining, key=lambda x: (-fp_records[x]["pads"], x)):
        if r in visited:
            continue
        comp: list[str] = []
        stack = [r]
        visited.add(r)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in sorted(adj.get(cur, ())):
                if nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        raw_clusters.append(sorted(comp))

    # Break oversized mega-clusters (>16 parts) around multi-pin hub ICs/connectors so zones stay crisp
    final_clusters: list[list[str]] = []
    for comp in raw_clusters:
        if len(comp) <= 16:
            final_clusters.append(comp)
            continue
        hubs = [r for r in comp if fp_records[r]["pads"] >= 4 or r in {e["ref"] for e in edge_bound_parts}]
        hubs.sort(key=lambda r: (-fp_records[r]["pads"], -fp_records[r]["area_mm2"]))
        hubs = hubs[:8]
        if len(hubs) < 2:
            final_clusters.append(comp)
            continue
        # Assign each non-hub part to the hub with strongest direct signal connection (or BFS hop distance)
        sub_map: dict[str, list[str]] = {h: [h] for h in hubs}
        hub_set = set(hubs)
        for r in comp:
            if r in hub_set:
                continue
            direct_hubs = [h for h in hubs if h in adj.get(r, ())]
            if direct_hubs:
                # Prefer smaller/more specific hub (e.g. USB ESD or driver over main 48-pin MCU)
                best_h = min(direct_hubs, key=lambda h: (fp_records[h]["pads"], h))
            else:
                best_h = hubs[0]
            sub_map[best_h].append(r)
        for h in hubs:
            final_clusters.append(sorted(sub_map[h]))

    # Merge tiny 1-part isolated passives into a single 'misc_passives' bucket
    isolated_misc: list[str] = []
    for idx_c, comp in enumerate(sorted(final_clusters, key=lambda c: -sum(fp_records[r]["area_mm2"] for r in c))):
        if len(comp) == 1 and fp_records[comp[0]]["pads"] <= 2 and comp[0] not in {e["ref"] for e in edge_bound_parts}:
            isolated_misc.extend(comp)
            continue
        anchor = max(comp, key=lambda r: (fp_records[r]["pads"], fp_records[r]["area_mm2"]))
        anchor_val = fp_records[anchor]["value"] or fp_records[anchor]["footprint"] or anchor
        blk_area = round(sum(fp_records[r]["area_mm2"] for r in comp), 2)
        top_parts = sorted(comp, key=lambda r: (-fp_records[r]["pads"], -fp_records[r]["area_mm2"]))[:3]
        functional_blocks.append(
            {
                "name": f"{anchor}_{re.sub(r'[^A-Za-z0-9_]+', '_', anchor_val)[:18].strip('_')}",
                "source": "netlist_graph",
                "count": len(comp),
                "total_fp_area_mm2": blk_area,
                "min_zone_area_mm2": round(blk_area / 0.50, 1),
                "key_parts": [f"{r} ({fp_records[r]['value']})" for r in top_parts],
                "refs": comp,
            }
        )
    if isolated_misc:
        blk_area = round(sum(fp_records[r]["area_mm2"] for r in isolated_misc), 2)
        functional_blocks.append(
            {
                "name": "Misc_Passives",
                "source": "isolated_passives",
                "count": len(isolated_misc),
                "total_fp_area_mm2": blk_area,
                "min_zone_area_mm2": round(blk_area / 0.50, 1),
                "key_parts": [f"{r} ({fp_records[r]['value']})" for r in isolated_misc[:4]],
                "refs": sorted(isolated_misc),
            }
        )

    # 3) Repeated isomorphic channel detection (for replicate_channel!)
    # Check both block-level clusters AND hub-stripped signal sub-components (so identical peripheral
    # channels wired into a shared MCU like 4x pump/motor/relay drivers are cleanly discovered!).
    def _channel_sig(refs_c: list[str]) -> tuple[tuple[str, int, str], ...]:
        return tuple(
            sorted(
                (
                    re.sub(r"\d+$", "", r),
                    fp_records[r]["pads"],
                    re.sub(r"\d+", "#", fp_records[r]["value"].upper())[:16],
                )
                for r in refs_c
            )
        )

    candidate_subclusters: list[list[str]] = []
    seen_cluster_keys: set[tuple[str, ...]] = set()

    def _add_candidate(refs_c: list[str]) -> None:
        if not (2 <= len(refs_c) <= 10):
            return
        key = tuple(sorted(refs_c))
        if key not in seen_cluster_keys:
            seen_cluster_keys.add(key)
            candidate_subclusters.append(list(key))

    for blk in functional_blocks:
        _add_candidate(blk["refs"])

    # Also strip high-pin hub ICs (>=12 pads) from non-power signal graph to expose repeated channels
    major_hubs = {r for r, rec in fp_records.items() if rec["pads"] >= 12 and not rec["is_mechanical"]}
    hub_adj: dict[str, set[str]] = defaultdict(set)
    for net_name, refs_on_net in net_to_refs.items():
        if _GLOBAL_POWER_RE.match(normalize_net_name(net_name)):
            continue
        valid_r = [
            r for r in refs_on_net
            if r in fp_records and not fp_records[r]["is_mechanical"] and r not in major_hubs and r not in tp_refs
        ]
        if 2 <= len(valid_r) <= 10:
            for i, ra in enumerate(valid_r):
                for rb in valid_r[i + 1:]:
                    hub_adj[ra].add(rb)
                    hub_adj[rb].add(ra)
    h_vis: set[str] = set()
    for r in sorted(hub_adj.keys()):
        if r in h_vis:
            continue
        comp: list[str] = []
        st = [r]
        h_vis.add(r)
        while st:
            cur = st.pop()
            comp.append(cur)
            for nb in sorted(hub_adj.get(cur, ())):
                if nb not in h_vis:
                    h_vis.add(nb)
                    st.append(nb)
        _add_candidate(comp)

    sig_groups: dict[tuple[tuple[str, int, str], ...], list[list[str]]] = defaultdict(list)
    for refs_c in candidate_subclusters:
        sig_groups[_channel_sig(refs_c)].append(refs_c)
    repeated_channels = [
        {
            "channel_count": len(ch_list),
            "parts_per_channel": len(ch_list[0]),
            "signature": [f"{pfx}({pads}p:{val})" for pfx, pads, val in sig],
            "channels": sorted(ch_list),
        }
        for sig, ch_list in sig_groups.items()
        if len(ch_list) >= 2
    ]

    # Packing density & recommended board dimensions
    packing_density_pct = round((total_fp_area / board_area) * 100.0, 1) if board_area > 0 else None
    rec_area = max(total_fp_area / 0.40, 400.0)
    rec_w = round(math.sqrt(rec_area * 1.25), 1)
    rec_h = round(rec_area / max(rec_w, 1.0), 1)

    # Build targeted list of ONLY genuinely unstated physical decisions
    questions: list[str] = []
    if not has_outline:
        questions.append(
            f"No Edge.Cuts board outline exists yet (~{round(total_fp_area, 1)} mm² total component area; "
            f"recommended minimum ~{rec_w}x{rec_h} mm at 40% density). What board size (W x H mm) and mounting holes do you want?"
        )
    elif packing_density_pct is not None and packing_density_pct > 60.0:
        questions.append(
            f"Current {board_w}x{board_h} mm outline has high component density ({packing_density_pct}%). "
            f"Is single-sided F.Cu assembly required, or can passives go on B.Cu?"
        )
    unlocked_edge = [e["ref"] for e in edge_bound_parts if not e["locked"]]
    if unlocked_edge:
        questions.append(
            f"Which board edges (N/S/E/W) should these unlocked connectors/IO parts sit on: {', '.join(unlocked_edge[:12])}?"
        )
    if copper_layers <= 2 and len(fp_records) >= 40:
        questions.append(
            f"Board is currently {copper_layers}-layer with {len(fp_records)} parts. Keep 2-layer or switch to 4-layer (Sig/GND/PWR/Sig)?"
        )
    if any("esp32" in (ic["value"] + ic["footprint"]).lower() or "ant" in ic["value"].lower() for ic in active_ics):
        questions.append("RF/MCU module detected — which edge should the antenna hang over/face for its copper keepout zone?")
    if repeated_channels:
        questions.append(
            f"Detected {len(repeated_channels)} repeated channel group(s) (e.g. {repeated_channels[0]['channel_count']}x identical channels). "
            f"Should we place 1 template channel cleanly and replicate the rest with `replicate_channel`?"
        )

    zones_count = 0
    zone_hazards: list[str] = []
    try:
        z_list = list(board.get_zones())
        zones_count = len(z_list)
        gnd_pri: list[int] = []
        iso_gnd_pri: list[tuple[str, int]] = []
        for z in z_list:
            zlyrs = [board.get_layer_name(int(l)) for l in (getattr(z, "layers", None) or [])]
            znet = z.net.name if z.net and z.net.name else ""
            is_ko = (callable(getattr(z, "is_rule_area", None)) and z.is_rule_area()) or not znet
            zpri = int(getattr(z, "priority", 0) or 0)
            if is_ko and "Edge.Cuts" in zlyrs:
                zone_hazards.append(f"Keepout zone '{getattr(z, 'name', '') or 'unnamed'}' is on Edge.Cuts instead of copper layers (F.Cu/B.Cu)!")
            if znet.upper() == "GND":
                gnd_pri.append(zpri)
            elif "gnd" in znet.lower() and "iso" in znet.lower():
                iso_gnd_pri.append((znet, zpri))
        if gnd_pri and iso_gnd_pri:
            max_gnd = max(gnd_pri)
            for iname, ipri in iso_gnd_pri:
                if ipri < max_gnd:
                    zone_hazards.append(
                        f"Isolated ground zone '{iname}' has lower priority ({ipri}) than main GND ({max_gnd}) — raise its priority or keep GND polygon strictly outside the moat!"
                    )
    except Exception:
        pass

    # Deferred test points + priority routing order + noise-isolation guidance
    fp_info = {r: {"value": rec["value"], "footprint": rec["footprint"]} for r, rec in fp_records.items()}
    guidance = build_routing_guidance(fp_info, net_to_refs, _net_track_widths(board, sorted(net_to_refs.keys())))
    try:
        _remember_plan_dir(_resolve_plan_dir(board))
    except Exception:
        pass

    return json.dumps(
        {
            "board": board.name,
            "has_edge_cuts": has_outline,
            "edge_cuts_bbox_mm": [round(bx0, 2), round(by0, 2), round(bx1, 2), round(by1, 2)] if has_outline else None,
            "board_size_mm": [board_w, board_h] if has_outline else None,
            "recommended_min_board_mm": [rec_w, rec_h],
            "copper_layers": copper_layers,
            "existing_zones_count": zones_count,
            "zone_hazards": zone_hazards,
            "total_footprints": len(fp_records),
            "offboard_footprints": offboard_count,
            "total_component_area_mm2": round(total_fp_area, 2),
            "packing_density_pct": packing_density_pct,
            "locked_anchors": locked_anchors,
            "mounting_holes": mounting_holes,
            "edge_bound_parts": edge_bound_parts[:30],
            "active_ics_needing_datasheets": active_ics[:25],
            "crystals": sorted(crystals),
            "inductors": sorted(inductors),
            "power_nets": sorted(power_nets)[:25],
            "diff_pair_candidates": sorted(diff_pair_nets)[:25],
            "functional_blocks": functional_blocks,
            "repeated_channel_groups": repeated_channels,
            "deferred_test_points": guidance["deferred_test_points"],
            "recommended_routing_order": guidance["routing_order"],
            "routing_guidance": guidance["routing_guidance"],
            "recommended_questions": questions,
        },
        separators=(",", ":"),
    )


def _format_plan_markdown(plan: dict[str, Any]) -> str:
    """Render a clean human-readable BOARD_PLAN.md from structured board_plan.json."""
    bsize = plan.get("board_size_mm") or [0, 0]
    origin = plan.get("origin_mm") or [100.0, 100.0]
    feas = plan.get("feasibility") or {}
    lines = [
        f"# Board Placement Plan — `{plan.get('board', 'PCB')}`",
        "",
        f"- **Board Size:** `{bsize[0]} × {bsize[1]} mm` (origin `[{origin[0]}, {origin[1]}]`)",
        f"- **Stackup:** {plan.get('stackup', '2-layer')} | **Assembly:** {plan.get('assembly_side', 'F.Cu only')}",
        f"- **Feasibility:** `{feas.get('status', 'unknown').upper()}` — Coverage `{feas.get('coverage_pct', 0)}%` ({feas.get('assigned_count', 0)}/{feas.get('total_non_mech_count', 0)} parts)",
        "",
    ]
    if plan.get("notes"):
        lines += ["## Design Notes", str(plan["notes"]), ""]

    if plan.get("edge_assignments"):
        lines += ["## Edge Assignments", "| Ref | Edge | Notes |", "|---|---|---|"]
        for ea in plan["edge_assignments"]:
            lines.append(f"| `{ea.get('ref', '')}` | **{ea.get('edge', '')}** | {ea.get('notes', '')} |")
        lines.append("")

    if plan.get("zones"):
        lines += [
            "## Floorplan Zones",
            "| # | Zone | Side | Edge | Box (mm) | Parts | Density | Notes |",
            "|---|---|---|---|---|---:|---:|---|",
        ]
        util_by_name = {u["zone"]: u for u in (feas.get("zone_utilization") or [])}
        for i, z in enumerate(plan["zones"], 1):
            zn = z.get("name", f"Zone {i}")
            u = util_by_name.get(zn, {})
            dens = f"{u.get('density_pct', 0)}%" if u else "—"
            box = z.get("box_mm") or []
            box_s = f"`[{box[0]}, {box[1]} → {box[2]}, {box[3]}]`" if len(box) == 4 else "—"
            refs = z.get("refs") or []
            lines.append(
                f"| {i} | **{zn}** | {z.get('side', 'F.Cu')} | {z.get('edge', 'interior')} | {box_s} | {len(refs)} | {dens} | {z.get('notes', '')} |"
            )
        lines.append("")

    if plan.get("keepouts"):
        lines += ["## Keepouts & Isolation", "| Name | Box (mm) | Layers | Reason |", "|---|---|---|---|"]
        for ko in plan["keepouts"]:
            box = ko.get("box_mm") or []
            lyrs = ", ".join(ko.get("layers") or ["F.Cu", "B.Cu"])
            lines.append(f"| **{ko.get('name', 'Keepout')}** | `{box}` | {lyrs} | {ko.get('reason', '')} |")
        lines.append("")

    if plan.get("phases"):
        lines += ["## Execution Phases"]
        sym_map = {"done": "[x]", "in_progress": "[-]", "skipped": "[~]", "pending": "[ ]"}
        for ph in plan["phases"]:
            st = str(ph.get("status", "pending")).lower()
            mark = sym_map.get(st, "[ ]")
            sum_txt = f" — _{ph['summary']}_" if ph.get("summary") else ""
            lines.append(f"- {mark} **`{ph.get('id', '')}` {ph.get('title', '')}**: {ph.get('goal', '')}{sum_txt}")
        lines.append("")

    if plan.get("routing_order"):
        lines += ["## Routing Order"]
        for st in plan["routing_order"]:
            nets = ", ".join(f"`{n}`" for n in (st.get("nets") or [])[:8])
            more = f" (+{st['count'] - min(8, len(st.get('nets') or []))} more)" if st.get("count", 0) > 8 else ""
            lines.append(f"{st.get('step')}. **{st.get('category')}** ({st.get('count', 0)}): {nets}{more} — {st.get('note', '')}")
        lines.append("")
    if plan.get("routing_guidance"):
        lines += ["## Routing Guidance"] + [f"- {g}" for g in plan["routing_guidance"]] + [""]
    if plan.get("deferred_test_points"):
        lines += ["## Deferred Test Points", ", ".join(f"`{r}`" for r in plan["deferred_test_points"]), ""]

    if feas.get("issues"):
        lines += ["## Feasibility Warnings / Checks"]
        for iss in feas["issues"]:
            lines.append(f"- **[{iss.get('severity', 'warn').upper()}]** {iss.get('message', '')}")
        lines.append("")

    return "\n".join(lines)


def _evaluate_plan_feasibility(board, plan: dict[str, Any]) -> dict[str, Any]:
    """Run deterministic geometric & coverage feasibility checks on a proposed floorplan."""
    origin = plan.get("origin_mm") or [100.0, 100.0]
    bsize = plan.get("board_size_mm") or [100.0, 80.0]
    ox0, oy0 = float(origin[0]), float(origin[1])
    ox1, oy1 = ox0 + float(bsize[0]), oy0 + float(bsize[1])

    by_ref = fp_by_ref(board)
    area_by_ref: dict[str, float] = {}
    non_mech_refs: set[str] = set()
    for ref, fp in by_ref.items():
        fp_name = _fp_footprint_name(fp)
        is_mech = bool(_MOUNTING_RE.match(ref) or "mountinghole" in fp_name.lower() or "fiducial" in fp_name.lower())
        _, _, a = _fp_size_and_area(board, fp)
        area_by_ref[ref] = a
        if not is_mech and not _TP_REF_RE.match(ref):
            non_mech_refs.add(ref)

    issues: list[dict[str, str]] = []
    zone_util: list[dict[str, Any]] = []
    seen_refs: Counter[str] = Counter()
    unknown_refs: list[str] = []
    parsed_zones: list[tuple[str, str, tuple[float, float, float, float]]] = []

    for z in plan.get("zones") or []:
        zn = str(z.get("name") or "Zone")
        zside = str(z.get("side") or "F.Cu").strip()
        zrefs = [str(r).strip() for r in (z.get("refs") or []) if str(r).strip()]
        box = z.get("box_mm") or []
        if len(box) != 4:
            issues.append({"severity": "error", "message": f"Zone '{zn}' is missing a valid 4-number box_mm [x0,y0,x1,y1]."})
            continue
        x0, y0 = min(float(box[0]), float(box[2])), min(float(box[1]), float(box[3]))
        x1, y1 = max(float(box[0]), float(box[2])), max(float(box[1]), float(box[3]))
        parsed_zones.append((zn, zside, (x0, y0, x1, y1)))

        if x0 < ox0 - 0.5 or y0 < oy0 - 0.5 or x1 > ox1 + 0.5 or y1 > oy1 + 0.5:
            issues.append(
                {
                    "severity": "error",
                    "message": f"Zone '{zn}' [{x0:.1f},{y0:.1f},{x1:.1f},{y1:.1f}] extends outside board outline [{ox0:.1f},{oy0:.1f},{ox1:.1f},{oy1:.1f}].",
                }
            )

        z_area = max((x1 - x0) * (y1 - y0), 0.1)
        fp_area_sum = 0.0
        for r in zrefs:
            seen_refs[r] += 1
            if r not in by_ref:
                unknown_refs.append(r)
            else:
                fp_area_sum += area_by_ref.get(r, 4.0)
        dens = round((fp_area_sum / z_area) * 100.0, 1)
        zone_util.append(
            {
                "zone": zn,
                "part_count": len(zrefs),
                "fp_area_mm2": round(fp_area_sum, 1),
                "zone_area_mm2": round(z_area, 1),
                "density_pct": dens,
            }
        )
        if dens > 90.0:
            issues.append(
                {
                    "severity": "error",
                    "message": f"Zone '{zn}' is physically overcrowded ({dens}% density: {fp_area_sum:.1f} mm² parts in {z_area:.1f} mm² box). Expand the box or move parts.",
                }
            )
        elif dens > 65.0:
            issues.append(
                {
                    "severity": "warn",
                    "message": f"Zone '{zn}' is tight ({dens}% density); routing channels may get congested.",
                }
            )

    # Check same-side zone-vs-zone overlaps
    def _sides_conflict(s1: str, s2: str) -> bool:
        a, b = s1.lower(), s2.lower()
        if "both" in a or "both" in b or a == b:
            return True
        return False

    for i, (n1, s1, b1) in enumerate(parsed_zones):
        for n2, s2, b2 in parsed_zones[i + 1:]:
            if not _sides_conflict(s1, s2):
                continue
            ox = min(b1[2], b2[2]) - max(b1[0], b2[0])
            oy = min(b1[3], b2[3]) - max(b1[1], b2[1])
            if ox > 0.25 and oy > 0.25:
                issues.append(
                    {
                        "severity": "warn",
                        "message": f"Zones '{n1}' and '{n2}' overlap on {s1}/{s2} by {ox:.1f} x {oy:.1f} mm.",
                    }
                )

    # Check keepout overlaps with zones
    for ko in plan.get("keepouts") or []:
        kbox = ko.get("box_mm") or []
        if len(kbox) != 4:
            continue
        kx0, ky0 = min(float(kbox[0]), float(kbox[2])), min(float(kbox[1]), float(kbox[3]))
        kx1, ky1 = max(float(kbox[0]), float(kbox[2])), max(float(kbox[1]), float(kbox[3]))
        for zn, _, zb in parsed_zones:
            ox = min(kx1, zb[2]) - max(kx0, zb[0])
            oy = min(ky1, zb[3]) - max(ky0, zb[1])
            if ox > 0.25 and oy > 0.25:
                issues.append(
                    {
                        "severity": "warn",
                        "message": f"Zone '{zn}' overlaps keepout '{ko.get('name', 'Keepout')}' by {ox:.1f} x {oy:.1f} mm.",
                    }
                )

    duplicates = sorted(r for r, cnt in seen_refs.items() if cnt > 1)
    if duplicates:
        issues.append({"severity": "warn", "message": f"Duplicate footprint assignments across zones: {', '.join(duplicates[:12])}."})
    if unknown_refs:
        issues.append({"severity": "warn", "message": f"Unknown footprint ref(s) not found on board: {', '.join(sorted(set(unknown_refs))[:12])}."})

    assigned_valid = {r for r in seen_refs if r in non_mech_refs}
    unassigned = sorted(non_mech_refs - assigned_valid)
    coverage_pct = round((len(assigned_valid) / max(len(non_mech_refs), 1)) * 100.0, 1) if non_mech_refs else 100.0
    if unassigned:
        issues.append(
            {
                "severity": "warn",
                "message": f"{len(unassigned)} non-mechanical footprint(s) unassigned to any zone: {', '.join(unassigned[:12])}{'...' if len(unassigned) > 12 else ''}.",
            }
        )

    has_err = any(i["severity"] == "error" for i in issues)
    has_warn = any(i["severity"] == "warn" for i in issues)
    status = "errors" if has_err else ("warnings" if has_warn else "ok")
    return {
        "status": status,
        "coverage_pct": coverage_pct,
        "assigned_count": len(assigned_valid),
        "total_non_mech_count": len(non_mech_refs),
        "unassigned_refs": unassigned[:30],
        "duplicate_refs": duplicates[:20],
        "unknown_refs": sorted(set(unknown_refs))[:20],
        "zone_utilization": zone_util,
        "issues": issues,
    }


def _default_phases(plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Generate a clean EE-ordered execution phase checklist from the zones & edge assignments."""
    edge_refs = [ea.get("ref") for ea in (plan.get("edge_assignments") or []) if ea.get("ref")]
    phases: list[dict[str, Any]] = [
        {
            "id": "p0_rules",
            "title": "Configure NetClasses & Design Rules",
            "goal": "Call set_net_classes (or set_net_class) for power rails, diff pairs, and default signals before placing/routing so trace widths stay 100% consistent.",
            "refs": [],
            "status": "pending",
        },
        {
            "id": "p1_mechanical",
            "title": "Outline, Mounting & Edge Connectors",
            "goal": "Confirm/create Edge.Cuts outline, place & lock mounting holes and edge-bound connectors on assigned edges.",
            "refs": edge_refs,
            "status": "pending",
        }
    ]
    if plan.get("keepouts"):
        phases.append(
            {
                "id": "p2_keepouts",
                "title": "Keepouts & Isolation Boundaries",
                "goal": "Add antenna / high-voltage / analog isolation keepout zones before placing active circuitry.",
                "refs": [],
                "status": "pending",
            }
        )
    for idx, z in enumerate(plan.get("zones") or [], 1):
        zname = str(z.get("name") or f"Zone {idx}")
        phases.append(
            {
                "id": f"p_zone_{idx}",
                "title": f"Place & Route {zname}",
                "goal": f"Place {len(z.get('refs') or [])} part(s) inside {zname} box_mm={z.get('box_mm')} and route internal/critical nets.",
                "refs": list(z.get("refs") or []),
                "zone_name": zname,
                "box_mm": z.get("box_mm"),
                "status": "pending",
            }
        )
    phases.append(
        {
            "id": "p_route_priority",
            "title": "Route Nets in Priority Order",
            "goal": (
                "Route coupled diff pairs and critical local analog/decoupling nets first, then power trunks "
                "(widest netclasses along clean corridors), then general signals. Keep high-current trunks away from "
                "analog/sensor connectors and I2C/USB away from switching regulators/inductors (see plan.routing_order / routing_guidance)."
            ),
            "refs": [],
            "status": "pending",
        }
    )
    tps = list(plan.get("deferred_test_points") or [])
    if tps:
        phases.append(
            {
                "id": "p_test_points",
                "title": "Place Deferred Test Points",
                "goal": f"After routing, place {len(tps)} test point(s) on their routed nets with `place_test_points`.",
                "refs": tps,
                "status": "pending",
            }
        )
    phases.append(
        {
            "id": "p_final_signoff",
            "title": "Pours, GND Stitching & Final Sign-off",
            "goal": "Add/refill copper pours, fix isolated GND islands & thermals, tidy silkscreen, and run final DRC + visual check.",
            "refs": [],
            "status": "pending",
        }
    )
    return phases


def _norm_edge(edge: Any) -> str:
    """Normalize edge aliases (north/top/N, south/bottom/S, east/right/E, west/left/W) -> 'N'|'S'|'E'|'W'|''."""
    s = str(edge or "").strip().lower()
    if s in ("n", "north", "top", "up"):
        return "N"
    if s in ("s", "south", "bottom", "bot", "down"):
        return "S"
    if s in ("e", "east", "right"):
        return "E"
    if s in ("w", "west", "left"):
        return "W"
    return ""


def _load_plan_font(size: int):
    """Load a crisp scalable font (Pillow 10+ load_default(size=...) or fallback)."""
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def save_board_plan(
    zones: list[dict[str, Any]],
    board_size_mm: list[float] | None = None,
    origin_mm: list[float] | None = None,
    edge_assignments: list[dict[str, Any]] | None = None,
    keepouts: list[dict[str, Any]] | None = None,
    phases: list[dict[str, Any]] | None = None,
    stackup: str = "2-layer",
    assembly_side: str = "F.Cu only",
    routing_rules: dict[str, Any] | None = None,
    notes: str = "",
) -> str:
    """Save a structured whole-board placement & routing plan and run deterministic feasibility checks.

    Writes `<project>/.kicad-pilot/board_plan.json` and `BOARD_PLAN.md` without modifying `.kicad_pcb` or `.kicad_sch`.

    Args:
        zones: List of zone dicts: `{"name": str, "refs": [str], "box_mm": [x0,y0,x1,y1], "edge": "N|S|E|W|interior", "side": "F.Cu|B.Cu|both", "notes": str}`.
        board_size_mm: Optional [width_mm, height_mm]; defaults to live Edge.Cuts dimensions if present.
        origin_mm: Optional [x0_mm, y0_mm] board top-left origin; defaults to live Edge.Cuts origin or [100.0, 100.0].
        edge_assignments: Optional list of `{"ref": str, "edge": "N|S|E|W", "notes": str}` for connectors/switches/LEDs.
        keepouts: Optional list of `{"name": str, "box_mm": [x0,y0,x1,y1], "layers": ["F.Cu","B.Cu"], "reason": str}`.
        phases: Optional ordered list of execution phase dicts (`id`, `title`, `goal`, `refs`, `status`). Auto-generated if omitted.
        stackup: Stackup description (e.g. '2-layer', '4-layer Sig/GND/PWR/Sig').
        assembly_side: Assembly constraint (e.g. 'F.Cu only', 'Double-sided').
        routing_rules: Optional dict of planned track/via/diff-pair rules.
        notes: General layout rationale and agreed human requirements.
    """
    _, board = connect()
    edge_bb = _get_board_edge_bbox(board)
    if origin_mm and len(origin_mm) == 2:
        ox, oy = round(float(origin_mm[0]), 2), round(float(origin_mm[1]), 2)
    elif edge_bb is not None:
        ox, oy = round(edge_bb[0], 2), round(edge_bb[1], 2)
    else:
        ox, oy = 100.0, 100.0

    if board_size_mm and len(board_size_mm) == 2:
        bw, bh = round(float(board_size_mm[0]), 2), round(float(board_size_mm[1]), 2)
    elif edge_bb is not None:
        bw, bh = round(edge_bb[2] - edge_bb[0], 2), round(edge_bb[3] - edge_bb[1], 2)
    else:
        return json.dumps(
            {"status": "error", "error": "No Edge.Cuts outline exists on board; provide `board_size_mm=[width_mm, height_mm]`."}
        )

    plan_dir = _resolve_plan_dir(board)
    plan_json_path = plan_dir / "board_plan.json"
    plan_md_path = plan_dir / "BOARD_PLAN.md"

    prev_version = 0
    if plan_json_path.is_file():
        try:
            prev = json.loads(plan_json_path.read_text(encoding="utf-8"))
            prev_version = int(prev.get("version", 0))
        except Exception:
            pass

    norm_zones: list[dict[str, Any]] = []
    for idx, z in enumerate(zones or [], 1):
        zd = dict(z)
        zd["name"] = str(zd.get("name") or zd.get("label") or zd.get("id") or f"Zone {idx}").strip()
        if zd.get("edge"):
            ne = _norm_edge(zd["edge"])
            if ne:
                zd["edge"] = ne
        norm_zones.append(zd)

    norm_keepouts: list[dict[str, Any]] = []
    for idx, ko in enumerate(keepouts or [], 1):
        kd = dict(ko)
        kd["name"] = str(kd.get("name") or kd.get("label") or kd.get("reason") or f"Keepout {idx}").strip()
        norm_keepouts.append(kd)

    norm_edges: list[dict[str, Any]] = []
    for ea in edge_assignments or []:
        ed = dict(ea)
        ne = _norm_edge(ed.get("edge"))
        if ne:
            ed["edge"] = ne
        norm_edges.append(ed)

    plan: dict[str, Any] = {
        "version": prev_version + 1,
        "updated_at": round(time.time(), 2),
        "board": board.name,
        "origin_mm": [ox, oy],
        "board_size_mm": [bw, bh],
        "board_bbox_mm": [ox, oy, round(ox + bw, 2), round(oy + bh, 2)],
        "stackup": stackup,
        "assembly_side": assembly_side,
        "edge_assignments": norm_edges,
        "keepouts": norm_keepouts,
        "zones": norm_zones,
        "routing_rules": dict(routing_rules or {}),
        "notes": notes,
    }
    try:
        fp_info_g, n2r_g = _collect_net_info(board)
        guidance = build_routing_guidance(fp_info_g, n2r_g, _net_track_widths(board, sorted(n2r_g.keys())))
        plan["deferred_test_points"] = guidance["deferred_test_points"]
        plan["routing_order"] = guidance["routing_order"]
        plan["routing_guidance"] = guidance["routing_guidance"]
    except Exception:
        pass
    if phases:
        norm_phases = []
        for idx, ph in enumerate(phases, 1):
            norm_phases.append(
                {
                    "id": str(ph.get("id") or f"p{idx}"),
                    "title": str(ph.get("title") or f"Phase {idx}"),
                    "goal": str(ph.get("goal") or ""),
                    "refs": list(ph.get("refs") or []),
                    "zone_name": ph.get("zone_name"),
                    "box_mm": ph.get("box_mm"),
                    "status": str(ph.get("status") or "pending").lower(),
                    "summary": str(ph.get("summary") or ""),
                }
            )
        plan["phases"] = norm_phases
    else:
        plan["phases"] = _default_phases(plan)

    feasibility = _evaluate_plan_feasibility(board, plan)
    plan["feasibility"] = feasibility

    plan_dir.mkdir(parents=True, exist_ok=True)
    plan_json_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    plan_md_path.write_text(_format_plan_markdown(plan), encoding="utf-8")
    _remember_plan_dir(plan_dir)

    return json.dumps(
        {
            "status": "ok",
            "version": plan["version"],
            "plan_json_path": str(plan_json_path),
            "plan_md_path": str(plan_md_path),
            "board_size_mm": plan["board_size_mm"],
            "zone_count": len(plan["zones"]),
            "phase_count": len(plan["phases"]),
            "feasibility": feasibility,
        },
        separators=(",", ":"),
    )


def _trunc(s: Any, n: int) -> str:
    t = str(s or "")
    return t if len(t) <= n else t[: max(0, n - 1)] + "\u2026"


def compact_plan(plan: dict[str, Any], max_bytes: int = 5800) -> dict[str, Any]:
    """Return a compact view of a board plan (drops bulky per-ref notes / overlay geometry, truncates text)."""
    known = {
        "version", "updated_at", "board", "origin_mm", "board_size_mm", "board_bbox_mm", "stackup", "assembly_side",
        "edge_assignments", "keepouts", "zones", "routing_rules", "notes", "phases", "feasibility",
        "deferred_test_points", "routing_order", "routing_guidance",
    }
    out: dict[str, Any] = {k: plan.get(k) for k in ("version", "board", "origin_mm", "board_size_mm", "stackup", "assembly_side") if k in plan}
    omitted = sorted(k for k in plan if k not in known)
    if plan.get("notes"):
        out["notes"] = _trunc(plan["notes"], 300)
    out["edge_assignments"] = [
        {"ref": e.get("ref"), "edge": e.get("edge"), **({"notes": _trunc(e.get("notes"), 50)} if e.get("notes") else {})}
        for e in (plan.get("edge_assignments") or [])
    ]
    out["keepouts"] = [
        {"name": k.get("name"), "box_mm": k.get("box_mm"), "layers": k.get("layers")} for k in (plan.get("keepouts") or [])
    ]
    out["zones"] = [
        {
            "name": z.get("name"),
            "side": z.get("side", "F.Cu"),
            "edge": z.get("edge", "interior"),
            "box_mm": z.get("box_mm"),
            "refs": list(z.get("refs") or []),
        }
        for z in (plan.get("zones") or [])
    ]
    out["phases"] = [
        {
            "id": ph.get("id"),
            "title": _trunc(ph.get("title"), 60),
            "status": ph.get("status", "pending"),
            "refs": len(ph.get("refs") or []),
            **({"goal": _trunc(ph.get("goal"), 140)} if ph.get("status", "pending") in ("pending", "in_progress") and ph.get("goal") else {}),
            **({"summary": _trunc(ph.get("summary"), 100)} if ph.get("summary") else {}),
        }
        for ph in (plan.get("phases") or [])
    ]
    if plan.get("routing_rules"):
        rr = json.dumps(plan["routing_rules"])
        out["routing_rules"] = plan["routing_rules"] if len(rr) <= 600 else _trunc(rr, 600)
    if plan.get("routing_order"):
        out["routing_order"] = [
            {"step": s.get("step"), "category": s.get("category"), "count": s.get("count"), "nets": (s.get("nets") or [])[:6]}
            for s in plan["routing_order"]
        ]
    if plan.get("routing_guidance"):
        out["routing_guidance"] = [_trunc(g, 220) for g in plan["routing_guidance"]]
    if plan.get("deferred_test_points"):
        out["deferred_test_points"] = list(plan["deferred_test_points"])
    feas = plan.get("feasibility") or {}
    if feas:
        out["feasibility"] = {
            "status": feas.get("status"),
            "coverage_pct": feas.get("coverage_pct"),
            "unassigned_refs": (feas.get("unassigned_refs") or [])[:12],
            "issues": [_trunc(i.get("message"), 140) for i in (feas.get("issues") or [])[:6]],
        }
    if omitted:
        out["omitted_fields"] = omitted

    # Hard size cap: progressively shrink the bulkiest lists
    def _size() -> int:
        return len(json.dumps(out, separators=(",", ":")))

    if _size() > max_bytes:
        for z in out["zones"]:
            refs = z["refs"]
            if len(refs) > 8:
                z["refs"] = refs[:8]
                z["more_refs"] = len(refs) - 8
    if _size() > max_bytes:
        out["phases"] = [{"id": p["id"], "status": p["status"]} for p in out["phases"]]
    if _size() > max_bytes:
        for z in out["zones"]:
            z["ref_count"] = len(z.pop("refs", [])) + int(z.pop("more_refs", 0))
    if _size() > max_bytes and out.get("deferred_test_points"):
        tps = out["deferred_test_points"]
        out["deferred_test_points"] = tps[:10] + ([f"+{len(tps) - 10} more"] if len(tps) > 10 else [])
    return out


def get_board_plan(compact: bool = True) -> str:
    """Load the saved board placement plan (`board_plan.json`) for the active project, if one exists.

    Args:
        compact: If True (default), return a compact summary (<~6 KB even for 100+ part boards: zone refs,
            phase statuses, routing order, truncated notes/issues; bulky per-ref notes & overlay geometry
            omitted). Pass False for the full raw JSON.
    """
    board = None
    try:
        _, board = connect()
    except Exception:
        pass
    plan_dir = _resolve_plan_dir(board)
    plan_json_path = plan_dir / "board_plan.json"
    if not plan_json_path.is_file():
        return json.dumps({"status": "no_plan", "note": "No board_plan.json saved for this project yet."})
    try:
        plan = json.loads(plan_json_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return json.dumps({"status": "error", "error": f"Failed to read board_plan.json: {exc}"})
    _remember_plan_dir(plan_dir)
    if compact:
        return json.dumps(
            {"status": "ok", "compact": True, "plan_json_path": str(plan_json_path), "plan": compact_plan(plan)},
            separators=(",", ":"),
        )
    return json.dumps({"status": "ok", "plan_json_path": str(plan_json_path), "plan": plan}, separators=(",", ":"))


def update_plan_phase(
    phase_id: str = "",
    status: str = "done",
    summary: str = "",
    phase_ids: list[str] | None = None,
) -> str:
    """Update the execution status of one or more phases in `board_plan.json` and regenerate `BOARD_PLAN.md`.

    Uses the cached plan directory from the last `analyze_board_for_planning` / `save_board_plan` /
    `get_board_plan` call, so it normally does not touch KiCad IPC at all.

    Args:
        phase_id: Phase ID from `get_board_plan()` (e.g. 'p1_mechanical', 'p_zone_1'), or a comma-separated
            list ('p_zone_1,p_zone_2') to mark several phases at once.
        status: One of 'pending', 'in_progress', 'done', or 'skipped' (applied to every listed phase).
        summary: Short summary of what was placed/routed (applied to every listed phase).
        phase_ids: Optional explicit list of phase IDs (merged with `phase_id`).
    """
    st_norm = status.strip().lower()
    if st_norm not in ("pending", "in_progress", "done", "skipped"):
        return json.dumps({"status": "error", "error": f"Invalid status '{status}'. Use pending|in_progress|done|skipped."})

    wanted: list[str] = []
    for raw in [*(str(phase_id or "").split(",")), *[str(x) for x in (phase_ids or [])]]:
        pid = raw.strip()
        if pid and pid not in wanted:
            wanted.append(pid)
    if not wanted:
        return json.dumps({"status": "error", "error": "Provide phase_id (comma-separated allowed) or phase_ids=[...]."})

    plan_dir = _cached_plan_dir()
    used_cache = plan_dir is not None
    if plan_dir is None:
        board = None
        try:
            _, board = connect()
        except Exception:
            pass
        plan_dir = _resolve_plan_dir(board)
    plan_json_path = plan_dir / "board_plan.json"
    plan_md_path = plan_dir / "BOARD_PLAN.md"
    if not plan_json_path.is_file():
        return json.dumps({"status": "error", "error": "No board_plan.json found for this project."})
    _remember_plan_dir(plan_dir)

    plan = json.loads(plan_json_path.read_text(encoding="utf-8"))
    by_id = {str(ph.get("id")): ph for ph in (plan.get("phases") or [])}
    matched: list[dict[str, Any]] = []
    not_found: list[str] = []
    for pid in wanted:
        ph = by_id.get(pid)
        if ph is None:
            not_found.append(pid)
            continue
        ph["status"] = st_norm
        if summary:
            ph["summary"] = summary
        matched.append(ph)
    if not matched:
        return json.dumps(
            {
                "status": "error",
                "error": f"Phase(s) {', '.join(repr(p) for p in not_found)} not found.",
                "available_phases": list(by_id.keys()),
            }
        )

    plan["updated_at"] = round(time.time(), 2)
    plan_json_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    plan_md_path.write_text(_format_plan_markdown(plan), encoding="utf-8")
    done_cnt = sum(1 for ph in plan["phases"] if ph.get("status") in ("done", "skipped"))
    resp: dict[str, Any] = {
        "status": "ok" if not not_found else "partial",
        "phase": {k: matched[0].get(k) for k in ("id", "title", "status", "summary")},
        "completed_phases": done_cnt,
        "total_phases": len(plan["phases"]),
        "used_cached_plan_dir": used_cache,
    }
    if len(matched) > 1:
        resp["phases_updated"] = [ph.get("id") for ph in matched]
    if not_found:
        resp["not_found"] = not_found
        resp["available_phases"] = list(by_id.keys())
    return json.dumps(resp, separators=(",", ":"))


def render_floorplan_plan(max_size: int = 1200) -> list[Any]:
    """Render a clean 2D visual floorplan mockup PNG from the saved `board_plan.json` directly into chat.

    100% read-only (zero edits to KiCad) and works even before `Edge.Cuts` is drawn! Shows the proposed
    board outline, color-coded functional zones with density %, member ref badges, edge-connector assignments,
    keepout hatch zones, and any already-locked footprints/mounting holes.

    Args:
        max_size: Maximum PNG dimension in pixels (default 1200).
    """
    from PIL import Image, ImageDraw

    _, board = connect()
    plan_dir = _resolve_plan_dir(board)
    plan_json_path = plan_dir / "board_plan.json"
    if not plan_json_path.is_file():
        return [
            mtypes.TextContent(
                type="text",
                text=json.dumps({"status": "error", "error": "No saved plan found. Call save_board_plan first."}),
            )
        ]
    plan = json.loads(plan_json_path.read_text(encoding="utf-8"))
    ox, oy = [float(v) for v in (plan.get("origin_mm") or [100.0, 100.0])]
    bw, bh = [max(float(v), 5.0) for v in (plan.get("board_size_mm") or [100.0, 80.0])]
    bx0, by0, bx1, by1 = ox, oy, ox + bw, oy + bh

    margin = 84
    footer_h = 52
    avail = max(480, int(max_size) - 2 * margin)
    scale = avail / max(bw, bh)
    img_w = int(round(bw * scale)) + 2 * margin
    img_h = int(round(bh * scale)) + 2 * margin + footer_h

    # RGB base + RGBA ImageDraw guarantees true alpha-blending over dark substrate (opaque PNG, no washed-out boxes!)
    img = Image.new("RGB", (img_w, img_h), (14, 17, 24))
    draw = ImageDraw.Draw(img, "RGBA")
    f_hdr = _load_plan_font(18)
    f_title = _load_plan_font(15)
    f_body = _load_plan_font(13)
    f_small = _load_plan_font(11)

    def to_px(x_mm: float, y_mm: float) -> tuple[int, int]:
        return (int(round(margin + (x_mm - bx0) * scale)), int(round(margin + (y_mm - by0) * scale)))

    # Board substrate fill + crisp Edge.Cuts outline
    p_tl, p_br = to_px(bx0, by0), to_px(bx1, by1)
    draw.rectangle([p_tl[0], p_tl[1], p_br[0], p_br[1]], fill=(22, 28, 40, 255), outline=(148, 163, 184, 255), width=2)

    # Subtle 10% ruler grid
    for step in range(10, 100, 10):
        gx = int(round(p_tl[0] + (p_br[0] - p_tl[0]) * (step / 100.0)))
        gy = int(round(p_tl[1] + (p_br[1] - p_tl[1]) * (step / 100.0)))
        draw.line([(gx, p_tl[1]), (gx, p_br[1])], fill=(51, 65, 85, 90), width=1)
        draw.line([(p_tl[0], gy), (p_br[0], gy)], fill=(51, 65, 85, 90), width=1)
        draw.text((gx - 8, p_tl[1] - 18), f"{step}", fill=(100, 116, 139, 230), font=f_small)
        draw.text((p_tl[0] - 26, gy - 6), f"{step}", fill=(100, 116, 139, 230), font=f_small)

    # Color palette for functional zones
    palette = [
        ((56, 189, 248, 42), (56, 189, 248, 235)),   # sky
        ((167, 139, 250, 42), (167, 139, 250, 235)), # violet
        ((52, 211, 153, 42), (52, 211, 153, 235)),   # emerald
        ((251, 191, 36, 42), (251, 191, 36, 235)),   # amber
        ((244, 114, 182, 42), (244, 114, 182, 235)), # pink
        ((96, 165, 250, 42), (96, 165, 250, 235)),   # blue
        ((251, 146, 60, 42), (251, 146, 60, 235)),   # orange
        ((45, 212, 191, 42), (45, 212, 191, 235)),   # teal
    ]
    feas = plan.get("feasibility") or {}
    util_by_name = {u["zone"]: u for u in (feas.get("zone_utilization") or [])}

    for idx, z in enumerate(plan.get("zones") or []):
        box = z.get("box_mm") or []
        if len(box) != 4:
            continue
        x0, y0 = min(float(box[0]), float(box[2])), min(float(box[1]), float(box[3]))
        x1, y1 = max(float(box[0]), float(box[2])), max(float(box[1]), float(box[3]))
        z_tl, z_br = to_px(x0, y0), to_px(x1, y1)
        fill_c, stroke_c = palette[idx % len(palette)]
        zname = str(z.get("name") or z.get("label") or z.get("id") or f"Zone {idx + 1}")
        u = util_by_name.get(zname, {})
        dens = u.get("density_pct")
        if dens is not None and dens > 90.0:
            stroke_c = (248, 113, 113, 255)
        draw.rectangle([z_tl[0], z_tl[1], z_br[0], z_br[1]], fill=fill_c, outline=stroke_c, width=2)
        title = f"{idx + 1}. {zname}"
        if dens is not None:
            title += f" ({dens}%)"
        draw.text((z_tl[0] + 8, z_tl[1] + 6), title, fill=stroke_c, font=f_title)
        refs = z.get("refs") or []
        if refs:
            refs_line = ", ".join(refs[:8]) + (f" +{len(refs) - 8}" if len(refs) > 8 else "")
            draw.text((z_tl[0] + 8, z_tl[1] + 26), refs_line, fill=(226, 232, 240, 225), font=f_body)

    # Hatched keepout zones
    for ko in plan.get("keepouts") or []:
        box = ko.get("box_mm") or []
        if len(box) != 4:
            continue
        x0, y0 = min(float(box[0]), float(box[2])), min(float(box[1]), float(box[3]))
        x1, y1 = max(float(box[0]), float(box[2])), max(float(box[1]), float(box[3]))
        k_tl, k_br = to_px(x0, y0), to_px(x1, y1)
        draw.rectangle([k_tl[0], k_tl[1], k_br[0], k_br[1]], fill=(239, 68, 68, 44), outline=(248, 113, 113, 240), width=2)
        # Diagonal hatch
        span = (k_br[0] - k_tl[0]) + (k_br[1] - k_tl[1])
        for d in range(12, span, 14):
            sx = k_tl[0] + min(d, k_br[0] - k_tl[0])
            sy = k_tl[1] + max(0, d - (k_br[0] - k_tl[0]))
            ex = k_tl[0] + max(0, d - (k_br[1] - k_tl[1]))
            ey = k_tl[1] + min(d, k_br[1] - k_tl[1])
            draw.line([(sx, sy), (ex, ey)], fill=(248, 113, 113, 100), width=1)
        kname = str(ko.get("name") or ko.get("label") or "Keepout")
        draw.text((k_tl[0] + 8, k_tl[1] + 6), f"KEEPOUT: {kname}", fill=(252, 165, 165, 255), font=f_title)

    # Edge assignment markers (pinned if position_mm given, plus clean perimeter edge pills)
    edge_buckets: dict[str, list[str]] = defaultdict(list)
    for ea in plan.get("edge_assignments") or []:
        e = _norm_edge(ea.get("edge"))
        r = str(ea.get("ref") or "").strip()
        if not r:
            continue
        if e:
            edge_buckets[e].append(r)
        pos_mm = ea.get("position_mm")
        if isinstance(pos_mm, (list, tuple)) and len(pos_mm) == 2:
            ex_px, ey_px = to_px(float(pos_mm[0]), float(pos_mm[1]))
            # Draw amber edge connector pin marker
            draw.rounded_rectangle(
                [ex_px - 18, ey_px - 10, ex_px + 18, ey_px + 10],
                radius=4,
                fill=(245, 158, 11, 220),
                outline=(254, 243, 199, 255),
                width=1,
            )
            draw.text((ex_px - 12, ey_px - 7), r[:4], fill=(15, 23, 42, 255), font=f_small)
    for e, rlist in edge_buckets.items():
        lbl = f"{e}: {', '.join(rlist[:6])}" + (f" +{len(rlist) - 6}" if len(rlist) > 6 else "")
        if e == "N":
            pos = (p_tl[0] + 10, max(36, p_tl[1] - 40))
        elif e == "S":
            pos = (p_tl[0] + 10, p_br[1] + 12)
        elif e == "W":
            pos = (8, p_tl[1] - 40 if p_tl[1] >= 54 else p_tl[1] + 8)
            # Place stacked cleanly along left margin
            draw.text((6, (p_tl[1] + p_br[1]) // 2 - 22), "W EDGE", fill=(251, 191, 36, 240), font=f_small)
            for li, rname in enumerate(rlist[:6]):
                draw.text((10, (p_tl[1] + p_br[1]) // 2 - 6 + li * 15), rname, fill=(253, 224, 71, 240), font=f_small)
            continue
        else:
            draw.text((p_br[0] + 8, (p_tl[1] + p_br[1]) // 2 - 22), "E EDGE", fill=(251, 191, 36, 240), font=f_small)
            for li, rname in enumerate(rlist[:6]):
                draw.text((p_br[0] + 10, (p_tl[1] + p_br[1]) // 2 - 6 + li * 15), rname, fill=(253, 224, 71, 240), font=f_small)
            continue
        draw.text(pos, lbl, fill=(251, 191, 36, 245), font=f_body)

    # Overlay already-locked footprints & mounting holes inside board outline
    for fp in board.get_footprints():
        ref = fp.reference_field.text.value.strip() if fp.reference_field and fp.reference_field.text else ""
        px, py = to_mm(fp.position.x), to_mm(fp.position.y)
        if not (bx0 <= px <= bx1 and by0 <= py <= by1):
            continue
        is_mh = bool(_MOUNTING_RE.match(ref))
        if not fp.locked and not is_mh:
            continue
        cx, cy = to_px(px, py)
        if is_mh:
            draw.ellipse([cx - 9, cy - 9, cx + 9, cy + 9], fill=(14, 116, 144, 90), outline=(56, 224, 255, 245), width=2)
            draw.text((cx + 12, cy - 7), ref, fill=(125, 211, 252, 245), font=f_body)
        else:
            draw.rectangle([cx - 6, cy - 6, cx + 6, cy + 6], fill=(250, 204, 21, 210), outline=(254, 240, 138, 255), width=1)
            draw.text((cx + 9, cy - 7), f"{ref}*", fill=(254, 240, 138, 245), font=f_body)

    # Header & Footer status bar
    f_status = str(feas.get("status", "ok")).upper()
    s_col = (52, 211, 153, 255) if f_status == "OK" else ((251, 191, 36, 255) if f_status == "WARNINGS" else (248, 113, 113, 255))
    draw.text(
        (margin, 14),
        f"FLOORPLAN v{plan.get('version', 1)} - {plan.get('board', 'PCB')} ({bw}x{bh} mm, {plan.get('stackup', '2L')})",
        fill=(241, 245, 249, 255),
        font=f_hdr,
    )
    draw.text(
        (margin, img_h - footer_h + 16),
        f"Feasibility: {f_status} | Coverage: {feas.get('coverage_pct', 0)}% | Zones: {len(plan.get('zones') or [])} | Phases: {len(plan.get('phases') or [])} | * = locked anchor",
        fill=s_col,
        font=f_body,
    )

    renders_dir = REPO_ROOT / ".renders"
    renders_dir.mkdir(parents=True, exist_ok=True)
    out_png = renders_dir / f"plan_floorplan_{os.getpid()}_{uuid.uuid4().hex[:6]}.png"
    img.save(out_png)

    meta = {
        "status": "ok",
        "image_path": str(out_png),
        "plan_version": plan.get("version", 1),
        "board_size_mm": [bw, bh],
        "feasibility_status": feas.get("status", "ok"),
        "coverage_pct": feas.get("coverage_pct", 0),
    }
    return [
        mtypes.TextContent(type="text", text=json.dumps(meta, separators=(",", ":"))),
        MCPImage(path=out_png).to_image_content(),
    ]


def preview_floorplan_overlay(action: str = "draw", layer: str = "User.Drawings") -> str:
    """Draw or clear non-copper floorplan zone boxes & labels on a KiCad documentation layer (live canvas preview).

    Safe in Plan Mode: strictly restricted to non-copper documentation layers (`User.Drawings`, `User.Comments`,
    `Eco1.User`, `Eco2.User`). Never touches copper, footprints, nets, Edge.Cuts, or schematics.

    Args:
        action: 'draw' (project saved plan zones onto live canvas) or 'clear' (remove all [KP-PLAN] overlay items).
        layer: Documentation layer name (default 'User.Drawings').
    """
    act = action.strip().lower()
    if act not in ("draw", "clear"):
        return json.dumps({"status": "error", "error": "action must be 'draw' or 'clear'."})
    matched_lyr = next((l for l in ALLOWED_OVERLAY_LAYERS if l.lower() == layer.strip().lower()), None)
    if matched_lyr is None:
        return json.dumps(
            {
                "status": "error",
                "error": f"Layer '{layer}' is not allowed for floorplan overlays. Use one of: {list(ALLOWED_OVERLAY_LAYERS)}.",
            }
        )

    _, board = connect()
    layer_id = resolve_layer(board, matched_lyr)
    plan_dir = _resolve_plan_dir(board)
    plan_json_path = plan_dir / "board_plan.json"
    overlay_meta_path = plan_dir / ".overlay_boxes.json"

    # Identify previously created overlay boxes & [KP-PLAN] text labels on `layer_id`
    prev_boxes: list[list[float]] = []
    if overlay_meta_path.is_file():
        try:
            prev_boxes = json.loads(overlay_meta_path.read_text(encoding="utf-8"))
        except Exception:
            prev_boxes = []

    to_remove: list[Any] = []
    try:
        for txt in board.get_text():
            if int(txt.layer) == int(layer_id) and str(getattr(txt, "value", "")).startswith(PLAN_TAG_PREFIX):
                to_remove.append(txt)
    except Exception:
        pass
    try:
        for sh in board.get_shapes():
            if int(sh.layer) != int(layer_id) or not isinstance(sh, BoardRectangle):
                continue
            tl = (round(to_mm(sh.top_left.x), 2), round(to_mm(sh.top_left.y), 2))
            br = (round(to_mm(sh.bottom_right.x), 2), round(to_mm(sh.bottom_right.y), 2))
            for pb in prev_boxes:
                if len(pb) == 4 and abs(tl[0] - pb[0]) <= 0.05 and abs(tl[1] - pb[1]) <= 0.05 and abs(br[0] - pb[2]) <= 0.05 and abs(br[1] - pb[3]) <= 0.05:
                    to_remove.append(sh)
                    break
    except Exception:
        pass

    if act == "clear":
        if to_remove:
            with live_commit(board, f"KiCad Pilot: clear {len(to_remove)} floorplan overlay item(s)"):
                board.remove_items(to_remove)
        try:
            overlay_meta_path.unlink(missing_ok=True)
        except Exception:
            pass
        return json.dumps({"status": "ok", "action": "clear", "layer": matched_lyr, "removed": len(to_remove)}, separators=(",", ":"))

    if not plan_json_path.is_file():
        return json.dumps({"status": "error", "error": "No saved board_plan.json found. Call save_board_plan first."})
    plan = json.loads(plan_json_path.read_text(encoding="utf-8"))

    new_items: list[Any] = []
    drawn_boxes: list[list[float]] = []

    def _add_box(label: str, box: list[float], stroke_mm: float = 0.2) -> None:
        if len(box) != 4:
            return
        x0, y0 = round(min(float(box[0]), float(box[2])), 2), round(min(float(box[1]), float(box[3])), 2)
        x1, y1 = round(max(float(box[0]), float(box[2])), 2), round(max(float(box[1]), float(box[3])), 2)
        rect = BoardRectangle()
        rect.layer = layer_id
        rect.top_left = Vector2.from_xy_mm(x0, y0)
        rect.bottom_right = Vector2.from_xy_mm(x1, y1)
        rect.attributes.stroke.width = from_mm(stroke_mm)
        new_items.append(rect)
        drawn_boxes.append([x0, y0, x1, y1])

        bt = BoardText()
        bt.layer = layer_id
        bt.value = f"{PLAN_TAG_PREFIX} {label}"
        bt.position = Vector2.from_xy_mm(round(0.5 * (x0 + x1), 2), round(y0 + min(2.0, 0.2 * (y1 - y0)), 2))
        new_items.append(bt)

    for idx, z in enumerate(plan.get("zones") or [], 1):
        _add_box(f"{idx}. {z.get('name', 'Zone')}", z.get("box_mm") or [], stroke_mm=0.2)
    for ko in plan.get("keepouts") or []:
        _add_box(f"KEEPOUT: {ko.get('name', 'Keepout')}", ko.get("box_mm") or [], stroke_mm=0.35)

    with live_commit(board, f"KiCad Pilot: draw floorplan overlay ({len(drawn_boxes)} zones on {matched_lyr})"):
        if to_remove:
            board.remove_items(to_remove)
        if new_items:
            board.create_items(new_items)

    plan_dir.mkdir(parents=True, exist_ok=True)
    overlay_meta_path.write_text(json.dumps(drawn_boxes), encoding="utf-8")
    return json.dumps(
        {
            "status": "ok",
            "action": "draw",
            "layer": matched_lyr,
            "cleared_previous": len(to_remove),
            "boxes_drawn": len(drawn_boxes),
            "undoable": True,
        },
        separators=(",", ":"),
    )


PLANNING_TOOLS = [
    analyze_board_for_planning,
    save_board_plan,
    get_board_plan,
    update_plan_phase,
    render_floorplan_plan,
    preview_floorplan_overlay,
]
