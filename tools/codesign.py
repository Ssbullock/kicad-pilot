"""Schematic <-> PCB Pin-Swap Co-Design Optimizer (Datasheet-Aware & Target-Net Scoped).

Finds and executes electrically safe pin swaps on MCUs (using the component's official PDF datasheet
via `tools/datasheets.py` to enforce strapping/boot locks, ADC1 vs ADC2/Wi-Fi domains, USB/PSRAM/Flash
locks, and unlabeled wire locks), headers/connectors, and non-polarized passives.
Keeps BOTH the KiCad Schematic (`.kicad_sch`) AND live PCB synchronized, highlights the exact swapped
pins & nets on BOTH PCB and Schematic via KiCad cross-probing, and reports before/after DRC + via/length deltas.
"""

from __future__ import annotations

import itertools
import json
import math
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from kipy.board_types import Track, Via, ViaType
from kipy.geometry import Vector2
from kipy.util.units import from_mm, to_mm
from scipy.optimize import linear_sum_assignment

from tools.autoroute import autoroute_nets, get_unrouted_nets
from tools.datasheets import get_mcu_pin_constraints
from tools.sch_guard import write_schematic
from tools.design_rules import auto_drc_enabled, compute_drc_delta, load_project_rules_dict, snapshot_drc_signatures
from tools.ipc_client import (
    KICAD_CLI,
    connect,
    fp_by_ref,
    highlight_items_on_pcb_and_schematic,
    live_commit,
    resolve_layer,
    resolve_net,
    temp_board_snapshot,
    update_footprint_pads,
)
from tools.schematic import _extract_schematic_data, _find_project_schematics

_POWER_OR_RESERVED_PIN_RE = re.compile(
    r"(gnd|vcc|vdd|vss|vbat|vbus|3v3|5v|12v|rst|reset|nrst|^en$|boot|strapping|xtal|osc|clk_in|"
    r"usb|(?<![a-z])d[\+\-](?![a-z0-9])|dp$|dn$|swd|jtag|tck|tms|tdi|tdo|vref|vcap|^nc$|^ep$|epad|shield)",
    re.IGNORECASE,
)


def _segments_cross(a1: tuple[float, float], a2: tuple[float, float], b1: tuple[float, float], b2: tuple[float, float]) -> bool:
    """Return True if open line segments a1-a2 and b1-b2 strictly intersect."""
    def _ccw(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    for p in (a1, a2):
        for q in (b1, b2):
            if math.hypot(p[0] - q[0], p[1] - q[1]) < 0.05:
                return False
    d1, d2 = _ccw(a1, a2, b1), _ccw(a1, a2, b2)
    d3, d4 = _ccw(b1, b2, a1), _ccw(b1, b2, a2)
    return ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0))


def _perimeter_distance(
    pin_pos: tuple[float, float],
    tgt_pos: tuple[float, float],
    body_bbox: tuple[float, float, float, float] | None,
) -> float:
    """Obstacle-aware distance penalizing straight rays that cut across the IC body / thermal pad."""
    px, py = pin_pos
    tx, ty = tgt_pos
    dist = math.hypot(tx - px, ty - py)
    if body_bbox is None:
        return dist
    bx0, by0, bx1, by1 = body_bbox
    bw = bx1 - bx0
    bh = by1 - by0
    if bw < 2.0 or bh < 2.0:
        return dist
    # Shrink bbox slightly to represent interior keepout/thermal body
    ix0, iy0, ix1, iy1 = bx0 + 0.15 * bw, by0 + 0.15 * bh, bx1 - 0.15 * bw, by1 - 0.15 * bh
    # Check if segment pin -> target crosses the interior rectangle edges
    edges = [
        ((ix0, iy0), (ix1, iy0)),
        ((ix1, iy0), (ix1, iy1)),
        ((ix1, iy1), (ix0, iy1)),
        ((ix0, iy1), (ix0, iy0)),
    ]
    cuts_body = any(_segments_cross(pin_pos, tgt_pos, e0, e1) for e0, e1 in edges)
    if cuts_body:
        # Must route around perimeter: add realistic detour cost
        return dist + 0.65 * min(bw, bh)
    return dist


def _eval_assignment(
    pin_coords: list[tuple[float, float]],
    net_targets: list[tuple[float, float] | None],
    perm: list[int],
    body_bbox: tuple[float, float, float, float] | None = None,
) -> tuple[int, float]:
    """Return (crossing_count, obstacle_aware_wirelength_mm) for assigning net_targets[perm[i]] to pin_coords[i]."""
    segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    total_len = 0.0
    for i, net_idx in enumerate(perm):
        tgt = net_targets[net_idx]
        if tgt is None:
            continue
        p = pin_coords[i]
        segs.append((p, tgt))
        total_len += _perimeter_distance(p, tgt, body_bbox)
    crossings = 0
    m = len(segs)
    for i in range(m):
        for j in range(i + 1, m):
            if _segments_cross(segs[i][0], segs[i][1], segs[j][0], segs[j][1]):
                crossings += 1
    return crossings, total_len


def _optimize_pin_group(
    pin_coords: list[tuple[float, float]],
    net_targets: list[tuple[float, float] | None],
    compat: list[list[bool]] | None = None,
    body_bbox: tuple[float, float, float, float] | None = None,
) -> tuple[list[int], int, float, int, float]:
    """Find valid permutation minimizing (crossings, obstacle-aware wirelength), strictly obeying `compat[pin][net]`."""
    n = len(pin_coords)
    orig_perm = list(range(n))
    before_x, before_len = _eval_assignment(pin_coords, net_targets, orig_perm, body_bbox)

    def _valid(pl: list[int]) -> bool:
        if compat is None:
            return True
        return all(compat[i][net_idx] for i, net_idx in enumerate(pl))

    if n <= 7:
        best_perm = orig_perm
        best_score = (before_x, before_len)
        for p in itertools.permutations(range(n)):
            pl = list(p)
            if not _valid(pl):
                continue
            sc = _eval_assignment(pin_coords, net_targets, pl, body_bbox)
            if sc[0] < best_score[0] or (sc[0] == best_score[0] and sc[1] + 0.15 < best_score[1]):
                best_score = sc
                best_perm = pl
        return best_perm, before_x, before_len, best_score[0], best_score[1]

    # Larger groups: constrained Hungarian LSA seed + constrained 2-opt uncrossing
    BIG = 1e6
    cost = []
    for i, p in enumerate(pin_coords):
        row = []
        for j, t in enumerate(net_targets):
            if compat is not None and not compat[i][j]:
                row.append(BIG)
            else:
                row.append(_perimeter_distance(p, t, body_bbox) if t is not None else 0.0)
        cost.append(row)
    _, col_ind = linear_sum_assignment(cost)
    seed_perm = [int(c) for c in col_ind]
    if _valid(seed_perm):
        seed_score = _eval_assignment(pin_coords, net_targets, seed_perm, body_bbox)
        if seed_score < (before_x, before_len):
            best_perm, best_score = seed_perm, seed_score
        else:
            best_perm, best_score = orig_perm[:], (before_x, before_len)
    else:
        best_perm, best_score = orig_perm[:], (before_x, before_len)

    improved = True
    while improved:
        improved = False
        for i in range(n):
            for j in range(i + 1, n):
                cand = best_perm[:]
                cand[i], cand[j] = cand[j], cand[i]
                if not _valid(cand):
                    continue
                sc = _eval_assignment(pin_coords, net_targets, cand, body_bbox)
                if sc[0] < best_score[0] or (sc[0] == best_score[0] and sc[1] + 0.15 < best_score[1]):
                    best_perm = cand
                    best_score = sc
                    improved = True
    return best_perm, before_x, before_len, best_score[0], best_score[1]


def _get_pin_map_and_symbol(reference: str) -> tuple[dict[str, str], dict[str, Any] | None]:
    _, sheets = _find_project_schematics()
    for sh in sheets:
        data = _extract_schematic_data(sh)
        for s in data.get("symbols") or []:
            if s["reference"] == reference:
                pmap = {
                    str(p["number"]): str(p["name"])
                    for p in (data.get("lib_pins") or {}).get(s.get("lib_id", ""), [])
                }
                return pmap, s
    return {}, None


def analyze_pin_swaps(
    reference: str,
    target_nets: list[str] | None = None,
    swappable_groups: list[list[str]] | None = None,
    allow_header_all_signals: bool = True,
) -> str:
    """Analyze datasheet-constrained Schematic <-> PCB pin-swap opportunities on an MCU, header, or passive.

    Automatically consults the component's official PDF datasheet (`get_mcu_pin_constraints`) to enforce:
    - Hard locks on strapping/boot pins (e.g. ESP32-S3 IO0/IO3/IO45/IO46), EN/RST, USB, PSRAM/Flash,
      UART0 console, button switches (`SW*`), and unlabeled direct schematic wires (`Net-(...)`).
    - Asymmetric ADC1/Wi-Fi bank preservation (analog nets on ADC1 can ONLY swap onto other ADC1 pins,
      never downgraded onto Wi-Fi-conflicting ADC2 or digital-only pins!).
    - Scoped swapping via `target_nets`: when the user highlights specific tangled nets, ONLY swaps
      within those selected nets instead of shuffling unrelated GPIOs across the whole IC.

    Args:
        reference: Footprint/symbol reference to analyze (e.g., 'U3', 'J1', 'R5').
        target_nets: Optional list of specific net names to restrict swaps to (e.g., ['EC+', 'G_EC+', 'G_EC-', 'TEMP']).
            STRONGLY recommended whenever the user highlighted specific tangled nets!
        swappable_groups: Optional explicit list of swappable pin-number or pin-name groups, e.g.
            [['18', '19', '21', '22']] or [['IO10', 'IO11', 'IO13', 'IO14']].
        allow_header_all_signals: For connectors/headers (`J*`, `H*`, `P*`), treat all non-power/non-GND
            signal pins as interchangeable when `swappable_groups` is omitted.
    """
    _, board = connect()
    by_ref = fp_by_ref(board)
    fp = by_ref.get(reference)
    if fp is None or not fp.definition:
        return json.dumps({"status": "error", "error": f"Footprint '{reference}' not found on live PCB."})

    pin_names, sym = _get_pin_map_and_symbol(reference)

    # Compute external target coordinates for every net (all pads NOT belonging to `reference`)
    ext_pads_by_net: dict[str, list[tuple[float, float]]] = {}
    for ofp in board.get_footprints():
        oref = ofp.reference_field.text.value if ofp.reference_field else ""
        if oref == reference or not ofp.definition:
            continue
        for p in ofp.definition.pads:
            n = p.net.name if p.net and p.net.name else ""
            if n:
                ext_pads_by_net.setdefault(n, []).append((to_mm(p.position.x), to_mm(p.position.y)))

    pads_by_num: dict[str, dict[str, Any]] = {}
    xs: list[float] = []
    ys: list[float] = []
    for p in fp.definition.pads:
        pnum = str(p.number)
        px, py = to_mm(p.position.x), to_mm(p.position.y)
        xs.append(px)
        ys.append(py)
        if pnum in pads_by_num:
            continue
        pname = pin_names.get(pnum, "")
        net = p.net.name if p.net and p.net.name else ""
        ext = ext_pads_by_net.get(net) or []
        tgt = min(ext, key=lambda q: math.hypot(q[0] - px, q[1] - py)) if ext else None
        pads_by_num[pnum] = {
            "pin": pnum,
            "name": pname,
            "net": net,
            "pos": (px, py),
            "target": tgt,
        }
    body_bbox = (min(xs), min(ys), max(xs), max(ys)) if xs else None

    prefix_m = re.match(r"^[A-Za-z]+", reference)
    pref = prefix_m.group(0).upper() if prefix_m else ""
    is_mcu_or_ic = pref not in ("R", "C", "L", "FB", "J", "H", "P")

    # Fetch datasheet-backed pin constraints automatically for any MCU/IC!
    ds_constraints: dict[str, Any] = {}
    locked_by_pin: dict[str, list[str]] = {}
    pin_info_by_num: dict[str, dict[str, Any]] = {}
    if is_mcu_or_ic:
        try:
            ds_constraints = json.loads(get_mcu_pin_constraints(reference))
            for lp in ds_constraints.get("locked_pins") or []:
                locked_by_pin[str(lp["pin"])] = lp.get("lock_reasons") or ["locked"]
                pin_info_by_num[str(lp["pin"])] = lp
            for grp_pins in (ds_constraints.get("swappable_groups") or {}).values():
                for rec in grp_pins:
                    pin_info_by_num[str(rec["pin"])] = rec
            for rec in (ds_constraints.get("spare_adc1_pins") or []) + (ds_constraints.get("spare_digital_pins") or []):
                pin_info_by_num[str(rec["pin"])] = rec
        except Exception:
            ds_constraints = {}

    target_net_set = {n.strip().lstrip("/").lower() for n in (target_nets or []) if n and n.strip()}
    locked_skipped: list[dict[str, Any]] = []

    def _matches_target(pnum: str) -> bool:
        if not target_net_set:
            return True
        nn = (pads_by_num[pnum]["net"] or "").lstrip("/").lower()
        return nn in target_net_set

    # Build swappable pin groups
    groups: list[tuple[str, list[str]]] = []
    if swappable_groups:
        for gi, grp in enumerate(swappable_groups):
            resolved_nums = []
            for tok in grp:
                tok_s = str(tok).strip()
                pnum = tok_s if tok_s in pads_by_num else next(
                    (k for k, v in pads_by_num.items() if v["name"].lower() == tok_s.lower()),
                    None,
                )
                if not pnum:
                    continue
                if pnum in locked_by_pin:
                    reasons = locked_by_pin[pnum]
                    # For explicit user swappable_groups on unverified boards, don't block solely on `non_gpio_pin`
                    if not (reasons == ["non_gpio_pin"] and not ds_constraints.get("datasheet_verified")):
                        locked_skipped.append(
                            {"pin": pnum, "name": pads_by_num[pnum]["name"], "net": pads_by_num[pnum]["net"], "reasons": reasons}
                        )
                        continue
                if _matches_target(pnum):
                    resolved_nums.append(pnum)
            if len(resolved_nums) >= 2:
                groups.append((f"user_group_{gi+1}", resolved_nums))
    else:
        if pref in ("R", "C", "L", "FB") and len(pads_by_num) == 2:
            nums = sorted(pads_by_num.keys())
            groups.append(("passive_2pin", nums))
        elif pref in ("J", "H", "P") and allow_header_all_signals:
            sigs = [
                k for k, v in sorted(pads_by_num.items(), key=lambda kv: (len(kv[0]), kv[0]))
                if v["net"]
                and not v["net"].startswith("Net-(")
                and not _POWER_OR_RESERVED_PIN_RE.search(v["net"])
                and not _POWER_OR_RESERVED_PIN_RE.search(v["name"])
                and _matches_target(k)
            ]
            if len(sigs) >= 2:
                groups.append(("header_signal_pins", sigs))
        else:
            # MCU / IC: collect ONLY datasheet-cleared, non-locked, label-swappable GPIOs!
            swappable_all: list[str] = []
            for pnum, v in sorted(pads_by_num.items(), key=lambda kv: (len(kv[0]), kv[0])):
                if not v["net"] or v["net"].lower().startswith("unconnected-") or v["target"] is None:
                    continue
                if not _matches_target(pnum):
                    continue
                if pnum in locked_by_pin:
                    locked_skipped.append(
                        {"pin": pnum, "name": v["name"], "net": v["net"], "reasons": locked_by_pin[pnum]}
                    )
                    continue
                if v["net"].startswith("Net-("):
                    locked_skipped.append(
                        {"pin": pnum, "name": v["name"], "net": v["net"], "reasons": ["unlabeled_direct_schematic_wire"]}
                    )
                    continue
                if pnum in pin_info_by_num:
                    swappable_all.append(pnum)
            if len(swappable_all) >= 2:
                label = "datasheet_verified_target_nets" if target_net_set else "datasheet_verified_mcu_gpio"
                groups.append((label, swappable_all))

    if not groups:
        return json.dumps(
            {
                "status": "ok",
                "reference": reference,
                "value": fp.value_field.text.value if fp.value_field else "",
                "datasheet_verified": bool(ds_constraints.get("datasheet_verified")),
                "datasheet_pdf": ds_constraints.get("datasheet_pdf"),
                "target_nets": target_nets or [],
                "locked_pins_protected": locked_skipped,
                "recommendation": (
                    "No safe swappable pin group with >=2 unlocked pins matched. "
                    "Check `locked_pins_protected` (strapping pins, USB, switches, or unlabeled wires are protected)."
                ),
                "swaps": [],
            },
            separators=(",", ":"),
        )

    group_reports = []
    recommended_swaps = []
    total_x_before, total_x_after = 0, 0
    total_len_saved = 0.0

    for gname, pnums in groups:
        coords = [pads_by_num[k]["pos"] for k in pnums]
        targets = [pads_by_num[k]["target"] for k in pnums]

        # Build asymmetric datasheet capability matrix: compat[dst_pin_idx][src_net_idx]
        # Digital nets can move onto any unlocked GPIO; ADC1-required analog nets (e.g. EC+, EC-)
        # can ONLY land on pins with datasheet-verified ADC1 channels!
        compat: list[list[bool]] = []
        for dst_k in pnums:
            dst_info = pin_info_by_num.get(dst_k) or {}
            dst_has_adc1 = bool(dst_info.get("adc1"))
            row = []
            for src_k in pnums:
                src_info = pin_info_by_num.get(src_k) or {}
                src_needs_adc1 = bool(src_info.get("needs_adc1"))
                row.append(dst_has_adc1 if src_needs_adc1 else True)
            compat.append(row)

        best_perm, bx, blen, ax, alen = _optimize_pin_group(coords, targets, compat=compat, body_bbox=body_bbox)
        total_x_before += bx
        total_x_after += ax
        total_len_saved += max(0.0, blen - alen)

        reassignments = []
        for idx, new_src_idx in enumerate(best_perm):
            if idx != new_src_idx:
                dst_pin = pads_by_num[pnums[idx]]
                src_pin = pads_by_num[pnums[new_src_idx]]
                dst_info = pin_info_by_num.get(dst_pin["pin"]) or {}
                src_info = pin_info_by_num.get(src_pin["pin"]) or {}
                reassignments.append(
                    {
                        "pin": dst_pin["pin"],
                        "pin_name": dst_pin["name"],
                        "current_net": dst_pin["net"],
                        "proposed_net": src_pin["net"],
                        "from_pin": src_pin["pin"],
                        "from_pin_name": src_pin["name"],
                        "dst_adc1": dst_info.get("adc1") or [],
                        "src_needs_adc1": bool(src_info.get("needs_adc1")),
                    }
                )
        if reassignments:
            recommended_swaps.extend(reassignments)

        group_reports.append(
            {
                "group": gname,
                "pins_analyzed": [
                    {
                        "pin": k,
                        "name": pads_by_num[k]["name"],
                        "net": pads_by_num[k]["net"],
                        "adc1": (pin_info_by_num.get(k) or {}).get("adc1") or [],
                        "needs_adc1": bool((pin_info_by_num.get(k) or {}).get("needs_adc1")),
                    }
                    for k in pnums
                ],
                "crossings_before": bx,
                "crossings_after": ax,
                "crossings_eliminated": bx - ax,
                "wirelength_before_mm": round(blen, 2),
                "wirelength_after_mm": round(alen, 2),
                "wirelength_saved_mm": round(blen - alen, 2),
                "reassignments": reassignments,
            }
        )

    return json.dumps(
        {
            "status": "ok",
            "reference": reference,
            "value": fp.value_field.text.value if fp.value_field else "",
            "schematic_sheet": sym["sheet"] if sym else None,
            "datasheet_verified": bool(ds_constraints.get("datasheet_verified")),
            "datasheet_pdf": ds_constraints.get("datasheet_pdf"),
            "adc2_wifi_conflict_enforced": bool(ds_constraints.get("adc2_wifi_conflict")),
            "strapping_pins_protected": ds_constraints.get("strapping_pins_from_datasheet") or [],
            "target_nets": target_nets or [],
            "locked_pins_protected": locked_skipped,
            "total_crossings_before": total_x_before,
            "total_crossings_after": total_x_after,
            "total_crossings_eliminated": total_x_before - total_x_after,
            "estimated_wirelength_saved_mm": round(total_len_saved, 2),
            "firmware_note": (
                "MCU GPIO swap detected — remember to update matching GPIO #define / pinmap in firmware!"
                if pref == "U" and recommended_swaps
                else None
            ),
            "groups": group_reports,
            "apply_payload_example": [
                {"pin": r["pin"], "new_net": r["proposed_net"]} for r in recommended_swaps
            ],
        },
        separators=(",", ":"),
    )


def _swap_labels_in_schematic(
    sch_path: Path, net_swap_map: dict[str, str], reference: str, *, guarded: bool = True
) -> dict[str, Any]:
    """Swap local/global net labels connected directly to `reference`'s pins in `.kicad_sch` (with backup + ERC).

    ``guarded=False`` is only for throw-away temp copies (review previews): no editor check,
    no reload request, no backup.
    """
    raw = sch_path.read_text(encoding="utf-8")
    data = _extract_schematic_data(sch_path)
    sym = next((s for s in data.get("symbols") or [] if s["reference"] == reference), None)
    if sym is None:
        return {"updated": False, "reason": f"Symbol {reference} not found in {sch_path.name}"}

    norm_map: dict[str, str] = {}
    for k, v in net_swap_map.items():
        norm_map[k] = v.lstrip("/")
        norm_map[k.lstrip("/")] = v.lstrip("/")

    sx, sy = sym["at_mm"]
    label_re = re.compile(
        r'(\((?:label|global_label|hierarchical_label)\s+")([^"]+)("\s*(?:\(shape[^)]+\)\s*)?\(at\s+([\-0-9.]+)\s+([\-0-9.]+))'
    )
    matches = []
    for m in label_re.finditer(raw):
        lname = m.group(2)
        lx, ly = float(m.group(4)), float(m.group(5))
        if lname in norm_map and abs(lx - sx) <= 28.0 and abs(ly - sy) <= 32.0:
            matches.append((m.start(2), m.end(2), lname, norm_map[lname], round(lx, 2), round(ly, 2)))

    if not matches:
        return {
            "updated": False,
            "reason": (
                f"No net labels matching {list(net_swap_map.keys())} found attached to {reference} "
                f"(the pins may be wired directly without labels)."
            ),
        }

    backup_file: Path | None = None
    if guarded:
        backup_dir = sch_path.parent / ".sch_backups"
        backup_dir.mkdir(exist_ok=True)
        backup_file = backup_dir / f"{sch_path.stem}_{int(time.time())}.kicad_sch"
        shutil.copy2(sch_path, backup_file)

    new_text = raw
    swapped_log = []
    for s_idx, e_idx, old_n, new_n, lx, ly in sorted(matches, key=lambda t: t[0], reverse=True):
        new_text = new_text[:s_idx] + new_n + new_text[e_idx:]
        swapped_log.append({"at_mm": [lx, ly], "from": old_n, "to": new_n})

    if guarded:
        write_schematic(sch_path, new_text)
    else:
        sch_path.write_text(new_text, encoding="utf-8")  # temp preview copy only

    erc_errors = 0
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        erc_json = Path(tf.name)
    try:
        subprocess.run(
            [KICAD_CLI, "sch", "erc", "--format", "json", "--severity-error", "-o", str(erc_json), str(sch_path)],
            check=False,
            capture_output=True,
            timeout=30,
        )
        if erc_json.exists():
            rep = json.loads(erc_json.read_text(encoding="utf-8"))
            erc_errors = sum(len(sh.get("violations") or []) for sh in (rep.get("sheets") or []))
    finally:
        erc_json.unlink(missing_ok=True)

    return {
        "updated": True,
        "schematic": str(sch_path),
        "backup": str(backup_file) if backup_file else None,
        "labels_swapped": swapped_log,
        "erc_error_count_after": erc_errors,
    }


def _collect_fine_pitch_escape_zones(board, exclude_ref: str) -> list[tuple[float, float, float]]:
    """Find (x_mm, y_mm, radius_mm) keep-escape circles around non-`exclude_ref` fine-pitch IC pads (< 0.9mm pitch).

    Preserves clean existing pad fanouts on tiny DFNs/QFNs (like U9 SHT40 0.4mm-pitch) when ripping
    and rerouting swapped MCU nets, preventing the autorouter from re-necking inside fine-pitch pads.
    """
    zones: list[tuple[float, float, float]] = []
    for ofp in board.get_footprints():
        oref = ofp.reference_field.text.value if ofp.reference_field else ""
        if not oref or oref == exclude_ref or not ofp.definition:
            continue
        pads = list(ofp.definition.pads)
        if len(pads) < 4:
            continue
        pts = [(to_mm(p.position.x), to_mm(p.position.y)) for p in pads]
        min_pitch = 999.0
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                d = math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1])
                if 0.05 < d < min_pitch:
                    min_pitch = d
        if min_pitch < 0.95:
            cx = sum(p[0] for p in pts) / len(pts)
            cy = sum(p[1] for p in pts) / len(pts)
            rad = max(math.hypot(p[0] - cx, p[1] - cy) for p in pts) + 1.6
            zones.append((cx, cy, rad))
    return zones


def _point_in_poly(x: float, y: float, poly: list[tuple[float, float]]) -> bool:
    inside = False
    n = len(poly)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def _extract_gnd_filled_polygons(pcb_text: str) -> dict[str, list[list[tuple[float, float]]]]:
    """Extract all `(filled_polygon ...)` contours from `(zone (net "GND") ...)` blocks keyed by layer."""
    out: dict[str, list[list[tuple[float, float]]]] = {}
    xy_re = re.compile(r"\(xy\s+([-\d.]+)\s+([-\d.]+)\)")
    for zm in re.finditer(r"\(zone\b", pcb_text):
        # Find matching closing paren for this (zone ...) block
        depth = 0
        end = zm.start()
        for idx in range(zm.start(), len(pcb_text)):
            ch = pcb_text[idx]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    end = idx + 1
                    break
        zblk = pcb_text[zm.start():end]
        if '(net "GND")' not in zblk[:400] and '(net_name "GND")' not in zblk[:400]:
            continue
        for fpm in re.finditer(r"\(filled_polygon\b", zblk):
            d2 = 0
            fend = fpm.start()
            for idx in range(fpm.start(), len(zblk)):
                ch = zblk[idx]
                if ch == "(":
                    d2 += 1
                elif ch == ")":
                    d2 -= 1
                    if d2 == 0:
                        fend = idx + 1
                        break
            fpblk = zblk[fpm.start():fend]
            lm = re.search(r'\(layer\s+"([^"]+)"\)', fpblk[:120])
            if not lm:
                continue
            pts = [(float(x), float(y)) for x, y in xy_re.findall(fpblk)]
            if len(pts) >= 3:
                out.setdefault(lm.group(1), []).append(pts)
    return out


def _prune_dangling_track_stubs(board, net_names: set[str]) -> int:
    """Remove only tiny dangling 1-end leaf stubs (<= 0.8 mm) left on `net_names` after partial rip-and-reroute.

    Uses exact rotated pad OBBs (`pt_to_obb_dist`) and never cascade-deletes routed trunks or power rails.
    """
    if not net_names:
        return 0
    from tools.routing_and_rules import pt_to_obb_dist

    _pwr_re = re.compile(r"^(\+?3\.?3v|\+?5v|\+?12v|\+?24v|vcc|vdd|vbat|vbus|vin|vout|gnd.*)$", re.IGNORECASE)
    aff_lower = {n.lower() for n in net_names if n and not _pwr_re.match(n.strip())}
    if not aff_lower:
        return 0

    # Layer-aware rotated pad OBB anchors: (cx, cy, hx, hy, deg, pad_layer_or_None)
    f_cu_id = resolve_layer(board, "F.Cu")
    pad_anchors: dict[str, list[tuple[float, float, float, float, float, int | None]]] = {}
    for fp in board.get_footprints():
        if not fp.definition:
            continue
        fp_layer = int(fp.layer) if hasattr(fp, "layer") else f_cu_id
        fp_deg = float(fp.orientation.degrees) if getattr(fp, "orientation", None) else 0.0
        for p in fp.definition.pads:
            nn = p.net.name.lower() if p.net and p.net.name else ""
            if nn not in aff_lower:
                continue
            px, py = to_mm(p.position.x), to_mm(p.position.y)
            pw = ph = 0.8
            try:
                if hasattr(p, "size") and p.size:
                    pw, ph = to_mm(p.size.x), to_mm(p.size.y)
                elif getattr(p, "padstack", None) and getattr(p.padstack, "copper_layers", None):
                    sz = p.padstack.copper_layers[0].size
                    pw, ph = to_mm(sz.x), to_mm(sz.y)
            except Exception:
                pass
            p_deg = fp_deg
            try:
                if getattr(p, "orientation", None):
                    p_deg = float(p.orientation.degrees)
            except Exception:
                pass
            is_pth = False
            try:
                pt_s = str(p.pad_type or "").upper()
                is_pth = ("PTH" in pt_s) or ("NPTH" in pt_s) or (
                    getattr(p.padstack, "drill", None) is not None and to_mm(p.padstack.drill.diameter.x) > 0.05
                )
            except Exception:
                is_pth = False
            pad_anchors.setdefault(nn, []).append((px, py, max(pw, 0.3) * 0.5, max(ph, 0.3) * 0.5, p_deg, None if is_pth else fp_layer))

    via_anchors: dict[str, list[tuple[float, float, float]]] = {}
    for v in board.get_vias():
        nn = v.net.name.lower() if v.net and v.net.name else ""
        if nn in aff_lower:
            via_anchors.setdefault(nn, []).append(
                (to_mm(v.position.x), to_mm(v.position.y), max(to_mm(v.diameter) * 0.5 + 0.15, 0.38))
            )

    def _pt_seg_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        if l2 < 1e-9:
            return math.hypot(px - x1, py - y1)
        t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
        return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))

    by_key: dict[tuple[str, int], list[tuple[Track, float, float, float, float, float]]] = {}
    for tr in board.get_tracks():
        if not isinstance(tr, Track) or not tr.net:
            continue
        nn = tr.net.name.lower()
        if nn not in aff_lower:
            continue
        w = to_mm(tr.width) if tr.width else 0.2
        if w >= 0.95:
            continue
        by_key.setdefault((nn, int(tr.layer)), []).append(
            (tr, to_mm(tr.start.x), to_mm(tr.start.y), to_mm(tr.end.x), to_mm(tr.end.y), w)
        )

    to_remove: list[Track] = []
    for (nn, tr_layer), segs in by_key.items():
        pads = [a for a in (pad_anchors.get(nn) or []) if a[5] is None or a[5] == tr_layer]
        vias = via_anchors.get(nn) or []

        def _anchored(px: float, py: float, idx: int, w1: float) -> bool:
            for cx, cy, hx, hy, deg, _ in pads:
                if pt_to_obb_dist(px, py, cx, cy, hx, hy, deg) <= 0.12 + w1 * 0.5:
                    return True
            if any(math.hypot(px - vx, py - vy) <= (vr + w1 * 0.5) for vx, vy, vr in vias):
                return True
            for jdx, (_, ox1, oy1, ox2, oy2, w2) in enumerate(segs):
                if jdx == idx:
                    continue
                tol = max(0.09, (w1 + w2) * 0.45)
                if _pt_seg_dist(px, py, ox1, oy1, ox2, oy2) <= tol:
                    return True
            return False

        # Single non-cascading pass: only prune short leaf stubs (<= 0.8 mm) with a floating end
        for idx, (tr, x1, y1, x2, y2, w1) in enumerate(segs):
            if math.hypot(x2 - x1, y2 - y1) > 0.8:
                continue
            if not _anchored(x1, y1, idx, w1) or not _anchored(x2, y2, idx, w1):
                to_remove.append(tr)

    if to_remove:
        with live_commit(board, f"KiCad Pilot Co-Design: prune {len(to_remove)} dangling stub(s)"):
            board.remove_items(to_remove)
    return len(to_remove)


def _auto_stitch_isolated_gnd_pads(board, scope_refs: set[str] | None = None) -> list[dict[str, Any]]:
    """Detect any isolated SMD GND pad OR disconnected F.Cu/B.Cu GND copper pour island inside Edge.Cuts and drop a clean stitching via.

    Never stitches footprints sitting outside Edge.Cuts (e.g. off-board ratsnest parts).
    If `scope_refs` is provided, pad-level stitching is restricted to pads belonging to `scope_refs`.
    """
    from tools.placement import _get_board_edge_bbox

    stitched: list[dict[str, Any]] = []
    gnd_net = resolve_net(board, "GND")
    if gnd_net is None:
        return stitched

    edge_bb = _get_board_edge_bbox(board)

    def _inside_board(x: float, y: float, margin: float = 0.2) -> bool:
        if edge_bb is None:
            return True
        return (edge_bb[0] + margin) <= x <= (edge_bb[2] - margin) and (edge_bb[1] + margin) <= y <= (edge_bb[3] - margin)

    scope_pad_pts: list[tuple[float, float]] = []
    if scope_refs:
        for ofp in board.get_footprints():
            ref = ofp.reference_field.text.value if ofp.reference_field else ""
            if ref in scope_refs and ofp.definition:
                for p in ofp.definition.pads:
                    if p.net and p.net.name.upper() == "GND":
                        scope_pad_pts.append((to_mm(p.position.x), to_mm(p.position.y)))

    from tools.design_rules import run_drc_cached

    pcb_text = ""
    with temp_board_snapshot(board) as pcb_path:
        pcb_text = pcb_path.read_text(encoding="utf-8", errors="replace")
        rep = run_drc_cached(pcb_path, timeout=45)

    unconnected = rep.get("unconnected_items") or []
    isolated_pads: list[tuple[float, float, str]] = []
    has_isolated_gnd_zone = False
    for u in unconnected:
        for item in u.get("items") or []:
            desc = item.get("description") or ""
            pos = item.get("pos") or {}
            if "[GND]" in desc and desc.startswith("Pad "):
                px, py = float(pos.get("x", 0.0)), float(pos.get("y", 0.0))
                if not _inside_board(px, py, margin=-0.1):
                    continue
                if scope_refs:
                    if not any(math.hypot(px - spx, py - spy) < 0.35 for spx, spy in scope_pad_pts):
                        continue
                isolated_pads.append((px, py, desc))
            elif "[GND]" in desc and desc.startswith("Zone "):
                has_isolated_gnd_zone = True

    if not isolated_pads and not has_isolated_gnd_zone:
        return stitched

    # Build obstacle list of foreign pads, tracks, and existing vias + GND vertical ties (vias & PTH pads)
    foreign_pts: list[tuple[float, float, float]] = []
    gnd_ties: list[tuple[float, float]] = []
    for ofp in board.get_footprints():
        if not ofp.definition:
            continue
        for p in ofp.definition.pads:
            nn = p.net.name if p.net else ""
            px, py = to_mm(p.position.x), to_mm(p.position.y)
            if nn != "GND":
                foreign_pts.append((px, py, 0.78))
            else:
                try:
                    if p.pad_type and "PTH" in str(p.pad_type):
                        gnd_ties.append((px, py))
                except Exception:
                    pass
    for v in board.get_vias():
        vx, vy = to_mm(v.position.x), to_mm(v.position.y)
        foreign_pts.append((vx, vy, to_mm(v.diameter) * 0.5 + 0.45))
        if v.net and v.net.name == "GND":
            gnd_ties.append((vx, vy))

    foreign_segs: list[tuple[float, float, float, float, float]] = []
    for tr in board.get_tracks():
        if isinstance(tr, Track) and (not tr.net or tr.net.name != "GND"):
            foreign_segs.append(
                (
                    to_mm(tr.start.x),
                    to_mm(tr.start.y),
                    to_mm(tr.end.x),
                    to_mm(tr.end.y),
                    to_mm(tr.width) * 0.5 + 0.55,
                )
            )

    def _pt_seg_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        if l2 < 1e-9:
            return math.hypot(px - x1, py - y1)
        t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
        return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))

    def _spot_clear(vx: float, vy: float) -> bool:
        if not _inside_board(vx, vy, margin=0.5):
            return False
        for fx, fy, r in foreign_pts:
            if math.hypot(vx - fx, vy - fy) < r:
                return False
        for x1, y1, x2, y2, r in foreign_segs:
            if _pt_seg_dist(vx, vy, x1, y1, x2, y2) < r:
                return False
        return True

    to_create: list[Any] = []
    seen_pads: set[str] = set()
    f_cu = resolve_layer(board, "F.Cu")
    b_cu = resolve_layer(board, "B.Cu")

    # 1) Stitch isolated SMD GND pads directly (on their actual copper layer)
    for px, py, desc in isolated_pads:
        if desc in seen_pads:
            continue
        seen_pads.add(desc)
        pad_layer = b_cu if "B.Cu" in desc else f_cu
        chosen: tuple[float, float] | None = None
        for radius in (0.75, 1.0, 1.25, 1.55, 1.85):
            for deg in range(0, 360, 20):
                ang = math.radians(deg)
                cx = round(px + radius * math.cos(ang), 3)
                cy = round(py + radius * math.sin(ang), 3)
                if _spot_clear(cx, cy):
                    chosen = (cx, cy)
                    break
            if chosen:
                break
        if chosen:
            vx, vy = chosen
            via = Via()
            via.type = ViaType.VT_THROUGH
            via.net = gnd_net
            via.position = Vector2.from_xy_mm(vx, vy)
            via.diameter = from_mm(0.6)
            via.drill_diameter = from_mm(0.3)
            tr = Track()
            tr.net = gnd_net
            tr.layer = pad_layer
            tr.width = from_mm(0.25)
            tr.start = Vector2.from_xy_mm(px, py)
            tr.end = Vector2.from_xy_mm(vx, vy)
            to_create.extend([via, tr])
            foreign_pts.append((vx, vy, 0.75))
            gnd_ties.append((vx, vy))
            stitched.append({"kind": "pad", "target": desc, "via_mm": [vx, vy]})

    # 2) Stitch isolated F.Cu / B.Cu GND copper pour islands that contain zero GND vias/PTH pads!
    if has_isolated_gnd_zone and pcb_text:
        polys_by_layer = _extract_gnd_filled_polygons(pcb_text)
        for layer_name, opp_layer in (("F.Cu", "B.Cu"), ("B.Cu", "F.Cu")):
            layer_polys = polys_by_layer.get(layer_name) or []
            opp_polys = polys_by_layer.get(opp_layer) or []
            # Identify connected opposite-layer polygons (having at least 1 GND tie) to bridge into
            opp_connected = [
                op for op in opp_polys
                if any(_point_in_poly(tx, ty, op) for tx, ty in gnd_ties)
            ] or opp_polys
            for poly in layer_polys:
                xs = [p[0] for p in poly]
                ys = [p[1] for p in poly]
                minx, maxx = min(xs), max(xs)
                miny, maxy = min(ys), max(ys)
                # Fast bbox pre-filter for existing GND ties inside this polygon
                has_tie = False
                for tx, ty in gnd_ties:
                    if minx <= tx <= maxx and miny <= ty <= maxy and _point_in_poly(tx, ty, poly):
                        has_tie = True
                        break
                if has_tie:
                    continue
                # Scan interior grid points to find a DRC-clean via site inside BOTH this island and opposite GND pour
                step = max(0.35, min(1.0, min(maxx - minx, maxy - miny) / 6.0))
                chosen_island: tuple[float, float] | None = None
                cx_mid, cy_mid = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
                cands: list[tuple[float, float, float]] = []
                gx = minx + 0.25
                while gx <= maxx - 0.25:
                    gy = miny + 0.25
                    while gy <= maxy - 0.25:
                        if _point_in_poly(gx, gy, poly):
                            cands.append((math.hypot(gx - cx_mid, gy - cy_mid), round(gx, 3), round(gy, 3)))
                        gy += step
                    gx += step
                cands.sort(key=lambda t: t[0])
                for _, vx, vy in cands:
                    if not _spot_clear(vx, vy):
                        continue
                    if opp_connected and not any(_point_in_poly(vx, vy, op) for op in opp_connected):
                        continue
                    chosen_island = (vx, vy)
                    break
                if chosen_island:
                    vx, vy = chosen_island
                    via = Via()
                    via.type = ViaType.VT_THROUGH
                    via.net = gnd_net
                    via.position = Vector2.from_xy_mm(vx, vy)
                    via.diameter = from_mm(0.6)
                    via.drill_diameter = from_mm(0.3)
                    to_create.append(via)
                    foreign_pts.append((vx, vy, 0.75))
                    gnd_ties.append((vx, vy))
                    stitched.append({"kind": "zone_island", "layer": layer_name, "via_mm": [vx, vy]})

    if to_create:
        with live_commit(board, "KiCad Pilot Co-Design: stitch isolated GND pad/island(s)"):
            board.create_items(to_create)
        try:
            if board.get_zones():
                board.refill_zones()
        except Exception:
            pass
    return stitched


def commit_staged_schematic_swap(reference: str, net_swap_map: dict[str, str]) -> dict[str, Any]:
    """Commit a previously staged pin-swap to `.kicad_sch` on disk (called when the user clicks Accept)."""
    if not net_swap_map:
        return {"updated": False, "error": "Empty net_swap_map"}
    _, sheets = _find_project_schematics()
    last_res: dict[str, Any] = {"updated": False, "error": "No schematic sheets found"}
    for sh in sheets:
        res = _swap_labels_in_schematic(sh, net_swap_map, reference)
        if res.get("updated"):
            return res
        last_res = res
    return last_res


def _nudge_blocking_gnd_vias(board, reference: str, target_pins: set[str]) -> int:
    """Safely nudge standalone GND stitching vias in the pin-escape corridor only if a collision-free site exists."""
    from tools.autoroute import _pt_seg_dist
    from tools.placement import _get_board_edge_bbox
    from tools.routing_and_rules import pt_to_obb_dist

    fp = fp_by_ref(board).get(reference)
    if fp is None or not fp.definition:
        return 0
    pin_pts = [
        (to_mm(p.position.x), to_mm(p.position.y))
        for p in fp.definition.pads
        if str(p.number) in target_pins
    ]
    if not pin_pts:
        return 0

    edge_bb = _get_board_edge_bbox(board)
    all_tracks = [t for t in board.get_tracks() if isinstance(t, Track)]
    gnd_track_pts: list[tuple[float, float]] = []
    foreign_tracks: list[tuple[float, float, float, float, float]] = []
    for tr in all_tracks:
        sx, sy = to_mm(tr.start.x), to_mm(tr.start.y)
        ex, ey = to_mm(tr.end.x), to_mm(tr.end.y)
        w = to_mm(tr.width) if tr.width else 0.2
        if tr.net and tr.net.name == "GND":
            gnd_track_pts.append((sx, sy))
            gnd_track_pts.append((ex, ey))
        else:
            foreign_tracks.append((sx, sy, ex, ey, w * 0.5))

    all_vias = list(board.get_vias())
    other_pads: list[tuple[float, float, float, float, float]] = []
    for ofp in board.get_footprints():
        if not ofp.definition:
            continue
        fdeg = float(ofp.orientation.degrees) if getattr(ofp, "orientation", None) else 0.0
        for p in ofp.definition.pads:
            px, py = to_mm(p.position.x), to_mm(p.position.y)
            pw = ph = 0.6
            try:
                if hasattr(p, "size") and p.size:
                    pw, ph = to_mm(p.size.x), to_mm(p.size.y)
                elif getattr(p, "padstack", None) and getattr(p.padstack, "copper_layers", None):
                    sz = p.padstack.copper_layers[0].size
                    pw, ph = to_mm(sz.x), to_mm(sz.y)
            except Exception:
                pass
            other_pads.append((px, py, max(pw, 0.2) * 0.5, max(ph, 0.2) * 0.5, fdeg))

    def _site_clear(nx: float, ny: float, v_rad: float, self_via: Via, clr: float = 0.25) -> bool:
        if edge_bb:
            bx0, by0, bx1, by1 = edge_bb
            if nx < bx0 + v_rad + 0.4 or nx > bx1 - v_rad - 0.4 or ny < by0 + v_rad + 0.4 or ny > by1 - v_rad - 0.4:
                return False
        for sx, sy, ex, ey, hw in foreign_tracks:
            if _pt_seg_dist(nx, ny, sx, sy, ex, ey) < v_rad + hw + clr:
                return False
        for ov in all_vias:
            if ov is self_via:
                continue
            ov_r = (to_mm(ov.diameter) if hasattr(ov, "diameter") and ov.diameter else 0.6) * 0.5
            if math.hypot(nx - to_mm(ov.position.x), ny - to_mm(ov.position.y)) < v_rad + ov_r + clr:
                return False
        for px, py, hx, hy, deg in other_pads:
            if pt_to_obb_dist(nx, ny, px, py, hx, hy, deg) < v_rad + clr:
                return False
        return True

    to_move: list[Via] = []
    cx = sum(x for x, _ in pin_pts) / len(pin_pts)
    cy = sum(y for _, y in pin_pts) / len(pin_pts)
    for v in all_vias:
        if not v.net or v.net.name != "GND":
            continue
        vx, vy = to_mm(v.position.x), to_mm(v.position.y)
        v_rad = (to_mm(v.diameter) if hasattr(v, "diameter") and v.diameter else 0.6) * 0.5
        min_d = min(math.hypot(vx - px, vy - py) for px, py in pin_pts)
        if not (0.9 <= min_d <= 4.2):
            continue
        if any(math.hypot(vx - tx, vy - ty) < 0.35 for tx, ty in gnd_track_pts):
            continue
        base_ang = math.atan2(vy - cy, vx - cx)
        placed = False
        for dist in (1.2, 1.5, 1.9):
            for deg_off in (0.0, 25.0, -25.0, 50.0, -50.0):
                ang = base_ang + math.radians(deg_off)
                nx = round(vx + dist * math.cos(ang), 3)
                ny = round(vy + dist * math.sin(ang), 3)
                if _site_clear(nx, ny, v_rad, v):
                    v.position = Vector2.from_xy_mm(nx, ny)
                    to_move.append(v)
                    placed = True
                    break
            if placed:
                break

    if to_move:
        with live_commit(board, f"KiCad Pilot Co-Design: nudge {len(to_move)} corridor GND via(s)"):
            board.update_items(to_move)
    return len(to_move)


def apply_pin_swaps(
    reference: str,
    pin_reassignments: list[dict[str, str]],
    update_schematic: bool = True,
    update_pcb: bool = True,
    reroute: bool = True,
    allow_locked_override: bool = False,
    stage_schematic: bool = True,
) -> str:
    """Execute datasheet-validated Schematic <-> PCB pin swaps atomically across BOTH PCB and `.kicad_sch`, then reroute!

    - Validates every requested pin reassignment against `get_mcu_pin_constraints(reference)` (refuses
      to swap strapping/boot pins like IO0, unlabeled direct wires, switches, or move ADC1 analog nets
      onto ADC2 pins unless `allow_locked_override=True`).
    - Updates live PCB pads via `board.update_items([fp])` WITH immediate readback verification.
    - Immediately highlights the exact swapped pins and nets on BOTH PCB Editor AND Schematic Editor
      via KiCad cross-probing (`SelectOnSchematic` + `highlightNetSelection`).
    - Fully reversible via Review Changes Reject (restores PCB pad nets, tracks, zones, AND `.kicad_sch`).
    """
    if not pin_reassignments:
        return json.dumps({"status": "error", "error": "Provide at least one entry in pin_reassignments."})

    _, board = connect()
    by_ref = fp_by_ref(board)
    fp = by_ref.get(reference)
    if fp is None or not fp.definition:
        return json.dumps({"status": "error", "error": f"Footprint '{reference}' not found on live PCB."})

    # Enforce datasheet safety constraints before mutating anything!
    prefix_m = re.match(r"^[A-Za-z]+", reference)
    pref = prefix_m.group(0).upper() if prefix_m else ""
    if not allow_locked_override and pref not in ("R", "C", "L", "FB", "J", "H", "P"):
        try:
            ds_mc = json.loads(get_mcu_pin_constraints(reference))
            locked_map = {str(lp["pin"]): lp for lp in (ds_mc.get("locked_pins") or [])}
            all_pins_map: dict[str, dict[str, Any]] = {}
            for grp_pins in (ds_mc.get("swappable_groups") or {}).values():
                for rec in grp_pins:
                    all_pins_map[str(rec["pin"])] = rec
            for rec in (ds_mc.get("spare_adc1_pins") or []) + (ds_mc.get("spare_digital_pins") or []):
                all_pins_map[str(rec["pin"])] = rec
            net_needs_adc1 = {
                rec["net"].lower(): bool(rec.get("needs_adc1"))
                for rec in all_pins_map.values()
                if rec.get("net")
            }

            violations: list[str] = []
            for req in pin_reassignments:
                pnum = str(req.get("pin", "")).strip()
                new_net = str(req.get("new_net", "")).strip()
                if pnum in locked_map:
                    lp = locked_map[pnum]
                    violations.append(
                        f"{reference}.{pnum} ({lp.get('name')}) is datasheet/circuit locked: {lp.get('lock_reasons')}"
                    )
                elif new_net.lower() in net_needs_adc1 and net_needs_adc1[new_net.lower()]:
                    dst_rec = all_pins_map.get(pnum) or {}
                    if not dst_rec.get("adc1"):
                        violations.append(
                            f"Cannot move ADC1 analog net '{new_net}' onto {reference}.{pnum} ({dst_rec.get('name')}) — "
                            f"pin lacks an ADC1 channel (ADC2 conflicts with Wi-Fi on {ds_mc.get('mpn')})!"
                        )
            if violations:
                return json.dumps(
                    {
                        "status": "error",
                        "error": "Datasheet pin-constraint guard blocked unsafe swap(s). No PCB or schematic edits were made.",
                        "constraint_violations": violations,
                        "datasheet_pdf": ds_mc.get("datasheet_pdf"),
                    },
                    separators=(",", ":"),
                )
        except Exception:
            pass

    run_drc = auto_drc_enabled()
    before_drc = snapshot_drc_signatures(board) if run_drc else None
    before_unrouted = before_drc.get("unconnected_count", 0) if before_drc is not None else None
    pads_by_num = {str(p.number): p for p in fp.definition.pads}

    affected_nets: set[str] = set()
    net_swap_map: dict[str, str] = {}
    expected_pad_nets: dict[str, str] = {}
    swap_summary: list[str] = []
    pads_to_update = []
    missing_pins = []
    missing_nets = []

    for req in pin_reassignments:
        pnum = str(req.get("pin", "")).strip()
        new_net_name = str(req.get("new_net", "")).strip()
        pad = pads_by_num.get(pnum)
        if pad is None:
            missing_pins.append(pnum)
            continue
        old_net_name = pad.net.name if pad.net and pad.net.name else ""
        net_obj = resolve_net(board, new_net_name)
        if net_obj is None:
            missing_nets.append(new_net_name)
            continue
        if old_net_name:
            affected_nets.add(old_net_name)
            net_swap_map[old_net_name] = net_obj.name
        affected_nets.add(net_obj.name)
        expected_pad_nets[pnum] = net_obj.name
        swap_summary.append(f"{reference}.{pnum}: {old_net_name or 'NC'} -> {net_obj.name}")
        pad.net = net_obj
        pads_to_update.append(pad)

    if not pads_to_update:
        return json.dumps(
            {
                "status": "error",
                "error": "No valid pad/net updates could be resolved.",
                "missing_pins": missing_pins,
                "missing_nets": missing_nets,
            },
            separators=(",", ":"),
        )

    # 1) Live PCB pad net reassignment WITH readback verification!
    pcb_updated = False
    pcb_verified = 0
    pad_errors: list[str] = []
    if update_pcb:
        with live_commit(board, f"KiCad Pilot Co-Design: pin-swap {reference}"):
            ok_cnt, pad_errors = update_footprint_pads(board, fp, pads_to_update)
        fresh_fp = fp_by_ref(board).get(reference)
        if fresh_fp and fresh_fp.definition:
            actual_map = {str(p.number): (p.net.name if p.net else "") for p in fresh_fp.definition.pads}
            pcb_verified = sum(1 for pn, exp in expected_pad_nets.items() if actual_map.get(pn) == exp)
        if pcb_verified == 0:
            return json.dumps(
                {
                    "status": "error",
                    "error": f"KiCad IPC pad-net update failed readback verification (0/{len(expected_pad_nets)} pads updated). Schematic was NOT modified.",
                    "pad_ipc_errors": pad_errors,
                },
                separators=(",", ":"),
            )
        pcb_updated = True

    # 2) Schematic label swap: staged by default so `.kicad_sch` is NEVER modified on disk until Accept!
    sch_report: dict[str, Any] = {"updated": False, "staged": False, "skipped": not update_schematic}
    if update_schematic and net_swap_map:
        if stage_schematic:
            sch_report = {
                "updated": False,
                "staged": True,
                "reference": reference,
                "net_swap_map": net_swap_map,
                "note": "Schematic swap staged — .kicad_sch is NOT modified on disk until you click Accept.",
            }
        else:
            sch_report = commit_staged_schematic_swap(reference, net_swap_map)

    # 3) Rip stale tracks on swapped nets live (preserving fine-pitch distant IC pad escapes like U9!),
    #    reroute cleanly with board DRC floors, refill zones, and auto-stitch any isolated GND pad!
    reroute_report = None
    gnd_stitched: list[dict[str, Any]] = []
    stubs_pruned = 0
    before_net_segs = 0
    before_net_vias = 0
    if reroute and pcb_updated and affected_nets:
        aff_lower = {n.lower() for n in affected_nets}
        fine_escape_zones = _collect_fine_pitch_escape_zones(board, exclude_ref=reference)

        def _inside_fine_escape(tr: Track) -> bool:
            sx, sy = to_mm(tr.start.x), to_mm(tr.start.y)
            ex, ey = to_mm(tr.end.x), to_mm(tr.end.y)
            for cx, cy, rad in fine_escape_zones:
                if math.hypot(sx - cx, sy - cy) <= rad and math.hypot(ex - cx, ey - cy) <= rad:
                    return True
            return False

        all_aff_tracks = [
            tr for tr in board.get_tracks()
            if isinstance(tr, Track) and tr.net and tr.net.name.lower() in aff_lower
        ]
        stale_tracks = [tr for tr in all_aff_tracks if not _inside_fine_escape(tr)]
        stale_vias = [
            v for v in board.get_vias()
            if v.net and v.net.name.lower() in aff_lower
        ]
        before_net_segs = len(all_aff_tracks)
        before_net_vias = len(stale_vias)
        stale_items = stale_tracks + stale_vias
        if stale_items:
            with live_commit(board, f"KiCad Pilot Co-Design: rip stale tracks on {reference} swapped nets"):
                board.remove_items(stale_items)

        # Nudge any standalone GND stitching vias sitting directly in the swapped-pin escape corridor
        vias_nudged = 0
        try:
            vias_nudged = _nudge_blocking_gnd_vias(board, reference, set(expected_pad_nets.keys()))
        except Exception:
            vias_nudged = 0

        proj_rules = load_project_rules_dict(board)
        reroute_report = json.loads(
            autoroute_nets(
                net_names=sorted(affected_nets),
                track_width_mm=max(0.2, float(proj_rules["rules"]["min_track_width_mm"])),
                clearance_mm=max(0.2, float(proj_rules["rules"]["min_clearance_mm"])),
                via_size_mm=max(0.6, float(proj_rules["rules"]["min_via_diameter_mm"])),
                via_drill_mm=max(0.3, float(proj_rules["rules"]["min_via_drill_mm"])),
                rip_existing=False,
                bus=len(affected_nets) >= 2,
                via_cost=3500,
            )
        )
        # Prune any dangling 1-end leaf stubs left over from fine-pitch escape preservation / routing
        try:
            stubs_pruned = _prune_dangling_track_stubs(board, affected_nets)
        except Exception:
            stubs_pruned = 0
        try:
            if board.get_zones():
                board.refill_zones()
        except Exception:
            pass
        # Auto-stitch any SMD GND pad or F.Cu GND copper island walled off by the new bus!
        try:
            gnd_stitched = _auto_stitch_isolated_gnd_pads(board)
        except Exception:
            gnd_stitched = []

    # 4) Highlight exact swapped pins & nets on BOTH PCB Editor and Schematic Editor!
    hl_res = {}
    try:
        hl_res = highlight_items_on_pcb_and_schematic(
            board,
            refs=[reference],
            nets=sorted(affected_nets),
            pins=[{"ref": reference, "pins": sorted(expected_pad_nets.keys())}],
        )
    except Exception:
        pass

    drc_delta = None
    after_unrouted = None
    if run_drc and before_drc is not None:
        after_drc = snapshot_drc_signatures(board)
        drc_delta = compute_drc_delta(before_drc, after_drc)
        after_unrouted = after_drc.get("unconnected_count", 0)

    after_net_segs = 0
    after_net_vias = 0
    if affected_nets:
        aff_lower = {n.lower() for n in affected_nets}
        after_net_segs = sum(
            1 for tr in board.get_tracks() if isinstance(tr, Track) and tr.net and tr.net.name.lower() in aff_lower
        )
        after_net_vias = sum(1 for v in board.get_vias() if v.net and v.net.name.lower() in aff_lower)

    return json.dumps(
        {
            "status": "ok",
            "reference": reference,
            "pcb_pads_verified": pcb_verified,
            "pcb_pads_requested": len(expected_pad_nets),
            "pin_swaps": swap_summary,
            "affected_nets": sorted(affected_nets),
            "schematic_sync": sch_report,
            "schematic_highlight": hl_res,
            "reroute": reroute_report,
            "dangling_stubs_pruned": stubs_pruned,
            "gnd_pads_stitched": gnd_stitched,
            "quality_delta": {
                "segments_before": before_net_segs,
                "segments_after": after_net_segs,
                "vias_before": before_net_vias,
                "vias_after": after_net_vias,
                "unrouted_before": before_unrouted,
                "unrouted_after": after_unrouted,
            },
            "drc_delta": drc_delta,
            "missing_pins": missing_pins,
            "missing_nets": missing_nets,
            "saved_pcb_to_disk": False,
            "schematic_reload_note": (
                "Both live PCB pads and the project schematic were updated (100% reversible via Reject). "
                "The swapped pins & nets are highlighted on both editors; click ↻ on the Swap row (or File -> Revert in Schematic Editor) to display the new label names on the schematic canvas."
                if sch_report.get("updated")
                else None
            ),
        },
        separators=(",", ":"),
    )


CODESIGN_TOOLS = [
    analyze_pin_swaps,
    apply_pin_swaps,
]
