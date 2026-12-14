"""AtoPile / Faebryk-Inspired Parametric Tolerance Solver & Semantic Block Layout Sync.

- `solve_component_values`: Interval/tolerance-aware component value solver (voltage divider, buck/LDO
  feedback divider, LED current limiter, RC low-pass/high-pass filter, current-sense shunt) matching
  standard E12/E24/E96 preferred series values with exact worst-case min/max tolerance bounds.
- `semantic_block_sync`: Stamps footprints into named semantic hardware blocks (`usb_esd`, `power_12v`,
  `ph_iso`, etc.) stored in `.semantic_blocks.json` with anchor-relative offsets & rotations so
  subcircuit layouts can be preserved, audited, or replicated across refactors!
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from kipy.geometry import Angle, Vector2
from kipy.util.units import to_mm

from tools.ipc_client import connect, fp_by_ref, get_board_file_path, live_commit

_E12 = [1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2]
_E24 = [
    1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0,
    3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1,
]
_E96 = [
    1.00, 1.02, 1.05, 1.07, 1.10, 1.13, 1.15, 1.18, 1.21, 1.24, 1.27, 1.30,
    1.33, 1.37, 1.40, 1.43, 1.47, 1.50, 1.54, 1.58, 1.62, 1.65, 1.69, 1.74,
    1.78, 1.82, 1.87, 1.91, 1.96, 2.00, 2.05, 2.10, 2.15, 2.21, 2.26, 2.32,
    2.37, 2.43, 2.49, 2.55, 2.61, 2.67, 2.74, 2.80, 2.87, 2.94, 3.01, 3.09,
    3.16, 3.24, 3.32, 3.40, 3.48, 3.57, 3.65, 3.74, 3.83, 3.92, 4.02, 4.12,
    4.22, 4.32, 4.42, 4.53, 4.64, 4.75, 4.87, 4.99, 5.11, 5.23, 5.36, 5.49,
    5.62, 5.76, 5.90, 6.04, 6.19, 6.34, 6.49, 6.65, 6.81, 6.98, 7.15, 7.32,
    7.50, 7.68, 7.87, 8.06, 8.25, 8.45, 8.66, 8.87, 9.09, 9.31, 9.53, 9.76,
]


def _series_values(series: str, min_val: float, max_val: float) -> list[float]:
    base = {"E12": _E12, "E24": _E24, "E96": _E96}.get(series.upper(), _E24)
    lo_exp = int(math.floor(math.log10(max(min_val, 1e-12))))
    hi_exp = int(math.ceil(math.log10(max(max_val, 1e-12))))
    vals = []
    for e in range(lo_exp, hi_exp + 1):
        scale = 10.0 ** e
        for b in base:
            v = b * scale
            if min_val <= v <= max_val:
                vals.append(v)
    return vals


def _fmt_eng(val: float, unit: str) -> str:
    for scale, sym in ((1e6, "M"), (1e3, "k"), (1.0, ""), (1e-3, "m"), (1e-6, "u"), (1e-9, "n"), (1e-12, "p")):
        if abs(val) >= scale * 0.999:
            return f"{val / scale:.3g}{sym}{unit}"
    return f"{val:.3g}{unit}"


def solve_component_values(
    topology: str,
    target_value: float,
    params: dict[str, float] | None = None,
    tolerance_pct: float = 1.0,
    series: str = "E24",
) -> str:
    """Tolerance-aware E-series parametric circuit solver (AtoPile/Faebryk interval solver pattern).

    Args:
        topology: One of:
            - 'voltage_divider': Solves R_top, R_bot for `Vout = Vin * R_bot / (R_top + R_bot)`
              (params: `vin`, optional `r_min_ohm=1000`, `r_max_ohm=100000`, `max_quiescent_ua`).
            - 'fb_divider': Solves buck/LDO feedback divider `Vout = Vfb * (1 + R_top / R_bot)`
              (params: `vfb` e.g. 0.6 or 0.8, optional `r_min_ohm=1000`, `r_max_ohm=200000`).
            - 'led_resistor': Solves series R for target LED current in mA
              (params: `vin`, `vf`, optional `p_max_w=0.125`).
            - 'rc_filter': Solves R & C for target cutoff frequency `fc` in Hz
              (params: optional `r_min_ohm=100`, `r_max_ohm=100000`, `c_min_f=1e-11`, `c_max_f=1e-5`).
            - 'current_shunt': Solves shunt R for target sense voltage `target_value` (V) at `i_max_a`
              (params: `i_max_a`, optional `p_max_w=0.5`).
        target_value: Desired output target (Vout in V, LED current in mA, cutoff fc in Hz, or sense V in V).
        params: Topology-specific input parameters dict.
        tolerance_pct: Component tolerance percentage (default 1.0% for worst-case interval bounds).
        series: Standard preferred series ('E12', 'E24', or 'E96', default 'E24').
    """
    p = params or {}
    tol = abs(float(tolerance_pct)) / 100.0
    topo = topology.strip().lower()

    if topo in ("voltage_divider", "fb_divider"):
        r_min = float(p.get("r_min_ohm", 1_000.0))
        r_max = float(p.get("r_max_ohm", 100_000.0))
        r_vals = _series_values(series, r_min, r_max)
        if topo == "voltage_divider":
            vin = float(p.get("vin", 5.0))
            if target_value <= 0 or target_value >= vin:
                return json.dumps({"status": "error", "error": f"target Vout ({target_value}V) must be between 0 and Vin ({vin}V)."})
            ideal_ratio = (vin / target_value) - 1.0  # R_top / R_bot
        else:
            vfb = float(p.get("vfb", 0.8))
            if target_value <= vfb:
                return json.dumps({"status": "error", "error": f"target Vout ({target_value}V) must exceed Vfb ({vfb}V)."})
            ideal_ratio = (target_value / vfb) - 1.0

        cands = []
        for r_bot in r_vals:
            ideal_top = r_bot * ideal_ratio
            # Binary/nearest search for r_top
            best_top = min(r_vals, key=lambda r: abs(r - ideal_top))
            if topo == "voltage_divider":
                vin = float(p.get("vin", 5.0))
                nom = vin * r_bot / (best_top + r_bot)
                vmin = vin * (r_bot * (1 - tol)) / (best_top * (1 + tol) + r_bot * (1 - tol))
                vmax = vin * (r_bot * (1 + tol)) / (best_top * (1 - tol) + r_bot * (1 + tol))
                iq_ua = (vin / (best_top + r_bot)) * 1e6
            else:
                vfb = float(p.get("vfb", 0.8))
                nom = vfb * (1.0 + best_top / r_bot)
                vmin = vfb * (1.0 + (best_top * (1 - tol)) / (r_bot * (1 + tol)))
                vmax = vfb * (1.0 + (best_top * (1 + tol)) / (r_bot * (1 - tol)))
                iq_ua = (nom / (best_top + r_bot)) * 1e6
            err_pct = abs(nom - target_value) / target_value * 100.0
            cands.append((err_pct, iq_ua, best_top, r_bot, nom, vmin, vmax))

        cands.sort(key=lambda t: (round(t[0], 3), t[1]))
        top5 = [
            {
                "r_top": _fmt_eng(rt, "Ω"),
                "r_bot": _fmt_eng(rb, "Ω"),
                "r_top_ohm": round(rt, 2),
                "r_bot_ohm": round(rb, 2),
                "nominal_v": round(nom, 4),
                "error_pct": round(err, 3),
                "worst_case_interval_v": [round(lo, 4), round(hi, 4)],
                "quiescent_ua": round(iq, 1),
            }
            for err, iq, rt, rb, nom, lo, hi in cands[:5]
        ]
        return json.dumps(
            {"status": "ok", "topology": topo, "target_v": target_value, "series": series, "tolerance_pct": tolerance_pct, "solutions": top5},
            separators=(",", ":"),
        )

    if topo == "led_resistor":
        vin = float(p.get("vin", 3.3))
        vf = float(p.get("vf", 2.0))
        i_a = target_value / 1000.0
        if vin <= vf or i_a <= 0:
            return json.dumps({"status": "error", "error": "Require vin > vf and target current (mA) > 0."})
        r_ideal = (vin - vf) / i_a
        r_vals = _series_values(series, max(1.0, r_ideal * 0.5), r_ideal * 2.0)
        best = sorted(r_vals, key=lambda r: abs(r - r_ideal))[:3]
        sols = []
        for r in best:
            i_nom = (vin - vf) / r * 1000.0
            i_min = (vin - vf) / (r * (1 + tol)) * 1000.0
            i_max = (vin - vf) / (r * (1 - tol)) * 1000.0
            pwr_mw = ((vin - vf) ** 2 / r) * 1000.0
            sols.append(
                {
                    "resistor": _fmt_eng(r, "Ω"),
                    "r_ohm": round(r, 2),
                    "nominal_ma": round(i_nom, 2),
                    "worst_case_interval_ma": [round(i_min, 2), round(i_max, 2)],
                    "power_mw": round(pwr_mw, 2),
                    "recommended_pkg": "0402/0603" if pwr_mw < 60 else ("0805" if pwr_mw < 125 else "1206+"),
                }
            )
        return json.dumps({"status": "ok", "topology": topo, "target_ma": target_value, "solutions": sols}, separators=(",", ":"))

    if topo == "rc_filter":
        r_vals = _series_values(series, float(p.get("r_min_ohm", 100.0)), float(p.get("r_max_ohm", 100_000.0)))
        c_vals = _series_values("E12", float(p.get("c_min_f", 1e-11)), float(p.get("c_max_f", 1e-5)))
        c_tol = 0.10  # standard X7R 10% cap
        cands = []
        for c in c_vals:
            r_ideal = 1.0 / (2.0 * math.pi * target_value * c)
            if r_ideal < r_vals[0] or r_ideal > r_vals[-1]:
                continue
            r = min(r_vals, key=lambda rv: abs(rv - r_ideal))
            fc_nom = 1.0 / (2.0 * math.pi * r * c)
            fc_min = 1.0 / (2.0 * math.pi * r * (1 + tol) * c * (1 + c_tol))
            fc_max = 1.0 / (2.0 * math.pi * r * (1 - tol) * c * (1 - c_tol))
            err = abs(fc_nom - target_value) / target_value * 100.0
            cands.append((err, r, c, fc_nom, fc_min, fc_max))
        cands.sort(key=lambda t: t[0])
        sols = [
            {
                "r": _fmt_eng(r, "Ω"),
                "c": _fmt_eng(c, "F"),
                "nominal_fc_hz": round(fc, 2),
                "error_pct": round(err, 3),
                "worst_case_interval_hz": [round(lo, 2), round(hi, 2)],
            }
            for err, r, c, fc, lo, hi in cands[:5]
        ]
        return json.dumps({"status": "ok", "topology": topo, "target_fc_hz": target_value, "solutions": sols}, separators=(",", ":"))

    if topo == "current_shunt":
        i_max = float(p.get("i_max_a", 1.0))
        r_ideal = target_value / max(i_max, 1e-6)
        r_vals = _series_values(series, max(0.001, r_ideal * 0.5), r_ideal * 2.0)
        best = sorted(r_vals, key=lambda r: abs(r - r_ideal))[:3]
        sols = [
            {
                "shunt": _fmt_eng(r, "Ω"),
                "r_ohm": round(r, 5),
                "v_sense_nom_mv": round(i_max * r * 1000.0, 2),
                "v_sense_interval_mv": [round(i_max * r * (1 - tol) * 1000.0, 2), round(i_max * r * (1 + tol) * 1000.0, 2)],
                "power_w": round(i_max * i_max * r, 4),
            }
            for r in best
        ]
        return json.dumps({"status": "ok", "topology": topo, "target_v": target_value, "i_max_a": i_max, "solutions": sols}, separators=(",", ":"))

    return json.dumps({"status": "error", "error": f"Unknown topology '{topology}'. Use voltage_divider, fb_divider, led_resistor, rc_filter, or current_shunt."})


def _semantic_file(board) -> Path:
    bp = get_board_file_path(board)
    base = bp.parent if bp else Path.cwd()
    return base / ".semantic_blocks.json"


def semantic_block_sync(
    action: str = "inspect",
    block_name: str | None = None,
    references: list[str] | None = None,
    target_references: list[str] | None = None,
) -> str:
    """Tag & synchronize semantic circuit blocks using anchor-relative rigid-body offsets (AtoPile/Faebryk pattern).

    Args:
        action:
            - 'inspect': List all saved semantic blocks & check drift against current live PCB positions.
            - 'save': Record `block_name` containing `references` (automatically picks highest-pad-count part as anchor).
            - 'apply': Restore `block_name` offsets onto `references` (or clone layout onto `target_references`!).
        block_name: Semantic block name (e.g. 'usb_esd', 'ph_amp_channel', 'buck_5v').
        references: Footprints belonging to `block_name` (required for 'save').
        target_references: Optional matching footprint list in same order as saved block for 'apply' channel cloning.
    """
    _, board = connect()
    by_ref = fp_by_ref(board)
    sfile = _semantic_file(board)
    store: dict[str, Any] = json.loads(sfile.read_text(encoding="utf-8")) if sfile.exists() else {"blocks": {}}
    act = action.strip().lower()

    if act == "save":
        if not block_name or not references:
            return json.dumps({"status": "error", "error": "Provide `block_name` and `references` for action='save'."})
        fps = [(r, by_ref[r]) for r in references if r in by_ref]
        if not fps:
            return json.dumps({"status": "error", "error": "None of the specified references exist on the board."})
        # Highest-pad-count footprint becomes the rigid-body anchor (AtoPile layout_sync pattern)
        anchor_ref, anchor_fp = max(fps, key=lambda kv: len(kv[1].definition.pads) if kv[1].definition else 0)
        ax, ay = to_mm(anchor_fp.position.x), to_mm(anchor_fp.position.y)
        arot = float(anchor_fp.orientation.degrees)
        members = []
        for r, fp in fps:
            members.append(
                {
                    "ref": r,
                    "value": fp.value_field.text.value if fp.value_field else "",
                    "dx_mm": round(to_mm(fp.position.x) - ax, 4),
                    "dy_mm": round(to_mm(fp.position.y) - ay, 4),
                    "drot_deg": round(float(fp.orientation.degrees) - arot, 2),
                }
            )
        store["blocks"][block_name] = {"anchor": anchor_ref, "members": members}
        sfile.write_text(json.dumps(store, separators=(",", ":")), encoding="utf-8")
        return json.dumps({"status": "ok", "saved_block": block_name, "anchor": anchor_ref, "member_count": len(members), "file": str(sfile)}, separators=(",", ":"))

    if act == "apply":
        if not block_name or block_name not in store["blocks"]:
            return json.dumps({"status": "error", "error": f"Block '{block_name}' not found. Saved: {list(store['blocks'].keys())}"})
        blk = store["blocks"][block_name]
        members = blk["members"]
        tgt_list = target_references if (target_references and len(target_references) == len(members)) else [m["ref"] for m in members]
        anchor_idx = next((i for i, m in enumerate(members) if m["ref"] == blk["anchor"]), 0)
        tgt_anchor_ref = tgt_list[anchor_idx]
        if tgt_anchor_ref not in by_ref:
            return json.dumps({"status": "error", "error": f"Target anchor '{tgt_anchor_ref}' not found on board."})
        afp = by_ref[tgt_anchor_ref]
        ax, ay = to_mm(afp.position.x), to_mm(afp.position.y)
        arot = float(afp.orientation.degrees)

        to_update = []
        moved = []
        for m, tref in zip(members, tgt_list):
            if tref == tgt_anchor_ref or tref not in by_ref:
                continue
            fp = by_ref[tref]
            fp.position = Vector2.from_xy_mm(ax + m["dx_mm"], ay + m["dy_mm"])
            fp.orientation = Angle.from_degrees((arot + m["drot_deg"]) % 360.0)
            to_update.append(fp)
            moved.append(tref)
        if to_update:
            with live_commit(board, f"KiCad Pilot: sync semantic block '{block_name}'"):
                board.update_items(to_update)
        return json.dumps({"status": "ok", "block": block_name, "anchor": tgt_anchor_ref, "synced_parts": moved}, separators=(",", ":"))

    # Default: inspect all saved semantic blocks & measure live drift
    report = []
    for bname, blk in sorted(store["blocks"].items()):
        aref = blk["anchor"]
        afp = by_ref.get(aref)
        max_drift = 0.0
        if afp:
            ax, ay = to_mm(afp.position.x), to_mm(afp.position.y)
            for m in blk["members"]:
                fp = by_ref.get(m["ref"])
                if fp:
                    d = math.hypot((to_mm(fp.position.x) - ax) - m["dx_mm"], (to_mm(fp.position.y) - ay) - m["dy_mm"])
                    max_drift = max(max_drift, d)
        report.append({"block": bname, "anchor": aref, "members": [m["ref"] for m in blk["members"]], "max_drift_mm": round(max_drift, 3)})
    return json.dumps({"status": "ok", "blocks_file": str(sfile), "blocks": report}, separators=(",", ":"))


PARAMETRIC_SOLVER_TOOLS = [
    solve_component_values,
    semantic_block_sync,
]
