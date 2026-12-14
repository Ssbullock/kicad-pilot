"""Design Review Audits & Physical Pin-Side Intelligence.

Combines high-signal ideas from:
- Konnect-EDA (`audit_decoupling`, `audit_pullups_and_buses`, `audit_power_rails`, `audit_bom_health`)
- Backplane / KiStack (`inspect_pin_sides` — exact package side, pad coordinates, pitch, escape direction)
- Copperhead / Fang (3-valued `PASS / FAIL / UNDECIDED` engineering verdicts)
"""

from __future__ import annotations

import json
import math
import re
import statistics
from typing import Any

from kipy.board_types import Track
from kipy.util.units import to_mm

from tools.ipc_client import connect, fp_by_ref
from tools.schematic import _extract_schematic_data, _find_project_schematics

_POWER_NET_RE = re.compile(
    r"(^|/|\+|\-)(3v3|3\.3v|5v|12v|24v|1v8|2v5|vcc|vdd|vbat|vbus|vin|vsys|avdd|dvdd|vref|pvdd|vcore)",
    re.IGNORECASE,
)
_GND_NET_RE = re.compile(r"(^|/)(gnd|agnd|dgnd|pgnd|vss|gnd_)", re.IGNORECASE)


def _is_power_net(name: str) -> bool:
    if not name or _GND_NET_RE.search(name):
        return False
    return bool(_POWER_NET_RE.search(name)) or name.startswith("+")


def _is_gnd_net(name: str) -> bool:
    return bool(name and _GND_NET_RE.search(name))


def _load_schematic_maps() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, str]]]:
    """Return (symbols_by_ref, pin_names_by_ref[ref][pin_num] = pin_name)."""
    _, sheets = _find_project_schematics()
    syms: dict[str, dict[str, Any]] = {}
    pin_names: dict[str, dict[str, str]] = {}
    for sh in sheets:
        data = _extract_schematic_data(sh)
        lib_pins = data.get("lib_pins") or {}
        for s in data.get("symbols") or []:
            ref = s["reference"]
            syms[ref] = s
            p_map: dict[str, str] = {}
            for p in lib_pins.get(s.get("lib_id", ""), []):
                p_map[str(p["number"])] = str(p["name"])
            pin_names[ref] = p_map
    return syms, pin_names


def audit_decoupling(max_distance_mm: float = 8.0) -> str:
    """Audit IC power pins vs. decoupling capacitors on BOTH schematic connectivity and live PCB placement distance.

    Args:
        max_distance_mm: Maximum acceptable Euclidean distance (mm) from an IC power pin to its nearest cap (default 8.0).
    """
    _, board = connect()
    syms, pin_names = _load_schematic_maps()

    caps_by_rail: dict[str, list[dict[str, Any]]] = {}
    ics: list[Any] = []
    for fp in board.get_footprints():
        ref = fp.reference_field.text.value if fp.reference_field else ""
        if not ref or not fp.definition:
            continue
        if ref.startswith("C") and ref[1:2].isdigit():
            nets = [p.net.name for p in fp.definition.pads if p.net and p.net.name]
            pwr_nets = [n for n in nets if _is_power_net(n)]
            gnd_nets = [n for n in nets if _is_gnd_net(n)]
            if pwr_nets and gnd_nets:
                for p in fp.definition.pads:
                    pn = p.net.name if p.net and p.net.name else ""
                    if pn in pwr_nets:
                        caps_by_rail.setdefault(pn, []).append(
                            {
                                "ref": ref,
                                "value": fp.value_field.text.value if fp.value_field else "",
                                "x": to_mm(p.position.x),
                                "y": to_mm(p.position.y),
                            }
                        )
        elif (ref.startswith("U") and ref[1:2].isdigit()) or (
            re.match(r"^(PS|VR)\d+", ref, re.IGNORECASE)
        ):
            ics.append(fp)

    findings: list[dict[str, Any]] = []
    passes = 0
    fails = 0
    undecided = 0

    for fp in sorted(ics, key=lambda f: f.reference_field.text.value):
        ref = fp.reference_field.text.value
        val = fp.value_field.text.value if fp.value_field else ""
        p_map = pin_names.get(ref, {})
        # Group pads sharing the same (pin_number, net) — e.g. SOT-223 pin 2 leg + thermal tab — so one cap satisfies the pin!
        grouped_power_pads: dict[tuple[str, str], list[tuple[float, float]]] = {}
        for p in fp.definition.pads:
            net = p.net.name if p.net and p.net.name else ""
            if not _is_power_net(net):
                continue
            grouped_power_pads.setdefault((str(p.number), net), []).append((to_mm(p.position.x), to_mm(p.position.y)))

        for (pnum, net), pad_pts in grouped_power_pads.items():
            cands = caps_by_rail.get(net) or []
            if not cands:
                fails += 1
                findings.append(
                    {
                        "verdict": "FAIL",
                        "ic": ref,
                        "value": val,
                        "pin": pnum,
                        "pin_name": p_map.get(pnum, ""),
                        "rail": net,
                        "nearest_cap": None,
                        "distance_mm": None,
                        "issue": f"No decoupling capacitor found connecting {net} to GND!",
                    }
                )
                continue
            best_cap, best_dist = None, 1e9
            for px, py in pad_pts:
                c = min(cands, key=lambda cc: math.hypot(cc["x"] - px, cc["y"] - py))
                d = math.hypot(c["x"] - px, c["y"] - py)
                if d < best_dist:
                    best_dist = d
                    best_cap = c
            dist = round(best_dist, 2)
            ok = dist <= max_distance_mm
            if ok:
                passes += 1
            else:
                fails += 1
                findings.append(
                    {
                        "verdict": "FAIL",
                        "ic": ref,
                        "value": val,
                        "pin": pnum,
                        "pin_name": p_map.get(pnum, ""),
                        "rail": net,
                        "nearest_cap": f"{best_cap['ref']} ({best_cap['value']})" if best_cap else None,
                        "distance_mm": dist,
                        "issue": f"Nearest cap {best_cap['ref'] if best_cap else '?'} is {dist} mm away (> {max_distance_mm} mm limit).",
                    }
                )

    # Cap-centric displaced/orphan check: flag bypass caps sitting > max_distance_mm from ANY IC/module power pin on that rail
    all_ic_pwr_pts_by_rail: dict[str, list[tuple[str, float, float]]] = {}
    for fp in ics:
        ic_ref = fp.reference_field.text.value
        for p in fp.definition.pads:
            net = p.net.name if p.net and p.net.name else ""
            if _is_power_net(net):
                all_ic_pwr_pts_by_rail.setdefault(net, []).append((ic_ref, to_mm(p.position.x), to_mm(p.position.y)))

    orphaned_caps: list[dict[str, Any]] = []
    seen_cap_refs: set[str] = set()
    for rail, clist in sorted(caps_by_rail.items()):
        ic_pts = all_ic_pwr_pts_by_rail.get(rail) or []
        if not ic_pts:
            continue
        for c in clist:
            if c["ref"] in seen_cap_refs:
                continue
            nearest_ic, nearest_d = min(
                ((ir, math.hypot(c["x"] - ix, c["y"] - iy)) for ir, ix, iy in ic_pts),
                key=lambda item: item[1],
            )
            if nearest_d > max_distance_mm:
                seen_cap_refs.add(c["ref"])
                orphaned_caps.append(
                    {
                        "cap": c["ref"],
                        "value": c["value"],
                        "rail": rail,
                        "nearest_ic": nearest_ic,
                        "distance_mm": round(nearest_d, 2),
                        "issue": f"Bypass cap {c['ref']} ({c['value']}) on {rail} is {round(nearest_d, 2)} mm from nearest IC {nearest_ic} (> {max_distance_mm} mm limit).",
                    }
                )

    verdict = "FAIL" if (fails or orphaned_caps) else ("UNDECIDED" if (passes == 0 and undecided == 0) else "PASS")
    return json.dumps(
        {
            "verdict": verdict,
            "max_distance_mm": max_distance_mm,
            "ics_checked": len(ics),
            "power_pins_passing": passes,
            "power_pins_failing": fails,
            "orphaned_decoupling_caps": orphaned_caps[:20],
            "issues": findings[:30],
        },
        separators=(",", ":"),
    )


def audit_pullups_and_buses() -> str:
    """Audit I2C (SDA/SCL), RESET/NRST/EN, and open-drain IRQ/INT lines for proper pull-up resistors."""
    _, board = connect()
    net_pads: dict[str, list[tuple[str, str, str]]] = {}
    resistor_nets: dict[str, list[str]] = {}

    for fp in board.get_footprints():
        ref = fp.reference_field.text.value if fp.reference_field else ""
        val = fp.value_field.text.value if fp.value_field else ""
        if not ref or not fp.definition:
            continue
        r_nets = []
        for p in fp.definition.pads:
            n = p.net.name if p.net and p.net.name else ""
            if n:
                net_pads.setdefault(n, []).append((ref, str(p.number), val))
                r_nets.append(n)
        if ref.startswith("R") and ref[1:2].isdigit():
            resistor_nets[ref] = r_nets

    target_re = re.compile(
        r"(sda|scl|i2c|nrst|reset|rst|alert|fault|pgood|(?:^|[-_(/])(?:en|irq|int)(?:$|[-_)/]))",
        re.IGNORECASE,
    )
    results: list[dict[str, Any]] = []
    fails = 0
    passes = 0

    for net, pads in sorted(net_pads.items()):
        if net.lower().startswith("unconnected-") or len({r for r, _, _ in pads}) <= 1:
            continue
        if not target_re.search(net) or _is_power_net(net) or _is_gnd_net(net):
            continue
        pullups = []
        pulldowns = []
        for ref, _, val in pads:
            if ref in resistor_nets:
                other = [n for n in resistor_nets[ref] if n != net]
                if any(_is_power_net(n) for n in other):
                    pullups.append(f"{ref} ({val}) -> {[n for n in other if _is_power_net(n)][0]}")
                elif any(_is_gnd_net(n) for n in other):
                    pulldowns.append(f"{ref} ({val}) -> GND")
        is_i2c = bool(re.search(r"(sda|scl|i2c)", net, re.IGNORECASE))
        if pullups:
            passes += 1
            verdict = "PASS"
            note = f"Pull-up present: {', '.join(pullups)}"
        elif is_i2c:
            fails += 1
            verdict = "FAIL"
            note = "I2C open-drain line has NO pull-up resistor to a power rail!"
        else:
            verdict = "UNDECIDED"
            note = (
                f"Only pull-down ({', '.join(pulldowns)}) — verify active-high vs active-low intent."
                if pulldowns
                else "No external pull-up/pull-down resistor found (confirm if internal MCU pull is relied on)."
            )
        results.append(
            {
                "net": net,
                "verdict": verdict,
                "connected_parts": sorted({r for r, _, _ in pads}),
                "pullups": pullups,
                "pulldowns": pulldowns,
                "note": note,
            }
        )

    overall = "FAIL" if fails else ("PASS" if passes else "UNDECIDED")
    return json.dumps(
        {"verdict": overall, "buses_checked": len(results), "failing": fails, "details": results},
        separators=(",", ":"),
    )


def audit_power_rails() -> str:
    """Audit power and ground rails: trace widths, via stitching, bulk capacitance, and isolated GND domains."""
    _, board = connect()
    tracks_by_net: dict[str, list[float]] = {}
    vias_by_net: dict[str, int] = {}
    for tr in board.get_tracks():
        if isinstance(tr, Track) and tr.net and tr.net.name:
            tracks_by_net.setdefault(tr.net.name, []).append(to_mm(tr.width))
    for v in board.get_vias():
        if v.net and v.net.name:
            vias_by_net[v.net.name] = vias_by_net.get(v.net.name, 0) + 1
    zone_nets = {z.net.name for z in board.get_zones() if z.net and z.net.name}

    caps_by_rail: dict[str, list[str]] = {}
    pads_by_net: dict[str, int] = {}
    for fp in board.get_footprints():
        ref = fp.reference_field.text.value if fp.reference_field else ""
        val = fp.value_field.text.value if fp.value_field else ""
        if not ref or not fp.definition:
            continue
        p_nets = [p.net.name for p in fp.definition.pads if p.net and p.net.name]
        for n in p_nets:
            pads_by_net[n] = pads_by_net.get(n, 0) + 1
        if ref.startswith("C") and ref[1:2].isdigit():
            for n in set(p_nets):
                if _is_power_net(n):
                    caps_by_rail.setdefault(n, []).append(f"{ref}:{val}")

    from tools.design_rules import load_project_rules_dict, resolve_net_rule

    proj_rules = load_project_rules_dict(board)
    rails: list[dict[str, Any]] = []
    warnings = 0
    for net in sorted(pads_by_net.keys()):
        if not (_is_power_net(net) or _is_gnd_net(net)):
            continue
        widths = tracks_by_net.get(net) or []
        min_w = round(min(widths), 3) if widths else None
        max_w = round(max(widths), 3) if widths else None
        med_w = round(statistics.median(widths), 3) if widths else None
        distinct_ws = sorted({round(w, 3) for w in widths})
        has_zone = net in zone_nets
        nc_rule = resolve_net_rule(proj_rules, net)
        nc_width = round(float(nc_rule.get("track_width_mm", 0.2)), 3)
        flags = []
        if _is_power_net(net) and min_w is not None and (min_w < 0.25 or (min_w < 0.30 and not has_zone)):
            flags.append(f"Narrow power trace ({min_w} mm < 0.30 mm recommended for power rails)")
            warnings += 1
        if _is_power_net(net) and med_w is not None and nc_width > 0.25 and med_w < nc_width * 0.90:
            flags.append(f"Below declared NetClass width ({med_w} mm < {nc_width} mm in '{nc_rule.get('netclass', 'Default')}')")
            warnings += 1
        if _is_power_net(net) and len(distinct_ws) > 2:
            flags.append(f"Inconsistent trace widths on rail ({len(distinct_ws)} distinct widths: {distinct_ws})")
            warnings += 1
        if _is_power_net(net) and not caps_by_rail.get(net) and pads_by_net[net] >= 3:
            flags.append("No capacitors attached to this power rail")
            warnings += 1
        rails.append(
            {
                "net": net,
                "kind": "GND" if _is_gnd_net(net) else "POWER",
                "pad_count": pads_by_net[net],
                "has_copper_pour": has_zone,
                "track_segments": len(widths),
                "min_width_mm": min_w,
                "max_width_mm": max_w,
                "median_width_mm": med_w,
                "distinct_widths_mm": distinct_ws,
                "netclass_width_mm": nc_width,
                "via_count": vias_by_net.get(net, 0),
                "capacitors": caps_by_rail.get(net, [])[:10],
                "flags": flags,
            }
        )

    # Also audit signal/power nets for mixed widths (>2 widths) & short-hop double-via pairs (<3.0 mm)
    mixed_width_nets: list[dict[str, Any]] = []
    for nname, ws in sorted(tracks_by_net.items()):
        dws = sorted({round(w, 3) for w in ws})
        if len(dws) > 2:
            mixed_width_nets.append({"net": nname, "distinct_widths_mm": dws, "segments": len(ws)})

    via_pts_by_net: dict[str, list[tuple[float, float]]] = {}
    for v in board.get_vias():
        if v.net and v.net.name:
            via_pts_by_net.setdefault(v.net.name, []).append((to_mm(v.position.x), to_mm(v.position.y)))
    short_hop_signal_vias: list[dict[str, Any]] = []
    clustered_gnd_vias: list[dict[str, Any]] = []
    for nname, pts in sorted(via_pts_by_net.items()):
        if len(pts) < 2:
            continue
        close_pairs = 0
        min_d = 999.0
        thresh = 2.5 if _is_gnd_net(nname) else 3.0
        for i, (x1, y1) in enumerate(pts):
            for x2, y2 in pts[i + 1:]:
                d = math.hypot(x1 - x2, y1 - y2)
                if d < min_d:
                    min_d = d
                if d < thresh:
                    close_pairs += 1
        if close_pairs > 0:
            if _is_gnd_net(nname):
                if close_pairs >= 4:
                    clustered_gnd_vias.append({"net": nname, "vias": len(pts), "pairs_under_2_5mm": close_pairs, "min_spacing_mm": round(min_d, 2)})
            else:
                short_hop_signal_vias.append({"net": nname, "vias": len(pts), "short_hop_pairs": close_pairs, "min_spacing_mm": round(min_d, 2)})

    gnd_domains = [r["net"] for r in rails if r["kind"] == "GND"]
    return json.dumps(
        {
            "verdict": "FAIL" if warnings > 0 else "PASS",
            "rail_count": len(rails),
            "ground_domains": gnd_domains,
            "warning_count": warnings,
            "rails": rails,
            "mixed_width_nets": mixed_width_nets[:15],
            "short_hop_signal_vias": short_hop_signal_vias[:15],
            "clustered_gnd_vias": clustered_gnd_vias,
        },
        separators=(",", ":"),
    )


def audit_bom_health() -> str:
    """Audit BOM completeness across Schematic & live PCB: missing MPN/LCSC/values/footprints, unannotated refs, DNP sync."""
    _, board = connect()
    syms, _ = _load_schematic_maps()
    pcb_fps = fp_by_ref(board)

    issues: list[dict[str, Any]] = []
    missing_lcsc_or_mpn = 0
    missing_fp = 0
    unannotated = 0
    val_mismatches = 0

    placeholder_vals = {"", "?", "tbd", "todo", "xxx", "r", "c", "l", "value", "~", "unassigned"}
    placeholder_count = 0

    if syms:
        for ref, s in sorted(syms.items()):
            if "?" in ref:
                unannotated += 1
                issues.append({"ref": ref, "issue": "Unannotated symbol reference ('?')"})
            if not s.get("footprint"):
                missing_fp += 1
                issues.append({"ref": ref, "issue": "Missing footprint assignment in schematic"})
            props = {k.lower(): v for k, v in (s.get("properties") or {}).items()}
            has_part_id = any(
                props.get(k) for k in ("lcsc", "lcsc part", "lcsc#", "mpn", "manufacturer_part_number", "part number", "digikey")
            )
            if not has_part_id:
                missing_lcsc_or_mpn += 1
            if ref in pcb_fps:
                pcb_val = pcb_fps[ref].value_field.text.value if pcb_fps[ref].value_field else ""
                if pcb_val and s.get("value") and pcb_val != s["value"]:
                    val_mismatches += 1
                    issues.append({"ref": ref, "issue": f"Value mismatch: SCH='{s['value']}' vs PCB='{pcb_val}'"})
    else:
        # PCB-only fallback: audit live PCB footprints directly for unannotated refs & missing/placeholder BOM values
        for ref, fp in sorted(pcb_fps.items()):
            if re.match(r"^(H|MH|FID|TP|LOGO)\d*$", ref, re.IGNORECASE):
                continue
            if "?" in ref:
                unannotated += 1
                issues.append({"ref": ref, "issue": "Unannotated footprint reference ('?')"})
            pcb_val = (fp.value_field.text.value.strip() if fp.value_field and fp.value_field.text else "")
            if pcb_val.lower() in placeholder_vals:
                placeholder_count += 1
                issues.append({"ref": ref, "issue": f"Missing or placeholder BOM value: '{pcb_val or '<empty>'}'"})

    verdict = "FAIL" if (unannotated or missing_fp or val_mismatches or placeholder_count) else (
        "UNDECIDED" if missing_lcsc_or_mpn else "PASS"
    )
    return json.dumps(
        {
            "verdict": verdict,
            "audit_scope": "schematic_and_pcb" if syms else "pcb_only",
            "schematic_symbol_count": len(syms),
            "pcb_footprint_count": len(pcb_fps),
            "unannotated_count": unannotated,
            "missing_footprint_count": missing_fp,
            "placeholder_value_count": placeholder_count,
            "value_mismatch_count": val_mismatches,
            "missing_mpn_or_lcsc_count": missing_lcsc_or_mpn,
            "issues": issues[:30],
        },
        separators=(",", ":"),
    )


def inspect_pin_sides(reference: str) -> str:
    """Report physical package side (North/South/East/West/Center), exact pad (x, y) mm, schematic pin name,
    connected net, and outward escape direction for every pin of an IC or connector.
    """
    _, board = connect()
    by_ref = fp_by_ref(board)
    fp = by_ref.get(reference)
    if fp is None or not fp.definition:
        return json.dumps({"status": "error", "error": f"Footprint '{reference}' not found on live PCB."})

    _, pin_names = _load_schematic_maps()
    p_map = pin_names.get(reference, {})
    cx, cy = to_mm(fp.position.x), to_mm(fp.position.y)

    xs = [to_mm(p.position.x) for p in fp.definition.pads]
    ys = [to_mm(p.position.y) for p in fp.definition.pads]
    if not xs:
        return json.dumps({"status": "error", "error": f"Footprint '{reference}' has no pads."})
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    mid_x = (min_x + max_x) / 2.0
    mid_y = (min_y + max_y) / 2.0
    span_x = max(0.01, max_x - min_x)
    span_y = max(0.01, max_y - min_y)

    by_side: dict[str, list[dict[str, Any]]] = {"North": [], "South": [], "West": [], "East": [], "Center": []}
    for p in fp.definition.pads:
        px, py = to_mm(p.position.x), to_mm(p.position.y)
        nx = (px - mid_x) / (span_x / 2.0)
        ny = (py - mid_y) / (span_y / 2.0)
        if abs(nx) < 0.35 and abs(ny) < 0.35:
            side = "Center"
        elif abs(nx) >= abs(ny):
            side = "East" if nx > 0 else "West"
        else:
            side = "South" if ny > 0 else "North"
        by_side[side].append(
            {
                "pin": str(p.number),
                "sch_name": p_map.get(str(p.number), ""),
                "net": p.net.name if p.net and p.net.name else "",
                "x_mm": round(px, 3),
                "y_mm": round(py, 3),
            }
        )

    for s in ("North", "South"):
        by_side[s].sort(key=lambda d: d["x_mm"])
    for s in ("West", "East"):
        by_side[s].sort(key=lambda d: d["y_mm"])

    return json.dumps(
        {
            "reference": reference,
            "value": fp.value_field.text.value if fp.value_field else "",
            "center_mm": [round(cx, 3), round(cy, 3)],
            "pad_bbox_mm": {
                "x_min": round(min_x, 3),
                "x_max": round(max_x, 3),
                "y_min": round(min_y, 3),
                "y_max": round(max_y, 3),
            },
            "sides": {k: v for k, v in by_side.items() if v},
        },
        separators=(",", ":"),
    )


DESIGN_REVIEW_TOOLS = [
    audit_decoupling,
    audit_pullups_and_buses,
    audit_power_rails,
    audit_bom_health,
    inspect_pin_sides,
]
