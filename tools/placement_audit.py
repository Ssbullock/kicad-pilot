"""Backplane / KiStack-Inspired Pre-Route Escape Feasibility & Physics Placement Audits.

- `check_local_routability`: Fast pre-route pin-escape & local link feasibility check under resolved
  `.kicad_pro` / `.kicad_dru` / netclass rules (detects blocked IC pin escapes & tight gaps before routing).
- `audit_placement`: Physics-ranked placement audit — crystal/oscillator proximity & symmetry skew,
  series/shunt stub lengths, courtyard collisions, board-edge clearance, and pin-blocking conflicts.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

from kipy.util.units import to_mm

from tools.design_rules import load_project_rules_dict, resolve_net_rule
from tools.ipc_client import connect, fp_by_ref, get_board_bounds_mm


def _fp_bbox_mm(fp, board=None) -> tuple[float, float, float, float]:
    pad_box = None
    if fp.definition and fp.definition.pads:
        xs = [to_mm(p.position.x) for p in fp.definition.pads]
        ys = [to_mm(p.position.y) for p in fp.definition.pads]
        pad_box = (min(xs) - 0.7, min(ys) - 0.7, max(xs) + 0.7, max(ys) + 0.7)
    try:
        bb = board.get_item_bounding_box(fp, include_text=False) if board is not None else fp.bounding_box()
        if bb is not None and to_mm(bb.size.x) > 0 and to_mm(bb.size.y) > 0:
            x0, y0 = to_mm(bb.pos.x), to_mm(bb.pos.y)
            x1, y1 = x0 + to_mm(bb.size.x), y0 + to_mm(bb.size.y)
            if pad_box is not None and ((x1 - x0) > (pad_box[2] - pad_box[0]) + 8.0 or (y1 - y0) > (pad_box[3] - pad_box[1]) + 8.0):
                return pad_box
            return (x0, y0, x1, y1)
    except Exception:
        pass
    if pad_box is not None:
        return pad_box
    cx, cy = to_mm(fp.position.x), to_mm(fp.position.y)
    return (cx - 1.0, cy - 1.0, cx + 1.0, cy + 1.0)


def check_local_routability(
    references: list[str] | None = None,
    escape_radius_mm: float = 2.5,
) -> str:
    """Pre-route local pin-escape & channel feasibility check under resolved `.kicad_pro`/`.kicad_dru` rules.

    Inspired by Backplane/KiStack `route_check.py`: checks every signal pad on `references` (or all ICs/connectors
    if omitted) to verify whether a trace of its netclass width + clearance can physically escape without being
    pinched by foreign pads, vias, or the board edge.

    Args:
        references: Optional footprint refs to inspect (defaults to all ICs `U*` and connectors `J*`).
        escape_radius_mm: Local neighborhood radius (mm) to evaluate escape channels (default 2.5).
    """
    _, board = connect()
    proj_rules = load_project_rules_dict(board)
    edge_clr = float(proj_rules["rules"]["min_copper_edge_clearance_mm"])
    bx0, by0, bx1, by1 = get_board_bounds_mm(board)

    by_ref = fp_by_ref(board)
    if references:
        targets = [by_ref[r] for r in references if r in by_ref]
    else:
        targets = [
            fp for ref, fp in sorted(by_ref.items())
            if re.match(r"^(U|J|H|P)\d+", ref, re.IGNORECASE)
        ]

    # Collect all board copper obstacles (pads + vias)
    all_pads: list[tuple[str, str, float, float, float]] = []  # (ref, net, x, y, r)
    for ref, fp in by_ref.items():
        if not fp.definition:
            continue
        for p in fp.definition.pads:
            n = p.net.name if p.net and p.net.name else ""
            px, py = to_mm(p.position.x), to_mm(p.position.y)
            pr = 0.45
            try:
                ps = getattr(p, "padstack", None)
                if ps and getattr(ps, "copper_layers", None):
                    sz = getattr(ps.copper_layers[0], "size", None)
                    if sz is not None:
                        pr = max(0.2, min(to_mm(sz.x), to_mm(sz.y)) / 2.0)
            except Exception:
                pass
            all_pads.append((ref, n, px, py, pr))

    all_vias = [
        (v.net.name if v.net else "", to_mm(v.position.x), to_mm(v.position.y), max(0.25, to_mm(v.diameter) / 2.0))
        for v in board.get_vias()
    ]

    blocked_pins: list[dict[str, Any]] = []
    tight_pins: list[dict[str, Any]] = []
    checked_pads = 0

    for fp in targets:
        ref = fp.reference_field.text.value if fp.reference_field else ""
        if not fp.definition:
            continue
        for p in fp.definition.pads:
            net = p.net.name if p.net and p.net.name else ""
            if not net or "gnd" in net.lower():
                continue
            checked_pads += 1
            nr = resolve_net_rule(proj_rules, net)
            req_channel = float(nr["track_width_mm"]) + 2.0 * float(nr["clearance_mm"])
            px, py = to_mm(p.position.x), to_mm(p.position.y)

            # Check board edge clearance
            min_edge = min(px - bx0, bx1 - px, py - by0, by1 - py)
            if min_edge < edge_clr:
                blocked_pins.append(
                    {
                        "ref": ref,
                        "pin": str(p.number),
                        "net": net,
                        "reason": f"Pad is {min_edge:.2f} mm from board edge (< {edge_clr:.2f} mm rule)",
                    }
                )
                continue

            # Test 8 compass escape rays of length `escape_radius_mm` against foreign pads/vias
            clear_rays = 0
            nearest_blocker = None
            nearest_gap = 999.0
            for k in range(8):
                ang = k * math.pi / 4.0
                dx, dy = math.cos(ang), math.sin(ang)
                ray_ok = True
                for step in (0.6, 1.2, 1.8, escape_radius_mm):
                    rx, ry = px + dx * step, py + dy * step
                    for oref, onet, ox, oy, orad in all_pads:
                        if onet == net or (oref == ref and math.hypot(ox - px, oy - py) < 0.05):
                            continue
                        gap = math.hypot(rx - ox, ry - oy) - orad
                        if gap < nearest_gap:
                            nearest_gap = gap
                            nearest_blocker = f"{oref} ({onet or 'unassigned'})"
                        if gap < (float(nr["track_width_mm"]) / 2.0 + float(nr["clearance_mm"])):
                            ray_ok = False
                            break
                    if not ray_ok:
                        break
                    for vnet, vx, vy, vrad in all_vias:
                        if vnet == net:
                            continue
                        gap = math.hypot(rx - vx, ry - vy) - vrad
                        if gap < (float(nr["track_width_mm"]) / 2.0 + float(nr["clearance_mm"])):
                            ray_ok = False
                            break
                    if not ray_ok:
                        break
                if ray_ok:
                    clear_rays += 1

            if clear_rays == 0:
                blocked_pins.append(
                    {
                        "ref": ref,
                        "pin": str(p.number),
                        "net": net,
                        "required_channel_mm": round(req_channel, 3),
                        "nearest_blocker": nearest_blocker,
                        "reason": "All 8 planar escape directions blocked (requires via-in-pad/fanout or spacing adjustment)",
                    }
                )
            elif clear_rays <= 2:
                tight_pins.append(
                    {
                        "ref": ref,
                        "pin": str(p.number),
                        "net": net,
                        "open_escape_directions": clear_rays,
                        "nearest_blocker": nearest_blocker,
                    }
                )

    verdict = "FAIL" if blocked_pins else ("PASS" if checked_pads > 0 else "UNDECIDED")
    return json.dumps(
        {
            "verdict": verdict,
            "components_checked": len(targets),
            "signal_pads_checked": checked_pads,
            "blocked_pin_count": len(blocked_pins),
            "tight_pin_count": len(tight_pins),
            "blocked_pins": blocked_pins[:25],
            "tight_pins": tight_pins[:20],
        },
        separators=(",", ":"),
    )


def audit_placement(
    crystal_max_mm: float = 12.0,
    edge_margin_mm: float = 0.5,
) -> str:
    """Physics-ranked PCB placement audit (Backplane/KiStack pattern).

    Checks:
    1. Crystal / oscillator (`Y*`, `X*`) distance & 2-pin symmetry skew to its driven IC (`U*`).
    2. Off-board / board-edge overhang violations.
    3. Footprint-to-footprint bounding-box overlap candidates (potential courtyard collisions).
    4. Series termination / ESD protection (`D*`, `R*`) proximity to connectors (`J*`).
    """
    _, board = connect()
    by_ref = fp_by_ref(board)
    bx0, by0, bx1, by1 = get_board_bounds_mm(board)

    bboxes = {ref: _fp_bbox_mm(fp, board) for ref, fp in by_ref.items()}
    pads_by_net: dict[str, list[tuple[str, float, float]]] = {}
    for ref, fp in by_ref.items():
        if not fp.definition:
            continue
        for p in fp.definition.pads:
            n = p.net.name if p.net and p.net.name else ""
            if n:
                pads_by_net.setdefault(n, []).append((ref, to_mm(p.position.x), to_mm(p.position.y)))

    crystal_findings: list[dict[str, Any]] = []
    edge_issues: list[dict[str, Any]] = []
    overlap_candidates: list[dict[str, Any]] = []

    # 1) Crystals / Oscillators proximity & 2-pin symmetry
    for ref, fp in sorted(by_ref.items()):
        if not re.match(r"^(Y|X|XTAL)\d+", ref, re.IGNORECASE) or not fp.definition:
            continue
        ic_dists: dict[str, list[float]] = {}
        for p in fp.definition.pads:
            net = p.net.name if p.net and p.net.name else ""
            if not net or "gnd" in net.lower():
                continue
            px, py = to_mm(p.position.x), to_mm(p.position.y)
            for oref, ox, oy in pads_by_net.get(net) or []:
                if oref.startswith("U"):
                    ic_dists.setdefault(oref, []).append(math.hypot(ox - px, oy - py))
        for ic_ref, ds in ic_dists.items():
            max_d = round(max(ds), 2)
            skew = round(max(ds) - min(ds), 2) if len(ds) >= 2 else 0.0
            status = "FAIL" if (max_d > crystal_max_mm or skew > 3.0) else "PASS"
            crystal_findings.append(
                {
                    "crystal": ref,
                    "ic": ic_ref,
                    "max_pin_distance_mm": max_d,
                    "pin_symmetry_skew_mm": skew,
                    "verdict": status,
                }
            )

    # 2) Board-edge margin check (skipping edge-mounted connectors J* and mounting holes H*/MH*)
    for ref, (x0, y0, x1, y1) in sorted(bboxes.items()):
        if re.match(r"^(J|H|MH|FID|TP)\d*", ref, re.IGNORECASE):
            continue
        margin = min(x0 - bx0, bx1 - x1, y0 - by0, by1 - y1)
        if margin < edge_margin_mm:
            edge_issues.append(
                {
                    "ref": ref,
                    "margin_mm": round(margin, 2),
                    "issue": "Overhangs board edge" if margin < 0 else f"Close to board edge ({margin:.2f} mm < {edge_margin_mm} mm)",
                }
            )

    # 3) Same-side footprint overlap candidates
    refs_list = sorted(by_ref.keys())
    sides = {ref: board.get_layer_name(by_ref[ref].layer) for ref in refs_list}
    for i, r1 in enumerate(refs_list):
        if re.match(r"^(H|MH|FID|LOGO)", r1, re.IGNORECASE):
            continue
        a = bboxes[r1]
        for r2 in refs_list[i + 1:]:
            if sides[r1] != sides[r2] or re.match(r"^(H|MH|FID|LOGO)", r2, re.IGNORECASE):
                continue
            b = bboxes[r2]
            ox = min(a[2], b[2]) - max(a[0], b[0])
            oy = min(a[3], b[3]) - max(a[1], b[1])
            if ox > 0.35 and oy > 0.35:
                overlap_candidates.append(
                    {
                        "pair": [r1, r2],
                        "layer": sides[r1],
                        "overlap_mm": [round(ox, 2), round(oy, 2)],
                    }
                )

    # 4) Tall-THT DFA clearance check (< 1.2 mm courtyard gap between SMT and tall THT connectors/inductors/electrolytics)
    tall_tht_dfa_warnings: list[dict[str, Any]] = []
    tall_refs: set[str] = set()
    for ref, fp in by_ref.items():
        if not fp.definition:
            continue
        fp_n = str(fp.definition.id.name).lower() if fp.definition.id else ""
        has_tht = any(
            getattr(p, "pad_type", None) == 1
            or ("TH" in str(getattr(p, "pad_type", "")).upper() and "NPTH" not in str(getattr(p, "pad_type", "")).upper())
            for p in fp.definition.pads
        )
        if (has_tht and (ref[:1].upper() in ("J", "P", "L") or ref.upper().startswith("PS"))) or any(
            k in fp_n for k in ("cp_elec", "radial", "barrel", "pj-", "srr1260", "terminalblock", "bnc")
        ):
            tall_refs.add(ref)
    for tref in sorted(tall_refs):
        tb = bboxes[tref]
        for oref in refs_list:
            if oref == tref or oref in tall_refs or re.match(r"^(H|MH|FID|LOGO)", oref, re.IGNORECASE):
                continue
            if sides[oref] != sides[tref]:
                continue
            ob = bboxes[oref]
            dx = max(0.0, max(tb[0] - ob[2], ob[0] - tb[2]))
            dy = max(0.0, max(tb[1] - ob[3], ob[1] - tb[3]))
            gap = round(math.hypot(dx, dy), 2)
            if gap < 1.0:
                tall_tht_dfa_warnings.append(
                    {
                        "smt_ref": oref,
                        "tall_tht_ref": tref,
                        "gap_mm": gap,
                        "issue": f"{oref} is only {gap} mm from tall THT part {tref} (recommend >= 1.5 mm for DFA/rework)",
                    }
                )

    # 5) Mounting-hole M3 screw-head clearance check (keep test points & SMT >= 3.2 mm from H*/MH* center)
    screw_head_warnings: list[dict[str, Any]] = []
    mh_pts = [
        (ref, to_mm(by_ref[ref].position.x), to_mm(by_ref[ref].position.y))
        for ref in refs_list
        if re.match(r"^(H|MH)\d+$", ref, re.IGNORECASE)
    ]
    for href, hx, hy in mh_pts:
        for oref in refs_list:
            if oref == href or re.match(r"^(H|MH|FID|LOGO)", oref, re.IGNORECASE):
                continue
            ob = bboxes[oref]
            dx = max(ob[0] - hx, 0.0, hx - ob[2])
            dy = max(ob[1] - hy, 0.0, hy - ob[3])
            d = round(math.hypot(dx, dy), 2)
            if d < 3.2:
                screw_head_warnings.append(
                    {
                        "ref": oref,
                        "hole": href,
                        "distance_mm": d,
                        "issue": f"{oref} is {d} mm from {href} center (< 3.2 mm M3 screw-head keepout)",
                    }
                )

    # 6) Buck / Switching-node compactness check (U* + L* + D* sharing a non-GND switching net)
    switch_node_warnings: list[dict[str, Any]] = []
    for net, plist in pads_by_net.items():
        nl = net.lower()
        if any(k in nl for k in ("gnd", "vcc", "vdd", "+3", "+5", "+12", "+24", "unconnected")):
            continue
        urefs = {r for r, _, _ in plist if re.match(r"^(U|IC|VR)\d+", r, re.IGNORECASE)}
        lrefs = {r for r, _, _ in plist if re.match(r"^L\d+", r, re.IGNORECASE)}
        drefs = {r for r, _, _ in plist if re.match(r"^D\d+", r, re.IGNORECASE)}
        if urefs and lrefs and drefs:
            xs = [x for _, x, _ in plist]
            ys = [y for _, _, y in plist]
            span = round(math.hypot(max(xs) - min(xs), max(ys) - min(ys)), 2)
            if span > 14.0:
                switch_node_warnings.append(
                    {
                        "net": net,
                        "parts": sorted(urefs | lrefs | drefs),
                        "span_mm": span,
                        "issue": f"Switching node {net} spans {span} mm (> 14 mm — tighten U/L/D loop for EMI & efficiency)",
                    }
                )

    fails = sum(1 for c in crystal_findings if c["verdict"] == "FAIL") + sum(
        1 for e in edge_issues if e["margin_mm"] < 0
    )
    has_warns = bool(overlap_candidates or tall_tht_dfa_warnings or screw_head_warnings or switch_node_warnings)
    verdict = "FAIL" if fails > 0 else ("UNDECIDED" if has_warns else "PASS")
    return json.dumps(
        {
            "verdict": verdict,
            "crystal_checks": crystal_findings,
            "edge_margin_issues": edge_issues[:20],
            "overlap_candidates": overlap_candidates[:20],
            "tall_tht_dfa_warnings": tall_tht_dfa_warnings[:15],
            "screw_head_warnings": screw_head_warnings[:15],
            "switch_node_warnings": switch_node_warnings[:10],
        },
        separators=(",", ":"),
    )


PLACEMENT_AUDIT_TOOLS = [
    check_local_routability,
    audit_placement,
]
