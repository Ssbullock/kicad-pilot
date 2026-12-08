"""DRC/ERC-Aware Design Rules Engine & Post-Edit Delta Verification.

Inspired by Backplane/KiStack's strictest-rule resolution & incremental DRC delta
plus Copperhead/Fang's 3-valued verification verdicts (PASS / FAIL / UNDECIDED).

- Parses live project `.kicad_pro` design rules, netclasses, netclass patterns, and `.kicad_dru` custom rules.
- Feeds real project widths, clearances, via sizes, and diff-pair gaps into routing tools automatically.
- Runs non-destructive live DRC (via temp_board_snapshot — NEVER saves to disk) & schematic ERC,
  computing exact before/after violation deltas so agentic edits respect project rules.
"""

from __future__ import annotations

import fnmatch
import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from tools.ipc_client import KICAD_CLI, connect, fp_by_ref, get_board_file_path, temp_board_snapshot


def _find_project_files(board) -> tuple[Path | None, Path | None, Path | None]:
    """Return (pcb_path, pro_path, dru_path) for the live open board."""
    pcb_path = get_board_file_path(board)
    if pcb_path is None:
        return None, None, None
    pro_path = pcb_path.with_suffix(".kicad_pro")
    dru_path = pcb_path.with_suffix(".kicad_dru")
    return (
        pcb_path,
        pro_path if pro_path.exists() else None,
        dru_path if dru_path.exists() else None,
    )


def _parse_dru_custom_rules(dru_path: Path | None) -> list[dict[str, Any]]:
    if not dru_path or not dru_path.exists():
        return []
    text = dru_path.read_text(encoding="utf-8", errors="replace")
    rules: list[dict[str, Any]] = []
    for m in re.finditer(r'\(rule\s+"([^"]+)"', text):
        start = m.start()
        depth = 0
        end = start
        for i in range(start, len(text)):
            if text[i] == "(":
                depth += 1
            elif text[i] == ")":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        block = text[start:end]
        cond_m = re.search(r'\(condition\s+"([^"]+)"\)', block)
        sev_m = re.search(r"\(severity\s+(\w+)\)", block)
        constraints = re.findall(r"\(constraint\s+([a-zA-Z0-9_]+)\s+([^\)]+)\)", block)
        rules.append(
            {
                "name": m.group(1),
                "severity": sev_m.group(1) if sev_m else "error",
                "condition": cond_m.group(1) if cond_m else "",
                "constraints": [{"type": c[0], "spec": c[1].strip()} for c in constraints],
            }
        )
    return rules


def load_project_rules_dict(board=None) -> dict[str, Any]:
    """Load merged design rules from `.kicad_pro`, `.kicad_dru`, and live board netclasses."""
    if board is None:
        _, board = connect()
    pcb_path, pro_path, dru_path = _find_project_files(board)

    rules: dict[str, Any] = {
        "min_clearance_mm": 0.15,
        "min_track_width_mm": 0.15,
        "min_via_diameter_mm": 0.5,
        "min_via_drill_mm": 0.25,
        "min_via_annular_width_mm": 0.125,
        "min_copper_edge_clearance_mm": 0.3,
        "min_hole_clearance_mm": 0.25,
        "min_hole_to_hole_mm": 0.25,
        "min_silk_clearance_mm": 0.1,
    }
    netclasses: dict[str, dict[str, Any]] = {}
    netclass_patterns: list[dict[str, str]] = []
    netclass_assignments: dict[str, str] = {}

    if pro_path and pro_path.exists():
        try:
            pro = json.loads(pro_path.read_text(encoding="utf-8"))
            br = ((pro.get("board") or {}).get("design_settings") or {}).get("rules") or {}
            key_map = {
                "min_clearance": "min_clearance_mm",
                "min_track_width": "min_track_width_mm",
                "min_via_diameter": "min_via_diameter_mm",
                "min_via_annular_width": "min_via_annular_width_mm",
                "min_copper_edge_clearance": "min_copper_edge_clearance_mm",
                "min_hole_clearance": "min_hole_clearance_mm",
                "min_hole_to_hole": "min_hole_to_hole_mm",
                "min_silk_clearance": "min_silk_clearance_mm",
                "min_through_hole_diameter": "min_via_drill_mm",
            }
            for src_k, dst_k in key_map.items():
                val = br.get(src_k)
                if isinstance(val, (int, float)) and val > 0:
                    rules[dst_k] = round(float(val), 4)

            ns = pro.get("net_settings") or {}
            for cls in ns.get("classes") or []:
                cname = cls.get("name")
                if not cname:
                    continue
                netclasses[cname] = {
                    "clearance_mm": round(float(cls.get("clearance") or rules["min_clearance_mm"]), 4),
                    "track_width_mm": round(float(cls.get("track_width") or rules["min_track_width_mm"]), 4),
                    "via_diameter_mm": round(float(cls.get("via_diameter") or rules["min_via_diameter_mm"]), 4),
                    "via_drill_mm": round(float(cls.get("via_drill") or rules["min_via_drill_mm"]), 4),
                    "diff_pair_width_mm": round(float(cls.get("diff_pair_width") or cls.get("track_width") or 0.2), 4),
                    "diff_pair_gap_mm": round(float(cls.get("diff_pair_gap") or cls.get("clearance") or 0.2), 4),
                }
            for pat in ns.get("netclass_patterns") or []:
                if pat.get("pattern") and pat.get("netclass"):
                    netclass_patterns.append({"pattern": pat["pattern"], "netclass": pat["netclass"]})
            for net_name, cls_list in (ns.get("netclass_assignments") or {}).items():
                if isinstance(cls_list, list) and cls_list:
                    netclass_assignments[net_name] = str(cls_list[0])
                elif isinstance(cls_list, str):
                    netclass_assignments[net_name] = cls_list
        except Exception:
            pass

    if "Default" not in netclasses:
        netclasses["Default"] = {
            "clearance_mm": rules["min_clearance_mm"],
            "track_width_mm": max(rules["min_track_width_mm"], 0.2),
            "via_diameter_mm": max(rules["min_via_diameter_mm"], 0.6),
            "via_drill_mm": max(rules["min_via_drill_mm"], 0.3),
            "diff_pair_width_mm": 0.2,
            "diff_pair_gap_mm": max(rules["min_clearance_mm"], 0.2),
        }

    custom_dru = _parse_dru_custom_rules(dru_path)
    return {
        "board": board.name,
        "project_file": str(pro_path) if pro_path else None,
        "dru_file": str(dru_path) if dru_path else None,
        "rules": rules,
        "netclasses": netclasses,
        "netclass_patterns": netclass_patterns,
        "netclass_assignments": netclass_assignments,
        "custom_dru_rules": custom_dru,
    }


def resolve_net_rule(rules_bundle: dict[str, Any], net_name: str) -> dict[str, float | str]:
    """Resolve the strictest applicable netclass & board-floor rules for `net_name`."""
    rules = rules_bundle["rules"]
    netclasses = rules_bundle["netclasses"]
    assignments = rules_bundle.get("netclass_assignments") or {}
    patterns = rules_bundle.get("netclass_patterns") or []

    matched_cls = assignments.get(net_name)
    if not matched_cls:
        for pat in patterns:
            if fnmatch.fnmatchcase(net_name, pat["pattern"]) or fnmatch.fnmatch(net_name.lower(), pat["pattern"].lower()):
                matched_cls = pat["netclass"]
                break
    cls_name = matched_cls if matched_cls in netclasses else "Default"
    nc = netclasses.get(cls_name) or netclasses["Default"]

    return {
        "netclass": cls_name,
        "clearance_mm": round(max(float(nc["clearance_mm"]), float(rules["min_clearance_mm"])), 4),
        "track_width_mm": round(max(float(nc["track_width_mm"]), float(rules["min_track_width_mm"])), 4),
        "via_diameter_mm": round(max(float(nc["via_diameter_mm"]), float(rules["min_via_diameter_mm"])), 4),
        "via_drill_mm": round(max(float(nc["via_drill_mm"]), float(rules["min_via_drill_mm"])), 4),
        "diff_pair_width_mm": round(max(float(nc["diff_pair_width_mm"]), float(rules["min_track_width_mm"])), 4),
        "diff_pair_gap_mm": round(max(float(nc["diff_pair_gap_mm"]), float(rules["min_clearance_mm"])), 4),
        "edge_clearance_mm": round(float(rules["min_copper_edge_clearance_mm"]), 4),
    }


def snapshot_drc_signatures(board) -> dict[str, Any]:
    """Run non-destructive live DRC and return violation/unconnected signature counts for delta comparison."""
    with temp_board_snapshot(board) as pcb_path:
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
            out_json = Path(tf.name)
        try:
            subprocess.run(
                [KICAD_CLI, "pcb", "drc", "--format", "json", "--severity-all", "-o", str(out_json), str(pcb_path)],
                check=False,
                capture_output=True,
                text=True,
                timeout=60,
            )
            rep = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}
        finally:
            out_json.unlink(missing_ok=True)

    def _sig(v: dict[str, Any]) -> str:
        items_s = "|".join(sorted(str(it.get("description", "")) for it in (v.get("items") or [])))
        return f"{v.get('type','')}::{v.get('severity','')}::{items_s}"

    viol_list = rep.get("violations") or []
    unconn_list = rep.get("unconnected_items") or []
    return {
        "violation_count": len(viol_list),
        "unconnected_count": len(unconn_list),
        "violation_sigs": {_sig(v): v for v in viol_list},
        "unconnected_sigs": {_sig(u): u for u in unconn_list},
    }


def compute_drc_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Compute exact incremental DRC violations & airwires added or resolved by an edit."""
    b_v = before.get("violation_sigs") or {}
    a_v = after.get("violation_sigs") or {}
    b_u = before.get("unconnected_sigs") or {}
    a_u = after.get("unconnected_sigs") or {}

    added_v = [a_v[k] for k in a_v if k not in b_v]
    resolved_v = [b_v[k] for k in b_v if k not in a_v]
    added_u = [a_u[k] for k in a_u if k not in b_u]
    resolved_u = [b_u[k] for k in b_u if k not in a_u]

    def _fmt(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for it in items[:15]:
            out.append(
                {
                    "type": it.get("type", ""),
                    "severity": it.get("severity", ""),
                    "description": it.get("description", ""),
                    "items": [sub.get("description", "") for sub in (it.get("items") or [])[:2]],
                }
            )
        return out

    # Only error-severity DRC violations or new open airwires trigger FAIL
    added_errors = [v for v in added_v if str(v.get("severity", "")).lower() == "error"]
    verdict = "FAIL" if (added_errors or added_u) else "PASS"
    return {
        "verdict": verdict,
        "before_violations": before.get("violation_count", 0),
        "after_violations": after.get("violation_count", 0),
        "added_violation_count": len(added_v),
        "added_error_count": len(added_errors),
        "resolved_violation_count": len(resolved_v),
        "added_unconnected_count": len(added_u),
        "resolved_unconnected_count": len(resolved_u),
        "added_violations": _fmt(added_v),
        "added_unconnected": _fmt(added_u),
    }


def get_project_design_rules(net_names: list[str] | None = None) -> str:
    """Read the project's live `.kicad_pro`, `.kicad_dru`, and netclass design rules (clearances, widths, vias, diff pairs).

    Args:
        net_names: Optional list of net names to resolve exact strictest per-net rules for.
    """
    _, board = connect()
    bundle = load_project_rules_dict(board)
    resolved: dict[str, Any] = {}
    if net_names:
        for n in net_names:
            resolved[n] = resolve_net_rule(bundle, n)
    return json.dumps({**bundle, "resolved_nets": resolved}, indent=2)


def verify_drc_and_erc(
    focus_refs: list[str] | None = None,
    focus_nets: list[str] | None = None,
    include_erc: bool = True,
) -> str:
    """Run non-destructive live PCB DRC + Schematic ERC and return a 3-valued (PASS/FAIL/UNDECIDED) engineering gate report.

    Args:
        focus_refs: Optional footprint/symbol references to filter violations around.
        focus_nets: Optional net names to filter violations around.
        include_erc: If True, also runs `kicad-cli sch erc` on the sibling `.kicad_sch`.
    """
    _, board = connect()
    drc_snap = snapshot_drc_signatures(board)
    f_refs = {r.lower() for r in (focus_refs or [])}
    f_nets = {n.lower() for n in (focus_nets or [])}

    def _matches_focus(entry: dict[str, Any]) -> bool:
        if not f_refs and not f_nets:
            return True
        blob = (str(entry.get("description", "")) + " " + " ".join(
            str(it.get("description", "")) for it in (entry.get("items") or [])
        )).lower()
        return any(r in blob for r in f_refs) or any(n in blob for n in f_nets)

    matched_viols = [v for v in (drc_snap["violation_sigs"] or {}).values() if _matches_focus(v)]
    matched_unconn = [u for u in (drc_snap["unconnected_sigs"] or {}).values() if _matches_focus(u)]
    drc_errors = [v for v in matched_viols if str(v.get("severity", "")).lower() == "error"]

    erc_summary: dict[str, Any] = {"status": "UNDECIDED", "error_count": 0, "warning_count": 0, "violations": []}
    if include_erc:
        pcb_path = get_board_file_path(board)
        sch_path = pcb_path.with_suffix(".kicad_sch") if pcb_path else None
        if sch_path and sch_path.exists():
            with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
                erc_json = Path(tf.name)
            try:
                subprocess.run(
                    [KICAD_CLI, "sch", "erc", "--format", "json", "--severity-all", "-o", str(erc_json), str(sch_path)],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                erep = json.loads(erc_json.read_text(encoding="utf-8")) if erc_json.exists() else {}
            finally:
                erc_json.unlink(missing_ok=True)
            all_erc = []
            for sheet in erep.get("sheets") or []:
                for v in sheet.get("violations") or []:
                    if _matches_focus(v):
                        all_erc.append(v)
            erc_errs = [v for v in all_erc if str(v.get("severity", "")).lower() == "error"]
            erc_warns = [v for v in all_erc if str(v.get("severity", "")).lower() == "warning"]
            erc_summary = {
                "status": "FAIL" if erc_errs else "PASS",
                "schematic": str(sch_path.name),
                "error_count": len(erc_errs),
                "warning_count": len(erc_warns),
                "sample_violations": [
                    {
                        "type": v.get("type", ""),
                        "severity": v.get("severity", ""),
                        "description": v.get("description", ""),
                        "items": [it.get("description", "") for it in (v.get("items") or [])[:2]],
                    }
                    for v in all_erc[:15]
                ],
            }

    drc_status = "FAIL" if (drc_errors or matched_unconn) else "PASS"
    overall = "FAIL" if (drc_status == "FAIL" or erc_summary["status"] == "FAIL") else (
        "UNDECIDED" if (include_erc and erc_summary["status"] == "UNDECIDED") else "PASS"
    )
    return json.dumps(
        {
            "overall_verdict": overall,
            "pcb_drc": {
                "status": drc_status,
                "error_count": len(drc_errors),
                "total_violations_matched": len(matched_viols),
                "unconnected_airwires_matched": len(matched_unconn),
                "sample_violations": [
                    {
                        "type": v.get("type", ""),
                        "severity": v.get("severity", ""),
                        "description": v.get("description", ""),
                        "items": [it.get("description", "") for it in (v.get("items") or [])[:2]],
                    }
                    for v in matched_viols[:15]
                ],
                "sample_unconnected": [
                    {
                        "description": u.get("description", ""),
                        "items": [it.get("description", "") for it in (u.get("items") or [])[:2]],
                    }
                    for u in matched_unconn[:10]
                ],
            },
            "schematic_erc": erc_summary,
        },
        indent=2,
    )


DESIGN_RULES_TOOLS = [
    get_project_design_rules,
    verify_drc_and_erc,
]
