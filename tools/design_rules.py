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
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from tools.ipc_client import KICAD_CLI, connect, fp_by_ref, get_board_file_path, normalize_net_name, temp_board_snapshot

_DRC_MEM_CACHE: dict[str, dict[str, Any]] = {}
_DRC_CACHE_DIR = Path(tempfile.gettempdir()) / "kicad_pilot_drc_cache"


def auto_drc_mode() -> str:
    """Return configured automatic DRC mode from KICAD_PILOT_AUTO_DRC: 'off', 'always', or 'auto' (default)."""
    raw = os.environ.get("KICAD_PILOT_AUTO_DRC", "auto").strip().lower()
    if raw in ("0", "false", "no", "off", "disable", "disabled"):
        return "off"
    if raw in ("1", "true", "yes", "on", "always"):
        return "always"
    return "auto"


def auto_drc_enabled() -> bool:
    """Return False when the user opted out of automatic post-edit DRC via KICAD_PILOT_AUTO_DRC=0."""
    return auto_drc_mode() != "off"


def run_drc_cached(pcb_path: Path, timeout: int = 60) -> dict[str, Any]:
    """Run `kicad-cli pcb drc --format json --severity-all` with a deterministic SHA-256 content cache.

    Keyed by the exact bytes of `.kicad_pcb` + sibling `.kicad_pro` + `.kicad_dru` + `KICAD_CLI` path,
    so any 1-byte board or rule change misses cleanly while identical-board queries across tools
    (`run_live_drc`, `get_unrouted_nets`, `render_board_view`, `replicate_channel`, `autoroute_nets`)
    return in ~3 ms instead of spawning redundant 1.9 s `kicad-cli` subprocesses.
    """
    h = hashlib.sha256()
    h.update(str(KICAD_CLI).encode("utf-8", errors="ignore"))
    h.update(b"\x00pcb\x00")
    try:
        h.update(pcb_path.read_bytes())
    except OSError:
        return {}
    for ext in (".kicad_pro", ".kicad_dru"):
        sib = pcb_path.with_suffix(ext)
        h.update(f"\x00{ext}\x00".encode("ascii"))
        if sib.exists():
            try:
                h.update(sib.read_bytes())
            except OSError:
                pass
    key = h.hexdigest()[:32]

    cached = _DRC_MEM_CACHE.get(key)
    if cached is not None:
        return cached

    cache_file = _DRC_CACHE_DIR / f"{key}.json"
    if cache_file.exists():
        try:
            rep = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(rep, dict):
                if len(_DRC_MEM_CACHE) >= 16:
                    _DRC_MEM_CACHE.pop(next(iter(_DRC_MEM_CACHE)))
                _DRC_MEM_CACHE[key] = rep
                return rep
        except Exception:
            pass

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        out_json = Path(tf.name)
    try:
        subprocess.run(
            [KICAD_CLI, "pcb", "drc", "--format", "json", "--severity-all", "-o", str(out_json), str(pcb_path)],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        rep = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}
    except Exception:
        rep = {}
    finally:
        out_json.unlink(missing_ok=True)

    if isinstance(rep, dict) and rep:
        if len(_DRC_MEM_CACHE) >= 16:
            _DRC_MEM_CACHE.pop(next(iter(_DRC_MEM_CACHE)))
        _DRC_MEM_CACHE[key] = rep
        try:
            _DRC_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            tmp_c = _DRC_CACHE_DIR / f".tmp_{os.getpid()}_{key}.json"
            tmp_c.write_text(json.dumps(rep), encoding="utf-8")
            os.replace(tmp_c, cache_file)
            # Prune cache directory softly if it grows large
            entries = sorted(_DRC_CACHE_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime)
            if len(entries) > 64:
                for old in entries[: len(entries) - 48]:
                    old.unlink(missing_ok=True)
        except Exception:
            pass
    return rep if isinstance(rep, dict) else {}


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
    for m in re.finditer(r'\(rule\s+(?:"([^"]+)"|([^\s()"]+))', text):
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
                "name": m.group(1) or m.group(2),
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
            min_clr_set = isinstance(br.get("min_clearance"), (int, float)) and br["min_clearance"] > 0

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
            # KiCad usually stores min_clearance as 0: the Default net class clearance is the real floor
            dflt_clr = next((c.get("clearance") for c in ns.get("classes") or [] if c.get("name") == "Default"), None)
            if not min_clr_set and isinstance(dflt_clr, (int, float)) and dflt_clr > 0:
                rules["min_clearance_mm"] = round(float(dflt_clr), 4)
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
        "clearance_rules": _dru_clearance_rules(custom_dru),
    }


_NC_TERM_RE = re.compile(r"^([AB])\.NetClass\s*==\s*'([^']+)'$")


def _dru_clearance_rules(custom_dru: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Split `.kicad_dru` clearance rules into ones we enforce (NetClass equality conditions) and ones we don't."""
    enforced: list[dict[str, Any]] = []
    not_enforced: list[dict[str, Any]] = []
    for r in custom_dru:
        mins = []
        for c in r.get("constraints") or []:
            m = re.search(r"min\s+([\d.]+)\s*(mm|mils?)?", c["spec"]) if c["type"] == "clearance" else None
            if m:
                mins.append(float(m.group(1)) * (0.0254 if (m.group(2) or "mm").startswith("mil") else 1.0))
        if not mins:
            continue
        cond = (r.get("condition") or "").strip()
        terms = [_NC_TERM_RE.match(t.strip()) for t in cond.split("&&")] if cond else []
        sides = {t.group(1): t.group(2) for t in terms if t}
        if cond and (not all(terms) or len(sides) != len(terms)):
            not_enforced.append({"name": r["name"], "condition": cond, "min_mm": max(mins)})
            continue
        # KiCad evaluates two-item conditions in both orders, so A/B are interchangeable here
        enforced.append({"name": r["name"], "a": sides.get("A") or sides.get("B"), "b": sides.get("B") if "A" in sides else None, "min_mm": round(max(mins), 4)})
    return {"enforced": enforced, "not_enforced": not_enforced}


def net_pair_clearance_mm(rules_bundle: dict[str, Any], net_a: str, net_b: str) -> float:
    """Required copper clearance between `net_a` and `net_b`: board floor, both net classes, enforced `.kicad_dru` rules."""
    ra, rb = resolve_net_rule(rules_bundle, net_a), resolve_net_rule(rules_bundle, net_b)
    ca, cb = ra["netclass"], rb["netclass"]
    clr = max(float(ra["clearance_mm"]), float(rb["clearance_mm"]))
    for rule in (rules_bundle.get("clearance_rules") or {}).get("enforced") or []:
        a, b = rule["a"], rule["b"]
        if a is None or (a == ca and b in (None, cb)) or (a == cb and b in (None, ca)):
            clr = max(clr, float(rule["min_mm"]))
    return round(clr, 4)


def resolve_net_rule(rules_bundle: dict[str, Any], net_name: str) -> dict[str, float | str]:
    """Resolve the strictest applicable netclass & board-floor rules for `net_name`."""
    rules = rules_bundle["rules"]
    netclasses = rules_bundle["netclasses"]
    assignments = rules_bundle.get("netclass_assignments") or {}
    patterns = rules_bundle.get("netclass_patterns") or []

    matched_cls = assignments.get(net_name) or next(
        (c for n, c in assignments.items() if normalize_net_name(n) == normalize_net_name(net_name)), None
    )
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
    """Run non-destructive live DRC and return coordinate-keyed violation/unconnected multiset counts for delta comparison."""
    from collections import Counter

    with temp_board_snapshot(board) as pcb_path:
        rep = run_drc_cached(pcb_path)

    # Vector-font silk/text witness coords jitter by ~0.01 mm across kicad-cli snapshots; omit coords for those warning types
    _JITTER_WARN_TYPES = {
        "silk_overlap",
        "silk_over_copper",
        "silk_edge_clearance",
        "text_thickness",
        "text_height",
    }

    def _sig(v: dict[str, Any]) -> str:
        vt = str(v.get("type", ""))
        sev = str(v.get("severity", ""))
        use_coords = not (sev.lower() == "warning" and vt in _JITTER_WARN_TYPES)
        parts = []
        for it in v.get("items") or []:
            desc = str(it.get("description", ""))
            pos = it.get("pos") or {}
            if use_coords and "x" in pos and "y" in pos:
                coord = f"@{round(float(pos['x']), 2)},{round(float(pos['y']), 2)}"
            else:
                coord = ""
            parts.append(f"{desc}{coord}")
        items_s = "|".join(sorted(parts))
        return f"{vt}::{sev}::{items_s}"

    viol_list = rep.get("violations") or []
    unconn_list = rep.get("unconnected_items") or []
    error_count = sum(1 for v in viol_list if str(v.get("severity", "")).lower() == "error")
    warning_count = sum(1 for v in viol_list if str(v.get("severity", "")).lower() == "warning")

    v_counts: Counter[str] = Counter()
    v_samples: dict[str, dict[str, Any]] = {}
    for v in viol_list:
        k = _sig(v)
        v_counts[k] += 1
        v_samples.setdefault(k, v)

    u_counts: Counter[str] = Counter()
    u_samples: dict[str, dict[str, Any]] = {}
    unconn_nets: set[str] = set()
    for u in unconn_list:
        k = _sig(u)
        u_counts[k] += 1
        u_samples.setdefault(k, u)
        for sub in u.get("items") or []:
            sd = str(sub.get("description", ""))
            if "[" in sd and "]" in sd:
                unconn_nets.add(sd.split("[")[-1].split("]")[0].strip())

    return {
        "violation_count": len(viol_list),
        "error_count": error_count,
        "warning_count": warning_count,
        "unconnected_count": len(unconn_list),
        "unconnected_nets": sorted(unconn_nets),
        "violation_counts": dict(v_counts),
        "unconnected_counts": dict(u_counts),
        "violation_sigs": v_samples,
        "unconnected_sigs": u_samples,
    }


def _extract_pos_mm(entry: dict[str, Any]) -> list[float] | None:
    """Extract witness [x_mm, y_mm] coordinate from a KiCad DRC/ERC entry (preferring non-Zone items)."""
    items = entry.get("items") or []
    ordered = sorted(
        items,
        key=lambda it: 1 if str(it.get("description", "")).startswith("Zone ") else 0,
    )
    for it in ordered:
        pos = it.get("pos")
        if isinstance(pos, dict) and "x" in pos and "y" in pos:
            return [round(float(pos["x"]), 3), round(float(pos["y"]), 3)]
    pos = entry.get("pos")
    if isinstance(pos, dict) and "x" in pos and "y" in pos:
        return [round(float(pos["x"]), 3), round(float(pos["y"]), 3)]
    return None


def _short_drc_item_text(desc: str, limit: int = 56) -> str:
    d = str(desc or "").strip()
    m = re.match(r"Pad\s+(\S+)\s+\[([^\]]*)\]\s+of\s+(\S+)", d)
    if m:
        return f"{m.group(3)}.{m.group(1)} [{m.group(2)}]"
    d = re.sub(r"\s+", " ", d)
    return d if len(d) <= limit else d[: limit - 1] + "\u2026"


def _compact_entry_desc(entry: dict[str, Any]) -> str:
    items = [_short_drc_item_text(it.get("description", ""), 48) for it in (entry.get("items") or [])[:2] if it.get("description")]
    if items:
        return " | ".join(items)
    return _short_drc_item_text(entry.get("description", ""), 80)


def compute_drc_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Compute exact incremental DRC violations & airwires added or resolved by an edit (coordinate + multiplicity aware)."""
    b_vc = before.get("violation_counts") or {k: 1 for k in (before.get("violation_sigs") or {})}
    a_vc = after.get("violation_counts") or {k: 1 for k in (after.get("violation_sigs") or {})}
    b_uc = before.get("unconnected_counts") or {k: 1 for k in (before.get("unconnected_sigs") or {})}
    a_uc = after.get("unconnected_counts") or {k: 1 for k in (after.get("unconnected_sigs") or {})}
    b_v = before.get("violation_sigs") or {}
    a_v = after.get("violation_sigs") or {}
    b_u = before.get("unconnected_sigs") or {}
    a_u = after.get("unconnected_sigs") or {}

    added_v: list[dict[str, Any]] = []
    for k, cnt in a_vc.items():
        diff = cnt - int(b_vc.get(k, 0))
        if diff > 0 and k in a_v:
            added_v.extend([a_v[k]] * diff)
    resolved_v_cnt = 0
    for k, cnt in b_vc.items():
        diff = cnt - int(a_vc.get(k, 0))
        if diff > 0:
            resolved_v_cnt += diff

    added_u: list[dict[str, Any]] = []
    for k, cnt in a_uc.items():
        diff = cnt - int(b_uc.get(k, 0))
        if diff > 0 and k in a_u:
            added_u.extend([a_u[k]] * diff)
    resolved_u_cnt = 0
    for k, cnt in b_uc.items():
        diff = cnt - int(a_uc.get(k, 0))
        if diff > 0:
            resolved_u_cnt += diff

    # Sort errors first so actionable regressions are never hidden behind warnings
    added_v.sort(key=lambda v: (0 if str(v.get("severity", "")).lower() == "error" else 1, v.get("type", "")))

    def _fmt(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        grouped: dict[tuple[str, str, tuple[str, ...]], dict[str, Any]] = {}
        order: list[tuple[str, str, tuple[str, ...]]] = []
        for it in items:
            sub_descs = tuple(sub.get("description", "") for sub in (it.get("items") or [])[:2])
            gk = (str(it.get("type", "")), str(it.get("severity", "")), sub_descs)
            if gk not in grouped:
                order.append(gk)
                grouped[gk] = {
                    "type": gk[0],
                    "severity": gk[1],
                    "pos_mm": _extract_pos_mm(it),
                    "description": it.get("description", ""),
                    "items": list(sub_descs),
                    "count": 1,
                }
            else:
                grouped[gk]["count"] += 1
        return [grouped[k] for k in order[:8]]

    added_errors = [v for v in added_v if str(v.get("severity", "")).lower() == "error"]
    added_warnings = [v for v in added_v if str(v.get("severity", "")).lower() == "warning"]
    net_new_unconnected = int(after.get("unconnected_count", 0)) > int(before.get("unconnected_count", 0))
    verdict = "FAIL" if (added_errors or (added_u and net_new_unconnected)) else "PASS"
    return {
        "verdict": verdict,
        "before_violations": before.get("violation_count", 0),
        "after_violations": after.get("violation_count", 0),
        "before_errors": before.get("error_count", 0),
        "after_errors": after.get("error_count", 0),
        "before_warnings": before.get("warning_count", 0),
        "after_warnings": after.get("warning_count", 0),
        "added_violation_count": len(added_v),
        "added_error_count": len(added_errors),
        "added_warning_count": len(added_warnings),
        "resolved_violation_count": resolved_v_cnt,
        "added_unconnected_count": len(added_u),
        "resolved_unconnected_count": resolved_u_cnt,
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
    return json.dumps({**bundle, "resolved_nets": resolved}, separators=(",", ":"))


def verify_drc_and_erc(
    focus_refs: list[str] | None = None,
    focus_nets: list[str] | None = None,
    include_erc: bool = True,
    compact: bool = True,
) -> str:
    """Run non-destructive live PCB DRC + Schematic ERC and return a 3-valued (PASS/FAIL/UNDECIDED) engineering gate report.

    Args:
        focus_refs: Optional footprint/symbol references to filter violations around.
        focus_nets: Optional net names to filter violations around.
        include_erc: If True, also runs `kicad-cli sch erc` on the sibling `.kicad_sch`.
        compact: If True (default), emit compact structured items (`type`, `severity`, `pos_mm`, `desc`).
    """
    _, board = connect()
    drc_snap = snapshot_drc_signatures(board)
    f_refs = [r.strip().lower() for r in (focus_refs or []) if r and r.strip()]
    f_nets = [n.strip().lower() for n in (focus_nets or []) if n and n.strip()]
    f_ref_pats = [re.compile(rf"(?<![a-z0-9_]){re.escape(r)}(?![a-z0-9_])") for r in f_refs]
    f_net_norms = {n.replace("{slash}", "/") for n in f_nets}

    def _matches_focus(entry: dict[str, Any]) -> bool:
        if not f_ref_pats and not f_net_norms:
            return True
        blob = (str(entry.get("description", "")) + " " + " ".join(
            str(it.get("description", "")) for it in (entry.get("items") or [])
        )).lower()
        blob_norm = blob.replace("{slash}", "/")
        if any(p.search(blob) for p in f_ref_pats):
            return True
        if any(f"[{n}]" in blob_norm or n in blob_norm for n in f_net_norms):
            return True
        return False

    matched_viols = [v for v in (drc_snap["violation_sigs"] or {}).values() if _matches_focus(v)]
    matched_viols.sort(key=lambda v: (0 if str(v.get("severity", "")).lower() == "error" else 1, v.get("type", "")))
    matched_unconn = [u for u in (drc_snap["unconnected_sigs"] or {}).values() if _matches_focus(u)]
    drc_errors = [v for v in matched_viols if str(v.get("severity", "")).lower() == "error"]

    def _fmt_viol(v: dict[str, Any]) -> dict[str, Any]:
        pos_mm = _extract_pos_mm(v)
        if compact:
            return {
                "type": v.get("type", ""),
                "severity": v.get("severity", ""),
                "pos_mm": pos_mm,
                "desc": _compact_entry_desc(v),
            }
        return {
            "type": v.get("type", ""),
            "severity": v.get("severity", ""),
            "pos_mm": pos_mm,
            "description": v.get("description", ""),
            "items": [it.get("description", "") for it in (v.get("items") or [])[:2]],
        }

    def _fmt_unconn(u: dict[str, Any]) -> dict[str, Any]:
        pos_mm = _extract_pos_mm(u)
        if compact:
            return {
                "type": u.get("type", "unconnected_items") or "unconnected_items",
                "severity": u.get("severity", "error") or "error",
                "pos_mm": pos_mm,
                "desc": _compact_entry_desc(u),
            }
        return {
            "pos_mm": pos_mm,
            "description": u.get("description", ""),
            "items": [it.get("description", "") for it in (u.get("items") or [])[:2]],
        }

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
                "sample_violations": [_fmt_viol(v) for v in all_erc[:15]],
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
                "sample_violations": [_fmt_viol(v) for v in matched_viols[:15]],
                "sample_unconnected": [_fmt_unconn(u) for u in matched_unconn[:10]],
            },
            "schematic_erc": erc_summary,
        },
        separators=(",", ":"),
    )


DESIGN_RULES_TOOLS = [
    get_project_design_rules,
    verify_drc_and_erc,
]
