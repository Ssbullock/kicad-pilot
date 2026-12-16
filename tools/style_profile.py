"""Physics Style Profiles & Local Preference Learning for Tab Assist.

Maps veteran-EE physical priorities (Via Aversion, Spacing / 3W, DFM Rework Margin)
into deterministic Rust A* router weights and Pareto placement candidate ordering.
Also tracks local accept/reject choices to gradually promote the user's preferred mode
to Candidate #1 (zero cloud dependency, opt-in local JSON persistence).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

PRESETS: dict[str, dict[str, Any]] = {
    "gnd_pure": {
        "id": "gnd_pure",
        "label": "2L GND-Pure",
        "description": "Preserve unbroken B.Cu ground plane; avoid vias unless essential.",
        "via_aversion": 90,
        "spacing_3w": 45,
        "dfm_margin": 50,
    },
    "balanced": {
        "id": "balanced",
        "label": "Balanced",
        "description": "Clean electrical shortest paths with moderate via penalty.",
        "via_aversion": 50,
        "spacing_3w": 40,
        "dfm_margin": 45,
    },
    "dfm_rework": {
        "id": "dfm_rework",
        "label": "DFM / Hand-Solder",
        "description": "Generous courtyard & iron/probe clearance with aligned orthogonal rows.",
        "via_aversion": 55,
        "spacing_3w": 60,
        "dfm_margin": 90,
    },
    "high_speed_3w": {
        "id": "high_speed_3w",
        "label": "High-Speed / 3W",
        "description": "Extra trace-to-trace spacing for low crosstalk and clean return paths.",
        "via_aversion": 75,
        "spacing_3w": 90,
        "dfm_margin": 55,
    },
}

DEFAULT_PROFILE: dict[str, Any] = {
    "preset": "balanced",
    "via_aversion": 50,
    "spacing_3w": 40,
    "dfm_margin": 45,
    "auto_rank": True,
    "preferences": {
        "placement": {},
        "routing": {},
    },
    "history_count": 0,
}

# Canonical Pareto strategy metadata
PLACEMENT_MODES: tuple[dict[str, str], ...] = (
    {"id": "electrical", "label": "Electrical", "hint": "Tightest pad-to-pad signal & power loop on F.Cu"},
    {"id": "open_edge", "label": "Open Edge", "hint": "Biases passives to an alternate side for bus escape"},
    {"id": "dfm_grid", "label": "DFM Grid", "hint": "Generous rework clearance & aligned 0.5 mm grid rows"},
    {"id": "backside", "label": "Bottom Layer", "hint": "Flips small SMD passives to B.Cu behind anchor pins"},
)

ROUTING_MODES: tuple[dict[str, str], ...] = (
    {"id": "planar", "label": "Planar", "hint": "Strict single-layer F.Cu — zero vias, unbroken ground plane"},
    {"id": "direct", "label": "Direct", "hint": "Multi-layer via jumps for shortest direct paths"},
    {"id": "aggressive", "label": "Aggressive", "hint": "Full A* budget, blocker shove & under-body routing"},
    {"id": "smart", "label": "Smart Route", "hint": "Fast LLM planar breakout + aggressive Rust A* completion"},
)


def _profile_path(data_dir: Path | None = None) -> Path:
    if data_dir is not None:
        return Path(data_dir) / "style_profile.json"
    env_dir = os.environ.get("KICAD_PILOT_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser() / "style_profile.json"
    return Path.home() / ".kicad-pilot" / "style_profile.json"


def _clamp_int(val: Any, lo: int = 0, hi: int = 100, default: int = 50) -> int:
    try:
        return max(lo, min(hi, int(round(float(val)))))
    except (TypeError, ValueError):
        return default


def load_style_profile(data_dir: Path | None = None) -> dict[str, Any]:
    """Load persisted style profile merged safely with defaults."""
    prof = json.loads(json.dumps(DEFAULT_PROFILE))
    path = _profile_path(data_dir)
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                preset = str(raw.get("preset") or prof["preset"]).strip().lower()
                prof["preset"] = preset if preset in PRESETS or preset == "custom" else "balanced"
                prof["via_aversion"] = _clamp_int(raw.get("via_aversion"), default=prof["via_aversion"])
                prof["spacing_3w"] = _clamp_int(raw.get("spacing_3w"), default=prof["spacing_3w"])
                prof["dfm_margin"] = _clamp_int(raw.get("dfm_margin"), default=prof["dfm_margin"])
                prof["auto_rank"] = bool(raw.get("auto_rank", True))
                prof["history_count"] = max(0, int(raw.get("history_count") or 0))
                prefs = raw.get("preferences")
                if isinstance(prefs, dict):
                    for bucket in ("placement", "routing"):
                        b = prefs.get(bucket)
                        if isinstance(b, dict):
                            prof["preferences"][bucket] = {
                                str(k): round(float(v), 3)
                                for k, v in b.items()
                                if isinstance(v, (int, float))
                            }
        except Exception:
            pass
    return prof


def save_style_profile(update: dict[str, Any], data_dir: Path | None = None) -> dict[str, Any]:
    """Update and persist the user's style profile (preset or custom slider values)."""
    prof = load_style_profile(data_dir)
    if update.get("reset_preferences"):
        prof["preferences"] = {"placement": {}, "routing": {}}
        prof["history_count"] = 0

    preset_req = str(update.get("preset") or "").strip().lower()
    if preset_req in PRESETS:
        p = PRESETS[preset_req]
        prof["preset"] = preset_req
        prof["via_aversion"] = int(p["via_aversion"])
        prof["spacing_3w"] = int(p["spacing_3w"])
        prof["dfm_margin"] = int(p["dfm_margin"])

    slider_touched = False
    for key in ("via_aversion", "spacing_3w", "dfm_margin"):
        if key in update and update[key] is not None:
            new_v = _clamp_int(update[key], default=prof[key])
            if new_v != prof[key]:
                prof[key] = new_v
                slider_touched = True
    if slider_touched and preset_req not in PRESETS:
        prof["preset"] = "custom"

    if "auto_rank" in update and update["auto_rank"] is not None:
        prof["auto_rank"] = bool(update["auto_rank"])

    path = _profile_path(data_dir)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        prof["updated_at"] = round(time.time(), 2)
        path.write_text(json.dumps(prof, indent=2), encoding="utf-8")
    except Exception:
        pass
    return prof


def record_candidate_choice(
    kind: str,
    chosen_mode: str,
    rejected_modes: list[str] | None = None,
    *,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """Implicit preference learning: gently bump chosen Pareto mode score and decay skipped modes."""
    bucket = "routing" if kind == "routing" else "placement"
    prof = load_style_profile(data_dir)
    scores: dict[str, float] = dict(prof["preferences"].get(bucket) or {})

    # Exponentially decay existing scores slightly so recent style changes adapt fast
    for k in list(scores.keys()):
        scores[k] = round(scores[k] * 0.95, 3)

    cm = str(chosen_mode or "").strip().lower()
    if cm:
        scores[cm] = round(min(10.0, scores.get(cm, 0.0) + 1.0), 3)
    for rm in rejected_modes or ():
        r = str(rm or "").strip().lower()
        if r and r != cm:
            scores[r] = round(max(-5.0, scores.get(r, 0.0) - 0.35), 3)

    prof["preferences"][bucket] = scores
    prof["history_count"] = int(prof.get("history_count") or 0) + 1

    path = _profile_path(data_dir)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        prof["updated_at"] = round(time.time(), 2)
        path.write_text(json.dumps(prof, indent=2), encoding="utf-8")
    except Exception:
        pass
    return prof


def ordered_placement_modes(profile: dict[str, Any] | None = None) -> list[dict[str, str]]:
    """Return placement Pareto modes ordered by physics profile + learned user preference."""
    prof = profile or load_style_profile()
    base = [dict(m) for m in PLACEMENT_MODES]
    # Physics prior from sliders
    priors = {
        "electrical": 1.0,
        "open_edge": 0.45,
        "dfm_grid": 1.5 if int(prof.get("dfm_margin", 45)) >= 75 else 0.25,
        "backside": 0.10,
    }
    learned = (prof.get("preferences") or {}).get("placement") or {}
    use_learned = bool(prof.get("auto_rank", True))

    def _rank(m: dict[str, str]) -> float:
        mid = m["id"]
        score = priors.get(mid, 0.0)
        if use_learned:
            score += float(learned.get(mid, 0.0)) * 0.65
        return -score

    base.sort(key=_rank)
    return base


def ordered_routing_modes(
    profile: dict[str, Any] | None = None,
    *,
    copper_layers: int = 2,
) -> list[dict[str, str]]:
    """Return routing Pareto modes ordered by layer count + physics profile + learned preference.

    Note: `smart` stays as the final deterministic->LLM candidate slot so instant Rust routes
    always appear immediately on 1st Shift+Tab while Smart Route is 1 tap away (or via Space+Tab).
    """
    prof = profile or load_style_profile()
    via_av = int(prof.get("via_aversion", 50))
    sp_3w = int(prof.get("spacing_3w", 40))

    priors = {
        "planar": 1.4 if (via_av >= 65 or copper_layers <= 2) else 0.5,
        "direct": 1.2 if (via_av < 65 and copper_layers >= 4) else 0.9,
        "aggressive": 0.4,
    }
    learned = (prof.get("preferences") or {}).get("routing") or {}
    use_learned = bool(prof.get("auto_rank", True))

    fast_modes = [dict(m) for m in ROUTING_MODES if m["id"] != "smart"]
    smart_mode = [dict(m) for m in ROUTING_MODES if m["id"] == "smart"]

    def _rank(m: dict[str, str]) -> float:
        mid = m["id"]
        score = priors.get(mid, 0.0)
        if use_learned:
            score += float(learned.get(mid, 0.0)) * 0.65
        return -score

    fast_modes.sort(key=_rank)
    return fast_modes + smart_mode


def routing_params_for_mode(
    mode_id: str,
    profile: dict[str, Any] | None = None,
    *,
    copper_layers: int = 2,
    base_clearance_mm: float = 0.2,
) -> dict[str, Any]:
    """Translate a routing Pareto mode + style sliders into concrete Rust A* parameters."""
    prof = profile or load_style_profile()
    via_av = int(prof.get("via_aversion", 50))
    sp_3w = int(prof.get("spacing_3w", 40))

    if mode_id == "planar":
        return {
            "via_cost": 18000,
            "layers": ["F.Cu"],
            "layer_costs": [1.0, 8.0] if copper_layers <= 2 else None,
            "clearance_mm": round(base_clearance_mm, 3),
            "allow_blocker_shove": False,
            "allow_escalation": False,
            "body_keepouts": True,
            "fast": True,
            "negotiate": True,
        }
    if mode_id in ("direct", "shortest"):
        return {
            "via_cost": 110,
            "layers": None,
            "layer_costs": [1.0, 1.05] if copper_layers <= 2 else None,
            "clearance_mm": round(base_clearance_mm, 3),
            "allow_blocker_shove": False,
            "allow_escalation": True,
            "body_keepouts": True,
            "fast": True,
            "negotiate": True,
        }
    if mode_id == "aggressive":
        return {
            "via_cost": 65,
            "layers": None,
            "layer_costs": [1.0, 1.0] if copper_layers <= 2 else None,
            "clearance_mm": round(max(0.15, min(base_clearance_mm, 0.20)), 3),
            "allow_blocker_shove": True,
            "allow_escalation": True,
            "body_keepouts": False,
            "fast": False,
            "negotiate": True,
        }
    if mode_id == "wide_clear":
        extra = round(0.10 + (sp_3w / 100.0) * 0.14, 3)  # +0.10..0.24 mm
        return {
            "via_cost": int(400 + via_av * 25),
            "layers": None,
            "layer_costs": [1.0, 2.0] if copper_layers <= 2 else None,
            "clearance_mm": round(base_clearance_mm + extra, 3),
            "allow_blocker_shove": False,
            "allow_escalation": False,
            "body_keepouts": True,
            "fast": True,
            "negotiate": True,
        }
    # Default profile-driven weights
    return {
        "via_cost": int(220 + (via_av / 100.0) * 3500),
        "layers": None,
        "layer_costs": ([1.0, round(1.2 + (via_av / 100.0) * 3.5, 2)] if copper_layers <= 2 else None),
        "clearance_mm": round(base_clearance_mm + (0.06 if sp_3w >= 70 else 0.0), 3),
        "allow_blocker_shove": False,
        "allow_escalation": True,
        "body_keepouts": True,
        "fast": True,
        "negotiate": True,
    }


def placement_params_for_mode(
    mode_id: str,
    profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Translate a placement Pareto mode + style sliders into concrete seeding/solver parameters."""
    prof = profile or load_style_profile()
    dfm = int(prof.get("dfm_margin", 45))
    dfm_extra = (dfm - 45) / 100.0 * 0.45  # -0.20 .. +0.25 mm

    if mode_id == "backside":
        return {
            "min_gap_mm": round(max(0.55, 0.70 + max(0.0, dfm_extra)), 2),
            "edge_margin_mm": 0.65,
            "prefer_alternate_side": False,
            "align_grid_mm": 0.25,
            "target_layer": "B.Cu",
        }
    if mode_id == "dfm_grid":
        return {
            "min_gap_mm": round(max(0.85, 1.15 + dfm_extra), 2),
            "edge_margin_mm": 0.9,
            "prefer_alternate_side": False,
            "align_grid_mm": 0.5,
            "target_layer": "F.Cu",
        }
    if mode_id == "open_edge":
        return {
            "min_gap_mm": round(max(0.55, 0.75 + dfm_extra), 2),
            "edge_margin_mm": 0.65,
            "prefer_alternate_side": True,
            "align_grid_mm": 0.25,
            "target_layer": "F.Cu",
        }
    # electrical (default)
    return {
        "min_gap_mm": round(max(0.45, 0.55 + max(0.0, dfm_extra)), 2),
        "edge_margin_mm": 0.55,
        "prefer_alternate_side": False,
        "align_grid_mm": 0.0,
        "target_layer": "F.Cu",
    }


def public_style_payload(data_dir: Path | None = None) -> dict[str, Any]:
    prof = load_style_profile(data_dir)
    return {
        "ok": True,
        "profile": prof,
        "presets": list(PRESETS.values()),
        "placement_order": [m["id"] for m in ordered_placement_modes(prof)],
        "routing_order": [m["id"] for m in ordered_routing_modes(prof)],
    }
