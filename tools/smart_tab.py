"""Smart Tab — Single-shot fast LLM cluster placement with deterministic collision verification.

Triggered on demand via `POST /tab/smart` (Alt+Tab or the `⚡ Smart` button on the Tab Assist bar).
Makes ONE compact (~700-token) structured-JSON call to the fastest configured BYOK model
(Gemini Flash / Claude Haiku / GPT-4o-mini / configured model), validates every proposed pose
against Edge.Cuts, keepouts, and footprint courtyards (nudging any minor overlap with the
deterministic geometry engine), and stages the result directly into Stage-1 Preview
(real highlighted footprints in KiCad, reversible via Esc, confirmed via Tab -> Place -> Route).

When no BYOK API key is configured, gracefully falls back to the upgraded deterministic
chain & power-loop placement engine so Smart Tab never errors out.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from tools import ghost_tab
from tools.ipc_client import connect

_FAST_MODEL_BY_PROVIDER: dict[str, str] = {
    "gemini": "gemini-2.5-flash",
    "anthropic": "claude-haiku-4-5-20251001",
    "openai": "gpt-4o-mini",
}

_SMART_SYSTEM_PROMPT = (
    "You are an expert PCB layout engineer. Given one anchor footprint, nearby fixed obstacles, "
    "board bounds (Edge.Cuts), and a small list of unplaced/support parts, return optimal collision-free "
    "placements in strict signal/power flow order.\n"
    "Rules:\n"
    "1. Respect electrical signal flow (e.g. power jack -> fuse -> reverse-polarity diode -> TVS -> bulk cap; "
    "buck IC -> SW catch diode & inductor -> output caps; USB connector -> ESD -> series resistors).\n"
    "2. Keep each part on the SAME side of the anchor as its matching pin; NEVER place a part across an IC's "
    "body or thermal tab from its pin.\n"
    "3. Rotate every 2/3-pin part (0, 90, 180, or 270 deg) so its connecting pad directly faces the mating pin "
    "with shortest, non-crossing ratsnest.\n"
    "4. Keep all part bounding boxes strictly inside Edge.Cuts (>= 0.8 mm margin) and clear of all obstacles "
    "and each other (>= 0.5 mm gap).\n"
    "5. Output ONLY valid JSON: {\"moves\":[{\"ref\":\"...\",\"x_mm\":0.0,\"y_mm\":0.0,\"rotation_deg\":0}]}."
)


def _extract_json_object(text: str) -> dict[str, Any] | None:
    s = (text or "").strip()
    if not s:
        return None
    # Strip markdown code fences if present
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.S)
    if m:
        s = m.group(1)
    else:
        start = s.find("{")
        end = s.rfind("}")
        if start >= 0 and end > start:
            s = s[start : end + 1]
    try:
        parsed = json.loads(s)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _call_fast_llm_json(prompt: str, data_dir: Path | None = None, timeout: float = 8.0) -> tuple[dict[str, Any] | None, str]:
    """Single-shot fast LLM call using the user's configured BYOK provider (zero tool loop)."""
    try:
        import agent_runner

        dd = data_dir or Path(os.environ.get("KICAD_PILOT_DATA_DIR") or Path(__file__).resolve().parent.parent)
        cfg = agent_runner.load_provider_config(dd)
    except Exception:
        return None, "no_config"

    provider = str(cfg.get("provider") or "").strip().lower()
    api_key = str(cfg.get("api_key") or "").strip()
    if not provider or not api_key:
        # Also check standard env vars for zero-friction fast calls
        for env_k, prov in (
            ("GEMINI_API_KEY", "gemini"),
            ("ANTHROPIC_API_KEY", "anthropic"),
            ("OPENAI_API_KEY", "openai"),
            ("OPENROUTER_API_KEY", "openrouter"),
        ):
            val = os.environ.get(env_k, "").strip()
            if val:
                provider = prov
                api_key = val
                break
    if not provider or not api_key:
        return None, "no_api_key"

    model = _FAST_MODEL_BY_PROVIDER.get(provider) or str(cfg.get("model") or "").strip()
    base_url = str(cfg.get("base_url") or "").strip().rstrip("/")
    if provider == "openrouter" and not model:
        model = "google/gemini-2.5-flash"

    try:
        if provider == "gemini":
            url = (
                f"{base_url or 'https://generativelanguage.googleapis.com'}/v1beta/models/"
                f"{model}:generateContent?key={api_key}"
            )
            payload = {
                "systemInstruction": {"parts": [{"text": _SMART_SYSTEM_PROMPT}]},
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": 0.1,
                    "maxOutputTokens": 1024,
                    "responseMimeType": "application/json",
                },
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            parts = (((data.get("candidates") or [{}])[0].get("content") or {}).get("parts") or [])
            txt = "".join(str(p.get("text") or "") for p in parts)
            return _extract_json_object(txt), f"gemini:{model}"

        if provider == "anthropic":
            url = f"{base_url or 'https://api.anthropic.com'}/v1/messages"
            payload = {
                "model": model,
                "max_tokens": 1024,
                "temperature": 0.1,
                "system": _SMART_SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": prompt}],
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            txt = "".join(str(b.get("text") or "") for b in (data.get("content") or []) if b.get("type") == "text")
            return _extract_json_object(txt), f"anthropic:{model}"

        # OpenAI / OpenRouter / compatible
        if provider == "openrouter":
            url = f"{base_url or 'https://openrouter.ai/api/v1'}/chat/completions"
        else:
            url = f"{base_url or 'https://api.openai.com/v1'}/chat/completions"
        payload = {
            "model": model,
            "temperature": 0.1,
            "max_tokens": 1024,
            "messages": [
                {"role": "system", "content": _SMART_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        txt = str((((data.get("choices") or [{}])[0].get("message") or {}).get("content")) or "")
        return _extract_json_object(txt), f"{provider}:{model}"
    except Exception as exc:
        return None, f"llm_error:{exc}"


def _pick_fast_agy_model(data_dir: Path | None = None) -> str:
    """Pick the fastest available Antigravity model (low-effort Flash / Carbon / Hydrogen) from cache."""
    candidates_files = []
    if data_dir is not None:
        candidates_files.append(Path(data_dir) / ".models_cache.json")
    candidates_files.append(Path(__file__).resolve().parent.parent / ".models_cache.json")
    for cf in candidates_files:
        if not cf.is_file():
            continue
        try:
            cache = json.loads(cf.read_text(encoding="utf-8"))
            agy_models = cache.get("agy") if isinstance(cache, dict) else None
            if not isinstance(agy_models, list):
                continue
            # Prefer fast flash/carbon/hydrogen/mini models with 'low' effort
            for kw in ("flash", "carbon", "hydrogen", "mini", "haiku"):
                for m in agy_models:
                    mid = str(m.get("id") or "")
                    lbl = str(m.get("label") or "")
                    effs = m.get("efforts") or []
                    if kw in mid.lower() or kw in lbl.lower():
                        if "low" in effs:
                            return f"{mid}-low"
                        return mid
            if agy_models:
                m0 = agy_models[0]
                mid0 = str(m0.get("id") or "")
                effs0 = m0.get("efforts") or []
                if mid0:
                    return f"{mid0}-low" if "low" in effs0 else mid0
        except Exception:
            continue
    return "Gemini 4 Carbon (Low)"


def _call_fast_cli_json(
    prompt: str,
    preferred_provider: str | None = None,
    data_dir: Path | None = None,
    timeout: float = 14.0,
) -> tuple[dict[str, Any] | None, str]:
    """Single-shot fast no-tool CLI fallback across Claude Code (Haiku), Antigravity (Gemini), and Codex (Mini)."""
    pref = (preferred_provider or "").strip().lower()
    if pref.startswith("claude"):
        order = ("claude", "agy", "codex")
    elif pref.startswith("codex"):
        order = ("codex", "claude", "agy")
    else:
        order = ("agy", "claude", "codex")

    combined = f"{_SMART_SYSTEM_PROMPT}\n\n{prompt}"
    env = os.environ.copy()
    kwargs: dict[str, Any] = {}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    last_reason = "no_cli"
    for prov in order:
        if prov == "claude":
            bin_path = shutil.which("claude")
            if not bin_path:
                continue
            cmd = [
                bin_path,
                "-p",
                "--output-format",
                "text",
                "--model",
                "haiku",
                "--tools",
                "",
                "--no-session-persistence",
                "--strict-mcp-config",
                "--mcp-config",
                '{"mcpServers":{}}',
                "--append-system-prompt",
                _SMART_SYSTEM_PROMPT,
                "--",
                prompt,
            ]
            label = "cli:claude-haiku"
        elif prov == "codex":
            bin_path = shutil.which("codex")
            if not bin_path:
                continue
            cmd = [
                bin_path,
                "exec",
                "--skip-git-repo-check",
                "--ephemeral",
                "-m",
                "gpt-5.1-codex-mini",
                "-c",
                "mcp_servers={}",
                combined,
            ]
            label = "cli:codex-mini"
        else:
            bin_path = shutil.which("agy")
            if not bin_path:
                continue
            agy_model = _pick_fast_agy_model(data_dir)
            cmd = [
                bin_path,
                "--model",
                agy_model,
                "--output-format",
                "text",
                "--disable-slash-commands",
                "-p",
                combined,
            ]
            label = f"cli:agy:{agy_model}"

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                stdin=subprocess.DEVNULL,
                env=env,
                **kwargs,
            )
            if proc.returncode == 0 and proc.stdout:
                parsed = _extract_json_object(proc.stdout)
                if parsed and isinstance(parsed.get("moves"), list):
                    return parsed, label
            last_reason = f"{label}:rc={proc.returncode}"
        except Exception as exc:
            last_reason = f"{label}:{exc}"
            continue

    return None, last_reason


def _build_compact_cluster_prompt(
    snap: dict[str, Any],
    anchor_ref: str,
    part_refs: list[str],
    seed_moves: list[dict[str, Any]],
) -> str:
    fp_meta = snap["fp_meta"]
    anchor = fp_meta[anchor_ref]
    ax, ay = anchor["x_mm"], anchor["y_mm"]
    board_bbox = snap["board_bbox"]

    nearby_obstacles = []
    skip_refs = {anchor_ref, *part_refs}
    for ref, m in fp_meta.items():
        if ref in skip_refs or m["is_offboard"]:
            continue
        if math.hypot(m["x_mm"] - ax, m["y_mm"] - ay) <= 32.0:
            b = m["bbox"]
            nearby_obstacles.append(
                {
                    "ref": ref,
                    "bbox": [round(b[0], 1), round(b[1], 1), round(b[2], 1), round(b[3], 1)],
                }
            )

    parts_desc = []
    seed_by_ref = {m["ref"]: m for m in seed_moves}
    for ref in part_refs:
        pm = fp_meta[ref]
        pads_rel = [
            {
                "pad": p["num"],
                "dx": round(p["x_mm"] - pm["x_mm"], 2),
                "dy": round(p["y_mm"] - pm["y_mm"], 2),
                "net": p["net"],
            }
            for p in pm["pads"]
            if p["net"]
        ]
        parts_desc.append(
            {
                "ref": ref,
                "val": pm["value"],
                "w": round(pm["bbox_w"], 2),
                "h": round(pm["bbox_h"], 2),
                "cur_rot": round(pm["rotation_deg"], 1),
                "pads_local_mm": pads_rel,
                "seed_hint": (
                    {
                        "x": round(seed_by_ref[ref]["x_mm"], 2),
                        "y": round(seed_by_ref[ref]["y_mm"], 2),
                        "rot": round(seed_by_ref[ref]["rotation_deg"], 1),
                    }
                    if ref in seed_by_ref
                    else None
                ),
            }
        )

    ctx = {
        "board_bbox_mm": [round(v, 1) for v in board_bbox] if board_bbox else None,
        "anchor": {
            "ref": anchor_ref,
            "val": anchor["value"],
            "x": round(ax, 2),
            "y": round(ay, 2),
            "bbox": [round(v, 1) for v in anchor["bbox"]],
            "pads": [
                {"pad": p["num"], "x": round(p["x_mm"], 2), "y": round(p["y_mm"], 2), "net": p["net"]}
                for p in anchor["pads"]
                if p["net"]
            ],
        },
        "parts_to_place": parts_desc,
        "nearby_fixed_obstacles": nearby_obstacles[:24],
    }
    return "Place `parts_to_place` around `anchor` cleanly:\n" + json.dumps(ctx, separators=(",", ":"))


def _best_noncrossing_rotation(
    pm: dict[str, Any],
    x_mm: float,
    y_mm: float,
    preferred_rot: float,
    placed_pads_by_net: dict[str, list[tuple[float, float]]],
    board_bbox: tuple[float, float, float, float] | None,
    obstacles: list[tuple[float, float, float, float, set[str]]],
    keepouts: list[dict[str, Any]],
    min_gap_mm: float = 0.50,
    edge_margin_mm: float = 0.5,
) -> tuple[float, tuple[float, float, float, float], list[dict[str, Any]]] | None:
    """Evaluate orthogonal rotations `(0, 90, 180, 270)` at `(x_mm, y_mm)` and pick the
    collision-free rotation with minimum ratnest crossings and shortest pad-to-pad wirelength."""
    orig_pos = (pm["x_mm"], pm["y_mm"])
    orig_rot = pm["rotation_deg"]
    orig_bb = pm["bbox"]
    sides = pm["sides"]
    pref = round((preferred_rot % 360.0) / 90.0) * 90.0 % 360.0

    best: tuple[float, float, tuple[float, float, float, float], list[dict[str, Any]]] | None = None
    for rot in (0.0, 90.0, 180.0, 270.0):
        cbb = ghost_tab._transform_bbox(orig_bb, orig_pos, orig_rot, (x_mm, y_mm), rot)
        if not ghost_tab._pose_is_clear(
            cbb,
            sides,
            board_bbox,
            obstacles,
            keepouts,
            min_gap_mm=min_gap_mm,
            edge_margin_mm=edge_margin_mm,
        ):
            continue
        cpads = ghost_tab._transform_pads(pm["pads"], orig_pos, orig_rot, (x_mm, y_mm), rot)
        segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
        wl = 0.0
        for p in cpads:
            net = p["net"]
            if not net or ghost_tab._is_unconnected_net(net) or ghost_tab.is_gnd_net(net):
                continue
            targets = placed_pads_by_net.get(net)
            if not targets:
                continue
            tx, ty = min(targets, key=lambda t: math.hypot(t[0] - p["x_mm"], t[1] - p["y_mm"]))
            wl += math.hypot(tx - p["x_mm"], ty - p["y_mm"])
            segs.append(((p["x_mm"], p["y_mm"]), (tx, ty)))
        crossings = 0
        for i in range(len(segs)):
            for j in range(i + 1, len(segs)):
                if ghost_tab._segments_cross(segs[i][0], segs[i][1], segs[j][0], segs[j][1]):
                    crossings += 1
        # Keep LLM's preferred rotation only when wirelength/crossings are essentially tied
        tie = 0.0 if abs(rot - pref) < 1.0 else 0.08
        score = crossings * 30.0 + wl + tie
        if best is None or score < best[0]:
            best = (score, rot, cbb, cpads)

    if best is None:
        return None
    return best[1], best[2], best[3]


def _reseed_colliding_part(
    pm: dict[str, Any],
    anchor_meta: dict[str, Any],
    placed_meta_by_ref: dict[str, dict[str, Any]],
    board_bbox: tuple[float, float, float, float] | None,
    obstacles: list[tuple[float, float, float, float, set[str]]],
    keepouts: list[dict[str, Any]],
) -> tuple[float, float, float, tuple[float, float, float, float], list[dict[str, Any]]] | None:
    """When both an LLM pose and the original seed collide with newly placed cluster parts,
    re-seed `pm` cleanly around the closest already-placed shared-net neighbor (or anchor)."""
    part_nets = [n for n in pm["nets"] if not ghost_tab._is_unconnected_net(n) and not ghost_tab.is_gnd_net(n)]
    # Prefer local/non-global nets first, then global power nets
    part_nets.sort(key=lambda n: (1 if ghost_tab._is_global_power_net(n) else 0, n))

    # Candidate parents: anchor first, then any already-placed cluster parts
    candidate_parents = [anchor_meta] + [m for r, m in placed_meta_by_ref.items() if r != anchor_meta.get("ref")]
    for net in part_nets:
        for parent_m in candidate_parents:
            mpads = [p for p in parent_m["pads"] if p["net"] == net]
            if not mpads:
                continue
            seeded = ghost_tab._seed_passive_near_anchor_pin(
                pm,
                parent_m,
                mpads[0],
                net,
                board_bbox,
                obstacles,
                keepouts,
            )
            if seeded is not None:
                return seeded

    # Last-resort concentric ring scan around anchor so we never overlap another footprint
    ax, ay = anchor_meta["x_mm"], anchor_meta["y_mm"]
    orig_pos = (pm["x_mm"], pm["y_mm"])
    orig_rot = pm["rotation_deg"]
    orig_bb = pm["bbox"]
    for radius in (4.0, 6.0, 8.0, 10.5, 13.0, 16.0, 20.0):
        for deg_step in range(0, 360, 20):
            rad = math.radians(deg_step)
            cx = round(ax + radius * math.cos(rad), 2)
            cy = round(ay + radius * math.sin(rad), 2)
            for rot in (0.0, 90.0, 180.0, 270.0):
                cbb = ghost_tab._transform_bbox(orig_bb, orig_pos, orig_rot, (cx, cy), rot)
                if ghost_tab._pose_is_clear(
                    cbb,
                    pm["sides"],
                    board_bbox,
                    obstacles,
                    keepouts,
                    min_gap_mm=0.45,
                    edge_margin_mm=0.5,
                ):
                    cpads = ghost_tab._transform_pads(pm["pads"], orig_pos, orig_rot, (cx, cy), rot)
                    return cx, cy, rot, cbb, cpads
    return None


def _validate_and_fix_llm_moves(
    snap: dict[str, Any],
    anchor_ref: str,
    seed_moves: list[dict[str, Any]],
    llm_moves_raw: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Validate every LLM-proposed pose against Edge.Cuts, keepouts, and ALL obstacles
    (including earlier LLM-placed cluster parts), polish rotations for zero crossings & short
    wirelength, and re-seed any colliding fallback so overlaps are impossible."""
    fp_meta = snap["fp_meta"]
    board_bbox = snap["board_bbox"]
    keepouts = snap["keepouts"]
    anchor_meta = fp_meta.get(anchor_ref)
    seed_by_ref = {m["ref"]: m for m in seed_moves}
    llm_by_ref: dict[str, dict[str, Any]] = {}
    for item in llm_moves_raw or []:
        if not isinstance(item, dict):
            continue
        r = str(item.get("ref") or "").strip()
        if r in seed_by_ref:
            try:
                x = float(item["x_mm"])
                y = float(item["y_mm"])
                rot = float(item.get("rotation_deg", 0.0)) % 360.0
                # Snap rotation to nearest 90 degrees for clean orthogonal SMD alignment
                rot = round(rot / 90.0) * 90.0 % 360.0
                if math.isfinite(x) and math.isfinite(y):
                    llm_by_ref[r] = {"ref": r, "x_mm": round(x, 3), "y_mm": round(y, 3), "rotation_deg": rot}
            except (KeyError, TypeError, ValueError):
                continue

    cand_refs = set(seed_by_ref.keys())
    obstacles: list[tuple[float, float, float, float, set[str]]] = []
    for ref, m in fp_meta.items():
        if ref in cand_refs or m["is_offboard"]:
            continue
        b = m["bbox"]
        obstacles.append((b[0], b[1], b[2], b[3], set(m["sides"])))

    # Track pad coordinates of anchor + already-validated parts for crossing/wirelength rotation polish
    placed_pads_by_net: dict[str, list[tuple[float, float]]] = {}
    placed_meta_by_ref: dict[str, dict[str, Any]] = {}
    if anchor_meta is not None:
        placed_meta_by_ref[anchor_ref] = anchor_meta
        for p in anchor_meta["pads"]:
            net = p["net"]
            if net and not ghost_tab._is_unconnected_net(net) and not ghost_tab.is_gnd_net(net):
                placed_pads_by_net.setdefault(net, []).append((p["x_mm"], p["y_mm"]))

    # Place larger footprints first (e.g. L1, C1, C2, D2 before 0603 C3, C4) so small passives
    # cleanly slot around big components and NEVER overlap them!
    ordered_seeds = sorted(
        seed_moves,
        key=lambda m: (
            -(fp_meta[m["ref"]]["bbox_w"] * fp_meta[m["ref"]]["bbox_h"]),
            ghost_tab._ref_sort_key(m["ref"]),
        ),
    )

    final_by_ref: dict[str, dict[str, Any]] = {}
    for sm in ordered_seeds:
        ref = sm["ref"]
        pm = fp_meta[ref]
        chosen: dict[str, Any] | None = None
        chosen_bb: tuple[float, float, float, float] | None = None
        chosen_pads: list[dict[str, Any]] | None = None

        # 1) Try LLM candidate pose (with crossing/wirelength rotation polish)
        cand = llm_by_ref.get(ref)
        if cand is not None:
            for gap in (0.55, 0.40):
                polished = _best_noncrossing_rotation(
                    pm,
                    cand["x_mm"],
                    cand["y_mm"],
                    cand["rotation_deg"],
                    placed_pads_by_net,
                    board_bbox,
                    obstacles,
                    keepouts,
                    min_gap_mm=gap,
                )
                if polished is not None:
                    prot, cbb, cpads = polished
                    chosen = {
                        "ref": ref,
                        "x_mm": cand["x_mm"],
                        "y_mm": cand["y_mm"],
                        "rotation_deg": prot,
                        "bbox_w": round(cbb[2] - cbb[0], 3),
                        "bbox_h": round(cbb[3] - cbb[1], 3),
                    }
                    chosen_bb = cbb
                    chosen_pads = cpads
                    break

        # 2) Fallback to deterministic seed ONLY if it is STILL collision-free against CURRENT obstacles!
        if chosen is None:
            for gap in (0.50, 0.35):
                polished = _best_noncrossing_rotation(
                    pm,
                    float(sm["x_mm"]),
                    float(sm["y_mm"]),
                    float(sm["rotation_deg"]),
                    placed_pads_by_net,
                    board_bbox,
                    obstacles,
                    keepouts,
                    min_gap_mm=gap,
                )
                if polished is not None:
                    prot, cbb, cpads = polished
                    chosen = {
                        "ref": ref,
                        "x_mm": round(float(sm["x_mm"]), 3),
                        "y_mm": round(float(sm["y_mm"]), 3),
                        "rotation_deg": prot,
                        "bbox_w": round(cbb[2] - cbb[0], 3),
                        "bbox_h": round(cbb[3] - cbb[1], 3),
                    }
                    chosen_bb = cbb
                    chosen_pads = cpads
                    break

        # 3) If seed collided with an earlier LLM-moved part (e.g. L1 moved onto C3/C4's old seed),
        #    re-seed cleanly against CURRENT obstacles so overlap is impossible!
        if chosen is None and anchor_meta is not None:
            reseeded = _reseed_colliding_part(
                pm,
                anchor_meta,
                placed_meta_by_ref,
                board_bbox,
                obstacles,
                keepouts,
            )
            if reseeded is not None:
                rx, ry, rrot, rbb, rpads = reseeded
                chosen = {
                    "ref": ref,
                    "x_mm": round(rx, 3),
                    "y_mm": round(ry, 3),
                    "rotation_deg": round(rrot, 2),
                    "bbox_w": round(rbb[2] - rbb[0], 3),
                    "bbox_h": round(rbb[3] - rbb[1], 3),
                }
                chosen_bb = rbb
                chosen_pads = rpads

        if chosen is None:
            # Absolute fallback if board is completely full
            chosen = dict(sm)
            chosen_bb = ghost_tab._transform_bbox(
                pm["bbox"],
                (pm["x_mm"], pm["y_mm"]),
                pm["rotation_deg"],
                (chosen["x_mm"], chosen["y_mm"]),
                chosen["rotation_deg"],
            )
            chosen_pads = ghost_tab._transform_pads(
                pm["pads"],
                (pm["x_mm"], pm["y_mm"]),
                pm["rotation_deg"],
                (chosen["x_mm"], chosen["y_mm"]),
                chosen["rotation_deg"],
            )

        assert chosen_bb is not None and chosen_pads is not None
        obstacles.append((chosen_bb[0], chosen_bb[1], chosen_bb[2], chosen_bb[3], set(pm["sides"])))
        placed_meta_by_ref[ref] = {
            **pm,
            "x_mm": chosen["x_mm"],
            "y_mm": chosen["y_mm"],
            "rotation_deg": chosen["rotation_deg"],
            "bbox": chosen_bb,
            "pads": chosen_pads,
        }
        for p in chosen_pads:
            net = p["net"]
            if net and not ghost_tab._is_unconnected_net(net) and not ghost_tab.is_gnd_net(net):
                placed_pads_by_net.setdefault(net, []).append((p["x_mm"], p["y_mm"]))
        final_by_ref[ref] = chosen

    # Preserve original seed_moves ref ordering in output
    return [final_by_ref[sm["ref"]] for sm in seed_moves if sm["ref"] in final_by_ref]


def smart_preview_tab_suggestion(
    selected_refs: list[str] | None = None,
    suggestion_id: str | None = None,
    board: Any = None,
    data_dir: Path | None = None,
    preferred_provider: str | None = None,
) -> dict[str, Any]:
    """Run Smart Tab (single-shot fast LLM via BYOK API or fast CLI + collision verification) into Stage-1 Preview."""
    t0 = time.perf_counter()
    if board is None:
        _, board = connect()

    # Revert any currently previewed suggestion first so snapshot sees true pre-preview poses
    existing = ghost_tab._ACTIVE_GHOST.get(str(suggestion_id)) if suggestion_id else None
    if existing is None:
        staged = ghost_tab._find_staged_suggestion()
        if staged is not None:
            existing = staged[1]
            suggestion_id = staged[0]
    if existing is not None and existing.get("stage") == "previewed":
        ghost_tab._restore_preview_poses(board, existing)

    if selected_refs is None and existing is not None:
        selected_refs = [existing.get("anchor_ref", "")]

    # Compute deterministic baseline & candidate cluster (explicit user Smart Tab ignores prior Esc dismissal)
    pred = ghost_tab.predict_ghost_suggestion(
        selected_refs=selected_refs,
        board=board,
        draw_overlay=False,
        ignore_dismissals=True,
    )
    if not pred.get("has_suggestion"):
        return {
            "ok": False,
            "error": "No unplaced support parts found for the selected component.",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    if pred.get("stage") == "placed" or not pred.get("moves"):
        # Parts are already placed — jump straight to route-ready!
        return {
            "ok": True,
            "stage": "placed",
            "mode": "route_ready",
            **pred,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    sid = pred["suggestion_id"]
    sugg = ghost_tab._ACTIVE_GHOST.get(sid)
    if sugg is None:
        return {"ok": False, "error": "Suggestion expired."}

    snap = ghost_tab._extract_board_snapshot(board)
    anchor_ref = sugg["anchor_ref"]
    seed_moves = list(sugg["moves"])
    part_refs = [m["ref"] for m in seed_moves]

    prompt = _build_compact_cluster_prompt(snap, anchor_ref, part_refs, seed_moves)
    llm_obj, llm_source = _call_fast_llm_json(prompt, data_dir=data_dir)
    if not (llm_obj and isinstance(llm_obj.get("moves"), list) and llm_obj["moves"]):
        cli_obj, cli_source = _call_fast_cli_json(
            prompt,
            preferred_provider=preferred_provider,
            data_dir=data_dir,
        )
        if cli_obj and isinstance(cli_obj.get("moves"), list) and cli_obj["moves"]:
            llm_obj = cli_obj
            llm_source = cli_source
        elif llm_source in ("no_api_key", "no_config"):
            llm_source = cli_source
    used_llm = False
    if llm_obj and isinstance(llm_obj.get("moves"), list) and llm_obj["moves"]:
        validated = _validate_and_fix_llm_moves(snap, anchor_ref, seed_moves, llm_obj["moves"])
        if validated:
            sugg["moves"] = validated
            used_llm = True

    prev = ghost_tab.preview_tab_suggestion(suggestion_id=sid, board=board)
    prev["mode"] = "smart_llm" if used_llm else "smart_deterministic"
    prev["llm_source"] = llm_source
    prev["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return prev
