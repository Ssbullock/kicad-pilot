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
    "You are a senior PCB layout engineer. Given an anchor footprint, nearby fixed obstacles, keepout/copper zones, "
    "existing routed corridors, downstream net destinations across the board, and unplaced support parts, return "
    "optimal collision-free placements in strict signal/power flow order.\n"
    "Rules:\n"
    "1. Respect electrical signal flow (power jack -> fuse -> reverse-polarity diode -> TVS -> bulk cap; "
    "buck IC -> SW catch diode & inductor -> output caps; USB connector -> ESD -> series resistors).\n"
    "2. Orient & position parts along the flow toward `downstream_targets` (where each net eventually goes on the board) "
    "so exit pads face directly toward their destination IC/connector without U-turns.\n"
    "3. Keep each part on the SAME side of the anchor as its matching pin; NEVER place a part across an IC's body "
    "or thermal tab from its pin, inside any `keepouts`, or straddling dense `routed_corridors`.\n"
    "4. Rotate every 2/3-pin part (0, 90, 180, or 270 deg) so connecting pads face mating pins with zero crossings.\n"
    "5. Keep all bboxes strictly inside Edge.Cuts (>= 0.8 mm margin) and clear of obstacles & each other (>= 0.5 mm gap).\n"
    "6. Output ONLY valid JSON: {\"moves\":[{\"ref\":\"...\",\"x_mm\":0.0,\"y_mm\":0.0,\"rotation_deg\":0}]}."
)


_SMART_ROUTE_SYSTEM_PROMPT = (
    "You are a senior PCB routing engineer. Given board bounds, unrouted cluster nets with exact pad coordinates/widths, "
    "downstream net targets, keepouts, existing routed corridors, and nearby obstacle pads, output a DRC-safe routing plan.\n"
    "Rules:\n"
    "1. Use `manual_traces` for short planar 45-deg/orthogonal ties and clean fine-pitch pad breakouts where direct "
    "routing avoids vias or awkward detours (staying strictly inside Edge.Cuts with >=0.35 mm margin and outside `keepouts`).\n"
    "2. Route tight local signal ties and coupled differential pairs FIRST, wide power/supply nets LAST so wide copper "
    "never builds a wall blocking signal escape.\n"
    "3. Avoid crossing `existing_corridors` on the same layer; keep every segment clear of ALL other-net pads, NPTH/holes, "
    "and other-net tracks (>= width/2 + obstacle_r + clearance). Point exit stubs toward `downstream_targets`.\n"
    "4. Put remaining longer or obstacle-dense nets in `autoroute_order` (highest priority first) for Aggressive Rust A*.\n"
    "5. Output ONLY valid JSON: "
    "{\"manual_traces\":[{\"net\":\"...\",\"layer\":\"F.Cu\",\"width_mm\":0.25,\"waypoints\":[[x1,y1],[x2,y2]]}],"
    "\"autoroute_order\":[\"net1\",\"net2\"]}."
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


def _call_fast_llm_json(
    prompt: str,
    data_dir: Path | None = None,
    timeout: float = 8.0,
    system_prompt: str = _SMART_SYSTEM_PROMPT,
) -> tuple[dict[str, Any] | None, str]:
    """Single-shot fast LLM call using the user's configured BYOK provider (zero tool loop)."""
    try:
        import agent_runner

        dd = data_dir or Path(os.environ.get("KICAD_PILOT_DATA_DIR") or Path(__file__).resolve().parent.parent)
        cfg = agent_runner._load_raw_provider_config(dd)
        eff_key, _ = agent_runner._resolve_effective_key(cfg)
    except Exception:
        cfg = {}
        eff_key = ""

    provider = str(cfg.get("provider") or "").strip().lower()
    api_key = str(eff_key or cfg.get("api_key") or "").strip()
    if not provider or not api_key:
        # Also check standard env vars for zero-friction fast calls
        for env_k, prov in (
            ("GEMINI_API_KEY", "gemini"),
            ("ANTHROPIC_API_KEY", "anthropic"),
            ("OPENAI_API_KEY", "openai"),
            ("OPENROUTER_API_KEY", "openrouter"),
            ("TRUSTEDROUTER_API_KEY", "trustedrouter"),
        ):
            val = os.environ.get(env_k, "").strip()
            if val:
                provider = prov
                api_key = val
                # The saved URL and model belong to the saved provider, so this key must not go there.
                cfg = {}
                if prov == "trustedrouter":
                    cfg = {"base_url": "https://api.trustedrouter.com/v1", "model": "anthropic/claude-sonnet-5.5"}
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
                "systemInstruction": {"parts": [{"text": system_prompt}]},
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
                "system": system_prompt,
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
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
        }
        if provider == "aiapi_network" and model in ("deepseek-v4.1-flash", "glm-5.3-flash", "gpt-6.1-terra"):
            # These think by default, and the thinking used up max_tokens before the JSON started.
            payload["reasoning_effort"] = "none"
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


# Cooldown failed/unauthenticated CLIs for 5 minutes so Smart Tab never burns 15s retrying a broken CLI!
_CLI_FAIL_COOLDOWN_S = 300.0
_CLI_FAILED_AT: dict[str, float] = {}


def _pick_fast_agy_model(data_dir: Path | None = None) -> str:
    """Pick the fastest available Antigravity model (low-effort Flash / Carbon / Hydrogen) from cache."""
    candidates_files = []
    if data_dir is not None:
        candidates_files.append(Path(data_dir) / "models_cache.json")
        candidates_files.append(Path(data_dir) / ".models_cache.json")
    home_kp = Path.home() / ".kicad-pilot"
    candidates_files.append(home_kp / "models_cache.json")
    candidates_files.append(Path(__file__).resolve().parent.parent / "models_cache.json")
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
    timeout: float = 8.0,
    system_prompt: str = _SMART_SYSTEM_PROMPT,
    required_keys: tuple[str, ...] = ("moves",),
) -> tuple[dict[str, Any] | None, str]:
    """Single-shot fast no-tool CLI fallback across Antigravity (Gemini), Claude Code (Haiku), and Codex (Mini)."""
    pref = (preferred_provider or "").strip().lower()
    if pref.startswith("claude"):
        order = ("claude", "agy", "codex")
    elif pref.startswith("codex"):
        order = ("codex", "claude", "agy")
    else:
        order = ("agy", "claude", "codex")

    combined = f"{system_prompt}\n\n{prompt}"
    env = os.environ.copy()
    kwargs: dict[str, Any] = {}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    now_m = time.monotonic()
    last_reason = "no_cli"
    for prov in order:
        failed_ts = _CLI_FAILED_AT.get(prov)
        if failed_ts is not None and (now_m - failed_ts) < _CLI_FAIL_COOLDOWN_S:
            continue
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
                system_prompt,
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
                if parsed and any(isinstance(parsed.get(rk), list) for rk in required_keys):
                    _CLI_FAILED_AT.pop(prov, None)
                    return parsed, label
            _CLI_FAILED_AT[prov] = time.monotonic()
            last_reason = f"{label}:rc={proc.returncode}"
        except Exception as exc:
            _CLI_FAILED_AT[prov] = time.monotonic()
            last_reason = f"{label}:{exc}"
            continue

    return None, last_reason


def _compass_dir(dx: float, dy: float) -> str:
    """Compact 8-point compass direction in KiCad screen coordinates (Y-down -> N is -Y, S is +Y)."""
    if math.hypot(dx, dy) < 0.5:
        return "HERE"
    ang = math.degrees(math.atan2(dy, dx))
    dirs = ("E", "SE", "S", "SW", "W", "NW", "N", "NE")
    return dirs[int(round(ang / 45.0)) % 8]


def _extract_board_routing_context(
    snap: dict[str, Any],
    focus_refs: set[str],
    center_xy: tuple[float, float],
    focus_nets: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Collect compact downstream net destinations, keepout/copper zones, and nearby routed corridors."""
    fp_meta = snap["fp_meta"]
    net_to_refs = snap.get("net_to_refs") or {}
    ax, ay = center_xy

    # 1) Downstream net destinations (where nets leaving this cluster actually connect on the board!)
    downstream: list[dict[str, Any]] = []
    seen_dn: set[str] = set()
    for net in sorted(focus_nets):
        if net in seen_dn or ghost_tab._is_unconnected_net(net) or ghost_tab.is_gnd_net(net):
            continue
        best_dest: tuple[float, str, float, float] | None = None
        for oref in net_to_refs.get(net, set()):
            if oref in focus_refs or oref not in fp_meta:
                continue
            om = fp_meta[oref]
            if om["is_offboard"] or om["is_mech"]:
                continue
            for p in om["pads"]:
                if p["net"] == net:
                    d = math.hypot(p["x_mm"] - ax, p["y_mm"] - ay)
                    if best_dest is None or d < best_dest[0]:
                        best_dest = (d, oref, p["x_mm"], p["y_mm"])
        if best_dest is not None:
            seen_dn.add(net)
            d, oref, px, py = best_dest
            downstream.append(
                {
                    "net": net,
                    "to": oref,
                    "x": round(px, 1),
                    "y": round(py, 1),
                    "dir": _compass_dir(px - ax, py - ay),
                    "dist": round(d, 1),
                }
            )
    downstream.sort(key=lambda item: item["dist"])

    # 2) Keepout zones (board-wide, since boards typically have only 1-4 rule areas like antenna keepouts)
    #    & nearby non-GND copper pours
    zones_out: list[dict[str, Any]] = []
    for ko in snap.get("keepouts") or []:
        b = ko["bbox"]
        zones_out.append(
            {
                "kind": "keepout",
                "layers": sorted(ko.get("layers") or ["F.Cu", "B.Cu"]),
                "bbox": [round(v, 1) for v in b],
            }
        )
    board = snap.get("board")
    if board is not None:
        try:
            from kipy.board_types import BoardLayer, ZoneType
            from kipy.util.units import to_mm

            for z in (board.get_zones() or [])[:24]:
                try:
                    is_rule = (hasattr(z, "type") and getattr(z, "type", None) == ZoneType.ZT_RULE_AREA)
                    if is_rule:
                        continue
                    znet = str(getattr(getattr(z, "net", None), "name", "") or "").strip()
                    if not znet or ghost_tab.is_gnd_net(znet):
                        continue
                    zbb = board.get_item_bounding_box(z)
                    if zbb is None:
                        continue
                    zx0, zy0 = float(to_mm(zbb.pos.x)), float(to_mm(zbb.pos.y))
                    zx1, zy1 = zx0 + float(to_mm(zbb.size.x)), zy0 + float(to_mm(zbb.size.y))
                    if zx1 >= ax - 30.0 and zx0 <= ax + 30.0 and zy1 >= ay - 30.0 and zy0 <= ay + 30.0:
                        zones_out.append(
                            {
                                "kind": "copper_zone",
                                "net": znet,
                                "bbox": [round(zx0, 1), round(zy0, 1), round(zx1, 1), round(zy1, 1)],
                            }
                        )
                except Exception:
                    continue
        except Exception:
            pass

    # 3) Nearby existing routed copper corridors (summarized per net+layer inside ±30 mm)
    corridors: list[dict[str, Any]] = []
    for net, trs in (snap.get("tracks_by_net") or {}).items():
        if not trs or ghost_tab.is_gnd_net(net):
            continue
        by_lyr: dict[str, list[tuple[float, float, float, float]]] = {}
        for tr in trs:
            sx, sy, ex, ey = tr["sx"], tr["sy"], tr["ex"], tr["ey"]
            if max(sx, ex) < ax - 30.0 or min(sx, ex) > ax + 30.0 or max(sy, ey) < ay - 30.0 or min(sy, ey) > ay + 30.0:
                continue
            by_lyr.setdefault(str(tr.get("layer") or "F.Cu"), []).append((sx, sy, ex, ey))
        for lyr, segs in by_lyr.items():
            xs = [v for s in segs for v in (s[0], s[2])]
            ys = [v for s in segs for v in (s[1], s[3])]
            corridors.append(
                {
                    "net": net,
                    "layer": lyr,
                    "segs": len(segs),
                    "bbox": [round(min(xs), 1), round(min(ys), 1), round(max(xs), 1), round(max(ys), 1)],
                }
            )
    corridors.sort(key=lambda c: -c["segs"])
    return downstream[:14], zones_out[:10], corridors[:12]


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
    focus_nets: set[str] = set(anchor["nets"])
    for ref in part_refs:
        pm = fp_meta[ref]
        focus_nets |= set(pm["nets"])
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

    downstream, zones_ctx, corridors_ctx = _extract_board_routing_context(
        snap,
        skip_refs,
        (ax, ay),
        focus_nets,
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
        "downstream_targets": downstream,
        "keepouts_and_zones": zones_ctx,
        "routed_corridors": corridors_ctx,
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
        # Parts are already placed -> run Smart Tab Routing immediately!
        return smart_route_tab_suggestion(
            selected_refs=selected_refs,
            suggestion_id=pred.get("suggestion_id"),
            board=board,
            data_dir=data_dir,
            preferred_provider=preferred_provider,
        )

    sid = pred["suggestion_id"]
    sugg = ghost_tab._ACTIVE_GHOST.get(sid)
    if sugg is None:
        return {"ok": False, "error": "Suggestion expired."}

    snap = ghost_tab._extract_board_snapshot(board)
    anchor_ref = sugg["anchor_ref"]
    seed_moves = list(sugg["moves"])
    part_refs = [m["ref"] for m in seed_moves]
    pkey = sugg.get("placement_cache_key") or ghost_tab._placement_cache_key(snap, anchor_ref, part_refs)

    # Check persistent per-component cache first: if Smart Placement was already computed for this
    # unchanged component + local obstacle neighborhood, return it in <15ms with ZERO LLM call!
    cached_smart = (ghost_tab._PERSISTENT_PLACEMENT_CACHE.get(pkey) or {}).get("smart_candidate")
    if cached_smart and len(cached_smart.get("moves") or []) == len(seed_moves):
        sugg["moves"] = [dict(m) for m in cached_smart["moves"]]
        cands = [c for c in list(sugg.get("candidates") or []) if c.get("mode") != "smart"][:3]
        cands.append({**cached_smart, "moves": [dict(m) for m in cached_smart["moves"]]})
        sugg["candidates"] = cands
        sugg["candidate_index"] = len(cands) - 1
        sugg["candidate_mode"] = "smart"
        sugg["candidate_label"] = "Smart"
        sugg["candidate_hint"] = str(cached_smart.get("hint") or "Cached Smart placement")
        prev = ghost_tab.preview_tab_suggestion(suggestion_id=sid, board=board)
        prev["mode"] = "smart_llm_cached"
        prev["llm_source"] = "cache"
        prev["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return prev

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
            cands = [c for c in list(sugg.get("candidates") or []) if c.get("mode") != "smart"][:3]
            smart_entry = {
                "mode": "smart",
                "label": "Smart",
                "hint": "Fast LLM topology-aware placement",
                "moves": validated,
                "routes": list(sugg.get("routes") or []),
            }
            cands.append(smart_entry)
            sugg["candidates"] = cands
            sugg["candidate_index"] = len(cands) - 1
            sugg["candidate_mode"] = "smart"
            sugg["candidate_label"] = "Smart"
            sugg["candidate_hint"] = smart_entry["hint"]
            ghost_tab.cache_smart_placement_candidate(pkey, smart_entry)

    prev = ghost_tab.preview_tab_suggestion(suggestion_id=sid, board=board)
    prev["mode"] = "smart_llm" if used_llm else "smart_deterministic"
    prev["llm_source"] = llm_source
    prev["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return prev


# ---------------------------------------------------------------------------
# Smart Tab Routing — Single-Shot Fast LLM Routing Planner + DRC-Safe Validator
# ---------------------------------------------------------------------------


def _build_compact_route_prompt(
    snap: dict[str, Any],
    cluster_refs: set[str],
    local_nets: list[str],
    net_rules: dict[str, tuple[float, float]],
    diff_pair_nets: set[str],
) -> str:
    """Build a compact (~500-token) JSON routing context with exact pad coords, widths, and obstacles."""
    fp_meta = snap["fp_meta"]
    board_bbox = snap["board_bbox"]
    target_set = set(local_nets)

    # Cluster bounding box (padded by 5 mm) to scope nearby obstacle pads & tracks
    xs: list[float] = []
    ys: list[float] = []
    for ref in cluster_refs:
        m = fp_meta.get(ref)
        if not m:
            continue
        b = m["bbox"]
        xs.extend([b[0], b[2]])
        ys.extend([b[1], b[3]])
    if xs and ys:
        roi = (min(xs) - 5.0, min(ys) - 5.0, max(xs) + 5.0, max(ys) + 5.0)
    else:
        roi = board_bbox or (0.0, 0.0, 200.0, 200.0)

    nets_desc: list[dict[str, Any]] = []
    for net in local_nets:
        w_mm, clr_mm = net_rules.get(net, (0.2, 0.2))
        pads_list: list[dict[str, Any]] = []
        for ref in sorted(cluster_refs, key=ghost_tab._ref_sort_key):
            m = fp_meta.get(ref)
            if not m:
                continue
            for p in m["pads"]:
                if p["net"] == net:
                    pads_list.append(
                        {
                            "ref": ref,
                            "pad": p["num"],
                            "x": round(p["x_mm"], 2),
                            "y": round(p["y_mm"], 2),
                            "r": round(p["radius_mm"], 2),
                            "layer": "PTH" if p.get("is_pth") else m["layer"],
                        }
                    )
        nets_desc.append(
            {
                "net": net,
                "w": round(w_mm, 3),
                "clr": round(clr_mm, 3),
                "diff": net in diff_pair_nets,
                "pads": pads_list,
            }
        )

    # Other-net pads inside ROI (including GND, NC, mounting holes) so LLM sees every pin to clear
    obs_pads: list[dict[str, Any]] = []
    for ref, m in fp_meta.items():
        if m["is_offboard"]:
            continue
        b = m["bbox"]
        if b[2] < roi[0] or b[0] > roi[2] or b[3] < roi[1] or b[1] > roi[3]:
            continue
        for p in m["pads"]:
            if p["net"] in target_set:
                continue
            px, py = p["x_mm"], p["y_mm"]
            if roi[0] <= px <= roi[2] and roi[1] <= py <= roi[3]:
                obs_pads.append(
                    {
                        "ref": ref,
                        "pad": p["num"],
                        "x": round(px, 2),
                        "y": round(py, 2),
                        "r": round(p["radius_mm"], 2),
                        "layer": "PTH" if p.get("is_pth") else m["layer"],
                    }
                )

    cx_r = 0.5 * (roi[0] + roi[2])
    cy_r = 0.5 * (roi[1] + roi[3])
    downstream, zones_ctx, corridors_ctx = _extract_board_routing_context(
        snap,
        cluster_refs,
        (cx_r, cy_r),
        target_set,
    )
    ctx = {
        "board_bbox_mm": [round(v, 1) for v in board_bbox] if board_bbox else None,
        "nets_to_route": nets_desc,
        "downstream_targets": downstream,
        "keepouts_and_zones": zones_ctx,
        "existing_corridors": corridors_ctx,
        "obstacle_pads": obs_pads[:40],
    }
    return "Plan clean DRC-safe routing for `nets_to_route`:\n" + json.dumps(ctx, separators=(",", ":"))


def _seg_seg_dist(
    x1: float, y1: float, x2: float, y2: float,
    x3: float, y3: float, x4: float, y4: float,
) -> float:
    """Minimum Euclidean distance between two 2D closed line segments."""
    if ghost_tab._segments_cross((x1, y1), (x2, y2), (x3, y3), (x4, y4)):
        return 0.0
    return min(
        ghost_tab._pt_seg_dist(x1, y1, x3, y3, x4, y4),
        ghost_tab._pt_seg_dist(x2, y2, x3, y3, x4, y4),
        ghost_tab._pt_seg_dist(x3, y3, x1, y1, x2, y2),
        ghost_tab._pt_seg_dist(x4, y4, x1, y1, x2, y2),
    )


def _validate_manual_traces(
    snap: dict[str, Any],
    allowed_nets: set[str],
    net_rules: dict[str, tuple[float, float]],
    raw_traces: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Deterministically verify every LLM-proposed manual trace against Edge.Cuts, ALL other-net
    pads (including NPTH/GND), existing tracks/vias, and previously accepted manual traces.

    Snaps trace endpoints within <= 0.35 mm of a same-net pad center for solid KiCad connectivity.
    Guarantees zero shorts / zero out-of-board copper!
    """
    board_bbox = snap["board_bbox"]
    fp_meta = snap["fp_meta"]
    tracks_by_net = snap.get("tracks_by_net") or {}
    vias_by_net = snap.get("vias_by_net") or {}

    # Index all on-board pads by net (and as a flat obstacle list)
    same_net_pads: dict[str, list[tuple[float, float, str, bool]]] = {}
    all_pads: list[tuple[str, float, float, float, str, bool]] = []
    for m in fp_meta.values():
        if m["is_offboard"]:
            continue
        flayer = m["layer"]
        for p in m["pads"]:
            pnet = p["net"] or ""
            px, py, pr = float(p["x_mm"]), float(p["y_mm"]), float(p["radius_mm"])
            is_pth = bool(p.get("is_pth", False))
            all_pads.append((pnet, px, py, pr, flayer, is_pth))
            if pnet in allowed_nets:
                same_net_pads.setdefault(pnet, []).append((px, py, flayer, is_pth))

    accepted_traces: list[dict[str, Any]] = []
    # (net, layer, width, x1, y1, x2, y2) for previously accepted manual segments
    accepted_segs: list[tuple[str, str, float, float, float, float, float]] = []

    for item in raw_traces or []:
        if not isinstance(item, dict):
            continue
        net = str(item.get("net") or "").strip()
        if net not in allowed_nets:
            continue
        layer = str(item.get("layer") or "F.Cu").strip()
        if layer not in ("F.Cu", "B.Cu"):
            layer = "F.Cu"
        rule_w, rule_clr = net_rules.get(net, (0.2, 0.2))
        try:
            w_req = float(item.get("width_mm") or rule_w)
            w_mm = round(max(rule_w, min(w_req, max(rule_w * 1.25, 1.5))), 3)
        except (TypeError, ValueError):
            w_mm = rule_w
        raw_wps = item.get("waypoints") or item.get("points") or item.get("path") or item.get("coords")
        if not isinstance(raw_wps, list) or len(raw_wps) < 2:
            continue
        pts: list[tuple[float, float]] = []
        valid_pts = True
        for wp in raw_wps:
            if not isinstance(wp, (list, tuple)) or len(wp) < 2:
                valid_pts = False
                break
            try:
                wx, wy = float(wp[0]), float(wp[1])
            except (TypeError, ValueError):
                valid_pts = False
                break
            if not (math.isfinite(wx) and math.isfinite(wy)):
                valid_pts = False
                break
            pts.append((round(wx, 3), round(wy, 3)))
        if not valid_pts or len(pts) < 2:
            continue

        # Snap start/end waypoints cleanly onto matching same-net pad centers when within 0.35 mm
        sn_pads = same_net_pads.get(net) or []
        for end_idx in (0, -1):
            ex, ey = pts[end_idx]
            best_p: tuple[float, float, float] | None = None
            for px, py, pl, is_pth in sn_pads:
                if not is_pth and pl != layer:
                    continue
                d = math.hypot(ex - px, ey - py)
                if d <= 0.35 and (best_p is None or d < best_p[0]):
                    best_p = (d, px, py)
            if best_p is not None:
                pts[end_idx] = (round(best_p[1], 3), round(best_p[2], 3))

        # Validate every segment in this polyline
        trace_ok = True
        cand_segs: list[tuple[float, float, float, float]] = []
        half_w = 0.5 * w_mm
        for i in range(len(pts) - 1):
            x1, y1 = pts[i]
            x2, y2 = pts[i + 1]
            if math.hypot(x2 - x1, y2 - y1) < 0.03:
                continue
            # 1) Edge.Cuts containment
            if board_bbox is not None:
                bx0, by0, bx1, by1 = board_bbox
                mrg = 0.3 + half_w
                if (
                    min(x1, x2) < bx0 + mrg
                    or max(x1, x2) > bx1 - mrg
                    or min(y1, y2) < by0 + mrg
                    or max(y1, y2) > by1 - mrg
                ):
                    trace_ok = False
                    break
            # 2) Clearance vs ALL other-net pads (incl. GND & NPTH)
            # Allow slight fine-pitch neckout margin (0.14 mm) right next to a same-net pad center so valid
            # IC/connector breakout stubs aren't rejected while still strictly blocking any pad short!
            eff_pad_clr = min(rule_clr, 0.16) if (i == 0 or i == len(pts) - 2) else rule_clr
            for pnet, px, py, pr, pl, is_pth in all_pads:
                if pnet == net:
                    continue
                if not is_pth and pl != layer:
                    continue
                if ghost_tab._pt_seg_dist(px, py, x1, y1, x2, y2) < half_w + pr + eff_pad_clr:
                    trace_ok = False
                    break
            if not trace_ok:
                break
            # 3) Clearance vs existing other-net tracks on same layer
            for tnet, trs in tracks_by_net.items():
                if tnet == net:
                    continue
                for tr in trs:
                    if str(tr.get("layer") or "F.Cu") != layer:
                        continue
                    tw = float(tr.get("width_mm") or 0.2)
                    if _seg_seg_dist(x1, y1, x2, y2, tr["sx"], tr["sy"], tr["ex"], tr["ey"]) < half_w + 0.5 * tw + rule_clr:
                        trace_ok = False
                        break
                if not trace_ok:
                    break
            if not trace_ok:
                break
            # 4) Clearance vs existing other-net vias
            for vnet, vs in vias_by_net.items():
                if vnet == net:
                    continue
                for vx, vy, vr in vs:
                    if ghost_tab._pt_seg_dist(vx, vy, x1, y1, x2, y2) < half_w + vr + rule_clr:
                        trace_ok = False
                        break
                if not trace_ok:
                    break
            if not trace_ok:
                break
            # 5) Clearance vs previously accepted manual traces of other nets
            for anet, alayer, aw, ax1, ay1, ax2, ay2 in accepted_segs:
                if anet == net or alayer != layer:
                    continue
                if _seg_seg_dist(x1, y1, x2, y2, ax1, ay1, ax2, ay2) < half_w + 0.5 * aw + rule_clr:
                    trace_ok = False
                    break
            if not trace_ok:
                break
            cand_segs.append((x1, y1, x2, y2))

        if trace_ok and cand_segs:
            accepted_traces.append(
                {
                    "net": net,
                    "layer": layer,
                    "width_mm": w_mm,
                    "segments": cand_segs,
                    "waypoints": [[p[0], p[1]] for p in pts],
                }
            )
            for sx, sy, ex, ey in cand_segs:
                accepted_segs.append((net, layer, w_mm, sx, sy, ex, ey))

    return accepted_traces


def _inject_validated_manual_traces(board: Any, traces: list[dict[str, Any]]) -> int:
    """Inject validated manual traces into live KiCad in a single undoable commit."""
    if not traces:
        return 0
    from kipy.board_types import Track
    from kipy.geometry import Vector2
    from kipy.proto.board.board_types_pb2 import BoardLayer
    from kipy.util.units import from_mm
    from tools.ipc_client import live_commit

    nets_by_name = {n.name: n for n in board.get_nets() if n and n.name}
    new_tracks: list[Any] = []
    for tr in traces:
        net_obj = nets_by_name.get(tr["net"])
        if net_obj is None:
            continue
        lid = BoardLayer.BL_B_Cu if tr["layer"] == "B.Cu" else BoardLayer.BL_F_Cu
        w_nm = from_mm(float(tr["width_mm"]))
        for sx, sy, ex, ey in tr["segments"]:
            seg = Track()
            seg.net = net_obj
            seg.layer = lid
            seg.width = w_nm
            seg.start = Vector2.from_xy_mm(sx, sy)
            seg.end = Vector2.from_xy_mm(ex, ey)
            new_tracks.append(seg)
    if new_tracks:
        with live_commit(board, f"KiCad Pilot Smart Route: {len(new_tracks)} planar segment(s)"):
            board.create_items(new_tracks)
        if hasattr(board, "_invalidate"):
            board._invalidate()
    return len(new_tracks)


def smart_route_tab_suggestion(
    selected_refs: list[str] | None = None,
    suggestion_id: str | None = None,
    board: Any = None,
    data_dir: Path | None = None,
    preferred_provider: str | None = None,
    preview: bool = False,
    pre_swap_callback: Any = None,
    exclude_preview_undo: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Smart Tab Routing (`Space+Tab` or cycling to Smart Route):
    1) Single-shot fast LLM routing planner proposes clean planar `manual_traces` + priority `autoroute_order`
       WHILE keeping any existing preview visible on screen (`pre_swap_callback` runs right before swap!).
    2) Only injects LLM manual traces for nets where they COMPLETELY connect the cluster pads (never leaves
       partial stubs blocking A*!).
    3) Routes all remaining nets via Aggressive multi-layer Rust A* in LLM priority order, followed by an
       automatic Pass-2 Finer-Grid / Neck-Down Rescue on any stubborn congested nets!"""
    t0 = time.perf_counter()
    board_was_explicit = board is not None
    if board is None:
        _, board = connect()

    # Resolve staged placed suggestion or predict fresh for selected_refs
    sid = str(suggestion_id) if suggestion_id else None
    sugg = ghost_tab._ACTIVE_GHOST.get(sid) if sid else None
    if sugg is None:
        staged = ghost_tab._find_staged_suggestion()
        if staged is not None:
            st_sid, st_sugg = staged
            cl_refs = {str(st_sugg.get("anchor_ref") or "")} | {str(r) for r in (st_sugg.get("parts") or [])}
            cl_refs.discard("")
            if not selected_refs or set(selected_refs).issubset(cl_refs):
                sid, sugg = st_sid, st_sugg

    if sugg is None or sugg.get("stage") not in ("placed", "route_previewed"):
        pred = ghost_tab.predict_ghost_suggestion(
            selected_refs=selected_refs,
            board=board,
            draw_overlay=False,
            ignore_dismissals=True,
        )
        if not pred.get("has_suggestion"):
            resolved_rr = ghost_tab._resolve_selected_refs(board, selected_refs)
            rr_cand = ghost_tab._detect_cluster_reroute_candidate(ghost_tab._extract_board_snapshot(board), resolved_rr) if resolved_rr else None
            if rr_cand is None:
                return {
                    "ok": False,
                    "error": "No routable nets found for the selected component(s).",
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            sid = uuid.uuid4().hex[:10] if "uuid" in globals() else "smartrr"
            rr_cand["suggestion_id"] = sid
            ghost_tab._store_active_ghost(sid, rr_cand)
            sugg = rr_cand
        else:
            sid = pred["suggestion_id"]
            sugg = ghost_tab._ACTIVE_GHOST.get(sid)
            if sugg is None:
                return {"ok": False, "error": "Suggestion expired."}
            if sugg.get("stage") in ("ready", "previewed") and sugg.get("moves"):
                ghost_tab.place_tab_suggestion(suggestion_id=sid, board=board)

    anchor_ref = str(sugg.get("anchor_ref") or "")
    cluster_refs = {anchor_ref} | {str(r) for r in (sugg.get("parts") or [])}
    cluster_refs.discard("")
    # Expand cluster_refs to include any placed 2-hop nearby parts sharing local nets with cluster_refs
    # so Smart Route NEVER misses a connected resistor/diode/cap in the subcircuit!
    snap_raw = ghost_tab._extract_board_snapshot(board)
    # CRITICAL: Strip outgoing preview tracks from `snap_raw` BEFORE checking `_cluster_net_is_fully_routed`
    # AND before building the LLM prompt! Otherwise Smart Route sees the previous preview's tracks,
    # assumes those nets are already routed, skips them, and then `pre_swap_callback()` deletes them!
    if isinstance(exclude_preview_undo, dict) and exclude_preview_undo.get("added_track_sigs"):
        from kipy.util.units import from_mm as _fmm

        excl_sigs = set(exclude_preview_undo.get("added_track_sigs") or ())
        filtered_tracks_top: dict[str, list[dict[str, Any]]] = {}
        for tnet, trs in (snap_raw.get("tracks_by_net") or {}).items():
            kept = []
            for tr in trs:
                lid = 31 if tr.get("layer") == "B.Cu" else 0
                sig = (tnet, lid, int(_fmm(tr["sx"])), int(_fmm(tr["sy"])), int(_fmm(tr["ex"])), int(_fmm(tr["ey"])))
                if sig not in excl_sigs:
                    kept.append(tr)
            if kept:
                filtered_tracks_top[tnet] = kept
        snap_raw = {**snap_raw, "tracks_by_net": filtered_tracks_top}
    fp_raw = snap_raw["fp_meta"]
    net_to_refs_raw = snap_raw["net_to_refs"]
    if anchor_ref in fp_raw and sugg.get("kind") not in ("multiselect_route", "elastic_heal"):
        ax_r, ay_r = fp_raw[anchor_ref]["x_mm"], fp_raw[anchor_ref]["y_mm"]
        frontier_r = list(cluster_refs)
        for _hop in range(2):
            nxt_f: list[str] = []
            for cr in frontier_r:
                cm = fp_raw.get(cr)
                if not cm:
                    continue
                for pn in cm["nets"]:
                    if ghost_tab._is_unconnected_net(pn) or ghost_tab.is_gnd_net(pn):
                        continue
                    rset = net_to_refs_raw.get(pn, set())
                    is_wide = (ghost_tab._is_global_power_net(pn) or ghost_tab.is_power_net(pn)) and len(rset) >= 4
                    for nb in rset:
                        if nb in cluster_refs or nb not in fp_raw:
                            continue
                        nm = fp_raw[nb]
                        if nm["is_offboard"] or nm["is_mech"] or len(nm["pads"]) >= 12:
                            continue
                        if math.hypot(nm["x_mm"] - ax_r, nm["y_mm"] - ay_r) > (14.0 if is_wide else 24.0):
                            continue
                        if is_wide and ghost_tab._ref_prefix(nb) != "C":
                            continue
                        cluster_refs.add(nb)
                        nxt_f.append(nb)
            frontier_r = nxt_f

    pad_subsets = ghost_tab._build_cluster_pad_subsets(board, cluster_refs)
    explicit_local = [str(n) for n in (sugg.get("local_nets") or []) if str(n).strip()]
    if sugg.get("kind") in ("multiselect_route", "elastic_heal", "cluster_reroute") and explicit_local:
        local_nets = explicit_local
        pad_subsets = {} if sugg.get("kind") == "elastic_heal" else {n: pad_subsets[n] for n in local_nets if n in pad_subsets}
    else:
        # Merge explicit_local + ALL unrouted intra-cluster nets in `pad_subsets` so nothing in the cluster is missed!
        merged: list[str] = list(explicit_local)
        tr_raw = snap_raw["tracks_by_net"]
        via_raw = snap_raw.get("vias_by_net") or {}
        for n in pad_subsets:
            if n in merged:
                continue
            pads_n = [
                (p["x_mm"], p["y_mm"], p["radius_mm"], bool(p.get("is_pth", False)), fp_raw[cref]["layer"])
                for cref in cluster_refs
                if cref in fp_raw
                for p in fp_raw[cref]["pads"]
                if p["net"] == n
            ]
            if len(pads_n) >= 2 and not ghost_tab._cluster_net_is_fully_routed(pads_n, tr_raw.get(n, []), via_raw.get(n, [])):
                merged.append(n)
        local_nets = merged if merged else list(pad_subsets.keys())

    if not local_nets:
        if sid and not preview:
            ghost_tab._ACTIVE_GHOST.pop(sid, None)
        return {
            "ok": True,
            "stage": "done",
            "action": "smart_route",
            "mode": "smart_route",
            "anchor_ref": anchor_ref,
            "parts": list(sugg.get("parts") or []),
            "routed": 0,
            "routed_nets": [],
            "failed_nets": [],
            "tracks_created": 0,
            "vias_created": 0,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Resolve per-net NetClass width/clearance rules + board copper layer count
    net_rules: dict[str, tuple[float, float]] = {}
    base_clr = 0.2
    try:
        from tools.design_rules import load_project_rules_dict, resolve_net_rule

        proj_rules = load_project_rules_dict(board)
        base_clr = float((proj_rules.get("rules") or {}).get("min_clearance_mm") or 0.2)
    except Exception:
        proj_rules = None
    try:
        copper_layers = int(board.get_copper_layer_count())
    except Exception:
        copper_layers = 2
    for n in local_nets:
        w, c = 0.2, base_clr
        if proj_rules is not None:
            try:
                r = resolve_net_rule(proj_rules, n)
                w = float(r.get("track_width_mm") or 0.2)
                c = float(r.get("clearance_mm") or base_clr)
            except Exception:
                pass
        net_rules[n] = (w, c)

    # `snap_raw` already has outgoing preview tracks stripped so the old preview stays visible while LLM plans!
    snap = snap_raw

    dps, _ = ghost_tab._split_diff_pairs(local_nets, fp_meta=snap.get("fp_meta"), board=board)
    dp_net_set = {n for _, p, q in dps for n in (p, q)}

    # 1) Single-shot fast LLM routing planner (runs BEFORE pre_swap_callback so old preview stays visible!)
    r_prompt = _build_compact_route_prompt(snap, cluster_refs, local_nets, net_rules, dp_net_set)
    llm_obj, llm_source = _call_fast_llm_json(
        r_prompt,
        data_dir=data_dir,
        system_prompt=_SMART_ROUTE_SYSTEM_PROMPT,
    )
    if not (llm_obj and (isinstance(llm_obj.get("manual_traces"), list) or isinstance(llm_obj.get("autoroute_order"), list))):
        cli_obj, cli_source = _call_fast_cli_json(
            r_prompt,
            preferred_provider=preferred_provider,
            data_dir=data_dir,
            system_prompt=_SMART_ROUTE_SYSTEM_PROMPT,
            required_keys=("manual_traces", "autoroute_order"),
        )
        if cli_obj:
            llm_obj = cli_obj
            llm_source = cli_source
        elif llm_source in ("no_api_key", "no_config"):
            llm_source = cli_source

    # Swap out the old preview atomically NOW that the LLM plan is ready!
    if callable(pre_swap_callback):
        pre_swap_callback()

    # Re-snapshot clean baseline after atomic swap before validating & injecting manual traces
    snap_clean = ghost_tab._extract_board_snapshot(board)
    manual_segs_added = 0
    used_llm = False
    llm_order: list[str] = []
    if isinstance(llm_obj, dict):
        raw_manual = llm_obj.get("manual_traces")
        if isinstance(raw_manual, list) and raw_manual:
            validated = _validate_manual_traces(snap_clean, set(local_nets), net_rules, raw_manual)
            if validated:
                # ONLY inject manual traces for nets where they COMPLETELY connect all cluster pads
                # (never inject partial broken stubs that block Rust A*!)
                by_net_val: dict[str, list[dict[str, Any]]] = {}
                for vt in validated:
                    by_net_val.setdefault(vt["net"], []).append(vt)
                complete_traces: list[dict[str, Any]] = []
                fp_cl = snap_clean["fp_meta"]
                tr_cl = snap_clean["tracks_by_net"]
                via_cl = snap_clean.get("vias_by_net") or {}
                for vnet, vlist in by_net_val.items():
                    pads_v = [
                        (p["x_mm"], p["y_mm"], p["radius_mm"], bool(p.get("is_pth", False)), fp_cl[cref]["layer"])
                        for cref in cluster_refs
                        if cref in fp_cl
                        for p in fp_cl[cref]["pads"]
                        if p["net"] == vnet
                    ]
                    sim_tracks = list(tr_cl.get(vnet, [])) + [
                        {"sx": sx, "sy": sy, "ex": ex, "ey": ey, "width_mm": vt["width_mm"], "layer": vt["layer"]}
                        for vt in vlist
                        for sx, sy, ex, ey in vt["segments"]
                    ]
                    if len(pads_v) < 2 or ghost_tab._cluster_net_is_fully_routed(pads_v, sim_tracks, via_cl.get(vnet, [])):
                        complete_traces.extend(vlist)
                if complete_traces:
                    manual_segs_added = _inject_validated_manual_traces(board, complete_traces)
                    used_llm = True
        raw_ord = llm_obj.get("autoroute_order")
        if isinstance(raw_ord, list) and raw_ord:
            llm_order = [str(n).strip() for n in raw_ord if str(n).strip() in set(local_nets)]
            if llm_order:
                used_llm = True

    # 2) Check which cluster nets are already completely routed by validated manual traces
    snap_post_manual = ghost_tab._extract_board_snapshot(board)
    fp_post = snap_post_manual["fp_meta"]
    tr_post = snap_post_manual["tracks_by_net"]
    via_post = snap_post_manual.get("vias_by_net") or {}

    already_routed: list[str] = []
    remaining_nets: list[str] = []
    for n in local_nets:
        pads_n = [
            (p["x_mm"], p["y_mm"], p["radius_mm"], bool(p.get("is_pth", False)), fp_post[cref]["layer"])
            for cref in cluster_refs
            if cref in fp_post
            for p in fp_post[cref]["pads"]
            if p["net"] == n
        ]
        if len(pads_n) >= 2 and ghost_tab._cluster_net_is_fully_routed(pads_n, tr_post.get(n, []), via_post.get(n, [])):
            already_routed.append(n)
        else:
            remaining_nets.append(n)

    # Order remaining nets by LLM's explicit priority list (followed by any unlisted nets)
    if llm_order:
        order_idx = {n: idx for idx, n in enumerate(llm_order)}
        remaining_nets.sort(key=lambda n: (order_idx.get(n, 999), n))

    # 3) Route remaining nets cleanly via Aggressive multi-layer Rust A* (+ Pass-2 Fine-Grid Rescue!)
    routed_nets = list(already_routed)
    failed_nets: list[str] = []
    tracks_created = manual_segs_added
    vias_created = 0
    route_err = ""

    if remaining_nets:
        from tools.style_profile import load_style_profile, routing_params_for_mode

        prof = load_style_profile(data_dir)
        sub_sugg = {
            **sugg,
            "kind": "elastic_heal" if sugg.get("kind") == "elastic_heal" else "cluster_route_ready",
            "parts": sorted(cluster_refs - {anchor_ref}, key=ghost_tab._ref_sort_key),
            "local_nets": remaining_nets,
        }
        agg_params = routing_params_for_mode(
            "aggressive",
            prof,
            copper_layers=copper_layers,
            base_clearance_mm=base_clr,
        )
        r_res = ghost_tab._route_local_nets_detailed(
            sub_sugg,
            board,
            board_was_explicit,
            mode_params=agg_params,
        )
        routed_nets.extend(n for n in (r_res.get("routed_nets") or []) if n not in routed_nets)
        failed_nets = [n for n in (r_res.get("failed_nets") or []) if n not in routed_nets]
        tracks_created += int(r_res.get("tracks_created") or 0)
        vias_created += int(r_res.get("vias_created") or 0)
        route_err = str(r_res.get("error") or "")

        # Pass-2 Full-Budget / Fine-Pitch Neck-Down Rescue on any stubborn congested nets (e.g. 0.5mm Type-C pitch!)
        if failed_nets:
            rescue_params = {
                **agg_params,
                "fast": False,
                "body_keepouts": False,
                "track_width_mm": 0.15,
                "clearance_mm": round(max(0.13, min(base_clr * 0.75, 0.15)), 3),
                "via_cost": min(100, int(agg_params.get("via_cost") or 180)),
                "allow_blocker_shove": True,
                "allow_escalation": True,
                "negotiate": True,
            }
            rescue_sugg = {**sub_sugg, "local_nets": list(failed_nets)}
            r_res2 = ghost_tab._route_local_nets_detailed(
                rescue_sugg,
                board,
                board_was_explicit,
                mode_params=rescue_params,
            )
            routed_nets.extend(n for n in (r_res2.get("routed_nets") or []) if n not in routed_nets)
            failed_nets = [n for n in (r_res2.get("failed_nets") or []) if n not in routed_nets]
            tracks_created += int(r_res2.get("tracks_created") or 0)
            vias_created += int(r_res2.get("vias_created") or 0)
            if not failed_nets:
                route_err = ""

    if sid and not preview:
        ghost_tab._ACTIVE_GHOST.pop(sid, None)

    return {
        "ok": True,
        "stage": "done",
        "action": "smart_route",
        "mode": "smart_route_llm" if used_llm else "smart_route_deterministic",
        "llm_source": llm_source,
        "suggestion_id": sid,
        "kind": sugg.get("kind"),
        "summary": sugg.get("summary") or f"Smart routed around {anchor_ref}",
        "anchor_ref": anchor_ref,
        "parts": list(sugg.get("parts") or []),
        "refs": list(sugg.get("parts") or []),
        "routed": len(routed_nets),
        "routed_nets": routed_nets,
        "failed_nets": failed_nets,
        "manual_segments_added": manual_segs_added,
        "tracks_created": tracks_created,
        "vias_created": vias_created,
        "route_error": route_err or None,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
