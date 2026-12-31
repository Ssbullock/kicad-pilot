"""Direct API / BYOK AgentRunner for KiCad Pilot (zero external CLI required).

Provides:
- Secure provider configuration store (`DATA_DIR/.provider_config.json`, strict `0600` POSIX permissions)
  with environment variable fallback (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`,
  `TRUSTEDROUTER_API_KEY`, `MARTLLM_API_KEY`)
  and safe public redaction (never returns or logs raw API keys).
- Lean in-process tool schema builder (prefers `tools.consolidated.CONSOLIDATED_TOOLS`, falls back to `tools.ALL_TOOLS`)
  with Plan Mode filtering (sends ONLY read-only + planning-safe tools when Plan Mode is active) and hard write-lock.
- Direct HTTP clients via `requests.post` (`asyncio.to_thread`) for 6 providers:
  `anthropic`, `openai`, `gemini`, `openai_compatible` (OpenRouter / Ollama / vLLM / custom), `trustedrouter`, and `martllm`.
- Multi-turn agentic tool-calling loop with in-process before/after board & schematic snapshot capture,
  mid-loop cancellation, and SSE events compatible with `server.py` and `ui.html`.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import json
import os
import sys
import threading
import time
import urllib.parse
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Callable, get_args, get_origin, get_type_hints

import requests
from pydantic import TypeAdapter

from tools.planning import PLANNING_SAFE_TOOLS, get_plan_mode_state
from tools.sch_guard import SchematicGuardError, check_schematic_writable, guard_error_payload
from tools.snapshots import (
    MUTATING_KICAD_TOOLS,
    MUTATING_SCHEMATIC_TOOLS,
    capture_board_snapshot,
    capture_schematic_snapshot,
    compute_revert_payload,
    compute_schematic_revert,
    has_revert_data,
)

PROVIDER_CONFIG_FILENAME = ".provider_config.json"
DEFAULT_MAX_TURNS = 20
FAST_MODE_MAX_TURNS = 6
DEFAULT_CONNECT_TIMEOUT_S = 15
DEFAULT_READ_TIMEOUT_S = 180
MODEL_LIST_READ_TIMEOUT_S = 30
MODEL_LIST_TTL_S = 3600.0
MAX_TOOL_RESULT_CHARS = 60_000
MAX_HISTORY_MESSAGES = 20

# Surgical 10-tool allowlist for Cmd+K / fast_mode (< 2,500 schema tokens total)
FAST_MODE_TOOL_ALLOWLIST: frozenset[str] = frozenset(
    {
        "inspect_context",
        "find_footprints",
        "move_footprints",
        "place_parts",
        "optimize_placement",
        "autoroute",
        "route_manual",
        "edit_tracks",
        "delete_tracks_and_vias",
        "highlight_in_kicad",
    }
)

METADATA_ONLY_MUTATING_TOOLS = frozenset(
    {
        "set_net_class",
        "set_values_visibility",
        "move_reference_text",
        "tidy_silkscreen",
        "apply_teardrops",
        "set_3d_model",
    }
)

PROVIDER_PRESETS: dict[str, dict[str, Any]] = {
    "anthropic": {
        "id": "anthropic",
        "label": "Anthropic (Claude)",
        "default_model": "claude-sonnet-4-6",
        "default_base_url": "https://api.anthropic.com/v1",
        "env_vars": ["ANTHROPIC_API_KEY"],
        "models": [
            {
                "id": "claude-sonnet-4-6",
                "label": "Claude Sonnet 4.6",
                "description": "Best speed & PCB reasoning",
            },
            {
                "id": "claude-opus-4-6",
                "label": "Claude Opus 4.6",
                "description": "Deepest reasoning for complex boards",
            },
            {
                "id": "claude-haiku-4-5-20251001",
                "label": "Claude Haiku 4.5",
                "description": "Fastest, lowest cost",
            },
        ],
    },
    "openai": {
        "id": "openai",
        "label": "OpenAI (GPT)",
        "default_model": "gpt-5.4",
        "default_base_url": "https://api.openai.com/v1",
        "env_vars": ["OPENAI_API_KEY"],
        "models": [
            {
                "id": "gpt-5.4",
                "label": "GPT-5.4",
                "description": "Flagship multimodal tool calling",
            },
            {
                "id": "gpt-5.4-mini",
                "label": "GPT-5.4 Mini",
                "description": "Fast & cost-effective",
            },
            {
                "id": "o4-mini",
                "label": "o4-mini",
                "description": "Fast multi-step reasoning",
            },
            {
                "id": "gpt-4.1",
                "label": "GPT-4.1",
                "description": "Precise instruction & tool following",
            },
        ],
    },
    "gemini": {
        "id": "gemini",
        "label": "Google Gemini",
        "default_model": "gemini-3.1-pro-preview",
        "default_base_url": "https://generativelanguage.googleapis.com/v1beta",
        "env_vars": ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
        "models": [
            {
                "id": "gemini-3.1-pro-preview",
                "label": "Gemini 3.1 Pro",
                "description": "Latest frontier reasoning & large context",
            },
            {
                "id": "gemini-3-flash-preview",
                "label": "Gemini 3 Flash",
                "description": "Fastest frontier multimodal",
            },
            {
                "id": "gemini-2.5-pro",
                "label": "Gemini 2.5 Pro",
                "description": "Stable GA reasoning model",
            },
            {
                "id": "gemini-2.5-flash",
                "label": "Gemini 2.5 Flash",
                "description": "Stable GA fast & low cost",
            },
        ],
    },
    "openai_compatible": {
        "id": "openai_compatible",
        "label": "OpenRouter / Custom API",
        "default_model": "anthropic/claude-sonnet-4.6",
        "default_base_url": "https://openrouter.ai/api/v1",
        "env_vars": ["OPENROUTER_API_KEY"],
        "models": [
            {
                "id": "anthropic/claude-sonnet-4.6",
                "label": "Claude Sonnet 4.6 (OpenRouter)",
                "description": "Anthropic via OpenRouter",
            },
            {
                "id": "openai/gpt-5.4",
                "label": "GPT-5.4 (OpenRouter)",
                "description": "OpenAI via OpenRouter",
            },
            {
                "id": "google/gemini-3.1-pro-preview",
                "label": "Gemini 3.1 Pro (OpenRouter)",
                "description": "Google via OpenRouter",
            },
            {
                "id": "deepseek/deepseek-v3.2",
                "label": "DeepSeek V3.2 (OpenRouter)",
                "description": "Low-cost reasoning via OpenRouter",
            },
        ],
    },
    "trustedrouter": {
        "id": "trustedrouter",
        "label": "TrustedRouter",
        "default_model": "anthropic/claude-sonnet-5.5",
        "default_base_url": "https://api.trustedrouter.com/v1",
        "models_url": "https://api.trustedrouter.com/v1/models?output_modalities=text",
        "env_vars": ["TRUSTEDROUTER_API_KEY"],
        "models": [
            {
                "id": "anthropic/claude-sonnet-5.5",
                "label": "Claude Sonnet 5.5 (TrustedRouter)",
                "description": "Anthropic via TrustedRouter",
            },
            {
                "id": "openai/gpt-6.2-sol",
                "label": "GPT-6.2 Sol (TrustedRouter)",
                "description": "OpenAI via TrustedRouter",
            },
            {
                "id": "google/gemini-3.8-flash",
                "label": "Gemini 3.8 Flash (TrustedRouter)",
                "description": "Google via TrustedRouter",
            },
            {
                "id": "deepseek/deepseek-v4-flash",
                "label": "DeepSeek V4 Flash (TrustedRouter)",
                "description": "DeepSeek via TrustedRouter",
            },
        ],
    },
    "martllm": {
        "id": "martllm",
        "label": "MartLLM",
        "default_model": "google/gemini-3.8-flash",
        "default_base_url": "https://api.martllm.com/v1",
        "models_url": "https://api.martllm.com/v1/models",
        "env_vars": ["MARTLLM_API_KEY"],
        "models": [
            {
                "id": "google/gemini-3.8-flash",
                "label": "Gemini 3.8 Flash (MartLLM)",
                "description": "Google via MartLLM",
            },
            {
                "id": "deepseek/deepseek-v4-pro",
                "label": "DeepSeek V4 Pro (MartLLM)",
                "description": "DeepSeek via MartLLM",
            },
            {
                "id": "moonshotai/kimi-k3",
                "label": "Kimi K3 (MartLLM)",
                "description": "Moonshot AI via MartLLM",
            },
            {
                "id": "qwen/qwen3.5-397b-a17b",
                "label": "Qwen 3.5 397B (MartLLM)",
                "description": "Qwen via MartLLM",
            },
        ],
    },
}

VALID_PROVIDERS = tuple(PROVIDER_PRESETS.keys())
OPENAI_WIRE_PROVIDERS = ("openai", "openai_compatible", "trustedrouter", "martllm")


# ---------------------------------------------------------------------------
# Secure Provider Config Store
# ---------------------------------------------------------------------------


def _resolve_data_dir(data_dir: Path | str | None = None) -> Path:
    if data_dir is not None:
        return Path(data_dir).expanduser()
    env_dir = os.environ.get("KICAD_PILOT_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".kicad-pilot"


def _config_file_path(data_dir: Path | str | None = None) -> Path:
    return _resolve_data_dir(data_dir) / PROVIDER_CONFIG_FILENAME


def mask_api_key(key: str) -> str:
    """Return a safe masked hint such as `sk-a...1234` (never leaks short keys)."""
    k = str(key or "").strip()
    if not k:
        return ""
    if len(k) <= 8:
        return "*" * len(k)
    return f"{k[:4]}...{k[-4:]}"


def _redact_secret(text: str, secret: str) -> str:
    if not secret:
        return text
    return text.replace(secret, "[REDACTED]")


def _is_localhost_url(url: str) -> bool:
    try:
        parsed = urllib.parse.urlsplit(url)
        host = (parsed.hostname or "").lower()
        return host in ("localhost", "127.0.0.1", "::1")
    except Exception:
        return False


def _validate_base_url(raw_url: str, provider: str) -> str:
    url = str(raw_url or "").strip().rstrip("/")
    if not url:
        return str(PROVIDER_PRESETS[provider]["default_base_url"])
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError("base_url must be a valid http:// or https:// URL.")
    return url


def _load_raw_provider_config(data_dir: Path | str | None = None) -> dict[str, str]:
    default_provider = "anthropic"
    preset = PROVIDER_PRESETS[default_provider]
    base = {
        "provider": default_provider,
        "api_key": "",
        "model": str(preset["default_model"]),
        "base_url": str(preset["default_base_url"]),
    }
    p = _config_file_path(data_dir)
    if not p.is_file():
        return base
    try:
        with open(p, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            return base
    except Exception:
        return base

    prov = str(data.get("provider") or default_provider).strip().lower()
    if prov not in PROVIDER_PRESETS:
        prov = default_provider
    pinfo = PROVIDER_PRESETS[prov]
    raw_key = str(data.get("api_key") or "").strip()
    raw_model = str(data.get("model") or "").strip() or str(pinfo["default_model"])
    raw_url = str(data.get("base_url") or "").strip().rstrip("/") or str(pinfo["default_base_url"])
    return {
        "provider": prov,
        "api_key": raw_key,
        "model": raw_model,
        "base_url": raw_url,
    }


def _resolve_effective_key(raw_cfg: dict[str, str]) -> tuple[str, str]:
    """Return `(effective_api_key, key_source)` where `key_source` is `'saved' | 'env' | 'none'`."""
    saved = str(raw_cfg.get("api_key") or "").strip()
    if saved:
        return saved, "saved"
    prov = raw_cfg.get("provider") or "anthropic"
    pinfo = PROVIDER_PRESETS.get(prov) or PROVIDER_PRESETS["anthropic"]
    for env_name in pinfo.get("env_vars") or ():
        env_val = os.environ.get(env_name, "").strip()
        if env_val:
            return env_val, "env"
    return "", "none"


def get_public_provider_config(data_dir: Path | str | None = None) -> dict[str, Any]:
    """Return safe public provider config (NEVER includes raw `api_key`)."""
    raw = _load_raw_provider_config(data_dir)
    eff_key, key_source = _resolve_effective_key(raw)
    return {
        "provider": raw["provider"],
        "model": raw["model"],
        "base_url": raw["base_url"],
        "has_key": bool(eff_key),
        "key_source": key_source,
        "key_hint": mask_api_key(eff_key) if eff_key else "",
        "presets": PROVIDER_PRESETS,
    }


def save_provider_config(payload: dict[str, Any], data_dir: Path | str | None = None) -> dict[str, Any]:
    """Validate and atomically persist provider config with strict `0600` POSIX permissions."""
    if not isinstance(payload, dict):
        raise ValueError("Provider configuration payload must be a JSON object.")

    existing = _load_raw_provider_config(data_dir)
    prov = str(payload.get("provider") or existing["provider"]).strip().lower()
    if prov not in PROVIDER_PRESETS:
        raise ValueError(f"Unsupported provider {prov!r}. Must be one of: {', '.join(VALID_PROVIDERS)}.")

    pinfo = PROVIDER_PRESETS[prov]
    provider_changed = prov != existing["provider"]

    if payload.get("clear_key"):
        api_key = ""
    elif "api_key" in payload and isinstance(payload["api_key"], str) and payload["api_key"].strip():
        api_key = payload["api_key"].strip()
    elif provider_changed:
        # Switching providers without supplying a new key clears the previous provider's key
        # so an Anthropic key is never accidentally sent to OpenAI/Gemini/custom endpoints.
        api_key = ""
    else:
        api_key = existing["api_key"]

    raw_model = str(payload.get("model") or "").strip()
    if raw_model:
        model = raw_model
    elif provider_changed:
        model = str(pinfo["default_model"])
    else:
        model = existing["model"] or str(pinfo["default_model"])

    if "base_url" in payload:
        raw_base = str(payload.get("base_url") or "").strip()
        base_url = _validate_base_url(raw_base, prov)
    elif provider_changed:
        base_url = str(pinfo["default_base_url"])
    else:
        base_url = _validate_base_url(existing["base_url"], prov)

    to_write = {
        "provider": prov,
        "api_key": api_key,
        "model": model,
        "base_url": base_url,
    }

    cfg_dir = _resolve_data_dir(data_dir)
    cfg_dir.mkdir(parents=True, exist_ok=True)
    target = cfg_dir / PROVIDER_CONFIG_FILENAME
    tmp = cfg_dir / f"{PROVIDER_CONFIG_FILENAME}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp"
    encoded = json.dumps(to_write, indent=2)

    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(encoded)
    except Exception:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise

    if os.name == "posix":
        with contextlib.suppress(OSError):
            os.chmod(str(tmp), 0o600)
    os.replace(str(tmp), str(target))
    if os.name == "posix":
        with contextlib.suppress(OSError):
            os.chmod(str(target), 0o600)

    return get_public_provider_config(data_dir)


# ---------------------------------------------------------------------------
# Tool Discovery, Plan Mode Filtering & Lean JSON Schema Builder
# ---------------------------------------------------------------------------


def is_plan_mode_active() -> bool:
    """Return True when Board Planning Mode's read-only write-lock is active."""
    try:
        return bool(get_plan_mode_state().get("active", False))
    except Exception:
        return False


def _effective_mutating_tools() -> frozenset[str]:
    names = set(MUTATING_KICAD_TOOLS)
    try:
        from tools.consolidated import CONSOLIDATED_MUTATING_TOOLS  # type: ignore[import-not-found]

        names.update(CONSOLIDATED_MUTATING_TOOLS)
    except Exception:
        pass
    return frozenset(names)


def _effective_mutating_schematic_tools() -> frozenset[str]:
    names = set(MUTATING_SCHEMATIC_TOOLS)
    try:
        from tools.consolidated import CONSOLIDATED_MUTATING_SCHEMATIC_TOOLS  # type: ignore[import-not-found]

        names.update(CONSOLIDATED_MUTATING_SCHEMATIC_TOOLS)
    except Exception:
        pass
    return frozenset(names)


def _effective_planning_safe_tools() -> frozenset[str]:
    names = set(PLANNING_SAFE_TOOLS)
    try:
        from tools.consolidated import CONSOLIDATED_PLANNING_SAFE_TOOLS  # type: ignore[import-not-found]

        names.update(CONSOLIDATED_PLANNING_SAFE_TOOLS)
    except Exception:
        pass
    return frozenset(names)


def is_tool_mutating(fn_name: str, fn: Callable[..., Any] | None = None) -> bool:
    """Determine whether a tool modifies PCB or schematic state (blocked in Plan Mode)."""
    if fn_name in _effective_planning_safe_tools():
        return False
    if fn_name in _effective_mutating_tools():
        return True
    if fn is not None and bool(getattr(fn, "_is_mutating", False)):
        return True
    return False


def _load_default_tools() -> list[Callable[..., Any]]:
    """Prefer consolidated tool suite if present, otherwise fall back to `tools.ALL_TOOLS`."""
    try:
        from tools.consolidated import CONSOLIDATED_TOOLS  # type: ignore[import-not-found]

        if CONSOLIDATED_TOOLS:
            return list(CONSOLIDATED_TOOLS)
    except Exception:
        pass
    from tools import ALL_TOOLS

    return list(ALL_TOOLS)


def _strip_optional_type(annotation: Any) -> Any:
    """Unwrap `Optional[T]` / `T | None` into `T` for lean, cross-provider JSON schemas."""
    origin = get_origin(annotation)
    if origin is None:
        return annotation
    args = get_args(annotation)
    if type(None) in args:
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return non_none[0]
    return annotation


def _slim_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Strip Pydantic metadata (`title`, `outputSchema`, nullable `anyOf` wrappers) while preserving valid JSON Schema."""
    out: dict[str, Any] = {}
    for k, v in schema.items():
        if k == "title" and isinstance(v, str):
            continue
        if k == "outputSchema":
            continue
        if k == "properties" and isinstance(v, dict):
            out[k] = {
                pk: (_slim_schema(pv) if isinstance(pv, dict) else pv)
                for pk, pv in v.items()
            }
        elif isinstance(v, dict):
            out[k] = _slim_schema(v)
        elif isinstance(v, list):
            out[k] = [_slim_schema(x) if isinstance(x, dict) else x for x in v]
        else:
            out[k] = v

    any_of = out.get("anyOf")
    if isinstance(any_of, list) and {"type": "null"} in any_of:
        non_null = [b for b in any_of if b != {"type": "null"}]
        if len(non_null) == 1 and isinstance(non_null[0], dict):
            branch = dict(non_null[0])
            del out["anyOf"]
            for bk, bv in branch.items():
                out.setdefault(bk, bv)
    return out


def _annotation_to_json_schema(annotation: Any) -> dict[str, Any]:
    if annotation is inspect.Parameter.empty or annotation is Any:
        return {"type": "string"}
    unwrapped = _strip_optional_type(annotation)
    if unwrapped is Any:
        return {"type": "string"}
    try:
        raw = TypeAdapter(unwrapped).json_schema()
        if isinstance(raw, dict):
            slim = _slim_schema(raw)
            # Remove top-level $defs by inlining simple cases or falling back safely
            if "$defs" in slim:
                defs = slim.pop("$defs")
                slim = _inline_refs(slim, defs)
            return slim
    except Exception:
        pass
    if unwrapped is bool:
        return {"type": "boolean"}
    if unwrapped is int:
        return {"type": "integer"}
    if unwrapped is float:
        return {"type": "number"}
    if unwrapped is str:
        return {"type": "string"}
    origin = get_origin(unwrapped)
    if origin in (list, tuple, set):
        elem_args = get_args(unwrapped)
        item_schema = _annotation_to_json_schema(elem_args[0]) if elem_args else {"type": "string"}
        return {"type": "array", "items": item_schema}
    if origin is dict:
        return {"type": "object"}
    return {"type": "string"}


def _inline_refs(node: Any, defs: dict[str, Any], depth: int = 0) -> Any:
    if depth > 6:
        return {"type": "object"}
    if isinstance(node, dict):
        if "$ref" in node and isinstance(node["$ref"], str):
            ref_name = node["$ref"].rsplit("/", 1)[-1]
            target = defs.get(ref_name)
            if isinstance(target, dict):
                return _inline_refs(_slim_schema(target), defs, depth + 1)
            return {"type": "object"}
        return {k: _inline_refs(v, defs, depth + 1) for k, v in node.items()}
    if isinstance(node, list):
        return [_inline_refs(x, defs, depth + 1) for x in node]
    return node


def build_tool_schema(fn: Callable[..., Any]) -> dict[str, Any]:
    """Build a lean canonical tool definition `{name, description, parameters}` from a Python callable."""
    sig = inspect.signature(fn)
    try:
        hints = get_type_hints(fn)
    except Exception:
        hints = {}

    properties: dict[str, Any] = {}
    required: list[str] = []

    for pname, param in sig.parameters.items():
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        ann = hints.get(pname, param.annotation)
        pschema = _annotation_to_json_schema(ann)
        if param.default is inspect.Parameter.empty:
            required.append(pname)
        else:
            if param.default is not None and isinstance(param.default, (str, int, float, bool)):
                pschema.setdefault("default", param.default)
        properties[pname] = pschema

    params_schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
    }
    if required:
        params_schema["required"] = required

    doc = inspect.cleandoc(fn.__doc__ or fn.__name__)
    return {
        "name": fn.__name__,
        "description": doc,
        "parameters": _slim_schema(params_schema),
    }


def _sanitize_schema_for_gemini(schema: dict[str, Any]) -> dict[str, Any]:
    """Convert JSON Schema to Gemini `v1beta` `functionDeclarations` subset."""
    if not isinstance(schema, dict):
        return {"type": "STRING"}

    out: dict[str, Any] = {}
    raw_type = schema.get("type")
    if isinstance(raw_type, list):
        non_null = [t for t in raw_type if t != "null"]
        raw_type = non_null[0] if non_null else "string"
        if "null" in schema.get("type", []):
            out["nullable"] = True
    if not isinstance(raw_type, str):
        raw_type = "object" if "properties" in schema else "string"

    out["type"] = raw_type.lower()
    if "description" in schema and isinstance(schema["description"], str):
        out["description"] = schema["description"]
    if "enum" in schema and isinstance(schema["enum"], list):
        out["enum"] = [str(x) for x in schema["enum"]]

    if out["type"] == "object":
        props = schema.get("properties")
        if isinstance(props, dict):
            out["properties"] = {
                pk: _sanitize_schema_for_gemini(pv)
                for pk, pv in props.items()
                if isinstance(pv, dict)
            }
        else:
            out["properties"] = {}
        req = schema.get("required")
        if isinstance(req, list) and req:
            out["required"] = [str(r) for r in req if r in out["properties"]]
    elif out["type"] == "array":
        items = schema.get("items")
        out["items"] = _sanitize_schema_for_gemini(items) if isinstance(items, dict) else {"type": "string"}
    return out


def build_tool_schemas(
    tools_list: list[Callable[..., Any]] | None = None,
    *,
    plan_mode: bool | None = None,
    wire_format: str = "canonical",
    tool_allowlist: set[str] | frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    """Build lean tool schemas filtered for Plan Mode / allowlist and formatted for the target provider.

    `wire_format`: `"canonical" | "anthropic" | "openai" | "openai_compatible" | "trustedrouter" | "martllm" | "gemini"`.
    """
    fns = list(tools_list) if tools_list is not None else _load_default_tools()
    if tool_allowlist is not None:
        allow_set = set(tool_allowlist)
        fns = [fn for fn in fns if fn.__name__ in allow_set]
    in_plan = is_plan_mode_active() if plan_mode is None else bool(plan_mode)

    canonical: list[dict[str, Any]] = []
    for fn in fns:
        if in_plan and is_tool_mutating(fn.__name__, fn):
            continue
        canonical.append(build_tool_schema(fn))

    if wire_format == "canonical":
        return canonical
    if wire_format == "anthropic":
        return [
            {
                "name": t["name"],
                "description": t["description"],
                "input_schema": t["parameters"],
            }
            for t in canonical
        ]
    if wire_format in OPENAI_WIRE_PROVIDERS:
        return [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["parameters"],
                },
            }
            for t in canonical
        ]
    if wire_format == "gemini":
        decls = []
        for t in canonical:
            params = _sanitize_schema_for_gemini(t["parameters"])
            decl: dict[str, Any] = {
                "name": t["name"],
                "description": t["description"],
            }
            if params.get("properties"):
                decl["parameters"] = params
            decls.append(decl)
        return decls
    raise ValueError(f"Unknown wire_format: {wire_format!r}")


# ---------------------------------------------------------------------------
# Tool Result Serialization & In-Process Execution
# ---------------------------------------------------------------------------


def _serialize_tool_result(raw: Any) -> str:
    """Serialize Python/MCP tool output into a bounded string for LLM tool_result payloads."""
    if isinstance(raw, str):
        out = raw
    elif isinstance(raw, (dict, int, float, bool)) or raw is None:
        out = json.dumps(raw, default=str)
    elif isinstance(raw, (list, tuple)):
        # Handle MCP content lists ([TextContent, ImageContent, ...]) cleanly
        parts: list[Any] = []
        for item in raw:
            if hasattr(item, "text") and isinstance(getattr(item, "text"), str):
                parts.append(item.text)
            elif hasattr(item, "data") and hasattr(item, "mimeType"):
                parts.append(json.dumps({"image": True, "mimeType": getattr(item, "mimeType", "image/png")}))
            elif isinstance(item, str):
                parts.append(item)
            else:
                parts.append(json.dumps(item, default=str))
        out = "\n".join(parts) if all(isinstance(p, str) for p in parts) else json.dumps(parts, default=str)
    else:
        out = str(raw)

    if len(out) > MAX_TOOL_RESULT_CHARS:
        out = out[:MAX_TOOL_RESULT_CHARS] + "\n...[truncated]"
    return out


def _writes_schematic_now(fn: Callable[..., Any], kwargs: dict[str, Any]) -> bool:
    if fn.__name__ == "apply_pin_swaps":
        try:
            bound = inspect.signature(fn).bind_partial(**kwargs)
            bound.apply_defaults()
            return bool(bound.arguments.get("update_schematic")) and not bool(bound.arguments.get("stage_schematic"))
        except TypeError:
            return True
    if fn.__name__ == "pin_swaps":
        act = str(kwargs.get("action") or "").strip().lower()
        if act != "apply":
            return False
        return bool(kwargs.get("update_schematic")) and not bool(kwargs.get("stage_schematic", True))
    return True


_STDOUT_REDIRECT_LOCK = threading.Lock()
_STDOUT_REDIRECT_DEPTH = 0
_STDOUT_REDIRECT_ORIG: Any = None


@contextlib.contextmanager
def _redirect_stdout_safe():
    """Thread-safe refcounted `sys.stdout -> sys.stderr` redirect for concurrent read-only tool calls."""
    global _STDOUT_REDIRECT_DEPTH, _STDOUT_REDIRECT_ORIG
    with _STDOUT_REDIRECT_LOCK:
        if _STDOUT_REDIRECT_DEPTH == 0:
            _STDOUT_REDIRECT_ORIG = sys.stdout
            sys.stdout = sys.stderr
        _STDOUT_REDIRECT_DEPTH += 1
    try:
        yield
    finally:
        with _STDOUT_REDIRECT_LOCK:
            _STDOUT_REDIRECT_DEPTH -= 1
            if _STDOUT_REDIRECT_DEPTH == 0 and _STDOUT_REDIRECT_ORIG is not None:
                sys.stdout = _STDOUT_REDIRECT_ORIG
                _STDOUT_REDIRECT_ORIG = None


def _execute_tool_sync(
    fn_name: str,
    fn: Callable[..., Any],
    arguments: dict[str, Any],
) -> tuple[str, dict[str, Any], bool]:
    """Execute one KiCad tool synchronously with Plan Mode guard and before/after snapshot diffing.

    Returns `(serialized_result_str, revert_payload, is_error)`.
    """
    is_mut = is_tool_mutating(fn_name, fn)
    if is_mut and is_plan_mode_active():
        blocked = json.dumps(
            {
                "status": "blocked_in_plan_mode",
                "tool": fn_name,
                "error": (
                    f"Board Planning Mode is active (read-only): `{fn_name}` cannot modify the board or schematic "
                    f"until the user approves and switches out of Plan Mode. Use `analyze_board_for_planning`, "
                    f"`save_board_plan`, `render_floorplan_plan`, `preview_floorplan_overlay`, or read-only inspection/"
                    f"highlighting tools while planning."
                ),
            },
            indent=2,
        )
        return blocked, {}, True

    call_kwargs = dict(arguments) if isinstance(arguments, dict) else {}
    is_sch = fn_name in _effective_mutating_schematic_tools()
    before_sch = capture_schematic_snapshot() if is_sch else {}
    sch_notes: list[str] = []
    if is_sch and _writes_schematic_now(fn, call_kwargs):
        try:
            sch_notes = check_schematic_writable(list(before_sch.keys()))
        except SchematicGuardError as exc:
            return json.dumps(guard_error_payload(exc), indent=2), {}, True

    before_pcb = None
    if is_mut and not (is_sch and fn_name not in ("apply_pin_swaps", "pin_swaps")):
        before_pcb = capture_board_snapshot()

    is_err = False
    try:
        with _redirect_stdout_safe():
            raw_result = fn(**call_kwargs)
    except SchematicGuardError as exc:
        raw_result = json.dumps(guard_error_payload(exc), indent=2)
        is_err = True
    except Exception as exc:
        if "busy" in str(exc).lower():
            raw_result = json.dumps(
                {
                    "status": "error",
                    "error": (
                        "KiCad PCB Editor is currently busy (an active interactive tool or modal dialog is open). "
                        "Click the PCB canvas, press Esc (or close any open dialog), and retry."
                    ),
                },
                indent=2,
            )
        else:
            raw_result = json.dumps({"status": "error", "tool": fn_name, "error": str(exc)}, indent=2)
        is_err = True

    rev: dict[str, Any] = {}
    if before_pcb is not None:
        after_pcb = capture_board_snapshot()
        rev = compute_revert_payload(before_pcb, after_pcb)
    if is_sch:
        after_sch = capture_schematic_snapshot()
        sch_rev = compute_schematic_revert(before_sch, after_sch)
        if sch_rev:
            rev["schematic_files"] = sch_rev
            rev["schematic_after_hashes"] = {
                p: hashlib.sha256(after_sch[p].encode("utf-8")).hexdigest()
                for p in sch_rev
                if p in after_sch
            }

    result_str = _serialize_tool_result(raw_result)
    if rev.get("schematic_files") and sch_notes:
        try:
            parsed = json.loads(result_str)
            if isinstance(parsed, dict):
                parsed.setdefault("schematic_editor_notes", sch_notes)
                result_str = json.dumps(parsed, separators=(",", ":"))
        except ValueError:
            pass

    return result_str, rev, is_err


# ---------------------------------------------------------------------------
# 6-Provider Direct HTTP Client (`anthropic`, `openai`, `gemini`, `openai_compatible`, `trustedrouter`, `martllm`)
# ---------------------------------------------------------------------------


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    reasoning: str = ""
    raw_assistant_message: Any = None
    stop_reason: str = ""


class ProviderAPIError(RuntimeError):
    """Actionable provider HTTP/network error with secrets redacted."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _extract_error_detail(resp: requests.Response, api_key: str) -> str:
    detail = ""
    try:
        body = resp.json()
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict):
                detail = str(err.get("message") or err.get("status") or err.get("type") or "")
            elif isinstance(err, str):
                detail = err
            elif body.get("message"):
                detail = str(body["message"])
    except Exception:
        detail = (resp.text or "").strip()[:300]
    detail = _redact_secret(detail.strip(), api_key)
    return detail[:320]


def _raise_for_provider_status(resp: requests.Response, provider: str, model: str, api_key: str) -> None:
    if 200 <= resp.status_code < 300:
        return
    code = resp.status_code
    detail = _extract_error_detail(resp, api_key)
    suffix = f" ({detail})" if detail else ""
    if code in (401, 403):
        raise ProviderAPIError(
            f"Authentication failed (HTTP {code}) for {provider}. Check your API key in ⚙ API Settings.{suffix}",
            status_code=code,
        )
    if code == 429:
        raise ProviderAPIError(
            f"Rate limit or quota exceeded (HTTP 429) for {provider}. Wait briefly or check billing/quota.{suffix}",
            status_code=code,
        )
    if code >= 500:
        raise ProviderAPIError(
            f"Provider server error (HTTP {code}) from {provider}. Please retry shortly.{suffix}",
            status_code=code,
        )
    raise ProviderAPIError(
        f"API error (HTTP {code}) from {provider} ({model}){suffix}",
        status_code=code,
    )


_MODEL_LIST_CACHE: dict[str, tuple[float, list[dict[str, str]]]] = {}


def list_provider_models(provider: str) -> list[dict[str, str]]:
    """Return `[{id, label}]` of a provider's tool-calling models from its public list (sends no API key)."""
    preset = PROVIDER_PRESETS.get(provider) or {}
    url = str(preset.get("models_url") or "")
    if not url:
        return []
    cached = _MODEL_LIST_CACHE.get(provider)
    if cached and time.monotonic() - cached[0] < MODEL_LIST_TTL_S:
        return cached[1]

    try:
        resp = requests.get(
            url,
            headers={"X-Title": "KiCad Pilot"},
            timeout=(DEFAULT_CONNECT_TIMEOUT_S, MODEL_LIST_READ_TIMEOUT_S),
        )
    except requests.RequestException as exc:
        raise ProviderAPIError(f"Network error loading models from {provider}: {exc}") from exc
    _raise_for_provider_status(resp, provider, "model list", "")
    try:
        data = resp.json()
    except ValueError as exc:
        raise ProviderAPIError(f"Invalid model list from {provider}.") from exc

    rows = data.get("data") if isinstance(data, dict) else None
    models = [
        {"id": str(m["id"]), "label": str(m.get("name") or m.get("display_name") or m["id"])}
        for m in (rows if isinstance(rows, list) else [])
        if isinstance(m, dict) and m.get("id") and "tools" in (m.get("supported_parameters") or [])
    ]
    if not models:
        raise ProviderAPIError(f"Invalid model list from {provider}.")
    _MODEL_LIST_CACHE[provider] = (time.monotonic(), models)
    return models


def _post_json_sync(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    *,
    provider: str,
    model: str,
    api_key: str,
    params: dict[str, str] | None = None,
) -> dict[str, Any]:
    try:
        resp = requests.post(
            url,
            headers=headers,
            params=params,
            json=payload,
            timeout=(DEFAULT_CONNECT_TIMEOUT_S, DEFAULT_READ_TIMEOUT_S),
        )
    except requests.Timeout as exc:
        raise ProviderAPIError(
            f"Request to {provider} timed out after {DEFAULT_READ_TIMEOUT_S}s. Try again or use a faster model."
        ) from exc
    except requests.RequestException as exc:
        clean = _redact_secret(str(exc), api_key)
        raise ProviderAPIError(f"Network error contacting {provider}: {clean}") from exc

    _raise_for_provider_status(resp, provider, model, api_key)
    try:
        data = resp.json()
    except ValueError as exc:
        raise ProviderAPIError(f"Invalid JSON response from {provider}.") from exc
    if not isinstance(data, dict):
        raise ProviderAPIError(f"Unexpected response payload from {provider}.")
    return data


def _call_anthropic_sync(
    *,
    api_key: str,
    model: str,
    base_url: str,
    system_prompt: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> LLMResponse:
    url = f"{base_url.rstrip('/')}/messages"
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": 4096,
        "messages": messages,
    }
    if system_prompt:
        payload["system"] = system_prompt
    if tools:
        payload["tools"] = tools

    data = _post_json_sync(url, headers, payload, provider="anthropic", model=model, api_key=api_key)
    content = data.get("content") or []
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls: list[ToolCall] = []

    for block in content:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text" and isinstance(block.get("text"), str):
            text_parts.append(block["text"])
        elif btype == "thinking" and isinstance(block.get("thinking"), str):
            reasoning_parts.append(block["thinking"])
        elif btype == "tool_use":
            t_in = block.get("input")
            tool_calls.append(
                ToolCall(
                    id=str(block.get("id") or f"toolu_{uuid.uuid4().hex[:8]}"),
                    name=str(block.get("name") or ""),
                    arguments=t_in if isinstance(t_in, dict) else {},
                )
            )

    return LLMResponse(
        text="".join(text_parts),
        tool_calls=tool_calls,
        reasoning="".join(reasoning_parts),
        raw_assistant_message={"role": "assistant", "content": content},
        stop_reason=str(data.get("stop_reason") or ""),
    )


def _call_openai_sync(
    *,
    provider: str,
    api_key: str,
    model: str,
    base_url: str,
    system_prompt: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> LLMResponse:
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if "openrouter.ai" in base_url.lower():
        headers["HTTP-Referer"] = "https://kicad-pilot.local"
        headers["X-Title"] = "KiCad Pilot"
    elif provider == "trustedrouter":
        headers["X-Title"] = "KiCad Pilot"
        # Leave out `tool_choice` for models that do not list it, instead of refusing the request.
        headers["X-TrustedRouter-Lenient"] = "true"
    elif provider == "martllm":
        headers["X-Title"] = "KiCad Pilot"

    wire_msgs: list[dict[str, Any]] = []
    if system_prompt:
        wire_msgs.append({"role": "system", "content": system_prompt})
    wire_msgs.extend(messages)

    payload: dict[str, Any] = {
        "model": model,
        "messages": wire_msgs,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    data = _post_json_sync(url, headers, payload, provider=provider, model=model, api_key=api_key)
    choices = data.get("choices") or []
    choice = choices[0] if choices and isinstance(choices[0], dict) else {}
    msg = choice.get("message") if isinstance(choice.get("message"), dict) else {}

    content = msg.get("content")
    text = content if isinstance(content, str) else ""
    reasoning = ""
    for rk in ("reasoning_content", "reasoning"):
        if isinstance(msg.get(rk), str) and msg.get(rk):
            reasoning = msg[rk]
            break

    raw_tool_calls = msg.get("tool_calls") or []
    tool_calls: list[ToolCall] = []
    for idx, tc in enumerate(raw_tool_calls):
        if not isinstance(tc, dict):
            continue
        fn_obj = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        raw_args = fn_obj.get("arguments")
        parsed_args: dict[str, Any] = {}
        if isinstance(raw_args, dict):
            parsed_args = raw_args
        elif isinstance(raw_args, str) and raw_args.strip():
            try:
                loaded = json.loads(raw_args)
                if isinstance(loaded, dict):
                    parsed_args = loaded
            except ValueError:
                parsed_args = {}
        tool_calls.append(
            ToolCall(
                id=str(tc.get("id") or f"call_{idx}_{uuid.uuid4().hex[:6]}"),
                name=str(fn_obj.get("name") or ""),
                arguments=parsed_args,
            )
        )

    assistant_entry: dict[str, Any] = {"role": "assistant", "content": text if text else None}
    if raw_tool_calls:
        assistant_entry["tool_calls"] = raw_tool_calls

    return LLMResponse(
        text=text,
        tool_calls=tool_calls,
        reasoning=reasoning,
        raw_assistant_message=assistant_entry,
        stop_reason=str(choice.get("finish_reason") or ""),
    )


def _call_gemini_sync(
    *,
    api_key: str,
    model: str,
    base_url: str,
    system_prompt: str,
    contents: list[dict[str, Any]],
    function_declarations: list[dict[str, Any]],
) -> LLMResponse:
    encoded_model = urllib.parse.quote(model, safe="")
    url = f"{base_url.rstrip('/')}/models/{encoded_model}:generateContent"
    headers = {"Content-Type": "application/json"}
    payload: dict[str, Any] = {"contents": contents}
    if system_prompt:
        payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}
    if function_declarations:
        payload["tools"] = [{"functionDeclarations": function_declarations}]

    data = _post_json_sync(
        url,
        headers,
        payload,
        provider="gemini",
        model=model,
        api_key=api_key,
        params={"key": api_key},
    )
    candidates = data.get("candidates") or []
    cand = candidates[0] if candidates and isinstance(candidates[0], dict) else {}
    content = cand.get("content") if isinstance(cand.get("content"), dict) else {}
    parts = content.get("parts") if isinstance(content.get("parts"), list) else []

    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls: list[ToolCall] = []

    for idx, part in enumerate(parts):
        if not isinstance(part, dict):
            continue
        if isinstance(part.get("text"), str):
            if part.get("thought"):
                reasoning_parts.append(part["text"])
            else:
                text_parts.append(part["text"])
        if isinstance(part.get("functionCall"), dict):
            fc = part["functionCall"]
            fc_args = fc.get("args")
            tool_calls.append(
                ToolCall(
                    id=str(fc.get("id") or f"gemini_call_{idx}_{uuid.uuid4().hex[:6]}"),
                    name=str(fc.get("name") or ""),
                    arguments=fc_args if isinstance(fc_args, dict) else {},
                )
            )

    return LLMResponse(
        text="".join(text_parts),
        tool_calls=tool_calls,
        reasoning="".join(reasoning_parts),
        raw_assistant_message={"role": "model", "parts": parts},
        stop_reason=str(cand.get("finishReason") or ""),
    )


def _format_gemini_tool_response(result_str: str) -> dict[str, Any]:
    try:
        parsed = json.loads(result_str)
        if isinstance(parsed, dict):
            return parsed
        return {"result": parsed}
    except ValueError:
        return {"result": result_str}


def _build_prior_history(convo: dict[str, Any], assistant_msg: dict[str, Any], prompt: str, provider: str) -> list[dict[str, Any]]:
    """Convert stored KiCad Pilot conversation history into provider-native message list."""
    raw_msgs = list(convo.get("messages") or [])
    # Strip trailing current assistant_msg and the corresponding latest user_msg (replaced by `prompt`)
    if raw_msgs and raw_msgs[-1] is assistant_msg:
        raw_msgs = raw_msgs[:-1]
    if raw_msgs and raw_msgs[-1].get("role") == "user":
        raw_msgs = raw_msgs[:-1]

    prior = [
        m for m in raw_msgs[-MAX_HISTORY_MESSAGES:]
        if isinstance(m, dict) and m.get("role") in ("user", "assistant") and str(m.get("text") or "").strip()
    ]

    if provider == "gemini":
        contents: list[dict[str, Any]] = []
        for m in prior:
            role = "model" if m["role"] == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": str(m["text"])}]})
        contents.append({"role": "user", "parts": [{"text": prompt}]})
        return contents

    messages: list[dict[str, Any]] = []
    for m in prior:
        messages.append({"role": m["role"], "content": str(m["text"])})
    messages.append({"role": "user", "content": prompt})
    return messages


# ---------------------------------------------------------------------------
# Multi-Turn AgentRunner & SSE Streamer
# ---------------------------------------------------------------------------


class AgentRunner:
    """In-process Direct API / BYOK multi-turn agent loop."""

    def __init__(
        self,
        *,
        data_dir: Path | str | None = None,
        tools: list[Callable[..., Any]] | None = None,
        max_turns: int = DEFAULT_MAX_TURNS,
        tool_verb_label: Callable[[str, dict[str, Any]], str] | None = None,
    ) -> None:
        self.data_dir = _resolve_data_dir(data_dir)
        self._tools_override = tools
        self.max_turns = max(1, int(max_turns))
        self.tool_verb_label = tool_verb_label

    async def stream(
        self,
        convo: dict[str, Any],
        assistant_msg: dict[str, Any],
        prompt: str,
        model: str | None = None,
        *,
        system_prompt: str = "",
        is_cancelled: Callable[[], bool] | None = None,
        on_board_change: Callable[[str, dict[str, Any], dict[str, Any]], list[dict[str, Any]] | None] | None = None,
        max_turns: int | None = None,
        fast_mode: bool = False,
        tool_allowlist: set[str] | frozenset[str] | None = None,
    ) -> AsyncIterator[str]:
        cancel_fn = is_cancelled or (lambda: False)
        if max_turns is not None:
            turns_limit = max(1, int(max_turns))
        elif fast_mode:
            turns_limit = max(1, min(int(self.max_turns), FAST_MODE_MAX_TURNS))
        else:
            turns_limit = max(1, int(self.max_turns))

        raw_cfg = _load_raw_provider_config(self.data_dir)
        provider = raw_cfg["provider"]
        eff_model = (model or "").strip() or raw_cfg["model"]
        base_url = raw_cfg["base_url"]
        api_key, _ = _resolve_effective_key(raw_cfg)

        if not api_key and not (provider == "openai_compatible" and _is_localhost_url(base_url)):
            prov_label = PROVIDER_PRESETS[provider]["label"]
            err_msg = f"No API key configured for {prov_label}. Click ⚙ API in the top bar to add your key."
            yield f"data: {json.dumps({'type': 'error', 'text': err_msg})}\n\n"
            return

        all_fns = list(self._tools_override) if self._tools_override is not None else _load_default_tools()
        eff_allowlist: set[str] | frozenset[str] | None = (
            set(tool_allowlist)
            if tool_allowlist is not None
            else (FAST_MODE_TOOL_ALLOWLIST if fast_mode else None)
        )
        active_fns = [fn for fn in all_fns if eff_allowlist is None or fn.__name__ in eff_allowlist]
        tool_map: dict[str, Callable[..., Any]] = {fn.__name__: fn for fn in active_fns}

        plan_active = is_plan_mode_active()
        tool_schemas = build_tool_schemas(
            active_fns,
            plan_mode=plan_active,
            wire_format=provider,
            tool_allowlist=eff_allowlist,
        )
        messages = _build_prior_history(convo, assistant_msg, prompt, provider)

        assistant_msg.setdefault("text", "")
        assistant_msg.setdefault("reasoning", "")
        assistant_msg.setdefault("steps", [])
        convo.setdefault("changes", [])

        for _turn in range(turns_limit):
            if cancel_fn():
                return

            try:
                if provider == "anthropic":
                    resp = await asyncio.to_thread(
                        _call_anthropic_sync,
                        api_key=api_key,
                        model=eff_model,
                        base_url=base_url,
                        system_prompt=system_prompt,
                        messages=messages,
                        tools=tool_schemas,
                    )
                elif provider in OPENAI_WIRE_PROVIDERS:
                    resp = await asyncio.to_thread(
                        _call_openai_sync,
                        provider=provider,
                        api_key=api_key,
                        model=eff_model,
                        base_url=base_url,
                        system_prompt=system_prompt,
                        messages=messages,
                        tools=tool_schemas,
                    )
                elif provider == "gemini":
                    resp = await asyncio.to_thread(
                        _call_gemini_sync,
                        api_key=api_key,
                        model=eff_model,
                        base_url=base_url,
                        system_prompt=system_prompt,
                        contents=messages,
                        function_declarations=tool_schemas,
                    )
                else:
                    yield f"data: {json.dumps({'type': 'error', 'text': f'Unsupported provider: {provider}'})}\n\n"
                    return
            except ProviderAPIError as exc:
                yield f"data: {json.dumps({'type': 'error', 'text': str(exc)})}\n\n"
                return
            except Exception as exc:
                clean = _redact_secret(str(exc), api_key)
                yield f"data: {json.dumps({'type': 'error', 'text': f'Direct API error: {clean}'})}\n\n"
                return

            if cancel_fn():
                return

            if resp.reasoning:
                assistant_msg["reasoning"] = (assistant_msg.get("reasoning") or "") + resp.reasoning
                snippet = resp.reasoning.strip().splitlines()[-1][:70] if resp.reasoning.strip() else "Reasoning..."
                yield f"data: {json.dumps({'type': 'reasoning', 'text': resp.reasoning, 'current': f'Thinking: {snippet}'})}\n\n"

            if resp.text:
                assistant_msg["text"] += resp.text
                yield f"data: {json.dumps({'type': 'token', 'text': resp.text})}\n\n"

            if not resp.tool_calls:
                return

            if resp.raw_assistant_message is not None:
                messages.append(resp.raw_assistant_message)

            tool_results_for_turn: list[tuple[ToolCall, str, bool]] = []
            # When the LLM requests multiple purely read-only tools in one turn, dispatch them
            # concurrently via asyncio.gather instead of awaiting them serially (2-4x faster discovery!).
            all_read_only = len(resp.tool_calls) > 1 and all(
                not is_tool_mutating(tc.name, tool_map.get(tc.name)) for tc in resp.tool_calls
            )

            if all_read_only:
                if cancel_fn():
                    return
                labels_batch: list[str] = []
                for tc in resp.tool_calls:
                    label = self.tool_verb_label(tc.name, tc.arguments) if self.tool_verb_label else tc.name
                    labels_batch.append(label)
                    assistant_msg["steps"].append(label)
                    yield f"data: {json.dumps({'type': 'activity', 'current': label, 'steps': list(assistant_msg['steps'])})}\n\n"

                async def _run_ro(tc_: ToolCall) -> tuple[str, dict[str, Any], bool]:
                    fn_ = tool_map.get(tc_.name)
                    if fn_ is None:
                        return json.dumps({"status": "error", "error": f"Unknown tool: {tc_.name}"}), {}, True
                    return await asyncio.to_thread(_execute_tool_sync, tc_.name, fn_, tc_.arguments)

                batch_outcomes = await asyncio.gather(*(_run_ro(tc) for tc in resp.tool_calls))
                if cancel_fn():
                    return

                for tc, label, (res_str, rev, is_err) in zip(resp.tool_calls, labels_batch, batch_outcomes):
                    step_status = "error" if is_err else "done"
                    yield f"data: {json.dumps({'type': 'step', 'tool': tc.name, 'label': label, 'status': step_status, 'steps': list(assistant_msg['steps'])})}\n\n"
                    tool_results_for_turn.append((tc, res_str, is_err))
            else:
                for tc in resp.tool_calls:
                    if cancel_fn():
                        return

                    label = self.tool_verb_label(tc.name, tc.arguments) if self.tool_verb_label else tc.name
                    assistant_msg["steps"].append(label)
                    yield f"data: {json.dumps({'type': 'activity', 'current': label, 'steps': list(assistant_msg['steps'])})}\n\n"

                    fn = tool_map.get(tc.name)
                    if fn is None:
                        res_str = json.dumps({"status": "error", "error": f"Unknown tool: {tc.name}"})
                        rev: dict[str, Any] = {}
                        is_err = True
                    else:
                        res_str, rev, is_err = await asyncio.to_thread(_execute_tool_sync, tc.name, fn, tc.arguments)

                    step_status = "error" if is_err else "done"
                    yield f"data: {json.dumps({'type': 'step', 'tool': tc.name, 'label': label, 'status': step_status, 'steps': list(assistant_msg['steps'])})}\n\n"

                    if has_revert_data(rev) or tc.name in METADATA_ONLY_MUTATING_TOOLS:
                        if on_board_change is not None:
                            pub_changes = on_board_change(tc.name, tc.arguments, rev)
                            if pub_changes is not None:
                                yield f"data: {json.dumps({'type': 'changes_updated', 'local_id': convo.get('local_id'), 'changes': pub_changes})}\n\n"
                        else:
                            ch = {
                                "id": str(uuid.uuid4())[:8],
                                "msg_id": assistant_msg.get("id"),
                                "tool": tc.name,
                                "badge": "Edit",
                                "label": label,
                                "refs": list((rev.get("fp_restore") or {}).keys()),
                                "nets": [],
                                "status": "pending",
                                "revert": rev,
                                "can_revert": has_revert_data(rev),
                            }
                            convo["changes"].append(ch)
                            pub_all = [{k: v for k, v in c.items() if k != "revert"} for c in convo["changes"]]
                            yield f"data: {json.dumps({'type': 'changes_updated', 'local_id': convo.get('local_id'), 'changes': pub_all})}\n\n"

                    tool_results_for_turn.append((tc, res_str, is_err))

            if provider == "anthropic":
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": tc.id,
                                "content": res_str,
                                **({"is_error": True} if is_err else {}),
                            }
                            for tc, res_str, is_err in tool_results_for_turn
                        ],
                    }
                )
            elif provider in OPENAI_WIRE_PROVIDERS:
                for tc, res_str, _is_err in tool_results_for_turn:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": res_str,
                        }
                    )
            elif provider == "gemini":
                messages.append(
                    {
                        "role": "user",
                        "parts": [
                            {
                                "functionResponse": {
                                    "name": tc.name,
                                    "response": _format_gemini_tool_response(res_str),
                                }
                            }
                            for tc, res_str, _is_err in tool_results_for_turn
                        ],
                    }
                )

        yield f"data: {json.dumps({'type': 'error', 'text': f'Reached maximum tool-calling turns ({turns_limit}). Send a follow-up message to continue.'})}\n\n"


async def stream_direct_api(
    convo: dict[str, Any],
    assistant_msg: dict[str, Any],
    prompt: str,
    model: str | None = None,
    *,
    system_prompt: str = "",
    data_dir: Path | str | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    on_board_change: Callable[[str, dict[str, Any], dict[str, Any]], list[dict[str, Any]] | None] | None = None,
    max_turns: int | None = None,
    tool_verb_label: Callable[[str, dict[str, Any]], str] | None = None,
    tools: list[Callable[..., Any]] | None = None,
    fast_mode: bool = False,
    tool_allowlist: set[str] | frozenset[str] | None = None,
) -> AsyncIterator[str]:
    """Convenience entry point used by `server.py` to stream a Direct API (BYOK) turn."""
    eff_max_turns = (
        max(1, int(max_turns))
        if max_turns is not None
        else (FAST_MODE_MAX_TURNS if fast_mode else DEFAULT_MAX_TURNS)
    )
    runner = AgentRunner(
        data_dir=data_dir,
        tools=tools,
        max_turns=eff_max_turns,
        tool_verb_label=tool_verb_label,
    )
    async for chunk in runner.stream(
        convo,
        assistant_msg,
        prompt,
        model,
        system_prompt=system_prompt,
        is_cancelled=is_cancelled,
        on_board_change=on_board_change,
        max_turns=eff_max_turns,
        fast_mode=fast_mode,
        tool_allowlist=tool_allowlist,
    ):
        yield chunk
