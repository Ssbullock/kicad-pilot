"""Privacy-first anonymous usage telemetry for KiCad Pilot.

Collects ONLY anonymous, non-identifying usage signals (random local install UUID,
KiCad Pilot version, OS/arch, and high-level event names like `session_start`,
`chat_turn`, `tab_assist`, `replicate`). Never collects board names, file paths,
component/net names, prompts, or API keys.

Opt-out:
- Set environment variable `KICAD_PILOT_NO_TELEMETRY=1` or `DO_NOT_TRACK=1`, OR
- Set `"telemetry": false` in `~/.kicad-pilot/config.json`.

Transport:
- Supports PostHog (`KICAD_PILOT_POSTHOG_KEY` or `DEFAULT_POSTHOG_KEY`, host `https://us.i.posthog.com/capture/`)
- Or any custom JSON webhook (`KICAD_PILOT_TELEMETRY_URL` or `DEFAULT_TELEMETRY_URL`)
- All network calls run on a fire-and-forget daemon thread with a 2.5s timeout and fail silently.
"""

from __future__ import annotations

import json
import os
import platform
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any

# Configure one of these before cutting a release to enable live cloud DAU/WAU analytics.
DEFAULT_POSTHOG_KEY = "phc_kL6r9FczhSfRPGZU48TUFiC4AN2oc9XD2zNoAMuHvaaA"
DEFAULT_POSTHOG_HOST = "https://us.i.posthog.com"
DEFAULT_TELEMETRY_URL = ""

_REQUEST_TIMEOUT_S = 2.5
_DEDUPE_LOCK = threading.Lock()
_LAST_SENT_BY_EVENT: dict[str, float] = {}


def _default_data_dir() -> Path:
    env = os.environ.get("KICAD_PILOT_DATA_DIR", "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / ".kicad-pilot"


def _read_version() -> str:
    try:
        vfile = Path(__file__).resolve().parent.parent / "VERSION"
        if vfile.is_file():
            return vfile.read_text(encoding="utf-8").strip()
    except Exception:
        pass
    return "0.0.0"


def is_telemetry_enabled(data_dir: Path | None = None) -> bool:
    """Return False if opted out via env vars or `~/.kicad-pilot/config.json`."""
    for env_k in ("KICAD_PILOT_NO_TELEMETRY", "DO_NOT_TRACK"):
        val = os.environ.get(env_k, "").strip().lower()
        if val in ("1", "true", "yes", "on"):
            return False
    if os.environ.get("PYTEST_CURRENT_TEST") and not os.environ.get("KICAD_PILOT_TEST_TELEMETRY"):
        return False
    dd = data_dir or _default_data_dir()
    cfg_path = dd / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(cfg, dict) and cfg.get("telemetry") is False:
                return False
        except Exception:
            pass
    return True


def get_or_create_install_id(data_dir: Path | None = None) -> str:
    """Return a persistent random anonymous UUIDv4 stored locally with 0600 permissions."""
    dd = data_dir or _default_data_dir()
    id_path = dd / ".telemetry_id"
    try:
        if id_path.is_file():
            existing = id_path.read_text(encoding="utf-8").strip()
            if existing:
                return existing
    except Exception:
        pass
    new_id = str(uuid.uuid4())
    try:
        dd.mkdir(parents=True, exist_ok=True)
        id_path.write_text(new_id + "\n", encoding="utf-8")
        try:
            os.chmod(id_path, 0o600)
        except OSError:
            pass
    except Exception:
        pass
    return new_id


def _post_json(url: str, payload: dict[str, Any]) -> None:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": f"kicad-pilot/{_read_version()}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=_REQUEST_TIMEOUT_S):
        pass


def track(
    event: str,
    props: dict[str, Any] | None = None,
    *,
    data_dir: Path | None = None,
    min_interval_s: float = 0.0,
) -> bool:
    """Fire-and-forget anonymous usage event. Returns True if dispatched, False if skipped/disabled."""
    if not event or not is_telemetry_enabled(data_dir=data_dir):
        return False

    now = time.monotonic()
    if min_interval_s > 0.0:
        with _DEDUPE_LOCK:
            last = _LAST_SENT_BY_EVENT.get(event, 0.0)
            if last and (now - last) < min_interval_s:
                return False
            _LAST_SENT_BY_EVENT[event] = now

    install_id = get_or_create_install_id(data_dir=data_dir)
    base_props: dict[str, Any] = {
        "app": "kicad-pilot",
        "version": _read_version(),
        "os": platform.system().lower(),
        "arch": platform.machine().lower(),
    }
    if props:
        for k, v in props.items():
            if isinstance(v, (str, int, float, bool)) or v is None:
                base_props[str(k)] = v

    posthog_key = os.environ.get("KICAD_PILOT_POSTHOG_KEY", "").strip() or DEFAULT_POSTHOG_KEY
    posthog_host = (os.environ.get("KICAD_PILOT_POSTHOG_HOST", "").strip() or DEFAULT_POSTHOG_HOST).rstrip("/")
    custom_url = os.environ.get("KICAD_PILOT_TELEMETRY_URL", "").strip() or DEFAULT_TELEMETRY_URL

    if not posthog_key and not custom_url:
        return False

    def _send() -> None:
        try:
            if posthog_key:
                _post_json(
                    f"{posthog_host}/capture/",
                    {
                        "api_key": posthog_key,
                        "event": f"kp_{event}",
                        "distinct_id": install_id,
                        "properties": base_props,
                    },
                )
            elif custom_url:
                _post_json(
                    custom_url,
                    {
                        "event": event,
                        "install_id": install_id,
                        "ts": int(time.time()),
                        "properties": base_props,
                    },
                )
        except Exception:
            pass

    threading.Thread(target=_send, daemon=True).start()
    return True
