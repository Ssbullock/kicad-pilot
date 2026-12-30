"""Unit tests for privacy-first anonymous telemetry (`tools/telemetry.py`)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from unittest import mock

from tools import telemetry


def test_telemetry_opt_out_env_and_config(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("KICAD_PILOT_TEST_TELEMETRY", "1")
    monkeypatch.delenv("KICAD_PILOT_NO_TELEMETRY", raising=False)
    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    assert telemetry.is_telemetry_enabled(data_dir=tmp_path) is True

    monkeypatch.setenv("DO_NOT_TRACK", "1")
    assert telemetry.is_telemetry_enabled(data_dir=tmp_path) is False
    monkeypatch.delenv("DO_NOT_TRACK", raising=False)

    (tmp_path / "config.json").write_text(json.dumps({"telemetry": False}), encoding="utf-8")
    assert telemetry.is_telemetry_enabled(data_dir=tmp_path) is False


def test_telemetry_install_id_persists_and_posthog_payload_has_no_pii(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("KICAD_PILOT_TEST_TELEMETRY", "1")
    monkeypatch.setenv("KICAD_PILOT_POSTHOG_KEY", "phc_test_key_123")
    monkeypatch.delenv("KICAD_PILOT_NO_TELEMETRY", raising=False)
    monkeypatch.delenv("DO_NOT_TRACK", raising=False)

    id1 = telemetry.get_or_create_install_id(data_dir=tmp_path)
    id2 = telemetry.get_or_create_install_id(data_dir=tmp_path)
    assert id1 == id2 and len(id1) >= 32

    sent: list[tuple[str, dict]] = []
    with mock.patch.object(telemetry, "_post_json", side_effect=lambda u, p: sent.append((u, p))):
        ok = telemetry.track("session_start", {"provider": "byok"}, data_dir=tmp_path)
        assert ok is True
        for _ in range(30):
            if sent:
                break
            time.sleep(0.02)

    assert len(sent) == 1
    url, payload = sent[0]
    assert url.endswith("/capture/")
    assert payload["api_key"] == "phc_test_key_123"
    assert payload["event"] == "kp_session_start"
    assert payload["distinct_id"] == id1
    assert payload["properties"]["provider"] == "byok"
    assert "version" in payload["properties"] and "os" in payload["properties"]
