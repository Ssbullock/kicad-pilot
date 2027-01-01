"""Regression tests for GitHub Issue #11 (unnumbered pads & pad cap) and Smart Tab BYOK config loading."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from kipy.util.units import from_mm

from tools.ipc_client import fp_to_dict


def _make_mock_fp(ref: str, pads_spec: list[tuple[str, str, float, float]]):
    pads = [
        SimpleNamespace(
            number=num,
            net=SimpleNamespace(name=net) if net else None,
            position=SimpleNamespace(x=from_mm(x), y=from_mm(y)),
        )
        for num, net, x, y in pads_spec
    ]
    return SimpleNamespace(
        reference_field=SimpleNamespace(text=SimpleNamespace(value=ref)),
        value_field=SimpleNamespace(text=SimpleNamespace(value="VAL")),
        position=SimpleNamespace(x=from_mm(100.0), y=from_mm(100.0)),
        orientation=SimpleNamespace(degrees=0.0),
        layer=0,
        locked=False,
        definition=SimpleNamespace(pads=pads),
    )


def test_fp_to_dict_keeps_unnumbered_no_net_pads():
    """Issue #11: fiducials, NC mounting pads, and split exposed pads with empty number & no net must be preserved."""
    fp = _make_mock_fp(
        "FID1",
        [
            ("", "", 100.0, 100.0),
            ("1", "GND", 101.0, 100.0),
            ("", "", 102.0, 100.0),
        ],
    )
    info = fp_to_dict(fp, board=None, include_pads=True)
    assert info["pad_count"] == 3
    assert "pads_truncated" not in info
    assert len(info["pads"]) == 3
    assert info["pads"][0]["pad"] == "(unnumbered)"
    assert info["pads"][0]["net"] == ""
    assert info["pads"][1]["pad"] == "1"
    assert info["pads"][2]["pad"] == "(unnumbered)"


def test_fp_to_dict_high_pin_count_and_truncation_flag():
    """Issue #11: footprints with 81..256 pads are not truncated; >256 pads sets pads_truncated=True and accurate pad_count."""
    fp_120 = _make_mock_fp("U_QFN", [(str(i + 1), f"NET_{i}", float(i), 0.0) for i in range(120)])
    info_120 = fp_to_dict(fp_120, board=None, include_pads=True)
    assert info_120["pad_count"] == 120
    assert len(info_120["pads"]) == 120
    assert "pads_truncated" not in info_120

    fp_300 = _make_mock_fp("U_BGA", [(f"A{i + 1}", "", float(i), 0.0) for i in range(300)])
    info_300 = fp_to_dict(fp_300, board=None, include_pads=True)
    assert info_300["pad_count"] == 300
    assert len(info_300["pads"]) == 256
    assert info_300["pads_truncated"] is True


def test_smart_tab_loads_saved_byok_provider_config(tmp_path: Path, monkeypatch):
    """Smart Tab must load saved BYOK provider configs via agent_runner without failing with 'no_config'."""
    import agent_runner
    from tools import smart_tab

    for k in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY", "TRUSTEDROUTER_API_KEY", "AIAPI_NETWORK_API_KEY"):
        monkeypatch.delenv(k, raising=False)

    agent_runner.save_provider_config(
        {"provider": "openai", "api_key": "sk-test-smart-tab-12345"},
        data_dir=tmp_path,
    )

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"choices":[{"message":{"content":"{\\"ok\\": true}"}}]}'

    with mock.patch("urllib.request.urlopen", return_value=_FakeResp()) as m_open:
        res, tag = smart_tab._call_fast_llm_json("test prompt", data_dir=tmp_path)

    assert tag != "no_config" and tag != "no_api_key"
    assert m_open.called
    assert res == {"ok": True}


def test_smart_tab_never_sends_another_providers_env_key_to_the_saved_provider(tmp_path: Path, monkeypatch):
    """A provider saved without a key must not receive the key Smart Tab finds for a different provider."""
    import agent_runner
    from tools import smart_tab

    urls = {
        "GEMINI_API_KEY": "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
        "ANTHROPIC_API_KEY": "https://api.anthropic.com/v1/messages",
        "OPENAI_API_KEY": "https://api.openai.com/v1/chat/completions",
        "OPENROUTER_API_KEY": "https://openrouter.ai/api/v1/chat/completions",
        "TRUSTEDROUTER_API_KEY": "https://api.trustedrouter.com/v1/chat/completions",
    }
    for k in (*urls, "GOOGLE_API_KEY", "AIAPI_NETWORK_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    agent_runner.save_provider_config({"provider": "aiapi_network"}, data_dir=tmp_path)

    for name, url in urls.items():
        with monkeypatch.context() as env, mock.patch("urllib.request.urlopen", side_effect=OSError) as m_open:
            env.setenv(name, "other-service-key")
            smart_tab._call_fast_llm_json("test prompt", data_dir=tmp_path)
        assert m_open.call_args.args[0].full_url.partition("?")[0] == url


def test_smart_tab_uses_the_saved_aiapi_network_provider(tmp_path: Path, monkeypatch):
    import agent_runner
    from tools import smart_tab

    monkeypatch.setenv("AIAPI_NETWORK_API_KEY", "aiapi-test-key-555555")
    agent_runner.save_provider_config({"provider": "aiapi_network"}, data_dir=tmp_path)
    with mock.patch("urllib.request.urlopen", side_effect=OSError) as m_open:
        smart_tab._call_fast_llm_json("test prompt", data_dir=tmp_path)

    req = m_open.call_args.args[0]
    assert req.full_url == "https://api.aiapi.network/v1/chat/completions"
    assert req.get_header("Authorization") == "Bearer aiapi-test-key-555555"
    assert json.loads(req.data)["model"] == "deepseek-v4.1-flash"
    assert json.loads(req.data)["reasoning_effort"] == "none"


def test_smart_tab_leaves_thinking_alone_for_other_models_and_providers(tmp_path: Path, monkeypatch):
    import agent_runner
    from tools import smart_tab

    for k in ("AIAPI_NETWORK_API_KEY", "TRUSTEDROUTER_API_KEY"):
        monkeypatch.setenv(k, "test-key-555555")
    for cfg in (
        {"provider": "aiapi_network", "model": "another-model"},
        {"provider": "trustedrouter", "model": "deepseek-v4.1-flash"},
    ):
        agent_runner.save_provider_config(cfg, data_dir=tmp_path)
        with mock.patch("urllib.request.urlopen", side_effect=OSError) as m_open:
            smart_tab._call_fast_llm_json("test prompt", data_dir=tmp_path)
        body = json.loads(m_open.call_args.args[0].data)
        assert body["model"] == cfg["model"]
        assert "reasoning_effort" not in body
