"""Regression tests for GitHub Issue #11 (unnumbered pads & pad cap) and Smart Tab BYOK config loading."""

from __future__ import annotations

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

    for k in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY", "TRUSTEDROUTER_API_KEY"):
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
