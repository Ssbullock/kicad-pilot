import os
import sys
import tempfile
from pathlib import Path

import pytest

# Never run real CLIs or touch ~/.kicad-pilot from tests (server reads these at import time).
os.environ.setdefault("KICAD_PILOT_SKIP_MODEL_DISCOVERY", "1")
os.environ.setdefault("KICAD_PILOT_MODELS_CACHE", os.path.join(tempfile.mkdtemp(prefix="kp-models-"), "models_cache.json"))

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import headless_board  # noqa: E402


def pytest_configure(config: pytest.Config) -> None:
    """Skip HeadlessBoard-backed tests cleanly on hosts/CI runners without KiCad's pcbnew installed."""
    if not headless_board.has_kicad_pcbnew():
        def _skip_no_pcbnew(self, *args, **kwargs):
            pytest.skip("KiCad pcbnew not installed on this host")

        headless_board.HeadlessBoard.__init__ = _skip_no_pcbnew  # type: ignore[method-assign]
