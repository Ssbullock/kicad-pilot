import os
import tempfile

# Never run real CLIs or touch ~/.kicad-pilot from tests (server reads these at import time).
os.environ.setdefault("KICAD_PILOT_SKIP_MODEL_DISCOVERY", "1")
os.environ.setdefault("KICAD_PILOT_MODELS_CACHE", os.path.join(tempfile.mkdtemp(prefix="kp-models-"), "models_cache.json"))
