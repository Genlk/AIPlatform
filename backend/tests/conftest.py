from __future__ import annotations

import os
import tempfile
from pathlib import Path

_TMP = tempfile.mkdtemp(prefix="kmlops-test-")
os.environ["KMLOPS_DATA_DIR"] = _TMP
os.environ["KMLOPS_EMBEDDED_WORKER"] = "0"
os.environ["KMLOPS_AUTO_SEED"] = "0"
os.environ["KMLOPS_ROLE"] = "api"
os.environ["KMLOPS_SAMPLE_DIR"] = str(Path(__file__).resolve().parents[2] / "sample_data" / "coco_mini")
