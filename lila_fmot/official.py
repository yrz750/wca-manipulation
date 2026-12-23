"""Load the frozen official LiLa-WAM model module without copying it.

The source tree is the audited baseline freeze (teee000/LiLa-WAM@65a3203,
identical to upstream 339860f for models/). Override with LILA_SRC or LILA_BASELINE.
"""

from __future__ import annotations

import importlib.util
import os
from functools import lru_cache
from pathlib import Path

from . import paths  # noqa: F401  (sets machine-root defaults)

LILA_SRC = Path(os.environ.get("LILA_SRC", os.path.join(os.environ["LILA_BASELINE"], "source")))


@lru_cache(maxsize=1)
def vla_module():
    path = LILA_SRC / "models" / "vla_model_fm.py"
    spec = importlib.util.spec_from_file_location("lila_official_vla_model_fm", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
