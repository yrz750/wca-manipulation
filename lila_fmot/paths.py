"""Machine-specific roots. Configs write paths as ${VAR}/...; set the variables in env.sh.

Defaults are the original server's layout so existing runs keep working unchanged.
"""

from __future__ import annotations

import os

DEFAULTS = {
    "LILA_BASELINE": "./third_party/LiLa-WAM",  # source/, inputs/, artifacts/
    "FMOT_DATA": "./data/fmot_data",
    "FMOT_RUNS": "./runs",
    "FMOT_EVAL": "./eval_outputs",
    "EGODEX_RAW": "./data/egodex_raw",
}
for _k, _v in DEFAULTS.items():
    os.environ.setdefault(_k, _v)


def expand(obj):
    """Recursively expand ${VAR} in every string of a config."""
    if isinstance(obj, str):
        out = os.path.expandvars(obj)
        if "${" in out:
            raise KeyError(f"unset variable in config path: {obj}")
        return out
    if isinstance(obj, dict):
        return {k: expand(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [expand(v) for v in obj]
    return obj
