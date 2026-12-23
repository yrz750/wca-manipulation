"""Packed dataset vs the HDF5 RobotDataset: every field of N random samples must be identical.
  python scripts/checks/check_packed_equivalence.py <config.json> <packed_dir> [N]"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lila_fmot.data import RobotDataset  # noqa: E402
from lila_fmot.packed import PackedRobotDataset  # noqa: E402
from lila_fmot.paths import expand  # noqa: E402

cfg = expand(json.load(open(sys.argv[1])))["data"]["robot"]
packed = PackedRobotDataset(packed_dir=sys.argv[2], **cfg)
ref = RobotDataset(**cfg)
assert len(packed) == len(ref), (len(packed), len(ref))
starts = {str(Path(m["hdf5_path"]).resolve()): m["global_start"] for m in ref.base.episode_metadata}
rng = np.random.default_rng(0)
bad = 0
for idx in rng.choice(len(packed), int(sys.argv[3]) if len(sys.argv) > 3 else 300, replace=False):
    idx = int(idx)
    e = int(np.searchsorted(packed._ends, idx, side="right"))
    anchor = idx - int(packed._starts[e])
    a, b = packed[idx], ref[starts[packed.episodes[e]["hdf5"]] + anchor]
    for k in b:
        if k not in a or a[k].dtype != b[k].dtype or a[k].shape != b[k].shape or not torch.equal(a[k], b[k]):
            bad += 1
            print("MISMATCH", idx, k, a.get(k, None) is not None and (a[k].dtype, a[k].shape), (b[k].dtype, b[k].shape))
            break
print("checked", int(sys.argv[3]) if len(sys.argv) > 3 else 300, "samples;", "ALL IDENTICAL" if not bad else f"{bad} mismatches")
