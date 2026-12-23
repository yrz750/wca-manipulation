"""PackedHumanDataset vs CachedHumanDataset: same length, same index, identical items for N random windows.
  python scripts/checks/check_packed_human_equivalence.py <cache index.json> <packed dir> <task_map> <task_cond_dir> [N]"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lila_fmot.data import CachedHumanDataset, PackedHumanDataset  # noqa: E402

index, packed, task_map, cond = sys.argv[1:5]
n = int(sys.argv[5]) if len(sys.argv) > 5 else 300
kw = dict(task_map=task_map, task_cond_dir=cond, max_windows_per_robot_task=100000, seed=0)
a, b = PackedHumanDataset(packed, **kw), CachedHumanDataset(index, **kw)
assert len(a) == len(b) and a.index == b.index and a.robot_task == b.robot_task, "index differs"
assert [Path(f).name for f in a.files] == [Path(f).name for f in b.files], "file order differs"
bad = 0
for idx in np.random.default_rng(0).choice(len(a), n, replace=False):
    x, y = a[int(idx)], b[int(idx)]
    for k in y:
        if k not in x or x[k].dtype != y[k].dtype or x[k].shape != y[k].shape or not torch.equal(x[k], y[k]):
            bad += 1
            print("MISMATCH", idx, k)
            break
print(f"len {len(a)}; checked {n} windows;", "ALL IDENTICAL" if not bad else f"{bad} mismatches")
