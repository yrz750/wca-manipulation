"""Which task properties explain the per-task success changes?
  d_arch  = control stage 1 - official LiLa stage 1   (contact-point motion branch + plan/motion masking, no human data)
  d_human = final stage 1 - control stage 1           (+ EgoDex/TACO human windows)
per task, clean and randomized (fixed seeds), against task features from the robot demonstrations and the human-data map:
  grasps        gripper close events per episode (both arms), from the packed demos' openness signal
  arms          arms that close their gripper at least once
  length        episode length (frames)
  grasp_width   gripper openness at the grasp (small = thin object)
  human_win     human training windows of the task (capped at 100000); human_strength: best map strength (S 3, M 2, W 1)
Correlations are Spearman with permutation p-values. d_arch vs d_human is taken across splits (clean vs randomized)
so that the control's own evaluation noise, which enters both with opposite signs, does not create a correlation.

  python scripts/analysis/task_effects.py --packed ${FMOT_DATA}/packed_robotwin50 --evals <dir with summaries> \
      --official-clean <summary> --official-rand <summary> --task-map configs/full50/task_map.json --out task_effects.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--packed", required=True)
ap.add_argument("--evals", required=True)
ap.add_argument("--official-clean", required=True)
ap.add_argument("--official-rand", required=True)
ap.add_argument("--task-map", required=True)
ap.add_argument("--windows", help="json {robot task: human windows} (the run's launch log line)")
ap.add_argument("--out", required=True)
args = ap.parse_args()


def rate(path):
    s = json.load(open(path))
    return {t: int(v.split("/")[0]) / int(v.split("/")[1]) for t, v in s["per_task"].items() if int(v.split("/")[1])}


E = Path(args.evals)
R = {("lila", "clean"): rate(args.official_clean), ("lila", "rand"): rate(args.official_rand)}
for arm in ("control", "final"):
    for sp, name in (("clean", "clean"), ("rand", "randomized")):
        R[(arm, sp)] = rate(E / f"{arm}_stage1_{name}_summary.json")
tasks = sorted(set.intersection(*[set(v) for v in R.values()]))

# ---- task features from the demonstrations
eps = json.load(open(Path(args.packed) / "episodes.json"))
z = np.load(Path(args.packed) / "arrays.npz", mmap_mode="r")
openness = z["openness"]
feat = defaultdict(lambda: defaultdict(list))
for e in eps:
    if e["split"] != "demo_clean":
        continue
    o = np.asarray(openness[e["start"]:e["start"] + e["length"]])  # (T, 2), 1 = open
    closed = o < 0.5
    closes = (closed[1:] & ~closed[:-1]).sum(0)
    f = feat[e["task"]]
    f["grasps"].append(closes.sum())
    f["arms"].append((closes > 0).sum())
    f["length"].append(e["length"])
    at = [o[t + 1, a] for a in range(2) for t in np.flatnonzero(closed[1:, a] & ~closed[:-1, a])]
    if at:
        f["grasp_width"].append(np.mean(at))
F = {t: {k: float(np.mean(v)) for k, v in feat[t].items()} for t in tasks}
tm = json.load(open(args.task_map))["robot_to_egodex"]
strength = {"S": 3, "M": 2, "W": 1}
for t in tasks:
    F[t]["human_strength"] = max((strength.get(s.get("strength", "W"), 1) for s in tm.get(t, [])), default=0)
if args.windows:
    w = json.load(open(args.windows))
    for t in tasks:
        F[t]["human_win"] = float(w.get(t, 0))


def spearman(x, y, n_perm=20000, seed=0):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    r = np.corrcoef(rx, ry)[0, 1]
    g = np.random.default_rng(seed)
    perm = np.array([np.corrcoef(rx, g.permutation(ry))[0, 1] for _ in range(n_perm)])
    return r, float((np.abs(perm) >= abs(r)).mean())


D = {}
for sp in ("clean", "rand"):
    D[f"d_arch_{sp}"] = np.array([R[("control", sp)][t] - R[("lila", sp)][t] for t in tasks])
    D[f"d_human_{sp}"] = np.array([R[("final", sp)][t] - R[("control", sp)][t] for t in tasks])
for k in ("d_arch", "d_human"):
    D[k] = (D[k + "_clean"] + D[k + "_rand"]) / 2
print(f"{len(tasks)} tasks")
print("split consistency (is the per-task effect real, not eval noise?):")
for k in ("d_arch", "d_human"):
    r, p = spearman(D[k + "_clean"], D[k + "_rand"])
    print(f"  {k}: clean vs randomized rho {r:+.2f} (p {p:.4f})")
print("d_arch vs d_human across splits (independent episodes):")
for a, b in (("clean", "rand"), ("rand", "clean")):
    r, p = spearman(D[f"d_arch_{a}"], D[f"d_human_{b}"])
    print(f"  d_arch[{a}] vs d_human[{b}]: rho {r:+.2f} (p {p:.4f})")
names = sorted({k for t in tasks for k in F[t]})
print("task features vs effects (mean of clean and randomized):")
out = {"tasks": tasks, "features": F, "effects": {k: dict(zip(tasks, map(float, v))) for k, v in D.items()}, "corr": {}}
for n in names:
    x = np.array([F[t].get(n, np.nan) for t in tasks])
    ok = ~np.isnan(x)
    row = []
    for k in ("d_arch", "d_human"):
        r, p = spearman(x[ok], D[k][ok])
        out["corr"][f"{n}:{k}"] = (r, p)
        row.append(f"{k} rho {r:+.2f} (p {p:.3f})")
    print(f"  {n:15s} " + " | ".join(row))
json.dump(out, open(args.out, "w"), indent=1)
