"""Offline information value of each contact field per phase group (design v4 §6.2, step 1 of the gate selection).

For a trained v3 contact-field model and demonstrations it has not trained on (randomized demos for a clean-only model),
per frame and arm: the phase group is the label of the arm's next gripper event (scripts/analysis/cc_phase_labels.py;
"_done" after the last event). With fixed flow noise and time, the action flow loss is computed with all defined fields
given and with one (arm, field) withheld; the increase, averaged per (group, field), is that field's information value
for that group (positive = the field helps predict the demonstrated action). "_all": all four fields of the arm withheld.

  python scripts/analysis/cc_field_value.py --run $FMOT_RUNS/e0_cc3 --step 40000 --labels $FMOT_DATA/cc_phase_labels.json \
      --split demo_randomized --per-task 40 --out $FMOT_ANALYSIS/cc_field_value.json
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from lila_fmot.losses import LossConfig  # noqa: E402
from lila_fmot.model import FMoT, FMoTConfig  # noqa: E402
from lila_fmot.packed import CC_FIELDS, PackedRobotDataset  # noqa: E402
from lila_fmot.paths import expand  # noqa: E402
from train_fmot import Normalizer, collate, load_dino, make_batch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--step", type=int, required=True)
ap.add_argument("--labels", required=True)
ap.add_argument("--split", default="demo_randomized")
ap.add_argument("--per-task", type=int, default=40)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--out", required=True)
args = ap.parse_args()
dev = torch.device("cuda")
cfg = expand(json.load(open(Path(args.run) / "config.json")))
assert cfg["model"].get("cc_version") == 3
m = FMoT(FMoTConfig(**cfg["model"]))
m.load_state_dict(torch.load(Path(args.run) / f"checkpoint_step_{args.step}.pt", map_location="cpu", weights_only=False)["model_state_dict"])
m = m.to(dev).eval()
mode = {"demo_clean": "clean", "demo_randomized": "randomized"}[args.split]
ds = PackedRobotDataset(**dict(cfg["data"]["robot"], data_mode=mode, cc_jitter=0.0, cc_jitter_z=0.0, cc_drop=0.0, cc_field_drop=0.0))
dino = load_dino(cfg["dino_checkpoint"], dev, torch.float32)
norm = Normalizer(cfg["norm_stats"], dev)
labels = json.load(open(args.labels))["labels"]
lcfg = LossConfig(**cfg["loss"])

rng = np.random.default_rng(0)
by_task = defaultdict(list)
for i, e in enumerate(ds.episodes):
    by_task[e["task"]].append(i)
sel = []
for t, eps in sorted(by_task.items()):
    for _ in range(args.per_task):
        e_i = int(rng.choice(eps))
        sel.append(int(ds._starts[e_i]) + int(rng.integers(ds.episodes[e_i]["length"])))


def per_sample_action_loss(b):
    """Action flow loss per sample, with the fixed noise / time set by the caller's seed."""
    t = torch.sigmoid(torch.randn(b["actions"].shape[0], device=dev) * lcfg.time_sigma + lcfg.time_mu)
    a0 = torch.randn_like(b["actions"])
    xt = (1 - t[:, None, None]) * a0 + t[:, None, None] * b["actions"]
    out = m(t, b["dino_features_list"], b["task_cond"], embodiment=b["embodiment"], noisy_actions=xt, proprio=b["proprio"],
            task_null=b["task_null"], **{k: b[k] for k in ("cc_pos", "cc_type", "cc_valid", "cc_rot", "cc_prog", "cc_on")})
    return (out["action_v"].float() - (b["actions"] - a0)).square().mean((1, 2))


gain = defaultdict(list)  # (group, field) -> loss increase when the arm's field is withheld
gain_all = defaultdict(list)
base_loss = defaultdict(list)  # group -> action loss with all fields given (the scale of the gains)
with torch.no_grad():
    for s in range(0, len(sel), args.batch):
        idx = sel[s:s + args.batch]
        items = [ds[i] for i in idx]
        b = make_batch([collate(items)], dev, torch.float32, dino, cfg["feat_layers"], dino.config.num_register_tokens, norm)
        b["cc_on"] = torch.ones_like(b["cc_on"])
        torch.manual_seed(s)
        base = per_sample_action_loss(b)
        groups = []
        for j, i in enumerate(idx):
            task = ds.task_of(i)
            g = []
            for h in range(2):
                if not bool(items[j]["cc_valid"][h, 0]):
                    g.append("_done")
                else:
                    g.append(labels[task]["C" if int(items[j]["cc_type"][h, 0]) == 1 else "O"] or "_none")
            groups.append(g)
        for h in range(2):
            on = b["cc_on"].clone()
            on[:, h] = False
            torch.manual_seed(s)
            l = per_sample_action_loss(dict(b, cc_on=on))
            for j in range(len(idx)):
                gain_all[groups[j][h]].append(float(l[j] - base[j]))
                base_loss[groups[j][h]].append(float(base[j]))
            for fi, f in enumerate(CC_FIELDS):
                on = b["cc_on"].clone()
                on[:, h, fi] = False
                torch.manual_seed(s)
                l = per_sample_action_loss(dict(b, cc_on=on))
                for j in range(len(idx)):
                    gain[(groups[j][h], f)].append(float(l[j] - base[j]))
        print(f"  {s + len(idx)}/{len(sel)}", flush=True)
res = {}
for (g, f), v in sorted(gain.items()):
    v = np.array(v)
    res.setdefault(g, {})[f] = {"mean": float(v.mean()), "se": float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None, "n": len(v)}
for g, v in gain_all.items():
    v = np.array(v)
    res.setdefault(g, {})["_all"] = {"mean": float(v.mean()), "se": float(v.std(ddof=1) / np.sqrt(len(v))), "n": len(v)}
    res[g]["_base"] = float(np.mean(base_loss[g]))
json.dump(res, open(args.out, "w"), indent=1)
print(f"{'group':15s} {'n':>5s} {'base':>8s} " + " ".join(f"{f:>14s}" for f in CC_FIELDS + ('_all',)) + "   (loss increase / base, ± se)")
for g, v in res.items():
    print(f"{g:15s} {v['_all']['n']:5d} {v['_base']:8.5f} " + " ".join(
        f"{100 * v[f]['mean'] / v['_base']:+6.1f}±{100 * (v[f]['se'] or 0) / v['_base']:4.1f}%" if f in v else f"{'-':>14s}"
        for f in CC_FIELDS + ('_all',)))
