"""Mechanism probe for the stage-1 per-task effects (scripts/analysis/task_effects.py): CONTROL (LiLa + contact-point
motion branch), FINAL (CONTROL + human data) and official LiLa stage 1, on the same robot frames with the same noise.

Per frame (32 random frames per task from the packed demonstrations), 10-step Euler sampling as at inference:
  act[m, mode]   first-16-step action MSE (normalized space) of model m; mode for the FMoT models:
                 normal = motion integrated by the model; oracle = motion on the ground-truth flow path;
                 wrong = another frame's ground truth (the batch rolled by one)
  motion[m]      sampled motion MSE against the robot's ground-truth contact-point motion (valid dims)
  dist[a-b]      first-16-step MSE between the actions of two models (normal mode, same noise)
  contact        the 32-step chunk contains a gripper close/open (openness range > 0.3), else free motion
Summaries by task group (the tasks the motion branch helped most / least, from task_effects.json) and phase.

  python scripts/analysis/stage1_mechanism_probe.py --control <ckpt> --final <ckpt> --lila <official ckpt> \
      --config <stage-1 config.json> --packed <packed robot dir> --effects task_effects.json --out probe.npz
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lila_fmot.model import FMoT, FMoTConfig, load_lila_checkpoint  # noqa: E402
from lila_fmot.packed import PackedRobotDataset  # noqa: E402
from lila_fmot.paths import expand  # noqa: E402
from train_fmot import Normalizer, collate, dino_features, load_dino  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--control", required=True)
ap.add_argument("--final", required=True)
ap.add_argument("--lila", required=True)
ap.add_argument("--config", required=True)
ap.add_argument("--packed", required=True)
ap.add_argument("--effects", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--per-task", type=int, default=32)
ap.add_argument("--group", type=int, default=15, help="tasks per group (most / least helped by the motion branch)")
args = ap.parse_args()
dev, dtype = torch.device("cuda"), torch.bfloat16
cfg = expand(json.load(open(args.config)))
r = dict(cfg["data"]["robot"], packed_dir=args.packed)
ds = PackedRobotDataset(**r)
dino = load_dino(cfg["dino_checkpoint"], dev, dtype)
n_reg = dino.config.num_register_tokens
norm = Normalizer(cfg["norm_stats"], dev)


def fmot(path):
    m = FMoT(FMoTConfig(**cfg["model"]))
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"])
    return m.to(dev).eval()


lila = FMoT(FMoTConfig(**{**cfg["model"], "use_motion": False, "mask_mode": "full"}))
rep = load_lila_checkpoint(lila, args.lila, ("W", "A"))
assert not rep["unused_source"], rep["unused_source"]
models = {"control": fmot(args.control), "final": fmot(args.final), "lila": lila.to(dev).eval()}

eff = json.load(open(args.effects))
d_arch = eff["effects"]["d_arch"]
order = sorted(d_arch, key=d_arch.get)
groups = {"arch_helped": set(order[-args.group:]), "arch_hurt": set(order[:args.group])}
rng = np.random.default_rng(0)
eps = json.load(open(Path(args.packed) / "episodes.json"))
frames = {}
for e in eps:
    frames.setdefault(e["task"], []).append((e["start"], e["length"]))
sel, sel_task = [], []
for t in sorted(frames):
    starts = np.concatenate([np.arange(s, s + n) for s, n in frames[t]])
    for j in rng.choice(starts, args.per_task, replace=False):
        sel.append(int(j))
        sel_task.append(t)


@torch.no_grad()
def run(net, feats, b, proprio, mode, na, nm, steps=10):
    actions, motion = na.clone(), nm.clone()
    use_m = net.cfg.use_motion
    gt = b["motion"].float().roll(1, 0) if mode == "wrong" else b["motion"].float()
    for i in range(steps):
        t = torch.full((len(actions),), i / steps, device=dev)
        if use_m and mode != "normal":
            motion = (1 - i / steps) * nm + (i / steps) * gt
        with torch.autocast("cuda", dtype=dtype):
            out = net(t, feats, b["task_cond"], embodiment=torch.zeros(len(actions), dtype=torch.long, device=dev),
                      noisy_motion=motion if use_m else None, motion_state=b["motion_state"] if use_m else None,
                      noisy_actions=actions, proprio=proprio)
        actions = actions + out["action_v"].float() / steps
        if use_m and mode == "normal":
            motion = motion + out["motion_v"].float() / steps
    return actions, motion


rec = {k: [] for k in ("act_control_normal", "act_control_oracle", "act_control_wrong", "act_final_normal",
                       "act_final_oracle", "act_final_wrong", "act_lila_normal", "motion_control", "motion_final",
                       "dist_control_lila", "dist_final_lila", "dist_final_control", "contact")}
B = 32
for s in range(0, len(sel), B):
    items = [ds[j] for j in sel[s:s + B]]
    b = {k: v.to(dev) for k, v in collate(items).items()}
    feats, _ = dino_features(dino, b["pixel_values"].to(dtype), cfg["feat_layers"], n_reg)
    gt = norm.action(b["action_sequence"]).float()
    proprio = norm.state(b["state"][:, 0])
    g = torch.Generator(device=dev).manual_seed(1000 + s)
    na = torch.randn(gt.shape, generator=g, device=dev)
    nm = torch.randn(b["motion"].shape, generator=g, device=dev)
    mse = lambda a: ((a[:, :16] - gt[:, :16]) ** 2).mean((1, 2))  # noqa: E731
    mm = b["motion_mask"].float()
    normal = {}
    for name, net in models.items():
        for mode in (("normal", "oracle", "wrong") if net.cfg.use_motion else ("normal",)):
            act, mot = run(net, feats, b, proprio, mode, na, nm)
            rec[f"act_{name}_{mode}"] += mse(act).tolist()
            if mode == "normal":
                normal[name] = act
                if net.cfg.use_motion:
                    rec[f"motion_{name}"] += (((mot - b["motion"].float()) ** 2 * mm).sum((1, 2)) / mm.sum((1, 2)).clamp_min(1)).tolist()
    for a, c in (("control", "lila"), ("final", "lila"), ("final", "control")):
        rec[f"dist_{a}_{c}"] += ((normal[a][:, :16] - normal[c][:, :16]) ** 2).mean((1, 2)).tolist()
    op = b["motion"][:, :, [3, 7]].float()
    valid = b["motion_mask"][:, :, [3, 7]] > 0
    rng_open = torch.where(valid, op, torch.nan)
    rec["contact"] += ((torch.nan_to_num(rng_open.amax(1), nan=0) - torch.nan_to_num(rng_open.amin(1), nan=0)).amax(1) > 0.3).tolist()
    if s % (B * 10) == 0:
        print(f"  {s}/{len(sel)}", flush=True)
R = {k: np.array(v, dtype=np.float64) for k, v in rec.items()}
task = np.array(sel_task)
np.savez(args.out, task=task, **R)

print(f"{len(sel)} frames, {len(frames)} tasks; contact frames {R['contact'].mean():.2f}")
rows = [("all", np.ones(len(task), bool))]
for gname, ts in groups.items():
    gm = np.isin(task, list(ts))
    rows += [(gname, gm), (gname + "/contact", gm & (R["contact"] > 0)), (gname + "/free", gm & (R["contact"] == 0))]
hdr = ["act L", "act C", "act F", "C oracle", "C wrong", "F oracle", "F wrong", "mot C", "mot F", "C-L", "F-L", "F-C"]
print(f"{'':22s} n    " + " ".join(f"{h:>9s}" for h in hdr))
for name, m in rows:
    v = [R["act_lila_normal"], R["act_control_normal"], R["act_final_normal"], R["act_control_oracle"], R["act_control_wrong"],
         R["act_final_oracle"], R["act_final_wrong"], R["motion_control"], R["motion_final"], R["dist_control_lila"],
         R["dist_final_lila"], R["dist_final_control"]]
    print(f"{name:22s} {m.sum():4d} " + " ".join(f"{x[m].mean():9.5f}" for x in v))
for name, m in rows:
    rel_c = (R["act_control_wrong"][m] - R["act_control_oracle"][m]).mean()
    rel_f = (R["act_final_wrong"][m] - R["act_final_oracle"][m]).mean()
    print(f"  reliance on motion (wrong - oracle) {name:22s} control {rel_c:.5f}  final {rel_f:.5f}  ratio {rel_f / rel_c:.2f}")
