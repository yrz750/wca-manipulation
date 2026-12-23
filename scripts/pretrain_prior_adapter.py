"""Offline pretraining of the stage-2 task-prior adapter's inference head (model.PriorAdapter, human-only mode): from a
HumanGen video's transition token and frame tokens, predict its task's robot prior (LiLa's task vector), cosine loss.
CPU, minutes; decoupled from policy training like LiLa's own task vector. Stage 2 then trains it end to end.

  python scripts/pretrain_prior_adapter.py --config configs/full50/stage2_final.json --out $FMOT_DATA/prior_adapter_init.pt

First a run with 20 % of each task's videos held out (reports retrieval of the right robot prior among the 50 and
picks the step count), then the final run on all videos with that step count.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lila_fmot.model import PriorAdapter  # noqa: E402
from lila_fmot.paths import expand  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--eval-every", type=int, default=250)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--threads", type=int, default=32)
args = ap.parse_args()
torch.set_num_threads(args.threads)
cfg = expand(json.load(open(args.config)))
m = cfg["model"]
z = np.load(cfg["data"]["prior"]["file"])
tasks = sorted(set(map(str, z["task"])))
robot = torch.from_numpy(np.stack([np.load(Path(cfg["data"]["robot"]["task_cond_dir"]) / t / "task_cond.npy")
                                   for t in tasks]).astype(np.float32))
ti = torch.tensor([tasks.index(str(t)) for t in z["task"]])
tpt = torch.from_numpy(z["tpt"].astype(np.float32))
frames = torch.from_numpy(z["features"].astype(np.float32))


def predict(net, idx):
    b = len(idx)
    _, _, y = net(torch.zeros(b, robot.shape[1]), torch.zeros(b, dtype=torch.bool), tpt[idx],
                  frames[idx] if m.get("prior_frames", 40) else None, torch.ones(b, dtype=torch.bool))
    return y


def retrieval(net, idx):
    with torch.no_grad():
        s = F.normalize(predict(net, idx), dim=-1) @ F.normalize(robot, dim=-1).T
    rank = (s > s[torch.arange(len(idx)), ti[idx]][:, None]).sum(1)
    return float((rank == 0).float().mean()), float((rank < 5).float().mean())


def train(train_idx, steps, val_idx=None):
    torch.manual_seed(0)
    net = PriorAdapter(robot.shape[1], m.get("prior_depth", 4), m.get("prior_heads", 16), m.get("prior_frames", 40))
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.05)
    g = torch.Generator().manual_seed(0)
    best = (-1.0, 0)
    for step in range(1, steps + 1):
        idx = train_idx[torch.randint(len(train_idx), (args.batch,), generator=g)]
        loss = (1 - F.cosine_similarity(predict(net, idx), robot[ti[idx]], dim=-1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if val_idx is not None and step % args.eval_every == 0:
            tr1, _ = retrieval(net, train_idx)
            v1, v5 = retrieval(net, val_idx)
            print(f"  step {step:5d} loss {loss.item():.4f} | train top-1 {tr1:.3f} | held-out videos top-1 {v1:.3f} top-5 {v5:.3f}",
                  flush=True)
            best = max(best, (v1, step))
    return net, best


rng = np.random.default_rng(0)
val = np.concatenate([rng.choice(np.flatnonzero(ti.numpy() == k), max(1, (ti.numpy() == k).sum() // 5), replace=False)
                      for k in range(len(tasks))])
tr = np.setdiff1d(np.arange(len(ti)), val)
raw = F.normalize(tpt[val], dim=-1) @ F.normalize(robot, dim=-1).T
print(f"{len(ti)} videos, {len(tasks)} tasks; held out {len(val)}. Raw TPT-H (no adapter) held-out top-1 "
      f"{float((raw.argmax(1) == ti[val]).float().mean()):.3f}")
_, (best_top1, best_step) = train(torch.from_numpy(tr), args.steps, torch.from_numpy(val))
print(f"best held-out top-1 {best_top1:.3f} at step {best_step}; final run on all videos for {best_step} steps")
net, _ = train(torch.arange(len(ti)), best_step)
torch.save(net.state_dict(), args.out)
print(f"saved {args.out}; all-video top-1 {retrieval(net, torch.arange(len(ti)))[0]:.3f}")
