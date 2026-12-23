"""Pre-flight check for a formal (multi-day) run: refuses to pass unless the config is the full-data, current-design,
correctly scheduled run. Reads the real config and the real data; prints every checked value.

  python scripts/checks/preflight.py <config.json> --nproc 2 [--expect-human]

Checks
  data      full 50-task robot set (all clean + all randomized), packed copy identical in size to the HDF5 source,
            task vectors and norm stats for every task; human windows (if any) for every robot task
  schedule  steps = 12 epochs, cosine period = 40 epochs (LiLa stage 1), lr 2e-4 -> 5e-5, batch 128 robot
            (+64 human), world x accum x micro-batch consistent with --nproc
  design    full attention + motion branch, LiLa world loss (no AAEF on robot), plan/motion masking 0.15/0.15,
            no act mode, from scratch (no init checkpoint), resume enabled, fresh output dir
  model     builds, parameter count, one forward/backward on a real packed batch (CPU) with finite loss
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lila_fmot.losses import LossConfig  # noqa: E402
from lila_fmot.model import FMoT, FMoTConfig  # noqa: E402
from lila_fmot.paths import expand  # noqa: E402

N_TASKS, N_EPISODES, N_FRAMES = 50, 27071, 5044075  # robotwin50_stationary_cleaned_full (counted 2026-10-28)
ok = True


def check(cond, msg):
    global ok
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    ok &= bool(cond)


ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--nproc", type=int, required=True)
ap.add_argument("--expect-human", action="store_true")
ap.add_argument("--resume", action="store_true",
                help="continue an existing run (other GPU count / machine): last.pt must exist and the config may differ "
                     "from the run's saved config.json only in data paths and grad_accum")
args = ap.parse_args()
raw = json.load(open(args.config))
cfg = expand(raw)
tr, data, r = cfg["train"], cfg["data"], cfg["data"]["robot"]
print(f"== {args.config}\n   {raw.get('_comment', '')}")

print("-- data")
packed = Path(r["packed_dir"])
eps = json.load(open(packed / "episodes.json"))
tasks = sorted({e["task"] for e in eps})
n_clean = sum(e["split"] == "demo_clean" for e in eps)
n_rand = sum(e["split"] == "demo_randomized" for e in eps)
frames = sum(e["length"] for e in eps)
check(r["data_mode"] == "both", f"data_mode = {r['data_mode']} (clean + randomized)")
check(len(tasks) == N_TASKS, f"{len(tasks)} tasks")
check(len(eps) == N_EPISODES, f"{len(eps)} episodes ({n_clean} clean + {n_rand} randomized)")
check(frames == N_FRAMES, f"{frames} frames (samples)")
src = sorted(Path(r["dataset_dir"]).glob("*/demo_*/data/*.hdf5")) if Path(r["dataset_dir"]).exists() else []
check(not src or len(src) == len(eps), f"packed episodes match HDF5 source ({len(src) or 'source removed'})")
check((packed / "frames.bin").stat().st_size == int(np.load(packed / "frame_offsets.npy", mmap_mode="r")[-1]), "frames.bin complete")
check(all((Path(r["task_cond_dir"]) / t / "task_cond.npy").exists() for t in tasks), "task vector for every task")
stats = json.load(open(cfg["norm_stats"]))["robotwin2"]
check(len(stats["action"]["min"]) == 14 and len(stats["state"]["min"]) == 16, "norm stats 14-D action / 16-D state")
check(Path(cfg["dino_checkpoint"]).exists(), "DINOv3 checkpoint present")

print("-- schedule")
spe = frames // tr["robot_batch"]
check(spe == 39406, f"steps per epoch {spe}")
check(tr["steps"] == 12 * spe, f"steps {tr['steps']} = {tr['steps'] / spe:.2f} epochs (LiLa stage 1: 12)")
check(tr.get("lr_period_steps") == 40 * spe, f"cosine period {tr.get('lr_period_steps')} = 40 epochs")
check((tr["lr"], tr["lr_min"], tuple(tr["betas"]), tr["weight_decay"], tr["grad_clip"]) == (2e-4, 5e-5, (0.9, 0.99), 0.01, 1.0),
      f"lr {tr['lr']} -> {tr['lr_min']}, betas {tr['betas']}, wd {tr['weight_decay']}, clip {tr['grad_clip']}")
lr_end = tr["lr_min"] + 0.5 * (tr["lr"] - tr["lr_min"]) * (1 + math.cos(math.pi * tr["steps"] / tr["lr_period_steps"]))
print(f"        lr at the last step of this stage: {lr_end:.3e}")
hb = tr.get("human_batch", 0)
check(tr["robot_batch"] == 128, f"robot batch {tr['robot_batch']} per optimizer step")
check(hb == (64 if args.expect_human else 0), f"human batch {hb}")
denom = args.nproc * tr["grad_accum"]
check(tr["robot_batch"] % denom == 0 and hb % denom == 0,
      f"{args.nproc} GPUs x accum {tr['grad_accum']} x micro (robot {tr['robot_batch'] // denom} + human {hb // denom})")
check(tr.get("resume_every", 0) > 0, f"resume checkpoint every {tr.get('resume_every')} steps")
out = Path(cfg["output_dir"])
if not args.resume:
    check(not (out / "last.pt").exists() and not (out / "train_log.jsonl").exists(), f"fresh output dir {out}")
else:
    check((out / "last.pt").exists() and (out / "last_step.txt").exists(), f"resume point {out}/last.pt at step "
          f"{(out / 'last_step.txt').read_text() if (out / 'last_step.txt').exists() else '?'}")
    saved = json.load(open(out / "config.json"))

    def flat(d, pre=""):
        return {k2: v2 for k, v in d.items() for k2, v2 in (flat(v, pre + k + ".").items() if isinstance(v, dict) else [(pre + k, v)])}
    allowed = {"data.robot.packed_dir", "data.robot.dataset_dir", "train.grad_accum", "_comment"}
    a, b = flat(saved), flat(raw)
    diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    check(set(diff) <= allowed, f"config differs from the run's saved config only in {diff or 'nothing'} (allowed: paths, grad_accum)")

print("-- design")
m, loss = cfg["model"], LossConfig(**cfg["loss"])
check(m.get("mask_mode") == "full" and m.get("use_motion", True), "full attention + motion (contact-point) branch")
check(loss.effect_beta == 0 and not loss.robot_lila_term and loss.lambda_world == 0.5, "world loss = LiLa (0.5 x cosine), no AAEF")
check((loss.p_plan, loss.p_hide_motion, loss.p_act) == (0.15, 0.15, 0.0), f"plan / motion masking {loss.p_plan} / {loss.p_hide_motion}, act {loss.p_act}")
check(not cfg.get("init_checkpoint") and not cfg.get("init_fmot_checkpoint"), "from scratch (no init checkpoint)")
if args.expect_human:
    from lila_fmot.data import PackedHumanDataset
    hd = PackedHumanDataset(data["human_packed"], task_map=data["human_task_map"], task_cond_dir=r["task_cond_dir"],
                            max_windows_per_robot_task=data["max_windows_per_robot_task"], seed=cfg["seed"])
    w = hd.windows_per_robot_task
    check(set(w) == set(tasks), f"human windows for all {len(w)} robot tasks (min {min(w.values())}, total {len(hd)})")
    check(data.get("human_robot_vtt") is True, "human samples carry their robot task's VTT")

print("-- model")
model = FMoT(FMoTConfig(**m))
n_par = sum(p.numel() for p in model.parameters()) / 1e6
check(400 < n_par < 520, f"{n_par:.1f} M trainable parameters (DINOv3 frozen, separate)")
from lila_fmot.packed import PackedRobotDataset  # noqa: E402
rcfg = {k: v for k, v in r.items() if k != "packed_dir"}
ds = PackedRobotDataset(packed_dir=r["packed_dir"], **rcfg)
check(len(ds) == N_FRAMES, f"dataset length {len(ds)}")
item = ds[len(ds) // 2]
check(item["action_sequence"].shape == (32, 14) and item["pixel_values"].shape == (3, 240, 320), "sample shapes")
B = 2
feats = [torch.randn(B, 300 + 5, 1024) for _ in range(3)]
batch = {"dino_features_list": feats, "task_cond": torch.stack([item["task_cond"]] * B), "task_null": torch.zeros(B, dtype=torch.bool),
         "embodiment": torch.zeros(B, dtype=torch.long), "is_robot": torch.ones(B, dtype=torch.bool),
         "motion": torch.stack([item["motion"]] * B), "motion_mask": torch.stack([item["motion_mask"]] * B).float(),
         "motion_state": torch.stack([item["motion_state"]] * B), "actions": torch.randn(B, 32, 14), "proprio": torch.randn(B, 16),
         "current_patches": torch.randn(B, 300, 1024), "future_patches": torch.randn(B, 300, 1024),
         "world_base": torch.ones(B, 300), "world_valid": torch.ones(B, dtype=torch.bool)}
from lila_fmot.losses import fmot_loss  # noqa: E402
lv, terms = fmot_loss(model, batch, loss)
lv.backward()
check(torch.isfinite(lv).item() and all(math.isfinite(v) for v in terms.values()), f"forward/backward finite: {({k: round(v, 3) for k, v in terms.items()})}")
print("== PREFLIGHT", "PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)
