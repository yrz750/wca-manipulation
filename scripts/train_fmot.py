"""Train LiLa-FMoT (single GPU or torchrun DDP).

  torchrun --nproc_per_node 8 scripts/train_fmot.py --config configs/v4_egodex.json

The optimizer, schedule, precision and robot data path follow the official LiLa-WAM
stage-1 recipe; the control V0 is run with the official trainer itself.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lila_fmot.data import CachedHumanDataset, PackedHumanDataset, RobotDataset  # noqa: E402
from lila_fmot.packed import PackedRobotDataset  # noqa: E402
from lila_fmot.prompts import HumanGenWindowDataset, PriorPromptedRobotDataset, PromptedRobotDataset  # noqa: E402
from lila_fmot.losses import LossConfig, fmot_loss  # noqa: E402
from lila_fmot.model import FMoT, FMoTConfig, load_lila_checkpoint  # noqa: E402
from lila_fmot.paths import expand  # noqa: E402

BATCH_KEYS = ("pixel_values", "future_pixel_values", "action_sequence", "state", "task_cond", "task_null",
              "motion", "motion_mask", "motion_state", "world_base", "world_valid", "embodiment", "is_robot")


OPTIONAL_KEYS = ("far_motion", "far_mask", "context", "has_context",  # stage 2 only (robot samples)
                 "human_tpt", "human_frames", "has_human", "has_robot_prior",
                 "cc_pos", "cc_type", "cc_valid", "cc_rot", "cc_prog", "cc_on")  # design v4 contact context (robot samples)


def collate(items):
    keys = BATCH_KEYS + tuple(k for k in OPTIONAL_KEYS if k in items[0])
    return {k: torch.stack([it[k] for it in items]) for k in keys}


def infinite(loader, sampler, start_step=0, accum=1):
    # after a resume, continue with the epoch after the one the interrupted run was in
    epoch = (start_step * accum) // len(loader) + 1 if start_step else 0
    while True:
        if sampler is not None:
            sampler.set_epoch(epoch)
        yield from loader
        epoch += 1


class Normalizer:
    """Official min-max normalization to [-1, 1] (models/model_runner.py)."""

    def __init__(self, path, device):
        stats = json.load(open(path))["robotwin2"]
        t = lambda v: torch.tensor(v, dtype=torch.float32, device=device)  # noqa: E731
        self.a_min, self.a_max = t(stats["action"]["min"]), t(stats["action"]["max"])
        self.s_min, self.s_max = t(stats["state"]["min"]), t(stats["state"]["max"])

    @staticmethod
    def _n(x, lo, hi):
        d = hi - lo
        d = torch.where(d < 1e-6, torch.ones_like(d), d)
        return 2 * (x - lo) / d - 1

    def action(self, x):
        return self._n(x, self.a_min, self.a_max)

    def state(self, x):
        return self._n(x, self.s_min, self.s_max)


def make_batch(parts, device, dtype, dino, feat_layers, n_reg, norm):
    keys = BATCH_KEYS + tuple(k for k in OPTIONAL_KEYS if all(k in p for p in parts))
    partial = [k for k in OPTIONAL_KEYS if k.startswith("cc_") and k not in keys and any(k in p for p in parts)]
    assert not partial, f"contact context only in some batch parts (would be dropped for all): {partial}"
    b = {k: torch.cat([p[k] for p in parts]).to(device, non_blocking=True) for k in keys}
    feats, cur = dino_features(dino, b["pixel_values"].to(dtype), feat_layers, n_reg)
    _, fut = dino_features(dino, b["future_pixel_values"].to(dtype), feat_layers, n_reg)
    return {
        "dino_features_list": feats, "task_cond": b["task_cond"], "task_null": b["task_null"],
        "embodiment": b["embodiment"], "is_robot": b["is_robot"],
        "motion": b["motion"], "motion_mask": b["motion_mask"], "motion_state": b["motion_state"],
        "actions": norm.action(b["action_sequence"]), "proprio": norm.state(b["state"][:, 0]),
        "current_patches": cur, "future_patches": fut,
        "world_base": b["world_base"], "world_valid": b["world_valid"],
        **{k: b[k] for k in OPTIONAL_KEYS if k in b},
    }


def load_dino(path, device, dtype):
    from transformers import AutoModel
    m = AutoModel.from_pretrained(path, torch_dtype=dtype, local_files_only=True).to(device).eval()
    for p in m.parameters():
        p.requires_grad = False
    return m


@torch.no_grad()
def dino_features(dino, pixels, feat_layers, num_registers):
    hs = dino(pixel_values=pixels, output_hidden_states=True, return_dict=True).hidden_states
    skip = 1 + num_registers
    return [hs[i] for i in feat_layers], hs[-4][:, skip:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--max-steps", type=int, default=None, help="override for smoke runs")
    args = ap.parse_args()
    cfg = expand(json.load(open(args.config)))

    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        rank, world = 0, 1
    device = torch.device("cuda")
    dtype = torch.bfloat16
    torch.manual_seed(cfg["seed"] + rank)
    np.random.seed(cfg["seed"] + rank)
    out_dir = Path(cfg["output_dir"])
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        json.dump(json.load(open(args.config)), open(out_dir / "config.json", "w"), indent=2)  # unexpanded, portable

    # ------------------------------------------------------------- data
    tr = cfg["train"]
    accum = tr.get("grad_accum", 1)  # micro-batches per optimizer step (memory only; same effective batch)
    if "robot_batch" in tr:  # plan 2: robot and human batch sizes set independently
        n_robot, rem_r = divmod(tr["robot_batch"], world * accum)
        n_human, rem_h = divmod(tr.get("human_batch", 0), world * accum)
        assert rem_r == rem_h == 0, "robot_batch / human_batch must divide by world * grad_accum"
    else:  # plan 1: a fixed total batch split by human_fraction
        micro = tr["batch_size"] // (world * accum)
        assert micro * world * accum == tr["batch_size"], "batch_size must divide by world * grad_accum"
        n_human = int(round(micro * cfg["data"]["human_fraction"]))
        n_robot = micro - n_human
    robot_cfg = dict(cfg["data"]["robot"])
    packed_dir = robot_cfg.pop("packed_dir", None)  # scripts/data/pack_robot_data.py output: same samples, fast reads
    robot_ds = PackedRobotDataset(packed_dir=packed_dir, **robot_cfg) if packed_dir else RobotDataset(**robot_cfg)
    if "prompts" in cfg["data"]:  # stage 2: in-context prompts (prompt file None = control: same model, no prompts)
        pc = cfg["data"]["prompts"]
        robot_ds = PromptedRobotDataset(robot_ds, prompt_file=pc.get("file"), p_prompt=pc.get("p_prompt", 0.8),
                                        p_null_vtt=pc.get("p_null_vtt", 0.5), context_tokens=cfg["model"]["context_tokens"],
                                        context_dim=cfg["model"].get("context_dim", 1024))
    if "prior" in cfg["data"]:  # stage 2, task-prior correction (prior file None = control: robot prior only)
        pc = cfg["data"]["prior"]
        robot_ds = PriorPromptedRobotDataset(robot_ds, prior_file=pc.get("file"), p_human=pc.get("p_human", 0.8),
                                             p_drop_robot=pc.get("p_drop_robot", 0.5),
                                             frames=cfg["model"].get("prior_frames", 40))
    loaders = {}
    resume_step = int((out_dir / "last_step.txt").read_text()) if (out_dir / "last_step.txt").exists() else 0
    if n_robot:
        s = DistributedSampler(robot_ds, seed=cfg["seed"]) if ddp else None
        loaders["robot"] = infinite(DataLoader(robot_ds, batch_size=n_robot, sampler=s, shuffle=s is None,
                                               num_workers=tr["num_workers"], collate_fn=collate, drop_last=True,
                                               pin_memory=True, persistent_workers=True), s, resume_step, accum)
    if n_human:
        human_kw = dict(task_map=cfg["data"].get("human_task_map"),
                        task_cond_dir=cfg["data"]["robot"]["task_cond_dir"] if cfg["data"].get("human_robot_vtt") else None,
                        max_windows_per_robot_task=cfg["data"].get("max_windows_per_robot_task"), seed=cfg["seed"])
        if cfg["data"].get("humangen"):  # world-only HumanGen windows with in-context human task priors (stage 2, B)
            hg = cfg["data"]["humangen"]
            human_ds = HumanGenWindowDataset(hg["packed"], hg["prior_file"], cfg["data"]["robot"]["task_cond_dir"])
        elif cfg["data"].get("human_packed"):  # scripts/data/pack_human_cache.py output: same windows, fast reads
            human_ds = PackedHumanDataset(cfg["data"]["human_packed"], **human_kw)
        else:  # scripts/build_egodex_cache.py
            human_ds = CachedHumanDataset(cfg["data"]["human_cache"], **human_kw)
        if rank == 0 and hasattr(human_ds, "windows_per_robot_task"):
            print("human windows per robot task:", human_ds.windows_per_robot_task, flush=True)
        s = DistributedSampler(human_ds, seed=cfg["seed"]) if ddp else None
        loaders["human"] = infinite(DataLoader(human_ds, batch_size=n_human, sampler=s, shuffle=s is None,
                                               num_workers=tr["num_workers_human"], collate_fn=collate,
                                               drop_last=True, pin_memory=True, persistent_workers=True), s, resume_step, accum)
    if rank == 0:
        print(f"robot samples {len(robot_ds)}, world {world} x accum {accum} x micro-batch (robot {n_robot} + human {n_human})"
              + (f", human windows {len(human_ds)}" if n_human else ""), flush=True)

    # ------------------------------------------------------------ model
    mcfg = FMoTConfig(**cfg["model"])
    model = FMoT(mcfg)
    if cfg.get("init_checkpoint"):
        report = load_lila_checkpoint(model, cfg["init_checkpoint"], tuple(cfg.get("init_experts", ("W", "A", "M"))))
        if rank == 0:
            print("init:", {k: (v if not isinstance(v, list) else len(v)) for k, v in report.items()}, flush=True)
    if cfg.get("init_fmot_checkpoint"):  # next stage of our own run: weights only, fresh optimizer and schedule
        state = torch.load(expand(cfg["init_fmot_checkpoint"]), map_location="cpu", weights_only=False)["model_state_dict"]
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert not unexpected, unexpected
        if cfg.get("init_context_from_world") and mcfg.use_context:  # C expert starts as a copy of the W expert
            for blk in model.blocks:
                blk.experts["C"].load_state_dict(blk.experts["W"].state_dict())
        if cfg.get("init_prior_adapter") and mcfg.prior_adapter:  # scripts/pretrain_prior_adapter.py output
            model.prior.load_state_dict(torch.load(expand(cfg["init_prior_adapter"]), map_location="cpu", weights_only=True))
            missing = [k for k in missing if not k.startswith("prior.")]
        if rank == 0:
            print(f"init from FMoT checkpoint; newly initialized: {missing}", flush=True)
    model.to(device)
    dino = load_dino(cfg["dino_checkpoint"], device, dtype)
    feat_layers, n_reg = cfg["feat_layers"], dino.config.num_register_tokens
    norm = Normalizer(cfg["norm_stats"], device)
    loss_cfg = LossConfig(**cfg.get("loss", {}))
    net = DDP(model, device_ids=[device.index], find_unused_parameters=True) if ddp else model

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=tr["lr"], betas=tuple(tr["betas"]), weight_decay=tr["weight_decay"])
    total = args.max_steps or tr["steps"]
    # LiLa's stage 1 runs a cosine over 40 epochs but stops at epoch 12: lr_period_steps sets the cosine period
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tr.get("lr_period_steps", tr["steps"]), eta_min=tr["lr_min"])

    # resume (multi-day runs): last.pt holds model, optimizer, scheduler and step; samplers restart at the next epoch
    start = 0
    last = out_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        opt.load_state_dict(ck["optimizer_state_dict"])
        sched.load_state_dict(ck["scheduler_state_dict"])
        start = ck["step"]
        torch.manual_seed(cfg["seed"] + rank + 1000 * start)
        if rank == 0:
            print(f"resumed from {last} at step {start}", flush=True)

    # ------------------------------------------------------------- loop
    log = open(out_dir / "train_log.jsonl", "a") if rank == 0 else None
    t0 = time.time()
    for step in range(start + 1, total + 1):
        opt.zero_grad(set_to_none=True)
        step_loss, step_terms = 0.0, {}
        for k_micro in range(accum):
            batch = make_batch([next(loaders[k]) for k in ("robot", "human") if k in loaders],
                               device, dtype, dino, feat_layers, n_reg, norm)
            sync = contextlib.nullcontext() if (not ddp or k_micro == accum - 1) else net.no_sync()
            with sync:
                with torch.autocast("cuda", dtype=dtype):
                    loss, terms = fmot_loss(net, batch, loss_cfg)
                (loss / accum).backward()
            step_loss += float(loss) / accum
            for name, v in terms.items():
                step_terms[name] = step_terms.get(name, 0.0) + v / accum
        gnorm = torch.nn.utils.clip_grad_norm_(params, tr["grad_clip"])
        opt.step()
        sched.step()
        if rank == 0 and (step % tr["log_every"] == 0 or step == 1):
            rec = {"step": step, "loss": step_loss, "grad_norm": float(gnorm), "lr": sched.get_last_lr()[0],
                   "max_mem_gb": torch.cuda.max_memory_allocated() / 2**30,
                   "sec_per_step": (time.time() - t0) / (step - start), **step_terms}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec, flush=True)
        if rank == 0 and (step % tr["save_every"] == 0 or step == total):
            torch.save({"step": step, "model_state_dict": model.state_dict(), "config": cfg},
                       out_dir / f"checkpoint_step_{step}.pt")
        if rank == 0 and tr.get("resume_every") and (step % tr["resume_every"] == 0 or step == total):
            torch.save({"step": step, "model_state_dict": model.state_dict(), "optimizer_state_dict": opt.state_dict(),
                        "scheduler_state_dict": sched.state_dict()}, out_dir / "last.pt.tmp")
            (out_dir / "last.pt.tmp").replace(last)
            (out_dir / "last_step.txt").write_text(str(step))
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
