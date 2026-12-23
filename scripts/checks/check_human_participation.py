"""Does the human data really train the model? Stage-1 FINAL arm, CPU only (the training GPUs are not touched).

  source env.sh; python scripts/checks/check_human_participation.py --run $FMOT_RUNS/full50_stage1_final \
      --control-ckpt <CONTROL checkpoint_step_39406.pt> --step 39406 --n 256 --threads 32

1  data      the human loader exactly as the run builds it: windows, sources, robot tasks, VTT, valid targets
2  gradient  one training-shaped batch (robot 2 : human 1, the training loss code, the run's latest weights); the
             gradient is split into its robot part (human_weight 0) and its human part (the difference, with the same
             flow times and noise), per module
3  learned   FINAL vs CONTROL at the same step on the same human windows with the same flow times and noise (paired):
             human motion / world flow losses and the error of motion sampled from noise (10 Euler steps); windows from
             the training pool and windows the per-task cap left out (never in the FINAL training set)
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from lila_fmot.data import PackedHumanDataset  # noqa: E402
from lila_fmot.losses import LossConfig, fmot_loss  # noqa: E402
from lila_fmot.model import FMoT, FMoTConfig  # noqa: E402
from lila_fmot.packed import PackedRobotDataset  # noqa: E402
from lila_fmot.paths import expand  # noqa: E402
from train_fmot import Normalizer, collate, load_dino, make_batch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--control-ckpt", required=True)
ap.add_argument("--step", type=int, default=39406)
ap.add_argument("--n", type=int, default=256, help="human windows per evaluation set")
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--threads", type=int, default=32)
args = ap.parse_args()
torch.set_num_threads(args.threads)
CPU, F32 = torch.device("cpu"), torch.float32
run = Path(args.run)
cfg = expand(json.load(open(run / "config.json")))
d, r = cfg["data"], cfg["data"]["robot"]
loss_cfg = LossConfig(**cfg["loss"])
rng = np.random.default_rng(0)
t0 = time.time()

# ------------------------------------------------------------------ 1 data
print("== 1 human data as the FINAL run loads it")
kw = dict(task_map=str(ROOT / d["human_task_map"]), task_cond_dir=r["task_cond_dir"], seed=cfg["seed"])
hd = PackedHumanDataset(d["human_packed"], max_windows_per_robot_task=d["max_windows_per_robot_task"], **kw)
full = PackedHumanDataset(d["human_packed"], **kw)  # same files, no cap
src_names = [Path(p).name for p in d["human_packed"]]
per_src = np.bincount(hd.src[[i for i, _ in hd.index]], minlength=len(src_names))
w = hd.windows_per_robot_task
print(f"  training windows {len(hd)} ({', '.join(f'{n} {c}' for n, c in zip(src_names, per_src))}), "
      f"{len(w)} robot tasks, per task min {min(w.values())} max {max(w.values())}")
code = lambda idx: np.array([i * 10_000_000 + j for i, j in idx], np.int64)  # noqa: E731
excl = np.flatnonzero(~np.isin(code(full.index), code(hd.index)))
train_files = np.unique([i for i, _ in hd.index])
excl_ep = excl[~np.isin(np.array([full.index[k][0] for k in excl]), train_files)]
print(f"  windows left out by the cap of {d['max_windows_per_robot_task']} per robot task: {len(excl)} "
      f"({len(excl_ep)} of them from episodes with no window in training)")
probe = [hd[int(k)] for k in rng.choice(len(hd), 256, replace=False)]
vtt_ok = np.mean([any(torch.equal(it["task_cond"], v) for v in hd.task_cond.values()) for it in probe])
print(f"  256 random training windows: robot-task VTT {vtt_ok:.2f}, task_null {np.mean([bool(it['task_null']) for it in probe]):.2f}, "
      f"is_robot {np.mean([bool(it['is_robot']) for it in probe]):.2f}, embodiment {sorted({int(it['embodiment']) for it in probe})}, "
      f"motion target valid {np.mean([float(it['motion_mask'].sum() > 0) for it in probe]):.2f}, "
      f"world target valid {np.mean([bool(it['world_valid']) for it in probe]):.2f} "
      f"(patches kept {np.mean([float(it['world_base'].mean()) for it in probe]):.2f})")

dino = load_dino(cfg["dino_checkpoint"], CPU, F32)
feat_layers, n_reg = cfg["feat_layers"], dino.config.num_register_tokens
norm = Normalizer(cfg["norm_stats"], CPU)


def batch_of(*parts):
    return make_batch([collate(p) for p in parts], CPU, F32, dino, feat_layers, n_reg, norm)


def load_model(path):
    st = torch.load(path, map_location="cpu", weights_only=False)
    m = FMoT(FMoTConfig(**cfg["model"]))
    m.load_state_dict(st["model_state_dict"])
    return m, st


# -------------------------------------------------------------- 2 gradient
model, st = load_model(run / "last.pt")
print(f"\n== 2 gradient split on one training-shaped batch (FINAL weights at step {st['step']})")
del st
rds = PackedRobotDataset(packed_dir=r["packed_dir"], **{k: v for k, v in r.items() if k != "packed_dir"})
batch = batch_of([rds[int(i)] for i in rng.choice(len(rds), 8, replace=False)],
                 [hd[int(i)] for i in rng.choice(len(hd), 4, replace=False)])


def grads(human_weight):
    model.zero_grad(set_to_none=True)
    torch.manual_seed(123)  # same flow times, noise and plan / hide draws in both passes
    loss, terms = fmot_loss(model, batch, LossConfig(**{**cfg["loss"], "human_weight": human_weight}))
    loss.backward()
    return {n: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)) for n, p in model.named_parameters()}, terms


g_all, terms = grads(1.0)
g_rob, _ = grads(0.0)
print("  loss terms:", {k: round(v, 4) for k, v in terms.items()})


def group(n):
    if n.startswith("blocks."):
        return f"expert {n.split('.')[3]} (all blocks)"
    for pre, name in (("concat_fusion", "DINO multi-layer fusion"), ("dino_adapters", "DINO adapters"),
                      ("type_emb_dino", "DINO adapters"), ("register_tokens", "register tokens"),
                      ("task_cond_proj", "task VTT projection"), ("type_emb_task_cond", "task VTT projection"),
                      ("null_task_token", "null task token"), ("time_mlp", "time embedding"),
                      ("embodiment_emb", "embodiment embedding"), ("future_feat_decoder", "future-feature decoder"),
                      ("motion", "motion in/out"), ("type_emb_motion", "motion in/out"),
                      ("action_proj", "actuation in/out"), ("proprio_proj", "actuation in/out"),
                      ("output_proj", "actuation in/out"), ("type_emb_action", "actuation in/out"),
                      ("type_emb_proprio", "actuation in/out")):
        if n.startswith(pre):
            return name
    return "other: " + n


rows = {}
for n in g_all:
    g = rows.setdefault(group(n), {"n": 0, "rr": 0.0, "hh": 0.0, "rh": 0.0})
    gr, gh = g_rob[n].double(), (g_all[n] - g_rob[n]).double()
    g["n"] += gr.numel()
    g["rr"] += float((gr * gr).sum())
    g["hh"] += float((gh * gh).sum())
    g["rh"] += float((gr * gh).sum())
print(f"  {'module':28s} {'params':>9s} {'|g robot|':>10s} {'|g human|':>10s} {'human/robot':>11s} {'cos':>6s}")
for name, g in sorted(rows.items(), key=lambda kv: -kv[1]["n"]):
    nr, nh = g["rr"] ** 0.5, g["hh"] ** 0.5
    cos = g["rh"] / (nr * nh) if nr * nh > 0 else float("nan")
    print(f"  {name:28s} {g['n'] / 1e6:8.2f}M {nr:10.3e} {nh:10.3e} {nh / nr if nr else float('nan'):11.3f} {cos:6.2f}")
tot = {k: sum(g[k] for g in rows.values()) for k in ("rr", "hh", "rh")}
print(f"  {'TOTAL':28s} {sum(g['n'] for g in rows.values()) / 1e6:8.2f}M {tot['rr'] ** 0.5:10.3e} {tot['hh'] ** 0.5:10.3e} "
      f"{(tot['hh'] / tot['rr']) ** 0.5:11.3f} {tot['rh'] / (tot['rr'] * tot['hh']) ** 0.5:6.2f}")
del model, g_all, g_rob, batch

# --------------------------------------------------------------- 3 learned
final, sf = load_model(run / f"checkpoint_step_{args.step}.pt")
control, sc = load_model(args.control_ckpt)
assert sf["step"] == sc["step"] == args.step, (sf["step"], sc["step"])
cd, ct = sc["config"]["data"], sc["config"]["train"]
print(f"\n== 3 FINAL vs CONTROL at step {args.step} on human windows (paired: same windows, flow times and noise)")
print(f"  CONTROL config: human data {[k for k in cd if k.startswith('human')] or 'none'}, human_batch {ct.get('human_batch', 0)}")
del sf, sc
models = {"FINAL": final.eval(), "CONTROL": control.eval()}
sets = {"training pool": (hd, rng.choice(len(hd), args.n, replace=False)),
        "left out by the cap": (full, rng.choice(excl, min(args.n, len(excl)), replace=False))}
if len(excl_ep) >= args.batch:
    sets["episodes never in training"] = (full, rng.choice(excl_ep, min(args.n, len(excl_ep)), replace=False))


def direction(x, bt, min_move=0.05):
    """cos between predicted and true image-plane displacement (u, v) over the chunk, hands that move > min_move."""
    v = (bt["motion_mask"][:, 0] > 0) & (bt["motion_mask"][:, -1] > 0)  # (B, 8)
    out = []
    for h in range(2):
        true = bt["motion"][:, -1, 4 * h:4 * h + 2] - bt["motion"][:, 0, 4 * h:4 * h + 2]
        pred = x[:, -1, 4 * h:4 * h + 2] - x[:, 0, 4 * h:4 * h + 2]
        keep = v[:, 4 * h] & v[:, 4 * h + 1] & (true.norm(dim=-1) > min_move)
        out += torch.nn.functional.cosine_similarity(pred[keep], true[keep], dim=-1).tolist()
    return out


for set_name, (ds, idx) in sets.items():
    rec = {m: {"motion": [], "world": [], "sample": [], "direction": []} for m in models}
    static = []
    for b0 in range(0, len(idx), args.batch):
        bt = batch_of([ds[int(k)] for k in idx[b0:b0 + args.batch]])
        b = bt["motion"].shape[0]
        mm = bt["motion_mask"].float()
        valid = mm.sum((1, 2)) > 0
        err = lambda x: (((x - bt["motion"]).square() * mm).sum((1, 2)) / mm.sum((1, 2)).clamp_min(1))[valid]  # noqa: E731
        static += err(bt["motion"][:, :1].expand_as(bt["motion"])).tolist()  # reference: the hands do not move
        with torch.no_grad():
            for name, m in models.items():
                torch.manual_seed(1000 + b0)
                _, terms = fmot_loss(m, bt, loss_cfg)
                rec[name]["motion"].append(terms["motion_human"])
                rec[name]["world"].append(terms["world_human"])
                torch.manual_seed(2000 + b0)
                x = torch.randn_like(bt["motion"])
                for i in range(10):
                    out = m(torch.full((b,), i / 10), bt["dino_features_list"], bt["task_cond"], embodiment=bt["embodiment"],
                            noisy_motion=x, motion_state=bt["motion_state"], task_null=bt["task_null"])
                    x = x + out["motion_v"] / 10
                rec[name]["sample"] += err(x).tolist()
                rec[name]["direction"] += direction(x, bt)
    print(f"  -- {set_name}: {len(idx)} windows ({time.time() - t0:.0f} s)")
    for key, label in (("motion", "human motion flow loss"), ("world", "human world loss (1-cos)"),
                       ("sample", "sampled motion MSE"), ("direction", "moving-hand direction cos")):
        f, c = np.array(rec["FINAL"][key]), np.array(rec["CONTROL"][key])
        dlt = f - c
        better = (dlt > 0) if key == "direction" else (dlt < 0)
        print(f"    {label:26s} FINAL {f.mean():.4f}  CONTROL {c.mean():.4f}  diff {dlt.mean():+.4f} "
              f"(+-{dlt.std(ddof=1) / len(dlt) ** 0.5:.4f})  FINAL better in {better.sum()}/{len(dlt)}")
    print(f"    {'(hands-static reference)':26s} {np.mean(static):.4f}")
print(f"done in {time.time() - t0:.0f} s")
