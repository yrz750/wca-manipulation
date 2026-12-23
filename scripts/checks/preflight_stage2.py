"""Pre-flight check for a formal stage-2 run (LiLa stage 2). Refuses unless the config is: weights-only init from this
arm's finished stage-1 checkpoint, 3 epochs at constant 4e-5 on the full robot set, robot data only, and one of
  prompt design   stage-1 architecture + prompt group C + far-motion head; prompts present (final) or absent (control)
  prior design    stage-1 architecture + task-prior adapter + far-motion head; HumanGen human priors (final, adapter
                  inference head pretrained offline) or none and a fresh adapter (control); at init the robot-prior
                  path reproduces the stage-1 model exactly

  python scripts/checks/preflight_stage2.py <config.json> --nproc 4 --arm final|control|humangen [--resume]

  humangen (stage 2 B): prior design from the CONTROL stage-1 checkpoint, plus world-only HumanGen co-training windows
  (hand-masked, no pseudo-action: human motion loss off, their motion tokens masked) whose task prior is their own video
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
from lila_fmot.losses import LossConfig, fmot_loss  # noqa: E402
from lila_fmot.model import FMoT, FMoTConfig  # noqa: E402
from lila_fmot.packed import PackedRobotDataset  # noqa: E402
from lila_fmot.paths import expand  # noqa: E402
from lila_fmot.prompts import PriorPromptedRobotDataset, PromptedRobotDataset  # noqa: E402

N_FRAMES, SPE = 5044075, 39406
ok = True


def check(cond, msg):
    global ok
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    ok &= bool(cond)


ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--nproc", type=int, required=True)
ap.add_argument("--arm", choices=["final", "control", "humangen"], required=True)
ap.add_argument("--resume", action="store_true")
args = ap.parse_args()
raw = json.load(open(args.config))
cfg = expand(raw)
tr, data, r, m = cfg["train"], cfg["data"], cfg["data"]["robot"], cfg["model"]
print(f"== {args.config} ({args.arm})\n   {raw.get('_comment', '')}")

print("-- init / schedule")
init = Path(cfg["init_fmot_checkpoint"])
check(init.exists() and init.name == f"checkpoint_step_{12 * SPE}.pt", f"init from finished stage 1: {init}")
HG = args.arm == "humangen"
HUMAN = args.arm in ("final", "humangen")  # human videos as in-context priors
check(f"stage1_{'control' if HG else args.arm}" in str(init), "init checkpoint: " + ("the CONTROL stage 1 (B)" if HG else "same arm"))
if init.exists():
    st = torch.load(init, map_location="cpu", weights_only=False)
    check(st.get("step") == 12 * SPE, f"init checkpoint step {st.get('step')}")
PRIOR = bool(m.get("prior_adapter"))
if PRIOR:
    ip = cfg.get("init_prior_adapter")
    check((ip is not None and Path(ip).exists()) if HUMAN else ip is None,
          f"adapter init: {ip or 'fresh (no human data)'}")
else:
    check(cfg.get("init_context_from_world") is True, "prompt expert C initialized from W")
check(tr["steps"] == 3 * SPE, f"steps {tr['steps']} = 3 epochs (LiLa stage 2)")
check(tr["lr"] == 4e-5 and tr["lr_min"] == 4e-5 and "lr_period_steps" not in tr, f"constant lr {tr['lr']}")
check((tuple(tr["betas"]), tr["weight_decay"], tr["grad_clip"], tr["robot_batch"], tr.get("human_batch", 0)) ==
      ((0.9, 0.99), 0.01, 1.0, 128, 64 if HG else 0),
      f"AdamW(0.9, 0.99), wd 0.01, clip 1.0, 128 robot / {64 if HG else 0} human per step")
denom = args.nproc * tr["grad_accum"]
check(128 % denom == 0, f"{args.nproc} GPUs x accum {tr['grad_accum']} x micro {128 // denom}")
out = Path(cfg["output_dir"])
if args.resume:
    check((out / "last.pt").exists(), f"resume point in {out}")
else:
    check(not (out / "last.pt").exists() and not (out / "train_log.jsonl").exists(), f"fresh output dir {out}")
check(tr.get("resume_every", 0) > 0, f"resume checkpoint every {tr.get('resume_every')} steps")

print("-- design / data")
loss = LossConfig(**cfg["loss"])
if PRIOR:
    check(m.get("mask_mode") == "full" and not m.get("use_context") and m.get("far_queries") == 8 and m.get("far_steps") == 16
          and (m.get("prior_depth"), m.get("prior_heads"), m.get("prior_frames")) == (4, 16, 40),
          "stage-1 model + task-prior adapter (4 layers, 16 heads, 40 frame tokens) + far-motion head (8 queries, 16 steps)")
    check((loss.effect_beta, loss.robot_lila_term, loss.lambda_world, loss.p_plan, loss.p_hide_motion, loss.lambda_far,
           loss.lambda_prior) == (0.0, False, 0.5, 0.15, 0.15, 0.5, 0.1), "stage-1 objective + far-motion 0.5 + prior 0.1")
else:
    check(m.get("mask_mode") == "full" and m.get("use_context") and m.get("far_queries") == 8 and m.get("far_steps") == 16,
          "stage-1 model + prompt group (40 tokens) + far-motion head (8 queries, 16 steps)")
    check((loss.effect_beta, loss.robot_lila_term, loss.lambda_world, loss.p_plan, loss.p_hide_motion, loss.lambda_far) ==
          (0.0, False, 0.5, 0.15, 0.15, 0.5), "stage-1 objective + far-motion loss 0.5")
check(not any(k in data for k in ("human_packed", "human_cache")), "no EgoDex / TACO windows")
if HG:
    hg = data.get("humangen", {})
    check(hg.get("prior_file") == data["prior"]["file"] and Path(hg.get("packed", "/nonexistent"), "index.json").exists(),
          f"HumanGen world-only windows: {hg.get('packed')}")
    check(loss.human_motion is False and loss.human_world is True and loss.human_weight == 1.0,
          "human data: world loss only (no pseudo-action)")
else:
    check("humangen" not in data, "robot data only (LiLa stage 2)")
check(r["data_mode"] == "both" and r.get("far_steps") == 16, "full robot set (clean + randomized), far targets 16 steps")
pc = data["prior" if PRIOR else "prompts"]
pf = pc.get("file")
if HUMAN:
    z = np.load(pf)
    tasks = set(map(str, z["task"]))
    ok_h = len(tasks) == 50 and len(z["eval_task"]) == 50 and np.isfinite(z["features"]).all()
    if PRIOR:
        ok_h &= z["tpt"].shape == (z["features"].shape[0], 1024) and np.isfinite(z["tpt"]).all()
    check(ok_h, f"human file: {z['features'].shape[0]} HumanGen videos, {len(tasks)} tasks, fixed eval video per task")
else:
    check(pf is None, "control: no human video")
base = PackedRobotDataset(packed_dir=r["packed_dir"], **{k: v for k, v in r.items() if k != "packed_dir"})
check(len(base) == N_FRAMES, f"robot samples {len(base)}")
if PRIOR:
    check((pc["p_human"], pc["p_drop_robot"]) == (0.8, 0.5), f"p_human {pc['p_human']}, p_drop_robot {pc['p_drop_robot']}")
    ds = PriorPromptedRobotDataset(base, prior_file=pf, p_human=pc["p_human"], p_drop_robot=pc["p_drop_robot"])
    flag = "has_human"
else:
    ds = PromptedRobotDataset(base, prompt_file=pf, p_prompt=pc["p_prompt"], p_null_vtt=pc["p_null_vtt"])
    flag = "has_context"
items = [ds[i] for i in np.random.default_rng(0).choice(len(ds), 64, replace=False)]
frac = np.mean([bool(it[flag]) for it in items])
check((0.6 < frac < 0.95) if HUMAN else frac == 0.0, f"fraction with a human video in a sample of 64: {frac:.2f}")

print("-- model")
model = FMoT(FMoTConfig(**m))
if init.exists():
    missing, unexpected = model.load_state_dict(st["model_state_dict"], strict=False)
    if PRIOR and cfg.get("init_prior_adapter"):
        model.prior.load_state_dict(torch.load(cfg["init_prior_adapter"], map_location="cpu", weights_only=True))
    new_mod = ("far_query", "far_out", "prior") if PRIOR else ("far_query", "far_out", "context_in", "context_pos_emb",
                                                                "type_emb_context")
    new = sorted({k.split(".")[0] if not k.startswith("blocks") else "blocks.*.experts.C" for k in missing})
    check(not unexpected and all(("experts.C" in k and not PRIOR) or k.split(".")[0] in new_mod for k in missing),
          f"stage-1 weights load; new modules only: {new}")
B = 3 if PRIOR else 2
pick = items[:B]
if PRIOR and HUMAN:  # one sample of each kind: robot prior only, human only, both
    kinds = {(bool(it["has_human"]), bool(it["has_robot_prior"])): it for it in items}
    pick = [kinds.get(k, items[0]) for k in ((False, True), (True, False), (True, True))]
batch = {"dino_features_list": [torch.randn(B, 305, 1024) for _ in range(3)],
         "task_cond": torch.stack([it["task_cond"] for it in pick]),
         "task_null": torch.tensor([False, True] if not PRIOR else [False] * B), "embodiment": torch.zeros(B, dtype=torch.long),
         "is_robot": torch.ones(B, dtype=torch.bool), "motion": torch.stack([it["motion"] for it in pick]),
         "motion_mask": torch.stack([it["motion_mask"] for it in pick]).float(),
         "motion_state": torch.stack([it["motion_state"] for it in pick]),
         "actions": torch.randn(B, 32, 14), "proprio": torch.randn(B, 16), "current_patches": torch.randn(B, 300, 1024),
         "future_patches": torch.randn(B, 300, 1024), "world_base": torch.ones(B, 300), "world_valid": torch.ones(B, dtype=torch.bool),
         "far_motion": torch.stack([it["far_motion"] for it in pick]), "far_mask": torch.stack([it["far_mask"] for it in pick])}
if PRIOR:
    for k in ("human_tpt", "human_frames", "has_human", "has_robot_prior"):
        batch[k] = torch.stack([it[k] for it in pick])
    print(f"        batch kinds (has_human, has_robot_prior): {[(bool(a), bool(b)) for a, b in zip(batch['has_human'], batch['has_robot_prior'])]}")
    if init.exists():  # robot-prior path at init == the stage-1 model (adapter correction starts at zero)
        ref = FMoT(FMoTConfig(**{k: v for k, v in m.items() if not k.startswith("prior")}))
        ref.load_state_dict(st["model_state_dict"], strict=False)
        ref.far_query.data.copy_(model.far_query.data)
        ref.far_out.load_state_dict(model.far_out.state_dict())
        rb = {k: (v[:1] if torch.is_tensor(v) else [x[:1] for x in v]) for k, v in batch.items()}
        rb["has_robot_prior"], rb["has_human"] = torch.tensor([True]), torch.tensor([False])
        torch.manual_seed(0)
        _, t_new = fmot_loss(model, rb, loss)
        rb2 = {k: v for k, v in rb.items() if k not in ("human_tpt", "human_frames", "has_human", "has_robot_prior")}
        torch.manual_seed(0)
        _, t_ref = fmot_loss(ref, rb2, loss)
        same = all(abs(t_new[k] - t_ref[k]) < 1e-5 for k in t_ref)
        check(same, f"robot-prior path at init reproduces the stage-1 model: {t_new} vs {t_ref}")
        del ref
else:
    batch["context"] = torch.stack([it["context"] for it in pick])
    batch["has_context"] = torch.tensor([True, False])
lv, terms = fmot_loss(model, batch, loss)
lv.backward()
need = {"far_robot"} | ({"prior_human"} if PRIOR and HUMAN else set())
check(torch.isfinite(lv).item() and need <= set(terms) and all(math.isfinite(v) for v in terms.values()),
      f"forward/backward finite: {({k: round(v, 3) for k, v in terms.items()})}")
if PRIOR:
    g = {n: p.grad for n, p in model.prior.named_parameters()}
    live = sorted({n.split(".")[0] for n, v in g.items() if v is not None and v.abs().sum() > 0})
    check("delta" in live and ("infer" in live) == HUMAN,
          f"adapter parts with gradient: {live}")
if HG:  # a human-only batch: world loss reaches the shared modules, nothing reaches the motion branch's output
    from lila_fmot.prompts import HumanGenWindowDataset
    hd = HumanGenWindowDataset(data["humangen"]["packed"], data["humangen"]["prior_file"], r["task_cond_dir"])
    hits = [hd[i] for i in np.random.default_rng(0).choice(len(hd), 2, replace=False)]
    print(f"        HumanGen windows {len(hd)}; patches kept for the world loss {np.mean([float(h['world_base'].mean()) for h in hits]):.2f}")
    hb = {"dino_features_list": [torch.randn(2, 305, 1024) for _ in range(3)], "is_robot": torch.zeros(2, dtype=torch.bool),
          "current_patches": torch.randn(2, 300, 1024), "future_patches": torch.randn(2, 300, 1024),
          "actions": torch.zeros(2, 32, 14), "proprio": torch.zeros(2, 16)}
    for k in ("task_cond", "task_null", "embodiment", "motion", "motion_mask", "motion_state", "world_base", "world_valid",
              "human_tpt", "human_frames", "has_human", "has_robot_prior"):
        hb[k] = torch.stack([h[k] for h in hits])
    hb["motion_mask"] = hb["motion_mask"].float()
    model.zero_grad(set_to_none=True)
    lv2, t2 = fmot_loss(model, hb, loss)
    lv2.backward()
    gm = lambda pre: sum(float(p.grad.abs().sum()) for n, p in model.named_parameters() if n.startswith(pre) and p.grad is not None)  # noqa: E731
    check(t2["world_human"] > 0 and t2["motion_human"] == 0 and gm("motion_out") == 0 and gm("dino_adapters") > 0
          and gm("prior.infer") > 0, f"human-only batch: world {t2['world_human']:.3f}, motion {t2['motion_human']}, "
          f"grad motion_out {gm('motion_out'):.1e}, adapters {gm('dino_adapters'):.1e}, prior.infer {gm('prior.infer'):.1e}")
print("== PREFLIGHT STAGE 2", "PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)
