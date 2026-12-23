"""Pre-flight check for an E0 run (design v4: is contact context worth it?). Refuses unless the config is the E0 arm it
claims to be and the three arms differ only in what defines them:
  lila    LiLa (no contact information)
  branch  LiLa + contact-point branch (the control architecture)
  cc      LiLa + oracle contact context (per arm: TCP at the next gripper event), no branch
Common: low data, from scratch, clean demonstrations only (2,466 episodes), 40k steps, cosine 2e-4 -> 5e-5, batch 128.

  python scripts/checks/preflight_e0.py configs/e0/cc.json --arm cc --nproc 2
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lila_fmot.losses import LossConfig, fmot_loss  # noqa: E402
from lila_fmot.model import FMoT, FMoTConfig  # noqa: E402
from lila_fmot.packed import PackedRobotDataset, anchor_features, gripper_events  # noqa: E402
from lila_fmot.paths import expand  # noqa: E402

N_EP, N_FRAMES, STEPS = 2466, 460939, 40000
ARMS = {"lila": ({"use_motion": False, "mask_mode": "full"}, (0.0, 0.0)),
        "branch": ({"mask_mode": "full"}, (0.15, 0.15)),
        "cc": ({"use_motion": False, "mask_mode": "full", "contact_context": True}, (0.0, 0.0)),
        "cc2": ({"use_motion": False, "mask_mode": "full", "contact_context": True, "cc_version": 2}, (0.0, 0.0)),
        "cc3": ({"use_motion": False, "mask_mode": "full", "contact_context": True, "cc_version": 3, "cc_freqs": 6},
                (0.0, 0.0))}
ARM_KEYS = {"_comment", "output_dir", "model.use_motion", "model.contact_context", "loss.p_plan", "loss.p_hide_motion",
            "data.robot.contact_context", "data.robot.cc_jitter", "data.robot.cc_drop", "model.cc_version",
            "data.robot.cc_version", "data.robot.cc_field_drop", "model.cc_freqs", "data.robot.cc_jitter_z"}
ok = True


def check(cond, msg):
    global ok
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    ok &= bool(cond)


def flat(d, pre=""):
    return {k2: v2 for k, v in d.items() for k2, v2 in (flat(v, pre + k + ".").items() if isinstance(v, dict) else [(pre + k, v)])}


ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--arm", choices=list(ARMS), required=True)
ap.add_argument("--nproc", type=int, required=True)
ap.add_argument("--resume", action="store_true")
args = ap.parse_args()
raw = json.load(open(args.config))
cfg = expand(raw)
tr, r, m = cfg["train"], cfg["data"]["robot"], cfg["model"]
print(f"== {args.config} ({args.arm})\n   {raw.get('_comment', '')}")

print("-- schedule / data")
check(not cfg.get("init_checkpoint") and not cfg.get("init_fmot_checkpoint"), "from scratch")
check((tr["steps"], tr.get("lr_period_steps"), tr["lr"], tr["lr_min"]) == (STEPS, STEPS, 2e-4, 5e-5), "40k steps, cosine 2e-4 -> 5e-5")
check((tr["robot_batch"], tr.get("human_batch", 0), tuple(tr["betas"]), tr["weight_decay"], tr["grad_clip"]) ==
      (128, 0, (0.9, 0.99), 0.01, 1.0), "batch 128 robot / 0 human, AdamW(0.9, 0.99), wd 0.01, clip 1.0")
check(128 % (args.nproc * tr["grad_accum"]) == 0, f"{args.nproc} GPUs x accum {tr['grad_accum']}")
check(not any(k.startswith("human") for k in cfg["data"]) and "prior" not in cfg["data"] and "prompts" not in cfg["data"], "robot data only")
out = Path(cfg["output_dir"])
check((out / "last.pt").exists() if args.resume else not (out / "train_log.jsonl").exists(), f"output dir {out}")
ds = PackedRobotDataset(packed_dir=r["packed_dir"], **{k: v for k, v in r.items() if k != "packed_dir"})
check(r["data_mode"] == "clean" and len(ds.episodes) == N_EP and len(ds) == N_FRAMES,
      f"clean demonstrations only: {len(ds.episodes)} episodes, {len(ds)} frames ({len(ds) // 128} steps per epoch)")

print("-- arm")
want_model, (pp, ph) = ARMS[args.arm]
loss = LossConfig(**cfg["loss"])
check(m == want_model, f"model {m}")
check((loss.p_plan, loss.p_hide_motion, loss.p_act, loss.effect_beta, loss.robot_lila_term, loss.lambda_world) ==
      (pp, ph, 0.0, 0.0, False, 0.5), f"loss: plan / motion masking {pp} / {ph}, LiLa world loss")
CC = args.arm in ("cc", "cc2", "cc3")
check(bool(r.get("contact_context")) == CC and r.get("cc_version", 1) == m.get("cc_version", 1),
      f"dataset contact context {bool(r.get('contact_context'))}, version {r.get('cc_version', 1)}")
others = {}
for a in ARMS:
    p = Path(args.config).with_name(a + Path(args.config).name[len(args.arm):])
    if a != args.arm and p.exists():
        others[a] = flat(json.load(open(p)))
mine = flat(raw)
for a, o in others.items():
    diff = {k for k in set(mine) | set(o) if mine.get(k) != o.get(k)}
    check(diff <= ARM_KEYS, f"differs from {a} only in arm fields: {sorted(diff)}")
check(len(others) >= 2, f"compared with the other arms ({sorted(others)})")

print("-- model")
torch.manual_seed(0)
model = FMoT(FMoTConfig(**m))
print(f"        {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters")
rng = np.random.default_rng(0)
items = [ds[int(i)] for i in rng.choice(len(ds), 4, replace=False)]
if args.arm == "cc2":
    it = ds[int(rng.integers(len(ds)))]
    check(tuple(it["cc_pos"].shape) == (2, 2, 3) and tuple(it["cc_rot"].shape) == (2, 2, 6) and tuple(it["cc_prog"].shape) == (2, 2),
          "v2 anchors: two events per arm with orientation, progress")
if args.arm == "cc":
    bad = 0
    for idx in rng.choice(len(ds), 200, replace=False):
        e_i = int(np.searchsorted(ds._ends, idx, side="right"))
        ep, t = ds.episodes[e_i], int(idx - ds._starts[e_i])
        ev = gripper_events(ds.openness[ep["start"]:ep["start"] + ep["length"]])
        it = ds[int(idx)]
        for h in range(2):
            nxt = [(e, c) for e, c in ev[h] if e > t]
            if nxt and bool(it["cc_valid"][h]):
                ref = anchor_features(ds.contact_cam[ep["start"] + nxt[0][0], h])
                bad += int(np.abs(it["cc_pos"][h, 2].item() - ref[2]) > 1e-5 or int(it["cc_type"][h]) != int(nxt[0][1]))
            elif not nxt:
                bad += int(bool(it["cc_valid"][h]))
    check(bad == 0, f"anchors = TCP at the next gripper event (200 frames x 2 arms, {bad} mismatches; u, v carry the jitter)")
    drop = np.mean([not bool(ds[int(i)]["cc_valid"].any()) for i in rng.choice(len(ds), 300, replace=False)])
    check(0.25 < drop < 0.65, f"frames without any anchor (no upcoming event or withheld 20%): {drop:.2f}")
B = len(items)
batch = {"dino_features_list": [torch.randn(B, 305, 1024) for _ in range(3)], "task_cond": torch.stack([it["task_cond"] for it in items]),
         "task_null": torch.zeros(B, dtype=torch.bool), "embodiment": torch.zeros(B, dtype=torch.long),
         "is_robot": torch.ones(B, dtype=torch.bool), "motion": torch.stack([it["motion"] for it in items]),
         "motion_mask": torch.stack([it["motion_mask"] for it in items]).float(),
         "motion_state": torch.stack([it["motion_state"] for it in items]), "actions": torch.randn(B, 32, 14),
         "proprio": torch.randn(B, 16), "current_patches": torch.randn(B, 300, 1024), "future_patches": torch.randn(B, 300, 1024),
         "world_base": torch.ones(B, 300), "world_valid": torch.ones(B, dtype=torch.bool)}
if CC:
    for k in ("cc_pos", "cc_type", "cc_valid") + (("cc_rot", "cc_prog") if args.arm in ("cc2", "cc3") else ()) + \
            (("cc_on",) if args.arm == "cc3" else ()):
        batch[k] = torch.stack([it[k] for it in items])
    with torch.no_grad():  # gate alpha = 0 at init: the anchors cannot change the output yet
        t = torch.rand(B)
        kw = dict(embodiment=batch["embodiment"], noisy_actions=torch.randn(B, 32, 14), proprio=batch["proprio"])
        o1 = model(t, batch["dino_features_list"], batch["task_cond"], **kw,
                   **{k: batch[k] for k in ("cc_pos", "cc_type", "cc_valid", "cc_rot", "cc_prog", "cc_on") if k in batch})
        o0 = model(t, batch["dino_features_list"], batch["task_cond"], **kw)
    if args.arm == "cc3":
        # The DiT blocks are adaLN-Zero (every block is the identity at init), so no input reaches the actions at step 0.
        # Check the wiring on a copy whose block modulations are randomized, as after some training:
        check(not any(n.endswith("alpha") for n, _ in model.named_parameters()), "v3: no learned (zero-init) gate")
        import copy
        wired = copy.deepcopy(model)
        for n, p in wired.named_parameters():
            if "adaLN_modulation" in n:
                p.data.normal_(0, 0.02)
        ccb = {k: batch[k] for k in ("cc_pos", "cc_type", "cc_valid", "cc_rot", "cc_prog", "cc_on")}
        with torch.no_grad():
            off = dict(ccb, cc_on=torch.zeros_like(ccb["cc_on"]))
            junk = dict(off, cc_pos=torch.randn_like(ccb["cc_pos"]), cc_rot=torch.randn_like(ccb["cc_rot"]), cc_prog=torch.rand_like(ccb["cc_prog"]))
            a_off = wired(t, batch["dino_features_list"], batch["task_cond"], **kw, **off)["action_v"]
            a_junk = wired(t, batch["dino_features_list"], batch["task_cond"], **kw, **junk)["action_v"]
            a_none = wired(t, batch["dino_features_list"], batch["task_cond"], **kw)["action_v"]
            a_on = wired(t, batch["dino_features_list"], batch["task_cond"], **kw, **dict(ccb, cc_on=torch.ones_like(ccb["cc_on"])))["action_v"]
        check(torch.allclose(a_off, a_junk) and torch.allclose(a_off, a_none),
              "v3 wiring: withheld fields are absent (their values cannot change the actions; = no context)")
        check(not torch.allclose(a_on, a_off), f"v3 wiring: given fields change the actions (mean |diff| {(a_on - a_off).abs().mean():.2e})")
        on_b = dict(batch, cc_on=torch.ones_like(ccb["cc_on"]))
        lw, _ = fmot_loss(wired, on_b, loss)
        lw.backward()
        reach = {f: float(sum(p.grad.abs().sum() for n, p in wired.named_parameters() if n.startswith(f"cc_fields.{f}.") and p.grad is not None))
                 for f in ("where", "how", "next", "stage")}
        check(all(v > 0 for v in reach.values()), f"v3 wiring: the loss reaches every field encoder {({k: f'{v:.1e}' for k, v in reach.items()})}")
    else:
        check(torch.allclose(o1["action_v"], o0["action_v"]), "contact-context gates start closed (output unchanged at init)")
lv, terms = fmot_loss(model, batch, loss)
lv.backward()
check(torch.isfinite(lv).item() and all(math.isfinite(v) for v in terms.values()), f"forward/backward finite: {({k: round(v, 3) for k, v in terms.items()})}")
if args.arm == "cc3":
    on = np.array([ds[int(i)]["cc_on"].numpy() for i in rng.choice(len(ds), 400, replace=False)])
    check(0.12 < (~on.any((1, 2))).mean() < 0.3 and 0.45 < on.mean() < 0.65,
          f"v3 field dropout: all withheld {(~on.any((1, 2))).mean():.2f}, field given {on.mean():.2f}")
elif CC:
    g = sum(float(p.grad.abs().sum()) for n, p in model.named_parameters() if "cc_" in n and p.grad is not None)
    alpha = sum(float(p.grad.abs().sum()) for n, p in model.named_parameters() if n.endswith("alpha") and p.grad is not None)
    check(alpha > 0, f"gradient reaches the contact-context gates (alpha {alpha:.2e}, all cc parameters {g:.2e})")
print("== PREFLIGHT E0", "PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)
