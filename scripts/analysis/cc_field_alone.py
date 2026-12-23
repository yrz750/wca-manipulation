"""Why do some contact fields carry no offline value? (design v4 §6.2; follow-up of cc_field_value.py)

cc_field_value.py withholds one field while the others stay given, so a field whose information the others already
carry shows no value. Here, per frame and arm (the other arm keeps all its fields), with fixed flow noise and time:
  alone   L(arm: nothing given) - L(arm: only this field given)    what the field carries by itself
  extra   L(arm: all but this field) - L(arm: all given)           what it adds to the others (as cc_field_value.py)
both as a fraction of L(all given), split by how far the event the field describes is from the frame (the action chunk
covers the next 32 steps). Demonstrations the model has not trained on (randomized for a clean-only model).

  python scripts/analysis/cc_field_alone.py --run $FMOT_RUNS/e0_cc3 --step 40000 --per-task 40 --out $FMOT_ANALYSIS/cc3_field_alone.json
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
from lila_fmot.packed import CC_FIELDS, PackedRobotDataset, gripper_events  # noqa: E402
from lila_fmot.paths import expand  # noqa: E402
from train_fmot import Normalizer, collate, load_dino, make_batch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--step", type=int, required=True)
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
lcfg = LossConfig(**cfg["loss"])
H = ds.chunk_size

rng = np.random.default_rng(0)
by_task = defaultdict(list)
for i, e in enumerate(ds.episodes):
    by_task[e["task"]].append(i)
sel = []
for t, eps in sorted(by_task.items()):
    for _ in range(args.per_task):
        e_i = int(rng.choice(eps))
        sel.append(int(ds._starts[e_i]) + int(rng.integers(ds.episodes[e_i]["length"])))


def steps_to_events(idx):
    """Per arm: steps from the frame to its next event and to the one after (inf if none)."""
    e_i = int(np.searchsorted(ds._ends, idx, side="right"))
    ep, t = ds.episodes[e_i], idx - int(ds._starts[e_i])
    out = []
    for ev in gripper_events(np.asarray(ds.openness[ep["start"]:ep["start"] + ep["length"]])):
        nxt = [f - t for f, _ in ev if f > t]
        out.append((nxt[0] if nxt else np.inf, nxt[1] if len(nxt) > 1 else np.inf))
    return out


def loss(b, on):
    """Action flow loss per sample for the given field mask; the caller fixes the noise / time by the seed."""
    t = torch.sigmoid(torch.randn(b["actions"].shape[0], device=dev) * lcfg.time_sigma + lcfg.time_mu)
    a0 = torch.randn_like(b["actions"])
    xt = (1 - t[:, None, None]) * a0 + t[:, None, None] * b["actions"]
    out = m(t, b["dino_features_list"], b["task_cond"], embodiment=b["embodiment"], noisy_actions=xt, proprio=b["proprio"],
            task_null=b["task_null"], cc_on=on, **{k: b[k] for k in ("cc_pos", "cc_type", "cc_valid", "cc_rot", "cc_prog")})
    return (out["action_v"].float() - (b["actions"] - a0)).square().mean((1, 2)).cpu().numpy()


rows = []  # per (sample, arm): steps to the two events, base loss, per field alone / extra
with torch.no_grad():
    for s in range(0, len(sel), args.batch):
        idx = sel[s:s + args.batch]
        b = make_batch([collate([ds[i] for i in idx])], dev, torch.float32, dino, cfg["feat_layers"],
                       dino.config.num_register_tokens, norm)
        full = torch.ones_like(b["cc_on"])

        def run(on):
            torch.manual_seed(s)
            return loss(b, on)
        base, dts = run(full), [steps_to_events(i) for i in idx]
        for h in range(2):
            on = full.clone()
            on[:, h] = False
            none, alone, extra = run(on), {}, {}
            for fi, f in enumerate(CC_FIELDS):
                on = full.clone()
                on[:, h] = False
                on[:, h, fi] = True
                alone[f] = none - run(on)
                on = full.clone()
                on[:, h, fi] = False
                extra[f] = run(on) - base
            for j in range(len(idx)):
                rows.append({"dt1": float(dts[j][h][0]), "dt2": float(dts[j][h][1]), "base": float(base[j]),
                             **{f"alone_{f}": float(alone[f][j]) for f in CC_FIELDS},
                             **{f"extra_{f}": float(extra[f][j]) for f in CC_FIELDS}})
        print(f"  {s + len(idx)}/{len(sel)}", flush=True)
json.dump(rows, open(args.out, "w"))
R = {k: np.array([r[k] for r in rows]) for k in rows[0]}
base = R["base"].mean()


def line(name, sel_, fields):
    n = int(sel_.sum())
    cells = []
    for f in fields:
        for kind in ("alone", "extra"):
            v = R[f"{kind}_{f}"][sel_]
            cells.append(f"{100 * v.mean() / base:+6.2f}±{100 * v.std(ddof=1) / np.sqrt(n) / base:4.2f}%" if n > 1 else "      -      ")
    print(f"  {name:34s} {n:6d}  " + "  ".join(cells))


print(f"\n{len(rows)} (frame, arm) pairs, mean action loss with all fields {base:.5f}; chunk = next {H} steps")
print(f"next event within the chunk: {100 * (R['dt1'] <= H).mean():.1f}% of pairs; the event after it within the chunk: "
      f"{100 * (R['dt2'] <= H).mean():.1f}% (closest {R['dt2'].min():.0f} steps)")
hdr = lambda fs: "  " + " " * 42 + "  ".join(f"{f + ' ' + k:>13s}" for f in fs for k in ("alone", "extra"))  # noqa: E731
print("\nwhere / how, by steps to the arm's next event (the event they describe)\n" + hdr(("where", "how")))
for name, s_ in [(f"within the chunk (<= {H})", R["dt1"] <= H), (f"{H + 1}..{3 * H}", (R["dt1"] > H) & (R["dt1"] <= 3 * H)),
                 (f"> {3 * H}", (R["dt1"] > 3 * H) & np.isfinite(R["dt1"])), ("all with a next event", np.isfinite(R["dt1"]))]:
    line(name, s_, ("where", "how"))
print("\nnext, by steps to the event after the next (the event it describes)\n" + hdr(("next",)))
for name, s_ in [(f"{H + 1}..{3 * H}", (R["dt2"] > H) & (R["dt2"] <= 3 * H)), (f"> {3 * H}", (R["dt2"] > 3 * H) & np.isfinite(R["dt2"])),
                 ("all with a second event", np.isfinite(R["dt2"]))]:
    line(name, s_, ("next",))
print("\nstage\n" + hdr(("stage",)))
for name, s_ in [("arm has a next event", np.isfinite(R["dt1"])), ("arm after its last event / no events", ~np.isfinite(R["dt1"])),
                 ("all", np.ones(len(rows), bool))]:
    line(name, s_, ("stage",))
