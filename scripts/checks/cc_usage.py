"""Does a contact-context model actually use its contact input? (design v4; the check E0's C lacked)

On real training frames (dataset jitter / withholding off), with fixed flow noise and times:
  loss gap      action flow loss with the contact context given vs withheld: (L_off - L_on) / L_off
  sensitivity   sampled actions (10 Euler steps): mean |a(true context) - a(another sample's context)| divided by
                mean |a(noise 1) - a(noise 2)| (same context): how much the context moves the actions, in units of the
                policy's own sampling spread (cf. Advantage Guidance, arXiv 2610.19783)
For v3 also per field: the loss gap of withholding only that field.

  python scripts/checks/cc_usage.py --run <run dir> --step 40000 [--n 128] [--device cuda]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from lila_fmot.losses import LossConfig, fmot_loss  # noqa: E402
from lila_fmot.model import FMoT, FMoTConfig  # noqa: E402
from lila_fmot.packed import CC_FIELDS, PackedRobotDataset  # noqa: E402
from lila_fmot.paths import expand  # noqa: E402
from train_fmot import Normalizer, collate, load_dino, make_batch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--step", type=int, required=True)
ap.add_argument("--n", type=int, default=128)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--device", default="cuda")
args = ap.parse_args()
dev = torch.device(args.device)
cfg = expand(json.load(open(Path(args.run) / "config.json")))
m = FMoT(FMoTConfig(**cfg["model"]))
m.load_state_dict(torch.load(Path(args.run) / f"checkpoint_step_{args.step}.pt", map_location="cpu", weights_only=False)["model_state_dict"])
m = m.to(dev).eval()
ver = cfg["model"].get("cc_version", 1)
r = dict(cfg["data"]["robot"], cc_jitter=0.0, cc_jitter_z=0.0, cc_drop=0.0, cc_field_drop=0.0)
ds = PackedRobotDataset(**r)
dino = load_dino(cfg["dino_checkpoint"], dev, torch.float32)
norm = Normalizer(cfg["norm_stats"], dev)
lcfg = LossConfig(**cfg["loss"])
KEYS = ("cc_pos", "cc_type", "cc_valid", "cc_rot", "cc_prog", "cc_on")


def withheld(b, fields=None):
    """The batch with all contact fields (or the given v3 fields) withheld."""
    b = dict(b)
    if ver == 3:
        on = b["cc_on"].clone()
        for f in (fields or CC_FIELDS):
            on[:, :, CC_FIELDS.index(f)] = False
        b["cc_on"] = on
    else:
        b["cc_valid"] = torch.zeros_like(b["cc_valid"])
    return b


@torch.no_grad()
def sample(b, noise):
    x = noise.clone()
    kw = {k: b[k] for k in KEYS if k in b}
    for i in range(10):
        t = torch.full((x.shape[0],), i / 10, device=dev)
        out = m(t, b["dino_features_list"], b["task_cond"], embodiment=b["embodiment"], noisy_actions=x, proprio=b["proprio"],
                task_null=b["task_null"], **kw)
        x = x + out["action_v"].float() / 10
    return x


rng = np.random.default_rng(0)
sel = rng.choice(len(ds), args.n, replace=False)
gaps, field_gaps, d_ctx, d_noise = [], {f: [] for f in CC_FIELDS}, [], []
for s in range(0, args.n, args.batch):
    items = [ds[int(i)] for i in sel[s:s + args.batch]]
    b = make_batch([collate(items)], dev, torch.float32, dino, cfg["feat_layers"], dino.config.num_register_tokens, norm)
    if ver == 3:
        b["cc_on"] = torch.ones_like(b["cc_on"])  # all fields given (where defined)
    with torch.no_grad():
        losses = {}
        for name, bb in [("on", b), ("off", withheld(b))] + ([(f, withheld(b, [f])) for f in CC_FIELDS] if ver == 3 else []):
            torch.manual_seed(1000 + s)
            losses[name] = fmot_loss(m, bb, lcfg)[1]["action_robot"]
    gaps.append((losses["off"] - losses["on"]) / losses["off"])
    for f in (CC_FIELDS if ver == 3 else ()):
        field_gaps[f].append((losses[f] - losses["on"]) / losses["off"])
    g = torch.Generator(device=dev).manual_seed(2000 + s)
    n1, n2 = (torch.randn(b["actions"].shape, generator=g, device=dev) for _ in range(2))
    rolled = dict(b, **{k: torch.roll(b[k], 1, 0) for k in KEYS if k in b})  # another sample's contact context
    a1 = sample(b, n1)
    d_ctx.append(float((a1 - sample(rolled, n1)).abs().mean()))
    d_noise.append(float((a1 - sample(b, n2)).abs().mean()))
print(f"{args.run} step {args.step} (contact context v{ver}), {args.n} frames")
print(f"  action loss gap (withheld vs given): {100 * np.mean(gaps):+.1f}%")
if ver == 3:
    print("  per field (withhold only it):", {f: f"{100 * np.mean(v):+.1f}%" for f, v in field_gaps.items()})
print(f"  sensitivity: |da| other context {np.mean(d_ctx):.4f} / |da| other noise {np.mean(d_noise):.4f} = {np.mean(d_ctx) / np.mean(d_noise):.2f}")
