"""Train / test parity of the contact context (design v4, v2 / v3 fields).

Replays demonstration episodes through the evaluation client's own tracking code (eval_root/robotwin_infer.py:
_cc_track with the anchor-advance rule, _cc_inputs_v2) as if they were rollouts: the episode's own gripper events are the
recorded anchors (in the recorder's format), each frame becomes an observation (endpose built so that the client's TCP
in the camera frame equals the training contact_cam), and the client's fields must equal the training fields of the same
frame (lila_fmot.packed.contact_anchor_v2) exactly.
With the robust advance rule, two perturbed replays of the same episodes as well: (a) gripper flicker, every event
followed by two quick flips back and forth; (b) every first close of an arm 10 cm off its anchor (the TCP shifted until
the release). Outside the perturbed windows the anchor pointers must equal the clean replay's.

  python scripts/checks/test_cc_parity.py --packed ${FMOT_DATA}/packed_robotwin50 --episodes 200 [--advance robust]
"""

import argparse
import contextlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval_root"))
from lila_fmot.packed import anchor_features, contact_anchor_v2, gripper_events  # noqa: E402
from lila_fmot.sources.robotwin import TCP_OFFSET_M  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--packed", required=True)
ap.add_argument("--episodes", type=int, default=200)
ap.add_argument("--advance", default="robust", choices=["robust", "near", "flip"])
args = ap.parse_args()
os.environ.update({"FMOT_CC_MODE": "oracle", "FMOT_CC_ADVANCE": args.advance})
import robotwin_infer as ri  # noqa: E402

eps = [e for e in json.load(open(Path(args.packed) / "episodes.json")) if e["split"] == "demo_clean"]
z = np.load(Path(args.packed) / "arrays.npz", mmap_mode="r")
C, O, S = z["contact_cam"], z["openness"], z["state"]
rng = np.random.default_rng(0)


def replay(task, anchors, cc, op, st, check=None):
    """Feed the frames to the client's tracker; returns the anchor pointers per frame (and checks the fields)."""
    pol = object.__new__(ri.RobotWinInference)  # the client's methods without loading a model
    pol.cfg, pol.device, pol.task_name = {"model": {"cc_version": 3}}, "cpu", task
    pol.cc_version, pol.cc_advance, pol.cc_gate, pol.cc_noise, pol.cc_seed = 3, args.advance, None, None, 0
    pol.cc_events = anchors
    pol._cc_reset_track()
    ks, bad = [], 0
    for t in range(len(op)):
        endpose = {}
        for h, side in enumerate(("left", "right")):
            q = st[t, 8 * h + 3:8 * h + 7]  # w, x, y, z
            tcp_offset = Rotation.from_quat([q[1], q[2], q[3], q[0]]).apply([TCP_OFFSET_M, 0.0, 0.0])
            endpose[f"{side}_endpose"] = np.concatenate([cc[t, h] - tcp_offset, q])  # identity extrinsic: TCP = contact_cam
            endpose[f"{side}_gripper"] = float(op[t, h])
        obs = {"endpose": endpose, "observation": {"head_camera": {"extrinsic_cv": np.hstack([np.eye(3), np.zeros((3, 1))])}}}
        with contextlib.redirect_stdout(io.StringIO()):
            pol._cc_track(obs)
        ks.append(tuple(pol.cc_k))
        if check is not None:
            got = {k: v.numpy()[0] for k, v in pol._cc_inputs_v2().items()}
            want = {k: v.numpy() for k, v in contact_anchor_v2(*check, t).items()}
            if not all(np.allclose(got[k], want[k], atol=1e-5) for k in want):
                bad += 1
                if bad <= 3:
                    print(f"MISMATCH {task} t={t}:", {k: (got[k].round(3).tolist(), want[k].round(3).tolist())
                                                     for k in want if not np.allclose(got[k], want[k], atol=1e-5)})
    return np.array(ks), bad


n_frames = n_bad = 0
pert = {"flicker": [0, 0], "off-anchor": [0, 0]}  # frames compared, frames differing
for e in rng.choice(eps, min(args.episodes, len(eps)), replace=False):
    b, n = e["start"], e["length"]
    cc, op, st = np.asarray(C[b:b + n]), np.asarray(O[b:b + n]), np.asarray(S[b:b + n])
    events = gripper_events(op)
    anchors = {side: [anchor_features(cc[f, h]).tolist() + [int(c)] + st[f, 8 * h + 3:8 * h + 7].tolist()
                      for f, c in events[h]] for h, side in enumerate(("left", "right"))}
    ks, bad = replay(e["task"], anchors, cc, op, st, check=(cc, op, st))
    n_frames, n_bad = n_frames + n, n_bad + bad
    if args.advance != "robust":
        continue
    # (a) flicker: after each event frame f, two frames back in the previous gripper state, then the new state again
    op_f, skip = op.copy(), np.zeros(n, bool)
    for h in range(2):
        for f, _ in events[h]:
            if f + 3 < n:
                op_f[f + 1:f + 3, h] = op[f - 1, h]
                skip[f:f + ri.CC_DEBOUNCE + 2] = True
    ks_f, _ = replay(e["task"], anchors, cc, op_f, st)
    pert["flicker"][0] += int((~skip).sum())
    pert["flicker"][1] += int((ks_f[~skip] != ks[~skip]).any(1).sum())
    # (b) off-anchor: each arm's first close happens 10 cm off its anchor; the release is at its anchor
    cc_o, skip = cc.copy(), np.zeros(n, bool)
    for h in range(2):
        closes = [f for f, c in events[h] if c]
        opens = [f for f, c in events[h] if not c and closes and f > closes[0]]
        if closes and opens:
            cc_o[closes[0]:opens[0], h] += np.array([0.1, 0.0, 0.0])
            skip[closes[0]:opens[0]] = True
    ks_o, _ = replay(e["task"], anchors, cc_o, op, st)
    pert["off-anchor"][0] += int((~skip).sum())
    pert["off-anchor"][1] += int((ks_o[~skip] != ks[~skip]).any(1).sum())
print(f"advance={args.advance}: {n_frames} frames of {min(args.episodes, len(eps))} episodes, {n_bad} mismatches")
ok = n_bad == 0
for name, (m, d) in (pert.items() if args.advance == "robust" else ()):
    print(f"  perturbed ({name}): {m} frames outside the perturbed windows, {d} with other anchor pointers")
    ok &= d == 0
print("PARITY", "PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)
