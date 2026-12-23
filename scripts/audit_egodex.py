"""Full-dataset quality audit of EgoDex episodes, plus normalization stats.

An episode is kept only if:
  - the MP4 decodes and its frame count matches the HDF5 pose count (+-1 frame),
  - every camera / hand-joint transform is finite,
  - the camera never jumps more than CAM_STEP_M or CAM_STEP_DEG between frames,
  - valid contact points never jump more than CONTACT_STEP_M between frames,
  - it is long enough for one window and at least MIN_VALID_FRAC of frames have a valid hand.
Stats (train-side, kept episodes only): 1st/99th percentile of thumb-index aperture,
used as the [0, 1] openness range.

  python -I scripts/audit_egodex.py --root /data/.../part2_extract --out audit_part2.json
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

cv2.setNumThreads(1)  # one decoder thread per worker process; parallelism comes from the pool
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lila_fmot.sources import egodex  # noqa: E402

CAM_STEP_M = 0.05
CAM_STEP_DEG = 10.0
CONTACT_STEP_M = 0.10
MIN_FRAMES = 23  # one 0.73 s window at 30 Hz plus the anchor
MIN_VALID_FRAC = 0.2


def audit(path: str) -> dict:
    rec = {"path": path, "task": Path(path).parent.name, "keep": False, "reasons": []}
    try:
        cap = cv2.VideoCapture(str(Path(path).with_suffix(".mp4")))
        n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, _ = cap.read()
        cap.release()
        if not ok:
            rec["reasons"].append("video_unreadable")
        with h5py.File(path, "r") as f:
            joints_finite = all(np.isfinite(f[f"transforms/{n}"][:]).all() for n in f["transforms"])
        ep = egodex.load_episode(path)
    except Exception as e:  # corrupted files are rejected, not fatal
        rec["reasons"].append(f"error:{type(e).__name__}:{e}")
        return rec
    n = len(ep)
    rec.update(frames=n, video_frames=n_video, valid_frac=float(ep.valid.any(1).mean()))
    if abs(n_video - n) > 1:
        rec["reasons"].append("frame_count_mismatch")
    if not joints_finite or not np.isfinite(ep.w2c).all():
        rec["reasons"].append("non_finite_pose")
    else:
        c2w = np.linalg.inv(ep.w2c)
        step_t = np.linalg.norm(np.diff(c2w[:, :3, 3], axis=0), axis=-1)
        rel = np.einsum("tji,tjk->tik", c2w[:-1, :3, :3], c2w[1:, :3, :3])
        step_r = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1)))
        rec.update(max_cam_step_m=float(step_t.max(initial=0)), max_cam_step_deg=float(step_r.max(initial=0)))
        if step_t.max(initial=0) > CAM_STEP_M or step_r.max(initial=0) > CAM_STEP_DEG:
            rec["reasons"].append("camera_jump")
        world = np.einsum("tij,thj->thi", c2w[:, :3, :3], ep.contact_cam) + c2w[:, None, :3, 3]
        both = ep.valid[1:] & ep.valid[:-1]
        jumps = np.linalg.norm(np.diff(world, axis=0), axis=-1)[both]
        rec["max_contact_step_m"] = float(jumps.max(initial=0))
        if jumps.max(initial=0) > CONTACT_STEP_M:
            rec["reasons"].append("contact_jump")
    if n < MIN_FRAMES:
        rec["reasons"].append("too_short")
    if rec["valid_frac"] < MIN_VALID_FRAC:
        rec["reasons"].append("few_valid_hand_frames")
    rec["keep"] = not rec["reasons"]
    if rec["keep"]:
        rec["_apertures"] = ep.aperture_m[ep.valid].tolist()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--tasks", nargs="*", default=None, help="only these task subdirectories of --root")
    args = ap.parse_args()
    paths = sorted(str(p) for p in Path(args.root).rglob("*.hdf5")
                   if args.tasks is None or p.parent.name in args.tasks)
    with ProcessPoolExecutor(args.workers) as ex:
        recs = list(ex.map(audit, paths, chunksize=16))
    apertures = np.concatenate([np.asarray(r.pop("_apertures")) for r in recs if "_apertures" in r])
    reasons = {}
    for r in recs:
        for reason in r["reasons"]:
            key = reason.split(":")[0]
            reasons[key] = reasons.get(key, 0) + 1
    kept = [r for r in recs if r["keep"]]
    summary = {
        "root": args.root, "episodes": len(recs), "kept": len(kept),
        "kept_hours": sum(r["frames"] for r in kept) / egodex.FPS / 3600,
        "reject_reasons": reasons,
        "aperture_m_p1_p99": np.percentile(apertures, [1, 99]).tolist(),
        "tasks_kept": dict(sorted({t: sum(r["task"] == t for r in kept) for t in {r["task"] for r in kept}}.items())),
        "thresholds": {"cam_step_m": CAM_STEP_M, "cam_step_deg": CAM_STEP_DEG,
                       "contact_step_m": CONTACT_STEP_M, "min_frames": MIN_FRAMES, "min_valid_frac": MIN_VALID_FRAC},
    }
    json.dump({"summary": summary, "episodes": recs}, open(args.out, "w"))
    print(json.dumps({k: v for k, v in summary.items() if k != "tasks_kept"}, indent=2))
    print("tasks:", len(summary["tasks_kept"]))


if __name__ == "__main__":
    main()
