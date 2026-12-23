"""Compile demonstrations into contact programs (lila_fmot/program.py), one .npz per episode.

Each file holds the program arrays plus its keyframes as JPEG (320x240, same crop as training images) and,
for human episodes, the per-keyframe agent patch mask (hands + forearms, 15x20), so prompt DINO tokens can
drop the demonstrator's appearance. Only keyframes are decoded (seek), so memory per worker stays small.
Re-running skips finished episodes.

  robot: python scripts/build_program_cache.py robot --root $FMOT_DATA/robotwin10_plan2 --out-dir $FMOT_DATA/programs_robot
  human: python scripts/build_program_cache.py human --audit $FMOT_DATA/egodex_audit_plan2.json --out-dir $FMOT_DATA/programs_human
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

cv2.setNumThreads(1)
import h5py  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lila_fmot import motion, program  # noqa: E402
from lila_fmot.data import CropResize, agent_points_world, patch_mask_from_points  # noqa: E402
from lila_fmot.sources import egodex, robotwin  # noqa: E402

ROBOT_FPS = 32 / 0.73  # robot steps per second implied by the speed alignment (scripts/speed_stats.py)
JPEG_QUALITY = 95


def _jpg(rgb):
    return cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1].tobytes()


def _save(out: Path, prog: dict, images: list, agent_masks=None, **meta):
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = {k: v for k, v in prog.items()}
    obj = np.empty(len(images), dtype=object)
    obj[:] = [_jpg(im) for im in images]
    arr["keyframe_jpg"] = obj
    if agent_masks is not None:
        arr["keyframe_agent"] = np.stack(agent_masks).astype(np.float32)
    for k, v in meta.items():
        arr[k] = np.asarray(v)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, **arr)
    tmp.rename(out)


def robot_job(args):
    path, out_dir = args
    p = Path(path)
    out = Path(out_dir) / p.parts[-4] / f"{p.parts[-3]}_{p.stem}.npz"  # <task>/<demo_split>_<episode>.npz
    if out.exists():
        return str(out), True
    ep = robotwin.load_episode(path)
    prog = program.compile_program(ep.contact_cam, ep.openness, np.ones((len(ep), 2), bool), ROBOT_FPS)
    # RoboTwin frames decode straight to RGB (official loader: "does not need a BGR2RGB conversion")
    images = [robotwin.load_frame(path, int(k)) for k in prog["keyframes"]]
    _save(out, prog, images, task=p.parts[-4], split=p.parts[-3], source=path, embodiment="robot")
    return str(out), True


def human_job(args):
    path, out_dir, aperture = args
    p = Path(path)
    out = Path(out_dir) / p.parent.name / f"{p.stem}.npz"
    if out.exists():
        return str(out), True
    ep = egodex.load_episode(path)
    pts = motion.to_anchor_camera(ep.contact_cam, ep.w2c, 0)  # first camera frame: head motion removed
    lo, hi = aperture
    opening = np.clip((ep.aperture_m - lo) / (hi - lo), 0.0, 1.0)
    prog = program.compile_program(pts, opening, ep.valid, egodex.FPS)
    cap = cv2.VideoCapture(str(p.with_suffix(".mp4")))
    frames = []
    for k in prog["keyframes"]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(k))
        ok, fr = cap.read()
        if not ok:
            cap.release()
            return str(out), False
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    cr = CropResize(frames[0].shape[1], frames[0].shape[0])
    kmat = cr.intrinsics(ep.intrinsics)
    with h5py.File(path, "r") as f:
        agent_world = agent_points_world(f)
    masks = []
    for k in prog["keyframes"]:
        pa = agent_world[int(k)] @ ep.w2c[int(k), :3, :3].T + ep.w2c[int(k), :3, 3]
        pa = pa[pa[:, 2] > motion.MIN_DEPTH_M]
        masks.append(patch_mask_from_points(motion.project(pa, kmat), dilate=0))
    _save(out, prog, [cr.image(fr) for fr in frames], masks, task=p.parent.name, source=path,
          embodiment="human", description=ep.description)
    return str(out), True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("domain", choices=["robot", "human"])
    ap.add_argument("--root", help="robot: task root with <task>/<demo_*>/data/*.hdf5")
    ap.add_argument("--audit", help="human: audit json (kept episodes, aperture p1/p99)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    out_dir = str(Path(args.out_dir).resolve())
    if args.domain == "robot":
        jobs = [(str(p), out_dir) for p in sorted(Path(args.root).glob("*/demo_*/data/*.hdf5"))][: args.limit]
        fn = robot_job
    else:
        audit = json.load(open(args.audit))
        ap_range = tuple(audit["summary"]["aperture_m_p1_p99"])
        jobs = [(r["path"], out_dir, ap_range) for r in audit["episodes"] if r["keep"]][: args.limit]
        fn = human_job
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(fn, jobs, chunksize=8))
    ok = [f for f, good in res if good]
    bad = [j[0] for j, (_, good) in zip(jobs, res) if not good]
    index = {"domain": args.domain, "files": [str(Path(f).relative_to(out_dir)) for f in ok], "failed": bad}
    Path(out_dir, f"index_{args.domain}.json").write_text(json.dumps(index))
    print(f"{args.domain}: {len(ok)} programs, {len(bad)} failed")


if __name__ == "__main__":
    main()
