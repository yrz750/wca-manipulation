"""Precompute EgoDex training windows (audit-kept episodes only) into per-episode .npz.

Each episode's MP4 is decoded once sequentially; windows use the same
`lila_fmot.data.build_window` as the online dataset. Images are stored as JPEG
(quality 95) at 320x240. Re-running skips finished episodes.

  python -I scripts/build_egodex_cache.py --audit .../egodex_audit_part2.json --out-dir .../egodex_cache_part2
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import cv2

cv2.setNumThreads(1)  # one decoder thread per worker process; parallelism comes from the pool
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lila_fmot.data import WindowSpec, agent_points_world, build_window, window_anchors  # noqa: E402
from lila_fmot.sources import egodex  # noqa: E402

JPEG_QUALITY = 95


def _out_path(out_dir: Path, path: str) -> Path:
    p = Path(path)
    return out_dir / p.parent.name / f"{p.stem}.npz"


def build_episode(args):
    path, out_dir, spec_kwargs, stride = args
    out = _out_path(Path(out_dir), path)
    if out.exists():
        with np.load(out, allow_pickle=True) as z:
            return str(out), len(z["motion"])
    spec = WindowSpec(**spec_kwargs)
    ep = egodex.load_episode(path)
    anchors = list(window_anchors(len(ep), spec, stride))
    anchor_set, span = set(anchors), spec.window
    need = anchor_set | {a + span for a in anchors}
    with h5py.File(path, "r") as f:
        agent_world = agent_points_world(f)

    def jpg(img):
        return cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1].tobytes()

    # Streamed: a window is built (and its images JPEG-encoded) as soon as its future frame is decoded, and a
    # frame is dropped once no later window needs it, so a worker holds ~one window span of full-res frames
    # (the previous version kept every needed 1920x1080 frame of the episode: several GB for long episodes).
    # Same windows, same order: anchors complete in increasing order.
    windows, frames, cap, i = [], {}, cv2.VideoCapture(str(Path(path).with_suffix(".mp4"))), 0
    while need and i <= max(need):
        ok, fr = cap.read()
        if not ok:
            break
        if i in need:
            frames[i] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        a = i - span
        if a in anchor_set and a in frames and i in frames:
            win = build_window(ep, agent_world, frames[a], frames[i], a, spec)
            win["image"], win["future_image"] = jpg(win["image"]), jpg(win["future_image"])
            windows.append(win)
        frames.pop(a, None)
        if i not in anchor_set:
            frames.pop(i, None)
        i += 1
    cap.release()
    if not windows:
        return str(out), 0

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    arrays = {k: np.stack([w[k] for w in windows]) for k in ("motion", "motion_mask", "motion_state", "world_base", "agent_mask")}
    for key in ("image", "future_image"):
        obj = np.empty(len(windows), dtype=object)
        obj[:] = [w[key] for w in windows]
        arrays[key] = obj
    np.savez(tmp, **arrays)
    tmp.rename(out)
    return str(out), len(windows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    audit = json.load(open(args.audit))
    spec = WindowSpec(aperture_range_m=tuple(audit["summary"]["aperture_m_p1_p99"]))
    paths = sorted(r["path"] for r in audit["episodes"] if r["keep"])[: args.limit]
    jobs = [(p, str(Path(args.out_dir).resolve()), asdict(spec), args.stride) for p in paths]
    with ProcessPoolExecutor(args.workers) as ex:
        results = list(ex.map(build_episode, jobs, chunksize=4))
    results = [(f, n) for f, n in results if n > 0]
    index = {"audit": args.audit, "spec": asdict(spec), "stride": args.stride,
             "files": [str(Path(f).relative_to(Path(args.out_dir).resolve())) if Path(f).is_absolute() and
                       Path(f).is_relative_to(Path(args.out_dir).resolve()) else f for f, _ in results],
             "counts": [n for _, n in results]}
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    json.dump(index, open(Path(args.out_dir) / "index.json", "w"))
    print(f"episodes {len(results)}, windows {sum(index['counts'])}")


if __name__ == "__main__":
    main()
