"""Gate (a): draw anchor-camera contact trajectories on anchor frames for both domains.

Usage:
  python -I scripts/gate_motion_overlay.py robotwin <episode.hdf5> --anchors 20 50 80 --out DIR
  python -I scripts/gate_motion_overlay.py vitra <manifest_entry.jsonl> --out DIR
  python -I scripts/gate_motion_overlay.py egodex <i.hdf5> [<j.hdf5> ...] --out DIR
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lila_fmot import motion  # noqa: E402
from lila_fmot.sources import egodex, robotwin, vitra  # noqa: E402

COLORS = ((0, 0, 255), (255, 0, 0))  # left red, right blue (BGR)


def draw(img, pts_anchor, valid, k):
    uv = motion.project(pts_anchor, k)
    for hand in range(2):
        prev = None
        for i in range(len(uv)):
            if not valid[i, hand]:
                prev = None
                continue
            p = tuple(int(x) for x in uv[i, hand])
            shade = tuple(int(c * (0.4 + 0.6 * i / max(1, len(uv) - 1))) for c in COLORS[hand])
            if prev is not None:
                cv2.line(img, prev, p, shade, 2)
            prev = p
        if valid[0, hand]:
            cv2.circle(img, tuple(int(x) for x in uv[0, hand]), 6, COLORS[hand], 2)
    return img


def run_robotwin(path, anchors, horizon, out):
    ep = robotwin.load_episode(path)
    panels = []
    for a in anchors:
        sl = slice(a, min(a + horizon, len(ep)))
        pts = motion.to_anchor_camera(ep.contact_cam[sl], ep.w2c[sl], 0)
        valid = np.ones(pts.shape[:2], bool)
        img = robotwin.load_frame(path, a)
        panels.append(draw(img, pts, valid, ep.intrinsics))
        m, _ = motion.encode_motion(pts, ep.openness[sl], valid)
        print(f"robot anchor {a}: u/v range {m[:, [0, 1, 4, 5]].min():.3f}..{m[:, [0, 1, 4, 5]].max():.3f}, "
              f"rho range {m[:, [2, 6]].min():.3f}..{m[:, [2, 6]].max():.3f}")
    cv2.imwrite(str(out / f"robot_{Path(path).parent.parent.parent.name}_{Path(path).stem}.png"),
                np.concatenate(panels, 1))


def run_vitra(jsonl, out, horizon_s):
    for line in open(jsonl):
        entry = json.loads(line)
        ep = vitra.load_episode(entry["source_metadata"])
        video = entry["camera_record"]["video"]
        k = np.asarray(video["calibration_transform"]["adapted_new_K"])
        cap = cv2.VideoCapture(entry["corrected_video"])
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        positions = vitra.row_positions(entry["source_file"], ep.decode_frames)
        ref = positions[0]
        contact_v = vitra.stabilized_contact(ep, ref)
        w2c_v = vitra.stabilized_w2c(ep.w2c, ref)
        panels = []
        for row in (0, len(frames) // 3, 2 * len(frames) // 3):
            a = positions[row]
            sl = slice(a, min(a + int(horizon_s * ep.fps), len(ep)))
            pts = motion.to_anchor_camera(contact_v[sl], w2c_v[sl], 0)
            raw = ep.contact_cam[sl]  # true per-frame camera, no stabilization: should misalign
            img = draw(frames[row].copy(), pts, ep.valid[sl], k)
            img_raw = draw(frames[row].copy(), raw, ep.valid[sl], k)
            panels.append(np.concatenate([img_raw, img], 0))
        print(f"vitra '{entry['task']}': meta frames {len(ep)}, video frames {len(frames)}, "
              f"valid frac {ep.valid.mean():.2f}, aperture med {np.median(ep.aperture_m):.3f} m")
        cv2.imwrite(str(out / f"human_{entry['episode']}.png"), np.concatenate(panels, 1))


def run_egodex(paths, out, horizon_s):
    for path in paths:
        ep = egodex.load_episode(path)
        cap = cv2.VideoCapture(str(Path(path).with_suffix(".mp4")))
        panels = []
        for a in (len(ep) // 4, len(ep) // 2):
            cap.set(cv2.CAP_PROP_POS_FRAMES, a)
            ok, frame = cap.read()
            if not ok:
                continue
            sl = slice(a, min(a + int(horizon_s * ep.fps), len(ep)))
            pts = motion.to_anchor_camera(ep.contact_cam[sl], ep.w2c[sl], 0)
            img = draw(frame, pts, ep.valid[sl], ep.intrinsics)
            panels.append(cv2.resize(img, (img.shape[1] // 3, img.shape[0] // 3)))
        print(f"egodex '{ep.description[:60]}': frames {len(ep)}, valid frac {ep.valid.mean():.2f}, "
              f"aperture med {np.median(ep.aperture_m):.3f} m, contact z med {np.median(ep.contact_cam[..., 2]):.2f} m")
        cv2.imwrite(str(out / f"egodex_{Path(path).parent.name}_{Path(path).stem}.png"), np.concatenate(panels, 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("domain", choices=["robotwin", "vitra", "egodex"])
    p.add_argument("--anchors", nargs="*", type=int, default=[0])
    p.add_argument("path", nargs="+")
    p.add_argument("--horizon", type=int, default=32)
    p.add_argument("--horizon-s", type=float, default=1.0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.domain == "robotwin":
        run_robotwin(args.path[0], args.anchors, args.horizon, out)
    elif args.domain == "vitra":
        run_vitra(args.path[0], out, args.horizon_s)
    else:
        run_egodex(args.path, out, args.horizon_s)


if __name__ == "__main__":
    main()
