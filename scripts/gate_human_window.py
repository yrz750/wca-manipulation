"""Gate: visualize HumanWindowDataset items (anchor | stabilized future with masks).

Red patches = agent (hands at anchor/future), dark = invisible border; the anchor
panel shows the encoded 32-step motion re-projected with the item's intrinsics.
"""

from __future__ import annotations

import argparse
import glob
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lila_fmot.data import GRID_H, GRID_W, IMAGENET_MEAN, IMAGENET_STD, PATCH, HumanWindowDataset  # noqa: E402


def to_bgr(t):
    img = (t.numpy().transpose(1, 2, 0) * IMAGENET_STD + IMAGENET_MEAN).clip(0, 1)
    return cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", required=True)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    paths = sorted(glob.glob(args.glob))
    random.Random(0).shuffle(paths)
    ds = HumanWindowDataset(paths[: args.n * 3], anchor_stride=15)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in random.Random(1).sample(range(len(ds)), args.n):
        item = ds[i]
        a, f = to_bgr(item["pixel_values"]), to_bgr(item["future_pixel_values"])
        agent = item["agent_mask"].numpy().reshape(GRID_H, GRID_W)
        base = item["world_base"].numpy().reshape(GRID_H, GRID_W)
        overlay = f.copy()
        for r in range(GRID_H):
            for c in range(GRID_W):
                box = (slice(r * PATCH, (r + 1) * PATCH), slice(c * PATCH, (c + 1) * PATCH))
                if agent[r, c]:
                    overlay[box] = (0.5 * overlay[box] + [0, 0, 127]).astype(np.uint8)
                elif not base[r, c]:
                    overlay[box] = (0.3 * overlay[box]).astype(np.uint8)
        m = item["motion"].numpy().reshape(32, 2, 4)
        valid = item["motion_mask"].numpy().reshape(32, 2, 4)[..., 0]
        rows.append(np.concatenate([a, overlay], 1))
        print(f"item {i}: motion valid {valid.mean():.2f}, agent patches {int(agent.sum())}, "
              f"visible-unmasked {int(base.sum())}/{GRID_H * GRID_W}, "
              f"openness L/R {m[0, 0, 3]:.2f}/{m[0, 1, 3]:.2f}")
    cv2.imwrite(str(out / "human_windows.png"), np.concatenate(rows, 0))


if __name__ == "__main__":
    main()
