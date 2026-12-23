"""Estimate the human/robot speed ratio used to pick the human window length (design 2.1).

Robot: TCP path length (m) of every 32-step window. Human: contact-point path length
per second, in world coordinates so head motion does not count as hand motion.
Only moving windows are kept (path above a small threshold).
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lila_fmot.sources import robotwin, vitra  # noqa: E402

MOVING_M = 0.02


def path_len(p: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.diff(p, axis=0), axis=-1).sum(axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot-glob", required=True)
    ap.add_argument("--vitra-manifest", required=True)
    ap.add_argument("--robot-n", type=int, default=300)
    ap.add_argument("--human-n", type=int, default=3000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rng = random.Random(0)

    robot_paths = sorted(glob.glob(args.robot_glob))
    robot = []
    for p in rng.sample(robot_paths, min(args.robot_n, len(robot_paths))):
        ep = robotwin.load_episode(p)
        for a in range(0, len(ep) - 32, 8):
            robot.extend(path_len(ep.contact_cam[a:a + 33]).tolist())
    robot = np.array([x for x in robot if x > MOVING_M])

    lines = []
    with open(args.vitra_manifest) as f:
        for line in f:
            if line.startswith('{"schema_version":"canonical/egowam-b2-camera/v1","source_contract'):
                lines.append(line)
    human = []
    for line in rng.sample(lines, min(args.human_n, len(lines))):
        e = json.loads(line.rstrip().rstrip(","))
        ep = vitra.load_episode(e["source_metadata"])
        w2c = ep.w2c
        c2w_r = np.transpose(w2c[:, :3, :3], (0, 2, 1))
        world = np.einsum("tij,thj->thi", c2w_r, ep.contact_cam - w2c[:, None, :3, 3])
        n = int(ep.fps)  # one-second windows
        for a in range(0, len(ep) - n, 5):
            sl = slice(a, a + n + 1)
            for h in range(2):
                if ep.valid[sl, h].all():
                    human.append(path_len(world[sl, h]))
    human = np.array([x for x in human if x > MOVING_M])

    stats = {
        "robot_path_per_32step_m": np.percentile(robot, [25, 50, 75]).tolist(),
        "human_path_per_second_m": np.percentile(human, [25, 50, 75]).tolist(),
        "robot_windows": int(len(robot)), "human_windows": int(len(human)),
    }
    stats["human_seconds_matching_32_robot_steps"] = stats["robot_path_per_32step_m"][1] / stats["human_path_per_second_m"][1]
    Path(args.out).write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
