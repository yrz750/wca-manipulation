"""Robot transition tokens per camera view from the HumanGen RoboTwin robot episodes (cam_high, cam_left_wrist,
cam_right_wrist; 50 episodes per task), computed exactly like LiLa's task vector (frozen DINOv3, last-layer CLS of the
last frame minus the first, 320x240, ImageNet-normalized), and their relation to the human ones
(scripts/analysis/human_transition_tokens.py output) and to LiLa's own head-camera vector.

  python scripts/analysis/robot_view_transition_tokens.py --root <HumanGen root> --human $FMOT_DATA/human_transition_tokens.npz \
      --out $FMOT_DATA/robot_view_transition_tokens.npz --threads 32
"""

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lila_fmot.data import normalize_image  # noqa: E402
from lila_fmot.paths import expand  # noqa: E402
from train_fmot import load_dino  # noqa: E402

VIEWS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--human", required=True)
ap.add_argument("--dino", default="${LILA_BASELINE}/inputs/dinov3-vitl16-pretrain-lvd1689m")
ap.add_argument("--out", required=True)
ap.add_argument("--threads", type=int, default=32)
args = ap.parse_args()
torch.set_num_threads(args.threads)


def first_last(path):  # AV1: decode with the system ffmpeg (libdav1d), 320x240 RGB, keep the first and last frames
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", "scale=320:240:flags=bilinear",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, 240, 320, 3)
    return fr[0], fr[-1]


hz = np.load(args.human)
tasks = [str(t) for t in hz["tasks"]]
eps = {t: sorted((Path(args.root) / "robotwin_data").glob(f"{t}-*/videos/chunk-000/observation.images.cam_high/*.mp4"))
       for t in tasks}  # put_bottles_dustbin comes from a Piper collection (piper_clean_50-50); place_object_stand has 49
print("episodes per task:", {t: len(v) for t, v in eps.items() if len(v) != 50} or "all 50")
ep_task = np.array([k for k, t in enumerate(tasks) for _ in eps[t]])
dino = load_dino(expand(args.dino), torch.device("cpu"), torch.float32)
per_view = {}
with torch.no_grad(), ThreadPoolExecutor(16) as ex:
    for v in VIEWS:
        paths = [Path(str(p).replace("cam_high", v)) for t in tasks for p in eps[t]]
        diffs = np.zeros((len(paths), dino.config.hidden_size), np.float32)
        for b0, frames in zip(range(0, len(paths), 50), (ex.map(first_last, paths[i:i + 50]) for i in range(0, len(paths), 50))):
            frames = list(frames)
            px = torch.stack([normalize_image(f) for pair in frames for f in pair])
            cls = dino(pixel_values=px, return_dict=True).last_hidden_state[:, 0].float().numpy()
            diffs[b0:b0 + len(frames)] = cls[1::2] - cls[0::2]
        per_view[v] = diffs
        print(f"  {v} done", flush=True)
means = {v: np.stack([d[ep_task == k].mean(0) for k in range(len(tasks))]) for v, d in per_view.items()}
np.savez(args.out, tasks=np.array(tasks), episode_task=ep_task, **{f"{v}_episodes": d for v, d in per_view.items()}, **{f"{v}_mean": m for v, m in means.items()})

unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)  # noqa: E731
lila = unit(hz["robot"])
print("HumanGen cam_high task mean vs LiLa head-camera vector (same task): cos "
      f"{np.mean(np.sum(unit(means['cam_high']) * lila, 1)):.3f}")
hd, ti = hz["diffs"], np.array([tasks.index(str(t)) for t in hz["task"]])
cands = {**{v: means[v] for v in VIEWS}, "wrists (L+R)": unit(means["cam_left_wrist"]) + unit(means["cam_right_wrist"]),
         "all three views": sum(unit(means[v]) for v in VIEWS), "LiLa head vector": hz["robot"]}
print("human video -> robot task prior retrieval (50 tasks, chance top-1 0.02):")
for name, r in cands.items():
    s = unit(hd) @ unit(r).T
    rank = (s > s[np.arange(len(ti)), ti][:, None]).sum(1)
    m = unit(hz["human_task_mean"]) @ unit(r).T
    print(f"  {name:18s} per-video top-1 {np.mean(rank == 0):.3f} top-5 {np.mean(rank < 5):.3f} | "
          f"task-mean diag cos {np.diag(m).mean():.3f} vs off {m[~np.eye(50, dtype=bool)].mean():.3f}")
print("robot views among themselves (per-episode -> task means, top-1; same view includes the episode itself):")
for a in VIEWS:
    for b in VIEWS:
        s = unit(per_view[a]) @ unit(means[b]).T
        print(f"  {a:16s} -> {b:16s} {np.mean(s.argmax(1) == ep_task):.3f}")
