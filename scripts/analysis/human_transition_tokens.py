"""Human transition tokens from HumanGen RoboTwin videos, computed exactly like LiLa's robot task vector
(utils/precompute_task_cond.py: frozen DINOv3, last-layer CLS of the last frame minus that of the first frame,
320x240, ImageNet-normalized), and how they relate to the robot ones.

  python scripts/analysis/human_transition_tokens.py --config <ICL_config_robotwin.json> --videos <extracted root> \
      --robot-dir <data-500-taskcond> --out $FMOT_DATA/human_transition_tokens.npz --threads 32

Reports, against the 50 robot task vectors (cosine):
  per-video retrieval   is the robot vector of the video's own task the nearest one (top-1 / top-5)?
  task-mean agreement   cos(human task mean, robot task vector) on the diagonal vs off the diagonal
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lila_fmot.data import normalize_image  # noqa: E402
from lila_fmot.paths import expand  # noqa: E402
from train_fmot import load_dino  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--videos", required=True)
ap.add_argument("--robot-dir", required=True)
ap.add_argument("--dino", default="${LILA_BASELINE}/inputs/dinov3-vitl16-pretrain-lvd1689m")
ap.add_argument("--out", required=True)
ap.add_argument("--threads", type=int, default=32)
args = ap.parse_args()
torch.set_num_threads(args.threads)


def first_last(path):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for k in (0, n - 1):
        for kk in range(k, k - 5 if k else k + 5, -1 if k else 1):  # the last frame may not decode: step back
            cap.set(cv2.CAP_PROP_POS_FRAMES, kk)
            ok, fr = cap.read()
            if ok:
                break
        out.append(cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), (320, 240), interpolation=cv2.INTER_LINEAR))
    return out


samples = json.load(open(args.config))["samples"]
videos = {}
for s in samples:
    task = s["status_info"]["video_rel_path"].split("/")[0].split("-")[0]
    videos.setdefault(s["human_video_path"].replace("icl_raw_data/", ""), (task, s["sample_id"]))
paths = sorted(videos, key=lambda p: videos[p][1])
tasks = sorted({videos[p][0] for p in paths})
assert len(tasks) == 50, len(tasks)

dino = load_dino(expand(args.dino), torch.device("cpu"), torch.float32)
diffs = np.zeros((len(paths), dino.config.hidden_size), np.float32)
with torch.no_grad():
    for i, p in enumerate(paths):
        px = torch.stack([normalize_image(f) for f in first_last(Path(args.videos) / p)])
        cls = dino(pixel_values=px, return_dict=True).last_hidden_state[:, 0].float().numpy()
        diffs[i] = cls[1] - cls[0]
        if i % 100 == 0:
            print(f"  {i}/{len(paths)}", flush=True)
vid_task = np.array([videos[p][0] for p in paths])
robot = np.stack([np.load(Path(args.robot_dir) / t / "task_cond.npy") for t in tasks]).astype(np.float32)
human_mean = np.stack([diffs[vid_task == t].mean(0) for t in tasks])
np.savez(args.out, diffs=diffs, task=vid_task, sample_id=np.array([videos[p][1] for p in paths]),
         tasks=np.array(tasks), human_task_mean=human_mean, robot=robot)

unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)  # noqa: E731
ti = np.array([tasks.index(t) for t in vid_task])
sim = unit(diffs) @ unit(robot).T  # (V, 50)
rank = (sim > sim[np.arange(len(ti)), ti][:, None]).sum(1)
print(f"videos {len(paths)}, tasks {len(tasks)}, chance top-1 {1 / 50:.3f}")
print(f"per-video retrieval of the robot task vector: top-1 {np.mean(rank == 0):.3f}  top-5 {np.mean(rank < 5):.3f}")
m = unit(human_mean) @ unit(robot).T
off = m[~np.eye(50, dtype=bool)]
print(f"task means: cos diagonal {np.diag(m).mean():.3f} (min {np.diag(m).min():.3f}), off-diagonal {off.mean():.3f}; "
      f"task-mean retrieval top-1 {np.mean(m.argmax(1) == np.arange(50)):.3f}")
hh = unit(human_mean) @ unit(human_mean).T
rr = unit(robot) @ unit(robot).T
iu = np.triu_indices(50, 1)
print(f"task-similarity structure: corr(human-human, robot-robot) over task pairs {np.corrcoef(hh[iu], rr[iu])[0, 1]:.3f}")
within = np.mean([(unit(diffs[ti == k]) @ unit(diffs[ti == k]).T)[np.triu_indices((ti == k).sum(), 1)].mean() for k in range(50)])
print(f"human videos of the same task: mean pairwise cos {within:.3f}")
per_task = np.array([np.mean(rank[ti == k] == 0) for k in range(50)])
order = np.argsort(per_task)
print("worst tasks (top-1):", [(tasks[k], round(float(per_task[k]), 2)) for k in order[:8]])
print("best tasks (top-1):", [(tasks[k], round(float(per_task[k]), 2)) for k in order[-8:]])
