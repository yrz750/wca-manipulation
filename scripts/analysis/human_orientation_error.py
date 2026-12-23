"""Can a human hand supply the gripper orientation at contact ("how")? (design v4)

Each HumanGen video was generated from one RoboTwin demonstration (same head camera view, same task), so that robot
episode gives the reference. Per arm, robot events = gripper flips (lila_fmot.packed.gripper_events on the state's
gripper value); human events = grasp / release of the pinch aperture |thumb tip - index tip| (lila_fmot.program.
detect_events), from scripts/analysis/humangen_hand3d.py. The k-th human close of a hand is matched to the k-th robot
close of the arm on the same image side (likewise opens). In the head-camera frame:
  robot   approach = gripper x axis (the TCP offset axis), closing-axis candidates = gripper y or z axis
  human   approach = wrist -> midpoint of thumb and index tips, closing axis = thumb tip -> index tip
Errors: angle between approach directions; angle between closing axes modulo 180 degrees; and in the image (2D, mod
180): the robot closing axis projected at the TCP vs the human thumb -> index tip segment (MediaPipe's 2D landmarks are
far more reliable than its relative depth). In RoboTwin the approach is fixed per (task, arm, event): the scene-specific
part of the orientation is the rotation about it, i.e. the closing axis. Baselines: a task prior (the
mean robot direction of the same task, arm and event type over the other videos, leave-one-out) and chance.

  python scripts/analysis/human_orientation_error.py --config <ICL_config_robotwin.json> --robot <humangen robotwin_data> \
      --hands <humangen_hand3d out> --extrinsic <head_cam_extrinsic_clean.npz> --out <json>
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lila_fmot.packed import gripper_events  # noqa: E402
from lila_fmot.program import detect_events  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--robot", required=True)
ap.add_argument("--hands", required=True)
ap.add_argument("--extrinsic", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
ext = np.load(args.extrinsic)
FX_640 = 358.64 * 2  # D435 head camera focal length at 640 x 480 (358.64 at the model's 320 x 240)
R_ext, t_ext = ext["R"], ext["t"]
unit = lambda v: v / max(np.linalg.norm(v), 1e-9)  # noqa: E731
ang = lambda a, b: float(np.degrees(np.arccos(np.clip(np.dot(unit(a), unit(b)), -1, 1))))  # noqa: E731
axis_ang = lambda a, b: min(ang(a, b), 180 - ang(a, b))  # noqa: E731

rows, stats = [], defaultdict(int)
for s in json.load(open(args.config))["samples"]:
    sid = int(s["sample_id"])
    hf = Path(args.hands) / f"{sid}.npz"
    rel = s["status_info"]["video_rel_path"]
    folder, ep = rel.split("/")[0], int(rel.split("episode_")[1][:6])
    rf = Path(args.robot) / folder / "data/chunk-000" / f"episode_{ep:06d}.parquet"
    if not hf.exists() or not rf.exists():
        stats["missing"] += 1
        continue
    task = folder.split("-")[0]
    st = np.stack(pd.read_parquet(rf)["observation.state"].values).astype(np.float64)
    z = np.load(hf)
    world, img, det, fps = z["world"], z["img"], z["det"], float(z["fps"])
    aperture = np.linalg.norm(world[:, :, 4] - world[:, :, 8], axis=-1)
    hev = detect_events(np.clip(aperture / 0.1, 0, 1), det, fps)
    rev = gripper_events(st[:, [7, 15]])
    for arm in range(2):
        # which image side the arm is on: the TCP's camera x at its first event (or the first frame)
        pos, q = st[:, 8 * arm:8 * arm + 3], st[:, 8 * arm + 3:8 * arm + 7]
        f0 = rev[arm][0][0] if rev[arm] else 0
        Rw = Rotation.from_quat(q[f0, [1, 2, 3, 0]]).as_matrix()
        tcp_cam = R_ext @ (pos[f0] + Rw @ [0.12, 0, 0]) + t_ext
        slot = 0 if tcp_cam[0] < 0 else 1
        stats["arm_on_left_side" if (slot == 0) == (arm == 0) else "arm_on_other_side"] += 1
        for closes in (True, False):
            r_list = [f for f, c in rev[arm] if c == closes]
            h_list = [t for t, hh, c in hev if hh == slot and bool(c) == closes]
            stats["robot_events"] += len(r_list)
            stats["matched"] += min(len(r_list), len(h_list))
            for k in range(min(len(r_list), len(h_list))):
                Rc = R_ext @ Rotation.from_quat(q[r_list[k], [1, 2, 3, 0]]).as_matrix()
                t = h_list[k]
                fr = [u for u in range(max(0, t - 2), min(len(det), t + 3)) if det[u, slot]]
                w = world[fr, slot].mean(0)
                p2 = img[fr, slot].mean(0)
                tcp = R_ext @ (pos[r_list[k]] + Rotation.from_quat(q[r_list[k], [1, 2, 3, 0]]).as_matrix() @ [0.12, 0, 0]) + t_ext
                proj = lambda x: x[:2] / x[2]  # noqa: E731
                img_dir = {c: (proj(tcp + 0.03 * Rc[:, i]) - proj(tcp)).tolist() for c, i in (("y", 1), ("z", 2))}
                rows.append({"sid": sid, "task": task, "arm": arm, "closes": closes, "k": k,
                             "r_app": Rc[:, 0].tolist(), "r_y": Rc[:, 1].tolist(), "r_z": Rc[:, 2].tolist(),
                             "h_app": unit(0.5 * (w[4] + w[8]) - w[0]).tolist(), "h_close": unit(w[8] - w[4]).tolist(),
                             "r_img_y": img_dir["y"], "r_img_z": img_dir["z"], "h_img": (p2[8] - p2[4]).tolist(),
                             # position (where): normalized image coordinates; the video is the head camera (4:3) rescaled
                             "r_uv": proj(tcp).tolist(),
                             "h_uv": ((0.5 * (p2[4] + p2[8]) - z["size"] / 2) / (FX_640 * z["size"][0] / 640)).tolist()})
for r in rows:
    r["err_app"] = ang(r["h_app"], r["r_app"])
    r["err_close_y"] = axis_ang(r["h_close"], r["r_y"])
    r["err_close_z"] = axis_ang(r["h_close"], r["r_z"])
    a2 = lambda v: np.degrees(np.arctan2(v[1], v[0]))  # noqa: E731
    d2 = lambda a, b: min(abs(a - b) % 180, 180 - abs(a - b) % 180)  # noqa: E731
    for c in ("y", "z"):
        r[f"err_img_{c}"] = d2(a2(r["h_img"]), a2(r[f"r_img_{c}"]))
    r["err_uv_px"] = float(np.linalg.norm(np.subtract(r["h_uv"], r["r_uv"]))) * 358.64  # in pixels at 320 x 240
    peers = [p for p in rows if p["task"] == r["task"] and p["arm"] == r["arm"] and p["closes"] == r["closes"]
             and p["k"] == r["k"] and p["sid"] != r["sid"]]
    if peers:
        r["prior_app"] = ang(np.mean([p["r_app"] for p in peers], 0), r["r_app"])
        # closing-axis prior: the principal axis of the peers' (sign-free) axes
        for c in ("y", "z"):
            m = sum(np.outer(p[f"r_{c}"], p[f"r_{c}"]) for p in peers)
            r[f"prior_close_{c}"] = axis_ang(np.linalg.eigh(m)[1][:, -1], r[f"r_{c}"])
            # image-plane prior: the circular mean of the peers' doubled angles
            ph = np.mean([np.exp(2j * np.arctan2(p[f"r_img_{c}"][1], p[f"r_img_{c}"][0])) for p in peers])
            r[f"prior_img_{c}"] = d2(np.degrees(np.angle(ph)) / 2, a2(r[f"r_img_{c}"]))
        r["prior_uv_px"] = float(np.linalg.norm(np.mean([p["r_uv"] for p in peers], 0) - np.array(r["r_uv"]))) * 358.64
json.dump({"stats": dict(stats), "rows": rows}, open(args.out, "w"))

print(dict(stats))
print(f"{len(rows)} matched events in {len({r['sid'] for r in rows})} videos")
rng = np.random.default_rng(0)
rv = rng.normal(size=(20000, 3)); rv /= np.linalg.norm(rv, axis=1, keepdims=True)
chance_app = np.degrees(np.arccos(np.clip(rv[:, 2], -1, 1)))
chance_axis = np.minimum(chance_app, 180 - chance_app)


def summ(name, v):
    v = np.asarray([x for x in v if x is not None])
    return f"{name:28s} median {np.median(v):5.1f}  mean {v.mean():5.1f}  <=15: {100 * (v <= 15).mean():4.0f}%  <=30: {100 * (v <= 30).mean():4.0f}%  (n {len(v)})"


for sel_name, sel in [("all events", lambda r: True), ("grasps (close)", lambda r: r["closes"]),
                      ("releases (open)", lambda r: not r["closes"])]:
    R = [r for r in rows if sel(r)]
    print(f"\n== {sel_name}")
    print(summ("approach: human", [r["err_app"] for r in R]))
    print(summ("approach: task prior", [r.get("prior_app") for r in R]))
    print(summ("approach: chance", chance_app))
    for c in ("y", "z"):
        print(summ(f"closing axis ({c}): human", [r[f"err_close_{c}"] for r in R]))
        print(summ(f"closing axis ({c}): task prior", [r.get(f"prior_close_{c}") for r in R]))
    print(summ("closing axis: chance", chance_axis))
    for c in ("y", "z"):
        print(summ(f"image closing ({c}): human", [r[f"err_img_{c}"] for r in R]))
        print(summ(f"image closing ({c}): prior", [r.get(f"prior_img_{c}") for r in R]))
    print(summ("image closing: chance", np.abs(rng.uniform(-90, 90, 20000))))
    print(summ("position px@320: human", [r["err_uv_px"] for r in R]))
    print(summ("position px@320: prior", [r.get("prior_uv_px") for r in R]))
by_task = defaultdict(list)
for r in rows:
    if r["closes"]:
        by_task[r["task"]].append((r["err_app"], r.get("prior_app")))
print("\nper task, grasps: median approach error human / task prior")
for t, v in sorted(by_task.items(), key=lambda kv: np.median([a for a, _ in kv[1]])):
    pr = [b for _, b in v if b is not None]
    print(f"  {t:28s} {np.median([a for a, _ in v]):5.1f} / {np.median(pr) if pr else float('nan'):5.1f}  (n {len(v)})")
