"""Datasets for FMoT co-training.

RobotDataset wraps the official LiLa-WAM RoboTwin dataset unchanged (same frames,
actions, state, future frame, VTT) and adds the shared motion fields from the same
HDF5 rows. HumanWindowDataset turns EgoDex episodes into windows with the same
image size, motion layout and world-target fields.
"""

from __future__ import annotations

import importlib.util
import json
import zlib
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2

cv2.setNumThreads(1)  # DataLoader workers provide the parallelism
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from . import motion
from .official import LILA_SRC
from .sources import egodex, robotwin

IMAGE_W, IMAGE_H, PATCH = 320, 240, 16
GRID_W, GRID_H = IMAGE_W // PATCH, IMAGE_H // PATCH
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
EMB_ROBOT, EMB_HUMAN = 0, 1


def _official_dataset_module():
    sys.path.insert(0, str(LILA_SRC))
    spec = importlib.util.spec_from_file_location("lila_official_dataset", LILA_SRC / "dataloader" / "dataset.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def normalize_image(rgb: np.ndarray) -> torch.Tensor:
    img = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))


def motion_state(chunk: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Current [u, v, openness, valid] per hand from step 0 of an encoded chunk."""
    m0, v0 = chunk[0].reshape(2, 4), mask[0].reshape(2, 4)[:, 0]
    return np.concatenate([[m0[h, 0], m0[h, 1], m0[h, 3], float(v0[h])] for h in range(2)]).astype(np.float32)


# ----------------------------------------------------------------------- robot
class RobotDataset(Dataset):
    """Official RobotWinTaskDataset + motion. Pass the official constructor kwargs."""

    def __init__(self, **official_kwargs):
        mod = _official_dataset_module()
        self.base = mod.RobotWinTaskDataset(**official_kwargs)
        self.horizon = self.base.chunk_size
        self._cache: dict[str, robotwin.RobotEpisode] = {}

    def __len__(self):
        return len(self.base)

    def _episode(self, path):
        if path not in self._cache:
            if len(self._cache) > 64:
                self._cache.clear()
            self._cache[path] = robotwin.load_episode(path)
        return self._cache[path]

    def __getitem__(self, idx):
        item = self.base[idx]
        g = self.base.valid_indices[idx]
        ep_i = np.searchsorted(self.base._ep_end_bounds, g, side="right")
        meta = self.base.episode_metadata[ep_i]
        anchor = g - meta["global_start"]
        ep = self._episode(meta["hdf5_path"])
        steps = np.clip(np.arange(anchor, anchor + self.horizon), 0, len(ep) - 1)  # same clamp as actions
        pts = ep.contact_cam[steps]  # static camera: already the anchor camera
        chunk, mask = motion.encode_motion(pts, ep.openness[steps], np.ones((self.horizon, 2), bool))
        item.update({
            "motion": torch.from_numpy(chunk), "motion_mask": torch.from_numpy(mask),
            "motion_state": torch.from_numpy(motion_state(chunk, mask)),
            "world_base": torch.ones(GRID_H * GRID_W), "world_valid": torch.tensor(True),
            "embodiment": torch.tensor(EMB_ROBOT), "is_robot": torch.tensor(True),
            "task_null": torch.tensor(False),
        })
        return item


# ----------------------------------------------------------------------- human
@dataclass
class CropResize:
    """Center-crop to 4:3 then resize to the LiLa input size; also adjusts intrinsics."""

    src_w: int
    src_h: int

    def __post_init__(self):
        crop_w = min(self.src_w, int(round(self.src_h * IMAGE_W / IMAGE_H)))
        crop_h = int(round(crop_w * IMAGE_H / IMAGE_W))
        self.x0, self.y0 = (self.src_w - crop_w) // 2, (self.src_h - crop_h) // 2
        self.crop_w, self.crop_h, self.scale = crop_w, crop_h, IMAGE_W / crop_w

    def image(self, img):
        img = img[self.y0:self.y0 + self.crop_h, self.x0:self.x0 + self.crop_w]
        return cv2.resize(img, (IMAGE_W, IMAGE_H), interpolation=cv2.INTER_AREA)

    def intrinsics(self, k):
        k = k.copy()
        k[0, 2] -= self.x0
        k[1, 2] -= self.y0
        k[:2] *= self.scale
        return k


def patch_mask_from_points(uv: np.ndarray, dilate: int = 1) -> np.ndarray:
    """(N, 2) pixel points at model resolution -> (GRID_H*GRID_W,) float mask of touched patches."""
    m = np.zeros((GRID_H, GRID_W), np.uint8)
    uv = uv[np.isfinite(uv).all(-1)]
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < IMAGE_W) & (uv[:, 1] >= 0) & (uv[:, 1] < IMAGE_H)
    uv = uv[inside]
    m[(uv[:, 1] // PATCH).astype(int), (uv[:, 0] // PATCH).astype(int)] = 1
    if dilate and m.any():
        m = cv2.dilate(m, np.ones((2 * dilate + 1, 2 * dilate + 1), np.uint8))
    return m.reshape(-1).astype(np.float32)


def visible_patch_mask(img: np.ndarray, thresh: float = 0.5) -> np.ndarray:
    """Patches that are not mostly black border (warp / undistortion padding)."""
    black = (img.max(-1) < 8).astype(np.float32)
    frac = black.reshape(GRID_H, PATCH, GRID_W, PATCH).mean((1, 3))
    return (frac < thresh).reshape(-1).astype(np.float32)


def rotation_warp(img: np.ndarray, k: np.ndarray, r_cur_w2c: np.ndarray, r_anchor_w2c: np.ndarray) -> np.ndarray:
    """Warp a frame into the anchor camera orientation (rotation-only homography)."""
    h = k @ r_anchor_w2c @ r_cur_w2c.T @ np.linalg.inv(k)
    return cv2.warpPerspective(img, h / h[2, 2], (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT)


ARM_JOINTS = ("Arm", "Forearm", "Shoulder")
FOREARM_SAMPLES = 16


@dataclass
class WindowSpec:
    human_window_s: float = 0.73  # speed-matched to 32 robot steps (scripts/speed_stats.py)
    out_steps: int = 32
    aperture_range_m: tuple = (0.005, 0.10)  # replaced by the audit's p1/p99 in training
    stabilize_future: bool = True

    @property
    def window(self) -> int:
        return int(round(self.human_window_s * egodex.FPS))


def agent_points_world(f: h5py.File) -> np.ndarray:
    """(T, P, 3) world points of the hand joints plus samples along each forearm
    (elbow `*Forearm` -> wrist `*Hand`), read once per episode."""
    names = [n for n in f["transforms"] if n.startswith(("left", "right")) and not any(j in n for j in ARM_JOINTS)]
    joints = np.stack([f[f"transforms/{n}"][:, :3, 3] for n in names], axis=1)
    s = np.linspace(0.0, 1.0, FOREARM_SAMPLES)[None, :, None]
    arms = []
    for side in ("left", "right"):
        elbow = f[f"transforms/{side}Forearm"][:, :3, 3][:, None]
        wrist = f[f"transforms/{side}Hand"][:, :3, 3][:, None]
        arms.append((1 - s) * elbow + s * wrist)
    return np.concatenate([joints] + arms, axis=1)


def build_window(ep: egodex.HumanEpisode, agent_world: np.ndarray, frame_a: np.ndarray, frame_f: np.ndarray,
                 a: int, spec: WindowSpec) -> dict:
    """One human training window as numpy arrays (images uint8 RGB at 320x240).

    frame_a / frame_f are the raw RGB frames at the anchor a and at a + spec.window;
    agent_world is `agent_points_world(h5)` for the episode.
    """
    fut = a + spec.window
    cr = CropResize(frame_a.shape[1], frame_a.shape[0])
    k = cr.intrinsics(ep.intrinsics)
    img_a, img_f = cr.image(frame_a), cr.image(frame_f)
    if spec.stabilize_future:
        img_f = rotation_warp(img_f, k, ep.w2c[fut, :3, :3], ep.w2c[a, :3, :3])

    sl = slice(a, fut + 1)
    pts = motion.to_anchor_camera(ep.contact_cam[sl], ep.w2c[sl], 0)
    lo, hi = spec.aperture_range_m
    opening = np.clip((ep.aperture_m[sl] - lo) / (hi - lo), 0.0, 1.0)
    chunk, mask = motion.encode_motion(pts, opening, ep.valid[sl])
    chunk, mask = motion.resample_chunk(chunk, mask, spec.out_steps)

    # Agent patches in the future image (virtual camera: anchor rotation and future
    # centre when stabilized), covering the hands and forearms at the anchor and future.
    w2c_f = ep.w2c[fut].copy()
    if spec.stabilize_future:
        centre = -ep.w2c[fut, :3, :3].T @ ep.w2c[fut, :3, 3]
        w2c_f[:3, :3] = ep.w2c[a, :3, :3]
        w2c_f[:3, 3] = -ep.w2c[a, :3, :3] @ centre
    pts_agent = agent_world[[a, fut]].reshape(-1, 3) @ w2c_f[:3, :3].T + w2c_f[:3, 3]
    pts_agent = pts_agent[pts_agent[:, 2] > motion.MIN_DEPTH_M]
    agent = patch_mask_from_points(motion.project(pts_agent, k), dilate=0)
    base = visible_patch_mask(img_f) * (1.0 - agent)
    return {"image": img_a, "future_image": img_f, "motion": chunk, "motion_mask": mask,
            "motion_state": motion_state(chunk, mask), "world_base": base.astype(np.float32),
            "agent_mask": agent}


def window_to_item(w: dict) -> dict:
    return {
        "pixel_values": normalize_image(w["image"]), "future_pixel_values": normalize_image(w["future_image"]),
        "action_sequence": torch.zeros(32, 14), "state": torch.zeros(1, 16),
        "task_cond": torch.zeros(1024), "task_null": torch.tensor(True),
        "motion": torch.from_numpy(w["motion"]), "motion_mask": torch.from_numpy(w["motion_mask"]),
        "motion_state": torch.from_numpy(w["motion_state"]),
        "world_base": torch.from_numpy(w["world_base"]), "world_valid": torch.tensor(bool(w["world_base"].sum() > 0)),
        "embodiment": torch.tensor(EMB_HUMAN), "is_robot": torch.tensor(False),
        "agent_mask": torch.from_numpy(w["agent_mask"]),
    }


def window_anchors(n_frames: int, spec: WindowSpec, stride: int) -> range:
    return range(0, max(0, n_frames - spec.window), stride)


class HumanWindowDataset(Dataset):
    """Online EgoDex windows (decodes the MP4 per item; slow, used for gates and tests)."""

    def __init__(self, hdf5_paths, anchor_stride=5, **spec_kwargs):
        self.paths = list(hdf5_paths)
        self.spec = WindowSpec(**spec_kwargs)
        self.index = []
        for i, p in enumerate(self.paths):
            with h5py.File(p, "r") as f:
                n = len(f["transforms/camera"])
            self.index.extend((i, a) for a in window_anchors(n, self.spec, anchor_stride))

    def __len__(self):
        return len(self.index)

    @staticmethod
    def _read_frames(mp4, idxs):
        cap = cv2.VideoCapture(str(mp4))
        out = {}
        for i in sorted(set(idxs)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, fr = cap.read()
            if not ok:
                raise IOError(f"{mp4}: cannot read frame {i}")
            out[i] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        return out

    def __getitem__(self, idx):
        ep_i, a = self.index[idx]
        path = self.paths[ep_i]
        ep = egodex.load_episode(path)
        fut = a + self.spec.window
        frames = self._read_frames(Path(path).with_suffix(".mp4"), [a, fut])
        with h5py.File(path, "r") as f:
            agent_world = agent_points_world(f)
        return window_to_item(build_window(ep, agent_world, frames[a], frames[fut], a, self.spec))


class CachedHumanDataset(Dataset):
    """Windows precomputed by scripts/build_egodex_cache.py (one .npz per episode).

    With task_map (configs/plan2/task_map.json) only EgoDex tasks mapped to a robot task are
    used; with task_cond_dir each window gets its robot task's VTT instead of the null token.
    An EgoDex task mapped to several robot tasks has its episodes split among them
    deterministically (crc32 of the file name), so every mapping is used.
    max_windows_per_robot_task caps (deterministically) how much each robot task draws.
    """

    def __init__(self, cache_index: str, task_map: str | None = None, task_cond_dir: str | None = None,
                 max_windows_per_robot_task: int | None = None, seed: int = 0):
        files, counts, self.spec = [], [], None
        for ci in [cache_index] if isinstance(cache_index, (str, Path)) else list(cache_index):  # several sources: concatenated
            index = json.load(open(ci))
            root = Path(ci).resolve().parent  # files are relative to the index (older indices: absolute)
            files += [str(root / f) for f in index["files"]]
            counts += index["counts"]
            assert self.spec is None or index["spec"] == self.spec, f"window spec differs in {ci}"
            self.spec = index["spec"]
        to_robot = None
        if task_map:
            to_robot = {}
            for robot, srcs in json.load(open(task_map))["robot_to_egodex"].items():
                for src in srcs:
                    to_robot.setdefault(src["egodex_task"], set()).add(robot)
            to_robot = {k: sorted(v) for k, v in to_robot.items()}
        self.files, self.robot_task, per_robot = [], [], {}
        for f, n in zip(files, counts):
            egodex_task = Path(f).parent.name
            robot = None
            if to_robot is not None:
                if egodex_task not in to_robot:
                    continue
                robots = to_robot[egodex_task]
                robot = robots[zlib.crc32(Path(f).name.encode()) % len(robots)]
            i = len(self.files)
            self.files.append(f)
            self.robot_task.append(robot)
            per_robot.setdefault(robot, []).extend((i, j) for j in range(n))
        rng = np.random.default_rng(seed)
        self.index = []
        for robot in sorted(per_robot, key=str):
            win = per_robot[robot]
            if max_windows_per_robot_task and len(win) > max_windows_per_robot_task:
                win = [win[k] for k in sorted(rng.choice(len(win), max_windows_per_robot_task, replace=False))]
            self.index.extend(win)
        self.windows_per_robot_task = {str(r): sum(1 for i, _ in self.index if self.robot_task[i] == r) for r in per_robot}
        self.task_cond = {}
        if task_cond_dir:
            for robot in per_robot:
                self.task_cond[robot] = torch.from_numpy(
                    np.load(Path(task_cond_dir) / robot / "task_cond.npy").astype(np.float32))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        i, j = self.index[idx]
        with np.load(self.files[i], allow_pickle=True) as z:  # our own cache: JPEG bytes as objects
            w = {k: z[k][j] for k in ("motion", "motion_mask", "motion_state", "world_base", "agent_mask")}
            for key in ("image", "future_image"):
                w[key] = cv2.cvtColor(cv2.imdecode(np.frombuffer(z[key][j], np.uint8), cv2.IMREAD_COLOR),
                                      cv2.COLOR_BGR2RGB)
        item = window_to_item(w)
        robot = self.robot_task[i]
        if robot in self.task_cond:
            item["task_cond"] = self.task_cond[robot]
            item["task_null"] = torch.tensor(False)
        return item


class PackedHumanDataset(CachedHumanDataset):
    """CachedHumanDataset over scripts/data/pack_human_cache.py output: same windows, same order, same items,
    but each window reads only its two JPEGs and memory-mapped arrays (shared page cache across workers)."""

    def __init__(self, packed_dir, **kw):
        dirs = [Path(packed_dir)] if isinstance(packed_dir, (str, Path)) else [Path(d) for d in packed_dir]
        super().__init__([str(d / "index.json") for d in dirs], **kw)  # builds files / robot_task / index as before
        self.packed = dirs
        start_of = {}
        for d_i, d in enumerate(dirs):
            index = json.load(open(d / "index.json"))
            root = d.resolve()
            starts = np.concatenate([[0], np.cumsum(index["counts"])[:-1]]).astype(np.int64)
            start_of.update({str(root / f): (d_i, int(s)) for f, s in zip(index["files"], starts)})
        self.src = np.array([start_of[f][0] for f in self.files], np.int64)
        self.start = np.array([start_of[f][1] for f in self.files], np.int64)
        self._arrays = None
        self._frames = None

    def _open(self):
        keys = ("motion", "motion_mask", "motion_state", "world_base", "agent_mask")
        self._arrays = [{k: np.load(d / f"{k}.npy", mmap_mode="r") for k in keys} for d in self.packed]
        self._offsets = [np.load(d / "frame_offsets.npy", mmap_mode="r") for d in self.packed]
        self._frames = [np.memmap(d / "frames.bin", dtype=np.uint8, mode="r") for d in self.packed]

    def _jpeg(self, d, slot):
        buf = np.asarray(self._frames[d][self._offsets[d][slot]:self._offsets[d][slot + 1]])
        return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    def __getitem__(self, idx):
        if self._frames is None:
            self._open()
        i, j = self.index[idx]
        d, g = int(self.src[i]), int(self.start[i]) + j
        w = {k: np.array(v[g]) for k, v in self._arrays[d].items()}
        w["image"], w["future_image"] = self._jpeg(d, 2 * g), self._jpeg(d, 2 * g + 1)
        item = window_to_item(w)
        robot = self.robot_task[i]
        if robot in self.task_cond:
            item["task_cond"] = self.task_cond[robot]
            item["task_null"] = torch.tensor(False)
        return item
