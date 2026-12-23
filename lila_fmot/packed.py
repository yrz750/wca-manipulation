"""Packed RoboTwin data: the same samples as `data.RobotDataset` without per-sample HDF5 access.

`scripts/data/pack_robot_data.py` converts a task root (<task>/<demo_*>/data/*.hdf5) once into
  episodes.json   [{task, split, name, start, length, hdf5}]   (start = first global frame)
  arrays.npz      action (N,14) f32, state (N,16) f32, contact_cam (N,2,3) f64, openness (N,2) f64
  frames.bin      head-camera JPEG bytes back to back; frame_offsets.npy (N+1,) int64
so a sample reads two JPEGs from one large file (page-cache friendly) and slices in-memory arrays.
`PackedRobotDataset.__getitem__` reproduces the official RobotWinTaskDataset item (no colour augmentation,
as in all our configs) plus the motion fields of `RobotDataset`; tests/test_packed.py checks equality.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from . import motion
from .data import EMB_ROBOT, GRID_H, GRID_W, motion_state

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _normalize(img):  # official _normalize_image: HWC uint8 -> CHW float32, ImageNet normalized
    img = img.astype(np.float32) / 255.0
    return np.transpose((img - IMAGENET_MEAN) / IMAGENET_STD, (2, 0, 1))


CC_CLOSED = 0.5  # gripper value below which an arm counts as closed (the commanded value: clean 1 -> 0 ramps)
# v3 contact-context fields, one token per arm each: where = next event position + closes, how = gripper orientation at
# the next event, next = the event after it (position, closes, orientation), stage = progress (events passed / count)
CC_FIELDS = ("where", "how", "next", "stage")


def gripper_events(openness: np.ndarray) -> list:
    """Per arm, the frames where the closed state flips: [(frame, closes), ...] for each of the two arms."""
    closed = openness < CC_CLOSED
    return [[(int(e), bool(closed[e, h])) for e in np.flatnonzero(closed[1:, h] != closed[:-1, h]) + 1] for h in range(2)]


def anchor_features(p: np.ndarray) -> np.ndarray:
    """camera-frame point (3,) -> (u, v, log depth): normalized image coordinates (x / z, y / z) and log z."""
    z = max(float(p[2]), 1e-3)
    return np.array([p[0] / z, p[1] / z, np.log(z)], np.float32)


def quat_wxyz_to_rot6d(q) -> np.ndarray:
    """Gripper orientation (endpose quaternion w, x, y, z; world frame) -> first two rotation-matrix columns (6,)."""
    w, x, y, z = np.asarray(q, np.float64) / max(np.linalg.norm(q), 1e-8)
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return r[:, :2].T.reshape(-1).astype(np.float32)


def anchor_point(f) -> np.ndarray:
    """(u, v, log z) -> camera-frame point (inverse of anchor_features)."""
    z = float(np.exp(f[2]))
    return np.array([f[0] * z, f[1] * z, z])


def contact_anchor_v2(contact_cam: np.ndarray, openness: np.ndarray, state: np.ndarray, t: int) -> dict:
    """Contact context v2 at frame t: per arm its next two gripper events (slot 0 = next, slot 1 = the one after), each
    with position (u, v, log z), closes, and the gripper orientation at the event (rot6d from the endpose quaternion);
    plus progress (events already passed / events in the episode, and the event count / 10)."""
    pos, typ, rot = np.zeros((2, 2, 3), np.float32), np.zeros((2, 2), np.int64), np.zeros((2, 2, 6), np.float32)
    valid, prog = np.zeros((2, 2), bool), np.zeros((2, 2), np.float32)
    for h, events in enumerate(gripper_events(openness)):
        nxt = [(e, c) for e, c in events if e > t]
        n_all = len(events)
        for k, (e, c) in enumerate(nxt[:2]):
            pos[h, k], typ[h, k], valid[h, k] = anchor_features(contact_cam[e, h]), int(c), True
            rot[h, k] = quat_wxyz_to_rot6d(state[e, 8 * h + 3:8 * h + 7])
        prog[h] = [(n_all - len(nxt)) / max(n_all, 1), n_all / 10.0]
    return {"cc_pos": torch.from_numpy(pos), "cc_type": torch.from_numpy(typ), "cc_valid": torch.from_numpy(valid),
            "cc_rot": torch.from_numpy(rot), "cc_prog": torch.from_numpy(prog)}


def contact_anchor(contact_cam: np.ndarray, openness: np.ndarray, t: int) -> dict:
    """Hindsight contact context at frame t of one episode: for each arm, the TCP at its next gripper event after t
    (a close = the grasp point, an open = the release point), whether that event closes, and whether one exists."""
    pos, typ, valid = np.zeros((2, 3), np.float32), np.zeros(2, np.int64), np.zeros(2, bool)
    for h, events in enumerate(gripper_events(openness)):
        nxt = [(e, c) for e, c in events if e > t]
        if nxt:
            e, c = nxt[0]
            pos[h], typ[h], valid[h] = anchor_features(contact_cam[e, h]), int(c), True
    return {"cc_pos": torch.from_numpy(pos), "cc_type": torch.from_numpy(typ), "cc_valid": torch.from_numpy(valid)}


class PackedRobotDataset(Dataset):
    def __init__(self, packed_dir, data_mode="clean", indices_config=None, camera_names=None, image_size=(320, 240),
                 task_cond_dir=None, use_future_feat=False, future_frame_offset=None, far_steps=0, far_stride=8,
                 contact_context=False, cc_version=1, cc_jitter=0.0, cc_jitter_z=0.0, cc_drop=0.0, cc_field_drop=0.0,
                 **unused):
        root = Path(packed_dir)
        splits = {"clean": {"demo_clean"}, "randomized": {"demo_randomized"},
                  "both": {"demo_clean", "demo_randomized"}}[data_mode]
        self.episodes = [e for e in json.load(open(root / "episodes.json")) if e["split"] in splits and e["length"] >= 2]
        z = np.load(root / "arrays.npz")
        self.action, self.state = z["action"], z["state"]
        self.contact_cam, self.openness = z["contact_cam"], z["openness"]
        self.offsets = np.load(root / "frame_offsets.npy")
        self.frames_path = str(root / "frames.bin")
        self._frames = None  # opened lazily per worker
        self.action_offsets = np.asarray(indices_config["action_indices"])
        self.state_offsets = np.asarray(indices_config["state_indices"])
        self.camera_offsets = np.asarray(indices_config["camera_indices"])
        assert len(self.state_offsets) == 1 and len(self.camera_offsets) == 1, "single state/camera frame (as configured)"
        self.chunk_size = len(self.action_offsets)
        self.horizon = self.chunk_size
        self.image_size = tuple(image_size)
        self.far_steps, self.far_stride = far_steps, far_stride  # stage-2 long-horizon motion target (0 = off)
        # contact context (design v4, E0): per arm, the TCP at the arm's next gripper open/close event (hindsight);
        # cc_jitter: Gaussian noise on (u, v) in normalized image units, cc_drop: probability of withholding both anchors
        self.contact_context, self.cc_jitter, self.cc_drop = contact_context, cc_jitter, cc_drop
        self.cc_version = cc_version
        self.cc_field_drop = cc_field_drop  # v3: probability of withholding each (arm, field) token independently
        # v3: Gaussian noise on log z; equal to cc_jitter, the position error is isotropic in 3D (about cc_jitter * z)
        self.cc_jitter_z = cc_jitter_z
        self.use_future_feat = use_future_feat
        self.future_frame_offset = future_frame_offset if future_frame_offset is not None else self.chunk_size
        self.task_cond = {}
        if task_cond_dir:
            for t in sorted({e["task"] for e in self.episodes}):
                self.task_cond[t] = torch.from_numpy(np.load(Path(task_cond_dir) / t / "task_cond.npy").astype(np.float32))
        lengths = np.array([e["length"] for e in self.episodes])
        self._ends = np.cumsum(lengths)
        self._starts = self._ends - lengths
        self.n = int(self._ends[-1]) if len(lengths) else 0

    def __len__(self):
        return self.n

    def task_of(self, idx):
        return self.episodes[int(np.searchsorted(self._ends, idx, side="right"))]["task"]

    def _jpeg(self, g):
        if self._frames is None:
            self._frames = np.memmap(self.frames_path, dtype=np.uint8, mode="r")
        img = cv2.imdecode(np.asarray(self._frames[self.offsets[g]:self.offsets[g + 1]]), cv2.IMREAD_COLOR)
        if (img.shape[1], img.shape[0]) != self.image_size:
            img = cv2.resize(img, self.image_size, interpolation=cv2.INTER_LINEAR)
        return img

    def __getitem__(self, idx):
        e_i = int(np.searchsorted(self._ends, idx, side="right"))
        ep = self.episodes[e_i]
        anchor, n, base = idx - int(self._starts[e_i]), ep["length"], ep["start"]
        clamp = lambda k: max(0, min(n - 1, int(k)))  # noqa: E731
        a_idx = [clamp(anchor + d) for d in self.action_offsets]
        item = {
            "state": torch.from_numpy(self.state[[base + clamp(anchor + d) for d in self.state_offsets]]),
            "action_sequence": torch.from_numpy(self.action[[base + k for k in a_idx]]),
            "pixel_values": torch.from_numpy(_normalize(self._jpeg(base + clamp(anchor + self.camera_offsets[0])))),
            "state_mask": torch.ones(len(self.state_offsets), dtype=torch.bool),
            "action_mask": torch.from_numpy(np.array([anchor + d < n for d in self.action_offsets], dtype=bool)),
        }
        if self.use_future_feat:
            item["future_pixel_values"] = torch.from_numpy(_normalize(self._jpeg(base + clamp(anchor + self.future_frame_offset))))
        if self.task_cond:
            item["task_cond"] = self.task_cond[ep["task"]]
        steps = np.clip(np.arange(anchor, anchor + self.horizon), 0, n - 1)  # same clamp as actions
        chunk, mask = motion.encode_motion(self.contact_cam[base + steps], self.openness[base + steps],
                                           np.ones((self.horizon, 2), bool))
        if self.far_steps:
            # contact points beyond the action chunk: steps chunk + k*stride (k < far_steps), relative to the anchor
            # (depth reference = anchor step); steps past the episode end are masked, not clamped
            far = anchor + self.horizon + self.far_stride * np.arange(self.far_steps)
            pts = np.concatenate([[anchor], np.minimum(far, n - 1)])
            fchunk, fmask = motion.encode_motion(self.contact_cam[base + pts], self.openness[base + pts],
                                                 np.ones((len(pts), 2), bool))
            fmask = fmask[1:] & (far < n)[:, None]
            item["far_motion"] = torch.from_numpy(np.where(fmask, fchunk[1:], 0.0).astype(np.float32))
            item["far_mask"] = torch.from_numpy(fmask)
        if self.contact_context:
            if self.cc_version in (2, 3):
                item.update(contact_anchor_v2(self.contact_cam[base:base + n], self.openness[base:base + n],
                                              self.state[base:base + n], anchor))
            else:
                item.update(contact_anchor(self.contact_cam[base:base + n], self.openness[base:base + n], anchor))
            if self.cc_jitter:
                item["cc_pos"][..., :2] += torch.randn(item["cc_pos"].shape[:-1] + (2,)) * self.cc_jitter
            if self.cc_jitter_z:
                item["cc_pos"][..., 2] += torch.randn(item["cc_pos"].shape[:-1]) * self.cc_jitter_z
            if self.cc_version == 3:  # which field tokens are given: all, or each withheld independently
                on = torch.ones(2, len(CC_FIELDS), dtype=torch.bool)
                if self.cc_drop and random.random() < self.cc_drop:
                    on[:] = False
                elif self.cc_field_drop:
                    on = torch.rand(2, len(CC_FIELDS)) >= self.cc_field_drop
                item["cc_on"] = on
            elif self.cc_drop and random.random() < self.cc_drop:
                item["cc_valid"][:] = False
        item.update({
            "motion": torch.from_numpy(chunk), "motion_mask": torch.from_numpy(mask),
            "motion_state": torch.from_numpy(motion_state(chunk, mask)),
            "world_base": torch.ones(GRID_H * GRID_W), "world_valid": torch.tensor(True),
            "embodiment": torch.tensor(EMB_ROBOT), "is_robot": torch.tensor(True),
            "task_null": torch.tensor(False),
        })
        return item
