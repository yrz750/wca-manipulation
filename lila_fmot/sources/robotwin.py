"""RoboTwin 2.0 (LiLa-WAM HDF5) motion source.

Recorded `endpose` is RoboTwin's `get_*_ee_pose()`: world-frame position plus wxyz
quaternion. The gripper-center TCP is 0.12 m further along the pose's local +x
axis (RoboTwin `envs/robot/robot.py::_trans_endpose`, is_endpose=True adds 0.12).
`endpose/*_gripper` is already normalized to [0, 1] (1 = open).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation

TCP_OFFSET_M = 0.12
HANDS = ("left", "right")


@dataclass
class RobotEpisode:
    contact_cam: np.ndarray  # (T, 2, 3) TCP in head-camera frame (OpenCV)
    openness: np.ndarray  # (T, 2) in [0, 1]
    w2c: np.ndarray  # (T, 4, 4) static head camera
    intrinsics: np.ndarray  # (3, 3) at native 320x240
    path: str

    def __len__(self) -> int:
        return len(self.openness)


def load_episode(path: str) -> RobotEpisode:
    with h5py.File(path, "r") as f:
        ext = f["observation/head_camera/extrinsic_cv"][:]
        intrinsics = f["observation/head_camera/intrinsic_cv"][0]
        w2c = np.tile(np.eye(4), (len(ext), 1, 1))
        w2c[:, :3, :] = ext
        tcps, opens = [], []
        for hand in HANDS:
            pose = f[f"endpose/{hand}_endpose"][:]
            rot = Rotation.from_quat(pose[:, [4, 5, 6, 3]])  # wxyz -> xyzw
            tcp_world = pose[:, :3] + rot.apply([TCP_OFFSET_M, 0.0, 0.0])
            tcps.append(np.einsum("tij,tj->ti", ext[:, :, :3], tcp_world) + ext[:, :, 3])
            opens.append(f[f"endpose/{hand}_gripper"][:])
    return RobotEpisode(
        contact_cam=np.stack(tcps, axis=1),
        openness=np.clip(np.stack(opens, axis=1), 0.0, 1.0),
        w2c=w2c,
        intrinsics=intrinsics,
        path=path,
    )


def load_frame(path: str, index: int) -> np.ndarray:
    """Head-camera RGB frame (H, W, 3) uint8, same channel handling as LiLa's loader."""
    with h5py.File(path, "r") as f:
        buf = f["observation/head_camera/rgb"][index]
    return cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
