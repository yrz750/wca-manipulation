"""VITRA (camera-processed 40h snapshot) motion source.

Uses the per-episode VITRA metadata (`metadata_extracted/.../*.npy`):
`extrinsics` (T, 4, 4) is world->camera (verified: E @ joints_worldspace ==
joints_camspace to 1e-17), `intrinsics` is the pinhole camera of the undistorted
raw frame, `{left,right}/joints_camspace` (T, 21, 3) are MANO joints in OpenCV
camera coordinates and `kept_frames` (T,) marks valid hand frames.

Contact point = midpoint of thumb tip and index tip; openness = their distance.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

THUMB_TIP = 4
INDEX_TIP = 8
SOURCE_FPS = 30.0
HANDS = ("left", "right")


@dataclass
class HumanEpisode:
    contact_cam: np.ndarray  # (T, 2, 3) per-frame camera space (OpenCV)
    aperture_m: np.ndarray  # (T, 2) thumb-index distance, metres (normalized later)
    valid: np.ndarray  # (T, 2) bool
    joints_cam: np.ndarray  # (T, 2, 21, 3) for agent masks
    w2c: np.ndarray  # (T, 4, 4)
    decode_frames: np.ndarray  # (T,) source video frame of each metadata frame
    intrinsics: np.ndarray  # (3, 3) raw undistorted frame
    fps: float
    path: str

    def __len__(self) -> int:
        return len(self.valid)


def load_episode(metadata_path: str) -> HumanEpisode:
    meta = np.load(metadata_path, allow_pickle=True).item()
    joints, valid = [], []
    for hand in HANDS:
        joints.append(np.asarray(meta[hand]["joints_camspace"], dtype=np.float64))
        valid.append(np.asarray(meta[hand]["kept_frames"]).astype(bool))
    joints = np.stack(joints, axis=1)  # (T, 2, 21, 3)
    valid = np.stack(valid, axis=1) & np.isfinite(joints).all(axis=(2, 3))
    thumb, index = joints[:, :, THUMB_TIP], joints[:, :, INDEX_TIP]
    return HumanEpisode(
        contact_cam=0.5 * (thumb + index),
        aperture_m=np.linalg.norm(thumb - index, axis=-1),
        valid=valid,
        joints_cam=joints,
        w2c=np.asarray(meta["extrinsics"], dtype=np.float64),
        decode_frames=np.asarray(meta["video_decode_frame"], dtype=np.int64).reshape(-1),
        intrinsics=np.asarray(meta["intrinsics"], dtype=np.float64),
        fps=SOURCE_FPS,
        path=metadata_path,
    )


def row_positions(source_parquet: str, decode_frames: np.ndarray) -> np.ndarray:
    """Metadata index of every exported video row (exact source-frame match).

    Mirrors LiLa-WAM-EE-CoTrain `materialize_vitra_videos._episode_geometry`.
    """
    import pyarrow.parquet as pq

    source_frames = np.asarray(pq.read_table(source_parquet, columns=["source_frame_index"])
                               .column(0).to_pylist(), dtype=np.int64)
    positions = np.searchsorted(decode_frames, source_frames)
    if np.any(positions >= len(decode_frames)) or np.any(decode_frames[positions] != source_frames):
        raise ValueError(f"{source_parquet}: rows are not a subset of video_decode_frame")
    return positions


def stabilized_w2c(w2c: np.ndarray, reference: int) -> np.ndarray:
    """World->camera of the virtual cameras the corrected video is rendered in.

    The materializer warps every frame into the rotation of the episode's first
    exported row (rotation-only homography), so frame t is seen by a camera with
    rotation R_ref located at camera centre C_t.
    """
    rot_ref = w2c[reference, :3, :3]
    centres = -np.einsum("tji,tj->ti", w2c[:, :3, :3], w2c[:, :3, 3])  # C_t = -R_t^T t_t
    out = np.tile(np.eye(4), (len(w2c), 1, 1))
    out[:, :3, :3] = rot_ref
    out[:, :3, 3] = -centres @ rot_ref.T
    return out


def stabilized_contact(ep: HumanEpisode, reference: int) -> np.ndarray:
    """Contact points re-expressed in each frame's virtual (rotation-stabilized) camera."""
    rel_rot = ep.w2c[reference, :3, :3][None] @ np.transpose(ep.w2c[:, :3, :3], (0, 2, 1))
    return np.einsum("tij,thj->thi", rel_rot, ep.contact_cam)


def export_intrinsics(raw_intrinsics: np.ndarray, calibration_transform: dict) -> np.ndarray:
    """Map raw-frame intrinsics to the exported corrected video (resize then crop)."""
    k = raw_intrinsics.copy()
    s = calibration_transform["resize_scale"]
    cx_off, cy_off = calibration_transform["center_crop_xy"]
    k[:2] *= s
    k[0, 2] -= cx_off
    k[1, 2] -= cy_off
    return k
