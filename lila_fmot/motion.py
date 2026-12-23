"""Shared 2.5D contact-point motion representation (design v2, Sec. 2.1).

Per hand / arm and per future step i, relative to the anchor camera at time t:

    u = X / Z,  v = Y / Z      normalized image-plane coordinates (intrinsics-free)
    rho = log(Z_i / Z_0)       relative depth (cancels monocular depth scale)
    o in [0, 1]                openness (normalized per embodiment)

Camera convention is OpenCV (x right, y down, z forward). Every source must
express points in this convention before calling into this module.
"""

from __future__ import annotations

import numpy as np

MOTION_DIM_PER_HAND = 4
NUM_HANDS = 2
MOTION_DIM = MOTION_DIM_PER_HAND * NUM_HANDS
MIN_DEPTH_M = 0.05


def to_anchor_camera(points_cam: np.ndarray, w2c: np.ndarray, anchor: int) -> np.ndarray:
    """Re-express per-frame camera-space points in the camera frame of `anchor`.

    points_cam: (T, ..., 3) points in each frame's own camera frame.
    w2c:        (T, 4, 4) world->camera transforms (OpenCV).
    Returns (T, ..., 3) points in the anchor camera frame, i.e.
    T_w2c[anchor] @ inv(T_w2c[t]) @ p_t. This removes the full 6-DoF head motion.
    """
    rel = w2c[anchor][None] @ np.linalg.inv(w2c)  # (T, 4, 4): cam_t -> cam_anchor
    rot, trans = rel[:, :3, :3], rel[:, :3, 3]
    flat = points_cam.reshape(points_cam.shape[0], -1, 3)
    out = np.einsum("tij,tnj->tni", rot, flat) + trans[:, None, :]
    return out.reshape(points_cam.shape)


def encode_motion(
    contact_anchor: np.ndarray,
    openness: np.ndarray,
    valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode a motion chunk.

    contact_anchor: (H, 2, 3) contact points in the anchor camera frame; step 0 is the anchor.
    openness:       (H, 2) openness already normalized to [0, 1].
    valid:          (H, 2) bool per step and hand.
    Returns motion (H, 8) laid out as [L u, L v, L rho, L o, R u, R v, R rho, R o]
    and mask (H, 8). Steps behind the camera or whose anchor step is invalid are masked.
    """
    z = contact_anchor[..., 2]
    valid = valid & (z > MIN_DEPTH_M) & valid[:1]
    z_safe = np.where(valid, z, 1.0)
    z0 = np.where(valid[:1], z_safe[:1], 1.0)
    u = contact_anchor[..., 0] / z_safe
    v = contact_anchor[..., 1] / z_safe
    rho = np.log(z_safe / z0)
    motion = np.stack([u, v, rho, openness], axis=-1)  # (H, 2, 4)
    motion = np.where(valid[..., None], motion, 0.0).astype(np.float32)
    mask = np.repeat(valid[..., None], MOTION_DIM_PER_HAND, axis=-1)
    return motion.reshape(len(motion), MOTION_DIM), mask.reshape(len(mask), MOTION_DIM)


def resample_chunk(x: np.ndarray, mask: np.ndarray, out_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Linearly resample a (T, D) chunk to out_len steps over the same time span.

    A resampled step is valid only if both neighbouring source steps are valid.
    """
    src_t = np.linspace(0.0, 1.0, len(x))
    dst_t = np.linspace(0.0, 1.0, out_len)
    idx = np.clip(np.searchsorted(src_t, dst_t, side="right") - 1, 0, len(x) - 2)
    w = ((dst_t - src_t[idx]) / (src_t[idx + 1] - src_t[idx]))[:, None]
    out = (1 - w) * x[idx] + w * x[idx + 1]
    m = mask[idx] & mask[idx + 1]
    return np.where(m, out, 0.0).astype(np.float32), m


def project(points_cam: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    """Pinhole projection of (..., 3) OpenCV camera points to pixels (..., 2)."""
    uvw = points_cam @ intrinsics.T
    return uvw[..., :2] / np.clip(uvw[..., 2:3], 1e-6, None)
