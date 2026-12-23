"""EgoDex (Apple Vision Pro, ARKit) motion source.

Per the official README: each `<i>.hdf5` pairs with `<i>.mp4` (1920x1080, 30 Hz);
`camera/intrinsic` is (3, 3); `transforms/<joint>` are (N, 4, 4) SE(3) poses in a
per-episode stationary ARKit origin frame, including `transforms/camera`;
`confidences/<joint>` (N,) are optional (0 = occluded / not detected).

Despite ARKit's usual y-up/z-backward camera, the released `transforms/camera` is
already in OpenCV axes (x right, y down, z forward): reprojecting the hand joints
with inv(transforms/camera) lands them on the hands with positive depth, while the
ARKit flip puts them behind the camera (checked on test/basic_pick_place/109).
A small 2D offset remains, which the README attributes to how the RGB video is
synthesized from multiple Vision Pro cameras.
"""

from __future__ import annotations

from dataclasses import dataclass

import h5py
import numpy as np

FPS = 30.0
HANDS = ("left", "right")
MIN_CONFIDENCE = 0.5


@dataclass
class HumanEpisode:
    contact_cam: np.ndarray  # (T, 2, 3) per-frame OpenCV camera space
    aperture_m: np.ndarray  # (T, 2)
    valid: np.ndarray  # (T, 2)
    w2c: np.ndarray  # (T, 4, 4) world -> OpenCV camera
    intrinsics: np.ndarray  # (3, 3) at 1920x1080
    description: str
    fps: float
    path: str

    def __len__(self) -> int:
        return len(self.valid)


def _joint(f, name):
    return f[f"transforms/{name}"][:, :3, 3]


def _confidence(f, name, n):
    key = f"confidences/{name}"
    return f[key][:] if key in f else np.ones(n)


def load_episode(path: str) -> HumanEpisode:
    with h5py.File(path, "r") as f:
        c2w_arkit = f["transforms/camera"][:]
        n = len(c2w_arkit)
        w2c = np.linalg.inv(c2w_arkit)
        contact, aperture, valid = [], [], []
        for hand in HANDS:
            thumb = _joint(f, f"{hand}ThumbTip")
            index = _joint(f, f"{hand}IndexFingerTip")
            mid = 0.5 * (thumb + index)
            contact.append(np.einsum("tij,tj->ti", w2c[:, :3, :3], mid) + w2c[:, :3, 3])
            aperture.append(np.linalg.norm(thumb - index, axis=-1))
            conf = np.minimum.reduce([
                _confidence(f, f"{hand}Hand", n),
                _confidence(f, f"{hand}ThumbTip", n),
                _confidence(f, f"{hand}IndexFingerTip", n),
            ])
            valid.append(conf >= MIN_CONFIDENCE)
        intrinsics = f["camera/intrinsic"][:]
        desc = f.attrs.get("llm_description", "")
        if f.attrs.get("which_llm_description", 1) == 2:
            desc = f.attrs.get("llm_description2", desc)
    return HumanEpisode(
        contact_cam=np.stack(contact, 1),
        aperture_m=np.stack(aperture, 1),
        valid=np.stack(valid, 1),
        w2c=w2c,
        intrinsics=np.asarray(intrinsics, dtype=np.float64),
        description=str(desc),
        fps=FPS,
        path=path,
    )
