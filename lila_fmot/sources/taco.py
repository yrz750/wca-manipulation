"""TACO (bimanual tool-action-object, CVPR 2024) egocentric source: MANO hand parameters in the mocap world frame,
a head-mounted RGB camera with per-frame extrinsics. Pickles are read with a restricted unpickler (torch tensors
via weights_only loading only); MANO joints/fingertips come from lila_fmot.mano."""

from __future__ import annotations

import io
import pickle

import numpy as np
import torch


def _tensor_from_bytes(b):
    return torch.load(io.BytesIO(b), weights_only=True, map_location="cpu")


class _SafeUnpickler(pickle.Unpickler):
    ALLOWED = {("torch._utils", "_rebuild_tensor_v2"), ("collections", "OrderedDict")}

    def find_class(self, module, name):
        if (module, name) == ("torch.storage", "_load_from_bytes"):
            return _tensor_from_bytes
        if (module, name) in self.ALLOWED:
            return getattr(__import__(module, fromlist=[name]), name)
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


def load_pickle(data: bytes):
    return _SafeUnpickler(io.BytesIO(data)).load()


def hand_params(pose_pkl: bytes, shape_pkl: bytes):
    """-> pose (T, 48), trans (T, 3), betas (10,), frame ids (T,) sorted."""
    d = load_pickle(pose_pkl)
    keys = sorted(d, key=lambda k: int(k))
    pose = np.stack([np.asarray(d[k]["hand_pose"], np.float64).reshape(-1) for k in keys])
    trans = np.stack([np.asarray(d[k]["hand_trans"], np.float64).reshape(-1) for k in keys])
    betas = np.asarray(load_pickle(shape_pkl)["hand_shape"], np.float64).reshape(-1)
    return pose, trans, betas, np.array([int(k) for k in keys])
