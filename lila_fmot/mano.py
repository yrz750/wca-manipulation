"""Minimal MANO forward kinematics (numpy), for datasets that ship MANO parameters instead of joints (TACO).

Model files: $FMOT_DATA/mano/MANO_{LEFT,RIGHT}.npz, converted once from the official pickles with a restricted
unpickler (numpy arrays only). Standard MANO / linear blend skinning as in manopth and smplx:
  v_shaped = v_template + shapedirs . betas;  J = J_regressor . v_shaped
  pose = [global(3), fingers(45)] axis-angle; fingers += hands_mean unless flat_hand_mean
  v_posed = v_shaped + posedirs . (R[1:] - I);  verts = LBS(v_posed, kinematic chain) + trans
Fingertips are mesh vertices (MANO's 16 joints stop at the distal joints): thumb 745, index 317, middle 444,
ring 556, pinky 673 (the usual manopth/smplx tip indices).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

TIP_VERTS = {"thumb": 745, "index": 317, "middle": 444, "ring": 556, "pinky": 673}


def _rodrigues(aa):  # (N, 3) axis-angle -> (N, 3, 3)
    theta = np.linalg.norm(aa, axis=-1, keepdims=True)
    k = aa / np.maximum(theta, 1e-8)
    kx, ky, kz = k[:, 0], k[:, 1], k[:, 2]
    zero = np.zeros_like(kx)
    K = np.stack([zero, -kz, ky, kz, zero, -kx, -ky, kx, zero], -1).reshape(-1, 3, 3)
    s, c = np.sin(theta)[..., None], np.cos(theta)[..., None]
    return np.eye(3)[None] + s * K + (1 - c) * (K @ K)


class Mano:
    def __init__(self, side: str, root: str | Path):
        z = np.load(Path(root) / f"MANO_{side.upper()}.npz")
        self.v_template, self.shapedirs, self.posedirs = z["v_template"], z["shapedirs"], z["posedirs"]
        self.J_regressor, self.weights = z["J_regressor"], z["weights"]
        self.hands_mean = z["hands_mean"]
        self.parents = z["kintree_table"][0].astype(np.int64)
        self.parents[0] = -1

    def forward(self, pose48, betas, trans, flat_hand_mean=False):
        """pose48 (T, 48), betas (10,) or (T, 10), trans (T, 3) -> vertices (T, 778, 3), joints (T, 16, 3)."""
        T = len(pose48)
        betas = np.broadcast_to(np.asarray(betas, np.float64).reshape(-1, betas.shape[-1]), (T, betas.shape[-1]))
        nb = betas.shape[1]
        pose = np.asarray(pose48, np.float64).copy()
        if not flat_hand_mean:
            pose[:, 3:] += self.hands_mean
        v_shaped = self.v_template[None] + np.einsum("vcb,tb->tvc", self.shapedirs[..., :nb], betas)
        J = np.einsum("jv,tvc->tjc", self.J_regressor, v_shaped)
        R = _rodrigues(pose.reshape(-1, 3)).reshape(T, 16, 3, 3)
        pose_feat = (R[:, 1:] - np.eye(3)).reshape(T, -1)
        v_posed = v_shaped + np.einsum("vcp,tp->tvc", self.posedirs, pose_feat)
        G = np.zeros((T, 16, 4, 4))
        for j in range(16):
            local = np.zeros((T, 4, 4))
            local[:, :3, :3] = R[:, j]
            local[:, :3, 3] = J[:, j] - (J[:, self.parents[j]] if j else 0.0)
            local[:, 3, 3] = 1.0
            G[:, j] = local if j == 0 else G[:, self.parents[j]] @ local
        joints = G[:, :, :3, 3].copy()
        # remove the rest-pose joint offset so G maps rest-pose vertices
        G[:, :, :3, 3] -= np.einsum("tjab,tjb->tja", G[:, :, :3, :3], J)
        A = np.einsum("vj,tjab->tvab", self.weights, G)
        verts = np.einsum("tvab,tvb->tva", A[..., :3, :3], v_posed) + A[..., :3, 3]
        trans = np.asarray(trans, np.float64)[:, None]
        return verts + trans, joints + trans
