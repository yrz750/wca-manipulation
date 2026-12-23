import numpy as np
from scipy.spatial.transform import Rotation

from lila_fmot import motion
from lila_fmot.sources import vitra


def _random_w2c(rng, n):
    w2c = np.tile(np.eye(4), (n, 1, 1))
    w2c[:, :3, :3] = Rotation.random(n, random_state=rng.integers(1 << 30)).as_matrix()
    w2c[:, :3, 3] = rng.normal(size=(n, 3))
    return w2c


def test_to_anchor_camera_recovers_world_points_under_head_motion():
    rng = np.random.default_rng(0)
    w2c = _random_w2c(rng, 5)
    world = rng.normal(size=(5, 2, 3))
    cam = np.einsum("tij,thj->thi", w2c[:, :3, :3], world) + w2c[:, None, :3, 3]
    anchor = motion.to_anchor_camera(cam, w2c, 2)
    expected = np.einsum("ij,thj->thi", w2c[2, :3, :3], world) + w2c[2, :3, 3]
    np.testing.assert_allclose(anchor, expected, atol=1e-9)


def test_stabilized_virtual_camera_matches_rotation_only_warp():
    rng = np.random.default_rng(1)
    w2c = _random_w2c(rng, 4)
    world = rng.normal(size=(4, 2, 3)) + np.array([0, 0, 5.0])
    cam = np.einsum("tij,thj->thi", w2c[:, :3, :3], world) + w2c[:, None, :3, 3]
    ep = vitra.HumanEpisode(cam, np.zeros((4, 2)), np.ones((4, 2), bool), np.zeros((4, 2, 21, 3)),
                            w2c, np.arange(4), np.eye(3), 30.0, "")
    virt = vitra.stabilized_contact(ep, 0)
    w2c_v = vitra.stabilized_w2c(w2c, 0)
    via_w2c = np.einsum("tij,thj->thi", w2c_v[:, :3, :3], world) + w2c_v[:, None, :3, 3]
    np.testing.assert_allclose(virt, via_w2c, atol=1e-9)
    np.testing.assert_allclose(virt[0], cam[0], atol=1e-9)  # reference frame unchanged


def test_encode_motion_masks_and_starts_at_zero_rho():
    pts = np.array([[[0.1, 0.2, 1.0], [0.0, 0.0, 2.0]],
                    [[0.2, 0.2, 2.0], [0.0, 0.0, -1.0]]])
    m, mask = motion.encode_motion(pts, np.full((2, 2), 0.5), np.ones((2, 2), bool))
    assert m.shape == (2, motion.MOTION_DIM)
    np.testing.assert_allclose(m[0, :4], [0.1, 0.2, 0.0, 0.5])
    np.testing.assert_allclose(m[1, 2], np.log(2.0))
    assert not mask[1, 4:].any()  # behind camera -> masked


def test_resample_keeps_endpoints():
    x = np.stack([np.linspace(0, 1, 22)] * 3, 1)
    out, m = motion.resample_chunk(x, np.ones_like(x, bool), 32)
    np.testing.assert_allclose(out[[0, -1], 0], [0.0, 1.0], atol=1e-6)
    assert m.all()
