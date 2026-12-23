import torch

from lila_fmot.losses import LossConfig, aaef_weights, fmot_loss
from lila_fmot.model import FMoT, FMoTConfig


def _batch(cfg, is_robot):
    b, p = len(is_robot), cfg.future_queries
    is_robot = torch.tensor(is_robot)
    mask = torch.ones(b, cfg.motion_steps, cfg.motion_dim, dtype=torch.bool)
    mask[~is_robot, 20:] = False  # short human window
    return {
        "dino_features_list": [torch.randn(b, 13, cfg.dino_dim) for _ in range(cfg.num_dino_layers)],
        "task_cond": torch.randn(b, cfg.task_cond_dim), "task_null": ~is_robot,
        "embodiment": (~is_robot).long(), "is_robot": is_robot,
        "motion": torch.randn(b, cfg.motion_steps, cfg.motion_dim), "motion_mask": mask,
        "motion_state": torch.randn(b, cfg.motion_state_dim),
        "actions": torch.randn(b, cfg.action_len, cfg.action_dim), "proprio": torch.randn(b, cfg.proprio_dim),
        "current_patches": torch.randn(b, p, cfg.dino_dim), "future_patches": torch.randn(b, p, cfg.dino_dim),
        "world_base": torch.ones(b, p), "world_valid": torch.ones(b, dtype=torch.bool),
    }


def _cfg():
    return FMoTConfig(hidden=64, heads=4, depth=2, task_cond_dim=32, dino_dim=32, adapter_queries=8,
                      adapter_depth=1, future_queries=12, future_depth=1, future_heads=2)


def test_mixed_robot_only_and_human_only_batches():
    cfg = _cfg()
    model = FMoT(cfg)
    for flags in ([True, False, True, False], [True, True], [False, False]):
        model.zero_grad()
        loss, terms = fmot_loss(model, _batch(cfg, flags), LossConfig())
        assert torch.isfinite(loss)
        loss.backward()
        if not any(flags):
            assert terms["action_robot"] == 0.0 and terms["motion_human"] > 0
            assert model.action_proj.weight.grad is None or model.action_proj.weight.grad.abs().sum() == 0


def test_aaef_weights_ignore_masked_patches_and_upweight_change():
    cur = torch.randn(1, 4, 8)
    fut = cur.clone()
    fut[0, 1] = -cur[0, 1]  # patch 1 changes strongly
    base = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
    w = aaef_weights(cur, fut, base, beta=1.0)
    assert w[0, 3] == 0
    assert w[0, 1] > w[0, 0] and torch.isclose(w[0, 0], torch.tensor(1.0))
