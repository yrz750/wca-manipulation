"""Training objective (design v2, Sec. 2.2 and 2.3).

Per sample:
  robot: FM(actuation) + FM(motion) + lambda * (LiLa cosine + AAEF)
  human:                 FM(motion) + lambda * AAEF
Each term is averaged within its domain, then human terms are scaled by
human_weight (EgoWAM averages domains; 1.0 reproduces that).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class LossConfig:
    lambda_world: float = 0.5  # LiLa lambda_future_feat
    human_weight: float = 1.0
    effect_beta: float = 1.0  # 0 disables effect weighting
    robot_lila_term: bool = True  # keep the official uniform cosine for robot samples
    human_motion: bool = True  # V2 ablation: False (human data only through the world channel)
    human_world: bool = True  # V3 ablation: False (human data only through the motion channel)
    time_mu: float = 0.0
    time_sigma: float = 1.0
    # Decoupled motion/actuation training (robot samples only; 0/0 = the original joint objective):
    p_plan: float = 0.0  # actuation stream absent: train motion + world only ("plan" step of plan_act sampling)
    p_act: float = 0.0  # motion given clean (t_motion = 1): train actuation conditioned on it ("act" step)
    p_hide_motion: float = 0.0  # actuation cannot attend to motion: acting from the scene alone (robustness to bad motion)
    lambda_far: float = 0.5  # long-horizon motion regression (stage 2; only if the model has far queries)
    lambda_prior: float = 0.1  # stage 2: task vector inferred from the human video alone vs the robot prior (cosine)


def _cos_dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return 1.0 - (F.normalize(a.float(), dim=-1) * F.normalize(b.float(), dim=-1)).sum(-1)


def aaef_weights(current: torch.Tensor, future: torch.Tensor, base: torch.Tensor, beta: float) -> torch.Tensor:
    """w_p = base_p * (1 + beta * delta_p / mean(delta)), delta_p = 1 - cos(f_t, f_{t+D}).

    base carries visibility and agent masking (1 for unmasked patches).
    """
    if beta == 0:
        return base
    delta = _cos_dist(current, future) * base
    mean = delta.sum(-1, keepdim=True) / base.sum(-1, keepdim=True).clamp_min(1.0)
    return base * (1.0 + beta * delta / mean.clamp_min(1e-6))


def _weighted_cos(pred, target, w):
    return (w * _cos_dist(pred, target)).sum(-1) / w.sum(-1).clamp_min(1e-6)


def _domain_mean(x: torch.Tensor, sel: torch.Tensor) -> torch.Tensor:
    return x[sel].mean() if sel.any() else x.new_zeros(())


def fmot_loss(model, batch: dict, cfg: LossConfig):
    """batch (already on device, features computed):
      dino_features_list, task_cond, task_null, embodiment, is_robot,
      motion (B,32,8), motion_mask, motion_state (B,8),
      actions (B,32,14) normalized, proprio (B,16) normalized,
      current_patches (B,P,D), future_patches (B,P,D), world_base (B,P), world_valid (B,)
    """
    is_robot = batch["is_robot"]
    b, dev = is_robot.shape[0], is_robot.device
    t = torch.sigmoid(torch.randn(b, device=dev) * cfg.time_sigma + cfg.time_mu)
    tt = t[:, None, None]

    m1 = batch["motion"]
    m0 = torch.randn_like(m1)
    a1 = batch["actions"]
    a0 = torch.randn_like(a1)
    has_robot = bool(is_robot.any())
    u = torch.rand(b, device=dev)
    plan = is_robot & (u < cfg.p_plan)
    act = is_robot & (u >= cfg.p_plan) & (u < cfg.p_plan + cfg.p_act)
    hide = is_robot & (u >= cfg.p_plan + cfg.p_act) & (u < cfg.p_plan + cfg.p_act + cfg.p_hide_motion)
    t_m = torch.where(act, torch.ones_like(t), t)
    tm = t_m[:, None, None]
    has_act = is_robot & ~plan
    out = model(
        t, batch["dino_features_list"], batch["task_cond"], embodiment=batch["embodiment"],
        noisy_motion=(1 - tm) * m0 + tm * m1, motion_state=batch["motion_state"],
        noisy_actions=((1 - tt) * a0 + tt * a1) if has_robot else None,
        proprio=batch["proprio"] if has_robot else None,
        has_actuation=has_act if has_robot else None, task_null=batch.get("task_null"),
        return_future=True, t_motion=t_m if (cfg.p_plan or cfg.p_act) else None,
        hide_motion=hide if cfg.p_hide_motion else None,
        context=batch.get("context"), has_context=batch.get("has_context"),
        has_robot_prior=batch.get("has_robot_prior"), human_tpt=batch.get("human_tpt"),
        human_frames=batch.get("human_frames"), has_human=batch.get("has_human"),
        has_motion=is_robot if (not cfg.human_motion and not bool(is_robot.all())) else None,
        cc_pos=batch.get("cc_pos"), cc_type=batch.get("cc_type"), cc_valid=batch.get("cc_valid"),
        cc_rot=batch.get("cc_rot"), cc_prog=batch.get("cc_prog"), cc_on=batch.get("cc_on"),
    )

    mm = batch["motion_mask"].float()
    if "motion_v" in out:
        l_motion = ((out["motion_v"].float() - (m1 - m0).float()).square() * mm).sum((1, 2)) / mm.sum((1, 2)).clamp_min(1)
        motion_ok = mm.sum((1, 2)) > 0
    else:  # use_motion=False (LiLa compat / V0): no motion branch, no motion loss
        l_motion = torch.zeros(b, device=dev)
        motion_ok = torch.zeros(b, dtype=torch.bool, device=dev)
    l_action = (out["action_v"].float() - (a1 - a0).float()).square().mean((1, 2)) if has_robot \
        else torch.zeros(b, device=dev)

    pred = out["future_pred"]
    w = aaef_weights(batch["current_patches"], batch["future_patches"], batch["world_base"], cfg.effect_beta)
    l_world = _weighted_cos(pred, batch["future_patches"], w)
    if cfg.robot_lila_term:
        uniform = _weighted_cos(pred, batch["future_patches"], torch.ones_like(w))
        l_world = l_world + is_robot.float() * uniform
    world_ok = batch["world_valid"]

    human = ~is_robot
    terms = {
        "action_robot": _domain_mean(l_action, has_act),
        "motion_robot": _domain_mean(l_motion, is_robot & ~act & motion_ok),  # act mode: motion is given, not learned
        "motion_human": _domain_mean(l_motion, human & motion_ok),
        "world_robot": _domain_mean(l_world, is_robot & world_ok),
        "world_human": _domain_mean(l_world, human & world_ok),
    }
    if "far_motion" in out and "far_motion" in batch:  # in-context future prediction (robot samples, valid steps)
        fm = batch["far_mask"].float()
        l_far = ((out["far_motion"].float() - batch["far_motion"].float()).square() * fm).sum((1, 2)) / fm.sum((1, 2)).clamp_min(1)
        terms["far_robot"] = _domain_mean(l_far, is_robot & (fm.sum((1, 2)) > 0))
    if "prior_pred" in out and "has_human" in batch:  # human-only samples: the inferred vector should match the robot prior
        sel = batch["has_human"] & ~batch["has_robot_prior"]
        terms["prior_human"] = _domain_mean(_cos_dist(out["prior_pred"], batch["task_cond"]), sel)
    hm = cfg.human_weight * float(cfg.human_motion)
    hw = cfg.human_weight * float(cfg.human_world)
    loss = (terms["action_robot"] + terms["motion_robot"] + hm * terms["motion_human"]
            + cfg.lambda_world * (terms["world_robot"] + hw * terms["world_human"]))
    if "far_robot" in terms:
        loss = loss + cfg.lambda_far * terms["far_robot"]
    if "prior_human" in terms:
        loss = loss + cfg.lambda_prior * terms["prior_human"]
    return loss, {k: float(v.detach()) for k, v in terms.items()}
