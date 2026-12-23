from pathlib import Path

import pytest
import torch

from lila_fmot.model import FMoT, FMoTConfig, load_lila_checkpoint
from lila_fmot.official import vla_module

import os

import lila_fmot.paths  # noqa: F401

CKPT = Path(os.environ["LILA_BASELINE"]) / "artifacts/official_stage1_modelscope/checkpoint_epoch_12.pt"


def _tiny(**kw):
    return FMoTConfig(hidden=64, heads=4, depth=2, task_cond_dim=32, dino_dim=32, adapter_queries=8,
                      adapter_depth=1, future_queries=12, future_depth=1, future_heads=2, **kw)


def _inputs(cfg, b, n_patch=13):
    feats = [torch.randn(b, n_patch, cfg.dino_dim) for _ in range(cfg.num_dino_layers)]
    return dict(
        t=torch.rand(b), dino_features_list=feats, task_cond=torch.randn(b, cfg.task_cond_dim),
        embodiment=torch.tensor([0, 1] * (b // 2)),
        noisy_motion=torch.randn(b, cfg.motion_steps, cfg.motion_dim),
        motion_state=torch.randn(b, cfg.motion_state_dim),
        noisy_actions=torch.randn(b, cfg.action_len, cfg.action_dim),
        proprio=torch.randn(b, cfg.proprio_dim),
        has_actuation=torch.tensor([True, False] * (b // 2)),
    )


def test_shapes_and_backward():
    cfg = _tiny()
    model = FMoT(cfg)
    out = model(**_inputs(cfg, 4))
    assert out["motion_v"].shape == (4, 32, 8)
    assert out["action_v"].shape == (4, 32, 14)
    (out["motion_v"].square().mean() + out["action_v"].square().mean()
     + out["world_tokens"].square().mean()).backward()
    assert all(p.grad is not None for n, p in model.named_parameters()
               if p.requires_grad and "future_feat_decoder" not in n and "null_task" not in n)


def test_shared_subgraph_ignores_actuation():
    """W and M outputs must not depend on A tokens (factorized mask)."""
    torch.manual_seed(0)
    cfg = _tiny()
    model = FMoT(cfg).eval()
    for p in model.parameters():  # make adaLN gates non-zero so attention actually matters
        if p.dim() >= 1:
            torch.nn.init.normal_(p, std=0.05)
    x = _inputs(cfg, 2)
    a = model(**x)
    x2 = dict(x, noisy_actions=torch.randn_like(x["noisy_actions"]), proprio=torch.randn_like(x["proprio"]))
    b = model(**x2)
    torch.testing.assert_close(a["motion_v"], b["motion_v"])
    torch.testing.assert_close(a["world_tokens"], b["world_tokens"])
    assert not torch.allclose(a["action_v"], b["action_v"])
    # human samples without actuation give the same shared outputs as a pure-human pass
    c = model(**dict(x, noisy_actions=None, proprio=None, has_actuation=None))
    torch.testing.assert_close(a["motion_v"], c["motion_v"])


@pytest.mark.skipif(not CKPT.exists(), reason="official checkpoint not available")
def test_compat_mode_reproduces_official_lila():
    torch.manual_seed(0)
    cfg = FMoTConfig(use_motion=False, mask_mode="full")
    model = FMoT(cfg).eval()
    report = load_lila_checkpoint(model, str(CKPT), init_experts=("W", "A"))
    lila = vla_module().VLAModel(
        action_dim=14, proprio_dim=16, hidden_dim=768, num_heads=8, depth=12, action_len=32, num_registers=2,
        dino_feat_dims=(1024,) * 3, vlm_num_queries=64, adapter_depth=4, task_cond_dim=1024,
        fusion_mode="concat", use_future_feat=True, future_feat_num_queries=300, future_feat_depth=4,
        future_feat_heads=4).eval()
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)["model_state_dict"]
    lila.load_state_dict(sd, strict=True)

    b = 2
    feats = [torch.randn(b, 305, 1024) for _ in range(3)]
    t, task, prop, act = torch.rand(b), torch.randn(b, 1024), torch.randn(b, 16), torch.randn(b, 32, 14)
    with torch.no_grad():
        ref = lila(t, act, qpos_history=prop[:, None], dino_features_list=feats, task_cond=task)["final_pred"]
        got = model(t, feats, task, embodiment=torch.zeros(b, dtype=torch.long), noisy_actions=act,
                    proprio=prop)["action_v"]
    torch.testing.assert_close(got, ref, atol=2e-4, rtol=1e-4)
    assert report["unused_source"] == []
    assert report["not_initialized"] == ["embodiment_emb.weight", "null_task_token"]


def _perturb_adaln(model):
    # adaLN starts at zero (blocks are identities); give it weights so time conditioning actually matters
    torch.manual_seed(1)
    for n, p in model.named_parameters():
        if "adaLN_modulation" in n:
            p.data.normal_(0, 0.05)


def test_shared_t_motion_matches_single_t():
    cfg = _tiny(mask_mode="full")
    model = FMoT(cfg).eval()
    _perturb_adaln(model)
    x = _inputs(cfg, 4)
    a = model(**x)
    b = model(**x, t_motion=x["t"])
    for k in ("motion_v", "action_v", "world_tokens"):
        assert torch.allclose(a[k], b[k], atol=1e-5), k


def test_plan_mode_hides_actuation_from_world_and_motion():
    # plan mode = actuation keys masked: W and M outputs must not depend on the actions, also with full attention
    cfg = _tiny(mask_mode="full")
    model = FMoT(cfg).eval()
    _perturb_adaln(model)
    x = _inputs(cfg, 4)
    x["has_actuation"] = torch.zeros(4, dtype=torch.bool)
    a = model(**x)
    x2 = dict(x, noisy_actions=torch.randn_like(x["noisy_actions"]), proprio=torch.randn_like(x["proprio"]))
    b = model(**x2)
    assert torch.allclose(a["motion_v"], b["motion_v"], atol=1e-5)
    assert torch.allclose(a["world_tokens"], b["world_tokens"], atol=1e-5)
    c = model(**{k: v for k, v in x.items() if k not in ("noisy_actions", "proprio", "has_actuation")})
    assert torch.allclose(a["motion_v"], c["motion_v"], atol=1e-5)  # same as the stream being absent (sampler phase 1)


def test_plan_act_sampler_runs():
    cfg = _tiny(mask_mode="full")
    model = FMoT(cfg).eval()
    x = _inputs(cfg, 2)
    for schedule in ("joint", "plan_act"):
        act, mot = model.sample(x["dino_features_list"], x["task_cond"], x["proprio"], x["motion_state"],
                                torch.zeros(2, dtype=torch.long), steps=3, schedule=schedule)
        assert act.shape == (2, 32, 14) and mot.shape == (2, 32, 8)


def test_hide_motion_blocks_only_actuation_reading_motion():
    cfg = _tiny(mask_mode="full")
    model = FMoT(cfg).eval()
    _perturb_adaln(model)
    x = _inputs(cfg, 4)
    x["has_actuation"] = torch.ones(4, dtype=torch.bool)
    hide = torch.tensor([True, False, True, False])
    a = model(**x, hide_motion=hide)
    b = model(**dict(x, noisy_motion=torch.randn_like(x["noisy_motion"]), motion_state=torch.randn_like(x["motion_state"])),
              hide_motion=hide)
    # under full attention W still reads M, so hidden samples are not motion-independent end to end; check that
    # unhidden samples depend on motion, then check the mask itself
    assert not torch.allclose(a["action_v"][1], b["action_v"][1], atol=1e-5)
    # the mask itself: A rows x M columns are blocked only for hidden samples
    sizes = {"W": 3, "M": 2, "A": 2}
    m = model._attn_mask(sizes, torch.ones(4, dtype=torch.bool), torch.device("cpu"), hide)
    assert not m[0, 0, 5:, 3:5].any() and m[1, 0, 5:, 3:5].all() and m[0, 0, 3:5, 5:].all()


def _ctx_model():
    cfg = _tiny(mask_mode="full", use_context=True, context_tokens=6, context_dim=12, far_queries=4, far_steps=8)
    model = FMoT(cfg).eval()
    _perturb_adaln(model)
    return cfg, model


def test_prompt_hidden_when_absent_and_used_when_present():
    cfg, model = _ctx_model()
    x = _inputs(cfg, 4)
    x["has_actuation"] = torch.ones(4, dtype=torch.bool)
    c1, c2 = torch.randn(4, 6, 12), torch.randn(4, 6, 12)
    off = torch.zeros(4, dtype=torch.bool)
    a, b = model(**x, context=c1, has_context=off), model(**x, context=c2, has_context=off)
    for k in ("motion_v", "action_v", "world_tokens", "far_motion"):
        assert torch.isfinite(a[k]).all() and torch.allclose(a[k], b[k], atol=1e-5), k
    none = model(**x)  # no prompt anywhere in the batch == every prompt hidden
    assert torch.allclose(a["action_v"], none["action_v"], atol=1e-5)
    on = torch.ones(4, dtype=torch.bool)
    a, b = model(**x, context=c1, has_context=on), model(**x, context=c2, has_context=on)
    assert not torch.allclose(a["action_v"], b["action_v"], atol=1e-5)
    assert a["far_motion"].shape == (4, 8, 8) and a["motion_v"].shape == (4, 32, 8)


def test_prompt_tokens_attend_only_to_each_other():
    cfg, model = _ctx_model()
    sizes = {"W": 3, "M": 2, "A": 2, "C": 2}
    m = model._attn_mask(sizes, torch.ones(2, dtype=torch.bool), torch.device("cpu"), None, torch.tensor([True, False]))
    c = slice(7, 9)
    assert m[:, 0, c, c].all() and not m[:, 0, c, :7].any()  # C rows: only C columns
    assert m[0, 0, :7, c].all() and not m[1, 0, :7, c].any()  # others read C only when a prompt is present
