"""LiLa-FMoT: factorized Mixture-of-Transformers action expert (design v2, Sec. 1).

Three token groups share global self-attention but own their weights:

  W (world)      registers, VTT/null-task token, 64 adapter tokens   -> foresight decoder
  M (motion)     1 motion-state token + 16 motion tokens (32 x 8)    -> shared 2.5D motion velocity
  A (actuation)  1 proprio token + 32 action tokens (32 x 14)        -> robot qpos velocity

Attention: W and M never attend to A, A attends to everything, and A keys are
masked out for samples without actuation (human data). With use_motion=False and
mask_mode="full" the model reduces exactly to official LiLa-WAM (tested).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from .official import vla_module

GROUPS = ("W", "M", "A")


@dataclass
class FMoTConfig:
    hidden: int = 768
    heads: int = 8
    depth: int = 12
    mlp_ratio: dict = field(default_factory=lambda: {"W": 4.0, "M": 4.0, "A": 4.0})
    action_dim: int = 14
    action_len: int = 32
    proprio_dim: int = 16
    motion_steps: int = 32
    motion_dim: int = 8
    motion_tokens: int = 16
    motion_state_dim: int = 8  # [u, v, openness, valid] x 2 hands
    num_registers: int = 2
    task_cond_dim: int = 1024
    dino_dim: int = 1024
    num_dino_layers: int = 3
    adapter_queries: int = 64
    adapter_depth: int = 4
    future_queries: int = 300
    future_depth: int = 4
    future_heads: int = 4
    num_embodiments: int = 2  # 0 robot, 1 human
    use_motion: bool = True
    mask_mode: str = "factorized"  # "factorized" | "full"
    # stage 2 (in-context post-training): C = prompt tokens of a demonstration video; far = long-horizon motion queries
    use_context: bool = False
    context_tokens: int = 40  # 8 frames x (CLS + 2x2 pooled patches)
    context_dim: int = 1024
    far_queries: int = 0  # 0 disables; 8 queries -> far_steps x motion_dim
    far_steps: int = 16
    # stage 2 (task-prior correction): a small transformer reads the robot task prior (LiLa's vector, here TPT-R),
    # a human transition token (TPT-H) and human frame tokens, and outputs the task vector the policy sees
    prior_adapter: bool = False
    prior_depth: int = 4
    prior_heads: int = 16
    prior_frames: int = 40  # human frame tokens per video (0: transition token only)
    # design v4 (E0): contact context = per arm, where its next gripper event happens (u, v, log depth, close/open,
    # valid), read by the W and A experts through gated cross-attention after every block
    contact_context: bool = False
    cc_freqs: int = 16
    cc_version: int = 1  # 2: per arm the next two events, with gripper orientation and progress (4 tokens)
    # 3: one token per (arm, field) [where, how, next, stage], appended to the W tokens (joint attention, no learned
    #    gate); a withheld field is a masked key (truly absent). Semantic gating selects the fields at test time.


class Expert(nn.Module):
    """Per-group weights of one DiT layer (same layout as the official DiTBlock)."""

    def __init__(self, hidden: int, mlp_ratio: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(hidden, 3 * hidden)
        self.out = nn.Linear(hidden, hidden)
        self.norm2 = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        width = int(hidden * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(hidden, width), nn.GELU(), nn.Linear(width, hidden))
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 6 * hidden))
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)


def _modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class MoTBlock(nn.Module):
    def __init__(self, cfg: FMoTConfig, groups: tuple[str, ...]):
        super().__init__()
        self.heads = cfg.heads
        self.experts = nn.ModuleDict({g: Expert(cfg.hidden, cfg.mlp_ratio.get(g, 4.0)) for g in groups})

    def forward(self, xs: dict, cond: torch.Tensor, attn_mask: torch.Tensor | None) -> dict:
        mods, qkvs = {}, []
        for g, x in xs.items():
            e = self.experts[g]
            mods[g] = e.adaLN_modulation(cond[g] if isinstance(cond, dict) else cond).chunk(6, dim=1)
            qkvs.append(e.qkv(_modulate(e.norm1(x), mods[g][0], mods[g][1])))
        qkv = torch.cat(qkvs, dim=1)
        b, n, _ = qkv.shape
        q, k, v = qkv.view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn = attn.transpose(1, 2).reshape(b, n, -1)
        out, start = {}, 0
        for g, x in xs.items():
            e, m = self.experts[g], mods[g]
            a = attn[:, start:start + x.shape[1]]
            start += x.shape[1]
            x = x + m[2].unsqueeze(1) * e.out(a)
            x = x + m[5].unsqueeze(1) * e.mlp(_modulate(e.norm2(x), m[3], m[4]))
            out[g] = x
        return out


class PriorAdapter(nn.Module):
    """Task-prior correction (stage 2). Tokens: one query, the robot prior TPT-R, the human transition token TPT-H and
    the human frame tokens, each with its own input projection and type embedding; missing inputs are padding.
    Output in the robot prior's own space (DINOv3 CLS difference), from the query token through two heads:
      robot prior present:  TPT-R + delta   (correction head, zero-initialized: the stage-1 policy is unchanged at init)
      robot prior absent:   y               (inference head: the task vector inferred from the human video alone;
                                             pretrained offline by scripts/pretrain_prior_adapter.py)
      neither:              the null-task token, as in LiLa
    """

    def __init__(self, dim, depth, heads, frames):
        super().__init__()
        self.frames = frames
        self.query = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.in_robot = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.in_human = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.type_emb = nn.Parameter(torch.randn(1, 3, dim) * 0.02)  # robot prior, human transition, human frames
        if frames:
            self.in_frames = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
            self.frame_pos = nn.Parameter(torch.randn(1, frames, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.0, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.infer = nn.Linear(dim, dim)
        self.delta = nn.Linear(dim, dim)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, robot, has_robot, human_tpt, human_frames, has_human):
        b, dev = robot.shape[0], robot.device
        has_robot = torch.ones(b, dtype=torch.bool, device=dev) if has_robot is None else has_robot
        has_human = torch.zeros(b, dtype=torch.bool, device=dev) if has_human is None else has_human
        robot_in = robot * has_robot[:, None]
        human_tpt = torch.zeros_like(robot) if human_tpt is None else human_tpt * has_human[:, None]
        toks = [self.query.expand(b, -1, -1), self.in_robot(robot_in)[:, None] + self.type_emb[:, 0:1],
                self.in_human(human_tpt)[:, None] + self.type_emb[:, 1:2]]
        pad = [torch.zeros(b, 1, dtype=torch.bool, device=dev), ~has_robot[:, None], ~has_human[:, None]]
        if self.frames:
            fr = torch.zeros(b, self.frames, robot.shape[1], device=dev) if human_frames is None else human_frames
            toks.append(self.in_frames(fr * has_human[:, None, None]) + self.frame_pos + self.type_emb[:, 2:3])
            pad.append((~has_human)[:, None].expand(-1, self.frames))
        x = self.encoder(torch.cat(toks, 1), src_key_padding_mask=torch.cat(pad, 1))
        q = self.norm(x[:, 0])
        y = self.infer(q)
        vec = torch.where(has_robot[:, None], robot + self.delta(q), y)
        return vec, ~has_robot & ~has_human, y


class ContactContextEncoder(nn.Module):
    """Two tokens (left, right arm): Fourier features of (u, v, log depth) + event type, or a learned "no anchor"
    token when the arm has no upcoming gripper event (or the anchor is withheld)."""

    def __init__(self, hidden, freqs, version=1):
        super().__init__()
        self.version = version
        n_tok, extra = (2, 0) if version == 1 else (4, 6 + 2)  # v2: + rot6d + progress, (arm, slot) tokens
        self.register_buffer("freq", 2.0 ** torch.arange(freqs) * math.pi, persistent=False)
        self.mlp = nn.Sequential(nn.Linear(3 + 6 * freqs + 2 + extra, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.arm = nn.Parameter(torch.randn(1, n_tok, hidden) * 0.02)  # one embedding per token position
        self.none = nn.Parameter(torch.randn(1, n_tok, hidden) * 0.02)

    def forward(self, pos, typ, valid, rot=None, prog=None):
        b = pos.shape[0]
        pos, typ, valid = pos.reshape(b, -1, 3), typ.reshape(b, -1), valid.reshape(b, -1)
        x = pos.float()[..., None] * self.freq  # (B, T, 3, F)
        parts = [pos.float(), x.sin().flatten(2), x.cos().flatten(2), F.one_hot(typ.long(), 2).float()]
        if self.version == 2:
            prog = prog.float()[:, :, None].expand(-1, -1, 2, -1)  # per arm (B, 2, 2) -> both slots of that arm
            parts += [rot.reshape(b, -1, 6).float(), prog.reshape(b, -1, 2)]
        tok = self.mlp(torch.cat(parts, -1))
        return torch.where(valid[..., None], tok, self.none.expand_as(tok)) + self.arm


class ContactFieldEncoder(nn.Module):
    """Contact context v3: 8 tokens (left, right) x (where, how, next, stage), each from its own small MLP, plus field
    and arm embeddings. Returns the tokens and their key mask (field given and defined: where / how need a next event,
    next needs the event after it, stage is always defined)."""

    def __init__(self, hidden, freqs):
        super().__init__()
        self.register_buffer("freq", 2.0 ** torch.arange(freqs) * math.pi, persistent=False)
        fpos = 3 + 6 * freqs
        mlp = lambda d: nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, hidden))  # noqa: E731
        self.where, self.how, self.next, self.stage = mlp(fpos + 2), mlp(6 + 2), mlp(fpos + 2 + 6), mlp(2)
        self.field = nn.Parameter(torch.randn(1, 1, 4, hidden) * 0.02)
        self.arm = nn.Parameter(torch.randn(1, 2, 1, hidden) * 0.02)

    def _fourier(self, p):
        x = p.float()[..., None] * self.freq
        return torch.cat([p.float(), x.sin().flatten(-2), x.cos().flatten(-2)], -1)

    def forward(self, pos, typ, valid, rot, prog, on):
        """pos (B, 2, 2, 3), typ (B, 2, 2), valid (B, 2, 2), rot (B, 2, 2, 6), prog (B, 2, 2), on (B, 2, 4)."""
        oh = F.one_hot(typ.long(), 2).float()
        tok = torch.stack([
            self.where(torch.cat([self._fourier(pos[:, :, 0]), oh[:, :, 0]], -1)),
            self.how(torch.cat([rot[:, :, 0].float(), oh[:, :, 0]], -1)),
            self.next(torch.cat([self._fourier(pos[:, :, 1]), oh[:, :, 1], rot[:, :, 1].float()], -1)),
            self.stage(prog.float()),
        ], 2) + self.field + self.arm  # (B, 2, 4, H)
        defined = torch.stack([valid[:, :, 0], valid[:, :, 0], valid[:, :, 1], torch.ones_like(valid[:, :, 0])], 2)
        b = tok.shape[0]
        return tok.reshape(b, 8, -1), (on & defined).reshape(b, 8)


class GatedContextAttention(nn.Module):
    """x + tanh(alpha) * g * CrossAttn(LN(x), context); alpha starts at 0 (the block's output is unchanged at init),
    g in (0, 1) is the per-sample task gate."""

    def __init__(self, hidden, heads):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.attn = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x, ctx, g):
        a, _ = self.attn(self.norm(x), ctx, ctx, need_weights=False)
        return x + torch.tanh(self.alpha) * g[:, None, None] * a


class FMoT(nn.Module):
    def __init__(self, cfg: FMoTConfig):
        super().__init__()
        self.cfg = cfg
        lila = vla_module()
        h = cfg.hidden
        self.groups = (("W", "M", "A") if cfg.use_motion else ("W", "A")) + (("C",) if cfg.use_context else ())

        self.time_mlp = nn.Sequential(lila.SinusoidalPosEmb(h), nn.Linear(h, 2 * h), nn.SiLU(), nn.Linear(2 * h, h))
        self.embodiment_emb = nn.Embedding(cfg.num_embodiments, h)
        nn.init.zeros_(self.embodiment_emb.weight)  # starts identical to LiLa's t-only conditioning

        # --- W group (official names) ---
        self.register_tokens = nn.Parameter(torch.randn(1, cfg.num_registers, h) * 0.02)
        self.task_cond_proj = nn.Sequential(nn.LayerNorm(cfg.task_cond_dim), nn.Linear(cfg.task_cond_dim, h),
                                            nn.GELU(), nn.Linear(h, h))
        self.type_emb_task_cond = nn.Parameter(torch.randn(1, 1, h) * 0.02)
        self.null_task_token = nn.Parameter(torch.zeros(1, 1, h))
        self.concat_fusion = lila.MultiLayerConcatFusion(cfg.dino_dim, cfg.num_dino_layers, cfg.dino_dim)
        self.dino_adapters = nn.ModuleList([lila.VisualFeatureAdapter(
            cfg.dino_dim, h, num_queries=cfg.adapter_queries, num_heads=cfg.heads,
            num_layers=cfg.adapter_depth, dropout=0.0)])
        self.type_emb_dino_layers = nn.ParameterList([nn.Parameter(torch.randn(1, 1, h) * 0.02)])
        self.future_feat_decoder = lila.FutureFeatureDecoder(
            cfg.future_queries, h, cfg.dino_dim, num_heads=cfg.future_heads, num_layers=cfg.future_depth)

        # --- A group (official names) ---
        self.action_proj = nn.Linear(cfg.action_dim, h)
        self.proprio_proj = nn.Linear(cfg.proprio_dim, h)
        self.register_buffer("action_pos_emb", lila.get_1d_sincos_pos_embed(h, cfg.action_len))
        self.register_buffer("proprio_pos_emb", lila.get_1d_sincos_pos_embed(h, 1))
        self.type_emb_action = nn.Parameter(torch.randn(1, 1, h) * 0.02)
        self.type_emb_proprio = nn.Parameter(torch.randn(1, 1, h) * 0.02)
        self.output_proj = nn.Linear(h, cfg.action_dim)

        # --- M group (new) ---
        if cfg.use_motion:
            steps_per_token = cfg.motion_steps // cfg.motion_tokens
            self.motion_in = nn.Linear(cfg.motion_dim * steps_per_token, h)
            self.motion_out = nn.Linear(h, cfg.motion_dim * steps_per_token)
            self.motion_state_in = nn.Linear(cfg.motion_state_dim, h)
            self.register_buffer("motion_pos_emb", lila.get_1d_sincos_pos_embed(h, cfg.motion_tokens))
            self.type_emb_motion = nn.Parameter(torch.randn(1, 1, h) * 0.02)
            self.type_emb_motion_state = nn.Parameter(torch.randn(1, 1, h) * 0.02)
            if cfg.far_queries:  # long-horizon motion (in-context future prediction): extra M-group query tokens
                self.far_query = nn.Parameter(torch.randn(1, cfg.far_queries, h) * 0.02)
                self.far_out = nn.Linear(h, cfg.far_steps * cfg.motion_dim // cfg.far_queries)

        # --- C group (stage 2): prompt tokens, read by W/M/A, attending only among themselves ---
        if cfg.use_context:
            self.context_in = nn.Linear(cfg.context_dim, h)
            self.register_buffer("context_pos_emb", lila.get_1d_sincos_pos_embed(h, cfg.context_tokens))
            self.type_emb_context = nn.Parameter(torch.randn(1, 1, h) * 0.02)

        if cfg.prior_adapter:
            self.prior = PriorAdapter(cfg.task_cond_dim, cfg.prior_depth, cfg.prior_heads, cfg.prior_frames)
        if cfg.contact_context and cfg.cc_version == 3:
            self.cc_fields = ContactFieldEncoder(h, cfg.cc_freqs)
        elif cfg.contact_context:
            self.cc_encoder = ContactContextEncoder(h, cfg.cc_freqs, cfg.cc_version)
            self.cc_task_gate = nn.Linear(h, 1)  # per-sample gate from the task token: which tasks read contact context
            nn.init.zeros_(self.cc_task_gate.weight)
            nn.init.constant_(self.cc_task_gate.bias, 2.0)
            self.cc_xattn = nn.ModuleList([nn.ModuleDict({g: GatedContextAttention(h, cfg.heads) for g in ("W", "A")})
                                           for _ in range(cfg.depth)])

        self.blocks = nn.ModuleList([MoTBlock(cfg, self.groups) for _ in range(cfg.depth)])
        self.final_norm = nn.LayerNorm(h, elementwise_affine=False, eps=1e-6)

    # ------------------------------------------------------------------ tokens
    def _world_tokens(self, dino_features_list, task_cond, task_null):
        b = task_cond.shape[0]
        task = self.task_cond_proj(task_cond).unsqueeze(1)
        if task_null is not None:
            task = torch.where(task_null[:, None, None], self.null_task_token.expand(b, -1, -1), task)
        visual = self.dino_adapters[0](self.concat_fusion(dino_features_list)) + self.type_emb_dino_layers[0]
        return torch.cat([self.register_tokens.expand(b, -1, -1), task + self.type_emb_task_cond, visual], 1)

    def _motion_tokens(self, noisy_motion, motion_state):
        b = noisy_motion.shape[0]
        m = self.motion_in(noisy_motion.reshape(b, self.cfg.motion_tokens, -1))
        m = m + self.motion_pos_emb + self.type_emb_motion
        s = self.motion_state_in(motion_state).unsqueeze(1) + self.type_emb_motion_state
        parts = [s, m] + ([self.far_query.expand(b, -1, -1)] if self.cfg.far_queries else [])
        return torch.cat(parts, 1)

    def _actuation_tokens(self, noisy_actions, proprio):
        p = self.proprio_proj(proprio.unsqueeze(1)) + self.proprio_pos_emb + self.type_emb_proprio
        a = self.action_proj(noisy_actions) + self.action_pos_emb[:, :noisy_actions.shape[1]] + self.type_emb_action
        return torch.cat([p, a], 1)

    def _attn_mask(self, sizes: dict, has_actuation, device, hide_motion=None, has_context=None, has_motion=None,
                   w_key_ok=None):
        if (self.cfg.mask_mode == "full" and has_actuation is None and hide_motion is None and "C" not in sizes
                and has_motion is None and w_key_ok is None):
            return None
        names = list(sizes)
        idx = torch.cat([torch.full((sizes[g],), i, device=device) for i, g in enumerate(names)])
        allowed = torch.ones(len(idx), len(idx), dtype=torch.bool, device=device)
        if self.cfg.mask_mode == "factorized" and "A" in sizes:
            a = names.index("A")
            allowed &= ~((idx[:, None] != a) & (idx[None, :] == a))
        allowed = allowed[None, None]
        if has_actuation is not None and "A" in sizes:
            key_ok = (idx[None, :] != names.index("A")) | has_actuation[:, None]
            allowed = allowed & key_ok[:, None, None, :]
        if w_key_ok is not None:  # per-sample key mask over the W tokens (v3 contact fields: withheld = absent)
            full_ok = torch.ones(w_key_ok.shape[0], len(idx), dtype=torch.bool, device=device)
            w0 = sum(sizes[g] for g in names[:names.index("W")])
            full_ok[:, w0:w0 + sizes["W"]] = w_key_ok
            allowed = allowed & full_ok[:, None, None, :]
        if has_motion is not None and "M" in sizes:  # world-only human samples: nobody reads their (unsupervised) motion
            key_ok = (idx[None, :] != names.index("M")) | has_motion[:, None]
            allowed = allowed & key_ok[:, None, None, :]
        if hide_motion is not None and "A" in sizes and "M" in sizes:
            # motion masking (training only): for these samples the actuation queries cannot read the motion keys
            a, m = names.index("A"), names.index("M")
            blocked = (idx[:, None] == a) & (idx[None, :] == m)
            allowed = allowed & ~(hide_motion[:, None, None, None] & blocked[None, None])
        if "C" in sizes:
            c = names.index("C")
            is_c_q, is_c_k = idx[:, None] == c, idx[None, :] == c
            allowed = allowed & ~(is_c_q & ~is_c_k)[None, None]  # prompt tokens only attend to each other
            if has_context is not None:  # samples without a prompt: nobody else can read the C keys
                allowed = allowed & ~((~is_c_q & is_c_k)[None, None] & ~has_context[:, None, None, None])
        return allowed

    # ----------------------------------------------------------------- forward
    def forward(self, t, dino_features_list, task_cond, *, embodiment, noisy_motion=None, motion_state=None,
                noisy_actions=None, proprio=None, has_actuation=None, task_null=None,
                return_future=False, t_motion=None, hide_motion=None, context=None, has_context=None,
                has_robot_prior=None, human_tpt=None, human_frames=None, has_human=None, has_motion=None,
                cc_pos=None, cc_type=None, cc_valid=None, cc_rot=None, cc_prog=None, cc_on=None):
        """t is the flow time of the actuation stream (and conditions W, as in LiLa). t_motion, if given, is
        the motion stream's own flow time (decoupled schedules: plan-then-act training and sampling)."""
        prior_pred = None
        if self.cfg.prior_adapter:  # the task vector the policy sees: robot prior corrected by / inferred from human video
            task_cond, null, prior_pred = self.prior(task_cond.float(), has_robot_prior, human_tpt, human_frames, has_human)
            task_null = null if task_null is None else (task_null | null)
        emb = self.embodiment_emb(embodiment)
        cond = self.time_mlp(t) + emb
        if t_motion is not None:
            cond = {"W": cond, "A": cond, "M": self.time_mlp(t_motion) + emb}
        xs = {"W": self._world_tokens(dino_features_list, task_cond, task_null)}
        if self.cfg.use_motion:
            xs["M"] = self._motion_tokens(noisy_motion, motion_state)
        if noisy_actions is not None:
            xs["A"] = self._actuation_tokens(noisy_actions, proprio)
        if self.cfg.use_context:
            if context is None:  # no prompt anywhere in the batch: zero tokens, hidden from everyone
                context = torch.zeros(emb.shape[0], self.cfg.context_tokens, self.cfg.context_dim, device=emb.device)
                has_context = torch.zeros(emb.shape[0], dtype=torch.bool, device=emb.device)
            xs["C"] = self.context_in(context.float()) + self.context_pos_emb + self.type_emb_context
            if isinstance(cond, dict):
                cond["C"] = cond["W"]
        n_w = xs["W"].shape[1]  # world tokens proper (the future-feature decoder reads only these)
        w_key_ok = None
        if self.cfg.contact_context and self.cfg.cc_version == 3:
            b, d = emb.shape[0], emb.device
            if cc_pos is None:  # no contact context: every field token is absent
                cc_pos, cc_rot = torch.zeros(b, 2, 2, 3, device=d), torch.zeros(b, 2, 2, 6, device=d)
                cc_type, cc_valid = torch.zeros(b, 2, 2, dtype=torch.long, device=d), torch.zeros(b, 2, 2, dtype=torch.bool, device=d)
                cc_prog, cc_on = torch.zeros(b, 2, 2, device=d), torch.zeros(b, 2, 4, dtype=torch.bool, device=d)
            k_tok, k_ok = self.cc_fields(cc_pos, cc_type, cc_valid, cc_rot, cc_prog, cc_on)
            xs["W"] = torch.cat([xs["W"], k_tok.to(xs["W"].dtype)], 1)
            w_key_ok = torch.cat([torch.ones(b, n_w, dtype=torch.bool, device=d), k_ok], 1)
        mask = self._attn_mask({g: x.shape[1] for g, x in xs.items()}, has_actuation, emb.device, hide_motion, has_context,
                               has_motion, w_key_ok)
        cc = None
        if self.cfg.contact_context and self.cfg.cc_version != 3:
            if cc_pos is None:  # no contact context given: every arm gets the "no anchor" token
                b, d, sh = emb.shape[0], emb.device, ((2,) if self.cfg.cc_version == 1 else (2, 2))
                cc_pos, cc_type = torch.zeros(b, *sh, 3, device=d), torch.zeros(b, *sh, dtype=torch.long, device=d)
                cc_valid = torch.zeros(b, *sh, dtype=torch.bool, device=d)
                cc_rot, cc_prog = torch.zeros(b, *sh, 6, device=d), torch.zeros(b, 2, 2, device=d)
            cc = self.cc_encoder(cc_pos, cc_type, cc_valid, cc_rot, cc_prog)
            cc_gate = torch.sigmoid(self.cc_task_gate(xs["W"][:, self.cfg.num_registers])).squeeze(-1)  # task token
            self._last_cc_gate = cc_gate.detach()
        for i, block in enumerate(self.blocks):
            xs = block(xs, cond, mask)
            if cc is not None:
                for g in ("W", "A"):
                    if g in xs:
                        xs[g] = self.cc_xattn[i][g](xs[g], cc, cc_gate)
        out = {"world_tokens": self.final_norm(xs["W"][:, :n_w])}
        if prior_pred is not None:
            out["prior_pred"] = prior_pred
        if return_future:  # inside forward so DDP tracks the decoder's gradients
            out["future_pred"] = self.future_feat_decoder(out["world_tokens"])
        if "M" in xs:
            m = self.final_norm(xs["M"][:, 1:1 + self.cfg.motion_tokens])
            out["motion_v"] = self.motion_out(m).reshape(m.shape[0], self.cfg.motion_steps, self.cfg.motion_dim)
            if self.cfg.far_queries:
                f = self.final_norm(xs["M"][:, 1 + self.cfg.motion_tokens:])
                out["far_motion"] = self.far_out(f).reshape(f.shape[0], self.cfg.far_steps, self.cfg.motion_dim)
        if "A" in xs:
            out["action_v"] = self.output_proj(self.final_norm(xs["A"][:, 1:]))
        return out

    @torch.no_grad()
    def sample(self, dino_features_list, task_cond, proprio, motion_state, embodiment, steps: int = 10,
               schedule: str = "joint", context=None, has_context=None, task_null=None, prior=None):
        """Integrate motion and actuation from noise (Euler, t: 0 -> 1).

        joint     both streams share t (the original sampler)
        plan_act  first integrate motion with the actuation stream absent (as in plan-mode / human training),
                  then integrate actuation conditioned on the finished motion (t_motion = 1, act-mode training)
        prior     stage-2 task-prior inputs (has_robot_prior, human_tpt, human_frames, has_human), if the model has them
        """
        b, dev = task_cond.shape[0], task_cond.device
        actions = torch.randn(b, self.cfg.action_len, self.cfg.action_dim, device=dev)
        motion = torch.randn(b, self.cfg.motion_steps, self.cfg.motion_dim, device=dev) if self.cfg.use_motion else None
        if schedule == "plan_act" and motion is not None:
            for i in range(steps):
                t = torch.full((b,), i / steps, device=dev)
                out = self(t, dino_features_list, task_cond, embodiment=embodiment, noisy_motion=motion,
                           motion_state=motion_state, t_motion=t, context=context, has_context=has_context, task_null=task_null, **(prior or {}))
                motion = motion + out["motion_v"] / steps
            one = torch.ones(b, device=dev)
            for i in range(steps):
                t = torch.full((b,), i / steps, device=dev)
                out = self(t, dino_features_list, task_cond, embodiment=embodiment, noisy_motion=motion,
                           motion_state=motion_state, noisy_actions=actions, proprio=proprio, t_motion=one, context=context, has_context=has_context,
                           task_null=task_null, **(prior or {}))
                actions = actions + out["action_v"] / steps
            return actions, motion
        for i in range(steps):
            t = torch.full((b,), i / steps, device=dev)
            out = self(t, dino_features_list, task_cond, embodiment=embodiment, noisy_motion=motion,
                       motion_state=motion_state, noisy_actions=actions, proprio=proprio, context=context,
                       has_context=has_context, task_null=task_null, **(prior or {}))
            actions = actions + out["action_v"] / steps
            if motion is not None:
                motion = motion + out["motion_v"] / steps
        return actions, motion


# ---------------------------------------------------------------------- init
_BLOCK_MAP = {
    "attn1.in_proj_weight": "qkv.weight", "attn1.in_proj_bias": "qkv.bias",
    "attn1.out_proj.weight": "out.weight", "attn1.out_proj.bias": "out.bias",
    "mlp.0.weight": "mlp.0.weight", "mlp.0.bias": "mlp.0.bias",
    "mlp.2.weight": "mlp.2.weight", "mlp.2.bias": "mlp.2.bias",
    "adaLN_modulation.1.weight": "adaLN_modulation.1.weight", "adaLN_modulation.1.bias": "adaLN_modulation.1.bias",
}


def load_lila_checkpoint(model: FMoT, path: str, init_experts=("W", "A", "M")) -> dict:
    """Initialize from an official LiLa-WAM checkpoint.

    Shared modules load by name; every DiT block is copied into each expert in
    `init_experts` that exists and has the official MLP width. Returns a report.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    src = ckpt.get("model_state_dict", ckpt)
    dst = model.state_dict()
    loaded, used = {}, set()
    for k, v in src.items():
        if k.startswith("blocks."):
            _, i, rest = k.split(".", 2)
            for g in init_experts:
                nk = f"blocks.{i}.experts.{g}.{_BLOCK_MAP[rest]}"
                if nk in dst and dst[nk].shape == v.shape:
                    loaded[nk] = v
                    used.add(k)
        elif k in dst and dst[k].shape == v.shape:
            loaded[k] = v
            used.add(k)
    missing = sorted(set(dst) - set(loaded))
    model.load_state_dict(loaded, strict=False)
    return {"loaded": len(loaded), "unused_source": sorted(set(src) - used), "not_initialized": missing,
            "epoch": ckpt.get("epoch")}
