"""FMoT drop-in for the official LiLa-WAM RoboTwin bridge.

The official `eval_vla_bridge.py` does `from robotwin_infer import RobotWinInference`
from `--vla_root`; pointing it at this directory evaluates an FMoT checkpoint with
the identical protocol: same preprocessing, 10 Euler steps, B-spline smoothing,
first 16 of 32 actions executed, qpos actions.

config_path is the FMoT training config (config.json in the run directory).
"""

from __future__ import annotations

import json
import os
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lila_fmot import motion  # noqa: E402
from lila_fmot.data import IMAGE_H, IMAGE_W, normalize_image  # noqa: E402
from lila_fmot.model import FMoT, FMoTConfig  # noqa: E402
from lila_fmot.paths import expand  # noqa: E402
from lila_fmot.sources.robotwin import TCP_OFFSET_M  # noqa: E402
from lila_fmot.packed import CC_CLOSED, anchor_point, quat_wxyz_to_rot6d  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_fmot import Normalizer, dino_features, load_dino  # noqa: E402

NUM_INFERENCE_STEPS = 10
EXECUTION_HORIZON = 16
SCHEDULE = os.environ.get("FMOT_SCHEDULE", "joint")  # joint | plan_act (FMoT.sample)
# stage-2 prompt at evaluation: on = the task's fixed HumanGen video (chosen in encode_humangen_prompts.py),
# off = no prompt, mismatch = the fixed video of the next task in sorted order (prompt-usage check)
EVAL_PROMPT = os.environ.get("FMOT_EVAL_PROMPT", "on")
# stage-2 task-prior adapter at evaluation: which task inputs the policy gets. robot = the robot prior (TPT-R) only,
# human = the task's fixed HumanGen video only (TPT-H + frame tokens), both, none (null task token)
PRIOR_MODE = os.environ.get("FMOT_PRIOR", "robot")
assert PRIOR_MODE in ("robot", "human", "both", "none"), PRIOR_MODE
# design v4 (E0) contact context at evaluation: oracle = the seed's expert gripper events (eval_root/run_bridge.py
# FMOT_RECORD_CC), noisy = the same with a fixed random offset of FMOT_CC_NOISE_PX pixels (std, per anchor) on (u, v)
# (v3: and on log z with the same std, an isotropic 3D error as the training jitter), none = no anchors. Each arm walks
# through its recorded events as its own gripper opens / closes (as in training).
# mismatch check of the task conditioning: the robot task vector and the HumanGen video come from the task this many
# places later in sorted order (e.g. place_a2b_left -> place_a2b_right); 0 = the real task
TASK_SHIFT = int(os.environ.get("FMOT_TASK_SHIFT", "0"))
# execution horizon: fixed = the first EXECUTION_HORIZON actions of every chunk (LiLa's default); pace = PACE
# (arXiv 2606.00537): cut each chunk at its earliest prominent low-speed valley (per-task threshold from the training
# demonstrations, scripts/analysis/pace_calibrate.py), at most FMOT_PACE_HMAX actions (default 16 = the fixed horizon:
# PACE only shortens). The speed is taken on the raw predicted chunk, the signal the thresholds were calibrated on (raw
# demonstrated actions); the executed actions are the B-spline-smoothed chunk as usual.
EXEC = os.environ.get("FMOT_EXEC", "fixed")
PACE_THRESH = os.environ.get("FMOT_PACE_THRESH")
PACE_HMAX = int(os.environ.get("FMOT_PACE_HMAX", "16"))
assert EXEC in ("fixed", "pace"), EXEC
CC_MODE = os.environ.get("FMOT_CC_MODE", "oracle")
CC_ANCHORS = os.environ.get("FMOT_CC_ANCHORS")
CC_NOISE_PX = float(os.environ.get("FMOT_CC_NOISE_PX", "0"))
# orientation error (v2 / v3 "how"): each recorded event's gripper orientation is rotated by exactly this many degrees
# about a random axis (fixed per seed), as a stand-in for an orientation estimated from a human hand; positions untouched
CC_ROT_NOISE_DEG = float(os.environ.get("FMOT_CC_ROT_NOISE_DEG", "0"))
assert CC_MODE in ("oracle", "noisy", "none"), CC_MODE
# v3 field selection: FMOT_CC_FIELDS = fields given to both arms (default all); FMOT_CC_GATE = semantic gate file
#   {"labels": {task: {"C": phase label of its close events, "O": of its open events}},
#    "fields": {label: [field, ...], "_none": [...] (event type without a label), "_done": [...] (after the last event)}}
# where each arm gets the fields of the label of its next recorded event (its current phase; scripts/analysis/
# cc_phase_labels.py). A seed without an expert recording gets no fields (as the all-withheld training case).
CC_FIELDS_ON = os.environ.get("FMOT_CC_FIELDS", "where,how,next,stage")
CC_GATE = os.environ.get("FMOT_CC_GATE")
# anchor advance: flip = on every gripper flip (v1 / v2 evaluations); near = a close counts only within CC_RADIUS m of
# the anchor (a missed grasp and its release do not advance); robust (default for v3) = near, and also: a flip undone
# within CC_DEBOUNCE steps cancels both (gripper flicker; demonstration events are >= 33 frames apart, so training
# labels are unaffected), and after an uncounted close, a release within CC_RADIUS of the release anchor counts both
# (the grasp landed off the anchor but the object is where it should be). Every flip is logged with its distance.
CC_ADVANCE = os.environ.get("FMOT_CC_ADVANCE")
CC_RADIUS = float(os.environ.get("FMOT_CC_RADIUS", "0.08"))
CC_DEBOUNCE = int(os.environ.get("FMOT_CC_DEBOUNCE", "8"))
CC_DEBUG = int(os.environ.get("FMOT_CC_DEBUG", "0"))  # print the observed gripper values every CC_DEBUG steps


def _official_infer_module():
    """The official robotwin_infer.py, loaded under another name (ours shadows it)."""
    import importlib.util
    from lila_fmot.official import LILA_SRC
    if str(LILA_SRC) not in sys.path:
        sys.path.append(str(LILA_SRC))
    spec = importlib.util.spec_from_file_location("lila_official_robotwin_infer", LILA_SRC / "robotwin_infer.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RobotWinInference:
    def __init__(self, config_path, checkpoint_path, norm_stats_path=None, device="cuda",
                 dtype=torch.bfloat16, task_name=None):
        self.cfg = expand(json.load(open(config_path)))
        self.device, self.dtype = device, dtype
        self.model = FMoT(FMoTConfig(**self.cfg["model"]))
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["model_state_dict"]
        self.model.load_state_dict(state, strict=True)
        self.model.to(device).eval()
        self.dino = load_dino(self.cfg["dino_checkpoint"], device, dtype)
        self.n_reg = self.dino.config.num_register_tokens
        self.norm = Normalizer(norm_stats_path or self.cfg["norm_stats"], device)
        self.task_cond_dir = self.cfg["data"]["robot"]["task_cond_dir"]
        self.task_cond = None
        self.context = None
        self.prompts = None
        pfile = self.cfg["data"].get("prompts", {}).get("file")
        if self.cfg["model"].get("use_context") and pfile and EVAL_PROMPT != "off":
            z = np.load(pfile)
            self.prompts = {"features": z["features"], "eval": dict(zip(map(str, z["eval_task"]), map(int, z["eval_index"])))}
        self.prior_file, self.prior = None, None
        if self.cfg["model"].get("prior_adapter") and PRIOR_MODE in ("human", "both"):
            z = np.load(self.cfg["data"]["prior"]["file"])
            self.prior_file = {"tpt": z["tpt"], "features": z["features"],
                               "eval": dict(zip(map(str, z["eval_task"]), map(int, z["eval_index"])))}
        self.pace = None
        if EXEC == "pace":
            pc = json.load(open(PACE_THRESH))
            self.pace = {"thr": pc["threshold"], **pc["params"]}
            self.pace_h = []
            print(f"[exec] PACE, H_max {PACE_HMAX}, params {pc['params']}", flush=True)
        self.use_cc = bool(self.cfg["model"].get("contact_context"))
        self.cc_events, self.cc_noise, self.cc_seed, self.task_name = None, None, None, task_name
        self.cc_version = int(self.cfg["model"].get("cc_version", 1))
        self.cc_advance = CC_ADVANCE or ("robust" if self.cc_version == 3 else "flip")
        assert self.cc_advance in ("flip", "near", "robust"), self.cc_advance
        self._cc_reset_track()
        self.cc_gate = json.load(open(CC_GATE)) if (CC_GATE and self.use_cc) else None
        if self.use_cc and self.cc_version == 3:
            from lila_fmot.packed import CC_FIELDS
            given = [CC_FIELDS_ON.split(",") if CC_FIELDS_ON else []] + list((self.cc_gate or {}).get("fields", {}).values())
            assert all(f in CC_FIELDS for fs in given for f in fs), f"unknown contact field in {given}"
            if self.cc_gate is not None:
                assert {"_none", "_done"} <= set(self.cc_gate["fields"]), "gate file: fields for _none and _done"
        if self.use_cc:
            assert CC_MODE == "none" or CC_ANCHORS, "contact-context model: set FMOT_CC_ANCHORS (or FMOT_CC_MODE=none)"
            print(f"[cc] mode {CC_MODE}, anchors {CC_ANCHORS}, noise {CC_NOISE_PX} px, orientation noise {CC_ROT_NOISE_DEG} deg", flush=True)
        self.queue = deque()
        self._bspline = _official_infer_module().bspline_smooth
        if task_name is not None:
            self.set_task(task_name)

    def set_episode(self, seed, task_config):
        """Per-seed contact context (called by eval_root/run_bridge.py before each episode)."""
        if not self.use_cc:
            return
        self.cc_events, self.cc_noise, self.cc_seed = None, None, seed
        self._cc_reset_track()
        if CC_MODE != "none":
            rec = json.load(open(os.path.join(CC_ANCHORS, task_config, f"{self.task_name}.json")))
            self.cc_events = rec["seeds"].get(str(seed))
            if self.cc_events is None:
                print(f"[cc] no expert anchors for seed {seed}: running without anchors", flush=True)
                return
            if self.cc_version >= 2:
                assert all(len(e) == 8 for ev in self.cc_events.values() for e in ev), \
                    f"v{self.cc_version} needs anchors with the gripper orientation (u, v, log z, closes, qwxyz): {CC_ANCHORS}"
            if CC_ROT_NOISE_DEG:
                g = np.random.default_rng(int(seed) + 7919)
                ev2 = {}
                for side, ev in self.cc_events.items():
                    ev2[side] = []
                    for e in ev:
                        axis = g.normal(size=3)
                        noise = Rotation.from_rotvec(axis / np.linalg.norm(axis) * np.deg2rad(CC_ROT_NOISE_DEG))
                        q = (noise * Rotation.from_quat([e[5], e[6], e[7], e[4]])).as_quat()  # scipy xyzw
                        ev2[side].append(list(e[:4]) + [q[3], q[0], q[1], q[2]])
                self.cc_events = ev2
            if CC_MODE == "noisy":
                fx = float(np.asarray(rec["intrinsic_cv"])[0][0])  # head camera at 320 x 240 (the model's resolution)
                g = np.random.default_rng(int(seed))
                dims = 3 if self.cc_version == 3 else 2
                self.cc_noise = {side: g.normal(0.0, CC_NOISE_PX / fx, (len(ev), dims)) for side, ev in self.cc_events.items()}

    def _cc_reset_track(self):
        """Per-episode anchor tracking state: per arm the index of its next recorded event, the last gripper state, the
        open to skip (after an uncounted close), the state before the last flip (robust: undone if it flickers back)."""
        self.cc_k, self.cc_closed, self.cc_skip_open = [0, 0], None, [False, False]
        self.cc_t, self.cc_last = 0, [None, None]

    def _cc_on(self):
        """v3: which (arm, field) tokens are given."""
        from lila_fmot.packed import CC_FIELDS
        on = np.zeros((1, 2, len(CC_FIELDS)), bool)
        if CC_MODE == "none" or self.cc_events is None:
            return on
        for h, side in enumerate(("left", "right")):
            fields = CC_FIELDS_ON.split(",") if CC_FIELDS_ON else []
            if self.cc_gate is not None:
                ev, k = self.cc_events.get(side, []), self.cc_k[h]
                if k < len(ev):
                    label = self.cc_gate["labels"][self.task_name]["C" if int(ev[k][3]) else "O"]
                    fields = self.cc_gate["fields"][label or "_none"]
                else:
                    fields = self.cc_gate["fields"]["_done"]
            on[0, h] = [f in fields for f in CC_FIELDS]
        return on

    def _cc_inputs(self):
        if self.cc_version == 3:
            x = self._cc_inputs_v2()
            x["cc_on"] = torch.from_numpy(self._cc_on()).to(self.device)
            return x
        if self.cc_version == 2:
            return self._cc_inputs_v2()
        pos, typ, valid = np.zeros((1, 2, 3), np.float32), np.zeros((1, 2), np.int64), np.zeros((1, 2), bool)
        for h, side in enumerate(("left", "right")):
            ev = (self.cc_events or {}).get(side, [])
            k = self.cc_k[h]
            if CC_MODE != "none" and k < len(ev):
                pos[0, h], typ[0, h], valid[0, h] = ev[k][:3], int(ev[k][3]), True
                if self.cc_noise is not None:
                    pos[0, h, :2] += self.cc_noise[side][k]
        t = lambda a: torch.from_numpy(a).to(self.device)  # noqa: E731
        return {"cc_pos": t(pos), "cc_type": t(typ), "cc_valid": t(valid)}

    def _cc_inputs_v2(self):
        """v2: per arm the next two recorded events (position, closes, gripper orientation) and progress."""
        pos, typ, valid = np.zeros((1, 2, 2, 3), np.float32), np.zeros((1, 2, 2), np.int64), np.zeros((1, 2, 2), bool)
        rot, prog = np.zeros((1, 2, 2, 6), np.float32), np.zeros((1, 2, 2), np.float32)
        for h, side in enumerate(("left", "right")):
            ev = (self.cc_events or {}).get(side, [])
            k = self.cc_k[h]
            if CC_MODE == "none":
                continue
            prog[0, h] = [min(k, len(ev)) / max(len(ev), 1), len(ev) / 10.0]
            for slot in range(2):
                if k + slot < len(ev):
                    e = ev[k + slot]
                    pos[0, h, slot], typ[0, h, slot], valid[0, h, slot] = e[:3], int(e[3]), True
                    rot[0, h, slot] = quat_wxyz_to_rot6d(e[4:8])
                    if self.cc_noise is not None:
                        n = self.cc_noise[side][k + slot]
                        pos[0, h, slot, :len(n)] += n
        t = lambda a: torch.from_numpy(a).to(self.device)  # noqa: E731
        return {"cc_pos": t(pos), "cc_type": t(typ), "cc_valid": t(valid), "cc_rot": t(rot), "cc_prog": t(prog)}

    def _cc_track(self, obs):
        """Advance each arm's anchor when its gripper crosses the closed threshold (an event, as in training)."""
        e = obs["endpose"]
        closed = [float(e["left_gripper"]) < CC_CLOSED, float(e["right_gripper"]) < CC_CLOSED]
        self.cc_t += 1
        if CC_DEBUG and self.cc_t % CC_DEBUG == 0:
            print(f"[cc-debug] t {self.cc_t} gripper {float(e['left_gripper']):.3f} {float(e['right_gripper']):.3f} "
                  f"closed {closed} k {self.cc_k}", flush=True)
        if self.cc_closed is not None:
            tcp = self._tcp_cam(obs) if self.cc_advance != "flip" else None
            for h, side in enumerate(("left", "right")):
                if closed[h] == self.cc_closed[h]:
                    continue
                if self.cc_advance == "flip":
                    self.cc_k[h] += 1
                elif self.cc_advance == "robust":
                    self._cc_flip_robust(h, side, closed[h], tcp[h])
                elif closed[h]:  # a close counts only near the anchor it should realize
                    ev = (self.cc_events or {}).get(side, [])
                    k = self.cc_k[h]
                    ok = k < len(ev) and np.linalg.norm(tcp[h] - anchor_point(ev[k][:3])) < CC_RADIUS
                    self.cc_k[h] += int(ok)
                    self.cc_skip_open[h] = not ok
                elif self.cc_skip_open[h]:  # the release after a missed grasp
                    self.cc_skip_open[h] = False
                else:
                    self.cc_k[h] += 1
        self.cc_closed = closed

    def _cc_flip_robust(self, h, side, closing, tcp):
        """The robust advance rule for one gripper flip of arm h (see CC_ADVANCE)."""
        k0, last = self.cc_k[h], self.cc_last[h]
        if last is not None and self.cc_t - last[0] <= CC_DEBOUNCE:  # flicker: back to the state before the last flip
            self.cc_k[h], self.cc_skip_open[h], self.cc_last[h] = last[1], last[2], None
            print(f"[cc] seed {self.cc_seed} t {self.cc_t} {side} {'close' if closing else 'open'} flicker: "
                  f"k {k0} -> {self.cc_k[h]}", flush=True)
            return
        self.cc_last[h] = (self.cc_t, k0, self.cc_skip_open[h])
        ev = (self.cc_events or {}).get(side, [])
        dist = lambda j, closes: (float(np.linalg.norm(tcp - anchor_point(ev[j][:3])))  # noqa: E731
                                  if j < len(ev) and bool(ev[j][3]) == closes else float("inf"))
        if closing:  # counts only near the grasp anchor it should realize
            d = dist(k0, True)
            self.cc_k[h] += int(d < CC_RADIUS)
            self.cc_skip_open[h] = d >= CC_RADIUS
        elif self.cc_skip_open[h]:  # the release after an uncounted close: counts both if it is at the release anchor
            d = dist(k0 + 1, False)
            self.cc_k[h] += 2 * int(d < CC_RADIUS)
            self.cc_skip_open[h] = False
        else:
            d = dist(k0, False)
            self.cc_k[h] += 1
        print(f"[cc] seed {self.cc_seed} t {self.cc_t} {side} {'close' if closing else 'open'}: k {k0} -> {self.cc_k[h]}"
              f" of {len(ev)}, d {d:.3f}", flush=True)

    @staticmethod
    def _tcp_cam(obs):
        """TCP of both arms in the head-camera frame (as contact_cam in training), (2, 3)."""
        e, ext = obs["endpose"], np.asarray(obs["observation"]["head_camera"]["extrinsic_cv"], np.float64)
        out = []
        for side in ("left", "right"):
            pose = np.asarray(e[f"{side}_endpose"], np.float64)
            tcp = pose[:3] + Rotation.from_quat(pose[[4, 5, 6, 3]]).apply([TCP_OFFSET_M, 0.0, 0.0])
            out.append(ext[:3, :3] @ tcp + ext[:3, 3])
        return np.stack(out)

    def _pace_horizon(self, act):
        """PACE: earliest accepted low-speed valley across the two arms (joint commands), else PACE_HMAX."""
        from scipy.signal import find_peaks, savgol_filter
        p, delta, hs = self.pace, self.pace["thr"][self.task_name], []
        for sl in (slice(0, 6), slice(7, 13)):
            v = np.linalg.norm(np.diff(np.asarray(act[:, sl], np.float64), axis=0), axis=1)
            if len(v) >= p["window"]:
                v = savgol_filter(v, p["window"], p["order"])
            h = PACE_HMAX
            for r in find_peaks(-v, distance=p["d_min"])[0]:
                if r + 1 > PACE_HMAX:
                    break
                m = v[:r + 1].max()
                if min(m - v[0], m - v[r]) >= delta:
                    h = int(r + 1)
                    break
            hs.append(h)
        h = min(hs + [PACE_HMAX, len(act)])
        self.pace_h.append(h)
        return h

    def set_task(self, task_name):
        self.task_name = task_name
        cond_task = task_name  # the task the conditioning describes
        if TASK_SHIFT:
            tasks = sorted(d for d in os.listdir(self.task_cond_dir) if os.path.isdir(os.path.join(self.task_cond_dir, d)))
            cond_task = tasks[(tasks.index(task_name) + TASK_SHIFT) % len(tasks)]
            print(f"[mismatch] task {task_name} conditioned on {cond_task}", flush=True)
        vec = np.load(os.path.join(self.task_cond_dir, cond_task, "task_cond.npy")).astype(np.float32)
        self.task_cond = torch.from_numpy(vec).to(self.device)[None]
        self.context = None
        if self.prompts is not None:
            tasks = sorted(self.prompts["eval"])
            src = task_name if EVAL_PROMPT == "on" else tasks[(tasks.index(task_name) + 1) % len(tasks)]
            feat = self.prompts["features"][self.prompts["eval"][src]].astype(np.float32)
            self.context = torch.from_numpy(feat).to(self.device)[None]
            print(f"[prompt] {EVAL_PROMPT}: task {task_name} <- HumanGen video of {src}", flush=True)
        if self.cfg["model"].get("prior_adapter"):
            one = lambda v: torch.tensor([v], dtype=torch.bool, device=self.device)  # noqa: E731
            dim, n = self.task_cond.shape[1], self.cfg["model"].get("prior_frames", 40)
            tpt, frames = torch.zeros(1, dim, device=self.device), torch.zeros(1, n, dim, device=self.device)
            if self.prior_file is not None:
                v = self.prior_file["eval"][cond_task]
                tpt = torch.from_numpy(self.prior_file["tpt"][v].astype(np.float32)).to(self.device)[None]
                frames = torch.from_numpy(self.prior_file["features"][v].astype(np.float32)).to(self.device)[None]
            self.prior = {"has_robot_prior": one(PRIOR_MODE in ("robot", "both")), "human_tpt": tpt,
                          "human_frames": frames, "has_human": one(PRIOR_MODE in ("human", "both"))}
            print(f"[prior] {PRIOR_MODE}: task {task_name}" + (f" <- HumanGen video {v}" if self.prior_file else ""), flush=True)

    def reset(self):
        if self.pace and self.pace_h:
            print(f"[exec] PACE horizons last episode: mean {np.mean(self.pace_h):.1f}, n {len(self.pace_h)}", flush=True)
            self.pace_h = []
        self.queue.clear()

    @staticmethod
    def _state16(obs):
        e = obs["endpose"]
        return np.concatenate([np.asarray(e["left_endpose"], np.float32), [e["left_gripper"]],
                               np.asarray(e["right_endpose"], np.float32), [e["right_gripper"]]]).astype(np.float32)

    @staticmethod
    def _motion_state(obs):
        e, cam = obs["endpose"], obs["observation"]["head_camera"]
        ext = np.asarray(cam["extrinsic_cv"], np.float64)
        out = []
        for side in ("left", "right"):
            pose = np.asarray(e[f"{side}_endpose"], np.float64)
            tcp = pose[:3] + Rotation.from_quat(pose[[4, 5, 6, 3]]).apply([TCP_OFFSET_M, 0.0, 0.0])
            p = ext[:3, :3] @ tcp + ext[:3, 3]
            chunk, mask = motion.encode_motion(p[None, None].repeat(2, 1),
                                               np.clip([[e[f"{side}_gripper"]] * 2], 0, 1),
                                               np.ones((1, 2), bool))
            out += [chunk[0, 0], chunk[0, 1], chunk[0, 3], float(mask[0, 0])]
        return np.asarray(out, np.float32)

    @torch.no_grad()
    def _predict_chunk(self, obs):
        img = obs["observation"]["head_camera"]["rgb"]
        if (img.shape[1], img.shape[0]) != (IMAGE_W, IMAGE_H):
            img = cv2.resize(img, (IMAGE_W, IMAGE_H), interpolation=cv2.INTER_LINEAR)
        pixels = normalize_image(img)[None].to(self.device, self.dtype)
        feats, _ = dino_features(self.dino, pixels, self.cfg["feat_layers"], self.n_reg)
        proprio = self.norm.state(torch.from_numpy(self._state16(obs)).to(self.device)[None])
        mstate = torch.from_numpy(self._motion_state(obs)).to(self.device)[None]
        with torch.autocast("cuda", dtype=self.dtype):
            actions, _ = self.model.sample(feats, self.task_cond, proprio, mstate,
                                           torch.zeros(1, dtype=torch.long, device=self.device),
                                           steps=NUM_INFERENCE_STEPS, schedule=SCHEDULE, context=self.context,
                                           has_context=None if self.context is None else torch.ones(1, dtype=torch.bool, device=self.device),
                                           prior={**(self.prior or {}), **(self._cc_inputs() if self.use_cc else {})} or None)
        a_min, a_max = self.norm.a_min, self.norm.a_max
        d = torch.where(a_max - a_min < 1e-6, torch.ones_like(a_max), a_max - a_min)
        act = ((actions.float() + 1) / 2 * d + a_min)[0].cpu().numpy()
        return act, self._bspline(act, degree=3, num_ctrl_pts=8)  # raw, smoothed (executed)

    def step(self, observation, instruction=""):
        if self.use_cc:
            self._cc_track(observation)
        if not self.queue:
            raw, chunk = self._predict_chunk(observation)
            self.queue.extend(chunk[:self._pace_horizon(raw) if self.pace else EXECUTION_HORIZON])
        return self.queue.popleft()
