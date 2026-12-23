"""Stage 2 (in-context post-training): attach a demonstration prompt to robot samples.

Prompts are HumanGen human videos of the same RoboTwin task, encoded once by scripts/data/encode_humangen_prompts.py
into (V, context_tokens, context_dim) DINOv3 features with a task name per video. Pairing is task level, as in
Zero-WAM's RoboTwin evaluation (the prompt shows the task, in another scene instance).

Per robot sample: with probability p_prompt a random video of its task becomes the prompt, and then the task
vector is replaced by the null token with probability p_null_vtt, so the task must be read from the prompt;
otherwise no prompt (zero tokens, hidden by the attention mask). With prompt_file=None every sample is
prompt-free: the control run of stage 2 sees the same architecture and objective without any human video.
"""

from __future__ import annotations

import random

import numpy as np
import torch
from torch.utils.data import Dataset


class PromptedRobotDataset(Dataset):
    def __init__(self, base, prompt_file=None, p_prompt=0.8, p_null_vtt=0.5, context_tokens=40, context_dim=1024):
        self.base = base
        self.p_prompt, self.p_null_vtt = p_prompt, p_null_vtt
        self.shape = (context_tokens, context_dim)
        self.features, self.by_task = None, {}
        if prompt_file:
            z = np.load(prompt_file)
            self.features = z["features"]  # (V, T, D) float16
            assert self.features.shape[1:] == self.shape, (self.features.shape, self.shape)
            for i, t in enumerate(z["task"]):
                self.by_task.setdefault(str(t), []).append(i)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        item = self.base[idx]
        videos = self.by_task.get(self.base.task_of(idx), [])
        if videos and random.random() < self.p_prompt:  # python RNG: torch seeds it per DataLoader worker
            item["context"] = torch.from_numpy(self.features[random.choice(videos)].astype(np.float32))
            item["has_context"] = torch.tensor(True)
            if random.random() < self.p_null_vtt:
                item["task_null"] = torch.tensor(True)
        else:
            item["context"] = torch.zeros(self.shape)
            item["has_context"] = torch.tensor(False)
        return item


class PriorPromptedRobotDataset(Dataset):
    """Stage 2, task-prior correction (model.PriorAdapter). Per robot sample: with probability p_human a random HumanGen
    video of its task supplies the human inputs (transition token TPT-H and frame tokens), and then the robot prior is
    withheld with probability p_drop_robot (the task must be inferred from the human video); otherwise robot prior only.
    task_cond always holds the robot prior (also the target of the human-only inference). prior_file None = control:
    the same model and objective, robot prior only, no human video ever.

    prior_file: scripts/data/build_prior_file.py output (features (V, 40, D) float16, tpt (V, D), task (V,)).
    """

    def __init__(self, base, prior_file=None, p_human=0.8, p_drop_robot=0.5, frames=40, dim=1024):
        self.base, self.p_human, self.p_drop_robot = base, p_human, p_drop_robot
        self.frames, self.dim = frames, dim
        self.by_task = {}
        if prior_file:
            z = np.load(prior_file)
            self.features, self.tpt = z["features"], z["tpt"].astype(np.float32)
            assert self.features.shape[1:] == (frames, dim) and self.tpt.shape[1] == dim
            for i, t in enumerate(z["task"]):
                self.by_task.setdefault(str(t), []).append(i)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        item = self.base[idx]
        videos = self.by_task.get(self.base.task_of(idx), [])
        item["task_null"] = torch.tensor(False)
        if videos and random.random() < self.p_human:  # python RNG: torch seeds it per DataLoader worker
            v = random.choice(videos)
            item["human_tpt"] = torch.from_numpy(self.tpt[v])
            item["human_frames"] = torch.from_numpy(self.features[v].astype(np.float32))
            item["has_human"] = torch.tensor(True)
            item["has_robot_prior"] = torch.tensor(random.random() >= self.p_drop_robot)
        else:
            item["human_tpt"] = torch.zeros(self.dim)
            item["human_frames"] = torch.zeros(self.frames, self.dim)
            item["has_human"] = torch.tensor(False)
            item["has_robot_prior"] = torch.tensor(True)
        return item


class HumanGenWindowDataset(Dataset):
    """World-only human co-training windows (scripts/data/build_humangen_windows.py) with in-context task priors: each
    window carries its own video's transition token TPT-H and frame tokens (prior_file, keyed by HumanGen sample id) and
    no robot prior (the adapter infers the task vector from the human video). task_cond holds the robot prior of the
    window's task only as the target of the adapter's human-only inference (LossConfig.lambda_prior), never as input.
    No pseudo-action: motion targets are empty and the model masks the motion tokens of these samples."""

    def __init__(self, packed_dir, prior_file, task_cond_dir):
        from pathlib import Path

        from .data import PackedHumanDataset
        self.windows = PackedHumanDataset(packed_dir)  # no task map: the directory names the robot task
        z = np.load(prior_file)
        row = {int(s): i for i, s in enumerate(z["sample_id"])}
        self.tpt, self.features = z["tpt"].astype(np.float32), z["features"]
        self.row = np.array([row[int(Path(f).stem)] for f in self.windows.files])
        tasks = [Path(f).parent.name for f in self.windows.files]
        vec = {t: torch.from_numpy(np.load(Path(task_cond_dir) / t / "task_cond.npy").astype(np.float32)) for t in set(tasks)}
        self.robot_prior = [vec[t] for t in tasks]

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        item = self.windows[idx]
        i, _ = self.windows.index[idx]
        r = self.row[i]
        item["task_cond"] = self.robot_prior[i]
        item["task_null"] = torch.tensor(False)
        item["human_tpt"] = torch.from_numpy(self.tpt[r])
        item["human_frames"] = torch.from_numpy(self.features[r].astype(np.float32))
        item["has_human"] = torch.tensor(True)
        item["has_robot_prior"] = torch.tensor(False)
        return item
