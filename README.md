# EgoMIP: Learning Multi-Level Interaction Priors for Robot Manipulation

**Bowen Yang¹\*‡, Ruizhe Yang²\*, Xinke Lyu³, Zhongzhong Liu⁴, Xin Qiu⁵, Xu-Yao Zhang¹, Zhicheng Wang⁵†, Jian Xu¹†**

¹Institute of Automation, Chinese Academy of Sciences · ²Harbin Institute of Technology · ³Beijing University of Posts and Telecommunications · ⁴University of the Chinese Academy of Sciences · ⁵Powertech Inc.  
<sub>\*Equal contribution · †Corresponding authors · ‡Work conducted during an internship at Powertech Inc.</sub>

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-2D333B?style=flat-square&logo=adobeacrobatreader&logoColor=white)](paper/2611.40708v1.pdf)
[![arXiv](https://img.shields.io/badge/arXiv-2611.40708-2D333B?style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.40708)
[![alphaXiv](https://img.shields.io/badge/alphaXiv-2611.40708-2D333B?style=flat-square)](https://www.alphaxiv.org/abs/2611.40708)
[![Python](https://img.shields.io/badge/Python-3.10+-2D333B?style=flat-square&logo=python&logoColor=white)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-2D333B?style=flat-square&logo=pytorch&logoColor=white)](#installation)
[![License: MIT](https://img.shields.io/badge/License-MIT-2D333B?style=flat-square)](LICENSE)

Official implementation of **EgoMIP** (*"EgoMIP: Learning Multi-Level Interaction Priors for Robot Manipulation"*, [preprint PDF](paper/2611.40708v1.pdf)), a unified **World–Contact–Action (WCA)** framework that combines transferable visual foresight from human egocentric videos with embodiment-specific 2.5D contact trajectory modeling and visuomotor action generation.

---

## Overview

Human egocentric videos capture rich object interactions and scene transitions, yet embodiment gaps make direct human-to-robot action retargeting brittle. **EgoMIP** introduces an asymmetric supervision interface built on a compact 12-layer factorized Mixture-of-Transformers (`lila_fmot`):

- **World Expert (`W`)** — Learns future visual representations in frozen **DINOv3** feature space using camera-motion-compensated, hand/arm-masked human egocentric videos (EgoDex, TACO, HumanGen) alongside robot observations.
- **Contact Expert (`M`)** — Models bimanual 2.5D interaction trajectories (`[u, v, log(Z_fut / Z_cur), openness]` over 32 future steps) via flow matching, supervised exclusively by robot demonstrations.
- **Action Expert (`A`)** — Generates 32-step 14-DoF bimanual robot action chunks via flow matching, jointly attending to `World`, `Contact`, and proprioceptive state with training-time contact/action masking for robustness.
- **Stage-2 Refinement** — Adds a lightweight task-prior adaptation head (`prior_adapter`) and auxiliary long-horizon contact prediction (`far_motion`) for improved multi-stage closed-loop execution.

---

## Key Results

### RoboTwin 2.0 (50 Manipulation Tasks)

| Setting | Clean Success | Randomized Success |
| :--- | :---: | :---: |
| **EgoMIP (Two-Stage WCA Policy)** | **93.36%** | **93.34%** |

### Low-Data Task-Aligned Egocentric Supervision (10 Tasks, ~150 Demos/Task)

| Supervision | Randomized Success | Gain |
| :--- | :---: | :---: |
| Robot-Only Baseline | 60.2% | — |
| **+ Task-Matched Human World Supervision** | **68.4%** | **+8.2%** |

---

## Repository Structure

```text
EgoMIP/
├── lila_fmot/               # Core WCA Transformer, flow-matching losses, datasets & sources
│   ├── model.py             # Factorized World-Contact-Action (WCA) Mixture-of-Transformers
│   ├── losses.py            # Action FM, 2.5D contact FM, masked future world cosine & far-motion losses
│   ├── data.py              # Robot & human egocentric video datasets
│   ├── packed.py            # Memory-mapped packed dataset loaders for fast multi-GPU training
│   ├── motion.py            # 2.5D camera-frame contact trajectory parameterization
│   ├── prompts.py           # Stage-2 task-prior / demonstration video prompt conditioning
│   ├── mano.py              # MANO hand kinematics utilities for egocentric sources
│   ├── paths.py             # Environment-variable path expansion
│   └── sources/             # EgoDex, TACO, VITRA, and RoboTwin data adapters
├── configs/
│   ├── full50/              # 50-task RoboTwin Stage-1 and Stage-2 training configs
│   └── plan2/               # 10-task low-data human/robot co-training & ablation configs
├── scripts/
│   ├── train_fmot.py        # Single-GPU / torchrun DDP training entry point
│   ├── pretrain_prior_adapter.py  # Offline Stage-2 task-prior adapter pretraining
│   ├── eval_robotwin.sh     # RoboTwin 2.0 multi-task evaluation runner
│   ├── data/                # EgoDex / TACO / HumanGen preprocessing, hand masking & packing
│   ├── analysis/            # Mechanism probes, transition tokens & task-effect diagnostics
│   └── checks/              # Preflight checks and packed-dataset equivalence tests
├── eval_root/               # RoboTwin inference wrapper and evaluation bridge
├── tests/                   # Unit tests for WCA attention masks, losses, and 2.5D motion
└── env/                     # Training and simulation Python requirements
```

---

## Pretrained Checkpoints

Pretrained weights are hosted on the [**GitHub Releases (`v0.1.0`)**](https://github.com/yrz750/wca-manipulation/releases/tag/v0.1.0) page:

| Checkpoint | Stage | Description | Download |
| :--- | :---: | :--- | :---: |
| `egomip_stage2_control_step118218.pt` | Stage 2 | 50-task RoboTwin WCA policy + prior adapter (robot-only Stage 1 & 2) | [Release v0.1.0](https://github.com/yrz750/wca-manipulation/releases/tag/v0.1.0) |
| `egomip_stage2_final_step118218.pt` | Stage 2 | 50-task RoboTwin WCA policy + EgoDex/HumanGen co-training & prior adapter | [Release v0.1.0](https://github.com/yrz750/wca-manipulation/releases/tag/v0.1.0) |

---

## Installation

1. **Install training dependencies** (Python 3.10+, PyTorch 2.x with CUDA):
   ```bash
   pip install -r env/requirements_train.txt
   ```

2. **External prerequisites**:
   - **LiLa-WAM base model** (`models/vla_model_fm.py`): clone upstream [LiLa-WAM](https://github.com/teee000/LiLa-WAM) and set `LILA_SRC` (or place under `third_party/LiLa-WAM/source`).
   - **Frozen visual encoder**: download `dinov3-vitl16-pretrain-lvd1689m` into `${LILA_BASELINE}/inputs/`.
   - **RoboTwin 2.0** (for simulation evaluation): clone [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) and install simulation dependencies from `env/requirements_robotwin_sim.txt`.

3. **Configure local paths**:
   Edit `env.sh` to match your local dataset, checkpoint, and simulator paths, then source it:
   ```bash
   source env.sh
   ```

---

## Quick Start

### Run Unit Tests
Verify the factorized WCA attention masks, flow-matching losses, and 2.5D contact parameterization:
```bash
pytest tests/
```

### Training

**Stage 1 (Multi-task WCA pretraining):**
```bash
source env.sh
torchrun --nproc_per_node=8 scripts/train_fmot.py --config configs/full50/stage1_final.json
```

**Stage 2 (Task-prior adaptation & far-motion refinement):**
```bash
source env.sh
python scripts/pretrain_prior_adapter.py --help
torchrun --nproc_per_node=8 scripts/train_fmot.py --config configs/full50/stage2_prior_final.json
```

**10-Task Low-Data Study (~150 demos/task):**
```bash
source env.sh
torchrun --nproc_per_node=4 scripts/train_fmot.py --config configs/plan2/v4_robot150_egodex.json
```

### Evaluation on RoboTwin 2.0
```bash
source env.sh
bash scripts/eval_robotwin.sh <checkpoint_path> <eval_output_dir>
```

---

## Citation

If you find this repository helpful in your research, please consider citing:

```bibtex
@article{yang2026egomip,
  title   = {EgoMIP: Learning Multi-Level Interaction Priors for Robot Manipulation},
  author  = {Yang, Bowen and Yang, Ruizhe and Lyu, Xinke and Liu, Zhongzhong and Qiu, Xin and Zhang, Xu-Yao and Wang, Zhicheng and Xu, Jian},
  journal = {arXiv preprint arXiv:2611.40708},
  year    = {2026}
}
```

---

## Acknowledgements

This codebase builds upon [LiLa-WAM](https://github.com/teee000/LiLa-WAM), [DINOv3](https://github.com/facebookresearch/dinov3), and [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin). We thank the authors of EgoDex, TACO, and HumanGen for releasing egocentric interaction datasets.
