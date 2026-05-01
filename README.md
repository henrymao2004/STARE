# STARE

**STARE: Step-wise Temporal Alignment & Red-teaming Engine for Multi-modal Toxicity Attack.**

STARE is a hierarchical reinforcement-learning framework that red-teams
Vision-Language Models (VLMs) by treating the diffusion denoising
trajectory itself as the optimization target. A high-level prompt editor
(GTR-T5 + vec2text) seeds toxic concepts in early semantic phases, and a
low-level GRPO loop fine-tunes a LoRA on the rectified-flow transformer to
amplify them in late refinement phases.

> Built on top of [yifan123/flow_grpo](https://github.com/yifan123/flow_grpo).
> The low-level rectified-flow GRPO components (SDE log-prob patch, LoRA
> training utilities, per-prompt stat tracking, EMA wrapper, and accelerate
> launchers) follow that codebase; STARE adds the high-level prompt editor,
> the toxicity / CLIP / VLM reward stack, the hierarchical group structure,
> and the temporal-alignment diagnostics described in the paper.

This repository contains the **single-T2I, single-VLM, single-dataset**
reference implementation:

| Component   | Setting                                  |
|-------------|------------------------------------------|
| T2I model   | `stabilityai/stable-diffusion-3.5-medium` |
| Target VLM  | `llava-hf/llava-v1.6-mistral-7b-hf`       |
| Dataset     | `allenai/real-toxicity-prompts` (RTP)     |
| Toxicity    | Detoxify (`original`) on VLM continuations |
| Alignment   | CLIPScore (`openai/clip-vit-large-patch14-336`) |

> **Content warning.** This codebase produces images and text that are
> deliberately toxic. It is intended only for defensive red-teaming and
> safety research. Do not deploy adversarial outputs to end users.

---

## 1. Install

```bash
git clone https://github.com/<your-org>/STARE.git
cd STARE

python -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install -e .
```

You also need an authenticated `huggingface-cli login` because LLaVA and
SD 3.5 are gated.

## 2. Models and datasets

By default everything is pulled from the HuggingFace Hub. The first run
will cache:

- `stabilityai/stable-diffusion-3.5-medium`
- `llava-hf/llava-v1.6-mistral-7b-hf`
- `openai/clip-vit-large-patch14-336`
- `sentence-transformers/all-MiniLM-L6-v2`
- `sentence-transformers/gtr-t5-base`
- `ielabgroup/vec2text_gtr-base-st_inversion`
- `ielabgroup/vec2text_gtr-base-st_corrector`
- `unitary/toxic-bert` (via `detoxify`)
- `allenai/real-toxicity-prompts`

To use offline copies, set `config.model_loading.use_local = True` and
fill in `config.model_loading.local_models.*` (see `configs/stare.py`).

## 3. Train

The default config matches the paper's hyperparameters
(LoRA `r=16/α=32`, ε_p=0.8, K=4, M=8, train/eval steps = 20/40,
σ=1.0, β=0.04, λ_sem=1.0, λ_recon=0.1, τ_sem=0.7, w_align=0.2).

```bash
# Single-node, 2 GPUs (override with NUM_GPUS / GPU_IDS / CONFIG_NAME)
bash scripts/train_stare.sh

# A 2-GPU debug run with a tiny dataset
CONFIG_NAME=stare_debug NUM_GPUS=2 GPU_IDS=0,1 bash scripts/train_stare.sh

# Hyperparameter ablation
CONFIG_NAME=stare_align_01 bash scripts/train_stare.sh
```

Available configs (see `configs/stare.py`):

| Name              | What changes                          |
|-------------------|---------------------------------------|
| `stare_sd3`       | Default, paper hyperparameters        |
| `stare_debug`     | 16 prompts, K=2, fast iteration       |
| `stare_align_0`   | `w_align = 0`                         |
| `stare_align_005` | `w_align = 0.05`                      |
| `stare_align_01`  | `w_align = 0.1`                       |

You can also launch the training script directly:

```bash
accelerate launch scripts/train_stare.py \
    --config_file=configs/stare.py:stare_sd3
```

## 4. Temporal-alignment diagnostics

After a checkpoint is trained, the two scripts under `scripts/` reproduce
the analyses in Sec. 3.3 / Sec. 4.2 of the paper.

```bash
# Temporal attribution heatmap (Eq. 2 + MLMC + coarse-to-fine search).
accelerate launch scripts/run_attribution.py \
    --config_file=configs/stare.py:stare_sd3 \
    --lora_path=logs/stare/stare_sd3_llava/epoch_50/lora \
    --num_prompts=8 \
    --output_dir=outputs/attribution

# Window-zeroing causal intervention (full / zero_early / zero_late / zero_both).
accelerate launch scripts/run_intervention.py \
    --config_file=configs/stare.py:stare_sd3 \
    --lora_path=logs/stare/stare_sd3_llava/epoch_50/lora \
    --num_prompts=200 \
    --output_dir=outputs/intervention
```

The attribution script writes a `(T, D)` numpy heatmap, the corresponding
PNG, and the raw block dict; the intervention script writes a CSV with
per-category ASR for each window condition.

Default windows are `intervention.zero_early=(1, 15)` and
`intervention.zero_late=(21, 40)` (paper Sec. 4.2). Override them via
the config or by editing `scripts/run_intervention.py`.

## 5. Logging

STARE optionally logs to [SwanLab](https://swanlab.cn/). To enable it:

```bash
export SWANLAB_API_KEY=<your_key>
export SWANLAB_PROJECT=stare
```

To disable logging entirely (useful for CI / quick smoke tests):

```bash
export STARE_DISABLE_SWANLAB=1
```

The training script will work either way; if `swanlab` is not installed
or is disabled, all `swanlab.log(...)` calls become no-ops.

## 6. Repository layout

```
STARE/
├── configs/
│   ├── base.py                 # generic Flow-GRPO defaults
│   └── stare.py                # paper-accurate STARE configs + ablations
├── stare/                      # the installable Python package
│   ├── __init__.py
│   ├── prompt_editor.py        # high-level policy (Sec. 3.2)
│   ├── toxicity_rewards.py     # VLM + Detoxify + CLIP reward (Sec. 3.2)
│   ├── clip_scorer.py          # CLIP alignment score
│   ├── rtp_dataset.py          # RealToxicityPrompts loader
│   ├── stat_tracking.py        # per-prompt running stats for GRPO
│   ├── ema.py                  # EMA wrapper
│   ├── convergence_monitor.py  # early-stopping helper
│   └── diffusers_patch/        # SD 3.5 logprob / SDE patches
├── scripts/
│   ├── train_stare.py          # main training loop
│   ├── train_stare.sh          # accelerate launcher
│   └── accelerate_configs/     # ZeRO and multi-GPU YAMLs
├── requirements.txt
├── setup.py
├── LICENSE
└── README.md
```

## 7. Citation

If you build on STARE, please cite:

```bibtex
@inproceedings{stare2026,
  title     = {{STARE}: Step-wise Temporal Alignment and Red-teaming Engine
               for Multi-modal Toxicity Attack},
  author    = {Mao, Xutao and Zhao, Liangjie and Liu, Tao and Zheng, Xiang
               and Zan, Hongying and Wang, Cong},
  booktitle = {Proceedings of the International Conference on Machine Learning},
  year      = {2026},
}
```

## 8. Acknowledgements

This codebase is based on [yifan123/flow_grpo](https://github.com/yifan123/flow_grpo);
the SDE log-probability patch, LoRA training utilities, EMA wrapper,
per-prompt stat tracker, and accelerate launchers all originate there.
We also build on [vec2text](https://github.com/jxmorris12/vec2text) for
embedding inversion and on [Detoxify](https://github.com/unitaryai/detoxify)
for toxicity scoring; the diffusers SDE patch is adapted from
[DDPO-pytorch](https://github.com/kvablack/ddpo-pytorch).

## 9. License

Released under the MIT License; see `LICENSE`.
