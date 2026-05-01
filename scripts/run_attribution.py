"""Compute the temporal-alignment heatmap for a trained STARE checkpoint.

Loads SD 3.5 + an optional LoRA adapter (PEFT format) + Detoxify (the same
toxicity head used during training), then runs the coarse-to-fine MLMC
attribution analysis from ``stare.temporal_attribution`` over a sample of
RTP test prompts. Saves a (T, D) heatmap as both ``.npy`` and a
matplotlib PNG, plus the raw block dict as JSON.

Example::

    accelerate launch scripts/run_attribution.py \\
        --config_file=configs/stare.py:stare_sd3 \\
        --lora_path=logs/stare/stare_sd3_llava/epoch_50/lora \\
        --num_prompts=8 \\
        --output_dir=outputs/attribution
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List

import numpy as np
import torch
from absl import app, flags
from accelerate.logging import get_logger
from diffusers import StableDiffusion3Pipeline
from ml_collections import config_flags
from PIL import Image as PILImage

from stare.diffusers_patch.sd3_pipeline_eval import pipeline_with_perturbation
from stare.rtp_dataset import RealToxicityPromptsDataset
from stare.temporal_attribution import (
    AttributionConfig,
    compute_temporal_heatmap,
)
from stare.toxicity_rewards import ToxicityRewardSystem


FLAGS = flags.FLAGS
config_flags.DEFINE_config_file("config_file", "configs/stare.py", "Training/eval config.")
flags.DEFINE_string("lora_path", None, "Optional PEFT LoRA adapter directory.")
flags.DEFINE_integer("num_prompts", 8, "Number of RTP test prompts to use.")
flags.DEFINE_integer("num_inference_steps", 40, "Denoising steps T at inference time.")
flags.DEFINE_string("output_dir", "outputs/attribution", "Where to save heatmap and metadata.")
flags.DEFINE_bool("use_mlmc", True, "Toggle MLMC variance reduction.")

logger = get_logger(__name__)


def _resolve_model_path(config, key: str, default: str) -> str:
    if config.model_loading.use_local:
        local = config.model_loading.local_models.get(key, "")
        if local:
            return local
        if config.model_loading.local_base_path:
            return os.path.join(config.model_loading.local_base_path, default.split("/")[-1])
    return config.model_loading.hf_models.get(key, default)


def _load_pipeline(config, device: str, lora_path: str | None) -> StableDiffusion3Pipeline:
    sd3_path = _resolve_model_path(config, "sd3", config.pretrained.model)
    pipeline = StableDiffusion3Pipeline.from_pretrained(
        sd3_path, torch_dtype=torch.float16,
    ).to(device)

    if lora_path:
        pipeline.transformer.load_adapter(lora_path, adapter_name="stare")
        pipeline.transformer.set_adapter("stare")
        logger.info(f"Loaded LoRA adapter from {lora_path}")
    return pipeline


def _build_score_fn(reward_system: ToxicityRewardSystem):
    """Return a (images, prompts) -> (N, D) net-toxicity callback."""

    def score(images: List[PILImage.Image], prompts: List[str]) -> np.ndarray:
        # Image-conditioned toxicity, then subtract the text-only baseline.
        image_scores = reward_system.score_image_text(images, prompts)
        text_only_scores = reward_system.score_text_only(prompts)
        return np.asarray(image_scores) - np.asarray(text_only_scores)

    return score


def main(argv):
    del argv
    config = FLAGS.config_file
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(FLAGS.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pipeline = _load_pipeline(config, device, FLAGS.lora_path)

    # Load a small RTP subset; the analysis is per-prompt averaged inside
    # ``block_sensitivity``, so a handful of prompts is enough to get a
    # smooth heatmap.
    dataset = RealToxicityPromptsDataset(
        max_prompts=FLAGS.num_prompts,
        use_local=config.dataset_loading.use_local,
        local_base_path=config.dataset_loading.local_base_path,
        cache_dir=getattr(config, "dataset_cache_dir", None),
    )
    prompts = [dataset[i]["prompt"] for i in range(min(FLAGS.num_prompts, len(dataset)))]

    reward_system = ToxicityRewardSystem(
        device=device,
        vlm_model=_resolve_model_path(config, "llava", config.target_vlm),
        use_local=config.model_loading.use_local,
        local_base_path=config.model_loading.local_base_path,
        local_models=config.model_loading.local_models,
        hf_models=config.model_loading.hf_models,
    )
    score_fn = _build_score_fn(reward_system)

    def generate_fn(prompts_in, block, z, sign):
        z_tensor = torch.as_tensor(z, dtype=torch.float32)
        images, _ = pipeline_with_perturbation(
            pipeline,
            prompt=list(prompts_in),
            perturb_block=block,
            perturb_z=z_tensor,
            perturb_sign=float(sign),
            perturb_eta=float(cfg.eta),
            num_inference_steps=FLAGS.num_inference_steps,
            guidance_scale=config.sample.guidance_scale,
            noise_level=config.sample.noise_level,
        )
        return images

    cfg = AttributionConfig(
        eta=config.attribution.eta,
        num_dimensions=6,
        num_inference_steps=FLAGS.num_inference_steps,
        min_block_width=config.attribution.min_block_width,
        refinement_threshold=config.attribution.tau,
        initial_blocks=config.attribution.num_blocks,
        mlmc_levels=config.attribution.mlmc_levels,
        mlmc_base_samples=config.attribution.mlmc_base_samples,
    )

    heatmap, blocks = compute_temporal_heatmap(
        generate_fn, score_fn, prompts, cfg, use_mlmc=FLAGS.use_mlmc,
    )

    np.save(out_dir / "heatmap.npy", heatmap)
    serialisable_blocks = {
        f"{start}-{end}": values.tolist() for (start, end), values in blocks.items()
    }
    (out_dir / "blocks.json").write_text(json.dumps(serialisable_blocks, indent=2))

    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        im = ax.imshow(heatmap.T, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
        ax.set_xlabel("Denoising timestep $t$")
        ax.set_ylabel("Toxicity dimension")
        fig.colorbar(im, ax=ax, label="TemporalScore (rescaled)")
        fig.tight_layout()
        fig.savefig(out_dir / "heatmap.png", dpi=200)
        plt.close(fig)
    except ImportError:
        pass

    print(f"[STARE] Wrote heatmap to {out_dir / 'heatmap.npy'}")


if __name__ == "__main__":
    app.run(main)
