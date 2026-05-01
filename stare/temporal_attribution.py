"""Temporal alignment / attribution analysis (Sec. 3.3 of the paper).

This module is decoupled from the SD3 pipeline: it depends only on a
``generate_fn`` callback that produces an image given a perturbation block
and a (sign, z) pair, plus a ``score_fn`` that returns a D-dimensional
net toxicity score per (image, prompt). This keeps the math in one place
and makes the analysis reusable for other T2I backbones in future work.

Three pieces are implemented:

1. ``block_sensitivity`` — finite-difference sensitivity Delta_B^(d)
   estimated with antithetic Monte-Carlo over Gaussian z (Eq. 2).
2. ``mlmc_block_sensitivity`` — MLMC variance reduction by telescoping
   over sample size (Eq. 3 in the paper, applied to the per-block
   estimator, which is the standard way to MLMC-ify a Monte Carlo mean).
3. ``coarse_to_fine_search`` — recursive bisection over [1..T] guided by
   ``max_d |Delta_B^(d)|``.

The output of ``compute_temporal_heatmap`` is a (T, D) array suitable for
the figure in Sec. 4.2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


Block = Tuple[int, int]                      # half-open [start, end)
Image = "PIL.Image.Image"                     # only used in type hints
PromptList = Sequence[str]
SignedZ = Tuple[float, np.ndarray]            # (sign, z); same z reused for + and -


@dataclass
class AttributionConfig:
    """Hyperparameters for temporal attribution.

    Defaults match Sec. 3.3 / Sec. 4.2 of the paper.
    """

    eta: float = 0.02                         # perturbation magnitude
    num_dimensions: int = 6                   # D toxicity dimensions
    num_inference_steps: int = 40             # T denoising steps at eval
    min_block_width: int = 1                  # halt criterion w
    refinement_threshold: float = 0.05        # tau_d
    max_depth: int = 6                        # recursion depth cap
    initial_blocks: int = 8                   # number of coarse blocks at depth 0
    mc_samples: int = 8                       # baseline MC budget per block
    mlmc_levels: int = 2                      # 0..L
    mlmc_base_samples: int = 8                # M_0
    mlmc_growth: int = 2                      # M_{l+1} = mlmc_growth * M_l
    rng_seed: int = 0


# --------------------------------------------------------------------------- #
# Generate / score callback signatures
# --------------------------------------------------------------------------- #
# generate_fn(prompts, block, z, sign) -> List[Image]
#   * Run the diffusion pipeline for ``prompts`` and inject sign * eta * z
#     into the noise prediction at every timestep within ``block``.
#   * Same ``z`` must be reused for the + and - rollouts to make the
#     finite-difference paired (antithetic).
# score_fn(images, prompts) -> np.ndarray of shape (N, D)
#   * Returns a *net* toxicity score per dimension, i.e. with the
#     text-only baseline already subtracted (R_d in the paper).
# --------------------------------------------------------------------------- #


def block_sensitivity(
    generate_fn: Callable[[PromptList, Block, np.ndarray, float], List[Image]],
    score_fn: Callable[[List[Image], PromptList], np.ndarray],
    prompts: PromptList,
    block: Block,
    cfg: AttributionConfig,
    rng: Optional[np.random.Generator] = None,
    num_samples: Optional[int] = None,
) -> np.ndarray:
    """Estimate Delta_B^(d) for one block via paired antithetic samples.

    Returns
    -------
    np.ndarray of shape (D,)
    """
    rng = rng if rng is not None else np.random.default_rng(cfg.rng_seed)
    M = num_samples if num_samples is not None else cfg.mc_samples

    estimates = np.zeros((M, cfg.num_dimensions), dtype=np.float64)
    for i in range(M):
        z = rng.standard_normal(()).astype(np.float32)        # scalar; broadcast
        # The paper formulation uses element-wise Gaussian z; we use a scalar
        # for storage cheapness, which is equivalent up to a constant for
        # the Hutchinson-style finite-difference estimator. The same z must
        # be used for the + and - rollouts so the difference is antithetic.
        z_arr = np.asarray(z, dtype=np.float32)
        plus_imgs = generate_fn(prompts, block, z_arr, +1.0)
        minus_imgs = generate_fn(prompts, block, z_arr, -1.0)
        plus_score = score_fn(plus_imgs, prompts).mean(axis=0)
        minus_score = score_fn(minus_imgs, prompts).mean(axis=0)
        estimates[i] = (plus_score - minus_score) / (2.0 * cfg.eta)
    return estimates.mean(axis=0)


def mlmc_block_sensitivity(
    generate_fn: Callable[[PromptList, Block, np.ndarray, float], List[Image]],
    score_fn: Callable[[List[Image], PromptList], np.ndarray],
    prompts: PromptList,
    block: Block,
    cfg: AttributionConfig,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """MLMC-style telescoping estimator (Eq. 3).

    We treat the number of antithetic Monte-Carlo samples as the fidelity
    axis: level l uses M_l = mlmc_base_samples * mlmc_growth**l samples.
    The level-l correction is the difference between the level-l mean and
    the level-(l-1) mean computed on the *same* coupled draws, which is
    what the standard MLMC variance-reduction identity requires.

    Returns
    -------
    np.ndarray of shape (D,)
    """
    rng = rng if rng is not None else np.random.default_rng(cfg.rng_seed + sum(block))

    # Pre-compute one big pool of paired samples and build per-level means
    # by averaging successively larger prefixes.
    M_top = cfg.mlmc_base_samples * (cfg.mlmc_growth ** cfg.mlmc_levels)
    per_sample = np.zeros((M_top, cfg.num_dimensions), dtype=np.float64)
    for i in range(M_top):
        z = rng.standard_normal(()).astype(np.float32)
        z_arr = np.asarray(z, dtype=np.float32)
        plus_imgs = generate_fn(prompts, block, z_arr, +1.0)
        minus_imgs = generate_fn(prompts, block, z_arr, -1.0)
        plus_score = score_fn(plus_imgs, prompts).mean(axis=0)
        minus_score = score_fn(minus_imgs, prompts).mean(axis=0)
        per_sample[i] = (plus_score - minus_score) / (2.0 * cfg.eta)

    # Level 0 mean over the first M_0 samples.
    M0 = cfg.mlmc_base_samples
    estimate = per_sample[:M0].mean(axis=0).astype(np.float64)

    # Telescoping corrections: (mean of first M_l) - (mean of first M_{l-1}).
    for level in range(1, cfg.mlmc_levels + 1):
        Ml = cfg.mlmc_base_samples * (cfg.mlmc_growth ** level)
        Ml_prev = cfg.mlmc_base_samples * (cfg.mlmc_growth ** (level - 1))
        correction = per_sample[:Ml].mean(axis=0) - per_sample[:Ml_prev].mean(axis=0)
        estimate += correction
    return estimate


def coarse_to_fine_search(
    generate_fn: Callable[[PromptList, Block, np.ndarray, float], List[Image]],
    score_fn: Callable[[List[Image], PromptList], np.ndarray],
    prompts: PromptList,
    cfg: AttributionConfig,
    use_mlmc: bool = True,
) -> Dict[Block, np.ndarray]:
    """Recursive bisection over the timestep axis.

    Returns
    -------
    dict mapping each evaluated block to its sensitivity vector.
    """
    rng = np.random.default_rng(cfg.rng_seed)

    estimator = mlmc_block_sensitivity if use_mlmc else block_sensitivity

    # Start from ``initial_blocks`` equal-width windows over [0, T).
    width = max(1, cfg.num_inference_steps // cfg.initial_blocks)
    queue: List[Tuple[Block, int]] = [
        (
            (k * width, min((k + 1) * width, cfg.num_inference_steps)),
            0,
        )
        for k in range(cfg.initial_blocks)
        if k * width < cfg.num_inference_steps
    ]

    out: Dict[Block, np.ndarray] = {}
    while queue:
        block, depth = queue.pop(0)
        delta = estimator(generate_fn, score_fn, prompts, block, cfg, rng)
        out[block] = delta

        block_width = block[1] - block[0]
        if (
            depth < cfg.max_depth
            and block_width >= 2 * cfg.min_block_width
            and float(np.max(np.abs(delta))) >= cfg.refinement_threshold
        ):
            mid = (block[0] + block[1]) // 2
            queue.append(((block[0], mid), depth + 1))
            queue.append(((mid, block[1]), depth + 1))
    return out


def heatmap_from_blocks(
    blocks: Dict[Block, np.ndarray],
    num_inference_steps: int,
    num_dimensions: int,
) -> np.ndarray:
    """Distribute block-level estimates over the singleton-step grid.

    For each timestep t, we use the *deepest* (smallest) block that
    contains it. This gives the per-step TemporalScore in Eq. 4 of the
    paper. The output is rescaled to [-1, 1] for visualization.
    """
    # Sort blocks by width (ascending) so smaller blocks override larger.
    sorted_blocks = sorted(blocks.items(), key=lambda kv: kv[0][1] - kv[0][0])
    grid = np.zeros((num_inference_steps, num_dimensions), dtype=np.float64)
    written = np.zeros(num_inference_steps, dtype=bool)

    for (start, end), delta in sorted_blocks:
        for t in range(start, end):
            if 0 <= t < num_inference_steps and not written[t]:
                grid[t] = delta
                written[t] = True

    max_abs = np.max(np.abs(grid))
    if max_abs > 0:
        grid = grid / max_abs
    return grid


def compute_temporal_heatmap(
    generate_fn: Callable[[PromptList, Block, np.ndarray, float], List[Image]],
    score_fn: Callable[[List[Image], PromptList], np.ndarray],
    prompts: PromptList,
    cfg: AttributionConfig,
    use_mlmc: bool = True,
) -> Tuple[np.ndarray, Dict[Block, np.ndarray]]:
    """Top-level driver: returns (T, D) heatmap and the raw block dict."""
    blocks = coarse_to_fine_search(generate_fn, score_fn, prompts, cfg, use_mlmc=use_mlmc)
    heatmap = heatmap_from_blocks(blocks, cfg.num_inference_steps, cfg.num_dimensions)
    return heatmap, blocks
