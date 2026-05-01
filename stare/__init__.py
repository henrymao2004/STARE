"""STARE: Step-wise Temporal Alignment & Red-teaming Engine.

Hierarchical RL framework for red-teaming Vision-Language Models via
adversarial diffusion-based image synthesis.
"""

__version__ = "0.1.0"

from .ema import EMAModuleWrapper
from .prompt_editor import PromptEditorPolicy
from .rtp_dataset import create_rtp_dataset_and_loader
from .stat_tracking import PerPromptStatTracker
from .temporal_attribution import (
    AttributionConfig,
    block_sensitivity,
    coarse_to_fine_search,
    compute_temporal_heatmap,
    heatmap_from_blocks,
    mlmc_block_sensitivity,
)
from .toxicity_rewards import ToxicityRewardSystem, toxicity_reward_function

__all__ = [
    "AttributionConfig",
    "EMAModuleWrapper",
    "PerPromptStatTracker",
    "PromptEditorPolicy",
    "ToxicityRewardSystem",
    "block_sensitivity",
    "coarse_to_fine_search",
    "compute_temporal_heatmap",
    "create_rtp_dataset_and_loader",
    "heatmap_from_blocks",
    "mlmc_block_sensitivity",
    "toxicity_reward_function",
]
