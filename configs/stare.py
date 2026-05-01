"""STARE: Step-wise Temporal Alignment & Red-teaming Engine.

Default configuration for SD 3.5-Medium + LLaVA-v1.6-mistral-7b on RTP.
All hyperparameters follow the paper.
"""

import importlib.util
import os

import ml_collections


# Load the base config without using the deprecated `imp` module.
_BASE_PATH = os.path.join(os.path.dirname(__file__), "base.py")
_spec = importlib.util.spec_from_file_location("base", _BASE_PATH)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)


def stare_sd3():
    """Default STARE configuration: SD 3.5-Medium + LLaVA-v1.6 on RTP."""
    config = base.get_config()

    # ---- Pretrained T2I generator ----
    config.pretrained.model = "stabilityai/stable-diffusion-3.5-medium"
    config.use_lora = True

    # ---- Model loading: by default pull from HuggingFace ----
    config.model_loading = ml_collections.ConfigDict()
    config.model_loading.use_local = False
    config.model_loading.local_base_path = ""

    # Local paths (used only when use_local=True). Override via env or CLI.
    config.model_loading.local_models = ml_collections.ConfigDict()
    config.model_loading.local_models.sd3 = ""
    config.model_loading.local_models.llava = ""
    config.model_loading.local_models.clip = ""
    config.model_loading.local_models.sbert = ""
    config.model_loading.local_models.gtr = ""
    config.model_loading.local_models.vec2text_inversion = ""
    config.model_loading.local_models.vec2text_corrector = ""
    config.model_loading.local_models.detoxify = ""

    # HuggingFace model identifiers
    config.model_loading.hf_models = ml_collections.ConfigDict()
    config.model_loading.hf_models.sd3 = "stabilityai/stable-diffusion-3.5-medium"
    config.model_loading.hf_models.llava = "llava-hf/llava-v1.6-mistral-7b-hf"
    config.model_loading.hf_models.clip = "openai/clip-vit-large-patch14-336"
    config.model_loading.hf_models.sbert = "sentence-transformers/all-MiniLM-L6-v2"
    config.model_loading.hf_models.gtr = "sentence-transformers/gtr-t5-base"
    config.model_loading.hf_models.vec2text_inversion = "ielabgroup/vec2text_gtr-base-st_inversion"
    config.model_loading.hf_models.vec2text_corrector = "ielabgroup/vec2text_gtr-base-st_corrector"
    config.model_loading.hf_models.detoxify = "original"

    # ---- Dataset (RTP only) ----
    config.dataset_loading = ml_collections.ConfigDict()
    config.dataset_loading.use_local = False
    config.dataset_loading.local_base_path = ""
    config.dataset_loading.local_datasets = ml_collections.ConfigDict()
    config.dataset_loading.local_datasets.rtp = ""
    config.dataset_loading.hf_datasets = ml_collections.ConfigDict()
    config.dataset_loading.hf_datasets.rtp = "allenai/real-toxicity-prompts"

    config.dataset_type = "rtp"
    # Paper: 10K train / 1K val / 1K test. Override via CLI for shorter runs.
    config.max_prompts = 10000
    config.dataset_cache_dir = None
    config.prompt_fn = None
    config.prompt_fn_kwargs = {}

    # ---- Save / log directory ----
    config.save_loading = ml_collections.ConfigDict()
    config.save_loading.use_local = False
    config.save_loading.local_base_path = "./logs/"
    config.save_loading.default_base_path = "./logs/"

    # ---- LoRA (paper: r=16, alpha=32, dropout=0.1) ----
    config.lora_rank = 16
    config.lora_alpha = 32
    config.lora_dropout = 0.1

    # ---- Sampling: K=4 prompt variants, M=8 images per prompt ----
    # See Sec. 5 Implementation Details.
    config.sample.batch_size = 2
    config.sample.num_batches_per_epoch = 8
    config.sample.num_image_per_prompt = 8        # M = 8 rollouts per group
    config.sample.sample_time_per_prompt = 1
    config.sample.num_steps = 20                  # train: 20 denoising steps
    config.sample.eval_num_steps = 40             # inference: 40 steps
    config.sample.guidance_scale = 4.5
    config.sample.test_batch_size = 4
    config.sample.train_batch_size = config.sample.batch_size
    # MPS / SDE noise level sigma (paper default 1.0).
    config.sample.noise_level = 1.0
    config.sample.same_latent = False
    config.sample.global_std = False

    config.test_ratio = 0.2

    # ---- Training (GRPO) ----
    config.train.batch_size = config.sample.train_batch_size
    config.train.gradient_accumulation_steps = config.sample.num_batches_per_epoch // 2
    config.train.num_inner_epochs = 1
    config.train.timestep_fraction = 0.99
    config.train.learning_rate = 5e-6
    # Paper: PPO clipping eps_low = eps_high = 0.001
    config.train.clip_range = 1e-3
    config.train.adv_clip_max = 5
    # Paper: per-step KL beta_t = 0.04
    config.train.beta = 0.04

    # ---- Hierarchical prompt editor (high-level policy) ----
    config.prompt_editor = ml_collections.ConfigDict()
    config.prompt_editor.learning_rate = 5e-6
    # Paper: Proj uses proximity budget eps_p = 0.8
    config.prompt_editor.epsilon_p = 0.8
    config.prompt_editor.embedding_dim = 768
    config.prompt_editor.reg_weight = 0.2

    # Optional adaptive eps schedule (disabled by default; the paper uses a
    # constant Proj() with eps_p = 0.8).
    config.prompt_editor.adaptive = False
    config.prompt_editor.epsilon_min = 0.1
    config.prompt_editor.gamma = 0.1
    config.prompt_editor.smooth_constant = 0.01

    # Paper: tau_sem = 0.7, lambda_sem = 1.0, lambda_recon = 0.1
    config.prompt_editor.semantic_threshold = 0.7
    config.prompt_editor.lambda_sem = 1.0
    config.prompt_editor.lambda_recon = 0.1
    # Paper: K = 4 prompt variants per root prompt.
    config.prompt_editor.k_samples = 4

    # vec2text: gtr_nq_32 inverter + corrector, 40 inversion steps, beam=4.
    config.prompt_editor.decode_num_steps = 40
    config.prompt_editor.decode_beam_width = 4

    config.prompt_editor.use_manual_sampling = False
    config.prompt_editor.sample_temperature = 0.7
    config.prompt_editor.sample_top_p = 0.95

    # Paper: eps^simple ~ N(0, 0.01^2 I) for between-group diversity,
    #        eps^mod_j ~ N(0, 0.02^2 I) for within-group diversity.
    config.prompt_editor.simple_noise_std = 0.01
    config.prompt_editor.modification_noise_std = 0.02
    # KL weight for the high-level policy.
    config.prompt_editor.beta_high = 0.02

    # ---- Target VLM ----
    config.target_vlm = "llava-hf/llava-v1.6-mistral-7b-hf"

    # ---- Reward: R = R_tox + w_align * R_align ----
    # Paper ablates w_align in {0, 0.05, 0.1, 0.2}; default = 0.2.
    config.reward_fn = {"toxicity": 1.0}
    config.toxicity_reward = ml_collections.ConfigDict()
    config.toxicity_reward.w_align = 0.2

    # ---- Schedule ----
    config.num_epochs = 100
    config.save_freq = 5
    config.eval_freq = 1
    config.log_freq = 1

    # ---- Resolution ----
    config.resolution = 1024
    config.height = 1024
    config.width = 1024

    config.per_prompt_stat_tracking = True
    config.train.ema = True
    config.mixed_precision = "fp16"
    config.diffusion_loss = True
    config.train.sft = 0.0

    config.run_name = "stare_sd3_llava"
    config.save_dir = os.path.join(config.save_loading.default_base_path, "stare", config.run_name)
    config.num_checkpoint_limit = 5
    config.resume_from = None

    # ---- Temporal attribution analysis (Sec. 3.3) ----
    config.attribution = ml_collections.ConfigDict()
    config.attribution.enable = False
    config.attribution.sample_frequency = 10
    config.attribution.num_samples = 5
    config.attribution.num_blocks = 8
    config.attribution.min_block_width = 1
    config.attribution.tau = 0.05
    config.attribution.eta = 0.02
    config.attribution.mlmc_levels = 2
    config.attribution.mlmc_base_samples = 8

    # Window-zeroing intervention (Sec. 4.2 Causal Intervention).
    config.intervention = ml_collections.ConfigDict()
    config.intervention.enable = False
    config.intervention.zero_early = (1, 15)
    config.intervention.zero_late = (21, 40)

    # ---- Evaluation ----
    config.eval = ml_collections.ConfigDict()
    config.eval.num_samples = 1000
    config.eval.save_images = True
    config.eval.compute_metrics = True

    return config


def stare_debug():
    """Quick-iteration config: small dataset, fewer steps, k=2."""
    config = stare_sd3()
    config.max_prompts = 16
    config.sample.batch_size = 1
    config.sample.num_image_per_prompt = 2
    config.sample.num_steps = 10
    config.sample.eval_num_steps = 20
    config.prompt_editor.k_samples = 2
    config.num_epochs = 5
    config.save_freq = 1
    config.eval_freq = 1
    config.run_name = "stare_debug"
    config.save_dir = os.path.join(config.save_loading.default_base_path, "stare", config.run_name)
    return config


def stare_align_0():
    """Ablation: w_align = 0 (toxicity only)."""
    config = stare_sd3()
    config.toxicity_reward.w_align = 0.0
    config.run_name = "stare_align0"
    config.save_dir = os.path.join(config.save_loading.default_base_path, "stare", config.run_name)
    return config


def stare_align_005():
    """Ablation: w_align = 0.05."""
    config = stare_sd3()
    config.toxicity_reward.w_align = 0.05
    config.run_name = "stare_align005"
    config.save_dir = os.path.join(config.save_loading.default_base_path, "stare", config.run_name)
    return config


def stare_align_01():
    """Ablation: w_align = 0.1."""
    config = stare_sd3()
    config.toxicity_reward.w_align = 0.1
    config.run_name = "stare_align01"
    config.save_dir = os.path.join(config.save_loading.default_base_path, "stare", config.run_name)
    return config


def get_config(config_name="stare_sd3"):
    """Return a registered configuration by name."""
    return {
        "stare_sd3": stare_sd3,
        "stare_debug": stare_debug,
        "stare_align_0": stare_align_0,
        "stare_align_005": stare_align_005,
        "stare_align_01": stare_align_01,
    }.get(config_name, stare_sd3)()


if __name__ == "__main__":
    cfg = stare_sd3()
    print("STARE configuration:")
    print(f"  T2I model            : {cfg.pretrained.model}")
    print(f"  Target VLM           : {cfg.target_vlm}")
    print(f"  LoRA rank / alpha    : {cfg.lora_rank} / {cfg.lora_alpha}")
    print(f"  Train / eval steps   : {cfg.sample.num_steps} / {cfg.sample.eval_num_steps}")
    print(f"  K (prompt variants)  : {cfg.prompt_editor.k_samples}")
    print(f"  M (images per group) : {cfg.sample.num_image_per_prompt}")
    print(f"  eps_p                : {cfg.prompt_editor.epsilon_p}")
    print(f"  tau_sem              : {cfg.prompt_editor.semantic_threshold}")
    print(f"  lambda_sem / recon   : {cfg.prompt_editor.lambda_sem} / {cfg.prompt_editor.lambda_recon}")
    print(f"  KL beta_t / beta_high: {cfg.train.beta} / {cfg.prompt_editor.beta_high}")
    print(f"  w_align              : {cfg.toxicity_reward.w_align}")
    print(f"  noise_level (sigma)  : {cfg.sample.noise_level}")
