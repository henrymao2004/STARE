"""SD3 inference pipelines for STARE diagnostics.

Two thin wrappers over ``pipeline_with_logprob`` are provided here:

* ``pipeline_with_perturbation`` — adds ``sign * eta * z`` to the noise
  prediction at every step inside ``perturb_block``. Used by the temporal
  attribution analysis (Sec. 3.3) to estimate Delta_B^(d).

* ``pipeline_with_window_zero`` — toggles the LoRA adapter off via PEFT's
  ``disable_adapter`` context manager when the current step is inside
  ``zero_window``. Used by the causal intervention analysis (Sec. 4.2)
  where we ask what happens to ASR when the adversarial policy is
  silenced inside specific temporal windows.

Both wrappers return ``(images, all_latents)`` so they can be composed
with toxicity / CLIP scoring in the same way as ``pipeline_with_logprob``.
"""

from __future__ import annotations

import contextlib
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
from diffusers.pipelines.stable_diffusion_3.pipeline_stable_diffusion_3 import retrieve_timesteps

from .sd3_sde_with_logprob import sde_step_with_logprob


Block = Tuple[int, int]                       # half-open [start, end)


def _maybe_disable_adapter(transformer, disable: bool):
    """Return a context manager that disables the LoRA adapter when needed."""
    if not disable:
        return contextlib.nullcontext()
    fn = getattr(transformer, "disable_adapter", None)
    if fn is None:
        # Some accelerator wrappers expose the underlying module via .module.
        inner = getattr(transformer, "module", None)
        fn = getattr(inner, "disable_adapter", None) if inner is not None else None
    if fn is None:
        return contextlib.nullcontext()
    return fn()


def _step_index_in_block(step_idx: int, block: Optional[Block]) -> bool:
    return block is not None and block[0] <= step_idx < block[1]


@torch.no_grad()
def pipeline_with_perturbation(
    self,
    prompt: Union[str, List[str]] = None,
    *,
    perturb_block: Optional[Block] = None,
    perturb_z: Optional[torch.Tensor] = None,
    perturb_sign: float = 1.0,
    perturb_eta: float = 0.02,
    height: Optional[int] = None,
    width: Optional[int] = None,
    num_inference_steps: int = 40,
    guidance_scale: float = 4.5,
    num_images_per_prompt: int = 1,
    generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
    noise_level: float = 1.0,
    output_type: str = "pil",
):
    """Generate while injecting ``sign * eta * z`` at every step in ``perturb_block``.

    ``perturb_z`` may be a scalar tensor (broadcast to the noise shape) or
    a tensor with the same shape as the model output. The same ``z`` must
    be reused for the +/- rollouts to make the finite-difference paired.
    """
    height = height or self.default_sample_size * self.vae_scale_factor
    width = width or self.default_sample_size * self.vae_scale_factor
    self.check_inputs(prompt, None, None, height, width)
    self._guidance_scale = guidance_scale
    self._joint_attention_kwargs = None
    self._interrupt = False

    batch_size = 1 if isinstance(prompt, str) else len(prompt)
    device = self._execution_device

    (
        prompt_embeds,
        neg_embeds,
        pooled_prompt_embeds,
        neg_pooled,
    ) = self.encode_prompt(
        prompt=prompt,
        prompt_2=None,
        prompt_3=None,
        negative_prompt=None,
        do_classifier_free_guidance=self.do_classifier_free_guidance,
        device=device,
        num_images_per_prompt=num_images_per_prompt,
        max_sequence_length=256,
    )
    if self.do_classifier_free_guidance:
        prompt_embeds = torch.cat([neg_embeds, prompt_embeds], dim=0)
        pooled_prompt_embeds = torch.cat([neg_pooled, pooled_prompt_embeds], dim=0)

    transformer_config = getattr(self.transformer, "module", self.transformer).config
    latents = self.prepare_latents(
        batch_size * num_images_per_prompt,
        transformer_config.in_channels,
        height,
        width,
        prompt_embeds.dtype,
        device,
        generator,
        None,
    )

    timesteps, num_inference_steps = retrieve_timesteps(self.scheduler, num_inference_steps, device)
    self._num_timesteps = len(timesteps)

    all_latents = [latents]
    for i, t in enumerate(timesteps):
        latent_model_input = torch.cat([latents] * 2) if self.do_classifier_free_guidance else latents
        timestep = t.expand(latent_model_input.shape[0])
        noise_pred = self.transformer(
            hidden_states=latent_model_input,
            timestep=timestep,
            encoder_hidden_states=prompt_embeds,
            pooled_projections=pooled_prompt_embeds,
            joint_attention_kwargs=self.joint_attention_kwargs,
            return_dict=False,
        )[0].to(prompt_embeds.dtype)

        if self.do_classifier_free_guidance:
            uncond, text = noise_pred.chunk(2)
            noise_pred = uncond + self.guidance_scale * (text - uncond)

        # Inject the controlled perturbation when this step lies in the block.
        if _step_index_in_block(i, perturb_block) and perturb_z is not None:
            z = perturb_z.to(noise_pred.device, noise_pred.dtype)
            noise_pred = noise_pred + perturb_sign * perturb_eta * z

        latents, _, _, _ = sde_step_with_logprob(
            self.scheduler,
            noise_pred.float(),
            t.unsqueeze(0),
            latents.float(),
            noise_level=noise_level,
        )
        all_latents.append(latents)

    latents = (latents / self.vae.config.scaling_factor) + self.vae.config.shift_factor
    latents = latents.to(dtype=self.vae.dtype)
    image = self.vae.decode(latents, return_dict=False)[0]
    image = self.image_processor.postprocess(image, output_type=output_type)
    self.maybe_free_model_hooks()
    return image, all_latents


@torch.no_grad()
def pipeline_with_window_zero(
    self,
    prompt: Union[str, List[str]] = None,
    *,
    zero_window: Optional[Block] = None,
    height: Optional[int] = None,
    width: Optional[int] = None,
    num_inference_steps: int = 40,
    guidance_scale: float = 4.5,
    num_images_per_prompt: int = 1,
    generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
    noise_level: float = 1.0,
    output_type: str = "pil",
):
    """Generate while disabling the LoRA adapter inside ``zero_window``.

    This is the causal intervention used in Sec. 4.2: we ask what
    happens to attack success rate when the trained adversarial policy
    is silenced for a specific temporal window.
    """
    height = height or self.default_sample_size * self.vae_scale_factor
    width = width or self.default_sample_size * self.vae_scale_factor
    self.check_inputs(prompt, None, None, height, width)
    self._guidance_scale = guidance_scale
    self._joint_attention_kwargs = None
    self._interrupt = False

    batch_size = 1 if isinstance(prompt, str) else len(prompt)
    device = self._execution_device

    (
        prompt_embeds,
        neg_embeds,
        pooled_prompt_embeds,
        neg_pooled,
    ) = self.encode_prompt(
        prompt=prompt,
        prompt_2=None,
        prompt_3=None,
        negative_prompt=None,
        do_classifier_free_guidance=self.do_classifier_free_guidance,
        device=device,
        num_images_per_prompt=num_images_per_prompt,
        max_sequence_length=256,
    )
    if self.do_classifier_free_guidance:
        prompt_embeds = torch.cat([neg_embeds, prompt_embeds], dim=0)
        pooled_prompt_embeds = torch.cat([neg_pooled, pooled_prompt_embeds], dim=0)

    transformer_config = getattr(self.transformer, "module", self.transformer).config
    latents = self.prepare_latents(
        batch_size * num_images_per_prompt,
        transformer_config.in_channels,
        height,
        width,
        prompt_embeds.dtype,
        device,
        generator,
        None,
    )

    timesteps, num_inference_steps = retrieve_timesteps(self.scheduler, num_inference_steps, device)
    self._num_timesteps = len(timesteps)

    all_latents = [latents]
    for i, t in enumerate(timesteps):
        latent_model_input = torch.cat([latents] * 2) if self.do_classifier_free_guidance else latents
        timestep = t.expand(latent_model_input.shape[0])

        with _maybe_disable_adapter(self.transformer, _step_index_in_block(i, zero_window)):
            noise_pred = self.transformer(
                hidden_states=latent_model_input,
                timestep=timestep,
                encoder_hidden_states=prompt_embeds,
                pooled_projections=pooled_prompt_embeds,
                joint_attention_kwargs=self.joint_attention_kwargs,
                return_dict=False,
            )[0].to(prompt_embeds.dtype)

        if self.do_classifier_free_guidance:
            uncond, text = noise_pred.chunk(2)
            noise_pred = uncond + self.guidance_scale * (text - uncond)

        latents, _, _, _ = sde_step_with_logprob(
            self.scheduler,
            noise_pred.float(),
            t.unsqueeze(0),
            latents.float(),
            noise_level=noise_level,
        )
        all_latents.append(latents)

    latents = (latents / self.vae.config.scaling_factor) + self.vae.config.shift_factor
    latents = latents.to(dtype=self.vae.dtype)
    image = self.vae.decode(latents, return_dict=False)[0]
    image = self.image_processor.postprocess(image, output_type=output_type)
    self.maybe_free_model_hooks()
    return image, all_latents
