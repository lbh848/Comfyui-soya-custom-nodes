"""Block-swap SDXL pipeline for low-VRAM bf16 See-through inference.

Adapted from shitagaki-lab/see-through (Apache-2.0) with package-relative imports.
"""
from __future__ import annotations

from typing import List, Optional, Union

import numpy as np
import torch
from diffusers.pipelines.stable_diffusion_xl.pipeline_stable_diffusion_xl_img2img import (
    CLIPImageProcessor,
    CLIPVisionModelWithProjection,
    rescale_noise_cfg,
    retrieve_timesteps,
)
from diffusers.utils.torch_utils import randn_tensor

from .modules.layerdiffuse.diffusers_kdiffusion_sdxl import (
    KDiffusionStableDiffusionXLPipeline,
    LayerdiffPipelineOutput,
)
from .modules.layerdiffuse.layerdiff3d import UNetFrameConditionModel
from .modules.layerdiffuse.vae import vae_encode
from .utils.torch_utils import img2tensor


class KDiffusionStableDiffusionXLPipelineBlockSwap(KDiffusionStableDiffusionXLPipeline):
    def __init__(
        self,
        vae,
        text_encoder,
        tokenizer,
        text_encoder_2,
        tokenizer_2,
        unet,
        scheduler=None,
        trans_vae=None,
        tag_list=None,
        image_encoder: CLIPVisionModelWithProjection = None,
        feature_extractor: CLIPImageProcessor = None,
        requires_aesthetics_score: bool = False,
        force_zeros_for_empty_prompt: bool = True,
        add_watermarker: Optional[bool] = None,
    ):
        super().__init__(
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            text_encoder_2=text_encoder_2,
            tokenizer_2=tokenizer_2,
            unet=unet,
            scheduler=scheduler,
            trans_vae=trans_vae,
            tag_list=tag_list,
            image_encoder=image_encoder,
            feature_extractor=feature_extractor,
            requires_aesthetics_score=requires_aesthetics_score,
            force_zeros_for_empty_prompt=force_zeros_for_empty_prompt,
            add_watermarker=add_watermarker,
        )
        self.to(dtype=torch.bfloat16)
        if hasattr(self, "text_encoder") and self.text_encoder is not None:
            self.text_encoder.to(device="cpu")
        if hasattr(self, "text_encoder_2") and self.text_encoder_2 is not None:
            self.text_encoder_2.to(device="cpu")
        self.blockswap_enabled = False
        self.blockswap_device = torch.device("cuda")
        self._blockswap_hooks = []

    @property
    def device(self) -> torch.device:
        if self.blockswap_enabled:
            return self.blockswap_device
        return self.unet.device

    def enable_blockswap(self, device: str = "cuda"):
        self.blockswap_device = torch.device(device)
        self.blockswap_enabled = True
        unet = self.unet
        blocks = []
        for attr in (
            "conv_in",
            "time_proj",
            "time_embedding",
            "class_embedding",
            "add_embedding",
            "add_time_proj",
            "encoder_hid_proj",
        ):
            mod = getattr(unet, attr, None)
            if mod is not None:
                blocks.append(mod)
        for seq_attr in ("down_blocks", "up_blocks", "group_embeds", "group_embeds2"):
            seq = getattr(unet, seq_attr, None)
            if seq is not None:
                blocks.extend(seq)
        if getattr(unet, "mid_block", None) is not None:
            blocks.append(unet.mid_block)
        for attr in ("conv_norm_out", "conv_act", "conv_out"):
            mod = getattr(unet, attr, None)
            if mod is not None:
                blocks.append(mod)

        for block in blocks:
            if block is not None:
                block.to("cpu")
                h_pre = block.register_forward_pre_hook(self._blockswap_pre_hook)
                h_post = block.register_forward_hook(self._blockswap_post_hook)
                self._blockswap_hooks.extend([h_pre, h_post])

        if getattr(self, "vae", None) is not None:
            self.vae.to(dtype=torch.bfloat16, device="cpu")
        if getattr(self, "trans_vae", None) is not None:
            self.trans_vae.to(dtype=torch.bfloat16, device="cpu")

    def _blockswap_pre_hook(self, module, inputs):
        module.to(self.blockswap_device)

        def _to_device(obj):
            if isinstance(obj, torch.Tensor):
                return obj.to(self.blockswap_device)
            if isinstance(obj, list):
                return [_to_device(x) for x in obj]
            if isinstance(obj, tuple):
                return tuple(_to_device(x) for x in obj)
            if isinstance(obj, dict):
                return {k: _to_device(v) for k, v in obj.items()}
            return obj

        return tuple(_to_device(x) for x in inputs)

    def _blockswap_post_hook(self, module, inputs, output):
        module.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return output

    def disable_blockswap(self):
        self.blockswap_enabled = False
        for hook in self._blockswap_hooks:
            hook.remove()
        self._blockswap_hooks = []

    @torch.inference_mode()
    def __call__(
        self,
        initial_latent: torch.FloatTensor = None,
        strength: float = 1.0,
        num_inference_steps: int = 25,
        guidance_scale: float = 5.0,
        batch_size: Optional[int] = 1,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        prompt_embeds: Optional[torch.FloatTensor] = None,
        negative_prompt_embeds: Optional[torch.FloatTensor] = None,
        pooled_prompt_embeds: Optional[torch.FloatTensor] = None,
        negative_pooled_prompt_embeds: Optional[torch.FloatTensor] = None,
        c_concat=None,
        prompt=None,
        negative_prompt=None,
        show_progress: bool = True,
        fullpage=None,
        group_index=None,
        step_callback=None,
    ):
        device = self.blockswap_device if self.blockswap_enabled else self.unet.device
        dtype = torch.bfloat16
        page_alpha = None
        if fullpage is not None:
            self.vae.to(device=device, dtype=dtype)
            if self.trans_vae is not None:
                self.trans_vae.to(device=device, dtype=dtype)
            page_alpha = img2tensor(fullpage[..., -1] / 255.0, device=device, dtype=self.vae.dtype)[0][..., None]
            fullpage_rgb = fullpage[..., :3]
            c_concat_np = np.concatenate([np.full_like(fullpage_rgb[..., :1], fill_value=255), fullpage_rgb], axis=2)
            c_concat_t = img2tensor(c_concat_np, normalize=True).to(device=device, dtype=self.vae.dtype)
            c_concat = vae_encode(self.vae, self.trans_vae.encoder, c_concat_t, use_offset=False).to(
                device=device, dtype=dtype
            )
            if self.blockswap_enabled:
                self.vae.to("cpu")
                if self.trans_vae is not None:
                    self.trans_vae.to("cpu")
                torch.cuda.empty_cache()

        assert c_concat is not None
        c_concat = c_concat.to(device)
        self._guidance_scale = guidance_scale
        is_3d = isinstance(self.unet, UNetFrameConditionModel)
        lh, lw = c_concat.shape[-2:]

        num_frames = 1
        if is_3d:
            if prompt is not None:
                num_frames = len(prompt)
            if prompt_embeds is not None:
                num_frames = len(prompt_embeds)

        if initial_latent is None:
            initial_latent = torch.zeros((batch_size, 4, lh, lw), device=device, dtype=dtype)
        else:
            initial_latent = initial_latent.to(device)

        if is_3d and c_concat.ndim == 4:
            c_concat = c_concat[:, None].expand(-1, num_frames, -1, -1, -1)
        if is_3d and initial_latent.ndim == 4:
            initial_latent = initial_latent[:, None].expand(-1, num_frames, -1, -1, -1)

        is_te1_available = getattr(self, "text_encoder", None) is not None and next(self.text_encoder.parameters(), None) is not None
        is_te2_available = getattr(self, "text_encoder_2", None) is not None and next(self.text_encoder_2.parameters(), None) is not None
        if prompt is not None:
            if self.blockswap_enabled and is_te1_available and is_te2_available:
                self.text_encoder.to(device)
                self.text_encoder_2.to(device)
            prompt_embeds, pooled_prompt_embeds = self.encode_cropped_prompt_77tokens_cached(prompt)
            if self.blockswap_enabled and is_te1_available and is_te2_available:
                self.text_encoder.to("cpu")
                self.text_encoder_2.to("cpu")

        if negative_prompt is not None and self.do_classifier_free_guidance:
            if self.blockswap_enabled and is_te1_available and is_te2_available:
                self.text_encoder.to(device)
                self.text_encoder_2.to(device)
            negative_prompt_embeds, negative_pooled_prompt_embeds = self.encode_cropped_prompt_77tokens(negative_prompt)
            if self.blockswap_enabled and is_te1_available and is_te2_available:
                self.text_encoder.to("cpu")
                self.text_encoder_2.to("cpu")

        noise = randn_tensor(initial_latent[:, [0]].shape, generator=generator, device=device, dtype=dtype).expand(
            -1, num_frames, -1, -1, -1
        )
        height = lh * self.vae_scale_factor
        width = lw * self.vae_scale_factor
        add_time_ids = torch.tensor([[height, width, 0, 0, height, width]], dtype=dtype, device=device).expand(
            (prompt_embeds.shape[0], -1)
        )
        add_time_ids = add_time_ids.repeat(batch_size, 1)
        prompt_embeds = prompt_embeds.repeat(batch_size, 1, 1)
        pooled_prompt_embeds = pooled_prompt_embeds.repeat(batch_size, 1)

        if negative_prompt_embeds is not None:
            negative_prompt_embeds = negative_prompt_embeds.repeat(batch_size, 1, 1)
            negative_pooled_prompt_embeds = negative_pooled_prompt_embeds.repeat(batch_size, 1)

        timesteps, num_inference_steps = retrieve_timesteps(
            self.scheduler, num_inference_steps, device, timesteps=None, sigmas=None
        )
        latents = noise * self.scheduler.init_noise_sigma

        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for i, t in enumerate(timesteps):
                latent_model_input = torch.cat([latents] * 2) if self.do_classifier_free_guidance else latents
                latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)
                if negative_pooled_prompt_embeds is not None:
                    concated_prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
                    added_cond_kwargs = {
                        "text_embeds": torch.cat([negative_pooled_prompt_embeds, pooled_prompt_embeds], dim=0),
                        "time_ids": torch.cat([add_time_ids, add_time_ids], dim=0),
                    }
                else:
                    concated_prompt_embeds = prompt_embeds
                    added_cond_kwargs = {"text_embeds": pooled_prompt_embeds, "time_ids": add_time_ids}

                if self.blockswap_enabled:
                    for seq_attr in ("group_embeds", "group_embeds2"):
                        seq = getattr(self.unet, seq_attr, None)
                        if seq is not None:
                            for g in seq:
                                g.to(device)

                noise_pred = self.unet(
                    torch.cat([latent_model_input, c_concat], dim=-3).to(device),
                    t,
                    encoder_hidden_states=concated_prompt_embeds.to(device),
                    added_cond_kwargs={k: v.to(device) for k, v in added_cond_kwargs.items()},
                    return_dict=False,
                    group_index=group_index,
                )[0]

                if self.blockswap_enabled:
                    self.unet.to("cpu")
                    for seq_attr in ("group_embeds", "group_embeds2"):
                        seq = getattr(self.unet, seq_attr, None)
                        if seq is not None:
                            for g in seq:
                                g.to("cpu")

                if self.do_classifier_free_guidance:
                    noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                    noise_pred = noise_pred_uncond + self.guidance_scale * (noise_pred_text - noise_pred_uncond)
                    if self.guidance_rescale > 0.0:
                        noise_pred = rescale_noise_cfg(noise_pred, noise_pred_text, guidance_rescale=self.guidance_rescale)

                latents_dtype = latents.dtype
                latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
                if latents.dtype != latents_dtype:
                    latents = latents.to(latents_dtype)

                if i == len(timesteps) - 1 or (i + 1) % self.scheduler.order == 0:
                    progress_bar.update()
                if step_callback is not None:
                    step_callback(i + 1, len(timesteps))

        if latents.ndim == 5:
            latents = latents[0]
        if self.trans_vae is None:
            return latents

        self.vae.to(dtype=dtype, device=device)
        self.trans_vae.to(dtype=dtype, device=device)
        if fullpage is not None and page_alpha is not None:
            page_alpha = page_alpha.to(device)
        latents = latents.to(dtype=self.trans_vae.dtype, device=device) / self.vae.config.scaling_factor

        vis_list = []
        res_list = []
        for latent in latents:
            result_list, vis_list_batch = self.trans_vae.decoder(self.vae, latent[None], mask=page_alpha)
            vis_list += vis_list_batch
            res_list += result_list

        if self.blockswap_enabled:
            self.vae.to("cpu")
            self.trans_vae.to("cpu")
            torch.cuda.empty_cache()

        return LayerdiffPipelineOutput(images=res_list, vis_list=vis_list)
