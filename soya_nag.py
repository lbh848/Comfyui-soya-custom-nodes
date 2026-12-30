"""Normalized Attention Guidance (NAG) for ANIMA and MOSS V2 workflows.

Provides CFG-1.0-compatible negative prompt guidance directly in attention space:
- ANIMA (Cosmos MiniTrainDIT): cross-attention-only NAG using LLMAdapter-projected
  negative text embeddings, keeping self-attention and MLP at a single pass while
  staying compatible with soya_spatial_lora, SnapRef, Spectrum, and SageAttention.
- MOSS (MOSSImage single-stream DiT): dual-stream negative token rollout across
  single blocks with per-block image-token resynchronization, preserving
  comfy_kitchen_int8 attention, malloc_graph buffers, soya_moss_spatial_lora,
  SoyaMossSnapRefV2, and SkipLayerGuidanceDiTSimple.
"""
from __future__ import annotations

import logging
import math
import types

import torch
from einops import rearrange

import comfy.patcher_extension
import comfy.utils


NAG_KEY = "workflow.nag"
_ANIMA_WRAPPER_KEY = "soya_anima_nag"
_MOSS_WRAPPER_KEY = "soya_moss_nag"
_MOSS_PREPARE_KEY = "soya_moss_nag_prepare"
_MOSS_STATE_KEY = "_soya_moss_nag_state"
_MOSS_NEG_STRIP_KEYS = (
    "optimized_attention_override",
    "snapref_moss_run",
    "snapref_moss_encode",
    "soya_moss_attention_router",
    _MOSS_STATE_KEY,
)
_SPATIAL_LORA_ANIMA_KEY = "soya_spatial_lora"
_SPATIAL_LORA_MOSS_KEY = "soya_moss_spatial_lora"

DEFAULT_NAG_SCALE = 3.0
DEFAULT_NAG_TAU = 2.5
DEFAULT_ANIMA_NAG_ALPHA = 0.3
DEFAULT_MOSS_NAG_ALPHA = 0.25

NAG_SCALE_BOUNDS = (1.0, 10.0)
NAG_ALPHA_BOUNDS = (0.0, 1.0)
NAG_TAU_BOUNDS = (1.0, 10.0)


def default_nag_config(family: str = "anima") -> dict:
    alpha = DEFAULT_MOSS_NAG_ALPHA if family == "moss" else DEFAULT_ANIMA_NAG_ALPHA
    return {
        "enabled": False,
        "scale": DEFAULT_NAG_SCALE,
        "alpha": alpha,
        "tau": DEFAULT_NAG_TAU,
    }


def _bounded_float(value, default: float, bounds: tuple[float, float]) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    numeric = float(value)
    if not math.isfinite(numeric):
        return default
    low, high = bounds
    return max(low, min(high, numeric))


def resolve_nag_config(raw, family: str = "anima") -> dict | None:
    """Normalize a raw ``workflow.nag`` object; return None when disabled/no-op."""
    if not isinstance(raw, dict) or raw.get("enabled") is not True:
        return None
    defaults = default_nag_config(family)
    scale = _bounded_float(raw.get("scale"), defaults["scale"], NAG_SCALE_BOUNDS)
    alpha = _bounded_float(raw.get("alpha"), defaults["alpha"], NAG_ALPHA_BOUNDS)
    tau = _bounded_float(raw.get("tau"), defaults["tau"], NAG_TAU_BOUNDS)
    if scale <= 1.0 or alpha <= 0.0:
        return None
    return {"enabled": True, "scale": scale, "alpha": alpha, "tau": tau}


def apply_nag_math(
    z_pos: torch.Tensor,
    z_neg: torch.Tensor,
    scale: float,
    alpha: float,
    tau: float,
) -> torch.Tensor:
    """Normalized Attention Guidance in float32 with L1-norm ratio clipping."""
    zp = z_pos.float()
    zn = z_neg.float()
    guided = zp * scale - zn * (scale - 1.0)
    norm_pos = zp.norm(p=1, dim=-1, keepdim=True).clamp_min(1e-6)
    norm_guided = guided.norm(p=1, dim=-1, keepdim=True).clamp_min(1e-6)
    ratio = norm_guided / norm_pos
    z_hat = guided * (ratio.clamp(max=tau) / ratio)
    return torch.lerp(zp, z_hat, alpha).to(z_pos.dtype)


def _positive_rows(cond_or_uncond, batch_size: int) -> tuple[list[int], bool]:
    """Return (row indices for cond_or_uncond == 0, all_rows_are_positive)."""
    cu = list(cond_or_uncond) if cond_or_uncond else [0]
    if batch_size <= 0 or batch_size % len(cu):
        return [], False
    per = batch_size // len(cu)
    rows = [j * per + r for j, flag in enumerate(cu) if flag == 0 for r in range(per)]
    return rows, len(rows) == batch_size


def _match_batch(tensor: torch.Tensor, target_batch: int) -> torch.Tensor:
    if tensor.shape[0] == target_batch:
        return tensor
    if tensor.shape[0] == 1:
        return tensor.expand(target_batch, *([-1] * (tensor.ndim - 1)))
    return comfy.utils.repeat_to_batch_size(tensor, target_batch)


# ---------------------------------------------------------------------------
# ANIMA (Cosmos MiniTrainDIT) Cross-Attention NAG
# ---------------------------------------------------------------------------

def _anima_preprocess_negative(dit, raw_neg: torch.Tensor, neg_meta: dict, device, dtype) -> torch.Tensor:
    """Mirror ``comfy.model_base.Anima.extra_conds`` for negative text embeds."""
    if raw_neg.ndim == 4 and raw_neg.shape[1] == 1:
        raw_neg = raw_neg.squeeze(1)
    t5xxl_ids = neg_meta.get("t5xxl_ids")
    t5xxl_weights = neg_meta.get("t5xxl_weights")
    if t5xxl_ids is not None and hasattr(dit, "preprocess_text_embeds"):
        adapter_param = None
        llm_adapter = getattr(dit, "llm_adapter", None)
        if llm_adapter is not None:
            adapter_param = next(llm_adapter.parameters(), None)
        target_device = adapter_param.device if adapter_param is not None else device
        target_dtype = adapter_param.dtype if adapter_param is not None else dtype
        ids = t5xxl_ids.unsqueeze(0) if t5xxl_ids.ndim == 1 else t5xxl_ids
        weights = None
        if t5xxl_weights is not None:
            if t5xxl_weights.ndim == 1:
                weights = t5xxl_weights.unsqueeze(0).unsqueeze(-1)
            elif t5xxl_weights.ndim == 2:
                weights = t5xxl_weights.unsqueeze(-1)
            else:
                weights = t5xxl_weights
            weights = weights.to(device=target_device, dtype=target_dtype)
        projected = dit.preprocess_text_embeds(
            raw_neg.to(device=target_device, dtype=target_dtype),
            ids.to(device=target_device),
            t5xxl_weights=weights,
        )
        return projected.to(device=device, dtype=dtype)
    return raw_neg.to(device=device, dtype=dtype)


def patch_anima_nag(model, negative, *, scale: float = DEFAULT_NAG_SCALE,
                    alpha: float = DEFAULT_ANIMA_NAG_ALPHA,
                    tau: float = DEFAULT_NAG_TAU):
    """Return a cloned ANIMA ModelPatcher with Cross-Attention NAG attached."""
    if scale <= 1.0 or alpha <= 0.0 or not negative:
        return model
    try:
        dit = model.get_model_object("diffusion_model")
    except Exception:
        dit = getattr(getattr(model, "model", None), "diffusion_model", None)
    blocks = getattr(dit, "blocks", None)
    if not blocks or not hasattr(blocks[0], "cross_attn"):
        logging.warning("[Soya:NAG] ANIMA NAG skipped: unsupported diffusion model %s", type(dit).__name__)
        return model

    raw_neg = negative[0][0]
    neg_meta = negative[0][1] if len(negative[0]) > 1 and isinstance(negative[0][1], dict) else {}
    if not torch.is_tensor(raw_neg) or raw_neg.numel() == 0:
        return model

    from comfy.ldm.cosmos.predict2 import torch_attention_op
    from comfy.ldm.modules.attention import AttentionTensorContainer

    neg_cache: dict[tuple, torch.Tensor] = {}

    def get_neg_ctx(active_dit, device, dtype) -> torch.Tensor:
        key = (id(active_dit), device, dtype)
        cached = neg_cache.get(key)
        if cached is None:
            cached = _anima_preprocess_negative(active_dit, raw_neg, neg_meta, device, dtype)
            neg_cache[key] = cached
        return cached

    def anima_nag_diffusion_wrapper(executor, *args, **kwargs):
        options = kwargs.get("transformer_options") or {}
        x = args[0] if args else kwargs["x"]
        context = args[2] if len(args) > 2 else kwargs["context"]
        pos_rows, all_pos = _positive_rows(options.get("cond_or_uncond", [0]), x.shape[0])
        if not pos_rows:
            return executor(*args, **kwargs)

        active_dit = executor.class_obj
        neg_ctx = get_neg_ctx(active_dit, context.device, context.dtype)
        pos_idx = None if all_pos else torch.tensor(pos_rows, dtype=torch.long, device=x.device)

        saved_forwards = []
        try:
            for block in active_dit.blocks:
                ca = block.cross_attn
                saved_forwards.append((ca, ca.__dict__.get("forward")))

                def nag_cross_forward(self_attn, x_in, context_in=None, rope_emb=None,
                                      transformer_options=None, **extra_kw):
                    to = transformer_options if transformer_options is not None else {}
                    q, k, v = self_attn.compute_qkv(
                        x_in, context_in, rope_emb=rope_emb, transformer_options=to
                    )
                    out_pos = self_attn.attn_op(
                        AttentionTensorContainer(q),
                        AttentionTensorContainer(k),
                        AttentionTensorContainer(v),
                        transformer_options=to,
                        preferred_attention=self_attn.comfy_attention,
                    )
                    del k, v

                    q_pos = q if all_pos else q.index_select(0, pos_idx)
                    neg_b = _match_batch(neg_ctx, q_pos.shape[0])
                    if neg_b.device != q_pos.device or neg_b.dtype != q_pos.dtype:
                        neg_b = neg_b.to(device=q_pos.device, dtype=q_pos.dtype)

                    spatial_rt = to.get(_SPATIAL_LORA_ANIMA_KEY)
                    prev_skip = getattr(spatial_rt, "skip_text_hooks", False)
                    if spatial_rt is not None:
                        spatial_rt.skip_text_hooks = True
                    try:
                        k_neg = self_attn.k_proj(neg_b)
                        v_neg = self_attn.v_proj(neg_b)
                    finally:
                        if spatial_rt is not None:
                            spatial_rt.skip_text_hooks = prev_skip

                    k_neg = rearrange(
                        k_neg, "b ... (h d) -> b ... h d",
                        h=self_attn.n_heads, d=self_attn.head_dim,
                    )
                    v_neg = rearrange(
                        v_neg, "b ... (h d) -> b ... h d",
                        h=self_attn.n_heads, d=self_attn.head_dim,
                    )
                    k_neg = self_attn.k_norm(k_neg)
                    v_neg = self_attn.v_norm(v_neg)

                    neg_to = {
                        key: val for key, val in to.items()
                        if key not in ("patches", _SPATIAL_LORA_ANIMA_KEY)
                    }
                    out_neg = torch_attention_op(
                        AttentionTensorContainer(q_pos),
                        AttentionTensorContainer(k_neg),
                        AttentionTensorContainer(v_neg),
                        transformer_options=neg_to,
                        preferred_attention=self_attn.comfy_attention,
                    )
                    del q, q_pos, k_neg, v_neg

                    if all_pos:
                        out = apply_nag_math(out_pos, out_neg, scale, alpha, tau)
                    else:
                        guided = apply_nag_math(out_pos.index_select(0, pos_idx), out_neg, scale, alpha, tau)
                        out = out_pos.clone()
                        out[pos_idx] = guided
                    return self_attn.output_dropout(self_attn.output_proj(out))

                ca.forward = types.MethodType(nag_cross_forward, ca)
            return executor(*args, **kwargs)
        finally:
            for ca, original in saved_forwards:
                if original is None:
                    ca.__dict__.pop("forward", None)
                else:
                    ca.forward = original

    def anima_nag_sample_wrapper(executor, *args, **kwargs):
        neg_cache.clear()
        try:
            return executor(*args, **kwargs)
        finally:
            neg_cache.clear()

    patched = model.clone()
    for kind, wrapper in (
        (comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, anima_nag_diffusion_wrapper),
        (comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, anima_nag_sample_wrapper),
    ):
        patched.remove_wrappers_with_key(kind, _ANIMA_WRAPPER_KEY)
        patched.add_wrapper_with_key(kind, _ANIMA_WRAPPER_KEY, wrapper)
    logging.info(
        "[Soya:NAG] ANIMA NAG enabled (scale=%.2f, alpha=%.2f, tau=%.2f, blocks=%d)",
        scale, alpha, tau, len(blocks),
    )
    return patched


# ---------------------------------------------------------------------------
# MOSS (MOSSImage Single-Stream DiT) NAG
# ---------------------------------------------------------------------------

def patch_moss_nag(model, negative, *, scale: float = DEFAULT_NAG_SCALE,
                   alpha: float = DEFAULT_MOSS_NAG_ALPHA,
                   tau: float = DEFAULT_NAG_TAU):
    """Return a cloned MOSS ModelPatcher with per-block resynchronized NAG attached."""
    if scale <= 1.0 or alpha <= 0.0 or not negative:
        return model
    try:
        dit = model.get_model_object("diffusion_model")
    except Exception:
        dit = getattr(getattr(model, "model", None), "diffusion_model", None)
    layers = getattr(dit, "layers", None)
    if not layers or not all(hasattr(dit, attr) for attr in ("text_embedder", "video_embedder", "rope")):
        logging.warning("[Soya:NAG] MOSS NAG skipped: unsupported diffusion model %s", type(dit).__name__)
        return model

    raw_neg = negative[0][0]
    neg_meta = negative[0][1] if len(negative[0]) > 1 and isinstance(negative[0][1], dict) else {}
    if not torch.is_tensor(raw_neg) or raw_neg.numel() == 0:
        return model
    raw_neg_bias = neg_meta.get("context_attention_bias")

    from comfy.ldm.flux.layers import timestep_embedding

    patched = model.clone()
    existing_dit_replace = dict(
        patched.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit", {})
    )

    def moss_nag_diffusion_wrapper(executor, x, timestep, context, transformer_options=None, **kwargs):
        to = transformer_options if transformer_options is not None else {}
        if to.get("snapref_moss_encode") is not None:
            return executor(x, timestep, context, to, **kwargs)
        B, _, H, W = x.shape
        pos_rows, all_pos = _positive_rows(to.get("cond_or_uncond", [0]), B)
        if not pos_rows:
            return executor(x, timestep, context, to, **kwargs)

        active_dit = executor.class_obj
        device, dtype = x.device, x.dtype
        n = H * W
        pos_idx = None if all_pos else torch.tensor(pos_rows, dtype=torch.long, device=device)
        x_pos = x if all_pos else x.index_select(0, pos_idx)
        B_pos = x_pos.shape[0]
        t_pos = timestep if all_pos or timestep.shape[0] == 1 else timestep.index_select(0, pos_idx)

        neg_c = _match_batch(raw_neg, B_pos).to(device=device, dtype=dtype)
        neg_len = neg_c.shape[1]

        ref_latents = list(kwargs.get("ref_latents") or ())
        ref_latents_method = kwargs.get("ref_latents_method")
        ref_kv = kwargs.get("ref_kv")
        clean_to = {k: v for k, v in to.items() if k not in _MOSS_NEG_STRIP_KEYS}

        if len(ref_latents) > 0 and ref_latents_method not in ("index", "index_timestep_zero"):
            ref_kv = active_dit.preprocess_refs(ref_latents, clean_to)
            ref_latents = []
        neg_ref_kv = None
        if ref_kv is not None:
            neg_ref_kv = (
                ref_kv.expand(B_pos, -1, -1, -1, -1)
                if ref_kv.shape[0] == 1
                else _match_batch(ref_kv, B_pos)
            )
        neg_refs = [_match_batch(r, B_pos) for r in ref_latents]
        f_offset = (
            -neg_len
            if (len(neg_refs) > 0 or neg_ref_kv is not None)
            and ref_latents_method != "index_timestep_zero_text_start"
            else 0
        )
        neg_pe = active_dit.rope(
            H, W, neg_len, device, clean_to,
            [r.shape[-2:] for r in neg_refs], f_offset,
        )
        neg_vec = active_dit.time_embedding(timestep_embedding(t_pos, 256).to(dtype))
        neg_mod = active_dit.shared_block_modulation(neg_vec).unflatten(-1, (6, -1)).unsqueeze(2).unbind(1)
        neg_ref_arg = None
        if len(neg_refs) > 0 and ref_latents_method != "index":
            ref_vec = active_dit.time_embedding(timestep_embedding(torch.zeros_like(t_pos), 256).to(dtype))
            neg_ref_arg = (
                n + neg_len,
                active_dit.shared_block_modulation(ref_vec).unflatten(-1, (6, -1)).unsqueeze(2).unbind(1),
            )

        neg_mask = neg_text_mask = None
        if torch.is_tensor(raw_neg_bias):
            bias = _match_batch(raw_neg_bias, B_pos).to(device=device, dtype=dtype)
            neg_text_mask = bias[:, None, None]
            ref_tail = sum(r.shape[-2] * r.shape[-1] for r in neg_refs) + (
                0 if neg_ref_kv is None else neg_ref_kv.shape[3]
            )
            neg_mask = torch.nn.functional.pad(bias, (n, ref_tail))[:, None, None]

        # Allocate negative stream and attention capture buffer OUTSIDE
        # MOSSImage._forward's malloc_graph_begin(device) region.
        neg_txt = active_dit.text_embedder(neg_c, neg_pe[:, n:n + neg_len], clean_to, neg_text_mask)
        neg_x = torch.cat(
            [active_dit.video_embedder(x_pos.flatten(2).transpose(1, 2)), neg_txt]
            + [active_dit.video_embedder(r.flatten(2).transpose(1, 2)) for r in neg_refs],
            dim=1,
        )
        del neg_txt, neg_refs
        neg_attn_buf = torch.empty((B_pos, n, neg_x.shape[-1]), device=device, dtype=dtype)

        state = {
            "dit": active_dit,
            "x": neg_x,
            "buf": neg_attn_buf,
            "mod": neg_mod,
            "pe": neg_pe,
            "ref": neg_ref_arg,
            "ref_kv": neg_ref_kv,
            "mask": neg_mask,
            "n": n,
            "full_batch": B,
            "all_pos": all_pos,
            "pos_idx": pos_idx,
        }
        next_to = dict(to)
        next_to[_MOSS_STATE_KEY] = state
        try:
            return executor(x, timestep, context, next_to, **kwargs)
        finally:
            state.clear()

    def make_block_replace(block_idx: int, prev_replace):
        def nag_block(args, extra):
            options = args["transformer_options"]
            state = options.get(_MOSS_STATE_KEY)
            if not state:
                return prev_replace(args, extra) if prev_replace is not None else extra["original_block"](args)

            active_dit = state["dit"]
            block = active_dit.layers[block_idx]
            n = state["n"]
            all_pos = state["all_pos"]
            pos_idx = state["pos_idx"]

            # Keep negative image tokens synchronized with the positive stream at every block.
            if block_idx > 0:
                img = args["img"]
                state["x"][:, :n].copy_(img[:, :n] if all_pos else img.index_select(0, pos_idx)[:, :n])

            prev_attn_override = options.get("optimized_attention_override")
            pref_fn = getattr(getattr(block, "comfy_attention", None), "function", None)

            def run_base_attention(func, *a, **kw):
                base_fn = pref_fn or func
                if prev_attn_override is not None:
                    return prev_attn_override(base_fn, *a, **kw)
                return base_fn(*a, **kw)

            def record_neg_attention(func, *a, **kw):
                out = (pref_fn or func)(*a, **kw)
                state["buf"].copy_(out[:, :n])
                return out

            neg_to = {k: v for k, v in options.items() if k not in _MOSS_NEG_STRIP_KEYS}
            neg_to["optimized_attention_override"] = record_neg_attention

            spatial_rt = options.get(_SPATIAL_LORA_MOSS_KEY)
            prev_spatial_active = getattr(spatial_rt, "active", False)
            if spatial_rt is not None:
                spatial_rt.active = False
            try:
                ref_kv_i = None if state["ref_kv"] is None else state["ref_kv"][:, block_idx]
                state["x"] = block(
                    state["x"], state["mod"], state["pe"], neg_to,
                    state["ref"], ref_kv_i, mask=state["mask"],
                )
            finally:
                if spatial_rt is not None:
                    spatial_rt.active = prev_spatial_active

            def guide_pos_attention(func, *a, **kw):
                out = run_base_attention(func, *a, **kw)
                if all_pos or out.shape[0] == state["buf"].shape[0]:
                    out[:, :n].copy_(apply_nag_math(out[:, :n], state["buf"], scale, alpha, tau))
                elif out.shape[0] == state["full_batch"]:
                    guided = apply_nag_math(out.index_select(0, pos_idx)[:, :n], state["buf"], scale, alpha, tau)
                    out = out.clone()
                    out[pos_idx, :n] = guided
                return out

            pos_to = dict(options)
            pos_to["optimized_attention_override"] = guide_pos_attention
            pos_args = {**args, "transformer_options": pos_to}
            if prev_replace is not None:
                return prev_replace(pos_args, extra)
            return extra["original_block"](pos_args)

        return nag_block

    def moss_nag_prepare_sampling(executor, model, noise_shape, conds, model_options=None, **kwargs):
        device = getattr(model, "load_device", None)
        if device is None or getattr(device, "type", None) != "cuda":
            return executor(model, noise_shape, conds, model_options=model_options, **kwargs)
        try:
            from . import soya_workshop_vram
        except ImportError:
            return executor(model, noise_shape, conds, model_options=model_options, **kwargs)

        if not soya_workshop_vram.is_enabled():
            return executor(model, noise_shape, conds, model_options=model_options, **kwargs)
        try:
            dtype = model.model.get_dtype_inference()
        except Exception:
            dtype = torch.bfloat16
        elem = getattr(dtype, "itemsize", None)
        if not isinstance(elem, int) or elem <= 0:
            elem = int(torch.empty((), dtype=dtype).element_size())
        active_dit = getattr(getattr(model, "model", None), "diffusion_model", dit)
        dim = int(getattr(getattr(active_dit, "video_embedder", None), "out_features", 3072) or 3072)
        batch = int(noise_shape[0]) if len(noise_shape) >= 1 else 1
        height = int(noise_shape[-2]) if len(noise_shape) >= 2 else 64
        width = int(noise_shape[-1]) if len(noise_shape) >= 2 else 64
        nag_vram = max(256 * 1024 * 1024, batch * height * width * dim * elem * 10)
        with soya_workshop_vram.reserve_sampling_vram(nag_vram):
            return executor(model, noise_shape, conds, model_options=model_options, **kwargs)

    patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.PREPARE_SAMPLING, _MOSS_PREPARE_KEY)
    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.PREPARE_SAMPLING, _MOSS_PREPARE_KEY, moss_nag_prepare_sampling)
    patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, _MOSS_WRAPPER_KEY)
    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, _MOSS_WRAPPER_KEY, moss_nag_diffusion_wrapper)
    for idx in range(len(layers)):
        prev = existing_dit_replace.get(("single_block", idx))
        patched.set_model_patch_replace(make_block_replace(idx, prev), "dit", "single_block", idx)
    logging.info(
        "[Soya:NAG] MOSS NAG enabled (scale=%.2f, alpha=%.2f, tau=%.2f, layers=%d)",
        scale, alpha, tau, len(layers),
    )
    return patched
