"""Causal prefix state caching and vectorized DeltaNet encoding for Qwen3.5 MOSS CLIP.

In 1-step MOSS balloon scouting, Pass 1 encodes the balloon-free layout prefix
and Pass 2 appends ``label == "text"`` items at the end of ``moss.items``.
Because Qwen3.5-9B is strictly causal across all 32 layers (24 GatedDeltaNet
linear-attention layers + 8 GatedAttention full-attention layers), the prefix
hidden states and per-layer causal states at the boundary token are identical
between Pass 1 and Pass 2.

This module provides:
  1. ``fast_chunk_gated_delta_rule``: exact vectorized replacement for
     ComfyUI's 63-iteration Python loop in ``torch_chunk_gated_delta_rule``
     using ``torch.linalg.solve_triangular`` (~1e-8 FP32 equivalence).
  2. Single-pass prefix state capture during Pass 1 (zero extra Linear GEMMs,
     layer states stored on CPU RAM so zero VRAM is pinned during Scout DiT).
  3. Suffix-only continuation during Pass 2 from the captured CPU prefix state,
     concatenating ``[H_prefix, H_suffix]`` to produce numerically identical
     conditioning to a full Pass-2 encode.
  4. Automatic fallback to stock ``clip.encode_from_tokens_scheduled`` whenever
     the CLIP model or token structure does not match standard Qwen3.5 text
     encoding.
"""
from __future__ import annotations

import logging
import numbers
import time
from typing import Any, Optional

import torch
import torch.nn.functional as F

log = logging.getLogger("soya_moss_prefix_cache")


def fast_chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: Optional[int] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Exact chunked gated delta rule using triangular solve instead of a 63-step Python loop."""
    initial_dtype = query.dtype
    query = F.normalize(query, dim=-1)
    key = F.normalize(key, dim=-1)
    query, key, value, beta, g = (
        x.transpose(1, 2).contiguous().to(torch.float32)
        for x in (query, key, value, beta, g)
    )

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    if chunk_size is None:
        if sequence_length <= 16:
            chunk_size = 16
        elif sequence_length <= 32:
            chunk_size = 32
        else:
            chunk_size = 64

    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    if pad_size:
        query = F.pad(query, (0, 0, 0, pad_size))
        key = F.pad(key, (0, 0, 0, pad_size))
        value = F.pad(value, (0, 0, 0, pad_size))
        beta = F.pad(beta, (0, pad_size))
        g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    num_chunks = total_sequence_length // chunk_size

    query = query * (k_head_dim ** -0.5)
    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = (
        x.reshape(batch_size, num_heads, num_chunks, chunk_size, x.shape[-1])
        for x in (query, key, value, k_beta, v_beta)
    )
    g = g.reshape(batch_size, num_heads, num_chunks, chunk_size).cumsum(dim=-1)

    # Keep tril() before exp() so positive upper-triangle differences cannot overflow.
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    mask_u0 = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device),
        diagonal=0,
    )
    lower = ((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask_u0, 0.0)
    eye = torch.eye(chunk_size, dtype=lower.dtype, device=lower.device)
    attn = torch.linalg.solve_triangular(
        eye + lower,
        eye.expand_as(lower),
        upper=False,
        unitriangular=True,
    )
    del lower

    value = attn @ v_beta
    g_exp = g.exp()
    k_cumdecay = attn @ (k_beta * g_exp.unsqueeze(-1))
    del attn

    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(device=value.device, dtype=value.dtype)
    )
    core_attn_out = torch.empty_like(value)
    mask_u1 = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device),
        diagonal=1,
    )

    for i in range(num_chunks):
        q_i = query[:, :, i]
        k_i = key[:, :, i]
        v_i = value[:, :, i]
        a_i = (q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]).masked_fill_(mask_u1, 0.0)
        v_new = v_i - k_cumdecay[:, :, i] @ last_recurrent_state
        core_attn_out[:, :, i] = (q_i * g_exp[:, :, i, :, None]) @ last_recurrent_state + a_i @ v_new
        g_last = g[:, :, i, -1:]
        last_recurrent_state = (
            last_recurrent_state * g_last.exp().unsqueeze(-1)
            + (k_i * (g_last - g[:, :, i]).exp().unsqueeze(-1)).transpose(-1, -2) @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(batch_size, num_heads, total_sequence_length, v_head_dim)
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def _resolve_qwen35_components(clip) -> Optional[dict[str, Any]]:
    """Return unwrapped Qwen3.5 backbone components when ``clip`` matches standard MOSS TE."""
    raw_clip = getattr(clip, "component", clip)
    if raw_clip is None:
        return None
    if getattr(raw_clip, "layer_idx", None) is not None:
        return None
    patcher = getattr(raw_clip, "patcher", None)
    if patcher is None or getattr(patcher, "forced_hooks", None) is not None:
        return None
    cond_stage = getattr(raw_clip, "cond_stage_model", None)
    if cond_stage is None:
        return None
    clip_attr = getattr(cond_stage, "clip", None)
    clip_name = getattr(cond_stage, "clip_name", None)
    if not isinstance(clip_attr, str) or not isinstance(clip_name, str):
        return None
    sub_model = getattr(cond_stage, clip_attr, None)
    if sub_model is None:
        return None
    if (
        getattr(sub_model, "layer", None) != "last"
        or getattr(sub_model, "layer_idx", None) is not None
        or getattr(sub_model, "zero_out_masked", False)
    ):
        return None
    wrapper = getattr(sub_model, "transformer", None)
    backbone = getattr(wrapper, "model", None)
    if backbone is None:
        return None
    layers = getattr(backbone, "layers", None)
    if (
        layers is None
        or len(layers) == 0
        or not hasattr(backbone, "embed_tokens")
        or not hasattr(backbone, "compute_freqs_cis")
    ):
        return None
    for layer in layers:
        ltype = getattr(layer, "layer_type", None)
        if ltype == "linear_attention":
            if not hasattr(layer, "linear_attn") or not hasattr(layer.linear_attn, "conv1d"):
                return None
        elif ltype == "full_attention":
            if not hasattr(layer, "self_attn") or not hasattr(layer.self_attn, "rotary_dim"):
                return None
        else:
            return None
        if (
            not hasattr(layer, "input_layernorm")
            or not hasattr(layer, "post_attention_layernorm")
            or not hasattr(layer, "mlp")
        ):
            return None
    special_tokens = getattr(sub_model, "special_tokens", None) or {}
    pad_token = special_tokens.get("pad", -1)
    end_token = special_tokens.get("end", None)
    return {
        "raw_clip": raw_clip,
        "patcher": patcher,
        "cond_stage": cond_stage,
        "sub_model": sub_model,
        "backbone": backbone,
        "clip_name": clip_name,
        "pad_token": pad_token,
        "end_token": end_token,
        "return_attention_masks": bool(getattr(sub_model, "return_attention_masks", True)),
        "signature": (id(cond_stage), getattr(patcher, "patches_uuid", None)),
    }


def _extract_plain_token_ids(
    tokens: Any,
    clip_name: str,
    pad_token: int,
    end_token: Optional[int],
) -> Optional[list[int]]:
    """Extract a single unweighted, unpadded text token ID sequence or return None."""
    if not isinstance(tokens, dict) or clip_name not in tokens:
        return None
    chunks = tokens[clip_name]
    if not isinstance(chunks, (list, tuple)) or len(chunks) != 1:
        return None
    pairs = chunks[0]
    if not isinstance(pairs, (list, tuple)) or not pairs:
        return None

    cmp_token = pad_token if end_token is None else end_token
    ids: list[int] = []
    for entry in pairs:
        if not isinstance(entry, (list, tuple)) or len(entry) < 2:
            return None
        tok, weight = entry[0], entry[1]
        if isinstance(tok, bool) or not isinstance(tok, numbers.Integral):
            return None
        if float(weight) != 1.0:
            return None
        tok_int = int(tok)
        # Avoid divergence from SDClipModel.process_tokens EOS/pad masking rules.
        if tok_int == pad_token or (cmp_token is not None and tok_int == cmp_token):
            return None
        ids.append(tok_int)
    return ids


def compute_common_token_prefix_len(clip, scout_tokens: Any, probe_text: str) -> int:
    """Return the exact longest common token prefix length between ``scout_tokens`` and ``probe_text``."""
    comps = _resolve_qwen35_components(clip)
    if comps is None or not probe_text:
        return 0
    scout_ids = _extract_plain_token_ids(
        scout_tokens, comps["clip_name"], comps["pad_token"], comps["end_token"],
    )
    if not scout_ids:
        return 0
    try:
        probe_tokens = comps["raw_clip"].tokenize(probe_text)
    except Exception:
        return 0
    probe_ids = _extract_plain_token_ids(
        probe_tokens, comps["clip_name"], comps["pad_token"], comps["end_token"],
    )
    if not probe_ids:
        return 0
    common = 0
    for a, b in zip(scout_ids, probe_ids):
        if a != b:
            break
        common += 1
    if common < 8 or common >= len(scout_ids):
        return 0
    return common


def _forward_linear_attn(
    lin,
    x: torch.Tensor,
    *,
    capture_prefix_len: Optional[int] = None,
    past_state: Optional[dict[str, Any]] = None,
) -> tuple[torch.Tensor, Optional[dict[str, Any]]]:
    import comfy.model_management as model_management

    batch_size, seq_len, _ = x.shape

    qkvz = lin.combined_qkvz.forward(x)
    if qkvz is NotImplemented:
        proj = lin.in_proj_qkv(x)
        z = lin.in_proj_z(x)
    else:
        proj, z = qkvz.split((lin.key_dim * 2 + lin.value_dim, lin.value_dim), dim=-1)

    mixed_qkv = proj.transpose(1, 2)  # [B, conv_dim, seq_len]
    b = lin.in_proj_b(x)
    a = lin.in_proj_a(x)

    k_minus_1 = lin.conv_kernel_size - 1
    conv_state_cap: Optional[torch.Tensor] = None
    if capture_prefix_len is not None:
        pre_conv = mixed_qkv[:, :, :capture_prefix_len]
        if pre_conv.shape[-1] < k_minus_1:
            conv_state_cap = F.pad(pre_conv, (k_minus_1 - pre_conv.shape[-1], 0))
        else:
            conv_state_cap = pre_conv[:, :, -k_minus_1:].clone()

    if past_state is not None:
        conv_state = past_state["conv_state"].to(device=mixed_qkv.device, dtype=mixed_qkv.dtype)
        conv_in = torch.cat([conv_state, mixed_qkv], dim=-1)
        mixed_qkv = F.silu(lin.conv1d(conv_in)[:, :, k_minus_1:k_minus_1 + seq_len])
        del conv_state, conv_in
    else:
        mixed_qkv = F.silu(lin.conv1d(mixed_qkv)[:, :, :seq_len])

    mixed_qkv = mixed_qkv.transpose(1, 2)  # [B, seq_len, conv_dim]
    query, key, value = mixed_qkv.split([lin.key_dim, lin.key_dim, lin.value_dim], dim=-1)
    g_decay = -model_management.cast_to_device(lin.A_log, x.device, torch.float32).exp()
    dt_bias = model_management.cast_to_device(lin.dt_bias, x.device, torch.float32)

    beta = b.sigmoid()
    g = g_decay * F.softplus(a.float() + dt_bias)
    query = query.reshape(batch_size, seq_len, lin.num_key_heads, lin.key_head_dim)
    key = key.reshape(batch_size, seq_len, lin.num_key_heads, lin.key_head_dim)
    value = value.reshape(batch_size, seq_len, lin.num_value_heads, lin.value_head_dim)
    if lin.num_value_heads != lin.num_key_heads:
        rep = lin.num_value_heads // lin.num_key_heads
        query = query.repeat_interleave(rep, dim=2)
        key = key.repeat_interleave(rep, dim=2)

    captured_state: Optional[dict[str, Any]] = None
    if capture_prefix_len is not None:
        p = int(capture_prefix_len)
        out_p, rec_state = fast_chunk_gated_delta_rule(
            query[:, :p], key[:, :p], value[:, :p],
            g=g[:, :p], beta=beta[:, :p],
            initial_state=None,
            output_final_state=True,
        )
        out_s, _ = fast_chunk_gated_delta_rule(
            query[:, p:], key[:, p:], value[:, p:],
            g=g[:, p:], beta=beta[:, p:],
            initial_state=rec_state,
            output_final_state=False,
        )
        core_attn_out = torch.cat([out_p, out_s], dim=1)
        captured_state = {
            "type": "linear",
            "conv_state": conv_state_cap.detach().to(device="cpu"),
            "recurrent_state": rec_state.detach().to(device="cpu"),
        }
        del out_p, out_s, rec_state, conv_state_cap
    elif past_state is not None:
        init_state = past_state["recurrent_state"].to(device=x.device, dtype=torch.float32)
        core_attn_out, _ = fast_chunk_gated_delta_rule(
            query, key, value,
            g=g, beta=beta,
            initial_state=init_state,
            output_final_state=False,
        )
        del init_state
    else:
        core_attn_out, _ = fast_chunk_gated_delta_rule(
            query, key, value,
            g=g, beta=beta,
            initial_state=None,
            output_final_state=False,
        )

    core_attn_out = lin.norm(
        core_attn_out.reshape(-1, lin.value_head_dim),
        z.reshape(-1, lin.value_head_dim),
    )
    output = lin.out_proj(core_attn_out.reshape(batch_size, seq_len, -1))
    return output, captured_state


def _forward_full_attn(
    attn,
    x: torch.Tensor,
    *,
    attention_mask: Optional[torch.Tensor],
    freqs_cis,
    optimized_attention,
    capture_prefix_len: Optional[int] = None,
    past_state: Optional[dict[str, Any]] = None,
) -> tuple[torch.Tensor, Optional[dict[str, Any]]]:
    from comfy.ldm.modules.attention import AttentionTensorContainer
    from comfy.text_encoders.qwen35 import apply_partial_rope

    batch_size, seq_length, _ = x.shape
    qkv = attn.combined_qkv.forward(x)
    if qkv is NotImplemented:
        qg = attn.q_proj(x)
        xk = attn.k_proj(x)
        xv = attn.v_proj(x)
    else:
        kv_size = attn.num_kv_heads * attn.head_dim
        qg, xk, xv = qkv.split((attn.inner_size * 2, kv_size, kv_size), dim=-1)

    qg = qg.view(batch_size, seq_length, attn.num_heads, attn.head_dim * 2)
    xq, gate = qg[..., :attn.head_dim], qg[..., attn.head_dim:]
    gate = gate.reshape(batch_size, seq_length, -1)

    xq = attn.q_norm(xq).transpose(1, 2)
    xk = attn.k_norm(xk.view(batch_size, seq_length, attn.num_kv_heads, attn.head_dim)).transpose(1, 2)
    xv = xv.view(batch_size, seq_length, attn.num_kv_heads, attn.head_dim).transpose(1, 2)

    xq, xk = apply_partial_rope(xq, xk, freqs_cis, attn.rotary_dim)

    captured_state: Optional[dict[str, Any]] = None
    if capture_prefix_len is not None:
        captured_state = {
            "type": "full",
            "k": xk[:, :, :capture_prefix_len, :].detach().to(device="cpu"),
            "v": xv[:, :, :capture_prefix_len, :].detach().to(device="cpu"),
        }
    elif past_state is not None:
        past_k = past_state["k"].to(device=xk.device, dtype=xk.dtype)
        past_v = past_state["v"].to(device=xv.device, dtype=xv.dtype)
        xk = torch.cat([past_k, xk], dim=2)
        xv = torch.cat([past_v, xv], dim=2)
        del past_k, past_v

    gqa_kwargs = {"enable_gqa": True} if attn.num_heads != attn.num_kv_heads else {}
    q, k, v = map(AttentionTensorContainer, (xq, xk, xv))
    del xq, xk, xv
    output = optimized_attention(
        q, k, v, attn.num_heads,
        mask=attention_mask,
        skip_reshape=True,
        preferred_attention=attn.comfy_attention,
        **gqa_kwargs,
    )
    output = output * gate.sigmoid()
    return attn.o_proj(output), captured_state


def _forward_qwen35_layers(
    backbone,
    token_ids: list[int],
    device: torch.device,
    *,
    past_len: int = 0,
    capture_prefix_len: Optional[int] = None,
    past_states: Optional[list[dict[str, Any]]] = None,
) -> tuple[torch.Tensor, Optional[list[dict[str, Any]]]]:
    import comfy.model_management as model_management
    from comfy.ldm.modules.attention import optimized_attention_for_device

    ids_tensor = torch.tensor([token_ids], device=device, dtype=torch.long)
    x = backbone.embed_tokens(ids_tensor, out_dtype=torch.float32)
    seq_len = int(x.shape[1])

    position_ids = torch.arange(past_len, past_len + seq_len, device=device).unsqueeze(0)
    freqs_cis = backbone.compute_freqs_cis(position_ids, device)

    mask = None
    if seq_len > 1:
        mask = torch.empty(seq_len, past_len + seq_len, dtype=x.dtype, device=device)
        mask.fill_(torch.finfo(x.dtype).min / 4).triu_(diagonal=past_len + 1)

    optimized_attention = optimized_attention_for_device(device, mask=mask is not None, small_input=True)

    try:
        from . import soya_workshop_vram as _workshop_vram
        workshop_active = _workshop_vram.is_enabled()
    except Exception:
        _workshop_vram = None
        workshop_active = False

    captured_states: Optional[list[dict[str, Any]]] = [] if capture_prefix_len is not None else None
    for idx, layer in enumerate(backbone.layers):
        model_management.throw_exception_if_processing_interrupted()
        if workshop_active:
            _workshop_vram.on_module_enter(layer)
        try:
            layer_past = past_states[idx] if past_states is not None else None
            normed = layer.input_layernorm(x)
            if layer.layer_type == "linear_attention":
                h, state = _forward_linear_attn(
                    layer.linear_attn,
                    normed,
                    capture_prefix_len=capture_prefix_len,
                    past_state=layer_past,
                )
            else:
                h, state = _forward_full_attn(
                    layer.self_attn,
                    normed,
                    attention_mask=mask,
                    freqs_cis=freqs_cis,
                    optimized_attention=optimized_attention,
                    capture_prefix_len=capture_prefix_len,
                    past_state=layer_past,
                )
            del normed
            x = torch.add(x, h, out=x)
            del h
            x = torch.add(x, layer.mlp(x, norm=layer.post_attention_layernorm), out=x)
            if captured_states is not None:
                captured_states.append(state)
        finally:
            if workshop_active:
                _workshop_vram.on_module_exit(layer)

    if backbone.norm is not None:
        x = backbone.norm(x)
    return x, captured_states


def encode_qwen35_tokens(
    clip,
    tokens: Any,
    *,
    capture_prefix_len: Optional[int] = None,
    prefix_cache: Optional[dict[str, Any]] = None,
) -> tuple[list, Optional[dict[str, Any]]]:
    """Encode Qwen3.5 tokens with vectorized DeltaNet and optional causal prefix state reuse.

    Returns ``(cond, captured_prefix_cache)``. Falls back transparently to
    ``clip.encode_from_tokens_scheduled(tokens)`` if ``clip`` or ``tokens`` is
    not a compatible single-chunk unweighted Qwen3.5 text input.
    """
    comps = _resolve_qwen35_components(clip)
    if comps is None:
        return clip.encode_from_tokens_scheduled(tokens), None

    token_ids = _extract_plain_token_ids(
        tokens, comps["clip_name"], comps["pad_token"], comps["end_token"],
    )
    if not token_ids:
        return clip.encode_from_tokens_scheduled(tokens), None

    import comfy.model_management as model_management

    raw_clip = comps["raw_clip"]
    cond_stage = comps["cond_stage"]
    backbone = comps["backbone"]
    clip_sig = comps["signature"]

    use_prefix_cache = (
        isinstance(prefix_cache, dict)
        and prefix_cache.get("clip_signature") == clip_sig
        and isinstance(prefix_cache.get("prefix_ids"), list)
        and isinstance(prefix_cache.get("layer_states"), list)
        and len(prefix_cache["layer_states"]) == len(backbone.layers)
        and torch.is_tensor(prefix_cache.get("prefix_cond"))
        and 0 < len(prefix_cache["prefix_ids"]) < len(token_ids)
        and token_ids[:len(prefix_cache["prefix_ids"])] == prefix_cache["prefix_ids"]
    )
    effective_capture_len: Optional[int] = None
    if not use_prefix_cache and isinstance(capture_prefix_len, int) and 0 < capture_prefix_len < len(token_ids):
        effective_capture_len = int(capture_prefix_len)

    t0 = time.perf_counter()
    try:
        cond_stage.reset_clip_options()
        raw_clip.load_model(tokens)
        device = raw_clip.patcher.load_device
        cond_stage.set_clip_options({"execution_device": device})

        with torch.no_grad(), model_management.cuda_device_context(device):
            if use_prefix_cache:
                prefix_len = len(prefix_cache["prefix_ids"])
                suffix_ids = token_ids[prefix_len:]
                suffix_out, _ = _forward_qwen35_layers(
                    backbone,
                    suffix_ids,
                    device,
                    past_len=prefix_len,
                    past_states=prefix_cache["layer_states"],
                )
                intermediate_device = model_management.intermediate_device()
                prefix_cond = prefix_cache["prefix_cond"].to(device=intermediate_device, dtype=torch.float32)
                suffix_cond = suffix_out.float().to(device=intermediate_device)
                z = torch.cat([prefix_cond, suffix_cond], dim=1)
                del suffix_out, suffix_cond
                new_cache = None
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                log.info(
                    "[MOSS:PREFIX_CACHE] suffix-only encode in %.1fms: reused=%d suffix=%d total=%d tokens",
                    elapsed_ms, prefix_len, len(suffix_ids), len(token_ids),
                )
            else:
                full_out, captured_states = _forward_qwen35_layers(
                    backbone,
                    token_ids,
                    device,
                    past_len=0,
                    capture_prefix_len=effective_capture_len,
                )
                intermediate_device = model_management.intermediate_device()
                z = full_out.float().to(device=intermediate_device)
                del full_out
                new_cache = None
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if effective_capture_len is not None and captured_states is not None:
                    new_cache = {
                        "prefix_ids": list(token_ids[:effective_capture_len]),
                        "prefix_len": effective_capture_len,
                        "prefix_cond": z[:, :effective_capture_len, :].clone(),
                        "layer_states": captured_states,
                        "clip_signature": clip_sig,
                    }
                    log.info(
                        "[MOSS:PREFIX_CACHE] full+capture encode in %.1fms: prefix=%d suffix=%d total=%d tokens",
                        elapsed_ms, effective_capture_len, len(token_ids) - effective_capture_len, len(token_ids),
                    )
                else:
                    log.info(
                        "[MOSS:PREFIX_CACHE] fast full encode in %.1fms: total=%d tokens",
                        elapsed_ms, len(token_ids),
                    )

        pooled_dict: dict[str, Any] = {"pooled_output": None}
        if comps["return_attention_masks"]:
            pooled_dict["attention_mask"] = torch.ones(
                (1, len(token_ids)),
                dtype=torch.long,
                device=model_management.intermediate_device(),
            )
        raw_clip.add_hooks_to_dict(pooled_dict)
        return [[z, pooled_dict]], new_cache
    except Exception as exc:
        if isinstance(exc, model_management.InterruptProcessingException):
            raise
        log.warning("[MOSS:PREFIX_CACHE] fast encode fallback to stock CLIP after error: %s", exc)
        return clip.encode_from_tokens_scheduled(tokens), None
