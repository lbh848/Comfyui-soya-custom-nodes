"""Anima token-routed LoRA residuals, with one shared DiT stream.

Inspired by FreeFuse's spatial residual routing (arXiv:2510.23515), not a
reproduction: use the caller's existing RGB masks, not FreeFuseAttn extraction.
Keep global self attention for composition. Only direct adapter injection is
spatially restricted; this does not promise zero downstream identity leakage.
"""

import math
import traceback
from functools import partial

import torch
import torch.nn.functional as F

import comfy.sd
import comfy.patcher_extension
import comfy.model_management

from .soya_character_lora import _merged_path_reason
from .soya_snapref import _adapter_memory, _device_adapter, _masked_reference_attention
from .anima_regional_conditioning import (
    AnimaConditioningRegionChain,
    AnimaRegionalConditioningPatch,
    _build_flux_cross_attention_bias,
    _build_flux_self_attention_bias,
    _masked_attn_op,
    _match_context_length,
    _normalize_context,
    _validate_anima_model,
)


_KEY = "soya_spatial_lora"


def _layer_roles(dit):
    """Classify by actual Anima module topology, never by prompt/character text."""
    roles = {}
    for block in dit.blocks:
        for attention, cross in ((block.self_attn, False), (block.cross_attn, True)):
            for name in ("q_proj", "k_proj", "v_proj", "output_proj"):
                roles[getattr(attention, name)] = (
                    "text" if cross and name in ("k_proj", "v_proj") else "image"
                )
        roles[block.mlp.layer1] = "image"
        roles[block.mlp.layer2] = "image"
    return roles


def _token_weights(masks, latent_shape, patch_spatial, patch_temporal):
    """Resize at latent resolution, then pad/pool exactly like the token grid.

    Overlapping masks share a bounded residual budget, rather than doubling
    character strength. They remain ambiguous blends, not inferred ownership.
    """
    t, h, w = latent_shape
    ph = math.ceil(h / patch_spatial) * patch_spatial
    pw = math.ceil(w / patch_spatial) * patch_spatial
    temporal = math.ceil(t / patch_temporal)
    weights = []
    for mask in masks:
        m = F.interpolate(mask.unsqueeze(1), size=(h, w), mode="nearest-exact")
        m = F.pad(m, (0, pw - w, 0, ph - h), mode="replicate")
        m = F.avg_pool2d(m, patch_spatial, patch_spatial).flatten()
        weights.append(m.repeat(temporal))
    weights = torch.stack(weights)
    weights = weights / weights.sum(0, keepdim=True).clamp(min=1.0)
    background = (1.0 - weights.sum(0, keepdim=True)).clamp(min=0.0)
    return torch.cat((background, weights))


def _feather_token_weights(weights, latent_shape, patch_spatial, patch_temporal, passes=2):
    """Smooth mask transitions across neighboring patch tokens while preserving sum=1."""
    if weights.shape[0] <= 1 or passes <= 0:
        return weights
    t, h, w = latent_shape
    h_tokens = math.ceil(h / patch_spatial)
    w_tokens = math.ceil(w / patch_spatial)
    temporal = math.ceil(t / patch_temporal)
    if temporal * h_tokens * w_tokens != weights.shape[1]:
        return weights
    n_fg = weights.shape[0] - 1
    fg = weights[1:].float().reshape(n_fg, temporal, h_tokens, w_tokens)
    for _ in range(int(passes)):
        fg = F.avg_pool2d(
            F.pad(fg, (1, 1, 1, 1), mode="replicate"),
            kernel_size=3,
            stride=1,
        )
    fg = fg.reshape(n_fg, -1)
    fg = fg / fg.sum(0, keepdim=True).clamp(min=1.0)
    bg = (1.0 - fg.sum(0, keepdim=True)).clamp(min=0.0)
    return torch.cat((bg, fg), dim=0).to(dtype=weights.dtype)


def _build_feathered_cross_attention_bias(weights, lengths, device, dtype):
    """Convert soft token weights [N, S] into log-probability cross-attention bias."""
    num_slots, seq_len = weights.shape
    total_len = sum(lengths)
    bias = torch.full((1, 1, seq_len, total_len), float("-inf"), device=device, dtype=dtype)
    start = 0
    for slot_idx in range(min(num_slots, len(lengths))):
        length = lengths[slot_idx]
        end = start + length
        if length > 0:
            w = weights[slot_idx].to(device=device, dtype=torch.float32)
            slot_bias = torch.where(
                w > 1e-4,
                torch.log(w.clamp(min=1e-4)),
                torch.full_like(w, float("-inf")),
            ).to(dtype=dtype)
            bias[:, :, :, start:end] = slot_bias.reshape(1, 1, seq_len, 1)
        start = end
    return bias


def _route_residual(x, output, adapter, role, slot, weights, text_lengths):
    if slot is None:
        return output + adapter.h(x, output)
    if role == "text":
        start = sum(text_lengths[:slot])
        end = start + text_lengths[slot]
        # K/V input is text, not pixels. The negative prompt also has its own
        # copy per slot, so CFG uses the same local adapters on both sides.
        result = output.clone()
        result[:, start:end] += adapter.h(x[:, start:end], output[:, start:end])
        return result
    if math.prod(output.shape[1:-1]) != weights.shape[1]:
        raise RuntimeError(
            f"Spatial LoRA token grid mismatch: output={tuple(output.shape)}, "
            f"mask={tuple(weights.shape)}, slot={slot}"
        )
    gate = weights[slot].reshape(1, *output.shape[1:-1], 1)
    return output + adapter.h(x, output) * gate


def _face_escaped_region(tracker):
    if tracker is None or not tracker.faces:
        return False
    for subject, box in tracker.faces.items():
        if subject >= len(tracker.regions):
            continue
        rx, ry, rw, rh = tracker.regions[subject]
        if box[0] < rx or box[1] < ry or box[2] > rx + rw or box[3] > ry + rh:
            return True
    return False


class _SpatialRuntime:
    def __init__(
        self,
        conditioning,
        patches,
        latent_format=None,
        snapref=None,
        *,
        self_mask_strength=0.0,
        self_mask_hard_sigma=0.80,
        self_mask_soft_sigma=0.65,
        bg_to_fg_bias=0.0,
        align_snapref_rope=False,
        feather_passes=0,
        cross_release_sigma=0.0,
    ):
        self.conditioning = conditioning
        self.patches = patches  # CPU adapters, keyed by native model path
        self.prepared = {}
        self.adapters = {}
        self.layouts = {}
        self.self_biases = {}
        self.unified_cross_biases = {}
        self.forward_count = 0
        self.latent_format = latent_format
        self.tracker = None
        self.snapref = snapref
        self.skip_text_hooks = False
        self.self_mask_strength = float(self_mask_strength)
        self.self_mask_hard_sigma = float(self_mask_hard_sigma)
        self.self_mask_soft_sigma = float(self_mask_soft_sigma)
        self.bg_to_fg_bias = float(bg_to_fg_bias)
        self.align_snapref_rope = bool(align_snapref_rope)
        self.feather_passes = int(feather_passes)
        self.cross_release_sigma = float(cross_release_sigma)
        self.hard_sigma = None
        self.soft_sigma = None
        self.region_boxes = {}
        if self.align_snapref_rope:
            for index, mask in enumerate(conditioning.region_masks):
                ys, xs = torch.nonzero(mask[0] > 1e-6, as_tuple=True)
                if ys.numel() == 0:
                    continue
                mh, mw = mask.shape[-2], mask.shape[-1]
                y0 = float(ys.min().item()) / mh
                y1 = float(ys.max().item() + 1) / mh
                x0 = float(xs.min().item()) / mw
                x1 = float(xs.max().item() + 1) / mw
                if y0 > 1e-3 or x0 > 1e-3 or y1 < 1.0 - 1e-3 or x1 < 1.0 - 1e-3:
                    self.region_boxes[index + 1] = (y0, x0, y1, x1)

    def clear(self):
        self.prepared.clear()
        self.adapters.clear()
        self.layouts.clear()
        self.self_biases.clear()
        self.unified_cross_biases.clear()
        if self.snapref is not None:
            self.snapref.clear()
        if self.tracker is not None:
            self.tracker.clear_device_cache()

    def set_schedule(self, sigmas):
        self.hard_sigma = None
        self.soft_sigma = None
        if self.self_mask_strength <= 0.0:
            return
        total_steps = len(sigmas) - 1
        if total_steps < 1 or float(sigmas[0].item()) < 0.85:
            return
        last_step_sigma = float(sigmas[-2].item())
        hard = (
            max(self.self_mask_hard_sigma, last_step_sigma + 1e-4)
            if (self.self_mask_hard_sigma > 0.0 and total_steps >= 2)
            else float("inf")
        )
        soft = (
            max(self.self_mask_soft_sigma, last_step_sigma + 1e-4)
            if (self.self_mask_soft_sigma > 0.0 and total_steps >= 3)
            else float("inf")
        )
        if soft > hard:
            soft = hard
        self.hard_sigma = hard
        self.soft_sigma = soft

    def active_isolation(self, options):
        if self.hard_sigma is None and self.soft_sigma is None:
            return 0.0, False
        sigmas = options.get("sigmas")
        if sigmas is None or sigmas.numel() == 0:
            self.self_biases.clear()
            return 0.0, False
        sigma = float(sigmas.max().detach().cpu().item())
        if self.hard_sigma is not None and sigma >= self.hard_sigma:
            return self.self_mask_strength, True
        if self.soft_sigma is not None and sigma >= self.soft_sigma:
            return self.self_mask_strength * 0.5, True
        self.self_biases.clear()
        return 0.0, False

    def is_cross_released(self, options):
        if (
            self.cross_release_sigma <= 0.0
            or len(self.conditioning.region_masks) != 1
            or self.hard_sigma is None
        ):
            return False
        sigmas = options.get("sigmas")
        if sigmas is None or sigmas.numel() == 0:
            return False
        sigma = float(sigmas.max().detach().cpu().item())
        return sigma < self.cross_release_sigma

    def unified_cross_bias(self, lengths, device, dtype):
        key = (tuple(lengths), device, dtype)
        if key not in self.unified_cross_biases:
            bias = torch.full((1, 1, 1, sum(lengths)), float("-inf"), device=device, dtype=dtype)
            start = lengths[0]
            end = start + lengths[1]
            if end > start:
                bias[:, :, :, start:end] = 0.0
            self.unified_cross_biases[key] = bias
        return self.unified_cross_biases[key]

    def self_bias(self, base_weights, shape, dit, device, dtype, strength):
        if strength <= 0.0:
            return None
        fg_total = base_weights[1:].sum(dim=0, keepdim=True)
        is_bg = base_weights[:1] > fg_total
        fg = (base_weights[1:] > 1e-6) & (~is_bg)
        disjoint = torch.cat((is_bg, fg), dim=0)
        if int(disjoint.any(dim=1).sum().item()) <= 1:
            return None
        key = (
            tuple(shape),
            dit.patch_spatial,
            dit.patch_temporal,
            device,
            dtype,
            round(float(strength), 4),
            round(float(self.bg_to_fg_bias), 4),
            self.feather_passes,
        )
        if key not in self.self_biases:
            bias = _build_flux_self_attention_bias(
                disjoint, "uncovered_only", strength, device, dtype,
            )
            bg_mask = is_bg[0]
            fg_mask = ~bg_mask
            if bg_mask.any() and fg_mask.any():
                cloned = False
                if self.bg_to_fg_bias > -1e9:
                    ratio = float(strength) / max(self.self_mask_strength, 1e-6)
                    bias = bias.clone()
                    cloned = True
                    bias[:, :, bg_mask[:, None] & fg_mask[None, :]] = float(self.bg_to_fg_bias) * ratio
                if self.feather_passes > 0:
                    rim = fg_mask & (fg_total[0] < 0.99)
                    if rim.any():
                        if not cloned:
                            bias = bias.clone()
                        rim_idx = torch.nonzero(rim, as_tuple=False).flatten()
                        bg_idx = torch.nonzero(bg_mask, as_tuple=False).flatten()
                        rim_penalty = (
                            -8.0 * fg_total[0, rim_idx].float() * float(strength)
                        ).to(dtype=dtype).reshape(1, 1, -1, 1)
                        bias[:, :, rim_idx[:, None], bg_idx[None, :]] = rim_penalty
            self.self_biases[key] = bias
        return self.self_biases[key]

    def begin(self):
        self.tracker = None
        if self.latent_format is not None:
            try:
                from .soya_face_tracking import FaceTracker
                self.tracker = FaceTracker(self.conditioning.region_masks, self.latent_format)
                print("[FACE_TRACK] Dynamic masks enabled; CPU preview, no additional sampling steps")
            except Exception as exc:
                print(f"[FACE_TRACK] Initialization failed; retaining source masks: {exc}")
                traceback.print_exc()

    def contexts(self, dit, device, dtype):
        key = (device, dtype)
        if key not in self.prepared:
            self.prepared[key] = [
                self.conditioning.prepare_background_cond(dit, device, dtype),
                *self.conditioning.prepare_region_conds(dit, device, dtype),
            ]
        return self.prepared[key]

    def base_layout(self, shape, dit, device, dtype, lengths):
        key = (tuple(shape), dit.patch_spatial, dit.patch_temporal, device, dtype, tuple(lengths))
        if key not in self.layouts:
            weights = _token_weights(
                self.conditioning.region_masks, shape, dit.patch_spatial, dit.patch_temporal,
            ).to(device=device, dtype=dtype)
            if self.feather_passes > 0:
                weights = _feather_token_weights(
                    weights, shape, dit.patch_spatial, dit.patch_temporal, passes=self.feather_passes,
                )
                bias = _build_feathered_cross_attention_bias(weights, lengths, device, dtype)
            else:
                bias = _build_flux_cross_attention_bias(
                    weights > 1e-6, lengths, "uncovered_only", device, dtype,
                )
            self.layouts[key] = weights, bias
        return self.layouts[key]

    def layout(self, shape, dit, device, dtype, lengths, *, allow_tracked=True):
        original = self.base_layout(shape, dit, device, dtype, lengths)
        if allow_tracked and self.tracker is not None:
            tracked = self.tracker.layout(
                original[0], lengths, shape, dit, device, dtype, _build_flux_cross_attention_bias,
            )
            if tracked is not None:
                return tracked
        return original

    def layer_hook(self, entries, weights, lengths, ref_row_idx, has_ref_rows, module, args, kwargs, output):
        x = args[0] if args else kwargs["input"]
        for entry in entries:
            slot, role, strength, source = entry[:4]
            ref_rows_only = entry[4] if len(entry) > 4 else False
            if self.skip_text_hooks and role == "text":
                continue
            if ref_rows_only:
                if not has_ref_rows:
                    continue
                adapter = _device_adapter(source, strength, x.device, x.dtype, self.adapters)
                if ref_row_idx is None:
                    output = _route_residual(x, output, adapter, role, slot, weights, lengths)
                else:
                    sub_x = x.index_select(0, ref_row_idx)
                    sub_out = output.index_select(0, ref_row_idx)
                    delta = _route_residual(sub_x, sub_out, adapter, role, slot, weights, lengths) - sub_out
                    output = output.index_add(0, ref_row_idx, delta.to(output.dtype))
            else:
                adapter = _device_adapter(source, strength, x.device, x.dtype, self.adapters)
                output = _route_residual(x, output, adapter, role, slot, weights, lengths)
        return output


def _prepare_sampling_wrapper(executor, model, noise_shape, conds, model_options=None, **kwargs):
    runtime = model_options["transformer_options"][_KEY]
    if runtime.snapref is not None:
        dit = model.get_model_object("diffusion_model")
        dtype = model.model.get_dtype_inference()
        target_entries = [(entry[2], entry[3]) for entries in runtime.patches.values()
                          for entry in entries]
        ref_entries = runtime.snapref.adapter.ref_entries_for_modes(runtime.snapref.active_modes)
        memory = runtime.snapref.memory_required(dit, dtype) + _adapter_memory(target_entries + ref_entries, dtype)
        devices = dict.fromkeys(patcher.load_device for patcher in [model] + model.get_additional_models_with_key("multigpu"))
        for device in devices:
            if not comfy.model_management.is_device_cpu(device):
                comfy.model_management.free_memory(memory + comfy.model_management.minimum_inference_memory(), device)
            runtime.snapref.allocate(dit, device, dtype)
            for strength, source in target_entries:
                _device_adapter(source, strength, device, dtype, runtime.adapters)
            print(f"[SnapRef] Allocated reference K/V and adapters before model loading: {memory / (1024 ** 2):.1f} MiB on {device}")
    return executor(model, noise_shape, conds, model_options=model_options, **kwargs)


def _unified_context(context, contexts, flags):
    if context.shape[0] % len(flags):
        raise RuntimeError(f"Spatial LoRA CFG batch mismatch: context={tuple(context.shape)}, flags={flags}")
    batch = context.shape[0] // len(flags)
    # Do not truncate long negatives or character prompts to another slot's
    # length. Padding is only within that slot, never across ownership bounds.
    lengths = [max(c.shape[1], context.shape[1]) for c in contexts]
    chunks = []
    for chunk, flag in zip(context.chunk(len(flags)), flags):
        slots = []
        for c, length in zip(contexts, lengths):
            if flag == 1:
                source = chunk
            elif c.shape[0] in (1, batch):
                source = c.expand(batch, -1, -1)
            else:
                raise RuntimeError(f"Spatial LoRA text batch mismatch: region={tuple(c.shape)}, batch={batch}")
            slots.append(_match_context_length(source, length))
        chunks.append(torch.cat(slots, dim=1))
    return torch.cat(chunks), lengths


def _diffusion_wrapper(executor, *args, **kwargs):
    options = kwargs.get("transformer_options", {})
    runtime = options[_KEY]
    dit = executor.class_obj
    x = args[0] if args else kwargs["x"]
    raw_context = args[2] if len(args) > 2 else kwargs["context"]
    handles, attention_ops = [], []
    try:
        context, _ = _normalize_context(raw_context)
        contexts = runtime.contexts(dit, context.device, context.dtype)
        flags = options.get("cond_or_uncond", [0])
        unified, lengths = _unified_context(context, contexts, flags)
        self_strength, early_active = runtime.active_isolation(options)
        hard_active = (
            early_active
            and runtime.self_mask_strength > 0.0
            and self_strength >= runtime.self_mask_strength
        )
        base_weights, _ = runtime.base_layout(x.shape[-3:], dit, context.device, context.dtype, lengths)
        if runtime.self_mask_strength > 0.0:
            allow_tracked = (not hard_active) and _face_escaped_region(runtime.tracker)
        else:
            allow_tracked = True
        weights, bias = runtime.layout(
            x.shape[-3:], dit, context.device, context.dtype, lengths,
            allow_tracked=allow_tracked,
        )
        self_bias = runtime.self_bias(base_weights, x.shape[-3:], dit, context.device, context.dtype, self_strength)
        references = (
            runtime.snapref.prepare(dit, x, region_boxes=runtime.region_boxes or None)
            if runtime.snapref is not None else {}
        )
        style_references = (runtime.snapref.prepare_style(dit, x)
                            if runtime.snapref is not None and runtime.snapref.has_style else None)
        if runtime.snapref is not None:
            runtime.snapref.release_ref_adapters()
        if runtime.snapref is not None and runtime.snapref.refs:
            batch = x.shape[0] // len(flags)
            reading_rows = [
                chunk * batch + row
                for chunk, flag in enumerate(flags)
                if flag == 0 or runtime.snapref.fidelity < 1.0
                for row in range(batch)
            ]
            if len(reading_rows) == x.shape[0]:
                ref_row_idx, has_ref_rows = None, True
            elif reading_rows:
                ref_row_idx = torch.as_tensor(reading_rows, dtype=torch.long, device=x.device)
                has_ref_rows = True
            else:
                ref_row_idx, has_ref_rows = None, False
        else:
            ref_row_idx, has_ref_rows = None, False
        for path, entries in runtime.patches.items():
            # Resolve against this execution's diffusion model (also supports
            # model clones); never retain a module or device copy in the node.
            module = dit.get_submodule(path)
            handles.append(module.register_forward_hook(
                partial(runtime.layer_hook, entries, weights, lengths, ref_row_idx, has_ref_rows),
                with_kwargs=True,
            ))
        slot_indices = None
        if references:
            seq_len = weights.shape[1]
            slot_indices = {}
            for slot in references:
                idx = torch.nonzero(weights[slot] > 0, as_tuple=False).flatten()
                if idx.numel() == 0:
                    continue
                is_full = idx.numel() == seq_len
                slot_w = weights[slot].reshape(1, -1, 1) if is_full else weights[slot, idx].reshape(1, -1, 1)
                slot_indices[slot] = (idx, slot_w, is_full)
        cross_bias = (
            runtime.unified_cross_bias(lengths, context.device, context.dtype)
            if runtime.is_cross_released(options)
            else bias
        )
        for index, block in enumerate(dit.blocks):
            attention = block.cross_attn
            attention_ops.append((attention, attention.attn_op))
            attention.attn_op = partial(_masked_attn_op, attn_bias=cross_bias)
            block_style_ref = style_references[index] if style_references is not None else None
            if references or block_style_ref is not None:
                attention = block.self_attn
                attention_ops.append((attention, attention.attn_op))
                attention.attn_op = partial(
                    _masked_reference_attention, attention.attn_op,
                    {slot: records[index] for slot, records in references.items()},
                    weights, flags, runtime.snapref.strength,
                    fidelity=runtime.snapref.fidelity,
                    style_reference=block_style_ref,
                    style_fidelity=runtime.snapref.style_fidelity,
                    slot_indices=slot_indices,
                    self_bias=self_bias,
                )
            elif self_bias is not None:
                attention = block.self_attn
                attention_ops.append((attention, attention.attn_op))
                attention.attn_op = partial(_masked_attn_op, attn_bias=self_bias)
        args = list(args)
        if len(args) > 2:
            args[2] = unified
        else:
            kwargs["context"] = unified
        runtime.forward_count += 1
        return executor(*args, **kwargs)
    except Exception as exc:
        print(f"[spatial LoRA] Forward failed: latent={tuple(x.shape)}, error={exc}")
        traceback.print_exc()
        raise
    finally:
        for handle in handles:
            handle.remove()
        for attention, original in attention_ops:
            attention.attn_op = original
        if runtime.latent_format is not None and x.is_cuda:
            # Spectrum retains live feature history. Return only unused CUDA
            # allocator blocks; this does not modify that history or tensors.
            with torch.cuda.device(x.device):
                torch.cuda.empty_cache()


def _sample_wrapper(executor, *args, **kwargs):
    runtime = executor.class_obj.model_patcher.model_options["transformer_options"][_KEY]
    runtime.clear()
    runtime.forward_count = 0
    runtime.begin()
    try:
        sigmas = args[3] if len(args) > 3 else kwargs.get("sigmas")
        if sigmas is not None:
            runtime.set_schedule(sigmas)
            if runtime.hard_sigma is not None or runtime.soft_sigma is not None:
                print(
                    f"[spatial LoRA] Mask isolation schedule: steps={len(sigmas) - 1}, "
                    f"sigma0={float(sigmas[0].item()):.4f}, last_step_sigma={float(sigmas[-2].item()):.4f}, "
                    f"hard_sigma={runtime.hard_sigma}, soft_sigma={runtime.soft_sigma}, "
                    f"strength={runtime.self_mask_strength}, "
                    f"bg_to_fg_bias={runtime.bg_to_fg_bias}, "
                    f"feather_passes={runtime.feather_passes}, "
                    f"cross_release_sigma={runtime.cross_release_sigma}"
                )
        if runtime.tracker is not None:
            from .soya_face_tracking import observation_steps
            checkpoints = observation_steps(len(sigmas) - 1)
            callback = args[5] if len(args) > 5 else kwargs.get("callback")

            def observe(step, x0, x, total_steps):
                if callback is not None:
                    callback(step, x0, x, total_steps)
                if step in checkpoints:
                    runtime.tracker.observe(step, x0)

            if len(args) > 5:
                args = list(args)
                args[5] = observe
            else:
                kwargs["callback"] = observe
            if not checkpoints:
                print(f"[FACE_TRACK] Schedule too short to apply an observation: steps={len(sigmas) - 1}")
        return executor(*args, **kwargs)
    except Exception as exc:
        runtime.tracker = None
        print(f"[spatial LoRA] Sampling failed: forwards={runtime.forward_count}, error={exc}")
        traceback.print_exc()
        raise
    finally:
        print(f"[spatial LoRA] Shared diffusion calls={runtime.forward_count}; releasing execution caches")
        runtime.clear()


def apply_spatial_loras(
    model,
    loras,
    masks,
    conditionings,
    background,
    *,
    face_tracking=False,
    snapref=None,
    self_mask_strength=0.0,
    self_mask_hard_sigma=0.80,
    self_mask_soft_sigma=0.65,
    bg_to_fg_bias=0.0,
    align_snapref_rope=False,
    feather_passes=0,
    cross_release_sigma=0.0,
):
    """Return a spatially routed clone; never merge or change incoming weights."""
    try:
        dit = _validate_anima_model(model)
        roles = _layer_roles(dit)
        patches = {}
        for index, lora, strength in loras:
            # Use the same loader as unmasked sampling, including installed
            # Anima 28-to-40 remapping. Only route the newly added adapters;
            # incoming style patches already belong to the shared model.
            mapped, _ = comfy.sd.load_lora_for_models(model, None, lora, strength, 0.0)
            native = {
                key: entries[len(model.patches.get(key, ())):]
                for key, entries in mapped.patches.items()
                if len(entries) > len(model.patches.get(key, ()))
            }
            reason = _merged_path_reason(mapped, native)
            if reason is not None or not native:
                raise RuntimeError(f"Spatial LoRA cannot execute this adapter: {reason or 'no matching layers'}")
            for key, entries in native.items():
                module = model.get_model_object(key[:-7])
                role = roles.get(module)
                if role is None or not key.startswith("diffusion_model."):
                    raise RuntimeError(f"Spatial LoRA has no spatial/text routing for layer {key}; this adapter needs additional routing support")
                path = key[len("diffusion_model."):-7]
                for scale, adapter, _model_scale, _offset, _function in entries:
                    patches.setdefault(path, []).append((index + 1, role, scale, adapter))
            print(f"[spatial LoRA] Registered region={index + 1}, layers={len(native)}, strength={strength}")
        if not loras:
            print("[spatial LoRA] No character adapters; executing regional text conditioning only")
        if snapref is not None:
            slots = [None] if snapref.has_style else list(snapref.refs)
            for path, entries in snapref.adapter.patches["tgt"].items():
                role = roles[dit.get_submodule(path)]
                for slot in slots:
                    for scale, adapter, _model_scale, _offset, _function in entries:
                        patches.setdefault(path, []).append((slot, role, scale, adapter, False))
            for branch in snapref.target_branches():
                for path, entries in branch["patches"].items():
                    role = roles[dit.get_submodule(path)]
                    for slot in list(snapref.refs):
                        for scale, adapter, _model_scale, _offset, _function in entries:
                            patches.setdefault(path, []).append((slot, role, scale, adapter, True))
        regions = [AnimaConditioningRegionChain(None, mask, cond, 1.0) for mask, cond in zip(masks, conditionings)]
        conditioning = AnimaRegionalConditioningPatch(
            regions, "uncovered_only", 1.0, float("inf"), 0.0, 1.0, 0.0, 0.0, 1, 1, background,
        )
        runtime = _SpatialRuntime(
            conditioning,
            patches,
            model.model.latent_format if face_tracking else None,
            snapref,
            self_mask_strength=self_mask_strength,
            self_mask_hard_sigma=self_mask_hard_sigma,
            self_mask_soft_sigma=self_mask_soft_sigma,
            bg_to_fg_bias=bg_to_fg_bias,
            align_snapref_rope=align_snapref_rope,
            feather_passes=feather_passes,
            cross_release_sigma=cross_release_sigma,
        )
        patched = model.clone()
        patched.model_options.setdefault("transformer_options", {})[_KEY] = runtime
        for kind, wrapper in (
            (comfy.patcher_extension.WrappersMP.PREPARE_SAMPLING, _prepare_sampling_wrapper),
            (comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, _diffusion_wrapper),
            (comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, _sample_wrapper),
        ):
            patched.remove_wrappers_with_key(kind, _KEY)
            patched.add_wrapper_with_key(kind, _KEY, wrapper)
        return patched
    except Exception as exc:
        print(f"[spatial LoRA] Registration failed: regions={len(masks)}, loras={len(loras)}, error={exc}")
        traceback.print_exc()
        raise
