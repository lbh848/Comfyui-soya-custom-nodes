"""SnapRef reference encoding for the existing spatial first sampler.

Adapted from 0ppxnhximxr/snapref-v3 (revision b956e7786a0fe55ce3f02178dcb75015c2369932)
and ArcAnima/SnapRef. See third_party/SnapRef-LICENSE.md and SnapRef-NOTICE.txt.
"""

import copy
import hashlib
import json
import math
import os
import threading
import traceback
from collections import OrderedDict
from functools import partial

import torch
from comfy.ldm.modules.attention import AttentionTensorContainer
from safetensors import safe_open
from safetensors.torch import load_file

import comfy.sd
import comfy.utils
import comfy.model_management
import comfy.model_prefetch
from .anima_regional_conditioning import _masked_attn_op
from .soya_model_memory import DEFAULT_SNAPREF_CACHE_MAX, normalize_snapref_cache_max


_REF_LATENT_CACHE_LOCK = threading.RLock()
_REF_LATENT_CACHE: "OrderedDict[tuple, tuple[torch.Tensor, int, int]]" = OrderedDict()
_ADAPTER_CACHE_LOCK = threading.RLock()
_ADAPTER_CACHE: "OrderedDict[tuple, dict]" = OrderedDict()
_ADAPTER_CACHE_MAX = 4


def clear_ref_latent_cache() -> None:
    """Discard cached CPU reference VAE latents."""
    with _REF_LATENT_CACHE_LOCK:
        _REF_LATENT_CACHE.clear()


def clear_adapter_cache() -> None:
    """Discard cached CPU SnapRef adapter weights and remapped patches."""
    with _ADAPTER_CACHE_LOCK:
        _ADAPTER_CACHE.clear()


def _trim_ref_latent_cache(max_entries: int) -> None:
    limit = normalize_snapref_cache_max(max_entries)
    with _REF_LATENT_CACHE_LOCK:
        if limit <= 0:
            _REF_LATENT_CACHE.clear()
            return
        while len(_REF_LATENT_CACHE) > limit:
            _REF_LATENT_CACHE.popitem(last=False)


def _hook_installed(fn, attr: str) -> bool:
    seen = set()
    while fn is not None and id(fn) not in seen:
        if getattr(fn, attr, False):
            return True
        seen.add(id(fn))
        fn = getattr(fn, "_orig", None)
    return False


def hook_memory_release() -> bool:
    orig = getattr(comfy.model_management, "unload_all_models", None)
    if orig is None or _hook_installed(orig, "_soya_snapref_hooked"):
        return orig is not None

    def wrapped(*args, _orig=orig, **kwargs):
        clear_ref_latent_cache()
        clear_adapter_cache()
        return _orig(*args, **kwargs)

    wrapped._soya_snapref_hooked = True
    wrapped._orig = orig
    setattr(comfy.model_management, "unload_all_models", wrapped)
    return True


def _ref_vae_signature(model, vae) -> tuple:
    raw_vae = getattr(vae, "component", vae)
    vae_patcher = getattr(raw_vae, "patcher", None)
    inner_model = getattr(model, "model", None)
    latent_format = getattr(inner_model, "latent_format", None)
    return (
        id(vae_patcher) if vae_patcher is not None else id(raw_vae),
        getattr(vae_patcher, "clone_base_uuid", None) if vae_patcher is not None else None,
        getattr(vae_patcher, "patches_uuid", None) if vae_patcher is not None else None,
        type(latent_format).__name__ if latent_format is not None else None,
        getattr(latent_format, "scale_factor", None) if latent_format is not None else None,
    )


def _adapter_memory(entries, dtype):
    sources = {(id(source), scale): source for scale, source in entries}
    return sum(value.numel() * comfy.model_management.dtype_size(dtype)
               for source in sources.values() for value in source.weights if torch.is_tensor(value))


def _device_adapter(source, scale, device, dtype, cache):
    key = (id(source), scale, device, dtype)
    if key not in cache:
        adapter = copy.copy(source)
        with comfy.model_prefetch.pause_malloc_graph():
            adapter.weights = tuple(value.to(device=device, dtype=dtype) if torch.is_tensor(value) else value
                                    for value in source.weights)
        adapter.multiplier = scale
        cache[key] = adapter
    return cache[key]


BRANCH_PREFIX = "anima_ref_kv.branch."
BRANCH_MODES = ("style", "duo", "char_duo")
DUO_OF = {"cs": "duo", "char": "char_duo"}
DUO_MODES = tuple(DUO_OF.values())
DUO_MAX = 2
# Upstream SnapRef Mix (mix_rules.STYLE_FROM): style is attended from 10/28 of depth onward
# when combined with character references (block 10 of 28 on Anima 1.0, block 14 of 40 on 2.9B).
STYLE_FROM = 10 / 28

DEFAULT_SNAPREF_MODEL = "snapref_v3.safetensors"
FALLBACK_SNAPREF_MODEL = "snapref_v3_fp8.safetensors"
DEFAULT_STYLE_MODEL = DEFAULT_SNAPREF_MODEL
FALLBACK_STYLE_MODEL = FALLBACK_SNAPREF_MODEL
LEGACY_STYLE_MODELS = ("snapref_v2s_pre1.safetensors", "snapref_v2s_pre1_fp8.safetensors")
LEGACY_CHAR_MODELS = ("snapref_v2a_pre2.safetensors", *LEGACY_STYLE_MODELS, "snapref_v1b.safetensors")
_BUILTIN_SNAPREF_MODELS = frozenset(
    name.casefold()
    for name in (DEFAULT_SNAPREF_MODEL, FALLBACK_SNAPREF_MODEL, *LEGACY_CHAR_MODELS, "")
)


def duo_mode(mode, on=True):
    """Map a character reference mode to its SnapRef v3 two-character branch mode."""
    return DUO_OF.get(mode, mode) if on else mode


def style_first_block(n_blocks):
    """First transformer block that reads style references in combined char+style Mix mode."""
    return min(max(math.floor(STYLE_FROM * n_blocks + 0.5), 0), max(0, n_blocks - 1))


def resolve_snapref_model_path(resolve_lora_path, char_model=DEFAULT_SNAPREF_MODEL,
                               style_model=DEFAULT_STYLE_MODEL, *, has_style=False, needs_duo=False):
    requested_char = str(char_model or "").strip()
    requested_style = str(style_model or "").strip()
    if needs_duo:
        candidates = []
        if requested_char and requested_char.casefold() not in _BUILTIN_SNAPREF_MODELS:
            candidates.append(requested_char)
        candidates.extend((DEFAULT_SNAPREF_MODEL, FALLBACK_SNAPREF_MODEL))
        for name in dict.fromkeys(candidates):
            try:
                return resolve_lora_path(name)
            except FileNotFoundError:
                continue
        raise FileNotFoundError(
            f"SnapRef v3 모델({DEFAULT_SNAPREF_MODEL})을 찾을 수 없습니다. "
            "설정의 업데이트 → 개별적 업데이트 → 5. 누락 모델 다운로드로 설치하거나 models/loras 폴더에 추가하세요."
        )
    if has_style:
        candidates = []
        if requested_style and requested_style.casefold() not in _BUILTIN_SNAPREF_MODELS:
            candidates.append(requested_style)
        candidates.extend((DEFAULT_SNAPREF_MODEL, FALLBACK_SNAPREF_MODEL))
        if requested_style and requested_style not in candidates:
            candidates.append(requested_style)
        candidates.extend(LEGACY_STYLE_MODELS)
        for name in dict.fromkeys(candidates):
            try:
                return resolve_lora_path(name)
            except FileNotFoundError:
                continue
        raise FileNotFoundError(
            f"STYLE_REF 모델({DEFAULT_STYLE_MODEL})을 찾을 수 없습니다. "
            "설정의 업데이트 → 개별적 업데이트 → 5. 누락 모델 다운로드로 설치하거나 models/loras 폴더에 추가하세요."
        )
    candidates = []
    if requested_char and requested_char.casefold() not in _BUILTIN_SNAPREF_MODELS:
        candidates.append(requested_char)
    candidates.extend((DEFAULT_SNAPREF_MODEL, FALLBACK_SNAPREF_MODEL))
    if requested_char and requested_char not in candidates:
        candidates.append(requested_char)
    candidates.extend(LEGACY_CHAR_MODELS)
    ordered = list(dict.fromkeys(candidates))
    for name in ordered:
        try:
            return resolve_lora_path(name)
        except FileNotFoundError:
            continue
    return resolve_lora_path(ordered[0])


def _adapter_cache_key(path, model):
    try:
        resolved = os.path.realpath(path)
        st = os.stat(resolved)
        file_sig = (resolved, st.st_mtime_ns, st.st_size)
    except (OSError, TypeError, ValueError):
        return None
    inner_model = getattr(model, "model", None)
    dit = getattr(inner_model, "diffusion_model", None)
    blocks = getattr(dit, "blocks", None)
    try:
        n_blocks = len(blocks) if blocks is not None else None
    except Exception:
        n_blocks = None
    model_config = getattr(inner_model, "model_config", None)
    unet_config = getattr(model_config, "unet_config", None)
    image_model = str(unet_config.get("image_model", "")).strip().lower() if isinstance(unet_config, dict) else ""
    return (
        file_sig,
        type(dit).__qualname__ if dit is not None else None,
        n_blocks,
        getattr(dit, "model_channels", None) if dit is not None else None,
        image_model,
        id(comfy.sd.load_lora_for_models),
    )


class _Adapter:
    def __init__(self, path, model):
        cache_key = _adapter_cache_key(path, model)
        cached = None
        if cache_key is not None:
            with _ADAPTER_CACHE_LOCK:
                cached = _ADAPTER_CACHE.get(cache_key)
                if cached is not None:
                    _ADAPTER_CACHE.move_to_end(cache_key)
        if cached is None:
            tensors = load_file(path)
            with safe_open(path, "pt") as handle:
                metadata = handle.metadata() or {}
            meta = json.loads(metadata.get("snapref") or metadata.get("anima_ref_kv") or "{}")
            if meta.get("format") and meta.get("format") != "anima_ref_kv/1":
                raise ValueError(f"{path} is not an anima_ref_kv/1 adapter (got {meta.get('format')!r})")
            self.meta = meta
            ref_t = int(meta.get("ref_t", 10))
            modes = list(meta.get("modes", ["cs"]))
            mode_embed = tensors.get("anima_ref_kv.mode_embed")
            streams = {"ref": {}, "tgt": {}}
            for key in tensors:
                if not key.endswith(".lora_down"):
                    continue
                root = key[:-len("lora_down")]
                _, stream, name = root[:-1].split(".", 2)
                target = "diffusion_model." + name
                for source, suffix in (("lora_down", "lora_down.weight"), ("lora_up", "lora_up.weight")):
                    streams[stream][target + "." + suffix] = self._dequant(tensors, root + source)
                streams[stream][target + ".alpha"] = tensors[root + "alpha"]
            patches = {}
            for stream, state in streams.items():
                # Both streams use the same installed 28->40 remapper as character
                # LoRAs. Never put the original 28 layer indices on a 40 layer DiT.
                patches[stream] = self._map_lora_state(model, state, f"{stream} ({path})")
            branches = self._load_branches(path, model, tensors)
            branch_summary = ", ".join(f"{name}:{len(branch['patches'])}" for name, branch in branches.items())
            cached = {
                "meta": meta,
                "ref_t": ref_t,
                "modes": modes,
                "mode_embed": mode_embed,
                "patches": patches,
                "branches": branches,
                "branch_summary": branch_summary,
            }
            if cache_key is not None:
                hook_memory_release()
                with _ADAPTER_CACHE_LOCK:
                    _ADAPTER_CACHE[cache_key] = cached
                    _ADAPTER_CACHE.move_to_end(cache_key)
                    while len(_ADAPTER_CACHE) > _ADAPTER_CACHE_MAX:
                        _ADAPTER_CACHE.popitem(last=False)
            print(f"[SnapRef] Loaded {path}: ref_layers={len(patches['ref'])}, target_layers={len(patches['tgt'])}"
                  + (f", branches=[{branch_summary}]" if branch_summary else ""))
        else:
            branch_summary = cached["branch_summary"]
            print(f"[SnapRef] Loaded {path} (cached): ref_layers={len(cached['patches']['ref'])}, target_layers={len(cached['patches']['tgt'])}"
                  + (f", branches=[{branch_summary}]" if branch_summary else ""))
        self.meta = cached["meta"]
        self.ref_t = cached["ref_t"]
        self.modes = cached["modes"]
        self.mode_embed = cached["mode_embed"]
        self.patches = cached["patches"]
        self.branches = cached["branches"]
        self.device_adapters = {}
        self.cache = {}
        self.style_cache = {}

    @staticmethod
    def _map_lora_state(model, state, label):
        mapped, _ = comfy.sd.load_lora_for_models(model, None, state, 1.0, 0.0)
        patches = {
            key[len("diffusion_model."):-len(".weight")]: entries[len(model.patches.get(key, ())):]
            for key, entries in mapped.patches.items()
            if key.startswith("diffusion_model.") and key.endswith(".weight")
            and len(entries) > len(model.patches.get(key, ()))
        }
        if not patches:
            raise ValueError(f"SnapRef {label} weights cannot be applied")
        return patches

    def _load_branches(self, path, model, tensors):
        specs = self.meta.get("branches") or {}
        if not isinstance(specs, dict) or not specs:
            return {}
        found = {}
        for key in tensors:
            if not (key.startswith(BRANCH_PREFIX) and key.endswith(".down")):
                continue
            root = key[:-len("down")]
            branch, name = root[len(BRANCH_PREFIX):-1].split(".", 1)
            if branch not in specs:
                raise ValueError(f"{path}: branch {branch} has weights without metadata")
            target = "diffusion_model." + name
            state = found.setdefault(branch, {})
            for source, suffix in (("down", "lora_down.weight"), ("up", "lora_up.weight")):
                state[target + "." + suffix] = self._dequant(tensors, root + source)
            state[target + ".alpha"] = tensors[root + "alpha"]
        branches = {}
        for branch, spec in specs.items():
            stream, combine = spec.get("stream"), spec.get("combine", "add")
            if stream not in ("ref", "tgt") or combine != "add":
                raise ValueError(f"{path}: unsupported branch {branch} (stream={stream}, combine={combine})")
            if branch in found:
                branches[branch] = {
                    "stream": stream,
                    "modes": list(spec.get("modes") or []),
                    "patches": self._map_lora_state(model, found[branch], f"branch.{branch} ({path})"),
                }
        return branches

    @staticmethod
    def row_mode(mode):
        """Embedding row used when encoding a reference: char_duo shares the char row."""
        return "char" if mode == "char_duo" else mode

    def branches_for(self, mode, stream=None):
        lookup = "duo" if mode == "char_duo" else mode
        return [
            branch for branch in self.branches.values()
            if lookup in branch["modes"] and (stream is None or branch["stream"] == stream)
        ]

    def check_mode(self, mode, label):
        if mode not in BRANCH_MODES:
            return
        if mode in DUO_MODES:
            row = self.row_mode(mode)
            if ("duo" not in self.modes or row not in self.modes
                    or self.mode_embed is None
                    or self.mode_embed.shape[0] <= self.modes.index(row)
                    or not self.branches_for(mode)):
                raise ValueError(
                    f"SnapRef 모델({label})은 2인 캐릭터 브랜치(duo)를 지원하지 않습니다. "
                    f"{DEFAULT_SNAPREF_MODEL} 모델을 설치해 사용하세요."
                )
            return
        if mode not in self.modes:
            raise ValueError(
                f"SnapRef 모델({label})은 style 모드를 지원하지 않습니다. "
                f"{DEFAULT_STYLE_MODEL} 모델을 설치해 사용하세요."
            )
        if self.mode_embed is None or self.mode_embed.shape[0] <= self.modes.index(mode) or not self.branches_for(mode):
            raise ValueError(
                f"SnapRef 모델({label})에 style 브랜치 가중치가 없습니다. "
                f"{DEFAULT_STYLE_MODEL} 모델을 확인하세요."
            )

    def ref_entries_for_modes(self, modes):
        entries = [
            (scale, source)
            for patch_entries in self.patches["ref"].values()
            for scale, source, *_ in patch_entries
        ]
        seen = set()
        for mode in modes:
            for branch in self.branches_for(mode, stream="ref"):
                if id(branch) in seen:
                    continue
                seen.add(id(branch))
                entries.extend(
                    (scale, source)
                    for patch_entries in branch["patches"].values()
                    for scale, source, *_ in patch_entries
                )
        return entries

    @staticmethod
    def _dequant(tensors, key):
        value = tensors[key]
        if key + "_scale" in tensors:
            value = value.float() * tensors[key + "_scale"]
        return value.to(torch.bfloat16)

    def release_ref_adapters(self):
        """Drop GPU copies of ref-stream LoRAs once reference K/V encoding finishes."""
        self.device_adapters.clear()

    def clear(self):
        self.cache.clear()
        self.style_cache.clear()
        self.device_adapters.clear()

    def hook(self, entries, module, args, output):
        x = args[0]
        for scale, source, _model_scale, _offset, _function in entries:
            adapter = _device_adapter(source, scale, x.device, x.dtype, self.device_adapters)
            output = output + adapter.h(x, output)
        return output


def _rope(pe, t, h, w):
    def rot(pos, freqs):
        angle = torch.outer(pos.float(), freqs)
        return torch.stack([angle.cos(), -angle.sin(), angle.sin(), angle.cos()], dim=-1)
    dev = t.device
    emb = torch.cat([
        rot(t, 1.0 / ((10000.0 * pe.t_ntk_factor) ** pe.dim_temporal_range.to(dev))),
        rot(h, 1.0 / ((10000.0 * pe.h_ntk_factor) ** pe.dim_spatial_range.to(dev))),
        rot(w, 1.0 / ((10000.0 * pe.w_ntk_factor) ** pe.dim_spatial_range.to(dev))),
    ], dim=-2)
    return emb.reshape(*emb.shape[:-1], 2, 2).float()


def _reference_attention(original, record, index, q, k, v, transformer_options=None, preferred_attention=None):
    if isinstance(q, AttentionTensorContainer):
        q, k, v = q.take(), k.take(), v.take()
    if record[index] is not None:
        record[index][0].copy_(k)
        record[index][1].copy_(v)
    return original(q, k, v, transformer_options=transformer_options or {}, preferred_attention=preferred_attention)


def _encode_reference(adapter, dit, ref, context, target_hw, mode, record, region_box=None):
    handles, attention_ops = [], []
    # Mod Guidance belongs to the target CFG batch. Reference encoding uses
    # its own sigma-zero/mode embedding and must not inherit target deltas.
    guidance_state = [(owner, name, getattr(owner, name))
                      for owner, name in ((dit.t_embedding_norm, "_anima_mod_delta"),
                                          (dit, "_anima_mod_block_state"))
                      if hasattr(owner, name)]
    try:
        for owner, name, _ in guidance_state:
            setattr(owner, name, None)
        for path, entries in adapter.patches["ref"].items():
            handles.append(dit.get_submodule(path).register_forward_hook(partial(adapter.hook, entries)))
        for branch in adapter.branches_for(mode, stream="ref"):
            for path, entries in branch["patches"].items():
                handles.append(dit.get_submodule(path).register_forward_hook(partial(adapter.hook, entries)))
        for index, block in enumerate(dit.blocks):
            if record[index] is None:
                continue
            attention = block.self_attn
            attention_ops.append((attention, attention.attn_op))
            attention.attn_op = partial(_reference_attention, attention.attn_op, record, index)
        x_emb, _, _ = dit.prepare_embedded_sequence(ref, fps=None, padding_mask=None)
        _, _, hp, wp, _ = x_emb.shape
        target_hp = target_hw[0] // dit.patch_spatial
        target_wp = target_hw[1] // dit.patch_spatial
        if region_box is not None:
            y0, x0, y1, x1 = region_box
            mh = max(1.0, (y1 - y0) * target_hp)
            mw = max(1.0, (x1 - x0) * target_wp)
            scale = max(0.35, min(1.0, 0.90 * mh / max(hp, 1), 0.90 * mw / max(wp, 1)))
            if y1 >= 0.99 and y0 > 0.01:
                cy = (0.46 * y0 + 0.54 * y1) * target_hp
            else:
                cy = 0.5 * (y0 + y1) * target_hp
            cx = 0.5 * (x0 + x1) * target_wp
            half_h = 0.5 * (hp - 1) * scale
            half_w = 0.5 * (wp - 1) * scale
            top_lim = y0 * target_hp
            bot_lim = y1 * target_hp
            left_lim = x0 * target_wp
            right_lim = x1 * target_wp
            if cy + half_h > bot_lim:
                cy -= (cy + half_h - bot_lim)
            if cy - half_h < top_lim:
                cy += (top_lim - (cy - half_h))
            if cx + half_w > right_lim:
                cx -= (cx + half_w - right_lim)
            if cx - half_w < left_lim:
                cx += (left_lim - (cx - half_w))
            h_coords = (cy + (torch.arange(hp, device=ref.device, dtype=torch.float32) - (hp - 1) / 2.0) * scale).clamp(top_lim, bot_lim)
            w_coords = (cx + (torch.arange(wp, device=ref.device, dtype=torch.float32) - (wp - 1) / 2.0) * scale).clamp(left_lim, right_lim)
            hh, ww = torch.meshgrid(h_coords, w_coords, indexing="ij")
        else:
            h0 = round(target_hp / 2 - hp / 2)
            w0 = round(target_wp / 2 - wp / 2)
            hh, ww = torch.meshgrid(torch.arange(hp, device=ref.device) + h0, torch.arange(wp, device=ref.device) + w0, indexing="ij")
        rope = _rope(dit.pos_embedder, torch.full_like(hh, adapter.ref_t).flatten(), hh.flatten(), ww.flatten())
        t_emb, adaln = dit.t_embedder[1](dit.t_embedder[0](torch.zeros(ref.shape[0], 1, device=ref.device)).to(x_emb.dtype))
        t_emb = dit.t_embedding_norm(t_emb)
        row = adapter.row_mode(mode)
        if adapter.mode_embed is not None and row in adapter.modes:
            t_emb = t_emb + adapter.mode_embed[adapter.modes.index(row)].to(t_emb)[None, None, :]
        # Match Cosmos' forward path: FP16 attention/MLP computation needs an
        # FP32 residual stream to preserve the model's large activation values.
        x = x_emb.float() if x_emb.dtype == torch.float16 else x_emb
        for block in dit.blocks:
            x = block(x, t_emb, context, rope_emb_L_1_1_D=rope.unsqueeze(1).unsqueeze(0),
                      adaln_lora_B_T_3D=adaln, extra_per_block_pos_emb=None, transformer_options={})
    finally:
        for handle in handles:
            handle.remove()
        for attention, original in attention_ops:
            attention.attn_op = original
        for owner, name, value in guidance_state:
            setattr(owner, name, value)


def _masked_reference_attention(original, references, weights, flags, strength, q, k, v, transformer_options=None, preferred_attention=None, fidelity=1.0, style_reference=None, style_fidelity=1.0, slot_indices=None, self_bias=None):
    """Each query reads only its region's reference K/V, plus optional global style K/V.

    Target self-attention stays global unless self_bias is supplied. Blend
    reference deltas with the same overlap budget as character LoRAs. Fidelity
    scales negative CFG references; background queries keep their original
    attention unless style_reference or self_bias is set.
    """
    import math as _math

    if isinstance(q, AttentionTensorContainer):
        q, k, v = q.take(), k.take(), v.take()

    options = transformer_options or {}
    if not references and style_reference is None:
        if self_bias is not None:
            return _masked_attn_op(q, k, v, options, self_bias)
        return original(q, k, v, transformer_options=options, preferred_attention=preferred_attention)

    batch = q.shape[0] // len(flags)
    chunk_modes = [
        (
            style_reference is not None and (flag == 0 or style_fidelity < 1.0),
            bool(references) and (flag == 0 or fidelity < 1.0),
        )
        for flag in flags
    ]
    if not any(use_style or use_char for use_style, use_char in chunk_modes):
        if self_bias is not None:
            return _masked_attn_op(q, k, v, options, self_bias)
        return original(q, k, v, transformer_options=options, preferred_attention=preferred_attention)

    style_k = style_v = style_biases = style_spans = None
    grouped_style = None
    if style_reference is not None:
        if len(style_reference) == 4:
            style_k, style_v, style_biases, style_spans = style_reference
        else:
            style_k, style_v, style_biases = style_reference
        if style_spans is not None:
            by_bias = {}
            bias_order = []
            total_style = style_k.shape[1]
            for start, end, base_bias in style_spans:
                if start >= end:
                    continue
                if base_bias not in by_bias:
                    by_bias[base_bias] = []
                    bias_order.append(base_bias)
                ranges = by_bias[base_bias]
                if ranges and ranges[-1][1] == start:
                    ranges[-1] = (ranges[-1][0], end)
                else:
                    ranges.append((start, end))
            grouped_style = []
            for base_bias in bias_order:
                ranges = by_bias[base_bias]
                if len(ranges) == 1:
                    start, end = ranges[0]
                    gk = style_k if (start == 0 and end == total_style) else style_k[:, start:end]
                    gv = style_v if (start == 0 and end == total_style) else style_v[:, start:end]
                else:
                    gk = torch.cat([style_k[:, s:e] for s, e in ranges], dim=1)
                    gv = torch.cat([style_v[:, s:e] for s, e in ranges], dim=1)
                if gk.dtype != q.dtype:
                    gk = gk.to(q.dtype)
                    gv = gv.to(q.dtype)
                grouped_style.append((gk, gv, base_bias))

    def _lse_attn(qh, kh, vh):
        if not (qh.is_cuda and qh.dtype in (torch.float16, torch.bfloat16)):
            raise RuntimeError("no fused kernel")
        try:
            out, lse = torch.ops.aten._scaled_dot_product_flash_attention(qh, kh, vh, 0.0, False, False)[:2]
        except (RuntimeError, AttributeError):
            out, lse = torch.ops.aten._scaled_dot_product_efficient_attention(qh, kh, vh, None, True, 0.0, False)[:2]
        return out.float(), lse.float()[..., :qh.shape[2], None]

    def _lse_shared(qh, kr, vr):
        n, hh, ss, dd = qh.shape
        if n == 1:
            return _lse_attn(qh, kr, vr)
        o, l = _lse_attn(qh.transpose(0, 1).reshape(1, hh, n * ss, dd), kr, vr)
        return o.reshape(hh, n, ss, dd).transpose(0, 1), l.reshape(hh, n, ss, 1).transpose(0, 1)

    def _merge_lse(out_a, lse_a, out_b, lse_b):
        new_lse = torch.logaddexp(lse_a, lse_b)
        merged = out_a * torch.exp(lse_a - new_lse) + out_b * torch.exp(lse_b - new_lse)
        return merged, new_lse

    def _slot_plan(slot):
        if slot_indices is not None:
            return slot_indices.get(slot)
        indices = torch.nonzero(weights[slot] > 0, as_tuple=False).flatten()
        if indices.numel() == 0:
            return None
        is_full = indices.numel() == q.shape[1]
        slot_w = weights[slot].reshape(1, -1, 1) if is_full else weights[slot, indices].reshape(1, -1, 1)
        return indices, slot_w, is_full

    seq_len = q.shape[1]
    out_dim = q.shape[2] * q.shape[3]
    can_fuse = self_bias is None and q.is_cuda and q.dtype in (torch.float16, torch.bfloat16) and (style_reference is None or grouped_style is not None)
    want_fused = can_fuse and any(
        use_char or (use_style and any(base_bias + (_math.log(max(1.0 - style_fidelity, 1e-6)) if flag != 0 else 0.0) != 0.0 for _, _, base_bias in grouped_style))
        for flag, (use_style, use_char) in zip(flags, chunk_modes)
    )

    if want_fused:
        try:
            qh_all = q.transpose(1, 2)
            target_out_all, target_lse_all = _lse_attn(qh_all, k.transpose(1, 2), v.transpose(1, 2))
            result = None if len(flags) == 1 else torch.empty((q.shape[0], seq_len, out_dim), device=q.device, dtype=q.dtype)
            for chunk, (flag, (use_style, use_char)) in enumerate(zip(flags, chunk_modes)):
                sl = slice(chunk * batch, (chunk + 1) * batch)
                base_out_h = target_out_all[sl]
                base_lse_h = target_lse_all[sl]
                if not use_style and not use_char:
                    chunk_res = base_out_h.to(q.dtype).transpose(1, 2).reshape(batch, seq_len, out_dim)
                    if result is None:
                        return chunk_res
                    result[sl] = chunk_res
                    continue
                qh_sl = qh_all[sl]
                if use_style:
                    style_extra = _math.log(max(1.0 - style_fidelity, 1e-6)) if flag != 0 else 0.0
                    for gk, gv, base_bias in grouped_style:
                        o_s, l_s = _lse_shared(qh_sl, gk.transpose(1, 2), gv.transpose(1, 2))
                        bias_val = base_bias + style_extra
                        if bias_val != 0.0:
                            l_s = l_s + bias_val
                        base_out_h, base_lse_h = _merge_lse(base_out_h, base_lse_h, o_s, l_s)
                chunk_res = base_out_h.to(q.dtype).transpose(1, 2).reshape(batch, seq_len, out_dim)
                if use_char:
                    reference_bias = strength + (_math.log(max(1.0 - fidelity, 1e-6)) if flag != 0 else 0.0)
                    for slot, (ref_k, ref_v) in references.items():
                        plan = _slot_plan(slot)
                        if plan is None:
                            continue
                        indices, slot_w, is_full = plan
                        rk = ref_k.to(q.dtype) if ref_k.dtype != q.dtype else ref_k
                        rv = ref_v.to(q.dtype) if ref_v.dtype != q.dtype else ref_v
                        slot_w = slot_w.to(q.dtype) if slot_w.dtype != q.dtype else slot_w
                        if is_full:
                            o_r, l_r = _lse_shared(qh_sl, rk.transpose(1, 2), rv.transpose(1, 2))
                            if reference_bias != 0.0:
                                l_r = l_r + reference_bias
                            delta_h = (o_r - base_out_h) * torch.sigmoid(l_r - base_lse_h)
                            delta = delta_h.to(q.dtype).transpose(1, 2).reshape(batch, seq_len, out_dim)
                            chunk_res = chunk_res + delta * slot_w
                        else:
                            q_sub_h = qh_sl.index_select(2, indices)
                            o_r, l_r = _lse_shared(q_sub_h, rk.transpose(1, 2), rv.transpose(1, 2))
                            if reference_bias != 0.0:
                                l_r = l_r + reference_bias
                            base_o_sub = base_out_h.index_select(2, indices)
                            base_l_sub = base_lse_h.index_select(2, indices)
                            delta_h = (o_r - base_o_sub) * torch.sigmoid(l_r - base_l_sub)
                            delta = delta_h.to(q.dtype).transpose(1, 2).reshape(batch, -1, out_dim)
                            chunk_res.index_add_(1, indices, delta * slot_w)
                if result is None:
                    return chunk_res
                result[sl] = chunk_res
            return result
        except RuntimeError:
            pass

    sb = self_bias.to(device=q.device, dtype=q.dtype) if self_bias is not None else None
    all_use_style = all(use_style for use_style, _ in chunk_modes)
    if all_use_style:
        original_out = None
        result = None if len(flags) == 1 else torch.empty((q.shape[0], seq_len, out_dim), device=q.device, dtype=q.dtype)
    else:
        original_out = (
            _masked_attn_op(q, k, v, options, sb)
            if sb is not None
            else original(q, k, v, transformer_options=options, preferred_attention=preferred_attention)
        )
        result = original_out.clone()

    for chunk, (flag, (use_style, use_char)) in enumerate(zip(flags, chunk_modes)):
        sl = slice(chunk * batch, (chunk + 1) * batch)
        if not use_style and not use_char:
            continue
        sb_chunk = (sb[sl] if sb.shape[0] > 1 else sb) if sb is not None else None
        if use_style:
            style_extra = _math.log(max(1.0 - style_fidelity, 1e-6)) if flag != 0 else 0.0
            chunk_style_bias = style_biases + style_extra
            if grouped_style is not None:
                all_style_zero = all(base_bias + style_extra == 0.0 for _, _, base_bias in grouped_style)
            else:
                all_style_zero = bool((chunk_style_bias == 0).all())
            sk = style_k.expand(batch, -1, -1, -1)
            sv = style_v.expand(batch, -1, -1, -1)
            style_keys = torch.cat((sk, k[sl]), dim=1)
            style_values = torch.cat((sv, v[sl]), dim=1)
            if sb_chunk is not None:
                style_bias = torch.empty((sb_chunk.shape[0], 1, seq_len, style_keys.shape[1]), device=q.device, dtype=q.dtype)
                style_bias[..., :style_k.shape[1]] = chunk_style_bias
                style_bias[..., style_k.shape[1]:] = sb_chunk
                base_out = _masked_attn_op(q[sl], style_keys, style_values, options, style_bias)
            elif all_style_zero:
                base_out = original(q[sl], style_keys, style_values, transformer_options=options, preferred_attention=preferred_attention)
            else:
                style_bias = torch.zeros(1, 1, 1, style_keys.shape[1], device=q.device, dtype=q.dtype)
                style_bias[..., :style_k.shape[1]] = chunk_style_bias
                base_out = _masked_attn_op(q[sl], style_keys, style_values, options, style_bias)
            if result is None:
                chunk_res = base_out.clone() if use_char else base_out
            else:
                result[sl] = base_out
                chunk_res = result[sl]
        else:
            base_out = original_out[sl]
            chunk_res = result[sl]
        if not use_char:
            if result is None:
                return chunk_res
            continue
        reference_bias = strength + (_math.log(max(1.0 - fidelity, 1e-6)) if flag != 0 else 0.0)
        for slot, (ref_k, ref_v) in references.items():
            plan = _slot_plan(slot)
            if plan is None:
                continue
            indices, slot_w, is_full = plan
            slot_w = slot_w.to(q.dtype) if slot_w.dtype != q.dtype else slot_w
            query = q[sl] if is_full else q[sl].index_select(1, indices)
            rk = ref_k.expand(batch, -1, -1, -1)
            rv = ref_v.expand(batch, -1, -1, -1)
            if use_style:
                sk = style_k.expand(batch, -1, -1, -1)
                sv = style_v.expand(batch, -1, -1, -1)
                keys = torch.cat((sk, rk, k[sl]), dim=1)
                values = torch.cat((sv, rv, v[sl]), dim=1)
                if sb_chunk is not None:
                    q_sb = sb_chunk if is_full else sb_chunk.index_select(2, indices)
                    bias = torch.empty((q_sb.shape[0], 1, q_sb.shape[2], keys.shape[1]), device=q.device, dtype=q.dtype)
                    style_len = style_k.shape[1]
                    ref_len = ref_k.shape[1]
                    bias[..., :style_len] = chunk_style_bias
                    bias[..., style_len:style_len + ref_len] = reference_bias
                    bias[..., style_len + ref_len:] = q_sb
                    attended = _masked_attn_op(query, keys, values, options, bias)
                elif all_style_zero and reference_bias == 0.0:
                    attended = original(query, keys, values, transformer_options=options, preferred_attention=preferred_attention)
                else:
                    bias = torch.zeros(1, 1, 1, keys.shape[1], device=q.device, dtype=q.dtype)
                    style_len = style_k.shape[1]
                    ref_len = ref_k.shape[1]
                    bias[..., :style_len] = chunk_style_bias
                    bias[..., style_len:style_len + ref_len] = reference_bias
                    attended = _masked_attn_op(query, keys, values, options, bias)
            else:
                keys = torch.cat((rk, k[sl]), dim=1)
                values = torch.cat((rv, v[sl]), dim=1)
                if sb_chunk is not None:
                    q_sb = sb_chunk if is_full else sb_chunk.index_select(2, indices)
                    bias = torch.empty((q_sb.shape[0], 1, q_sb.shape[2], keys.shape[1]), device=q.device, dtype=q.dtype)
                    ref_len = ref_k.shape[1]
                    bias[..., :ref_len] = reference_bias
                    bias[..., ref_len:] = q_sb
                    attended = _masked_attn_op(query, keys, values, options, bias)
                elif reference_bias == 0.0:
                    attended = original(query, keys, values, transformer_options=options, preferred_attention=preferred_attention)
                else:
                    bias = torch.zeros(1, 1, 1, keys.shape[1], device=q.device, dtype=q.dtype)
                    bias[..., :ref_k.shape[1]] = reference_bias
                    attended = _masked_attn_op(query, keys, values, options, bias)
            if is_full:
                chunk_res = chunk_res + (attended - base_out) * slot_w
                if result is not None:
                    result[sl] = chunk_res
            else:
                delta = attended - base_out.index_select(1, indices)
                chunk_res.index_add_(1, indices, delta * slot_w)
        if result is None:
            return chunk_res
    return result


class SnapRef:
    """Per-execution state attached to the existing spatial ModelPatcher."""

    def __init__(self, model, clip, vae, images, path, mode="char", megapixels=1.0, strength=1.0, fidelity=1.0, *,
                 style_images=None, style_megapixels=1.0, style_strength=1.0, style_fidelity=1.0,
                 two_characters=False, snapref_cache_max=DEFAULT_SNAPREF_CACHE_MAX):
        self.adapter = _Adapter(path, model)
        self.two_characters = bool(two_characters)
        self.mode = duo_mode(mode, self.two_characters) if images and strength > 0 else mode
        self.strength = math.log(strength) if strength > 0 else 0.0
        self.fidelity = fidelity
        self.style_strength = float(style_strength)
        self.style_fidelity = float(style_fidelity)
        self.refs = {}
        self.style_refs = []
        self.buffers = {}
        self.style_buffers = {}
        cache_max = normalize_snapref_cache_max(snapref_cache_max)
        if cache_max <= 0:
            clear_ref_latent_cache()
        else:
            hook_memory_release()
            _trim_ref_latent_cache(cache_max)
        if images and strength > 0:
            if self.mode in DUO_MODES:
                self.adapter.check_mode(self.mode, path)
                total_refs = sum(
                    len(slot_images) if isinstance(slot_images, list) else 1
                    for slot_images in images.values()
                )
                if total_refs > DUO_MAX:
                    raise ValueError(
                        f"SnapRef two_characters 모드는 캐릭터당 1장씩 최대 {DUO_MAX}장만 지원합니다 ({total_refs}장 전달됨)."
                    )
            for slot, slot_images in images.items():
                self.refs[slot] = []
                for index, image in enumerate(slot_images if isinstance(slot_images, list) else [slot_images]):
                    latent, width, height, cached = self._encode_image_latent_cached(
                        model, vae, image, megapixels, cache_max=cache_max,
                    )
                    self.refs[slot].append(latent)
                    suffix = ", cached" if cached else ""
                    print(f"[SnapRef] Reference region={slot}, image={index + 1}, size={width}x{height}, mode={self.mode}{suffix}")
            print(f"[SnapRef] Strength={strength}, Fidelity={fidelity}"
                  + (", two_characters=True" if self.mode in DUO_MODES else ""))
        if style_images and style_strength > 0:
            self.adapter.check_mode("style", path)
            for index, entry in enumerate(style_images):
                if isinstance(entry, tuple) and len(entry) == 2:
                    image, weight = entry
                else:
                    image, weight = entry, 1.0
                weight = float(weight)
                if weight <= 0:
                    continue
                latent, width, height, cached = self._encode_image_latent_cached(
                    model, vae, image, style_megapixels, cache_max=cache_max,
                )
                self.style_refs.append((latent, weight))
                suffix = ", cached" if cached else ""
                print(f"[SnapRef] Style reference image={index + 1}, size={width}x{height}, weight={weight}, mode=style{suffix}")
            if self.style_refs:
                print(f"[SnapRef] Style strength={style_strength}, fidelity={style_fidelity}, count={len(self.style_refs)}")
        self.cond = clip.encode_from_tokens_scheduled(clip.tokenize(""))[0]

    @staticmethod
    def _encode_image_latent_cached(model, vae, image, megapixels, *, cache_max=DEFAULT_SNAPREF_CACHE_MAX):
        limit = normalize_snapref_cache_max(cache_max)
        sample = image[:1]
        cache_key = None
        if limit > 0:
            raw = sample.detach().cpu().contiguous().numpy().tobytes()
            digest = hashlib.blake2b(raw, digest_size=16).hexdigest()
            cache_key = (
                digest,
                tuple(sample.shape),
                str(sample.dtype),
                round(float(megapixels), 6),
                _ref_vae_signature(model, vae),
            )
            with _REF_LATENT_CACHE_LOCK:
                cached = _REF_LATENT_CACHE.get(cache_key)
                if cached is not None:
                    _REF_LATENT_CACHE.move_to_end(cache_key)
                    return cached[0], cached[1], cached[2], True
        pixels = sample.movedim(-1, 1)
        h, w = pixels.shape[-2:]
        scale = min(1.0, (megapixels * 1024 * 1024 / (w * h)) ** 0.5)
        width, height = max(16, int(w * scale) // 16 * 16), max(16, int(h * scale) // 16 * 16)
        pixels = comfy.utils.common_upscale(pixels, width, height, "lanczos", "disabled").movedim(1, -1)
        latent = vae.encode(pixels[..., :3])
        if latent.ndim == 4:
            latent = latent.unsqueeze(2)
        result = model.get_model_object("process_latent_in")(latent).detach().cpu()
        if cache_key is not None:
            with _REF_LATENT_CACHE_LOCK:
                _REF_LATENT_CACHE[cache_key] = (result, width, height)
                _REF_LATENT_CACHE.move_to_end(cache_key)
                while len(_REF_LATENT_CACHE) > limit:
                    _REF_LATENT_CACHE.popitem(last=False)
        return result, width, height, False

    @classmethod
    def _encode_image_latent(cls, model, vae, image, megapixels, *, cache_max=DEFAULT_SNAPREF_CACHE_MAX):
        latent, width, height, _ = cls._encode_image_latent_cached(
            model, vae, image, megapixels, cache_max=cache_max,
        )
        return latent, width, height

    @property
    def has_style(self):
        return bool(self.style_refs)

    @property
    def active_modes(self):
        modes = []
        if self.refs:
            modes.append(self.mode)
        if self.style_refs:
            modes.append("style")
        return tuple(modes)

    def target_branches(self):
        """Target-stream branches (e.g. v3 duo_tgt) active on reference-reading rows."""
        if not self.refs:
            return []
        return self.adapter.branches_for(self.mode, stream="tgt")

    def style_start_block(self, dit):
        """Skip early style blocks (10/28 depth) in combined char+style Mix mode; keep 0 in style-only mode."""
        if not self.style_refs or not self.refs:
            return 0
        return style_first_block(len(dit.blocks))

    def release_ref_adapters(self):
        self.adapter.release_ref_adapters()

    def clear(self):
        self.adapter.clear()
        self.buffers.clear()
        self.style_buffers.clear()

    @staticmethod
    def _latent_tokens(dit, ref):
        return (math.ceil(ref.shape[2] / dit.patch_temporal)
                * math.ceil(ref.shape[3] / dit.patch_spatial)
                * math.ceil(ref.shape[4] / dit.patch_spatial))

    def token_counts(self, dit):
        return {slot: [self._latent_tokens(dit, ref) for ref in refs]
                for slot, refs in self.refs.items()}

    def style_token_counts(self, dit):
        return [self._latent_tokens(dit, ref) for ref, _weight in self.style_refs]

    def memory_required(self, dit, dtype):
        elem = comfy.model_management.dtype_size(dtype)
        char_tokens = sum(sum(counts) for counts in self.token_counts(dit).values())
        char_bytes = char_tokens * dit.model_channels * 2 * len(dit.blocks) * elem
        style_tokens = sum(self.style_token_counts(dit))
        style_blocks = max(0, len(dit.blocks) - self.style_start_block(dit)) if style_tokens else 0
        style_bytes = style_tokens * dit.model_channels * 2 * style_blocks * elem
        return char_bytes + style_bytes

    def allocate(self, dit, device, dtype):
        # Allocate persistent K/V before loading the diffusion model, so both
        # static and dynamic VRAM loaders see its actual resident footprint.
        self.buffers[device, dtype] = {
            slot: [tuple(torch.empty((1, sum(counts), dit.num_heads, dit.model_channels // dit.num_heads),
                                     device=device, dtype=dtype) for _ in range(2))
                   for _ in dit.blocks]
            for slot, counts in self.token_counts(dit).items()
        }
        style_counts = self.style_token_counts(dit)
        if style_counts:
            start_block = self.style_start_block(dit)
            self.style_buffers[device, dtype] = [
                None if index < start_block else tuple(
                    torch.empty((1, sum(style_counts), dit.num_heads, dit.model_channels // dit.num_heads),
                                device=device, dtype=dtype)
                    for _ in range(2)
                )
                for index in range(len(dit.blocks))
            ]
        for scale, source in self.adapter.ref_entries_for_modes(self.active_modes):
            _device_adapter(source, scale, device, dtype, self.adapter.device_adapters)

    def _prepare_context(self, dit, x):
        cond, metadata = self.cond
        ids, weights = metadata.get("t5xxl_ids"), metadata.get("t5xxl_weights")
        return dit.preprocess_text_embeds(
            cond.to(x.device, x.dtype),
            None if ids is None else ids.unsqueeze(0).to(x.device),
            None if weights is None else weights.unsqueeze(0).unsqueeze(-1).to(x.device, x.dtype),
        )

    def prepare(self, dit, x, region_boxes=None):
        if not self.refs:
            return {}
        box_key = tuple(sorted(
            (slot, tuple(round(float(v), 4) for v in box))
            for slot, box in (region_boxes or {}).items()
        ))
        key = (id(dit), tuple(x.shape[-2:]), x.device, x.dtype, box_key)
        if key not in self.adapter.cache:
            self.adapter.cache.clear()
            context = self._prepare_context(dit, x)
            try:
                records = self.buffers[x.device, x.dtype]
                token_counts = self.token_counts(dit)
                for slot, refs in self.refs.items():
                    offset = 0
                    region_box = (region_boxes or {}).get(slot)
                    for ref, count in zip(refs, token_counts[slot]):
                        record = [tuple(value[:, offset:offset + count] for value in block) for block in records[slot]]
                        _encode_reference(
                            self.adapter, dit, ref.to(x.device, x.dtype), context, x.shape[-2:], self.mode, record,
                            region_box=region_box,
                        )
                        offset += count
                self.adapter.cache[key] = records
            except Exception as exc:
                self.adapter.clear()
                print(f"[SnapRef] Reference encoding failed: regions={list(self.refs)}, error={exc}")
                traceback.print_exc()
                raise
            print(f"[SnapRef] Cached reference K/V: regions={list(self.refs)}, blocks={len(dit.blocks)}, mode={self.mode}, region_boxes={dict(box_key)}")
        return self.adapter.cache[key]

    def prepare_style(self, dit, x):
        if not self.style_refs:
            return None
        key = (id(dit), tuple(x.shape[-2:]), x.device, x.dtype)
        if key not in self.adapter.style_cache:
            self.adapter.style_cache.clear()
            context = self._prepare_context(dit, x)
            start_block = self.style_start_block(dit)
            try:
                records = self.style_buffers[x.device, x.dtype]
                counts = self.style_token_counts(dit)
                biases = torch.empty((1, 1, 1, sum(counts)), device=x.device, dtype=x.dtype)
                spans = []
                offset = 0
                for (ref, weight), count in zip(self.style_refs, counts):
                    record = [
                        None if block is None else tuple(value[:, offset:offset + count] for value in block)
                        for block in records
                    ]
                    _encode_reference(self.adapter, dit, ref.to(x.device, x.dtype), context, x.shape[-2:], "style", record)
                    base_bias = math.log(max(self.style_strength * weight, 1e-6))
                    biases[..., offset:offset + count] = base_bias
                    if spans and spans[-1][1] == offset and spans[-1][2] == base_bias:
                        spans[-1] = (spans[-1][0], offset + count, base_bias)
                    else:
                        spans.append((offset, offset + count, base_bias))
                    offset += count
                self.adapter.style_cache[key] = [
                    None if block is None else (block[0], block[1], biases, spans)
                    for block in records
                ]
            except Exception as exc:
                self.adapter.clear()
                print(f"[SnapRef] Style reference encoding failed: count={len(self.style_refs)}, error={exc}")
                traceback.print_exc()
                raise
            print(f"[SnapRef] Cached style reference K/V: images={len(self.style_refs)}, blocks={len(dit.blocks)}, from_block={start_block}")
        return self.adapter.style_cache[key]
