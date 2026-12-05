"""1-Pass online Image-to-Text (i2t) attention silhouette routing for MOSS-Image.

Replaces rigid rectangular character BBoxes with occlusion-aware soft silhouette
masks extracted live from MOSSImage's mid/late single-stream DiT attention:
  - Step 0 (or early warm-up steps on long schedules): character Spatial LoRA
    and multi-character SnapRef stay inactive while MOSS freely composes the
    interaction pose and the router probes i2t attention on 7 mid/late layers.
  - Remaining steps: both ``soya_moss_spatial_lora`` and ``soya_snapref_moss``
    consume the same per-token soft silhouette weights ``(C, H*W)``, with
    explicit non-character (background / headless-panel / speech-bubble) token
    competition keeping background and detail insets untouched.
  - Hiresfix: reuses the converged first-pass silhouette masks bilinearly
    upsampled to the 2x latent grid from Step 0 with zero extra probing.
"""
from __future__ import annotations

from collections import OrderedDict
import json
import logging
import math
from pathlib import Path
from typing import Optional, Sequence
import uuid

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

import comfy.patcher_extension


log = logging.getLogger("soya_moss_attention_routing")

CHARACTER_ROUTING_KEY = "workflow.character_routing"
CHARACTER_ROUTING_MODES = ("attention", "bbox")
DEFAULT_CHARACTER_ROUTING = "bbox"

MOSS_CHAR_TOKENS_META_KEY = "soya_moss_char_tokens"
MOSS_ATTN_ROUTER_KEY = "soya_moss_attention_router"
MOSS_ATTN_ROUTER_WRAPPER_KEY = "soya_moss_attention_router"
MOSS_ATTN_MASKS_ATTACHMENT = "soya_moss_attention_masks"

# 7 evenly spaced mid/late blocks out of MOSSImage's 42 layers give crisp
# occlusion-aware silhouettes at <0.5s total overhead per generation.
PROBE_LAYERS = frozenset({14, 18, 22, 26, 30, 34, 38})


def _valid_bbox(value) -> bool:
    return (
        isinstance(value, (list, tuple))
        and len(value) == 4
        and all(
            not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))
            for v in value
        )
    )


def has_missing_character_bbox(layout) -> bool:
    """Return True when any character item in ``layout`` omits a valid bbox."""
    if not isinstance(layout, dict):
        return False
    for item in layout.get("items") or ():
        if not isinstance(item, dict):
            continue
        if str(item.get("label") or "").strip().lower() == "character":
            if not _valid_bbox(item.get("bbox")):
                return True
    return False


def resolve_character_routing(payload) -> str:
    """Resolve MOSS character routing mode ('attention' or 'bbox') from payload.

    Explicit ``workflow.character_routing`` takes precedence unless a character
    item actually has no bbox, in which case attention routing is required.
    """
    if not isinstance(payload, dict):
        return DEFAULT_CHARACTER_ROUTING
    layout = payload.get("moss") if isinstance(payload.get("moss"), dict) else {}
    workflow = payload.get("workflow") if isinstance(payload.get("workflow"), dict) else {}
    raw = str(workflow.get("character_routing") or "").strip().lower()
    if raw == "attention":
        return "attention"
    if has_missing_character_bbox(layout):
        return "attention"
    if raw == "bbox":
        return "bbox"
    return DEFAULT_CHARACTER_ROUTING


def character_names_in_layout(layout) -> list[str]:
    """Return distinct canonical character names present in ``layout['items']``."""
    if not isinstance(layout, dict):
        return []
    seen = set()
    names = []
    for item in layout.get("items") or ():
        if not isinstance(item, dict):
            continue
        if str(item.get("label") or "").strip().lower() != "character":
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        key = name.casefold()
        if key not in seen:
            seen.add(key)
            names.append(name)
    return names


def _locate_character_char_spans(moss_text: str, layout: dict) -> list[tuple[str, list[tuple[int, int]]]]:
    """Find character caption character-offset spans inside serialized ``moss_text``."""
    if not isinstance(layout, dict) or not moss_text:
        return []
    grouped: "OrderedDict[str, tuple[str, list[tuple[int, int]]]]" = OrderedDict()
    search_from = 0
    for item in layout.get("items") or ():
        if not isinstance(item, dict):
            continue
        if str(item.get("label") or "").strip().lower() != "character":
            continue
        name = str(item.get("name") or "").strip()
        caption = str(item.get("caption") or "").strip()
        if not name or not caption:
            continue
        # Match JSON-escaped caption string first; fall back to raw substring.
        escaped = json.dumps(caption, ensure_ascii=False)[1:-1]
        idx = moss_text.find(escaped, search_from)
        span_len = len(escaped)
        if idx < 0:
            idx = moss_text.find(escaped)
        if idx < 0:
            idx = moss_text.find(caption, search_from)
            span_len = len(caption)
        if idx < 0:
            idx = moss_text.find(caption)
            span_len = len(caption)
        if idx < 0:
            continue
        key = name.casefold()
        if key not in grouped:
            grouped[key] = (name, [])
        grouped[key][1].append((idx, idx + span_len))
        search_from = idx + span_len
    return list(grouped.values())


def extract_moss_character_tokens(clip, moss_text: str, layout: dict, tokens_dict=None) -> Optional[dict]:
    """Map character captions and non-character content in ``moss_text`` to token indices."""
    grouped_spans = _locate_character_char_spans(moss_text, layout)
    if not grouped_spans or clip is None:
        return None
    if tokens_dict is None:
        try:
            tokens_dict = clip.tokenize(moss_text)
        except Exception as exc:
            log.warning("[MOSS:ATTN] tokenize failed: %s", exc)
            return None
    if not isinstance(tokens_dict, dict) or not tokens_dict:
        return None
    key = next(iter(tokens_dict))
    flat_ids = [int(tok[0]) for chunk in tokens_dict[key] for tok in chunk if isinstance(tok[0], (int, float))]
    text_len = len(flat_ids)
    if text_len == 0:
        return None

    outer_tok = getattr(clip, "tokenizer", None)
    sub_tok = getattr(outer_tok, key, None) if outer_tok is not None else None
    inner_tok = getattr(sub_tok, "tokenizer", None) if sub_tok is not None else None

    char_names: list[str] = []
    char_keys: list[str] = []
    char_occ_spans: list[list[list[int]]] = []
    used_char_tokens: set[int] = set()
    bg_tokens: list[int] = []

    mapped_via_offsets = False
    if inner_tok is not None:
        if moss_text.startswith("<|im_start|>"):
            llama_text = moss_text
            offset_shift = 0
            stripped_lead = 0
            content_start = 0
            content_end = len(moss_text)
        else:
            prefix = "<|im_start|>user\n"
            suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n"
            stripped = moss_text.strip()
            llama_text = prefix + stripped + suffix
            offset_shift = len(prefix)
            stripped_lead = len(moss_text) - len(moss_text.lstrip())
            content_start = len(prefix)
            content_end = len(prefix) + len(stripped)
        try:
            enc = inner_tok(llama_text, add_special_tokens=False, return_offsets_mapping=True)
            offsets = enc.get("offset_mapping")
            enc_ids = enc.get("input_ids")
            if offsets is not None and enc_ids is not None and len(enc_ids) == text_len:
                for display_name, span_list in grouped_spans:
                    occs = []
                    for cs, ce in span_list:
                        ts = offset_shift + max(0, cs - stripped_lead)
                        te = offset_shift + max(0, ce - stripped_lead)
                        idxs = [i for i, (a, b) in enumerate(offsets) if b > ts and a < te]
                        if idxs:
                            occs.append(idxs)
                            used_char_tokens.update(idxs)
                    if occs:
                        char_names.append(display_name)
                        char_keys.append(display_name.casefold())
                        char_occ_spans.append(occs)
                bg_tokens = [
                    i for i, (a, b) in enumerate(offsets)
                    if b > content_start and a < content_end and i not in used_char_tokens
                ]
                mapped_via_offsets = True
        except Exception as exc:
            log.debug("[MOSS:ATTN] offset_mapping unavailable, using subsequence fallback: %s", exc)

    if not mapped_via_offsets and inner_tok is not None:
        for display_name, span_list in grouped_spans:
            occs = []
            search_tok = 0
            for cs, ce in span_list:
                sub_text = moss_text[cs:ce]
                try:
                    sub_ids = list(inner_tok(sub_text, add_special_tokens=False)["input_ids"])
                except Exception:
                    continue
                if not sub_ids:
                    continue
                core = sub_ids[1:-1] if len(sub_ids) > 4 else sub_ids
                found_pos = None
                for start_at in (search_tok, 0):
                    for pos in range(start_at, text_len - len(core) + 1):
                        if flat_ids[pos:pos + len(core)] == core:
                            found_pos = pos
                            break
                    if found_pos is not None:
                        break
                if found_pos is not None:
                    s = max(0, found_pos - 1) if len(sub_ids) > 4 else found_pos
                    e = min(text_len, found_pos + len(core) + 1) if len(sub_ids) > 4 else found_pos + len(core)
                    idxs = list(range(s, e))
                    occs.append(idxs)
                    used_char_tokens.update(idxs)
                    search_tok = e
            if occs:
                char_names.append(display_name)
                char_keys.append(display_name.casefold())
                char_occ_spans.append(occs)
        lo_bound = 0
        hi_bound = text_len
        if not moss_text.startswith("<|im_start|>"):
            try:
                lo_bound = len(inner_tok("<|im_start|>user\n", add_special_tokens=False)["input_ids"])
                suf_len = len(inner_tok("<|im_end|>\n<|im_start|>assistant\n<think>\n", add_special_tokens=False)["input_ids"])
                hi_bound = max(lo_bound, text_len - suf_len)
            except Exception:
                lo_bound = 3 if text_len > 12 else 0
                hi_bound = text_len - 6 if text_len > 12 else text_len
        bg_tokens = [i for i in range(lo_bound, hi_bound) if i not in used_char_tokens]

    if not char_names:
        return None
    return {
        "char_names": char_names,
        "char_keys": char_keys,
        "char_occ_spans": char_occ_spans,
        "bg_tokens": bg_tokens,
        "text_len": text_len,
    }


def _gaussian_blur_2d(x: torch.Tensor, kernel_size: int = 7, sigma: float = 1.2) -> torch.Tensor:
    """Apply separable 2D Gaussian smoothing to a ``(C, H, W)`` float tensor."""
    h, w = int(x.shape[-2]), int(x.shape[-1])
    max_odd = 2 * min(h, w) - 1
    k = min(kernel_size, max_odd)
    if k % 2 == 0:
        k -= 1
    if k <= 1 or sigma <= 0:
        return x
    coords = torch.arange(k, dtype=torch.float32, device=x.device) - (k - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    g = g / g.sum()
    k2d = (g[:, None] * g[None, :])[None, None, :, :]
    pad = k // 2
    inp = F.pad(x.unsqueeze(1), (pad, pad, pad, pad), mode="reflect")
    return F.conv2d(inp, k2d).squeeze(1)


def compute_attention_weights(
    char_attn_chw: torch.Tensor,
    bg_attn_hw: Optional[torch.Tensor] = None,
    *,
    blur_sigma: float = 1.2,
    sharpness: float = 8.0,
    fg_low: float = 0.20,
    fg_high: float = 0.44,
    min_weight: float = 0.05,
) -> torch.Tensor:
    """Convert raw ``(C, H, W)`` i2t attention + ``(H, W)`` BG attention into soft exclusive weights."""
    ch = char_attn_chw.float()
    if ch.ndim != 3 or ch.shape[0] == 0 or ch.shape[1] == 0 or ch.shape[2] == 0:
        return ch.new_zeros(ch.shape)
    if blur_sigma > 0:
        ch = _gaussian_blur_2d(ch, kernel_size=7, sigma=blur_sigma)

    has_bg = bg_attn_hw is not None and bg_attn_hw.numel() == ch.shape[1] * ch.shape[2] and float(bg_attn_hw.max()) > 0.0
    if has_bg:
        bg = bg_attn_hw.float().reshape(1, ch.shape[1], ch.shape[2])
        if blur_sigma > 0:
            bg = _gaussian_blur_2d(bg, kernel_size=7, sigma=blur_sigma)
        bg = bg.squeeze(0)
        char_total = ch.sum(dim=0)
        char_share = char_total / (char_total + bg + 1e-6)
        flat_share = char_share.reshape(-1)
        cs_lo = torch.quantile(flat_share, 0.15)
        cs_hi = torch.quantile(flat_share, 0.98)
        share_span = float(cs_hi - cs_lo)
        if share_span > 1e-6:
            share_norm = ((char_share - cs_lo) / share_span).clamp(0.0, 1.0)
        else:
            share_norm = torch.ones_like(char_share)
    else:
        share_norm = None

    norm_list = []
    for c in range(ch.shape[0]):
        flat = ch[c].reshape(-1)
        lo = torch.quantile(flat, 0.15)
        hi = torch.quantile(flat, 0.992)
        span = float(hi - lo)
        if span < 1e-8:
            norm_list.append(torch.zeros_like(ch[c]))
        else:
            norm_list.append(((ch[c] - lo) / span).clamp(0.0, 1.0))
    norm = torch.stack(norm_list, dim=0)

    if norm.shape[0] > 1:
        comp = torch.softmax(norm * sharpness, dim=0)
    else:
        comp = torch.ones_like(norm)

    fg_peak = norm.max(dim=0).values
    fg = fg_peak if share_norm is None else torch.minimum(fg_peak, (share_norm * 1.35).clamp(0.0, 1.0))
    fg_gate = ((fg - fg_low) / max(1e-6, fg_high - fg_low)).clamp(0.0, 1.0)
    weights = comp * fg_gate.unsqueeze(0)
    weights = torch.where(weights >= min_weight, weights, torch.zeros_like(weights))
    total = weights.sum(dim=0, keepdim=True).clamp(min=1.0)
    return weights / total


def schedule_for_steps(steps: int, *, has_cached_masks: bool = False) -> tuple[int, int]:
    """Choose ``(switch_step, max_record_step)`` appropriate for the sampling schedule."""
    if has_cached_masks:
        return 0, 0
    steps = max(1, int(steps or 1))
    if steps <= 1:
        return 0, 1
    if steps <= 6:
        return 1, 2
    if steps <= 12:
        return 1, 3
    switch = max(2, int(round(steps * 0.12)))
    return switch, min(steps, switch + 4)


class MossAttentionRouter:
    """Shared per-sample 1-Pass attention probe and silhouette mask supplier."""

    def __init__(
        self,
        token_info: Optional[dict],
        *,
        steps: int = 5,
        cached_masks: Optional[dict] = None,
    ):
        self.cached_masks = cached_masks if (isinstance(cached_masks, dict) and torch.is_tensor(cached_masks.get("weights_chw"))) else None
        self.switch_step, self.max_record_step = schedule_for_steps(
            steps, has_cached_masks=self.cached_masks is not None,
        )
        if self.cached_masks is not None:
            self.char_keys: list[str] = list(self.cached_masks.get("char_keys") or [])
            self.char_names: list[str] = list(self.cached_masks.get("char_names") or self.char_keys)
            self.char_occ_spans: list[list[torch.Tensor]] = []
            self.bg_span: Optional[torch.Tensor] = None
            self.text_len: int = 0
        else:
            info = token_info or {}
            self.char_names = list(info.get("char_names") or [])
            self.char_keys = list(info.get("char_keys") or [n.casefold() for n in self.char_names])
            self.char_occ_spans = [
                [torch.tensor(idxs, dtype=torch.long) for idxs in occs if idxs]
                for occs in (info.get("char_occ_spans") or [])
            ]
            bg = info.get("bg_tokens") or []
            self.bg_span = torch.tensor(bg, dtype=torch.long) if bg else None
            self.text_len = int(info.get("text_len") or 0)

        self._cond_step = 0
        self.current_step = -1
        self._lat_h = 0
        self._lat_w = 0
        self._acc_char: Optional[torch.Tensor] = None
        self._acc_bg: Optional[torch.Tensor] = None
        self._acc_count = 0
        self._weights_cache: Optional[torch.Tensor] = None
        self._weights_cache_count = -1

    def reset(self) -> None:
        self._cond_step = 0
        self.current_step = -1
        self._lat_h = 0
        self._lat_w = 0
        self._acc_char = None
        self._acc_bg = None
        self._acc_count = 0
        self._weights_cache = None
        self._weights_cache_count = -1

    @property
    def active(self) -> bool:
        return bool(self.char_keys) and (self.cached_masks is not None or self.text_len > 0)

    def is_warming_up(self) -> bool:
        if self.cached_masks is not None:
            return False
        return self.current_step < self.switch_step or self._acc_count == 0

    def _begin_forward(self, has_cond: bool, lat_h: int, lat_w: int) -> None:
        if has_cond:
            self.current_step = self._cond_step
            self._cond_step += 1
            if (lat_h, lat_w) != (self._lat_h, self._lat_w):
                self._lat_h, self._lat_w = lat_h, lat_w
                if self.cached_masks is None:
                    self._acc_char = None
                    self._acc_bg = None
                    self._acc_count = 0
                    self._weights_cache = None
                    self._weights_cache_count = -1

    def _current_weights_chw(self) -> Optional[torch.Tensor]:
        if self.cached_masks is not None:
            return self.cached_masks["weights_chw"]
        if self._acc_char is None or self._acc_count == 0:
            return None
        if self._weights_cache is None or self._weights_cache_count != self._acc_count:
            mean_char = self._acc_char / float(self._acc_count)
            mean_bg = None if self._acc_bg is None else (self._acc_bg / float(self._acc_count))
            self._weights_cache = compute_attention_weights(mean_char, mean_bg)
            self._weights_cache_count = self._acc_count
        return self._weights_cache

    def weights_for(
        self,
        slot_names: Sequence[str],
        height: int,
        width: int,
        device,
        dtype,
    ) -> Optional[torch.Tensor]:
        """Return ``(len(slot_names), height * width)`` soft routing weights on ``(device, dtype)``."""
        if self.is_warming_up():
            return None
        base = self._current_weights_chw()
        if base is None:
            return None
        if int(base.shape[-2]) != int(height) or int(base.shape[-1]) != int(width):
            resized = F.interpolate(
                base.unsqueeze(0).float(),
                size=(int(height), int(width)),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0).clamp(0.0, 1.0)
            resized = torch.where(resized >= 0.05, resized, torch.zeros_like(resized))
            resized = resized / resized.sum(dim=0, keepdim=True).clamp(min=1.0)
        else:
            resized = base

        key_to_idx = {key: idx for idx, key in enumerate(self.char_keys)}
        channels = []
        hw = int(height) * int(width)
        for name in slot_names:
            idx = key_to_idx.get(str(name or "").strip().casefold())
            if idx is None or idx >= resized.shape[0]:
                channels.append(torch.zeros((hw,), dtype=torch.float32))
            else:
                channels.append(resized[idx].reshape(hw))
        if not channels:
            return None
        stacked = torch.stack(channels, dim=0)
        return stacked.to(device=device, dtype=dtype)

    def export_cached_masks(self) -> Optional[dict]:
        """Return converged ``(C, H, W)`` CPU weights for downstream Hiresfix reuse."""
        weights = self._current_weights_chw()
        if weights is None:
            return None
        return {
            "char_names": list(self.char_names),
            "char_keys": list(self.char_keys),
            "weights_chw": weights.detach().cpu().clone(),
        }

    def _probe_attention(self, q: torch.Tensor, k: torch.Tensor, heads: int, transformer_options: dict) -> None:
        if self.cached_masks is not None or self.current_step >= self.max_record_step:
            return
        block_idx = transformer_options.get("block_index")
        if block_idx not in PROBE_LAYERS:
            return
        hw = self._lat_h * self._lat_w
        if hw <= 0 or q.ndim != 3 or q.shape[1] != hw + self.text_len:
            return
        cu = list(transformer_options.get("cond_or_uncond") or [0])
        batch = int(q.shape[0])
        if not cu or batch % len(cu) != 0:
            return
        per = batch // len(cu)
        cond_rows = [j * per + r for j, flag in enumerate(cu) if flag == 0 for r in range(per)]
        if not cond_rows:
            return

        with torch.no_grad():
            c0 = cond_rows[0]
            dim_head = q.shape[-1] // heads
            scale = dim_head ** -0.5
            q_img = q[c0, :hw].view(hw, heads, dim_head)
            k_txt = k[c0, hw:hw + self.text_len].view(self.text_len, heads, dim_head)
            logits = torch.einsum("ihd,thd->hit", q_img, k_txt).float() * scale
            probs = torch.softmax(logits, dim=-1).mean(dim=0)  # (HW, T)

            char_maps = []
            for occs in self.char_occ_spans:
                if not occs:
                    char_maps.append(torch.zeros((self._lat_h, self._lat_w), dtype=torch.float32))
                    continue
                occ_tensors = [
                    probs[:, sp.to(probs.device)].sum(dim=-1).view(self._lat_h, self._lat_w)
                    for sp in occs
                ]
                merged = torch.stack(occ_tensors, dim=0).max(dim=0).values if len(occ_tensors) > 1 else occ_tensors[0]
                char_maps.append(merged.cpu())
            ch_stack = torch.stack(char_maps, dim=0)

            bg_map = None
            if self.bg_span is not None and self.bg_span.numel() > 0:
                bg_map = probs[:, self.bg_span.to(probs.device)].sum(dim=-1).view(self._lat_h, self._lat_w).cpu()

            if self._acc_char is None:
                self._acc_char = ch_stack
                self._acc_bg = bg_map
            else:
                self._acc_char += ch_stack
                if self._acc_bg is not None and bg_map is not None:
                    self._acc_bg += bg_map
            self._acc_count += 1

    def make_attention_override(self, prev_override):
        def override(orig_func, q, k, v, heads, *args, **kwargs):
            to = kwargs.get("transformer_options") or {}
            if to.get(MOSS_ATTN_ROUTER_KEY) is self:
                self._probe_attention(q, k, heads, to)
            if prev_override is not None:
                return prev_override(orig_func, q, k, v, heads, *args, **kwargs)
            return orig_func(q, k, v, heads, *args, **kwargs)
        return override


def model_needs_moss_attention_routing(model) -> bool:
    """Return True when ``model`` carries an attention-routed Spatial LoRA or SnapRef."""
    if model is None:
        return False
    opts = getattr(model, "model_options", None)
    if isinstance(opts, dict):
        to = opts.get("transformer_options")
        if isinstance(to, dict):
            spatial_rt = to.get("soya_moss_spatial_lora")
            if spatial_rt is not None and getattr(spatial_rt, "routing", "bbox") == "attention":
                return True
    wrappers = getattr(model, "wrappers", None)
    if isinstance(wrappers, dict):
        dm_wrappers = wrappers.get(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL)
        if isinstance(dm_wrappers, dict):
            snapref_entry = dm_wrappers.get("snapref_moss")
            snapref_fns = snapref_entry if isinstance(snapref_entry, (list, tuple)) else ([snapref_entry] if snapref_entry is not None else [])
            for snapref_fn in snapref_fns:
                reader = getattr(snapref_fn, "__self__", None)
                if reader is not None and getattr(reader, "attention_routed", False):
                    return True
    return False


def export_attention_mask_preview(exported_masks: Optional[dict], *, max_side: int = 512) -> Optional[dict]:
    """Export converged ``(C, H, W)`` attention silhouette weights as a ComfyUI temp RGB PNG.

    Uses the same ``soya_dynamic_masks`` temp subfolder and R/G/B channel mapping
    as ``soya_face_tracking.FaceTracker.export`` so the server's ``FACE · 최종 마스크``
    and workflow preview consumers display it directly.
    """
    if not isinstance(exported_masks, dict):
        return None
    weights = exported_masks.get("weights_chw")
    if not torch.is_tensor(weights) or weights.ndim != 3 or weights.shape[0] == 0:
        return None
    if weights.shape[1] <= 0 or weights.shape[2] <= 0 or float(weights.max()) <= 0.0:
        return None
    import folder_paths

    try:
        src = weights[:3].detach().to(device="cpu", dtype=torch.float32)
        lat_h, lat_w = int(src.shape[-2]), int(src.shape[-1])
        scale = min(4.0, float(max_side) / float(max(lat_h, lat_w)))
        out_h = max(lat_h, int(round(lat_h * scale)))
        out_w = max(lat_w, int(round(lat_w * scale)))
        if (out_h, out_w) != (lat_h, lat_w):
            resized = F.interpolate(
                src.unsqueeze(0),
                size=(out_h, out_w),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0).clamp(0.0, 1.0)
        else:
            resized = src.clamp(0.0, 1.0)
        arr = resized.numpy()
        rgb = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        for index in range(min(3, arr.shape[0])):
            rgb[:, :, index] = np.clip(arr[index] * 255.0, 0.0, 255.0).astype(np.uint8)
        subfolder = "soya_dynamic_masks"
        directory = Path(folder_paths.get_temp_directory()) / subfolder
        directory.mkdir(parents=True, exist_ok=True)
        filename = f"mask_{uuid.uuid4().hex}.png"
        Image.fromarray(rgb).save(directory / filename, format="PNG", optimize=True)
        return {"filename": filename, "subfolder": subfolder, "type": "temp"}
    except Exception as exc:
        log.warning("[MOSS:ATTN] Mask preview export failed: %s", exc)
        return None


def patch_moss_attention_router(
    model,
    token_info: Optional[dict],
    *,
    steps: int = 5,
    cached_masks: Optional[dict] = None,
    source_model=None,
    mask_sink: Optional[dict] = None,
):
    """Attach a shared 1-Pass MOSS attention router outermost on ``model``."""
    router = MossAttentionRouter(token_info, steps=steps, cached_masks=cached_masks)
    if not router.active:
        return model

    patched = model.clone()
    target_cache_host = source_model if source_model is not None else patched

    def diffusion_wrapper(executor, x, timestep, context, transformer_options=None, **kwargs):
        to = transformer_options if transformer_options is not None else {}
        if to.get("snapref_moss_encode") is not None:
            return executor(x, timestep, context, to, **kwargs)
        cu = list(to.get("cond_or_uncond") or [0])
        has_cond = 0 in cu
        router._begin_forward(has_cond, int(x.shape[-2]), int(x.shape[-1]))
        next_to = dict(to)
        next_to[MOSS_ATTN_ROUTER_KEY] = router
        if router.cached_masks is None and router.current_step < router.max_record_step:
            prev_override = next_to.get("optimized_attention_override")
            next_to["optimized_attention_override"] = router.make_attention_override(prev_override)
        return executor(x, timestep, context, next_to, **kwargs)

    def sample_wrapper(executor, *args, **kwargs):
        router.reset()
        try:
            return executor(*args, **kwargs)
        finally:
            exported = router.export_cached_masks()
            if exported is not None:
                if hasattr(target_cache_host, "set_attachments"):
                    target_cache_host.set_attachments(MOSS_ATTN_MASKS_ATTACHMENT, exported)
                if isinstance(mask_sink, dict):
                    mask_sink["exported"] = exported
            log.info(
                "[MOSS:ATTN] finished: mode=%s chars=%s steps_probed=%d layers_sampled=%d",
                "cached-hires" if router.cached_masks is not None else f"1pass(switch={router.switch_step})",
                router.char_names,
                min(router._cond_step, router.max_record_step),
                router._acc_count,
            )

    patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, MOSS_ATTN_ROUTER_WRAPPER_KEY)
    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, MOSS_ATTN_ROUTER_WRAPPER_KEY, diffusion_wrapper)
    # Keep outermost so step counting and router injection run BEFORE NAG, SnapRef, and Spatial LoRA.
    dm_w = patched.wrappers[comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL]
    patched.wrappers[comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL] = {
        MOSS_ATTN_ROUTER_WRAPPER_KEY: dm_w.pop(MOSS_ATTN_ROUTER_WRAPPER_KEY),
        **dm_w,
    }

    patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, MOSS_ATTN_ROUTER_WRAPPER_KEY)
    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, MOSS_ATTN_ROUTER_WRAPPER_KEY, sample_wrapper)

    log.info(
        "[MOSS:ATTN] enabled: mode=%s chars=%s switch_step=%d max_record_step=%d",
        "cached-hires" if router.cached_masks is not None else "online-1pass",
        router.char_names,
        router.switch_step,
        router.max_record_step,
    )
    return patched
