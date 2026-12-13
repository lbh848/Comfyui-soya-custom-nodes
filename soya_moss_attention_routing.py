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
import re
from typing import Optional, Sequence
import time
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
MOSS_OBJECT_TOKENS_META_KEY = "soya_moss_object_tokens"
MOSS_TEXT_TOKENS_META_KEY = "soya_moss_text_tokens"
MOSS_ATTN_ROUTER_KEY = "soya_moss_attention_router"
MOSS_ATTN_ROUTER_WRAPPER_KEY = "soya_moss_attention_router"
MOSS_ATTN_MASKS_ATTACHMENT = "soya_moss_attention_masks"

_STRUCTURAL_PANEL_PREFIX_RE = re.compile(r"^\s*panel\s+\d+\b", re.IGNORECASE)
_STRUCTURAL_PANEL_HEADER_RE = re.compile(r"^\s*panel\s+\d+\.?\s*(?:frame|region)\s*:", re.IGNORECASE)
_PANEL_SCENE_PREFIX_RE = re.compile(r"^\s*Within\s+the\s+[^,]+?,\s*", re.IGNORECASE)
_FRAMED_INSET_KEYWORDS = ("x-ray", "cross-section", "cutaway")
_FRAMED_INSET_CONTAINERS = ("inset", "border", "frame")

_CHAR_MASK_PALETTE = (
    ("#ef4444", (239, 68, 68)),
    ("#22c55e", (34, 197, 94)),
    ("#3b82f6", (59, 130, 246)),
    ("#ec4899", (236, 72, 153)),
    ("#f97316", (249, 115, 22)),
)
_OBJECT_MASK_PALETTE = (
    ("#f59e0b", (245, 158, 11)),
    ("#14b8a6", (20, 184, 166)),
    ("#84cc16", (132, 204, 22)),
    ("#eab308", (234, 179, 8)),
)
_TEXT_MASK_PALETTE = (
    ("#a855f7", (168, 85, 247)),
    ("#38bdf8", (56, 189, 248)),
    ("#fb7185", (251, 113, 133)),
    ("#c084fc", (192, 132, 252)),
)


def is_structural_moss_object(item) -> bool:
    """Return True when a ``label == 'object'`` item is a structural cutscene/frame bbox.

    Structural objects (manga panel regions, shared ink dividers, and framed
    x-ray/cutaway insets) are excluded from standalone object silhouette
    extraction and keep explicit bboxes.
    """
    if not isinstance(item, dict) or str(item.get("label") or "").strip().lower() != "object":
        return False
    cap = str(item.get("caption") or "").strip().lower()
    if not cap:
        return False
    if "is a distinct scene region" in cap or "ink rule separating" in cap:
        return True
    if _STRUCTURAL_PANEL_HEADER_RE.match(cap):
        return True
    if _STRUCTURAL_PANEL_PREFIX_RE.match(cap):
        return _valid_bbox(item.get("bbox")) and not str(item.get("name") or "").strip()
    if any(k in cap for k in _FRAMED_INSET_KEYWORDS) and any(c in cap for c in _FRAMED_INSET_CONTAINERS):
        return True
    return False


def _short_label(raw: str, fallback: str, limit: int = 24) -> str:
    text = _PANEL_SCENE_PREFIX_RE.sub("", str(raw or "").strip()).strip()
    if not text:
        return fallback
    if len(text) <= limit:
        return text
    return text[: max(4, limit - 1)].rstrip() + "…"

# 7 evenly spaced mid/late blocks out of MOSSImage's 42 layers give crisp
# occlusion-aware silhouettes and text-box localization at <0.5s total overhead.
PROBE_LAYERS = frozenset({14, 18, 22, 26, 30, 34, 38})
PROBE_IMAGE_CHUNK_SIZE = 512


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


def _locate_character_char_spans(moss_text: str, layout: dict) -> list[tuple[str, list[tuple[int, int, int]]]]:
    """Find character caption character-offset spans and source item indices inside ``moss_text``."""
    if not isinstance(layout, dict) or not moss_text:
        return []
    grouped: "OrderedDict[str, tuple[str, list[tuple[int, int, int]]]]" = OrderedDict()
    search_from = 0
    for item_idx, item in enumerate(layout.get("items") or ()):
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
        grouped[key][1].append((item_idx, idx, idx + span_len))
        search_from = idx + span_len
    return list(grouped.values())


def _locate_object_char_spans(moss_text: str, layout: dict) -> list[dict]:
    """Find standalone (non-structural) ``label == 'object'`` caption spans inside ``moss_text``."""
    if not isinstance(layout, dict) or not moss_text:
        return []
    results: list[dict] = []
    search_from = 0
    for source_idx, item in enumerate(layout.get("items") or ()):
        if not isinstance(item, dict):
            continue
        if str(item.get("label") or "").strip().lower() != "object":
            continue
        if is_structural_moss_object(item):
            continue
        caption = str(item.get("caption") or "").strip()
        if not caption:
            continue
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
        search_from = idx + span_len
        raw_name = str(item.get("name") or "").strip()
        display_name = raw_name or _short_label(caption, f"object {len(results) + 1}")
        results.append({
            "object_index": len(results),
            "source_index": source_idx,
            "name": display_name,
            "char_span": (idx, idx + span_len),
        })
    return results


def _locate_text_value_char_spans(moss_text: str, layout: dict) -> list[dict]:
    """Find ``label == 'text'`` dialogue value and balloon-caption spans inside ``moss_text``."""
    if not isinstance(layout, dict) or not moss_text:
        return []
    size = layout.get("image_size") if isinstance(layout.get("image_size"), dict) else {}
    try:
        width = max(16.0, float(size.get("width") or 1024))
        height = max(16.0, float(size.get("height") or 1024))
    except (TypeError, ValueError):
        width, height = 1024.0, 1024.0

    results: list[dict] = []
    search_from = 0
    for source_idx, item in enumerate(layout.get("items") or ()):
        if not isinstance(item, dict):
            continue
        if str(item.get("label") or "").strip().lower() != "text":
            continue
        spoken = str(item.get("text") or "").strip()
        if not spoken:
            continue
        caption = str(item.get("caption") or "").strip()
        caption_span = None
        if caption:
            escaped_cap = json.dumps(caption, ensure_ascii=False)[1:-1]
            cpos = moss_text.find(escaped_cap, search_from)
            clen = len(escaped_cap)
            if cpos < 0:
                cpos = moss_text.find(escaped_cap)
            if cpos < 0:
                cpos = moss_text.find(caption, search_from)
                clen = len(caption)
            if cpos < 0:
                cpos = moss_text.find(caption)
                clen = len(caption)
            if cpos >= 0:
                caption_span = (cpos, cpos + clen)
        escaped_val = json.dumps(spoken, ensure_ascii=False)
        needle = f'"text":{escaped_val}'
        pos = moss_text.find(needle, search_from)
        if pos < 0:
            pos = moss_text.find(needle)
        if pos >= 0:
            val_start = pos + len('"text":"')
            val_end = pos + len(needle) - 1
            search_from = pos + len(needle)
        else:
            inner = escaped_val[1:-1]
            pos = moss_text.find(inner, search_from)
            if pos < 0:
                pos = moss_text.find(inner)
            if pos < 0:
                continue
            val_start = pos
            val_end = pos + len(inner)
            search_from = val_end
        json_bbox = None
        raw_box = item.get("bbox")
        if _valid_bbox(raw_box):
            y0, x0, y1, x1 = (float(v) for v in raw_box)
            nx0, nx1 = sorted((max(0.0, min(1.0, (x0 + width / 2.0) / width)),
                               max(0.0, min(1.0, (x1 + width / 2.0) / width))))
            ny0, ny1 = sorted((max(0.0, min(1.0, (y0 + height / 2.0) / height)),
                               max(0.0, min(1.0, (y1 + height / 2.0) / height))))
            if nx1 > nx0 and ny1 > ny0:
                json_bbox = [round(nx0, 5), round(ny0, 5), round(nx1, 5), round(ny1, 5)]
        results.append({
            "text_index": len(results),
            "source_index": source_idx,
            "text": spoken,
            "label": _short_label(spoken, f"text {len(results) + 1}", limit=18),
            "char_span": (val_start, val_end),
            "caption_span": caption_span,
            "json_bbox": json_bbox,
        })
    return results


def _resolve_moss_tokenizer_state(clip, moss_text: str, tokens_dict=None):
    """Return ``(flat_ids, text_len, inner_tok, offsets, offset_shift, stripped_lead, content_start, content_end)``."""
    if clip is None:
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

    offsets = None
    offset_shift = 0
    stripped_lead = 0
    content_start = 0
    content_end = len(moss_text)
    if inner_tok is not None:
        if moss_text.startswith("<|im_start|>"):
            llama_text = moss_text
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
            cand_offsets = enc.get("offset_mapping")
            enc_ids = enc.get("input_ids")
            if cand_offsets is not None and enc_ids is not None and len(enc_ids) == text_len:
                offsets = cand_offsets
        except Exception as exc:
            log.debug("[MOSS:ATTN] offset_mapping unavailable, using subsequence fallback: %s", exc)
    return flat_ids, text_len, inner_tok, offsets, offset_shift, stripped_lead, content_start, content_end


def _map_char_span_to_tokens(
    cs: int,
    ce: int,
    moss_text: str,
    flat_ids: list[int],
    text_len: int,
    inner_tok,
    offsets,
    offset_shift: int,
    stripped_lead: int,
    search_tok: int = 0,
) -> tuple[list[int], int]:
    if offsets is not None:
        ts = offset_shift + max(0, cs - stripped_lead)
        te = offset_shift + max(0, ce - stripped_lead)
        idxs = [i for i, (a, b) in enumerate(offsets) if b > ts and a < te]
        return idxs, (idxs[-1] + 1 if idxs else search_tok)
    if inner_tok is None:
        return [], search_tok
    sub_text = moss_text[cs:ce]
    try:
        sub_ids = list(inner_tok(sub_text, add_special_tokens=False)["input_ids"])
    except Exception:
        return [], search_tok
    if not sub_ids:
        return [], search_tok
    core = sub_ids[1:-1] if len(sub_ids) > 4 else sub_ids
    found_pos = None
    for start_at in (search_tok, 0):
        for pos in range(start_at, text_len - len(core) + 1):
            if flat_ids[pos:pos + len(core)] == core:
                found_pos = pos
                break
        if found_pos is not None:
            break
    if found_pos is None:
        return [], search_tok
    s = max(0, found_pos - 1) if len(sub_ids) > 4 else found_pos
    e = min(text_len, found_pos + len(core) + 1) if len(sub_ids) > 4 else found_pos + len(core)
    return list(range(s, e)), e


def _content_complement_tokens(
    moss_text: str,
    text_len: int,
    inner_tok,
    offsets,
    content_start: int,
    content_end: int,
    used_tokens: set[int],
) -> list[int]:
    if offsets is not None:
        return [
            i for i, (a, b) in enumerate(offsets)
            if b > content_start and a < content_end and i not in used_tokens
        ]
    if inner_tok is None:
        return []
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
    return [i for i in range(lo_bound, hi_bound) if i not in used_tokens]


def extract_moss_object_tokens(
    clip,
    moss_text: str,
    layout: dict,
    tokens_dict=None,
    orig_object_item_indices: Optional[dict[int, int]] = None,
) -> Optional[dict]:
    """Map standalone non-structural ``label == 'object'`` captions in ``moss_text`` to token spans."""
    raw_items = _locate_object_char_spans(moss_text, layout)
    if not raw_items or clip is None:
        return None
    state = _resolve_moss_tokenizer_state(clip, moss_text, tokens_dict=tokens_dict)
    if state is None:
        return None
    flat_ids, text_len, inner_tok, offsets, offset_shift, stripped_lead, content_start, content_end = state

    mapped_items: list[dict] = []
    object_names: list[str] = []
    object_item_indices: list[int] = []
    used_tokens: set[int] = set()
    search_tok = 0
    for entry in raw_items:
        cs, ce = entry["char_span"]
        idxs, search_tok = _map_char_span_to_tokens(
            cs, ce, moss_text, flat_ids, text_len, inner_tok, offsets,
            offset_shift, stripped_lead, search_tok=search_tok,
        )
        if not idxs:
            continue
        used_tokens.update(idxs)
        source_index = int(entry["source_index"])
        if isinstance(orig_object_item_indices, dict) and source_index in orig_object_item_indices:
            source_index = int(orig_object_item_indices[source_index])
        mapped_items.append({
            "object_index": entry["object_index"],
            "source_index": source_index,
            "name": entry["name"],
            "token_indices": idxs,
        })
        object_names.append(entry["name"])
        object_item_indices.append(source_index)
    if not mapped_items:
        return None
    non_object_tokens = _content_complement_tokens(
        moss_text, text_len, inner_tok, offsets, content_start, content_end, used_tokens,
    )
    return {
        "object_items": mapped_items,
        "object_names": object_names,
        "object_item_indices": object_item_indices,
        "non_object_tokens": non_object_tokens,
        "text_len": text_len,
    }


def extract_moss_text_tokens(
    clip,
    moss_text: str,
    layout: dict,
    tokens_dict=None,
    orig_source_indices: Optional[dict[int, int]] = None,
) -> Optional[dict]:
    """Map ``label == 'text'`` dialogue strings and balloon captions in ``moss_text`` to token spans."""
    raw_items = _locate_text_value_char_spans(moss_text, layout)
    if not raw_items or clip is None:
        return None
    state = _resolve_moss_tokenizer_state(clip, moss_text, tokens_dict=tokens_dict)
    if state is None:
        return None
    flat_ids, text_len, inner_tok, offsets, offset_shift, stripped_lead, content_start, content_end = state

    mapped_items: list[dict] = []
    used_text_tokens: set[int] = set()
    search_tok = 0
    for entry in raw_items:
        cs, ce = entry["char_span"]
        idxs, search_tok = _map_char_span_to_tokens(
            cs, ce, moss_text, flat_ids, text_len, inner_tok, offsets,
            offset_shift, stripped_lead, search_tok=search_tok,
        )
        if not idxs:
            continue
        balloon_set = set(idxs)
        cap_span = entry.get("caption_span")
        if cap_span is not None:
            cap_idxs, _ = _map_char_span_to_tokens(
                cap_span[0], cap_span[1], moss_text, flat_ids, text_len, inner_tok, offsets,
                offset_shift, stripped_lead, search_tok=0,
            )
            if cap_idxs:
                balloon_set.update(cap_idxs)
        balloon_idxs = sorted(balloon_set)
        used_text_tokens.update(balloon_idxs)
        source_index = entry["source_index"]
        if isinstance(orig_source_indices, dict) and source_index in orig_source_indices:
            source_index = int(orig_source_indices[source_index])
        mapped_items.append({
            "text_index": entry["text_index"],
            "source_index": source_index,
            "text": entry["text"],
            "label": entry["label"],
            "token_indices": idxs,
            "balloon_token_indices": balloon_idxs,
            "json_bbox": entry["json_bbox"],
        })
    if not mapped_items:
        return None
    non_text_tokens = _content_complement_tokens(
        moss_text, text_len, inner_tok, offsets, content_start, content_end, used_text_tokens,
    )
    return {
        "text_items": mapped_items,
        "non_text_tokens": non_text_tokens,
        "text_len": text_len,
    }


def extract_moss_character_tokens(
    clip,
    moss_text: str,
    layout: dict,
    tokens_dict=None,
    orig_char_item_indices: Optional[dict[int, int]] = None,
) -> Optional[dict]:
    """Map character captions and non-character content in ``moss_text`` to token indices."""
    grouped_spans = _locate_character_char_spans(moss_text, layout)
    if not grouped_spans or clip is None:
        return None
    state = _resolve_moss_tokenizer_state(clip, moss_text, tokens_dict=tokens_dict)
    if state is None:
        return None
    flat_ids, text_len, inner_tok, offsets, offset_shift, stripped_lead, content_start, content_end = state

    char_names: list[str] = []
    char_keys: list[str] = []
    char_occ_spans: list[list[list[int]]] = []
    occ_item_indices: list[int] = []
    occ_char_names: list[str] = []
    occ_spans: list[list[int]] = []
    used_char_tokens: set[int] = set()
    bg_tokens: list[int] = []

    for display_name, span_list in grouped_spans:
        occs = []
        search_tok = 0
        for item_idx, cs, ce in span_list:
            idxs, search_tok = _map_char_span_to_tokens(
                cs, ce, moss_text, flat_ids, text_len, inner_tok, offsets,
                offset_shift, stripped_lead, search_tok=search_tok,
            )
            if idxs:
                occs.append(idxs)
                used_char_tokens.update(idxs)
                mapped_idx = (
                    int(orig_char_item_indices[item_idx])
                    if isinstance(orig_char_item_indices, dict) and item_idx in orig_char_item_indices
                    else int(item_idx)
                )
                occ_item_indices.append(mapped_idx)
                occ_char_names.append(display_name)
                occ_spans.append(idxs)
        if occs:
            char_names.append(display_name)
            char_keys.append(display_name.casefold())
            char_occ_spans.append(occs)

    if offsets is not None:
        bg_tokens = [
            i for i, (a, b) in enumerate(offsets)
            if b > content_start and a < content_end and i not in used_char_tokens
        ]
    elif inner_tok is not None:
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
        "occ_item_indices": occ_item_indices,
        "occ_char_names": occ_char_names,
        "occ_spans": occ_spans,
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


def face_observation_steps(total_steps: int, *, switch_step: int = 1) -> set[int]:
    """Choose step indices whose end-of-step ``x0`` preview updates face mask expansion."""
    steps = max(0, int(total_steps or 0))
    if steps <= 0:
        return set()
    if steps <= 3:
        return set(range(steps))
    if steps <= 6:
        return {0, 1, 2}
    early = max(0, min(steps - 2, int(switch_step) - 1))
    mid = min(steps - 2, max(1, int(round(steps * 0.25))))
    late = min(steps - 2, max(2, int(round(steps * 0.50))))
    return {early, mid, late}


def _build_latent_previewer(latent_format):
    """Build a CPU-safe linear ``Latent2RGBPreviewer`` when supported by ``latent_format``."""
    if latent_format is None:
        return None
    factors = getattr(latent_format, "latent_rgb_factors", None)
    if factors is None:
        return None
    from latent_preview import Latent2RGBPreviewer
    return Latent2RGBPreviewer(
        factors,
        getattr(latent_format, "latent_rgb_factors_bias", None),
        getattr(latent_format, "latent_rgb_factors_reshape", None),
    )


def _decode_x0_preview(x0: torch.Tensor, previewer, *, min_long_side: int = 512) -> Optional[Image.Image]:
    """Decode ``x0`` to a PIL RGB preview on CPU with zero GPU memory allocation."""
    if previewer is None or x0 is None:
        return None
    if getattr(x0, "is_nested", False):
        tensors = getattr(x0, "tensors", None)
        if not tensors:
            return None
        x0 = tensors[0]
    if not torch.is_tensor(x0) or x0.ndim not in (4, 5) or x0.shape[0] < 1:
        return None
    with torch.no_grad():
        x0_cpu = x0[:1].detach().to(device="cpu", dtype=torch.float32)
        image = previewer.decode_latent_to_preview(x0_cpu)
    if not isinstance(image, Image.Image):
        return None
    image = image.convert("RGB")
    long_side = max(image.width, image.height)
    if long_side > 0 and long_side < min_long_side:
        scale = float(min_long_side) / float(long_side)
        image = image.resize(
            (max(1, int(round(image.width * scale))), max(1, int(round(image.height * scale)))),
            Image.Resampling.BILINEAR,
        )
    return image


def _dedupe_face_boxes(norm_boxes: Sequence[Sequence[float]], *, iou_threshold: float = 0.5) -> list[list[float]]:
    """Suppress duplicate high-IoU boxes while preserving detector confidence order."""
    kept: list[list[float]] = []
    for raw in norm_boxes:
        if not isinstance(raw, (list, tuple)) or len(raw) < 4:
            continue
        x0 = max(0.0, min(1.0, float(raw[0])))
        y0 = max(0.0, min(1.0, float(raw[1])))
        x1 = max(0.0, min(1.0, float(raw[2])))
        y1 = max(0.0, min(1.0, float(raw[3])))
        if x1 <= x0 or y1 <= y0:
            continue
        area = (x1 - x0) * (y1 - y0)
        duplicate = False
        for prev in kept:
            ix0 = max(x0, prev[0])
            iy0 = max(y0, prev[1])
            ix1 = min(x1, prev[2])
            iy1 = min(y1, prev[3])
            if ix1 > ix0 and iy1 > iy0:
                inter = (ix1 - ix0) * (iy1 - iy0)
                prev_area = (prev[2] - prev[0]) * (prev[3] - prev[1])
                union = area + prev_area - inter
                if union > 0.0 and (inter / union) >= iou_threshold:
                    duplicate = True
                    break
        if not duplicate:
            kept.append([x0, y0, x1, y1])
    return kept


def _voronoi_face_owner(norm_boxes: Sequence[Sequence[float]], height: int, width: int) -> Optional[np.ndarray]:
    """Return ``(height, width)`` index of the nearest detected face using isotropic canvas distance."""
    if not norm_boxes or height <= 0 or width <= 0:
        return None
    centers = np.asarray(
        [[((float(b[0]) + float(b[2])) * 0.5) * width, ((float(b[1]) + float(b[3])) * 0.5) * height]
         for b in norm_boxes],
        dtype=np.float32,
    )  # (N, 2)
    gx = (np.arange(width, dtype=np.float32) + 0.5)[None, :, None]    # (1, W, 1)
    gy = (np.arange(height, dtype=np.float32) + 0.5)[:, None, None]   # (H, 1, 1)
    cx = centers[:, 0][None, None, :]                                  # (1, 1, N)
    cy = centers[:, 1][None, None, :]                                  # (1, 1, N)
    dist2 = (gx - cx) ** 2 + (gy - cy) ** 2
    return np.argmin(dist2, axis=2)


def _top2_scores(scores: np.ndarray) -> tuple[int, float, float]:
    """Return ``(best_idx, best_val, second_val)`` for a 1D non-negative score vector."""
    if scores.size == 0:
        return -1, 0.0, 0.0
    if scores.size == 1:
        return 0, float(scores[0]), 0.0
    order = np.argsort(scores)
    best_idx = int(order[-1])
    second_idx = int(order[-2])
    return best_idx, float(scores[best_idx]), float(scores[second_idx])


def match_faces_to_attention_weights(
    base_weights_chw: torch.Tensor,
    norm_boxes: Sequence[Sequence[float]],
    *,
    strong_face_min: float = 0.55,
    strong_face_ratio: float = 1.8,
    torso_min: float = 0.15,
    torso_ratio: float = 1.6,
    head_fallback_min: float = 0.28,
    head_fallback_ratio: float = 1.8,
) -> list[tuple[int, list[float], str]]:
    """Assign each detected face box to its owning character channel from silhouette weights.

    Supports multi-panel manga (multiple faces per character) and rescues torso-only
    silhouettes by inspecting the Voronoi-clipped neck/shoulder region below the chin
    whenever the face core itself is dim or affected by an adjacent character's halo.
    """
    if (
        not torch.is_tensor(base_weights_chw)
        or base_weights_chw.ndim != 3
        or base_weights_chw.shape[0] == 0
        or base_weights_chw.shape[1] == 0
        or base_weights_chw.shape[2] == 0
        or not norm_boxes
    ):
        return []

    weights_np = base_weights_chw.detach().to(device="cpu", dtype=torch.float32).numpy()
    num_chars, height, width = weights_np.shape

    clean_boxes = _dedupe_face_boxes(norm_boxes)
    if not clean_boxes:
        return []

    owner_grid = _voronoi_face_owner(clean_boxes, height, width)

    def _region_stats(bx0: float, by0: float, bx1: float, by1: float, face_idx: int) -> tuple[np.ndarray, np.ndarray]:
        cx = (bx0 + bx1) * 0.5
        cy = (by0 + by1) * 0.5
        ix0 = max(0, min(width - 1, int(math.floor(bx0 * width))))
        ix1 = max(ix0 + 1, min(width, int(math.ceil(bx1 * width))))
        iy0 = max(0, min(height - 1, int(math.floor(by0 * height))))
        iy1 = max(iy0 + 1, min(height, int(math.ceil(by1 * height))))
        if ix1 <= ix0:
            ix0 = max(0, min(width - 1, int(cx * width)))
            ix1 = ix0 + 1
        if iy1 <= iy0:
            iy0 = max(0, min(height - 1, int(cy * height)))
            iy1 = iy0 + 1
        sub = weights_np[:, iy0:iy1, ix0:ix1]  # (C, sh, sw)
        if owner_grid is not None:
            keep = owner_grid[iy0:iy1, ix0:ix1] == face_idx
            if bool(keep.any()):
                vals = sub[:, keep]  # (C, K)
                return vals.mean(axis=1), np.percentile(vals, 90, axis=1)
        flat = sub.reshape(num_chars, -1)
        if flat.shape[1] == 0:
            zeros = np.zeros((num_chars,), dtype=np.float32)
            return zeros, zeros
        return flat.mean(axis=1), np.percentile(flat, 90, axis=1)

    matched: list[tuple[int, list[float], str]] = []
    for face_idx, box in enumerate(clean_boxes):
        x0, y0, x1, y1 = box
        fw = x1 - x0
        fh = y1 - y0

        face_means, _ = _region_stats(
            x0 + 0.15 * fw, y0 + 0.15 * fh, x1 - 0.15 * fw, y1 - 0.15 * fh, face_idx,
        )
        f_idx, f_best, f_second = _top2_scores(face_means)
        if f_best >= strong_face_min and (num_chars == 1 or f_best >= f_second * strong_face_ratio):
            matched.append((f_idx, box, "face"))
            continue

        has_below = y1 < 0.96
        if has_below:
            below_means, below_p90s = _region_stats(
                max(0.0, x0 - 0.55 * fw), y1, min(1.0, x1 + 0.55 * fw), min(1.0, y1 + 0.85 * fh), face_idx,
            )
            torso_scores = 0.5 * below_means + 0.5 * below_p90s
        else:
            torso_scores = np.zeros((num_chars,), dtype=np.float32)
        t_idx, t_best, t_second = _top2_scores(torso_scores)
        if t_best >= torso_min and (num_chars == 1 or t_best >= t_second * torso_ratio):
            matched.append((t_idx, box, "torso"))
            continue

        if y0 > 0.04:
            above_means, _ = _region_stats(
                max(0.0, x0 - 0.25 * fw), max(0.0, y0 - 0.45 * fh), min(1.0, x1 + 0.25 * fw), y0, face_idx,
            )
            head_scores = 0.65 * face_means + 0.35 * above_means
        else:
            head_scores = face_means
        h_idx, h_best, h_second = _top2_scores(head_scores)
        if h_best >= head_fallback_min and (num_chars == 1 or h_best >= h_second * head_fallback_ratio):
            # Do not let a weak side-halo on the face override a disagreeing neck/shoulder signal.
            if has_below and t_best >= 0.08 and t_idx != h_idx:
                continue
            matched.append((h_idx, box, "head"))

    return matched


def apply_face_mask_expansion(
    base_weights_chw: torch.Tensor,
    matched_faces: Sequence[tuple[int, Sequence[float], str]],
    *,
    all_face_boxes: Optional[Sequence[Sequence[float]]] = None,
    crop_top: float = 2.5,
    crop_bottom: float = 1.25,
    min_weight: float = 0.05,
) -> torch.Tensor:
    """Expand owning character silhouettes over matched face/head ellipses and suppress rival bleed."""
    if (
        not matched_faces
        or not torch.is_tensor(base_weights_chw)
        or base_weights_chw.ndim != 3
        or base_weights_chw.shape[0] == 0
        or base_weights_chw.shape[1] == 0
        or base_weights_chw.shape[2] == 0
    ):
        return base_weights_chw

    from .soya_spatial_face_context import expand_face_box

    base = base_weights_chw.float()
    num_chars, height, width = base.shape
    device = base.device

    ref_boxes: list[list[float]] = []
    if all_face_boxes:
        for raw in all_face_boxes:
            if isinstance(raw, (list, tuple)) and len(raw) >= 4:
                x0 = max(0.0, min(1.0, float(raw[0])))
                y0 = max(0.0, min(1.0, float(raw[1])))
                x1 = max(0.0, min(1.0, float(raw[2])))
                y1 = max(0.0, min(1.0, float(raw[3])))
                if x1 > x0 and y1 > y0:
                    ref_boxes.append([x0, y0, x1, y1])
    if not ref_boxes:
        ref_boxes = [[float(v) for v in item[1][:4]] for item in matched_faces]

    # Map each ref_box index to its matched char_idx (None if unmatched) so two
    # matched faces of the SAME character never suppress or clip each other, while
    # an unmatched face still protects its own core from a neighbor's hair padding.
    ref_box_char: list[Optional[int]] = [None] * len(ref_boxes)
    for entry in matched_faces:
        char_idx = int(entry[0])
        if char_idx < 0 or char_idx >= num_chars:
            continue
        box = [float(v) for v in entry[1][:4]]
        cx = (box[0] + box[2]) * 0.5
        cy = (box[1] + box[3]) * 0.5
        best_ref = 0
        best_d2 = float("inf")
        for r_idx, rb in enumerate(ref_boxes):
            rcx = (rb[0] + rb[2]) * 0.5
            rcy = (rb[1] + rb[3]) * 0.5
            d2 = (cx - rcx) ** 2 + (cy - rcy) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_ref = r_idx
        ref_box_char[best_ref] = char_idx

    if not any(c is not None for c in ref_box_char):
        return base

    gy = ((torch.arange(height, device=device, dtype=torch.float32) + 0.5) / float(height)).unsqueeze(1)
    gx = ((torch.arange(width, device=device, dtype=torch.float32) + 0.5) / float(width)).unsqueeze(0)

    virtual = 10000
    face_cores: list[torch.Tensor] = []
    head_masks: list[torch.Tensor] = []
    head_radii: list[torch.Tensor] = []
    core_radii: list[torch.Tensor] = []

    for box in ref_boxes:
        x0, y0, x1, y1 = box
        px_box = (x0 * virtual, y0 * virtual, x1 * virtual, y1 * virtual)
        ex0, ey0, ex1, ey1 = expand_face_box(px_box, virtual, virtual, crop_top=crop_top, crop_bottom=crop_bottom)
        ex0, ey0, ex1, ey1 = ex0 / virtual, ey0 / virtual, ex1 / virtual, ey1 / virtual

        ecx = (ex0 + ex1) * 0.5
        ecy = (ey0 + ey1) * 0.5
        erx = max((ex1 - ex0) * 0.5, 1.0 / float(width))
        ery = max((ey1 - ey0) * 0.5, 1.0 / float(height))
        r_head = torch.sqrt(((gx - ecx) / erx) ** 2 + ((gy - ecy) / ery) ** 2)
        head_mask = ((1.05 - r_head) / (1.05 - 0.75)).clamp(0.0, 1.0)

        fcx = (x0 + x1) * 0.5
        fcy = (y0 + y1) * 0.5
        frx = max((x1 - x0) * 0.5, 0.75 / float(width))
        fry = max((y1 - y0) * 0.5, 0.75 / float(height))
        r_face = torch.sqrt(((gx - fcx) / frx) ** 2 + ((gy - fcy) / fry) ** 2)
        core_mask = ((1.15 - r_face) / (1.15 - 0.85)).clamp(0.0, 1.0)

        face_cores.append(core_mask)
        head_masks.append(torch.maximum(head_mask, core_mask))
        head_radii.append(r_head)
        core_radii.append(r_face)

    # Resolve overlapping faces cleanly (matching ANIMA's face-core priority):
    # 1. A detected face core outranks another face's hair padding.
    # 2. Overlapping head ellipses split by normalized head-ellipse radius r_head.
    core_stack = torch.stack(core_radii, dim=0)             # (N, H, W)
    in_core = core_stack <= 1.05
    any_core = in_core.any(dim=0)                           # (H, W)
    core_score = torch.where(in_core, core_stack, torch.full_like(core_stack, float("inf")))
    head_score = torch.stack(head_radii, dim=0)             # (N, H, W)
    effective_score = torch.where(any_core.unsqueeze(0), core_score, head_score)
    winner_ref = torch.argmin(effective_score, dim=0)       # (H, W)

    boost = torch.zeros_like(base)
    suppress = torch.zeros_like(base)

    for ref_idx, char_idx in enumerate(ref_box_char):
        if char_idx is None:
            continue
        same_char_refs = [idx for idx, c in enumerate(ref_box_char) if c == char_idx]
        territory = winner_ref == ref_idx
        for other_ref in same_char_refs:
            if other_ref != ref_idx:
                territory = territory | (winner_ref == other_ref)
        terr_f = territory.to(dtype=torch.float32)

        owned_head = head_masks[ref_idx] * terr_f
        boost[char_idx] = torch.maximum(boost[char_idx], owned_head)
        if num_chars > 1:
            for other in range(num_chars):
                if other != char_idx:
                    suppress[other] = torch.maximum(suppress[other], owned_head)

    out = base * (1.0 - suppress)
    out = torch.maximum(out, boost)
    out = torch.where(out >= min_weight, out, torch.zeros_like(out))
    total = out.sum(dim=0, keepdim=True).clamp(min=1.0)
    return out / total


def _extract_attention_components_norm(attn_hw: np.ndarray, *, rel_thresh: float = 0.30, max_components: int = 3) -> list[dict]:
    """Extract normalized ``[x0, y0, x1, y1]`` attended components from a ``(H, W)`` map."""
    if attn_hw.ndim != 2 or attn_hw.shape[0] <= 0 or attn_hw.shape[1] <= 0:
        return []
    h, w = attn_hw.shape
    raw_peak = float(attn_hw.max())
    if raw_peak <= 1e-5:
        return []
    arr = torch.from_numpy(attn_hw.astype(np.float32)).unsqueeze(0)
    sm = _gaussian_blur_2d(arr, kernel_size=3, sigma=0.6).squeeze(0).numpy()
    sm_peak = float(sm.max())
    if sm_peak <= 1e-5:
        return []
    bw = sm >= (sm_peak * float(rel_thresh))

    comps: list[dict] = []
    try:
        import cv2
        n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(bw.astype(np.uint8), connectivity=8)
        for li in range(1, n_lbl):
            mask = lbls == li
            mass = float(sm[mask].sum())
            c_peak = float(sm[mask].max())
            x0 = float(stats[li, cv2.CC_STAT_LEFT]) / w
            y0 = float(stats[li, cv2.CC_STAT_TOP]) / h
            x1 = float(stats[li, cv2.CC_STAT_LEFT] + stats[li, cv2.CC_STAT_WIDTH]) / w
            y1 = float(stats[li, cv2.CC_STAT_TOP] + stats[li, cv2.CC_STAT_HEIGHT]) / h
            comps.append({
                "bbox": [round(x0, 5), round(y0, 5), round(x1, 5), round(y1, 5)],
                "peak": round(c_peak, 5),
                "mass": round(mass, 4),
                "rel_peak": round(c_peak / sm_peak, 4),
            })
    except Exception:
        # Pure-Python 8-connected fallback when OpenCV is unavailable.
        visited = np.zeros((h, w), dtype=bool)
        for y in range(h):
            for x in range(w):
                if not bw[y, x] or visited[y, x]:
                    continue
                stack = [(y, x)]
                visited[y, x] = True
                min_x = max_x = x
                min_y = max_y = y
                mass = 0.0
                c_peak = 0.0
                while stack:
                    cy, cx = stack.pop()
                    val = float(sm[cy, cx])
                    mass += val
                    if val > c_peak:
                        c_peak = val
                    if cx < min_x:
                        min_x = cx
                    if cx > max_x:
                        max_x = cx
                    if cy < min_y:
                        min_y = cy
                    if cy > max_y:
                        max_y = cy
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            if dy == 0 and dx == 0:
                                continue
                            ny, nx = cy + dy, cx + dx
                            if 0 <= ny < h and 0 <= nx < w and bw[ny, nx] and not visited[ny, nx]:
                                visited[ny, nx] = True
                                stack.append((ny, nx))
                comps.append({
                    "bbox": [
                        round(min_x / float(w), 5),
                        round(min_y / float(h), 5),
                        round((max_x + 1) / float(w), 5),
                        round((max_y + 1) / float(h), 5),
                    ],
                    "peak": round(c_peak, 5),
                    "mass": round(mass, 4),
                    "rel_peak": round(c_peak / sm_peak, 4),
                })

    comps.sort(key=lambda item: item["mass"], reverse=True)
    return comps[:max_components]


class MossAttentionRouter:
    """Shared per-sample 1-Pass attention probe and silhouette/text mask supplier."""

    def __init__(
        self,
        token_info: Optional[dict],
        *,
        object_token_info: Optional[dict] = None,
        text_token_info: Optional[dict] = None,
        steps: int = 5,
        cached_masks: Optional[dict] = None,
        latent_format=None,
        face_tracking: bool = True,
        face_detector=None,
        probe_layers: Optional[frozenset[int]] = None,
        record_occurrences: bool = False,
    ):
        self.steps = max(1, int(steps or 1))
        self.probe_layers = frozenset(probe_layers) if probe_layers is not None else PROBE_LAYERS
        self.record_occurrences = bool(record_occurrences)
        self.cached_masks = cached_masks if (isinstance(cached_masks, dict) and torch.is_tensor(cached_masks.get("weights_chw"))) else None
        self.switch_step, self.max_record_step = schedule_for_steps(
            self.steps, has_cached_masks=self.cached_masks is not None,
        )
        oinfo = object_token_info if isinstance(object_token_info, dict) else {}
        tinfo = text_token_info if isinstance(text_token_info, dict) else {}
        if self.cached_masks is not None:
            self.char_keys: list[str] = list(self.cached_masks.get("char_keys") or [])
            self.char_names: list[str] = list(self.cached_masks.get("char_names") or self.char_keys)
            self.char_occ_spans: list[list[torch.Tensor]] = []
            self.occ_item_indices: list[int] = []
            self.occ_char_names: list[str] = []
            self.occ_spans: list[torch.Tensor] = []
            self.bg_span: Optional[torch.Tensor] = None
            self.object_items: list[dict] = []
            self.object_names: list[str] = list(self.cached_masks.get("obj_names") or [])
            self.object_item_indices: list[int] = [int(v) for v in (self.cached_masks.get("obj_item_indices") or [])]
            self.object_item_spans: list[torch.Tensor] = []
            self.non_object_span: Optional[torch.Tensor] = None
            self.text_items: list[dict] = []
            self.text_item_spans: list[torch.Tensor] = []
            self.text_balloon_spans: list[torch.Tensor] = []
            self.non_text_span: Optional[torch.Tensor] = None
            self.text_len: int = 0
        else:
            info = token_info or {}
            self.char_names = list(info.get("char_names") or [])
            self.char_keys = list(info.get("char_keys") or [n.casefold() for n in self.char_names])
            self.char_occ_spans = [
                [torch.tensor(idxs, dtype=torch.long) for idxs in occs if idxs]
                for occs in (info.get("char_occ_spans") or [])
            ]
            self.occ_item_indices = [int(v) for v in (info.get("occ_item_indices") or [])]
            self.occ_char_names = list(info.get("occ_char_names") or [])
            self.occ_spans = [
                torch.tensor(idxs, dtype=torch.long)
                for idxs in (info.get("occ_spans") or [])
                if idxs
            ]
            bg = info.get("bg_tokens") or []
            self.bg_span = torch.tensor(bg, dtype=torch.long) if bg else None
            raw_obj_items = list(oinfo.get("object_items") or [])
            self.object_items = [item for item in raw_obj_items if isinstance(item, dict) and item.get("token_indices")]
            self.object_names = [str(item.get("name") or "") for item in self.object_items]
            self.object_item_indices = [int(item.get("source_index", idx)) for idx, item in enumerate(self.object_items)]
            self.object_item_spans = [
                torch.tensor(item["token_indices"], dtype=torch.long)
                for item in self.object_items
            ]
            non_obj = oinfo.get("non_object_tokens") or []
            self.non_object_span = torch.tensor(non_obj, dtype=torch.long) if non_obj else None
            raw_text_items = list(tinfo.get("text_items") or [])
            self.text_items = [item for item in raw_text_items if isinstance(item, dict) and item.get("token_indices")]
            self.text_item_spans = [
                torch.tensor(item["token_indices"], dtype=torch.long)
                for item in self.text_items
            ]
            self.text_balloon_spans = [
                torch.tensor(item.get("balloon_token_indices") or item["token_indices"], dtype=torch.long)
                for item in self.text_items
            ]
            non_txt = tinfo.get("non_text_tokens") or []
            self.non_text_span = torch.tensor(non_txt, dtype=torch.long) if non_txt else None
            self.text_len = int(info.get("text_len") or oinfo.get("text_len") or tinfo.get("text_len") or 0)

        self._latent_format = latent_format if (face_tracking and self.cached_masks is None) else None
        self._face_detector = face_detector
        self._previewer = None
        self._face_tracking_disabled = False

        self._cond_step = 0
        self.current_step = -1
        self._lat_h = 0
        self._lat_w = 0
        self._acc_char: Optional[torch.Tensor] = None
        self._acc_occ: Optional[torch.Tensor] = None
        self._acc_bg: Optional[torch.Tensor] = None
        self._acc_obj: Optional[torch.Tensor] = None
        self._acc_non_obj: Optional[torch.Tensor] = None
        self._acc_text: Optional[torch.Tensor] = None
        self._acc_text_sil: Optional[torch.Tensor] = None
        self._acc_non_text: Optional[torch.Tensor] = None
        self._acc_count = 0
        self._obj_acc_count = 0
        self._text_acc_count = 0
        self._weights_cache: Optional[torch.Tensor] = None
        self._weights_cache_count = -1
        self._all_face_boxes: list[list[float]] = []
        self._matched_faces: list[tuple[int, list[float], str]] = []
        self._face_epoch = 0
        self._last_face_step = -1
        self._expanded_weights_cache: Optional[torch.Tensor] = None
        self._expanded_weights_cache_key: Optional[tuple[int, int]] = None

    def reset(self) -> None:
        self._cond_step = 0
        self.current_step = -1
        self._lat_h = 0
        self._lat_w = 0
        self._acc_char = None
        self._acc_occ = None
        self._acc_bg = None
        self._acc_obj = None
        self._acc_non_obj = None
        self._acc_text = None
        self._acc_text_sil = None
        self._acc_non_text = None
        self._acc_count = 0
        self._obj_acc_count = 0
        self._text_acc_count = 0
        self._weights_cache = None
        self._weights_cache_count = -1
        self._all_face_boxes = []
        self._matched_faces = []
        self._face_epoch = 0
        self._last_face_step = -1
        self._expanded_weights_cache = None
        self._expanded_weights_cache_key = None

    @property
    def active(self) -> bool:
        has_targets = bool(self.char_keys) or bool(self.object_item_spans) or bool(self.text_items)
        return has_targets and (self.cached_masks is not None or self.text_len > 0)

    @property
    def can_observe_faces(self) -> bool:
        return (
            self.cached_masks is None
            and not self._face_tracking_disabled
            and self._latent_format is not None
            and bool(self.char_keys)
        )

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
                    self._acc_occ = None
                    self._acc_bg = None
                    self._acc_obj = None
                    self._acc_non_obj = None
                    self._acc_text = None
                    self._acc_text_sil = None
                    self._acc_non_text = None
                    self._acc_count = 0
                    self._obj_acc_count = 0
                    self._text_acc_count = 0
                    self._weights_cache = None
                    self._weights_cache_count = -1
                    self._expanded_weights_cache = None
                    self._expanded_weights_cache_key = None

    def _base_weights_chw(self) -> Optional[torch.Tensor]:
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

    def _current_weights_chw(self) -> Optional[torch.Tensor]:
        base = self._base_weights_chw()
        if base is None:
            return None
        if self.cached_masks is not None or not self._matched_faces:
            return base
        cache_key = (self._acc_count, self._face_epoch)
        if self._expanded_weights_cache is None or self._expanded_weights_cache_key != cache_key:
            self._expanded_weights_cache = apply_face_mask_expansion(
                base,
                self._matched_faces,
                all_face_boxes=self._all_face_boxes,
            )
            self._expanded_weights_cache_key = cache_key
        return self._expanded_weights_cache

    def observe_faces(self, step: int, x0: torch.Tensor) -> None:
        """Detect faces on CPU from the linear ``x0`` preview and expand silhouette masks."""
        if not self.can_observe_faces:
            return
        base = self._base_weights_chw()
        if base is None:
            return
        started = time.perf_counter()
        try:
            if self._previewer is None:
                self._previewer = _build_latent_previewer(self._latent_format)
                if self._previewer is None:
                    self._face_tracking_disabled = True
                    return
            preview = _decode_x0_preview(x0, self._previewer)
            if preview is None:
                return
            detector = self._face_detector
            if detector is None:
                from .soya_face_tracking import _detect
                detector = _detect
            raw_boxes = detector(preview) or []
            pw = float(max(1, preview.width))
            ph = float(max(1, preview.height))
            norm_boxes = _dedupe_face_boxes([
                [
                    float(box[0]) / pw,
                    float(box[1]) / ph,
                    float(box[2]) / pw,
                    float(box[3]) / ph,
                ]
                for box in raw_boxes
                if isinstance(box, (list, tuple)) and len(box) >= 4
            ])
            if not norm_boxes:
                # Clear a Step-0-only detection if a cleaner Step 1 preview sees no faces.
                if step == 1 and self._last_face_step == 0 and self._matched_faces:
                    self._all_face_boxes = []
                    self._matched_faces = []
                    self._face_epoch += 1
                    self._last_face_step = -1
                log.debug(
                    "[MOSS:ATTN:FACE] step=%d detected=0 (%.1fms)",
                    step, (time.perf_counter() - started) * 1000.0,
                )
                return

            matched = match_faces_to_attention_weights(base, norm_boxes)
            if matched:
                self._all_face_boxes = norm_boxes
                self._matched_faces = matched
                self._face_epoch += 1
                self._last_face_step = step
            elif step == 1 and self._last_face_step == 0 and self._matched_faces:
                self._all_face_boxes = []
                self._matched_faces = []
                self._face_epoch += 1
                self._last_face_step = -1

            details = [
                f"{self.char_names[c]}({reason})"
                for c, _, reason in matched
                if 0 <= c < len(self.char_names)
            ]
            log.info(
                "[MOSS:ATTN:FACE] step=%d preview=%dx%d detected=%d matched=%d %s (%.1fms)",
                step, preview.width, preview.height, len(norm_boxes), len(matched),
                details, (time.perf_counter() - started) * 1000.0,
            )
        except Exception as exc:
            self._face_tracking_disabled = True
            log.warning("[MOSS:ATTN:FACE] Disabled after step=%d error: %s", step, exc)

    def export_face_positions(self) -> list[dict]:
        """Return matched face positions in normalized ``[x0, y0, x1, y1]`` canvas coordinates."""
        if self.cached_masks is not None:
            return list(self.cached_masks.get("face_positions") or [])
        return [
            {
                "name": self.char_names[char_idx],
                "bbox": [round(float(v), 5) for v in box],
            }
            for char_idx, box, _ in self._matched_faces
            if 0 <= char_idx < len(self.char_names)
        ]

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

    def export_text_positions(self) -> list[dict]:
        """Return attention-localized dialogue boxes in normalized ``[x0, y0, x1, y1]`` coords."""
        if self.cached_masks is not None:
            return list(self.cached_masks.get("text_positions") or [])
        if self._acc_text is None or self._text_acc_count <= 0 or not self.text_items:
            return []
        mean_text = (self._acc_text / float(self._text_acc_count)).numpy()
        exported: list[dict] = []
        for idx, item in enumerate(self.text_items):
            if idx >= mean_text.shape[0]:
                break
            comps = _extract_attention_components_norm(mean_text[idx], rel_thresh=0.30, max_components=3)
            if not comps:
                continue
            primary = comps[0]
            exported.append({
                "text_index": int(item["text_index"]),
                "source_index": int(item["source_index"]),
                "text": str(item["text"]),
                "bbox": list(primary["bbox"]),
                "peak": float(primary["peak"]),
                "mass": float(primary["mass"]),
                "candidates": comps,
            })
        return exported

    def current_text_bboxes(self) -> dict[int, list[float]]:
        """Map ``source_index`` -> attention-localized normalized ``[x0, y0, x1, y1]`` bbox."""
        positions = self.export_text_positions()
        out: dict[int, list[float]] = {}
        for pos in positions:
            # Require a clear attention signal before overriding JSON bbox during sampling.
            if float(pos.get("peak", 0.0)) >= 0.015 and float(pos.get("mass", 0.0)) >= 0.15:
                out[int(pos["source_index"])] = list(pos["bbox"])
        return out

    def _object_weights_khw(self) -> Optional[torch.Tensor]:
        if self.cached_masks is not None:
            return self.cached_masks.get("obj_weights_khw")
        if self._acc_obj is None or self._obj_acc_count <= 0:
            return None
        mean_obj = self._acc_obj / float(self._obj_acc_count)
        mean_non_obj = None if self._acc_non_obj is None else (self._acc_non_obj / float(self._obj_acc_count))
        return compute_attention_weights(
            mean_obj,
            mean_non_obj,
            blur_sigma=1.0,
            fg_low=0.18,
            fg_high=0.42,
        )

    def _text_silhouette_weights_thw(self) -> Optional[torch.Tensor]:
        if self.cached_masks is not None:
            return self.cached_masks.get("text_weights_thw")
        if self._acc_text_sil is None or self._text_acc_count <= 0:
            return None
        mean_txt = self._acc_text_sil / float(self._text_acc_count)
        mean_non_txt = None if self._acc_non_text is None else (self._acc_non_text / float(self._text_acc_count))
        return compute_attention_weights(
            mean_txt,
            mean_non_txt,
            blur_sigma=1.0,
            fg_low=0.18,
            fg_high=0.42,
        )

    def export_cached_masks(self) -> Optional[dict]:
        """Return converged character, standalone-object, and text-bubble silhouettes."""
        weights = self._current_weights_chw()
        obj_weights = self._object_weights_khw()
        text_weights = self._text_silhouette_weights_thw()
        text_positions = self.export_text_positions()
        if weights is None and obj_weights is None and text_weights is None and not text_positions:
            return None
        occ_weights = None
        if self.record_occurrences and self._acc_occ is not None and self._acc_count > 0:
            mean_occ = self._acc_occ / float(self._acc_count)
            mean_bg = None if self._acc_bg is None else (self._acc_bg / float(self._acc_count))
            occ_weights = compute_attention_weights(mean_occ, mean_bg).detach().cpu().clone()
        text_labels = [
            str(item.get("label") or _short_label(item.get("text") or "", f"text {idx + 1}", limit=18))
            for idx, item in enumerate(self.text_items)
        ] if self.text_items else list((self.cached_masks or {}).get("text_labels") or [])
        return {
            "char_names": list(self.char_names),
            "char_keys": list(self.char_keys),
            "weights_chw": weights.detach().cpu().clone() if weights is not None else None,
            "occ_weights_mhw": occ_weights,
            "occ_item_indices": list(self.occ_item_indices),
            "occ_char_names": list(self.occ_char_names),
            "obj_names": list(self.object_names),
            "obj_item_indices": list(self.object_item_indices),
            "obj_weights_khw": obj_weights.detach().cpu().clone() if obj_weights is not None else None,
            "text_labels": text_labels,
            "text_weights_thw": text_weights.detach().cpu().clone() if text_weights is not None else None,
            "face_positions": self.export_face_positions(),
            "text_positions": text_positions,
        }

    def _probe_attention(self, q: torch.Tensor, k: torch.Tensor, heads: int, transformer_options: dict) -> None:
        if self.cached_masks is not None or self.current_step >= self.max_record_step:
            return
        block_idx = transformer_options.get("block_index")
        if block_idx not in self.probe_layers:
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
            dev = q.device

            # Chunk over image tokens so peak temp VRAM stays <60 MiB even at 1408x1408 + long prompts.
            probs = torch.empty((hw, self.text_len), device=dev, dtype=torch.float32)
            for start in range(0, hw, PROBE_IMAGE_CHUNK_SIZE):
                end = min(hw, start + PROBE_IMAGE_CHUNK_SIZE)
                logits_c = torch.einsum("ihd,thd->hit", q_img[start:end], k_txt).float() * scale
                probs[start:end] = torch.softmax(logits_c, dim=-1).mean(dim=0)
                del logits_c

            if self.char_occ_spans:
                char_maps = []
                flat_occ_maps = []
                for occs in self.char_occ_spans:
                    if not occs:
                        char_maps.append(torch.zeros((self._lat_h, self._lat_w), dtype=torch.float32))
                        continue
                    occ_tensors = [
                        probs[:, sp.to(dev)].sum(dim=-1).view(self._lat_h, self._lat_w)
                        for sp in occs
                    ]
                    if self.record_occurrences:
                        flat_occ_maps.extend(t.cpu() for t in occ_tensors)
                    merged = torch.stack(occ_tensors, dim=0).max(dim=0).values if len(occ_tensors) > 1 else occ_tensors[0]
                    char_maps.append(merged.cpu())
                ch_stack = torch.stack(char_maps, dim=0)
                occ_stack = torch.stack(flat_occ_maps, dim=0) if (self.record_occurrences and flat_occ_maps) else None

                bg_map = None
                if self.bg_span is not None and self.bg_span.numel() > 0:
                    bg_map = probs[:, self.bg_span.to(dev)].sum(dim=-1).view(self._lat_h, self._lat_w).cpu()

                if self._acc_char is None:
                    self._acc_char = ch_stack
                    self._acc_occ = occ_stack
                    self._acc_bg = bg_map
                else:
                    self._acc_char += ch_stack
                    if self._acc_occ is not None and occ_stack is not None:
                        self._acc_occ += occ_stack
                    if self._acc_bg is not None and bg_map is not None:
                        self._acc_bg += bg_map
                self._acc_count += 1

            if self.object_item_spans:
                obj_maps = [
                    probs[:, sp.to(dev)].sum(dim=-1).view(self._lat_h, self._lat_w).cpu()
                    for sp in self.object_item_spans
                ]
                obj_stack = torch.stack(obj_maps, dim=0)
                non_obj_map = None
                if self.non_object_span is not None and self.non_object_span.numel() > 0:
                    non_obj_map = probs[:, self.non_object_span.to(dev)].sum(dim=-1).view(self._lat_h, self._lat_w).cpu()
                if self._acc_obj is None:
                    self._acc_obj = obj_stack
                    self._acc_non_obj = non_obj_map
                else:
                    self._acc_obj += obj_stack
                    if self._acc_non_obj is not None and non_obj_map is not None:
                        self._acc_non_obj += non_obj_map
                self._obj_acc_count += 1

            if self.text_item_spans:
                text_maps = [
                    probs[:, sp.to(dev)].sum(dim=-1).view(self._lat_h, self._lat_w).cpu()
                    for sp in self.text_item_spans
                ]
                txt_stack = torch.stack(text_maps, dim=0)
                text_sil_maps = [
                    probs[:, sp.to(dev)].sum(dim=-1).view(self._lat_h, self._lat_w).cpu()
                    for sp in self.text_balloon_spans
                ]
                txt_sil_stack = torch.stack(text_sil_maps, dim=0)
                non_txt_map = None
                if self.non_text_span is not None and self.non_text_span.numel() > 0:
                    non_txt_map = probs[:, self.non_text_span.to(dev)].sum(dim=-1).view(self._lat_h, self._lat_w).cpu()
                if self._acc_text is None:
                    self._acc_text = txt_stack
                    self._acc_text_sil = txt_sil_stack
                    self._acc_non_text = non_txt_map
                else:
                    self._acc_text += txt_stack
                    if self._acc_text_sil is not None:
                        self._acc_text_sil += txt_sil_stack
                    if self._acc_non_text is not None and non_txt_map is not None:
                        self._acc_non_text += non_txt_map
                self._text_acc_count += 1

            del probs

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


def _collect_preview_layers(exported_masks: Optional[dict]) -> list[tuple[torch.Tensor, dict]]:
    """Collect active character, standalone-object, and text-bubble silhouette layers + legend metadata."""
    if not isinstance(exported_masks, dict):
        return []
    layers: list[tuple[torch.Tensor, dict]] = []

    def _append_group(
        tensor_key: str,
        names_key: str,
        kind: str,
        palette: Sequence[tuple[str, tuple[int, int, int]]],
        prefix: str,
    ) -> None:
        tensor = exported_masks.get(tensor_key)
        if not torch.is_tensor(tensor) or tensor.ndim != 3 or tensor.shape[0] == 0:
            return
        if tensor.shape[1] <= 0 or tensor.shape[2] <= 0:
            return
        names = list(exported_masks.get(names_key) or [])
        for idx in range(int(tensor.shape[0])):
            ch = tensor[idx].detach().to(device="cpu", dtype=torch.float32)
            if float(ch.max()) <= 0.05:
                continue
            hex_color, rgb = palette[idx % len(palette)]
            name = str(names[idx]).strip() if idx < len(names) and str(names[idx]).strip() else f"{prefix} {idx + 1}"
            entry = {
                "name": name,
                "kind": kind,
                "color": hex_color,
                "_rgb": rgb,
            }
            if kind == "character" and idx < 3:
                entry["channel"] = "RGB"[idx]
            layers.append((ch, entry))

    _append_group("weights_chw", "char_names", "character", _CHAR_MASK_PALETTE, "character")
    _append_group("obj_weights_khw", "obj_names", "object", _OBJECT_MASK_PALETTE, "object")
    _append_group("text_weights_thw", "text_labels", "text", _TEXT_MASK_PALETTE, "text")
    return layers


def export_attention_mask_bundle(
    exported_masks: Optional[dict],
    *,
    max_side: int = 512,
) -> tuple[Optional[dict], list[dict]]:
    """Export character, standalone-object, and text-bubble silhouettes as a temp RGB PNG + legend entries."""
    layers = _collect_preview_layers(exported_masks)
    if not layers:
        return None, []
    import folder_paths

    try:
        ref_h, ref_w = int(layers[0][0].shape[-2]), int(layers[0][0].shape[-1])
        scale = min(4.0, float(max_side) / float(max(ref_h, ref_w)))
        out_h = max(ref_h, int(round(ref_h * scale)))
        out_w = max(ref_w, int(round(ref_w * scale)))

        pure_rgb_chars = (
            len(layers) <= 3
            and all(meta["kind"] == "character" for _, meta in layers)
        )
        rgb_f = np.zeros((out_h, out_w, 3), dtype=np.float32)
        entries: list[dict] = []
        for idx, (ch, meta) in enumerate(layers):
            if (int(ch.shape[-2]), int(ch.shape[-1])) != (out_h, out_w):
                resized = F.interpolate(
                    ch.unsqueeze(0).unsqueeze(0),
                    size=(out_h, out_w),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0).squeeze(0).clamp(0.0, 1.0)
            else:
                resized = ch.clamp(0.0, 1.0)
            arr = resized.numpy()
            if pure_rgb_chars:
                rgb_f[:, :, idx] = np.maximum(rgb_f[:, :, idx], arr * 255.0)
            else:
                cr, cg, cb = meta["_rgb"]
                rgb_f[:, :, 0] = np.maximum(rgb_f[:, :, 0], arr * float(cr))
                rgb_f[:, :, 1] = np.maximum(rgb_f[:, :, 1], arr * float(cg))
                rgb_f[:, :, 2] = np.maximum(rgb_f[:, :, 2], arr * float(cb))
            clean_entry = {k: v for k, v in meta.items() if not k.startswith("_")}
            entries.append(clean_entry)

        rgb = np.clip(rgb_f, 0.0, 255.0).astype(np.uint8)
        subfolder = "soya_dynamic_masks"
        directory = Path(folder_paths.get_temp_directory()) / subfolder
        directory.mkdir(parents=True, exist_ok=True)
        filename = f"mask_{uuid.uuid4().hex}.png"
        Image.fromarray(rgb).save(directory / filename, format="PNG", optimize=True)
        return {"filename": filename, "subfolder": subfolder, "type": "temp"}, entries
    except Exception as exc:
        log.warning("[MOSS:ATTN] Mask preview export failed: %s", exc)
        return None, []


def export_attention_mask_preview(exported_masks: Optional[dict], *, max_side: int = 512) -> Optional[dict]:
    """Export converged attention silhouette weights as a ComfyUI temp RGB PNG."""
    reference, _ = export_attention_mask_bundle(exported_masks, max_side=max_side)
    return reference


def patch_moss_attention_router(
    model,
    token_info: Optional[dict],
    *,
    object_token_info: Optional[dict] = None,
    text_token_info: Optional[dict] = None,
    steps: int = 5,
    cached_masks: Optional[dict] = None,
    source_model=None,
    mask_sink: Optional[dict] = None,
    face_tracking: bool = True,
    probe_layers: Optional[frozenset[int]] = None,
    record_occurrences: bool = False,
):
    """Attach a shared 1-Pass MOSS attention router outermost on ``model``."""
    latent_format = getattr(getattr(model, "model", None), "latent_format", None)
    router = MossAttentionRouter(
        token_info,
        object_token_info=object_token_info,
        text_token_info=text_token_info,
        steps=steps,
        cached_masks=cached_masks,
        latent_format=latent_format,
        face_tracking=face_tracking,
        probe_layers=probe_layers,
        record_occurrences=record_occurrences,
    )
    if not router.active:
        return model
    if isinstance(mask_sink, dict):
        mask_sink["router"] = router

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
        if router.can_observe_faces:
            sigmas = args[3] if len(args) > 3 else kwargs.get("sigmas")
            total_steps = max(1, len(sigmas) - 1) if sigmas is not None else router.steps
            checkpoints = face_observation_steps(total_steps, switch_step=router.switch_step)
            if checkpoints:
                callback = args[5] if len(args) > 5 else kwargs.get("callback")

                def observe(step, x0, x, total_steps_arg):
                    if callback is not None:
                        callback(step, x0, x, total_steps_arg)
                    if step in checkpoints:
                        router.observe_faces(step, x0)

                if len(args) > 5:
                    args = list(args)
                    args[5] = observe
                else:
                    kwargs["callback"] = observe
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
                "[MOSS:ATTN] finished: mode=%s chars=%s objs=%s texts=%d steps_probed=%d layers_sampled=%d faces_matched=%d",
                "cached-hires" if router.cached_masks is not None else f"1pass(switch={router.switch_step})",
                router.char_names,
                router.object_names,
                len(router.text_items),
                min(router._cond_step, router.max_record_step),
                max(router._acc_count, router._obj_acc_count, router._text_acc_count),
                len(router._matched_faces),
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
        "[MOSS:ATTN] enabled: mode=%s chars=%s objs=%s texts=%d switch_step=%d max_record_step=%d face_tracking=%s",
        "cached-hires" if router.cached_masks is not None else "online-1pass",
        router.char_names,
        router.object_names,
        len(router.text_items),
        router.switch_step,
        router.max_record_step,
        router.can_observe_faces,
    )
    return patched
