"""1-Step early-exit attention scout for MOSS speech-balloon placement and tail routing.

In attention-routed MOSS generation character bboxes are stripped before
sampling, so pre-generation balloon boxes and tail directions are guesses that
frequently collide with heads or straddle two characters (causing double or
wrong-speaker tails).

This module solves the problem natively without touching pixels, without VAE
decoding/re-encoding, and without attention biases:
  1. Run a single conditional-only (cfg=1.0) forward pass on Step 0 using a
     balloon-free prefix prompt, skipping the final DiT layers after the probe
     window to read live per-occurrence i2t attention silhouettes in ~0.5-0.7s.
  2. Use each speaker occurrence's exact attention silhouette to place every
     speech balloon in a clean, non-colliding region near the actual speaker
     and compute the exact geometric tail direction and relative position.
  3. Append all ``label == "text"`` items at the END of ``moss.items`` (keeping
     Qwen3.5-9B's causal prefix embeddings for summary/panels/characters
     bit-for-bit identical to the scout), encode once, and run normal MOSS
     sampling from scratch with the same seed.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import logging
import math
import os
import re
import time
from typing import Any, Optional, Sequence

import numpy as np
import torch

log = logging.getLogger("soya_moss_balloon_scout")

MOSS_SCOUT_CONTEXT_KEY = "soya_moss_balloon_scout_ctx"
MOSS_SCOUT_POSITIVE_ATTACHMENT = "soya_moss_scout_positive"

# Stop DiT computation right after the last scout probe layer (out of 42 layers).
# Layers {14, 18, 22, 26, 30} produce clean per-occurrence silhouettes while
# skipping blocks 31..41 (~26% of DiT compute).
SCOUT_PROBE_LAYERS = frozenset({14, 18, 22, 26, 30})
SCOUT_STOP_LAYER = max(SCOUT_PROBE_LAYERS)

# Set on the per-run occurrence tensor so tracked faces reach the planner with the silhouettes.
_SCOUT_FACES_ATTR = "soya_scout_faces"

_TAIL_CLAUSE_RE = re.compile(
    r",\s*(?:(?:single\s+)?(?:short\s+)?(?:tail|circle trail)\s+pointing\s+[^.\"]+?|no\s+tail)(?=\.|$)",
    re.IGNORECASE,
)
_TOWARD_TARGET_RE = re.compile(
    r"\btoward\s+([^.,\"]+?)(?=[.,\"]|$)",
    re.IGNORECASE,
)
_POS_SUFFIX_RE = re.compile(
    r"\s+(?:on the far left|on the far right|on the left|on the right|in the center|"
    r"in the upper left|in the upper right|in the lower left|in the lower right|"
    r"in the foreground|in the background|at the top|at the bottom)\s*$",
    re.IGNORECASE,
)

# Match manga_page_vocabulary._TAILED_BALLOONS plus legacy aliases.
_TAILED_BALLOONS = frozenset({
    "oval", "angular", "trembling", "shout", "explicit", "soft",
    "whisper", "wavy", "jagged", "rough",
})

_HAIR_COLORS = (
    "white hair", "silver hair", "blonde hair", "gold hair", "golden hair",
    "pink hair", "red hair", "crimson hair", "blue hair", "green hair",
    "purple hair", "violet hair", "brown hair", "grey hair", "gray hair",
    "black hair", "orange hair",
)


_MOSS_CLIP_EXCLUDED_TOP_KEYS = frozenset({"image_size"})
_MOSS_CLIP_EXCLUDED_SUMMARY_KEYS = frozenset({"canvas"})
_MOSS_CLIP_EXCLUDED_ITEM_KEYS = frozenset({"name"})


def sanitize_moss_layout_for_clip(layout: dict) -> dict:
    """Return a copy of ``layout`` stripped of non-native routing metadata keys.

    The in-memory ``layout`` dict retains ``image_size``, ``summary.canvas``,
    and per-item ``name`` keys for Spatial LoRA, SnapRef, attention routing,
    and balloon scouting. MOSS's native layout prompt schema omits these keys;
    leaving ``item["name"]`` in the text passed to Qwen3.5 CLIP exposes
    internal character IDs to the text encoder and lets them leak into rendered
    speech balloons.
    """
    if not isinstance(layout, dict):
        return layout
    cleaned: dict[str, Any] = {}
    for key, value in layout.items():
        if key in _MOSS_CLIP_EXCLUDED_TOP_KEYS or str(key).startswith("_"):
            continue
        if key == "summary" and isinstance(value, dict):
            cleaned[key] = {
                sk: sv
                for sk, sv in value.items()
                if sk not in _MOSS_CLIP_EXCLUDED_SUMMARY_KEYS and not str(sk).startswith("_")
            }
        elif key == "items" and isinstance(value, list):
            clean_items: list[Any] = []
            for item in value:
                if isinstance(item, dict):
                    clean_items.append({
                        ik: iv
                        for ik, iv in item.items()
                        if ik not in _MOSS_CLIP_EXCLUDED_ITEM_KEYS and not str(ik).startswith("_")
                    })
                else:
                    clean_items.append(item)
            cleaned[key] = clean_items
        else:
            cleaned[key] = value
    return cleaned


def serialize_moss_layout(layout: dict) -> str:
    return json.dumps(
        sanitize_moss_layout_for_clip(layout),
        ensure_ascii=False,
        separators=(",", ":"),
    )


def should_run_balloon_scout(payload: Any) -> bool:
    """Return True when the MOSS request should use 1-step attention balloon scouting."""
    if not isinstance(payload, dict):
        return False
    from .soya_moss_attention_routing import is_structural_moss_object, resolve_character_routing

    if resolve_character_routing(payload) != "attention":
        return False

    workflow = payload.get("workflow") if isinstance(payload.get("workflow"), dict) else {}
    dmeta = workflow.get("dialogue_meta")
    if not isinstance(dmeta, list) or not dmeta:
        return False

    # Skip scouting for background image-to-image or partial-denoise runs.
    bg_i2i = workflow.get("bg_i2i")
    if isinstance(bg_i2i, dict) and bg_i2i.get("activate") is True:
        return False
    sampling = workflow.get("sampling") if isinstance(workflow.get("sampling"), dict) else {}
    try:
        denoise = float(sampling.get("denoise", 1.0))
    except (TypeError, ValueError):
        denoise = 1.0
    if math.isfinite(denoise) and denoise < 0.99:
        return False

    layout = payload.get("moss") if isinstance(payload.get("moss"), dict) else {}
    items = layout.get("items") if isinstance(layout.get("items"), list) else []
    has_char = False
    has_obj = False
    has_text = False
    has_missing_text_bbox = False
    for item in items:
        if not isinstance(item, dict):
            continue
        lbl = str(item.get("label") or "").strip().lower()
        if lbl == "character" and str(item.get("name") or "").strip():
            has_char = True
        elif lbl == "object" and not is_structural_moss_object(item) and str(item.get("caption") or "").strip():
            has_obj = True
        elif lbl == "text" and str(item.get("text") or "").strip():
            has_text = True
            if item.get("bbox") is None:
                has_missing_text_bbox = True
    return has_text and (has_char or has_obj or has_missing_text_bbox)


def build_scout_layout_with_maps(layout: dict) -> tuple[dict, dict[int, int], dict[int, int]]:
    """Return ``(scout_layout, orig_char_item_indices, orig_object_item_indices)`` without ``label == 'text'``.

    Non-text items stay in their exact original order so the serialized scout
    prompt forms an exact causal prefix of the Pass-2 prompt when text items
    are appended at the end.
    """
    from .soya_moss_attention_routing import is_structural_moss_object

    out = copy.deepcopy(layout)
    items = out.get("items") if isinstance(out.get("items"), list) else []
    kept: list[dict] = []
    orig_char_item_indices: dict[int, int] = {}
    orig_object_item_indices: dict[int, int] = {}
    for orig_idx, item in enumerate(items):
        if isinstance(item, dict) and str(item.get("label") or "").strip().lower() == "text":
            continue
        new_idx = len(kept)
        if isinstance(item, dict):
            lbl = str(item.get("label") or "").strip().lower()
            if lbl == "character":
                orig_char_item_indices[new_idx] = orig_idx
            elif lbl == "object" and not is_structural_moss_object(item):
                orig_object_item_indices[new_idx] = orig_idx
        kept.append(item)
    out["items"] = kept
    return out, orig_char_item_indices, orig_object_item_indices


def build_scout_layout(layout: dict) -> tuple[dict, dict[int, int]]:
    """Return ``(scout_layout, orig_char_item_indices)`` with ``label == 'text'`` items removed."""
    out, orig_char_item_indices, _ = build_scout_layout_with_maps(layout)
    return out, orig_char_item_indices


def _norm_xyxy_to_centered_yxyx(
    box: Sequence[float],
    width: float,
    height: float,
) -> list[int]:
    nx0, ny0, nx1, ny1 = (float(v) for v in box)
    x0 = int(round((nx0 - 0.5) * width))
    y0 = int(round((ny0 - 0.5) * height))
    x1 = int(round((nx1 - 0.5) * width))
    y1 = int(round((ny1 - 0.5) * height))
    hw = int(round(width * 0.5))
    hh = int(round(height * 0.5))
    x0 = max(-hw, min(hw - 1, x0))
    x1 = max(x0 + 1, min(hw, x1))
    y0 = max(-hh, min(hh - 1, y0))
    y1 = max(y0 + 1, min(hh, y1))
    return [y0, x0, y1, x1]


def _centered_yxyx_to_norm_xyxy(
    box: Any,
    width: float,
    height: float,
) -> Optional[list[float]]:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        y0, x0, y1, x1 = (float(v) for v in box)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (y0, x0, y1, x1)):
        return None
    nx0, nx1 = sorted((max(0.0, min(1.0, (x0 + width * 0.5) / width)),
                       max(0.0, min(1.0, (x1 + width * 0.5) / width))))
    ny0, ny1 = sorted((max(0.0, min(1.0, (y0 + height * 0.5) / height)),
                       max(0.0, min(1.0, (y1 + height * 0.5) / height))))
    if nx1 <= nx0 or ny1 <= ny0:
        return None
    return [nx0, ny0, nx1, ny1]


def _extract_visual_descriptor_from_caption(caption: str) -> str:
    low = str(caption or "").lower()
    gender = "character"
    if re.search(r"\b(?:1girl|female|woman|girl)\b", low):
        gender = "woman"
    elif re.search(r"\b(?:1boy|male|man|boy)\b", low):
        gender = "man"
    hair = ""
    for hc in _HAIR_COLORS:
        if hc in low:
            hair = hc
            break
    if hair:
        return f"the {gender} with {hair}"
    return f"the {gender}"


def _largest_component_mask(bw: np.ndarray, weights_hw: np.ndarray) -> np.ndarray:
    """Return a boolean mask of the highest-mass 8-connected component in ``bw``."""
    if not bool(bw.any()):
        return bw
    try:
        import cv2
        n_lbl, lbls = cv2.connectedComponents(bw.astype(np.uint8), connectivity=8)
        if n_lbl <= 2:
            return bw
        best_lbl = 1
        best_mass = -1.0
        for li in range(1, n_lbl):
            m = lbls == li
            mass = float(weights_hw[m].sum())
            if mass > best_mass:
                best_mass = mass
                best_lbl = li
        return lbls == best_lbl
    except Exception:
        # Pure-Python 8-connected fallback when OpenCV is unavailable.
        H, W = bw.shape
        visited = np.zeros((H, W), dtype=bool)
        best_pts: list[tuple[int, int]] = []
        best_mass = -1.0
        ys, xs = np.nonzero(bw)
        for sy, sx in zip(ys.tolist(), xs.tolist()):
            if visited[sy, sx]:
                continue
            stack = [(sy, sx)]
            visited[sy, sx] = True
            pts: list[tuple[int, int]] = []
            mass = 0.0
            while stack:
                cy, cx = stack.pop()
                pts.append((cy, cx))
                mass += float(weights_hw[cy, cx])
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dy == 0 and dx == 0:
                            continue
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < H and 0 <= nx < W and bw[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            stack.append((ny, nx))
            if mass > best_mass:
                best_mass = mass
                best_pts = pts
        out = np.zeros((H, W), dtype=bool)
        for py, px in best_pts:
            out[py, px] = True
        return out


def _extract_character_geometry(
    ch_map: np.ndarray,
    panel_bbox: Sequence[float],
    channel_idx: int,
) -> Optional[dict[str, Any]]:
    """Extract head centroid, head bbox, and body bbox from a single silhouette map."""
    H, W = ch_map.shape
    px0, py0, px1, py1 = (float(v) for v in panel_bbox)
    peak = float(ch_map.max())
    if peak < 0.14:
        return None
    thresh = max(0.22, peak * 0.48)
    bw = ch_map >= thresh
    if int(bw.sum()) < 2:
        bw = ch_map >= peak * 0.35
    if not bool(bw.any()):
        return None

    # Keep only the dominant connected component so an inset spill or stray speck
    # cannot pull head coordinates away from the character's main body.
    comp = _largest_component_mask(bw, ch_map)
    ys, xs = np.nonzero(comp)
    if len(ys) == 0:
        return None

    # Top 28% of the component corresponds reliably to the head/face.
    y_cut = float(np.percentile(ys, 28))
    head_sel = ys <= max(y_cut, float(ys.min()) + 1.0)
    hx_pts = xs[head_sel]
    hy_pts = ys[head_sel]
    h_vals = ch_map[hy_pts, hx_pts]
    h_weights = np.maximum(1e-4, h_vals ** 2)
    head_cx = float((hx_pts * h_weights).sum() / h_weights.sum() + 0.5) / float(W)
    head_cy = float((hy_pts * h_weights).sum() / h_weights.sum() + 0.5) / float(H)

    h_core = h_vals >= max(thresh, float(h_vals.max()) * 0.65)
    cx_pts = hx_pts[h_core] if int(h_core.sum()) >= 2 else hx_pts
    cy_pts = hy_pts[h_core] if int(h_core.sum()) >= 2 else hy_pts
    hx0 = max(px0, (float(np.percentile(cx_pts, 8)) - 0.5) / float(W))
    hx1 = min(px1, (float(np.percentile(cx_pts, 92)) + 1.5) / float(W))
    hy0 = max(py0, (float(cy_pts.min()) - 0.5) / float(H))
    hy1 = min(py1, (float(cy_pts.max()) + 1.5) / float(H))
    hh = max(0.03, hy1 - hy0)
    hy0_crown = max(py0, hy0 - hh * 0.25)

    return {
        "channel": channel_idx,
        "head_cx": head_cx,
        "head_cy": head_cy,
        "head_box": [hx0, hy0_crown, hx1, hy1],
        "body_box": [
            float(xs.min()) / float(W),
            float(ys.min()) / float(H),
            float(xs.max() + 1) / float(W),
            float(ys.max() + 1) / float(H),
        ],
        "mass": float(ch_map[comp].sum()),
    }


def _assign_relative_positions(
    located: dict[Any, dict[str, Any]],
    panel_bbox: Sequence[float],
    *,
    speaker_key: Any = None,
    local_y_band: bool = False,
) -> None:
    """Assign natural left/center/right descriptors to located characters."""
    for info in located.values():
        info["rel_pos"] = ""
    if len(located) < 2:
        return

    items_list = list(located.items())
    if local_y_band and speaker_key in located:
        # On unstructured multi-panel pages, only compare against characters in the
        # same horizontal visual band as the speaker (not characters in another panel).
        scy = float(located[speaker_key]["head_cy"])
        items_list = [
            kv for kv in items_list
            if abs(float(kv[1]["head_cy"]) - scy) <= 0.28
        ]
        if len(items_list) < 2:
            return

    px0, _, px1, _ = (float(v) for v in panel_bbox)
    pw = max(1e-4, px1 - px0)
    ordered = sorted(items_list, key=lambda kv: kv[1]["head_cx"])
    xs_sorted = [info["head_cx"] for _, info in ordered]
    x_spread = (xs_sorted[-1] - xs_sorted[0]) / pw
    n_loc = len(ordered)
    if x_spread >= 0.14:
        if n_loc == 2:
            ordered[0][1]["rel_pos"] = "on the left"
            ordered[1][1]["rel_pos"] = "on the right"
        elif n_loc == 3:
            ordered[0][1]["rel_pos"] = "on the left"
            ordered[1][1]["rel_pos"] = "in the center"
            ordered[2][1]["rel_pos"] = "on the right"
        else:
            for rank, (_, info) in enumerate(ordered):
                if rank == 0:
                    info["rel_pos"] = "on the far left"
                elif rank == n_loc - 1:
                    info["rel_pos"] = "on the far right"
                else:
                    rel_x = (info["head_cx"] - px0) / pw
                    info["rel_pos"] = (
                        "on the left" if rel_x < 0.38
                        else ("on the right" if rel_x > 0.62 else "in the center")
                    )
    else:
        ordered_y = sorted(items_list, key=lambda kv: kv[1]["head_cy"])
        ordered_y[0][1]["rel_pos"] = "at the top"
        ordered_y[-1][1]["rel_pos"] = "at the bottom"
        for _, info in ordered_y[1:-1]:
            info["rel_pos"] = "in the center"


def _panel_valid_mask(
    H: int,
    W: int,
    panel_bbox: Sequence[float],
    excluded_boxes: Sequence[Sequence[float]],
) -> np.ndarray:
    px0, py0, px1, py1 = (float(v) for v in panel_bbox)
    gy_n = (np.arange(H, dtype=np.float32) + 0.5)[:, None] / float(H)
    gx_n = (np.arange(W, dtype=np.float32) + 0.5)[None, :] / float(W)
    valid = (gx_n >= px0) & (gx_n <= px1) & (gy_n >= py0) & (gy_n <= py1)
    for box in excluded_boxes or ():
        if len(box) == 4:
            ex0, ey0, ex1, ey1 = (float(v) for v in box)
            valid &= ~((gx_n >= ex0) & (gx_n <= ex1) & (gy_n >= ey0) & (gy_n <= ey1))
    return valid


# Heads may cross a panel border by this much of the page and still belong to the panel.
_FACE_PANEL_MARGIN = 0.06
# Hair around a detected face box, as shares of its size. The crown keeps the face core
# about a third of the way down ``head_box``, where the placement penalties expect it.
_FACE_CROWN_SHARE = 0.45
_FACE_SIDE_SHARE = 0.10


def _apply_tracked_face(
    geom: dict[str, Any],
    faces: Optional[Sequence[Sequence[float]]],
    panel_bbox: Sequence[float],
    excluded_boxes: Sequence[Sequence[float]],
) -> None:
    """Replace the silhouette head in ``geom`` when exactly one tracked face is reliable."""
    if faces is None:
        geom["head_source"] = "fallback:not-tracked"
        return
    px0, py0, px1, py1 = (float(v) for v in panel_bbox)
    inside = []
    for box in faces:
        cx = (box[0] + box[2]) * 0.5
        cy = (box[1] + box[3]) * 0.5
        in_panel = (
            px0 - _FACE_PANEL_MARGIN <= cx <= px1 + _FACE_PANEL_MARGIN
            and py0 - _FACE_PANEL_MARGIN <= cy <= py1 + _FACE_PANEL_MARGIN
        )
        if in_panel and not any(ex[0] <= cx <= ex[2] and ex[1] <= cy <= ex[3] for ex in excluded_boxes or ()):
            inside.append((box, cx, cy))
    if len(inside) != 1:
        reason = "ambiguous" if inside else ("off-panel" if faces else "no-face")
        geom["head_source"] = f"fallback:{reason}"
        return
    (x0, y0, x1, y1), cx, cy = inside[0]
    body_y0, body_y1 = geom["body_box"][1], geom["body_box"][3]
    if cy > body_y0 + (body_y1 - body_y0) * 0.6:
        geom["head_source"] = "fallback:low-in-body"
        return
    side = (x1 - x0) * _FACE_SIDE_SHARE
    geom["head_cx"] = cx
    geom["head_cy"] = cy
    geom["head_box"] = [
        max(0.0, x0 - side),
        max(0.0, y0 - (y1 - y0) * _FACE_CROWN_SHARE),
        min(1.0, x1 + side),
        y1,
    ]
    geom["head_source"] = "tracked"


def _locate_panel_characters_from_occurrences(
    occ_weights_np: np.ndarray,
    occ_item_indices: Sequence[int],
    panel_bbox: Sequence[float],
    excluded_boxes: Sequence[Sequence[float]],
    target_item_indices: Sequence[int],
    *,
    speaker_item_index: Optional[int],
    local_y_band: bool = False,
    faces_by_item: Optional[dict[int, list[list[float]]]] = None,
) -> dict[int, dict[str, Any]]:
    """Locate characters using their exact per-item occurrence silhouette channels."""
    num_occ, H, W = occ_weights_np.shape
    valid = _panel_valid_mask(H, W, panel_bbox, excluded_boxes)
    item_to_occ = {int(item_idx): occ_i for occ_i, item_idx in enumerate(occ_item_indices)}

    located: dict[int, dict[str, Any]] = {}
    for item_idx in target_item_indices:
        occ_i = item_to_occ.get(int(item_idx))
        if occ_i is None or occ_i >= num_occ:
            continue
        ch_map = np.where(valid, occ_weights_np[occ_i], 0.0)
        geom = _extract_character_geometry(ch_map, panel_bbox, occ_i)
        if geom is not None:
            faces = None if faces_by_item is None else faces_by_item.get(int(item_idx), [])
            _apply_tracked_face(geom, faces, panel_bbox, excluded_boxes)
            located[int(item_idx)] = geom

    _assign_relative_positions(
        located,
        panel_bbox,
        speaker_key=speaker_item_index,
        local_y_band=local_y_band,
    )
    return located


def _locate_panel_characters(
    weights_np: np.ndarray,
    char_names: Sequence[str],
    panel_bbox: Sequence[float],
    excluded_boxes: Sequence[Sequence[float]],
    visible_names: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Fallback: locate characters per panel using merged per-name channels."""
    num_chars, H, W = weights_np.shape
    valid = _panel_valid_mask(H, W, panel_bbox, excluded_boxes)
    name_to_idx = {str(n).strip().casefold(): i for i, n in enumerate(char_names)}
    if visible_names:
        target_keys = []
        seen = set()
        for v in visible_names:
            k = str(v).strip().casefold()
            if k in name_to_idx and k not in seen:
                seen.add(k)
                target_keys.append(k)
    else:
        target_keys = list(name_to_idx.keys())

    located: dict[str, dict[str, Any]] = {}
    for key in target_keys:
        c_idx = name_to_idx[key]
        if c_idx >= num_chars:
            continue
        ch_map = np.where(valid, weights_np[c_idx], 0.0)
        geom = _extract_character_geometry(ch_map, panel_bbox, c_idx)
        if geom is not None:
            located[key] = geom

    _assign_relative_positions(located, panel_bbox)
    return located


def _box_integral(grid: np.ndarray) -> np.ndarray:
    """2D summed-area table with leading zero row/col for O(1) rectangle averages."""
    H, W = grid.shape
    sat = np.zeros((H + 1, W + 1), dtype=np.float64)
    sat[1:, 1:] = np.cumsum(np.cumsum(grid.astype(np.float64), axis=0), axis=1)
    return sat


def _rect_mean_grid(sat: np.ndarray, bh_cells: int, bw_cells: int) -> np.ndarray:
    """Return mean value inside every ``(bh_cells, bw_cells)`` window."""
    total = (
        sat[bh_cells:, bw_cells:]
        - sat[:-bh_cells, bw_cells:]
        - sat[bh_cells:, :-bw_cells]
        + sat[:-bh_cells, :-bw_cells]
    )
    return (total / float(max(1, bh_cells * bw_cells))).astype(np.float32)


def _point_to_segment_dist_grid(
    px: float,
    py: float,
    ax: np.ndarray,
    ay: np.ndarray,
    bx: float,
    by: float,
) -> np.ndarray:
    """Vectorized Euclidean distance from point ``(px, py)`` to segments ``(ax, ay) -> (bx, by)``."""
    vx = bx - ax
    vy = by - ay
    denom = np.maximum(1e-8, vx * vx + vy * vy)
    u = np.clip(((px - ax) * vx + (py - ay) * vy) / denom, 0.0, 1.0)
    cx = ax + u * vx
    cy = ay + u * vy
    return np.hypot(px - cx, py - cy)


def _build_size_candidates(
    *,
    orig_bw: float,
    orig_bh: float,
    max_bw: float,
    max_bh: float,
    pw: float,
    ph: float,
    num_panel_chars: int,
    is_fullpage_free: bool,
    balloon_text: str,
    img_w: float,
    img_h: float,
) -> list[tuple[float, float, float]]:
    """Build (bw, bh, bias) candidate sizes, adding compact widths for short lines."""
    base_bw = min(orig_bw, max_bw)
    base_bh = min(orig_bh, max_bh)
    candidates: list[tuple[float, float, float]] = [(base_bw, base_bh, 0.0)]

    def _add(cand_bw: float, cand_bh: float, bias: float) -> None:
        bw = min(max_bw, max(0.06, cand_bw))
        bh = min(max_bh, max(0.04, cand_bh))
        # Keep balloons horizontally oriented (wider than tall in pixels).
        min_horiz_bw = min(max_bw, (bh * img_h * 1.12) / max(16.0, img_w))
        bw = max(bw, min_horiz_bw)
        if bw >= base_bw - 0.015:
            return
        for ex_bw, ex_bh, _ in candidates:
            if abs(ex_bw - bw) < 0.015 and abs(ex_bh - bh) < 0.015:
                return
        candidates.append((bw, bh, bias))

    text = str(balloon_text or "").strip()
    if text:
        eff_chars = sum(
            1.0 if ord(ch) > 0x2E7F else (0.35 if ch.isspace() else 0.58)
            for ch in text
        )
        if eff_chars <= 10.0:
            # Single-line compact fit and tighter two-line fit for short utterances.
            px_w1 = max(165.0, min(285.0, eff_chars * 27.0 + 68.0))
            _add(px_w1 / max(16.0, img_w), base_bh, 0.06)
            px_w2 = max(148.0, min(230.0, (eff_chars * 0.56) * 29.0 + 62.0))
            _add(px_w2 / max(16.0, img_w), min(max_bh, max(base_bh, base_bh * 1.15)), 0.14)
        elif eff_chars <= 20.0:
            px_w = max(210.0, min(360.0, (eff_chars * 0.56) * 28.0 + 68.0))
            _add(px_w / max(16.0, img_w), min(max_bh, max(base_bh, base_bh * 1.10)), 0.08)

    if num_panel_chars >= 2 and orig_bw > pw * 0.34:
        narrow_bw = max(pw * 0.24, orig_bw * 0.84)
        narrow_bh = max(orig_bh * 0.92, min(ph * 0.28, orig_bh * 1.04))
        _add(narrow_bw, narrow_bh, 0.05)
    if is_fullpage_free and orig_bw > 0.30:
        compact_bw = max(0.22, orig_bw * 0.72)
        compact_bh = max(orig_bh * 1.12, 0.09)
        _add(compact_bw, compact_bh, 0.08)

    return candidates


def _estimate_default_balloon_size(
    *,
    balloon_text: str,
    balloon: str,
    max_bw: float,
    max_bh: float,
    pw: float,
    ph: float,
    img_w: float,
    img_h: float,
    is_fullpage_free: bool,
) -> tuple[float, float]:
    """Estimate a compact horizontal normalized ``(bw, bh)`` directly from dialogue text length."""
    text = str(balloon_text or "").strip()
    eff_chars = sum(
        1.0 if ord(ch) > 0x2E7F else (0.35 if ch.isspace() else 0.58)
        for ch in text
    )
    eff_chars = max(3.0, eff_chars)
    safe_w = max(16.0, float(img_w))
    safe_h = max(16.0, float(img_h))

    if balloon == "narration":
        if eff_chars <= 14.0:
            px_w, px_h = max(200.0, min(360.0, eff_chars * 24.0 + 76.0)), 104.0
        elif eff_chars <= 28.0:
            px_w, px_h = max(260.0, min(460.0, (eff_chars * 0.56) * 25.0 + 82.0)), 132.0
        else:
            px_w, px_h = max(300.0, min(520.0, (eff_chars * 0.42) * 25.0 + 90.0)), 162.0
    elif eff_chars <= 10.0:
        px_w = max(180.0, min(305.0, eff_chars * 27.0 + 72.0))
        px_h = 116.0 if eff_chars <= 6.0 else 128.0
    elif eff_chars <= 22.0:
        px_w = max(235.0, min(395.0, (eff_chars * 0.58) * 28.0 + 78.0))
        px_h = 142.0 if eff_chars <= 16.0 else 156.0
    else:
        px_w = max(280.0, min(460.0, (eff_chars * 0.43) * 28.0 + 86.0))
        px_h = 172.0 if eff_chars <= 32.0 else 190.0

    bw_cap = min(max_bw, pw * (0.44 if is_fullpage_free else 0.68))
    bh_cap = min(max_bh, ph * (0.24 if is_fullpage_free else 0.34))
    bw = min(bw_cap, max(0.10, px_w / safe_w))
    bh = min(bh_cap, max(0.06, px_h / safe_h))
    # Preserve horizontal orientation (wider than tall in pixels).
    min_horiz_bw = min(max_bw, (bh * safe_h * 1.15) / safe_w)
    bw = max(bw, min_horiz_bw)
    return bw, bh


def _choose_balloon_box(
    *,
    weights_np: np.ndarray,
    panel_bbox: Sequence[float],
    panel_shape: str,
    excluded_boxes: Sequence[Sequence[float]],
    placed_boxes: Sequence[Sequence[float]],
    orig_box: Optional[Sequence[float]],
    panel_chars: dict[Any, dict[str, Any]],
    speaker_key: Any,
    wants_tail: bool,
    prev_balloon_center: Optional[tuple[float, float]],
    balloon_text: str = "",
    balloon: str = "oval",
    obj_weights_np: Optional[np.ndarray] = None,
    img_w: float = 1024.0,
    img_h: float = 1024.0,
) -> list[float]:
    """Find the lowest-cost non-colliding balloon bbox inside ``panel_bbox``."""
    _, H, W = weights_np.shape
    px0, py0, px1, py1 = (float(v) for v in panel_bbox)
    pw = max(0.05, px1 - px0)
    ph = max(0.05, py1 - py0)
    is_fullpage_free = panel_shape in {"borderless", "unstructured"}

    pad_x = min(0.02, max(0.010, pw * 0.018))
    pad_y = min(0.02, max(0.010, ph * 0.018))
    inner_x0 = px0 + pad_x
    inner_x1 = px1 - pad_x
    inner_y0 = py0 + pad_y
    inner_y1 = py1 - pad_y
    max_bw = max(0.06, inner_x1 - inner_x0)
    max_bh = max(0.04, inner_y1 - inner_y0)

    has_orig_box = orig_box is not None and len(orig_box) == 4
    if has_orig_box:
        orig_bw = max(0.06, float(orig_box[2]) - float(orig_box[0]))
        orig_bh = max(0.04, float(orig_box[3]) - float(orig_box[1]))
        orig_cx = (float(orig_box[0]) + float(orig_box[2])) * 0.5
        orig_cy = (float(orig_box[1]) + float(orig_box[3])) * 0.5
    else:
        orig_bw, orig_bh = _estimate_default_balloon_size(
            balloon_text=balloon_text,
            balloon=balloon,
            max_bw=max_bw,
            max_bh=max_bh,
            pw=pw,
            ph=ph,
            img_w=img_w,
            img_h=img_h,
            is_fullpage_free=is_fullpage_free,
        )
        orig_cx = inner_x0 + min(max_bw, orig_bw) * 0.5
        orig_cy = inner_y0 + min(max_bh, orig_bh) * 0.5

    # Build silhouette & face penalty field on the latent grid (H, W).
    occ_all = np.clip(weights_np.sum(axis=0), 0.0, 1.0).astype(np.float32) if weights_np.shape[0] > 0 else np.zeros((H, W), dtype=np.float32)
    if is_fullpage_free:
        # Full-page borderless/unstructured scenes contain characters in lower panels
        # or insets near y=0; do NOT discount top-of-page occupancy.
        pen_field = occ_all.copy()
    else:
        # In bounded panels, standing figures in a balloon-free scout rise near the top
        # edge; MOSS shifts them smoothly down by ~3-5% when a top-strip balloon is placed.
        gy_norm = ((np.arange(H, dtype=np.float32) + 0.5) / float(H))[:, None]
        headroom_cut = py0 + ph * 0.24
        headroom_scale = np.clip(
            0.25 + 0.75 * ((gy_norm - py0) / max(1e-4, headroom_cut - py0)),
            0.25,
            1.0,
        ).astype(np.float32)
        pen_field = occ_all * headroom_scale

    # Penalize covering standalone independent objects/props (lighter than faces so
    # faces always win if space is tight, strong enough to avoid hiding key props).
    if obj_weights_np is not None and obj_weights_np.size > 0:
        if obj_weights_np.ndim == 3 and obj_weights_np.shape[1:] == (H, W):
            obj_occ = np.clip(obj_weights_np.sum(axis=0), 0.0, 1.0).astype(np.float32)
        elif obj_weights_np.ndim == 2 and obj_weights_np.shape == (H, W):
            obj_occ = np.clip(obj_weights_np, 0.0, 1.0).astype(np.float32)
        else:
            obj_occ = None
        if obj_occ is not None:
            pen_field = pen_field + obj_occ * 1.35

    spk_info = panel_chars.get(speaker_key) if (wants_tail and speaker_key is not None) else None
    other_infos = [
        info for key, info in panel_chars.items()
        if (spk_info is None) or (key != speaker_key)
    ]

    if spk_info is not None:
        spk_ch = int(spk_info["channel"])
        other_occ = np.clip(occ_all - weights_np[spk_ch], 0.0, 1.0)
        pen_field += other_occ * (1.8 if is_fullpage_free else 1.4)

    for key, info in panel_chars.items():
        hx0, hy0, hx1, hy1 = info["head_box"]
        ix0 = max(0, min(W - 1, int(math.floor(hx0 * W))))
        ix1 = max(ix0 + 1, min(W, int(math.ceil(hx1 * W))))
        is_spk = spk_info is not None and key == speaker_key
        iy0_crown = max(0, min(H - 1, int(math.floor(hy0 * H))))
        iy1_all = max(iy0_crown + 1, min(H, int(math.ceil(hy1 * H))))
        pen_field[iy0_crown:iy1_all, ix0:ix1] += (0.8 if is_fullpage_free else 0.35) if is_spk else 1.4
        face_y0 = max(hy0, hy0 + (hy1 - hy0) * 0.35)
        iy0 = max(0, min(H - 1, int(math.floor(face_y0 * H))))
        iy1 = max(iy0 + 1, min(H, int(math.ceil(hy1 * H))))
        pen_field[iy0:iy1, ix0:ix1] += 1.6 if is_spk else 2.0

    # Hard block mask for excluded inset panels and already-placed balloons.
    blocked = np.zeros((H, W), dtype=np.float32)
    for box in list(excluded_boxes or ()) + list(placed_boxes or ()):
        if len(box) != 4:
            continue
        bx0, by0, bx1, by1 = (float(v) for v in box)
        buf_x, buf_y = 0.012, 0.012
        ix0 = max(0, min(W, int(math.floor((bx0 - buf_x) * W))))
        ix1 = max(0, min(W, int(math.ceil((bx1 + buf_x) * W))))
        iy0 = max(0, min(H, int(math.floor((by0 - buf_y) * H))))
        iy1 = max(0, min(H, int(math.ceil((by1 + buf_y) * H))))
        if ix1 > ix0 and iy1 > iy0:
            blocked[iy0:iy1, ix0:ix1] = 1.0

    sat_pen = _box_integral(pen_field)
    sat_occ = _box_integral(occ_all)
    sat_blk = _box_integral(blocked)

    size_candidates = _build_size_candidates(
        orig_bw=orig_bw,
        orig_bh=orig_bh,
        max_bw=max_bw,
        max_bh=max_bh,
        pw=pw,
        ph=ph,
        num_panel_chars=len(panel_chars),
        is_fullpage_free=is_fullpage_free,
        balloon_text=balloon_text,
        img_w=img_w,
        img_h=img_h,
    )

    best_score = float("inf")
    best_box = (
        list(orig_box)
        if has_orig_box
        else [
            round(inner_x0, 5),
            round(inner_y0, 5),
            round(min(inner_x1, inner_x0 + min(max_bw, orig_bw)), 5),
            round(min(inner_y1, inner_y0 + min(max_bh, orig_bh)), 5),
        ]
    )

    ix_lo = max(0, int(math.floor(inner_x0 * W)))
    ix_hi_lim = min(W, int(math.ceil(inner_x1 * W)))
    iy_lo = max(0, int(math.floor(inner_y0 * H)))
    iy_hi_lim = min(H, int(math.ceil(inner_y1 * H)))

    for cand_bw, cand_bh, size_bias in size_candidates:
        bw_c = max(2, min(W, int(round(cand_bw * W))))
        bh_c = max(2, min(H, int(round(cand_bh * H))))
        gx_hi = ix_hi_lim - bw_c
        gy_hi = iy_hi_lim - bh_c
        if gx_hi < ix_lo or gy_hi < iy_lo:
            continue

        pen_grid = _rect_mean_grid(sat_pen, bh_c, bw_c)[iy_lo:gy_hi + 1, ix_lo:gx_hi + 1]
        occ_grid = _rect_mean_grid(sat_occ, bh_c, bw_c)[iy_lo:gy_hi + 1, ix_lo:gx_hi + 1]
        blk_grid = _rect_mean_grid(sat_blk, bh_c, bw_c)[iy_lo:gy_hi + 1, ix_lo:gx_hi + 1]

        nh, nw = pen_grid.shape
        if nh <= 0 or nw <= 0:
            continue

        x0_g = (np.arange(ix_lo, gx_hi + 1, dtype=np.float32)[None, :]) / float(W)
        y0_g = (np.arange(iy_lo, gy_hi + 1, dtype=np.float32)[:, None]) / float(H)
        actual_bw = float(bw_c) / float(W)
        actual_bh = float(bh_c) / float(H)
        x1_g = x0_g + actual_bw
        y1_g = y0_g + actual_bh
        cx_g = x0_g + actual_bw * 0.5
        cy_g = y0_g + actual_bh * 0.5

        cost = pen_grid * 3.8 + np.where(blk_grid > 0.001, 50.0 + blk_grid * 100.0, 0.0) + size_bias

        if spk_info is not None:
            scx = float(spk_info["head_cx"])
            scy = float(spk_info["head_cy"])
            spk_hy0 = float(spk_info["head_box"][1])
            nx = np.clip(scx, x0_g, x1_g)
            ny = np.clip(scy, y0_g, y1_g)
            d_spk = np.hypot(scx - nx, scy - ny)

            # Sweet spot: close enough for a clean short tail.
            cost = cost + np.maximum(0.0, d_spk - 0.09) * 5.0 + np.maximum(0.0, d_spk - 0.20) * 8.0

            # Strongly discourage placing a balloon below the speaker's face over a body/torso.
            below_head = y0_g > (scy + 0.02)
            cost = cost + np.where(below_head & (occ_grid > 0.20), 4.5 + occ_grid * 4.0, 0.0)
            cost = cost + np.where(below_head, 1.4, 0.0)

            # Avoid ambiguity & wrong-speaker attribution: enforce strict speaker
            # ownership barriers stronger than below-head/torso overlap so a balloon
            # never steals a non-speaker's headroom or jumps across another character.
            if other_infos:
                d_center_spk = np.hypot(cx_g - scx, cy_g - scy)
                min_d_other = np.full_like(d_spk, 10.0)
                min_d_center_other = np.full_like(d_center_spk, 10.0)
                for oi in other_infos:
                    ox = float(oi["head_cx"])
                    oy = float(oi["head_cy"])
                    ohx0, ohy0, ohx1, ohy1 = (float(v) for v in oi["head_box"])
                    onx = np.clip(ox, x0_g, x1_g)
                    ony = np.clip(oy, y0_g, y1_g)
                    d_o = np.hypot(ox - onx, oy - ony)
                    d_co = np.hypot(cx_g - ox, cy_g - oy)
                    min_d_other = np.minimum(min_d_other, d_o)
                    min_d_center_other = np.minimum(min_d_center_other, d_co)

                    # Proportional barrier against covering a non-speaker's actual face core
                    # (avoid binary step penalties on tiny grazes near inflated shoulder edges).
                    ohy0_face = ohy0 + (ohy1 - ohy0) * 0.25
                    inter_w = np.maximum(0.0, np.minimum(x1_g, ohx1) - np.maximum(x0_g, ohx0))
                    inter_h = np.maximum(0.0, np.minimum(y1_g, ohy1) - np.maximum(y0_g, ohy0_face))
                    other_face_area = max(1e-6, (ohx1 - ohx0) * (ohy1 - ohy0_face))
                    face_hit_frac = (inter_w * inter_h) / other_face_area
                    cost = cost + np.where(face_hit_frac > 0.08, 12.0 + face_hit_frac * 28.0, 0.0)

                    # Strongly discourage straddling directly above/near a non-speaker.
                    over_other_x = (x0_g <= ox) & (ox <= x1_g) & (d_o < 0.20)
                    cost = cost + np.where(
                        over_other_x,
                        np.where(d_co < d_center_spk + 0.05, 14.0, 4.0),
                        0.0,
                    )

                    # Hard barrier against jumping past a bystander horizontally in the
                    # same visual band so the bystander sits between balloon and speaker.
                    if abs(oy - scy) < 0.28 and abs(ox - scx) > 0.09:
                        crossed_other = ((cx_g - ox) * (scx - ox)) < 0.0
                        cost = cost + np.where(
                            crossed_other,
                            24.0 + np.abs(cx_g - ox) * 35.0,
                            0.0,
                        )

                    # Discourage parking horizontally dead-center between two facing
                    # characters (independent of vertical height differences), which
                    # causes MOSS to draw double tails pointing to both sides.
                    if abs(ox - scx) >= 0.16 and abs(oy - scy) <= 0.34:
                        between_pair = ((cx_g - scx) * (cx_g - ox)) < 0.0
                        dx_spk = np.abs(cx_g - scx)
                        dx_other = np.abs(cx_g - ox)
                        between_gap = np.maximum(0.0, (dx_spk + 0.14) - dx_other)
                        cost = cost + np.where(between_pair, between_gap * 42.0, 0.0)

                    # Keep tail path clear of non-speakers' heads.
                    d_seg = _point_to_segment_dist_grid(ox, oy, nx, ny, scx, scy)
                    if math.hypot(ox - scx, oy - scy) > 0.09:
                        cost = cost + np.maximum(0.0, 0.095 - d_seg) * 40.0

                # Strict center-based Voronoi ownership barrier with a midline buffer:
                # keep balloons unambiguously on the speaker's side (avoiding the
                # dead-center equidistant zone that causes double tails) while never
                # penalizing wide-box corners on a hunched speaker's own headroom.
                midline_gap = (d_center_spk + 0.065) - min_d_center_other
                cost = cost + np.where(
                    min_d_center_other < d_center_spk,
                    18.0 + (d_center_spk - min_d_center_other) * 32.0,
                    np.maximum(0.0, midline_gap) * 110.0,
                )
                cost = cost + np.maximum(0.0, (d_spk + 0.065) - min_d_other) * 5.5

            if is_fullpage_free:
                # Anchor vertically near the speaker's own head/headroom instead of page y=0.
                ideal_cy = max(inner_y0 + actual_bh * 0.5, spk_hy0 - actual_bh * 0.20)
                cost = cost + np.abs(cy_g - ideal_cy) * 2.2
            else:
                # Bounded panel: prefer the upper manga speech-balloon band of the panel.
                rel_y = np.clip((y0_g - py0) / ph, 0.0, 1.0)
                cost = cost + rel_y * 2.2
        elif has_orig_box:
            cost = cost + np.hypot(cx_g - orig_cx, cy_g - orig_cy) * 1.4
        else:
            # Narration / off-screen / unlocated speaker without an LLM box:
            # prefer clean upper margins and corners over floating dead-center,
            # while pen_field * 3.8 picks whichever corner is clearest of silhouettes.
            rel_y = np.clip((y0_g - py0) / ph, 0.0, 1.0)
            rel_x = np.clip((cx_g - px0) / pw, 0.0, 1.0)
            center_bias = 0.5 - np.abs(rel_x - 0.5)
            cost = cost + rel_y * 1.5 + center_bias * 0.8

        # Preserve top-to-bottom reading order for multi-balloon bounded panels.
        if prev_balloon_center is not None and not is_fullpage_free:
            _, prev_cy = prev_balloon_center
            above_prev = np.maximum(0.0, (prev_cy - 0.02) - cy_g)
            cost = cost + above_prev * 3.5

        flat_idx = int(np.argmin(cost))
        cand_score = float(cost.reshape(-1)[flat_idx])
        if cand_score < best_score:
            best_score = cand_score
            ry, rx = divmod(flat_idx, nw)
            bx0 = float(x0_g[0, rx])
            by0 = float(y0_g[ry, 0])
            bx1 = min(inner_x1, bx0 + actual_bw)
            by1 = min(inner_y1, by0 + actual_bh)
            best_box = [round(bx0, 5), round(by0, 5), round(bx1, 5), round(by1, 5)]

    return best_box


def _compute_tail_direction(
    balloon_box: Sequence[float],
    speaker_cx: float,
    speaker_cy: float,
    body_box: Optional[Sequence[float]] = None,
) -> str:
    """Compute the exact 8-way tail direction from ``balloon_box`` toward the speaker."""
    bx0, by0, bx1, by1 = (float(v) for v in balloon_box)
    bw = max(1e-4, bx1 - bx0)
    bcx = (bx0 + bx1) * 0.5
    bcy = (by0 + by1) * 0.5

    # When the speaker's head overlaps a top-strip balloon in the balloon-free scout,
    # Pass 2 shifts the standing figure slightly downward below the balloon; use body
    # center to disambiguate vertical direction rather than emitting a spurious horizontal tail.
    effective_cy = speaker_cy
    if (bx0 - 0.02) <= speaker_cx <= (bx1 + 0.02) and (by0 - 0.02) <= speaker_cy <= (by1 + 0.02):
        if body_box is not None and len(body_box) == 4:
            body_cy = (float(body_box[1]) + float(body_box[3])) * 0.5
            effective_cy = by1 + 0.05 if body_cy >= bcy else by0 - 0.05
        else:
            effective_cy = by1 + 0.05

    if effective_cy >= by1 - 0.015:
        if speaker_cx < bx0 + bw * 0.25:
            return "down-left"
        if speaker_cx > bx1 - bw * 0.25:
            return "down-right"
        return "down"
    if effective_cy <= by0 + 0.015:
        if speaker_cx < bx0 + bw * 0.25:
            return "up-left"
        if speaker_cx > bx1 - bw * 0.25:
            return "up-right"
        return "up"
    return "left" if speaker_cx < bcx else "right"


def _rewrite_balloon_tail_caption(
    caption: str,
    *,
    balloon: str,
    direction: str,
    speaker_visual: str,
    speaker_rel_pos: str,
) -> str:
    """Update the directional tail clause and speaker relative position cleanly."""
    text = str(caption or "").strip()
    if not text:
        return text

    existing_target = ""
    m_target = _TOWARD_TARGET_RE.search(text)
    if m_target:
        existing_target = _POS_SUFFIX_RE.sub("", m_target.group(1).strip()).strip()
    base_target = existing_target or speaker_visual
    if base_target and speaker_rel_pos:
        full_target = f"{base_target} {speaker_rel_pos}"
    else:
        full_target = base_target

    cleaned = _TAIL_CLAUSE_RE.sub("", text).rstrip()
    if cleaned.endswith("."):
        cleaned = cleaned[:-1].rstrip()

    target_suffix = f" toward {full_target}" if full_target else ""
    if balloon == "thought":
        clause = f", circle trail pointing {direction}{target_suffix}"
    elif balloon in _TAILED_BALLOONS:
        clause = f", single tail pointing {direction}{target_suffix}"
    else:
        clause = ", no tail"

    return cleaned + clause + "."


def _is_panel_boundary_item(item: Any) -> bool:
    """Return True only for panel-region headers or ink dividers, never scene props.

    MOSS layouts emit both panel containers and in-panel props with ``label == 'object'``.
    Treating a prop (e.g. a porcelain jar or teacup placed between ``character`` and
    ``text`` items) as a panel boundary blinds the scout to all other characters in
    that panel, dropping ``other_infos`` and letting balloons drift to the midline.
    """
    if not isinstance(item, dict) or str(item.get("label") or "").strip().lower() != "object":
        return False
    cap = str(item.get("caption") or "").lower()
    if "is a distinct scene region" in cap or "ink rule separating" in cap:
        return True
    if re.match(r"^\s*panel\s+\d+\s*(?:frame|region)\s*:", cap):
        return True
    return False


def _resolve_panel_character_item_indices(
    items: Sequence[Any],
    text_orig_idx: int,
    speaker_key: str,
    explicit_speaker_item_index: Optional[int],
    panel_shape: str,
    all_char_item_indices: Sequence[int],
) -> tuple[Optional[int], list[int]]:
    """Resolve ``(speaker_item_index, panel_char_item_indices)`` from ``items``."""
    valid_char_set = set(int(i) for i in all_char_item_indices)
    speaker_item_idx: Optional[int] = None
    if isinstance(explicit_speaker_item_index, int) and explicit_speaker_item_index in valid_char_set:
        speaker_item_idx = int(explicit_speaker_item_index)
    elif speaker_key:
        # Closest preceding character item matching speaker name (panel items always
        # precede their panel's text items in MOSS documents).
        for idx in range(min(text_orig_idx, len(items)) - 1, -1, -1):
            it = items[idx]
            if (
                idx in valid_char_set
                and isinstance(it, dict)
                and str(it.get("label") or "").strip().lower() == "character"
                and str(it.get("name") or "").strip().casefold() == speaker_key
            ):
                speaker_item_idx = idx
                break
        if speaker_item_idx is None:
            for idx in all_char_item_indices:
                it = items[idx] if 0 <= idx < len(items) else None
                if (
                    isinstance(it, dict)
                    and str(it.get("name") or "").strip().casefold() == speaker_key
                ):
                    speaker_item_idx = int(idx)
                    break

    if panel_shape == "unstructured":
        return speaker_item_idx, [int(i) for i in all_char_item_indices]

    # For structured panels, collect the character items in the same panel group
    # (between the preceding panel-region header and the next panel-region header
    # or ink divider, skipping in-panel prop items).
    has_panel_headers = any(_is_panel_boundary_item(it) for it in items)
    if has_panel_headers:
        start = 0
        for idx in range(min(text_orig_idx, len(items)) - 1, -1, -1):
            if _is_panel_boundary_item(items[idx]):
                start = idx + 1
                break
        end = len(items)
        for idx in range(min(text_orig_idx, len(items)), len(items)):
            if _is_panel_boundary_item(items[idx]):
                end = idx
                break
        panel_indices = [
            idx for idx in range(start, end)
            if idx in valid_char_set
        ]
    else:
        panel_indices = [int(i) for i in all_char_item_indices]

    if speaker_item_idx is not None and speaker_item_idx not in panel_indices:
        panel_indices.append(speaker_item_idx)
    if not panel_indices:
        panel_indices = [int(i) for i in all_char_item_indices]
    return speaker_item_idx, panel_indices


def _resolve_panel_object_channel_indices(
    items: Sequence[Any],
    text_orig_idx: int,
    panel_shape: str,
    obj_item_indices: Sequence[int],
) -> list[int]:
    """Return object channel indices belonging to the same panel group as ``text_orig_idx``."""
    if not obj_item_indices:
        return []
    if panel_shape == "unstructured":
        return list(range(len(obj_item_indices)))
    has_panel_headers = any(_is_panel_boundary_item(it) for it in items)
    if not has_panel_headers:
        return list(range(len(obj_item_indices)))
    start = 0
    for idx in range(min(text_orig_idx, len(items)) - 1, -1, -1):
        if _is_panel_boundary_item(items[idx]):
            start = idx + 1
            break
    end = len(items)
    for idx in range(min(text_orig_idx, len(items)), len(items)):
        if _is_panel_boundary_item(items[idx]):
            end = idx
            break
    matched = [
        ch_idx for ch_idx, item_idx in enumerate(obj_item_indices)
        if start <= int(item_idx) < end
    ]
    return matched


def plan_balloons_from_silhouettes(
    layout: dict,
    dialogue_meta: Sequence[dict],
    weights_chw: Optional[torch.Tensor],
    char_names: Sequence[str],
    *,
    occ_weights_mhw: Optional[torch.Tensor] = None,
    occ_item_indices: Optional[Sequence[int]] = None,
    obj_weights_khw: Optional[torch.Tensor] = None,
    obj_item_indices: Optional[Sequence[int]] = None,
) -> tuple[dict, dict[int, int], list[dict]]:
    """Place balloons and rewrite tails from 1-step attention silhouettes.

    Returns ``(pass2_layout, orig_text_source_indices, debug_summary)`` where:
      - ``pass2_layout`` has all non-text items first (identical causal prefix
        to ``build_scout_layout``) followed by the updated ``label == 'text'``
        items at the end.
      - ``orig_text_source_indices`` maps each Pass-2 text item index back to
        its original index in ``layout['items']`` so ``soya_text_positions``
        stays aligned with downstream manga text rendering.
    """
    out = copy.deepcopy(layout)
    items = out.get("items") if isinstance(out.get("items"), list) else []
    size = out.get("image_size") if isinstance(out.get("image_size"), dict) else {}
    try:
        img_w = max(16.0, float(size.get("width") or 1024))
        img_h = max(16.0, float(size.get("height") or 1024))
    except (TypeError, ValueError):
        img_w, img_h = 1024.0, 1024.0

    has_obj_weights = (
        obj_weights_khw is not None
        and torch.is_tensor(obj_weights_khw)
        and obj_weights_khw.ndim == 3
        and obj_weights_khw.shape[0] > 0
        and obj_weights_khw.shape[1] > 0
        and obj_weights_khw.shape[2] > 0
    )
    obj_weights_all_np = (
        obj_weights_khw.detach().to(device="cpu", dtype=torch.float32).numpy()
        if has_obj_weights else None
    )
    obj_indices_list = [int(v) for v in (obj_item_indices or ())] if has_obj_weights else []

    if weights_chw is not None and torch.is_tensor(weights_chw) and weights_chw.ndim == 3 and weights_chw.shape[1] > 0 and weights_chw.shape[2] > 0:
        weights_np = weights_chw.detach().to(device="cpu", dtype=torch.float32).numpy()
    elif obj_weights_all_np is not None:
        weights_np = np.zeros((0, obj_weights_all_np.shape[1], obj_weights_all_np.shape[2]), dtype=np.float32)
    else:
        lat_h = max(8, int(round(img_h / 16.0)))
        lat_w = max(8, int(round(img_w / 16.0)))
        weights_np = np.zeros((0, lat_h, lat_w), dtype=np.float32)

    use_occurrences = (
        occ_weights_mhw is not None
        and torch.is_tensor(occ_weights_mhw)
        and occ_weights_mhw.ndim == 3
        and occ_item_indices is not None
        and len(occ_item_indices) == int(occ_weights_mhw.shape[0])
        and len(occ_item_indices) > 0
    )
    occ_weights_np = (
        occ_weights_mhw.detach().to(device="cpu", dtype=torch.float32).numpy()
        if use_occurrences else None
    )
    occ_indices_list = [int(v) for v in (occ_item_indices or ())] if use_occurrences else []
    faces_by_item = getattr(occ_weights_mhw, _SCOUT_FACES_ATTR, None)

    # Build fallback visual descriptors per character item index and per name.
    char_visuals_by_idx: dict[int, str] = {}
    char_visuals_by_name: dict[str, str] = {}
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        if str(item.get("label") or "").strip().lower() != "character":
            continue
        desc = _extract_visual_descriptor_from_caption(item.get("caption") or "")
        char_visuals_by_idx[idx] = desc
        name_key = str(item.get("name") or "").strip().casefold()
        if name_key and name_key not in char_visuals_by_name:
            char_visuals_by_name[name_key] = desc

    meta_by_item_idx: dict[int, dict] = {}
    meta_by_text_idx: dict[int, dict] = {}
    for entry in dialogue_meta or ():
        if not isinstance(entry, dict):
            continue
        if isinstance(entry.get("item_index"), int):
            meta_by_item_idx[entry["item_index"]] = entry
        if isinstance(entry.get("text_index"), int):
            meta_by_text_idx[entry["text_index"]] = entry

    non_text_items: list[dict] = []
    text_entries: list[tuple[int, int, dict]] = []
    t_idx = 0
    for orig_idx, item in enumerate(items):
        if isinstance(item, dict) and str(item.get("label") or "").strip().lower() == "text":
            text_entries.append((orig_idx, t_idx, item))
            t_idx += 1
        else:
            non_text_items.append(item)

    placed_by_panel: dict[tuple[float, float, float, float], list[list[float]]] = {}
    debug_summary: list[dict] = []
    updated_text_items: list[dict] = []
    orig_source_indices: dict[int, int] = {}

    for orig_idx, text_idx, item in text_entries:
        new_item_idx = len(non_text_items) + len(updated_text_items)
        orig_source_indices[new_item_idx] = orig_idx
        meta = meta_by_item_idx.get(orig_idx) or meta_by_text_idx.get(text_idx)
        if not isinstance(meta, dict):
            updated_text_items.append(item)
            continue

        orig_box = _centered_yxyx_to_norm_xyxy(item.get("bbox"), img_w, img_h)
        if orig_box is None:
            raw_b = meta.get("balloon_bbox")
            if isinstance(raw_b, (list, tuple)) and len(raw_b) == 4:
                orig_box = [float(v) for v in raw_b]

        raw_pbox = meta.get("panel_bbox")
        panel_bbox = (
            [float(v) for v in raw_pbox]
            if isinstance(raw_pbox, (list, tuple)) and len(raw_pbox) == 4
            else [0.0, 0.0, 1.0, 1.0]
        )
        panel_shape = str(meta.get("panel_shape") or "regular").strip().lower()
        excluded_boxes = [
            [float(v) for v in ex]
            for ex in (meta.get("excluded_boxes") or ())
            if isinstance(ex, (list, tuple)) and len(ex) == 4
        ]
        visible_names = [str(v).strip() for v in (meta.get("visible_names") or ()) if str(v).strip()]
        speaker = str(meta.get("speaker") or "").strip()
        speaker_key = speaker.casefold()
        speaker_visible = bool(meta.get("speaker_visible"))
        balloon = str(meta.get("balloon") or "oval").strip().lower()
        orig_tail = str(meta.get("tail") or "none").strip().lower()
        wants_tail = bool(speaker_key) and speaker_visible and balloon != "narration" and orig_tail != "none"
        explicit_spk_idx = meta.get("speaker_item_index") if isinstance(meta.get("speaker_item_index"), int) else None

        panel_key = (
            round(panel_bbox[0], 4), round(panel_bbox[1], 4),
            round(panel_bbox[2], 4), round(panel_bbox[3], 4),
        )
        prior_boxes = placed_by_panel.setdefault(panel_key, [])
        prev_center = (
            ((prior_boxes[-1][0] + prior_boxes[-1][2]) * 0.5,
             (prior_boxes[-1][1] + prior_boxes[-1][3]) * 0.5)
            if prior_boxes else None
        )

        # Prefer exact per-occurrence silhouettes so repeated characters across panels
        # or overlapping insets never interfere with each other.
        active_weights_np = weights_np
        active_speaker_key: Any = speaker_key
        speaker_visual = char_visuals_by_name.get(speaker_key, "")
        if use_occurrences and occ_weights_np is not None:
            spk_item_idx, panel_item_indices = _resolve_panel_character_item_indices(
                items,
                orig_idx,
                speaker_key,
                explicit_spk_idx,
                panel_shape,
                occ_indices_list,
            )
            panel_chars: dict[Any, dict[str, Any]] = _locate_panel_characters_from_occurrences(
                occ_weights_np,
                occ_indices_list,
                panel_bbox,
                excluded_boxes,
                panel_item_indices,
                speaker_item_index=spk_item_idx,
                local_y_band=(panel_shape == "unstructured"),
                faces_by_item=faces_by_item,
            )
            active_weights_np = occ_weights_np
            active_speaker_key = spk_item_idx
            if spk_item_idx is not None and spk_item_idx in char_visuals_by_idx:
                speaker_visual = char_visuals_by_idx[spk_item_idx]
        elif weights_np.shape[0] > 0:
            panel_chars = _locate_panel_characters(
                weights_np, char_names, panel_bbox, excluded_boxes, visible_names,
            )
        else:
            panel_chars = {}

        panel_obj_weights_np = None
        if obj_weights_all_np is not None:
            if obj_indices_list and len(obj_indices_list) == obj_weights_all_np.shape[0]:
                ch_indices = _resolve_panel_object_channel_indices(
                    items, orig_idx, panel_shape, obj_indices_list,
                )
                if ch_indices:
                    panel_obj_weights_np = obj_weights_all_np[ch_indices]
            else:
                panel_obj_weights_np = obj_weights_all_np

        speaker_located = active_speaker_key is not None and active_speaker_key in panel_chars
        if wants_tail and not speaker_located and orig_box is not None:
            prior_boxes.append(orig_box)
            updated_text_items.append(item)
            debug_summary.append({
                "text_index": text_idx,
                "speaker": speaker,
                "action": "kept_unlocated",
            })
            continue

        effective_wants_tail = wants_tail and speaker_located
        new_box = _choose_balloon_box(
            weights_np=active_weights_np,
            panel_bbox=panel_bbox,
            panel_shape=panel_shape,
            excluded_boxes=excluded_boxes,
            placed_boxes=prior_boxes,
            orig_box=orig_box,
            panel_chars=panel_chars,
            speaker_key=active_speaker_key if speaker_located else None,
            wants_tail=effective_wants_tail,
            prev_balloon_center=prev_center,
            balloon_text=str(item.get("text") or ""),
            balloon=balloon,
            obj_weights_np=panel_obj_weights_np,
            img_w=img_w,
            img_h=img_h,
        )
        prior_boxes.append(new_box)

        updated_item = copy.deepcopy(item)
        updated_item["bbox"] = _norm_xyxy_to_centered_yxyx(new_box, img_w, img_h)

        tail_dir = "none"
        rel_pos = ""
        if effective_wants_tail:
            spk = panel_chars[active_speaker_key]
            tail_dir = _compute_tail_direction(
                new_box,
                spk["head_cx"],
                spk["head_cy"],
                body_box=spk.get("body_box"),
            )
            rel_pos = str(spk.get("rel_pos") or "")
            updated_item["caption"] = _rewrite_balloon_tail_caption(
                updated_item.get("caption") or "",
                balloon=balloon,
                direction=tail_dir,
                speaker_visual=speaker_visual,
                speaker_rel_pos=rel_pos,
            )

        updated_text_items.append(updated_item)
        debug_summary.append({
            "text_index": text_idx,
            "orig_source_index": orig_idx,
            "speaker": speaker,
            "speaker_item_index": active_speaker_key if isinstance(active_speaker_key, int) else None,
            "orig_box": [round(v, 3) for v in orig_box] if orig_box is not None else None,
            "new_box": [round(v, 3) for v in new_box],
            "tail_dir": tail_dir,
            "rel_pos": rel_pos,
            "head": panel_chars[active_speaker_key].get("head_source", "fallback:no-occurrence") if effective_wants_tail else "",
        })

    out["items"] = non_text_items + updated_text_items
    if any(isinstance(it, dict) and it.get("bbox") is not None for it in out["items"]):
        out.setdefault("bbox_coord_space", "abs_centralized")
        out.setdefault("bbox_format", "yxyx")
    return out, orig_source_indices, debug_summary


def _build_pass2_prefix_probe_text(
    scout_layout: dict,
    orig_layout: Optional[dict] = None,
) -> str:
    """Serialize a probe layout with one text item appended to locate the exact Pass-2 BPE prefix boundary."""
    probe = copy.deepcopy(scout_layout)
    items = list(probe.get("items") or [])
    sample_text_item = None
    if isinstance(orig_layout, dict):
        for item in orig_layout.get("items") or ():
            if isinstance(item, dict) and str(item.get("label") or "").strip().lower() == "text":
                sample_text_item = copy.deepcopy(item)
                break
    if sample_text_item is None:
        sample_text_item = {"label": "text", "text": "", "caption": "", "bbox": [0, 0, 1, 1]}
    items.append(sample_text_item)
    probe["items"] = items
    if any(isinstance(it, dict) and it.get("bbox") is not None for it in items):
        probe.setdefault("bbox_coord_space", "abs_centralized")
        probe.setdefault("bbox_format", "yxyx")
    return serialize_moss_layout(probe)


def encode_moss_layout_conditioning(
    clip,
    layout: dict,
    *,
    routing: str = "attention",
    sequential_offload: bool = False,
    orig_char_item_indices: Optional[dict[int, int]] = None,
    orig_object_item_indices: Optional[dict[int, int]] = None,
    orig_source_indices: Optional[dict[int, int]] = None,
    scout_context: Optional[dict] = None,
    capture_prefix_for_layout: Optional[dict] = None,
    prefix_cache: Optional[dict] = None,
):
    """Encode ``layout`` with Qwen3.5 CLIP and attach character/object/text attention token spans."""
    from .soya_model_memory import model_phase
    from .soya_moss_attention_routing import (
        MOSS_CHAR_TOKENS_META_KEY,
        MOSS_OBJECT_TOKENS_META_KEY,
        MOSS_TEXT_TOKENS_META_KEY,
        extract_moss_character_tokens,
        extract_moss_object_tokens,
        extract_moss_text_tokens,
    )
    from .soya_moss_prefix_cache import (
        compute_common_token_prefix_len,
        encode_qwen35_tokens,
    )

    moss_text = serialize_moss_layout(layout)
    captured_cache = None
    with model_phase(clip.patcher, sequential_offload, "text encoder", auto_guard=True):
        tokens = clip.tokenize(moss_text)
        capture_len = None
        if capture_prefix_for_layout is not None and prefix_cache is None:
            probe_text = _build_pass2_prefix_probe_text(layout, capture_prefix_for_layout)
            capture_len = compute_common_token_prefix_len(clip, tokens, probe_text)
        cond, captured_cache = encode_qwen35_tokens(
            clip,
            tokens,
            capture_prefix_len=capture_len if capture_len else None,
            prefix_cache=prefix_cache,
        )
    if captured_cache is not None and isinstance(scout_context, dict):
        scout_context["prefix_cache"] = captured_cache

    if (
        isinstance(layout, dict)
        and isinstance(cond, list)
        and cond
        and isinstance(cond[0], (list, tuple))
        and len(cond[0]) >= 2
        and isinstance(cond[0][1], dict)
    ):
        token_info = (
            extract_moss_character_tokens(
                clip,
                moss_text,
                layout,
                tokens_dict=tokens,
                orig_char_item_indices=orig_char_item_indices,
            )
            if routing == "attention" else None
        )
        object_token_info = (
            extract_moss_object_tokens(
                clip,
                moss_text,
                layout,
                tokens_dict=tokens,
                orig_object_item_indices=orig_object_item_indices,
            )
            if routing == "attention" else None
        )
        text_token_info = extract_moss_text_tokens(
            clip,
            moss_text,
            layout,
            tokens_dict=tokens,
            orig_source_indices=orig_source_indices,
        )
        if token_info is not None or object_token_info is not None or text_token_info is not None or scout_context is not None:
            meta = dict(cond[0][1])
            if token_info is not None:
                meta[MOSS_CHAR_TOKENS_META_KEY] = token_info
            if object_token_info is not None:
                meta[MOSS_OBJECT_TOKENS_META_KEY] = object_token_info
            if text_token_info is not None:
                meta[MOSS_TEXT_TOKENS_META_KEY] = text_token_info
            if scout_context is not None:
                meta[MOSS_SCOUT_CONTEXT_KEY] = scout_context
            cond = [[cond[0][0], meta], *cond[1:]]
    return cond


def _scout_face_blocker(scout_positive) -> str:
    """Return why the scout must keep its early exit, or an empty string when it can track faces."""
    try:
        dialogue_meta = scout_positive[0][1][MOSS_SCOUT_CONTEXT_KEY].get("dialogue_meta") or ()
        if not any(
            isinstance(entry, dict)
            and str(entry.get("speaker") or "").strip()
            and entry.get("speaker_visible")
            and str(entry.get("balloon") or "oval").strip().lower() != "narration"
            and str(entry.get("tail") or "none").strip().lower() != "none"
            for entry in dialogue_meta
        ):
            return "no visible speaker"
        import folder_paths

        # Same places ``soya_face_tracking._detect`` loads from; it never downloads.
        roots = [os.path.join(folder_paths.models_dir, "ultralytics")]
        if "ultralytics" in folder_paths.folder_names_and_paths:
            roots += folder_paths.get_folder_paths("ultralytics")
        if not any(os.path.isfile(os.path.join(root, "bbox", "face_yolov8n.pt")) for root in roots):
            return "face_yolov8n.pt not installed"
        if importlib.util.find_spec("ultralytics") is None:
            return "ultralytics not installed"
    except Exception as exc:
        return f"check failed: {exc}"
    return ""


def _track_scout_faces(
    x0: Optional[torch.Tensor],
    latent_format: Any,
    occ_weights: torch.Tensor,
    occ_item_indices: Sequence[int],
) -> Optional[dict[int, list[list[float]]]]:
    """Map character item indices to faces detected in the Step-0 ``x0`` preview, or None on failure."""
    t0 = time.perf_counter()
    try:
        from .soya_face_tracking import _detect
        from .soya_moss_attention_routing import (
            _build_latent_previewer,
            _decode_x0_preview,
            match_faces_to_attention_weights,
        )

        preview = _decode_x0_preview(x0, _build_latent_previewer(latent_format))
        if preview is None:
            log.info("[MOSS:SCOUT:FACE] fallback: no x0 preview")
            return None
        pw, ph = float(preview.width), float(preview.height)
        boxes = [[box[0] / pw, box[1] / ph, box[2] / pw, box[3] / ph] for box in _detect(preview) or ()]
        # Occurrence channels keep one character's panels apart; Step 0 is noisy, so only
        # matches on the face itself count, not the weaker torso/head guesses.
        matched = match_faces_to_attention_weights(occ_weights, boxes)
        faces_by_item: dict[int, list[list[float]]] = {}
        for occ_i, box, reason in matched:
            if reason == "face":
                faces_by_item.setdefault(int(occ_item_indices[occ_i]), []).append(box)
        log.info(
            "[MOSS:SCOUT:FACE] detected=%d matched=%s (%.1fms)",
            len(boxes),
            [f"item {occ_item_indices[occ_i]}({reason})" for occ_i, _, reason in matched],
            (time.perf_counter() - t0) * 1000.0,
        )
        return faces_by_item
    except Exception as exc:
        log.warning("[MOSS:SCOUT:FACE] fallback after error: %s", exc)
        return None


def run_attention_scout(
    *,
    model,
    scout_positive,
    negative,
    latent_image: dict,
    seed: int,
    steps: int,
    scheduler: str,
    scout_token_info: Optional[dict],
    scout_object_token_info: Optional[dict] = None,
    sequential_offload: bool = False,
    auto_guard: bool = True,
) -> dict[str, Any]:
    """Run a single conditional-only early-exit Step-0 forward pass to probe silhouettes.

    Skips uncond CFG (cfg=1.0), skips VAE decode, keeps router face tracking off, keeps
    SnapRef/Spatial LoRA in Step-0 warmup, records per-occurrence character and
    standalone-object silhouettes, and bypasses DiT layers after
    ``SCOUT_STOP_LAYER`` while keeping ComfyUI's prefetch/malloc scopes balanced.
    With a visible speaker and a local face detector it runs every layer instead, so
    the Step-0 ``x0`` can show where the heads are.
    """
    if (scout_token_info is None and scout_object_token_info is None) or model is None:
        return {}

    import comfy.sample
    from .soya_model_memory import model_phase
    from .soya_moss_attention_routing import patch_moss_attention_router

    t0 = time.perf_counter()
    scout_sink: dict[str, Any] = {}
    base_scout_model = model.clone()
    try:
        from .soya_snapref_moss import (
            PREPARE_WRAPPER_KEY,
            PREPARE_WRAPPER_TYPE,
            WRAPPER_KEY,
            WRAPPER_TYPE,
        )

        base_scout_model.remove_wrappers_with_key(PREPARE_WRAPPER_TYPE, PREPARE_WRAPPER_KEY)
        base_scout_model.remove_wrappers_with_key(WRAPPER_TYPE, WRAPPER_KEY)
    except ImportError:
        pass
    try:
        import comfy.patcher_extension
        from .soya_nag import _MOSS_PREPARE_KEY, _MOSS_WRAPPER_KEY

        base_scout_model.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.PREPARE_SAMPLING, _MOSS_PREPARE_KEY)
        base_scout_model.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, _MOSS_WRAPPER_KEY)
    except ImportError:
        pass
    scout_model = patch_moss_attention_router(
        base_scout_model,
        scout_token_info,
        object_token_info=scout_object_token_info,
        text_token_info=None,
        steps=max(2, int(steps or 5)),
        cached_masks=None,
        source_model=None,
        mask_sink=scout_sink,
        face_tracking=False,
        probe_layers=SCOUT_PROBE_LAYERS,
        record_occurrences=True,
    )

    def _noop_block(args, extra):
        return {"img": args["img"]}

    num_layers = 42
    try:
        dm = scout_model.get_model_object("diffusion_model")
        layers = getattr(dm, "layers", None)
        if layers is not None:
            num_layers = len(layers)
    except Exception:
        pass
    # Face tracking needs a real x0, which only the full depth predicts. The probes stay in
    # ``SCOUT_PROBE_LAYERS``, so the silhouettes are the same either way.
    face_blocker = _scout_face_blocker(scout_positive)
    if face_blocker:
        log.info("[MOSS:SCOUT:FACE] fallback: %s", face_blocker)
    last_layer = SCOUT_STOP_LAYER if face_blocker else num_layers - 1
    for blk_idx in range(last_layer + 1, num_layers):
        scout_model.set_model_patch_replace(_noop_block, "dit", "single_block", blk_idx)

    x0_sink: dict[str, torch.Tensor] = {}

    def _keep_x0(step, x0, x, total_steps):
        x0_sink["x0"] = x0

    samples = latent_image["samples"]
    batch_inds = latent_image.get("batch_index")
    noise = comfy.sample.prepare_noise(samples, int(seed), batch_inds)

    with model_phase(
        scout_model,
        sequential_offload,
        "DiT (balloon scout)",
        release_after=sequential_offload,
        auto_guard=auto_guard,
    ):
        comfy.sample.sample(
            scout_model,
            noise,
            steps=max(1, int(steps or 5)),
            cfg=1.0,
            sampler_name="euler",
            scheduler=scheduler,
            positive=scout_positive,
            negative=negative,
            latent_image=samples,
            denoise=1.0,
            last_step=1,
            callback=None if face_blocker else _keep_x0,
            disable_pbar=True,
            seed=int(seed),
        )

    exported = scout_sink.get("exported") if isinstance(scout_sink.get("exported"), dict) else {}
    weights = exported.get("weights_chw")
    occ_weights = exported.get("occ_weights_mhw")
    obj_weights = exported.get("obj_weights_khw")
    char_names = list(exported.get("char_names") or [])
    occ_item_indices = list(exported.get("occ_item_indices") or [])
    obj_names = list(exported.get("obj_names") or [])
    obj_item_indices = list(exported.get("obj_item_indices") or [])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    log.info(
        "[MOSS:SCOUT] 1-step early-exit (layers 0..%d/%d) finished in %.1fms: chars=%s occ_items=%s objs=%s weights=%s",
        last_layer,
        num_layers - 1,
        elapsed_ms,
        char_names,
        occ_item_indices,
        obj_names,
        tuple(occ_weights.shape) if torch.is_tensor(occ_weights) else (tuple(weights.shape) if torch.is_tensor(weights) else None),
    )
    if not face_blocker and torch.is_tensor(occ_weights):
        latent_format = getattr(getattr(model, "model", None), "latent_format", None)
        setattr(occ_weights, _SCOUT_FACES_ATTR, _track_scout_faces(
            x0_sink.pop("x0", None), latent_format, occ_weights, occ_item_indices,
        ))
    return {
        "weights_chw": weights,
        "char_names": char_names,
        "occ_weights_mhw": occ_weights,
        "occ_item_indices": occ_item_indices,
        "obj_weights_khw": obj_weights,
        "obj_names": obj_names,
        "obj_item_indices": obj_item_indices,
    }
