"""1-Step early-exit attention scout for MOSS speech-balloon placement and tail routing.

In attention-routed MOSS generation character bboxes are stripped before
sampling, so pre-generation balloon boxes and tail directions are guesses that
frequently collide with heads or straddle two characters (causing double or
wrong-speaker tails).

This module solves the problem natively without touching pixels, without VAE
decoding/re-encoding, and without attention biases:
  1. Run a single conditional-only (cfg=1.0) forward pass on Step 0 using a
     balloon-free prefix prompt, skipping the final DiT layers after the probe
     window to read live per-character i2t attention silhouettes in ~0.5-0.7s.
  2. Use the real character silhouettes to place each speech balloon in a clean,
     non-colliding region of its panel near the actual speaker and compute the
     exact geometric tail direction and relative speaker position.
  3. Append all ``label == "text"`` items at the END of ``moss.items`` (keeping
     Qwen3.5-9B's causal prefix embeddings for summary/panels/characters
     bit-for-bit identical to the scout), encode once, and run normal MOSS
     sampling from scratch with the same seed.
"""
from __future__ import annotations

import copy
import json
import logging
import math
import re
import time
from typing import Any, Optional, Sequence

import numpy as np
import torch

log = logging.getLogger("soya_moss_balloon_scout")

MOSS_SCOUT_CONTEXT_KEY = "soya_moss_balloon_scout_ctx"
MOSS_SCOUT_POSITIVE_ATTACHMENT = "soya_moss_scout_positive"

# Stop DiT computation right after the last scout probe layer (out of 42 layers).
# Layers {14, 18, 22, 26, 30} produce clean per-character silhouettes while
# skipping blocks 31..41 (~26% of DiT compute).
SCOUT_PROBE_LAYERS = frozenset({14, 18, 22, 26, 30})
SCOUT_STOP_LAYER = max(SCOUT_PROBE_LAYERS)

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

_TAILED_BALLOONS = frozenset({"oval", "shout", "whisper", "wavy", "jagged", "rough"})

_HAIR_COLORS = (
    "white hair", "silver hair", "blonde hair", "gold hair", "golden hair",
    "pink hair", "red hair", "crimson hair", "blue hair", "green hair",
    "purple hair", "violet hair", "brown hair", "grey hair", "gray hair",
    "black hair", "orange hair",
)


def serialize_moss_layout(layout: dict) -> str:
    return json.dumps(layout, ensure_ascii=False, separators=(",", ":"))


def should_run_balloon_scout(payload: Any) -> bool:
    """Return True when the MOSS request should use 1-step attention balloon scouting."""
    if not isinstance(payload, dict):
        return False
    from .soya_moss_attention_routing import resolve_character_routing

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
    has_text = False
    for item in items:
        if not isinstance(item, dict):
            continue
        lbl = str(item.get("label") or "").strip().lower()
        if lbl == "character" and str(item.get("name") or "").strip():
            has_char = True
        elif lbl == "text" and str(item.get("text") or "").strip():
            has_text = True
        if has_char and has_text:
            return True
    return False


def build_scout_layout(layout: dict) -> dict:
    """Return a copy of ``layout`` with all ``label == 'text'`` items removed.

    Non-text items stay in their exact original order so the serialized scout
    prompt forms an exact causal prefix of the Pass-2 prompt when text items
    are appended at the end.
    """
    out = copy.deepcopy(layout)
    items = out.get("items") if isinstance(out.get("items"), list) else []
    out["items"] = [
        item for item in items
        if not (isinstance(item, dict) and str(item.get("label") or "").strip().lower() == "text")
    ]
    return out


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


def _locate_panel_characters(
    weights_np: np.ndarray,
    char_names: Sequence[str],
    panel_bbox: Sequence[float],
    excluded_boxes: Sequence[Sequence[float]],
    visible_names: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Locate head anchor, head bbox, and silhouette stats per character in a panel."""
    num_chars, H, W = weights_np.shape
    px0, py0, px1, py1 = (float(v) for v in panel_bbox)
    gy_n = (np.arange(H, dtype=np.float32) + 0.5)[:, None] / float(H)
    gx_n = (np.arange(W, dtype=np.float32) + 0.5)[None, :] / float(W)
    valid = (gx_n >= px0) & (gx_n <= px1) & (gy_n >= py0) & (gy_n <= py1)
    for box in excluded_boxes or ():
        if len(box) == 4:
            ex0, ey0, ex1, ey1 = (float(v) for v in box)
            valid &= ~((gx_n >= ex0) & (gx_n <= ex1) & (gy_n >= ey0) & (gy_n <= ey1))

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
        peak = float(ch_map.max())
        if peak < 0.14:
            continue
        thresh = max(0.22, peak * 0.48)
        ys, xs = np.nonzero(ch_map >= thresh)
        if len(ys) < 2:
            ys, xs = np.nonzero(ch_map >= peak * 0.35)
        if len(ys) == 0:
            continue

        # Top 28% of the character's silhouette corresponds reliably to head/face.
        y_cut = float(np.percentile(ys, 28))
        head_sel = ys <= max(y_cut, float(ys.min()) + 1.0)
        hx_pts = xs[head_sel]
        hy_pts = ys[head_sel]
        h_vals = ch_map[hy_pts, hx_pts]
        # Intensity-weighted centroid locks onto the true head peak instead of faint side halos.
        h_weights = np.maximum(1e-4, h_vals ** 2)
        head_cx = float((hx_pts * h_weights).sum() / h_weights.sum() + 0.5) / float(W)
        head_cy = float((hy_pts * h_weights).sum() / h_weights.sum() + 0.5) / float(H)
        # Core head bounds using top-intensity pixels (>= 65% of head peak).
        h_core = h_vals >= max(thresh, float(h_vals.max()) * 0.65)
        cx_pts = hx_pts[h_core] if int(h_core.sum()) >= 2 else hx_pts
        cy_pts = hy_pts[h_core] if int(h_core.sum()) >= 2 else hy_pts
        hx0 = max(px0, (float(np.percentile(cx_pts, 8)) - 0.5) / float(W))
        hx1 = min(px1, (float(np.percentile(cx_pts, 92)) + 1.5) / float(W))
        hy0 = max(py0, (float(cy_pts.min()) - 0.5) / float(H))
        hy1 = min(py1, (float(cy_pts.max()) + 1.5) / float(H))
        hh = max(0.03, hy1 - hy0)
        hy0_crown = max(py0, hy0 - hh * 0.25)

        located[key] = {
            "channel": c_idx,
            "head_cx": head_cx,
            "head_cy": head_cy,
            "head_box": [hx0, hy0_crown, hx1, hy1],
            "body_box": [
                float(xs.min()) / float(W),
                float(ys.min()) / float(H),
                float(xs.max() + 1) / float(W),
                float(ys.max() + 1) / float(H),
            ],
            "mass": float(ch_map[ch_map >= thresh].sum()),
        }

    # Assign panel-local relative horizontal position descriptors from real scout order.
    if len(located) >= 2:
        ordered = sorted(located.items(), key=lambda kv: kv[1]["head_cx"])
        pw = max(1e-4, px1 - px0)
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
            # Stacked vertically inside the panel.
            ordered_y = sorted(located.items(), key=lambda kv: kv[1]["head_cy"])
            ordered_y[0][1]["rel_pos"] = "at the top"
            ordered_y[-1][1]["rel_pos"] = "at the bottom"
            for _, info in ordered_y[1:-1]:
                info["rel_pos"] = "in the center"
    else:
        for info in located.values():
            info["rel_pos"] = ""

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


def _choose_balloon_box(
    *,
    weights_np: np.ndarray,
    panel_bbox: Sequence[float],
    excluded_boxes: Sequence[Sequence[float]],
    placed_boxes: Sequence[Sequence[float]],
    orig_box: Sequence[float],
    panel_chars: dict[str, dict[str, Any]],
    speaker_key: str,
    wants_tail: bool,
    prev_balloon_center: Optional[tuple[float, float]],
) -> list[float]:
    """Find the lowest-cost non-colliding balloon bbox inside ``panel_bbox``."""
    _, H, W = weights_np.shape
    px0, py0, px1, py1 = (float(v) for v in panel_bbox)
    pw = max(0.05, px1 - px0)
    ph = max(0.05, py1 - py0)

    orig_bw = max(0.06, float(orig_box[2]) - float(orig_box[0]))
    orig_bh = max(0.04, float(orig_box[3]) - float(orig_box[1]))
    orig_cx = (float(orig_box[0]) + float(orig_box[2])) * 0.5
    orig_cy = (float(orig_box[1]) + float(orig_box[3])) * 0.5

    pad_x = min(0.02, max(0.010, pw * 0.018))
    pad_y = min(0.02, max(0.010, ph * 0.018))
    inner_x0 = px0 + pad_x
    inner_x1 = px1 - pad_x
    inner_y0 = py0 + pad_y
    inner_y1 = py1 - pad_y
    max_bw = max(0.06, inner_x1 - inner_x0)
    max_bh = max(0.04, inner_y1 - inner_y0)

    # Build silhouette & face penalty field on the latent grid (H, W).
    # In a balloon-free scout, standing characters naturally reach near the top edge
    # of the panel; MOSS shifts them smoothly down by ~3-5% when a balloon is placed
    # in the top headroom band. Penalize covering character bodies/faces strongly,
    # while keeping the upper headroom strip lightly weighted so balloons never drop
    # onto a character's chest or stomach just to dodge a high hair crown.
    occ_all = np.clip(weights_np.sum(axis=0), 0.0, 1.0).astype(np.float32)
    gy_norm = ((np.arange(H, dtype=np.float32) + 0.5) / float(H))[:, None]
    headroom_cut = py0 + ph * 0.24
    # Smooth ramp: 0.25x occupancy weight at very top edge -> 1.0x below headroom strip.
    headroom_scale = np.clip(0.25 + 0.75 * ((gy_norm - py0) / max(1e-4, headroom_cut - py0)), 0.25, 1.0).astype(np.float32)
    pen_field = occ_all * headroom_scale

    spk_info = panel_chars.get(speaker_key) if (wants_tail and speaker_key) else None
    other_infos = [
        info for key, info in panel_chars.items()
        if (not spk_info) or (key != speaker_key)
    ]

    # Extra penalty for overlapping non-speakers' bodies/heads so balloons stay over their own speaker.
    if spk_info is not None:
        spk_ch = int(spk_info["channel"])
        other_occ = np.clip(occ_all - weights_np[spk_ch], 0.0, 1.0)
        pen_field += other_occ * 1.4

    for key, info in panel_chars.items():
        hx0, hy0, hx1, hy1 = info["head_box"]
        ix0 = max(0, min(W - 1, int(math.floor(hx0 * W))))
        ix1 = max(ix0 + 1, min(W, int(math.ceil(hx1 * W))))
        # Mild crown penalty nudges the balloon sideways into adjacent open sky pockets
        # without pushing balloons down onto the torso.
        iy0_crown = max(0, min(H - 1, int(math.floor(hy0 * H))))
        iy1_all = max(iy0_crown + 1, min(H, int(math.ceil(hy1 * H))))
        pen_field[iy0_crown:iy1_all, ix0:ix1] += 0.35 if (spk_info is not None and key == speaker_key) else 1.2
        # Stronger protection on the lower face core (eyes/mouth).
        face_y0 = max(hy0, hy0 + (hy1 - hy0) * 0.35)
        iy0 = max(0, min(H - 1, int(math.floor(face_y0 * H))))
        iy1 = max(iy0 + 1, min(H, int(math.ceil(hy1 * H))))
        face_w = 1.4 if (spk_info is not None and key == speaker_key) else 1.8
        pen_field[iy0:iy1, ix0:ix1] += face_w

    # Hard block mask for excluded inset panels and already-placed balloons.
    blocked = np.zeros((H, W), dtype=np.float32)
    for box in list(excluded_boxes or ()) + list(placed_boxes or ()):
        if len(box) != 4:
            continue
        bx0, by0, bx1, by1 = (float(v) for v in box)
        # Small spacing buffer between adjacent balloons / insets.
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

    # Try original balloon size plus a slightly tighter 2-line wrap when wide in multi-char shots.
    size_candidates: list[tuple[float, float, float]] = [
        (min(orig_bw, max_bw), min(orig_bh, max_bh), 0.0),
    ]
    if len(panel_chars) >= 2 and orig_bw > pw * 0.34:
        narrow_bw = min(max_bw, max(pw * 0.28, orig_bw * 0.84))
        narrow_bh = min(max_bh, max(orig_bh * 0.92, min(ph * 0.28, orig_bh * 1.02)))
        if narrow_bw < orig_bw - 0.015:
            size_candidates.append((narrow_bw, narrow_bh, 0.05))

    best_score = float("inf")
    best_box = list(orig_box)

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

        # Heavy overlap weight + hard rejection of excluded/already-placed collisions.
        cost = pen_grid * 3.8 + np.where(blk_grid > 0.001, 50.0 + blk_grid * 100.0, 0.0) + size_bias

        if spk_info is not None:
            scx = float(spk_info["head_cx"])
            scy = float(spk_info["head_cy"])
            # Nearest point on each candidate balloon rectangle to the speaker's head.
            nx = np.clip(scx, x0_g, x1_g)
            ny = np.clip(scy, y0_g, y1_g)
            d_spk = np.hypot(scx - nx, scy - ny)

            # Sweet spot: close enough for a clean short tail.
            cost = cost + np.maximum(0.0, d_spk - 0.10) * 4.5 + np.maximum(0.0, d_spk - 0.22) * 6.0

            # Strongly discourage placing a balloon BELOW the speaker's face over a body/torso.
            below_head = y0_g > (scy + 0.02)
            cost = cost + np.where(below_head & (occ_grid > 0.20), 4.5 + occ_grid * 4.0, 0.0)
            cost = cost + np.where(below_head, 1.4, 0.0)

            # Avoid ambiguity & double tails: stay closer to speaker than to non-speakers,
            # and avoid straddling a non-speaker's head or routing through a bystander.
            if other_infos:
                min_d_other = np.full_like(d_spk, 10.0)
                for oi in other_infos:
                    ox = float(oi["head_cx"])
                    oy = float(oi["head_cy"])
                    onx = np.clip(ox, x0_g, x1_g)
                    ony = np.clip(oy, y0_g, y1_g)
                    d_o = np.hypot(ox - onx, oy - ony)
                    min_d_other = np.minimum(min_d_other, d_o)

                    # Straddling penalty: balloon horizontally covers a nearby non-speaker head.
                    over_other_x = (x0_g <= ox) & (ox <= x1_g) & (d_o < 0.18)
                    cost = cost + np.where(over_other_x, 2.4, 0.0)

                    # Corridor blocker penalty: non-speaker head sits along tail segment.
                    d_seg = _point_to_segment_dist_grid(ox, oy, nx, ny, scx, scy)
                    if math.hypot(ox - scx, oy - scy) > 0.09:
                        cost = cost + np.maximum(0.0, 0.085 - d_seg) * 22.0

                cost = cost + np.maximum(0.0, (d_spk + 0.065) - min_d_other) * 5.5

            # Prefer the upper manga speech-balloon zone of the panel.
            rel_y = np.clip((y0_g - py0) / ph, 0.0, 1.0)
            cost = cost + rel_y * 2.2
        else:
            # Narration / offscreen / unlocated speaker: avoid characters, stay near original spot.
            cost = cost + np.hypot(cx_g - orig_cx, cy_g - orig_cy) * 1.4

        # Preserve top-to-bottom / left-to-right reading order for multi-balloon panels.
        if prev_balloon_center is not None:
            prev_cx, prev_cy = prev_balloon_center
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

    # When the speaker's head overlaps the top-strip balloon in the balloon-free scout,
    # Pass 2 shifts the standing figure slightly downward below the balloon; use body center
    # to disambiguate vertical direction rather than returning a spurious horizontal 'left'/'right'.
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
    ends_period = cleaned.endswith(".")
    if ends_period:
        cleaned = cleaned[:-1].rstrip()

    target_suffix = f" toward {full_target}" if full_target else ""
    if balloon == "thought":
        clause = f", circle trail pointing {direction}{target_suffix}"
    elif balloon in _TAILED_BALLOONS:
        clause = f", single tail pointing {direction}{target_suffix}"
    else:
        clause = ", no tail"

    return cleaned + clause + "."


def plan_balloons_from_silhouettes(
    layout: dict,
    dialogue_meta: Sequence[dict],
    weights_chw: torch.Tensor,
    char_names: Sequence[str],
) -> tuple[dict, dict[int, int], list[dict]]:
    """Place balloons and rewrite tails from 1-step attention silhouettes.

    Returns ``(pass2_layout, orig_text_source_indices, debug_summary)`` where:
      - ``pass2_layout`` has all non-text items first (identical causal prefix
        to ``build_scout_layout``) followed by the updated ``label == 'text'``
        items at the end.
      - ``orig_text_source_indices`` maps each Pass-2 text item back to its
        original index in ``layout['items']`` so ``soya_text_positions`` stays
        aligned with downstream manga text rendering.
    """
    out = copy.deepcopy(layout)
    items = out.get("items") if isinstance(out.get("items"), list) else []
    size = out.get("image_size") if isinstance(out.get("image_size"), dict) else {}
    try:
        img_w = max(16.0, float(size.get("width") or 1024))
        img_h = max(16.0, float(size.get("height") or 1024))
    except (TypeError, ValueError):
        img_w, img_h = 1024.0, 1024.0

    weights_np = weights_chw.detach().to(device="cpu", dtype=torch.float32).numpy()

    # Build fallback visual descriptors for each character from their character caption.
    char_visuals: dict[str, str] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        if str(item.get("label") or "").strip().lower() != "character":
            continue
        name_key = str(item.get("name") or "").strip().casefold()
        if name_key and name_key not in char_visuals:
            char_visuals[name_key] = _extract_visual_descriptor_from_caption(item.get("caption") or "")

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
    panel_chars_cache: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}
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
        if orig_box is None:
            updated_text_items.append(item)
            continue

        raw_pbox = meta.get("panel_bbox")
        panel_bbox = (
            [float(v) for v in raw_pbox]
            if isinstance(raw_pbox, (list, tuple)) and len(raw_pbox) == 4
            else [0.0, 0.0, 1.0, 1.0]
        )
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

        panel_key = (
            round(panel_bbox[0], 4), round(panel_bbox[1], 4),
            round(panel_bbox[2], 4), round(panel_bbox[3], 4),
        )
        cache_key = (panel_key, tuple(n.casefold() for n in visible_names))
        if cache_key not in panel_chars_cache:
            panel_chars_cache[cache_key] = _locate_panel_characters(
                weights_np, char_names, panel_bbox, excluded_boxes, visible_names,
            )
        panel_chars = panel_chars_cache[cache_key]
        prior_boxes = placed_by_panel.setdefault(panel_key, [])
        prev_center = (
            ((prior_boxes[-1][0] + prior_boxes[-1][2]) * 0.5,
             (prior_boxes[-1][1] + prior_boxes[-1][3]) * 0.5)
            if prior_boxes else None
        )

        # If we wanted a tail but couldn't locate the speaker in this panel's silhouettes,
        # keep the original box/caption untouched rather than guessing.
        if wants_tail and speaker_key not in panel_chars:
            prior_boxes.append(orig_box)
            updated_text_items.append(item)
            debug_summary.append({
                "text_index": text_idx,
                "speaker": speaker,
                "action": "kept_unlocated",
            })
            continue

        new_box = _choose_balloon_box(
            weights_np=weights_np,
            panel_bbox=panel_bbox,
            excluded_boxes=excluded_boxes,
            placed_boxes=prior_boxes,
            orig_box=orig_box,
            panel_chars=panel_chars,
            speaker_key=speaker_key,
            wants_tail=wants_tail,
            prev_balloon_center=prev_center,
        )
        prior_boxes.append(new_box)

        updated_item = copy.deepcopy(item)
        updated_item["bbox"] = _norm_xyxy_to_centered_yxyx(new_box, img_w, img_h)

        tail_dir = "none"
        rel_pos = ""
        if wants_tail and speaker_key in panel_chars:
            spk = panel_chars[speaker_key]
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
                speaker_visual=char_visuals.get(speaker_key, ""),
                speaker_rel_pos=rel_pos,
            )

        updated_text_items.append(updated_item)
        debug_summary.append({
            "text_index": text_idx,
            "orig_source_index": orig_idx,
            "speaker": speaker,
            "orig_box": [round(v, 3) for v in orig_box],
            "new_box": [round(v, 3) for v in new_box],
            "tail_dir": tail_dir,
            "rel_pos": rel_pos,
        })

    out["items"] = non_text_items + updated_text_items
    return out, orig_source_indices, debug_summary


def encode_moss_layout_conditioning(
    clip,
    layout: dict,
    *,
    routing: str = "attention",
    sequential_offload: bool = False,
    orig_source_indices: Optional[dict[int, int]] = None,
    scout_context: Optional[dict] = None,
):
    """Encode ``layout`` with Qwen3.5 CLIP and attach character/text attention token spans."""
    from .soya_model_memory import model_phase
    from .soya_moss_attention_routing import (
        MOSS_CHAR_TOKENS_META_KEY,
        MOSS_TEXT_TOKENS_META_KEY,
        extract_moss_character_tokens,
        extract_moss_text_tokens,
    )

    moss_text = serialize_moss_layout(layout)
    with model_phase(clip.patcher, sequential_offload, "text encoder", auto_guard=True):
        tokens = clip.tokenize(moss_text)
        cond = clip.encode_from_tokens_scheduled(tokens)

    if (
        isinstance(layout, dict)
        and isinstance(cond, list)
        and cond
        and isinstance(cond[0], (list, tuple))
        and len(cond[0]) >= 2
        and isinstance(cond[0][1], dict)
    ):
        token_info = (
            extract_moss_character_tokens(clip, moss_text, layout, tokens_dict=tokens)
            if routing == "attention" else None
        )
        text_token_info = extract_moss_text_tokens(
            clip,
            moss_text,
            layout,
            tokens_dict=tokens,
            orig_source_indices=orig_source_indices,
        )
        if token_info is not None or text_token_info is not None or scout_context is not None:
            meta = dict(cond[0][1])
            if token_info is not None:
                meta[MOSS_CHAR_TOKENS_META_KEY] = token_info
            if text_token_info is not None:
                meta[MOSS_TEXT_TOKENS_META_KEY] = text_token_info
            if scout_context is not None:
                meta[MOSS_SCOUT_CONTEXT_KEY] = scout_context
            cond = [[cond[0][0], meta], *cond[1:]]
    return cond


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
    sequential_offload: bool = False,
    auto_guard: bool = True,
) -> tuple[Optional[torch.Tensor], list[str]]:
    """Run a single conditional-only early-exit Step-0 forward pass to probe silhouettes.

    Skips uncond CFG (cfg=1.0), skips VAE decode, skips face tracking, keeps
    SnapRef/Spatial LoRA in Step-0 warmup, and bypasses DiT layers after
    ``SCOUT_STOP_LAYER`` while keeping ComfyUI's prefetch/malloc scopes balanced.
    """
    if scout_token_info is None or model is None:
        return None, []

    import comfy.sample
    from .soya_model_memory import model_phase
    from .soya_moss_attention_routing import patch_moss_attention_router

    t0 = time.perf_counter()
    scout_sink: dict[str, Any] = {}
    # Pass steps=max(2, steps) so switch_step >= 1 keeps SnapRef & Spatial LoRA
    # inactive on Step 0, matching Pass 2's Step-0 layout identically.
    scout_model = patch_moss_attention_router(
        model.clone(),
        scout_token_info,
        text_token_info=None,
        steps=max(2, int(steps or 5)),
        cached_masks=None,
        source_model=None,
        mask_sink=scout_sink,
        face_tracking=False,
        probe_layers=SCOUT_PROBE_LAYERS,
    )

    # Skip late DiT blocks after SCOUT_STOP_LAYER without raising inside the layer loop.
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
    for blk_idx in range(SCOUT_STOP_LAYER + 1, num_layers):
        scout_model.set_model_patch_replace(_noop_block, "dit", "single_block", blk_idx)

    samples = latent_image["samples"]
    batch_inds = latent_image.get("batch_index")
    noise = comfy.sample.prepare_noise(samples, int(seed), batch_inds)

    # Run exactly Step 0 (last_step=1) with euler + cfg=1.0 (single cond-only forward pass).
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
            disable_pbar=True,
            seed=int(seed),
        )

    exported = scout_sink.get("exported")
    weights = exported.get("weights_chw") if isinstance(exported, dict) else None
    char_names = list(exported.get("char_names") or []) if isinstance(exported, dict) else []
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    log.info(
        "[MOSS:SCOUT] 1-step early-exit (layers 0..%d/%d) finished in %.1fms: chars=%s weights=%s",
        SCOUT_STOP_LAYER,
        num_layers - 1,
        elapsed_ms,
        char_names,
        tuple(weights.shape) if torch.is_tensor(weights) else None,
    )
    return weights, char_names
