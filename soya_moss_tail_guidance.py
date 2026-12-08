"""1-Pass silhouette-guided speech-balloon tail correction for MOSS-Image.

Uses live silhouette masks, face detections, and text-token attention boxes from
``MossAttentionRouter`` during intermediate sampling steps to:
  1) Surgically erase wrong-speaker, double, and offscreen speech-balloon tails
     in a padded local pixel ROI decoded from intermediate ``denoised`` (``x0``),
     while protecting character skin, eyes, and dark hair.
  2) Sketch a tapered, ink-outlined curved tail opening the balloon contour
     toward the actual speaker when no valid tail is already present in the
     speaker corridor (and no non-speaker face physically blocks the path).
  3) Blend ONLY the changed latent cells back into ``denoised`` while keeping
     the final sampling step(s) 100% untouched so MOSS natively inks the tail
     in its own hand-drawn manga brushwork.
"""
from __future__ import annotations

import logging
import math
import time
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

try:
    import cv2
    _HAS_CV2 = True
except Exception:
    _HAS_CV2 = False

log = logging.getLogger("soya_moss_tail_guidance")


def guidance_steps_for_schedule(total_steps: int) -> frozenset[int]:
    """Select up to 3 intermediate denoising steps, ALWAYS keeping the final step untouched."""
    steps = max(1, int(total_steps or 1))
    if steps < 4:
        return frozenset()
    if steps == 4:
        return frozenset({1, 2})
    if steps == 5:
        return frozenset({1, 2, 3})
    last = steps - 2
    first = max(1, int(round(steps * 0.45)))
    mid = max(first + 1, (first + last) // 2)
    return frozenset({s for s in (first, mid, last) if 1 <= s <= steps - 2})


def _unwrap_vae(vae):
    cur = vae
    seen = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if hasattr(cur, "first_stage_model"):
            return cur
        cur = getattr(cur, "component", None)
    return None


def _point_in_any_box(x: float, y: float, boxes: list[list[float]]) -> bool:
    for box in boxes:
        if len(box) == 4 and box[0] <= x <= box[2] and box[1] <= y <= box[3]:
            return True
    return False


def _quad_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    n: int = 18,
) -> list[tuple[float, float]]:
    pts = []
    for i in range(n + 1):
        t = i / float(n)
        omt = 1.0 - t
        pts.append((
            omt * omt * p0[0] + 2.0 * omt * t * p1[0] + t * t * p2[0],
            omt * omt * p0[1] + 2.0 * omt * t * p1[1] + t * t * p2[1],
        ))
    return pts


def _resolve_effective_balloon_bbox(
    json_bbox: list[float],
    attn_bbox: Optional[list[float]],
) -> list[float]:
    """Prefer attention-localized balloon position when MOSS shifted the text outside JSON bbox."""
    if not attn_bbox or len(attn_bbox) != 4:
        return list(json_bbox)
    ax0, ay0, ax1, ay1 = attn_bbox
    jx0, jy0, jx1, jy1 = json_bbox
    acx, acy = (ax0 + ax1) * 0.5, (ay0 + ay1) * 0.5
    # If the attention peak sits inside the requested JSON bbox, keep JSON bbox (it covers the outer oval).
    if jx0 <= acx <= jx1 and jy0 <= acy <= jy1:
        return list(json_bbox)
    # Otherwise MOSS shifted the balloon elsewhere: expand the text attention box slightly to cover its oval.
    aw = max(0.04, ax1 - ax0)
    ah = max(0.03, ay1 - ay0)
    return [
        max(0.0, ax0 - aw * 0.16),
        max(0.0, ay0 - ah * 0.24),
        min(1.0, ax1 + aw * 0.16),
        min(1.0, ay1 + ah * 0.24),
    ]


def locate_speaker_in_panel(
    weights_chw: torch.Tensor,
    char_names: list[str],
    face_positions: list[dict],
    speaker: str,
    panel_bbox: list[float],
    excluded_boxes: list[list[float]],
    visible_names: list[str],
    balloon_bbox: list[float],
) -> tuple[Optional[tuple[float, float]], list[tuple[float, float]], Optional[list[float]]]:
    """Locate ``(speaker_anchor_xy, other_heads_xy, speaker_face_box)`` in normalized canvas coords."""
    px0, py0, px1, py1 = panel_bbox
    bcx = (balloon_bbox[0] + balloon_bbox[2]) * 0.5
    bcy = (balloon_bbox[1] + balloon_bbox[3]) * 0.5
    name_to_ch = {n.casefold(): i for i, n in enumerate(char_names)}
    spk_key = speaker.casefold()
    H, W = int(weights_chw.shape[-2]), int(weights_chw.shape[-1])
    w_np = weights_chw.detach().cpu().float().numpy()

    gy_n = (np.arange(H, dtype=np.float32) + 0.5)[:, None] / float(H)
    gx_n = (np.arange(W, dtype=np.float32) + 0.5)[None, :] / float(W)
    valid_mask = (gx_n >= px0) & (gx_n <= px1) & (gy_n >= py0) & (gy_n <= py1)
    for box in excluded_boxes:
        if len(box) == 4:
            ex0, ey0, ex1, ey1 = box
            valid_mask &= ~((gx_n >= ex0) & (gx_n <= ex1) & (gy_n >= ey0) & (gy_n <= ey1))

    panel_faces_by_char: dict[str, list[list[float]]] = {}
    for fp in face_positions or ():
        bbox = fp.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        bx0, by0, bx1, by1 = (float(v) for v in bbox)
        fcx, fcy = (bx0 + bx1) * 0.5, (by0 + by1) * 0.5
        if not (px0 - 0.02 <= fcx <= px1 + 0.02 and py0 - 0.02 <= fcy <= py1 + 0.02):
            continue
        if _point_in_any_box(fcx, fcy, excluded_boxes):
            continue
        cand_chs = [name_to_ch[v.casefold()] for v in visible_names if v.casefold() in name_to_ch]
        if cand_chs:
            ix0 = max(0, min(W - 1, int(bx0 * W)))
            ix1 = max(ix0 + 1, min(W, int(math.ceil(bx1 * W))))
            iy0 = max(0, min(H - 1, int(by0 * H)))
            iy1 = max(iy0 + 1, min(H, int(math.ceil(by1 * H))))
            scores = [float(w_np[c, iy0:iy1, ix0:ix1].mean()) for c in cand_chs]
            owner = char_names[cand_chs[int(np.argmax(scores))]].casefold()
        else:
            owner = str(fp.get("name") or "").casefold()
        panel_faces_by_char.setdefault(owner, []).append([bx0, by0, bx1, by1])

    def silhouette_head_anchor(ch_idx: int) -> Optional[tuple[float, float]]:
        masked = np.where(valid_mask, w_np[ch_idx], 0.0)
        peak = float(masked.max())
        if peak < 0.15:
            return None
        ys, xs = np.nonzero(masked >= max(0.25, peak * 0.5))
        if len(ys) == 0:
            return None
        y_cut = np.percentile(ys, 30)
        keep = ys <= y_cut
        return (float(xs[keep].mean() + 0.5) / float(W), float(ys[keep].mean() + 0.5) / float(H))

    spk_anchor = None
    spk_face = None
    if spk_key in panel_faces_by_char:
        f = min(
            panel_faces_by_char[spk_key],
            key=lambda b: math.hypot((b[0] + b[2]) * 0.5 - bcx, (b[1] + b[3]) * 0.5 - bcy),
        )
        spk_face = f
        spk_anchor = ((f[0] + f[2]) * 0.5, f[1] + (f[3] - f[1]) * 0.55)
    elif spk_key in name_to_ch:
        spk_anchor = silhouette_head_anchor(name_to_ch[spk_key])

    others: list[tuple[float, float]] = []
    for v in visible_names:
        vk = v.casefold()
        if vk == spk_key:
            continue
        if vk in panel_faces_by_char:
            for f in panel_faces_by_char[vk]:
                others.append(((f[0] + f[2]) * 0.5, (f[1] + f[3]) * 0.5))
        elif vk in name_to_ch:
            anchor = silhouette_head_anchor(name_to_ch[vk])
            if anchor is not None:
                others.append(anchor)
    return spk_anchor, others, spk_face


def _detect_balloon_body(
    roi_rgb: np.ndarray,
    bx0: int,
    by0: int,
    bx1: int,
    by1: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Detect smooth rendered speech-balloon body mask without absorbing protruding tails/stubs."""
    H, W = roi_rgb.shape[:2]
    b_rect = np.zeros((H, W), dtype=np.uint8)
    rx0, ry0 = max(0, bx0 - 4), max(0, by0 - 4)
    rx1, ry1 = min(W, bx1 + 4), min(H, by1 + 4)
    b_rect[ry0:ry1, rx0:rx1] = 1

    rgb_f = roi_rgb.astype(np.float32)
    lum = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]
    sat = rgb_f.max(axis=2) - rgb_f.min(axis=2)
    rb_diff = rgb_f[:, :, 0] - rgb_f[:, :, 2]

    bright_in = (b_rect > 0) & (lum >= 182.0) & (sat <= 32.0) & (rb_diff <= 20.0)
    if int(bright_in.sum()) < 80:
        bright_in = (b_rect > 0) & (lum >= 155.0) & (sat <= 45.0)

    if int(bright_in.sum()) < 40:
        body = np.zeros((H, W), dtype=np.uint8)
        cx, cy = int(round((bx0 + bx1) * 0.5)), int(round((by0 + by1) * 0.5))
        ax, ay = max(6, int(round((bx1 - bx0) * 0.46))), max(6, int(round((by1 - by0) * 0.46)))
        cv2.ellipse(body, (cx, cy), (ax, ay), 0, 0, 360, 1, -1)
        return body, np.array([242.0, 240.0, 238.0], dtype=np.float32), np.array([42.0, 40.0, 44.0], dtype=np.float32)

    fill_rgb = np.percentile(rgb_f[bright_in], 80, axis=0).astype(np.float32)

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    closed = cv2.morphologyEx(bright_in.astype(np.uint8), cv2.MORPH_CLOSE, k_close)
    ff = closed.copy()
    mask_ff = np.zeros((H + 2, W + 2), dtype=np.uint8)
    cv2.floodFill(ff, mask_ff, (0, 0), 2)
    filled = np.where(ff != 2, 1, 0).astype(np.uint8)

    bh_px = max(20, by1 - by0)
    bw_px = max(20, bx1 - bx0)
    open_d = max(19, min(39, int(min(bh_px, bw_px) * 0.42)))
    if open_d % 2 == 0:
        open_d += 1
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_d, open_d))
    opened = cv2.morphologyEx(filled, cv2.MORPH_OPEN, k_open)
    if int(opened.sum()) < int(filled.sum() * 0.4):
        opened = filled

    num_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    bcx = max(0, min(W - 1, int(round((bx0 + bx1) * 0.5))))
    bcy = max(0, min(H - 1, int(round((by0 + by1) * 0.5))))
    best_lbl = int(lbls[bcy, bcx])
    if best_lbl == 0 and num_lbl > 1:
        best_lbl = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    body = (lbls == best_lbl).astype(np.uint8) if best_lbl > 0 else opened

    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    ring_band = (cv2.dilate(body, k5) > 0) & (cv2.erode(body, k5) == 0)
    if int(ring_band.sum()) > 20:
        dark_cut = np.percentile(lum[ring_band], 20)
        dark_px = ring_band & (lum <= max(110.0, dark_cut + 5.0))
        if int(dark_px.sum()) >= 10:
            ink_rgb = np.median(rgb_f[dark_px], axis=0).astype(np.float32)
        else:
            ink_rgb = np.array([42.0, 40.0, 44.0], dtype=np.float32)
    else:
        ink_rgb = np.array([42.0, 40.0, 44.0], dtype=np.float32)
    ink_rgb = np.clip(ink_rgb, 18.0, 76.0)
    return body, fill_rgb, ink_rgb


def _vae_decode_crop(vae, lat_crop: torch.Tensor) -> np.ndarray:
    dev = lat_crop.device
    vae_model = vae.first_stage_model
    orig_dev = next(vae_model.parameters()).device
    orig_dtype = next(vae_model.parameters()).dtype
    if orig_dev != dev:
        vae_model.to(dev)
    try:
        z = vae.process_output(vae_model.decode(lat_crop.to(device=dev, dtype=orig_dtype)))
        img = z[0].detach().float().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
        return (img * 255.0).round().astype(np.uint8)
    finally:
        if orig_dev != dev:
            vae_model.to(orig_dev)


def _vae_encode_crop(vae, rgb_u8: np.ndarray, device: torch.device, out_dtype: torch.dtype) -> torch.Tensor:
    vae_model = vae.first_stage_model
    orig_dev = next(vae_model.parameters()).device
    orig_dtype = next(vae_model.parameters()).dtype
    if orig_dev != device:
        vae_model.to(device)
    try:
        t = torch.from_numpy(rgb_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        t = vae.process_input(t.to(device=device, dtype=orig_dtype))
        z = vae_model.encode(t)
        if getattr(vae, "format_encoded", None) is not None:
            z = vae.format_encoded(z)
        return z.to(device=device, dtype=out_dtype)
    finally:
        if orig_dev != device:
            vae_model.to(orig_dev)


def edit_denoised_tails_local_roi(
    denoised: torch.Tensor,
    vae,
    *,
    dialogue_meta: list[dict],
    weights_chw: Optional[torch.Tensor],
    char_names: list[str],
    face_positions: list[dict],
    attn_text_boxes: dict[int, list[float]],
    alpha: float = 1.0,
) -> tuple[torch.Tensor, int]:
    """Surgically correct speech-balloon tails on intermediate ``denoised`` (``x0``)."""
    if not _HAS_CV2 or not dialogue_meta or alpha <= 0.0:
        return denoised, 0
    raw_vae = _unwrap_vae(vae)
    if raw_vae is None or denoised.ndim != 4:
        return denoised, 0

    _, _, lat_h, lat_w = denoised.shape
    img_h, img_w = lat_h * 16, lat_w * 16
    out = denoised.clone()
    edited_count = 0

    for meta in dialogue_meta:
        if not isinstance(meta, dict):
            continue
        json_bbox = meta.get("balloon_bbox")
        if not isinstance(json_bbox, (list, tuple)) or len(json_bbox) != 4:
            continue
        item_index = int(meta.get("item_index", -1))
        eff_bbox = _resolve_effective_balloon_bbox(
            [float(v) for v in json_bbox],
            attn_text_boxes.get(item_index),
        )
        bx0_n, by0_n, bx1_n, by1_n = eff_bbox
        raw_pbox = meta.get("panel_bbox")
        panel_bbox = [float(v) for v in raw_pbox] if isinstance(raw_pbox, (list, tuple)) and len(raw_pbox) == 4 else [0.0, 0.0, 1.0, 1.0]
        px0_n, py0_n, px1_n, py1_n = panel_bbox
        excluded_boxes = [
            [float(v) for v in box]
            for box in (meta.get("excluded_boxes") or ())
            if isinstance(box, (list, tuple)) and len(box) == 4
        ]
        speaker = str(meta.get("speaker") or "").strip()
        speaker_visible = bool(meta.get("speaker_visible"))
        balloon = str(meta.get("balloon") or "oval").strip().lower()
        orig_tail = str(meta.get("tail") or "none").strip().lower()
        visible_names = [str(v).strip() for v in (meta.get("visible_names") or ()) if str(v).strip()]

        wants_tail = bool(speaker) and speaker_visible and balloon != "narration" and orig_tail != "none"
        spk_anchor = None
        spk_face = None
        others: list[tuple[float, float]] = []
        if wants_tail and weights_chw is not None:
            spk_anchor, others, spk_face = locate_speaker_in_panel(
                weights_chw, char_names, face_positions,
                speaker, panel_bbox, excluded_boxes, visible_names, eff_bbox,
            )
            if spk_anchor is None:
                # Could not locate speaker reliably: skip editing this balloon rather than guessing.
                continue

        # Compute padded local latent ROI around balloon + potential tail reach (up to ~140px).
        margin_cells = 10
        lx0 = max(0, int(math.floor(bx0_n * lat_w)) - margin_cells)
        ly0 = max(0, int(math.floor(by0_n * lat_h)) - margin_cells)
        lx1 = min(lat_w, int(math.ceil(bx1_n * lat_w)) + margin_cells)
        ly1 = min(lat_h, int(math.ceil(by1_n * lat_h)) + margin_cells)
        if lx1 - lx0 < 4 or ly1 - ly0 < 4:
            continue

        roi_rgb = _vae_decode_crop(raw_vae, out[:, :, ly0:ly1, lx0:lx1])
        rh, rw = roi_rgb.shape[:2]
        ox_px, oy_px = lx0 * 16, ly0 * 16

        bx0 = int(round(bx0_n * img_w)) - ox_px
        by0 = int(round(by0_n * img_h)) - oy_px
        bx1 = int(round(bx1_n * img_w)) - ox_px
        by1 = int(round(by1_n * img_h)) - oy_px
        plx0 = max(0, int(round(px0_n * img_w)) - ox_px)
        ply0 = max(0, int(round(py0_n * img_h)) - oy_px)
        plx1 = min(rw, int(round(px1_n * img_w)) - ox_px)
        ply1 = min(rh, int(round(py1_n * img_h)) - oy_px)

        in_panel_px = np.zeros((rh, rw), dtype=bool)
        in_panel_px[ply0:ply1, plx0:plx1] = True
        for ex0_n, ey0_n, ex1_n, ey1_n in excluded_boxes:
            ex0 = max(0, int(round(ex0_n * img_w)) - ox_px)
            ey0 = max(0, int(round(ey0_n * img_h)) - oy_px)
            ex1 = min(rw, int(round(ex1_n * img_w)) - ox_px)
            ey1 = min(rh, int(round(ey1_n * img_h)) - oy_px)
            in_panel_px[ey0:ey1, ex0:ex1] = False

        face_core_px = np.zeros((rh, rw), dtype=bool)
        for fp in face_positions or ():
            fb = fp.get("bbox")
            if not isinstance(fb, (list, tuple)) or len(fb) != 4:
                continue
            fx0_n, fy0_n, fx1_n, fy1_n = (float(v) for v in fb)
            fh_n = fy1_n - fy0_n
            fx0 = max(0, int(round(fx0_n * img_w)) - ox_px + 4)
            fy0 = max(0, int(round((fy0_n + fh_n * 0.24) * img_h)) - oy_px)
            fx1 = min(rw, int(round(fx1_n * img_w)) - ox_px - 4)
            fy1 = min(rh, int(round(fy1_n * img_h)) - oy_px - 4)
            if fx1 > fx0 and fy1 > fy0:
                face_core_px[fy0:fy1, fx0:fx1] = True

        body, fill_rgb, ink_rgb = _detect_balloon_body(roi_rgb, bx0, by0, bx1, by1)
        body_area = max(1, int(body.sum()))
        dist_from_body = cv2.distanceTransform((1 - body).astype(np.uint8), cv2.DIST_L2, 5)

        c_guard_px = np.zeros((rh, rw), dtype=bool)
        tail_geom = None
        path_blocked = False
        spk_x = spk_y = 0.0
        others_px: list[tuple[float, float]] = []

        if wants_tail and spk_anchor is not None:
            spk_x = spk_anchor[0] * img_w - ox_px
            spk_y = spk_anchor[1] * img_h - oy_px
            others_px = [(o[0] * img_w - ox_px, o[1] * img_h - oy_px) for o in others]

            contours, _ = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if contours:
                cnt = max(contours, key=cv2.contourArea).reshape(-1, 2)
                step_cnt = max(1, len(cnt) // 64)
                cands = cnt[::step_cnt]
                best_pt = None
                best_cost = float("inf")
                best_min_other = float("inf")
                for pt in cands:
                    px_c, py_c = float(pt[0]), float(pt[1])
                    seg = math.hypot(spk_x - px_c, spk_y - py_c)
                    pen = 0.0
                    min_other = float("inf")
                    for ox_o, oy_o in others_px:
                        vx_c, vy_c = spk_x - px_c, spk_y - py_c
                        denom = max(1e-6, vx_c * vx_c + vy_c * vy_c)
                        u = max(0.0, min(1.0, ((ox_o - px_c) * vx_c + (oy_o - py_c) * vy_c) / denom))
                        d_other = math.hypot(ox_o - (px_c + u * vx_c), oy_o - (py_c + u * vy_c))
                        if d_other < min_other:
                            min_other = d_other
                        if d_other < 120.0:
                            pen += (120.0 - d_other) * 3.5
                    cost = seg + pen
                    if cost < best_cost:
                        best_cost = cost
                        best_pt = (px_c, py_c)
                        best_min_other = min_other
                lx, ly = best_pt
                # If even the best corridor slices right through a non-speaker's face, only erase wrong tails.
                if best_min_other < 52.0:
                    path_blocked = True
            else:
                lx, ly = float((bx0 + bx1) * 0.5), float(by1)

            vx, vy = spk_x - lx, spk_y - ly
            seg_len = max(1.0, math.hypot(vx, vy))
            ux, uy = vx / seg_len, vy / seg_len
            if spk_face is not None:
                fx0 = spk_face[0] * img_w - ox_px
                fy0 = spk_face[1] * img_h - oy_px
                fx1 = spk_face[2] * img_w - ox_px
                fy1 = spk_face[3] * img_h - oy_px
                stop_dist = max(16.0, min(108.0, seg_len - 48.0))
                if (fx0 - 20.0) <= lx <= (fx1 + 20.0) and (fy0 - 20.0) <= ly <= (fy1 + 20.0):
                    # Balloon border already touches the speaker's face margin: keep tail short or skip.
                    stop_dist = 12.0
                else:
                    for d_try in np.linspace(14.0, seg_len, 80):
                        tx_try = lx + ux * d_try
                        ty_try = ly + uy * d_try
                        if (fx0 - 24.0) <= tx_try <= (fx1 + 24.0) and (fy0 - 24.0) <= ty_try <= (fy1 + 24.0):
                            stop_dist = max(16.0, min(108.0, float(d_try)))
                            break
            else:
                # Silhouette fallback (e.g. closed eyes missed by YOLO): leave generous headroom
                # so the tail doesn't dig into the speaker's forehead/bangs when very close.
                stop_dist = max(16.0, min(96.0, seg_len - 52.0))
                if weights_chw is not None:
                    spk_ch = next((i for i, n in enumerate(char_names) if n.casefold() == speaker.casefold()), None)
                    if spk_ch is not None:
                        lx_lat = max(0, min(lat_w - 1, int((ox_px + lx + ux * 16.0) / 16.0)))
                        ly_lat = max(0, min(lat_h - 1, int((oy_px + ly + uy * 16.0) / 16.0)))
                        if float(weights_chw[spk_ch, ly_lat, lx_lat]) >= 0.45:
                            stop_dist = min(stop_dist, 24.0)

            tx, ty = lx + ux * stop_dist, ly + uy * stop_dist
            tail_geom = (lx, ly, tx, ty, ux, uy, stop_dist)

        rgb_f = roi_rgb.astype(np.float32)
        lum = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]
        sat = rgb_f.max(axis=2) - rgb_f.min(axis=2)
        rb_diff = rgb_f[:, :, 0] - rgb_f[:, :, 2]
        dist_fill = np.linalg.norm(rgb_f - fill_rgb[None, None, :], axis=2)
        bright_like = (dist_fill <= 52.0) & (lum >= 182.0) & (sat <= 26.0) & (rb_diff <= 18.0)
        dot_bright = (dist_fill <= 64.0) & (lum >= 170.0) & (sat <= 34.0) & (rb_diff <= 22.0)

        edited_rgb = roi_rgb.copy()
        changed_px = np.zeros((rh, rw), dtype=np.uint8)

        # 0) Check if MOSS already drew a single valid attached tail pointing toward the speaker
        #    (within +-42 deg and not aiming at a non-speaker). If so, guard ONLY that tail;
        #    otherwise guard ONLY a tight corridor around the planned new tail so wrong-angle tails
        #    cannot hide inside a wide guard and cause double tails.
        body_touch = cv2.dilate(body, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
        max_tail_area = min(3800, max(900, int(body_area * 0.16)))
        keep_existing_mask = np.zeros((rh, rw), dtype=bool)
        has_valid_existing_tail = False

        if wants_tail and not path_blocked and tail_geom is not None:
            ring_all = (body == 0) & (dist_from_body > 0.0) & (dist_from_body <= 85.0) & in_panel_px & (~face_core_px)
            att_n, att_lbls, att_stats, _ = cv2.connectedComponentsWithStats((bright_like & ring_all).astype(np.uint8), connectivity=8)
            best_existing_score = -1.0
            best_existing_comp = None
            for li in range(1, att_n):
                area = int(att_stats[li, cv2.CC_STAT_AREA])
                bw = int(att_stats[li, cv2.CC_STAT_WIDTH])
                bh = int(att_stats[li, cv2.CC_STAT_HEIGHT])
                if not (85 <= area <= max_tail_area and max(bw, bh) <= 105):
                    continue
                comp = att_lbls == li
                if not bool((comp & body_touch).any()):
                    continue
                dists_c = dist_from_body[comp]
                max_d = float(dists_c.max())
                if max_d < 16.0:
                    continue
                ys_c, xs_c = np.nonzero(comp)
                base_sel = dists_c <= (float(dists_c.min()) + 5.0)
                tip_sel = dists_c >= (max_d - 5.0)
                base_x, base_y = float(xs_c[base_sel].mean()), float(ys_c[base_sel].mean())
                tip_x, tip_y = float(xs_c[tip_sel].mean()), float(ys_c[tip_sel].mean())
                tvx, tvy = tip_x - base_x, tip_y - base_y
                tlen = math.hypot(tvx, tvy)
                svx, svy = spk_x - base_x, spk_y - base_y
                slen = math.hypot(svx, svy)
                if tlen < 8.0 or slen < 1.0:
                    continue
                cos_spk = (tvx * svx + tvy * svy) / (tlen * slen)
                if cos_spk < 0.74:  # > ~42 deg away from speaker
                    continue
                # Reject if this existing tail points more cleanly at a closer non-speaker.
                aims_other = False
                for ox_o, oy_o in others_px:
                    ovx, ovy = ox_o - base_x, oy_o - base_y
                    olen = math.hypot(ovx, ovy)
                    if olen < 1.0:
                        continue
                    cos_other = (tvx * ovx + tvy * ovy) / (tlen * olen)
                    if cos_other > 0.88 and olen < slen * 1.15:
                        aims_other = True
                        break
                if aims_other:
                    continue
                score = cos_spk * math.sqrt(float(area))
                if score > best_existing_score:
                    best_existing_score = score
                    best_existing_comp = comp

            if best_existing_comp is not None:
                has_valid_existing_tail = True
                keep_existing_mask = cv2.dilate(
                    best_existing_comp.astype(np.uint8),
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)),
                ) > 0
                c_guard_px = keep_existing_mask & (body == 0)
            else:
                lx, ly, tx, ty, ux, uy, stop_dist = tail_geom
                gy_p, gx_p = np.mgrid[0:rh, 0:rw].astype(np.float32)
                rx_p, ry_p = gx_p - lx, gy_p - ly
                proj_p = rx_p * ux + ry_p * uy
                perp_p = np.abs(rx_p * (-uy) + ry_p * ux)
                t_p = np.clip(proj_p / max(1.0, stop_dist), 0.0, 1.0)
                # Tight guard around the planned new tail so wrong-angle tails nearby get erased!
                c_guard_px = (body == 0) & in_panel_px & (proj_p >= -4.0) & (proj_p <= stop_dist + 10.0) & (perp_p <= (15.0 - 5.0 * t_p))

        # 1) Erase wrong-side / double / offscreen tails & thought circles (o o o) in C_neg
        c_neg_px = (body == 0) & (dist_from_body > 0.0) & (dist_from_body <= 84.0) & in_panel_px & (~c_guard_px) & (~face_core_px)
        wrong_mask = np.zeros((rh, rw), dtype=np.uint8)

        # 1a) Attached wrong tails (strict neutral white)
        att_wrong_n, att_wrong_lbls, att_wrong_stats, _ = cv2.connectedComponentsWithStats((bright_like & c_neg_px).astype(np.uint8), connectivity=8)
        for l_idx in range(1, att_wrong_n):
            area = int(att_wrong_stats[l_idx, cv2.CC_STAT_AREA])
            bw = int(att_wrong_stats[l_idx, cv2.CC_STAT_WIDTH])
            bh = int(att_wrong_stats[l_idx, cv2.CC_STAT_HEIGHT])
            comp = att_wrong_lbls == l_idx
            touches_body = bool((comp & body_touch).any())
            max_d = float(dist_from_body[comp].max())
            if touches_body and 16 <= area <= max_tail_area and max_d >= 5.0 and max(bw, bh) <= 105:
                wrong_mask[comp] = 1

        # 1b) Detached small thought-bubble trail dots (o o o) — catches tiny 4px+ dots
        dot_n, dot_lbls, dot_stats, _ = cv2.connectedComponentsWithStats((dot_bright & c_neg_px).astype(np.uint8), connectivity=8)
        for l_idx in range(1, dot_n):
            area = int(dot_stats[l_idx, cv2.CC_STAT_AREA])
            bw = int(dot_stats[l_idx, cv2.CC_STAT_WIDTH])
            bh = int(dot_stats[l_idx, cv2.CC_STAT_HEIGHT])
            comp = dot_lbls == l_idx
            if bool((comp & body_touch).any()):
                continue
            min_d = float(dist_from_body[comp].min())
            if 4 <= area <= 1100 and min_d <= 82.0 and max(bw, bh) <= 48:
                wrong_mask[comp] = 1

        # 1c) Tiny dark-outlined thought circles sitting on bright white clothes/backgrounds
        #     (where the white dot blends into white clothing leaving a small dark ring near the balloon)
        close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        lum_u8 = np.clip(lum, 0, 255).astype(np.uint8)
        dark_strokes = ((cv2.morphologyEx(lum_u8, cv2.MORPH_CLOSE, close_k).astype(np.float32) - lum) > 32.0) & (lum < 135.0)
        near_neg = c_neg_px & (dist_from_body >= 3.0) & (dist_from_body <= 65.0) & (~body_touch)
        ring_n, ring_lbls, ring_stats, _ = cv2.connectedComponentsWithStats((dark_strokes & near_neg).astype(np.uint8), connectivity=8)
        for l_idx in range(1, ring_n):
            area = int(ring_stats[l_idx, cv2.CC_STAT_AREA])
            bw = int(ring_stats[l_idx, cv2.CC_STAT_WIDTH])
            bh = int(ring_stats[l_idx, cv2.CC_STAT_HEIGHT])
            if not (6 <= area <= 320 and 5 <= bw <= 32 and 5 <= bh <= 32):
                continue
            ar = float(bw) / float(max(1, bh))
            if not (0.45 <= ar <= 2.2):
                continue
            rx0_r = int(ring_stats[l_idx, cv2.CC_STAT_LEFT])
            ry0_r = int(ring_stats[l_idx, cv2.CC_STAT_TOP])
            patch_lum = lum[ry0_r:ry0_r + bh, rx0_r:rx0_r + bw]
            # Confirm enclosed/center pixel is bright (a hollow white thought circle, not a hair strand)
            cy_r, cx_r = bh // 2, bw // 2
            if float(patch_lum[max(0, cy_r - 1):cy_r + 2, max(0, cx_r - 1):cx_r + 2].max()) >= 170.0:
                wrong_mask[ring_lbls == l_idx] = 1

        if int(wrong_mask.sum()) > 0:
            k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            erase_mask = (cv2.dilate(wrong_mask, k_dil) > 0) & (body == 0) & (~face_core_px) & (~c_guard_px)
            if int(erase_mask.sum()) > 0:
                bgr = cv2.cvtColor(edited_rgb, cv2.COLOR_RGB2BGR)
                inpainted = cv2.inpaint(bgr, (erase_mask.astype(np.uint8) * 255), 6, cv2.INPAINT_TELEA)
                edited_rgb = cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB)
                k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                seam = (cv2.dilate(body, k3) > 0) & (body == 0) & (cv2.dilate(erase_mask.astype(np.uint8), k3) > 0)
                edited_rgb[seam] = ink_rgb.round().astype(np.uint8)
                changed_px |= (erase_mask | seam).astype(np.uint8)

        # 2) Sketch crisp outlined speaker tail in C_pos if none already exists and path is clear
        if wants_tail and not path_blocked and not has_valid_existing_tail and tail_geom is not None:
            lx, ly, tx, ty, ux, uy, stop_dist = tail_geom
            if stop_dist >= 14.0:
                px_n, py_n = -uy, ux
                base_half = max(6.5, min(14.5, stop_dist * 0.24))
                b_in_x, b_in_y = lx - ux * 7.0, ly - uy * 7.0
                b_L = (b_in_x + px_n * base_half, b_in_y + py_n * base_half)
                b_R = (b_in_x - px_n * base_half, b_in_y - py_n * base_half)

                curve_sign = 1.0 if py_n >= 0 else -1.0
                bend = min(12.0, stop_dist * 0.13) * curve_sign
                mid_x = lx + ux * (stop_dist * 0.52) + px_n * bend
                mid_y = ly + uy * (stop_dist * 0.52) + py_n * bend
                ctrl_L = (mid_x + px_n * (base_half * 0.34), mid_y + py_n * (base_half * 0.34))
                ctrl_R = (mid_x - px_n * (base_half * 0.34), mid_y - py_n * (base_half * 0.34))

                tip = (tx, ty)
                curve_L = _quad_bezier(b_L, ctrl_L, tip, n=18)
                curve_R = _quad_bezier(b_R, ctrl_R, tip, n=18)
                poly_pts = np.array(curve_L + list(reversed(curve_R)), dtype=np.int32)

                fill_col = tuple(int(round(v)) for v in fill_rgb)
                ink_col = tuple(int(round(v)) for v in ink_rgb)
                pil_img = Image.fromarray(edited_rgb)
                draw = ImageDraw.Draw(pil_img)

                if balloon == "thought":
                    for frac, rad in ((0.22, min(9.5, stop_dist * 0.16)), (0.52, min(6.5, stop_dist * 0.11)), (0.80, min(4.2, stop_dist * 0.08))):
                        cx_c = lx + ux * (stop_dist * frac) + px_n * (bend * 0.5 * math.sin(frac * math.pi))
                        cy_c = ly + uy * (stop_dist * frac) + py_n * (bend * 0.5 * math.sin(frac * math.pi))
                        draw.ellipse([cx_c - rad, cy_c - rad, cx_c + rad, cy_c + rad], fill=fill_col, outline=ink_col, width=2)
                    tail_draw_mask = np.zeros((rh, rw), dtype=np.uint8)
                    for frac, rad in ((0.22, 13), (0.52, 10), (0.80, 8)):
                        cx_c = int(round(lx + ux * (stop_dist * frac)))
                        cy_c = int(round(ly + uy * (stop_dist * frac)))
                        cv2.circle(tail_draw_mask, (cx_c, cy_c), rad, 1, -1)
                else:
                    draw.polygon([(float(p[0]), float(p[1])) for p in poly_pts], fill=fill_col)
                    draw.line(curve_L[2:], fill=ink_col, width=3, joint="curve")
                    draw.line(curve_R[2:], fill=ink_col, width=3, joint="curve")
                    tail_draw_mask = np.zeros((rh, rw), dtype=np.uint8)
                    cv2.fillPoly(tail_draw_mask, [poly_pts], 1)
                    tail_draw_mask = cv2.dilate(tail_draw_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))

                edited_rgb = np.array(pil_img)
                changed_px |= tail_draw_mask

        # 3) Encode ONLY changed ROI pixels and composite ONLY changed latent cells
        if int(changed_px.sum()) > 0:
            edited_lat = _vae_encode_crop(raw_vae, edited_rgb, denoised.device, denoised.dtype)
            ch_t = torch.from_numpy(changed_px.astype(np.float32)).to(denoised.device)[None, None]
            lat_m = F.max_pool2d(ch_t, kernel_size=16, stride=16)
            lat_m_dil = F.max_pool2d(lat_m, kernel_size=3, stride=1, padding=1)
            lat_w_mask = (lat_m + (lat_m_dil - lat_m) * 0.45).clamp(0.0, 1.0) * float(alpha)
            if lat_w_mask.shape[-2] > 2 and lat_w_mask.shape[-1] > 2:
                lat_w_mask[:, :, 0, :] = 0.0
                lat_w_mask[:, :, -1, :] = 0.0
                lat_w_mask[:, :, :, 0] = 0.0
                lat_w_mask[:, :, :, -1] = 0.0
            blended = (
                out[:, :, ly0:ly1, lx0:lx1].float() * (1.0 - lat_w_mask)
                + edited_lat.float() * lat_w_mask
            ).to(denoised.dtype)
            out[:, :, ly0:ly1, lx0:lx1] = blended
            edited_count += 1

    return out, edited_count


def attach_moss_tail_guidance(
    model,
    *,
    router,
    vae,
    dialogue_meta: list[dict],
    steps: int = 5,
):
    """Attach 1-Pass speech-balloon tail guidance onto a MOSS ``ModelPatcher``."""
    if not _HAS_CV2:
        log.warning("[MOSS:TAIL] OpenCV (cv2) unavailable; skipping 1-Pass tail guidance")
        return model
    if router is None or vae is None or not dialogue_meta:
        return model
    active_steps = guidance_steps_for_schedule(steps)
    if not active_steps:
        return model

    patched = model.clone()

    def post_cfg_fn(args):
        denoised = args.get("denoised")
        if denoised is None or not torch.is_tensor(denoised):
            return denoised
        try:
            step = int(router.current_step)
            if step in (0, 1, 2) and router.can_observe_faces and router._last_face_step < step:
                router.observe_faces(step, denoised)
            if step not in active_steps:
                return denoised
            weights = router._current_weights_chw()
            faces = router.export_face_positions()
            attn_boxes = router.current_text_bboxes()
            t0 = time.perf_counter()
            guided, edited = edit_denoised_tails_local_roi(
                denoised,
                vae,
                dialogue_meta=dialogue_meta,
                weights_chw=weights,
                char_names=router.char_names,
                face_positions=faces,
                attn_text_boxes=attn_boxes,
                alpha=1.0,
            )
            if edited > 0:
                log.info(
                    "[MOSS:TAIL] step=%d guided=%d/%d balloons (%.1fms)",
                    step, edited, len(dialogue_meta), (time.perf_counter() - t0) * 1000.0,
                )
            return guided
        except Exception as exc:
            log.warning("[MOSS:TAIL] step=%s guidance skipped after error: %s", getattr(router, "current_step", "?"), exc)
            return denoised

    patched.set_model_sampler_post_cfg_function(post_cfg_fn)
    log.info(
        "[MOSS:TAIL] enabled: dialogues=%d steps=%s (total_steps=%d)",
        len(dialogue_meta), sorted(active_steps), int(steps),
    )
    return patched
