"""MOSS-Image diptych (2x-canvas + Qwen3.5 Vision) reference packing, encoding, and auto-crop.

Keeps model/LoRA/CLIP caches 100% intact across changing reference images:
- Decodes Base64 assets directly from ``payload["assets"]`` in memory (RGBA composited onto white).
- Packs 1..N references into a minimal-waste justified strip (left for portrait/square with
  >=25% height-to-width ratio so narrow vertical strips never trigger panel-widening bleed, top for
  wide landscape) separated from the main canvas by a 16px dark divider and a 16px seam overscan.
- Shifts MOSS layout bboxes into the combined canvas, wraps single-scene layouts with explicit
  PANEL 1 / PANEL 2 boundaries, and anonymizes character names inside the encoded prompt copy only.
- Applies AuraFlow shift=2.0 via a shallow model_sampling object patch inside the sampler.
- Automatically crops ``VAEDecode`` output back to the exact requested ``(width, height)`` main region
  so neither the reference strip nor the 4px divider ever appears in final outputs or Hiresfix.
"""
import copy
import io
import json
import logging
import math
import os
import re

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps

BORDER_PX = 16
SEAM_PAD_PX = 16
BORDER_COLOR = (24, 24, 28)
STRIP_BG_COLOR = (24, 24, 28)
SEP_COLOR = (96, 96, 104)
DEFAULT_REF_MP = 0.30
MIN_REF_MP = 0.20
MAX_REF_MP = 0.60
SOFT_TOTAL_MAX_MP = 2.45
MIN_STRIP_PX = 224
MAX_BOOST_STRIP_PX = 320
MIN_LEFT_STRIP_HEIGHT_RATIO = 0.25
DEFAULT_SHIFT = 2.0
DIPTYCH_RGBA_LORA_SCALE = 1.25

DIPTYCH_LATENT_KEY = "_soya_diptych_latent"
DIPTYCH_SHIFT_KEY = "_soya_diptych_shift"
DIPTYCH_MAIN_NORM_KEY = "_soya_diptych_main_norm"
DIPTYCH_HIRES_POS_KEY = "_soya_diptych_hires_positive"
DIPTYCH_SPATIAL_OPT_KEY = "soya_moss_diptych_main_norm"

_EXISTING_PICTURE_PREFIX_RE = re.compile(
    r"^(?:Same character and art style as|Exact character from)\s+Picture\s+\d+[.:]?\s*",
    re.IGNORECASE,
)
_MANGA_PANEL_CAPTION_RE = re.compile(
    r"^\s*(?:PANEL\s+\d+\.|The\s+[\w-]+\s+framed\s+scene\b|The\s+continuous\s+full-page\s+scene\b)",
    re.IGNORECASE,
)


def is_diptych_reference(reference) -> bool:
    """True when ``workflow.reference`` requests diptych (2x-canvas + Vision) conditioning."""
    if not isinstance(reference, dict) or not reference.get("activate"):
        return False
    if str(reference.get("mode") or "").strip().lower() != "diptych":
        return False
    pictures = [p for p in (reference.get("pictures") or []) if isinstance(p, dict) and p.get("asset")]
    return bool(pictures)


def is_rgba_lora_name(lora_name: str) -> bool:
    """True when a workflow LoRA filename identifies the MOSS RGBA alpha LoRA."""
    return "rgba" in os.path.basename(str(lora_name or "")).lower()


def diptych_optional_lora_strength(lora_name: str, strength: float, payload: dict) -> float:
    """Boost RGBA LoRA strength moderately during diptych runs so opaque reference pixels
    and Qwen3.5 vision tokens cannot suppress the transparent alpha background."""
    base_strength = float(strength)
    if base_strength <= 0.0 or not is_rgba_lora_name(lora_name):
        return base_strength
    workflow = payload.get("workflow") if isinstance(payload, dict) and isinstance(payload.get("workflow"), dict) else {}
    if not is_diptych_reference(workflow.get("reference")):
        return base_strength
    return round(base_strength * DIPTYCH_RGBA_LORA_SCALE, 4)


def _decode_pil_rgb_white(raw_bytes: bytes) -> Image.Image:
    """Decode image bytes to RGB, compositing any alpha channel onto pure white."""
    with Image.open(io.BytesIO(raw_bytes)) as src:
        im = ImageOps.exif_transpose(src)
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            return Image.alpha_composite(bg, rgba).convert("RGB")
        return im.convert("RGB")


def _peek_image_size(raw_bytes: bytes) -> tuple[int, int]:
    """Read oriented (width, height) from image bytes cheaply."""
    with Image.open(io.BytesIO(raw_bytes)) as src:
        w, h = src.size
        exif = src.getexif() if hasattr(src, "getexif") else None
        orient = exif.get(274) if exif else None
        if orient in (5, 6, 7, 8):
            return h, w
        return w, h


def _pil_to_comfy_tensor(im: Image.Image) -> torch.Tensor:
    arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def _fit_size(im_w: int, im_h: int, box_w: int, box_h: int, pad: int = 2) -> tuple[int, int]:
    uw = max(8, box_w - 2 * pad)
    uh = max(8, box_h - 2 * pad)
    scale = min(uw / max(1, im_w), uh / max(1, im_h))
    return max(1, round(im_w * scale)), max(1, round(im_h * scale))


def _eval_boxes(ratios: list[float], boxes: list[tuple[int, int, int, int]]) -> tuple[float, float]:
    areas = []
    for r, (_, _, bw, bh) in zip(ratios, boxes):
        nw, nh = _fit_size(round(r * 1000), 1000, bw, bh)
        areas.append(nw * nh)
    total_box = sum(bw * bh for _, _, bw, bh in boxes)
    fill = sum(areas) / max(1, total_box)
    min_area = min(areas) if areas else 0.0
    return fill, float(min_area)


def _partition_1col(ratios: list[float], w: int, h: int) -> list[tuple[int, int, int, int]]:
    inv = [1.0 / max(0.1, r) for r in ratios]
    s = sum(inv)
    boxes = []
    y = 0
    for i, iv in enumerate(inv):
        bh = round(h * iv / s) if i < len(inv) - 1 else (h - y)
        bh = max(16, bh)
        boxes.append((0, y, w, bh))
        y += bh
    return boxes


def _partition_1row(ratios: list[float], w: int, h: int) -> list[tuple[int, int, int, int]]:
    s = sum(ratios)
    boxes = []
    x = 0
    for i, r in enumerate(ratios):
        bw = round(w * r / s) if i < len(ratios) - 1 else (w - x)
        bw = max(16, bw)
        boxes.append((x, 0, bw, h))
        x += bw
    return boxes


def _partition_2col(ratios: list[float], w: int, h: int, split_idx: int, alpha: float) -> list[tuple[int, int, int, int]]:
    w1 = max(16, round(w * alpha))
    w2 = max(16, w - w1)
    left_boxes = _partition_1col(ratios[:split_idx], w1, h)
    right_boxes = [(x + w1, y, bw, bh) for x, y, bw, bh in _partition_1col(ratios[split_idx:], w2, h)]
    return left_boxes + right_boxes


def _partition_2row(ratios: list[float], w: int, h: int, split_idx: int, beta: float) -> list[tuple[int, int, int, int]]:
    h1 = max(16, round(h * beta))
    h2 = max(16, h - h1)
    top_boxes = _partition_1row(ratios[:split_idx], w, h1)
    bot_boxes = [(x, y + h1, bw, bh) for x, y, bw, bh in _partition_1row(ratios[split_idx:], w, h2)]
    return top_boxes + bot_boxes


def _best_strip_boxes(
    ratios: list[float], use_w: int, use_h: int
) -> tuple[str, list[tuple[int, int, int, int]], float, float]:
    n = len(ratios)
    candidates: list[tuple[str, list[tuple[int, int, int, int]]]] = [
        ("1col", _partition_1col(ratios, use_w, use_h)),
        ("1row", _partition_1row(ratios, use_w, use_h)),
    ]
    if n >= 2:
        for split_idx in range(1, n):
            for frac in (0.35, 0.42, 0.50, 0.58, 0.65):
                candidates.append((f"2col({split_idx}+{n - split_idx}@{frac:.2f})",
                                   _partition_2col(ratios, use_w, use_h, split_idx, frac)))
                candidates.append((f"2row({split_idx}+{n - split_idx}@{frac:.2f})",
                                   _partition_2row(ratios, use_w, use_h, split_idx, frac)))

    target_per_char = (use_w * use_h) / max(1, n)
    best_name, best_boxes, best_fill, best_score = "1col", candidates[0][1], 0.0, -1.0
    for name, boxes in candidates:
        fill, min_area = _eval_boxes(ratios, boxes)
        balance = min(1.0, min_area / max(1.0, target_per_char))
        score = 0.55 * fill + 0.45 * balance
        if score > best_score:
            best_name, best_boxes, best_fill, best_score = name, boxes, fill, score
    return best_name, best_boxes, best_fill, best_score


def _plan_for_side(
    ratios: list[float], main_w: int, main_h: int, target_px: float, side: str,
    *, min_strip_px: int | None = None, max_strip_px: int | None = None,
) -> tuple[dict, float, float]:
    def _build(thick: int) -> tuple[dict, float, float]:
        if side == "left":
            strip_h = main_h
            strip_w = thick
            total_w, total_h = strip_w + SEAM_PAD_PX + main_w, main_h
            gen_x0, gen_y0 = strip_w, 0
            crop_x0, crop_y0 = strip_w + SEAM_PAD_PX, 0
        else:
            strip_w = main_w
            strip_h = thick
            total_w, total_h = main_w, strip_h + SEAM_PAD_PX + main_h
            gen_x0, gen_y0 = 0, strip_h
            crop_x0, crop_y0 = 0, strip_h + SEAM_PAD_PX

        use_w = max(32, strip_w - BORDER_PX) if side == "left" else strip_w
        use_h = max(32, strip_h - BORDER_PX) if side == "top" else strip_h
        layout_name, boxes, fill_ratio, pack_score = _best_strip_boxes(ratios, use_w, use_h)

        dx = crop_x0 + (main_w // 2) - (total_w // 2)
        dy = crop_y0 + (main_h // 2) - (total_h // 2)
        main_norm = (
            crop_y0 / total_h,
            crop_x0 / total_w,
            (crop_y0 + main_h) / total_h,
            (crop_x0 + main_w) / total_w,
        )
        aspect = max(total_w / max(1, total_h), total_h / max(1, total_w))
        plan = {
            "side": side,
            "layout": layout_name,
            "boxes": boxes,
            "fill_ratio": round(fill_ratio, 3),
            "strip_w": strip_w,
            "strip_h": strip_h,
            "main_w": main_w,
            "main_h": main_h,
            "total_w": total_w,
            "total_h": total_h,
            "gen_box": (gen_x0, gen_y0, total_w, total_h),
            "main_crop_box": (crop_x0, crop_y0, crop_x0 + main_w, crop_y0 + main_h),
            "dx": dx,
            "dy": dy,
            "main_norm": main_norm,
        }
        return plan, pack_score, aspect

    span = main_h if side == "left" else main_w
    min_thick = MIN_STRIP_PX if min_strip_px is None else max(MIN_STRIP_PX, int(min_strip_px))
    if max_strip_px is not None:
        min_thick = min(min_thick, max(160, max_strip_px))
    base_thick = max(min_thick, int(round((target_px / span) / 16.0)) * 16)
    if max_strip_px is not None:
        base_thick = min(base_thick, max(160, max_strip_px))
    plan, score, aspect = _build(base_thick)

    # When 1..2 tall portraits sit inside a long strip with low fill (<40%),
    # gently widen the strip within the soft total-MP ceiling so references
    # stay sharp instead of collapsing into a tiny postage stamp.
    if plan["fill_ratio"] < 0.40:
        cap = max(MAX_BOOST_STRIP_PX, min_thick)
        if max_strip_px is not None:
            cap = min(cap, max_strip_px)
        boost_thick = min(cap, int(round(((target_px * 1.5) / span) / 16.0)) * 16)
        if boost_thick > base_thick:
            boosted, b_score, b_aspect = _build(boost_thick)
            if b_aspect <= 2.15 or b_aspect <= aspect:
                return boosted, b_score, b_aspect
    return plan, score, aspect


def plan_diptych_canvas(
    image_sizes: list[tuple[int, int]],
    main_w: int,
    main_h: int,
    *,
    ref_mp: float = DEFAULT_REF_MP,
    side: str = "auto",
) -> dict:
    """Deterministic canvas & strip geometry plan (pure function of dims and MP)."""
    main_w = max(16, int(round(int(main_w) / 16)) * 16)
    main_h = max(16, int(round(int(main_h) / 16)) * 16)

    try:
        mp = float(ref_mp)
    except (TypeError, ValueError):
        mp = DEFAULT_REF_MP
    if not (mp > 0.0):
        mp = DEFAULT_REF_MP
    mp = max(MIN_REF_MP, min(MAX_REF_MP, mp))

    # Keep high-res manga pages within a safe total-pixel ceiling while preserving legibility.
    main_mp = (main_w * main_h) / (1024.0 * 1024.0)
    remaining_mp = max(0.22, SOFT_TOTAL_MAX_MP - main_mp)
    if main_mp + mp > SOFT_TOTAL_MAX_MP:
        mp = min(mp, remaining_mp)

    target_px = mp * 1024.0 * 1024.0
    max_px = max(target_px, remaining_mp * 1024.0 * 1024.0)
    # A vertical left strip narrower than 25% of main_h triggers MOSS's
    # side-by-side panel prior, causing the model to paint an extra reference
    # column inside the generated main region.
    min_left_px = max(
        MIN_STRIP_PX,
        int(math.ceil((main_h * MIN_LEFT_STRIP_HEIGHT_RATIO) / 16.0)) * 16,
    )
    max_left_px = max(min_left_px, int(max_px / main_h // 16) * 16)
    max_top_px = max(160, int(max_px / main_w // 16) * 16)
    ratios = [max(1, w) / max(1, h) for w, h in (image_sizes or [(1, 1)])]

    requested_side = str(side or "auto").strip().lower()
    if requested_side == "left":
        plan, _, _ = _plan_for_side(
            ratios, main_w, main_h, target_px, "left",
            min_strip_px=min_left_px, max_strip_px=max_left_px,
        )
        return plan
    if requested_side == "top":
        plan, _, _ = _plan_for_side(ratios, main_w, main_h, target_px, "top", max_strip_px=max_top_px)
        return plan

    left_plan, left_score, left_aspect = _plan_for_side(
        ratios, main_w, main_h, target_px, "left",
        min_strip_px=min_left_px, max_strip_px=max_left_px,
    )
    top_plan, top_score, top_aspect = _plan_for_side(
        ratios, main_w, main_h, target_px, "top", max_strip_px=max_top_px
    )
    max_safe_aspect = 2.15
    # Keep portrait/square canvases on the left whenever aspect stays safe:
    # a top strip pushes standing subjects (bunny ears, hats, high hair) upward
    # across the seam and crops them off, regardless of reference image ratio.
    if main_h >= main_w and left_aspect <= max_safe_aspect:
        return left_plan

    left_safe = left_aspect <= max_safe_aspect
    top_safe = top_aspect <= max_safe_aspect
    if left_safe != top_safe:
        return left_plan if left_safe else top_plan
    if not left_safe and not top_safe:
        return left_plan if left_aspect <= top_aspect else top_plan
    return left_plan if left_score >= top_score else top_plan


def build_diptych_canvas_and_mask(
    images: list[Image.Image], plan: dict
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build packed diptych canvas (1, H, W, 3) and noise mask (1, H, W) (0=ref, 1=main)."""
    strip_w, strip_h = plan["strip_w"], plan["strip_h"]
    total_w, total_h = plan["total_w"], plan["total_h"]
    side = plan["side"]

    # Fill unused strip area with dark neutral matte (matching the full-VAE-token
    # 16px divider) so MOSS never sees an empty white margin bleeding across the seam.
    strip = Image.new("RGB", (strip_w, strip_h), STRIP_BG_COLOR)
    draw = ImageDraw.Draw(strip)
    for im, (bx, by, bw, bh) in zip(images, plan["boxes"]):
        nw, nh = _fit_size(im.width, im.height, bw, bh)
        resized = im.resize((nw, nh), Image.LANCZOS)
        px = bx + (bw - nw) // 2
        py = by + (bh - nh) // 2
        strip.paste(resized, (px, py))
        draw.rectangle([px, py, px + nw - 1, py + nh - 1], outline=SEP_COLOR, width=1)

    if side == "left":
        draw.rectangle([strip_w - BORDER_PX, 0, strip_w - 1, strip_h - 1], fill=BORDER_COLOR)
    else:
        draw.rectangle([0, strip_h - BORDER_PX, strip_w - 1, strip_h - 1], fill=BORDER_COLOR)

    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    canvas.paste(strip, (0, 0))
    canvas_tensor = _pil_to_comfy_tensor(canvas)

    mask = torch.zeros((1, total_h, total_w), dtype=torch.float32)
    x0, y0, x1, y1 = plan.get("gen_box") or plan["main_crop_box"]
    mask[:, y0:y1, x0:x1] = 1.0
    return canvas_tensor, mask


def _split_leading_triggers(caption: str) -> tuple[str, str]:
    """Keep leading '@style' trigger tokens at position 0 of summary.caption."""
    text = str(caption or "").strip()
    if not text or not text.startswith("@"):
        return "", text
    parts = [p.strip() for p in text.split(",")]
    prefix = []
    idx = 0
    while idx < len(parts):
        tok = parts[idx]
        if tok.startswith("@") or (prefix and tok.lower() in {"sketch", "flat color", "anime"}):
            prefix.append(tok)
            idx += 1
        else:
            break
    if not prefix:
        return "", text
    return ", ".join(prefix), ", ".join(parts[idx:]).strip()


def _is_multi_panel_manga(layout: dict) -> bool:
    summary = layout.get("summary") if isinstance(layout.get("summary"), dict) else {}
    meta = summary.get("meta")
    if isinstance(meta, list) and any("manga" in str(m).lower() or "comic" in str(m).lower() for m in meta):
        return True
    for item in layout.get("items") or []:
        if not isinstance(item, dict):
            continue
        if item.get("label") == "text":
            return True
        if item.get("label") == "object" and _MANGA_PANEL_CAPTION_RE.match(str(item.get("caption") or "")):
            return True
    return False


def build_diptych_prompt(
    payload: dict,
    reference: dict,
    plan: dict,
    *,
    transparent_bg: bool = False,
) -> str:
    """Copy ``payload['moss']``, shift bboxes to diptych coords, wrap panels, and anonymize names."""
    layout = copy.deepcopy(payload.get("moss") or {})
    if not isinstance(layout, dict):
        return json.dumps(layout, ensure_ascii=False, separators=(",", ":"))

    pictures = [entry for entry in (reference.get("pictures") or []) if isinstance(entry, dict) and entry.get("asset")]
    n_pics = len(pictures)
    pic_by_name: dict[str, int] = {}
    anon_by_name: dict[str, str] = {}
    for idx, entry in enumerate(pictures, start=1):
        key = str(entry.get("name") or "").strip().casefold()
        if key and key not in pic_by_name:
            pic_by_name[key] = int(entry.get("picture") or idx)
            anon_by_name[key] = f"character_{len(anon_by_name) + 1}"

    side = plan["side"]
    total_w, total_h = plan["total_w"], plan["total_h"]
    cx, cy = total_w // 2, total_h // 2
    x0_m, y0_m, x1_m, y1_m = plan.get("gen_box") or plan["main_crop_box"]
    mx0, my0, mx1, my1 = x0_m - cx, y0_m - cy, x1_m - cx, y1_m - cy
    dx, dy = plan["dx"], plan["dy"]

    pic_desc = "Picture 1" if n_pics == 1 else f"Picture 1 through Picture {n_pics}"
    manga = _is_multi_panel_manga(layout)
    raw_items = [item for item in (layout.get("items") or []) if isinstance(item, dict)]
    has_multi_char = n_pics > 1 or sum(1 for item in raw_items if item.get("label") == "character") > 1
    isolated_subject = "isolated characters" if has_multi_char else "isolated character"

    if side == "left":
        ref_bbox = [-cy, -cx, cy, mx0]
        ref_pos_desc = "a narrow dark-framed vertical character reference strip along the left edge ending at a thick solid dark vertical divider line"
        if transparent_bg and not manga:
            main_pos_desc = (
                f"the main {isolated_subject} on a transparent background filling the right region "
                f"immediately from the dark divider edge, with no background scenery from {pic_desc}, "
                f"no extra divider, and no reference sheet inside it"
            )
        else:
            main_pos_desc = "the full-bleed main illustration filling the entire right region immediately from the dark divider edge with no white margin, no extra divider, and no reference sheet inside it"
        main_prefix = "PANEL 2 (right)."
        ref_panel_prefix = "PANEL 1 (left)."
        orient_meta = "side-by-side"
    else:
        ref_bbox = [-cy, -cx, my0, cx]
        ref_pos_desc = "a compact dark-framed horizontal character reference strip along the top edge ending at a thick solid dark horizontal divider line"
        if transparent_bg and not manga:
            main_pos_desc = (
                f"the main {isolated_subject} on a transparent background filling the lower region "
                f"immediately below the dark divider edge, with no background scenery from {pic_desc}, "
                f"no extra divider, and no reference sheet inside it"
            )
        else:
            main_pos_desc = "the full-bleed main illustration filling the entire lower region immediately below the dark divider edge with no white margin, no extra divider, and no reference sheet inside it"
        main_prefix = "PANEL 2 (bottom)."
        ref_panel_prefix = "PANEL 1 (top)."
        orient_meta = "top-and-bottom"

    shifted_items: list[dict] = []
    if manga:
        # Keep existing manga panels untouched; non-PANEL ref strip preserves manga panel spatial naming.
        shifted_items.append({
            "label": "object",
            "caption": (
                f"Dark-framed character reference strip ({ref_pos_desc}) showing {pic_desc}."
            ),
            "bbox": ref_bbox,
        })
    else:
        shifted_items.append({
            "label": "object",
            "caption": (
                f"{ref_panel_prefix} Dark-framed character reference strip displaying {pic_desc}."
            ),
            "bbox": ref_bbox,
        })
        orig_summary_caption = str((layout.get("summary") or {}).get("caption") or "").strip()
        _, body_summary = _split_leading_triggers(orig_summary_caption)
        if transparent_bg:
            panel2_lead = (
                f"{main_prefix} Main {isolated_subject} on transparent background "
                f"(ignore any background from {pic_desc}):"
            )
        else:
            panel2_lead = f"{main_prefix} Main full-bleed scene:"
        shifted_items.append({
            "label": "object",
            "caption": f"{panel2_lead} {body_summary or orig_summary_caption}".strip(),
            "bbox": [my0, mx0, my1, mx1],
        })

    marked = 0
    for item in raw_items:
        new_item = copy.deepcopy(item)
        bbox = new_item.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            by0, bx0, by1, bx1 = (int(round(float(v))) for v in bbox)
            sy0 = max(-cy, min(cy, by0 + dy))
            sx0 = max(-cx, min(cx, bx0 + dx))
            sy1 = max(-cy, min(cy, by1 + dy))
            sx1 = max(-cx, min(cx, bx1 + dx))
            if sy1 > sy0 and sx1 > sx0:
                new_item["bbox"] = [sy0, sx0, sy1, sx1]
        if new_item.get("label") == "character":
            raw_name = str(new_item.get("name") or "").strip()
            key = raw_name.casefold()
            if key:
                anon = anon_by_name.setdefault(key, f"character_{len(anon_by_name) + 1}")
                new_item["name"] = anon
            cap = _EXISTING_PICTURE_PREFIX_RE.sub("", str(new_item.get("caption") or "").strip()).strip()
            pic_num = pic_by_name.get(key)
            if pic_num:
                cap = f"Exact character from Picture {pic_num}: {cap}".strip()
                marked += 1
            if not manga:
                cap = f"{main_prefix} {cap}".strip()
            new_item["caption"] = cap
        shifted_items.append(new_item)

    summary = layout.setdefault("summary", {})
    if not isinstance(summary, dict):
        summary = {}
        layout["summary"] = summary
    orig_caption = str(summary.get("caption") or "").strip()
    triggers, body = _split_leading_triggers(orig_caption)
    lead = (
        f"Two-region layout with {ref_pos_desc} showing {pic_desc}, "
        f"and {main_pos_desc}."
    )
    if not marked and n_pics >= 1:
        lead += f" Depict the exact character from Picture 1."
    if manga:
        new_caption = f"{lead} {body}".strip()
    else:
        if transparent_bg and "transparent background" not in (body or "").lower():
            new_caption = f"{lead} {main_prefix} transparent background, {body}".strip()
        else:
            new_caption = f"{lead} {main_prefix} {body}".strip()
        summary["meta"] = ["full color", "anime style", "multi_panel", orient_meta]
        summary["canvas"] = "multi_panel"
    summary["caption"] = f"{triggers}, {new_caption}".strip(", ") if triggers else new_caption

    layout["items"] = shifted_items
    layout["bbox_coord_space"] = "abs_centralized"
    layout["bbox_format"] = "yxyx"
    layout["image_size"] = {"width": total_w, "height": total_h}
    return json.dumps(layout, ensure_ascii=False, separators=(",", ":"))


def prepare_diptych_inputs(payload: dict, reference: dict, asset_bytes_fn) -> tuple[list[Image.Image], list[torch.Tensor], dict]:
    """Decode Base64 reference assets (RGBA->white) and plan the diptych canvas."""
    pictures = [entry for entry in (reference.get("pictures") or []) if isinstance(entry, dict) and entry.get("asset")]
    pil_images: list[Image.Image] = []
    vl_tensors: list[torch.Tensor] = []
    for entry in pictures:
        asset = entry.get("asset")
        if not isinstance(asset, str) or asset not in (payload.get("assets") or {}):
            continue
        im = _decode_pil_rgb_white(asset_bytes_fn(payload, asset))
        pil_images.append(im)
        vl_tensors.append(_pil_to_comfy_tensor(im))

    workflow = payload.get("workflow") if isinstance(payload.get("workflow"), dict) else {}
    main_w = int(workflow.get("width") or 1024)
    main_h = int(workflow.get("height") or 1024)
    ref_mp = reference.get("megapixels", DEFAULT_REF_MP)
    side = reference.get("side", "auto")
    plan = plan_diptych_canvas([(im.width, im.height) for im in pil_images], main_w, main_h, ref_mp=ref_mp, side=side)
    return pil_images, vl_tensors, plan


def apply_diptych_model_options(model, *, shift: float = DEFAULT_SHIFT, main_norm=None):
    """Shallow model clone setting AuraFlow shift and optional spatial-LoRA main region.

    Never touches weight patches or LoRA caches.
    """
    import comfy.model_sampling

    m = model.clone()
    sampling_base = comfy.model_sampling.ModelSamplingDiscreteFlow
    sampling_type = comfy.model_sampling.CONST

    class _DiptychAuraFlow(sampling_base, sampling_type):
        pass

    model_sampling = _DiptychAuraFlow(model.model.model_config)
    model_sampling.set_parameters(shift=float(shift), multiplier=1.0)
    m.add_object_patch("model_sampling", model_sampling)
    if main_norm is not None:
        m.model_options = copy.copy(m.model_options)
        opts = copy.copy(m.model_options.get("transformer_options") or {})
        opts[DIPTYCH_SPATIAL_OPT_KEY] = tuple(float(v) for v in main_norm)
        m.model_options["transformer_options"] = opts
    return m


def strip_diptych_conditioning(conditioning):
    """Return a shallow copy of conditioning without private ``_soya_diptych_*`` keys."""
    if not isinstance(conditioning, list):
        return conditioning
    cleaned = []
    for entry in conditioning:
        if isinstance(entry, (list, tuple)) and len(entry) >= 2 and isinstance(entry[1], dict):
            meta = {k: v for k, v in entry[1].items() if not str(k).startswith("_soya_diptych_")}
            cleaned.append([entry[0], meta, *entry[2:]])
        else:
            cleaned.append(entry)
    return cleaned


def extract_diptych_meta(conditioning) -> dict:
    """Read private ``_soya_diptych_*`` entries from the first conditioning item."""
    if not isinstance(conditioning, list) or not conditioning:
        return {}
    entry = conditioning[0]
    if not (isinstance(entry, (list, tuple)) and len(entry) >= 2 and isinstance(entry[1], dict)):
        return {}
    return {k: v for k, v in entry[1].items() if str(k).startswith("_soya_diptych_")}


def crop_diptych_image(image: torch.Tensor, payload: dict, asset_bytes_fn) -> torch.Tensor:
    """Crop decoded diptych output (B, total_h, total_w, C) back to exact (B, main_h, main_w, C)."""
    workflow = payload.get("workflow") if isinstance(payload.get("workflow"), dict) else {}
    reference = workflow.get("reference")
    if not is_diptych_reference(reference):
        return image
    pictures = [entry for entry in (reference.get("pictures") or []) if isinstance(entry, dict) and entry.get("asset")]
    sizes: list[tuple[int, int]] = []
    assets = payload.get("assets") or {}
    for entry in pictures:
        asset = entry.get("asset")
        if isinstance(asset, str) and asset in assets:
            sizes.append(_peek_image_size(asset_bytes_fn(payload, asset)))
    if not sizes:
        return image
    main_w = int(workflow.get("width") or 1024)
    main_h = int(workflow.get("height") or 1024)
    plan = plan_diptych_canvas(
        sizes, main_w, main_h,
        ref_mp=reference.get("megapixels", DEFAULT_REF_MP),
        side=reference.get("side", "auto"),
    )
    h, w = int(image.shape[1]), int(image.shape[2])
    if (h, w) != (plan["total_h"], plan["total_w"]):
        return image
    x0, y0, x1, y1 = plan["main_crop_box"]
    cropped = image[:, y0:y1, x0:x1, :].contiguous()
    logging.info(
        "[MOSS:DIPTYCH] cropped %dx%d -> %dx%d (side=%s, layout=%s, fill=%.0f%%)",
        w, h, x1 - x0, y1 - y0, plan["side"], plan["layout"], plan["fill_ratio"] * 100.0,
    )
    return cropped
