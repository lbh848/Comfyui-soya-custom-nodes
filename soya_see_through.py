"""Soya See-through experimental layer decomposition node for ComfyUI.

Runs See-through (LayerDiff 3D + Marigold Depth) without touching sys.path or
sys.modules, supports bf16 (standard / block_swap / group_offload) and NF4
quantized checkpoints, and writes a structured layer bundle + layered PSD.
"""
from __future__ import annotations

import gc
import io
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

import comfy.model_management as mm
import comfy.utils
import folder_paths

from .soya_illustration_json_v2 import asset_bytes

from .third_party.see_through.blockswap import KDiffusionStableDiffusionXLPipelineBlockSwap
from .third_party.see_through.modules.layerdiffuse.diffusers_kdiffusion_sdxl import (
    KDiffusionStableDiffusionXLPipeline,
)
from .third_party.see_through.modules.layerdiffuse.layerdiff3d import UNetFrameConditionModel
from .third_party.see_through.modules.layerdiffuse.vae import TransparentVAE
from .third_party.see_through.modules.marigold import MarigoldDepthPipeline
from .third_party.see_through.utils.cv import (
    center_square_pad_resize,
    img_alpha_blending,
    smart_resize,
    validate_resolution,
)
from .third_party.see_through.utils.io_utils import save_psd
from .third_party.see_through.utils.torch_utils import seed_everything
from .third_party.see_through.utils.torchcv import cluster_inpaint_part

BODY_TAG_LIST_V3 = [
    "front hair",
    "back hair",
    "head",
    "neck",
    "neckwear",
    "topwear",
    "handwear",
    "bottomwear",
    "legwear",
    "footwear",
    "tail",
    "wings",
    "objects",
]

HEAD_TAG_LIST_V3 = [
    "headwear",
    "face",
    "irides",
    "eyebrow",
    "eyewhite",
    "eyelash",
    "eyewear",
    "ears",
    "earwear",
    "nose",
    "mouth",
]

VALID_BODY_PARTS_V2 = [
    "hair",
    "headwear",
    "face",
    "eyes",
    "eyewear",
    "ears",
    "earwear",
    "nose",
    "mouth",
    "neck",
    "neckwear",
    "topwear",
    "handwear",
    "bottomwear",
    "legwear",
    "footwear",
    "tail",
    "wings",
    "objects",
]

DEFAULT_DIRS = {
    "bf16": ("seethroughv0.0.2_layerdiff3d", "seethroughv0.0.1_marigold"),
    "nf4": ("seethroughv0.0.2_layerdiff3d_nf4", "seethroughv0.0.1_marigold_nf4"),
}

_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9._-]+")

folder_paths.add_model_folder_path(
    "SeeThrough", os.path.join(folder_paths.models_dir, "SeeThrough")
)


def _safe_segment(value: str, fallback: str) -> str:
    cleaned = _SAFE_SEGMENT_RE.sub("_", str(value or "").strip()).strip("._-")
    return cleaned[:96] if cleaned else fallback


def _resolve_local_model_dir(dir_name: str, fallback_name: str) -> Path:
    raw = str(dir_name or "").strip() or fallback_name
    candidates = [raw]
    if "/" in raw:
        candidates.append(raw.rsplit("/", 1)[-1])
    if fallback_name not in candidates:
        candidates.append(fallback_name)

    bases = [Path(p) for p in folder_paths.get_folder_paths("SeeThrough")]
    for base in bases:
        for cand in candidates:
            path = (base / cand).resolve()
            try:
                path.relative_to(base.resolve())
            except ValueError:
                continue
            if (path / "model_index.json").is_file():
                return path

    expected = bases[0] / raw if bases else Path("models/SeeThrough") / raw
    raise FileNotFoundError(
        f"See-through model directory not found: {expected} "
        "(Install the experimental See-through workflow in 워크플로우 관리 → 실험적 first.)"
    )


def _cast_non_quantized_params(module, dtype: torch.dtype) -> None:
    if module is None:
        return
    for param in module.parameters():
        if param.is_floating_point() and param.dtype != dtype:
            if not hasattr(param, "quant_state"):
                param.data = param.data.to(dtype=dtype)
    for buf in module.buffers():
        if buf.is_floating_point() and buf.dtype != dtype:
            buf.data = buf.data.to(dtype=dtype)


def _effective_memory_mode(precision: str, requested: str) -> str:
    if requested in ("standard", "block_swap", "group_offload"):
        if precision == "nf4" and requested == "block_swap":
            return "standard"
        return requested
    # auto
    if precision == "nf4":
        return "standard"
    if torch.cuda.is_available():
        total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if total_gb < 14.5:
            return "block_swap"
    return "standard"


def _crop_head(img: np.ndarray, xywh: list[int]) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    x, y, w, h = xywh
    ih, iw = img.shape[:2]
    x1, y1, x2, y2 = x, y, x + w, y + h
    if w < iw // 2:
        px = min(iw - x - w, x, w // 5)
        x1 = min(max(x - px, 0), iw)
        x2 = min(max(x + w + px, 0), iw)
    if h < ih // 2:
        py = min(ih - y - h, y, h // 5)
        y2 = min(max(y + h + py, 0), ih)
        y1 = min(max(y - py, 0), ih)
    x1 = max(0, min(iw, x1))
    x2 = max(x1, min(iw, x2))
    y1 = max(0, min(ih, y1))
    y2 = max(y1, min(ih, y2))
    return img[y1:y2, x1:x2], (x1, y1, x2, y2)


def _label_lr_split(labels, stats, id1: int, id2: int):
    label1 = (labels == id1).astype(np.uint8) * 255
    label2 = (labels == id2).astype(np.uint8) * 255
    stats1, stats2 = stats[id1], stats[id2]
    x1 = stats[id1][0] + stats[id1][2] / 2
    x2 = stats[id2][0] + stats[id2][2] / 2
    if x2 < x1:
        return label2, label1, stats2, stats1
    return label1, label2, stats1, stats2


def _process_cuts(img, depth, src_xyxy, tgt_bbox, mask=None):
    tx1, ty1, tw, th = tgt_bbox[:4]
    tx2 = tx1 + tw
    ty2 = ty1 + th
    sub_img = img[ty1:ty2, tx1:tx2].copy()
    sub_depth = depth[ty1:ty2, tx1:tx2].copy()
    depth_median = 1.0
    if mask is not None:
        m = (mask[ty1:ty2, tx1:tx2].copy() > 15).astype(np.uint8)
        ksize = 1
        element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ksize + 1, 2 * ksize + 1), (ksize, ksize))
        m = cv2.dilate(m, element)
        sub_img[..., -1] *= m
        sub_depth = 1.0 - (1.0 - sub_depth) * m
        if np.any(m > 0):
            vals = sub_depth[m > 0]
            finite = vals[np.isfinite(vals)]
            if finite.size > 0:
                depth_median = float(np.median(finite))
    else:
        alpha_mask = sub_img[..., -1] > 10
        if np.any(alpha_mask):
            vals = sub_depth[alpha_mask]
            finite = vals[np.isfinite(vals)]
            if finite.size > 0:
                depth_median = float(np.median(finite))
    fxyxy = [int(tx1 + src_xyxy[0]), int(ty1 + src_xyxy[1]), int(tx2 + src_xyxy[0]), int(ty2 + src_xyxy[1])]
    return sub_img, sub_depth, fxyxy, depth_median


def _part_lr_split(tag: str, part_info: dict[str, Any]) -> dict[str, dict[str, Any]]:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        part_info["mask"].astype(np.uint8) * 255, connectivity=8
    )
    if len(stats) <= 2:
        return {tag: part_info}
    stats_arr = np.array(stats)
    stats_order = np.argsort(stats_arr[..., -1])[::-1][1:]
    if len(stats_order) < 2:
        return {tag: part_info}
    arml_mask, armr_mask, statsl, statsr = _label_lr_split(labels, stats_arr, int(stats_order[0]), int(stats_order[1]))
    out: dict[str, dict[str, Any]] = {}
    img_r, depth_r, xyxy_r, dm_r = _process_cuts(
        part_info["img"], part_info["depth"], part_info["xyxy"], statsl, mask=arml_mask
    )
    out[f"{tag}-r"] = {"img": img_r, "xyxy": xyxy_r, "depth": depth_r, "depth_median": dm_r, "tag": f"{tag}-r"}
    img_l, depth_l, xyxy_l, dm_l = _process_cuts(
        part_info["img"], part_info["depth"], part_info["xyxy"], statsr, mask=armr_mask
    )
    out[f"{tag}-l"] = {"img": img_l, "xyxy": xyxy_l, "depth": depth_l, "depth_median": dm_l, "tag": f"{tag}-l"}
    return out


def _finalize_part(tag: str, part_dict: dict[str, Any]) -> dict[str, Any] | None:
    img = part_dict["img"]
    depth = part_dict["depth"]
    mask = img[..., -1] > 10
    if not np.any(mask):
        return None
    nz = cv2.findNonZero(mask.astype(np.uint8))
    if nz is None:
        return None
    cx1, cy1, cw, ch = cv2.boundingRect(nz)
    if cw <= 0 or ch <= 0:
        return None
    cx2, cy2 = cx1 + cw, cy1 + ch
    cropped_img = img[cy1:cy2, cx1:cx2].copy()
    cropped_depth = depth[cy1:cy2, cx1:cx2].copy()
    cropped_mask = cropped_img[..., -1] > 10
    vals = cropped_depth[cropped_mask]
    finite = vals[np.isfinite(vals)]
    depth_median = float(np.median(finite)) if finite.size > 0 else 1.0
    if not np.isfinite(depth_median):
        depth_median = 1.0

    if "xyxy" in part_dict:
        ox, oy = int(part_dict["xyxy"][0]), int(part_dict["xyxy"][1])
        xyxy = [ox + int(cx1), oy + int(cy1), ox + int(cx2), oy + int(cy2)]
    else:
        xyxy = [int(cx1), int(cy1), int(cx2), int(cy2)]

    depth_u8 = np.round(np.clip(np.nan_to_num(cropped_depth, nan=1.0), 0.0, 1.0) * 255.0).astype(np.uint8)
    return {
        "tag": tag,
        "layer_name": tag,
        "img": cropped_img,
        "depth": depth_u8,
        "depth_median": depth_median,
        "xyxy": xyxy,
    }


SEETHROUGH_SCHEMA = "soya.seethrough.v1"


def _decode_prompt_json_rgba(prompt_json: str) -> np.ndarray:
    payload = json.loads(prompt_json)
    if not isinstance(payload, dict) or payload.get("schema") != SEETHROUGH_SCHEMA:
        raise ValueError(f"Expected a {SEETHROUGH_SCHEMA} JSON request.")
    asset = payload.get("image")
    if not isinstance(asset, dict) or not all(k in asset for k in ("encoding", "data", "sha256")):
        raise ValueError("See-through JSON request requires image.encoding, image.data, and image.sha256.")
    raw = asset_bytes({"assets": {"image": asset}}, "image")
    with Image.open(io.BytesIO(raw)) as source:
        rgba = ImageOps.exif_transpose(source).convert("RGBA")
        return np.array(rgba, dtype=np.uint8)


def _tensor_to_rgba(image: torch.Tensor, mask: torch.Tensor | None = None) -> np.ndarray:
    arr = image[0].detach().cpu().numpy()
    arr = np.clip(arr * 255.0, 0, 255).round().astype(np.uint8)
    h, w = arr.shape[:2]
    if arr.shape[2] >= 4:
        rgba = arr[..., :4].copy()
    else:
        alpha = np.full((h, w, 1), 255, dtype=np.uint8)
        rgba = np.concatenate([arr[..., :3], alpha], axis=-1)

    if mask is not None:
        m = mask[0].detach().cpu().numpy() if mask.ndim == 3 else mask.detach().cpu().numpy()
        if m.shape[:2] != (h, w):
            m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        # ComfyUI LoadImage outputs inverted alpha in MASK (0 = opaque, 1 = transparent)
        if np.any(m > 1e-3) and np.any(m < 1.0 - 1e-3):
            alpha_u8 = np.clip((1.0 - m) * 255.0, 0, 255).round().astype(np.uint8)
            rgba[..., 3] = alpha_u8
    return rgba


def _run_layerdiff_stage(
    *,
    input_img: np.ndarray,
    model_dir: Path,
    precision: str,
    memory_mode: str,
    resolution: int,
    steps: int,
    seed: int,
    pbar: comfy.utils.ProgressBar,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    use_nf4 = precision == "nf4"
    use_blockswap = (not use_nf4) and memory_mode == "block_swap"
    use_group_offload = memory_mode == "group_offload"

    pipe_cls = KDiffusionStableDiffusionXLPipelineBlockSwap if use_blockswap else KDiffusionStableDiffusionXLPipeline
    unet = UNetFrameConditionModel.from_pretrained(str(model_dir), subfolder="unet", local_files_only=True)
    trans_vae = TransparentVAE.from_pretrained(str(model_dir), subfolder="trans_vae", local_files_only=True)
    pipeline = pipe_cls.from_pretrained(
        str(model_dir),
        trans_vae=trans_vae,
        unet=unet,
        scheduler=None,
        local_files_only=True,
    )

    try:
        if use_nf4:
            pipeline.vae.to(dtype=torch.bfloat16, device="cuda")
            pipeline.trans_vae.to(dtype=torch.bfloat16, device="cuda")
            _cast_non_quantized_params(pipeline.unet, torch.bfloat16)
            _cast_non_quantized_params(pipeline.text_encoder, torch.bfloat16)
            _cast_non_quantized_params(pipeline.text_encoder_2, torch.bfloat16)
            if use_group_offload and hasattr(pipeline, "enable_group_offload"):
                pipeline.enable_group_offload("cuda", num_blocks_per_group=1)
        elif use_blockswap:
            pipeline.enable_blockswap("cuda")
        else:
            pipeline.vae.to(dtype=torch.bfloat16, device="cuda")
            pipeline.trans_vae.to(dtype=torch.bfloat16, device="cuda")
            pipeline.unet.to(dtype=torch.bfloat16, device="cuda")
            pipeline.text_encoder.to(dtype=torch.bfloat16, device="cuda")
            pipeline.text_encoder_2.to(dtype=torch.bfloat16, device="cuda")
            if use_group_offload and hasattr(pipeline, "enable_group_offload"):
                pipeline.enable_group_offload("cuda", num_blocks_per_group=1)

        pipeline.cache_tag_embeds()
        pipeline.set_progress_bar_config(disable=True)

        fullpage, pad_size, pad_pos = center_square_pad_resize(input_img, resolution, return_pad_info=True)
        scale = pad_size[0] / resolution
        gen_device = "cuda" if torch.cuda.is_available() else "cpu"
        rng = torch.Generator(device=gen_device).manual_seed(seed)

        layer_dict: dict[str, np.ndarray] = {}
        tag_version = pipeline.unet.get_tag_version() if hasattr(pipeline.unet, "get_tag_version") else "v3"
        pbar.update(1)

        if tag_version == "v2":
            out = pipeline(
                strength=1.0,
                num_inference_steps=steps,
                batch_size=1,
                generator=rng,
                guidance_scale=1.0,
                prompt=VALID_BODY_PARTS_V2,
                negative_prompt="",
                fullpage=fullpage,
            )
            for rst, tag in zip(out.images, VALID_BODY_PARTS_V2):
                layer_dict[tag] = rst
            pbar.update(2)
        else:
            body_out = pipeline(
                strength=1.0,
                num_inference_steps=steps,
                batch_size=1,
                generator=rng,
                guidance_scale=1.0,
                prompt=BODY_TAG_LIST_V3,
                negative_prompt="",
                fullpage=fullpage,
                group_index=0,
            )
            for rst, tag in zip(body_out.images, BODY_TAG_LIST_V3):
                layer_dict[tag] = rst
            pbar.update(1)

            head_img = body_out.images[2]
            head_nz = cv2.findNonZero((head_img[..., -1] > 15).astype(np.uint8))
            if head_nz is not None:
                hx0, hy0, hw0, hh0 = cv2.boundingRect(head_nz)
                hx = int(hx0 * scale) - pad_pos[0]
                hy = int(hy0 * scale) - pad_pos[1]
                hw = int(hw0 * scale)
                hh = int(hh0 * scale)
                input_head, (hx1, hy1, _hx2, _hy2) = _crop_head(input_img, [hx, hy, hw, hh])
                if input_head.size > 0 and input_head.shape[0] >= 8 and input_head.shape[1] >= 8:
                    hx1_s = int(hx1 / scale + pad_pos[0] / scale)
                    hy1_s = int(hy1 / scale + pad_pos[1] / scale)
                    ih, iw = input_head.shape[:2]
                    head_sq, h_pad_size, h_pad_pos = center_square_pad_resize(
                        input_head, resolution, return_pad_info=True
                    )
                    head_out = pipeline(
                        strength=1.0,
                        num_inference_steps=steps,
                        batch_size=1,
                        generator=rng,
                        guidance_scale=1.0,
                        prompt=HEAD_TAG_LIST_V3,
                        negative_prompt="",
                        fullpage=head_sq,
                        group_index=1,
                    )
                    canvas = np.zeros((resolution, resolution, 4), dtype=np.uint8)
                    py1, py2, px1, px2 = (
                        np.array([h_pad_pos[1], h_pad_pos[1] + ih, h_pad_pos[0], h_pad_pos[0] + iw]) / scale
                    ).astype(np.int64)
                    scale_size = (max(1, int(h_pad_size[0] / scale)), max(1, int(h_pad_size[1] / scale)))
                    for rst, tag in zip(head_out.images, HEAD_TAG_LIST_V3):
                        resized = smart_resize(rst, scale_size)[py1:py2, px1:px2]
                        full = canvas.copy()
                        th = min(resized.shape[0], resolution - hy1_s)
                        tw = min(resized.shape[1], resolution - hx1_s)
                        if th > 0 and tw > 0 and hy1_s >= 0 and hx1_s >= 0:
                            full[hy1_s : hy1_s + th, hx1_s : hx1_s + tw] = resized[:th, :tw]
                        layer_dict[tag] = full
            pbar.update(1)
        return layer_dict, fullpage
    finally:
        if hasattr(pipeline, "disable_blockswap"):
            try:
                pipeline.disable_blockswap()
            except Exception:
                pass
        del pipeline, unet, trans_vae
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _run_marigold_stage(
    *,
    layer_dict: dict[str, np.ndarray],
    fullpage: np.ndarray,
    model_dir: Path,
    precision: str,
    memory_mode: str,
    depth_resolution: int,
    seed: int,
    pbar: comfy.utils.ProgressBar,
) -> dict[str, np.ndarray]:
    use_nf4 = precision == "nf4"
    use_group_offload = memory_mode == "group_offload"

    src_h, src_w = fullpage.shape[:2]
    res_depth = [src_h, src_w] if depth_resolution <= 0 else depth_resolution
    res_depth = validate_resolution(res_depth)
    src_rescaled = res_depth[0] != src_h or res_depth[1] != src_w

    unet = UNetFrameConditionModel.from_pretrained(
        str(model_dir),
        subfolder="unet",
        local_files_only=True,
        **({"torch_dtype": torch.bfloat16} if use_nf4 else {}),
    )
    marigold_pipe = MarigoldDepthPipeline.from_pretrained(
        str(model_dir),
        unet=unet,
        local_files_only=True,
        **({"torch_dtype": torch.bfloat16} if use_nf4 else {}),
    )

    try:
        if use_nf4:
            marigold_pipe.vae.to(device="cuda", dtype=torch.bfloat16)
            marigold_pipe.unet.to(device="cuda")
            _cast_non_quantized_params(marigold_pipe.unet, torch.bfloat16)
            if not getattr(marigold_pipe.text_encoder, "is_quantized", False) and not getattr(
                marigold_pipe.text_encoder, "quantization_method", None
            ):
                marigold_pipe.text_encoder.to(device="cuda")
            _cast_non_quantized_params(marigold_pipe.text_encoder, torch.bfloat16)
        else:
            marigold_pipe.to(device="cuda", dtype=torch.bfloat16)
        if use_group_offload and hasattr(marigold_pipe, "enable_group_offload"):
            marigold_pipe.enable_group_offload("cuda", num_blocks_per_group=1)
        marigold_pipe.cache_tag_embeds()
        marigold_pipe.set_progress_bar_config(disable=True)

        img_list: list[np.ndarray] = []
        empty_array = np.zeros((src_h, src_w, 4), dtype=np.uint8)
        blended_alpha = np.zeros((src_h, src_w), dtype=np.float32)
        compose_list = {
            "eyes": ["eyewhite", "irides", "eyelash", "eyebrow"],
            "hair": ["back hair", "front hair"],
        }

        for tag in VALID_BODY_PARTS_V2:
            if tag in layer_dict:
                tag_arr = layer_dict[tag].copy()
                tag_arr[..., -1][tag_arr[..., -1] < 15] = 0
                img_list.append(tag_arr)
            else:
                img_list.append(empty_array)

        compose_dict: dict[str, dict[str, list[Any]]] = {}
        for comp_tag, sub_tags in compose_list.items():
            imlist: list[np.ndarray] = []
            taglist: list[str] = []
            for sub_tag in sub_tags:
                if sub_tag in layer_dict:
                    sub_arr = layer_dict[sub_tag].copy()
                    sub_arr[..., -1][sub_arr[..., -1] < 15] = 0
                    imlist.append(sub_arr)
                    taglist.append(sub_tag)
            if imlist:
                composed = img_alpha_blending(imlist, premultiplied=False, final_size=(src_h, src_w))
                img_list[VALID_BODY_PARTS_V2.index(comp_tag)] = composed
                compose_dict[comp_tag] = {"taglist": taglist, "imlist": imlist}

        for img in img_list:
            blended_alpha += img[..., -1].astype(np.float32) / 255.0

        fullpage_for_depth = fullpage.copy()
        fullpage_for_depth[..., -1] = np.clip(blended_alpha, 0.0, 1.0).__mul__(255.0).astype(np.uint8)
        img_list.append(fullpage_for_depth)

        img_list_input = [smart_resize(im, res_depth) for im in img_list] if src_rescaled else img_list

        seed_everything(seed)
        gen_device = "cuda" if torch.cuda.is_available() else "cpu"
        gen = torch.Generator(device=gen_device).manual_seed(seed)
        pipe_out = marigold_pipe(
            color_map=None,
            img_list=img_list_input,
            generator=gen,
        )
        depths = pipe_out.depth_tensor.to(device="cpu", dtype=torch.float32).numpy()
        if depths.ndim == 2:
            depths = depths[None]

        depth_pred: list[np.ndarray] = []
        for d in depths:
            d = np.nan_to_num(d.astype(np.float32), nan=1.0)
            if src_rescaled:
                d = smart_resize(d, (src_h, src_w)).astype(np.float32)
            depth_pred.append(np.clip(d, 0.0, 1.0))

        depth_map: dict[str, np.ndarray] = {}
        for idx, depth in enumerate(depth_pred[: len(VALID_BODY_PARTS_V2)]):
            tag = VALID_BODY_PARTS_V2[idx]
            if tag in compose_dict:
                seen_mask = np.zeros((src_h, src_w), dtype=bool)
                for sub_tag, sub_im in zip(
                    compose_dict[tag]["taglist"][::-1],
                    compose_dict[tag]["imlist"][::-1],
                ):
                    mask_local = sub_im[..., -1] > 15
                    mask_invis = np.bitwise_and(seen_mask, mask_local)
                    depth_local = np.ones((src_h, src_w), dtype=np.float32)
                    depth_local[mask_local] = depth[mask_local]
                    if np.any(mask_invis):
                        vis_mask = np.bitwise_and(mask_local, np.bitwise_not(mask_invis))
                        if np.any(vis_mask):
                            vals = depth[vis_mask]
                            finite = vals[np.isfinite(vals)]
                            if finite.size > 0:
                                depth_local[mask_invis] = float(np.median(finite))
                    seen_mask = np.bitwise_or(seen_mask, mask_local)
                    depth_map[sub_tag] = depth_local
            else:
                depth_map[tag] = depth
        pbar.update(1)
        return depth_map
    finally:
        del marigold_pipe, unet
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _remove_small_components(mask_bin: np.ndarray, min_area: int) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_bin.astype(np.uint8), connectivity=8)
    if num_labels <= 1:
        return mask_bin.astype(bool)
    keep = np.zeros(mask_bin.shape, dtype=bool)
    for lbl in range(1, num_labels):
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_area:
            keep |= labels == lbl
    return keep


def _split_garment_front_back(
    tag: str,
    part_info: dict[str, Any],
    tag2pinfo: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]] | None:
    """Split a wrap-around garment (e.g. cape + front flap) into front/back layers using Marigold depth.

    Only activates when the garment has significant pixel area strictly in front of overlapping
    limbs/body parts AND strictly behind overlapping limbs/body parts.
    """
    img = part_info["img"]
    h, w = img.shape[:2]
    g_mask = part_info["mask"]
    g_depth = np.nan_to_num(part_info["depth"].astype(np.float32), nan=1.0)

    occluder_bases = ("legwear", "handwear", "footwear", "bottomwear", "topwear")
    occ_depth = np.full((h, w), np.inf, dtype=np.float32)
    occ_mask = np.zeros((h, w), dtype=bool)
    occluders: list[tuple[str, np.ndarray, np.ndarray]] = []
    for otag, oinfo in tag2pinfo.items():
        if otag == tag or otag.split("-")[0] not in occluder_bases:
            continue
        om = oinfo.get("mask")
        if om is None or om.shape != (h, w) or not np.any(om & g_mask):
            continue
        od = np.nan_to_num(oinfo["depth"].astype(np.float32), nan=1.0)
        occluders.append((otag, om, od))
        better = om & (od < occ_depth)
        occ_depth[better] = od[better]
        occ_mask |= om

    ov_mask = g_mask & occ_mask
    if not np.any(ov_mask):
        return None

    diff = g_depth - occ_depth
    front_ov = ov_mask & (diff < -0.015)
    back_ov = ov_mask & (diff > 0.015)
    min_ov_pixels = max(250, int(0.004 * np.count_nonzero(g_mask)))
    if int(np.count_nonzero(front_ov)) < min_ov_pixels or int(np.count_nonzero(back_ov)) < min_ov_pixels:
        return None

    front_d = float(np.median(g_depth[front_ov]))
    back_d = float(np.median(g_depth[back_ov]))
    if back_d - front_d < 0.025:
        return None

    thresh = 0.5 * (front_d + back_d)
    raw_front = g_mask & np.where(ov_mask, g_depth < occ_depth, g_depth < thresh)

    # Smooth boundary and reassign tiny specks so no garment pixels are dropped
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    front_clean = cv2.morphologyEx(raw_front.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    front_clean = cv2.morphologyEx(front_clean, cv2.MORPH_OPEN, kernel)
    front_mask = (front_clean > 0) & g_mask
    front_mask = _remove_small_components(front_mask, 150)
    back_mask = g_mask & (~front_mask)
    small_back = back_mask & (~_remove_small_components(back_mask, 150))
    front_mask |= small_back
    back_mask = g_mask & (~front_mask)

    if int(np.count_nonzero(front_mask)) < min_ov_pixels or int(np.count_nonzero(back_mask)) < min_ov_pixels:
        return None

    # Soft anti-aliased edge; slightly dilate back layer under front seam to avoid 2.5D parallax gaps
    front_soft = cv2.GaussianBlur(front_mask.astype(np.float32), (3, 3), sigmaX=0.7, sigmaY=0.7)
    front_img = img.copy()
    front_img[..., 3] = np.round(img[..., 3].astype(np.float32) * front_soft).astype(np.uint8)

    seam_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    back_underlap = (cv2.dilate(back_mask.astype(np.uint8), seam_kernel) > 0) & g_mask
    back_soft = cv2.GaussianBlur(back_underlap.astype(np.float32), (3, 3), sigmaX=0.7, sigmaY=0.7)
    back_img = img.copy()
    back_img[..., 3] = np.round(img[..., 3].astype(np.float32) * back_soft).astype(np.uint8)

    front_occ_tags: list[str] = []
    back_occ_tags: list[str] = []
    for otag, om, _od in occluders:
        if int(np.count_nonzero(front_ov & om)) >= 120:
            front_occ_tags.append(otag)
        if int(np.count_nonzero(back_ov & om)) >= 120:
            back_occ_tags.append(otag)

    split_parts = {
        f"{tag}-front": {
            "tag": f"{tag}-front",
            "img": front_img,
            "depth": g_depth.copy(),
            "mask": front_img[..., 3] > 10,
            "xyxy": list(part_info["xyxy"]),
        },
        f"{tag}-back": {
            "tag": f"{tag}-back",
            "img": back_img,
            "depth": g_depth.copy(),
            "mask": back_img[..., 3] > 10,
            "xyxy": list(part_info["xyxy"]),
        },
    }
    constraints = {
        "front_tag": f"{tag}-front",
        "back_tag": f"{tag}-back",
        "front_occluders": front_occ_tags,
        "back_occluders": back_occ_tags,
    }
    return split_parts, constraints


def _assemble_parts(
    *,
    layer_dict: dict[str, np.ndarray],
    depth_map: dict[str, np.ndarray],
    fullpage: np.ndarray,
    tblr_split: bool,
    garment_fb_split: bool = False,
) -> list[dict[str, Any]]:
    h, w = fullpage.shape[:2]
    tag2pinfo: dict[str, dict[str, Any]] = {}
    for tag, img in layer_dict.items():
        if tag == "head":
            continue
        mask = img[..., -1] > 10
        if not np.any(mask):
            continue
        depth = depth_map.get(tag)
        if depth is None:
            depth = np.ones((h, w), dtype=np.float32)
        tag2pinfo[tag] = {
            "tag": tag,
            "img": img.copy(),
            "depth": depth.copy(),
            "mask": mask,
            "xyxy": [0, 0, w, h],
        }

    garment_constraints: list[dict[str, Any]] = []
    if garment_fb_split:
        for gtag in ("topwear", "bottomwear"):
            if gtag not in tag2pinfo:
                continue
            res = _split_garment_front_back(gtag, tag2pinfo[gtag], tag2pinfo)
            if res is not None:
                split_parts, constraints = res
                tag2pinfo.pop(gtag)
                tag2pinfo.update(split_parts)
                garment_constraints.append(constraints)

    if tblr_split:
        for split_tag in ("handwear", "eyewhite", "irides", "eyelash", "eyebrow", "ears"):
            if split_tag in tag2pinfo:
                part_info = tag2pinfo.pop(split_tag)
                tag2pinfo.update(_part_lr_split(split_tag, part_info))
        if "hair" in tag2pinfo:
            part_info = tag2pinfo.pop("hair")
            try:
                parts = cluster_inpaint_part(
                    depth=part_info["depth"],
                    mask=part_info["mask"],
                    img=part_info["img"],
                    inpaint="cv2",
                )
                if len(parts) >= 2:
                    parts.sort(key=lambda x: float(x.get("depth_median", 1.0)))
                    tag2pinfo["front hair"] = {**parts[0], "xyxy": part_info["xyxy"], "tag": "front hair"}
                    tag2pinfo["back hair"] = {**parts[1], "xyxy": part_info["xyxy"], "tag": "back hair"}
                else:
                    tag2pinfo["hair"] = part_info
            except Exception:
                tag2pinfo["hair"] = part_info

    for crisp_tag in ("nose", "mouth"):
        if crisp_tag in tag2pinfo:
            xyxy = tag2pinfo[crisp_tag]["xyxy"]
            tag2pinfo[crisp_tag]["img"][..., :3] = fullpage[xyxy[1] : xyxy[3], xyxy[0] : xyxy[2], :3]

    finalized: dict[str, dict[str, Any]] = {}
    for tag, part in tag2pinfo.items():
        done = _finalize_part(tag, part)
        if done is not None:
            finalized[tag] = done

    # Keep facial features in front of face and ears behind face
    if "face" in finalized:
        face_d = finalized["face"]["depth_median"]
        for front_tag in (
            "nose",
            "mouth",
            "eyes",
            "eyewhite",
            "eyewhite-l",
            "eyewhite-r",
            "irides",
            "irides-l",
            "irides-r",
            "eyelash",
            "eyelash-l",
            "eyelash-r",
            "eyebrow",
            "eyebrow-l",
            "eyebrow-r",
        ):
            if front_tag in finalized and finalized[front_tag]["depth_median"] >= face_d:
                finalized[front_tag]["depth_median"] = face_d - 0.002
        for back_tag in ("ears", "ears-l", "ears-r"):
            if back_tag in finalized and finalized[back_tag]["depth_median"] <= face_d:
                finalized[back_tag]["depth_median"] = face_d + 0.002
        if "back hair" in finalized and finalized["back hair"]["depth_median"] <= face_d:
            finalized["back hair"]["depth_median"] = max(face_d + 0.05, 0.95)
        if "front hair" in finalized and finalized["front hair"]["depth_median"] >= face_d:
            finalized["front hair"]["depth_median"] = face_d - 0.02

    # Ensure eye stacking: eyewhite < irides < eyelash < eyebrow (smaller depth = closer to camera)
    for suffix in ("", "-l", "-r"):
        ew = finalized.get(f"eyewhite{suffix}")
        ir = finalized.get(f"irides{suffix}")
        el = finalized.get(f"eyelash{suffix}")
        eb = finalized.get(f"eyebrow{suffix}")
        if ew and ir and ir["depth_median"] >= ew["depth_median"]:
            ir["depth_median"] = ew["depth_median"] - 0.0005
        if ir and el and el["depth_median"] >= ir["depth_median"]:
            el["depth_median"] = ir["depth_median"] - 0.0005
        if el and eb and eb["depth_median"] >= el["depth_median"]:
            eb["depth_median"] = el["depth_median"] - 0.0005

    # Enforce depth ordering for front/back split garments relative to overlapping limbs
    for gc_item in garment_constraints:
        f_part = finalized.get(gc_item["front_tag"])
        b_part = finalized.get(gc_item["back_tag"])
        if f_part and gc_item["front_occluders"]:
            occ_depths = [
                finalized[k]["depth_median"]
                for k in finalized
                if k.split("-")[0] in gc_item["front_occluders"]
            ]
            if occ_depths:
                min_occ = min(occ_depths)
                if f_part["depth_median"] >= min_occ:
                    f_part["depth_median"] = min_occ - 0.005
        if b_part and gc_item["back_occluders"]:
            occ_depths = [
                finalized[k]["depth_median"]
                for k in finalized
                if k.split("-")[0] in gc_item["back_occluders"]
            ]
            if occ_depths:
                max_occ = max(occ_depths)
                if b_part["depth_median"] <= max_occ:
                    b_part["depth_median"] = max_occ + 0.005
            back_hair = finalized.get("back hair")
            if back_hair and b_part["depth_median"] >= back_hair["depth_median"]:
                b_part["depth_median"] = max(max_occ + 0.002 if occ_depths else 0.9, back_hair["depth_median"] - 0.005)

    ordered = sorted(
        finalized.values(),
        key=lambda item: float(item["depth_median"]) if np.isfinite(item["depth_median"]) else 1.0,
        reverse=True,
    )
    return ordered


class SoyaSeeThroughDecompose_mdsoya:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt_json": ("STRING", {"default": "", "multiline": True}),
                "model_precision": (["bf16", "nf4"], {"default": "bf16"}),
                "layerdiff_dir": ("STRING", {"default": "seethroughv0.0.2_layerdiff3d"}),
                "depth_dir": ("STRING", {"default": "seethroughv0.0.1_marigold"}),
                "resolution": ("INT", {"default": 1280, "min": 512, "max": 2048, "step": 64}),
                "depth_resolution": ("INT", {"default": 768, "min": 384, "max": 1280, "step": 64}),
                "steps": ("INT", {"default": 30, "min": 10, "max": 50}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2147483647}),
                "memory_mode": (["auto", "standard", "block_swap", "group_offload"], {"default": "auto"}),
                "tblr_split": ("BOOLEAN", {"default": True}),
                "job_id": ("STRING", {"default": ""}),
            },
            "optional": {
                "image": ("IMAGE",),
                "mask": ("MASK",),
                "garment_fb_split": ("BOOLEAN", {"default": False}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("preview", "result_json")
    FUNCTION = "decompose"
    CATEGORY = "Soya/Experimental"
    OUTPUT_NODE = True

    def decompose(
        self,
        prompt_json: str = "",
        model_precision: str = "bf16",
        layerdiff_dir: str = "seethroughv0.0.2_layerdiff3d",
        depth_dir: str = "seethroughv0.0.1_marigold",
        resolution: int = 1280,
        depth_resolution: int = 768,
        steps: int = 30,
        seed: int = 42,
        memory_mode: str = "auto",
        tblr_split: bool = True,
        job_id: str = "",
        image: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        garment_fb_split: bool = False,
    ):
        if isinstance(prompt_json, str) and prompt_json.strip():
            input_rgba = _decode_prompt_json_rgba(prompt_json)
            del prompt_json
        elif image is not None:
            input_rgba = _tensor_to_rgba(image, mask=mask)
        else:
            raise ValueError(
                "Provide a soya.seethrough.v1 JSON payload in prompt_json or connect an IMAGE input."
            )

        precision = "nf4" if str(model_precision).lower() == "nf4" else "bf16"
        default_ld, default_dp = DEFAULT_DIRS[precision]
        ld_path = _resolve_local_model_dir(layerdiff_dir, default_ld)
        dp_path = _resolve_local_model_dir(depth_dir, default_dp)
        eff_mem = _effective_memory_mode(precision, str(memory_mode).lower())

        # Free ComfyUI cached models before loading See-through pipelines
        mm.unload_all_models()
        mm.soft_empty_cache()

        pbar = comfy.utils.ProgressBar(5)
        seed_everything(int(seed))

        print(
            f"[Soya:SeeThrough] Starting decomposition: precision={precision}, "
            f"memory_mode={eff_mem}, res={resolution}, depth_res={depth_resolution}, steps={steps}",
            flush=True,
        )

        layer_dict, fullpage = _run_layerdiff_stage(
            input_img=input_rgba,
            model_dir=ld_path,
            precision=precision,
            memory_mode=eff_mem,
            resolution=int(resolution),
            steps=int(steps),
            seed=int(seed),
            pbar=pbar,
        )
        depth_map = _run_marigold_stage(
            layer_dict=layer_dict,
            fullpage=fullpage,
            model_dir=dp_path,
            precision=precision,
            memory_mode=eff_mem,
            depth_resolution=int(depth_resolution),
            seed=int(seed),
            pbar=pbar,
        )

        ordered_parts = _assemble_parts(
            layer_dict=layer_dict,
            depth_map=depth_map,
            fullpage=fullpage,
            tblr_split=bool(tblr_split),
            garment_fb_split=bool(garment_fb_split),
        )

        safe_job = _safe_segment(job_id, f"st_{uuid.uuid4().hex[:12]}")
        subfolder = f"soya_seethrough/{safe_job}"
        out_root = Path(folder_paths.get_temp_directory()) / "soya_seethrough" / safe_job
        layers_dir = out_root / "layers"
        layers_dir.mkdir(parents=True, exist_ok=True)

        canvas_h, canvas_w = fullpage.shape[:2]
        Image.fromarray(fullpage).save(out_root / "source.png")

        if ordered_parts:
            blended = img_alpha_blending(ordered_parts, premultiplied=False, final_size=(canvas_h, canvas_w))
        else:
            blended = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
        Image.fromarray(blended).save(out_root / "preview.png")

        psd_path = out_root / "result.psd"
        save_psd(str(psd_path), ordered_parts, canvas_h, canvas_w)

        layer_entries = []
        for idx, part in enumerate(ordered_parts):
            tag = str(part["tag"])
            filename = f"{idx:02d}_{_safe_segment(tag, f'layer_{idx}')}.png"
            Image.fromarray(part["img"]).save(layers_dir / filename)
            x1, y1, x2, y2 = [int(v) for v in part["xyxy"]]
            layer_entries.append(
                {
                    "id": f"layer-{idx:02d}",
                    "name": tag,
                    "tag": tag,
                    "file": filename,
                    "left": x1,
                    "top": y1,
                    "width": max(1, x2 - x1),
                    "height": max(1, y2 - y1),
                    "depth_median": round(float(part["depth_median"]), 6),
                    "visible": True,
                    "opacity": 1.0,
                }
            )

        manifest = {
            "job_id": safe_job,
            "storage_type": "temp",
            "subfolder": subfolder,
            "output_dir": str(out_root),
            "width": int(canvas_w),
            "height": int(canvas_h),
            "precision": precision,
            "memory_mode": eff_mem,
            "resolution": int(resolution),
            "depth_resolution": int(depth_resolution),
            "steps": int(steps),
            "seed": int(seed),
            "tblr_split": bool(tblr_split),
            "garment_fb_split": bool(garment_fb_split),
            "source_file": "source.png",
            "preview_file": "preview.png",
            "psd_file": "result.psd",
            "layers": layer_entries,
        }
        (out_root / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        pbar.update(1)
        mm.soft_empty_cache()

        preview_rgb = blended[..., :3].astype(np.float32) / 255.0
        preview_tensor = torch.from_numpy(preview_rgb)[None, ...]
        result_json = json.dumps(manifest, ensure_ascii=False)
        print(
            f"[Soya:SeeThrough] Completed job={safe_job}: {len(layer_entries)} layers saved to {out_root}",
            flush=True,
        )
        return {"ui": {"seethrough": [manifest]}, "result": (preview_tensor, result_json)}


def register_see_through(node_class_mappings: dict, node_display_name_mappings: dict) -> None:
    node_class_mappings["SoyaSeeThroughDecompose_mdsoya"] = SoyaSeeThroughDecompose_mdsoya
    node_display_name_mappings["SoyaSeeThroughDecompose_mdsoya"] = "See-through Layer Decompose (Soya Experimental)"
