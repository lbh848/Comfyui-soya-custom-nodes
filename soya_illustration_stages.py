"""ANIMA reference and regional LoRA preparation for illustration HF/FD/ED."""
import math

import torch
import torch.nn.functional as F
import comfy.utils

from .soya_first_sampler_v2_core import _parse_multi_char, _parse_lora_entries, _resolve_lora_path
from .soya_snapref import (
    DEFAULT_SNAPREF_MODEL,
    DEFAULT_STYLE_MODEL,
    SnapRef,
    resolve_snapref_model_path,
)
from .soya_spatial_lora import apply_spatial_loras
from .soya_character_lora import load_character_lora_file


def _resolve_snapref_path(char_model, style_model, has_style, needs_duo=False):
    resolver = globals().get("resolve_snapref_model_path")
    if resolver is not None:
        return resolver(
            _resolve_lora_path,
            char_model,
            style_model,
            has_style=has_style,
            needs_duo=needs_duo,
        )
    return _resolve_lora_path(
        (style_model if has_style else char_model) or "snapref_v3.safetensors"
    )


def _snapref(model, clip, vae, images, settings, style_images=None, style_settings=None, *, allow_two_characters=False):
    settings = settings or {}
    style_settings = style_settings or {}
    strength = float(settings.get("strength", 1.0 if settings.get("strength_scale") == "linear" else 0.0))
    if settings.get("strength_scale") != "linear":
        strength = math.exp(strength)
    char_active = bool(images) and bool(settings.get("enabled")) and strength > 0
    style_strength = float(style_settings.get("strength", 1.0))
    style_active = bool(style_images) and bool(style_settings.get("enabled", True)) and style_strength > 0
    if not char_active and not style_active:
        return None
    two_characters = bool(allow_two_characters) and char_active and bool(settings.get("two_characters", False))
    default_model = globals().get("DEFAULT_SNAPREF_MODEL", "snapref_v3.safetensors")
    default_style_model = globals().get("DEFAULT_STYLE_MODEL", default_model)
    path = _resolve_snapref_path(
        settings.get("model", default_model),
        style_settings.get("model", default_style_model),
        style_active,
        needs_duo=two_characters,
    )
    snapref_cache_max = settings.get("snapref_cache_max")
    cache_kwargs = {"snapref_cache_max": snapref_cache_max} if snapref_cache_max is not None else {}
    if not style_active:
        if two_characters:
            return SnapRef(model, clip, vae, images, path,
                           settings.get("mode", "char"), float(settings.get("megapixels", 1.0)),
                           strength, float(settings.get("fidelity", 1.0)),
                           two_characters=True,
                           **cache_kwargs)
        return SnapRef(model, clip, vae, images, path,
                       settings.get("mode", "char"), float(settings.get("megapixels", 1.0)),
                       strength, float(settings.get("fidelity", 1.0)),
                       **cache_kwargs)
    return SnapRef(
        model, clip, vae, images if char_active else {}, path,
        settings.get("mode", "char"), float(settings.get("megapixels", 1.0)),
        strength if char_active else 0.0, float(settings.get("fidelity", 1.0)),
        style_images=style_images,
        style_megapixels=float(style_settings.get("megapixels", 1.0)),
        style_strength=style_strength,
        style_fidelity=float(style_settings.get("fidelity", 1.0)),
        two_characters=two_characters,
        **cache_kwargs,
    )


def prepare_hires_model(model, clip, vae, positive, image, *, multi, masks,
                        lora_activate, lora_data, images, settings,
                        style_images=None, style_settings=None):
    multi = _parse_multi_char(multi)
    if not multi["enable"] and not images and not style_images:
        return model
    if clip is None:
        raise ValueError("ANIMA HF regional LoRA/reference processing requires CLIP")
    if not multi["enable"]:
        # The first sampler already applied the solo character's global LoRA.
        use_duo = bool((settings or {}).get("two_characters", False)) and bool(images) and len(images) > 1
        if use_duo:
            combined = [imgs[0] for imgs in list(images.values())[:2] if imgs]
            char_images = {1: combined} if combined else {}
            use_duo = len(combined) > 1
        else:
            char_images = {1: next(iter(images.values()))} if images else {}
        reference = _snapref(model, clip, vae, char_images, settings, style_images, style_settings,
                             allow_two_characters=use_duo)
        if reference is None:
            return model
        return apply_spatial_loras(model, [], [torch.ones(1, *image.shape[1:3])],
                                   [positive], positive, snapref=reference)

    names = multi["char_name_list"]
    loaded = []
    for entry in _parse_lora_entries(lora_activate, lora_data, names):
        lora = load_character_lora_file(_resolve_lora_path(entry["lora_path"]))
        loaded.append((names.index(entry["character"]), lora, entry["strength"]))
    conditionings = []
    for index in range(multi["char_num"]):
        parts = (multi["char_trigger_list"][index] + multi["shared_before"]
                 + [multi["char_inform"][index], multi["char_composition_list"][index]] + multi["shared_after"])
        conditionings.append(clip.encode_from_tokens_scheduled(clip.tokenize(", ".join(part for part in parts if part))))
    parts = multi["background_trigger_list"] + multi["shared_before"] + multi["shared_after"]
    if multi["char_num"] > 1 and multi["composition_prompt"] not in parts:
        parts.append(multi["composition_prompt"])
    if multi["background_prompt"] and multi["background_prompt"] not in parts:
        parts.append(multi["background_prompt"])
    background = clip.encode_from_tokens_scheduled(clip.tokenize(", ".join(part for part in parts if part)))
    references = {index + 1: images[name] for index, name in enumerate(names) if name in images}
    reference = _snapref(model, clip, vae, references, settings, style_images, style_settings)
    # Reuse the supplied region ownership at the hires resolution.
    return apply_spatial_loras(model, loaded, masks, conditionings, background, snapref=reference)


def prepare_detailer_model(model, clip, vae, positive, mask, name, images, settings,
                           style_images=None, style_settings=None):
    char_images = {1: images[name]} if images and name in images else {}
    reference = _snapref(model, clip, vae, char_images, settings, style_images, style_settings)
    if reference is None:
        return model
    return apply_spatial_loras(model, [], [mask], [positive], positive, snapref=reference)


def prepare_hand_model(model, vae, positive, mask, crop, image_size, *, clip, masks, names, images, settings,
                       style_images=None, style_settings=None):
    x1, y1, x2, y2 = crop
    if not masks:
        use_duo = bool((settings or {}).get("two_characters", False)) and bool(images) and len(images) > 1
        if use_duo:
            combined = [images[name][0] for name in names if name in images and images[name]][:2]
            references = {1: combined} if combined and torch.any(mask > 0) else {}
            use_duo = len(combined) > 1 and bool(references)
        else:
            first_name = next((name for name in names if name in images and images[name]), None)
            references = {1: images[first_name]} if first_name is not None and torch.any(mask > 0) else {}
        regions = [mask] if (references or style_images) else []
        reference = _snapref(model, clip, vae, references, settings, style_images, style_settings,
                             allow_two_characters=use_duo)
        if reference is None:
            return model
        return apply_spatial_loras(model, [], regions, [positive], positive, snapref=reference)
    regions, references = [], {}
    for index, name in enumerate(names):
        full = F.interpolate(masks[index].unsqueeze(1), size=image_size, mode="bilinear", align_corners=False)
        cropped = full[:, :, y1:y2, x1:x2]
        region = F.interpolate(cropped, size=mask.shape[-2:], mode="bilinear", align_corners=False)[:, 0] * mask
        regions.append(region)
        if name in images and torch.any(region > 0):
            references[index + 1] = images[name]
    if not regions and style_images:
        regions = [mask]
    reference = _snapref(model, clip, vae, references, settings, style_images, style_settings)
    if reference is None:
        return model
    return apply_spatial_loras(model, [], regions, [positive] * len(regions), positive, snapref=reference)
