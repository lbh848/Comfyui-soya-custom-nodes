"""JSON-consuming V2 nodes. Each node reads its own keys from the same text.

Existing node classes and IDs retain their behavior. Models, samplers and
detailers are reused; only the V2 input contract and in-memory asset I/O differ.
"""
import base64
from collections import OrderedDict
import copy
import hashlib
import importlib
import io
import json
import logging
import math
import os
import posixpath
from pathlib import Path
import threading
import weakref

from PIL import Image, ImageOps

_MISSING = object()
CLIP_DEVICES = ("default", "gpu", "cpu")
MOSS_HIRESFIX_NODES = frozenset({
    "SoyaScaleByV2_moss_mdsoya",
    "SoyaHiresfixToggleV2_moss_mdsoya",
    "SoyaResizeToggleV2_moss_mdsoya",
})
MOSS_HIRESFIX_BYPASS_SAMPLING = {
    "steps": 1,
    "cfg": 1.0,
    "sampler_name": "euler",
    "scheduler": "simple",
    "denoise": 0.25,
}

COMPOSITE_SAMPLERS = {
    "SoyaFirstSampler_mdsoya", "SoyaHiresfixToggle_mdsoya", "SoyaHiresfixSpectrumToggle_mdsoya",
    "SoyaCharLoraFaceDetailer_mdsoya", "SoyaCharLoraEyeDetailer_mdsoya", "SoyaHandDetailerToggle_mdsoya",
}
PHASE_NODES = COMPOSITE_SAMPLERS | {"CLIPTextEncode", "KSampler", "MossSpectrumKSampler", "VAEDecode"}


# These nodes prepare reusable models or conditioning; none renders an image.
# Keep reuse inside the V2 wrappers so the standard Comfy cache stays untouched.
REUSABLE_BASES = frozenset({
    "CheckpointLoaderKJ", "UNETLoader", "MOSSImageUNETLoader", "CLIPLoader", "VAELoader",
    "UltralyticsDetectorProvider", "SoyaBatchLoraLoader_mdsoya",
    "PathchSageAttentionKJ", "ModelPatchTorchSettings",
    "SkimmedCFG_LinInterp_CFG_PreCFG", "DCWModelPatch",
    "CLIPSetLastLayer", "CLIPTextEncode",
})
SAGE_ATTENTION_BASES = frozenset({"PathchSageAttentionKJ", "CheckpointLoaderKJ"})


def _normalize_model_choice(value):
    return posixpath.normpath(str(value).replace("\\", "/"))


def _resolve_model_choice(filename, available_choices):
    """Match a model path across POSIX/Windows separators and return Comfy's exact choice."""
    choices = list(available_choices)
    if filename in choices:
        return filename
    target = _normalize_model_choice(filename)
    for candidate in choices:
        if isinstance(candidate, str) and _normalize_model_choice(candidate) == target:
            return candidate
    if os.name == "nt":
        folded = target.casefold()
        for candidate in choices:
            if isinstance(candidate, str) and _normalize_model_choice(candidate).casefold() == folded:
                return candidate
    return None


def _resolve_sage_attention_mode(mode, node_name):
    """Fall back to disabled when SageAttention or compatible CUDA support is unavailable."""
    if not mode or str(mode).strip().lower() == "disabled":
        return "disabled"
    requested = str(mode).strip()
    required_modules = (
        ("sageattention", "sageattn3")
        if "sageattn3" in requested.lower()
        else ("sageattention",)
    )
    for module_name in required_modules:
        try:
            importlib.import_module(module_name)
        except (ImportError, OSError) as exc:
            logging.warning(
                "[Soya:SageAttention] %s: %s unavailable (%s); falling back to disabled",
                node_name, module_name, exc,
            )
            return "disabled"
    try:
        import torch
        device = None
        try:
            import comfy.model_management as model_management
            device = model_management.get_torch_device()
        except Exception:
            device = None
        if device is not None and getattr(device, "type", None) != "cuda":
            logging.warning(
                "[Soya:SageAttention] %s: active Comfy device is %s (not CUDA); falling back to disabled",
                node_name, device,
            )
            return "disabled"
        if not torch.cuda.is_available():
            logging.warning(
                "[Soya:SageAttention] %s: CUDA unavailable; falling back to disabled",
                node_name,
            )
            return "disabled"
        capability_target = (
            device
            if device is not None and getattr(device, "type", None) == "cuda"
            else torch.cuda.current_device()
        )
        major, minor = torch.cuda.get_device_capability(capability_target)
        if major < 8:
            logging.warning(
                "[Soya:SageAttention] %s: CUDA compute capability %d.%d < 8.0; falling back to disabled",
                node_name, major, minor,
            )
            return "disabled"
    except Exception as exc:
        logging.warning(
            "[Soya:SageAttention] %s: failed to verify CUDA capability (%s); falling back to disabled",
            node_name, exc,
        )
        return "disabled"
    return requested


def _is_flux2_rgba_vae_file(path):
    """Peek at a safetensors header to detect 4-channel Flux2 RGBA VAEs without full I/O."""
    import struct

    if not str(path).lower().endswith(".safetensors"):
        return False
    try:
        with open(path, "rb") as handle:
            raw_len = handle.read(8)
            if len(raw_len) != 8:
                return False
            header_len = struct.unpack("<Q", raw_len)[0]
            if not 2 <= header_len <= 16 * 1024 * 1024:
                return False
            header = json.loads(handle.read(header_len).decode("utf-8"))
    except (OSError, ValueError, struct.error):
        return False
    if not isinstance(header, dict) or "bn.running_mean" not in header:
        return False
    enc = header.get("encoder.conv_in.weight")
    dec_in = header.get("decoder.conv_in.weight")
    dec_out = header.get("decoder.conv_out.weight")
    return (
        isinstance(enc, dict) and isinstance(enc.get("shape"), list)
        and len(enc["shape"]) == 4 and enc["shape"][1] == 4
        and isinstance(dec_in, dict) and isinstance(dec_in.get("shape"), list)
        and len(dec_in["shape"]) == 4
        and isinstance(dec_out, dict) and isinstance(dec_out.get("shape"), list)
        and len(dec_out["shape"]) == 4 and dec_out["shape"][0] == 4
    )


def _load_vae_with_rgba_support(implementation, *, vae_name):
    """Load a VAE, handling 4-channel Flux2 RGBA VAEs that stock VAELoader rejects."""
    import comfy.ldm.modules.diffusionmodules.model
    import comfy.sd
    import comfy.utils
    import folder_paths

    if vae_name == "pixel_space" or vae_name.startswith(("tae",)):
        return implementation.load_vae(vae_name=vae_name)

    vae_path = folder_paths.get_full_path_or_raise("vae", vae_name)
    if not _is_flux2_rgba_vae_file(vae_path):
        return implementation.load_vae(vae_name=vae_name)

    sd, metadata = comfy.utils.load_torch_file(vae_path, return_metadata=True)
    if "decoder.post_quant_conv.weight" in sd:
        sd = comfy.utils.state_dict_prefix_replace(
            sd,
            {"decoder.post_quant_conv.": "post_quant_conv.", "encoder.quant_conv.": "quant_conv."},
        )
    z_channels = int(sd["decoder.conv_in.weight"].shape[1])
    in_channels = int(sd["encoder.conv_in.weight"].shape[1])
    out_ch = int(sd["decoder.conv_out.weight"].shape[0])
    ch = int(sd["encoder.conv_in.weight"].shape[0])
    ch_mult = [1, 2, 4, 4]
    ddconfig = {
        "double_z": True,
        "z_channels": z_channels,
        "resolution": 256,
        "in_channels": in_channels,
        "out_ch": out_ch,
        "ch": ch,
        "ch_mult": ch_mult,
        "num_res_blocks": 2,
        "attn_resolutions": [],
        "dropout": 0.0,
        "batch_norm_latent": True,
        "fused_norm": True,
    }
    decoder_ch = int(sd["decoder.conv_in.weight"].shape[0]) // ch_mult[-1]
    embed_dim = int(sd["post_quant_conv.weight"].shape[1]) if "post_quant_conv.weight" in sd else z_channels
    params = {"ddconfig": ddconfig, "embed_dim": embed_dim}
    if decoder_ch != ch:
        params["decoder_ddconfig"] = {**ddconfig, "ch": decoder_ch}
    vae = comfy.sd.VAE(sd=sd, config={"params": params}, metadata=metadata)
    vae.downscale_ratio = 16
    vae.upscale_ratio = 16
    vae.latent_channels = z_channels * 4
    vae.output_channels = out_ch
    vae.pad_channel_value = 1.0
    old_memory_used_decode = vae.memory_used_decode
    vae.memory_used_decode = lambda shape, dtype: old_memory_used_decode(shape, dtype) * (
        1.0 if comfy.ldm.modules.diffusionmodules.model.fused_norm_served(vae.device, dtype) else 4.0
    )
    vae.throw_exception_if_invalid()
    logging.info(
        "[Soya:RGBAVAE] Loaded 4-channel Flux2 RGBA VAE %s (z=%d, ch=%d, dec_ch=%d, dtype=%s)",
        vae_name, z_channels, ch, decoder_ch, vae.vae_dtype,
    )
    return (vae,)


def _load_clip_on_gpu(implementation, *, clip_name, type="stable_diffusion"):
    import comfy.model_management as model_management
    import comfy.sd
    import folder_paths

    gpu_device = model_management.get_torch_device()
    if model_management.is_device_cpu(gpu_device):
        logging.warning(
            "[Soya:CLIPDevice] GPU load requested for %s, but no GPU device is active; using default device.",
            clip_name,
        )
        return implementation.load_clip(clip_name=clip_name, type=type, device="default")
    clip_type = getattr(comfy.sd.CLIPType, type.upper(), comfy.sd.CLIPType.STABLE_DIFFUSION)
    clip_path = folder_paths.get_full_path_or_raise("text_encoders", clip_name)
    logging.info("[Soya:CLIPDevice] Loading text encoder %s on GPU (%s)", clip_name, gpu_device)
    clip = comfy.sd.load_clip(
        ckpt_paths=[clip_path],
        embedding_directory=folder_paths.get_folder_paths("embeddings"),
        clip_type=clip_type,
        model_options={"load_device": gpu_device},
    )
    return (clip,)


def resolved_input_signature(value):
    """Compare extracted values, retaining no reference to the JSON document."""
    import torch
    if value is None or isinstance(value, (str, bool, int, float)):
        return (type(value), value)
    if isinstance(value, dict):
        return (dict, tuple((key, resolved_input_signature(item)) for key, item in sorted(value.items())))
    if isinstance(value, (tuple, list)):
        return (type(value), tuple(resolved_input_signature(item) for item in value))
    # Comfy objects are passed by reference. Patcher revisions also distinguish
    # in-place patch changes; tensors distinguish in-place writes.
    return (type(value), id(value), getattr(value, "patches_uuid", None),
            value._version if isinstance(value, torch.Tensor) and not value.is_inference() else None)


_RESOLVED_CACHE_NODES: "weakref.WeakSet" = weakref.WeakSet()
_RESOLVED_CACHE_LOCK = threading.RLock()


def _track_resolved_cache_node(node) -> None:
    with _RESOLVED_CACHE_LOCK:
        try:
            _RESOLVED_CACHE_NODES.add(node)
        except TypeError:
            pass


def value_references_real_models(
    value,
    target_real_model_ids: set[int],
    *,
    _depth: int = 0,
    _seen: set[int] | None = None,
) -> bool:
    """Return True when ``value`` holds a reference to any target real model id."""
    if not target_real_model_ids or value is None or _depth > 6:
        return False
    obj_id = id(value)
    if obj_id in target_real_model_ids:
        return True
    if _seen is None:
        _seen = set()
    if obj_id in _seen:
        return False
    _seen.add(obj_id)

    for attr in ("model", "cond_stage_model", "first_stage_model"):
        try:
            ref = getattr(value, attr, None)
        except Exception:
            ref = None
        if ref is not None and id(ref) in target_real_model_ids:
            return True

    try:
        patcher = getattr(value, "patcher", None)
    except Exception:
        patcher = None
    if patcher is not None:
        if id(patcher) in target_real_model_ids:
            return True
        try:
            patcher_model = getattr(patcher, "model", None)
        except Exception:
            patcher_model = None
        if patcher_model is not None and id(patcher_model) in target_real_model_ids:
            return True

    try:
        comp = getattr(value, "component", None)
    except Exception:
        comp = None
    if comp is not None and comp is not value:
        if value_references_real_models(comp, target_real_model_ids, _depth=_depth + 1, _seen=_seen):
            return True

    if isinstance(value, dict):
        for item in value.values():
            if value_references_real_models(item, target_real_model_ids, _depth=_depth + 1, _seen=_seen):
                return True
        return False
    if isinstance(value, (tuple, list, set, frozenset)):
        for item in value:
            if value_references_real_models(item, target_real_model_ids, _depth=_depth + 1, _seen=_seen):
                return True
        return False

    try:
        outputs = getattr(value, "outputs", None)
    except Exception:
        outputs = None
    if outputs is not None and outputs is not value:
        return value_references_real_models(outputs, target_real_model_ids, _depth=_depth + 1, _seen=_seen)
    return False


def clear_resolved_caches_for_models(target_real_model_ids: set[int]) -> int:
    """Clear only cached outputs referencing any model id in ``target_real_model_ids``."""
    if not target_real_model_ids:
        return 0
    with _RESOLVED_CACHE_LOCK:
        nodes = list(_RESOLVED_CACHE_NODES)
    cleared = 0
    for node in nodes:
        had_cache = False
        cached = getattr(node, "_resolved_cache", None)
        if cached is not None and value_references_real_models(cached, target_real_model_ids):
            node._resolved_cache = None
            had_cache = True
        lru_cached = getattr(node, "_resolved_lru_cache", None)
        if lru_cached is not None and value_references_real_models(lru_cached, target_real_model_ids):
            node._resolved_lru_cache = None
            had_cache = True
        if had_cache:
            cleared += 1
    return cleared


def clear_resolved_caches() -> int:
    """Clear per-node resolved output caches registered via V2/batch reuse helpers."""
    with _RESOLVED_CACHE_LOCK:
        nodes = list(_RESOLVED_CACHE_NODES)
        _RESOLVED_CACHE_NODES.clear()
    cleared = 0
    for node in nodes:
        had_cache = False
        if hasattr(node, "_resolved_cache") and getattr(node, "_resolved_cache") is not None:
            node._resolved_cache = None
            had_cache = True
        if hasattr(node, "_resolved_lru_cache") and getattr(node, "_resolved_lru_cache") is not None:
            node._resolved_lru_cache = None
            had_cache = True
        if had_cache:
            cleared += 1
    return cleared


def reuse_resolved_output(node, inputs, execute, label):
    """Keep one resolved result, independent of transport JSON invalidation."""
    signature = resolved_input_signature(inputs)
    cached = getattr(node, "_resolved_cache", None)
    if cached is not None and cached[0] == signature:
        logging.info("[Soya:JSONReuse] %s: reuse", label)
        return cached[2]
    # Drop the old LoRA/model references before preparing the replacement.
    node._resolved_cache = None
    del cached
    result = execute()
    node._resolved_cache = (signature, inputs, result)
    _track_resolved_cache_node(node)
    logging.info("[Soya:JSONReuse] %s: updated", label)
    return result


MOSS_NEGATIVE_CACHE_MAX = 16


def reuse_resolved_output_lru(node, inputs, execute, label, *, max_entries=MOSS_NEGATIVE_CACHE_MAX, scope_inputs=None):
    """Keep up to ``max_entries`` resolved results in an LRU cache per active scope."""
    limit = max(1, int(max_entries))
    scope_sig = resolved_input_signature(scope_inputs) if scope_inputs is not None else None
    signature = resolved_input_signature(inputs)
    state = getattr(node, "_resolved_lru_cache", None)
    if state is None or state[0] != scope_sig:
        # Drop references to any previous CLIP/model scope before building a new cache.
        node._resolved_lru_cache = None
        entries = OrderedDict()
    else:
        entries = state[2]
    if signature in entries:
        entries.move_to_end(signature)
        logging.info("[Soya:JSONReuse] %s: reuse (cache=%d/%d)", label, len(entries), limit)
        return entries[signature]
    result = execute()
    entries[signature] = result
    entries.move_to_end(signature)
    while len(entries) > limit:
        entries.popitem(last=False)
    node._resolved_lru_cache = (scope_sig, scope_inputs, entries)
    _track_resolved_cache_node(node)
    logging.info("[Soya:JSONReuse] %s: updated (cache=%d/%d)", label, len(entries), limit)
    return result


def read_payload(prompt_json):
    payload = json.loads(prompt_json)
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON prompt object")
    if payload.get("schema") == "soya.illustration.v2":
        if not isinstance(payload.get("fields"), dict) or not isinstance(payload.get("assets"), dict):
            raise ValueError("Illustration JSON requires fields and assets objects")
        return payload
    # MOSS transport: {"moss": layout, "workflow": controller}. No schema key.
    if isinstance(payload.get("moss"), dict) and isinstance(payload.get("workflow"), dict):
        return payload
    raise ValueError("Expected a soya.illustration.v2 or MOSS JSON prompt")


def read_field(payload, key, default=None):
    """Read a legacy ``fields.X`` key or a dotted ``workflow.X``/``moss`` key."""
    key = str(key or "").strip()
    if key.startswith("fields."):
        root, path = payload.get("fields", {}), key[len("fields."):]
    else:
        head = key.split(".", 1)[0]
        if head in {"moss", "workflow"} and head in payload:
            root, path = payload, key
        else:
            root, path = payload.get("fields", {}), key
    value = root
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            return default
        value = value[part]
    return value


def asset_bytes(payload, key):
    asset = payload["assets"][key]
    if asset.get("encoding") != "base64":
        raise ValueError(f"Unsupported asset encoding: {key}")
    data = base64.b64decode(asset["data"], validate=True)
    if hashlib.sha256(data).hexdigest() != asset["sha256"]:
        raise ValueError(f"Illustration asset checksum mismatch: {key}")
    return data


def image_tensor(payload, key):
    import numpy as np
    import torch
    with Image.open(io.BytesIO(asset_bytes(payload, key))) as source:
        rgb = np.array(ImageOps.exif_transpose(source).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(rgb).unsqueeze(0)


def _resolve_bg_i2i(payload, mode):
    """Read optional background i2i payload (fields.BG_I2I for ANIMA, workflow.i2i for MOSS)."""
    import math

    if mode == "moss":
        entry = (payload.get("workflow") or {}).get("i2i")
        active_key = "activate"
        width_key, height_key = "workflow.width", "workflow.height"
    else:
        entry = (payload.get("fields") or {}).get("BG_I2I")
        active_key = "enabled"
        width_key, height_key = "IMG_W", "IMG_H"

    if not isinstance(entry, dict) or not entry.get(active_key):
        return None
    asset_id = entry.get("asset")
    if not isinstance(asset_id, str) or asset_id not in (payload.get("assets") or {}):
        raise ValueError("i2i가 켜져 있지만 기준 이미지 asset이 없습니다.")
    raw_denoise = entry.get("denoise", 0.6)
    if isinstance(raw_denoise, bool) or not isinstance(raw_denoise, (int, float)) or not math.isfinite(float(raw_denoise)):
        raise ValueError(f"i2i denoise 값이 올바르지 않습니다: {raw_denoise!r}")
    denoise = float(raw_denoise)
    if not 0.05 <= denoise <= 1.0:
        raise ValueError(f"i2i denoise는 0.05~1.0 사이여야 합니다: {denoise}")
    target_w = field_value(payload, width_key, "INT")
    target_h = field_value(payload, height_key, "INT")
    if target_w < 64 or target_h < 64:
        raise ValueError(f"i2i 출력 해상도를 확인하세요: {target_w}x{target_h}")
    return {
        "mode": mode,
        "image": image_tensor(payload, asset_id),
        "denoise": denoise,
        "width": int(target_w),
        "height": int(target_h),
        "name": str(entry.get("name") or ""),
    }


def _encode_bg_i2i_latent(bg_i2i, vae, *, sequential_offload=False, auto_guard=False):
    """Resize/center-crop the i2i base image to target resolution and VAE-encode it."""
    import comfy.utils

    pixels = bg_i2i["image"]
    target_w, target_h = int(bg_i2i["width"]), int(bg_i2i["height"])
    if pixels.shape[2] != target_w or pixels.shape[1] != target_h:
        samples = pixels.movedim(-1, 1)
        samples = comfy.utils.common_upscale(samples, target_w, target_h, "lanczos", "center")
        pixels = samples.movedim(1, -1)

    rgb = pixels[:, :, :, :3]
    if (sequential_offload or auto_guard) and hasattr(vae, "patcher") and type(vae).__name__ != "PhaseIO":
        from .soya_model_memory import model_phase
        with model_phase(vae.patcher, sequential_offload, "VAE", auto_guard=auto_guard):
            latent = vae.encode(rgb)
    else:
        latent = vae.encode(rgb)

    logging.info(
        "[BG_I2I] %s enabled: denoise=%.3f size=%dx%d latent=%s source=%r",
        bg_i2i["mode"].upper(),
        bg_i2i["denoise"],
        target_w,
        target_h,
        tuple(latent.shape) if hasattr(latent, "shape") else type(latent).__name__,
        bg_i2i.get("name", ""),
    )
    return {"samples": latent}


def mask_tensor(payload, key):
    import numpy as np
    import torch
    with Image.open(io.BytesIO(asset_bytes(payload, key))) as source:
        gray = np.array(ImageOps.exif_transpose(source).convert("L"), dtype=np.float32) / 255.0
    return torch.from_numpy(gray).unsqueeze(0)


def asset_key(payload, field):
    key = payload["fields"].get(field)
    if not isinstance(key, str) or key not in payload["assets"]:
        raise ValueError(f"Inpainting JSON requires a base64 asset referenced by fields.{field}")
    return key


class SoyaInpaintJSONV2_mdsoya:
    CATEGORY = "Soya/Illustration V2"
    FUNCTION = "resolve"
    RETURN_TYPES = ("STRING", "STRING", "IMAGE", "MASK", "INT", "INT", "FLOAT", "FLOAT", "INT", "FLOAT")
    RETURN_NAMES = ("EDIT_PROMPT", "NEGATIVE_PROMPT", "SOURCE_IMAGE", "MASK", "SEED", "STEPS", "CFG", "DENOISE", "MASK_GROW", "MASK_BLUR")
    DESCRIPTION = "Decodes the source and mask assets from the shared JSON prompt for inpainting."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"prompt_json": ("STRING", {"forceInput": True})}}

    def resolve(self, prompt_json):
        payload = read_payload(prompt_json)
        source = image_tensor(payload, asset_key(payload, "SOURCE_ASSET"))
        mask = mask_tensor(payload, asset_key(payload, "MASK_ASSET"))
        if mask.shape[-2:] != source.shape[1:3]:
            raise ValueError("Inpainting source and mask sizes differ")
        return (
            field_value(payload, "EDIT_PROMPT", "STRING"),
            field_value(payload, "NEGATIVE_PROMPT", "STRING"),
            source,
            mask,
            field_value(payload, "SEED", "INT"),
            field_value(payload, "STEPS", "INT"),
            field_value(payload, "CFG", "FLOAT"),
            field_value(payload, "DENOISE", "FLOAT"),
            field_value(payload, "MASK_GROW", "INT"),
            field_value(payload, "MASK_BLUR", "FLOAT"),
        )


def regional_masks(payload):
    fields = payload["fields"]
    multi = fields.get("MULTI_CHAR", {})
    if not multi.get("enable"):
        return []
    count = int(multi["char_num"])
    if not 1 <= count <= 3:
        raise ValueError("Regional RGB masks support one to three characters")
    rgb = image_tensor(payload, fields["REGION_MASK"])
    masks = [rgb[:, :, :, index].contiguous() for index in range(count)]
    for index, channel in enumerate(masks):
        if float(channel.max()) <= 0:
            raise ValueError(f"Regional mask channel {'RGB'[index]} is empty")
    return masks


def reference_stage_delivery(settings, stage, ref=None):
    key = "detailer_reference" if stage in {"face", "eye"} else "primary_reference"
    mode = settings.get(key) or settings.get("secondary_reference", "none")
    if mode == "llm":
        return "face_only" if ref == "face" else "none"
    return ("face_only" if stage in {"face", "eye"} else "none") if mode == "stage" else mode


def stage_reference_assets(payload, stage):
    """Select reference asset IDs for both execution and flow previews."""
    settings = payload["fields"].get("SNAPREF", {})
    if (not settings.get("enabled")
            or settings.get("strength_scale") == "linear" and float(settings.get("strength", 1.0)) <= 0):
        return {}
    grouped = {}
    for item in settings.get("references", []):
        grouped.setdefault(item["CHAR"], []).append(item)
    images = {}
    for name, refs in grouped.items():
        general, faces = [], []
        for index, item in enumerate(refs):
            # Older saved JSON represents a secondary face as a plain asset.
            is_face = item.get("role") == "face" or (index == 1 and "role" not in item
                       and settings.get("secondary_reference") == "face")
            if item.get("face_asset"):
                faces.append(item["face_asset"])
            (faces if is_face else general).append(item["asset"])
        mode = reference_stage_delivery(settings, stage, refs[0].get("ref"))
        if mode == "face_only":
            keys = faces[:1] if faces else general[:1]
        elif mode == "face":
            keys = general[:1] + faces[:1]
        elif mode == "representative":
            keys = general[:2]
        else:
            keys = general[:1]
        if keys:
            images[name] = list(dict.fromkeys(keys))
    return images


def stage_reference_images(payload, stage):
    return {name: [image_tensor(payload, key) for key in keys]
            for name, keys in stage_reference_assets(payload, stage).items()}


def stage_style_reference_images(payload, stage):
    settings = payload.get("fields", {}).get("STYLE_REF", {})
    if not isinstance(settings, dict) or not settings.get("enabled"):
        return []
    if float(settings.get("strength", 1.0)) <= 0:
        return []
    if stage != "first" and not settings.get("apply_to_refiners", True):
        return []
    images = []
    for item in settings.get("references", []):
        if not isinstance(item, dict) or not item.get("asset"):
            continue
        weight = float(item.get("weight", 1.0))
        if weight <= 0:
            continue
        images.append((image_tensor(payload, item["asset"]), weight))
    return images


def style_reference_settings(payload):
    settings = payload.get("fields", {}).get("STYLE_REF", {})
    if not isinstance(settings, dict):
        return {}
    return {key: value for key, value in settings.items() if key not in {"references", "images"}}


def field_value(payload, key, dtype):
    value = read_field(payload, key)
    if value is None:
        raise ValueError(f"JSON prompt is missing {key}")
    if dtype == "STRING":
        if isinstance(value, bool):
            return "true" if value else "false"
        if key == "CHAR_LIST":
            return ",".join(value)
        if isinstance(value, (dict, list)):
            # The MOSS layout is encoded verbatim; keep the native node's
            # compact separators so the model sees the same string.
            if key == "moss":
                return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            return json.dumps(value, ensure_ascii=False)
        return str(value)
    if dtype == "INT":
        if isinstance(value, bool) or int(value) != value:
            raise ValueError(f"{key} must be an integer")
        return int(value)
    if dtype == "FLOAT":
        return float(value)
    return value


def sampling_values(payload, sampling_key, sampling, declarations):
    settings = read_field(payload, sampling_key)
    if not isinstance(settings, dict):
        raise ValueError(f"JSON prompt requires a settings object at {sampling_key}")
    result = {}
    for name in sampling["inputs"]:
        path = f"{sampling_key}.{name}"
        if name not in settings:
            raise ValueError(f"JSON prompt is missing {path}")
        declaration = declarations[name]
        dtype = declaration[0]
        options = declaration[1] if len(declaration) > 1 else {}
        value = settings[name]
        if isinstance(dtype, list):
            if value not in dtype:
                raise ValueError(f"{path} has an unsupported value: {value!r}")
        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{path} must be a number")
            if not math.isfinite(value):
                raise ValueError(f"{path} must be finite")
            if dtype == "INT" and int(value) != value:
                raise ValueError(f"{path} must be an integer")
            value = field_value({"fields": settings}, name, dtype)
            if "min" in options and value < options["min"]:
                raise ValueError(f"{path} must be at least {options['min']}")
            if "max" in options and value > options["max"]:
                raise ValueError(f"{path} must be at most {options['max']}")
        result[name] = value
    return result


class SoyaModelPreload_mdsoya:
    CATEGORY = "Soya/Util"
    FUNCTION = "load"
    RETURN_TYPES = ()
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",)}, "optional": {"secondary_model": ("MODEL",)}}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def load(self, model, secondary_model=None):
        import comfy.model_management as model_management
        import comfy.ops

        models = [model] + ([secondary_model] if secondary_model is not None else [])
        model_management.load_models_gpu(models)
        loaded = []
        for patcher in models:
            device = patcher.load_device
            if model_management.is_device_cpu(device):
                raise RuntimeError("그림 모델의 로드 장치가 CPU입니다. GPU 실행 설정을 확인하세요.")
            if patcher.is_dynamic():
                # Dynamic load_models_gpu only stages weights in host memory.
                # Touch each layer through the same cast/cache path used by
                # inference, releasing its pin while retaining the VRAM cache.
                dtype = getattr(patcher.model, "manual_cast_dtype", None) or patcher.model_dtype()
                for module in patcher.model.modules():
                    if not hasattr(module, "_v"):
                        continue
                    model_management.throw_exception_if_processing_interrupted()
                    with comfy.ops.CastBiasWeightContext(module, dtype=dtype, device=device, offloadable=True):
                        pass
                model_management.synchronize()
            resident_bytes = patcher.loaded_size()
            if resident_bytes <= 0:
                raise RuntimeError("그림 모델의 GPU 메모리 로드를 확인하지 못했습니다.")
            loaded.append({"model": type(patcher.model).__name__, "resident_bytes": resident_bytes})
            logging.info("[SOYA Model Preload] %s GPU resident: %.1f MiB", loaded[-1]["model"], resident_bytes / (1024 ** 2))
        return {"ui": {"text": ["그림 모델 GPU 로드 완료"], "soya_model_preload": loaded}, "result": ()}


class SoyaRenderTargetSelect_mdsoya:
    """Switch the decode target without rebuilding the shared diffusion model."""

    CATEGORY = "Soya/Illustration V2"
    FUNCTION = "select"
    RETURN_TYPES = ("MODEL", "VAE", "STRING")
    RETURN_NAMES = ("model", "vae", "sampler_prompt_json")
    DESCRIPTION = ("Reads fields.RENDER_TARGET and returns the character or background "
                   "model, decode VAE and the sampler's JSON prompt.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "prompt_json": ("STRING", {"forceInput": True}),
            "model_character": ("MODEL",),
            "model_background": ("MODEL",),
            "vae_character": ("VAE",),
            "vae_background": ("VAE",),
        }}

    def select(self, prompt_json, model_character, model_background, vae_character, vae_background):
        payload = read_payload(prompt_json)
        target = str(payload["fields"].get("RENDER_TARGET", "character")).strip().lower()
        if target not in {"character", "background"}:
            raise ValueError(f"RENDER_TARGET must be character or background: {target!r}")
        # Both branches applied their own LoRA set before this node.
        payload["fields"]["LORA_ACTIVATE"] = False
        sampler_json = json.dumps(payload, ensure_ascii=False)
        if target == "background":
            return model_background, vae_background, sampler_json
        return model_character, vae_character, sampler_json


def moss_reference(payload):
    """The active ``workflow.reference`` object, or an empty dict."""
    reference = read_field(payload, "workflow.reference", {})
    return reference if isinstance(reference, dict) and reference.get("activate") else {}


def _moss_hiresfix_enabled(payload):
    """True when MOSS hires.fix is explicitly switched on in the controller."""
    value = read_field(payload, "workflow.hiresfix.activate", False)
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in {"true", "1", "yes", "on"}


class SoyaMossPromptEncodeV2_mdsoya:
    """Encode the MOSS layout JSON prompt through the loaded Qwen3.5 CLIP."""

    CATEGORY = "Soya/Illustration V2"
    FUNCTION = "encode"
    RETURN_TYPES = ("CONDITIONING",)
    DESCRIPTION = "Encodes the MOSS layout JSON prompt into CONDITIONING."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "prompt_json": ("STRING", {"forceInput": True}),
            },
        }

    def encode(self, clip, prompt_json):
        from .soya_moss_attention_routing import resolve_character_routing
        from .soya_moss_balloon_scout import (
            build_scout_layout_with_maps,
            encode_moss_layout_conditioning,
            should_run_balloon_scout,
        )
        payload = read_payload(prompt_json)
        sequential_offload = read_field(payload, "workflow.sequential_offload", False) is True
        layout = read_field(payload, "moss", {})
        routing = resolve_character_routing(payload)
        if isinstance(layout, dict) and should_run_balloon_scout(payload):
            scout_layout, orig_char_item_indices, orig_object_item_indices = build_scout_layout_with_maps(layout)
            scout_ctx = {
                "clip": clip,
                "layout": layout,
                "dialogue_meta": read_field(payload, "workflow.dialogue_meta", []),
                "sequential_offload": sequential_offload,
            }
            cond = encode_moss_layout_conditioning(
                clip,
                scout_layout,
                routing=routing,
                sequential_offload=sequential_offload,
                orig_char_item_indices=orig_char_item_indices,
                orig_object_item_indices=orig_object_item_indices,
                scout_context=scout_ctx,
                capture_prefix_for_layout=layout,
            )
            return (cond,)
        if not isinstance(layout, dict):
            from .soya_model_memory import model_phase
            from .soya_moss_prefix_cache import encode_qwen35_tokens
            moss_text = field_value(payload, "moss", "STRING")
            with model_phase(clip.patcher, sequential_offload, "text encoder", auto_guard=True):
                cond, _ = encode_qwen35_tokens(clip, clip.tokenize(moss_text))
                return (cond,)
        cond = encode_moss_layout_conditioning(
            clip,
            layout,
            routing=routing,
            sequential_offload=sequential_offload,
        )
        return (cond,)


class SoyaMossNegativeEncodeV2_mdsoya:
    """Encode the MOSS negative prompt through the loaded Qwen3.5 CLIP."""

    CATEGORY = "Soya/Illustration V2"
    FUNCTION = "encode"
    RETURN_TYPES = ("CONDITIONING",)
    DESCRIPTION = "Encodes the selected MOSS negative prompt into CONDITIONING."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"clip": ("CLIP",), "prompt_json": ("STRING", {"forceInput": True})}}

    def encode(self, clip, prompt_json):
        from .soya_model_memory import model_phase
        from .soya_moss_prefix_cache import encode_qwen35_tokens
        payload = read_payload(prompt_json)
        sequential_offload = read_field(payload, "workflow.sequential_offload", False) is True
        negative = field_value(payload, "workflow.negative", "STRING")

        def _encode_negative():
            with model_phase(clip.patcher, sequential_offload, "text encoder", auto_guard=True):
                cond, _ = encode_qwen35_tokens(clip, clip.tokenize(negative))
                return (cond,)

        return reuse_resolved_output_lru(
            self,
            (clip, getattr(clip, "patcher", None), negative),
            _encode_negative,
            "SoyaMossNegativeEncodeV2_mdsoya",
            max_entries=MOSS_NEGATIVE_CACHE_MAX,
            scope_inputs=(clip, getattr(clip, "patcher", None)),
        )


class SoyaMossOptionalLoraV2_mdsoya:
    """Apply the workflow-configured MOSS LoRA (e.g. 4STEP or RGBA)."""

    CATEGORY = "Soya/Illustration V2"
    FUNCTION = "load"
    RETURN_TYPES = ("MODEL",)
    DESCRIPTION = "Applies a MOSS LoRA with the workflow's configured strength."

    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths
        return {"required": {
            "model": ("MODEL",),
            "lora_name": (folder_paths.get_filename_list("loras"),),
            "strength": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}),
            "prompt_json": ("STRING", {"forceInput": True}),
        }}

    def load(self, model, lora_name, strength, prompt_json):
        import folder_paths
        from .soya_batch_lora_loader import SoyaBatchLoraLoader_mdsoya
        from .soya_moss_spatial_lora import _BASE_KEY, _KEY, attach_spatial_lora
        strength = float(strength)
        if not strength:
            self._lora_loader = None
            return (model,)
        path = folder_paths.get_full_path_or_raise("loras", lora_name)
        if getattr(self, "_lora_loader", None) is None:
            self._lora_loader = SoyaBatchLoraLoader_mdsoya()
        # The spatial node creates a new wrapper for each character/bbox plan.
        # Cache the fixed workflow LoRA weights against its stable global-style base,
        # then attach this request's regions to the cached weight patcher.
        base = model.get_attachment(_BASE_KEY)
        patched, _, _ = self._lora_loader.load_batch_lora(
            base if base is not None else model, None, "true", "false",
            json.dumps({"list": [{"lora_path": path, "str": strength}]}), "")
        if base is not None:
            patched = attach_spatial_lora(patched, model.model_options["transformer_options"][_KEY])
        return (patched,)


class SoyaMossSkipLayerGuidanceV2_mdsoya:
    """Apply Skip Layer Guidance with the values configured in the workflow."""

    CATEGORY = "Soya/Illustration V2"
    FUNCTION = "patch"
    RETURN_TYPES = ("MODEL",)
    DESCRIPTION = "Skip Layer Guidance for MOSS using the configured layer and range."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "double_layers": ("STRING", {"default": ""}),
            "single_layers": ("STRING", {"default": "22"}),
            "start_percent": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            "end_percent": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
            "prompt_json": ("STRING", {"forceInput": True}),
        }}

    def patch(self, model, double_layers, single_layers, start_percent, end_percent, prompt_json):
        import nodes
        implementation = nodes.NODE_CLASS_MAPPINGS["SkipLayerGuidanceDiTSimple"]()
        return getattr(implementation, implementation.FUNCTION)(
            model=model, double_layers=double_layers, single_layers=single_layers,
            start_percent=start_percent, end_percent=end_percent)


class SoyaMossSwapTextEncodeV2_mdsoya:
    """Encode a swap_text layout JSON with the Hangul syllable split.

    The MOSS Toolkit's CaptionHelper hard-imports anime-tools, which requires
    Python 3.13 and torch >= 2.12. swap_text only needs the layout string and
    the tokenizer split, so this node does that directly with ComfyUI's CLIP.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "prompt_json": ("STRING", {"forceInput": True}),
            },
            "optional": {
                "caption_key": ("STRING", {"default": "workflow.detailer.layout"}),
            },
        }

    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "encode"
    CATEGORY = "Soya/Illustration V2"
    DESCRIPTION = "MOSS swap_text layout JSON -> CONDITIONING (Hangul syllable split)."

    @staticmethod
    def _read(payload, key):
        value = payload
        for part in str(key).strip().removeprefix("fields.").split("."):
            if not isinstance(value, dict) or part not in value:
                raise ValueError(f"JSON prompt is missing {key}")
            value = value[part]
        return value

    def encode(self, clip, prompt_json, caption_key="workflow.detailer.layout"):
        # Imported here so the module also loads as a standalone test fixture.
        from .soya_moss_token_split import has_hangul, split_clip

        payload = read_payload(prompt_json)
        text = self._read(payload, caption_key)
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"JSON prompt requires a layout string at {caption_key}")
        text = text.strip()
        encoder = split_clip(clip) if has_hangul(text) else clip
        from .soya_model_memory import model_phase
        with model_phase(encoder.patcher, read_field(payload, "workflow.sequential_offload", False) is True,
                         "text encoder", auto_guard=True):
            return (encoder.encode_from_tokens_scheduled(encoder.tokenize(text)),)


def register_illustration_v2(class_mappings, display_mappings):
    from .soya_snapref_moss import SoyaMossSnapRefV2_mdsoya, hook_memory_release
    from .soya_face_tracking import hook_memory_release as hook_face_tracking_release
    hook_memory_release()
    hook_face_tracking_release()
    class_mappings["SoyaMossSnapRefV2_mdsoya"] = SoyaMossSnapRefV2_mdsoya
    display_mappings["SoyaMossSnapRefV2_mdsoya"] = "MOSS SnapRef V2 (Soya JSON)"
    from .soya_moss_i2i_reference import SoyaMossI2iReferenceV2_mdsoya
    class_mappings["SoyaMossI2iReferenceV2_mdsoya"] = SoyaMossI2iReferenceV2_mdsoya
    display_mappings["SoyaMossI2iReferenceV2_mdsoya"] = "MOSS i2i Reference V2 (Soya)"
    from .soya_moss_dialogue_repair import SoyaMossDialogueRepairV2_mdsoya
    class_mappings["SoyaMossDialogueRepairV2_mdsoya"] = SoyaMossDialogueRepairV2_mdsoya
    display_mappings["SoyaMossDialogueRepairV2_mdsoya"] = "MOSS Dialogue Repair V2 (Soya)"
    class_mappings["SoyaMossPromptEncodeV2_mdsoya"] = SoyaMossPromptEncodeV2_mdsoya
    display_mappings["SoyaMossPromptEncodeV2_mdsoya"] = "MOSS Prompt Encode V2 (Soya JSON)"
    class_mappings["SoyaMossSwapTextEncodeV2_mdsoya"] = SoyaMossSwapTextEncodeV2_mdsoya
    display_mappings["SoyaMossSwapTextEncodeV2_mdsoya"] = "MOSS Swap Text Encode V2 (Soya JSON)"
    class_mappings["SoyaMossNegativeEncodeV2_mdsoya"] = SoyaMossNegativeEncodeV2_mdsoya
    display_mappings["SoyaMossNegativeEncodeV2_mdsoya"] = "MOSS Negative Encode V2 (Soya JSON)"
    class_mappings["SoyaMossOptionalLoraV2_mdsoya"] = SoyaMossOptionalLoraV2_mdsoya
    display_mappings["SoyaMossOptionalLoraV2_mdsoya"] = "MOSS Optional LoRA V2 (Soya JSON)"
    class_mappings["SoyaMossSkipLayerGuidanceV2_mdsoya"] = SoyaMossSkipLayerGuidanceV2_mdsoya
    display_mappings["SoyaMossSkipLayerGuidanceV2_mdsoya"] = "MOSS Skip Layer Guidance V2 (Soya JSON)"
    class_mappings["SoyaRenderTargetSelect_mdsoya"] = SoyaRenderTargetSelect_mdsoya
    display_mappings["SoyaRenderTargetSelect_mdsoya"] = "Render Target Select (Soya JSON)"
    class_mappings["SoyaInpaintJSONV2_mdsoya"] = SoyaInpaintJSONV2_mdsoya
    display_mappings["SoyaInpaintJSONV2_mdsoya"] = "Inpainting Inputs V2 (Soya JSON)"
    class_mappings["SoyaModelPreload_mdsoya"] = SoyaModelPreload_mdsoya
    display_mappings["SoyaModelPreload_mdsoya"] = "Load Image Model (Soya)"
    specs = json.loads(Path(__file__).with_name("illustration_v2_specs.json").read_text(encoding="utf-8"))
    # Original SOYA classes are available here. Other packages finish loading
    # before INPUT_TYPES or execution resolves their registered classes.
    originals = dict(class_mappings)

    def make_node(spec):
        sampling = spec.get("sampling")
        model = spec.get("model")
        clip_device = spec.get("clip_device")
        reuse_outputs = spec["base"] in REUSABLE_BASES
        is_moss_node = "_moss_" in spec["name"].lower()
        is_moss_phase_node = is_moss_node and spec["base"] in PHASE_NODES

        def base_class():
            if spec["base"] in originals:
                base = originals[spec["base"]]
            else:
                import nodes
                base = nodes.NODE_CLASS_MAPPINGS[spec["base"]]
            core = {"SoyaFirstSampler_mdsoya": "soya_first_sampler_v2_core",
                    "SoyaIPAPatchMaker_mdsoya": "soya_face_match_v2_core",
                    "SoyaCharLoraFaceDetailer_mdsoya": "soya_char_lora_face_detailer_v2_core",
                    "SoyaCharLoraEyeDetailer_mdsoya": "soya_char_lora_eye_detailer_v2_core",
                    "SoyaHandDetailerToggle_mdsoya": "soya_hand_detailer_toggle_v2_core"}.get(spec["base"])
            if core:
                module = importlib.import_module(base.__module__.rsplit(".", 1)[0] + "." + core)
                return getattr(module, spec["base"])
            return base

        class JsonNode:
            RETURN_TYPES = tuple(spec["output"])
            RETURN_NAMES = tuple(spec["output_name"])
            OUTPUT_IS_LIST = tuple(spec["output_is_list"])
            INPUT_IS_LIST = spec.get("input_is_list", False)
            OUTPUT_NODE = spec.get("output_node", False)
            FUNCTION = "execute"
            CATEGORY = "Soya/Illustration V2"
            DESCRIPTION = "Reads its own fields from the shared illustration JSON prompt."

            @classmethod
            def INPUT_TYPES(cls):
                try:
                    implementation = base_class()
                except (KeyError, AttributeError):
                    # Optional third-party bases (for example the OpenMOSS MOSS
                    # loaders) may not be installed. Keep this node harmless so
                    # ComfyUI's global object_info request still succeeds.
                    logging.warning(
                        "[Soya:JSONReuse] 기반 노드가 없어 %s를 비활성화합니다: %s",
                        spec["name"], spec["base"])
                    return {"required": {"prompt_json": ("STRING", {"forceInput": True})}}
                result = copy.deepcopy(implementation.INPUT_TYPES())
                for group in ("required", "optional"):
                    for name in list(result.get(group, {})):
                        if (name in spec["json_inputs"] or name in spec.get("fixed_inputs", {})
                                or sampling and name in sampling["inputs"]
                                or model and name == model["input"] and not model.get("fallback_widget")):
                            result[group].pop(name)
                result.setdefault("required", {})["prompt_json"] = ("STRING", {"forceInput": True})
                if spec["base"] == "CLIPTextEncode":
                    result.setdefault("optional", {})["json_key"] = ("STRING", {
                        "default": spec["json_inputs"]["text"]["key"],
                        "multiline": False,
                        "tooltip": "JSON field to encode, e.g. ANIMA_CONTENT, SDXL_CONTENT or NEGATIVE_ANIMA. "
                                   "Separate keys with commas to combine them in order, e.g. ANIMA_QUALITY, ANIMA_CONTENT. "
                                   "The fields. prefix is optional for each key.",
                    })
                if sampling:
                    result.setdefault("optional", {})["sampling_key"] = ("STRING", {
                        "default": sampling["key"], "multiline": False,
                        "tooltip": "JSON settings object under fields. Reads " + ", ".join(sampling["inputs"])
                                   + ". Choose the ANIMA or ILXL block for this stage.",
                    })
                if model and not model.get("fallback_widget"):
                    result.setdefault("optional", {})["model_key"] = ("STRING", {
                        "default": model["key"], "multiline": False,
                        "tooltip": "JSON field containing the installed model filename, e.g. " + model["key"]
                                   + ". The fields. prefix is optional.",
                    })
                if clip_device and clip_device.get("fallback_widget"):
                    result.setdefault("optional", {})[clip_device["input"]] = (list(CLIP_DEVICES), {"advanced": True})
                if spec["base"] == "SoyaFirstSampler_mdsoya":
                    # Keep existing saved widget positions, including sampling_key.
                    optional = result["optional"]
                    optional["snapref_fidelity"] = optional.pop("snapref_fidelity")
                if spec["base"] == "SoyaHiresfixToggle_mdsoya" and sampling["key"] == "ANIMA_HIRESFIX":
                    result.setdefault("optional", {})["clip"] = ("CLIP",)
                if spec["name"] == "SoyaKSamplerV2_moss_mdsoya":
                    result.setdefault("optional", {})["vae"] = ("VAE",)
                return result

            def prepare_inputs(self, prompt_json, kwargs):
                # Keep the large parsed payload in this short-lived frame only.
                if self.INPUT_IS_LIST:
                    prompt_json = prompt_json[0]
                json_keys = None
                if spec["base"] == "CLIPTextEncode":
                    json_key = kwargs.pop("json_key", spec["json_inputs"]["text"]["key"])
                    if self.INPUT_IS_LIST:
                        json_key = json_key[0]
                    json_keys = [key.strip().removeprefix("fields.") for key in json_key.split(",")]
                    if not all(json_keys):
                        raise ValueError("json_key must contain non-empty field names, e.g. ANIMA_QUALITY, ANIMA_CONTENT")
                payload = read_payload(prompt_json)
                resolved = dict(spec.get("fixed_inputs", {}))
                if model:
                    model_key = kwargs.pop("model_key", model["key"])
                    if self.INPUT_IS_LIST:
                        model_key = model_key[0]
                    model_key = model_key.strip().removeprefix("fields.")
                    if not model_key:
                        raise ValueError("model_key must name a JSON field containing a model filename")
                    fallback = kwargs.get(model["input"]) if model.get("fallback_widget") else None
                    filename = read_field(payload, model_key, fallback)
                    if not isinstance(filename, str) or not filename.strip():
                        raise ValueError(f"JSON prompt requires a model filename at {model_key}")
                    filename = filename.strip()
                    schema = base_class().INPUT_TYPES()
                    declarations = {**schema.get("required", {}), **schema.get("optional", {})}
                    matched_filename = _resolve_model_choice(filename, declarations[model["input"]][0])
                    if matched_filename is None:
                        raise ValueError(f"Model {filename!r} from {model_key} is not available for {spec['base']}")
                    resolved[model["input"]] = matched_filename
                if clip_device:
                    device_value = read_field(payload, clip_device["key"])
                    if device_value is not None:
                        if not isinstance(device_value, str):
                            raise ValueError(f"{clip_device['key']} must be default, gpu, or cpu: {device_value!r}")
                        normalized_device = device_value.strip().lower()
                        if normalized_device not in CLIP_DEVICES:
                            raise ValueError(f"{clip_device['key']} must be default, gpu, or cpu: {device_value!r}")
                        resolved[clip_device["input"]] = normalized_device
                moss_hiresfix_bypass = spec["name"] in MOSS_HIRESFIX_NODES and not _moss_hiresfix_enabled(payload)
                if moss_hiresfix_bypass:
                    if spec["name"] == "SoyaScaleByV2_moss_mdsoya":
                        resolved["scale_by"] = 1.0
                    elif spec["name"] == "SoyaResizeToggleV2_moss_mdsoya":
                        resolved["enable"] = "false"
                        resolved["target_width"] = (
                            field_value(payload, "workflow.width", "INT")
                            if read_field(payload, "workflow.width") is not None else 0
                        )
                        resolved["target_height"] = (
                            field_value(payload, "workflow.height", "INT")
                            if read_field(payload, "workflow.height") is not None else 0
                        )
                    elif spec["name"] == "SoyaHiresfixToggleV2_moss_mdsoya":
                        resolved["enable"] = "false"
                        resolved["seed"] = (
                            field_value(payload, "workflow.seed", "INT")
                            if read_field(payload, "workflow.seed") is not None else 0
                        )
                else:
                    for name, binding in spec["json_inputs"].items():
                        if name == "text" and json_keys is not None:
                            values = []
                            for key in json_keys:
                                if read_field(payload, key, _MISSING) is _MISSING:
                                    raise ValueError(f"JSON prompt is missing {key}; check json_key on this CLIP Text Encode node")
                                values.append(field_value(payload, key, binding["type"]))
                            resolved[name] = ", ".join(value for value in values if value)
                        else:
                            resolved[name] = field_value(payload, binding["key"], binding["type"])
                if sampling:
                    sampling_key = kwargs.pop("sampling_key", sampling["key"])
                    if self.INPUT_IS_LIST:
                        sampling_key = sampling_key[0]
                    sampling_key = sampling_key.strip().removeprefix("fields.")
                    if not sampling_key:
                        raise ValueError("sampling_key must name a JSON settings object")
                    if moss_hiresfix_bypass and read_field(payload, sampling_key) is None:
                        resolved.update(MOSS_HIRESFIX_BYPASS_SAMPLING)
                    else:
                        schema = base_class().INPUT_TYPES()
                        declarations = {**schema.get("required", {}), **schema.get("optional", {})}
                        resolved.update(sampling_values(payload, sampling_key, sampling, declarations))
                if self.INPUT_IS_LIST:
                    resolved = {key: [value] for key, value in resolved.items()}
                kwargs.update(resolved)
                fields = payload.get("fields", {})
                from .soya_model_memory import resolve_snapref_cache_max
                snapref_cache_max = resolve_snapref_cache_max(payload)
                if spec["base"] == "SoyaFirstSampler_mdsoya":
                    multi = fields.get("MULTI_CHAR", {})
                    masks = regional_masks(payload)
                    snapref_cfg = fields.get("SNAPREF", {})
                    refs = snapref_cfg.get("references", [])
                    names = multi.get("char_name_list", []) if multi.get("enable") else list(dict.fromkeys(item["CHAR"] for item in refs))
                    by_name = stage_reference_images(payload, "first")
                    if not multi.get("enable") and len(names) > 1:
                        if bool(snapref_cfg.get("two_characters", False)) and len(names) <= 2:
                            combined = [by_name[name][0] for name in names if name in by_name and by_name[name]]
                            images = {1: combined} if combined else {}
                        else:
                            raise ValueError("Multiple SnapRef references require regional RGB masks")
                    else:
                        images = {index + 1: by_name[name] for index, name in enumerate(names) if name in by_name}
                    kwargs.update(
                        _embedded_region_masks=masks,
                        _embedded_reference_images=images,
                        _embedded_style_references=stage_style_reference_images(payload, "first"),
                        _style_reference_settings=style_reference_settings(payload),
                        _snapref_cache_max=snapref_cache_max,
                    )
                    bg_i2i = _resolve_bg_i2i(payload, "anima")
                    if bg_i2i is not None:
                        kwargs["_bg_i2i"] = bg_i2i
                    from .soya_nag import NAG_KEY, resolve_nag_config
                    nag_config = resolve_nag_config(read_field(payload, NAG_KEY), "anima")
                    if nag_config is not None:
                        kwargs["_nag_config"] = nag_config
                elif spec["name"] in {"SoyaKSamplerV2_moss_mdsoya", "SoyaKSamplerV2_720e4d13_mdsoya"}:
                    if spec["name"] == "SoyaKSamplerV2_moss_mdsoya":
                        bg_i2i = _resolve_bg_i2i(payload, "moss")
                        if bg_i2i is not None:
                            kwargs["_bg_i2i"] = bg_i2i
                    from .soya_nag import NAG_KEY, resolve_nag_config
                    nag_config = resolve_nag_config(read_field(payload, NAG_KEY), "moss")
                    if nag_config is not None:
                        kwargs["_nag_config"] = nag_config
                elif spec["name"] == "SoyaHiresfixToggleV2_moss_mdsoya":
                    if not moss_hiresfix_bypass and str(kwargs.get("enable", "")).strip().lower() in {"true", "1", "yes", "on"}:
                        from .soya_nag import NAG_KEY, resolve_nag_config
                        nag_config = resolve_nag_config(read_field(payload, NAG_KEY), "moss")
                        if nag_config is not None:
                            kwargs["_nag_config"] = nag_config
                elif spec["base"] in {"SoyaHiresfixToggle_mdsoya", "SoyaHiresfixSpectrumToggle_mdsoya"} and sampling["key"] == "ANIMA_HIRESFIX":
                    if str(kwargs["enable"]).strip().lower() in {"true", "1", "yes", "on"}:
                        from .soya_face_tracking import TRACKED_REGION_MASKS
                        multi = fields.get("MULTI_CHAR", {})
                        tracked_masks = kwargs["model"].get_attachment(TRACKED_REGION_MASKS) if multi.get("enable") else None
                        if tracked_masks:
                            print("[FACE_TRACK_MASK] ANIMA hires.fix using tracked regional masks")
                        kwargs["_hires_regions"] = {
                            "multi": multi, "masks": tracked_masks or regional_masks(payload),
                            "lora_activate": fields.get("LORA_ACTIVATE", False),
                            "lora_data": fields.get("LORA_DATA", {"list": []}),
                            "images": stage_reference_images(payload, "hires"),
                            "settings": {
                                **{key: value for key, value in fields.get("SNAPREF", {}).items() if key != "references"},
                                "snapref_cache_max": snapref_cache_max,
                            },
                            "style_images": stage_style_reference_images(payload, "hires"),
                            "style_settings": style_reference_settings(payload),
                        }
                        from .soya_nag import NAG_KEY, resolve_nag_config
                        nag_config = resolve_nag_config(read_field(payload, NAG_KEY), "anima")
                        if nag_config is not None:
                            kwargs["_nag_config"] = nag_config
                elif spec["base"] in {"SoyaCharLoraFaceDetailer_mdsoya", "SoyaCharLoraEyeDetailer_mdsoya"}:
                    if kwargs.get("base_model", "").strip() == "anima" and str(kwargs["enable"]).strip().lower() in {"true", "1", "yes"}:
                        stage = "face" if spec["base"] == "SoyaCharLoraFaceDetailer_mdsoya" else "eye"
                        kwargs["_reference_images"] = stage_reference_images(payload, stage)
                        kwargs["_reference_settings"] = {
                            **{key: value for key, value in fields.get("SNAPREF", {}).items() if key != "references"},
                            "snapref_cache_max": snapref_cache_max,
                        }
                        kwargs["_style_reference_images"] = stage_style_reference_images(payload, stage)
                        kwargs["_style_reference_settings"] = style_reference_settings(payload)
                elif spec["base"] == "SoyaHandDetailerToggle_mdsoya" and sampling["key"] == "ANIMA_HAND_DETAILER":
                    if str(kwargs["enable"]).strip().lower() in {"true", "1", "yes", "on"}:
                        images = stage_reference_images(payload, "hand")
                        style_images = stage_style_reference_images(payload, "hand")
                        if images or style_images:
                            multi = fields.get("MULTI_CHAR", {})
                            kwargs["_hand_references"] = {
                                "masks": regional_masks(payload),
                                "names": multi["char_name_list"] if multi.get("enable") else list(images),
                                "images": images,
                                "settings": {
                                    **{key: value for key, value in fields.get("SNAPREF", {}).items() if key != "references"},
                                    "snapref_cache_max": snapref_cache_max,
                                },
                                "style_images": style_images,
                                "style_settings": style_reference_settings(payload),
                            }
                elif spec["base"] == "SoyaIPAPatchMaker_mdsoya":
                    import torch
                    entries = fields.get("FACE_EMBEDDINGS", [])
                    kwargs["embed_cache_data"] = json.dumps({"list": [
                        {"CHAR": entry["CHAR"], "emb_path": entry["asset"]} for entry in entries]})
                    kwargs["_embedded_caches"] = {
                        entry["CHAR"]: torch.load(io.BytesIO(asset_bytes(payload, entry["asset"])),
                                                  map_location="cpu", weights_only=True)
                        for entry in entries
                    }
                if spec["base"] in PHASE_NODES:
                    kwargs["_sequential_offload"] = read_field(payload, "workflow.sequential_offload", False) is True
                del payload, fields
                return kwargs

            def execute(self, prompt_json, **kwargs):
                kwargs = self.prepare_inputs(prompt_json, kwargs)
                raw_input_model = kwargs.get("model")
                if spec["base"] in SAGE_ATTENTION_BASES and "sage_attention" in kwargs:
                    kwargs["sage_attention"] = _resolve_sage_attention_mode(
                        kwargs["sage_attention"], spec["name"]
                    )
                sequential_offload = kwargs.pop("_sequential_offload", False)
                if spec["base"] == "SoyaBatchLoraLoader_mdsoya":
                    # Style/background LoRAs stay merged and cached. Only the
                    # changing ANIMA character branch uses residual adapters.
                    kwargs["_character_loras"] = (
                        spec["json_inputs"]["lora_list"]["key"] == "LORA_DATA"
                        and kwargs.get("base_filter", "").strip() == "anima"
                    )
                # The graph owns the shared source; this node no longer needs it.
                del prompt_json
                if ((sequential_offload or is_moss_phase_node) and spec["base"] in COMPOSITE_SAMPLERS
                        and str(kwargs.get("enable", True)).strip().lower() in {"true", "1", "yes", "on"}):
                    from .soya_model_memory import PhaseIO, sequential_sampling_model
                    if kwargs.get("clip") is not None:
                        kwargs["clip"] = PhaseIO(
                            kwargs["clip"], "text encoder",
                            {"encode_from_tokens", "encode_from_tokens_scheduled"},
                            enabled=sequential_offload, auto_guard=is_moss_phase_node,
                        )
                    if kwargs.get("vae") is not None:
                        kwargs["vae"] = PhaseIO(
                            kwargs["vae"], "VAE",
                            {"encode", "encode_tiled", "decode", "decode_tiled"},
                            enabled=sequential_offload, auto_guard=is_moss_phase_node,
                        )
                    if spec["base"] == "SoyaFirstSampler_mdsoya":
                        # Preserve the actual input patcher as the character LoRA cache key.
                        kwargs["_sequential_offload"] = True
                    else:
                        kwargs["model"] = sequential_sampling_model(
                            kwargs["model"],
                            enabled=sequential_offload,
                            auto_guard=is_moss_phase_node,
                        )
                bg_i2i = kwargs.pop("_bg_i2i", None)
                moss_vae = kwargs.pop("vae", None) if spec["name"] == "SoyaKSamplerV2_moss_mdsoya" else None
                if bg_i2i is not None:
                    model_opts = getattr(kwargs.get("model"), "model_options", None)
                    if isinstance(model_opts, dict) and model_opts.get("soya_bg_i2i_lllite_active"):
                        logging.info(
                            "[BG_I2I] ANIMA LLLite active -> sampling empty latent at denoise=1.0 "
                            "(ui_denoise=%.3f source=%r)",
                            bg_i2i["denoise"],
                            bg_i2i.get("name", ""),
                        )
                    else:
                        encode_vae = moss_vae if spec["name"] == "SoyaKSamplerV2_moss_mdsoya" else kwargs.get("vae")
                        if encode_vae is None:
                            raise ValueError("i2i 실행을 위해 VAE 연결이 필요합니다. 배경 전용 워크플로우를 선택하세요.")
                        kwargs["latent_image"] = _encode_bg_i2i_latent(
                            bg_i2i, encode_vae,
                            sequential_offload=sequential_offload,
                            auto_guard=is_moss_node,
                        )
                        kwargs["denoise"] = bg_i2i["denoise"]
                regions = kwargs.pop("_hires_regions", None)
                if regions is not None:
                    from .soya_illustration_stages import prepare_hires_model
                    kwargs["model"] = prepare_hires_model(kwargs["model"], kwargs.get("clip"), kwargs["vae"],
                                                          kwargs["positive"], kwargs["image"], **regions)
                moss_mask_sink = None
                is_first_moss_sampler = spec["name"] in {"SoyaKSamplerV2_moss_mdsoya", "SoyaKSamplerV2_720e4d13_mdsoya"}
                if is_first_moss_sampler or spec["name"] == "SoyaHiresfixToggleV2_moss_mdsoya":
                    moss_sampler_active = (
                        spec["name"] != "SoyaHiresfixToggleV2_moss_mdsoya"
                        or str(kwargs.get("enable", "")).strip().lower() in {"true", "1", "yes", "on"}
                    )
                    if moss_sampler_active:
                        from .soya_moss_attention_routing import (
                            MOSS_ATTN_MASKS_ATTACHMENT,
                            MOSS_CHAR_TOKENS_META_KEY,
                            MOSS_OBJECT_TOKENS_META_KEY,
                            MOSS_TEXT_TOKENS_META_KEY,
                            model_needs_moss_attention_routing,
                            patch_moss_attention_router,
                        )
                        from .soya_moss_balloon_scout import (
                            MOSS_SCOUT_CONTEXT_KEY,
                            MOSS_SCOUT_POSITIVE_ATTACHMENT,
                            encode_moss_layout_conditioning,
                            plan_balloons_from_silhouettes,
                            run_attention_scout,
                        )
                        positive = kwargs.get("positive")
                        token_info = None
                        object_token_info = None
                        text_token_info = None
                        scout_ctx = None
                        if (
                            isinstance(positive, (list, tuple))
                            and positive
                            and isinstance(positive[0], (list, tuple))
                            and len(positive[0]) >= 2
                            and isinstance(positive[0][1], dict)
                        ):
                            token_info = positive[0][1].get(MOSS_CHAR_TOKENS_META_KEY)
                            object_token_info = positive[0][1].get(MOSS_OBJECT_TOKENS_META_KEY)
                            text_token_info = positive[0][1].get(MOSS_TEXT_TOKENS_META_KEY)
                            scout_ctx = positive[0][1].get(MOSS_SCOUT_CONTEXT_KEY)

                        if (
                            spec["name"] == "SoyaHiresfixToggleV2_moss_mdsoya"
                            and isinstance(scout_ctx, dict)
                            and raw_input_model is not None
                            and hasattr(raw_input_model, "get_attachment")
                        ):
                            scout_pos = raw_input_model.get_attachment(MOSS_SCOUT_POSITIVE_ATTACHMENT)
                            if scout_pos is not None:
                                kwargs["positive"] = scout_pos
                                positive = scout_pos
                                if (
                                    isinstance(positive, (list, tuple))
                                    and positive
                                    and isinstance(positive[0], (list, tuple))
                                    and len(positive[0]) >= 2
                                    and isinstance(positive[0][1], dict)
                                ):
                                    token_info = positive[0][1].get(MOSS_CHAR_TOKENS_META_KEY)
                                    object_token_info = positive[0][1].get(MOSS_OBJECT_TOKENS_META_KEY)
                                    text_token_info = positive[0][1].get(MOSS_TEXT_TOKENS_META_KEY)
                                    scout_ctx = None

                        if is_first_moss_sampler and isinstance(scout_ctx, dict):
                            prefix_cache = scout_ctx.pop("prefix_cache", None)
                            try:
                                pass2_layout = scout_ctx["layout"]
                                orig_source_indices = None
                                try:
                                    scout_data = {}
                                    if token_info is not None or object_token_info is not None:
                                        scout_data = run_attention_scout(
                                            model=raw_input_model if raw_input_model is not None else kwargs["model"],
                                            scout_positive=positive,
                                            negative=kwargs["negative"],
                                            latent_image=kwargs["latent_image"],
                                            seed=int(kwargs.get("seed", 0)),
                                            steps=int(kwargs.get("steps") or 5),
                                            scheduler=str(kwargs.get("scheduler") or "simple"),
                                            scout_token_info=token_info,
                                            scout_object_token_info=object_token_info,
                                            sequential_offload=sequential_offload,
                                            auto_guard=is_moss_phase_node,
                                        )
                                    scout_weights = scout_data.get("weights_chw")
                                    scout_chars = scout_data.get("char_names") or []
                                    scout_obj_weights = scout_data.get("obj_weights_khw")
                                    has_missing_text_bbox = any(
                                        isinstance(it, dict)
                                        and str(it.get("label") or "").strip().lower() == "text"
                                        and it.get("bbox") is None
                                        for it in (scout_ctx["layout"].get("items") or ())
                                    )
                                    if (
                                        (scout_weights is not None and scout_chars)
                                        or scout_obj_weights is not None
                                        or has_missing_text_bbox
                                    ):
                                        pass2_layout, orig_source_indices, scout_summary = plan_balloons_from_silhouettes(
                                            scout_ctx["layout"],
                                            scout_ctx.get("dialogue_meta") or [],
                                            scout_weights,
                                            scout_chars,
                                            occ_weights_mhw=scout_data.get("occ_weights_mhw"),
                                            occ_item_indices=scout_data.get("occ_item_indices"),
                                            obj_weights_khw=scout_obj_weights,
                                            obj_item_indices=scout_data.get("obj_item_indices"),
                                        )
                                        logging.info(
                                            "[MOSS:SCOUT] planned %d balloon(s): %s",
                                            len(scout_summary),
                                            scout_summary,
                                        )
                                except Exception as exc:
                                    logging.warning("[MOSS:SCOUT] fallback to original layout after error: %s", exc)

                                pass2_cond = encode_moss_layout_conditioning(
                                    scout_ctx["clip"],
                                    pass2_layout,
                                    routing="attention",
                                    sequential_offload=bool(scout_ctx.get("sequential_offload")),
                                    orig_source_indices=orig_source_indices,
                                    prefix_cache=prefix_cache,
                                )
                            finally:
                                prefix_cache = None
                            kwargs["positive"] = pass2_cond
                            if raw_input_model is not None and hasattr(raw_input_model, "set_attachments"):
                                raw_input_model.set_attachments(MOSS_SCOUT_POSITIVE_ATTACHMENT, pass2_cond)
                            positive = pass2_cond
                            meta_p2 = (
                                positive[0][1]
                                if (
                                    isinstance(positive, (list, tuple)) and positive
                                    and isinstance(positive[0], (list, tuple)) and len(positive[0]) >= 2
                                    and isinstance(positive[0][1], dict)
                                )
                                else {}
                            )
                            token_info = meta_p2.get(MOSS_CHAR_TOKENS_META_KEY)
                            object_token_info = meta_p2.get(MOSS_OBJECT_TOKENS_META_KEY)
                            text_token_info = meta_p2.get(MOSS_TEXT_TOKENS_META_KEY)

                        needs_routing = model_needs_moss_attention_routing(kwargs.get("model"))
                        should_probe_for_preview = is_first_moss_sampler and (
                            token_info is not None or object_token_info is not None or text_token_info is not None
                        )
                        if needs_routing or should_probe_for_preview:
                            cached_masks = None
                            if (
                                spec["name"] == "SoyaHiresfixToggleV2_moss_mdsoya"
                                and raw_input_model is not None
                                and hasattr(raw_input_model, "get_attachment")
                            ):
                                cached_masks = raw_input_model.get_attachment(MOSS_ATTN_MASKS_ATTACHMENT)
                            if (
                                cached_masks is not None
                                or token_info is not None
                                or object_token_info is not None
                                or text_token_info is not None
                            ):
                                if is_first_moss_sampler:
                                    moss_mask_sink = {}
                                kwargs["model"] = patch_moss_attention_router(
                                    kwargs["model"],
                                    token_info,
                                    object_token_info=object_token_info if is_first_moss_sampler else None,
                                    text_token_info=text_token_info if is_first_moss_sampler else None,
                                    steps=int(kwargs.get("steps") or 5),
                                    cached_masks=cached_masks,
                                    source_model=raw_input_model if cached_masks is None else None,
                                    mask_sink=moss_mask_sink,
                                )
                if spec["base"] != "SoyaFirstSampler_mdsoya":
                    nag_config = kwargs.pop("_nag_config", None)
                    if isinstance(nag_config, dict) and nag_config.get("enabled"):
                        from .soya_nag import patch_anima_nag, patch_moss_nag
                        patch_fn = (
                            patch_moss_nag
                            if is_moss_node or spec["name"] == "SoyaKSamplerV2_720e4d13_mdsoya"
                            else patch_anima_nag
                        )
                        kwargs["model"] = patch_fn(
                            kwargs["model"], kwargs["negative"],
                            scale=nag_config["scale"],
                            alpha=nag_config["alpha"],
                            tau=nag_config["tau"],
                        )
                if spec["base"] == "SoyaHiresfixToggle_mdsoya":
                    kwargs.pop("clip", None)
                hand = kwargs.pop("_hand_references", None)
                if hand is not None:
                    from functools import partial
                    from .soya_illustration_stages import prepare_hand_model
                    kwargs["_reference_model"] = partial(prepare_hand_model, clip=kwargs["clip"], **hand)
                if not hasattr(self, "_implementation"):
                    self._implementation = base_class()()
                def execute_implementation():
                    if spec["base"] == "CLIPLoader" and kwargs.get("device") == "gpu":
                        return _load_clip_on_gpu(
                            self._implementation,
                            clip_name=kwargs["clip_name"],
                            type=kwargs.get("type", "stable_diffusion"),
                        )
                    if spec["base"] == "VAELoader":
                        return _load_vae_with_rgba_support(
                            self._implementation,
                            vae_name=kwargs["vae_name"],
                        )
                    execute = getattr(self._implementation, self._implementation.FUNCTION)
                    if (not sequential_offload and not is_moss_phase_node) or spec["base"] in COMPOSITE_SAMPLERS:
                        return execute(**kwargs)
                    from .soya_model_memory import model_phase
                    sampling = spec["base"] in {"KSampler", "MossSpectrumKSampler"}
                    if sampling:
                        patcher, phase = kwargs["model"], "DiT"
                    elif spec["base"] == "VAEDecode":
                        patcher, phase = kwargs["vae"].patcher, "VAE"
                    else:
                        patcher, phase = kwargs["clip"].patcher, "text encoder"
                    with model_phase(
                        patcher,
                        sequential_offload,
                        phase,
                        release_after=sampling,
                        auto_guard=is_moss_phase_node,
                    ):
                        return execute(**kwargs)
                if reuse_outputs:
                    return reuse_resolved_output(
                        self, kwargs, execute_implementation, spec["name"])
                result = execute_implementation()
                if is_first_moss_sampler and isinstance(moss_mask_sink, dict) and moss_mask_sink.get("exported") is not None:
                    from .soya_moss_attention_routing import export_attention_mask_bundle
                    exported_masks = moss_mask_sink["exported"]
                    reference, mask_entries = export_attention_mask_bundle(exported_masks)
                    face_positions = list(exported_masks.get("face_positions") or [])
                    text_positions = list(exported_masks.get("text_positions") or [])
                    mask_ui = {}
                    if reference is not None:
                        mask_ui["soya_dynamic_mask"] = [reference]
                        mask_ui["soya_moss_mask_chars"] = list(exported_masks.get("char_names") or [])
                        if mask_entries:
                            mask_ui["soya_moss_mask_entries"] = mask_entries
                    if face_positions:
                        mask_ui["soya_face_positions"] = face_positions
                    if text_positions:
                        mask_ui["soya_text_positions"] = text_positions
                    if mask_ui:
                        if isinstance(result, dict):
                            merged_ui = dict(result.get("ui") or {})
                            merged_ui.update(mask_ui)
                            return {**result, "ui": merged_ui}
                        return {"ui": mask_ui, "result": result}
                return result

        if model and model.get("fallback_widget"):
            # The graph widget may name a different file than the prompt. Check
            # the resolved filename against Comfy's inventory in prepare_inputs.
            JsonNode.VALIDATE_INPUTS = staticmethod(lambda clip_name: isinstance(clip_name, str))
        if spec["base"] == "SoyaFirstSampler_mdsoya":
            # Queueing the same fixed seed explicitly requests another sample.
            # Only this node and its descendants are invalidated, not loaders.
            JsonNode.IS_CHANGED = classmethod(lambda cls, **kwargs: float("nan"))
        JsonNode.__name__ = spec["name"]
        return JsonNode

    for name, spec in specs.items():
        class_mappings[name] = make_node(spec)
        display_mappings[name] = spec["display_name"]
    from .soya_spatial_face_context import NODE_NAME, SoyaSpatialFaceContextV2
    class_mappings[NODE_NAME] = SoyaSpatialFaceContextV2
    display_mappings[NODE_NAME] = "Spatial Face Context V2 (no identity cache)"
