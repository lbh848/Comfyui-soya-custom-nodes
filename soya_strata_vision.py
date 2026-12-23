"""Stateless Qwen4 multimodal analysis backed by a resident, handoff-managed Strata runtime."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import logging

from .soya_gemma4_context import fit_history
from .soya_strata_runtime import get_strata_manager, install_status_route

LOGGER = logging.getLogger(__name__)
MAX_IMAGES = 10
SUPPORTED_SCHEMAS = ("soya.gemma4.vision.v1", "soya.gemma4.vision.v2", "soya.local_llm.vision.v1")
DEFAULT_MODEL_SUBDIR = "qwen4-35b-a3b-uncensored"
DEFAULT_SHARD1_FILENAME = "Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf"
DEFAULT_SHARD2_FILENAME = "Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00002-of-00002.gguf"
DEFAULT_MMPROJ_FILENAME = "mmproj-Qwen4-35B-A3B-abliterated-BF16.gguf"
DEFAULT_RUNTIME_DIR = "strata/0.1.79"
DEFAULT_PORT = 8096
_CTX_SLACK = 16


def _validate_image_asset(asset: dict, label: str) -> tuple[str, str]:
    if not isinstance(asset, dict) or not all(key in asset for key in ("encoding", "data", "sha256")):
        raise ValueError(f"{label} requires encoding, data, and sha256.")
    if asset.get("encoding") != "base64":
        raise ValueError(f"{label} must use base64 encoding.")
    encoded = str(asset.get("data") or "")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        raise ValueError(f"{label} has invalid base64 image data.") from None
    if not raw:
        raise ValueError(f"{label} image data is empty.")
    if hashlib.sha256(raw).hexdigest() != str(asset.get("sha256") or "").lower():
        raise ValueError(f"{label} sha256 mismatch.")
    media_type = str(asset.get("media_type") or "image/png").strip() or "image/png"
    return media_type, encoded


def decode_local_llm_request(prompt_json: str) -> tuple[list[tuple[str, str]], str, list]:
    payload = json.loads(prompt_json)
    if not isinstance(payload, dict) or payload.get("schema") not in SUPPORTED_SCHEMAS:
        raise ValueError("Expected a local LLM JSON request.")
    prompt = payload.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string.")
    history_ranges = payload.get("history_ranges", [])
    asset = payload.get("image")
    assets = payload.get("images")
    if asset is not None and assets is not None:
        raise ValueError("Specify either image or images, not both.")
    if assets is not None:
        if not isinstance(assets, list):
            raise ValueError("images must be a list of image assets.")
        if len(assets) > MAX_IMAGES:
            raise ValueError(f"At most {MAX_IMAGES} images are supported.")
        images = [_validate_image_asset(item, f"images[{index}]") for index, item in enumerate(assets)]
        return images, prompt, history_ranges
    if asset is None:
        return [], prompt, history_ranges
    return [_validate_image_asset(asset, "image")], prompt, history_ranges


class SoyaStrataVision_mdsoya:
    CATEGORY = "Soya/Util"
    FUNCTION = "analyze"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("response",)
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt_json": ("STRING", {"multiline": True, "default": ""}),
                "context_size": ("INT", {"default": 32768, "min": 8192, "max": 262144, "step": 256}),
                "max_tokens": ("INT", {"default": 8192, "min": 1, "max": 262144}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.05}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2147483647, "control_after_generate": True}),
                "gpu_device": ("INT", {"default": 0, "min": 0, "max": 15}),
                "runtime_dir": ("STRING", {"default": DEFAULT_RUNTIME_DIR}),
                "port": ("INT", {"default": DEFAULT_PORT, "min": 1024, "max": 65535}),
            },
            "optional": {
                "reasoning_effort": (["off", "low", "high", "xhigh"], {"default": "off"}),
                "vision_device": (["auto", "gpu", "cpu"], {"default": "auto"}),
                "thinking_mode": (["off", "on"], {"default": "off"}),
                "reasoning_budget": (["1024", "2048", "4096"], {"default": "2048"}),
                "preload_only": ("BOOLEAN", {"default": False}),
                "vram_headroom_mib": ("INT", {"default": 2048, "min": 0, "max": 2147483647}),
                "model_subdir": ("STRING", {"default": DEFAULT_MODEL_SUBDIR}),
                "shard1_filename": ("STRING", {"default": DEFAULT_SHARD1_FILENAME}),
                "shard2_filename": ("STRING", {"default": DEFAULT_SHARD2_FILENAME}),
                "mmproj_filename": ("STRING", {"default": DEFAULT_MMPROJ_FILENAME}),
            },
            "hidden": {"unique_id": "UNIQUE_ID", "dynprompt": "DYNPROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def analyze(
        self,
        prompt_json,
        context_size,
        max_tokens,
        temperature,
        seed,
        gpu_device,
        runtime_dir,
        port,
        unique_id=None,
        dynprompt=None,
        extra_pnginfo=None,
        reasoning_effort=None,
        vision_device="auto",
        thinking_mode="off",
        reasoning_budget="2048",
        preload_only=False,
        vram_headroom_mib=2048,
        model_subdir=DEFAULT_MODEL_SUBDIR,
        shard1_filename=DEFAULT_SHARD1_FILENAME,
        shard2_filename=DEFAULT_SHARD2_FILENAME,
        mmproj_filename=DEFAULT_MMPROJ_FILENAME,
    ):
        del dynprompt, vram_headroom_mib, reasoning_budget
        if reasoning_effort is not None and str(reasoning_effort).strip():
            effort = str(reasoning_effort).strip().lower()
            if effort not in ("off", "low", "high", "xhigh"):
                raise ValueError("Qwen4 reasoning effort must be off, low, high, or xhigh")
        else:
            effort = "high" if str(thinking_mode) == "on" else "off"
        images, prompt, history_ranges = ([], "", []) if preload_only else decode_local_llm_request(prompt_json)
        del prompt_json

        manager = get_strata_manager()
        base_url, model_id, effective_context_size = manager.ensure_ready(
            runtime_dir=str(runtime_dir or DEFAULT_RUNTIME_DIR),
            port=int(port),
            model_subdir=str(model_subdir or DEFAULT_MODEL_SUBDIR),
            shard1_filename=str(shard1_filename or DEFAULT_SHARD1_FILENAME),
            shard2_filename=str(shard2_filename or DEFAULT_SHARD2_FILENAME),
            mmproj_filename=str(mmproj_filename or DEFAULT_MMPROJ_FILENAME),
            context_size=int(context_size),
            gpu_device=int(gpu_device),
            vision_device=str(vision_device or "auto"),
        )
        if preload_only:
            return {"ui": {"text": ["공방-로컬 LLM 로드 완료"]}, "result": ("공방-로컬 LLM 로드 완료",)}

        context_limit = int(effective_context_size)
        requested_max_tokens = int(max_tokens)

        def count_budget(text: str) -> dict:
            input_tokens = manager.count_tokens(
                base_url=base_url,
                model_id=model_id,
                prompt=text,
                images=images,
            )
            return {
                "input_tokens": input_tokens,
                "context_limit": context_limit,
                "max_tokens": requested_max_tokens,
                "remaining": context_limit - input_tokens - requested_max_tokens - _CTX_SLACK,
            }

        prompt, context_budget = fit_history(prompt, history_ranges, count_budget)
        if context_budget["history_turns_removed"]:
            LOGGER.info("[SOYA Strata] History fitted to context: %s", context_budget)

        # Clamp max_tokens to Strata's strict prompt + max_new + slack <= context rule.
        available_output = context_limit - int(context_budget["input_tokens"]) - _CTX_SLACK
        effective_max_tokens = max(1, min(requested_max_tokens, available_output))

        # Follow Qwen4 recommended sampling per reasoning effort.
        if effort != "off":
            eff_temp, top_p, top_k, presence_penalty = 1.0, 0.95, 20, 0.0
        else:
            eff_temp, top_p, top_k, presence_penalty = float(temperature), 0.80, 20, 1.5

        response, thinking, usage, finish_reason = manager.stream_chat_completion(
            base_url=base_url,
            model_id=model_id,
            prompt=prompt,
            images=images,
            max_tokens=effective_max_tokens,
            temperature=eff_temp,
            top_p=top_p,
            top_k=top_k,
            presence_penalty=presence_penalty,
            seed=int(seed),
            reasoning_effort=effort,
            node_id=str(unique_id or "4"),
            extra_pnginfo=extra_pnginfo,
        )
        details = {
            "reasoning_text": thinking,
            "usage": usage,
            "finish_reason": finish_reason,
            "context_budget": context_budget,
        }
        return {
            "ui": {
                "text": [response],
                "soya_local_llm": [details],
                "soya_gemma4": [details],
            },
            "result": (response,),
        }


def register_strata_vision(class_mappings, display_name_mappings):
    class_mappings["SoyaStrataVision_mdsoya"] = SoyaStrataVision_mdsoya
    display_name_mappings["SoyaStrataVision_mdsoya"] = "Strata Qwen4 Vision (Soya)"
    install_status_route()
