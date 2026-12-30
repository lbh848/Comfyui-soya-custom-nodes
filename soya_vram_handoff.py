"""Unified VRAM and RAM handoff between ComfyUI models and resident local LLMs."""

from __future__ import annotations

import asyncio
from functools import wraps
import gc
import logging
import sys
import threading

import comfy.model_management as model_management

LOGGER = logging.getLogger(__name__)
_HANDOFF_LOCK = threading.RLock()
_LOCAL_LLM_HANDLERS: dict[str, object] = {}
_EVICTING_COMFY = threading.local()
_FREE_PATHS = frozenset({"/free", "/api/free"})
_MIDDLEWARE_MARKER = "__soya_local_llm_free_bridge__"
_ROUTE_MARKER = "__soya_local_llm_release_route__"


def _hook_installed(fn, attr: str) -> bool:
    """Return True when our wrapper exists anywhere in the current hook chain."""
    seen = set()
    while fn is not None and id(fn) not in seen:
        if getattr(fn, attr, False):
            return True
        seen.add(id(fn))
        fn = getattr(fn, "_orig", None) or getattr(fn, "__wrapped__", None)
    return False


def _is_evicting_comfy() -> bool:
    return bool(getattr(_EVICTING_COMFY, "active", False))


def release_local_llms(*, source: str, exclude: str | None = None, stop_servers: bool = False) -> dict[str, str]:
    """Release VRAM and RAM held by registered local LLM runtimes."""
    with _HANDOFF_LOCK:
        handlers = list(_LOCAL_LLM_HANDLERS.items())
    results: dict[str, str] = {}
    errors: list[str] = []
    for name, handler in handlers:
        if exclude is not None and name == exclude:
            continue
        try:
            status = handler(source=source, stop_server=stop_servers)
            results[name] = str(status or "released")
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    if errors:
        raise RuntimeError(
            "Local LLM runtime could not release GPU/RAM memory: " + "; ".join(errors)
        )
    return results


def _loaded_sibling(module_name: str):
    pkg = __package__
    if not pkg:
        return None
    return sys.modules.get(f"{pkg}.{module_name}")


def clear_soya_ram_caches(*, include_active_reuse: bool = True) -> list[str]:
    """Clear RAM-resident caches owned by already-loaded Soya custom node modules.

    Set ``include_active_reuse=False`` for mid-prompt RAM trims so active V2 loader
    reuse caches and CPU SnapRef latent caches stay intact across prompts.
    """
    cleared: list[str] = []

    def run_clear(module_name: str, label: str, action) -> None:
        mod = _loaded_sibling(module_name)
        if mod is None:
            return
        try:
            action(mod)
            cleared.append(label)
        except Exception as exc:
            LOGGER.warning("[SOYA LocalLLM] Failed clearing %s: %s", label, exc)

    if include_active_reuse:
        run_clear("soya_illustration_json_v2", "json_reuse", lambda m: m.clear_resolved_caches())
    run_clear("soya_stable_model_reuse", "stable_model_reuse", lambda m: m.clear_stable_model_reuse_cache())
    run_clear("soya_anima_tagger", "anima_tagger", lambda m: m._release_worker())
    run_clear("soya_wd14_tagger", "wd14_tagger", lambda m: m.clear_model_cache())
    run_clear(
        "soya_snapref",
        "snapref",
        lambda m: (m.clear_ref_latent_cache(), m.clear_adapter_cache()),
    )
    if include_active_reuse:
        run_clear(
            "soya_snapref_moss",
            "snapref_moss",
            lambda m: (m.release_all_adapters(), m.release_cache(), m.clear_ref_latent_cache()),
        )
    run_clear("soya_moss_i2i_reference", "moss_i2i_ref", lambda m: m._clear_older_caches())
    run_clear("soya_face_match_v2_core", "face_match_clip", lambda m: m._main_clip_cache.clear())
    run_clear("soya_ipa_patch_maker", "ipa_patch_clip", lambda m: m._main_clip_cache.clear())

    def clear_diag(mod) -> None:
        with mod._STABLE_MODELS_LOCK:
            mod._STABLE_MODELS.clear()

    run_clear("soya_image_diagnostic", "image_diagnostic", clear_diag)
    return cleared


def evict_comfy_models_for_local_llm() -> None:
    """Synchronously free ComfyUI GPU and RAM-cached models before loading a local LLM."""
    previous = _is_evicting_comfy()
    _EVICTING_COMFY.active = True
    try:
        workshop_vram = None
        try:
            from . import soya_workshop_vram
            if soya_workshop_vram.is_enabled():
                workshop_vram = soya_workshop_vram
                workshop_vram.release_all_for_external_runtime()
        except Exception as exc:
            LOGGER.warning("[SOYA LocalLLM] Workshop VRAM release failed: %s", exc)
        model_management.unload_all_models()
        if workshop_vram is not None:
            try:
                workshop_vram.detach_inactive_states()
            except Exception as exc:
                LOGGER.warning("[SOYA LocalLLM] Workshop VRAM detach failed: %s", exc)
        clear_soya_ram_caches()
        gc.collect()
        model_management.soft_empty_cache()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass
    finally:
        _EVICTING_COMFY.active = previous


def prepare_for_local_llm(owner: str) -> None:
    """Ensure only ``owner`` holds VRAM/RAM by releasing other LLMs and ComfyUI models."""
    release_local_llms(source=f"soya_switch_to_{owner}", exclude=owner, stop_servers=False)
    evict_comfy_models_for_local_llm()


def _install_comfy_model_hooks() -> None:
    if not _hook_installed(model_management.load_models_gpu, "_soya_local_llm_handoff"):
        original = model_management.load_models_gpu

        @wraps(original)
        def load_models_gpu(models, *args, **kwargs):
            models = list(models)
            if models:
                release_local_llms(source="soya_image_model_load")
            return original(models, *args, **kwargs)

        load_models_gpu._soya_local_llm_handoff = True
        load_models_gpu._soya_llamacpp_handoff = True
        load_models_gpu._orig = original
        model_management.load_models_gpu = load_models_gpu

    # HIGH_VRAM and CPU-offload checkpoint loaders allocate weights before load_models_gpu.
    # Release before their initial device selection, including text encoders and VAEs,
    # so both GPU VRAM and system RAM are available to ComfyUI.
    def wrap_device_selector(name: str) -> None:
        original = getattr(model_management, name, None)
        if original is None or _hook_installed(original, "_soya_local_llm_handoff"):
            return

        @wraps(original)
        def select_device(*args, **kwargs):
            release_local_llms(source=f"soya_{name}")
            return original(*args, **kwargs)

        select_device._soya_local_llm_handoff = True
        select_device._orig = original
        setattr(model_management, name, select_device)

    for selector_name in (
        "unet_inital_load_device",
        "unet_offload_device",
        "text_encoder_initial_device",
        "vae_offload_device",
    ):
        wrap_device_selector(selector_name)

    _install_unload_all_models_hook()


def _install_unload_all_models_hook() -> None:
    """Sweep Soya RAM caches after every ComfyUI unload, with or without a local LLM."""
    original_unload = getattr(model_management, "unload_all_models", None)
    if original_unload is not None and not _hook_installed(original_unload, "_soya_local_llm_handoff"):
        @wraps(original_unload)
        def unload_all_models(*args, **kwargs):
            result = original_unload(*args, **kwargs)
            if not _is_evicting_comfy():
                clear_soya_ram_caches()
                try:
                    release_local_llms(source="comfy_unload_all_models")
                except Exception as exc:
                    LOGGER.warning("[SOYA LocalLLM] Failed to release during unload_all_models: %s", exc)
            return result

        unload_all_models._soya_local_llm_handoff = True
        unload_all_models._orig = original_unload
        model_management.unload_all_models = unload_all_models


def _install_server_bridge() -> None:
    try:
        from aiohttp import web
        from server import PromptServer
    except Exception:
        return
    prompt_server = getattr(PromptServer, "instance", None)
    if prompt_server is None:
        return
    app = getattr(prompt_server, "app", None)
    if app is not None:
        middlewares = getattr(app, "middlewares", None)
        if middlewares is not None and not any(getattr(mw, _MIDDLEWARE_MARKER, False) for mw in middlewares):
            @web.middleware
            async def soya_free_middleware(request, handler):
                response = await handler(request)
                method = str(getattr(request, "method", "")).upper()
                path = str(getattr(request, "path", ""))
                status = int(getattr(response, "status", 200))
                if method != "POST" or path not in _FREE_PATHS or not 200 <= status < 300:
                    return response
                try:
                    payload = await request.json()
                except Exception:
                    return response
                if isinstance(payload, dict) and (payload.get("unload_models") or payload.get("free_memory")):
                    try:
                        await asyncio.to_thread(release_local_llms, source="comfy_free")
                    except Exception as exc:
                        LOGGER.warning("[SOYA LocalLLM] Release during /free failed: %s", exc)
                return response

            setattr(soya_free_middleware, _MIDDLEWARE_MARKER, True)
            try:
                middlewares.append(soya_free_middleware)
            except Exception as exc:
                LOGGER.debug("[SOYA LocalLLM] Could not attach /free middleware: %s", exc)

    routes = getattr(prompt_server, "routes", None)
    if routes is not None and not getattr(prompt_server, _ROUTE_MARKER, False):
        @routes.post("/soya/local_llm/release")
        async def soya_local_llm_release(request):
            stop_servers = False
            source = "http_release"
            try:
                payload = await request.json()
                if isinstance(payload, dict):
                    stop_servers = bool(payload.get("stop_servers", False))
                    if isinstance(payload.get("source"), str) and payload["source"].strip():
                        source = payload["source"].strip()[:64]
            except Exception:
                pass
            try:
                released = await asyncio.to_thread(
                    release_local_llms, source=source, stop_servers=stop_servers
                )
                return web.json_response({"ok": True, "released": released})
            except Exception as exc:
                return web.json_response({"ok": False, "error": str(exc)}, status=500)

        setattr(prompt_server, _ROUTE_MARKER, True)


def register_local_llm_handoff(name: str, release_fn) -> None:
    """Register a local LLM release callback and install ComfyUI memory hooks once."""
    with _HANDOFF_LOCK:
        _LOCAL_LLM_HANDLERS[name] = release_fn
        _install_comfy_model_hooks()
        _install_server_bridge()


def install_vram_handoff(service) -> None:
    """Register comfyui-llamacpp's RuntimeService with the unified handoff coordinator."""
    def release(*, source: str, stop_server: bool = False) -> str:
        del stop_server
        if service.is_owned:
            result = service.request_release(source=source, wait_for_coalesced=True)
            if not result.terminal or not result.success:
                raise RuntimeError(
                    "llama.cpp could not release GPU memory before model handoff: "
                    f"{result.status.value}. Wait for active analysis to finish and retry."
                )
            logging.info("[SOYA Gemma] Memory handoff (%s): %s", source, result.status.value)
            return result.status.value
        return "idle"

    register_local_llm_handoff("llamacpp", release)


_install_unload_all_models_hook()
