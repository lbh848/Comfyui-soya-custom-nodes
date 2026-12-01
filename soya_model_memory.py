"""Model memory phase boundaries that retain DynamicVRAM host weight caches."""

from contextlib import contextmanager
from functools import wraps
import logging
import time

SEQUENTIAL_HEADROOM_BYTES = 3 * 1024 ** 3
AUTO_GUARD_HEADROOM_BYTES = 2 * 1024 ** 3
AUTO_POST_SAMPLE_MIN_FREE_BYTES = 2560 * 1024 ** 2
_DEFAULT_AUTO_PHASE_MARGIN_BYTES = 2560 * 1024 ** 2
_AUTO_PHASE_MARGINS = {
    "DiT": 4 * 1024 ** 3,
    "text encoder": 3 * 1024 ** 3,
    "VAE": 2 * 1024 ** 3,
    "reference VAE": 2 * 1024 ** 3,
}
_SAMPLING_WRAPPER_KEY = "soya_sequential_offload"


class PhaseIO:
    """Apply a phase at each actual encoder/decoder call inside a composite node."""

    def __init__(self, component, phase, methods, *, enabled=True, auto_guard=False):
        self.component = component
        self.phase = phase
        self.methods = methods
        self.enabled = enabled
        self.auto_guard = auto_guard

    def __getattr__(self, name):
        method = getattr(self.component, name)
        if name not in self.methods:
            return method

        @wraps(method)
        def run(*args, **kwargs):
            with model_phase(
                self.component.patcher,
                self.enabled,
                self.phase,
                auto_guard=self.auto_guard,
            ):
                return method(*args, **kwargs)
        return run


def _make_sampling_phase(enabled, auto_guard):
    def sampling_phase(executor, *args, **kwargs):
        with model_phase(
            executor.class_obj.model_patcher,
            enabled,
            "DiT",
            release_after=True,
            auto_guard=auto_guard,
        ):
            return executor(*args, **kwargs)

    sampling_phase._soya_memory_mode = (bool(enabled), bool(auto_guard))
    return sampling_phase


def sequential_sampling_model(model, *, enabled=True, auto_guard=False):
    """Start the DiT phase after any internal conditioning and SnapRef encoding."""
    from comfy.patcher_extension import WrappersMP

    enabled = bool(enabled)
    auto_guard = bool(auto_guard)
    if (not enabled and not auto_guard) or model.load_device.type != "cuda":
        return model
    existing = model.get_wrappers(WrappersMP.OUTER_SAMPLE, _SAMPLING_WRAPPER_KEY)
    if existing:
        existing_mode = getattr(existing[0], "_soya_memory_mode", (True, False))
        # Keep an existing wrapper if it is already at least as strict.
        if existing_mode[0] or existing_mode == (enabled, auto_guard):
            return model
    patched = model.clone()
    if existing:
        patched.remove_wrappers_with_key(WrappersMP.OUTER_SAMPLE, _SAMPLING_WRAPPER_KEY)
    patched.add_wrapper_with_key(
        WrappersMP.OUTER_SAMPLE,
        _SAMPLING_WRAPPER_KEY,
        _make_sampling_phase(enabled, auto_guard),
    )
    return patched


def _active_patchers(model):
    seen = set()
    active = []
    for patcher in (model, *model.get_nested_additional_models(), *model.model_patches_models()):
        if patcher is None:
            continue
        base_id = patcher.clone_base_uuid
        if base_id in seen:
            continue
        seen.add(base_id)
        active.append(patcher)
    return active


def _phase_margin_bytes(phase, capacity):
    margin = _AUTO_PHASE_MARGINS.get(phase, _DEFAULT_AUTO_PHASE_MARGIN_BYTES)
    return min(margin, capacity // 2)


def _unloaded_bytes(patchers, device):
    return sum(
        max(0, patcher.model_size() - patcher.loaded_size())
        for patcher in patchers
        if patcher.load_device == device
    )


def _offload_models(models, device, phase, *, aimdo_enabled=True):
    import torch
    import comfy.model_management as model_management

    models = [
        model for model in models
        if model.loaded_size() > 0 and (model.is_dynamic() or model.offload_device != device)
    ]
    if not models:
        return
    started = time.monotonic()
    logging.info("[Soya:ModelMemory] %s: returning %d model(s) to RAM", phase, len(models))
    with torch.cuda.device(device):
        # Complete previous work, including prefetch streams, before releasing
        # their VRAM mappings. This is a boundary, never an in-forward hook.
        torch.cuda.synchronize(device)
        if aimdo_enabled:
            for model in models:
                before = model.loaded_size()
                host_before = model.loaded_ram_size() if model.is_dynamic() else None
                # detach()/unload_all_models() also discard DynamicVRAM host
                # buffers. The patcher's VRAM-only API keeps those buffers and
                # LoRA patch caches registered for the next managed load.
                model.partially_unload(model.offload_device, 1e30)
                logging.info(
                    "[Soya:ModelMemory] %s: %s VRAM %.1f -> %.1f MiB; host cache retained",
                    phase, type(model.model).__name__, before / (1024 ** 2),
                    model.loaded_size() / (1024 ** 2),
                )
                if host_before is not None:
                    logging.info("[Soya:ModelMemory] %s: host weights %.1f -> %.1f MiB",
                                 phase, host_before / (1024 ** 2), model.loaded_ram_size() / (1024 ** 2))
            model_management.soft_empty_cache()
        else:
            offload_ids = {model.clone_base_uuid for model in models}
            keep_loaded = [
                loaded_model for loaded_model in model_management.current_loaded_models
                if loaded_model.model is not None
                and loaded_model.model.clone_base_uuid not in offload_ids
            ]
            before_by_name = [
                (type(model.model).__name__, model.loaded_size())
                for model in models
            ]
            model_management.free_memory(1e30, device, keep_loaded=keep_loaded, for_dynamic=False)
            for name, before in before_by_name:
                logging.info(
                    "[Soya:ModelMemory] %s: %s unloaded from VRAM (%.1f MiB)",
                    phase, name, before / (1024 ** 2),
                )
            model_management.soft_empty_cache()
    logging.info("[Soya:ModelMemory] %s: handoff completed in %.3fs", phase, time.monotonic() - started)


@contextmanager
def model_phase(model, enabled, phase, *, release_after=False, auto_guard=False):
    """Keep the active model on its device and return inactive weights to RAM.

    When ``enabled`` is True (explicit sequential offloading), inactive models on
    the same CUDA device are always returned to RAM and AIMDO reserves 3 GiB of
    headroom. When ``enabled`` is False and ``auto_guard`` is True, inactive
    models are returned only when currently free VRAM cannot hold the active
    model plus its phase working margin, and AIMDO retains a conservative
    headroom floor so large MOSS runs do not push into WDDM paging.

    Normal Comfy loaders still perform all uploads and patch registration.
    No model objects, conditioning results, or DynamicVRAM host caches are deleted.
    """
    enabled = bool(enabled)
    auto_guard = bool(auto_guard)
    if not enabled and not auto_guard:
        yield
        return

    import comfy.memory_management
    import comfy.model_management as model_management

    device = model.load_device
    if device.type != "cuda":
        yield
        return

    import torch

    aimdo_enabled = bool(comfy.memory_management.aimdo_enabled)
    active = _active_patchers(model)
    active_ids = {patcher.clone_base_uuid for patcher in active}
    loaded = [patcher for patcher in model_management.loaded_models()
              if patcher is not None and patcher.load_device == device]
    inactive = [
        patcher for patcher in loaded
        if patcher.clone_base_uuid not in active_ids
        and patcher.loaded_size() > 0
        and (patcher.is_dynamic() or patcher.offload_device != device)
    ]
    capacity = torch.cuda.get_device_properties(device).total_memory

    pressure = False
    if enabled:
        should_offload = bool(inactive)
        target_headroom = min(SEQUENTIAL_HEADROOM_BYTES, capacity // 2)
    else:
        free_vram = model_management.get_free_memory(device)
        active_needed = _unloaded_bytes(active, device)
        margin = _phase_margin_bytes(phase, capacity)
        pressure = free_vram < active_needed + margin
        should_offload = pressure and bool(inactive)
        if pressure:
            logging.info(
                "[Soya:ModelMemory] %s: auto VRAM guard triggered "
                "(free %.1f MiB < need %.1f + margin %.1f MiB)",
                phase,
                free_vram / (1024 ** 2),
                active_needed / (1024 ** 2),
                margin / (1024 ** 2),
            )
            target_headroom = min(SEQUENTIAL_HEADROOM_BYTES, capacity // 2)
        else:
            target_headroom = min(AUTO_GUARD_HEADROOM_BYTES, capacity // 4)

    aimdo_control = None
    previous_headroom = None
    headroom_changed = False
    if aimdo_enabled:
        import comfy_aimdo.control as aimdo_control

        previous_headroom = aimdo_control.get_simple_vram_headroom()
        # On tight GPUs, leave up to 3 GiB outside AIMDO's tracked allocation
        # budget for activation bursts and driver/WDDM overhead. When auto_guard
        # sees sufficient room, keep a lighter floor (up to 2 GiB) above AIMDO's
        # 256 MB compile-time floor without evicting resident models.
        headroom = max(previous_headroom, target_headroom)
        if headroom != previous_headroom:
            aimdo_control.set_simple_vram_headroom(headroom)
            headroom_changed = True
        if enabled or pressure:
            logging.info("[Soya:ModelMemory] %s: tracked VRAM budget %.1f MiB; headroom %.1f MiB",
                         phase, max(0, capacity - headroom) / (1024 ** 2), headroom / (1024 ** 2))
    try:
        if should_offload:
            _offload_models(inactive, device, phase, aimdo_enabled=aimdo_enabled)
        yield
        if release_after:
            # Only release after successful sampling: do not mask an inference
            # failure with another CUDA operation in a finally block.
            should_release = enabled
            if not should_release and auto_guard:
                post_free_vram = model_management.get_free_memory(device)
                min_post_free = min(AUTO_POST_SAMPLE_MIN_FREE_BYTES, capacity // 3)
                if post_free_vram < min_post_free:
                    should_release = True
                    logging.info(
                        "[Soya:ModelMemory] %s complete: auto VRAM guard releasing before downstream VAE "
                        "(free %.1f MiB < %.1f MiB)",
                        phase,
                        post_free_vram / (1024 ** 2),
                        min_post_free / (1024 ** 2),
                    )
            if should_release:
                active_loaded = [patcher for patcher in model_management.loaded_models()
                                 if patcher is not None and patcher.load_device == device
                                 and patcher.clone_base_uuid in active_ids]
                _offload_models(active_loaded, device, phase + " complete", aimdo_enabled=aimdo_enabled)
    finally:
        # The public setter does not launch or synchronize CUDA work. Restore
        # the user's process setting even when inference raises or is cancelled.
        if aimdo_control is not None and headroom_changed:
            aimdo_control.set_simple_vram_headroom(previous_headroom)
