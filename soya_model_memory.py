"""Model memory phase boundaries that retain DynamicVRAM host weight caches."""

from collections import OrderedDict
from contextlib import contextmanager
from functools import wraps
import logging
import time

SEQUENTIAL_HEADROOM_BYTES = 3 * 1024 ** 3
AUTO_GUARD_HEADROOM_BYTES = 2 * 1024 ** 3
AUTO_POST_SAMPLE_MIN_FREE_BYTES = 2560 * 1024 ** 2
_DEFAULT_AUTO_PHASE_MARGIN_BYTES = 2560 * 1024 ** 2
_AUTO_PHASE_MARGINS = {
    "DiT": 3 * 1024 ** 3,
    "text encoder": 2560 * 1024 ** 2,
    "VAE": 2 * 1024 ** 3,
    "reference VAE": 2 * 1024 ** 3,
}
_SAMPLING_WRAPPER_KEY = "soya_sequential_offload"
_OBSERVED_PEAK_VRAM_LIMIT = 64
_OBSERVED_PEAK_VRAM: "OrderedDict[object, int]" = OrderedDict()

SNAPREF_CACHE_MAX_KEY = "workflow.snapref_cache_max"
DEFAULT_SNAPREF_CACHE_MAX = 40
MAX_SNAPREF_CACHE_MAX = 128


def normalize_snapref_cache_max(value, default: int = DEFAULT_SNAPREF_CACHE_MAX) -> int:
    """Normalize ``workflow.snapref_cache_max`` into ``[0, MAX_SNAPREF_CACHE_MAX]``."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, float) and value.is_integer():
        parsed = int(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return default
        try:
            parsed = int(text)
        except ValueError:
            return default
    else:
        return default
    return max(0, min(MAX_SNAPREF_CACHE_MAX, parsed))


def resolve_snapref_cache_max(payload, default: int = DEFAULT_SNAPREF_CACHE_MAX) -> int:
    """Read SnapRef reference cache limit from MOSS or V2 illustration JSON payload."""
    if not isinstance(payload, dict):
        return default
    workflow = payload.get("workflow")
    if isinstance(workflow, dict):
        reference = workflow.get("reference")
        if isinstance(reference, dict) and "cache_max" in reference:
            return normalize_snapref_cache_max(reference.get("cache_max"), default=default)
    fields = payload.get("fields")
    if isinstance(fields, dict):
        snapref = fields.get("SNAPREF")
        if isinstance(snapref, dict) and "cache_max" in snapref:
            return normalize_snapref_cache_max(snapref.get("cache_max"), default=default)
    if isinstance(workflow, dict) and "snapref_cache_max" in workflow:
        return normalize_snapref_cache_max(workflow.get("snapref_cache_max"), default=default)
    if isinstance(fields, dict) and SNAPREF_CACHE_MAX_KEY in fields:
        return normalize_snapref_cache_max(fields.get(SNAPREF_CACHE_MAX_KEY), default=default)
    return default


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


def _expected_vram_bytes(patcher):
    """Estimate a patcher's working VRAM footprint using observed non-tight peaks when known."""
    loaded = max(0, int(patcher.loaded_size()))
    base_id = getattr(patcher, "clone_base_uuid", None)
    if base_id is not None and base_id in _OBSERVED_PEAK_VRAM:
        _OBSERVED_PEAK_VRAM.move_to_end(base_id)
        observed = _OBSERVED_PEAK_VRAM[base_id]
        if loaded > observed:
            _OBSERVED_PEAK_VRAM[base_id] = loaded
            observed = loaded
        return observed
    return max(loaded, int(patcher.model_size()))


def _record_observed_peak_vram(patchers, device):
    """Record actual resident VRAM for DynamicVRAM models after a non-tight phase completes."""
    for patcher in patchers:
        if patcher.load_device != device or not patcher.is_dynamic():
            continue
        base_id = getattr(patcher, "clone_base_uuid", None)
        if base_id is None:
            continue
        resident = max(0, int(patcher.loaded_size()))
        if resident <= 0:
            continue
        prev = _OBSERVED_PEAK_VRAM.get(base_id, 0)
        _OBSERVED_PEAK_VRAM[base_id] = max(prev, resident)
        _OBSERVED_PEAK_VRAM.move_to_end(base_id)
        while len(_OBSERVED_PEAK_VRAM) > _OBSERVED_PEAK_VRAM_LIMIT:
            _OBSERVED_PEAK_VRAM.popitem(last=False)


def _active_workshop_vram():
    try:
        from . import soya_workshop_vram
        return soya_workshop_vram if soya_workshop_vram.is_enabled() else None
    except Exception:
        return None


def _unloaded_bytes(patchers, device, workshop_vram=None):
    total = 0
    for patcher in patchers:
        if patcher.load_device != device:
            continue
        # The workshop manager knows which weights (host embedding, lazy head) a load leaves in RAM.
        pending = workshop_vram.pending_load_bytes(patcher) if workshop_vram is not None else None
        if pending is None:
            pending = max(0, _expected_vram_bytes(patcher) - patcher.loaded_size())
        total += pending
    return total


def _release_aux_gpu_caches(phase, *, release_detector=False):
    """Release non-ModelPatcher GPU caches (such as SnapRef Moss K/V) outside DiT phases."""
    if phase != "DiT":
        try:
            from . import soya_snapref_moss
            soya_snapref_moss.release_cache()
        except Exception:
            pass
    if release_detector:
        try:
            from . import soya_face_tracking
            soya_face_tracking.release_detector_gpu()
        except Exception:
            pass


def _offload_models(models, device, phase, *, aimdo_enabled=True, memory_to_free=None):
    import torch
    import comfy.model_management as model_management

    models = [
        model for model in models
        if model.loaded_size() > 0 and (model.is_dynamic() or model.offload_device != device)
    ]
    if not models:
        return 0
    partial = memory_to_free is not None
    if partial:
        remaining = int(memory_to_free)
        if remaining <= 0:
            return 0
        # Evict least-recently-used models first (loaded_models() is MRU-first).
        ordered = list(reversed(models))
    else:
        remaining = None
        ordered = models
    started = time.monotonic()
    total_freed = 0
    if partial:
        logging.info(
            "[Soya:ModelMemory] %s: freeing %.1f MiB from %d inactive model(s) (partial)",
            phase, remaining / (1024 ** 2), len(ordered),
        )
    else:
        logging.info("[Soya:ModelMemory] %s: returning %d model(s) to RAM", phase, len(ordered))
    with torch.cuda.device(device):
        # Complete previous work, including prefetch streams, before releasing
        # their VRAM mappings. This is a boundary, never an in-forward hook.
        torch.cuda.synchronize(device)
        workshop_vram = None if aimdo_enabled else _active_workshop_vram()
        if aimdo_enabled:
            for model in ordered:
                if partial and remaining <= 0:
                    break
                before = model.loaded_size()
                host_before = model.loaded_ram_size() if model.is_dynamic() else None
                request = remaining if partial else 1e30
                # detach()/unload_all_models() also discard DynamicVRAM host
                # buffers. The patcher's VRAM-only API keeps those buffers and
                # LoRA patch caches registered for the next managed load; passing
                # only the shortfall retains the remaining pages hot in VRAM.
                freed = model.partially_unload(model.offload_device, request)
                after = model.loaded_size()
                actual_freed = max(int(freed or 0), max(0, before - after))
                total_freed += actual_freed
                if partial:
                    remaining -= actual_freed
                logging.info(
                    "[Soya:ModelMemory] %s: %s VRAM %.1f -> %.1f MiB; host cache retained",
                    phase, type(model.model).__name__, before / (1024 ** 2),
                    after / (1024 ** 2),
                )
                if host_before is not None:
                    logging.info("[Soya:ModelMemory] %s: host weights %.1f -> %.1f MiB",
                                 phase, host_before / (1024 ** 2), model.loaded_ram_size() / (1024 ** 2))
            model_management.soft_empty_cache()
        elif workshop_vram is not None:
            before_by_model = [(model, type(model.model).__name__, model.loaded_size()) for model in ordered]
            workshop_vram.offload_models(ordered, device, memory_to_free=remaining if partial else None)
            for model, name, before in before_by_model:
                after = model.loaded_size()
                delta = max(0, before - after)
                total_freed += delta
                if delta > 0:
                    logging.info(
                        "[Soya:ModelMemory] %s: %s VRAM %.1f -> %.1f MiB; patched RAM cache retained",
                        phase, name, before / (1024 ** 2), after / (1024 ** 2),
                    )
            model_management.soft_empty_cache()
        else:
            offload_ids = {model.clone_base_uuid for model in ordered}
            keep_loaded = [
                loaded_model for loaded_model in model_management.current_loaded_models
                if loaded_model.model is not None
                and loaded_model.model.clone_base_uuid not in offload_ids
            ]
            before_by_model = [(model, type(model.model).__name__, model.loaded_size()) for model in ordered]
            memory_required = (
                model_management.get_free_memory(device) + remaining
                if partial else 1e30
            )
            model_management.free_memory(memory_required, device, keep_loaded=keep_loaded, for_dynamic=False)
            for model, name, before in before_by_model:
                after = model.loaded_size()
                delta = max(0, before - after)
                total_freed += delta
                if delta > 0:
                    logging.info(
                        "[Soya:ModelMemory] %s: %s VRAM %.1f -> %.1f MiB",
                        phase, name, before / (1024 ** 2), after / (1024 ** 2),
                    )
            model_management.soft_empty_cache()
    logging.info(
        "[Soya:ModelMemory] %s: handoff completed in %.3fs (freed %.1f MiB)",
        phase, time.monotonic() - started, total_freed / (1024 ** 2),
    )
    return total_freed


@contextmanager
def model_phase(model, enabled, phase, *, release_after=False, auto_guard=False):
    """Keep the active model on its device and return inactive weights to RAM.

    When ``enabled`` is True (explicit sequential offloading), inactive models on
    the same CUDA device are fully returned to RAM and AIMDO reserves 3 GiB of
    headroom. When ``enabled`` is False and ``auto_guard`` is True, only the
    estimated VRAM shortfall is freed from inactive models (leaving their
    remaining VBAR pages hot in VRAM), and AIMDO raises its headroom to 3 GiB
    only when the active model still exceeds free VRAM after offload.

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
    single_model_tight = False
    offload_bytes = None
    active_needed = 0
    margin = 0
    free_vram = 0
    aux_released = False
    workshop_exchange = False
    if enabled:
        should_offload = bool(inactive)
    else:
        workshop_vram = None if aimdo_enabled else _active_workshop_vram()
        workshop_exchange = workshop_vram is not None and all(
            workshop_vram.is_managed(patcher) for patcher in active)
        free_vram = model_management.get_free_memory(device)
        active_needed = _unloaded_bytes(active, device, workshop_vram)
        margin = _phase_margin_bytes(phase, capacity)
        shortfall = (active_needed + margin) - free_vram
        if shortfall > 0:
            # Reclaim dead CUDA/PyTorch allocator pools before dropping
            # auxiliary caches or evicting resident model weights from VRAM.
            model_management.soft_empty_cache()
            free_vram = model_management.get_free_memory(device)
            shortfall = (active_needed + margin) - free_vram
        if shortfall > 0 and phase != "DiT":
            _release_aux_gpu_caches(phase)
            aux_released = True
            model_management.soft_empty_cache()
            free_vram = model_management.get_free_memory(device)
            shortfall = (active_needed + margin) - free_vram
        pressure = shortfall > 0
        # The workshop manager swaps unit by unit during the load, so RAM never holds the whole shortfall.
        should_offload = pressure and bool(inactive) and not workshop_exchange
        offload_bytes = int(shortfall) if should_offload else 0
        if pressure:
            logging.info(
                "[Soya:ModelMemory] %s: auto VRAM guard triggered "
                "(free %.1f MiB < need %.1f + margin %.1f MiB; shortfall %.1f MiB)",
                phase,
                free_vram / (1024 ** 2),
                active_needed / (1024 ** 2),
                margin / (1024 ** 2),
                shortfall / (1024 ** 2),
            )

    aimdo_control = None
    previous_headroom = None
    headroom_changed = False
    freed_bytes = 0
    try:
        if enabled or (pressure and not aux_released):
            _release_aux_gpu_caches(phase, release_detector=enabled)
        if should_offload:
            freed_bytes = _offload_models(
                inactive, device, phase,
                aimdo_enabled=aimdo_enabled,
                memory_to_free=None if enabled else offload_bytes,
            )
        if pressure and workshop_exchange:
            workshop_vram.reserve_for_next_load(margin)
        if aimdo_enabled:
            import comfy_aimdo.control as aimdo_control

            if enabled:
                target_headroom = min(SEQUENTIAL_HEADROOM_BYTES, capacity // 2)
            else:
                if pressure:
                    post_offload_free = model_management.get_free_memory(device)
                    if freed_bytes > 0:
                        # AIMDO may retain freed VBAR pages in its reusable pool without
                        # immediately increasing cudaMemGetInfo's free count.
                        post_offload_free = max(post_offload_free, free_vram + freed_bytes)
                    inactive_remaining = sum(patcher.loaded_size() for patcher in inactive)
                    single_model_tight = (post_offload_free + inactive_remaining) < active_needed + margin
                if single_model_tight:
                    # Active model alone still cannot fit with full margin (e.g. 8 GB):
                    # use the stricter 3 GiB budget so AIMDO streams pages safely.
                    target_headroom = min(SEQUENTIAL_HEADROOM_BYTES, capacity // 2)
                else:
                    # Active model fits after partial offload (or without offload):
                    # keep a lighter 2 GiB headroom floor so retained inactive pages
                    # stay hot in VRAM without pushing into WDDM's 256 MB cliff.
                    target_headroom = min(AUTO_GUARD_HEADROOM_BYTES, capacity // 4)
            previous_headroom = aimdo_control.get_simple_vram_headroom()
            headroom = max(previous_headroom, target_headroom)
            if headroom != previous_headroom:
                aimdo_control.set_simple_vram_headroom(headroom)
                headroom_changed = True
            if enabled or pressure:
                logging.info("[Soya:ModelMemory] %s: tracked VRAM budget %.1f MiB; headroom %.1f MiB",
                             phase, max(0, capacity - headroom) / (1024 ** 2), headroom / (1024 ** 2))
        yield
        if not enabled and aimdo_enabled and not single_model_tight:
            _record_observed_peak_vram(active, device)
        if release_after:
            # Only release after successful sampling: do not mask an inference
            # failure with another CUDA operation in a finally block.
            release_bytes = None
            should_release = enabled
            if not should_release and auto_guard:
                post_free_vram = model_management.get_free_memory(device)
                min_post_free = min(AUTO_POST_SAMPLE_MIN_FREE_BYTES, capacity // 3)
                if post_free_vram < min_post_free:
                    model_management.soft_empty_cache()
                    post_free_vram = model_management.get_free_memory(device)
                if post_free_vram < min_post_free:
                    should_release = True
                    release_bytes = int(min_post_free - post_free_vram)
                    logging.info(
                        "[Soya:ModelMemory] %s complete: auto VRAM guard freeing %.1f MiB before downstream VAE "
                        "(free %.1f MiB < %.1f MiB)",
                        phase,
                        release_bytes / (1024 ** 2),
                        post_free_vram / (1024 ** 2),
                        min_post_free / (1024 ** 2),
                    )
            if should_release:
                _release_aux_gpu_caches(phase + " complete")
                active_loaded = [patcher for patcher in model_management.loaded_models()
                                 if patcher is not None and patcher.load_device == device
                                 and patcher.clone_base_uuid in active_ids]
                _offload_models(
                    active_loaded, device, phase + " complete",
                    aimdo_enabled=aimdo_enabled,
                    memory_to_free=None if enabled else release_bytes,
                )
    finally:
        if pressure and workshop_exchange:
            workshop_vram.reserve_for_next_load(0)
        # The public setter does not launch or synchronize CUDA work. Restore
        # the user's process setting even when inference raises or is cancelled.
        if aimdo_control is not None and headroom_changed:
            aimdo_control.set_simple_vram_headroom(previous_headroom)
