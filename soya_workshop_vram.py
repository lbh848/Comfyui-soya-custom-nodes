"""Bidirectional single-copy VRAM <-> RAM unit swap manager for ComfyUI.

Activated exclusively when the runtime profile launches ComfyUI with
``SOYA_VRAM_MANAGER=workshop_beta`` (and ``--disable-dynamic-vram``).
Zero hooks or CUDA streams are installed in DynamicVRAM or legacy modes.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import wraps
import gc
import logging
import os
import sys
import threading
import weakref
from typing import Any

LOGGER = logging.getLogger(__name__)

SOYA_VRAM_MANAGER_ENV_KEY = "SOYA_VRAM_MANAGER"
WORKSHOP_VRAM_MODE = "workshop_beta"

_MIB = 1024 * 1024
_GIB = 1024 * 1024 * 1024
_SMALL_MODULE_MAX_BYTES = 64 * 1024
_BLOCK_MIN_BYTES = 4 * _MIB
_PACK_TARGET_BYTES = 128 * _MIB
_LARGE_CPU_EMBEDDING_MIN_BYTES = 128 * _MIB
_LARGE_LAZY_HEAD_MIN_BYTES = 128 * _MIB
_MAX_PINNED_BYTES_CAP = 1 * _GIB
_MAX_PINNED_RAM_FRACTION = 0.05
_MIN_AVAILABLE_RAM_FOR_PIN_BYTES = int(2.5 * _GIB)
_MIN_AVAILABLE_RAM_FOR_KEEP_PATCHED_BYTES = int(1.5 * _GIB)
_MIN_AVAILABLE_RAM_FOR_OFFLOAD_HEADROOM_BYTES = int(1.5 * _GIB)
_CRITICAL_RAM_RESET_FLOOR_BYTES = 768 * _MIB
_CRITICAL_RAM_EVICT_HEADROOM_BYTES = 768 * _MIB
_TINY_MODEL_EVICT_DEFER_BYTES = 256 * _MIB
_MIN_WEIGHT_BUDGET_BYTES = 512 * _MIB
_OOM_BACKOFF_STEP_BYTES = 512 * _MIB
_PREFETCH_EXTRA_MARGIN_BYTES = 256 * _MIB
_EVICT_SYNC_MARGIN_BYTES = 128 * _MIB
_MIN_PIN_TENSOR_BYTES = 64 * 1024
_RESIDUAL_WARN_BYTES = 1 * _GIB
_RUNTIME_INACTIVE_FREE_FLOOR_BYTES = int(1.25 * _GIB)
_RUNTIME_INACTIVE_FREE_TARGET_BYTES = int(2.0 * _GIB)
_RUNTIME_ACTIVE_FREE_FLOOR_BYTES = 768 * _MIB
_RUNTIME_ACTIVE_FREE_TARGET_BYTES = int(1.5 * _GIB)
_RUNTIME_INACTIVE_BUDGET_OVERFLOW_MIN_BYTES = 128 * _MIB
_RUNTIME_ACTIVE_BUDGET_OVERFLOW_MIN_BYTES = 256 * _MIB

_INSTALLED = False
_ENABLED = False
_ENGINE: "BidirectionalSwapEngine | None" = None
_INSTALL_LOCK = threading.RLock()

_QuantizedTensor: Any = None
try:
    from comfy_kitchen.tensor.base import QuantizedTensor as _QT

    _QuantizedTensor = _QT
except Exception:
    _QuantizedTensor = None


def is_enabled() -> bool:
    """Return True when the workshop bidirectional VRAM manager is active."""
    return _ENABLED and _ENGINE is not None


def _available_system_ram() -> int | None:
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except Exception:
        return None


def _total_system_ram() -> int:
    try:
        import psutil

        return int(psutil.virtual_memory().total)
    except Exception:
        return 0


def _get_ram_pressure_cache() -> Any | None:
    try:
        import comfy.memory_management

        cb = getattr(comfy.memory_management, "extra_ram_release_callback", None)
        owner = getattr(cb, "__self__", None)
        if owner is not None and isinstance(getattr(owner, "cache", None), dict):
            return owner
    except Exception:
        pass
    return None


def _references_real_models(
    value: Any,
    target_real_model_ids: set[int],
    *,
    _depth: int = 0,
    _seen: set[int] | None = None,
) -> bool:
    if _depth == 0 and _seen is None and __package__:
        mod = sys.modules.get(f"{__package__}.soya_illustration_json_v2")
        helper = getattr(mod, "value_references_real_models", None) if mod is not None else None
        if callable(helper):
            return bool(helper(value, target_real_model_ids))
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
        if _references_real_models(comp, target_real_model_ids, _depth=_depth + 1, _seen=_seen):
            return True
    if isinstance(value, dict):
        return any(
            _references_real_models(item, target_real_model_ids, _depth=_depth + 1, _seen=_seen)
            for item in value.values()
        )
    if isinstance(value, (tuple, list, set, frozenset)):
        return any(
            _references_real_models(item, target_real_model_ids, _depth=_depth + 1, _seen=_seen)
            for item in value
        )
    try:
        outputs = getattr(value, "outputs", None)
    except Exception:
        outputs = None
    if outputs is not None and outputs is not value:
        return _references_real_models(outputs, target_real_model_ids, _depth=_depth + 1, _seen=_seen)
    return False


def _clear_resolved_caches_for_models(target_real_model_ids: set[int]) -> list[tuple[Any, str, Any]]:
    if not target_real_model_ids or not __package__:
        return []
    mod = sys.modules.get(f"{__package__}.soya_illustration_json_v2")
    helper = getattr(mod, "clear_resolved_caches_for_models", None) if mod is not None else None
    if callable(helper):
        return helper(target_real_model_ids)
    return []


def _is_quantized_tensor(tensor: Any) -> bool:
    return _QuantizedTensor is not None and isinstance(tensor, _QuantizedTensor)


def _extract_inners(
    tensor: Any,
) -> tuple[dict[str, Any], dict[str, Any] | None, tuple[int, ...] | None, tuple[int, ...] | None]:
    """Extract underlying raw tensors for plain ``Tensor`` or ``QuantizedTensor``."""
    if _is_quantized_tensor(tensor):
        _, ctx = tensor.__tensor_flatten__()
        inners: dict[str, Any] = {"_qdata": tensor._qdata}
        for field_name, attr_name in ctx.get("tensor_fields", {}).items():
            value = getattr(tensor._params, field_name, None)
            if value is not None and hasattr(value, "nbytes"):
                inners[attr_name] = value
        return inners, ctx, tuple(tensor.size()), tuple(tensor.stride())
    return {"_raw": tensor}, None, None, None


def _tensor_nbytes(tensor: Any) -> int:
    inners, _, _, _ = _extract_inners(tensor)
    total = 0
    for inner in inners.values():
        if inner is not None and not getattr(inner, "is_meta", False):
            total += int(inner.nbytes)
    return total


def _tensor_device(tensor: Any):
    inners, _, _, _ = _extract_inners(tensor)
    for inner in inners.values():
        if inner is not None:
            return inner.device
    return tensor.device


def _tensor_is_meta(tensor: Any) -> bool:
    inners, _, _, _ = _extract_inners(tensor)
    return any(getattr(inner, "is_meta", False) for inner in inners.values())


def _module_direct_bytes(module: Any) -> int:
    total = 0
    seen: set[int] = set()
    for param in module._parameters.values():
        if param is None or id(param) in seen or _tensor_is_meta(param):
            continue
        seen.add(id(param))
        total += _tensor_nbytes(param)
    for buf in module._buffers.values():
        if buf is None or id(buf) in seen or _tensor_is_meta(buf):
            continue
        seen.add(id(buf))
        total += _tensor_nbytes(buf)
    return total


def _module_tree_bytes(module: Any) -> int:
    total = 0
    seen: set[int] = set()
    for sub in module.modules():
        for param in sub._parameters.values():
            if param is None or id(param) in seen or _tensor_is_meta(param):
                continue
            seen.add(id(param))
            total += _tensor_nbytes(param)
        for buf in sub._buffers.values():
            if buf is None or id(buf) in seen or _tensor_is_meta(buf):
                continue
            seen.add(id(buf))
            total += _tensor_nbytes(buf)
    return total


def _is_oom_error(exc: BaseException) -> bool:
    import torch

    oom_cls = getattr(torch, "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    return "out of memory" in str(exc).lower()


def _normalize_device(device: Any):
    import torch

    if device is None:
        return None
    if isinstance(device, torch.device):
        return device
    return torch.device(device)


@dataclass
class _TensorSlot:
    module: Any
    kind: str  # "param" | "buffer"
    attr_name: str
    full_key: str


@dataclass
class _TensorEntry:
    slots: list[_TensorSlot]
    nbytes: int


def _wrap_parameter(value: Any) -> Any:
    """Wrap ``value`` as a non-trainable Parameter without cloning QuantizedTensor params."""
    import torch

    if isinstance(value, torch.nn.Parameter):
        return value
    if _is_quantized_tensor(value):
        # ``torch.nn.Parameter(qt, requires_grad=False)`` invokes ``qt.detach()``,
        # whose ``comfy_kitchen`` handler clones every tensor field in ``qt._params``.
        # Running that while an async D2H/H2D copy is still in flight reads unwritten
        # or recycled pinned memory on CPU and drops the pinned DMA buffer mid-transfer.
        value.requires_grad_(False)
        value._is_param = True
        if isinstance(value, torch.nn.Parameter):
            return value
        if torch.cuda.is_available():
            torch.cuda.current_stream().synchronize()
    return torch.nn.Parameter(value, requires_grad=False)


@dataclass
class _SwapUnit:
    unit_id: int
    kind: str  # "resident_small" | "block" | "pack" | "lazy" | "cpu_only"
    order_index: int
    root_module: Any | None = None
    entries: list[_TensorEntry] = field(default_factory=list)
    modules: list[Any] = field(default_factory=list)
    patch_keys: set[str] = field(default_factory=set)
    nbytes: int = 0
    location: str = "cpu"  # "gpu" | "cpu" | "cpu_only"
    pinned_bytes: int = 0
    ready_event: Any = None
    pending_release: list[tuple[Any, list[Any], int]] = field(default_factory=list)
    patched_uuid: Any = None
    hook_handles: list[Any] = field(default_factory=list)
    # True while the RAM copy is one this manager allocated, so loading the unit frees it.
    # Weights read from the model file may stay file-mapped and free little RAM when loaded.
    ram_owned: bool = False

    def current_tensor(self, entry: _TensorEntry) -> Any | None:
        slot = entry.slots[0]
        if slot.kind == "param":
            return slot.module._parameters.get(slot.attr_name)
        return slot.module._buffers.get(slot.attr_name)

    def assign_tensor(self, entry: _TensorEntry, value: Any) -> None:
        param = None
        for slot in entry.slots:
            if slot.kind == "param":
                if param is None:
                    param = _wrap_parameter(value)
                slot.module._parameters[slot.attr_name] = param
            else:
                slot.module._buffers[slot.attr_name] = value


class _SwapModelState:
    def __init__(self, real_model: Any, engine: "BidirectionalSwapEngine") -> None:
        self.real_model = weakref.ref(real_model)
        self.engine = engine
        self.model_name = real_model.__class__.__name__
        self.units: list[_SwapUnit] = []
        self.block_units: list[_SwapUnit] = []
        self.resident_small_unit: _SwapUnit | None = None
        self.pack_units: list[_SwapUnit] = []
        self.lazy_units: list[_SwapUnit] = []
        self.cpu_only_units: list[_SwapUnit] = []
        self.module_to_unit: dict[int, _SwapUnit] = {}
        self.key_to_unit: dict[str, _SwapUnit] = {}
        self.recently_finished: list[_SwapUnit] = []
        self.active_unit: _SwapUnit | None = None
        self.active_patcher_ref: weakref.ReferenceType[Any] | None = None
        self.root_patcher_ref: weakref.ReferenceType[Any] | None = None
        self.applied_patches_uuid: Any = None
        self.gpu_bytes: int = 0
        self.stream_budget: int = 0
        self.load_memory_required: int = 0
        self.streaming_hooks_active: bool = False
        self.last_used: int = 0
        self.last_prompt_id: str | None = None
        self.spill_warned: bool = False
        self.runtime_trim_attempted: bool = False
        self._wrapped_embeddings: list[tuple[Any, Any, bool]] = []
        self._registered_module_ids: list[int] = []
        self._finalizer: weakref.finalize | None = None
        self._decompose(real_model)
        self.recompute_gpu_bytes()

    def _decompose(self, real_model: Any) -> None:
        import torch

        module_names: dict[int, str] = {id(m): name for name, m in real_model.named_modules()}
        claimed_modules: set[int] = set()
        next_unit_id = 0
        seen_tensor_ids: dict[int, tuple[_SwapUnit, _TensorEntry]] = {}

        def make_unit(kind: str, root_module: Any | None = None) -> _SwapUnit:
            nonlocal next_unit_id
            unit = _SwapUnit(unit_id=next_unit_id, kind=kind, order_index=len(self.units), root_module=root_module)
            next_unit_id += 1
            self.units.append(unit)
            if kind == "block":
                self.block_units.append(unit)
            elif kind == "pack":
                self.pack_units.append(unit)
            elif kind == "lazy":
                self.lazy_units.append(unit)
            elif kind == "cpu_only":
                self.cpu_only_units.append(unit)
            elif kind == "resident_small":
                self.resident_small_unit = unit
            return unit

        def add_module_tensors(unit: _SwapUnit, mod: Any) -> None:
            mod_id = id(mod)
            if mod_id in self.module_to_unit:
                return
            self.module_to_unit[mod_id] = unit
            unit.modules.append(mod)
            mod_name = module_names.get(mod_id, "")
            for kind, store in (("param", mod._parameters), ("buffer", mod._buffers)):
                for attr_name, tensor in list(store.items()):
                    if tensor is None or _tensor_is_meta(tensor):
                        continue
                    full_key = f"{mod_name}.{attr_name}" if mod_name else attr_name
                    slot = _TensorSlot(module=mod, kind=kind, attr_name=attr_name, full_key=full_key)
                    if kind == "param":
                        unit.patch_keys.add(full_key)
                        self.key_to_unit[full_key] = unit
                    tid = id(tensor)
                    if tid in seen_tensor_ids:
                        _, existing_entry = seen_tensor_ids[tid]
                        existing_entry.slots.append(slot)
                        continue
                    nbytes = _tensor_nbytes(tensor)
                    entry = _TensorEntry(slots=[slot], nbytes=nbytes)
                    seen_tensor_ids[tid] = (unit, entry)
                    unit.entries.append(entry)
                    unit.nbytes += nbytes

        # 1. Identify huge Embedding tables kept on CPU via host_rows().
        for name, mod in real_model.named_modules():
            if id(mod) in claimed_modules:
                continue
            if (
                isinstance(mod, torch.nn.Embedding)
                and hasattr(mod, "host_rows")
                and getattr(mod, "quant_format", None) in (None, "int8_tensorwise")
                and _module_direct_bytes(mod) >= _LARGE_CPU_EMBEDDING_MIN_BYTES
            ):
                unit = make_unit("cpu_only", root_module=mod)
                add_module_tensors(unit, mod)
                unit.location = "cpu_only"
                claimed_modules.add(id(mod))
                self._wrap_cpu_embedding(mod)

        # 2. Identify lazy large output heads (e.g. lm_head on Qwen3.5 text encoder).
        for name, mod in real_model.named_modules():
            if id(mod) in claimed_modules:
                continue
            leaf = name.rsplit(".", 1)[-1]
            if leaf == "lm_head" and _module_tree_bytes(mod) >= _LARGE_LAZY_HEAD_MIN_BYTES:
                unit = make_unit("lazy", root_module=mod)
                for sub in mod.modules():
                    if id(sub) in claimed_modules:
                        continue
                    claimed_modules.add(id(sub))
                    add_module_tensors(unit, sub)

        # 3. Identify sequential block units inside nn.ModuleList containers.
        for _, mod in real_model.named_modules():
            if id(mod) in claimed_modules or not isinstance(mod, torch.nn.ModuleList):
                continue
            if len(mod) < 2:
                continue
            for child in mod:
                if id(child) in claimed_modules:
                    continue
                if _module_tree_bytes(child) < _BLOCK_MIN_BYTES:
                    continue
                unit = make_unit("block", root_module=child)
                for sub in child.modules():
                    if id(sub) in claimed_modules:
                        continue
                    claimed_modules.add(id(sub))
                    add_module_tensors(unit, sub)

        # 4. Pack remaining unclaimed modules: small (<= 64 KiB) into resident_small, others into ~128 MiB packs.
        small_unit: _SwapUnit | None = None
        current_pack: _SwapUnit | None = None
        for _, mod in real_model.named_modules():
            if id(mod) in claimed_modules:
                continue
            direct_bytes = _module_direct_bytes(mod)
            if direct_bytes <= 0:
                continue
            claimed_modules.add(id(mod))
            if direct_bytes <= _SMALL_MODULE_MAX_BYTES:
                if small_unit is None:
                    small_unit = make_unit("resident_small")
                add_module_tensors(small_unit, mod)
            else:
                if current_pack is None or (current_pack.nbytes > 0 and current_pack.nbytes + direct_bytes > _PACK_TARGET_BYTES):
                    current_pack = make_unit("pack")
                add_module_tensors(current_pack, mod)

        # Remove empty units created by aliased-only tensors.
        self.units = [u for u in self.units if u.entries]
        self.block_units = [u for u in self.block_units if u.entries]
        self.pack_units = [u for u in self.pack_units if u.entries]
        self.lazy_units = [u for u in self.lazy_units if u.entries]
        self.cpu_only_units = [u for u in self.cpu_only_units if u.entries]
        if self.resident_small_unit is not None and not self.resident_small_unit.entries:
            self.resident_small_unit = None

        for idx, unit in enumerate(self.units):
            unit.order_index = idx
            if unit.kind != "cpu_only":
                unit.location = self._infer_unit_location(unit)

        self.engine.register_state_modules(self)

    def _wrap_cpu_embedding(self, module: Any) -> None:
        orig_forward_cast = getattr(module, "forward_comfy_cast_weights", None)
        if orig_forward_cast is None or getattr(orig_forward_cast, "_soya_workshop_cpu_emb", False):
            return
        orig_cast_flag = bool(getattr(module, "comfy_cast_weights", False))

        @wraps(orig_forward_cast)
        def cpu_host_rows_forward(input_ids, out_dtype=None):
            weight = getattr(module, "weight", None)
            if (
                weight is not None
                and _tensor_device(weight).type == "cpu"
                and len(getattr(module, "weight_function", ())) == 0
                and len(getattr(module, "bias_function", ())) == 0
                and input_ids.device.type != "cpu"
            ):
                return module.host_rows(input_ids, out_dtype=out_dtype)
            return orig_forward_cast(input_ids, out_dtype=out_dtype)

        cpu_host_rows_forward._soya_workshop_cpu_emb = True
        module.forward_comfy_cast_weights = cpu_host_rows_forward
        module.comfy_cast_weights = True
        self._wrapped_embeddings.append((module, orig_forward_cast, orig_cast_flag))

    def _infer_unit_location(self, unit: _SwapUnit) -> str:
        for entry in unit.entries:
            tensor = unit.current_tensor(entry)
            if tensor is not None and _tensor_device(tensor).type == "cuda":
                return "gpu"
        return "cpu"

    def refresh_unit_slots(self, unit: _SwapUnit) -> int:
        """Rebuild byte accounting and location for ``unit`` after external patching."""
        old_nbytes = unit.nbytes
        old_location = unit.location
        total = 0
        seen: set[int] = set()
        gpu_found = False
        for entry in unit.entries:
            tensor = unit.current_tensor(entry)
            if tensor is None or _tensor_is_meta(tensor):
                entry.nbytes = 0
                continue
            tid = id(tensor)
            entry.nbytes = _tensor_nbytes(tensor)
            if tid not in seen:
                seen.add(tid)
                total += entry.nbytes
            if _tensor_device(tensor).type == "cuda":
                gpu_found = True
        unit.nbytes = total
        if unit.kind != "cpu_only":
            unit.location = "gpu" if gpu_found else "cpu"
        old_gpu = old_nbytes if old_location == "gpu" else 0
        new_gpu = unit.nbytes if unit.location == "gpu" else 0
        delta = new_gpu - old_gpu
        self.gpu_bytes = max(0, self.gpu_bytes + delta)
        return delta

    def recompute_gpu_bytes(self) -> int:
        total = 0
        for unit in self.units:
            if unit.kind != "cpu_only" and unit.location == "gpu":
                total += unit.nbytes
        self.gpu_bytes = total
        return total

    def total_cpu_bytes(self) -> int:
        total = 0
        for unit in self.units:
            if unit.location != "gpu":
                total += unit.nbytes
        return total

    def total_pinned_bytes(self) -> int:
        total = 0
        for unit in self.units:
            total += unit.pinned_bytes
            for _, _, pbytes in unit.pending_release:
                total += pbytes
        return total

    def has_offloaded_blocks(self) -> bool:
        return any(unit.location != "gpu" for unit in self.block_units)

    def is_sampling(self) -> bool:
        """ComfyUI sets ``current_patcher`` on a diffusion model while it samples; VAEs always have one."""
        import comfy.model_base

        real_model = self.real_model()
        return isinstance(real_model, comfy.model_base.BaseModel) and real_model.current_patcher is not None

    def evictable_units(self) -> list[_SwapUnit]:
        """GPU units in eviction order. A sampling model only gives up blocks, which its hooks bring back."""
        if self.is_sampling():
            return [unit for unit in reversed(self.block_units) if unit.location == "gpu" and unit is not self.active_unit]
        small = [self.resident_small_unit] if self.resident_small_unit is not None else []
        groups = (self.lazy_units, self.pack_units, self.block_units, small)
        return [unit for group in groups for unit in reversed(group) if unit.location == "gpu"]

    def remove_streaming_hooks(self) -> None:
        for unit in self.block_units:
            for handle in unit.hook_handles:
                try:
                    handle.remove()
                except Exception:
                    pass
            unit.hook_handles.clear()
        self.streaming_hooks_active = False

    def install_streaming_hooks(self, device: Any) -> None:
        if self.streaming_hooks_active:
            return
        for unit in self.block_units:
            root = unit.root_module
            if root is None:
                continue

            def make_pre(u: _SwapUnit):
                def _pre_hook(_mod, _args):
                    self.engine.on_block_enter(self, u, device)

                return _pre_hook

            def make_post(u: _SwapUnit):
                def _post_hook(_mod, _args, _output):
                    self.engine.on_block_exit(self, u)

                return _post_hook

            unit.hook_handles.append(root.register_forward_pre_hook(make_pre(unit)))
            unit.hook_handles.append(root.register_forward_hook(make_post(unit)))
        self.streaming_hooks_active = True

    def sync_streaming_hooks(self, device: Any) -> None:
        if self.has_offloaded_blocks():
            self.install_streaming_hooks(device)
        else:
            self.remove_streaming_hooks()

    def clear_wrapped_embeddings(self) -> None:
        for mod, orig_fn, orig_flag in self._wrapped_embeddings:
            mod.forward_comfy_cast_weights = orig_fn
            mod.comfy_cast_weights = orig_flag
        self._wrapped_embeddings.clear()


class BidirectionalSwapEngine:
    """Owns dual CUDA streams and orchestrates single-copy VRAM <-> RAM swaps."""

    def __init__(self) -> None:
        import comfy.model_management as model_management

        self._lock = threading.RLock()
        self._streams: dict[int, tuple[Any, Any]] = {}
        self._states: list[weakref.ReferenceType[_SwapModelState]] = []
        self._module_registry: dict[
            int,
            tuple[weakref.ReferenceType[_SwapModelState], weakref.ReferenceType[_SwapUnit]],
        ] = {}
        self._total_gpu_bytes: int = 0
        self._pinned_bytes_used: int = 0
        self._oom_backoff_bytes: int = 0
        self._last_external_used: dict[int, int] = {}
        self._use_counter: int = 0
        self._discarded_models: list[str] = []
        self._next_load_reserve_bytes: int = 0
        self._sampling_vram_reserve_bytes: int = 0
        self._dropped_patched_count: int = 0
        self._dropped_patched_bytes: int = 0
        self._dropped_patched_ram_before: int = 0
        self._swept_prompt_id: str | None = None
        self._in_hook = threading.local()
        self._apply_model_depth = threading.local()

        total_ram = _total_system_ram()
        if (
            getattr(model_management, "DISABLE_PINNED_MEMORY", False)
            or model_management.is_integrated_gpu()
            or total_ram <= 0
        ):
            self._max_pinned_bytes = 0
        else:
            self._max_pinned_bytes = min(int(total_ram * _MAX_PINNED_RAM_FRACTION), _MAX_PINNED_BYTES_CAP)

    def _get_streams(self, device: Any) -> tuple[Any, Any]:
        import torch

        dev = _normalize_device(device)
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        pair = self._streams.get(idx)
        if pair is None:
            pair = (torch.cuda.Stream(device=dev), torch.cuda.Stream(device=dev))
            self._streams[idx] = pair
        return pair

    def _prune_dead_registry_locked(self) -> int:
        removed = 0
        for mod_id, (state_ref, unit_ref) in list(self._module_registry.items()):
            state = state_ref()
            unit = unit_ref()
            if state is None or unit is None or state.real_model() is None:
                self._module_registry.pop(mod_id, None)
                removed += 1
        return removed

    def _cleanup_registered_modules(
        self,
        state_ref: weakref.ReferenceType[_SwapModelState],
        mod_ids: tuple[int, ...],
        model_name: str,
    ) -> None:
        with self._lock:
            self._discarded_models.append(model_name)
            state = state_ref()
            if state is not None:
                # The hooks reference the state, which would keep the weights alive until a collection.
                state.remove_streaming_hooks()
            for mod_id in mod_ids:
                existing = self._module_registry.get(mod_id)
                if existing is not None and (
                    existing[0] is state_ref or existing[0]() is None or existing[1]() is None
                ):
                    self._module_registry.pop(mod_id, None)
            self._states = [
                ref for ref in self._states
                if (state := ref()) is not None and state.real_model() is not None
            ]

    def _detach_state_locked(self, state: _SwapModelState) -> None:
        finalizer = state._finalizer
        state._finalizer = None
        if finalizer is not None:
            finalizer.detach()
        state.remove_streaming_hooks()
        state.clear_wrapped_embeddings()
        for unit in state.units:
            self._reap_unit_pending(unit, force=True)
            if unit.pinned_bytes > 0:
                self._pinned_bytes_used = max(0, self._pinned_bytes_used - unit.pinned_bytes)
                unit.pinned_bytes = 0
        for mod_id in state._registered_module_ids:
            existing = self._module_registry.get(mod_id)
            if existing is not None:
                existing_state = existing[0]()
                if existing_state is None or existing_state is state:
                    self._module_registry.pop(mod_id, None)
        state._registered_module_ids.clear()
        real_model = state.real_model()
        if real_model is not None and getattr(real_model, "_soya_workshop_vram_state", None) is state:
            try:
                delattr(real_model, "_soya_workshop_vram_state")
            except Exception:
                setattr(real_model, "_soya_workshop_vram_state", None)
        state.recently_finished.clear()
        state.active_unit = None
        state.active_patcher_ref = None
        state.root_patcher_ref = None
        state.module_to_unit.clear()
        state.key_to_unit.clear()
        state.block_units.clear()
        state.pack_units.clear()
        state.lazy_units.clear()
        state.cpu_only_units.clear()
        state.resident_small_unit = None
        state.units.clear()
        state.gpu_bytes = 0
        self._states = [ref for ref in self._states if ref() is not None and ref() is not state]

    def detach_inactive_states(self) -> int:
        import comfy.model_management as model_management

        with self._lock:
            active_real_ids = {
                id(lm.model.model)
                for lm in getattr(model_management, "current_loaded_models", ())
                if getattr(lm, "model", None) is not None and getattr(lm.model, "model", None) is not None
            }
            detached = 0
            for state in list(self._live_states()):
                real_model = state.real_model()
                if real_model is None or id(real_model) not in active_real_ids:
                    self._detach_state_locked(state)
                    detached += 1
            self._prune_dead_registry_locked()
            self._recompute_global_gpu_bytes()
            return detached

    def live_state_count(self) -> int:
        with self._lock:
            return len(self._live_states())

    def live_state_count_nowait(self) -> tuple[int, bool]:
        """Return ``(count, busy)``; while a load or release holds the lock, never report zero."""
        if not self._lock.acquire(blocking=False):
            return max(1, len(self._states)), True
        try:
            return len(self._live_states()), False
        finally:
            self._lock.release()

    def _live_states(self) -> list[_SwapModelState]:
        alive: list[_SwapModelState] = []
        kept: list[weakref.ReferenceType[_SwapModelState]] = []
        for ref in self._states:
            state = ref()
            if state is not None and state.real_model() is not None:
                alive.append(state)
                kept.append(ref)
        pruned = len(kept) < len(self._states)
        self._states = kept
        if pruned:
            self._prune_dead_registry_locked()
        return alive

    def _any_sampling(self) -> bool:
        return any(state.is_sampling() for state in self._live_states())

    def _recompute_global_gpu_bytes(self) -> int:
        total = 0
        for state in self._live_states():
            total += state.recompute_gpu_bytes()
        self._total_gpu_bytes = total
        return total

    def _reconcile_unit_locations(self) -> None:
        """Re-read unit locations from the tensors; resident units cost one device check each."""
        drifted: dict[str, int] = {}
        for state in self._live_states():
            for unit in state.units:
                if unit.kind != "cpu_only" and unit.location != state._infer_unit_location(unit):
                    state.refresh_unit_slots(unit)
                    drifted[state.model_name] = drifted.get(state.model_name, 0) + 1
        self._recompute_global_gpu_bytes()
        if drifted:
            LOGGER.warning(
                "[Soya:WorkshopVRAM] Corrected stale unit locations: %s",
                ", ".join(f"{name} ({count})" for name, count in drifted.items()),
            )

    def _memory_snapshot(self, device: Any) -> tuple[int, int]:
        """Physically free VRAM and available RAM in bytes."""
        import torch

        free_cuda, _ = torch.cuda.mem_get_info(_normalize_device(device))
        return int(free_cuda), _available_system_ram() or 0

    def _log_memory_change(self, message: str, device: Any, before: tuple[int, int]) -> None:
        after = self._memory_snapshot(device)
        LOGGER.info(
            "[Soya:WorkshopVRAM] %s (free VRAM %.1f -> %.1f MiB, free RAM %.1f -> %.1f MiB)",
            message, before[0] / _MIB, after[0] / _MIB, before[1] / _MIB, after[1] / _MIB,
        )

    def _log_moved_to_ram(self, reason: str, moved: dict[str, int], device: Any, before: tuple[int, int]) -> None:
        if any(moved.values()):
            names = ", ".join(f"{name} {nbytes / _MIB:.1f} MiB" for name, nbytes in moved.items() if nbytes)
            self._log_memory_change(f"{reason}: moved {names} to RAM", device, before)
        if self._dropped_patched_count:
            LOGGER.info(
                "[Soya:WorkshopVRAM] Low RAM: dropped %d patched copies (%.1f MiB) for their LoRA backups "
                "(available RAM %.1f -> %.1f MiB)",
                self._dropped_patched_count, self._dropped_patched_bytes / _MIB,
                self._dropped_patched_ram_before / _MIB, (_available_system_ram() or 0) / _MIB,
            )
            self._dropped_patched_count = 0
            self._dropped_patched_bytes = 0

    def _release_discarded_models(self, device: Any) -> None:
        """Reclaim VRAM of models ComfyUI dropped since the last load.

        Modules in reference cycles (SnapRef Moss patched blocks) outlive their model until a
        collection, and freed blocks stay in torch's pool until it is trimmed.
        """
        import torch
        from .soya_model_memory import _release_aux_gpu_caches

        with self._lock:
            # A sampling model may still be reading the caches released here.
            if not self._discarded_models or self._any_sampling():
                return
            before = self._memory_snapshot(device)
            _release_aux_gpu_caches("model discard")
            gc.collect()
            torch.cuda.empty_cache()
            self._pinned_bytes_used = sum(state.total_pinned_bytes() for state in self._live_states())
            names = ", ".join(dict.fromkeys(self._discarded_models))
            self._discarded_models.clear()
            self._log_memory_change(f"Discarded {names}; next use re-reads the model file", device, before)

    def _active_prompt_real_model_ids(self, ram_cache: Any, prompt_id: str | None) -> set[int]:
        live_ids: set[int] = set()
        for state in self._live_states():
            rm = state.real_model()
            if rm is not None:
                live_ids.add(id(rm))
        if not live_ids:
            return set()
        if ram_cache is not None:
            gen = getattr(ram_cache, "generation", None)
            used_gen = getattr(ram_cache, "used_generation", None) or {}
            active_ids: set[int] = set()
            for key, entry in list(ram_cache.cache.items()):
                if used_gen.get(key) != gen:
                    continue
                outputs = getattr(entry, "outputs", None)
                remaining = live_ids - active_ids
                for mid in remaining:
                    if _references_real_models(outputs, {mid}):
                        active_ids.add(mid)
                if len(active_ids) == len(live_ids):
                    break
            return active_ids
        return {
            id(rm)
            for state in self._live_states()
            if prompt_id is not None and state.last_prompt_id == prompt_id and (rm := state.real_model()) is not None
        }

    def _evict_single_model_from_ram_locked(
        self,
        state_ref: weakref.ReferenceType[_SwapModelState],
        ram_cache: Any,
    ) -> tuple[bool, str, int]:
        """Drop one model's cache references and collect it; put them back if something active still holds it."""
        state = state_ref()
        if state is None:
            return False, "", 0
        real_model = state.real_model()
        if real_model is None:
            return False, "", 0
        target_id = id(real_model)
        model_name = state.model_name
        ram_bytes = state.total_cpu_bytes()
        real_ref = weakref.ref(real_model)

        dropped_caches = _clear_resolved_caches_for_models({target_id})
        dropped_items: list[tuple[dict, Any, Any]] = []
        active_evictions = getattr(ram_cache, "active_evictions", False)
        if ram_cache is not None:
            gen = getattr(ram_cache, "generation", None)
            used_gen = getattr(ram_cache, "used_generation", None)
            timestamps = getattr(ram_cache, "timestamps", None)
            children = getattr(ram_cache, "children", None)
            stores = [store for store in (ram_cache.cache, used_gen, timestamps, children) if isinstance(store, dict)]
            entry = None
            for key, entry in list(ram_cache.cache.items()):
                if _references_real_models(getattr(entry, "outputs", None), {target_id}):
                    if isinstance(used_gen, dict) and used_gen.get(key) == gen:
                        ram_cache.active_evictions = True
                    dropped_items.extend((store, key, store.pop(key)) for store in stores if key in store)
            entry = None

        # Only the model holds what was dropped: that cycle cannot keep it alive through gc.collect(),
        # yet the references are still there to put back when something else does.
        real_model._soya_dropped_references = (dropped_caches, dropped_items)
        # Drop strong references before gc.collect(); unit.modules can include real_model itself.
        del real_model, state, dropped_caches, dropped_items

        gc.collect()
        real_model = real_ref()
        if real_model is None:
            try:
                self._discarded_models.remove(model_name)
            except ValueError:
                pass
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            _prune_dead_loaded_models()
            self._pinned_bytes_used = sum(s.total_pinned_bytes() for s in self._live_states())
            self._recompute_global_gpu_bytes()
            return True, model_name, ram_bytes

        # Clearing the caches freed nothing, so the next prompt must still find the model in them.
        dropped_caches, dropped_items = real_model.__dict__.pop("_soya_dropped_references")
        for node, attr, cached in dropped_caches:
            setattr(node, attr, cached)
        for store, key, value in dropped_items:
            store[key] = value
        if ram_cache is not None:
            ram_cache.active_evictions = active_evictions
        return False, model_name, 0

    def _evict_oldest_ram_models_locked(
        self,
        target_avail: int,
        *,
        exclude_states: set[int] | None = None,
        allow_active_prompt: bool = False,
        active_trigger_avail: int | None = None,
    ) -> list[tuple[str, int]]:
        """Evict oldest RAM-holding models one by one without resetting the entire cache or VRAM-only models."""
        if self._any_sampling():
            return []
        avail = _available_system_ram()
        if avail is None or avail >= target_avail:
            return []
        ram_cache = _get_ram_pressure_cache()
        try:
            from comfy_execution.utils import get_executing_context

            context = get_executing_context()
            prompt_id = None if context is None else context.prompt_id
        except Exception:
            prompt_id = None
        excluded = set(exclude_states or ())
        active_ids = self._active_prompt_real_model_ids(ram_cache, prompt_id)

        stale_entries: list[tuple[tuple[Any, ...], weakref.ReferenceType[_SwapModelState]]] = []
        active_entries: list[tuple[tuple[Any, ...], weakref.ReferenceType[_SwapModelState]]] = []
        for s in self._live_states():
            if id(s) in excluded or s.is_sampling():
                continue
            ram_bytes = s.total_cpu_bytes()
            if ram_bytes <= 0:
                continue
            rm = s.real_model()
            if rm is None:
                continue
            if id(rm) not in active_ids:
                stale_entries.append(((s.gpu_bytes > 0, s.last_used), weakref.ref(s)))
            else:
                active_entries.append(
                    ((s.gpu_bytes > 0, ram_bytes < _TINY_MODEL_EVICT_DEFER_BYTES, s.last_used), weakref.ref(s))
                )
        s = None
        rm = None
        stale_entries.sort(key=lambda item: item[0])
        active_entries.sort(key=lambda item: item[0])

        before_ram = avail
        evicted: list[tuple[str, int]] = []
        for _, s_ref in stale_entries:
            if (_available_system_ram() or 0) >= target_avail:
                break
            ok, name, ram_bytes = self._evict_single_model_from_ram_locked(s_ref, ram_cache)
            if ok:
                evicted.append((name, ram_bytes))

        if allow_active_prompt:
            trigger = target_avail if active_trigger_avail is None else active_trigger_avail
            if (_available_system_ram() or 0) < trigger:
                for _, s_ref in active_entries:
                    if (_available_system_ram() or 0) >= target_avail:
                        break
                    ok, name, ram_bytes = self._evict_single_model_from_ram_locked(s_ref, ram_cache)
                    if ok:
                        evicted.append((name, ram_bytes))

        if evicted:
            after_ram = _available_system_ram() or 0
            LOGGER.info(
                "[Soya:WorkshopVRAM] Low RAM: evicted oldest RAM model(s) %s; next use re-reads the model file "
                "(available RAM %.1f -> %.1f MiB)",
                ", ".join(f"{name} {size / _MIB:.1f} MiB" for name, size in evicted),
                before_ram / _MIB,
                after_ram / _MIB,
            )
        return evicted

    def _ensure_ram_for_offload(
        self,
        nbytes: int,
        *,
        request_free: bool = True,
        exclude_states: set[int] | None = None,
    ) -> None:
        """Reclaim stale caches and evict oldest RAM-holding models before ``nbytes`` moves to RAM."""
        del request_free
        import comfy.memory_management
        from comfy_execution.utils import get_executing_context
        from . import soya_vram_handoff

        with self._lock:
            target = int(nbytes) + _MIN_AVAILABLE_RAM_FOR_OFFLOAD_HEADROOM_BYTES
            avail = _available_system_ram()
            if avail is None or avail >= target or self._any_sampling():
                return
            context = get_executing_context()
            prompt_id = None if context is None else context.prompt_id
            after_sweep = avail
            # Sweep once per prompt; later loads in the same prompt go straight to ComfyUI's cache release.
            if prompt_id is None or prompt_id != self._swept_prompt_id:
                self._swept_prompt_id = prompt_id
                swept = soya_vram_handoff.clear_soya_ram_caches(include_active_reuse=False)
                gc.collect()
                # The sweep can free whole models, such as stable_model_reuse's patched copy.
                self._recompute_global_gpu_bytes()
                after_sweep = _available_system_ram() or 0
                LOGGER.info(
                    "[Soya:WorkshopVRAM] Low RAM before moving %.1f MiB to RAM: swept %s (available RAM %.1f -> %.1f MiB)",
                    nbytes / _MIB, ", ".join(swept) or "no caches", avail / _MIB, after_sweep / _MIB,
                )
                if after_sweep >= target:
                    return
            # ComfyUI's RAM cache drops outputs no node of the running prompt uses, oldest models first.
            sizes = {id(state): (state.model_name, sum(unit.nbytes for unit in state.units)) for state in self._live_states()}
            comfy.memory_management.extra_ram_release(target)
            gc.collect()
            live_ids = {id(state) for state in self._live_states()}
            dropped = [entry for state_id, entry in sizes.items() if state_id not in live_ids]
            after_drop = _available_system_ram() or 0
            if dropped:
                self._recompute_global_gpu_bytes()
                LOGGER.info(
                    "[Soya:WorkshopVRAM] Low RAM: dropped %s from ComfyUI's cache; next use re-reads the model file "
                    "(available RAM %.1f -> %.1f MiB)",
                    ", ".join(f"{name} {size / _MIB:.1f} MiB" for name, size in dropped),
                    after_sweep / _MIB, after_drop / _MIB,
                )
            if after_drop < target:
                self._evict_oldest_ram_models_locked(
                    target,
                    exclude_states=exclude_states,
                    allow_active_prompt=True,
                    active_trigger_avail=int(nbytes) + _CRITICAL_RAM_EVICT_HEADROOM_BYTES,
                )

    def _evict_ram_models_if_critical(self, *, exclude_states: set[int] | None = None) -> None:
        """Evict oldest RAM-holding models individually when post-offload RAM falls below critical floor."""
        with self._lock:
            if self._any_sampling():
                return
            avail = _available_system_ram()
            if avail is None or avail >= _CRITICAL_RAM_RESET_FLOOR_BYTES:
                return
            self._evict_oldest_ram_models_locked(
                _MIN_AVAILABLE_RAM_FOR_OFFLOAD_HEADROOM_BYTES,
                exclude_states=exclude_states,
                allow_active_prompt=True,
            )

    def register_state_modules(self, state: _SwapModelState) -> None:
        state_ref = weakref.ref(state)
        self._states.append(state_ref)
        mod_ids = list(state.module_to_unit.keys())
        state._registered_module_ids = mod_ids
        for mod_id, unit in state.module_to_unit.items():
            self._module_registry[mod_id] = (state_ref, weakref.ref(unit))
        real_model = state.real_model()
        if real_model is not None:
            state._finalizer = weakref.finalize(
                real_model,
                self._cleanup_registered_modules,
                state_ref,
                tuple(mod_ids),
                state.model_name,
            )

    def get_or_create_state(self, real_model: Any) -> _SwapModelState:
        state = getattr(real_model, "_soya_workshop_vram_state", None)
        if isinstance(state, _SwapModelState):
            return state
        state = _SwapModelState(real_model, self)
        setattr(real_model, "_soya_workshop_vram_state", state)
        self._recompute_global_gpu_bytes()
        return state

    def _can_pin(self, nbytes: int, allow_pin: bool = True) -> bool:
        if not allow_pin or self._max_pinned_bytes <= 0 or nbytes <= 0:
            return False
        if self._pinned_bytes_used + nbytes > self._max_pinned_bytes:
            return False
        avail = _available_system_ram()
        if avail is not None and avail < _MIN_AVAILABLE_RAM_FOR_PIN_BYTES:
            return False
        return True

    def _reap_unit_pending(self, unit: _SwapUnit, *, force: bool = False) -> bool:
        if not unit.pending_release:
            return False
        freed_any = False
        remaining: list[tuple[Any, list[Any], int]] = []
        for event, tensors, pbytes in unit.pending_release:
            done = force
            if not done:
                try:
                    done = bool(event.query())
                except Exception:
                    done = True
            if done:
                if force and event is not None:
                    try:
                        event.synchronize()
                    except Exception:
                        pass
                tensors.clear()
                if pbytes > 0:
                    self._pinned_bytes_used = max(0, self._pinned_bytes_used - pbytes)
                freed_any = True
            else:
                remaining.append((event, tensors, pbytes))
        unit.pending_release = remaining
        if freed_any and unit.ready_event is not None:
            try:
                if force or unit.ready_event.query():
                    unit.ready_event = None
            except Exception:
                unit.ready_event = None
        return freed_any

    def _reap_all_pending(self, *, force: bool = False) -> bool:
        freed_any = False
        for state in self._live_states():
            for unit in state.units:
                if self._reap_unit_pending(unit, force=force):
                    freed_any = True
        return freed_any

    def _sync_device_streams(self, device: Any) -> None:
        h2d_stream, d2h_stream = self._get_streams(device)
        try:
            h2d_stream.synchronize()
        except Exception:
            pass
        try:
            d2h_stream.synchronize()
        except Exception:
            pass

    def _external_used_bytes(self, dev: Any, total_vram: int) -> int:
        """VRAM used outside torch's pool.

        On Windows the pool can grow past physical VRAM; free VRAM then reads 0 and
        ``total - free - reserved`` under-reports, so fall back to the last reading with free VRAM.
        """
        import torch

        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        free_cuda, _ = torch.cuda.mem_get_info(dev)
        external_used = max(0, total_vram - int(free_cuda) - int(torch.cuda.memory_reserved(dev)))
        if free_cuda <= 0:
            return max(external_used, self._last_external_used.get(idx, 0))
        self._last_external_used[idx] = external_used
        return external_used

    def _untracked_bytes(self, device: Any) -> int:
        """Torch VRAM of this process that is not a managed weight, such as SnapRef K/V."""
        import torch

        self._reap_all_pending(force=True)
        self._reconcile_unit_locations()
        return max(0, int(torch.cuda.memory_allocated(device)) - self._total_gpu_bytes)

    def _release_unmanaged_vram(self, reason: str, device: Any) -> int:
        """Run ComfyUI's forced cache release so node caches hooked on it drop their VRAM.

        Only this process's torch memory is affected; VRAM used by other processes stays budget-only.
        """
        import comfy.model_management as model_management

        if self._any_sampling():
            return 0
        before = self._untracked_bytes(device)
        model_management.soft_empty_cache(force=True)
        after = self._untracked_bytes(device)
        if after < before:
            LOGGER.info(
                "[Soya:WorkshopVRAM] %s: released node GPU caches (untracked VRAM %.1f -> %.1f MiB)",
                reason, before / _MIB, after / _MIB,
            )
        return max(0, before - after)

    def release_after_sampling(self, device: Any) -> None:
        """Release node GPU caches a finished sampling run left behind once they reach 1 GiB."""
        with self._lock:
            if not self._any_sampling() and self._untracked_bytes(device) >= _RESIDUAL_WARN_BYTES:
                self._release_unmanaged_vram("Sampling finished", device)

    def _load_weight_budget(
        self,
        device: Any,
        *,
        memory_required: int = 0,
        minimum_memory_required: int | None = None,
    ) -> int:
        """Weight budget between forwards, charging allocated torch memory that is not a tracked weight."""
        return self._compute_weight_budget(
            device,
            memory_required=memory_required,
            minimum_memory_required=minimum_memory_required,
            untracked_bytes=self._untracked_bytes(device),
            trim=True,
        )

    def _compute_weight_budget(
        self,
        device: Any,
        *,
        memory_required: int = 0,
        minimum_memory_required: int | None = None,
        untracked_bytes: int = 0,
        trim: bool = False,
        include_sampling_reserve: bool = True,
        persistent_untracked: bool = False,
    ) -> int:
        import torch
        import comfy.model_management as model_management

        dev = _normalize_device(device)
        total_vram = int(torch.cuda.get_device_properties(dev).total_memory)
        if total_vram <= int(8.5 * _GIB):
            base_headroom = int(2.2 * _GIB)
        elif total_vram <= int(12.5 * _GIB):
            base_headroom = int(2.4 * _GIB)
        else:
            base_headroom = int(2.8 * _GIB)

        extra_req = max(int(memory_required or 0), int(minimum_memory_required or 0))
        extra_req += int(model_management.extra_reserved_memory())
        headroom = max(base_headroom, extra_req)
        if trim and torch.cuda.mem_get_info(dev)[0] < headroom:
            torch.cuda.empty_cache()
        if self._any_sampling() and not persistent_untracked:
            # A load inside a sampling step: untracked memory is mostly live activations, which the base covers.
            headroom = max(base_headroom, extra_req + untracked_bytes)
        else:
            headroom += untracked_bytes
        if include_sampling_reserve and self._sampling_vram_reserve_bytes > 0:
            headroom += self._sampling_vram_reserve_bytes
        external_used = self._external_used_bytes(dev, total_vram)
        budget = max(_MIN_WEIGHT_BUDGET_BYTES, total_vram - external_used - headroom - self._oom_backoff_bytes)

        vram_state = model_management.vram_state
        if vram_state == model_management.VRAMState.LOW_VRAM:
            budget = min(budget, int(total_vram * 0.55))
        elif vram_state == model_management.VRAMState.NO_VRAM:
            budget = min(budget, 1024 * _MIB)
        return max(_MIN_WEIGHT_BUDGET_BYTES, budget)

    def _ensure_free_cuda_for_h2d(
        self,
        device: Any,
        needed_bytes: int,
        *,
        margin: int = _EVICT_SYNC_MARGIN_BYTES,
        trim: bool = True,
    ) -> int:
        """Return the bytes still missing after finished evictions are released.

        Idle pool memory counts as free because the allocator remaps it for new requests. ``trim``
        hands it back to the driver, which syncs the whole device, so streaming skips it.
        """
        import torch

        dev = _normalize_device(device)
        needed_bytes += margin
        if torch.cuda.mem_get_info(dev)[0] >= needed_bytes:
            return 0
        _, d2h_stream = self._get_streams(dev)
        try:
            d2h_stream.synchronize()
        except Exception:
            pass
        self._reap_all_pending(force=True)
        if trim:
            torch.cuda.empty_cache()
        total_vram = int(torch.cuda.get_device_properties(dev).total_memory)
        used = self._external_used_bytes(dev, total_vram) + int(torch.cuda.memory_allocated(dev))
        return max(0, needed_bytes - (total_vram - used))

    def _make_room(self, device: Any, needed_bytes: int, evict_next: Any, *, trim: bool = True) -> bool:
        """Evict until ``needed_bytes`` fit; Windows would spill to shared memory without an OOM."""
        unmanaged_released = False
        while True:
            missing = self._ensure_free_cuda_for_h2d(device, needed_bytes, trim=trim)
            if missing <= 0:
                return True
            if trim and not unmanaged_released:
                # Node caches go before managed weights. Streaming (trim=False) keeps its fast path, and
                # the release itself is skipped while a model samples.
                unmanaged_released = True
                if self._release_unmanaged_vram("VRAM short", device):
                    continue
            evicted_any = False
            while missing > 0:
                freed = evict_next()
                if freed is None:
                    break
                evicted_any = True
                missing -= freed
            if not evicted_any:
                return False

    def _restore_unit_from_backup_to_cpu(
        self,
        patcher: Any,
        state: _SwapModelState,
        unit: _SwapUnit,
        device: Any,
    ) -> bool:
        """Revert patched keys in ``unit`` to ``patcher.backup`` on CPU to save RAM."""
        import torch
        import comfy.utils

        if patcher is None or not getattr(patcher, "backup", None):
            return False
        backed_keys = [key for key in unit.patch_keys if key in patcher.backup]
        if not backed_keys:
            return False
        dev = _normalize_device(device)
        if dev is not None and dev.type == "cuda":
            try:
                torch.cuda.current_stream(dev).synchronize()
            except Exception:
                pass
        self._sync_device_streams(dev)
        self._reap_unit_pending(unit, force=True)
        real_model = state.real_model()
        if real_model is None:
            return False
        with torch.inference_mode(False), torch.no_grad():
            for key in backed_keys:
                bk = patcher.backup[key]
                target = bk.weight.to(device="cpu")
                if bk.inplace_update:
                    comfy.utils.copy_to_param(real_model, key, target)
                else:
                    comfy.utils.set_attr_param(real_model, key, target)
        unit.patched_uuid = None
        return True

    def _move_unit_d2h(
        self,
        state: _SwapModelState,
        unit: _SwapUnit,
        device: Any,
        *,
        allow_pin: bool = True,
        patcher: Any | None = None,
        allow_backup_revert: bool = True,
    ) -> int:
        import torch

        if unit.kind == "cpu_only" or unit.location != "gpu":
            return 0
        dev = _normalize_device(device)
        self._reap_unit_pending(unit, force=False)
        if unit.kind == "block":
            # The model may run again without another load, for example when it is evicted while sampling.
            state.install_streaming_hooks(dev)

        if (
            allow_backup_revert
            and patcher is not None
            and getattr(patcher, "backup", None)
            and any(k in patcher.backup for k in unit.patch_keys)
        ):
            avail = _available_system_ram()
            if avail is not None and avail < _MIN_AVAILABLE_RAM_FOR_KEEP_PATCHED_BYTES:
                patched_sizes = [
                    entry.nbytes for entry in unit.entries
                    if any(slot.full_key in patcher.backup for slot in entry.slots)
                ]
                if self._restore_unit_from_backup_to_cpu(patcher, state, unit, dev):
                    if not self._dropped_patched_count:
                        self._dropped_patched_ram_before = avail
                    self._dropped_patched_count += len(patched_sizes)
                    self._dropped_patched_bytes += sum(patched_sizes)
                    # Move any remaining non-backed tensors in the unit to CPU normally.
                    old_gpu = unit.nbytes
                    with torch.inference_mode(False), torch.no_grad():
                        for entry in unit.entries:
                            tensor = unit.current_tensor(entry)
                            if tensor is None or _tensor_is_meta(tensor):
                                continue
                            inners, ctx, size, stride = _extract_inners(tensor)
                            if any(v.device.type == "cuda" for v in inners.values()):
                                cpu_inners = {k: v.to(device="cpu") for k, v in inners.items()}
                                moved = (
                                    cpu_inners["_raw"]
                                    if ctx is None
                                    else _QuantizedTensor.__tensor_unflatten__(cpu_inners, ctx, size, stride)
                                )
                                unit.assign_tensor(entry, moved)
                    delta = state.refresh_unit_slots(unit)
                    unit.ram_owned = False
                    self._total_gpu_bytes = max(0, self._total_gpu_bytes + delta)
                    if unit in state.recently_finished:
                        state.recently_finished.remove(unit)
                    real_model = state.real_model()
                    if real_model is not None:
                        real_model.model_loaded_weight_memory = state.gpu_bytes
                    return old_gpu

        _, d2h_stream = self._get_streams(dev)
        if unit.ready_event is not None:
            d2h_stream.wait_event(unit.ready_event)
        d2h_stream.wait_stream(torch.cuda.current_stream(dev))

        use_pin = self._can_pin(unit.nbytes, allow_pin=allow_pin)
        old_gpu_tensors: list[Any] = []
        new_pinned = 0
        old_nbytes = unit.nbytes

        with torch.inference_mode(False), torch.no_grad(), torch.cuda.stream(d2h_stream):
            for entry in unit.entries:
                tensor = unit.current_tensor(entry)
                if tensor is None or _tensor_is_meta(tensor):
                    continue
                inners, ctx, size, stride = _extract_inners(tensor)
                if not any(v.device.type == "cuda" for v in inners.values()):
                    continue
                cpu_inners: dict[str, Any] = {}
                for key, src in inners.items():
                    if src.device.type != "cuda":
                        cpu_inners[key] = src
                        continue
                    old_gpu_tensors.append(src)
                    src.record_stream(d2h_stream)
                    pin_this = use_pin and src.is_contiguous() and int(src.nbytes) >= _MIN_PIN_TENSOR_BYTES
                    if pin_this:
                        dst = torch.empty(src.shape, dtype=src.dtype, device="cpu", pin_memory=True)
                        new_pinned += int(dst.nbytes)
                    else:
                        dst = torch.empty(src.shape, dtype=src.dtype, device="cpu")
                    dst.copy_(src, non_blocking=True)
                    cpu_inners[key] = dst
                moved = (
                    cpu_inners["_raw"]
                    if ctx is None
                    else _QuantizedTensor.__tensor_unflatten__(cpu_inners, ctx, size, stride)
                )
                unit.assign_tensor(entry, moved)

        event = d2h_stream.record_event()
        unit.pending_release.append((event, old_gpu_tensors, 0))
        unit.ready_event = event
        unit.location = "cpu"
        unit.ram_owned = True
        unit.pinned_bytes += new_pinned
        self._pinned_bytes_used += new_pinned
        state.gpu_bytes = max(0, state.gpu_bytes - old_nbytes)
        self._total_gpu_bytes = max(0, self._total_gpu_bytes - old_nbytes)
        if unit in state.recently_finished:
            state.recently_finished.remove(unit)
        real_model = state.real_model()
        if real_model is not None:
            real_model.model_loaded_weight_memory = state.gpu_bytes
        return old_nbytes

    def _move_unit_h2d(
        self,
        state: _SwapModelState,
        unit: _SwapUnit,
        device: Any,
    ) -> int:
        import torch

        if unit.kind == "cpu_only" or unit.location == "gpu":
            return 0
        dev = _normalize_device(device)
        self._reap_unit_pending(unit, force=False)

        h2d_stream, _ = self._get_streams(dev)
        if unit.ready_event is not None:
            h2d_stream.wait_event(unit.ready_event)

        old_cpu_tensors: list[Any] = []
        old_pinned = unit.pinned_bytes
        unit.pinned_bytes = 0

        with torch.inference_mode(False), torch.no_grad(), torch.cuda.stream(h2d_stream):
            for entry in unit.entries:
                tensor = unit.current_tensor(entry)
                if tensor is None or _tensor_is_meta(tensor):
                    continue
                inners, ctx, size, stride = _extract_inners(tensor)
                if all(v.device == dev for v in inners.values()):
                    continue
                gpu_inners: dict[str, Any] = {}
                for key, src in inners.items():
                    if src.device == dev:
                        gpu_inners[key] = src
                        continue
                    old_cpu_tensors.append(src)
                    dst = torch.empty(src.shape, dtype=src.dtype, device=dev)
                    dst.copy_(src, non_blocking=True)
                    gpu_inners[key] = dst
                moved = (
                    gpu_inners["_raw"]
                    if ctx is None
                    else _QuantizedTensor.__tensor_unflatten__(gpu_inners, ctx, size, stride)
                )
                unit.assign_tensor(entry, moved)

        event = h2d_stream.record_event()
        unit.pending_release.append((event, old_cpu_tensors, old_pinned))
        unit.ready_event = event
        unit.location = "gpu"
        # A later return to RAM through ComfyUI's own unpatch is not one of this manager's copies.
        unit.ram_owned = False
        state.gpu_bytes += unit.nbytes
        self._total_gpu_bytes += unit.nbytes
        real_model = state.real_model()
        if real_model is not None:
            real_model.model_loaded_weight_memory = state.gpu_bytes
        return unit.nbytes

    def _wait_unit_ready_for_compute(self, unit: _SwapUnit, device: Any) -> None:
        import torch

        dev = _normalize_device(device)
        if unit.ready_event is not None:
            cur_stream = torch.cuda.current_stream(dev)
            cur_stream.wait_event(unit.ready_event)
            for entry in unit.entries:
                tensor = unit.current_tensor(entry)
                if tensor is None or _tensor_is_meta(tensor):
                    continue
                inners, _, _, _ = _extract_inners(tensor)
                for inner in inners.values():
                    if inner.device.type == "cuda":
                        inner.record_stream(cur_stream)
            try:
                if unit.ready_event.query():
                    unit.ready_event = None
            except Exception:
                pass
        self._reap_unit_pending(unit, force=False)

    def _sync_patcher_uuid(self, patcher: Any, state: _SwapModelState, device: Any, *, force_patch_weights: bool) -> None:
        import comfy.utils

        target_uuid = patcher.patches_uuid
        if state.applied_patches_uuid == target_uuid and not force_patch_weights:
            return
        if state.applied_patches_uuid is not None and getattr(patcher, "backup", None):
            self._sync_device_streams(device)
            self._reap_all_pending(force=True)
            real_model = state.real_model()
            if real_model is not None:
                patcher.unpatch_hooks()
                affected_units: set[int] = set()
                patches = getattr(patcher, "patches", None) or {}
                for key in list(patcher.backup.keys()):
                    bk = patcher.backup[key]
                    if bk.inplace_update:
                        comfy.utils.copy_to_param(real_model, key, bk.weight)
                        patcher.backup.pop(key, None)
                    else:
                        # Backups live on CPU; keep the key where its unit is so the unit never ends up mixed.
                        current_device = _tensor_device(comfy.utils.get_attr(real_model, key))
                        comfy.utils.set_attr_param(real_model, key, bk.weight.to(device=current_device))
                        if key not in patches:
                            patcher.backup.pop(key, None)
                    unit = state.key_to_unit.get(key)
                    if unit is not None:
                        affected_units.add(unit.unit_id)
                for unit in state.units:
                    if unit.unit_id in affected_units:
                        state.refresh_unit_slots(unit)
                    unit.patched_uuid = None
                self._recompute_global_gpu_bytes()
        state.applied_patches_uuid = target_uuid
        real_model = state.real_model()
        if real_model is not None:
            real_model.current_weight_patches_uuid = target_uuid

    def _apply_wrapper_patches(self, patcher: Any, state: _SwapModelState, device: Any) -> None:
        import comfy.model_patcher as mp_mod

        real_model = state.real_model()
        if real_model is None:
            return
        for mod_name, mod in real_model.named_modules():
            if not hasattr(mod, "comfy_cast_weights"):
                continue
            weight_key = f"{mod_name}.weight"
            bias_key = f"{mod_name}.bias"
            mod.weight_function = []
            mod.bias_function = []
            if weight_key in patcher.weight_wrapper_patches:
                mod.weight_function.extend(patcher.weight_wrapper_patches[weight_key])
            if bias_key in patcher.weight_wrapper_patches:
                mod.bias_function.extend(patcher.weight_wrapper_patches[bias_key])
            mp_mod.move_weight_functions(mod, device)

    def _unit_needs_patch_keys(self, patcher: Any, unit: _SwapUnit) -> list[str]:
        if patcher is None or unit.patched_uuid == patcher.patches_uuid:
            return []
        patches = getattr(patcher, "patches", None)
        if not patches:
            return []
        return [k for k in unit.patch_keys if k in patches]

    def _load_unit_h2d_and_patch(self, patcher: Any, state: _SwapModelState, unit: _SwapUnit, device: Any) -> int:
        import torch

        if unit.kind == "cpu_only" or unit.location == "gpu":
            self._patch_unit_if_needed(patcher, state, unit, device)
            return 0
        target_keys = self._unit_needs_patch_keys(patcher, unit)
        if not target_keys:
            moved = self._move_unit_h2d(state, unit, device)
            if patcher is not None:
                unit.patched_uuid = patcher.patches_uuid
            return moved

        # Patch CPU weights before H2D so patcher.backup retains a zero-copy CPU/mmap reference
        # instead of copying the unpatched model from GPU back into private RAM.
        if unit.ready_event is not None:
            try:
                unit.ready_event.synchronize()
            except Exception:
                pass
            unit.ready_event = None
        self._reap_unit_pending(unit, force=True)
        try:
            with torch.inference_mode(False), torch.no_grad():
                for key in target_keys:
                    patcher.patch_weight_to_device(key, device_to=device, inplace_update=False)
        except Exception:
            state.refresh_unit_slots(unit)
            self._recompute_global_gpu_bytes()
            raise

        # Keep unit.location == "cpu" until _move_unit_h2d moves remaining unpatched entries
        # (norms/biases); entries already placed on device by patch_weight_to_device are skipped.
        moved = self._move_unit_h2d(state, unit, device)
        delta = state.refresh_unit_slots(unit)
        self._total_gpu_bytes = max(0, self._total_gpu_bytes + delta)
        real_model = state.real_model()
        if real_model is not None:
            real_model.model_loaded_weight_memory = state.gpu_bytes
        unit.patched_uuid = patcher.patches_uuid
        return moved

    def _patch_unit_if_needed(self, patcher: Any, state: _SwapModelState, unit: _SwapUnit, device: Any) -> None:
        import torch

        if patcher is None or unit.patched_uuid == patcher.patches_uuid:
            return
        patches = getattr(patcher, "patches", None)
        if not patches:
            unit.patched_uuid = patcher.patches_uuid
            return
        target_keys = [k for k in unit.patch_keys if k in patches]
        if not target_keys:
            unit.patched_uuid = patcher.patches_uuid
            return
        self._wait_unit_ready_for_compute(unit, device)
        self._reap_unit_pending(unit, force=True)
        # Backups made in inference mode would be cloned, not reused, when they are restored outside it.
        with torch.inference_mode(False), torch.no_grad():
            for key in target_keys:
                patcher.patch_weight_to_device(key, device_to=device, inplace_update=False)
        delta = state.refresh_unit_slots(unit)
        self._total_gpu_bytes = max(0, self._total_gpu_bytes + delta)
        real_model = state.real_model()
        if real_model is not None:
            real_model.model_loaded_weight_memory = state.gpu_bytes
        unit.patched_uuid = patcher.patches_uuid

    def _collect_evictable_units(
        self,
        *,
        exclude_states: set[int],
        device: Any,
    ) -> list[tuple[_SwapModelState, _SwapUnit, Any | None]]:
        import comfy.model_management as model_management

        dev = _normalize_device(device)
        patchers: dict[int, Any] = {}
        for loaded in model_management.current_loaded_models:
            state = getattr(getattr(loaded.model, "model", None), "_soya_workshop_vram_state", None)
            if state is not None:
                patchers[id(state)] = loaded.model

        # Least recently loaded first, including models ComfyUI no longer lists; a sampling model goes last.
        evictable: list[tuple[_SwapModelState, _SwapUnit, Any | None]] = []
        for state in sorted(self._live_states(), key=lambda s: (s.is_sampling(), s.last_used)):
            if id(state) in exclude_states:
                continue
            patcher = patchers.get(id(state))
            if patcher is None and state.active_patcher_ref is not None:
                patcher = state.active_patcher_ref()
            if patcher is not None and _normalize_device(patcher.load_device) != dev:
                continue
            evictable.extend((state, unit, patcher) for unit in state.evictable_units())
        return evictable

    def _pick_streaming_victim(
        self,
        state: _SwapModelState,
        *,
        exclude_units: set[int],
        device: Any,
    ) -> tuple[_SwapModelState, _SwapUnit, Any | None] | None:
        # 1. Inactive models on GPU first.
        inactive = self._collect_evictable_units(exclude_states={id(state)}, device=device)
        if inactive:
            return inactive[0]
        # 2. Belady MRU for cyclic loops: most-recently-finished block unit.
        for unit in reversed(state.recently_finished):
            if unit.unit_id in exclude_units or unit is state.active_unit:
                continue
            if unit.kind == "block" and unit.location == "gpu":
                patcher = state.active_patcher_ref() if state.active_patcher_ref is not None else None
                return (state, unit, patcher)
        # 3. Fallback: furthest GPU block unit from the active unit.
        active_idx = state.active_unit.order_index if state.active_unit is not None else -1
        candidates = [
            u for u in state.block_units
            if u.location == "gpu" and u.unit_id not in exclude_units and u is not state.active_unit
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda u: abs(u.order_index - active_idx), reverse=True)
        patcher = state.active_patcher_ref() if state.active_patcher_ref is not None else None
        return (state, candidates[0], patcher)

    def _inactive_gpu_bytes_on_device(self, active_state: _SwapModelState, dev: Any) -> int:
        total = 0
        for s in self._live_states():
            if s is active_state or s.gpu_bytes <= 0 or s.is_sampling():
                continue
            patcher = s.active_patcher_ref() if s.active_patcher_ref is not None else None
            if patcher is not None and _normalize_device(getattr(patcher, "load_device", None)) != dev:
                continue
            total += s.gpu_bytes
        return total

    def _finalize_evicted_states_locked(
        self,
        affected: list[tuple[_SwapModelState, Any | None]],
        dev: Any,
        *,
        trim_cache: bool = True,
    ) -> None:
        import torch

        _, d2h_stream = self._get_streams(dev)
        try:
            d2h_stream.synchronize()
        except Exception:
            pass
        self._reap_all_pending(force=True)
        if trim_cache:
            torch.cuda.empty_cache()
        seen: set[int] = set()
        for v_state, v_patcher in affected:
            if id(v_state) in seen:
                continue
            seen.add(id(v_state))
            v_state.recompute_gpu_bytes()
            real_model = v_state.real_model()
            if real_model is not None:
                real_model.model_loaded_weight_memory = v_state.gpu_bytes
                if v_state.gpu_bytes == 0 and v_patcher is not None:
                    real_model.device = v_patcher.offload_device
            if v_state.gpu_bytes == 0:
                v_state.remove_streaming_hooks()
            else:
                v_state.sync_streaming_hooks(dev)
        self._recompute_global_gpu_bytes()

    def ensure_vram_for_allocation(
        self,
        device: Any,
        needed_bytes: int,
        *,
        exclude_model: Any = None,
        reason: str = "Allocation",
    ) -> int:
        import torch

        needed = max(0, int(needed_bytes or 0))
        if needed <= 0:
            return 0
        dev = _normalize_device(device)
        if dev is None or dev.type != "cuda":
            return 0
        with self._lock:
            self._reap_all_pending(force=False)
            free_cuda, total_vram = torch.cuda.mem_get_info(dev)
            free_cuda = int(free_cuda)
            total_vram = int(total_vram)
            floor = min(_RUNTIME_INACTIVE_FREE_FLOOR_BYTES, int(total_vram * 0.10))
            if free_cuda >= needed + floor:
                return 0
            self._reap_all_pending(force=True)
            self._reconcile_unit_locations()
            external_used = self._external_used_bytes(dev, total_vram)
            allocated = int(torch.cuda.memory_allocated(dev))
            avail_effective = max(0, total_vram - external_used - allocated)
            freed = 0
            if avail_effective < needed + floor:
                exclude_states: set[int] = set()
                if exclude_model is not None:
                    ex_state = getattr(exclude_model, "_soya_workshop_vram_state", None)
                    if isinstance(ex_state, _SwapModelState):
                        exclude_states.add(id(ex_state))
                for live_state in self._live_states():
                    if live_state.is_sampling():
                        exclude_states.add(id(live_state))
                shortfall = (needed + floor) - avail_effective
                if not self._any_sampling():
                    self._ensure_ram_for_offload(shortfall, exclude_states=exclude_states)
                evictable = self._collect_evictable_units(exclude_states=exclude_states, device=dev)
                before = self._memory_snapshot(dev)
                moved: dict[str, int] = {}
                affected: list[tuple[_SwapModelState, Any | None]] = []
                for v_state, v_unit, v_patcher in evictable:
                    if freed >= shortfall:
                        break
                    nbytes = self._move_unit_d2h(v_state, v_unit, dev, allow_pin=False, patcher=v_patcher)
                    if nbytes > 0:
                        freed += nbytes
                        moved[v_state.model_name] = moved.get(v_state.model_name, 0) + nbytes
                        affected.append((v_state, v_patcher))
                if freed > 0:
                    self._finalize_evicted_states_locked(affected, dev, trim_cache=True)
                    self._log_moved_to_ram(reason, moved, dev, before)
                elif int(torch.cuda.mem_get_info(dev)[0]) < needed + floor:
                    torch.cuda.empty_cache()
            elif int(torch.cuda.mem_get_info(dev)[0]) < needed + floor:
                torch.cuda.empty_cache()
            return freed

    def check_runtime_vram_pressure(self, real_model: Any, *, phase: str = "step") -> int:
        import torch

        state_hint = getattr(real_model, "_soya_workshop_vram_state", None)
        if not isinstance(state_hint, _SwapModelState):
            return 0
        with self._lock:
            state = getattr(real_model, "_soya_workshop_vram_state", None)
            if not isinstance(state, _SwapModelState):
                return 0
            patcher = state.active_patcher_ref() if state.active_patcher_ref is not None else None
            dev = _normalize_device(getattr(patcher, "load_device", None)) if patcher is not None else None
            if dev is None or dev.type != "cuda":
                return 0
            self._reap_all_pending(force=False)
            free_cuda, total_vram = torch.cuda.mem_get_info(dev)
            free_cuda = int(free_cuda)
            total_vram = int(total_vram)
            allocated = int(torch.cuda.memory_allocated(dev))
            untracked_now = max(0, allocated - self._total_gpu_bytes)
            live_budget = self._compute_weight_budget(
                dev,
                memory_required=state.load_memory_required,
                untracked_bytes=untracked_now,
                trim=False,
                include_sampling_reserve=False,
                persistent_untracked=True,
            )
            budget_overflow = max(0, self._total_gpu_bytes - live_budget)
            inactive_free_floor = min(_RUNTIME_INACTIVE_FREE_FLOOR_BYTES, int(total_vram * 0.10))
            inactive_free_target = min(_RUNTIME_INACTIVE_FREE_TARGET_BYTES, int(total_vram * 0.15))
            active_free_floor = min(_RUNTIME_ACTIVE_FREE_FLOOR_BYTES, int(total_vram * 0.06))
            active_free_target = min(_RUNTIME_ACTIVE_FREE_TARGET_BYTES, int(total_vram * 0.10))
            has_inactive_gpu = self._inactive_gpu_bytes_on_device(state, dev) > 0

            if has_inactive_gpu:
                if budget_overflow < _RUNTIME_INACTIVE_BUDGET_OVERFLOW_MIN_BYTES and free_cuda >= inactive_free_floor:
                    return 0
            else:
                phase_b_floor = (active_free_floor // 2) if state.runtime_trim_attempted else active_free_floor
                if free_cuda >= phase_b_floor:
                    return 0

            # Pressure detected: reconcile locations and recompute exact figures.
            self._reap_all_pending(force=True)
            self._reconcile_unit_locations()
            free_cuda = int(torch.cuda.mem_get_info(dev)[0])
            allocated = int(torch.cuda.memory_allocated(dev))
            untracked_now = max(0, allocated - self._total_gpu_bytes)
            live_budget = self._compute_weight_budget(
                dev,
                memory_required=state.load_memory_required,
                untracked_bytes=untracked_now,
                trim=False,
                include_sampling_reserve=False,
                persistent_untracked=True,
            )
            budget_overflow = max(0, self._total_gpu_bytes - live_budget)
            has_inactive_gpu = self._inactive_gpu_bytes_on_device(state, dev) > 0
            total_freed = 0

            # Phase A: Evict inactive models first (LRU order).
            if has_inactive_gpu and (
                budget_overflow >= _RUNTIME_INACTIVE_BUDGET_OVERFLOW_MIN_BYTES
                or free_cuda < inactive_free_floor
            ):
                need = max(budget_overflow, max(0, inactive_free_target - free_cuda))
                before = self._memory_snapshot(dev)
                evictable = self._collect_evictable_units(exclude_states={id(state)}, device=dev)
                moved: dict[str, int] = {}
                affected: list[tuple[_SwapModelState, Any | None]] = []
                freed = 0
                for v_state, v_unit, v_patcher in evictable:
                    if freed >= need:
                        break
                    nbytes = self._move_unit_d2h(v_state, v_unit, dev, allow_pin=False, patcher=v_patcher)
                    if nbytes > 0:
                        freed += nbytes
                        moved[v_state.model_name] = moved.get(v_state.model_name, 0) + nbytes
                        affected.append((v_state, v_patcher))
                if freed > 0:
                    self._finalize_evicted_states_locked(affected, dev, trim_cache=True)
                    state.runtime_trim_attempted = False
                    if state.stream_budget > 0:
                        state.stream_budget = max(_MIN_WEIGHT_BUDGET_BYTES, min(state.stream_budget, live_budget))
                    self._log_moved_to_ram(f"Runtime VRAM pressure ({phase})", moved, dev, before)
                    total_freed += freed

            # Phase B: Tail-block streaming fallback only when no evictable inactive GPU weights freed memory.
            if self._inactive_gpu_bytes_on_device(state, dev) > 0 and total_freed > 0:
                return total_freed

            pre_trim_free_cuda = int(torch.cuda.mem_get_info(dev)[0])
            allocated = int(torch.cuda.memory_allocated(dev))
            untracked_now = max(0, allocated - self._total_gpu_bytes)
            live_budget = self._compute_weight_budget(
                dev,
                memory_required=state.load_memory_required,
                untracked_bytes=untracked_now,
                trim=False,
                include_sampling_reserve=False,
                persistent_untracked=True,
            )
            budget_overflow = max(0, self._total_gpu_bytes - live_budget)
            phase_b_floor = (active_free_floor // 2) if state.runtime_trim_attempted else active_free_floor
            if pre_trim_free_cuda < phase_b_floor:
                state.runtime_trim_attempted = True
                torch.cuda.empty_cache()
                post_trim_free_cuda = int(torch.cuda.mem_get_info(dev)[0])
                if post_trim_free_cuda < active_free_floor:
                    active_need = max(active_free_target - post_trim_free_cuda, budget_overflow)
                elif budget_overflow >= _RUNTIME_ACTIVE_BUDGET_OVERFLOW_MIN_BYTES:
                    active_need = budget_overflow
                else:
                    active_need = 0
                if active_need > 0:
                    candidates = state.evictable_units()
                    max_evict = max(0, len(candidates) - 1)
                    if max_evict > 0:
                        before_active = self._memory_snapshot(dev)
                        moved_active: dict[str, int] = {}
                        active_freed = 0
                        for unit in candidates[:max_evict]:
                            if active_freed >= active_need:
                                break
                            nbytes = self._move_unit_d2h(state, unit, dev, allow_pin=True, patcher=patcher)
                            if nbytes > 0:
                                active_freed += nbytes
                                moved_active[state.model_name] = moved_active.get(state.model_name, 0) + nbytes
                        if active_freed > 0:
                            self._finalize_evicted_states_locked([(state, patcher)], dev, trim_cache=True)
                            state.runtime_trim_attempted = False
                            state.stream_budget = max(
                                _MIN_WEIGHT_BUDGET_BYTES,
                                min(state.stream_budget or live_budget, self._total_gpu_bytes),
                            )
                            self._log_moved_to_ram(
                                f"Runtime VRAM pressure ({phase}, streaming)",
                                moved_active,
                                dev,
                                before_active,
                            )
                            total_freed += active_freed
            return total_freed

    def handle_apply_model(self, original_apply_model, real_model: Any, *args, **kwargs):
        depth = int(getattr(self._apply_model_depth, "value", 0))
        if depth > 0:
            return original_apply_model(real_model, *args, **kwargs)
        self._apply_model_depth.value = 1
        try:
            try:
                self.check_runtime_vram_pressure(real_model, phase="step-start")
            except Exception as exc:
                LOGGER.warning("[Soya:WorkshopVRAM] Runtime VRAM check (step-start) failed: %s", exc)
            result = original_apply_model(real_model, *args, **kwargs)
            try:
                self.check_runtime_vram_pressure(real_model, phase="step-end")
            except Exception as exc:
                LOGGER.warning("[Soya:WorkshopVRAM] Runtime VRAM check (step-end) failed: %s", exc)
            return result
        finally:
            self._apply_model_depth.value = 0

    def _exchange_for_models(
        self,
        active_pairs: list[tuple[Any, _SwapModelState]],
        device: Any,
        *,
        weight_budget: int,
        force_patch_weights: bool,
    ) -> int:
        dev = _normalize_device(device)
        active_state_ids = {id(state) for _, state in active_pairs}
        incoming = [
            unit for _, state in active_pairs for unit in state.units
            if unit.location == "cpu" and unit.kind != "lazy"
        ]
        # Only inactive models, and active blocks beyond the budget, can leave VRAM; blocks that do not fit stay in RAM.
        inactive_gpu_bytes = self._total_gpu_bytes - sum(state.gpu_bytes for _, state in active_pairs)
        evictable_bytes = max(inactive_gpu_bytes, self._total_gpu_bytes - weight_budget, 0)
        needed = max(0, self._total_gpu_bytes + sum(unit.nbytes for unit in incoming) - weight_budget)
        # Only incoming copies this manager made free their RAM as they load; file-mapped weights do not.
        ram_growth = min(evictable_bytes, max(0, needed - sum(unit.nbytes for unit in incoming if unit.ram_owned)))
        ram_growth = min(evictable_bytes, ram_growth + self._next_load_reserve_bytes)
        if ram_growth:
            self._ensure_ram_for_offload(ram_growth, exclude_states=active_state_ids)
        evictable = self._collect_evictable_units(exclude_states=active_state_ids, device=dev)
        load_name = "Load " + ", ".join(state.model_name for _, state in active_pairs)
        before = self._memory_snapshot(dev)
        moved: dict[str, int] = {}
        affected_evicted: dict[int, tuple[_SwapModelState, Any | None]] = {}

        def evict_from(units: list[tuple[_SwapModelState, _SwapUnit, Any | None]]) -> int | None:
            if not units:
                return None
            v_state, v_unit, v_patcher = units.pop(0)
            freed = self._move_unit_d2h(v_state, v_unit, dev, allow_pin=False, patcher=v_patcher)
            moved[v_state.model_name] = moved.get(v_state.model_name, 0) + freed
            if freed > 0:
                affected_evicted[id(v_state)] = (v_state, v_patcher)
            return freed

        def evict_next() -> int | None:
            return evict_from(evictable)

        def evict_next_or_own_block() -> int | None:
            return evict_from(evictable or own_blocks)

        try:
            from comfy_execution.utils import get_executing_context

            context = get_executing_context()
            prompt_id = None if context is None else context.prompt_id
        except Exception:
            prompt_id = None

        for patcher, state in active_pairs:
            self._use_counter += 1
            state.last_used = self._use_counter
            if prompt_id is not None:
                state.last_prompt_id = prompt_id
            state.spill_warned = False
            state.runtime_trim_attempted = False
            state.active_patcher_ref = weakref.ref(patcher)
            # Clones hold their parents strongly, so the root outlives every clone made from it.
            root = patcher
            while root.parent is not None and root.parent.model is patcher.model:
                root = root.parent
            state.root_patcher_ref = weakref.ref(root)
            state.stream_budget = weight_budget
            self._sync_patcher_uuid(patcher, state, dev, force_patch_weights=force_patch_weights)
            self._apply_wrapper_patches(patcher, state, dev)

        # Only blocks can stream, so everything else is placed first and may push blocks back to RAM.
        incoming: list[tuple[Any, _SwapModelState, _SwapUnit]] = []
        for patcher, state in active_pairs:
            if state.resident_small_unit is not None:
                incoming.append((patcher, state, state.resident_small_unit))
            incoming.extend((patcher, state, unit) for unit in state.pack_units)
            # Lazy heads load on demand, but resident ones still need the new patches.
            incoming.extend((patcher, state, unit) for unit in state.lazy_units if unit.location == "gpu")
        for patcher, state in active_pairs:
            incoming.extend((patcher, state, unit) for unit in state.block_units)
        own_blocks = [
            (state, unit, patcher)
            for patcher, state in active_pairs
            for unit in state.evictable_units() if unit.kind == "block"
        ]

        # First account for already-resident active units; evict inactive models if over budget.
        while self._total_gpu_bytes > weight_budget and evict_next_or_own_block() is not None:
            pass

        # Interleaved full-duplex bidirectional exchange loop.
        vram_full = False
        unfit_bytes = 0
        for patcher, state, in_unit in incoming:
            if in_unit.location == "gpu":
                self._patch_unit_if_needed(patcher, state, in_unit, dev)
                continue
            can_stream = in_unit.kind == "block"
            if vram_full and can_stream:
                continue
            evict = evict_next if can_stream else evict_next_or_own_block
            while self._total_gpu_bytes + in_unit.nbytes > weight_budget and evict() is not None:
                self._reap_all_pending(force=False)
            if can_stream and self._total_gpu_bytes + in_unit.nbytes > weight_budget:
                # Leave remaining units in RAM for intra-model streaming.
                continue
            if not self._make_room(dev, in_unit.nbytes, evict):
                if can_stream:
                    vram_full = True
                    continue
                unfit_bytes += in_unit.nbytes
            self._load_unit_h2d_and_patch(patcher, state, in_unit, dev)
            self._reap_unit_pending(in_unit, force=False)

        if self._next_load_reserve_bytes:
            # Only inactive models make way for the phase margin; the loaded ones keep the full budget.
            self._make_room(dev, self._next_load_reserve_bytes - _EVICT_SYNC_MARGIN_BYTES, evict_next)
            self._next_load_reserve_bytes = 0

        self._sync_device_streams(dev)
        self._reap_all_pending(force=True)
        if any(moved.values()):
            import torch

            torch.cuda.empty_cache()
            for v_state, v_patcher in affected_evicted.values():
                if id(v_state) in active_state_ids:
                    continue
                v_state.recompute_gpu_bytes()
                v_real = v_state.real_model()
                if v_real is not None:
                    v_real.model_loaded_weight_memory = v_state.gpu_bytes
                    if v_state.gpu_bytes == 0 and v_patcher is not None:
                        v_real.device = v_patcher.offload_device
                if v_state.gpu_bytes == 0:
                    v_state.remove_streaming_hooks()
                else:
                    v_state.sync_streaming_hooks(dev)
        self._log_moved_to_ram(load_name, moved, dev, before)
        if any(moved.values()):
            self._evict_ram_models_if_critical(exclude_states=active_state_ids)
        if unfit_bytes:
            LOGGER.warning(
                "[Soya:WorkshopVRAM] %s: %.1f MiB cannot stream and no VRAM is left to free; it may spill to shared memory",
                load_name, unfit_bytes / _MIB,
            )

        for patcher, state in active_pairs:
            state.recompute_gpu_bytes()
            real_model = state.real_model()
            if real_model is not None:
                real_model.model_loaded_weight_memory = state.gpu_bytes
                real_model.device = dev if state.gpu_bytes > 0 else patcher.offload_device
                real_model.model_lowvram = False
                real_model.model_offload_buffer_memory = 0
            state.sync_streaming_hooks(dev)

        self._recompute_global_gpu_bytes()
        return sum(moved.values())

    def load_models_gpu(
        self,
        original_load_models_gpu,
        models,
        memory_required: int = 0,
        force_patch_weights: bool = False,
        minimum_memory_required: int | None = None,
        force_full_load: bool = False,
    ) -> None:
        import torch
        import comfy.model_management as model_management
        from comfy.patcher_extension import CallbacksMP

        if getattr(self._in_hook, "active", False):
            return original_load_models_gpu(
                models,
                memory_required=memory_required,
                force_patch_weights=force_patch_weights,
                minimum_memory_required=minimum_memory_required,
                force_full_load=force_full_load,
            )

        models_list = list(models)
        if models_list:
            try:
                from . import soya_vram_handoff

                soya_vram_handoff.release_local_llms(source="soya_workshop_vram")
            except Exception as exc:
                LOGGER.warning("[Soya:WorkshopVRAM] Local LLM handoff before load failed: %s", exc)

        # Order-preserving dedup matching ComfyUI core.
        models_temp: dict[Any, None] = {}
        for m in models_list:
            models_temp[m] = None
            if hasattr(m, "model_patches_models"):
                for mm in m.model_patches_models():
                    models_temp[mm] = None
        deduped = list(models_temp)
        deduped.reverse()

        _prune_dead_loaded_models(deduped)
        model_management.cleanup_models_gc()
        self._release_discarded_models(model_management.get_torch_device())

        cuda_models: list[Any] = []
        other_models: list[Any] = []
        for patcher in deduped:
            if is_managed(patcher):
                cuda_models.append(patcher)
            else:
                other_models.append(patcher)

        self._in_hook.active = True
        try:
            if other_models:
                original_load_models_gpu(
                    other_models,
                    memory_required=memory_required,
                    force_patch_weights=force_patch_weights,
                    minimum_memory_required=minimum_memory_required,
                    force_full_load=force_full_load,
                )
            if not cuda_models:
                return

            with self._lock:
                by_device: dict[Any, list[Any]] = {}
                for patcher in cuda_models:
                    dev = _normalize_device(patcher.load_device)
                    by_device.setdefault(dev, []).append(patcher)

                for dev, dev_patchers in by_device.items():
                    models_to_load: list[model_management.LoadedModel] = []
                    for patcher in dev_patchers:
                        lm = model_management.LoadedModel(patcher)
                        try:
                            idx = model_management.current_loaded_models.index(lm)
                        except ValueError:
                            idx = None
                        if idx is not None:
                            loaded = model_management.current_loaded_models[idx]
                            loaded.currently_used = True
                            models_to_load.append(loaded)
                        else:
                            LOGGER.info("[Soya:WorkshopVRAM] Requested to load %s", patcher.model.__class__.__name__)
                            models_to_load.append(lm)

                    # Detach clones just like ComfyUI core.
                    for lm in models_to_load:
                        to_unload = [
                            i for i in range(len(model_management.current_loaded_models))
                            if model_management.current_loaded_models[i].model is not None
                            and lm.model.is_clone(model_management.current_loaded_models[i].model)
                        ]
                        for i in reversed(to_unload):
                            old = model_management.current_loaded_models.pop(i)
                            if old.model is not None:
                                old.model.detach(unpatch_all=False)
                            if old.model_finalizer is not None:
                                old.model_finalizer.detach()
                                old.model_finalizer = None

                    active_pairs: list[tuple[Any, _SwapModelState]] = []
                    for lm in models_to_load:
                        patcher = lm.model
                        real_model = patcher.model
                        with patcher.use_ejected(skip_and_inject_on_exit_only=True):
                            for k, v in patcher.object_patches.items():
                                import comfy.utils

                                old_obj = comfy.utils.set_attr(real_model, k, v)
                                if k not in patcher.object_patches_backup:
                                    patcher.object_patches_backup[k] = old_obj
                            patcher.model_patches_to(dev)
                            dtype = patcher.model_dtype()
                            if dtype is not None:
                                patcher.model_patches_to(dtype)
                        state = self.get_or_create_state(real_model)
                        active_pairs.append((patcher, state))

                    load_req = max(int(memory_required or 0), int(minimum_memory_required or 0))
                    for _, state in active_pairs:
                        state.load_memory_required = load_req

                    with torch.cuda.device(dev):
                        budget = self._load_weight_budget(
                            dev,
                            memory_required=memory_required,
                            minimum_memory_required=minimum_memory_required,
                        )
                        try:
                            swapped_out = self._exchange_for_models(
                                active_pairs,
                                dev,
                                weight_budget=budget,
                                force_patch_weights=force_patch_weights,
                            )
                        except RuntimeError as exc:
                            if not _is_oom_error(exc):
                                raise
                            LOGGER.warning(
                                "[Soya:WorkshopVRAM] OOM during load; backing off budget by %.0f MiB and retrying",
                                _OOM_BACKOFF_STEP_BYTES / _MIB,
                            )
                            self._sync_device_streams(dev)
                            self._reap_all_pending(force=True)
                            self._oom_backoff_bytes += _OOM_BACKOFF_STEP_BYTES
                            self.offload_device_units(dev, memory_to_free=None)
                            torch.cuda.empty_cache()
                            retry_budget = self._load_weight_budget(
                                dev,
                                memory_required=memory_required,
                                minimum_memory_required=minimum_memory_required,
                            )
                            swapped_out = self._exchange_for_models(
                                active_pairs,
                                dev,
                                weight_budget=retry_budget,
                                force_patch_weights=force_patch_weights,
                            )
                            budget = retry_budget

                    for lm, (patcher, state) in zip(models_to_load, active_pairs):
                        real_model = patcher.model
                        lm.real_model = weakref.ref(real_model)
                        if lm.model_finalizer is None or not lm.model_finalizer.alive:
                            lm.model_finalizer = weakref.finalize(real_model, model_management.cleanup_models)
                            lm.model_finalizer.atexit = False
                        for callback in patcher.get_all_callbacks(CallbacksMP.ON_LOAD):
                            callback(patcher, dev, budget, force_patch_weights, not state.has_offloaded_blocks())
                        patcher.apply_hooks(patcher.forced_hooks, force_apply=True)
                        if lm in model_management.current_loaded_models:
                            model_management.current_loaded_models.remove(lm)
                        model_management.current_loaded_models.insert(0, lm)
                        LOGGER.info(
                            "[Soya:WorkshopVRAM] Loaded %s: VRAM %.1f MiB / RAM %.1f MiB "
                            "(budget %.1f MiB, streaming=%s, swapped_out=%.1f MiB)",
                            state.model_name,
                            state.gpu_bytes / _MIB,
                            state.total_cpu_bytes() / _MIB,
                            budget / _MIB,
                            state.has_offloaded_blocks(),
                            swapped_out / _MIB,
                        )
        finally:
            self._in_hook.active = False

    def on_block_enter(self, state: _SwapModelState, unit: _SwapUnit, device: Any) -> None:
        import torch

        dev = _normalize_device(device)
        with self._lock:
            state.active_unit = unit
            patcher = state.active_patcher_ref() if state.active_patcher_ref is not None else None
            budget = state.stream_budget or self._compute_weight_budget(dev)

            if unit.location != "gpu":
                try:
                    self._promote_unit_with_eviction(state, unit, dev, budget=budget, patcher=patcher)
                except RuntimeError as exc:
                    if not _is_oom_error(exc):
                        raise
                    self._sync_device_streams(dev)
                    self._reap_all_pending(force=True)
                    self._oom_backoff_bytes += _OOM_BACKOFF_STEP_BYTES
                    budget = max(_MIN_WEIGHT_BUDGET_BYTES, budget - _OOM_BACKOFF_STEP_BYTES)
                    state.stream_budget = budget
                    torch.cuda.empty_cache()
                    self._promote_unit_with_eviction(state, unit, dev, budget=budget, patcher=patcher)

            self._wait_unit_ready_for_compute(unit, dev)
            self._patch_unit_if_needed(patcher, state, unit, dev)

            # Lookahead prefetch next cyclic block over full-duplex PCIe while GPU computes this block.
            blocks = state.block_units
            if len(blocks) > 1 and state.has_offloaded_blocks():
                try:
                    idx = blocks.index(unit)
                except ValueError:
                    return
                next_unit = blocks[(idx + 1) % len(blocks)]
                if next_unit.location == "cpu" and next_unit is not unit and not self._unit_needs_patch_keys(patcher, next_unit):
                    exclude = {unit.unit_id, next_unit.unit_id}
                    if self._total_gpu_bytes + next_unit.nbytes > budget:
                        victim = self._pick_streaming_victim(state, exclude_units=exclude, device=dev)
                        if victim is not None:
                            v_state, v_unit, v_patcher = victim
                            self._move_unit_d2h(v_state, v_unit, dev, allow_pin=(v_state is state), patcher=v_patcher)
                    if self._total_gpu_bytes + next_unit.nbytes <= budget:
                        free_cuda, _ = torch.cuda.mem_get_info(dev)
                        if int(free_cuda) >= next_unit.nbytes + _PREFETCH_EXTRA_MARGIN_BYTES:
                            try:
                                self._move_unit_h2d(state, next_unit, dev)
                            except RuntimeError as exc:
                                if _is_oom_error(exc):
                                    torch.cuda.empty_cache()
                                else:
                                    raise

    def _promote_unit_with_eviction(
        self,
        state: _SwapModelState,
        unit: _SwapUnit,
        device: Any,
        *,
        budget: int,
        patcher: Any | None,
    ) -> None:
        exclude = {unit.unit_id}

        def evict_next() -> int | None:
            victim = self._pick_streaming_victim(state, exclude_units=exclude, device=device)
            if victim is None:
                return None
            v_state, v_unit, v_patcher = victim
            return self._move_unit_d2h(v_state, v_unit, device, allow_pin=(v_state is state), patcher=v_patcher)

        while self._total_gpu_bytes + unit.nbytes > budget and evict_next() is not None:
            pass
        if not self._make_room(device, unit.nbytes, evict_next, trim=False) and not state.spill_warned:
            state.spill_warned = True
            LOGGER.warning(
                "[Soya:WorkshopVRAM] %s: no VRAM left to free for a %.1f MiB unit; it may spill to shared memory",
                state.model_name, unit.nbytes / _MIB,
            )
        self._load_unit_h2d_and_patch(patcher, state, unit, device)

    def on_block_exit(self, state: _SwapModelState, unit: _SwapUnit) -> None:
        with self._lock:
            if unit.kind == "block" and unit.location == "gpu":
                if unit in state.recently_finished:
                    state.recently_finished.remove(unit)
                state.recently_finished.append(unit)
            if state.active_unit is unit:
                state.active_unit = None
            self._reap_all_pending(force=False)

    def on_module_enter(self, module: Any) -> None:
        entry = self._module_registry.get(id(module))
        if entry is None:
            return
        state_ref, unit_ref = entry
        state = state_ref()
        unit = unit_ref()
        if state is None or unit is None:
            self._module_registry.pop(id(module), None)
            return
        if unit.kind != "block" or not state.has_offloaded_blocks():
            return
        patcher = state.active_patcher_ref() if state.active_patcher_ref is not None else None
        device = patcher.load_device if patcher is not None else None
        if device is None:
            import comfy.model_management as model_management

            device = model_management.get_torch_device()
        self.on_block_enter(state, unit, device)

    def on_module_exit(self, module: Any) -> None:
        entry = self._module_registry.get(id(module))
        if entry is None:
            return
        state_ref, unit_ref = entry
        state = state_ref()
        unit = unit_ref()
        if state is None or unit is None:
            self._module_registry.pop(id(module), None)
            return
        if unit.kind != "block":
            return
        self.on_block_exit(state, unit)

    def ensure_module_on_device(self, module: Any, device: Any) -> None:
        entry = self._module_registry.get(id(module))
        if entry is None:
            return
        state_ref, unit_ref = entry
        state = state_ref()
        unit = unit_ref()
        if state is None or unit is None:
            self._module_registry.pop(id(module), None)
            return
        if unit.kind == "cpu_only":
            return
        dev = _normalize_device(device)
        if dev is None or dev.type != "cuda":
            return
        with self._lock:
            if unit.location != "gpu":
                patcher = state.active_patcher_ref() if state.active_patcher_ref is not None else None
                budget = state.stream_budget or self._compute_weight_budget(dev)
                self._promote_unit_with_eviction(state, unit, dev, budget=budget, patcher=patcher)
                self._wait_unit_ready_for_compute(unit, dev)
                self._patch_unit_if_needed(patcher, state, unit, dev)
            else:
                self._wait_unit_ready_for_compute(unit, dev)

    def offload_patcher(
        self,
        patcher: Any,
        device_to: Any,
        memory_to_free: int | None = None,
        *,
        allow_pin: bool = False,
        allow_backup_revert: bool = True,
    ) -> int:
        del device_to
        import torch

        real_model = getattr(patcher, "model", None)
        if real_model is None:
            return 0
        state = getattr(real_model, "_soya_workshop_vram_state", None)
        if not isinstance(state, _SwapModelState):
            return 0
        dev = _normalize_device(getattr(patcher, "load_device", None))
        if dev is None or dev.type != "cuda":
            return 0
        with self._lock:
            freed = 0
            limit = None if memory_to_free is None else int(memory_to_free)
            if state.gpu_bytes:
                self._ensure_ram_for_offload(state.gpu_bytes if limit is None else min(limit, state.gpu_bytes))
            before = self._memory_snapshot(dev)
            for unit in state.evictable_units():
                if limit is not None and freed >= limit:
                    break
                freed += self._move_unit_d2h(
                    state,
                    unit,
                    dev,
                    allow_pin=allow_pin,
                    patcher=patcher,
                    allow_backup_revert=allow_backup_revert,
                )
            self._sync_device_streams(dev)
            self._reap_all_pending(force=True)
            state.recompute_gpu_bytes()
            real_model.model_loaded_weight_memory = state.gpu_bytes
            if state.gpu_bytes == 0:
                real_model.device = patcher.offload_device
                state.remove_streaming_hooks()
            else:
                state.sync_streaming_hooks(dev)
            self._recompute_global_gpu_bytes()
            if freed:
                torch.cuda.empty_cache()
                self._log_moved_to_ram("Offload", {state.model_name: freed}, dev, before)
                self._evict_ram_models_if_critical()
            return freed

    def offload_models(self, models: list[Any], device: Any, memory_to_free: int | None = None) -> int:
        del device
        remaining = None if memory_to_free is None else int(memory_to_free)
        total_freed = 0
        for patcher in models:
            if remaining is not None and remaining <= 0:
                break
            freed = self.offload_patcher(patcher, getattr(patcher, "offload_device", None), memory_to_free=remaining)
            total_freed += freed
            if remaining is not None:
                remaining -= freed
        return total_freed

    def offload_device_units(self, device: Any, *, memory_to_free: int | None = None, allow_pin: bool = False) -> int:
        dev = _normalize_device(device)
        freed = 0
        limit = None if memory_to_free is None else int(memory_to_free)
        if self._total_gpu_bytes:
            self._ensure_ram_for_offload(self._total_gpu_bytes if limit is None else min(limit, self._total_gpu_bytes))
        before = self._memory_snapshot(dev)
        moved: dict[str, int] = {}
        for state, unit, patcher in self._collect_evictable_units(exclude_states=set(), device=dev):
            if limit is not None and freed >= limit:
                break
            nbytes = self._move_unit_d2h(state, unit, dev, allow_pin=allow_pin, patcher=patcher)
            moved[state.model_name] = moved.get(state.model_name, 0) + nbytes
            freed += nbytes
        self._sync_device_streams(dev)
        self._reap_all_pending(force=True)
        self._log_moved_to_ram("Offload", moved, dev, before)
        if freed > 0:
            self._evict_ram_models_if_critical()
        for state in self._live_states():
            state.recompute_gpu_bytes()
            real_model = state.real_model()
            if real_model is not None:
                real_model.model_loaded_weight_memory = state.gpu_bytes
            if state.gpu_bytes == 0:
                state.remove_streaming_hooks()
        self._recompute_global_gpu_bytes()
        return freed

    def release_all_for_external_runtime(self) -> int:
        """Drain transfers and move all managed VRAM and pinned RAM back to pageable CPU RAM."""
        import torch

        with self._lock:
            freed = 0
            moved_bytes: dict[str, int] = {}
            current_device = torch.device("cuda", torch.cuda.current_device())
            self._release_unmanaged_vram("Release all", current_device)
            if self._total_gpu_bytes:
                # Release all also runs at the /free prompt boundary, where a requested free would land a prompt late.
                self._ensure_ram_for_offload(self._total_gpu_bytes, request_free=False)
            before = self._memory_snapshot(current_device)
            states = self._live_states()
            if states:
                for idx, (h2d, d2h) in list(self._streams.items()):
                    try:
                        h2d.synchronize()
                    except Exception:
                        pass
                    try:
                        d2h.synchronize()
                    except Exception:
                        pass
                self._reap_all_pending(force=True)
                self._reconcile_unit_locations()
                for state in states:
                    patcher = state.active_patcher_ref() if state.active_patcher_ref is not None else None
                    dev = (
                        _normalize_device(patcher.load_device)
                        if patcher is not None and _normalize_device(patcher.load_device).type == "cuda"
                        else current_device
                    )
                    for unit in state.units:
                        if unit.kind == "cpu_only":
                            continue
                        if unit.location == "gpu":
                            nbytes = self._move_unit_d2h(
                                state,
                                unit,
                                dev,
                                allow_pin=False,
                                patcher=patcher,
                                allow_backup_revert=False,
                            )
                            moved_bytes[state.model_name] = moved_bytes.get(state.model_name, 0) + nbytes
                            freed += nbytes
                        # Drop any pinned CPU storage back to pageable RAM for external runtimes.
                        if unit.pinned_bytes > 0:
                            self._reap_unit_pending(unit, force=True)
                            old_pinned = unit.pinned_bytes
                            with torch.inference_mode(False), torch.no_grad():
                                for entry in unit.entries:
                                    tensor = unit.current_tensor(entry)
                                    if tensor is None or _tensor_is_meta(tensor):
                                        continue
                                    inners, ctx, size, stride = _extract_inners(tensor)
                                    if any(v.device.type == "cpu" and v.is_pinned() for v in inners.values()):
                                        pageable_inners = {
                                            k: (
                                                v.clone(memory_format=torch.contiguous_format)
                                                if v.device.type == "cpu" and v.is_pinned()
                                                else v
                                            )
                                            for k, v in inners.items()
                                        }
                                        moved = (
                                            pageable_inners["_raw"]
                                            if ctx is None
                                            else _QuantizedTensor.__tensor_unflatten__(pageable_inners, ctx, size, stride)
                                        )
                                        unit.assign_tensor(entry, moved)
                            unit.pinned_bytes = 0
                            self._pinned_bytes_used = max(0, self._pinned_bytes_used - old_pinned)
                    state.remove_streaming_hooks()
                    self._sync_device_streams(dev)
                    state.recompute_gpu_bytes()
                    real_model = state.real_model()
                    if real_model is not None:
                        real_model.model_loaded_weight_memory = 0
                        if patcher is not None:
                            real_model.device = patcher.offload_device
                self._reap_all_pending(force=True)
                self._recompute_global_gpu_bytes()
            self._prune_dead_registry_locked()
            gc.collect()
            if torch.cuda.is_available():
                try:
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
                except Exception:
                    pass
            self._log_moved_to_ram("Release all", moved_bytes, current_device, before)
            residual = int(torch.cuda.memory_allocated(current_device))
            if residual >= _RESIDUAL_WARN_BYTES:
                LOGGER.warning(
                    "[Soya:WorkshopVRAM] Release all: %.1f MiB of torch VRAM is still allocated outside managed models",
                    residual / _MIB,
                )
            elif freed:
                LOGGER.info("[Soya:WorkshopVRAM] Release all: %.1f MiB of torch VRAM remains allocated", residual / _MIB)
            return freed

    def handle_unpatch_model(self, original_unpatch, patcher: Any, device_to: Any = None, unpatch_weights: bool = True):
        import torch

        real_model = getattr(patcher, "model", None)
        state = getattr(real_model, "_soya_workshop_vram_state", None) if real_model is not None else None
        if isinstance(state, _SwapModelState):
            with self._lock:
                dev = _normalize_device(getattr(patcher, "load_device", None))
                if dev is not None and dev.type == "cuda":
                    self._sync_device_streams(dev)
                state.remove_streaming_hooks()
                for unit in state.units:
                    self._reap_unit_pending(unit, force=True)
                    if unit.pinned_bytes > 0:
                        self._pinned_bytes_used = max(0, self._pinned_bytes_used - unit.pinned_bytes)
                        unit.pinned_bytes = 0
                with torch.inference_mode(False), torch.no_grad():
                    result = original_unpatch(patcher, device_to=device_to, unpatch_weights=unpatch_weights)
                if unpatch_weights:
                    state.applied_patches_uuid = None
                    for unit in state.units:
                        state.refresh_unit_slots(unit)
                        unit.patched_uuid = None
                    state.recently_finished.clear()
                    state.active_unit = None
                self._recompute_global_gpu_bytes()
                return result
        with torch.inference_mode(False), torch.no_grad():
            return original_unpatch(patcher, device_to=device_to, unpatch_weights=unpatch_weights)


def _prune_dead_loaded_models(requested: list[Any] | tuple[Any, ...] = ()) -> int:
    """Remove LoadedModel entries whose real_model is collected or owned by another listed or requested patcher.

    A clone and its parent collected in one gc batch skip LoadedModel._switch_parent, which strands the
    entry while the loader's patcher still owns the weights. Such an entry goes back to the root patcher.
    """
    import comfy.model_management as model_management

    loaded = getattr(model_management, "current_loaded_models", None)
    if not isinstance(loaded, list):
        return 0
    owners = [*requested, *(lm.model for lm in loaded if lm.model is not None)]
    removed = 0
    for i in range(len(loaded) - 1, -1, -1):
        lm = loaded[i]
        real_ref = getattr(lm, "real_model", None)
        real_model = real_ref() if real_ref is not None else None
        if real_model is not None and lm.model is not None:
            continue
        shared = real_model is not None and any(getattr(owner, "model", None) is real_model for owner in owners)
        if real_model is not None and not shared:
            state = getattr(real_model, "_soya_workshop_vram_state", None)
            root_ref = state.root_patcher_ref if isinstance(state, _SwapModelState) else None
            root = root_ref() if root_ref is not None else None
            if root is not None:
                lm._set_model(root)
                lm.device = root.load_device
                owners.append(root)
                LOGGER.info("[Soya:WorkshopVRAM] Restored stranded LoadedModel entry for %s.", state.model_name)
        else:
            finalizer = getattr(lm, "model_finalizer", None)
            if finalizer is not None:
                try:
                    finalizer.detach()
                except Exception:
                    pass
                lm.model_finalizer = None
            loaded.pop(i)
            removed += 1
    if removed:
        LOGGER.info("[Soya:WorkshopVRAM] Pruned %d dead LoadedModel entries.", removed)
    return removed


def on_module_enter(module: Any) -> None:
    """Public hook for forward paths that call a layer's submodules directly."""
    if _ENABLED and _ENGINE is not None:
        _ENGINE.on_module_enter(module)


def on_module_exit(module: Any) -> None:
    """Public exit hook paired with ``on_module_enter``."""
    if _ENABLED and _ENGINE is not None:
        _ENGINE.on_module_exit(module)


def is_managed(patcher: Any) -> bool:
    """Return True when loads of ``patcher`` go through the workshop exchange."""
    import torch

    load_dev = _normalize_device(getattr(patcher, "load_device", None))
    return (
        load_dev is not None
        and load_dev.type == "cuda"
        and hasattr(patcher, "model")
        and isinstance(patcher.model, torch.nn.Module)
        and not patcher.is_dynamic()
    )


def pending_load_bytes(patcher: Any) -> int | None:
    """Bytes the next load may bring into VRAM, or None before the first managed load."""
    state = getattr(getattr(patcher, "model", None), "_soya_workshop_vram_state", None)
    if not isinstance(state, _SwapModelState):
        return None
    return sum(unit.nbytes for unit in state.units if unit.location == "cpu" and unit.kind != "lazy")


def reserve_for_next_load(nbytes: int) -> None:
    """Have the next load also evict inactive models until ``nbytes`` of VRAM stay free."""
    if _ENABLED and _ENGINE is not None:
        _ENGINE._next_load_reserve_bytes = int(nbytes)


@contextmanager
def reserve_sampling_vram(nbytes: int):
    """Stackable pre-sampling VRAM reserve consumed by WorkshopVRAM load budgets."""
    extra = max(0, int(nbytes or 0))
    if not (_ENABLED and _ENGINE is not None) or extra <= 0:
        yield
        return
    engine = _ENGINE
    with engine._lock:
        engine._sampling_vram_reserve_bytes += extra
    try:
        yield
    finally:
        with engine._lock:
            engine._sampling_vram_reserve_bytes = max(0, engine._sampling_vram_reserve_bytes - extra)


def ensure_vram_for_allocation(
    device: Any,
    needed_bytes: int,
    *,
    exclude_model: Any = None,
    reason: str = "Allocation",
) -> int:
    """Evict inactive managed GPU weights if needed before a large untracked allocation."""
    if not (_ENABLED and _ENGINE is not None):
        return 0
    return _ENGINE.ensure_vram_for_allocation(
        device,
        needed_bytes,
        exclude_model=exclude_model,
        reason=reason,
    )


def offload_models(models: list[Any], device: Any, memory_to_free: int | None = None) -> int:
    """Offload managed models from VRAM to RAM while retaining patched weights."""
    if not (_ENABLED and _ENGINE is not None):
        return 0
    return _ENGINE.offload_models(models, device, memory_to_free=memory_to_free)


def release_all_for_external_runtime() -> int:
    """Release all managed VRAM and pinned RAM before Strata or llama.cpp loads."""
    if not (_ENABLED and _ENGINE is not None):
        return 0
    return _ENGINE.release_all_for_external_runtime()


def detach_inactive_states() -> int:
    """Detach swap tracking state for models no longer in ComfyUI's loaded list."""
    if not (_ENABLED and _ENGINE is not None):
        return 0
    return _ENGINE.detach_inactive_states()


def live_state_count() -> int:
    """Return the number of live models currently tracked by WorkshopVRAM."""
    if not (_ENABLED and _ENGINE is not None):
        return 0
    return _ENGINE.live_state_count()


def live_state_count_nowait() -> tuple[int, bool]:
    """Like ``live_state_count`` but returns ``(count, busy)`` without waiting for the engine."""
    if not (_ENABLED and _ENGINE is not None):
        return 0, False
    return _ENGINE.live_state_count_nowait()


def _should_activate() -> bool:
    import torch
    import comfy.memory_management
    import comfy.model_management as model_management

    if os.environ.get(SOYA_VRAM_MANAGER_ENV_KEY, "").strip().lower() != WORKSHOP_VRAM_MODE:
        return False
    if not torch.cuda.is_available():
        return False
    if model_management.cpu_mode():
        return False
    if bool(getattr(comfy.memory_management, "aimdo_enabled", False)):
        LOGGER.warning(
            "[Soya:WorkshopVRAM] SOYA_VRAM_MANAGER=workshop_beta requested while DynamicVRAM (aimdo) is active; skipping."
        )
        return False
    if model_management.vram_state == model_management.VRAMState.DISABLED:
        return False
    return True


def install_workshop_vram_manager() -> bool:
    """Install hooks for the bidirectional single-copy VRAM <-> RAM manager if enabled."""
    global _INSTALLED, _ENABLED, _ENGINE

    with _INSTALL_LOCK:
        if _INSTALLED:
            return _ENABLED
        if not _should_activate():
            return False

        import torch
        import comfy.model_base
        import comfy.model_management as model_management
        import comfy.model_patcher as model_patcher_mod
        import comfy.ops as ops_mod

        engine = BidirectionalSwapEngine()
        _ENGINE = engine

        # 1. load_models_gpu hook (inter-model bidirectional exchange + Strata/llama.cpp release)
        orig_load = model_management.load_models_gpu
        if not getattr(orig_load, "_soya_workshop_vram", False):
            @wraps(orig_load)
            def load_models_gpu_hook(
                models,
                memory_required=0,
                force_patch_weights=False,
                minimum_memory_required=None,
                force_full_load=False,
            ):
                return engine.load_models_gpu(
                    orig_load,
                    models,
                    memory_required=memory_required,
                    force_patch_weights=force_patch_weights,
                    minimum_memory_required=minimum_memory_required,
                    force_full_load=force_full_load,
                )

            load_models_gpu_hook._soya_workshop_vram = True
            load_models_gpu_hook._orig = orig_load
            model_management.load_models_gpu = load_models_gpu_hook

        # 2. free_memory hook (partial offload retains LoRA patches; full unload detaches cleanly)
        orig_free = model_management.free_memory
        if not getattr(orig_free, "_soya_workshop_vram", False):
            @wraps(orig_free)
            def free_memory_hook(memory_required, device, keep_loaded=None, for_dynamic=False, pins_required=0, ram_required=0):
                keep = [] if keep_loaded is None else list(keep_loaded)
                _prune_dead_loaded_models()
                if device is not None and memory_required < 1e29:
                    dev = _normalize_device(device)
                    if dev is not None and dev.type == "cuda":
                        # get_free_memory also counts pool blocks that cannot be returned to the driver.
                        with engine._lock:
                            need = engine._ensure_free_cuda_for_h2d(dev, int(memory_required), margin=0)
                        if need > 0:
                            keep_state_ids = {
                                id(state)
                                for lm in keep
                                if getattr(lm, "model", None) is not None
                                and isinstance((state := getattr(getattr(lm.model, "model", None), "_soya_workshop_vram_state", None)), _SwapModelState)
                            }
                            engine._ensure_ram_for_offload(need, exclude_states=keep_state_ids)
                            keep_ids = {
                                lm.model.clone_base_uuid
                                for lm in keep
                                if getattr(lm, "model", None) is not None
                            }
                            candidates = [
                                lm.model
                                for lm in reversed(model_management.current_loaded_models)
                                if getattr(lm, "model", None) is not None
                                and lm.model.clone_base_uuid not in keep_ids
                                and _normalize_device(lm.model.load_device) == dev
                                and isinstance(getattr(lm.model.model, "_soya_workshop_vram_state", None), _SwapModelState)
                            ]
                            if candidates:
                                engine.offload_models(candidates, dev, memory_to_free=need)
                with torch.inference_mode(False), torch.no_grad():
                    return orig_free(
                        memory_required,
                        device,
                        keep_loaded=keep,
                        for_dynamic=for_dynamic,
                        pins_required=pins_required,
                        ram_required=ram_required,
                    )

            free_memory_hook._soya_workshop_vram = True
            free_memory_hook._orig = orig_free
            model_management.free_memory = free_memory_hook

        # Every load, free_memory and prompt start calls cleanup_models_gc; collect once per orphaned entry.
        orig_cleanup_gc = model_management.cleanup_models_gc
        if not getattr(orig_cleanup_gc, "_soya_workshop_vram", False):
            @wraps(orig_cleanup_gc)
            def cleanup_models_gc_hook():
                _prune_dead_loaded_models()
                orphans = [lm for lm in model_management.current_loaded_models if lm.is_dead()]
                if all(getattr(lm, "_soya_orphan_collected", False) for lm in orphans):
                    return
                orig_cleanup_gc()
                for lm in orphans:
                    lm._soya_orphan_collected = True

            cleanup_models_gc_hook._soya_workshop_vram = True
            cleanup_models_gc_hook._orig = orig_cleanup_gc
            model_management.cleanup_models_gc = cleanup_models_gc_hook

        # 3. unload_all_models hook (cleanly release VRAM + pinned RAM, then detach unloaded states)
        orig_unload_all = model_management.unload_all_models
        if not getattr(orig_unload_all, "_soya_workshop_vram", False):
            @wraps(orig_unload_all)
            def unload_all_models_hook(*args, **kwargs):
                engine.release_all_for_external_runtime()
                _prune_dead_loaded_models()
                with torch.inference_mode(False), torch.no_grad():
                    result = orig_unload_all(*args, **kwargs)
                engine.detach_inactive_states()
                return result

            unload_all_models_hook._soya_workshop_vram = True
            unload_all_models_hook._orig = orig_unload_all
            model_management.unload_all_models = unload_all_models_hook

        # 4. ModelPatcher.partially_unload / unpatch_model hooks
        orig_partial_unload = model_patcher_mod.ModelPatcher.partially_unload
        if not getattr(orig_partial_unload, "_soya_workshop_vram", False):
            @wraps(orig_partial_unload)
            def partially_unload_hook(self, device_to, memory_to_free=0, force_patch_weights=False):
                real_model = getattr(self, "model", None)
                state = getattr(real_model, "_soya_workshop_vram_state", None) if real_model is not None else None
                if isinstance(state, _SwapModelState):
                    limit = None if memory_to_free >= 1e29 else int(memory_to_free)
                    return engine.offload_patcher(self, device_to, memory_to_free=limit)
                return orig_partial_unload(
                    self, device_to, memory_to_free=memory_to_free, force_patch_weights=force_patch_weights
                )

            partially_unload_hook._soya_workshop_vram = True
            partially_unload_hook._orig = orig_partial_unload
            model_patcher_mod.ModelPatcher.partially_unload = partially_unload_hook

        orig_unpatch = model_patcher_mod.ModelPatcher.unpatch_model
        if not getattr(orig_unpatch, "_soya_workshop_vram", False):
            @wraps(orig_unpatch)
            def unpatch_model_hook(self, device_to=None, unpatch_weights=True):
                return engine.handle_unpatch_model(orig_unpatch, self, device_to=device_to, unpatch_weights=unpatch_weights)

            unpatch_model_hook._soya_workshop_vram = True
            unpatch_model_hook._orig = orig_unpatch
            model_patcher_mod.ModelPatcher.unpatch_model = unpatch_model_hook

        # ModelPatcher.cleanup ends every sampling run, including failed ones.
        orig_cleanup = model_patcher_mod.ModelPatcher.cleanup
        if not getattr(orig_cleanup, "_soya_workshop_vram", False):
            @wraps(orig_cleanup)
            def cleanup_hook(self):
                result = orig_cleanup(self)
                dev = _normalize_device(self.load_device)
                if isinstance(self.model, comfy.model_base.BaseModel) and dev.type == "cuda":
                    try:
                        engine.release_after_sampling(dev)
                    except Exception as exc:
                        # Runs in the sampler's finally block; never replace the sampling error.
                        LOGGER.warning("[Soya:WorkshopVRAM] Release after sampling failed: %s", exc)
                return result

            cleanup_hook._soya_workshop_vram = True
            cleanup_hook._orig = orig_cleanup
            model_patcher_mod.ModelPatcher.cleanup = cleanup_hook

        # BaseModel.apply_model monitors VRAM around each diffusion step so idle models yield.
        orig_apply_model = comfy.model_base.BaseModel.apply_model
        if not getattr(orig_apply_model, "_soya_workshop_vram", False):
            @wraps(orig_apply_model)
            def apply_model_hook(self, *args, **kwargs):
                return engine.handle_apply_model(orig_apply_model, self, *args, **kwargs)

            apply_model_hook._soya_workshop_vram = True
            apply_model_hook._orig = orig_apply_model
            comfy.model_base.BaseModel.apply_model = apply_model_hook

        # 5. Universal cast_bias_weight safety net for non-hooked submodule calls
        orig_cast = ops_mod.cast_bias_weight
        if not getattr(orig_cast, "_soya_workshop_vram", False):
            @wraps(orig_cast)
            def cast_bias_weight_hook(
                s,
                input=None,
                dtype=None,
                device=None,
                bias_dtype=None,
                offloadable=False,
                compute_dtype=None,
                want_requant=False,
            ):
                if s is not None:
                    target_device = device if device is not None else (input.device if input is not None else None)
                    if target_device is not None:
                        dev = target_device if isinstance(target_device, torch.device) else torch.device(target_device)
                        if dev.type == "cuda":
                            w = getattr(s, "weight", None)
                            if w is not None and _tensor_device(w).type != "cuda":
                                engine.ensure_module_on_device(s, dev)
                            elif w is None:
                                b = getattr(s, "bias", None)
                                if b is not None and _tensor_device(b).type != "cuda":
                                    engine.ensure_module_on_device(s, dev)
                return orig_cast(
                    s,
                    input=input,
                    dtype=dtype,
                    device=device,
                    bias_dtype=bias_dtype,
                    offloadable=offloadable,
                    compute_dtype=compute_dtype,
                    want_requant=want_requant,
                )

            cast_bias_weight_hook._soya_workshop_vram = True
            cast_bias_weight_hook._orig = orig_cast
            ops_mod.cast_bias_weight = cast_bias_weight_hook

        _INSTALLED = True
        _ENABLED = True
        LOGGER.info(
            "[Soya:WorkshopVRAM] Bidirectional single-copy VRAM<->RAM manager enabled (BETA) "
            "(pinned_cap=%.1f MiB)",
            engine._max_pinned_bytes / _MIB,
        )
        return True
