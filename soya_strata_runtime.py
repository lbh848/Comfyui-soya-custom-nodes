"""Managed local Strata inference runtime with unified VRAM/RAM handoff."""

from __future__ import annotations

import atexit
import asyncio
import base64
from collections import OrderedDict
import ctypes
from dataclasses import dataclass
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
from typing import Any
import urllib.error
import urllib.request
import uuid

from .soya_vram_handoff import prepare_for_local_llm, register_local_llm_handoff

LOGGER = logging.getLogger(__name__)
LIVE_EVENT = "soya.local_llm.generation"
_MAX_PREVIEW_BYTES = 64 * 1024
_EMIT_INTERVAL_SECONDS = 0.125
_LIVE_ROUTES_MARKER = "__soya_local_llm_live_routes__"
_STATUS_ROUTE_MARKER = "__soya_local_llm_status_route__"
_PREPARED_SUBDIR = ".strata-prepared"
_PREPARED_SCHEMA_VERSION = 1
_DEFAULT_RESIDENT_HEADROOM_GIB = 4.0
_PINNED_RETRY_HEADROOM_GIB = 6.0
_PINNED_RETRY_WDDM_RESERVE_MIB = 4096
_STARTUP_ERROR_KEYWORDS = (
    "pinned-memory-exhausted",
    "page-locked memory",
    "allocation failed",
    "failed",
    "error",
    "exception",
    "died",
    "out of memory",
    "cuda",
    "cannot",
    "refused",
)


def _is_pinned_memory_exhausted_error(message: str) -> bool:
    lowered = str(message or "").lower()
    return "pinned-memory-exhausted" in lowered or "page-locked memory" in lowered


def _format_startup_error_tail(raw_text: str, max_chars: int = 700) -> str:
    """Place the most salient failure line first so short downstream summaries keep it."""
    lines = [line.strip() for line in str(raw_text or "").splitlines() if line.strip()]
    if not lines:
        return ""
    salient_index = len(lines) - 1
    for idx in range(len(lines) - 1, -1, -1):
        lowered = lines[idx].lower()
        if any(keyword in lowered for keyword in _STARTUP_ERROR_KEYWORDS):
            salient_index = idx
            break
    salient = lines[salient_index]
    if len(salient) >= max_chars:
        return salient[:max_chars].rstrip()
    if len(salient) >= max_chars - 40:
        return salient
    budget = max_chars - len(salient) - 1
    context_lines: list[str] = []
    used = 0
    for idx in range(salient_index - 1, -1, -1):
        candidate = lines[idx]
        added = len(candidate) + (1 if context_lines else 0)
        if used + added > budget:
            if not context_lines and budget > 20:
                context_lines.append(candidate[-budget:].lstrip())
            break
        context_lines.append(candidate)
        used += added
    if not context_lines:
        return salient
    context_lines.reverse()
    return f"{salient}\n" + "\n".join(context_lines)


@dataclass(frozen=True)
class StrataLaunchKey:
    runtime_dir: str
    port: int
    model_dir: str
    shard1_filename: str
    shard2_filename: str
    mmproj_filename: str
    context_size: int
    gpu_device: int
    vision_device: str = "auto"


def _normalize_vision_device(value: str | None) -> str:
    mode = str(value or "auto").strip().lower()
    if mode not in ("auto", "gpu", "cpu"):
        raise ValueError("Qwen4 vision device must be auto, gpu, or cpu")
    return mode


def _estimate_qwen_image_tokens(encoded_b64: str) -> int:
    """Compute Qwen3/4-VL visual tokens (32px stride, clamped [64, 4096], +4 marker margin)."""
    try:
        from PIL import Image
        raw = base64.b64decode(encoded_b64)
        with Image.open(io.BytesIO(raw)) as image:
            width, height = image.size
    except Exception:
        return 1028
    patches = max(1, round(width / 32)) * max(1, round(height / 32))
    patches = max(64, min(4096, patches))
    return patches + 4


def _comfy_root() -> Path:
    try:
        import folder_paths
        base = getattr(folder_paths, "base_path", None)
        if base:
            return Path(base).resolve()
    except Exception:
        pass
    return Path(__file__).resolve().parents[2]


def _resolve_under_comfy(raw_path: str) -> Path:
    candidate = Path(str(raw_path).strip())
    if candidate.is_absolute():
        return candidate.resolve()
    return (_comfy_root() / candidate).resolve()


def _write_json_no_bom(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _utf8_tail(data: bytes, max_bytes: int = _MAX_PREVIEW_BYTES) -> tuple[str, int]:
    total = len(data)
    if total <= max_bytes:
        return data.decode("utf-8", errors="replace"), total
    sliced = data[total - max_bytes:]
    start = 0
    while start < len(sliced) and (sliced[start] & 0xC0) == 0x80:
        start += 1
    return sliced[start:].decode("utf-8", errors="replace"), total


def _prompt_context(extra_pnginfo: Any) -> tuple[str | None, str | None]:
    prompt_id = None
    client_id = None
    try:
        from server import PromptServer
        prompt_server = getattr(PromptServer, "instance", None)
        if prompt_server is not None:
            prompt_id = getattr(prompt_server, "last_prompt_id", None)
            client_id = getattr(prompt_server, "client_id", None)
    except Exception:
        pass
    if isinstance(extra_pnginfo, dict):
        if not prompt_id and isinstance(extra_pnginfo.get("prompt_id"), str):
            prompt_id = extra_pnginfo["prompt_id"]
    return prompt_id, client_id


def _send_live_event(snapshot: dict[str, Any], client_id: str | None) -> None:
    try:
        from server import PromptServer
        prompt_server = getattr(PromptServer, "instance", None)
        if prompt_server is not None:
            prompt_server.send_sync(LIVE_EVENT, snapshot, sid=client_id)
    except Exception as exc:
        LOGGER.debug("[SOYA Strata] Live WS emit failed: %s", exc)


def _detect_gpu_info(gpu_device: int) -> tuple[str, float]:
    """Return (gpu_name, total_vram_gib) for the target GPU."""
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                f"--id={int(gpu_device)}",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if completed.returncode == 0 and completed.stdout.strip():
            line = completed.stdout.strip().splitlines()[0]
            parts = [part.strip() for part in line.split(",")]
            if len(parts) >= 2:
                return parts[0], float(parts[1]) / 1024.0
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available() and int(gpu_device) < torch.cuda.device_count():
            props = torch.cuda.get_device_properties(int(gpu_device))
            return str(props.name), float(props.total_memory) / float(1 << 30)
    except Exception:
        pass
    return "NVIDIA GPU", 16.0


def _detect_total_ram_gib() -> float:
    """Return total physical system RAM in GiB."""
    if os.name == "nt":
        try:
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return float(status.ullTotalPhys) / float(1 << 30)
        except Exception:
            pass
    try:
        import psutil
        return float(psutil.virtual_memory().total) / float(1 << 30)
    except Exception:
        return 32.0


def _detect_available_ram_mib() -> float | None:
    """Return available physical system RAM in MiB."""
    if os.name == "nt":
        try:
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return float(status.ullAvailPhys) / float(1 << 20)
        except Exception:
            pass
    try:
        import psutil
        return float(psutil.virtual_memory().available) / float(1 << 20)
    except Exception:
        return None


def _vision_threads() -> int:
    override = os.environ.get("SOYA_STRATA_VISION_THREADS", "").strip()
    if override:
        try:
            return max(1, min(32, int(override)))
        except ValueError:
            pass
    logical = os.cpu_count() or 8
    if logical >= 12:
        return max(2, min(6, logical // 2))
    return max(2, min(8, logical // 2))


def _terminate_process_tree(proc: subprocess.Popen) -> None:
    """Terminate a Strata server and any spawned engine/vision child processes."""
    pid = getattr(proc, "pid", None)
    if os.name == "nt" and pid:
        try:
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(pid)],
                capture_output=True,
                timeout=10,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception:
            pass
    if proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
                proc.wait(timeout=3)
            except Exception:
                pass
        except Exception:
            pass
    else:
        try:
            proc.wait(timeout=1)
        except Exception:
            pass


class LiveGenerationSession:
    """Tracks one streaming generation and publishes bounded snapshots."""

    def __init__(self, *, prompt_id: str | None, node_id: str, client_id: str | None):
        self.execution_id = str(uuid.uuid4())
        self.prompt_id = prompt_id
        self.node_id = str(node_id)
        self.client_id = client_id
        self.started_at_ms = int(time.time() * 1000)
        self.sequence = -1
        self.phase = "starting"
        self.terminal = False
        self.thinking = bytearray()
        self.response = bytearray()
        self.usage: dict[str, Any] | None = None
        self.finish_reason: str | None = None
        self.cancelled = threading.Event()
        self._cancel_cb = None
        self._last_emit = 0.0
        self._lock = threading.Lock()

    def set_cancel_callback(self, callback) -> None:
        with self._lock:
            self._cancel_cb = callback
            already = self.cancelled.is_set()
        if already and callback is not None:
            try:
                callback()
            except Exception:
                pass

    def request_cancel(self) -> bool:
        with self._lock:
            if self.terminal:
                return False
            self.cancelled.set()
            cb = self._cancel_cb
        if cb is not None:
            try:
                cb()
            except Exception:
                pass
        return True

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            thinking_text, thinking_total = _utf8_tail(bytes(self.thinking))
            response_text, response_total = _utf8_tail(bytes(self.response))
            data: dict[str, Any] = {
                "execution_id": self.execution_id,
                "prompt_id": self.prompt_id,
                "node_id": self.node_id,
                "sequence": self.sequence,
                "phase": self.phase,
                "terminal": self.terminal,
                "started_at_ms": self.started_at_ms,
                "thinking": {"text": thinking_text, "total_bytes": thinking_total},
                "response": {"text": response_text, "total_bytes": response_total},
            }
            if self.usage is not None:
                data["usage"] = dict(self.usage)
            if self.finish_reason:
                data["finish_reason"] = self.finish_reason
            return data

    def emit(self, *, phase: str | None = None, thinking_delta: str = "", response_delta: str = "",
             usage: dict[str, Any] | None = None, finish_reason: str | None = None,
             terminal: bool = False, force: bool = False) -> None:
        should_send = False
        snap = None
        with self._lock:
            if phase is not None:
                self.phase = phase
            if thinking_delta:
                self.thinking.extend(thinking_delta.encode("utf-8"))
            if response_delta:
                self.response.extend(response_delta.encode("utf-8"))
            if usage is not None:
                self.usage = dict(usage)
            if finish_reason is not None:
                self.finish_reason = finish_reason
            if terminal:
                self.terminal = True
            now = time.monotonic()
            if force or terminal or (now - self._last_emit) >= _EMIT_INTERVAL_SECONDS:
                self.sequence += 1
                self._last_emit = now
                should_send = True
                thinking_text, thinking_total = _utf8_tail(bytes(self.thinking))
                response_text, response_total = _utf8_tail(bytes(self.response))
                snap = {
                    "execution_id": self.execution_id,
                    "prompt_id": self.prompt_id,
                    "node_id": self.node_id,
                    "sequence": self.sequence,
                    "phase": self.phase,
                    "terminal": self.terminal,
                    "started_at_ms": self.started_at_ms,
                    "thinking": {"text": thinking_text, "total_bytes": thinking_total},
                    "response": {"text": response_text, "total_bytes": response_total},
                }
                if self.usage is not None:
                    snap["usage"] = dict(self.usage)
                if self.finish_reason:
                    snap["finish_reason"] = self.finish_reason
        if should_send and snap is not None:
            _send_live_event(snap, self.client_id)


class LiveGenerationRegistry:
    def __init__(self):
        self._lock = threading.Lock()
        self._sessions: dict[str, LiveGenerationSession] = {}

    def start(self, *, prompt_id: str | None, node_id: str, client_id: str | None) -> LiveGenerationSession:
        session = LiveGenerationSession(prompt_id=prompt_id, node_id=node_id, client_id=client_id)
        with self._lock:
            self._sessions[session.execution_id] = session
        session.emit(phase="starting", force=True)
        return session

    def finish(self, session: LiveGenerationSession) -> None:
        with self._lock:
            self._sessions.pop(session.execution_id, None)

    def active_snapshots(self, client_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            sessions = list(self._sessions.values())
        return [
            session.snapshot()
            for session in sessions
            if not client_id or not session.client_id or session.client_id == client_id
        ]

    def cancel(self, *, execution_id: str | None = None, prompt_id: str | None = None) -> bool:
        with self._lock:
            sessions = list(self._sessions.values())
        matched = False
        for session in sessions:
            if execution_id and session.execution_id == execution_id:
                matched = session.request_cancel() or matched
            elif not execution_id and prompt_id and session.prompt_id == prompt_id:
                matched = session.request_cancel() or matched
        return matched

    def cancel_all(self) -> None:
        with self._lock:
            sessions = list(self._sessions.values())
        for session in sessions:
            session.request_cancel()


def _track_free_requests(prompt_queue) -> None:
    """Mark a free request as running from when the worker takes its flags until it asks for the next item.

    ComfyUI clears the flags before it unloads, so the flags alone look finished too early.
    """
    original_get = prompt_queue.get
    original_get_flags = prompt_queue.get_flags

    def get(*args, **kwargs):
        prompt_queue._soya_free_running = False
        return original_get(*args, **kwargs)

    def get_flags(reset=True):
        with prompt_queue.mutex:
            flags = original_get_flags(reset)
            if reset and (flags.get("unload_models") or flags.get("free_memory")):
                prompt_queue._soya_free_running = True
            return flags

    prompt_queue.get = get
    prompt_queue.get_flags = get_flags


def install_status_route() -> None:
    """Register the read-only status route. Call at import: ComfyUI copies its route table once at startup."""
    try:
        from aiohttp import web
        from server import PromptServer
    except Exception:
        return
    prompt_server = getattr(PromptServer, "instance", None)
    routes = getattr(prompt_server, "routes", None)
    if routes is None or getattr(prompt_server, _STATUS_ROUTE_MARKER, False):
        return

    @routes.get("/soya/local_llm/status")
    async def soya_local_llm_status(request):
        del request
        snapshot = await asyncio.to_thread(get_strata_manager().status_snapshot)
        return web.json_response(snapshot)

    _track_free_requests(prompt_server.prompt_queue)
    setattr(prompt_server, _STATUS_ROUTE_MARKER, True)


def _install_live_routes(registry: LiveGenerationRegistry, manager: "StrataRuntimeManager") -> None:
    try:
        from aiohttp import web
        from server import PromptServer
    except Exception:
        return
    prompt_server = getattr(PromptServer, "instance", None)
    if prompt_server is None:
        return
    routes = getattr(prompt_server, "routes", None)
    if routes is None or getattr(prompt_server, _LIVE_ROUTES_MARKER, False):
        return

    @routes.get("/soya/local_llm/generation/active")
    async def soya_local_llm_active(request):
        client_id = request.query.get("client_id")
        return web.json_response({"executions": registry.active_snapshots(client_id)})

    @routes.post("/soya/local_llm/generation/cancel")
    async def soya_local_llm_cancel(request):
        execution_id = None
        prompt_id = None
        try:
            payload = await request.json()
            if isinstance(payload, dict):
                execution_id = payload.get("execution_id")
                prompt_id = payload.get("prompt_id")
        except Exception:
            pass
        cancelled = registry.cancel(execution_id=execution_id, prompt_id=prompt_id)
        return web.json_response({"cancelled": cancelled}, status=200 if cancelled else 404)

    @routes.post("/soya/local_llm/vision/preencode")
    async def soya_local_llm_vision_preencode(request):
        try:
            payload = await request.json()
        except Exception:
            return web.json_response({"ok": False, "error": "invalid JSON body"}, status=400)
        images = payload.get("images") if isinstance(payload, dict) else None
        if not isinstance(images, list) or not images or not all(isinstance(item, str) and item.strip() for item in images):
            return web.json_response(
                {"ok": False, "error": "images must be a non-empty list of strings"},
                status=400,
            )
        result = await asyncio.to_thread(manager.preencode_vision_images, images)
        return web.json_response(result)

    setattr(prompt_server, _LIVE_ROUTES_MARKER, True)


class StrataRuntimeManager:
    """Owns the isolated Strata serve.server subprocess and its resident Qwen4 engine."""

    def __init__(self):
        self._lock = threading.RLock()
        self._generation_lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._log_handle = None
        self._launch_key: StrataLaunchKey | None = None
        self._base_url: str | None = None
        self._model_id: str = "qwen4-35b-a3b"
        self._live = LiveGenerationRegistry()
        self._handoff_registered = False
        self._vision_cpu_only: bool = False
        self._preencode_lock = threading.Lock()
        self._preencoded_hashes: OrderedDict[str, None] = OrderedDict()
        self._preencode_inflight: set[str] = set()
        atexit.register(self._atexit_shutdown)

    @property
    def live(self) -> LiveGenerationRegistry:
        return self._live

    def _atexit_shutdown(self) -> None:
        try:
            self.release(source="atexit", stop_server=True)
        except Exception:
            pass

    def _ensure_handoff_registered(self) -> None:
        if not self._handoff_registered:
            register_local_llm_handoff("strata", self.release)
            _install_live_routes(self._live, self)
            self._handoff_registered = True

    def _http_json(self, method: str, path: str, body: dict[str, Any] | None = None,
                   *, timeout: float = 30.0) -> tuple[int, Any]:
        if not self._base_url:
            raise RuntimeError("Strata runtime is not started.")
        data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        headers = {"Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(self._base_url + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read()
                if not raw:
                    return response.status, None
                return response.status, json.loads(raw.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:800]
            raise RuntimeError(f"Strata API {method} {path} failed (HTTP {exc.code}): {detail}") from None

    def _is_alive(self) -> bool:
        if self._proc is None or self._proc.poll() is not None or not self._base_url:
            return False
        try:
            status, payload = self._http_json("GET", "/v1/models", timeout=2.0)
            return status == 200 and isinstance(payload, dict) and bool(payload.get("data"))
        except Exception:
            return False

    def _stop_server_locked(self) -> None:
        proc = self._proc
        self._proc = None
        self._base_url = None
        self._launch_key = None
        self._vision_cpu_only = False
        self._preencoded_hashes.clear()
        self._preencode_inflight.clear()
        if proc is not None:
            _terminate_process_tree(proc)
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except Exception:
                pass
            self._log_handle = None

    def release(self, *, source: str = "release", stop_server: bool = False) -> str:
        """Stop the resident Strata engine so 100% of GPU VRAM and system RAM are returned."""
        del stop_server
        self._live.cancel_all()
        with self._lock:
            had_server = self._proc is not None and self._proc.poll() is None
            if not had_server:
                self._stop_server_locked()
                return "idle"
            self._stop_server_locked()
            LOGGER.info("[SOYA Strata] Memory handoff (%s): released", source)
            return "released"

    def _ensure_prepared_model_locked(
        self,
        *,
        control_dir: Path,
        model_dir: Path,
        shard1: Path,
    ) -> dict[str, Path]:
        """Prepare Strata trunk40, metadata pack, in-file MTP blk.40, and expert profile once."""
        prepared = model_dir / _PREPARED_SUBDIR
        stamp_path = prepared / "prepared.json"
        trunk = prepared / "trunk40.gguf"
        pack = prepared / "pack"
        mtp_rt = prepared / "mtp-rt-blk40"
        profile = prepared / "expert-profile.bin"

        stat = shard1.stat()
        expected_stamp = {
            "schema_version": _PREPARED_SCHEMA_VERSION,
            "shard1_name": shard1.name,
            "shard1_size": int(stat.st_size),
            "shard1_mtime_ns": int(stat.st_mtime_ns),
        }
        if stamp_path.is_file():
            try:
                existing = json.loads(stamp_path.read_text(encoding="utf-8"))
                if (
                    existing == expected_stamp
                    and trunk.is_file()
                    and (pack / "index.txt").is_file()
                    and (pack / "tokenizer" / "vocab.json").is_file()
                    and profile.is_file()
                ):
                    return {
                        "dir": prepared,
                        "trunk": trunk,
                        "pack": pack,
                        "mtp_rt": mtp_rt if (mtp_rt / "dense.bin").is_file() else Path(""),
                        "profile": profile,
                    }
            except Exception:
                pass

        py_exe = control_dir / "python" / ("python.exe" if os.name == "nt" else "python3")
        if not py_exe.is_file():
            raise RuntimeError(
                f"Strata Python 런타임을 찾을 수 없습니다: {py_exe}. "
                "워크플로우 관리에서 Qwen4 35B-A3B (Strata) 워크플로우를 먼저 설치하세요."
            )

        LOGGER.info("[SOYA Strata] Preparing Qwen4 GGUF pack for Strata (one-time): %s", shard1.name)
        if prepared.exists():
            shutil.rmtree(prepared, ignore_errors=True)
        prepared.mkdir(parents=True, exist_ok=True)
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        env = dict(os.environ)
        env["PYTHONPATH"] = str(control_dir)

        def run_tool(label: str, cmd: list[str], *, required: bool = True) -> bool:
            completed = subprocess.run(
                cmd,
                cwd=str(control_dir),
                env=env,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=900,
                check=False,
                creationflags=flags,
            )
            if completed.returncode != 0:
                tail = (completed.stderr or completed.stdout or "").strip()[-800:]
                if required:
                    raise RuntimeError(f"Strata 모델 변환({label}) 실패 (exit {completed.returncode}): {tail}")
                LOGGER.warning("[SOYA Strata] Optional step %s skipped (exit %s): %s", label, completed.returncode, tail)
                return False
            return True

        run_tool(
            "trunk40",
            [str(py_exe), str(control_dir / "tools" / "qwen4_split_gguf.py"), "--gguf", str(shard1), "--out", str(trunk)],
        )
        run_tool(
            "iq_pack",
            [str(py_exe), str(control_dir / "tools" / "iq_pack.py"), "--gguf", str(trunk), "--out", str(pack), "--compat-bf16"],
        )
        mtp_ok = run_tool(
            "mtp_rt",
            [str(py_exe), str(control_dir / "tools" / "qwen4_mtp_rt.py"), "--gguf", str(shard1), "--out", str(mtp_rt), "--experts", "native"],
            required=False,
        )
        run_tool(
            "expert_profile",
            [
                str(py_exe),
                "-c",
                "import sys; sys.path.insert(0, sys.argv[1]); "
                "from strata_control import qwen4_family; qwen4_family.write_uniform_profile(sys.argv[2])",
                str(control_dir),
                str(profile),
            ],
        )
        _write_json_no_bom(stamp_path, expected_stamp)
        return {
            "dir": prepared,
            "trunk": trunk,
            "pack": pack,
            "mtp_rt": mtp_rt if (mtp_ok and (mtp_rt / "dense.bin").is_file()) else Path(""),
            "profile": profile,
        }

    def _build_run_config_locked(
        self,
        *,
        control_dir: Path,
        engine_dir: Path,
        runtime_work: Path,
        prepared: dict[str, Path],
        shard2: Path,
        mmproj: Path | None,
        context_size: int,
        port: int,
        gpu_device: int,
        vision_device: str = "auto",
        resident_headroom_gib: float = _DEFAULT_RESIDENT_HEADROOM_GIB,
        wddm_shared_reserve_mib: int | None = None,
        force_mmap_experts: bool = False,
    ) -> tuple[Path, bool]:
        """Build the Strata serve.server JSON config using Strata's own fit/WDDM rules."""
        py_exe = control_dir / "python" / ("python.exe" if os.name == "nt" else "python3")
        gpu_name, vram_gib = _detect_gpu_info(gpu_device)
        ram_gib = _detect_total_ram_gib()
        cfg_path = runtime_work / "strata-qwen4-run.json"
        log_path = runtime_work / "logs" / "strata-engine.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)

        params = {
            "control_dir": str(control_dir),
            "engine_dir": str(engine_dir),
            "trunk": str(prepared["trunk"]),
            "shard2": str(shard2),
            "pack": str(prepared["pack"]),
            "profile": str(prepared["profile"]),
            "mtp_rt": str(prepared["mtp_rt"]) if str(prepared["mtp_rt"]) else "",
            "mmproj": str(mmproj) if mmproj is not None and mmproj.is_file() else "",
            "context_size": int(context_size),
            "port": int(port),
            "gpu_device": int(gpu_device),
            "gpu_name": gpu_name,
            "vram_gib": float(vram_gib),
            "ram_gib": float(ram_gib),
            "vision_threads": _vision_threads(),
            "vision_device": _normalize_vision_device(vision_device),
            "resident_headroom_gib": float(resident_headroom_gib),
            "wddm_shared_reserve_mib": int(wddm_shared_reserve_mib) if wddm_shared_reserve_mib is not None else 0,
            "force_mmap_experts": bool(force_mmap_experts),
            "log_path": str(log_path),
            "cfg_path": str(cfg_path),
        }
        helper = "\n".join((
            "import json, os, sys",
            "from pathlib import Path",
            "p = json.loads(sys.argv[1])",
            "sys.path.insert(0, p['control_dir'])",
            "from strata_control import qwen4_family, qwen4_fit",
            "eng = Path(p['engine_dir'])",
            "exe = eng / ('strata.exe' if os.name == 'nt' else 'strata')",
            "vexe = eng / ('strata-vision.exe' if os.name == 'nt' else 'strata-vision')",
            "mmproj = Path(p['mmproj']) if p['mmproj'] else None",
            "vision_enabled = bool(mmproj and mmproj.is_file() and vexe.is_file())",
            "args = qwen4_family.gguf_engine_args(",
            "    Path(p['trunk']), Path(p['shard2']),",
            "    pack=Path(p['pack']), profile=Path(p['profile']),",
            "    vision=mmproj if vision_enabled else None,",
            "    ctx=int(p['context_size']), kv='int8',",
            "    vram_gb=float(p['vram_gib']), ram_gb=float(p['ram_gib']),",
            "    unified=False, backend='cuda',",
            ")",
            "args, _ = qwen4_family.raised_default_vram_reserve(args, float(p['vram_gib']))",
            "if p.get('force_mmap_experts'):",
            "    args = [a for a in args if a != '--resident-experts']",
            "    if '--mmap-experts' not in args:",
            "        args.append('--mmap-experts')",
            "elif float(p['ram_gib']) < 44.0 and '--resident-experts' not in args:",
            "    args.append('--resident-experts')",
            "cfg = {",
            "    'exe': str(exe), 'args': args, 'cwd': p['control_dir'],",
            "    'tokenizer': str(Path(p['pack']) / 'tokenizer'),",
            "    'model_name': 'qwen4-35b-a3b-ud-iq4-xs', 'arch': qwen4_family.ARCH,",
            "    'log': p['log_path'], 'lib_dirs': [str(eng)],",
            "    'port': int(p['port']), 'host': '127.0.0.1', 'gpu': int(p['gpu_device']),",
            "    'drafting': 'off',",
            "    'env': {",
            "        'STRATA_RAM_KEEP_GIB': str(min(4, qwen4_family.ram_keep_gib(float(p['ram_gib'])))),",
            "        'STRATA_RESIDENT_HEADROOM_GIB': f\"{float(p['resident_headroom_gib']):g}\",",
            "        'STRATA_ARENA_RAM_WAIT_S': '2',",
            "    },",
            "    **qwen4_family.effort_keys('off'),",
            "}",
            "if int(p.get('wddm_shared_reserve_mib') or 0) > 0:",
            "    cfg['env']['STRATA_WDDM_SHARED_RESERVE_MIB'] = str(int(p['wddm_shared_reserve_mib']))",
            "if p['mtp_rt']:",
            "    cfg['qwen4_mtp'] = p['mtp_rt']",
            "    cfg['qwen4_mtp_mode'] = 'on'",
            "    cfg['qwen4_mtp_spec'] = qwen4_fit.mtp_spec_k(p['gpu_name'])",
            "if vision_enabled:",
            "    vmode = str(p.get('vision_device') or 'auto').lower()",
            "    use_gpu_vision = True if vmode == 'gpu' else (False if vmode == 'cpu' else float(p['vram_gib']) >= 15.5)",
            "    cfg['vision'] = {",
            "        'exe': str(vexe), 'mmproj': str(mmproj), 'model': p['trunk'],",
            "        'gpu': use_gpu_vision, 'max_tokens': 2048,",
            "        'threads': int(p['vision_threads']),",
            "    }",
            "    if use_gpu_vision:",
            "        cfg['vision']['elastic'] = False",
            "Path(p['cfg_path']).parent.mkdir(parents=True, exist_ok=True)",
            "Path(p['cfg_path']).write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding='utf-8')",
        ))
        completed = subprocess.run(
            [str(py_exe), "-c", helper, json.dumps(params, ensure_ascii=False)],
            cwd=str(control_dir),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()[-800:]
            raise RuntimeError(f"Strata 실행 설정 생성 실패: {detail}")
        vision_cpu_only = False
        try:
            written_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            vision_cfg = written_cfg.get("vision")
            if isinstance(vision_cfg, dict) and not vision_cfg.get("gpu", False):
                vision_cpu_only = True
        except Exception:
            vision_cpu_only = False
        return cfg_path, vision_cpu_only

    def _start_server_locked(
        self,
        *,
        key: StrataLaunchKey,
        control_dir: Path,
        engine_dir: Path,
        cfg_path: Path,
        runtime_work: Path,
        load_timeout: float,
        vision_cpu_only: bool = False,
    ) -> None:
        self._stop_server_locked()
        py_exe = control_dir / "python" / ("python.exe" if os.name == "nt" else "python3")
        server_log = runtime_work / "logs" / "strata-server.log"
        ready_file = runtime_work / "ready.json"
        server_log.parent.mkdir(parents=True, exist_ok=True)
        try:
            ready_file.unlink()
        except FileNotFoundError:
            pass

        launcher = Path(__file__).resolve().with_name("soya_strata_server_launcher.py")
        entry_args = [str(launcher)] if launcher.is_file() else ["-m", "serve.server"]
        cmd = [
            str(py_exe),
            *entry_args,
            "--engine",
            "strata",
            "--config",
            str(cfg_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(key.port),
            "--no-api-key",
            "--ready-file",
            str(ready_file),
        ]
        env = dict(os.environ)
        env["PYTHONPATH"] = str(control_dir)
        env["PYTHONUNBUFFERED"] = "1"
        creationflags = 0
        if os.name == "nt":
            creationflags = (
                getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                | getattr(subprocess, "CREATE_NO_WINDOW", 0)
            )
        log_start_offset = server_log.stat().st_size if server_log.is_file() else 0
        self._log_handle = server_log.open("ab")
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(control_dir),
            stdin=subprocess.DEVNULL,
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=creationflags,
        )
        self._base_url = f"http://127.0.0.1:{key.port}"
        self._launch_key = key
        self._vision_cpu_only = bool(vision_cpu_only)

        deadline = time.monotonic() + float(load_timeout)
        while time.monotonic() < deadline:
            if _comfy_interrupted():
                self._stop_server_locked()
                raise RuntimeError("Strata 모델 로드가 취소되었습니다.")
            if self._proc.poll() is not None:
                code = self._proc.returncode
                self._stop_server_locked()
                tail = ""
                try:
                    raw_bytes = server_log.read_bytes()
                    attempt_bytes = raw_bytes[log_start_offset:] if len(raw_bytes) >= log_start_offset else raw_bytes
                    tail = _format_startup_error_tail(attempt_bytes.decode("utf-8", errors="replace"))
                except Exception:
                    pass
                detail_suffix = f": {tail}" if tail else "."
                raise RuntimeError(f"Strata 서버가 시작 중 종료되었습니다 (exit {code}){detail_suffix}")
            if ready_file.is_file():
                try:
                    info = json.loads(ready_file.read_text(encoding="utf-8"))
                    state = str(info.get("state") or "").lower()
                    if state in ("error", "failed"):
                        detail = info.get("error") or info.get("message") or str(info)
                        self._stop_server_locked()
                        raise RuntimeError(f"Strata 모델 로드 실패: {detail}")
                except RuntimeError:
                    raise
                except Exception:
                    pass
            if self._is_alive():
                try:
                    _, payload = self._http_json("GET", "/v1/models", timeout=5.0)
                    models = payload.get("data") if isinstance(payload, dict) else None
                    if isinstance(models, list) and models and isinstance(models[0], dict) and models[0].get("id"):
                        self._model_id = str(models[0]["id"])
                except Exception:
                    pass
                LOGGER.info("[SOYA Strata] Server ready on %s (model=%s)", self._base_url, self._model_id)
                return
            time.sleep(0.5)

        self._stop_server_locked()
        raise RuntimeError(f"Strata 서버 준비 대기 시간이 초과되었습니다 ({int(load_timeout)}초).")

    def ensure_ready(
        self,
        *,
        runtime_dir: str,
        port: int,
        model_subdir: str,
        shard1_filename: str,
        shard2_filename: str,
        mmproj_filename: str,
        context_size: int,
        gpu_device: int,
        vision_device: str = "auto",
        load_timeout: float = 420.0,
    ) -> tuple[str, str, int]:
        """Ensure ComfyUI/other LLMs are released, Strata is running, and Qwen4 is loaded."""
        normalized_vision_device = _normalize_vision_device(vision_device)
        self._ensure_handoff_registered()
        runtime_root = _resolve_under_comfy(runtime_dir)
        control_dir = runtime_root / "control"
        engine_dir = runtime_root / "engine"
        strata_exe = engine_dir / ("strata.exe" if os.name == "nt" else "strata")
        if not strata_exe.is_file() or not (control_dir / "serve" / "server.py").is_file():
            raise RuntimeError(
                f"Strata 런타임을 찾을 수 없습니다: {runtime_root}. "
                "워크플로우 관리에서 Qwen4 35B-A3B (Strata) 워크플로우를 먼저 설치하세요."
            )

        model_dir = (_comfy_root() / "models" / "LLM" / "gguf" / model_subdir).resolve()
        shard1 = model_dir / shard1_filename
        shard2 = model_dir / shard2_filename
        mmproj = (model_dir / mmproj_filename) if mmproj_filename else None
        if not shard1.is_file():
            raise RuntimeError(
                f"Qwen4 모델 샤드 1 파일이 없습니다: {shard1}. "
                "워크플로우 관리에서 Qwen4 35B-A3B (Strata) 워크플로우를 먼저 설치하세요."
            )
        if not shard2.is_file():
            raise RuntimeError(
                f"Qwen4 모델 샤드 2(PLE) 파일이 없습니다: {shard2}. "
                "워크플로우 관리에서 Qwen4 35B-A3B (Strata) 워크플로우를 먼저 설치하세요."
            )

        key = StrataLaunchKey(
            runtime_dir=str(runtime_root),
            port=int(port),
            model_dir=str(model_dir),
            shard1_filename=shard1_filename,
            shard2_filename=shard2_filename,
            mmproj_filename=mmproj_filename,
            context_size=int(context_size),
            gpu_device=int(gpu_device),
            vision_device=normalized_vision_device,
        )
        with self._lock:
            warm_url = self._base_url if (self._is_alive() and self._launch_key == key) else None
            warm_model = self._model_id
        if warm_url is not None:
            has_comfy_models = False
            try:
                import comfy.model_management as mm
                has_comfy_models = bool(getattr(mm, "current_loaded_models", ()))
            except Exception:
                pass
            if not has_comfy_models:
                try:
                    from . import soya_workshop_vram
                    has_comfy_models = soya_workshop_vram.live_state_count() > 0
                except Exception:
                    pass
            if has_comfy_models:
                prepare_for_local_llm("strata")
            return warm_url, warm_model, int(context_size)

        # Free other local LLMs (e.g. llama-server) and ComfyUI GPU/RAM models before cold start.
        prepare_for_local_llm("strata")

        with self._lock:
            if self._is_alive() and self._launch_key == key:
                assert self._base_url is not None
                return self._base_url, self._model_id, int(context_size)

            prepared = self._ensure_prepared_model_locked(
                control_dir=control_dir,
                model_dir=model_dir,
                shard1=shard1,
            )
            runtime_work = _comfy_root() / "strata" / "runtime"
            overall_deadline = time.monotonic() + float(load_timeout)
            launch_plans = (
                ("default", _DEFAULT_RESIDENT_HEADROOM_GIB, None, False),
                ("conservative_pinned", _PINNED_RETRY_HEADROOM_GIB, _PINNED_RETRY_WDDM_RESERVE_MIB if os.name == "nt" else None, False),
                ("mmap_fallback", _PINNED_RETRY_HEADROOM_GIB, _PINNED_RETRY_WDDM_RESERVE_MIB if os.name == "nt" else None, True),
            )
            last_error: RuntimeError | None = None
            for index, (plan_name, headroom_gib, wddm_reserve_mib, force_mmap) in enumerate(launch_plans):
                remaining = overall_deadline - time.monotonic()
                if index > 0 and remaining < 15.0:
                    assert last_error is not None
                    raise last_error
                cfg_path, vision_cpu_only = self._build_run_config_locked(
                    control_dir=control_dir,
                    engine_dir=engine_dir,
                    runtime_work=runtime_work,
                    prepared=prepared,
                    shard2=shard2,
                    mmproj=mmproj,
                    context_size=int(context_size),
                    port=int(port),
                    gpu_device=int(gpu_device),
                    vision_device=normalized_vision_device,
                    resident_headroom_gib=headroom_gib,
                    wddm_shared_reserve_mib=wddm_reserve_mib,
                    force_mmap_experts=force_mmap,
                )
                try:
                    self._start_server_locked(
                        key=key,
                        control_dir=control_dir,
                        engine_dir=engine_dir,
                        cfg_path=cfg_path,
                        runtime_work=runtime_work,
                        load_timeout=max(10.0, remaining),
                        vision_cpu_only=vision_cpu_only,
                    )
                    break
                except RuntimeError as exc:
                    last_error = exc
                    if (
                        index + 1 < len(launch_plans)
                        and _is_pinned_memory_exhausted_error(str(exc))
                        and not _comfy_interrupted()
                    ):
                        next_plan = launch_plans[index + 1][0]
                        LOGGER.warning(
                            "[SOYA Strata] Startup plan %s hit pinned-memory exhaustion; retrying with %s",
                            plan_name,
                            next_plan,
                        )
                        continue
                    raise
            assert self._base_url is not None
            return self._base_url, self._model_id, int(context_size)

    def status_snapshot(self) -> dict[str, Any]:
        """Return live memory, queue, and Strata readiness status for handoff coordination."""
        comfy_loaded = 0
        try:
            import comfy.model_management as mm
            comfy_loaded = len(getattr(mm, "current_loaded_models", ()))
        except Exception:
            pass
        workshop_states = 0
        workshop_busy = False
        try:
            from . import soya_workshop_vram
            workshop_states, workshop_busy = soya_workshop_vram.live_state_count_nowait()
        except Exception:
            pass
        free_flags_pending = False
        queue_running = 0
        queue_pending = 0
        try:
            from server import PromptServer
            prompt_server = getattr(PromptServer, "instance", None)
            prompt_queue = getattr(prompt_server, "prompt_queue", None) if prompt_server is not None else None
            if prompt_queue is not None:
                free_flags_pending = bool(prompt_queue.get_flags(reset=False)) or getattr(
                    prompt_queue, "_soya_free_running", False
                )
                running, pending = prompt_queue.get_current_queue_volatile()
                queue_running = len(running)
                queue_pending = len(pending)
        except Exception:
            pass
        return {
            "strata_alive": self._is_alive(),
            "strata_vision_cpu_only": bool(self._vision_cpu_only),
            "comfy_loaded_models": comfy_loaded,
            "workshop_vram_live_states": workshop_states,
            "workshop_vram_busy": workshop_busy,
            "free_flags_pending": free_flags_pending,
            "queue_running": queue_running,
            "queue_pending": queue_pending,
            "available_ram_mib": _detect_available_ram_mib(),
        }

    def preencode_vision_images(self, image_urls: list[str]) -> dict[str, Any]:
        """Speculatively warm Strata's CPU Vision cache with 1-ahead image data URLs."""
        if (
            not isinstance(image_urls, list)
            or not image_urls
            or not all(isinstance(item, str) and item.strip() for item in image_urls)
        ):
            return {"ok": False, "skipped": "invalid_images"}
        with self._lock:
            base_url = self._base_url
            alive = self._proc is not None and self._proc.poll() is None and bool(base_url)
            cpu_only = self._vision_cpu_only
        if not alive or not cpu_only or not base_url:
            return {"ok": False, "skipped": "not_ready_or_gpu"}

        capped = list(image_urls[:10])
        if not self._preencode_lock.acquire(blocking=False):
            return {"ok": True, "skipped": "busy"}
        to_encode: list[str] = []
        selected_digests: list[str] = []
        try:
            with self._lock:
                for url in capped:
                    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:32]
                    if digest in self._preencoded_hashes or digest in self._preencode_inflight:
                        continue
                    if digest in selected_digests:
                        continue
                    selected_digests.append(digest)
                    to_encode.append(url)
                if not to_encode:
                    return {"ok": True, "skipped": "already_preencoded"}
                self._preencode_inflight.update(selected_digests)

            started = time.monotonic()
            data = json.dumps({"images": to_encode}, ensure_ascii=False).encode("utf-8")
            request = urllib.request.Request(
                base_url + "/soya/vision/preencode",
                data=data,
                method="POST",
                headers={"Content-Type": "application/json", "Accept": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=120.0) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if isinstance(payload, dict) and payload.get("ok"):
                with self._lock:
                    for digest in selected_digests:
                        self._preencoded_hashes[digest] = None
                        self._preencoded_hashes.move_to_end(digest)
                    while len(self._preencoded_hashes) > 64:
                        self._preencoded_hashes.popitem(last=False)
                encoded = int(payload.get("encoded") or 0)
                cached = int(payload.get("cached") or 0)
                if encoded > 0:
                    LOGGER.info(
                        "[SOYA Strata] Vision pre-encoded %d image(s) in %.2fs (cached=%d)",
                        encoded,
                        time.monotonic() - started,
                        cached,
                    )
            return payload if isinstance(payload, dict) else {"ok": False, "skipped": "bad_response"}
        except Exception as exc:
            LOGGER.debug("[SOYA Strata] Vision pre-encode skipped: %s", exc)
            return {"ok": False, "error": str(exc)}
        finally:
            with self._lock:
                self._preencode_inflight.difference_update(selected_digests)
            self._preencode_lock.release()

    def _preencode_next_queued_prompt(self) -> None:
        """Peek at ComfyUI's pending queue and pre-encode the next Strata vision prompt."""
        try:
            from server import PromptServer
            from .soya_strata_vision import decode_local_llm_request

            prompt_server = getattr(PromptServer, "instance", None)
            prompt_queue = getattr(prompt_server, "prompt_queue", None) if prompt_server is not None else None
            if prompt_queue is None:
                return
            _, pending = prompt_queue.get_current_queue_volatile()
            for entry in sorted(pending, key=lambda item: item[0]):
                graph = entry[2] if len(entry) > 2 and isinstance(entry[2], dict) else None
                if not graph:
                    continue
                for node in graph.values():
                    if not isinstance(node, dict) or node.get("class_type") != "SoyaStrataVision_mdsoya":
                        continue
                    inputs = node.get("inputs") or {}
                    if inputs.get("preload_only"):
                        continue
                    prompt_json = inputs.get("prompt_json")
                    if not isinstance(prompt_json, str) or not prompt_json.strip():
                        continue
                    images, _prompt, _history = decode_local_llm_request(prompt_json)
                    if not images:
                        continue
                    urls = [f"data:{media_type};base64,{encoded}" for media_type, encoded in images]
                    self.preencode_vision_images(urls)
                    return
        except Exception as exc:
            LOGGER.debug("[SOYA Strata] Queued vision peek failed: %s", exc)

    def count_tokens(self, *, base_url: str, model_id: str, prompt: str,
                     images: list[tuple[str, str]]) -> int:
        """Count text tokens via Strata's tokenizer endpoint and add Qwen4-VL image patch tokens."""
        body = {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
        }
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            base_url + "/v1/messages/count_tokens",
            data=data,
            method="POST",
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=60.0) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"Strata 토큰 계산 실패 (HTTP {exc.code}): {detail}") from None
        count = payload.get("input_tokens")
        if not isinstance(count, int) or isinstance(count, bool):
            raise RuntimeError("Strata 입력 토큰 수를 확인하지 못했습니다.")
        image_tokens = sum(_estimate_qwen_image_tokens(encoded) for _, encoded in images)
        return count + image_tokens

    def stream_chat_completion(
        self,
        *,
        base_url: str,
        model_id: str,
        prompt: str,
        images: list[tuple[str, str]],
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        presence_penalty: float,
        seed: int,
        reasoning_effort: str = "off",
        node_id: str = "4",
        extra_pnginfo: Any = None,
        request_timeout: float = 600.0,
    ) -> tuple[str, str, dict[str, Any], str]:
        prompt_id, client_id = _prompt_context(extra_pnginfo)
        session = self._live.start(prompt_id=prompt_id, node_id=node_id, client_id=client_id)
        try:
            content: Any
            if images:
                parts: list[dict[str, Any]] = [
                    {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{encoded}"}}
                    for media_type, encoded in images
                ]
                parts.append({"type": "text", "text": prompt})
                content = parts
            else:
                content = prompt

            effort = str(reasoning_effort or "off").strip().lower()
            if effort not in ("off", "low", "high", "xhigh"):
                effort = "off"

            payload: dict[str, Any] = {
                "model": model_id,
                "messages": [{"role": "user", "content": content}],
                "max_tokens": int(max_tokens),
                "temperature": float(temperature),
                "top_p": float(top_p),
                "top_k": int(top_k),
                "presence_penalty": float(presence_penalty),
                "seed": int(seed),
                "stream": True,
                "stream_options": {"include_usage": True},
                "reasoning_effort": effort,
            }

            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            request = urllib.request.Request(
                base_url + "/v1/chat/completions",
                data=data,
                method="POST",
                headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            )

            reasoning_chunks: list[str] = []
            response_chunks: list[str] = []
            usage: dict[str, Any] = {}
            finish_reason = ""
            response_obj = None

            def abort_stream() -> None:
                if response_obj is not None:
                    try:
                        response_obj.close()
                    except Exception:
                        pass

            with self._generation_lock:
                try:
                    response_obj = urllib.request.urlopen(request, timeout=request_timeout)
                except urllib.error.HTTPError as exc:
                    detail = exc.read().decode("utf-8", errors="replace")[:800]
                    raise RuntimeError(f"Strata 생성 요청 실패 (HTTP {exc.code}): {detail}") from None
                session.set_cancel_callback(abort_stream)
                preencode_dispatched = False
                try:
                    while True:
                        if session.cancelled.is_set() or _comfy_interrupted():
                            abort_stream()
                            session.emit(phase="cancelled", terminal=True, force=True)
                            raise RuntimeError("Strata 생성이 취소되었습니다.")
                        raw_line = response_obj.readline()
                        if not raw_line:
                            break
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line or line.startswith(":"):
                            continue
                        if not line.startswith("data:"):
                            continue
                        body_text = line[5:].strip()
                        if body_text == "[DONE]":
                            break
                        try:
                            frame = json.loads(body_text)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(frame, dict) and isinstance(frame.get("error"), dict):
                            err_msg = frame["error"].get("message") or json.dumps(frame["error"], ensure_ascii=False)
                            raise RuntimeError(f"Strata 스트리밍 오류: {err_msg}")
                        if isinstance(frame.get("usage"), dict):
                            usage = dict(frame["usage"])
                        choices = frame.get("choices") or []
                        if choices and isinstance(choices[0], dict):
                            choice = choices[0]
                            if choice.get("finish_reason"):
                                finish_reason = str(choice["finish_reason"])
                            delta = choice.get("delta") or {}
                            if isinstance(delta, dict):
                                r_text = delta.get("reasoning_content") or delta.get("reasoning") or ""
                                c_text = delta.get("content") or ""
                                if r_text:
                                    reasoning_chunks.append(r_text)
                                    session.emit(phase="reasoning", thinking_delta=r_text, usage=usage or None)
                                if c_text:
                                    response_chunks.append(c_text)
                                    session.emit(phase="generating", response_delta=c_text, usage=usage or None)
                                if (r_text or c_text) and not preencode_dispatched and self._vision_cpu_only:
                                    preencode_dispatched = True
                                    threading.Thread(
                                        target=self._preencode_next_queued_prompt,
                                        daemon=True,
                                    ).start()
                finally:
                    try:
                        response_obj.close()
                    except Exception:
                        pass

            full_thinking = "".join(reasoning_chunks)
            full_response = "".join(response_chunks)
            session.emit(
                phase="complete",
                usage=usage or None,
                finish_reason=finish_reason or "stop",
                terminal=True,
                force=True,
            )
            return full_response, full_thinking, usage, finish_reason or "stop"
        except Exception:
            if not session.terminal:
                session.emit(phase="failed", terminal=True, force=True)
            raise
        finally:
            self._live.finish(session)


def _comfy_interrupted() -> bool:
    try:
        import comfy.model_management as mm
        return bool(mm.processing_interrupted())
    except Exception:
        return False


_MANAGER: StrataRuntimeManager | None = None
_MANAGER_LOCK = threading.Lock()


def get_strata_manager() -> StrataRuntimeManager:
    global _MANAGER
    with _MANAGER_LOCK:
        if _MANAGER is None:
            _MANAGER = StrataRuntimeManager()
        return _MANAGER
