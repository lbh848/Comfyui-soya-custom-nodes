"""Managed local Magnitude inference runtime with unified VRAM/RAM handoff."""

from __future__ import annotations

import atexit
import base64
from dataclasses import dataclass
import io
import json
import logging
import os
from pathlib import Path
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
_TERMINAL_INSTANCE_TAGS = frozenset({"Stopped", "Failed", "Released"})


@dataclass(frozen=True)
class MagnitudeLaunchKey:
    binary_path: str
    port: int
    model_dir: str
    gpu_device: int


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
    # Trim any leading UTF-8 continuation bytes so decoding stays aligned.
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
        LOGGER.debug("[SOYA Magnitude] Live WS emit failed: %s", exc)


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


def _install_live_routes(registry: LiveGenerationRegistry) -> None:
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

    setattr(prompt_server, _LIVE_ROUTES_MARKER, True)


class MagnitudeRuntimeManager:
    """Owns the isolated Magnitude ICN subprocess and its resident model worker."""

    def __init__(self):
        self._lock = threading.RLock()
        self._generation_lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._log_handle = None
        self._launch_key: MagnitudeLaunchKey | None = None
        self._base_url: str | None = None
        self._model_id: str | None = None
        self._instance_id: str | None = None
        self._model_config_applied: tuple[str, str, int | None] | None = None
        self._effective_context_size: int | None = None
        self._context_rung_cache: dict[tuple[str, int], int | None] = {}
        self._applied_request_key: tuple[str, str, int] | None = None
        self._live = LiveGenerationRegistry()
        self._handoff_registered = False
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
            register_local_llm_handoff("magnitude", self.release)
            _install_live_routes(self._live)
            self._handoff_registered = True

    def _http_json(self, method: str, path: str, body: dict[str, Any] | None = None,
                   *, timeout: float = 30.0) -> tuple[int, Any]:
        if not self._base_url:
            raise RuntimeError("Magnitude runtime is not started.")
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
            raise RuntimeError(f"Magnitude API {method} {path} failed (HTTP {exc.code}): {detail}") from None

    def _is_alive(self) -> bool:
        if self._proc is None or self._proc.poll() is not None or not self._base_url:
            return False
        try:
            status, payload = self._http_json("GET", "/health", timeout=2.0)
            return status == 200 and isinstance(payload, dict) and payload.get("ready") is True
        except Exception:
            return False

    def _ensure_installation_json(self, binary: Path) -> Path:
        # Layout: <root>/bin/magnitude-inference.exe + <root>/installation.json
        install_root = binary.parent.parent
        declaration = install_root / "installation.json"
        if declaration.is_file() and declaration.stat().st_size > 0:
            return declaration
        completed = subprocess.run(
            [str(binary), "version", "--json"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"Magnitude binary check failed ({completed.returncode}): {(completed.stderr or completed.stdout)[:400]}"
            )
        info = json.loads(completed.stdout)
        native_build = str(info.get("native_build") or "").strip()
        if not native_build:
            raise RuntimeError("Magnitude binary did not report native_build.")
        _write_json_no_bom(declaration, {"schemaVersion": 1, "nativeBuild": native_build})
        return declaration

    def _stop_server_locked(self) -> None:
        proc = self._proc
        self._proc = None
        self._base_url = None
        self._launch_key = None
        self._model_id = None
        self._instance_id = None
        self._model_config_applied = None
        self._effective_context_size = None
        self._context_rung_cache.clear()
        self._applied_request_key = None
        if proc is not None:
            try:
                if proc.poll() is None:
                    if proc.stdin is not None:
                        try:
                            proc.stdin.write(b'{"type":"shutdown"}\n')
                            proc.stdin.flush()
                            proc.stdin.close()
                        except Exception:
                            pass
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.terminate()
                        try:
                            proc.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait(timeout=3)
            except Exception as exc:
                LOGGER.warning("[SOYA Magnitude] Error stopping server process: %s", exc)
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except Exception:
                pass
            self._log_handle = None

    def _stop_all_instances_locked(self) -> tuple[bool, int]:
        if not self._is_alive():
            self._instance_id = None
            return True, 0
        try:
            _, snapshot = self._http_json("GET", "/api/v1/instances", timeout=5.0)
        except Exception as exc:
            LOGGER.warning("[SOYA Magnitude] Could not list active instances: %s", exc)
            return False, 0
        instances = snapshot.get("instances", []) if isinstance(snapshot, dict) else []
        stopped = 0
        all_ok = True
        for inst in instances:
            if not isinstance(inst, dict):
                continue
            inst_id = inst.get("id")
            lifecycle = inst.get("lifecycle")
            tag = lifecycle.get("_tag") if isinstance(lifecycle, dict) else str(lifecycle or "")
            if not inst_id or tag in _TERMINAL_INSTANCE_TAGS:
                continue
            try:
                self._http_json("POST", f"/api/v1/instances/{inst_id}/stop", timeout=30.0)
                stopped += 1
            except Exception as exc:
                LOGGER.warning("[SOYA Magnitude] Failed to stop instance %s: %s", inst_id, exc)
                all_ok = False
        self._instance_id = None
        return all_ok, stopped

    def release(self, *, source: str = "manual", stop_server: bool = False) -> str:
        """Release all VRAM and RAM held by Magnitude's worker (and optionally stop server)."""
        self._live.cancel_all()
        with self._lock:
            if self._proc is None:
                return "idle"
            if stop_server:
                self._stop_all_instances_locked()
                self._stop_server_locked()
                LOGGER.info("[SOYA Magnitude] Server stopped and memory released (%s)", source)
                return "stopped"
            ok, stopped = self._stop_all_instances_locked()
            if not ok:
                self._stop_server_locked()
                LOGGER.warning("[SOYA Magnitude] Instance stop failed (%s); terminated server to free VRAM/RAM", source)
                return "killed"
            if stopped:
                LOGGER.info("[SOYA Magnitude] Stopped %d worker instance(s) (%s)", stopped, source)
                return "released"
            return "idle"

    def _drain_stdout(self, pipe) -> None:
        try:
            for _ in pipe:
                pass
        except Exception:
            pass

    def _start_server_locked(self, key: MagnitudeLaunchKey) -> None:
        self._stop_server_locked()
        binary = Path(key.binary_path)
        if not binary.is_file():
            raise RuntimeError(
                f"Magnitude 런타임 파일을 찾을 수 없습니다: {binary}. "
                "워크플로우 관리에서 Qwen4 35B-A3B 워크플로우를 설치하세요."
            )
        declaration = self._ensure_installation_json(binary)
        runtime_root = _comfy_root() / "magnitude" / "runtime"
        model_store = runtime_root / "model_store"
        cache_root = runtime_root / "cache"
        config_dir = runtime_root / "config"
        log_dir = runtime_root / "logs"
        for directory in (model_store, cache_root, config_dir, log_dir):
            directory.mkdir(parents=True, exist_ok=True)

        local_cfg = config_dir / "local_models.json"
        _write_json_no_bom(local_cfg, {
            "roots": [{"kind": "Folder", "path": key.model_dir, "enabled": True}],
            "added": [],
            "hidden": [],
            "drafters": [],
            "contexts": [],
        })

        log_path = log_dir / "magnitude-inference.log"
        log_handle = open(log_path, "ab")
        cmd = [
            str(binary),
            "serve",
            "--bind", f"127.0.0.1:{key.port}",
            "--instance-id", "soya-magnitude",
            "--exit-on-stdin-eof",
            "--installation", str(declaration),
            "--model-store", str(model_store),
            "--cache-root", str(cache_root),
            "--local-models-config", str(local_cfg),
        ]
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log_handle,
                creationflags=creationflags,
            )
        except Exception:
            log_handle.close()
            raise

        self._proc = proc
        self._log_handle = log_handle
        self._launch_key = key
        self._base_url = f"http://127.0.0.1:{key.port}"

        deadline = time.monotonic() + 45.0
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                self._stop_server_locked()
                tail = ""
                try:
                    tail = log_path.read_text(encoding="utf-8", errors="replace")[-800:]
                except Exception:
                    pass
                raise RuntimeError(f"Magnitude 서버가 시작 중 종료되었습니다. 로그: {tail}")
            line = proc.stdout.readline() if proc.stdout is not None else b""
            if not line:
                time.sleep(0.05)
                continue
            decoded = line.decode("utf-8", errors="replace").strip()
            if decoded.startswith("MAGNITUDE_ICN_READY "):
                ready = True
                break
        if not ready:
            self._stop_server_locked()
            raise RuntimeError("Magnitude 서버 시작 대기 시간이 초과되었습니다.")

        if proc.stdout is not None:
            threading.Thread(target=self._drain_stdout, args=(proc.stdout,), daemon=True).start()

        # Select explicit GPU if gpu_device > 0 (0 uses automatic CUDA selection).
        if key.gpu_device > 0:
            self._configure_gpu_device_locked(key.gpu_device)

    def _configure_gpu_device_locked(self, gpu_device: int) -> None:
        _, hw = self._http_json("GET", "/api/v1/hardware", timeout=10.0)
        cuda_ids: list[str] = []
        vulkan_ids: list[str] = []
        for phys in (hw.get("physical_devices", []) if isinstance(hw, dict) else []):
            if phys.get("kind") != "gpu":
                continue
            for executor in phys.get("executors", []):
                eid = executor.get("id")
                backend = executor.get("backend")
                if not isinstance(eid, str):
                    continue
                if backend == "cuda":
                    cuda_ids.append(eid)
                elif backend == "vulkan":
                    vulkan_ids.append(eid)
        candidates = cuda_ids or vulkan_ids
        if 0 <= gpu_device < len(candidates):
            self._http_json(
                "PUT",
                "/api/v1/hardware/devices",
                {"mode": "custom", "deviceIds": [candidates[gpu_device]]},
                timeout=10.0,
            )

    def _select_context_rung_locked(self, model_id: str, requested_tokens: int) -> int | None:
        cache_key = (model_id, int(requested_tokens))
        if cache_key in self._context_rung_cache:
            return self._context_rung_cache[cache_key]
        try:
            _, payload = self._http_json(
                "POST",
                "/api/v1/candidates/contexts",
                {"_tag": "Model", "modelId": model_id},
                timeout=30.0,
            )
        except Exception as exc:
            LOGGER.warning("[SOYA Magnitude] Context rung query failed (%s); falling back to requested %d", exc, requested_tokens)
            return None
        rungs = payload.get("rungs", []) if isinstance(payload, dict) else []
        fitting = sorted(
            int(item["tokens"])
            for item in rungs
            if isinstance(item, dict) and item.get("fits") is True
            and isinstance(item.get("tokens"), int) and item["tokens"] > 0
        )
        all_rungs = sorted(
            int(item["tokens"])
            for item in rungs
            if isinstance(item, dict) and isinstance(item.get("tokens"), int) and item["tokens"] > 0
        )
        pool = fitting or all_rungs
        if not pool:
            return None
        chosen = pool[-1]
        for tokens in pool:
            if tokens >= requested_tokens:
                chosen = tokens
                break
        self._context_rung_cache[cache_key] = chosen
        return chosen

    def _discover_model_locked(self, model_dir: Path, target_hint: str, drafter_filename: str,
                               context_size: int) -> tuple[str, int]:
        _, payload = self._http_json("POST", "/api/v1/local-models/refresh", timeout=30.0)
        models = payload.get("models", []) if isinstance(payload, dict) else []
        chosen = None
        hint_lower = target_hint.casefold()
        for entry in models:
            if not isinstance(entry, dict):
                continue
            model_id = entry.get("modelId")
            if not isinstance(model_id, str) or not model_id:
                continue
            files = entry.get("files") or []
            file_blob = " ".join(str(f.get("path") or "") for f in files if isinstance(f, dict)).casefold()
            if hint_lower and (hint_lower in file_blob or hint_lower in model_id.casefold()):
                chosen = entry
                break
            if any(marker in file_blob for marker in ("dflash", "mmproj")):
                continue
            if chosen is None:
                chosen = entry
        if chosen is None:
            unsupported = payload.get("unsupported", []) if isinstance(payload, dict) else []
            detail = f" (미지원 항목: {unsupported[:2]})" if unsupported else ""
            raise RuntimeError(
                f"Magnitude가 모델 폴더({model_dir})에서 Qwen4 모델을 찾지 못했습니다.{detail} "
                "워크플로우 관리에서 Qwen4 35B-A3B 필수 모델을 먼저 설치하세요."
            )
        model_id = str(chosen["modelId"])
        drafter_path = (model_dir / drafter_filename).resolve() if drafter_filename else None
        drafter_str = str(drafter_path) if drafter_path is not None and drafter_path.is_file() else ""
        chosen_rung = self._select_context_rung_locked(model_id, int(context_size))
        config_key = (model_id, drafter_str, chosen_rung)
        if self._model_config_applied != config_key:
            # Changing context or drafter requires reloading any resident worker instance.
            self._stop_all_instances_locked()
            drafters_cfg = []
            if drafter_str:
                drafters_cfg.append({
                    "modelId": model_id,
                    "drafter": {
                        "_tag": "Reference",
                        "reference": {"_tag": "Local", "path": drafter_str},
                    },
                })
            context_choice: dict[str, Any] = (
                {"_tag": "Fixed", "tokens": chosen_rung}
                if chosen_rung is not None
                else {"_tag": "Auto"}
            )
            self._http_json(
                "PUT",
                "/api/v1/local-models/configuration",
                {
                    "roots": [{"kind": "Folder", "path": str(model_dir), "enabled": True}],
                    "added": [],
                    "hidden": [],
                    "drafters": drafters_cfg,
                    "contexts": [{"modelId": model_id, "context": context_choice}],
                },
                timeout=30.0,
            )
            self._model_config_applied = config_key
            self._effective_context_size = chosen_rung
        self._model_id = model_id
        self._applied_request_key = (str(model_dir), drafter_str, int(context_size))
        effective_context = min(int(context_size), chosen_rung) if chosen_rung is not None else int(context_size)
        return model_id, effective_context

    def ensure_ready(
        self,
        *,
        binary_path: str,
        port: int,
        model_subdir: str,
        target_filename: str,
        drafter_filename: str,
        context_size: int,
        gpu_device: int,
        load_timeout: float = 600.0,
    ) -> tuple[str, str, int]:
        """Ensure ComfyUI/other LLMs are released, Magnitude is running, and the model is loaded."""
        self._ensure_handoff_registered()
        binary = _resolve_under_comfy(binary_path)
        model_dir = (_comfy_root() / "models" / "LLM" / "gguf" / model_subdir).resolve()
        if not model_dir.is_dir():
            raise RuntimeError(
                f"Qwen4 모델 폴더가 없습니다: {model_dir}. "
                "워크플로우 관리에서 Qwen4 35B-A3B 워크플로우를 먼저 설치하세요."
            )
        target_file = model_dir / target_filename
        if target_filename and not target_file.is_file():
            raise RuntimeError(
                f"Qwen4 모델 파일이 없습니다: {target_file}. "
                "워크플로우 관리에서 Qwen4 35B-A3B 워크플로우를 먼저 설치하세요."
            )

        # Free other local LLMs (e.g. llama-server) and ComfyUI GPU/RAM models before allocating.
        prepare_for_local_llm("magnitude")

        drafter_path = (model_dir / drafter_filename).resolve() if drafter_filename else None
        drafter_str = str(drafter_path) if drafter_path is not None and drafter_path.is_file() else ""
        request_key = (str(model_dir), drafter_str, int(context_size))

        key = MagnitudeLaunchKey(
            binary_path=str(binary),
            port=int(port),
            model_dir=str(model_dir),
            gpu_device=int(gpu_device),
        )
        with self._lock:
            if not self._is_alive() or self._launch_key != key:
                self._start_server_locked(key)
            if self._model_id and self._applied_request_key == request_key:
                model_id = self._model_id
                chosen_rung = self._effective_context_size
                effective_context = min(int(context_size), chosen_rung) if chosen_rung is not None else int(context_size)
            else:
                model_id, effective_context = self._discover_model_locked(
                    model_dir, target_filename, drafter_filename, int(context_size)
                )
            _, instance = self._http_json(
                "POST",
                "/api/v1/instances",
                {"modelId": model_id},
                timeout=load_timeout,
            )
            if not isinstance(instance, dict) or not instance.get("id"):
                raise RuntimeError(f"Magnitude 모델 로드 응답이 올바르지 않습니다: {instance}")
            lifecycle = instance.get("lifecycle")
            if isinstance(lifecycle, dict) and lifecycle.get("_tag") == "Failed":
                raise RuntimeError(f"Magnitude 모델 로드 실패: {lifecycle}")
            self._instance_id = str(instance["id"])
            assert self._base_url is not None
            return self._base_url, model_id, effective_context

    def count_tokens(self, *, base_url: str, model_id: str, prompt: str,
                     images: list[tuple[str, str]]) -> int:
        # Magnitude's /anthropic/v1/messages/count_tokens rejects image blocks
        # ("model does not support this media") even when /v1/chat/completions
        # has the mmproj vision projector loaded. Count text with the exact
        # tokenizer endpoint and add Qwen4-VL's visual patch token count.
        body = {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
        }
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            base_url + "/anthropic/v1/messages/count_tokens",
            data=data,
            method="POST",
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=60.0) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"Magnitude 토큰 계산 실패 (HTTP {exc.code}): {detail}") from None
        count = payload.get("input_tokens")
        if not isinstance(count, int) or isinstance(count, bool):
            raise RuntimeError("Magnitude 입력 토큰 수를 확인하지 못했습니다.")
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
        thinking_mode: str,
        reasoning_budget: int,
        node_id: str,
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
                "enable_thinking": thinking_mode == "on",
            }
            if thinking_mode == "on" and reasoning_budget > 0:
                payload["thinking_budget_tokens"] = int(reasoning_budget)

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
                    raise RuntimeError(f"Magnitude 생성 요청 실패 (HTTP {exc.code}): {detail}") from None
                session.set_cancel_callback(abort_stream)
                try:
                    while True:
                        if session.cancelled.is_set() or _comfy_interrupted():
                            abort_stream()
                            session.emit(phase="cancelled", terminal=True, force=True)
                            raise RuntimeError("Magnitude 생성이 취소되었습니다.")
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
                            raise RuntimeError(f"Magnitude 스트리밍 오류: {err_msg}")
                        if isinstance(frame.get("usage"), dict):
                            usage = dict(frame["usage"])
                        choices = frame.get("choices") or []
                        if choices and isinstance(choices[0], dict):
                            choice = choices[0]
                            if choice.get("finish_reason"):
                                finish_reason = str(choice["finish_reason"])
                            delta = choice.get("delta") or {}
                            if isinstance(delta, dict):
                                r_text = delta.get("reasoning_content") or ""
                                c_text = delta.get("content") or ""
                                if r_text:
                                    reasoning_chunks.append(r_text)
                                    session.emit(phase="reasoning", thinking_delta=r_text, usage=usage or None)
                                if c_text:
                                    response_chunks.append(c_text)
                                    session.emit(phase="generating", response_delta=c_text, usage=usage or None)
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


_MANAGER: MagnitudeRuntimeManager | None = None
_MANAGER_LOCK = threading.Lock()


def get_magnitude_manager() -> MagnitudeRuntimeManager:
    global _MANAGER
    with _MANAGER_LOCK:
        if _MANAGER is None:
            _MANAGER = MagnitudeRuntimeManager()
        return _MANAGER
