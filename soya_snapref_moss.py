"""SnapRef Moss integration for SOYA MOSS V2 workflows (wiring TA).

Adapted from 0ppxnhximxr/SnapRef-Moss-PRE1 (comfyui/ComfyUI-SnapRef-Moss),
revision dee4f74a2f300c9e76d1fd15bc80afc63bd61bad (Apache-2.0).
Embedded character reader adapted from 0ppxnhximxr/SnapRef-Moss-v4,
revision 6f274820fce56ba6ab8cf9bc03b631057bd6de9f (Apache-2.0).
See third_party/SnapRef-Moss-LICENSE.txt and third_party/SnapRef-Moss-NOTICE.txt.

Supports:
- One to four reference pictures per character (transparent alpha used directly;
  opaque pictures foreground-matted with isnetis.onnx via onnxruntime).
- Single-character global TA read (identical to official SnapRef Moss).
- Multi-character and multi-panel manga regional TA read routed by MOSS layout
  character bounding boxes, with normalized overlap weights and untouched
  background/unreferenced-character tokens.
- F32, BF16 and FP8 SnapRef Moss adapter safetensors, on both BF16 and INT8
  (ConvRot) MOSS-Image models, including Hiresfix reuse.
- SnapRef Moss v4 through its embedded character reader and, in cs reference
  mode, its top-level style reader; the multi-character branch is not loaded.
"""
from __future__ import annotations

import hashlib
import inspect
import io
import json
import logging
import math
import os
import struct
import threading
import time
import types
import uuid
import weakref
from collections import OrderedDict, namedtuple
from copy import copy
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from safetensors import safe_open

F = torch.nn.functional

log = logging.getLogger("soya_snapref_moss")

FOLDER = "snapref_moss"
DEFAULT_ADAPTER = "snapref_moss_v4.safetensors"
FALLBACK_ADAPTER = "snapref_moss_v4_fp8.safetensors"
MAX_REFERENCES_PER_CHARACTER = 4
BACKGROUNDS = ("auto", "remove", "keep")

TOKEN = 16
REF_MAX_PIXELS = 524_288          # 0.5 MP = 2,048 tokens (as trained)
MIN_REF_MEGAPIXELS = 0.2
MAX_REF_MEGAPIXELS = 1.0
DEFAULT_REF_MEGAPIXELS = 0.5
MASK_THRESHOLD = 0.5
OPAQUE_FROM = 250

FORMATS = ("snapref-moss-train/1", "snapref-moss/1")
SCALE_SUFFIX = "_scale"
MAX_HEADER = 100 * 1024 * 1024
KEEP_ON_CPU = 2

READ_TARGETS = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")
DRAW_TARGETS = ("q", "o")

ENC_KEY = "snapref_moss_encode"
RUN_KEY = "snapref_moss_run"
WRAPPER_KEY = "snapref_moss"
WRAPPER_TYPE = "diffusion_model"
PREPARE_WRAPPER_KEY = "snapref_moss_prepare"
PREPARE_WRAPPER_TYPE = "prepare_sampling"
_DROP_FOR_ENCODE = (
    RUN_KEY,
    ENC_KEY,
    "cond_or_uncond",
    "uuids",
    "optimized_attention_override",
    "patches_replace",
    "soya_moss_attention_router",
)

TESTED_COMFYUI = "0.43.0 to 0.47.0"
ISNETIS_REPO = "skytnt/anime-seg"
ISNETIS_FILENAME = "isnetis.onnx"
ISNETIS_SCALE = 1024

Picture = namedtuple("Picture", "rgb alpha weight label")

_warned: set[str] = set()
_checked_models: set[str] = set()
_adapter_lock = threading.Lock()
_loaded_adapters: "OrderedDict[tuple, Adapter]" = OrderedDict()
_matting_lock = threading.Lock()
_matting_session = None
_matting_cache: "OrderedDict[str, np.ndarray]" = OrderedDict()
_MATTING_CACHE_SIZE = 16
_OPS = None


def _warn_once(text: str) -> None:
    if text not in _warned:
        _warned.add(text)
        log.warning("[MOSS:SNAPREF] %s", text)


def _dtype_element_size(dtype) -> int:
    itemsize = getattr(dtype, "itemsize", None)
    if isinstance(itemsize, int) and itemsize > 0:
        return itemsize
    return int(torch.empty((), dtype=dtype).element_size())


def _truthy_env(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "on", "yes")


def _register_model_folder() -> tuple[str, list[str]]:
    import folder_paths

    adapter_dir = os.path.join(folder_paths.models_dir, FOLDER)
    if FOLDER not in folder_paths.folder_names_and_paths:
        folder_paths.folder_names_and_paths[FOLDER] = ([adapter_dir], {".safetensors"})
    try:
        os.makedirs(adapter_dir, exist_ok=True)
    except OSError:
        pass
    matting_dirs: list[str] = []
    for folder in (FOLDER, "onnx"):
        if folder in folder_paths.folder_names_and_paths:
            try:
                for path in folder_paths.get_folder_paths(folder):
                    if path and path not in matting_dirs:
                        matting_dirs.append(path)
            except Exception:
                pass
    for fallback in (adapter_dir, os.path.join(folder_paths.models_dir, "onnx")):
        if fallback not in matting_dirs:
            matting_dirs.append(fallback)
    return adapter_dir, matting_dirs


def resolve_adapter_path(name: str | None = None) -> str:
    """Resolve a SnapRef Moss adapter in models/snapref_moss or models/loras."""
    import folder_paths

    adapter_dir, _ = _register_model_folder()
    requested = str(name or "").strip() or DEFAULT_ADAPTER
    clean = requested[len("loras/"):] if requested.startswith("loras/") else requested
    candidates = [clean]
    if clean == DEFAULT_ADAPTER:
        candidates.append(FALLBACK_ADAPTER)

    for candidate in candidates:
        for folder in (FOLDER, "loras"):
            try:
                found = folder_paths.get_full_path(folder, candidate)
            except Exception:
                found = None
            if found and os.path.isfile(found):
                return found
        direct = os.path.join(adapter_dir, candidate)
        if os.path.isfile(direct):
            return direct
        lora_direct = os.path.join(folder_paths.models_dir, "loras", candidate)
        if os.path.isfile(lora_direct):
            return lora_direct

    raise FileNotFoundError(
        f"MOSS SnapRef 모델({clean})을 찾을 수 없습니다. "
        "설정의 업데이트 → 개별적 업데이트 → 5. 누락 모델 다운로드로 설치하거나 "
        "models/loras 또는 models/snapref_moss 폴더에 추가하세요."
    )


# ---------------------------------------------------------------------------
# Reference image fitting & transparency handling
# ---------------------------------------------------------------------------

def _resample():
    from PIL import Image
    return getattr(Image, "Resampling", Image).LANCZOS


def to_rgb(img):
    """RGB on white for pictures with transparency -> (rgb, alpha uint8 [H, W] or None)."""
    from PIL import Image

    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        alpha = np.asarray(rgba.getchannel("A"))
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        rgb = Image.alpha_composite(bg, rgba).convert("RGB")
        return rgb, (alpha if alpha.min() < OPAQUE_FROM else None)
    return img.convert("RGB"), None


def open_picture_bytes(raw_bytes: bytes):
    """Decode upright RGB PIL + optional alpha uint8 [H, W] from raw image bytes."""
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(raw_bytes)) as im:
        im = ImageOps.exif_transpose(im) or im
        return to_rgb(im)


def ref_size(width: int, height: int, max_pixels: int = REF_MAX_PIXELS) -> tuple[int, int]:
    s0 = min(1.0, math.sqrt(max_pixels / max(1, width * height)))
    return max(TOKEN, int(width * s0) // TOKEN * TOKEN), max(TOKEN, int(height * s0) // TOKEN * TOKEN)


def fit_ref(img, max_pixels: int = REF_MAX_PIXELS) -> tuple:
    """Fit PIL picture to <= max_pixels with sides multiples of 16, never enlarging."""
    w, h = img.size
    rw, rh = ref_size(w, h, max_pixels)
    s = max(rw / w, rh / h)
    nw, nh = max(rw, int(math.ceil(w * s))), max(rh, int(math.ceil(h * s)))
    im = img.resize((nw, nh), _resample())
    x0, y0 = (nw - rw) // 2, (nh - rh) // 2
    box = (x0, y0, x0 + rw, y0 + rh)
    return im.crop(box), (nw, nh) + box


def fit_mask(alpha: np.ndarray, size: tuple[int, int], box: tuple[int, int, int, int]) -> np.ndarray:
    from PIL import Image

    im = Image.fromarray(np.asarray(alpha, dtype=np.uint8))
    return np.asarray(im.resize(size, _resample()).crop(box), dtype=np.float32) / 255.0


def grid(width: int, height: int) -> tuple[int, int]:
    return height // TOKEN, width // TOKEN


def token_mask_from_pixels(mask: np.ndarray, thr: float = MASK_THRESHOLD) -> np.ndarray:
    h, w = mask.shape
    th, tw = h // TOKEN, w // TOKEN
    m = np.asarray(mask, dtype=np.float64)[:th * TOKEN, :tw * TOKEN].reshape(th, TOKEN, tw, TOKEN).mean((1, 3))
    return (m >= thr).reshape(-1)


def pixels(img) -> np.ndarray:
    return np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0


# ---------------------------------------------------------------------------
# Background matting (isnetis.onnx via onnxruntime on CPU)
# ---------------------------------------------------------------------------

class MattingUnavailable(RuntimeError):
    """No foreground mask could be computed."""


def _find_isnetis_model(search_dirs: Sequence[str], download: bool = True) -> str:
    env = os.environ.get("SNAPREF_MOSS_ISNETIS", "").strip()
    if env:
        if os.path.isfile(env):
            return env
        raise MattingUnavailable(f"SNAPREF_MOSS_ISNETIS points to {env}, which is not a file")
    for directory in search_dirs:
        candidate = os.path.join(directory, ISNETIS_FILENAME)
        if os.path.isfile(candidate):
            return candidate
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise MattingUnavailable(
            f"{ISNETIS_FILENAME} was not found in {', '.join(search_dirs) or 'the model folders'} "
            "and huggingface_hub is not installed to fetch it"
        ) from exc
    try:
        return hf_hub_download(ISNETIS_REPO, ISNETIS_FILENAME, local_files_only=True)
    except Exception:
        pass
    if not download or _truthy_env("SNAPREF_MOSS_NO_DOWNLOAD") or _truthy_env("HF_HUB_OFFLINE"):
        raise MattingUnavailable(
            f"{ISNETIS_FILENAME} is not on this machine. Put it in "
            f"{search_dirs[0] if search_dirs else 'models/onnx'} (from https://huggingface.co/{ISNETIS_REPO})."
        )
    log.info("[MOSS:SNAPREF] downloading %s from %s (once, ~170 MB) for background removal",
             ISNETIS_FILENAME, ISNETIS_REPO)
    try:
        return hf_hub_download(ISNETIS_REPO, ISNETIS_FILENAME)
    except Exception as exc:
        raise MattingUnavailable(
            f"could not download {ISNETIS_FILENAME} from {ISNETIS_REPO}: {type(exc).__name__}: {exc}"
        ) from exc


def _get_matting_session(search_dirs: Sequence[str]):
    global _matting_session
    if _matting_session is None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise MattingUnavailable(
                "onnxruntime is not installed in ComfyUI's Python; "
                "using whole picture instead of background removal"
            ) from exc
        path = _find_isnetis_model(search_dirs)
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        try:
            _matting_session = ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])
        except Exception as exc:
            raise MattingUnavailable(f"onnxruntime could not open {path}: {type(exc).__name__}: {exc}") from exc
    return _matting_session


def _resize_bilinear(a: np.ndarray, w: int, h: int) -> np.ndarray:
    try:
        import cv2
        out = cv2.resize(a, (w, h))
        return out if out.ndim == 3 else out[:, :, None]
    except ImportError:
        t = torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1)[None]
        t = F.interpolate(t, size=(h, w), mode="bilinear", align_corners=False, antialias=False)
        return t[0].permute(1, 2, 0).contiguous().numpy()


def isnetis_mask(img, search_dirs: Sequence[str]) -> np.ndarray:
    """PIL RGB -> foreground mask in [0, 1], float32 [H, W]."""
    arr = np.asarray(img.convert("RGB"))
    key = hashlib.sha1(arr.tobytes() + str(arr.shape).encode()).hexdigest()
    with _matting_lock:
        hit = _matting_cache.get(key)
        if hit is not None:
            _matting_cache.move_to_end(key)
            return hit
        session = _get_matting_session(search_dirs)
        image = (arr / 255.0).astype(np.float32)
        h0, w0 = image.shape[:2]
        h, w = (ISNETIS_SCALE, int(ISNETIS_SCALE * w0 / h0)) if h0 > w0 else (int(ISNETIS_SCALE * h0 / w0), ISNETIS_SCALE)
        h, w = max(1, h), max(1, w)
        ph, pw = ISNETIS_SCALE - h, ISNETIS_SCALE - w
        inp = np.zeros([ISNETIS_SCALE, ISNETIS_SCALE, 3], dtype=np.float32)
        inp[ph // 2:ph // 2 + h, pw // 2:pw // 2 + w] = _resize_bilinear(image, w, h)
        out = session.run(None, {session.get_inputs()[0].name: np.transpose(inp, (2, 0, 1))[None]})[0][0]
        out = np.transpose(out, (1, 2, 0))[ph // 2:ph // 2 + h, pw // 2:pw // 2 + w]
        mask = np.ascontiguousarray(_resize_bilinear(np.ascontiguousarray(out, dtype=np.float32), w0, h0)[:, :, 0], dtype=np.float32)
        _matting_cache[key] = mask
        while len(_matting_cache) > _MATTING_CACHE_SIZE:
            _matting_cache.popitem(last=False)
        return mask


# ---------------------------------------------------------------------------
# Attention & RoPE helpers
# ---------------------------------------------------------------------------

def heads_split(t: torch.Tensor, heads: int) -> torch.Tensor:
    b, n, _ = t.shape
    return t.view(b, n, heads, -1).transpose(1, 2)


def heads_merge(t: torch.Tensor) -> torch.Tensor:
    b, h, n, d = t.shape
    return t.transpose(1, 2).reshape(b, n, h * d)


def read_additive(q_t, k_r, v_r, lam: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    if bias is None:
        r = F.scaled_dot_product_attention(q_t, k_r, v_r)
    else:
        m = bias.to(device=q_t.device, dtype=q_t.dtype).reshape(1, 1, 1, -1)
        r = F.scaled_dot_product_attention(q_t, k_r, v_r, attn_mask=m)
    return r * lam.reshape(1, -1, 1, 1).to(r.dtype)


def pair_frequencies(axes_dim: Sequence[int], theta: float = 10000.0):
    omegas, axis = [], []
    for a, d in enumerate(axes_dim):
        i = torch.arange(d // 2, dtype=torch.float64)
        omegas.append(float(theta) ** (-2.0 * i / d))
        axis.append(torch.full((d // 2,), a, dtype=torch.long))
    return torch.cat(omegas), torch.cat(axis)


def axis_pairs(axes_dim: Sequence[int], axis: int) -> slice:
    start = sum(d // 2 for d in axes_dim[:axis])
    return slice(start, start + axes_dim[axis] // 2)


def rotate_pairs(a: torch.Tensor, b: torch.Tensor, shift: float, omega: torch.Tensor):
    work = torch.float64 if a.dtype == torch.float64 else torch.float32
    ang = float(shift) * omega
    c = torch.cos(ang).to(device=a.device, dtype=work)
    s = torch.sin(ang).to(device=a.device, dtype=work)
    a, b = a.to(work), b.to(work)
    return a * c - b * s, a * s + b * c


# ---------------------------------------------------------------------------
# Low-rank increments & Adapter file loader
# ---------------------------------------------------------------------------

class Delta:
    __slots__ = ("A", "B", "scale")

    def __init__(self, A: torch.Tensor, B: torch.Tensor, scale: float):
        self.A, self.B, self.scale = A, B, float(scale)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        h = F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype))
        return h if self.scale == 1.0 else h * self.scale


def fused_slice(target: str, dim: int) -> slice:
    i = ("q", "k", "v").index(target)
    return slice(i * dim, (i + 1) * dim)


def add_delta(
    out: torch.Tensor,
    x: torch.Tensor,
    lora: Optional[Delta],
    rows=None,
    tokens: Optional[slice] = None,
    feat: Optional[slice] = None,
    x_selected: bool = False,
) -> torch.Tensor:
    if lora is None:
        return out
    tok = tokens if tokens is not None else slice(None)
    fs = feat if feat is not None else slice(None)
    if rows is None or isinstance(rows, slice):
        rs = rows if rows is not None else slice(None)
        delta = lora(x if x_selected else x[rs, tok])
        if delta.numel() == 0:
            return out
        out[rs, tok, fs] += delta.to(out.dtype)
        return out
    ridx = torch.as_tensor(rows, dtype=torch.long, device=out.device)
    if ridx.numel() == 0:
        return out
    delta = lora(x if x_selected else x.index_select(0, ridx)[:, tok])
    sub = out.index_select(0, ridx)
    sub[:, tok, fs] += delta.to(out.dtype)
    out.index_copy_(0, ridx, sub)
    return out


class Bank:
    def __init__(self, state: Dict[str, torch.Tensor], layers: int, targets, scale: float, device, dtype):
        self.targets = tuple(targets)
        self.layers = []
        for i in range(layers):
            d = {}
            for t in self.targets:
                A, B = state[f"layers.{i}.{t}.A"], state[f"layers.{i}.{t}.B"]
                d[t] = Delta(A.to(device=device, dtype=dtype), B.to(device=device, dtype=dtype), scale)
            self.layers.append(d)

    def layer(self, i: int) -> Dict[str, Delta]:
        return self.layers[i] if i < len(self.layers) else {}

    @property
    def nbytes(self) -> int:
        return sum(
            d.A.numel() * d.A.element_size() + d.B.numel() * d.B.element_size()
            for lay in self.layers
            for d in lay.values()
        )


class AdapterError(ValueError):
    """The file is not a readable SnapRef Moss adapter."""


def read_meta(path: str) -> dict:
    with open(path, "rb") as handle:
        head = handle.read(8)
        if len(head) != 8:
            raise AdapterError("not a safetensors file (no header)")
        (size,) = struct.unpack("<Q", head)
        if size > MAX_HEADER:
            raise AdapterError(f"header too large ({size} bytes)")
        raw = handle.read(size)
    if len(raw) != size:
        raise AdapterError("header cut short (the file is incomplete, perhaps still downloading)")
    header = json.loads(raw)
    meta = (header.get("__metadata__") or {}) if isinstance(header, dict) else {}
    text = meta.get("snapref")
    if not text:
        raise AdapterError("no SnapRef description in the file: this is not a SnapRef Moss adapter")
    out = json.loads(text)
    if not isinstance(out, dict):
        raise AdapterError("the adapter description is not an object")
    return out


def check_meta(meta: dict, name: str = "the file") -> None:
    fmt = meta.get("format")
    if fmt == "anima_ref_kv/1":
        raise AdapterError(f"{name} is a SnapRef adapter for Anima. SnapRef Moss needs a SnapRef Moss adapter.")
    if fmt not in FORMATS:
        raise AdapterError(
            f"{name} is not a SnapRef Moss adapter (format {fmt!r}; this node reads {', '.join(FORMATS)})."
        )
    if meta.get("wiring") != "TA":
        raise AdapterError(f"{name} uses the wiring {meta.get('wiring')!r}; this node reads TA adapters only.")
    for key in ("layers", "rank", "alpha", "dim", "heads"):
        if key not in meta:
            raise AdapterError(f"{name}: the description has no '{key}'")


def adapter_key(path: str) -> tuple:
    stat = os.stat(path)
    return os.path.realpath(path), stat.st_mtime_ns, stat.st_size


def _first_ranks(name: str, t: torch.Tensor, rank: int) -> torch.Tensor:
    return t[:rank] if name.endswith(".A") else t[:, :rank]


class Adapter:
    def __init__(self, path: str):
        self.path, self.name = path, os.path.basename(path)
        self.key = adapter_key(path)
        self.token = hashlib.sha1("|".join(map(str, self.key)).encode()).hexdigest()
        self.meta = read_meta(path)
        check_meta(self.meta, self.name)
        m = self.meta
        self.layers, self.heads, self.dim = int(m["layers"]), int(m["heads"]), int(m["dim"])
        self.scale = float(m["alpha"]) / float(m["rank"])
        self.branch = "char"
        self.style = None
        self._device = None
        with safe_open(path, framework="pt") as f:
            keys = set(f.keys())
            # v4 concatenates character and style factors (character first) and reads as style unless split.
            self.has_style = "character_rank" in m or "character.lam" in keys
            self.character_rank = int(m.get("character_rank", 0))
            if self.has_style and (
                "character.lam" not in keys or not 0 < self.character_rank < int(m["rank"]) or self.scale != 1.0
            ):
                raise AdapterError(f"{self.name}: invalid embedded character weights")
            self._read_tensors(f, self.character_rank if self.has_style else None)
            if self.has_style:
                character_lam = f.get_tensor("character.lam").float().clone()
                if self.lam is None or character_lam.shape != self.lam.shape:
                    raise AdapterError(f"{self.name}: character.lam does not match lam")
                self.lam = character_lam
        self._check_tensors()

    def _read_tensors(self, f, rank: Optional[int]) -> None:
        """Read the top-level tensors; with a rank, keep copies of the first ranks instead of views of the mapped file."""
        self.read, self.draw, self.lam, self.role = {}, {}, None, None
        self.stored = set()
        keys = set(f.keys())
        for k in sorted(keys):
            if k == "lam":
                self.lam = f.get_tensor(k).float().clone()
            elif k == "role":
                self.role = f.get_tensor(k).float().clone()
            if not k.startswith(("read.", "draw.")) or (k.endswith(SCALE_SUFFIX) and k[:-len(SCALE_SUFFIX)] in keys):
                continue
            t = f.get_tensor(k)
            self.stored.add(str(t.dtype).replace("torch.", ""))
            if k + SCALE_SUFFIX in keys:
                t = (t.float() * f.get_tensor(k + SCALE_SUFFIX).float()).to(torch.bfloat16)
            elif t.dtype == torch.float8_e4m3fn:
                raise AdapterError(f"{self.name}: missing FP8 row scale for {k}")
            if rank is not None:
                t = _first_ranks(k, t, rank).clone()
            (self.read if k.startswith("read.") else self.draw)[k[5:]] = t

    def load_style(self) -> "Adapter":
        """The v4 style reader, read from the file on first use. The character matrices then become views into it."""
        with _adapter_lock:
            if self.style is not None:
                return self.style
            if not self.has_style:
                raise AdapterError(f"{self.name} has no SnapRef Moss v4 style reader")
            style = copy(self)
            style.branch, style.has_style, style._device = "style", False, None
            try:
                unchanged = adapter_key(self.path) == self.key
                if unchanged:
                    with safe_open(self.path, framework="pt") as f:
                        style._read_tensors(f, int(self.meta["rank"]))
                    unchanged = adapter_key(self.path) == self.key
            except OSError as exc:
                raise AdapterError(f"{self.name}: the file can no longer be read for its style reader ({exc})") from exc
            if not unchanged:
                raise AdapterError(f"{self.name}: the file changed after it was loaded; run the workflow again")
            style._check_tensors()
            self.read = {k: _first_ranks(k, t, self.character_rank) for k, t in style.read.items()}
            self.draw = {k: _first_ranks(k, t, self.character_rank) for k, t in style.draw.items()}
            self.style = style
            return style

    def _check_tensors(self) -> None:
        if self.lam is None or tuple(self.lam.shape) != (self.layers, self.heads):
            raise AdapterError(
                f"{self.name}: lam is {None if self.lam is None else tuple(self.lam.shape)}, "
                f"expected ({self.layers}, {self.heads})"
            )
        for side, state, targets in (("read", self.read, READ_TARGETS), ("draw", self.draw, DRAW_TARGETS)):
            missing = [
                f"{side}.layers.{i}.{t}.{ab}"
                for i in range(self.layers)
                for t in targets
                for ab in "AB"
                if f"layers.{i}.{t}.{ab}" not in state
            ]
            if missing:
                raise AdapterError(
                    f"{self.name}: {len(missing)} tensors missing (first: {missing[0]}); "
                    "the file is damaged or incomplete"
                )
        A = self.read["layers.0.q.A"]
        if A.shape[1] != self.dim:
            raise AdapterError(f"{self.name}: matrices are {tuple(A.shape)}, the description says dim {self.dim}")
        if self.role is not None and self.role.numel() != self.dim:
            raise AdapterError(f"{self.name}: role has {self.role.numel()} entries, expected {self.dim}")

    def on(self, device, dtype):
        key = (str(device), dtype)
        d = self._device
        if d is None or d[0] != key:
            self._device = None
            d = (
                key,
                Bank(self.read, self.layers, READ_TARGETS, self.scale, device, dtype),
                Bank(self.draw, self.layers, DRAW_TARGETS, self.scale, device, dtype),
                None if self.role is None else self.role.to(device),
            )
            self._device = d
        return d[1], d[2], d[3]

    def is_on_device(self, device, dtype) -> bool:
        d = self._device
        return d is not None and d[0] == (str(device), dtype)

    def device_nbytes(self, dtype) -> int:
        elem = _dtype_element_size(dtype)
        total = 0
        for state in (self.read, self.draw):
            for tensor in state.values():
                total += int(tensor.numel()) * elem
        if self.role is not None:
            total += int(self.role.numel()) * int(self.role.element_size())
        return total

    def release(self) -> None:
        self._device = None
        if self.style is not None:
            self.style.release()


def load_adapter(path: str) -> Adapter:
    key = adapter_key(path)
    with _adapter_lock:
        ad = _loaded_adapters.get(key)
        if ad is not None:
            _loaded_adapters.move_to_end(key)
            return ad
        for old in [k for k in _loaded_adapters if k[0] == key[0]]:
            _loaded_adapters.pop(old).release()
        ad = Adapter(path)
        _loaded_adapters[key] = ad
        while len(_loaded_adapters) > KEEP_ON_CPU:
            _loaded_adapters.popitem(last=False)[1].release()
        return ad


def release_all_adapters(except_token: str | None = None) -> None:
    with _adapter_lock:
        for ad in _loaded_adapters.values():
            if ad.token != except_token:
                ad.release()


# ---------------------------------------------------------------------------
# Compatibility checks
# ---------------------------------------------------------------------------

def _comfyui_version() -> str:
    try:
        from comfyui_version import __version__ as found
        return str(found)
    except Exception:
        return "unknown"


def _accepts(fn, names) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return True
    if any(p.kind is p.VAR_KEYWORD for p in params.values()):
        return True
    return all(n in params for n in names)


def check_model(dm, token: str | None = None) -> None:
    if token is not None and token in _checked_models:
        return
    kind = type(dm).__name__
    if getattr(dm, "layers", None) is None or not hasattr(dm, "preprocess_refs") or not hasattr(dm, "time_embedding"):
        raise RuntimeError(
            f"SnapRef Moss works with MOSS-Image models only; the connected model is {kind}."
        )
    missing = []
    block = dm.layers[0]
    for name in ("norm1", "norm2", "q_norm", "k_norm", "proj", "num_heads", "fused_qkv", "comfy_attention"):
        if not hasattr(block, name):
            missing.append(f"Block.{name}")
    proj = getattr(block, "proj", {})
    for name in (("qkv",) if getattr(block, "fused_qkv", False) else ("q", "k", "v")) + ("o", "ffn_up_gate", "ffn_down"):
        if name not in proj:
            missing.append(f"Block.proj[{name!r}]")
    if not _accepts(type(block).forward, ("x", "mod", "pe", "transformer_options", "ref", "ref_kv", "kv_out", "mask")):
        missing.append("Block.forward(...)")
    if not _accepts(dm.preprocess_refs, ("refs", "transformer_options")):
        missing.append("MOSSImage.preprocess_refs(refs, transformer_options)")
    try:
        import comfy.ldm.moss_image.model as MM
        import comfy.ops as cops
        for name in ("modulate", "residual", "attention", "rope_split_half", "situ"):
            if not hasattr(MM, name):
                missing.append(f"comfy.ldm.moss_image.model.{name}")
        for name in ("cast_bias_weight", "uncast_bias_weight", "linear_input_act"):
            if not hasattr(cops, name):
                missing.append(f"comfy.ops.{name}")
    except ImportError as exc:
        missing.append(f"comfy.ldm.moss_image.model ({exc})")
    if missing:
        raise RuntimeError(
            f"SnapRef Moss does not fit this ComfyUI's MOSS-Image code (ComfyUI {_comfyui_version()}; "
            f"tested with {TESTED_COMFYUI}). Missing: {', '.join(missing)}."
        )
    if token is not None:
        _checked_models.add(token)


def check_adapter_fits(adapter: Adapter, dm) -> None:
    layers = len(dm.layers)
    heads = getattr(dm.layers[0], "num_heads", None)
    width = getattr(getattr(dm, "video_embedder", None), "out_features", None)
    problems = []
    if layers != adapter.layers:
        problems.append(f"{adapter.layers} layers (the model has {layers})")
    if heads is not None and heads != adapter.heads:
        problems.append(f"{adapter.heads} heads (the model has {heads})")
    if width is not None and width != adapter.dim:
        problems.append(f"width {adapter.dim} (the model has {width})")
    if problems:
        raise RuntimeError(f"SnapRef Moss: adapter '{adapter.name}' does not match this model: {', '.join(problems)}")


# ---------------------------------------------------------------------------
# Block helper backends
# ---------------------------------------------------------------------------

class TorchOps:
    name = "torch"

    def modulate(self, x, norm, mod, i):
        return norm(x) * (1 + mod[i + 1]) + mod[i]

    def residual(self, x, y, mod, i):
        return x.addcmul_(y, mod[i])

    def _rope(self, x, pe):
        p = x.shape[-1] // 2
        a, b = x[..., :p].to(pe.dtype), x[..., p:].to(pe.dtype)
        return torch.cat(
            [pe[..., 0, 0] * a + pe[..., 0, 1] * b, pe[..., 1, 0] * a + pe[..., 1, 1] * b], dim=-1
        ).to(x.dtype)

    def norm_rope_q(self, block, q, pe):
        b, n, _ = q.shape
        return self._rope(block.q_norm(q.view(b, n, block.num_heads, -1)), pe)

    def attention(self, block, q, k, v, pe, transformer_options, ref_kv=None, kv_out=None, mask=None):
        b, n, _ = q.shape
        h = block.num_heads
        q = self._rope(block.q_norm(q.view(b, n, h, -1)), pe).flatten(2)
        k = self._rope(block.k_norm(k.view(b, n, h, -1)), pe).flatten(2)
        if kv_out is not None:
            kv_out[:, 0].copy_(k)
            kv_out[:, 1].copy_(v)
        if ref_kv is not None:
            k, v = torch.cat((k, ref_kv[:, 0]), dim=1), torch.cat((v, ref_kv[:, 1]), dim=1)
        out = F.scaled_dot_product_attention(heads_split(q, h), heads_split(k, h), heads_split(v, h), attn_mask=mask)
        return heads_merge(out)

    def situ(self, y):
        hidden, gate = y.chunk(2, dim=-1)
        return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))

    def linear_input_act(self, linear, y, act):
        return linear(self.situ(y))


class ComfyOps:
    name = "comfy"

    def __init__(self):
        import comfy.ldm.moss_image.model as MM
        import comfy.model_management as mm
        import comfy.ops as cops
        import comfy.quant_ops as qops

        self.MM, self.mm, self.cops, self.ck = MM, mm, cops, getattr(qops, "ck", None)
        self.q_rope_kernel = hasattr(self.ck, "rms_rope_split_half1")
        self.q_rope_error = None

    def modulate(self, x, norm, mod, i):
        return self.MM.modulate(x, norm, mod, i, None)

    def residual(self, x, y, mod, i):
        return self.MM.residual(x, y, mod, i, None)

    def attention(self, block, q, k, v, pe, transformer_options, ref_kv=None, kv_out=None, mask=None):
        return self.MM.attention(
            q, k, v, block.q_norm, block.k_norm, pe, block.num_heads, block.comfy_attention,
            transformer_options, ref_kv, kv_out, mask,
        )

    def norm_rope_q(self, block, q, pe):
        b, n, _ = q.shape
        q = q.view(b, n, block.num_heads, -1)
        if self.q_rope_kernel and not self.mm.in_training:
            scale, _, stream = self.cops.cast_bias_weight(block.q_norm, q, offloadable=True)
            try:
                return self.ck.rms_rope_split_half1(q, pe, scale, block.q_norm.eps)
            except (RuntimeError, AttributeError, TypeError, ValueError, AssertionError, NotImplementedError) as exc:
                self.q_rope_kernel = False
                self.q_rope_error = f"{type(exc).__name__}: {exc}"[:300]
                log.info("[MOSS:SNAPREF] fused query kernel unavailable (%s); using plain path", self.q_rope_error)
            finally:
                self.cops.uncast_bias_weight(block.q_norm, scale, None, stream)
        return self.MM.rope_split_half(block.q_norm(q), pe)

    def situ(self, y):
        f = getattr(self.cops, "INPUT_ACT_EAGER", {}).get("situ")
        if f is not None:
            return f(y)
        hidden, gate = y.chunk(2, dim=-1)
        return self.MM.situ(hidden, gate)

    def linear_input_act(self, linear, y, act):
        return self.cops.linear_input_act(linear, y, act)


def _comfy_ops():
    global _OPS
    if _OPS is None:
        _OPS = ComfyOps()
    return _OPS


# ---------------------------------------------------------------------------
# Batch rows & Reference K/V Cache
# ---------------------------------------------------------------------------

class RowSel:
    def __init__(self, idx: Sequence[int], B: int):
        self.idx = [int(i) for i in idx]
        self.n, self.B = len(self.idx), B
        self.all = self.idx == list(range(B))
        contiguous = self.n > 0 and self.idx == list(range(self.idx[0], self.idx[0] + self.n))
        self.slice = slice(self.idx[0], self.idx[0] + self.n) if contiguous else None

    def take(self, t: torch.Tensor) -> torch.Tensor:
        if self.all:
            return t
        if self.slice is not None:
            return t[self.slice]
        return t.index_select(0, torch.tensor(self.idx, dtype=torch.long, device=t.device))

    @property
    def rows_arg(self):
        return None if self.all else (self.slice if self.slice is not None else self.idx)


def split_rows(cond_or_uncond: Sequence[int], B: int):
    cu = list(cond_or_uncond)
    if not cu or B % len(cu):
        raise RuntimeError(
            f"SnapRef Moss: batch {B} does not split into {len(cu)} cond/uncond parts."
        )
    per = B // len(cu)
    cond = [j * per + r for j, c in enumerate(cu) if c == 0 for r in range(per)]
    other = [j * per + r for j, c in enumerate(cu) if c != 0 for r in range(per)]
    return cond, other


class RefCache:
    """Cached per-block K/V for one character's reference picture(s): kv (1, layers, 2, R, D)."""

    def __init__(self, kv: torch.Tensor, sizes: Sequence[int], heads: int, axes_dim: Sequence[int], theta: float = 10000.0):
        self.kv, self.sizes = kv, [int(n) for n in sizes]
        self.heads, self.axes_dim, self.theta = int(heads), tuple(int(d) for d in axes_dim), float(theta)
        self.total = int(kv.shape[3])
        self.f_shift = 0.0
        head_dim = kv.shape[-1] // self.heads
        self.P = head_dim // 2
        omega, _ = pair_frequencies(self.axes_dim, self.theta)
        if omega.numel() != self.P:
            raise RuntimeError(
                f"SnapRef Moss: RoPE axes {self.axes_dim} give {omega.numel()} pairs, heads have {self.P}"
            )
        self.f_pairs = axis_pairs(self.axes_dim, 1)
        self.omega_f = omega[self.f_pairs]
        self._f0 = None

    def _halves(self):
        k = self.kv[:, :, 0].unflatten(-1, (self.heads, 2 * self.P))
        fp = self.f_pairs
        return k[..., fp], k[..., self.P + fp.start:self.P + fp.stop]

    def rotate_to(self, f_shift: float) -> None:
        f_shift = float(f_shift)
        if f_shift == self.f_shift or self.total == 0:
            return
        a, b = self._halves()
        if self._f0 is None:
            if self.f_shift != 0.0:
                raise RuntimeError("SnapRef Moss: the reference keys lost their f = 0 values")
            self._f0 = (a.clone(), b.clone())
        a0, b0 = self._f0
        for i in range(self.kv.shape[1]):
            ra, rb = rotate_pairs(a0[:, i], b0[:, i], f_shift, self.omega_f)
            a[:, i] = ra.to(a.dtype)
            b[:, i] = rb.to(b.dtype)
        self.f_shift = f_shift

    def keys_values(self, i: int):
        return self.kv[:, i, 0], self.kv[:, i, 1]

    @property
    def nbytes(self) -> int:
        n = self.kv.numel() * self.kv.element_size()
        if self._f0 is not None:
            n += sum(t.numel() * t.element_size() for t in self._f0)
        return n


class _CacheSet:
    __slots__ = ("char", "style")

    def __init__(self, char: Optional[List[RefCache]] = None, style: Optional[List[RefCache]] = None):
        self.char = char or []
        self.style = style


class Store:
    """Process-wide single-entry cache for reference K/V sets across slots."""

    def __init__(self):
        self.key = None
        self.caches: Optional[_CacheSet] = None
        self.encodes = 0

    def get(self, key) -> Optional[_CacheSet]:
        return self.caches if self.key == key else None

    def put(self, key, caches: _CacheSet) -> None:
        self.key, self.caches = key, caches

    def clear(self) -> None:
        self.key, self.caches = None, None

    def current_nbytes(self, device) -> int:
        if self.caches is None:
            return 0
        total = 0
        for cache in self.caches.char:
            if cache.kv.device == device:
                total += int(cache.nbytes)
        for cache in (self.caches.style or ()):
            if cache.kv.device == device:
                total += int(cache.nbytes)
        return total

    def release(self) -> None:
        self.clear()
        release_all_adapters()


STORE = Store()


def release_cache() -> None:
    """Drop GPU reference K/V and device copies of adapter weights."""
    STORE.release()


def model_token(dm) -> str:
    token = dm.__dict__.get("_snapref_moss_token")
    if token is None:
        token = uuid.uuid4().hex
        dm._snapref_moss_token = token
    return token


# ---------------------------------------------------------------------------
# Block forward patching (global & multi-character regional TA read)
# ---------------------------------------------------------------------------

def install(dm) -> int:
    n = 0
    for i, block in enumerate(dm.layers):
        if block.__dict__.get("_srm_installed"):
            block._srm_index = i
            continue
        block._srm_prev = block.__dict__.get("forward")
        block._srm_index = i
        block.forward = types.MethodType(_patched_forward, block)
        block._srm_installed = True
        n += 1
    return n


def uninstall(dm) -> int:
    n = 0
    for block in dm.layers:
        if not block.__dict__.get("_srm_installed"):
            continue
        prev = block.__dict__.get("_srm_prev")
        if prev is None:
            del block.forward
        else:
            block.forward = prev
        for attr in ("_srm_prev", "_srm_index", "_srm_installed"):
            delattr(block, attr)
        n += 1
    return n


def _stock(block, x, mod, pe, to, ref, ref_kv, kv_out, mask):
    prev = block.__dict__.get("_srm_prev")
    if prev is not None:
        return prev(x, mod, pe, to, ref, ref_kv, kv_out, mask)
    return type(block).forward(block, x, mod, pe, to, ref, ref_kv, kv_out, mask)


def _patched_forward(self, x, mod, pe, transformer_options={}, ref=None, ref_kv=None, kv_out=None, mask=None):
    to = transformer_options
    enc = to.get(ENC_KEY) if to else None
    if enc is not None:
        return _encode_forward(self, enc, x, mod, pe, to, ref, ref_kv, kv_out, mask)
    run = to.get(RUN_KEY) if to else None
    if run is None:
        return _stock(self, x, mod, pe, to, ref, ref_kv, kv_out, mask)
    rows = run.rows(x.shape[0], to)
    if rows is None:
        return _stock(self, x, mod, pe, to, ref, ref_kv, kv_out, mask)
    if ref is not None or ref_kv is not None or kv_out is not None:
        raise RuntimeError(
            "SnapRef Moss cannot read in a call that also carries ComfyUI's own reference latents. "
            "Use one or the other."
        )
    return _read_forward(self, run, rows, x, mod, pe, to, mask)


def _project_qkv(block, y):
    if block.fused_qkv:
        return block.proj["qkv"](y).chunk(3, dim=-1)
    return block.proj["q"](y), block.proj["k"](y), block.proj["v"](y)


def _encode_forward(block, enc, x, mod, pe, to, ref, ref_kv, kv_out, mask):
    lo = enc.bank.layer(block._srm_index)
    if not lo:
        return _stock(block, x, mod, pe, to, ref, ref_kv, kv_out, mask)
    if ref is not None:
        raise RuntimeError("SnapRef Moss: unexpected in-sequence references while encoding a reference")
    ops = enc.ops
    y = ops.modulate(x, block.norm1, mod, 0)
    if block.fused_qkv:
        qkv = block.proj["qkv"](y)
        d = qkv.shape[-1] // 3
        for t in ("q", "k", "v"):
            qkv = add_delta(qkv, y, lo.get(t), feat=fused_slice(t, d))
        q, k, v = qkv.chunk(3, dim=-1)
    else:
        q = add_delta(block.proj["q"](y), y, lo.get("q"))
        k = add_delta(block.proj["k"](y), y, lo.get("k"))
        v = add_delta(block.proj["v"](y), y, lo.get("v"))
    del y
    out = ops.attention(block, q, k, v, pe, to, ref_kv, kv_out, mask)
    del q, k, v
    x = ops.residual(x, add_delta(block.proj["o"](out), out, lo.get("o")), mod, 2)
    del out
    y = ops.modulate(x, block.norm2, mod, 3)
    u = add_delta(block.proj["ffn_up_gate"](y), y, lo.get("ffn_up_gate"))
    del y
    act = ops.situ(u) if lo.get("ffn_down") is not None else None
    f = add_delta(ops.linear_input_act(block.proj["ffn_down"], u, "situ"), act, lo.get("ffn_down"))
    return ops.residual(x, f, mod, 5)


def _add_rows(out: torch.Tensor, r: torch.Tensor, rows: RowSel, tokens: slice) -> torch.Tensor:
    r = r.to(out.dtype)
    if rows.all:
        out[:, tokens] += r
    elif rows.slice is not None:
        out[rows.slice, tokens] += r
    else:
        idx = torch.tensor(rows.idx, dtype=torch.long, device=out.device)
        sub = out.index_select(0, idx)
        sub[:, tokens] += r
        out.index_copy_(0, idx, sub)
    return out


def _add_rows_indexed(out: torch.Tensor, r_u: torch.Tensor, rows: RowSel, uidx: torch.Tensor) -> torch.Tensor:
    r_u = r_u.to(out.dtype)
    if rows.all:
        out.index_add_(1, uidx, r_u)
    elif rows.slice is not None:
        out[rows.slice].index_add_(1, uidx, r_u)
    else:
        ridx = torch.tensor(rows.idx, dtype=torch.long, device=out.device)
        sub = out.index_select(0, ridx)
        sub.index_add_(1, uidx, r_u)
        out.index_copy_(0, ridx, sub)
    return out


def _ref_heads(t: torch.Tensor, heads: int, B: int) -> torch.Tensor:
    h = t.reshape(t.shape[0], t.shape[1], heads, -1).transpose(1, 2)
    return h if B == h.shape[0] else h.expand(B, -1, -1, -1).contiguous()


def _read_forward(block, run, rows, x, mod, pe, to, mask):
    C, row_scale = rows
    ops = run.ops
    i = block._srm_index
    H = block.num_heads
    HW = run.hw
    img = slice(0, HW)
    has_char = bool(run.caches)
    draw = run.draw.layer(i) if has_char else None
    style = run.style
    style_draw = style.draw.layer(i) if style is not None else None

    y = ops.modulate(x, block.norm1, mod, 0)
    q, k, v = _project_qkv(block, y)

    if run.union_idx is None:
        # Global path (identical to official SnapRef Moss).
        q_t = None
        if has_char:
            q_t = add_delta(C.take(q)[:, :HW].clone(), C.take(y)[:, :HW], draw.get("q"))
        style_q = None
        if style is not None:
            style_q = add_delta(C.take(q)[:, :HW].clone(), C.take(y)[:, :HW], style_draw.get("q"))
        del y
        out = ops.attention(block, q, k, v, pe, to, mask=mask)
        del q, k, v
        r = sr = None
        if has_char:
            k_r, v_r = run.caches[0].keys_values(i)
            q_th = ops.norm_rope_q(block, q_t, pe[:, :HW]).transpose(1, 2)
            r = read_additive(q_th, _ref_heads(k_r, H, C.n), _ref_heads(v_r, H, C.n), run.lam[i], bias=run.biases[0])
            if row_scale is not None:
                r = r * row_scale.to(device=r.device, dtype=r.dtype).reshape(-1, 1, 1, 1)
            r = heads_merge(r)
            out = _add_rows(out, r, C, img)
        if style is not None:
            sk, sv = style.caches[0].keys_values(i)
            sq = ops.norm_rope_q(block, style_q, pe[:, :HW]).transpose(1, 2)
            sr = read_additive(sq, _ref_heads(sk, H, C.n), _ref_heads(sv, H, C.n), style.lam[i], bias=style.biases[0])
            if row_scale is not None:
                sr = sr * row_scale.to(device=sr.device, dtype=sr.dtype).reshape(-1, 1, 1, 1)
            sr = heads_merge(sr)
            out = _add_rows(out, sr, C, img)
        o = block.proj["o"](out)
        if has_char:
            o = add_delta(o, r, draw.get("o"), rows=C.rows_arg, tokens=img, x_selected=True)
        if style is not None:
            o = add_delta(o, sr, style_draw.get("o"), rows=C.rows_arg, tokens=img, x_selected=True)
        del out, r, sr
    else:
        # Multi-character regional BBox path: each character's reference attends
        # only to image tokens inside its bounding box(es); background stays base.
        uidx = run.union_idx
        q_sel = C.take(q)[:, :HW].index_select(1, uidx).clone()
        y_sel = C.take(y)[:, :HW].index_select(1, uidx)
        q_t = add_delta(q_sel, y_sel, draw.get("q"), x_selected=True)
        style_q = None
        if style is not None:
            style_q = add_delta(C.take(q)[:, :HW].clone(), C.take(y)[:, :HW], style_draw.get("q"))
        del y, y_sel
        out = ops.attention(block, q, k, v, pe, to, mask=mask)
        del q, k, v
        pe_u = pe[:, :HW].index_select(1, uidx).contiguous()
        q_uh = ops.norm_rope_q(block, q_t, pe_u).transpose(1, 2)
        r_u = torch.zeros((C.n, uidx.numel(), out.shape[-1]), device=out.device, dtype=out.dtype)
        for cache_slot, local_idx, gate, bias in run.slot_plans:
            k_r, v_r = cache_slot.keys_values(i)
            q_sub = q_uh.index_select(2, local_idx)
            r_s = read_additive(q_sub, _ref_heads(k_r, H, C.n), _ref_heads(v_r, H, C.n), run.lam[i], bias=bias)
            if row_scale is not None:
                r_s = r_s * row_scale.to(device=r_s.device, dtype=r_s.dtype).reshape(-1, 1, 1, 1)
            r_s = heads_merge(r_s)
            r_u.index_add_(1, local_idx, (r_s * gate[None, :, None]).to(r_u.dtype))
        out = _add_rows_indexed(out, r_u, C, uidx)
        sr = None
        if style is not None:
            sk, sv = style.caches[0].keys_values(i)
            sq = ops.norm_rope_q(block, style_q, pe[:, :HW]).transpose(1, 2)
            sr = read_additive(sq, _ref_heads(sk, H, C.n), _ref_heads(sv, H, C.n), style.lam[i], bias=style.biases[0])
            if row_scale is not None:
                sr = sr * row_scale.to(device=sr.device, dtype=sr.dtype).reshape(-1, 1, 1, 1)
            sr = heads_merge(sr)
            out = _add_rows(out, sr, C, img)
        o = block.proj["o"](out)
        lora_o = draw.get("o")
        if lora_o is not None:
            delta_o = lora_o(r_u)
            if delta_o.numel():
                _add_rows_indexed(o, delta_o, C, uidx)
        if style is not None:
            o = add_delta(o, sr, style_draw.get("o"), rows=C.rows_arg, tokens=img, x_selected=True)
        del out, r_u, sr

    x = ops.residual(x, o, mod, 2)
    del o
    y = ops.modulate(x, block.norm2, mod, 3)
    y = block.proj["ffn_up_gate"](y)
    return ops.residual(x, ops.linear_input_act(block.proj["ffn_down"], y, "situ"), mod, 5)


# ---------------------------------------------------------------------------
# Reader runtime (single-character global or multi-character regional)
# ---------------------------------------------------------------------------

class _Encode:
    __slots__ = ("bank", "ops")

    def __init__(self, bank, ops):
        self.bank, self.ops = bank, ops


class _Run:
    __slots__ = ("ops", "caches", "draw", "lam", "biases", "hw", "uncond_scale", "union_idx", "slot_plans", "_rows", "style")

    def __init__(self, ops, caches, draw, lam, biases, hw, uncond_scale, union_idx=None, slot_plans=None):
        self.ops = ops
        self.caches = caches
        self.draw = draw
        self.lam = lam
        self.biases = biases
        self.hw = hw
        self.uncond_scale = uncond_scale
        self.union_idx = union_idx
        self.slot_plans = slot_plans
        self.style = None
        self._rows = {}

    def rows(self, B: int, to):
        cu = tuple(to.get("cond_or_uncond") or (0,))
        key = (B, cu)
        if key not in self._rows:
            cond, other = split_rows(cu, B)
            scale = None
            if self.uncond_scale > 0.0 and other:
                scale = torch.ones(B, dtype=torch.float32)
                scale[other] = self.uncond_scale
                cond = list(range(B))
            self._rows[key] = (RowSel(cond, B), scale) if cond else None
        return self._rows[key]


class Reference:
    __slots__ = ("latent", "keep", "weight", "note")

    def __init__(self, latent: torch.Tensor, keep: Optional[torch.Tensor] = None, weight: float = 1.0, note: str = ""):
        self.latent = latent.detach().to("cpu")
        self.keep = None if keep is None else torch.as_tensor(keep, dtype=torch.long).reshape(-1).cpu()
        self.weight, self.note = float(weight), note
        n = self.latent.shape[-2] * self.latent.shape[-1]
        if self.keep is not None and self.keep.numel() and (int(self.keep.min()) < 0 or int(self.keep.max()) >= n):
            raise ValueError(f"kept tokens outside 0..{n - 1}")

    def digest(self, h) -> None:
        t = self.latent.float().contiguous()
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
        h.update(b"all" if self.keep is None else self.keep.numpy().tobytes())


class CharacterSlot:
    """One character's 1..4 reference pictures and optional normalized MOSS bboxes."""

    __slots__ = ("name", "refs", "boxes")

    def __init__(self, name: str, refs: Sequence[Reference], boxes: Optional[List[tuple[float, float, float, float]]] = None):
        self.name = name
        self.refs = [r for r in refs if r.weight > 0.0]
        self.boxes = list(boxes) if boxes else None


class Reader:
    """Reads one or more CharacterSlots through one SnapRef Moss adapter."""

    def __init__(
        self,
        adapter: Adapter,
        slots: Sequence[CharacterSlot],
        *,
        strength: float = 1.0,
        uncond_scale: float = 0.0,
        regional: bool = False,
        attention_routed: bool = False,
        ops=None,
        base_model=None,
        style_reader: Optional["Reader"] = None,
    ):
        self.adapter_path = adapter.path
        self._adapter_branch = adapter.branch
        self.style_reader = style_reader
        self.slots: List[CharacterSlot] = [slot for slot in slots if slot.refs]
        self.strength = float(strength)
        self.uncond_scale = min(1.0, max(0.0, float(uncond_scale)))
        self.regional = bool(regional)
        self.attention_routed = bool(attention_routed) and self.regional
        self.ops = ops
        self._base = None if base_model is None else weakref.ref(base_model)
        h = hashlib.sha1()
        if self._adapter_branch == "style":
            h.update(b"style")
        else:
            h.update(b"regional" if self.regional else b"global")
        for idx, slot in enumerate(self.slots):
            h.update(f"|slot:{idx}:{len(slot.refs)}|".encode())
            for r in slot.refs:
                r.digest(h)
        self.digest = h.hexdigest()
        self._lam = None

    @property
    def adapter(self) -> Adapter:
        loaded = load_adapter(self.adapter_path)
        return loaded.load_style() if self._adapter_branch == "style" else loaded

    @property
    def char_active(self) -> bool:
        return bool(self.slots) and self.strength != 0.0

    @property
    def active(self) -> bool:
        return self.char_active or (self.style_reader is not None and self.style_reader.active)

    def _get_ops(self):
        if self.ops is None:
            self.ops = _comfy_ops()
        return self.ops

    def _weights_uuid(self):
        base = self._base() if self._base is not None else None
        return getattr(base, "current_weight_patches_uuid", None)

    def _lam_on(self, device) -> torch.Tensor:
        if self._lam is None or self._lam.device != device:
            lam = self.adapter.lam.to(device)
            self._lam = lam if self.strength == 1.0 else lam * self.strength
        return self._lam

    @staticmethod
    def _slot_bias(slot: CharacterSlot, cache: RefCache) -> Optional[torch.Tensor]:
        ws = [r.weight for r, n in zip(slot.refs, cache.sizes) if n > 0]
        if not ws or all(w == ws[0] for w in ws):
            return None
        return torch.cat([
            torch.full((n,), math.log(r.weight), dtype=torch.float32)
            for r, n in zip(slot.refs, cache.sizes)
            if n > 0
        ])

    def encode(self, dm, device, dtype, transformer_options=None) -> List[RefCache]:
        return self._encode_slots(dm, device, dtype, transformer_options, self.adapter, self.slots)

    def _encode_slots(self, dm, device, dtype, transformer_options, adapter, slots) -> List[RefCache]:
        read_bank, _draw, role = adapter.on(device, dtype)
        to = {k: v for k, v in (transformer_options or {}).items() if k not in _DROP_FOR_ENCODE}
        to[ENC_KEY] = _Encode(read_bank, self._get_ops())
        hook = None
        if role is not None:
            def add_role(module, args, out):
                return out + role.to(device=out.device, dtype=out.dtype)
            hook = dm.time_embedding.register_forward_hook(add_role)
        caches: List[RefCache] = []
        heads = dm.layers[0].num_heads
        try:
            for slot in slots:
                parts = []
                for r in slot.refs:
                    part = dm.preprocess_refs([r.latent.to(device=device, dtype=dtype)], to)
                    if r.keep is not None:
                        part = part.index_select(3, r.keep.to(part.device))
                    parts.append(part)
                kv = parts[0] if len(parts) == 1 else torch.cat(parts, dim=3)
                axes = tuple(getattr(dm, "rope_axes_dim", None) or [kv.shape[-1] // heads // 4] * 4)
                caches.append(RefCache(kv, [p.shape[3] for p in parts], heads, axes))
        finally:
            if hook is not None:
                hook.remove()
        return caches

    def _estimated_branch_vram_bytes(self, device, dtype) -> tuple[int, int]:
        """Return ``(kv_and_f0_bytes, adapter_bytes)`` for this reader's own kept tokens and adapter."""
        if not self.slots or self.strength == 0.0:
            return 0, 0
        adapter = self.adapter
        elem = _dtype_element_size(dtype)
        kept_tokens = 0
        for slot in self.slots:
            for r in slot.refs:
                kept_tokens += (
                    int(r.keep.numel())
                    if r.keep is not None
                    else int(r.latent.shape[-2]) * int(r.latent.shape[-1])
                )
        kv_bytes = kept_tokens * int(adapter.layers) * 2 * int(adapter.dim) * elem
        # rotate_to() clones the f-axis frequency subset into _f0 (1/8 of total K/V bytes).
        kv_and_f0_bytes = kv_bytes + (kv_bytes // 8)
        adapter_bytes = 0 if adapter.is_on_device(device, dtype) else adapter.device_nbytes(dtype)
        return kv_and_f0_bytes, adapter_bytes

    def estimated_additional_vram_bytes(self, device, dtype) -> int:
        kv_needed = 0
        adapter_needed = 0
        if self.char_active:
            branch_kv, branch_ad = self._estimated_branch_vram_bytes(device, dtype)
            kv_needed += branch_kv
            adapter_needed += branch_ad
        style_reader = self.style_reader if (self.style_reader is not None and self.style_reader.active) else None
        if style_reader is not None:
            branch_kv, branch_ad = style_reader._estimated_branch_vram_bytes(device, dtype)
            kv_needed += branch_kv
            adapter_needed += branch_ad
        if device is not None and getattr(device, "type", None) == "cuda":
            kv_needed = max(0, kv_needed - STORE.current_nbytes(device))
        return kv_needed + adapter_needed

    def prepare_sampling_wrapper(self, executor, model, noise_shape, conds, model_options=None, **kwargs):
        if not self.active:
            return executor(model, noise_shape, conds, model_options=model_options, **kwargs)
        device = getattr(model, "load_device", None)
        if device is None or getattr(device, "type", None) != "cuda":
            return executor(model, noise_shape, conds, model_options=model_options, **kwargs)
        try:
            dtype = model.model.get_dtype_inference()
        except Exception:
            dtype = torch.bfloat16
        extra_vram = self.estimated_additional_vram_bytes(device, dtype)
        if extra_vram <= 0:
            return executor(model, noise_shape, conds, model_options=model_options, **kwargs)
        try:
            from . import soya_workshop_vram
        except ImportError:
            soya_workshop_vram = None

        if soya_workshop_vram is not None and soya_workshop_vram.is_enabled():
            with soya_workshop_vram.reserve_sampling_vram(extra_vram):
                return executor(model, noise_shape, conds, model_options=model_options, **kwargs)
        import comfy.memory_management
        import comfy.model_management as mm

        target_free = extra_vram + mm.minimum_inference_memory()
        shortfall = target_free - mm.get_free_memory(device)
        if shortfall > 0:
            active_patchers = (
                model,
                *model.get_nested_additional_models(),
                *model.model_patches_models(),
            )
            active_ids = {p.clone_base_uuid for p in active_patchers if p is not None}
            if bool(getattr(comfy.memory_management, "aimdo_enabled", False)):
                remaining = int(shortfall)
                for lm in reversed(list(mm.current_loaded_models)):
                    if remaining <= 0:
                        break
                    patcher = getattr(lm, "model", None)
                    if (
                        patcher is None
                        or patcher.load_device != device
                        or patcher.clone_base_uuid in active_ids
                        or patcher.loaded_size() <= 0
                    ):
                        continue
                    freed = patcher.partially_unload(patcher.offload_device, remaining)
                    remaining -= max(0, int(freed or 0))
                mm.soft_empty_cache()
            else:
                keep_loaded = [
                    lm for lm in mm.current_loaded_models
                    if getattr(lm, "model", None) is not None
                    and lm.model.clone_base_uuid in active_ids
                ]
                mm.free_memory(target_free, device, keep_loaded=keep_loaded)
        return executor(model, noise_shape, conds, model_options=model_options, **kwargs)

    def caches_for(self, dm, x, transformer_options=None) -> _CacheSet:
        style_reader = self.style_reader if (self.style_reader is not None and self.style_reader.active) else None
        char_active = self.char_active
        adapter = self.adapter
        if style_reader is not None:
            style_adapter = adapter.load_style()
            key = (
                "dual", adapter.token, self.digest, style_adapter.token, style_reader.digest,
                model_token(dm), self._weights_uuid(), str(x.device), x.dtype,
            )
        else:
            key = (adapter.token, self.digest, model_token(dm), self._weights_uuid(), str(x.device), x.dtype)
        entry = STORE.get(key)
        if entry is None:
            STORE.clear()
            release_all_adapters(except_token=adapter.token)
            if x.device.type == "cuda":
                try:
                    from . import soya_workshop_vram
                except ImportError:
                    soya_workshop_vram = None

                if soya_workshop_vram is not None and soya_workshop_vram.is_enabled():
                    needed = self.estimated_additional_vram_bytes(x.device, x.dtype)
                    if needed > 0:
                        soya_workshop_vram.ensure_vram_for_allocation(
                            x.device,
                            needed,
                            exclude_model=self._base() if self._base is not None else None,
                            reason="SnapRef Moss encode",
                        )
            t0 = time.perf_counter()
            char_caches = (
                self._encode_slots(dm, x.device, x.dtype, transformer_options, adapter, self.slots)
                if char_active else []
            )
            style_caches = None
            if style_reader is not None:
                style_caches = style_reader._encode_slots(
                    dm, x.device, x.dtype, transformer_options, style_adapter, style_reader.slots,
                )
            entry = _CacheSet(char_caches, style_caches)
            STORE.put(key, entry)
            STORE.encodes += (1 if char_active else 0) + (1 if style_caches is not None else 0)
            total_mb = sum(c.nbytes for c in char_caches) / (2 ** 20)
            key_summary = ", ".join(
                f"{slot.name}:{'+'.join(str(n) for n in cache.sizes)}"
                for slot, cache in zip(self.slots, char_caches)
            )
            slot_count = len(char_caches)
            if style_caches is not None:
                total_mb += sum(c.nbytes for c in style_caches) / (2 ** 20)
                style_summary = ", ".join(
                    f"style:{'+'.join(str(n) for n in cache.sizes)}" for cache in style_caches
                )
                key_summary = f"{key_summary} | {style_summary}" if key_summary else style_summary
                slot_count += len(style_caches)
            log.info(
                "[MOSS:SNAPREF] %s: %d slot(s) encoded in %.2fs [%s], K/V %.0f MB",
                adapter.name, slot_count, time.perf_counter() - t0, key_summary, total_mb,
            )
        return entry

    def _plan_from_weights(
        self,
        weights: torch.Tensor,
        active_indices: Sequence[int],
        caches: List[RefCache],
        biases: List[Optional[torch.Tensor]],
        h: int,
        w: int,
        device,
    ):
        union_mask = weights.sum(0) > 0
        union_idx = union_mask.nonzero(as_tuple=False).flatten()
        if not union_idx.numel():
            return None, None
        # Map global token indices (0..HW-1) into compact union positions (0..U-1).
        global_to_local = torch.full((h * w,), -1, dtype=torch.long, device=device)
        global_to_local[union_idx] = torch.arange(union_idx.numel(), dtype=torch.long, device=device)
        slot_plans = []
        for pos, slot_idx in enumerate(active_indices):
            w_slot = weights[pos]
            g_idx = (w_slot > 0).nonzero(as_tuple=False).flatten()
            if not g_idx.numel():
                continue
            local_idx = global_to_local.index_select(0, g_idx)
            gate = w_slot.index_select(0, g_idx)
            slot_plans.append((caches[slot_idx], local_idx, gate, biases[slot_idx]))
        if not slot_plans:
            return None, None
        return union_idx, slot_plans

    def _build_regional_plan(self, caches: List[RefCache], biases: List[Optional[torch.Tensor]], h: int, w: int, device, dtype):
        from .soya_moss_spatial_lora import token_weights

        active_indices = [idx for idx, (slot, cache) in enumerate(zip(self.slots, caches))
                          if cache.total > 0 and slot.boxes]
        if not active_indices:
            return None, None
        weights = token_weights([self.slots[idx].boxes for idx in active_indices], h, w, device, dtype)
        return self._plan_from_weights(weights, active_indices, caches, biases, h, w, device)

    def wrapper(self, executor, x, timestep, context, transformer_options={}, **kwargs):
        cu = list(transformer_options.get("cond_or_uncond") or [0])
        style_reader = self.style_reader if (self.style_reader is not None and self.style_reader.active) else None
        char_active = self.char_active
        if not (char_active or style_reader is not None) or (0 not in cu and self.uncond_scale <= 0.0):
            return executor(x, timestep, context, transformer_options, **kwargs)
        if kwargs.get("ref_kv") is not None or len(kwargs.get("ref_latents") or ()) > 0:
            raise RuntimeError(
                "SnapRef Moss cannot read in a call that also carries ComfyUI's own reference latents. "
                "Use one or the other."
            )
        router = None
        if char_active and self.regional and self.attention_routed:
            from .soya_moss_attention_routing import MOSS_ATTN_ROUTER_KEY
            router = transformer_options.get(MOSS_ATTN_ROUTER_KEY)
            if router is not None and router.is_warming_up():
                return executor(x, timestep, context, transformer_options, **kwargs)
        dm = executor.class_obj
        install(dm)
        entry = self.caches_for(dm, x, transformer_options)
        caches = entry.char
        style_caches = entry.style if style_reader is not None else None
        char_ok = char_active and any(c.total > 0 for c in caches)
        style_ok = style_reader is not None and bool(style_caches) and style_caches[0].total > 0
        if not char_ok and not style_ok:
            return executor(x, timestep, context, transformer_options, **kwargs)
        f_shift = float(context.shape[1])
        if char_ok:
            for cache in caches:
                cache.rotate_to(f_shift)
        if style_ok:
            for cache in style_caches:
                cache.rotate_to(f_shift)
        biases = []
        draw = None
        adapter = self.adapter
        h, w = int(x.shape[-2]), int(x.shape[-1])
        union_idx = None
        slot_plans = None
        if char_ok:
            biases = [self._slot_bias(slot, cache) for slot, cache in zip(self.slots, caches)]
            _read, draw, _role = adapter.on(x.device, x.dtype)
            if self.regional:
                if self.attention_routed and router is not None:
                    active_indices = [idx for idx, cache in enumerate(caches) if cache.total > 0]
                    if not active_indices:
                        char_ok = False
                    else:
                        weights = router.weights_for(
                            [self.slots[idx].name for idx in active_indices], h, w, x.device, x.dtype,
                        )
                        if weights is None:
                            char_ok = False
                        else:
                            union_idx, slot_plans = self._plan_from_weights(
                                weights, active_indices, caches, biases, h, w, x.device,
                            )
                else:
                    union_idx, slot_plans = self._build_regional_plan(caches, biases, h, w, x.device, x.dtype)
                if char_ok and union_idx is None:
                    char_ok = False
                    slot_plans = None
            elif not caches or caches[0].total == 0:
                char_ok = False
        if not char_ok and not style_ok:
            return executor(x, timestep, context, transformer_options, **kwargs)
        ops = self._get_ops()
        if char_ok:
            run = _Run(
                ops, caches, draw, self._lam_on(x.device), biases, h * w,
                self.uncond_scale, union_idx=union_idx, slot_plans=slot_plans,
            )
        else:
            run = _Run(ops, [], None, None, [], h * w, self.uncond_scale)
        if style_ok:
            style_cache = style_caches[0]
            _style_read, style_draw, _style_role = adapter.load_style().on(x.device, x.dtype)
            style_bias = style_reader._slot_bias(style_reader.slots[0], style_cache)
            run.style = _Run(
                ops, [style_cache], style_draw, style_reader._lam_on(x.device), [style_bias],
                h * w, style_reader.uncond_scale,
            )
        to = dict(transformer_options)
        to[RUN_KEY] = run
        return executor(x, timestep, context, to, **kwargs)

    def patch(self, model_patcher):
        m = model_patcher.clone()
        if self._base is None:
            self._base = weakref.ref(m.model)
        install(m.model.diffusion_model)
        if m.wrappers.get(WRAPPER_TYPE, {}).get(WRAPPER_KEY):
            m.remove_wrappers_with_key(WRAPPER_TYPE, WRAPPER_KEY)
        m.add_wrapper_with_key(WRAPPER_TYPE, WRAPPER_KEY, self.wrapper)
        # Keep outermost so reference encoding sees base model before spatial LoRA hooks.
        w = m.wrappers[WRAPPER_TYPE]
        m.wrappers[WRAPPER_TYPE] = {WRAPPER_KEY: w.pop(WRAPPER_KEY), **w}
        if m.wrappers.get(PREPARE_WRAPPER_TYPE, {}).get(PREPARE_WRAPPER_KEY):
            m.remove_wrappers_with_key(PREPARE_WRAPPER_TYPE, PREPARE_WRAPPER_KEY)
        m.add_wrapper_with_key(PREPARE_WRAPPER_TYPE, PREPARE_WRAPPER_KEY, self.prepare_sampling_wrapper)
        return m


# ---------------------------------------------------------------------------
# CPU reference VAE latent LRU cache (keyed by image SHA-256 + VAE/model)
# ---------------------------------------------------------------------------

from .soya_model_memory import (
    DEFAULT_SNAPREF_CACHE_MAX,
    MAX_SNAPREF_CACHE_MAX,
    SNAPREF_CACHE_MAX_KEY,
    normalize_snapref_cache_max,
    resolve_snapref_cache_max,
)

_REF_LATENT_CACHE_LOCK = threading.RLock()
_REF_LATENT_CACHE: "OrderedDict[tuple, tuple[torch.Tensor, Optional[torch.Tensor], tuple[int, int], int, str]]" = OrderedDict()


def clear_ref_latent_cache() -> None:
    """Discard cached CPU reference VAE latents and foreground masks."""
    with _REF_LATENT_CACHE_LOCK:
        _REF_LATENT_CACHE.clear()


def _trim_ref_latent_cache(max_entries: int) -> None:
    limit = normalize_snapref_cache_max(max_entries)
    with _REF_LATENT_CACHE_LOCK:
        if limit <= 0:
            _REF_LATENT_CACHE.clear()
            return
        while len(_REF_LATENT_CACHE) > limit:
            _REF_LATENT_CACHE.popitem(last=False)


def _ref_vae_signature(model, vae, dm) -> tuple:
    raw_vae = getattr(vae, "component", vae)
    vae_patcher = getattr(raw_vae, "patcher", None)
    inner_model = getattr(model, "model", None)
    latent_format = getattr(inner_model, "latent_format", None)
    return (
        id(vae_patcher) if vae_patcher is not None else id(raw_vae),
        getattr(vae_patcher, "clone_base_uuid", None) if vae_patcher is not None else None,
        getattr(vae_patcher, "patches_uuid", None) if vae_patcher is not None else None,
        type(dm).__name__,
        getattr(dm, "latent_channels", None),
        type(latent_format).__name__ if latent_format is not None else None,
        getattr(latent_format, "scale_factor", None) if latent_format is not None else None,
    )


# ---------------------------------------------------------------------------
# Memory release hook (ComfyUI unload_all_models / soft_empty_cache)
# ---------------------------------------------------------------------------

def _hook_installed(fn, attr: str) -> bool:
    """True when our wrapper exists anywhere in the current hook chain."""
    seen = set()
    while fn is not None and id(fn) not in seen:
        if getattr(fn, attr, False):
            return True
        seen.add(id(fn))
        fn = getattr(fn, "_orig", None)
    return False


def hook_memory_release() -> bool:
    try:
        import comfy.model_management as mm
    except ImportError:
        return False
    for name in ("unload_all_models", "soft_empty_cache"):
        orig = getattr(mm, name, None)
        # Other Soya modules wrap the same ComfyUI functions. Checking only the
        # current head would let two modules re-wrap each other's wrapper on
        # every run until unload_all_models exceeds the recursion limit.
        if orig is None or _hook_installed(orig, "_snapref_moss_hooked"):
            continue

        def wrapped(*args, _orig=orig, _name=name, **kwargs):
            if _name == "unload_all_models":
                STORE.release()
                clear_ref_latent_cache()
            elif kwargs.get("force") or (args and args[0]):
                STORE.release()
            return _orig(*args, **kwargs)

        wrapped._snapref_moss_hooked = True
        wrapped._orig = orig
        setattr(mm, name, wrapped)
    return True


# ---------------------------------------------------------------------------
# Reference preparation & SOYA V2 node
# ---------------------------------------------------------------------------

def _prepare_reference_details(
    model,
    vae,
    dm,
    pic: Picture,
    *,
    background: str,
    max_pixels: int,
    matting_dirs: Sequence[str],
    sequential_offload: bool,
) -> tuple[Reference, tuple[int, int], int, str]:
    from .soya_model_memory import model_phase

    ref, geom = fit_ref(pic.rgb, max_pixels=max_pixels)
    g = grid(*ref.size)
    keep, src = None, "every key"
    if background != "keep":
        fg_px = None
        if pic.alpha is not None:
            fg_px, src = fit_mask(pic.alpha, (geom[0], geom[1]), tuple(geom[2:])), "alpha"
        else:
            try:
                fg_px, src = isnetis_mask(ref, matting_dirs), "isnetis"
            except MattingUnavailable as exc:
                if background == "remove":
                    raise RuntimeError(f"SnapRef Moss: background 'remove' needs a foreground mask. {exc}") from exc
                _warn_once(f"background not removed, every key of the picture is read: {exc}")
                src = "every key, no background removal"
        if fg_px is not None:
            keep = np.flatnonzero(token_mask_from_pixels(fg_px, MASK_THRESHOLD))
            if not len(keep):
                keep, src = None, src + " found nothing, every key"
    img = torch.from_numpy(pixels(ref))[None]
    with model_phase(vae.patcher, sequential_offload, "reference VAE", auto_guard=True):
        raw = vae.encode(img[:, :, :, :3])
    try:
        latent = model.get_model_object("process_latent_in")(raw)
    except Exception:
        latent = model.model.process_latent_in(raw)
    channels = getattr(dm, "latent_channels", None)
    if latent.ndim != 4 or tuple(latent.shape[-2:]) != tuple(g) or (channels is not None and latent.shape[1] != channels):
        raise RuntimeError(
            f"SnapRef Moss: the VAE gave a latent of shape {tuple(latent.shape)} for a {ref.size[0]}x{ref.size[1]} "
            f"picture; MOSS-Image needs {channels or '?'} channels on a {g[1]}x{g[0]} grid. "
            "Connect the VAE that belongs to MOSS-Image."
        )
    total = g[0] * g[1]
    note = f"{pic.label} {ref.size[0]}x{ref.size[1]}, keys {total if keep is None else len(keep)}/{total} ({src}), weight {pic.weight:g}"
    reference = Reference(latent, None if keep is None else torch.from_numpy(keep), pic.weight, note)
    return reference, (int(ref.size[0]), int(ref.size[1])), int(total), src


def _prepare_reference(
    model,
    vae,
    dm,
    pic: Picture,
    *,
    background: str,
    max_pixels: int,
    matting_dirs: Sequence[str],
    sequential_offload: bool,
) -> Reference:
    reference, _, _, _ = _prepare_reference_details(
        model, vae, dm, pic,
        background=background,
        max_pixels=max_pixels,
        matting_dirs=matting_dirs,
        sequential_offload=sequential_offload,
    )
    return reference


def _prepare_reference_from_bytes(
    model,
    vae,
    dm,
    raw_bytes: bytes,
    *,
    weight: float,
    label: str,
    background: str,
    max_pixels: int,
    matting_dirs: Sequence[str],
    sequential_offload: bool,
    cache_max: int = DEFAULT_SNAPREF_CACHE_MAX,
) -> Reference:
    limit = normalize_snapref_cache_max(cache_max)
    cache_key = None
    if limit > 0:
        digest = hashlib.sha256(raw_bytes).hexdigest()
        cache_key = (digest, background, int(max_pixels), _ref_vae_signature(model, vae, dm))
        with _REF_LATENT_CACHE_LOCK:
            cached = _REF_LATENT_CACHE.get(cache_key)
            if cached is not None:
                _REF_LATENT_CACHE.move_to_end(cache_key)
                cached_latent, cached_keep, ref_size, total, src = cached
                key_count = total if cached_keep is None else int(cached_keep.numel())
                note = (
                    f"{label} {ref_size[0]}x{ref_size[1]}, keys {key_count}/{total} "
                    f"({src}, cached), weight {float(weight):g}"
                )
                return Reference(cached_latent, cached_keep, weight, note)

    rgb, alpha = open_picture_bytes(raw_bytes)
    reference, ref_size, total, src = _prepare_reference_details(
        model, vae, dm, Picture(rgb, alpha, weight, label),
        background=background,
        max_pixels=max_pixels,
        matting_dirs=matting_dirs,
        sequential_offload=sequential_offload,
    )
    if cache_key is not None and "no background removal" not in src:
        with _REF_LATENT_CACHE_LOCK:
            _REF_LATENT_CACHE[cache_key] = (reference.latent, reference.keep, ref_size, total, src)
            _REF_LATENT_CACHE.move_to_end(cache_key)
            while len(_REF_LATENT_CACHE) > limit:
                _REF_LATENT_CACHE.popitem(last=False)
    return reference


def _scene_character_boxes(
    layout: dict,
    workflow: dict,
    *,
    warn_missing: bool = True,
) -> tuple[set[str], dict[str, list[tuple[float, float, float, float]]]]:
    """Return (distinct lower-cased character names in layout, casefolded name -> boxes)."""
    items = [
        item for item in (layout.get("items") or [])
        if isinstance(item, dict) and item.get("label") == "character"
    ]
    scene_names = {str(item.get("name") or "").strip().casefold() for item in items if str(item.get("name") or "").strip()}
    if not items or layout.get("bbox_coord_space") != "abs_centralized" or layout.get("bbox_format") != "yxyx":
        return scene_names, {}
    from .soya_moss_spatial_lora import character_boxes

    try:
        raw_boxes = character_boxes(layout, workflow)
    except ValueError as exc:
        if warn_missing:
            log.warning("[MOSS:SNAPREF] character bbox parsing skipped: %s", exc)
        return scene_names, {}
    by_lower: dict[str, list[tuple[float, float, float, float]]] = {}
    for name, boxes in raw_boxes.items():
        by_lower.setdefault(name.strip().casefold(), []).extend(boxes)
    return scene_names, by_lower


class SoyaMossSnapRefV2_mdsoya:
    """Apply SnapRef Moss character references from the shared MOSS JSON prompt."""

    CATEGORY = "Soya/Illustration V2"
    FUNCTION = "apply"
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("MODEL",)
    DESCRIPTION = (
        "Reads workflow.reference from the MOSS JSON prompt and patches the MOSS-Image model "
        "with SnapRef Moss TA attention (global for solo, MOSS BBox-routed for multi-character)."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "vae": ("VAE",),
                "prompt_json": ("STRING", {"forceInput": True}),
            },
            "optional": {
                "adapter": ("STRING", {"default": DEFAULT_ADAPTER}),
            },
        }

    def apply(self, model, vae, prompt_json, adapter=DEFAULT_ADAPTER):
        from .soya_illustration_json_v2 import asset_bytes, moss_reference, read_field, read_payload

        payload = read_payload(prompt_json)
        reference = moss_reference(payload)
        if not reference:
            return (model,)

        try:
            strength = float(reference.get("strength", 1.0))
        except (TypeError, ValueError):
            strength = 1.0
        if not math.isfinite(strength) or strength <= 0.0:
            return (model,)

        try:
            fidelity = float(reference.get("fidelity", 1.0))
        except (TypeError, ValueError):
            fidelity = 1.0
        if not math.isfinite(fidelity):
            fidelity = 1.0
        fidelity = min(1.0, max(0.0, fidelity))

        try:
            megapixels = float(reference.get("megapixels", DEFAULT_REF_MEGAPIXELS))
        except (TypeError, ValueError):
            megapixels = DEFAULT_REF_MEGAPIXELS
        if not math.isfinite(megapixels) or megapixels <= 0.0:
            megapixels = DEFAULT_REF_MEGAPIXELS
        megapixels = min(MAX_REF_MEGAPIXELS, max(MIN_REF_MEGAPIXELS, megapixels))
        max_pixels = int(round(megapixels * 1024 * 1024))

        background = str(reference.get("background") or "auto").strip().lower()
        if background not in BACKGROUNDS:
            background = "auto"

        reference_mode = "cs" if reference.get("reference_mode") == "cs" else "char"
        try:
            style_share = float(reference.get("style_share", 0.5))
        except (TypeError, ValueError):
            style_share = 0.5
        if not math.isfinite(style_share):
            style_share = 0.5
        style_share = min(1.0, max(0.0, style_share))

        assets = payload.get("assets") if isinstance(payload.get("assets"), dict) else {}
        grouped: "OrderedDict[str, tuple[str, list[dict]]]" = OrderedDict()
        for entry in (reference.get("pictures") or []):
            if not isinstance(entry, dict):
                continue
            asset_id = entry.get("asset")
            if not isinstance(asset_id, str) or asset_id not in assets:
                continue
            try:
                weight = float(entry.get("weight", 1.0))
            except (TypeError, ValueError):
                weight = 1.0
            if not math.isfinite(weight) or weight <= 0.0:
                continue
            display_name = str(entry.get("name") or reference.get("char") or "character").strip() or "character"
            key = display_name.casefold()
            if key not in grouped:
                grouped[key] = (display_name, [])
            if len(grouped[key][1]) < MAX_REFERENCES_PER_CHARACTER:
                grouped[key][1].append({**entry, "weight": weight})

        if not grouped:
            return (model,)

        _, matting_dirs = _register_model_folder()
        hook_memory_release()

        adapter_name = str(reference.get("adapter") or adapter or DEFAULT_ADAPTER).strip() or DEFAULT_ADAPTER
        adapter_file = resolve_adapter_path(adapter_name)
        try:
            ad = load_adapter(adapter_file)
        except AdapterError as exc:
            raise RuntimeError(f"SnapRef Moss: {exc}") from exc

        dm = model.get_model_object("diffusion_model")
        check_model(dm, model_token(dm))
        check_adapter_fits(ad, dm)
        if reference_mode == "cs" and not ad.has_style:
            log.warning("[MOSS:SNAPREF] %s has no SnapRef Moss v4 style reader; falling back to char mode", ad.name)
            reference_mode = "char"
        if reference_mode == "cs":
            char_strength = strength * (1.0 - style_share)
            style_strength = strength * style_share
        else:
            char_strength = strength
            style_strength = 0.0
        prepare_char = char_strength > 0.0
        prepare_style = reference_mode == "cs" and style_strength > 0.0

        layout = read_field(payload, "moss", {})
        layout = layout if isinstance(layout, dict) else {}
        workflow = payload.get("workflow") if isinstance(payload.get("workflow"), dict) else {}
        sequential_offload = read_field(payload, "workflow.sequential_offload", False) is True
        snapref_cache_max = resolve_snapref_cache_max(payload)
        if snapref_cache_max <= 0:
            clear_ref_latent_cache()
        else:
            _trim_ref_latent_cache(snapref_cache_max)

        from .soya_moss_attention_routing import resolve_character_routing

        routing = resolve_character_routing(payload)
        scene_names, boxes_by_name = _scene_character_boxes(
            layout, workflow, warn_missing=(routing != "attention"),
        )
        matched_scene_ref = bool(scene_names) and any(key in scene_names for key in grouped)
        is_multi = len(grouped) > 1 or len(scene_names) > 1
        attention_routed = routing == "attention" and matched_scene_ref
        regional = attention_routed or (is_multi and bool(boxes_by_name))

        slots: List[CharacterSlot] = []
        notes: List[str] = []
        style_refs: List[Reference] = []
        for key, (display_name, entries) in grouped.items():
            slot_boxes = boxes_by_name.get(key) if regional else None
            skip_char = False
            if regional and not attention_routed and not slot_boxes:
                log.warning(
                    "[MOSS:SNAPREF] skipping character %r in multi-character regional mode: no matching bbox in moss.items",
                    display_name,
                )
                skip_char = True
            elif attention_routed and scene_names and key not in scene_names:
                log.warning(
                    "[MOSS:SNAPREF] skipping character %r in attention-routed multi-character mode: not present in moss.items",
                    display_name,
                )
                skip_char = True
            if skip_char and not prepare_style:
                continue
            refs: List[Reference] = []
            for idx, entry in enumerate(entries, start=1):
                raw_bytes = asset_bytes(payload, entry["asset"])
                kind = str(entry.get("kind") or "representative")
                label = f"{display_name}#{idx}({kind})"
                if not skip_char and prepare_char:
                    ref = _prepare_reference_from_bytes(
                        model, vae, dm, raw_bytes,
                        weight=entry["weight"],
                        label=label,
                        background=background,
                        max_pixels=max_pixels,
                        matting_dirs=matting_dirs,
                        sequential_offload=sequential_offload,
                        cache_max=snapref_cache_max,
                    )
                    refs.append(ref)
                    notes.append(ref.note)
                if prepare_style:
                    style_ref = _prepare_reference_from_bytes(
                        model, vae, dm, raw_bytes,
                        weight=entry["weight"],
                        label=label,
                        background="keep",
                        max_pixels=max_pixels,
                        matting_dirs=matting_dirs,
                        sequential_offload=sequential_offload,
                        cache_max=snapref_cache_max,
                    )
                    style_refs.append(style_ref)
            if refs:
                slots.append(CharacterSlot(display_name, refs, boxes=slot_boxes))

        if not slots and not style_refs:
            return (model,)

        style_reader = None
        if prepare_style and style_refs:
            style_reader = Reader(
                ad.load_style(),
                [CharacterSlot("style", style_refs)],
                strength=style_strength,
                uncond_scale=1.0 - fidelity,
                base_model=model.model,
            )
        reader = Reader(
            ad,
            slots,
            strength=char_strength,
            uncond_scale=1.0 - fidelity,
            regional=regional,
            attention_routed=attention_routed,
            base_model=model.model,
            style_reader=style_reader,
        )
        mode_label = (
            "regional-attention" if attention_routed else ("regional-bbox" if regional else "global")
        )
        style_note = ""
        if style_reader is not None:
            style_note = (
                f", ref_mode=cs share={style_share:g} style_strength={style_strength:g} "
                f"style_refs={len(style_refs)}"
            )
        log.info(
            "[MOSS:SNAPREF] %s (%s): mode=%s slots=%d [%s], strength=%g, fidelity=%g, mp=%g, bg=%s%s",
            ad.name,
            "/".join(sorted(ad.stored)),
            mode_label,
            len(slots),
            "; ".join(notes),
            strength,
            fidelity,
            megapixels,
            background,
            style_note,
        )
        return (reader.patch(model),)


NODE_CLASS_MAPPINGS = {
    "SoyaMossSnapRefV2_mdsoya": SoyaMossSnapRefV2_mdsoya,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SoyaMossSnapRefV2_mdsoya": "MOSS SnapRef V2 (Soya JSON)",
}
