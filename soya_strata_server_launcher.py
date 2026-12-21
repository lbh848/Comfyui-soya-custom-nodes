"""Non-invasive Strata serve.server launcher for Soya.

Adds two CPU-only behaviors without modifying downloaded Strata runtime files:
1. Lowers CPU vision encoder process priority (BELOW_NORMAL_PRIORITY_CLASS) on
   Windows so speculative encoding does not contend with strata.exe decode.
2. Exposes POST /soya/vision/preencode to warm Vision.cache under vision.lock
   without acquiring the LLM FIFO lock when vision runs on CPU.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

from serve import server as strata_server

_MAX_PREENCODE_IMAGES = 10
_BELOW_NORMAL_PRIORITY_CLASS = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000)
_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _install_low_priority_cpu_vision() -> None:
    orig_popen = strata_server.popen

    def _soya_popen(what: str, args: list, role: str = "engine", **kw):
        if role == "vision" and os.name == "nt" and "--gpu" not in (args or ()):
            flags = kw.get("creationflags", _CREATE_NO_WINDOW)
            kw["creationflags"] = int(flags) | _BELOW_NORMAL_PRIORITY_CLASS
        return orig_popen(what, args, role=role, **kw)

    strata_server.popen = _soya_popen


def _install_vision_preencode_route() -> None:
    orig_make_handler = strata_server.make_handler

    def _soya_make_handler(svc):
        BaseHandler = orig_make_handler(svc)

        class SoyaPreencodeHandler(BaseHandler):
            def _post(self):
                path = self.path.split("?")[0].rstrip("/")
                if path != "/soya/vision/preencode":
                    super()._post()
                    return
                if not self._authorized():
                    return
                if self._foreign_page():
                    return
                try:
                    req = json.loads(self._body() or b"{}")
                except (json.JSONDecodeError, ValueError) as exc:
                    self._json(400, {"ok": False, "error": f"invalid JSON body: {exc}"})
                    return
                images = req.get("images") if isinstance(req, dict) else None
                if (
                    not isinstance(images, list)
                    or not images
                    or len(images) > _MAX_PREENCODE_IMAGES
                    or not all(isinstance(item, str) and item.strip() for item in images)
                ):
                    self._json(
                        400,
                        {"ok": False, "error": "images must be a non-empty list of strings"},
                    )
                    return

                vision = getattr(svc, "vision", None)
                if vision is None:
                    self._json(200, {"ok": False, "skipped": "no_vision"})
                    return
                if not (getattr(vision, "cpu_only", False) or getattr(vision, "on_cpu", False)):
                    self._json(200, {"ok": False, "skipped": "gpu_vision"})
                    return
                if getattr(svc, "draining", False) or not vision.alive():
                    self._json(200, {"ok": False, "skipped": "vision_not_running"})
                    return
                if vision.all_cached(images):
                    self._json(200, {"ok": True, "cached": len(images), "encoded": 0})
                    return

                keep_paths = []
                encoded_count = 0
                cached_count = 0
                for src in images:
                    if getattr(svc, "draining", False) or not vision.alive():
                        break
                    was_cached = vision.all_cached([src])
                    try:
                        out_path, _n_tokens = vision.encode(src, keep=keep_paths)
                    except (ValueError, OSError, RuntimeError) as exc:
                        self._json(
                            200,
                            {
                                "ok": False,
                                "error": str(exc),
                                "cached": cached_count,
                                "encoded": encoded_count,
                            },
                        )
                        return
                    keep_paths.append(out_path)
                    if was_cached:
                        cached_count += 1
                    else:
                        encoded_count += 1

                self._json(
                    200,
                    {"ok": True, "cached": cached_count, "encoded": encoded_count},
                )

        return SoyaPreencodeHandler

    strata_server.make_handler = _soya_make_handler


def main() -> int:
    _install_low_priority_cpu_vision()
    _install_vision_preencode_route()
    return strata_server.main()


if __name__ == "__main__":
    sys.exit(main())
