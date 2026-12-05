"""OCR client: drives the PaddleOCR worker (``hexedge_recorder/ocr_worker.py``) in its own venv.

PaddleOCR (PP-OCRv6, GPU build ``paddlepaddle-gpu`` for CUDA 13.0) was chosen on
2026-11-27 from a 65-crop test on real frames. It read HP numbers, names and
trait counts ("1/3") much more reliably than EasyOCR; see the README "OCR
engine". It pins OpenCV/NumPy versions that conflict with this app, so it runs
as a separate process from ``.venv-paddle``. Requests are image path + rects,
so no pixel data crosses the pipe.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .. import RECORDER_ROOT
from ..config import AppConfig

log = logging.getLogger(__name__)

WORKER = RECORDER_ROOT / "hexedge_recorder" / "ocr_worker.py"
_CREATE_NO_WINDOW = 0x08000000


@dataclass(frozen=True)
class OcrLine:
    text: str
    conf: float
    box: tuple[tuple[float, float], ...]   # 4 corners, full-image pixels

    @property
    def x0(self) -> float:
        return min(p[0] for p in self.box)

    @property
    def x1(self) -> float:
        return max(p[0] for p in self.box)

    @property
    def y0(self) -> float:
        return min(p[1] for p in self.box)

    @property
    def y1(self) -> float:
        return max(p[1] for p in self.box)

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def h(self) -> float:
        return self.y1 - self.y0

    def to_json(self) -> dict:
        return {"text": self.text, "conf": self.conf, "box": [list(p) for p in self.box]}

    @classmethod
    def from_json(cls, d: dict) -> "OcrLine":
        return cls(text=d["text"], conf=float(d["conf"]), box=tuple(tuple(p) for p in d["box"]))


Rect = tuple[int, int, int, int]


class OcrEngine(Protocol):
    def read(self, image: Path, rects: list[Rect], scale: float = 1.0) -> list[list[OcrLine]]: ...

    def close(self) -> None: ...


class OcrError(RuntimeError):
    pass


class PaddleWorker:
    """One long-lived worker process; ``read`` is thread-safe (requests are serialised)."""

    def __init__(self, cfg: AppConfig, timeout_s: float = 300.0):
        py = Path(cfg.ocr.python)
        if not py.is_absolute():
            py = RECORDER_ROOT / py
        if not py.exists():
            raise OcrError(f"OCR python not found: {py} (see README: OCR setup)")
        env = dict(os.environ, HEXEDGE_OCR_DEVICE=cfg.ocr.device, HEXEDGE_OCR_DET=cfg.ocr.det_model,
                   HEXEDGE_OCR_REC=cfg.ocr.rec_model, PYTHONIOENCODING="utf-8")
        self._log = open(cfg.logs_dir / "ocr_worker.log", "ab")
        self._proc = subprocess.Popen(
            [str(py), "-I", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
            env=env, cwd=str(RECORDER_ROOT), creationflags=_CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        self._lock = threading.Lock()
        self._n = 0
        self._timeout = timeout_s
        hello = self._readline(timeout_s)
        if not hello.get("ready"):
            raise OcrError(f"OCR worker did not start: {hello}")
        self.info = hello
        log.info("OCR worker ready: %s", hello)

    def _readline(self, timeout: float) -> dict:
        assert self._proc.stdout is not None
        box: dict = {}

        def rd() -> None:
            box["line"] = self._proc.stdout.readline()  # type: ignore[union-attr]

        t = threading.Thread(target=rd, daemon=True)
        t.start()
        t.join(timeout)
        if t.is_alive():
            self.close()
            raise OcrError(f"OCR worker timed out after {timeout:.0f}s")
        line = box.get("line", b"")
        if not line:
            raise OcrError("OCR worker exited (see data/logs/ocr_worker.log)")
        return json.loads(line.decode("utf-8"))

    def _request(self, req: dict, timeout: float | None = None) -> dict:
        with self._lock:
            self._n += 1
            req = {"id": str(self._n), **req}
            assert self._proc.stdin is not None
            self._proc.stdin.write((json.dumps(req) + "\n").encode("utf-8"))
            self._proc.stdin.flush()
            resp = self._readline(timeout or self._timeout)
        if resp.get("error"):
            raise OcrError(resp["error"])
        return resp

    def read(self, image: Path, rects: list[Rect], scale: float = 1.0) -> list[list[OcrLine]]:
        if not rects:
            return []
        resp = self._request({"image": str(image), "rects": [list(map(int, r)) for r in rects], "scale": scale})
        return [[OcrLine.from_json(d) for d in lines] for lines in resp["results"]]

    def warmup(self, sizes: list[tuple[int, int]], timeout: float = 1800.0) -> dict:
        """Run every input shape once (region sizes + all text-line buckets) so kernels get compiled now."""
        return self._request({"warmup": [list(map(int, s)) for s in sizes]}, timeout)

    @property
    def alive(self) -> bool:
        return self._proc.poll() is None

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                assert self._proc.stdin is not None
                self._proc.stdin.close()
                self._proc.wait(timeout=10)
            except Exception:
                self._proc.kill()
        self._log.close()

    def __enter__(self) -> "PaddleWorker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class OcrService:
    """Keeps one warmed-up worker alive across analyses, so GPU kernels compile once per app run."""

    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self._lock = threading.Lock()
        self._worker: PaddleWorker | None = None
        self._warm: set[tuple[int, int]] = set()
        self.state = "stopped"          # stopped | starting | warming | ready | error
        self.error: str | None = None
        self.warmup_s: float | None = None

    def get(self, sizes: list[tuple[int, int]]) -> PaddleWorker:
        """The shared worker, started and warmed for ``sizes`` if needed."""
        with self._lock:
            if self._worker is None or not self._worker.alive:
                self.state, self.error = "starting", None
                self._warm.clear()
                try:
                    self._worker = PaddleWorker(self.cfg)
                except Exception as e:
                    self.state, self.error = "error", str(e)
                    raise
            new = sorted(set(sizes) - self._warm)
            if new:
                self.state = "warming"
                resp = self._worker.warmup(new)
                self.warmup_s = resp.get("seconds")
                self._warm.update(new)
                log.info("OCR worker warmed %s shapes in %ss", resp.get("warmed"), self.warmup_s)
            self.state = "ready"
            return self._worker

    @property
    def pid(self) -> int | None:
        """The worker process id (performance monitor), if it's running."""
        w = self._worker
        return w._proc.pid if w is not None and w.alive else None

    def prewarm_async(self, sizes: list[tuple[int, int]]) -> threading.Thread:
        def run() -> None:
            try:
                self.get(sizes)
            except Exception:
                log.exception("OCR prewarm failed")

        t = threading.Thread(target=run, name="ocr-prewarm", daemon=True)
        t.start()
        return t

    def close(self) -> None:
        with self._lock:
            if self._worker is not None:
                self._worker.close()
                self._worker = None
            self._warm.clear()
            self.state = "stopped"


def region_sizes(profile) -> list[tuple[int, int]]:  # type: ignore[no-untyped-def]
    """Input sizes the HUD stage sends to OCR (one per calibrated OCR region)."""
    return sorted({(r.w, r.h) for n, r in profile.regions.items()
                   if n in ("stage", "player_list", "traits_panel", "own_hud", "shop")})
