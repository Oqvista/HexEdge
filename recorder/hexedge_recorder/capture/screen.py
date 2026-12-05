"""Screen capture thread: OS capture API -> bounded queue -> encoder thread.

Capture uses DXGI Desktop Duplication (``dxcam``), the mechanism OBS uses, with
GDI (``mss``) as a fallback. Nothing here touches the game process.

Timing: every frame gets ``t_ns``, the session clock (``perf_counter_ns``) read
just before the grab. With dxcam we also store ``present_ns``, DXGI's
``LastPresentTime`` (a QueryPerformanceCounter value, the same clock) of the
image's content. ``frames.csv`` (``frame_idx,t_ns,present_ns,dup``) is the
authoritative frame -> time map. Video frame *i* is row *i*.

Back-pressure: if the encoder queue is full, the new frame is dropped (never
blocks capture, never stalls the game). Drops and missed pacing ticks are
counted and reported.
"""

from __future__ import annotations

import collections
import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from ..clock import now_ns
from ..config import AppConfig
from .encoder import FfmpegEncoder, choose_encoder

log = logging.getLogger(__name__)

FLUSH_INTERVAL_NS = 1_000_000_000
FIRST_FRAME_TIMEOUT_S = 2.0


class FrameSource(Protocol):
    """A capture backend. ``open`` and ``grab`` are called on the capture thread."""

    name: str

    def open(self) -> tuple[int, int]:
        """Prepare capture; return ``(width, height)`` of the frames ``grab`` returns."""

    def grab(self) -> tuple[np.ndarray | None, int]:
        """Return ``(bgra_frame_or_None_if_unchanged, present_ns_or_0)``."""

    def close(self) -> None: ...


def _even_region(region: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Trim a region to even width/height (required by yuv420p)."""
    l, t, r, b = region
    return l, t, r - ((r - l) % 2), b - ((b - t) % 2)


class DxcamSource:
    """DXGI Desktop Duplication via dxcam (BGRA, present timestamps)."""

    name = "dxcam"

    def __init__(self, monitor: int, region: list[int]):
        self.monitor = monitor
        self.region = tuple(region) if region else None
        self._cam = None
        self._qpc_freq = 0
        self._last_present_ticks = 0
        #: Desktop updates DXGI accumulated between our grabs (``AccumulatedFrames``). For a borderless game this is
        #: the frame rate you see, capped at the refresh rate; the performance monitor turns it into FPS.
        self.desktop_frames = 0

    def open(self) -> tuple[int, int]:
        import dxcam

        self._cam = dxcam.create(output_idx=self.monitor, output_color="BGRA", region=None)
        full = (0, 0, self._cam.width, self._cam.height)
        self.region = _even_region(self.region or full)  # type: ignore[arg-type]
        self._qpc_freq = int(getattr(self._cam._duplicator, "performance_frequency", 0))
        return self.region[2] - self.region[0], self.region[3] - self.region[1]

    def grab(self) -> tuple[np.ndarray | None, int]:
        assert self._cam is not None
        frame = self._cam.grab(region=self.region, copy=True, new_frame_only=True)
        if frame is None:
            return None, 0
        self.desktop_frames += int(getattr(self._cam._duplicator, "accumulated_frames", 0) or 0)
        ticks = int(getattr(self._cam._duplicator, "latest_frame_ticks", 0))
        present_ns = (ticks * 1_000_000_000 // self._qpc_freq) if (ticks and self._qpc_freq) else 0
        return frame, present_ns

    def close(self) -> None:
        if self._cam is not None:
            try:
                self._cam.release()
            finally:
                self._cam = None


class MssSource:
    """GDI capture via mss (fallback). Always returns a fresh frame; no present time."""

    name = "mss"

    def __init__(self, monitor: int, region: list[int]):
        self.monitor = monitor
        self.region = region
        self._sct = None
        self._box: dict[str, int] = {}

    def open(self) -> tuple[int, int]:
        import mss

        self._sct = mss.MSS()
        mons = ordered_mss_monitors(self._sct.monitors)
        if self.monitor >= len(mons):
            raise RuntimeError(f"monitor {self.monitor} not found ({len(mons)} monitors)")
        m = mons[self.monitor]
        l, t, r, b = _even_region(tuple(self.region) if self.region else (0, 0, m["width"], m["height"]))  # type: ignore[arg-type]
        self._box = {"left": m["left"] + l, "top": m["top"] + t, "width": r - l, "height": b - t}
        return self._box["width"], self._box["height"]

    def grab(self) -> tuple[np.ndarray | None, int]:
        assert self._sct is not None
        shot = self._sct.grab(self._box)
        arr = np.frombuffer(shot.raw, dtype=np.uint8).reshape(shot.height, shot.width, 4)
        return arr, 0

    def close(self) -> None:
        if self._sct is not None:
            self._sct.close()
            self._sct = None


def ordered_mss_monitors(monitors: list[dict]) -> list[dict]:
    """mss monitors (minus the virtual 'all' entry), primary (at 0,0) first, then left-to-right."""
    mons = list(monitors[1:])
    return sorted(mons, key=lambda m: (not (m["left"] == 0 and m["top"] == 0), m["left"], m["top"]))


def list_monitors() -> list[dict]:
    """Monitors as ``[{index, width, height, left, top, primary}]`` (index = config value)."""
    try:
        import mss

        with mss.MSS() as sct:
            mons = ordered_mss_monitors(sct.monitors)
    except Exception:
        log.exception("could not enumerate monitors")
        return []
    return [
        {"index": i, "width": m["width"], "height": m["height"], "left": m["left"], "top": m["top"],
         "primary": m["left"] == 0 and m["top"] == 0}
        for i, m in enumerate(mons)
    ]


def capture_size(cfg: AppConfig) -> tuple[int, int] | None:
    """Expected frame size for the configured monitor/region, without opening a capture (after scaling to the
    calibration profile, see :func:`fit_target`)."""
    mons = list_monitors()
    if cfg.capture.monitor >= len(mons):
        return None
    m = mons[cfg.capture.monitor]
    reg = cfg.capture.region
    l, t, r, b = _even_region(tuple(reg) if reg else (0, 0, m["width"], m["height"]))  # type: ignore[arg-type]
    return fit_target(cfg, (r - l, b - t)) or (r - l, b - t)


def fit_target(cfg: AppConfig, size: tuple[int, int],
               profile: tuple[int, int] | None = None) -> tuple[int, int] | None:
    """The calibration profile's size when frames of ``size`` are scaled to it (``capture.fit_profile``): the
    screen is larger than the profile with the same aspect ratio (4K -> 2560x1440). None: keep the size."""
    if not cfg.capture.fit_profile:
        return None
    if profile is None:
        from .session import load_profile_resolution        # (session imports this module)

        profile = load_profile_resolution(cfg)
    if not profile:
        return None
    (w, h), (pw, ph) = size, profile
    if w <= pw or h <= ph or abs(w / h - pw / ph) > 0.01:
        return None
    return int(pw), int(ph)


class _Scaled:
    """Frames of a source scaled down to ``size`` as they're grabbed (area interpolation, like a screenshot
    taken at the smaller resolution)."""

    def __init__(self, src: FrameSource, size: tuple[int, int]):
        self._src, self._size = src, size
        self.name = f"{src.name} (scaled to {size[0]}x{size[1]})"

    def open(self) -> tuple[int, int]:
        self._src.open()
        return self._size

    def grab(self) -> tuple[np.ndarray | None, int]:
        import cv2

        frame, ns = self._src.grab()
        if frame is None:
            return None, ns
        return cv2.resize(frame, self._size, interpolation=cv2.INTER_AREA), ns

    @property
    def desktop_frames(self) -> int | None:
        return getattr(self._src, "desktop_frames", None)

    def close(self) -> None:
        self._src.close()


def _fitted(cfg: AppConfig, src: "_Opened") -> "FrameSource":
    target = fit_target(cfg, src.open())
    if target is None:
        return src
    log.info("capture: %s frames scaled to the calibration profile's %dx%d", src.name, *target)
    return _Scaled(src, target)


def default_source_factory(cfg: AppConfig) -> Callable[[], FrameSource]:
    """Factory honouring ``capture.backend`` (``auto`` = dxcam, falling back to mss)."""

    def make() -> FrameSource:
        backend = cfg.capture.backend
        if backend in ("auto", "dxcam"):
            src = DxcamSource(cfg.capture.monitor, cfg.capture.region)
            try:
                src.open()
                return _fitted(cfg, _Opened(src))
            except Exception:
                if backend == "dxcam":
                    raise
                log.exception("dxcam failed; falling back to mss")
                src.close()
        src2 = MssSource(cfg.capture.monitor, cfg.capture.region)
        src2.open()
        return _fitted(cfg, _Opened(src2))

    return make


class _Opened:
    """Wrapper for a source that is already open (so ``open`` is idempotent)."""

    def __init__(self, src: DxcamSource | MssSource):
        self._src = src
        self.name = src.name

    def open(self) -> tuple[int, int]:
        if isinstance(self._src, DxcamSource):
            r = self._src.region
            assert r is not None
            return r[2] - r[0], r[3] - r[1]
        return self._src._box["width"], self._src._box["height"]

    def grab(self) -> tuple[np.ndarray | None, int]:
        return self._src.grab()

    @property
    def desktop_frames(self) -> int | None:
        """Pass-through of the wrapped source's desktop update count (dxcam only)."""
        return getattr(self._src, "desktop_frames", None)

    def close(self) -> None:
        self._src.close()


@dataclass
class CaptureStats:
    frames: int = 0           # frames enqueued for encoding (== rows in frames.csv)
    duplicates: int = 0       # frames repeated because the screen didn't change
    dropped_queue: int = 0    # frames dropped because the encoder queue was full
    missed_ticks: int = 0     # pacing ticks skipped because capture fell behind
    started_ns: int = 0
    recent: collections.deque = field(default_factory=lambda: collections.deque(maxlen=64))

    @property
    def dropped(self) -> int:
        return self.dropped_queue + self.missed_ticks

    def measured_fps(self, window_ns: int = 2_000_000_000) -> float:
        r = list(self.recent)
        if len(r) < 2:
            return 0.0
        cutoff = r[-1] - window_ns
        r = [t for t in r if t >= cutoff]
        if len(r) < 2 or r[-1] == r[0]:
            return 0.0
        return (len(r) - 1) * 1e9 / (r[-1] - r[0])


class ScreenRecorder:
    """Capture thread + encoder writer thread for one session."""

    def __init__(self, session_dir: Path, cfg: AppConfig,
                 source_factory: Callable[[], FrameSource] | None = None):
        self.session_dir = session_dir
        self.cfg = cfg
        self.fps = cfg.capture.fps
        self._factory = source_factory or default_source_factory(cfg)
        self.stats = CaptureStats()
        self.width = self.height = 0
        self.backend = ""
        self.encoder_name = ""
        self.error: str | None = None
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None
        self._writer: threading.Thread | None = None
        self._queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=cfg.capture.queue_size)
        self._writer_failed = threading.Event()
        self._lock = threading.Lock()
        #: Optional ``hook(frame_idx, t_ns, frame)`` called for every encoded frame (live analysis).
        self.frame_hook: Callable[[int, int, np.ndarray], None] | None = None
        self.source: FrameSource | None = None      # for the performance monitor (desktop frame count)
        self.encoder_pid: int | None = None

    @property
    def desktop_frames(self) -> int | None:
        """Desktop updates seen so far (dxcam only; None with other backends)."""
        return getattr(self.source, "desktop_frames", None)

    # -- public ------------------------------------------------------------
    def start(self, timeout: float = 15.0) -> None:
        """Start capturing; returns once the first frame is flowing. Raises on failure."""
        self._thread = threading.Thread(target=self._run, name="capture", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout):
            self._stop.set()
            raise RuntimeError("capture did not start within timeout")
        if self.error:
            self._thread.join(timeout=5)
            raise RuntimeError(self.error)

    def stop(self, timeout: float = 90.0) -> None:
        """Stop capture, drain the queue, finalize the video."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
            if self._thread.is_alive():
                log.error("capture thread did not stop within %.0fs", timeout)
            self._thread = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop.is_set()

    def snapshot(self) -> dict:
        with self._lock:
            s = self.stats
            return {
                "frames": s.frames, "duplicates": s.duplicates, "dropped_queue": s.dropped_queue,
                "missed_ticks": s.missed_ticks, "dropped": s.dropped, "fps": round(s.measured_fps(), 2),
            }

    # -- threads -------------------------------------------------------------
    def _run(self) -> None:
        source: FrameSource | None = None
        encoder: FfmpegEncoder | None = None
        csv = None
        try:
            source = self._factory()
            self.width, self.height = source.open()
            self.backend = source.name
            self.source = source
            self.encoder_name = choose_encoder(self.cfg.video)
            encoder = FfmpegEncoder(
                self.session_dir / "video.mp4", self.width, self.height, self.fps, self.cfg.video,
                self.encoder_name, log_path=self.session_dir / "ffmpeg.log",
            )
            encoder.start()
            self.encoder_pid = encoder.pid
            self._writer = threading.Thread(target=self._write_loop, args=(encoder,), name="encoder-writer",
                                             daemon=True)
            self._writer.start()
            csv = (self.session_dir / "frames.csv").open("w", encoding="ascii", newline="\n")
            csv.write("frame_idx,t_ns,present_ns,dup\n")
            self._loop(source, csv)
        except Exception as e:
            log.exception("capture failed")
            self.error = f"{type(e).__name__}: {e}"
            self._ready.set()
        finally:
            if csv is not None:
                csv.flush()
                csv.close()
            self._finish_writer()
            if encoder is not None:
                encoder.close()
            if source is not None:
                try:
                    source.close()
                except Exception:
                    log.exception("closing capture source failed")

    def _loop(self, source: FrameSource, csv) -> None:
        interval = 1_000_000_000 // self.fps
        last: np.ndarray | None = None
        last_present = 0
        first_deadline = time.monotonic() + FIRST_FRAME_TIMEOUT_S
        self.stats.started_ns = now_ns()
        next_t = now_ns()
        last_flush = next_t
        while not self._stop.is_set():
            wait = next_t - now_ns()
            while wait > 0 and not self._stop.is_set():
                time.sleep(min(wait, 50_000_000) / 1e9)
                wait = next_t - now_ns()
            if self._stop.is_set():
                break
            if self._writer_failed.is_set():
                self.error = "encoder (ffmpeg) stopped unexpectedly; see ffmpeg.log"
                break

            t_grab = now_ns()
            frame, present_ns = source.grab()
            dup = 0
            if frame is None:
                if last is None:
                    if time.monotonic() < first_deadline:
                        time.sleep(0.005)
                        continue  # wait for the first real frame
                    log.warning("no frame from %s after %.1fs; starting with a black frame",
                                source.name, FIRST_FRAME_TIMEOUT_S)
                    last = np.zeros((self.height, self.width, 4), np.uint8)
                frame, present_ns, dup = last, last_present, 1
            else:
                last, last_present = frame, present_ns

            try:
                self._queue.put_nowait(frame)
            except queue.Full:
                with self._lock:
                    self.stats.dropped_queue += 1
            else:
                with self._lock:
                    idx = self.stats.frames
                    self.stats.frames += 1
                    self.stats.duplicates += dup
                    self.stats.recent.append(t_grab)
                csv.write(f"{idx},{t_grab},{present_ns},{dup}\n")
                hook = self.frame_hook
                if hook is not None:
                    try:
                        hook(idx, t_grab, frame)
                    except Exception:
                        log.exception("frame hook failed")
            self._ready.set()

            next_t += interval
            now = now_ns()
            if now - next_t > interval:  # fell behind by more than one tick: skip ticks, count them
                missed = (now - next_t) // interval
                with self._lock:
                    self.stats.missed_ticks += missed
                next_t += missed * interval
            if now - last_flush > FLUSH_INTERVAL_NS:
                csv.flush()
                last_flush = now

    def _write_loop(self, encoder: FfmpegEncoder) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            if self._writer_failed.is_set():
                continue  # drain
            try:
                mv = memoryview(np.ascontiguousarray(item)).cast("B")
                while mv.nbytes:
                    n = encoder._proc.stdin.write(mv)  # type: ignore[union-attr]
                    if n is None or n <= 0:
                        raise BrokenPipeError("short write to ffmpeg")
                    mv = mv[n:]
                encoder.frames_written += 1
            except (BrokenPipeError, OSError, ValueError):
                log.exception("writing to ffmpeg failed")
                self._writer_failed.set()

    def _finish_writer(self) -> None:
        if self._writer is None:
            return
        while self._writer.is_alive():
            try:
                self._queue.put(None, timeout=0.5)
                break
            except queue.Full:
                continue
        self._writer.join(timeout=120)
        self._writer = None
