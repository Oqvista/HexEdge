"""Frame-accurate random access to a session's CFR video via PyAV.

The recorder writes constant-frame-rate H.264 without B-frames, so a frame's
index is ``round(pts * time_base * fps)`` and row *i* of ``frames.csv`` is
video frame *i*. Seeking jumps to the keyframe at or before the target (GOP =
2 s) and decodes forward.
"""

from __future__ import annotations

import csv
import threading
from pathlib import Path
from typing import Iterator, Literal

import numpy as np

Fmt = Literal["luma", "bgr24"]


def load_frame_times(session_dir: Path) -> np.ndarray:
    """``t_ns`` per frame index from frames.csv (int64)."""
    with (session_dir / "frames.csv").open(encoding="ascii") as f:
        return np.asarray([int(r["t_ns"]) for r in csv.DictReader(f)], dtype=np.int64)


class VideoReader:
    """Sequential/seeking reader that yields ``(frame_idx, ndarray)``."""

    def __init__(self, path: Path, fps: int, threads: bool = True):
        import av

        self.path = path
        self.fps = fps
        self._c = av.open(str(path))
        self._s = self._c.streams.video[0]
        if threads:
            self._s.thread_type = "AUTO"
        self._tb = self._s.time_base
        self.width = self._s.codec_context.width
        self.height = self._s.codec_context.height
        self._gen: Iterator | None = None
        self._next_idx: int | None = None  # index the open decode generator will yield next

    def close(self) -> None:
        self._gen = None
        self._c.close()

    def __enter__(self) -> "VideoReader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _index(self, frame) -> int:
        return int(round(float(frame.pts * self._tb) * self.fps))

    @staticmethod
    def _convert(frame, fmt: Fmt) -> np.ndarray:
        if fmt == "luma":
            # yuv420p/yuv444p: plane 0 is luma, i.e. greyscale, no colour conversion needed
            p = frame.planes[0]
            arr = np.frombuffer(p, np.uint8).reshape(frame.height, p.line_size)
            return arr[:, : frame.width]
        return frame.to_ndarray(format="bgr24")

    def _seek(self, idx: int) -> None:
        self._c.seek(int(idx / self.fps / self._tb), stream=self._s, backward=True, any_frame=False)
        self._gen = self._c.decode(self._s)
        self._next_idx = None

    def iter_range(self, f0: int, f1: int, fmt: Fmt = "luma", max_forward: int = 60) -> Iterator[tuple[int, np.ndarray]]:
        """Yield frames ``f0..f1`` inclusive. Reuses the open decoder if ``f0`` is close ahead."""
        if f1 < f0:
            return
        if self._gen is None or self._next_idx is None or not (self._next_idx <= f0 <= self._next_idx + max_forward):
            self._seek(f0)
        assert self._gen is not None
        for frame in self._gen:
            idx = self._index(frame)
            self._next_idx = idx + 1
            if idx < f0:
                continue
            if idx > f1:
                # we decoded one frame too many; the next call must re-seek to get it back
                self._gen = None
                self._next_idx = None
                return
            yield idx, self._convert(frame, fmt)
            if idx == f1:
                return
        self._gen = None

    def read(self, idx: int, fmt: Fmt = "bgr24") -> np.ndarray:
        """Decode exactly frame ``idx``."""
        for i, arr in self.iter_range(idx, idx, fmt):
            if i == idx:
                return arr.copy() if fmt == "luma" else arr
        raise IndexError(f"frame {idx} not found in {self.path.name}")


class FrameCache:
    """One open reader at a time, shared by API requests (PyAV containers aren't thread-safe)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._key: Path | None = None
        self._reader: VideoReader | None = None

    def read(self, session_dir: Path, fps: int, idx: int) -> np.ndarray:
        with self._lock:
            if self._key != session_dir or self._reader is None:
                self._close_locked()
                self._reader = VideoReader(session_dir / "video.mp4", fps)
                self._key = session_dir
            return self._reader.read(idx)

    def close(self, session_dir: Path | None = None) -> None:
        """Close the reader (only if it belongs to ``session_dir``, when given)."""
        with self._lock:
            if session_dir is None or self._key == session_dir:
                self._close_locked()

    def _close_locked(self) -> None:
        if self._reader is not None:
            self._reader.close()
        self._reader, self._key = None, None
