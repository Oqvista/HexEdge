"""H.264 constant-frame-rate encoder: raw BGRA frames piped into a bundled ffmpeg.

ffmpeg runs as a separate, below-normal-priority process, so encoding never
competes with the game for the Python GIL. NVENC is used when the GPU and
driver support it, otherwise libx264 ``veryfast``. The MP4 is fragmented at
every keyframe, so a crash leaves a playable file that is missing at most one
GOP.
"""

from __future__ import annotations

import functools
import logging
import subprocess
import sys
from pathlib import Path
from typing import IO

from ..config import VideoConfig

log = logging.getLogger(__name__)

_CREATE_NO_WINDOW = 0x08000000
_BELOW_NORMAL_PRIORITY_CLASS = 0x00004000


def _popen_flags() -> int:
    return (_CREATE_NO_WINDOW | _BELOW_NORMAL_PRIORITY_CLASS) if sys.platform == "win32" else 0


@functools.cache
def ffmpeg_exe() -> str:
    """Path of the ffmpeg binary bundled with imageio-ffmpeg."""
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


@functools.cache
def encoder_works(name: str, pix_fmt: str = "yuv420p") -> bool:
    """Encode a few synthetic frames with ``name``; True if ffmpeg succeeds."""
    cmd = [
        ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "color=black:s=256x256:r=15",
        "-frames:v", "5", "-pix_fmt", pix_fmt, "-c:v", name, "-f", "null", "-",
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=30, creationflags=_popen_flags())
    except (OSError, subprocess.TimeoutExpired):
        return False
    return r.returncode == 0


def choose_encoder(cfg: VideoConfig) -> str:
    """Resolve ``cfg.encoder`` (``auto`` prefers NVENC) to a working encoder name."""
    if cfg.encoder != "auto":
        return cfg.encoder
    return "h264_nvenc" if encoder_works("h264_nvenc", cfg.pix_fmt) else "libx264"


def build_command(out: Path, width: int, height: int, fps: int, cfg: VideoConfig, encoder: str) -> list[str]:
    """ffmpeg argv for raw BGRA on stdin -> CFR H.264 fragmented MP4."""
    gop = max(1, round(cfg.gop_seconds * fps))
    cmd = [
        ffmpeg_exe(), "-hide_banner", "-nostats", "-loglevel", "warning", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{width}x{height}",
        "-framerate", str(fps), "-i", "pipe:0",
        "-an",
    ]
    if encoder == "h264_nvenc":
        cmd += ["-c:v", "h264_nvenc", "-preset", "p4", "-tune", "hq",
                "-rc", "vbr", "-cq", str(cfg.quality), "-b:v", "0"]
    elif encoder == "libx264":
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(cfg.quality)]
    else:
        raise ValueError(f"unsupported encoder {encoder!r}")
    cmd += [
        "-pix_fmt", cfg.pix_fmt,
        "-g", str(gop), "-bf", "0",          # no B-frames: decode order == display order
        "-fps_mode", "cfr", "-r", str(fps),
        "-movflags", "+frag_keyframe+empty_moov+default_base_moof",
        "-f", "mp4", str(out),
    ]
    return cmd


class FfmpegEncoder:
    """Owns one ffmpeg process. ``write`` blocks; call it from a dedicated writer thread."""

    def __init__(self, out: Path, width: int, height: int, fps: int, cfg: VideoConfig, encoder: str,
                 log_path: Path | None = None):
        self.out = out
        self.width, self.height, self.fps = width, height, fps
        self.encoder = encoder
        self._cmd = build_command(out, width, height, fps, cfg, encoder)
        self._log_path = log_path
        self._log_file: IO[bytes] | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self.frames_written = 0

    def start(self) -> None:
        stderr: int | IO[bytes] = subprocess.DEVNULL
        if self._log_path is not None:
            self._log_file = self._log_path.open("ab")
            stderr = self._log_file
        self._proc = subprocess.Popen(
            self._cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=stderr,
            bufsize=0, creationflags=_popen_flags(),
        )
        log.info("ffmpeg started: encoder=%s %dx%d@%d -> %s", self.encoder, self.width, self.height,
                 self.fps, self.out.name)

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    def write(self, frame_bgra: memoryview | bytes) -> None:
        """Write one raw BGRA frame. Raises ``BrokenPipeError`` if ffmpeg died."""
        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.write(frame_bgra)
        self.frames_written += 1

    def close(self, timeout: float = 60.0) -> int:
        """Close stdin, wait for ffmpeg to finalize the file; return its exit code."""
        rc = -1
        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
            except OSError:
                pass
            try:
                rc = self._proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                log.error("ffmpeg did not exit within %.0fs; killing it", timeout)
                self._proc.kill()
                rc = self._proc.wait()
            self._proc = None
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None
        if rc != 0:
            log.error("ffmpeg exited with code %s (see ffmpeg.log in the session)", rc)
        return rc

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None
