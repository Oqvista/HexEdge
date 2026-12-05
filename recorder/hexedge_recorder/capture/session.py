"""Recording sessions: start/stop, session directory, manifest, crash-safe flushing.

A session directory contains::

    manifest.json   # written at start, refreshed every few seconds, finalized at stop
    video.mp4       # fragmented H.264, CFR
    frames.csv      # frame_idx,t_ns,present_ns,dup
    events.jsonl    # {t_ns, key, action} for mapped keys only
    ffmpeg.log      # encoder warnings

The status payload (:meth:`SessionManager.status`) carries recording health
and counts only. Live analysis results go to the live feed
(``export/live.jsonl``, see :mod:`..store.live_feed`), not into the status.

Auto-stop: if ``live.auto_stop_on_game_exit`` is set and the game process ran
during the recording, the recording stops once the game has been gone for
``live.game_exit_grace_s``, so the post-game export starts without a Stop press.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, Any, Callable

from .. import __version__
from ..clock import ClockAnchor, now_ns
from ..config import BOARD_ACTIONS, AppConfig
from ..gameproc import game_running
from .keys import KeyEvent
from .screen import FrameSource, ScreenRecorder, capture_size

log = logging.getLogger(__name__)

SESSION_ID_RE = re.compile(r"^\d{8}-\d{6}(?:-\d+)?$")
#: Exact set of fields the status payload may contain (rule 3). Tested.
#: ``live`` carries counts only (views picked / OCR'd), never game data.
STATUS_FIELDS = frozenset({"state", "elapsed_s", "fps", "dropped_frames", "key_count", "last_key", "warnings", "error",
                           "live"})
MANIFEST_REFRESH_S = 5.0
NO_KEYS_WARNING_S = 60.0
HARD_STOP_FREE_GB = 1.0


def atomic_write_json(path: Path, data: Any) -> None:
    """Write JSON via a temp file + rename so a crash never leaves a half-written file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def free_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / 1e9


def load_profile_resolution(cfg: AppConfig) -> tuple[int, int] | None:
    """Resolution of the active calibration profile, or None if there is none."""
    from ..analysis.calibrate import active_profile_id

    pid = active_profile_id(cfg)
    if not pid:
        return None
    p = cfg.calibration_dir / f"{pid}.json"
    if not p.exists():
        return None
    try:
        res = json.loads(p.read_text(encoding="utf-8")).get("resolution")
        return (int(res[0]), int(res[1])) if res else None
    except (OSError, ValueError, TypeError, IndexError):
        return None


def _active_profile_id(cfg: AppConfig) -> str | None:
    from ..analysis.calibrate import active_profile_id

    return active_profile_id(cfg)


class RecordingSession:
    """One recording: owns the ScreenRecorder and the events file."""

    def __init__(self, cfg: AppConfig, session_dir: Path, source_factory: Callable[[], FrameSource] | None):
        self.cfg = cfg
        self.dir = session_dir
        self.id = session_dir.name
        self.anchor = ClockAnchor.capture()
        self.recorder = ScreenRecorder(session_dir, cfg, source_factory)
        self.key_count = 0
        self.last_key: str | None = None
        self.status = "recording"
        self.stopped_wall: datetime | None = None
        self.stop_ns: int | None = None
        #: user | hotkey | abort | game_exited | capture_error | disk_full | app_shutdown
        self.stop_reason: str | None = None
        self.game_seen = False                  # the game process ran during this recording
        self.game_gone_since: float | None = None
        self.live: Any = None    # LiveAnalyzer, if live analysis is enabled
        self._events: IO[str] | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=False)
        self._events = (self.dir / "events.jsonl").open("w", encoding="utf-8", newline="\n")
        self.write_manifest()
        self.recorder.start()
        self.write_manifest()

    def record_key(self, ev: KeyEvent) -> None:
        with self._lock:
            if self._events is None:
                return
            self._events.write(json.dumps(ev.to_json()) + "\n")
            self.key_count += 1
            self.last_key = ev.key
        if self.live is not None and ev.action in BOARD_ACTIONS:
            self.live.on_key(ev)

    def flush(self) -> None:
        with self._lock:
            if self._events is not None:
                self._events.flush()
                os.fsync(self._events.fileno())

    def stop(self, status: str = "complete", reason: str | None = None) -> None:
        self.stop_ns = now_ns()
        self.stopped_wall = datetime.now(timezone.utc)
        self.stop_reason = reason
        self.recorder.stop()
        with self._lock:
            if self._events is not None:
                self._events.flush()
                self._events.close()
                self._events = None
        if self.recorder.error and status == "complete":
            status = "failed"
        self.status = status
        self.write_manifest()

    def elapsed_s(self) -> float:
        end = self.stop_ns or now_ns()
        return (end - self.anchor.t0_ns) / 1e9

    def manifest(self) -> dict[str, Any]:
        snap = self.recorder.snapshot()
        frames = snap["frames"]
        expected = frames + snap["dropped"]
        return {
            "app": "hexedge-recorder",
            "app_version": __version__,
            "session_id": self.id,
            "status": self.status,
            "t0_ns": self.anchor.t0_ns,
            "t0_wall": self.anchor.wall_iso,
            "stopped_wall": self.stopped_wall.isoformat(timespec="milliseconds") if self.stopped_wall else None,
            "stop_reason": self.stop_reason,
            "duration_s": round(self.elapsed_s(), 3),
            "resolution": [self.recorder.width, self.recorder.height],
            "fps": self.cfg.capture.fps,
            "monitor": self.cfg.capture.monitor,
            "capture_backend": self.recorder.backend,
            "encoder": self.recorder.encoder_name,
            "frame_count": frames,
            "duplicate_frames": snap["duplicates"],
            "dropped_frames": {
                "queue_full": snap["dropped_queue"],
                "missed_ticks": snap["missed_ticks"],
                "total": snap["dropped"],
                "percent": round(100.0 * snap["dropped"] / expected, 3) if expected else 0.0,
            },
            "key_count": self.key_count,
            "keymap": self.cfg.keys.keymap(),
            "calibration_profile": _active_profile_id(self.cfg),
            "error": self.recorder.error,
            "config": self.cfg.snapshot(),  # contains no secrets: the API key is env-only
        }

    def write_manifest(self) -> None:
        atomic_write_json(self.dir / "manifest.json", self.manifest())


class SessionManager:
    """Owns at most one active recording. Thread-safe; driven by the API and hotkeys."""

    def __init__(self, cfg: AppConfig, source_factory: Callable[[], FrameSource] | None = None,
                 live_factory: Callable[["RecordingSession"], Any] | None = None,
                 on_stopped: Callable[[Path], None] | None = None,
                 game_probe: Callable[[], bool] | None = None):
        self.cfg = cfg
        self.source_factory = source_factory
        self.live_factory = live_factory
        self.on_stopped = on_stopped
        self.game_probe = game_probe or (lambda: game_running(cfg.analysis.game_process))
        self.active: RecordingSession | None = None
        self.last_error: str | None = None
        self._lock = threading.RLock()
        self._stop_flusher = threading.Event()
        self._flusher: threading.Thread | None = None
        self.cfg.sessions_dir.mkdir(parents=True, exist_ok=True)

    # -- control -------------------------------------------------------------
    @property
    def recording(self) -> bool:
        return self.active is not None

    def start(self) -> RecordingSession:
        with self._lock:
            if self.active is not None:
                return self.active
            self.last_error = None
            if free_gb(self.cfg.sessions_dir) < HARD_STOP_FREE_GB:
                self.last_error = f"less than {HARD_STOP_FREE_GB:g} GB free; refusing to record"
                raise RuntimeError(self.last_error)
            sess = RecordingSession(self.cfg, self._new_session_dir(), self.source_factory)
            try:
                sess.start()
            except Exception as e:
                self.last_error = f"could not start recording: {e}"
                log.exception("start failed")
                sess.status = "failed"
                try:
                    sess.recorder.stop()
                    sess.write_manifest()
                except Exception:
                    log.exception("cleanup after failed start")
                raise RuntimeError(self.last_error) from e
            if self.live_factory is not None:
                try:
                    sess.live = self.live_factory(sess)
                    sess.recorder.frame_hook = sess.live.on_frame
                except Exception:
                    log.exception("live analysis could not start; the session is analysed after Stop instead")
                    sess.live = None
            self.active = sess
            self._stop_flusher.clear()
            self._flusher = threading.Thread(target=self._flush_loop, args=(sess,), name="session-flush",
                                             daemon=True)
            self._flusher.start()
            log.info("recording started: session %s (%dx%d, %s, %s)", sess.id, sess.recorder.width,
                     sess.recorder.height, sess.recorder.backend, sess.recorder.encoder_name)
            return sess

    def stop(self, status: str = "complete", reason: str = "user") -> RecordingSession | None:
        with self._lock:
            sess = self.active
            if sess is None:
                return None
            self._stop_flusher.set()
            if self._flusher is not None and self._flusher is not threading.current_thread():
                self._flusher.join(timeout=10)
            self._flusher = None
            sess.stop(status, reason)
            self.active = None
            threading.Thread(target=self._after_stop, args=(sess,), name="after-stop", daemon=True).start()
            log.info("recording stopped (%s): session %s status=%s frames=%s drops=%s keys=%s", reason, sess.id,
                     sess.status, sess.recorder.stats.frames, sess.recorder.stats.dropped, sess.key_count)
            return sess

    def _after_stop(self, sess: RecordingSession) -> None:
        """Finish live analysis (drain OCR, close the feed), then hand the session to the post-game pipeline."""
        try:
            if sess.live is not None:
                sess.live.finish(sess.stop_reason)
            if self.on_stopped is not None and sess.status == "complete":
                self.on_stopped(sess.dir)
        except Exception:
            log.exception("post-stop processing failed for %s", sess.id)

    def toggle(self) -> None:
        if self.recording:
            self.stop(reason="hotkey")
        else:
            try:
                self.start()
            except RuntimeError:
                pass  # surfaced via status()

    def on_key(self, ev: KeyEvent) -> None:
        """Dispatcher-thread handler for mapped keys."""
        sess = self.active
        if ev.action == "start_stop":
            if sess is not None:
                sess.record_key(ev)
            self.toggle()
            return
        if ev.action == "abort":
            if sess is not None:
                sess.record_key(ev)
                self.stop(status="aborted", reason="abort")
            return
        if sess is not None:
            sess.record_key(ev)

    def shutdown(self) -> None:
        """Stop cleanly on app shutdown."""
        if self.recording:
            log.info("app shutdown: stopping active recording")
            self.stop(reason="app_shutdown")

    # -- status (rule 3) -------------------------------------------------------
    def status(self) -> dict[str, Any]:
        sess = self.active
        warnings = self.idle_warnings() if sess is None else self._recording_warnings(sess)
        if sess is None:
            payload = {"state": "idle", "elapsed_s": 0.0, "fps": 0.0, "dropped_frames": 0,
                       "key_count": 0, "last_key": None, "warnings": warnings, "error": self.last_error, "live": None}
        else:
            snap = sess.recorder.snapshot()
            payload = {"state": "recording", "elapsed_s": round(sess.elapsed_s(), 1), "fps": snap["fps"],
                       "dropped_frames": snap["dropped"], "key_count": sess.key_count, "last_key": sess.last_key,
                       "warnings": warnings, "error": sess.recorder.error,
                       "live": sess.live.stats() if sess.live is not None else None}
        assert set(payload) == STATUS_FIELDS
        return payload

    def idle_warnings(self) -> list[str]:
        w: list[str] = []
        try:
            gb = free_gb(self.cfg.sessions_dir)
            if gb < self.cfg.storage.min_free_gb:
                w.append(f"Low disk space: {gb:.1f} GB free (< {self.cfg.storage.min_free_gb:g} GB).")
        except OSError:
            pass
        prof = load_profile_resolution(self.cfg)
        if prof is None:
            w.append("No calibration profile yet (expected before M2: record first, calibrate on that footage).")
        else:
            size = capture_size(self.cfg)
            if size is not None and tuple(size) != tuple(prof):
                w.append(f"Resolution mismatch: capture is {size[0]}x{size[1]}, "
                         f"calibration profile is {prof[0]}x{prof[1]}.")
        return w

    def _recording_warnings(self, sess: RecordingSession) -> list[str]:
        w = self.idle_warnings()
        if sess.key_count == 0 and sess.elapsed_s() > NO_KEYS_WARNING_S:
            w.append(f"No key events in the first {NO_KEYS_WARNING_S:.0f} s. Is the keyboard hook working "
                     f"while TFT has focus? (next_board = '{self.cfg.keys.next_board}')")
        res = load_profile_resolution(self.cfg)
        if res is not None and sess.recorder.width and (sess.recorder.width, sess.recorder.height) != res:
            msg = f"Resolution mismatch: recording {sess.recorder.width}x{sess.recorder.height}, profile {res[0]}x{res[1]}."
            if msg not in w:
                w.append(msg)
        return w

    # -- internals -------------------------------------------------------------
    def _new_session_dir(self) -> Path:
        base = datetime.now().strftime("%Y%m%d-%H%M%S")
        d = self.cfg.sessions_dir / base
        i = 1
        while d.exists():
            d = self.cfg.sessions_dir / f"{base}-{i}"
            i += 1
        return d

    def game_exited(self, sess: RecordingSession, now: float) -> bool:
        """Auto-stop check: True once the game ran during this recording and has been gone for the grace period."""
        if not self.cfg.live.auto_stop_on_game_exit:
            return False
        if self.game_probe():
            sess.game_seen, sess.game_gone_since = True, None
            return False
        if not sess.game_seen:
            return False            # a desktop test, or the game hasn't started yet
        if sess.game_gone_since is None:
            sess.game_gone_since = now
        return now - sess.game_gone_since >= self.cfg.live.game_exit_grace_s

    def _flush_loop(self, sess: RecordingSession) -> None:
        while not self._stop_flusher.wait(MANIFEST_REFRESH_S):
            try:
                sess.flush()
                sess.write_manifest()
                if sess.recorder.error or not sess.recorder.running:
                    log.error("capture stopped unexpectedly: %s", sess.recorder.error)
                    threading.Thread(target=self.stop, args=("failed", "capture_error"), daemon=True).start()
                    return
                if free_gb(sess.dir) < HARD_STOP_FREE_GB:
                    log.error("disk almost full; stopping recording")
                    threading.Thread(target=self.stop, kwargs={"reason": "disk_full"}, daemon=True).start()
                    return
                if self.game_exited(sess, time.monotonic()):
                    log.info("the game has exited; stopping the recording")
                    threading.Thread(target=self.stop, kwargs={"reason": "game_exited"}, daemon=True).start()
                    return
            except Exception:
                log.exception("periodic flush failed")


# -- session store helpers (used by the API) ------------------------------------

def valid_session_id(sid: str) -> bool:
    return bool(SESSION_ID_RE.match(sid))


def read_manifest(session_dir: Path) -> dict[str, Any] | None:
    p = session_dir / "manifest.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def count_frames_csv(path: Path) -> int:
    try:
        with path.open("r", encoding="ascii") as f:
            return max(0, sum(1 for _ in f) - 1)
    except OSError:
        return 0


def recover_interrupted(cfg: AppConfig) -> list[str]:
    """Mark sessions left in ``recording`` state by a crash as ``interrupted``."""
    fixed = []
    if not cfg.sessions_dir.exists():
        return fixed
    for d in sorted(cfg.sessions_dir.iterdir()):
        if not d.is_dir() or not valid_session_id(d.name):
            continue
        m = read_manifest(d)
        if m and m.get("status") == "recording":
            m["status"] = "interrupted"
            m["frame_count"] = count_frames_csv(d / "frames.csv")
            try:
                with (d / "events.jsonl").open("r", encoding="utf-8") as f:
                    m["key_count"] = sum(1 for line in f if line.strip())
            except OSError:
                pass
            atomic_write_json(d / "manifest.json", m)
            fixed.append(d.name)
            log.warning("session %s was interrupted (crash?); marked as interrupted", d.name)
    return fixed
