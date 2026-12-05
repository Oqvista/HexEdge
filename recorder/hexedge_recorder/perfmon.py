"""Performance monitor: does live analysis cost the game frames?

Samples once per second, all the time the app runs. While recording, every
sample is also appended to ``<session>/perf.jsonl``. At Stop,
``perf_summary.json`` compares the seconds when live analysis was busy with
the seconds when it was idle.

Sources (nothing is installed, nothing touches the game):

* **Game FPS** = desktop updates per second, from DXGI desktop duplication
  (``AccumulatedFrames``, counted by the capture that runs anyway). For a
  borderless game this is the frame rate you see, **capped at the monitor's
  refresh rate**. A drop below the cap is visible; a drop from, say, 200 to
  160 FPS while the screen shows 143 is not. Only while recording (dxcam).
* **GPU total** (load, VRAM, temperature, power, clock, throttle reasons): a
  long-running ``nvidia-smi --query-gpu ... -lms 1000`` at below-normal priority.
* **GPU per process** (3D / Compute / VideoEncode / Copy load, VRAM): the
  Windows counters Task Manager uses (:mod:`.perf_counters`).
* **CPU and RAM per process:** psutil. CPU is % of the whole machine (all cores).

Processes tracked: the game (``analysis.game_process``), this app, the OCR
worker, the encoder (ffmpeg, NVENC), the desktop compositor (dwm.exe), plus
the three other busiest GPU users (e.g. an animated wallpaper).

"Busy" = share of the second the live OCR thread spent on a view (OCR
request, parsing, units, export), plus writing view images.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any, Callable, IO

import psutil

log = logging.getLogger(__name__)

NVSMI_FIELDS = {"utilization.gpu": "util", "utilization.memory": "mem_util", "memory.used": "vram_used_mb",
                "memory.total": "vram_total_mb", "temperature.gpu": "temp_c", "power.draw": "power_w",
                "clocks.gr": "clock_mhz", "clocks_event_reasons.active": "throttle"}
#: nvidia-smi clock event reason bits (idle and application-clock settings left out)
THROTTLE_BITS = {0x4: "power_cap", 0x8: "hw_slowdown", 0x20: "sw_thermal", 0x40: "hw_thermal", 0x80: "power_brake"}
_NO_WINDOW = 0x08000000
_BELOW_NORMAL = 0x00004000
BUSY_MIN = 0.25           # a second counts as "analysis busy" from this share on
IDLE_MAX = 0.02           # ... and as "idle" below this


class NvidiaSmi:
    """One ``nvidia-smi -lms 1000`` process; :meth:`latest` is its most recent reading (or None)."""

    def __init__(self) -> None:
        self._latest: dict[str, Any] | None = None
        self._proc: subprocess.Popen[str] | None = None
        try:
            self._proc = subprocess.Popen(
                ["nvidia-smi", f"--query-gpu={','.join(NVSMI_FIELDS)}", "--format=csv,noheader,nounits", "-lms", "1000"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
                creationflags=(_NO_WINDOW | _BELOW_NORMAL) if os.name == "nt" else 0)
        except OSError:
            log.info("nvidia-smi not available; GPU totals come from the Windows counters only")
            return
        threading.Thread(target=self._read, name="nvidia-smi", daemon=True).start()

    def _read(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != len(NVSMI_FIELDS):
                continue
            out: dict[str, Any] = {}
            for (field, key), v in zip(NVSMI_FIELDS.items(), parts):
                if key == "throttle":
                    try:
                        bits = int(v, 16)
                        out[key] = [n for b, n in THROTTLE_BITS.items() if bits & b]
                    except ValueError:
                        out[key] = None
                    continue
                try:
                    out[key] = float(v)
                except ValueError:
                    out[key] = None
            self._latest = out

    def latest(self) -> dict[str, Any] | None:
        return self._latest

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.kill()


class _Procs:
    """psutil handles that keep their CPU-time baseline between samples."""

    def __init__(self) -> None:
        self._h: dict[int, psutil.Process] = {}
        self.ncpu = psutil.cpu_count() or 1

    def tree(self, pid: int) -> list[int]:
        """``pid`` and all its descendants. A venv's python.exe on Windows is only a launcher: the real
        interpreter is its child (measured 2026-11-28: the OCR worker's launcher had 0 % CPU and no GPU,
        its child ran OCR at 30 % GPU)."""
        try:
            return [pid] + [c.pid for c in psutil.Process(pid).children(recursive=True)]
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return [pid]

    def stats(self, pids: list[int]) -> dict[str, Any] | None:
        """CPU (% of the machine) and RAM summed over ``pids``; None if none of them exists."""
        cpu, ram, alive = 0.0, 0, False
        for pid in pids:
            try:
                p = self._h.get(pid)
                if p is None:
                    p = self._h[pid] = psutil.Process(pid)
                    p.cpu_percent(None)       # baseline; the first reading would be 0
                cpu += p.cpu_percent(None)
                ram += p.memory_info().rss
                alive = True
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                self._h.pop(pid, None)
        if not alive:
            return None
        return {"pid": pids[0], "pids": pids, "cpu": round(cpu / self.ncpu, 1), "ram_mb": round(ram / 1e6)}


def _find(setting: str) -> int | None:
    from .gameproc import find_game

    return find_game(setting)


class PerfMonitor:
    """Samples once per second on its own thread. Thread-safe readers: :meth:`recent`, :meth:`wait_newer`."""

    def __init__(self, cfg: Any, manager: Any, ocr_pid: Callable[[], int | None], interval: float = 1.0,
                 keep: int = 900, gpu_counters: Any = None, nvsmi: Any = None):
        self.cfg, self.manager, self._ocr_pid = cfg, manager, ocr_pid
        self.interval = interval
        self._buf: deque[dict[str, Any]] = deque(maxlen=keep)
        self._cv = threading.Condition()
        self._stop = threading.Event()
        self._procs = _Procs()
        self._gpu = gpu_counters
        self._nvsmi = nvsmi
        self._pids: dict[str, int | None] = {}
        self._pid_check = 0.0
        self._prev: dict[str, Any] = {}
        self._session: str | None = None
        self._file: IO[str] | None = None
        self._session_samples: list[dict[str, Any]] = []
        self.error: str | None = None
        self._thread = threading.Thread(target=self._run, name="perfmon", daemon=True)

    def start(self) -> "PerfMonitor":
        if self._gpu is None:
            try:
                from .perf_counters import GpuCounters

                self._gpu = GpuCounters()
            except Exception as e:
                log.warning("per-process GPU counters unavailable: %s", e)
        if self._nvsmi is None:
            self._nvsmi = NvidiaSmi()
        psutil.cpu_percent(None)
        self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        self._end_session()
        if self._nvsmi is not None and hasattr(self._nvsmi, "close"):
            self._nvsmi.close()
        if self._gpu is not None and hasattr(self._gpu, "close"):
            self._gpu.close()

    # -- readers ----------------------------------------------------------------
    def recent(self, since: float = 0.0) -> list[dict[str, Any]]:
        with self._cv:
            return [s for s in self._buf if s["t"] > since]

    def wait_newer(self, since: float, timeout: float) -> list[dict[str, Any]]:
        with self._cv:
            self._cv.wait_for(lambda: bool(self._buf) and self._buf[-1]["t"] > since, timeout)
            return [s for s in self._buf if s["t"] > since]

    # -- sampling -----------------------------------------------------------------
    def _run(self) -> None:
        next_t = time.monotonic()
        while not self._stop.is_set():
            next_t += self.interval
            try:
                s = self.sample()
                self._record(s)
            except Exception as e:   # never let the monitor take anything down
                self.error = f"{type(e).__name__}: {e}"
                log.exception("perf sample failed")
            self._stop.wait(max(0.0, next_t - time.monotonic()))

    def _track_pids(self, sess: Any) -> dict[str, int | None]:
        now = time.monotonic()
        if now - self._pid_check > 5 or not self._pids.get("game"):
            self._pid_check = now
            self._pids["game"] = _find(self.cfg.analysis.game_process)
            self._pids["dwm"] = self._pids.get("dwm") or _find("dwm.exe")
        self._pids["recorder"] = os.getpid()
        self._pids["ocr_worker"] = self._ocr_pid()
        self._pids["encoder"] = getattr(getattr(sess, "recorder", None), "encoder_pid", None) if sess else None
        return self._pids

    def sample(self) -> dict[str, Any]:
        now_m = time.monotonic()
        sess = self.manager.active
        pids = self._track_pids(sess)
        gpu_pp = self._gpu.sample() if self._gpu is not None else {}
        procs: dict[str, Any] = {}
        tracked: set[int] = set()
        for role, pid in pids.items():
            if not pid:
                continue
            # the OCR worker is a process tree (venv launcher + interpreter); this app's own children are the
            # worker and the encoder, which are reported separately, so it stays a single process
            group = self._procs.tree(pid) if role in ("ocr_worker", "game") else [pid]
            st = self._procs.stats(group)
            if st is None:
                continue
            tracked.update(group)
            engines: dict[str, float] = {}
            vram = 0.0
            for p in group:
                g = gpu_pp.get(p, {})
                for k, v in (g.get("engines") or {}).items():
                    engines[k] = min(100.0, engines.get(k, 0.0) + v)
                vram += g.get("vram_mb", 0.0)
            st["gpu"] = {k: round(v, 1) for k, v in engines.items() if v >= 0.05}
            st["vram_mb"] = round(vram)
            procs[role] = st
        others = sorted(((pid, max((g.get("engines") or {}).values() or [0.0])) for pid, g in gpu_pp.items()
                         if pid not in tracked), key=lambda t: -t[1])[:3]
        other_gpu = []
        for pid, load in others:
            if load < 1.0:
                continue
            try:
                other_gpu.append({"name": psutil.Process(pid).name(), "pid": pid, "gpu": round(load, 1)})
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        dt = now_m - self._prev.get("t_m", now_m - self.interval) or self.interval
        fps = cap = live = None
        if sess is not None:
            rec = sess.recorder
            frames = rec.desktop_frames
            if frames is not None and self._prev.get("session") == sess.id and self._prev.get("desktop") is not None:
                fps = round((frames - self._prev["desktop"]) / dt, 1)
            snap = rec.snapshot()
            cap = {"fps": snap["fps"], "drops": snap["dropped"] - (self._prev.get("drops") or 0)
                   if self._prev.get("session") == sess.id else 0}
            la = sess.live
            if la is not None:
                same = self._prev.get("session") == sess.id
                busy = (la.busy_ns - self._prev.get("busy_ns", la.busy_ns)) / 1e9 / dt if same else 0.0
                write = (la.write_ns - self._prev.get("write_ns", la.write_ns)) / 1e9 / dt if same else 0.0
                st = la.stats()
                live = {"busy": round(min(1.0, busy), 3), "write": round(min(1.0, write), 3), "ocr": st["ocr"],
                        "queued": st["ocr_queued"], "views": st["views"], "ocr_done": st["ocr_done"],
                        "last_view_ms": la.last_view_ms}
                self._prev.update(busy_ns=la.busy_ns, write_ns=la.write_ns)
            self._prev.update(session=sess.id, desktop=frames, drops=snap["dropped"])
        else:
            self._prev.update(session=None, desktop=None)
        self._prev["t_m"] = now_m
        cpu = psutil.cpu_percent(None, percpu=True)
        return {"t": round(time.time(), 3), "wall": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "session": sess.id if sess is not None else None, "game_running": "game" in procs,
                "fps": fps, "capture": cap, "live": live,
                "gpu": self._nvsmi.latest() if self._nvsmi is not None else None,
                "cpu": {"total": round(sum(cpu) / len(cpu), 1), "max_core": round(max(cpu), 1)},
                "procs": procs, "other_gpu": other_gpu}

    def _record(self, s: dict[str, Any]) -> None:
        with self._cv:
            self._buf.append(s)
            self._cv.notify_all()
        if s["session"] != self._session:
            self._end_session()
            if s["session"] is not None:
                self._session = s["session"]
                self._file = (self.cfg.sessions_dir / s["session"] / "perf.jsonl").open("a", encoding="utf-8")
                self._session_samples = []
        if self._file is not None:
            self._file.write(json.dumps(s, separators=(",", ":")) + "\n")
            self._file.flush()
            self._session_samples.append(s)

    def _end_session(self) -> None:
        if self._file is None:
            return
        self._file.close()
        self._file = None
        sid, samples = self._session, self._session_samples
        self._session, self._session_samples = None, []
        try:
            summary = summarize(samples)
            p = self.cfg.sessions_dir / sid / "perf_summary.json"
            p.write_text(json.dumps(summary, indent=1), encoding="utf-8")
            log.info("perf summary %s: %s", sid, summary.get("verdict"))
        except Exception:
            log.exception("perf summary failed for %s", sid)


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------

def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, max(0, int(round(q / 100 * (len(xs) - 1)))))], 1)


def proc_gpu(s: dict[str, Any], role: str) -> float | None:
    """A process's GPU load in one sample: its busiest engine, like Task Manager (None if not running)."""
    p = (s.get("procs") or {}).get(role)
    if p is None:
        return None
    return max((p.get("gpu") or {}).values() or [0.0])


def _group(samples: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not samples:
        return None
    get = lambda f: [v for v in (f(s) for s in samples) if v is not None]  # noqa: E731
    fps = get(lambda s: s.get("fps"))
    util = get(lambda s: (s.get("gpu") or {}).get("util"))
    return {
        "seconds": len(samples),
        "fps": {"median": _pct(fps, 50), "p10": _pct(fps, 10), "p5": _pct(fps, 5), "p1": _pct(fps, 1),
                "min": min(fps) if fps else None},
        "gpu_util": {"median": _pct(util, 50), "p95": _pct(util, 95)},
        "gpu_saturated_share": round(sum(u >= 95 for u in util) / len(util), 3) if util else None,
        "game_gpu": {"median": _pct(get(lambda s: proc_gpu(s, "game")), 50)},
        "ocr_worker_gpu": {"median": _pct(get(lambda s: proc_gpu(s, "ocr_worker")), 50),
                           "p95": _pct(get(lambda s: proc_gpu(s, "ocr_worker")), 95)},
        "cpu_total": {"median": _pct(get(lambda s: (s.get("cpu") or {}).get("total")), 50),
                      "p95": _pct(get(lambda s: (s.get("cpu") or {}).get("total")), 95)},
        "game_cpu": {"median": _pct(get(lambda s: ((s.get("procs") or {}).get("game") or {}).get("cpu")), 50)},
    }


def summarize(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Busy vs idle comparison over the seconds the game ran (and FPS was measured)."""
    in_game = [s for s in samples if s.get("game_running") and s.get("fps") is not None]
    busy = [s for s in in_game if s.get("live") and s["live"]["busy"] + s["live"]["write"] >= BUSY_MIN]
    idle = [s for s in in_game if s.get("live") is None or s["live"]["busy"] + s["live"]["write"] < IDLE_MAX]
    b, i = _group(busy), _group(idle)
    cap = _pct([s["fps"] for s in idle], 95) if idle else None
    verdict = "not enough data (needs the game running while recording, with live analysis)"
    delta = None
    if b and i and b["fps"]["median"] is not None and i["fps"]["median"] is not None and b["seconds"] >= 10:
        delta = {"median": round(b["fps"]["median"] - i["fps"]["median"], 1),
                 "p5": round((b["fps"]["p5"] or 0) - (i["fps"]["p5"] or 0), 1)}
        rel = -delta["p5"] / max(i["fps"]["p5"] or 1, 1)
        if rel <= 0.05 and -delta["median"] / max(i["fps"]["median"], 1) <= 0.03:
            verdict = "no measurable FPS cost: busy and idle seconds look the same"
        elif rel <= 0.15:
            verdict = "small FPS cost while live analysis runs"
        else:
            verdict = "clear FPS cost while live analysis runs"
    others: dict[str, list[float]] = {}
    for s in in_game:
        for o in s.get("other_gpu") or []:
            others.setdefault(o["name"], []).append(o["gpu"])
    temps = [s["gpu"]["temp_c"] for s in in_game if s.get("gpu") and s["gpu"].get("temp_c") is not None]
    throttle: dict[str, int] = {}
    for s in in_game:
        for r in (s.get("gpu") or {}).get("throttle") or []:
            throttle[r] = throttle.get(r, 0) + 1
    return {
        "seconds": {"total": len(samples), "in_game": len(in_game), "busy": len(busy), "idle": len(idle)},
        "busy": b, "idle": i, "fps_delta_busy_minus_idle": delta,
        "refresh_cap_estimate": cap, "verdict": verdict,
        "caveats": ["FPS = desktop updates per second, capped at the monitor refresh rate: drops below the cap "
                    "are visible, drops above it are not",
                    "busy seconds are mostly scouting bursts (board switches); compare with a game recorded with "
                    "[live] enabled = false for a clean baseline"],
        "capture_drops": sum((s.get("capture") or {}).get("drops", 0) for s in samples),
        "gpu_temp_c": {"median": _pct(temps, 50), "max": max(temps) if temps else None},
        "gpu_throttle_seconds": throttle,
        "other_gpu_users": {n: {"seconds": len(v), "median_load": round(median(v), 1)}
                            for n, v in sorted(others.items(), key=lambda kv: -len(kv[1]))[:5]},
    }


def load_samples(session_dir: Path) -> list[dict[str, Any]]:
    p = session_dir / "perf.jsonl"
    out = []
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out
