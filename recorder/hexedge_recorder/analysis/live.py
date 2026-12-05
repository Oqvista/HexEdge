"""Live analysis while recording: pick each board view's settled frame, OCR it, export the results at once.

User decisions: 2026-11-27, the spec's rule 3 ("no recognition during
recording") is waived for processing; 2026-11-28, every OCR/analysis result
(all players) is exported the moment it exists, not after Stop.

Flow:

* ``on_frame`` (capture thread, about 3 ms): a 160x90 grey thumbnail for the
  stability score; the full frame is kept only while a key press still needs it.
* selector thread: same rule as post-game segmentation (``segment.select_frame``),
  run once the frames up to the cut window (and, if needed, the search window)
  have arrived; writes ``views/view_NNNN.png`` + thumbnail.
* OCR thread: the shared warm worker reads the view's HUD regions; raw lines go
  to ``views/live_ocr.jsonl`` (reused post-game). The view is parsed right away
  (:mod:`.live_state`) and its records go to the live feed ``export/live.jsonl``.
* If OCR falls behind (3 slow views in a row, or a long queue), it backs off
  for ``live.backoff_s`` (doubling each time), skips the views of that time
  (the post-game stages read them) and resumes. After ``live.max_backoffs``
  back-offs it stays off for the rest of the game.
* ``finish`` (after Stop): drains the OCR queue for up to ``live.drain_s``,
  writes ``views/views.json`` (``summary.source = "live"``) and contact
  sheets, and closes the feed with ``session_end``.
"""

from __future__ import annotations

import bisect
import json
import logging
import queue
import threading
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .. import __version__
from ..config import BOARD_ACTIONS, AppConfig
from ..store.export import load_index
from ..store.live_feed import LiveFeedWriter
from .calibrate import Profile, active_profile
from .live_state import LiveInterpreter
from .ocr import OcrService, region_sizes
from .segment import SegmentParams, View, _write_view, make_contact_sheets, select_frame

log = logging.getLogger(__name__)
OCR_REGIONS = ("stage", "player_list", "traits_panel", "own_hud", "shop")


class LiveAnalyzer:
    def __init__(self, session_dir: Path, cfg: AppConfig, ocr: OcrService | None, t0_ns: int,
                 params: SegmentParams | None = None, profile: Profile | None = None,
                 t0_wall: datetime | None = None, index: dict[str, Any] | None = None):
        self.dir = session_dir
        self.cfg = cfg
        self.t0_ns = t0_ns
        self.params = params or SegmentParams()
        self.vdir = session_dir / "views"
        (self.vdir / "thumbs").mkdir(parents=True, exist_ok=True)
        self.profile = profile if profile is not None else active_profile(cfg)
        self.ocr = ocr if (cfg.live.ocr and self.profile is not None) else None
        self.t0_wall = t0_wall or datetime.now(timezone.utc)
        self.feed = LiveFeedWriter(session_dir, t0_ns, self.t0_wall)
        self.feed.emit("session_start", t0_ns, {
            "recorder_version": __version__, "t0_ns": t0_ns, "t0_wall": self.t0_wall.isoformat(timespec="milliseconds"),
            "fps": cfg.capture.fps, "calibration_profile": self.profile.id if self.profile else None,
            "ocr": self.ocr is not None})
        idx = index if index is not None else load_index(cfg)
        prof = self.profile

        def units_factory():  # type: ignore[no-untyped-def]
            from .units_stage import UnitsContext

            return UnitsContext(cfg, prof, idx, classify=cfg.classify.live, slots=False)   # type: ignore[arg-type]

        def augments_factory():  # type: ignore[no-untyped-def]
            from .augments import LiveAugments

            return LiveAugments(cfg, prof)

        from ..static_data.metatft import load as load_metatft

        self.interp = (LiveInterpreter(self.feed, prof, t0_ns, idx,
                                       units_factory=units_factory if prof is not None and prof.board else None,
                                       metatft=load_metatft(cfg),
                                       augments_factory=augments_factory if cfg.live.augments else None)
                       if self.ocr is not None and prof is not None else None)
        #: scout reminder (2026-11-30): HUD round timer read from the frames, chime + ``round_clock`` record
        self.clock = None
        rc = cfg.scout_reminder
        if rc.enabled and prof is not None and "stage" in prof.regions:
            try:
                from ..notify import make_chime
                from .round_clock import RoundClock

                chime = make_chime(cfg.cache_dir, rc.sound_file, rc.volume) if rc.sound else None
                self.clock = RoundClock(cfg, prof, self.feed.emit, t0_ns, self.t0_wall, chime)
            except Exception:
                log.exception("scout reminder could not start")
        self._cv = threading.Condition()
        self._base: int | None = None            # video frame_idx of the first frame seen (hook attaches late)
        self._frame_t: list[int] = []            # index = frame_idx - base ("local" index)
        self._mad: dict[int, float] = {}
        self._prev_small: np.ndarray | None = None
        self._keep: dict[int, np.ndarray] = {}   # full frames still needed by a pending view
        self._pending: list[View] = []           # waiting for frames (FIFO)
        self.views: list[View] = []              # decided
        self._n_views = 0                        # views created so far (= next view_idx)
        self._last_view: View | None = None
        self._stopping = False
        self._ocr_q: queue.Queue[View | None] = queue.Queue()
        self.ocr_done = 0
        self.ocr_skipped = 0
        self.ocr_state = "off" if self.ocr is None else "waiting"
        self._slow = 0
        self._backoffs = 0
        self._resume_at = 0.0
        self.export_errors = 0
        #: Time spent working (performance monitor: "was live analysis busy in this second?")
        self.busy_ns = 0          # OCR thread: OCR request + parse + units + export
        self.write_ns = 0         # selector thread: writing view images
        self.last_view_ms: float | None = None
        self._ocr_file = (self.vdir / "live_ocr.jsonl").open("a", encoding="utf-8")
        self._interval = 1_000_000_000 // max(1, cfg.capture.fps)
        self._sel = threading.Thread(target=self._select_loop, name="live-select", daemon=True)
        self._ocr_t = threading.Thread(target=self._ocr_loop, name="live-ocr", daemon=True)
        self._sel.start()
        self._ocr_t.start()

    # -- inputs ------------------------------------------------------------------
    def on_frame(self, idx: int, t_ns: int, frame: np.ndarray) -> None:
        """Capture-thread hook. Must stay cheap and never raise."""
        if self.clock is not None:
            try:
                self.clock.on_frame(t_ns, frame)   # copies a 672x77 crop 4x a second; the read is on its thread
            except Exception:
                log.exception("live: round clock hook failed")
        try:
            small = cv2.resize(frame, (self.params.small_w, self.params.small_h), interpolation=cv2.INTER_AREA)
            if small.ndim == 3:
                small = cv2.cvtColor(small, cv2.COLOR_BGRA2GRAY if small.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
            small = small.astype(np.int16)
            with self._cv:
                if self._base is None:
                    self._base = idx
                local = idx - self._base
                if local != len(self._frame_t):
                    return  # out of order (shouldn't happen); ignore
                self._frame_t.append(t_ns)
                if self._prev_small is not None:
                    self._mad[local] = float(np.abs(small - self._prev_small).mean())
                self._prev_small = small
                if self._n_views == 0:
                    self._add_view("implicit_own", None, "own_board", t_ns)
                if any(self._wants(v, t_ns) for v in self._pending):
                    self._keep[local] = frame
                self._cv.notify_all()
        except Exception:
            log.exception("live: frame hook failed")

    def on_key(self, ev: Any) -> None:
        if ev.action not in BOARD_ACTIONS:
            return
        with self._cv:
            if self._stopping:
                return
            self._add_view("key", ev.key, ev.action, int(ev.t_ns))
            self._cv.notify_all()

    # -- selection ----------------------------------------------------------------
    def _add_view(self, kind: str, key: str | None, action: str, t_key: int) -> None:
        """Caller holds ``self._cv``."""
        if self._last_view is not None and self._last_view.t_end_ns > t_key:
            self._last_view.t_end_ns = t_key      # the previous view ends at this key (even if it's being decided)
        v = View(view_idx=self._n_views, kind=kind, key=key, action=action, t_key_ns=t_key,
                 t_end_ns=t_key + int(self.params.max_view_s * 1e9), f_first=0, f_last=-1)
        self._n_views += 1
        self._last_view = v
        self._pending.append(v)

    def _wants(self, v: View, t: int) -> bool:
        lo = v.t_key_ns - self._interval   # from the key on: a view shorter than settle still needs its last frame
        hi = v.t_key_ns + int((self.params.settle_ms + self.params.search_s * 1000) * 1e6) + 3 * self._interval
        return lo <= t <= min(hi, v.t_end_ns + self._interval)

    def _ready(self, v: View, last_t: int) -> bool:
        cut_end = v.t_key_ns + int(self.params.cut_search_s * 1e9) + 3 * self._interval
        return self._stopping or last_t >= min(cut_end, v.t_end_ns) or last_t >= v.t_end_ns

    def _select_loop(self) -> None:
        while True:
            with self._cv:
                while not self._pending or not self._frame_t or not self._ready(self._pending[0], self._frame_t[-1]):
                    if self._stopping and not self._pending:
                        return
                    self._cv.wait(0.5)
                    if self._stopping and not self._pending:
                        return
                v = self._pending[0]
                ft = np.asarray(self._frame_t, dtype=np.int64)
                v.f_first = int(np.searchsorted(ft, v.t_key_ns, side="left"))
                v.f_last = int(np.searchsorted(ft, v.t_end_ns, side="left")) - 1
                try:
                    select_frame(v, ft, self._mad, self.params)
                except Exception as e:
                    log.exception("live: selection failed for view %d", v.view_idx)
                    v.status, v.reason = "failed", f"{type(e).__name__}: {e}"
                search_end = v.t_key_ns + int((self.params.settle_ms + self.params.search_s * 1000) * 1e6)
                if v.status in ("unstable", "too_short") and not self._stopping and ft[-1] < min(search_end, v.t_end_ns):
                    v.status, v.frame_idx = "pending", None   # wait for more frames
                    self._cv.wait(0.2)
                    continue
                self._pending.pop(0)
                local = v.frame_idx
                frame = self._keep.get(local) if local is not None else None
                if local is not None and frame is None:
                    v.status, v.reason = "failed", "frame not kept (live)"
                    v.frame_idx = local = None
                keep_from = min((p.t_key_ns for p in self._pending), default=None)
                for i in [i for i in self._keep if keep_from is None or self._frame_t[i] < keep_from]:
                    if i != local:
                        del self._keep[i]
                base = self._base or 0
                for attr in ("frame_idx", "f_first", "f_last", "cut_frame"):   # local -> video frame index
                    if getattr(v, attr) is not None:
                        setattr(v, attr, getattr(v, attr) + base)
            if self.interp is not None:
                self.interp.on_view_decided(v.kind, v.view_idx, v.t_key_ns)
            if frame is not None:
                try:
                    img = frame[..., :3] if frame.ndim == 3 and frame.shape[2] == 4 else frame
                    t_w = time.perf_counter()
                    _write_view(self.vdir, v.view_idx, np.ascontiguousarray(img))
                    self.write_ns += int((time.perf_counter() - t_w) * 1e9)
                    if self.ocr is not None and self.ocr_state not in ("deferred", "error"):
                        self._ocr_q.put(v)
                except Exception as e:
                    log.exception("live: writing view %d failed", v.view_idx)
                    v.status, v.reason, v.frame_idx = "failed", f"write: {e}", None
            with self._cv:
                if local is not None:
                    self._keep.pop(local, None)
                self.views.append(v)

    # -- OCR ------------------------------------------------------------------------
    def _ocr_loop(self) -> None:
        if self.ocr is None:
            return
        prof = self.profile
        assert prof is not None
        names = [n for n in OCR_REGIONS if n in prof.regions]
        rects = [(prof.regions[n].x, prof.regions[n].y, prof.regions[n].w, prof.regions[n].h) for n in names]
        while True:
            v = self._ocr_q.get()
            if v is None:
                return
            if self.ocr_state in ("deferred", "error") or time.monotonic() < self._resume_at:
                self.ocr_skipped += 1      # read post-game instead
                continue
            try:
                self.ocr_state = "warming" if self.ocr.state != "ready" else "running"
                engine = self.ocr.get(region_sizes(prof))
                self.ocr_state = "running"
                t = time.perf_counter()
                image = self.vdir / f"view_{v.view_idx:04d}.png"
                res = engine.read(image, rects)
                dt = time.perf_counter() - t
                rec = {"view_idx": v.view_idx, "frame_idx": v.frame_idx, "ms": round(dt * 1000),
                       "raw": {n: [ln.to_json() for ln in lines] for n, lines in zip(names, res)}}
                self._ocr_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
                self._ocr_file.flush()
                self.ocr_done += 1
                self._export(v, dict(zip(names, res)), image)
                total = time.perf_counter() - t
                self.busy_ns += int(total * 1e9)
                self.last_view_ms = round(total * 1000, 1)
                self._slow = self._slow + 1 if dt > self.cfg.live.max_view_s else 0
                if self._slow >= 3 or self._ocr_q.qsize() > self.cfg.live.max_queue:
                    self._back_off(dt)
                if self.cfg.live.pause_s:
                    time.sleep(self.cfg.live.pause_s)
            except Exception:
                log.exception("live OCR failed; the rest runs after the game")
                self.ocr_state = "error"

    def _back_off(self, dt: float) -> None:
        self._slow = 0
        self._backoffs += 1
        if self._backoffs > self.cfg.live.max_backoffs:
            self.ocr_state = "deferred"
            log.warning("live OCR falls behind again (%.1fs/view); off for the rest of the game", dt)
            return
        wait = self.cfg.live.backoff_s * 2 ** (self._backoffs - 1)
        self._resume_at = time.monotonic() + wait
        self.ocr_state = "backoff"
        log.warning("live OCR falls behind (%.1fs/view, %d queued); pausing %gs (%d/%d), those views are read "
                    "after the game", dt, self._ocr_q.qsize(), wait, self._backoffs, self.cfg.live.max_backoffs)

    def _export(self, v: View, by: dict[str, Any], image: Path) -> None:
        """Parse the view and write its records to the live feed. Never breaks OCR."""
        if self.interp is None:
            return
        try:
            self.interp.on_ocr(asdict(v), by, image)
        except Exception:
            self.export_errors += 1
            log.exception("live export failed for view %d", v.view_idx)

    # -- scout macro ----------------------------------------------------------------------
    def view_count(self) -> int:
        with self._cv:
            return self._n_views

    def alive_players(self) -> int | None:
        """Players still in the game, from the last player list read live (None: not known yet)."""
        return getattr(self.interp, "alive", None) if self.interp is not None else None

    def settled_frame(self, t_key: int) -> int | None:
        """Local index of the first frame after ``t_key`` that the view picker would accept, if it has arrived:
        at/after the settle time and the camera cut, with the next two frames still (``stable_mad``).
        Caller holds ``self._cv``."""
        p, ft = self.params, self._frame_t
        t_cut_end = t_key + int(p.cut_search_s * 1e9)
        first = bisect.bisect_left(ft, t_key)
        cut = None
        for i in range(first, bisect.bisect_right(ft, t_cut_end)):
            if self._mad.get(i, 0.0) >= p.cut_min_mad:
                cut = i                     # the last hard cut so far (the picker starts at the biggest one)
        if cut is None and (not ft or ft[-1] < t_cut_end):
            return None                     # the camera hasn't switched yet (median 243 ms after the key)
        cand = max(cut or 0, bisect.bisect_left(ft, t_key + int(p.settle_ms * 1e6)))
        for i in range(cand, len(ft) - 2):
            if self._mad.get(i + 1, 99.0) < p.stable_mad and self._mad.get(i + 2, 99.0) < p.stable_mad:
                return i
        return None

    def wait_settled(self, views_before: int, timeout: float, cancel: threading.Event | None = None
                     ) -> tuple[bool, float]:
        """After a key press: wait until its view exists and has a settled frame. ``(settled, waited ms)``."""
        t0 = time.monotonic()
        end = t0 + timeout
        with self._cv:
            while True:
                if self._n_views > views_before and self._last_view is not None:
                    if self.settled_frame(self._last_view.t_key_ns) is not None:
                        return True, (time.monotonic() - t0) * 1000
                left = end - time.monotonic()
                if left <= 0 or self._stopping or (cancel is not None and cancel.is_set()):
                    return False, (time.monotonic() - t0) * 1000
                self._cv.wait(min(left, 0.05))

    # -- status / finish ----------------------------------------------------------------
    def stats(self) -> dict[str, Any]:
        """Counts only (for the status payload); the results themselves are in the live feed."""
        return {"views": len(self.views), "pending": len(self._pending), "ocr_done": self.ocr_done,
                "ocr_queued": self._ocr_q.qsize(), "ocr_skipped": self.ocr_skipped, "ocr": self.ocr_state,
                "records": self.feed.seq, "clock": self.clock.stats() if self.clock is not None else None}

    def finish(self, stop_reason: str | None = None) -> dict[str, Any]:
        """After Stop: decide pending views, drain OCR (bounded), write views.json + contact sheets, close the feed."""
        if self.clock is not None:
            self.clock.stop()
        with self._cv:
            self._stopping = True
            self._cv.notify_all()
        self._sel.join(timeout=30)
        deadline = time.monotonic() + self.cfg.live.drain_s
        while self._ocr_q.qsize() and time.monotonic() < deadline and self.ocr_state not in ("deferred", "error"):
            time.sleep(0.2)
        if self._ocr_q.qsize() and self.ocr_state not in ("off", "error"):
            self.ocr_state = "deferred"   # the OCR thread skips the rest; the post-game stages read them
        self._ocr_q.put(None)
        self._ocr_t.join(timeout=self.cfg.live.max_view_s + 5)
        if self.ocr_skipped and self.ocr_state not in ("off", "error"):
            self.ocr_state = "deferred"   # some views are read by the post-game stages
        self._ocr_file.close()
        views = sorted(self.views, key=lambda v: v.view_idx)
        sheets = make_contact_sheets(views, self.vdir, self.t0_ns)
        counts: dict[str, int] = {}
        for v in views:
            counts[v.status] = counts.get(v.status, 0) + 1
        cuts = [v.cut_ms for v in views if v.cut_ms is not None]
        summary = {"source": "live", "views": len(views), "status_counts": counts,
                   "cut_ms": ({"n": len(cuts), "median": float(np.median(cuts)), "max": max(cuts)} if cuts else None),
                   "params": asdict(self.params), "contact_sheets": sheets,
                   "live_ocr": {"done": self.ocr_done, "skipped": self.ocr_skipped, "state": self.ocr_state,
                                "backoffs": self._backoffs},
                   "live_export": {"records": self.feed.seq + 1, "errors": self.export_errors,
                                   "owners": self.interp.counts if self.interp else None},
                   "round_clock": self.clock.stats() if self.clock is not None else None}
        doc = {"session_id": self.dir.name, "t0_ns": self.t0_ns, "summary": summary, "views": [asdict(v) for v in views]}
        tmp = self.vdir / "views.json.tmp"
        tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        tmp.replace(self.vdir / "views.json")
        try:
            self.feed.emit("session_end", self.feed.t_now_ns(),
                           {"stop_reason": stop_reason, "views": len(views), "ocr_done": self.ocr_done,
                            "ocr_skipped": self.ocr_skipped, "ocr_state": self.ocr_state})
        finally:
            self.feed.close()
        log.info("live analysis %s: %d views, %d OCR'd live, %d skipped (%s), %d records", self.dir.name, len(views),
                 self.ocr_done, self.ocr_skipped, self.ocr_state, self.feed.seq)
        return summary


def load_live_ocr(vdir: Path) -> dict[int, dict[str, Any]]:
    """``{view_idx: {"frame_idx", "raw": {region: [line json]}}}`` from ``live_ocr.jsonl`` (last record wins)."""
    out: dict[int, dict[str, Any]] = {}
    p = vdir / "live_ocr.jsonl"
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
            out[int(rec["view_idx"])] = rec
        except (ValueError, KeyError):
            continue
    return out
