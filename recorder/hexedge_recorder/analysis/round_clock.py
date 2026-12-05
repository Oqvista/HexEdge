"""Round clock: read the HUD's stage label and round timer from the frames, and remind you to scout.

User request 2026-11-30: an audio and visual reminder to scout when the planning phase has 10 s left.

How it works (verified on PBE footage at 1440p, ``20261130-011050``):

* The top HUD (profile region ``stage``) shows ``<stage> <round icons> <clock> <seconds> ^``. Stage digits and
  timer digits are the same 20 px high, light grey, low-saturation glyphs at y 14..34, so a brightness mask
  plus connected components finds them. The clock icon (17x16) anchors the timer: its digits are the glyphs
  right of it. The stage is the ``digit - digit`` group left of it.
* Each glyph is matched by normalised correlation against digit templates harvested from the views that OCR has
  already read (``build_templates``). A read costs about 1 ms, so the frames are read 4x a second on a side
  thread, and the OCR worker is never involved.
* A round's timer counts down three times: planning (about 28 s, 49 s with an augment pick, shorter in stage
  1), a 5 s transition, then combat (about 30 s). An upward jump starts a new countdown. The stage label
  changes as planning starts, so the first countdown after a stage change is planning (:class:`PhaseTracker`).
* At ``lead_s`` seconds left in planning, the reminder sounds (``notify``) and a ``round_clock`` record with
  ``event = "scout"`` goes to the live feed. The coach shows its banner from that record.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

log = logging.getLogger(__name__)

REF_H = 77                 # stage region height the geometry below was measured at (2560x1440)
PATCH_W, PATCH_H = 12, 20
MIN_SCORE = 0.78           # best template correlation for a glyph to count as a digit
MIN_MARGIN = 0.02          # over the best other digit
TEMPLATE_FILE = "clock_digits.npz"
MAX_TEMPLATES = 8          # per digit


# ---------------------------------------------------------------------------
# glyphs
# ---------------------------------------------------------------------------

@dataclass
class Comp:
    x: int
    y: int
    w: int
    h: int


@dataclass
class Layout:
    """The HUD's glyph boxes: stage digits (2 or none), timer digits (1-2 or none)."""

    stage: list[Comp] = field(default_factory=list)
    timer: list[Comp] = field(default_factory=list)


def _grey(crop: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    bgr = crop[..., :3] if crop.ndim == 3 and crop.shape[2] == 4 else crop
    bgr = np.ascontiguousarray(bgr)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), hsv[..., 1]


def find_layout(grey: np.ndarray, sat: np.ndarray) -> Layout:
    """Boxes of the stage and timer digits in the ``stage`` region (any scale)."""
    s = grey.shape[0] / REF_H
    low = sat < 90
    # brightness reference from the left 45 % (stage label, icons): the timer's last 5 s are drawn brighter
    # and bolder, which would otherwise push the stage glyphs and the clock icon under the threshold
    band = slice(int(8 * s), int(40 * s))
    left = slice(0, int(grey.shape[1] * 0.45))
    vals = grey[band, left][low[band, left]]
    out = Layout()
    if vals.size < 50:
        return out
    ref = float(np.percentile(vals, 99.5))
    if ref < 45:                         # nothing light: loading screen, black frame
        return out
    mask = ((grey >= max(35.0, 0.78 * ref)) & low).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    comps = [Comp(*map(int, st[k][:4])) for k in range(1, n)]
    digits = [c for c in comps if 16 * s <= c.h <= 23 * s and 4 * s <= c.w <= 17 * s and 9 * s <= c.y <= 19 * s]
    clocks = [c for c in comps if 14 * s <= c.w <= 20 * s and 13 * s <= c.h <= 19 * s and 11 * s <= c.y <= 19 * s
              and abs(c.w - c.h) <= 4 * s]
    dashes = [c for c in comps if c.h <= 5 * s and 4 * s <= c.w <= 10 * s and 21 * s <= c.y <= 29 * s]
    if not clocks:
        return out
    clock = max(clocks, key=lambda c: c.x)            # the clock is the rightmost round icon of that size
    right = sorted((d for d in digits if d.x > clock.x + clock.w and d.x - (clock.x + clock.w) < 40 * s),
                   key=lambda d: d.x)
    timer: list[Comp] = []
    for d in right:
        if timer and d.x - (timer[-1].x + timer[-1].w) > 12 * s:     # "11": 8 px apart
            break
        if not timer and d.x - (clock.x + clock.w) > 18 * s:
            break
        timer.append(d)
    out.timer = timer if 1 <= len(timer) <= 2 else []
    left = sorted((d for d in digits if d.x + d.w < clock.x), key=lambda d: d.x)
    for a, b in zip(left, left[1:]):
        gap = b.x - (a.x + a.w)
        if 8 * s <= gap <= 22 * s and any(a.x + a.w <= m.x and m.x + m.w <= b.x for m in dashes):
            out.stage = [a, b]
            break
    return out


def patch(grey: np.ndarray, c: Comp) -> np.ndarray:
    """A glyph's grey box, resized to the template size and normalised (zero mean, unit norm)."""
    p = grey[c.y:c.y + c.h, c.x:c.x + c.w].astype(np.float32)
    p = cv2.resize(p, (PATCH_W, PATCH_H), interpolation=cv2.INTER_AREA)
    p -= p.mean()
    n = float(np.linalg.norm(p))
    return p / n if n > 1e-6 else p


@dataclass
class Templates:
    patches: np.ndarray            # (N, PATCH_H, PATCH_W) float32, normalised
    labels: np.ndarray             # (N,) int 0..9
    widths: np.ndarray             # (N,) glyph width at REF_H

    def classify(self, p: np.ndarray, width_ref: float) -> tuple[int | None, float]:
        """``(digit, score)``; digit None if no template is close enough or two digits are about as close."""
        sc = np.tensordot(self.patches, p, axes=([1, 2], [0, 1]))
        sc = np.where(np.abs(self.widths - width_ref) <= 4.0, sc, -1.0)    # a "1" is narrow, a "0" isn't
        best: dict[int, float] = {}
        for lab, v in zip(self.labels.tolist(), sc.tolist()):
            if v > best.get(lab, -2.0):
                best[lab] = v
        if not best:
            return None, 0.0
        ranked = sorted(best.items(), key=lambda kv: -kv[1])
        d, v = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else -1.0
        if v < MIN_SCORE or v - second < MIN_MARGIN:
            return None, v
        return d, v

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, patches=self.patches, labels=self.labels, widths=self.widths)
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "Templates | None":
        try:
            z = np.load(path)
            return cls(z["patches"].astype(np.float32), z["labels"].astype(np.int64), z["widths"].astype(np.float32))
        except (OSError, KeyError, ValueError):
            return None


@dataclass
class Read:
    stage: str | None
    timer: int | None


def read_clock(crop: np.ndarray, tpl: Templates) -> Read:
    """Stage and seconds left from a crop of the profile's ``stage`` region."""
    grey, sat = _grey(crop)
    lay = find_layout(grey, sat)
    s = grey.shape[0] / REF_H

    def digits(cs: list[Comp]) -> list[int] | None:
        out = []
        for c in cs:
            d, _ = tpl.classify(patch(grey, c), c.w / s)
            if d is None:
                return None
            out.append(d)
        return out

    st = digits(lay.stage) if lay.stage else None
    tm = digits(lay.timer) if lay.timer else None
    stage = f"{st[0]}-{st[1]}" if st and 1 <= st[0] <= 9 and 1 <= st[1] <= 9 else None
    timer = None
    if tm:
        timer = tm[0] * 10 + tm[1] if len(tm) == 2 else tm[0]
        if len(tm) == 2 and tm[0] == 0:
            timer = None
    return Read(stage, timer)


# ---------------------------------------------------------------------------
# templates from the views OCR has read
# ---------------------------------------------------------------------------

def template_path(cfg: Any, profile_id: str) -> Path:
    return cfg.calibration_dir / profile_id / TEMPLATE_FILE


def _farthest(ps: np.ndarray, k: int) -> list[int]:
    """Indices of up to ``k`` mutually different patches (farthest-point sampling, from the medoid)."""
    flat = ps.reshape(len(ps), -1)
    sim = flat @ flat.T
    pick = [int(np.argmax(sim.mean(1)))]
    while len(pick) < min(k, len(ps)):
        d = sim[:, pick].max(1)
        d[pick] = 2.0
        nxt = int(np.argmin(d))
        if d[nxt] > 0.97:            # the rest are near copies
            break
        pick.append(nxt)
    return pick


def build_templates(sessions_dir: Path, region: tuple[int, int, int, int], max_views: int = 1500,
                    progress: Callable[[str], None] | None = None) -> tuple[Templates | None, dict[str, Any]]:
    """Harvest digit glyphs from the saved views whose stage and timer OCR read (``views/hud.json``).

    A view counts only when the glyph count matches the OCR'd value. Per digit, glyphs far from the digit's
    medoid (OCR slips) are dropped; up to ``MAX_TEMPLATES`` different ones are kept."""
    x, y, w, h = region
    samples: dict[int, list[tuple[np.ndarray, float]]] = {d: [] for d in range(10)}
    used = 0
    for sd in sorted(sessions_dir.iterdir(), reverse=True):
        hud = sd / "views" / "hud.json"
        if not hud.exists():
            continue
        try:
            views = json.loads(hud.read_text(encoding="utf-8")).get("views") or []
        except (OSError, ValueError):
            continue
        for v in views:
            if used >= max_views:
                break
            timer, stage = v.get("timer"), v.get("stage_raw")
            if timer is None and not stage:
                continue
            img = cv2.imread(str(sd / "views" / f"view_{int(v['view_idx']):04d}.png"), cv2.IMREAD_COLOR)
            if img is None or img.shape[0] < y + h or img.shape[1] < x + w:
                continue
            grey, sat = _grey(img[y:y + h, x:x + w])
            lay = find_layout(grey, sat)
            s = h / REF_H
            got = False
            if timer is not None and lay.timer and len(lay.timer) == len(str(int(timer))):
                for c, ch in zip(lay.timer, str(int(timer))):
                    samples[int(ch)].append((patch(grey, c), c.w / s))
                got = True
            if stage and len(stage) == 3 and stage[1] == "-" and lay.stage:
                for c, ch in zip(lay.stage, (stage[0], stage[2])):
                    if ch.isdigit():
                        samples[int(ch)].append((patch(grey, c), c.w / s))
                got = True
            used += got
        if progress:
            progress(f"{sd.name}: {used} views so far")
    pats, labs, wids = [], [], []
    counts = {}
    for d, items in samples.items():
        counts[str(d)] = len(items)
        if len(items) < 2:
            continue
        ps = np.stack([p for p, _ in items])
        ws = np.array([wd for _, wd in items], np.float32)
        flat = ps.reshape(len(ps), -1)
        med = int(np.argmax((flat @ flat.T).mean(1)))
        keep = (flat @ flat[med]) >= 0.80
        ps, ws = ps[keep], ws[keep]
        for i in _farthest(ps, MAX_TEMPLATES):
            pats.append(ps[i]), labs.append(d), wids.append(ws[i])
    info = {"views": used, "glyphs": counts, "templates": len(pats),
            "missing": [str(d) for d in range(10) if d not in labs]}
    if not pats:
        return None, info
    return Templates(np.stack(pats).astype(np.float32), np.array(labs, np.int64), np.array(wids, np.float32)), info


def ensure_templates(cfg: Any, profile: Any) -> Templates | None:
    """The profile's digit templates, built from the saved views on first use."""
    if profile is None or "stage" not in profile.regions:
        return None
    p = template_path(cfg, profile.id)
    tpl = Templates.load(p) if p.exists() else None
    if tpl is not None:
        return tpl
    r = profile.regions["stage"]
    tpl, info = build_templates(cfg.sessions_dir, (r.x, r.y, r.w, r.h))
    log.info("round clock: digit templates from %d views (%s)", info["views"], info)
    if tpl is not None:
        tpl.save(p)
    return tpl


# ---------------------------------------------------------------------------
# phases and the reminder
# ---------------------------------------------------------------------------

def stage_key(s: str) -> tuple[int, int]:
    a, b = s.split("-")
    return int(a), int(b)


def is_carousel(stage: str) -> bool:
    a, b = stage_key(stage)
    return (a, b) == (1, 1) or (a >= 2 and b == 4)


def is_pve(stage: str) -> bool:
    a, b = stage_key(stage)
    return a == 1 or b == 7


@dataclass
class ClockEvent:
    event: str                 # "phase" (a countdown started) | "scout" (the reminder)
    stage: str | None
    round_phase: str           # planning | combat | unknown
    seconds_left: int
    t_ns: int
    ends_ns: int | None = None     # when this countdown reaches 0 (session clock)


class PhaseTracker:
    """Folds timed reads into countdown segments, tells planning from combat, and fires the reminder.

    * A stage label counts once it is read the same 2x in a row and is ahead of the current one (or 3x when
      it isn't: a misread can't move the stage back).
    * The timer loses 1 per second. Any other change must be read twice. A confirmed jump up by 3+ starts a new
      countdown; smaller moves (combat overtime flickers 0, 2, 0) are followed without one.
    * Planning is the countdown that starts at 8+ seconds within ``grace_s`` of the stage label changing (the
      label usually changes in the same read as the jump, sometimes a read before or after). The transition
      (5 s) and combat (30 s) countdowns follow in the same stage.
    * Own clock (user, 2026-11-30): once planning is found, its end is fixed from that first valid read
      (``ends = start + seconds shown``) and the reminder fires from the clock at ``ends - lead_s`` (:meth:`tick`),
      not from later reads. A planning that starts at ``lead_s`` or less gets none. A new countdown before
      the alarm cancels it. 1-2 is odd: a 5 s planning, a 4 s transition, then a 30 s minion combat that
      starts 9 s after the label change, so it is not planning.
    """

    PLANNING_MIN = 8

    def __init__(self, lead_s: int = 10, skip_carousel: bool = True, skip_pve: bool = False, grace_s: float = 4.0):
        self.lead_s, self.skip_carousel, self.skip_pve = lead_s, skip_carousel, skip_pve
        self.grace_ns = int(grace_s * 1e9)
        self.stage: str | None = None
        self.stage_t: int | None = None
        self._cand: tuple[str, int] | None = None
        self.timer: int | None = None
        self.timer_t = 0
        self.phase = "unknown"
        self.seg_start: int | None = None
        self.seg_from: int | None = None              # the countdown's first value (None: joined midway)
        self._jump: tuple[int, int] | None = None     # (value, t) of a change awaiting its second read
        self._planning_due: int | None = None         # t of a stage change whose planning hasn't started yet
        self._fired: set[str] = set()
        self.ends_ns: int | None = None               # planning's end, from the first read
        self.alarm_ns: int | None = None              # when the reminder fires (ends - lead_s), None: none due

    def _stage_read(self, stage: str | None, t: int) -> bool:
        """True when the stage changed."""
        if stage is None or stage == self.stage:
            self._cand = None if stage == self.stage else self._cand
            return False
        n = self._cand[1] + 1 if self._cand and self._cand[0] == stage else 1
        self._cand = (stage, n)
        ahead = self.stage is None or stage_key(stage) > stage_key(self.stage)
        if n >= (2 if ahead else 3):
            self.stage, self.stage_t, self._cand = stage, t, None
            return True
        return False

    def _set_phase(self, phase: str, t: int, ev: list[ClockEvent]) -> None:
        self.phase = phase
        self.alarm_ns = None
        ends = (self.seg_start + self.seg_from * 1_000_000_000
                if self.seg_start is not None and self.seg_from is not None else None)
        self.ends_ns = ends if phase == "planning" else None
        st = self.stage
        if (phase == "planning" and ends is not None and st is not None and st not in self._fired
                and self.seg_from > self.lead_s   # type: ignore[operator]
                and not (self.skip_carousel and is_carousel(st)) and not (self.skip_pve and is_pve(st))):
            self.alarm_ns = ends - self.lead_s * 1_000_000_000
        left = max(0, round((ends - t) / 1e9)) if ends is not None else (self.timer or 0)
        ev.append(ClockEvent("phase", st, phase, left, t, ends))

    def tick(self, t: int) -> list[ClockEvent]:
        """The reminder, once its time has come (call on every read and whenever the alarm is due)."""
        if self.alarm_ns is None or t < self.alarm_ns or self.ends_ns is None:
            return []
        self.alarm_ns = None
        if self.stage is None or self.stage in self._fired:
            return []
        self._fired.add(self.stage)
        return [ClockEvent("scout", self.stage, "planning", max(0, round((self.ends_ns - t) / 1e9)), t,
                           self.ends_ns)]

    def update(self, t: int, stage: str | None, timer: int | None) -> list[ClockEvent]:
        ev: list[ClockEvent] = []
        before = self.stage
        if self._stage_read(stage, t) and before is not None:     # the first label read is no round start
            if (self.seg_start is not None and self.seg_from is not None and self.seg_from >= self.PLANNING_MIN
                    and t - self.seg_start <= self.grace_ns and self.phase != "planning"):
                self._set_phase("planning", t, ev)    # the countdown that just started is this round's planning
            else:
                self._planning_due = t
        if self._planning_due is not None and t - self._planning_due > self.grace_ns:
            self._planning_due = None                  # no planning countdown came: don't hand it to a later one
        if timer is None:
            return ev + self.tick(t)
        if self.timer is None:
            self.seg_start, self.seg_from, self.timer, self.timer_t = t, None, timer, t   # joined midway
            return ev + self.tick(t)
        allowed = (t - self.timer_t) / 1e9 + 1.5
        started = False
        if not (self.timer - allowed <= timer <= self.timer):
            j = self._jump
            if not (j and j[0] - 2 <= timer <= j[0] and t - j[1] <= 3_000_000_000):
                self._jump = (timer, t)               # first read of a change: wait for the second
                return ev + self.tick(t)
            started = timer >= self.timer + 3
            if started:
                self.seg_start, self.seg_from = j[1], j[0]
        self._jump = None
        self.timer, self.timer_t = timer, t
        if started:
            due = self._planning_due is not None and self.seg_from is not None and self.seg_from >= self.PLANNING_MIN
            if due:
                self._planning_due = None
                self._set_phase("planning", t, ev)
            elif self.phase in ("planning", "combat") or self._planning_due is not None:
                self._set_phase("combat", t, ev)
            else:
                self._set_phase("unknown", t, ev)
        return ev + self.tick(t)


def replay_video(video: Path, region: tuple[int, int, int, int], tpl: Templates, fps: float = 4.0,
                 tracker: PhaseTracker | None = None, ffmpeg: str = "ffmpeg",
                 on_read: Callable[[float, Read], None] | None = None) -> list[tuple[float, ClockEvent]]:
    """Run the clock over a recorded game (``clock replay``): ``[(video seconds, event)]``."""
    import subprocess

    x, y, w, h = region
    h2 = h + (h % 2)
    tracker = tracker or PhaseTracker()
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(video),
           "-vf", f"crop={w}:{h2}:{x}:{y},fps={fps}", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
    size = w * h2 * 3
    out: list[tuple[float, ClockEvent]] = []
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as p:
        assert p.stdout is not None
        k = 0
        while True:
            buf = p.stdout.read(size)
            if len(buf) < size:
                break
            crop = np.frombuffer(buf, np.uint8).reshape(h2, w, 3)[:h]
            t_s = k / fps
            rd = read_clock(crop, tpl)
            if on_read:
                on_read(t_s, rd)
            for e in tracker.update(int(t_s * 1e9), rd.stage, rd.timer):
                out.append((t_s, e))
            k += 1
    return out


# ---------------------------------------------------------------------------
# the live part
# ---------------------------------------------------------------------------

class RoundClock:
    """Reads the clock from the capture frames on its own thread and emits ``round_clock`` records.

    ``on_frame`` (capture thread) only copies the small HUD crop when a read is due (``read_hz``)."""

    def __init__(self, cfg: Any, profile: Any, emit: Callable[[str, int, dict[str, Any]], Any],
                 t0_ns: int, t0_wall: datetime, chime: Callable[[], None] | None = None,
                 templates: Templates | None = None):
        rc = cfg.scout_reminder
        r = profile.regions["stage"]
        self.box = (r.x, r.y, r.w, r.h)
        self.cfg, self.profile, self.emit_fn, self.chime = cfg, profile, emit, chime
        self.t0_ns, self.t0_wall = t0_ns, t0_wall if t0_wall.tzinfo else t0_wall.replace(tzinfo=timezone.utc)
        self.interval_ns = int(1e9 / rc.read_hz)
        self.tracker = PhaseTracker(rc.lead_s, rc.skip_carousel, rc.skip_pve)
        self.tpl = templates
        self.reads = self.read_fails = self.reminders = 0
        self.read_ns = 0
        self.last: Read | None = None
        self.state = "starting"
        self._next = 0
        self._slot: tuple[int, np.ndarray] | None = None
        self._cv = threading.Condition()
        self._stop = False
        self._t = threading.Thread(target=self._run, name="round-clock", daemon=True)
        self._t.start()

    def on_frame(self, t_ns: int, frame: np.ndarray) -> None:
        if t_ns < self._next:
            return
        self._next = t_ns + self.interval_ns
        x, y, w, h = self.box
        if frame.shape[0] < y + h or frame.shape[1] < x + w:
            return
        crop = np.array(frame[y:y + h, x:x + w, :3])
        with self._cv:
            self._slot = (t_ns, crop)
            self._cv.notify()

    def _wall(self, t_ns: int) -> datetime:
        return self.t0_wall + timedelta(microseconds=(t_ns - self.t0_ns) / 1000)

    def _run(self) -> None:
        if self.tpl is None:
            try:
                self.tpl = ensure_templates(self.cfg, self.profile)
            except Exception:
                log.exception("round clock: building digit templates failed")
        if self.tpl is None:
            self.state = "no_templates"
            log.warning("round clock off: no digit templates (needs views with an OCR'd timer)")
            return
        self.state = "running"
        from ..clock import now_ns

        while True:
            with self._cv:
                while self._slot is None and not self._stop:
                    alarm = self.tracker.alarm_ns
                    wait = 1.0 if alarm is None else max(0.0, min(1.0, (alarm - now_ns()) / 1e9))
                    if alarm is not None and wait <= 0:
                        break
                    self._cv.wait(wait)
                if self._stop:
                    return
                item, self._slot = self._slot, None
            if item is None:                          # the alarm is due: our own clock, no read needed
                for e in self.tracker.tick(now_ns()):
                    self._publish(e)
                continue
            t_ns, crop = item
            try:
                t = time.perf_counter_ns()
                rd = read_clock(crop, self.tpl)
                self.read_ns += time.perf_counter_ns() - t
                self.reads += 1
                self.read_fails += rd.timer is None
                self.last = rd
                for e in self.tracker.update(t_ns, rd.stage, rd.timer):
                    self._publish(e)
            except Exception:
                log.exception("round clock: read failed")

    def _publish(self, e: ClockEvent) -> None:
        if e.event == "scout":
            self.reminders += 1
            log.info("scout reminder: %s, %d s left", e.stage, e.seconds_left)
            if self.chime is not None:
                try:
                    self.chime()
                except Exception:
                    log.exception("scout chime failed")
        ends = self._wall(e.ends_ns) if e.ends_ns is not None else self._wall(e.t_ns) + timedelta(
            seconds=e.seconds_left)
        try:
            self.emit_fn("round_clock", e.t_ns, {
                "event": e.event, "stage": e.stage, "round_phase": e.round_phase,
                "seconds_left": e.seconds_left, "ends_wall": ends.isoformat(timespec="milliseconds"),
                # planning: lead_s only when this round has a reminder (not carousels, not too short), so
                # the coach page can schedule its banner from ends_wall at the same moment as the chime
                "lead_s": self.tracker.lead_s if (e.event == "scout" or (
                    e.round_phase == "planning" and self.tracker.alarm_ns is not None)) else None})
        except Exception:
            log.exception("round clock: feed record failed")

    def stats(self) -> dict[str, Any]:
        """Counts only (the status payload carries no game data; the records are in the live feed)."""
        return {"state": self.state, "reads": self.reads,
                "unread": self.read_fails, "reminders": self.reminders,
                "read_ms": round(self.read_ns / max(1, self.reads) / 1e6, 2)}

    def stop(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify()
        self._t.join(timeout=3)
