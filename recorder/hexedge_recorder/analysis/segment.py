"""Stage 1: key events -> board views -> best frame per view (+ contact sheet).

* Each board key press (``next_board``/``prev_board``/``own_board``) at ``t_k``
  starts a view that ends at the next board key, or after ``max_view_s``.
* Recording start up to the first key press is an implicit own-board view.
* Best frame: the earliest frame at or after ``t_k + settle_ms`` whose
  stability score (max mean absolute difference to each of the next 2 frames,
  on a down-scaled grey image) is below ``stable_mad``. The frame and the next
  2 must lie inside the view. If a hard cut (the board switch itself) is
  detected after the settle point, candidates start after the cut, so a late
  switch never yields the previous board.
* An optional ``prefer`` scorer (M4: number of detected health bars) chooses
  among the stable candidates instead of "earliest".

Outputs (idempotent, overwritten on re-run):
``views/view_NNNN.png`` (full-res), ``views/thumbs/view_NNNN.jpg``,
``views/views.json`` and ``views/contact_sheet_NN.jpg``.
"""

from __future__ import annotations

import json
import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import cv2
import numpy as np

from ..config import BOARD_ACTIONS
from .video import VideoReader, load_frame_times

log = logging.getLogger(__name__)

Progress = Callable[[int, int, str], None]


@dataclass
class SegmentParams:
    """Thresholds for segmentation. Defaults verified on 2026-11-27 PBE footage (README)."""

    settle_ms: int = 350          # hard cut after the key: median 243 ms, p95 287 ms (197 presses)
    stable_mad: float = 1.0       # static planning frames measure ~0.1-0.3; cuts 1-45
    search_s: float = 2.0         # look for a stable frame at most this long after settle
    max_view_s: float = 30.0      # a view never lasts longer than this
    cut_min_mad: float = 4.0      # MAD that counts as a hard cut
    cut_search_s: float = 1.0     # look for the cut this long after the key
    small_w: int = 160
    small_h: int = 90

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "SegmentParams":
        p = cls()
        for k, v in (d or {}).items():
            if hasattr(p, k):
                setattr(p, k, type(getattr(p, k))(v))
        return p


@dataclass
class View:
    view_idx: int
    kind: str                 # "implicit_own" | "key"
    key: str | None
    action: str               # next_board | prev_board | own_board
    t_key_ns: int
    t_end_ns: int
    f_first: int              # first frame captured at/after t_key
    f_last: int               # last frame captured before t_end
    frame_idx: int | None = None
    t_ns: int | None = None
    stability: float | None = None
    cut_frame: int | None = None
    cut_ms: float | None = None
    status: str = "pending"   # ok | unstable | too_short | failed
    reason: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# pure logic (unit-tested on synthetic series)
# ---------------------------------------------------------------------------

def build_views(events: Iterable[dict[str, Any]], frame_t: np.ndarray, params: SegmentParams) -> list[View]:
    """Cut the recording into views from board-key events."""
    board = sorted((e for e in events if e.get("action") in BOARD_ACTIONS), key=lambda e: e["t_ns"])
    if len(frame_t) == 0:
        return []
    t_first, t_last = int(frame_t[0]), int(frame_t[-1])
    max_ns = int(params.max_view_s * 1e9)
    starts: list[tuple[str, str | None, str, int]] = []
    if not board or board[0]["t_ns"] > t_first:
        starts.append(("implicit_own", None, "own_board", t_first))
    starts += [("key", e["key"], e["action"], int(e["t_ns"])) for e in board if e["t_ns"] <= t_last]
    views: list[View] = []
    for i, (kind, key, action, t_k) in enumerate(starts):
        t_next = starts[i + 1][3] if i + 1 < len(starts) else t_last + 1
        t_end = min(t_next, t_k + max_ns)
        f_first = int(np.searchsorted(frame_t, t_k, side="left"))
        f_last = int(np.searchsorted(frame_t, t_end, side="left")) - 1
        views.append(View(view_idx=i, kind=kind, key=key, action=action, t_key_ns=t_k, t_end_ns=t_end,
                          f_first=f_first, f_last=min(f_last, len(frame_t) - 1)))
    return views


def search_window(view: View, frame_t: np.ndarray, params: SegmentParams) -> tuple[int, int]:
    """Frames ``[a, b]`` whose MAD-to-previous values ``select_frame`` needs."""
    settle_end = view.t_key_ns + int((params.settle_ms + params.search_s * 1000) * 1e6)
    b = min(view.f_last, int(np.searchsorted(frame_t, settle_end, side="right")) + 2)
    return max(0, view.f_first - 1), max(b, view.f_first)


def select_frame(view: View, frame_t: np.ndarray, mad_prev: dict[int, float], params: SegmentParams,
                 prefer: Callable[[list[int]], int] | None = None) -> View:
    """Choose the best frame for ``view``. ``mad_prev[i]`` = MAD(frame i-1, frame i)."""
    if view.f_last < view.f_first:
        view.status, view.reason = "too_short", "no frame inside the view"
        return view
    t_settle = view.t_key_ns + int(params.settle_ms * 1e6)
    t_search_end = t_settle + int(params.search_s * 1e9)
    first_cand = int(np.searchsorted(frame_t, t_settle, side="left"))
    last_cand = min(view.f_last - 2, int(np.searchsorted(frame_t, t_search_end, side="right")) - 1)

    # hard cut after the key (diagnostic, and a guard against late switches)
    cut_end = min(view.f_last, int(np.searchsorted(frame_t, view.t_key_ns + int(params.cut_search_s * 1e9))))
    best_j, best_m = None, 0.0
    for j in range(view.f_first, cut_end + 1):
        m = mad_prev.get(j, 0.0)
        if m > best_m:
            best_j, best_m = j, m
    if best_j is not None and best_m >= params.cut_min_mad:
        view.cut_frame = best_j
        view.cut_ms = round((int(frame_t[best_j]) - view.t_key_ns) / 1e6, 1)
        if best_j > first_cand:
            first_cand = best_j

    def score(i: int) -> float:
        return max(mad_prev.get(i + 1, math.inf), mad_prev.get(i + 2, math.inf))

    cands = list(range(first_cand, last_cand + 1))
    if not cands:
        # view shorter than settle + 3 frames: take the last frame inside it
        i = view.f_last
        if frame_t[i] < view.t_key_ns:
            view.status, view.reason = "too_short", "no frame after the key"
            return view
        view.frame_idx, view.status, view.reason = i, "too_short", "view shorter than settle + 2 frames"
        view.stability = None
    else:
        stable = [i for i in cands if score(i) < params.stable_mad]
        if stable:
            i = prefer(stable) if prefer else stable[0]
            view.status = "ok"
        else:
            i = min(cands, key=score)
            view.status, view.reason = "unstable", f"no frame below stable_mad={params.stable_mad}"
        s = score(i)
        view.frame_idx, view.stability = i, (None if math.isinf(s) else round(s, 3))
    view.t_ns = int(frame_t[view.frame_idx])
    return view


def merge_windows(windows: list[tuple[int, int]], gap: int) -> list[tuple[int, int]]:
    """Merge frame windows closer than ``gap`` frames (saves seeks)."""
    out: list[tuple[int, int]] = []
    for a, b in sorted(windows):
        if out and a <= out[-1][1] + gap:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def load_board_events(session_dir: Path) -> list[dict[str, Any]]:
    out = []
    with (session_dir / "events.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    out.append(json.loads(line))
                except ValueError:
                    log.warning("skipping malformed event line")
    return out


def compute_mad(reader: VideoReader, windows: list[tuple[int, int]], params: SegmentParams,
                progress: Progress | None = None) -> dict[int, float]:
    """MAD between consecutive down-scaled luma frames, for frames inside ``windows``."""
    mad: dict[int, float] = {}
    total = sum(b - a + 1 for a, b in windows)
    done = 0
    for a, b in windows:
        prev_idx, prev = None, None
        for idx, y in reader.iter_range(a, b, "luma"):
            small = cv2.resize(y, (params.small_w, params.small_h), interpolation=cv2.INTER_AREA).astype(np.int16)
            if prev is not None and prev_idx == idx - 1:
                mad[idx] = float(np.abs(small - prev).mean())
            prev_idx, prev = idx, small
            done += 1
            if progress and done % 200 == 0:
                progress(done, total, "frame differences")
    return mad


def _label(img: np.ndarray, lines: list[str], color: tuple[int, int, int]) -> np.ndarray:
    h = 18 * len(lines) + 6
    cv2.rectangle(img, (0, 0), (img.shape[1], h), (0, 0, 0), -1)
    for i, line in enumerate(lines):
        cv2.putText(img, line, (5, 16 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
    return img


STATUS_COLOR = {"ok": (120, 230, 120), "unstable": (60, 200, 255), "too_short": (60, 200, 255), "failed": (80, 80, 255)}


def make_contact_sheets(views: list[View], views_dir: Path, t0_ns: int, cols: int = 6, rows: int = 8,
                        tw: int = 384, th: int = 216) -> list[str]:
    """Grid pages of all view thumbnails with index, time, key and stability."""
    for old in views_dir.glob("contact_sheet_*.jpg"):
        old.unlink()
    per = cols * rows
    names = []
    for page in range(max(1, math.ceil(len(views) / per))):
        sheet = np.full((rows * th, cols * tw, 3), 24, np.uint8)
        for k, v in enumerate(views[page * per:(page + 1) * per]):
            r, c = divmod(k, cols)
            tile = np.full((th, tw, 3), 40, np.uint8)
            thumb = views_dir / "thumbs" / f"view_{v.view_idx:04d}.jpg"
            if v.frame_idx is not None and thumb.exists():
                im = cv2.imread(str(thumb))
                if im is not None:
                    tile = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
            rel = ((v.t_ns or v.t_key_ns) - t0_ns) / 1e9
            key = v.key.upper() if v.key else "start"
            stab = "-" if v.stability is None else f"{v.stability:.2f}"
            cut = "" if v.cut_ms is None else f" cut {v.cut_ms:.0f}ms"
            _label(tile, [f"#{v.view_idx} {int(rel // 60)}:{rel % 60:04.1f} {key} {v.action}",
                          f"{v.status} stab {stab}{cut}"], STATUS_COLOR.get(v.status, (255, 255, 255)))
            sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = tile
            cv2.rectangle(sheet, (c * tw, r * th), ((c + 1) * tw - 1, (r + 1) * th - 1), (70, 70, 70), 1)
        name = f"contact_sheet_{page + 1:02d}.jpg"
        cv2.imwrite(str(views_dir / name), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        names.append(name)
    return names


def run_segmentation(session_dir: Path, params: SegmentParams | None = None,
                     progress: Progress | None = None,
                     prefer: Callable[[list[int]], int] | None = None) -> dict[str, Any]:
    """Run stage 1 on a session; returns a summary. Never raises for a single bad view."""
    params = params or SegmentParams()
    t_start = time.perf_counter()
    manifest = json.loads((session_dir / "manifest.json").read_text(encoding="utf-8"))
    fps = int(manifest["fps"])
    t0 = int(manifest["t0_ns"])
    frame_t = load_frame_times(session_dir)
    views = build_views(load_board_events(session_dir), frame_t, params)
    views_dir = session_dir / "views"
    (views_dir / "thumbs").mkdir(parents=True, exist_ok=True)
    for old in list(views_dir.glob("view_*.png")) + list((views_dir / "thumbs").glob("view_*.jpg")):
        old.unlink()

    with VideoReader(session_dir / "video.mp4", fps) as reader:
        n_video = None
        windows = merge_windows([search_window(v, frame_t, params) for v in views], gap=2 * fps)
        mad = compute_mad(reader, windows, params, progress)
        t_mad = time.perf_counter() - t_start
        for v in views:
            try:
                select_frame(v, frame_t, mad, params, prefer)
            except Exception as e:  # one bad view never stops the stage
                log.exception("view %d selection failed", v.view_idx)
                v.status, v.reason = "failed", f"{type(e).__name__}: {e}"

        # extract chosen frames in frame order (sequential decode, few seeks); write PNGs in parallel
        todo = sorted((v for v in views if v.frame_idx is not None), key=lambda v: v.frame_idx)  # type: ignore[arg-type,return-value]
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = []
            for k, v in enumerate(todo):
                try:
                    img = reader.read(v.frame_idx)  # type: ignore[arg-type]
                except Exception as e:
                    log.exception("decoding frame %s for view %d failed", v.frame_idx, v.view_idx)
                    v.status, v.reason, v.frame_idx = "failed", f"decode: {e}", None
                    continue
                futures.append(pool.submit(_write_view, views_dir, v.view_idx, img))
                if progress and k % 10 == 0:
                    progress(k, len(todo), "extracting frames")
            for f in futures:
                f.result()
        n_video = reader.width, reader.height

    sheets = make_contact_sheets(views, views_dir, t0)
    counts: dict[str, int] = {}
    for v in views:
        counts[v.status] = counts.get(v.status, 0) + 1
    cuts = [v.cut_ms for v in views if v.cut_ms is not None]
    summary = {
        "views": len(views),
        "status_counts": counts,
        "cut_ms": ({"n": len(cuts), "min": min(cuts), "median": float(np.median(cuts)), "p95": float(np.percentile(cuts, 95)),
                    "max": max(cuts)} if cuts else None),
        "params": asdict(params),
        "video_size": list(n_video) if n_video else None,
        "contact_sheets": sheets,
        "timing_s": {"frame_diffs": round(t_mad, 1), "total": round(time.perf_counter() - t_start, 1)},
        "frames_scanned": len(mad),
    }
    doc = {"session_id": session_dir.name, "t0_ns": t0, "summary": summary, "views": [asdict(v) for v in views]}
    tmp = views_dir / "views.json.tmp"
    tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    tmp.replace(views_dir / "views.json")
    log.info("segmentation %s: %s", session_dir.name, {k: summary[k] for k in ("views", "status_counts", "timing_s")})
    return summary


def _atomic_imwrite(path: Path, img: np.ndarray, params: list[int]) -> None:
    """Write via a temp file + rename: live consumers may fetch a view while it's being written."""
    tmp = path.with_name(f"{path.stem}.tmp{path.suffix}")   # keep the extension: cv2 picks the format from it
    if not cv2.imwrite(str(tmp), img, params):
        raise OSError(f"could not write {path.name}")
    tmp.replace(path)


def _write_view(views_dir: Path, idx: int, img: np.ndarray) -> None:
    _atomic_imwrite(views_dir / f"view_{idx:04d}.png", img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    thumb = cv2.resize(img, (480, 270), interpolation=cv2.INTER_AREA)
    _atomic_imwrite(views_dir / "thumbs" / f"view_{idx:04d}.jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 85])


def load_views(session_dir: Path) -> dict[str, Any] | None:
    p = session_dir / "views" / "views.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))
