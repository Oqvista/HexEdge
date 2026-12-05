"""M1 acceptance (a): are key timestamps aligned to video frames within +-1 frame?

Procedure (see README "M1 acceptance"):

1. Open ``http://127.0.0.1:8765/static/stopwatch.html`` maximised (F11 is best).
   The page flips the whole screen black <-> white on every press of the
   ``next_board`` key.
2. Record about 2 minutes while pressing the key every few seconds, with the
   stopwatch page focused.
3. ``python -m hexedge_recorder check-alignment <session>``

For each key press at ``t_k``, *expected* is the first frame whose capture time
``t_ns >= t_k``; *observed* is the first frame where the flip is visible. The
browser needs a few ms to render, so ``offset = observed - expected`` should be
0 or 1. A negative offset would mean the two clocks disagree. With dxcam we also
report input-to-display latency from the frame's DXGI present time.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..config import AppConfig

FLIP_THRESHOLD = 30.0  # mean-grey jump (0..255) that counts as a flip


def load_frames(session: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(t_ns, present_ns)`` arrays indexed by frame_idx from frames.csv."""
    t, p = [], []
    with (session / "frames.csv").open(encoding="ascii") as f:
        for row in csv.DictReader(f):
            t.append(int(row["t_ns"]))
            p.append(int(row.get("present_ns") or 0))
    return np.asarray(t, dtype=np.int64), np.asarray(p, dtype=np.int64)


def load_events(session: Path, actions: tuple[str, ...] = ("next_board",)) -> list[dict[str, Any]]:
    out = []
    with (session / "events.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                ev = json.loads(line)
                if ev.get("action") in actions:
                    out.append(ev)
    return out


def frame_means(video: Path, max_frames: int | None = None) -> np.ndarray:
    """Mean grey level of each decoded frame (downscaled), in decode order."""
    import av
    import cv2

    means: list[float] = []
    with av.open(str(video)) as c:
        stream = c.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in c.decode(stream):
            img = frame.to_ndarray(format="gray")
            small = cv2.resize(img, (64, 36), interpolation=cv2.INTER_AREA)
            means.append(float(small.mean()))
            if max_frames and len(means) >= max_frames:
                break
    return np.asarray(means)


def detect_flips(means: np.ndarray, threshold: float = FLIP_THRESHOLD) -> list[int]:
    """Frame indices where the mean grey jumps by more than ``threshold`` vs the previous frame."""
    flips: list[int] = []
    d = np.abs(np.diff(means))
    i = 0
    while i < len(d):
        if d[i] > threshold:
            flips.append(i + 1)
            i += 2  # a partially rendered flip can spread over two frames; count it once
        else:
            i += 1
    return flips


def match(key_t: list[int], frame_t: np.ndarray, flips: list[int], fps: int) -> list[dict[str, Any]]:
    """Pair each key press with the first unused flip at or after ``t_k - 2 frames``."""
    interval = 1_000_000_000 // fps
    res = []
    fi = 0
    for tk in key_t:
        expected = int(np.searchsorted(frame_t, tk, side="left"))
        while fi < len(flips) and frame_t[flips[fi]] < tk - 2 * interval:
            fi += 1
        if fi >= len(flips) or frame_t[flips[fi]] > tk + 10 * interval:
            res.append({"t_ns": tk, "expected": expected, "observed": None, "offset": None})
            continue
        obs = flips[fi]
        fi += 1
        res.append({"t_ns": tk, "expected": expected, "observed": obs, "offset": obs - expected})
    return res


def check_alignment(session: Path, cfg: AppConfig | None = None) -> dict[str, Any]:
    manifest = json.loads((session / "manifest.json").read_text(encoding="utf-8"))
    fps = int(manifest["fps"])
    frame_t, present = load_frames(session)
    keys = [int(e["t_ns"]) for e in load_events(session)]
    means = frame_means(session / "video.mp4")
    n = min(len(means), len(frame_t))
    flips = detect_flips(means[:n])
    pairs = match(keys, frame_t[:n], flips, fps)
    offsets = [p["offset"] for p in pairs if p["offset"] is not None]
    latencies = []
    for p in pairs:
        if p["observed"] is not None and present[p["observed"]] > 0:
            latencies.append((int(present[p["observed"]]) - p["t_ns"]) / 1e6)
    within = [o for o in offsets if abs(o) <= 1]
    hist: dict[str, int] = {}
    for o in offsets:
        hist[str(o)] = hist.get(str(o), 0) + 1
    report = {
        "session": session.name,
        "frames_video": int(len(means)),
        "frames_csv": int(len(frame_t)),
        "key_presses": len(keys),
        "flips_detected": len(flips),
        "matched": len(offsets),
        "unmatched_keys": sum(1 for p in pairs if p["offset"] is None),
        "offset_histogram_frames": dict(sorted(hist.items(), key=lambda kv: int(kv[0]))),
        "within_pm1": len(within),
        "input_to_present_ms": ({"min": round(min(latencies), 1), "median": round(float(np.median(latencies)), 1),
                                 "max": round(max(latencies), 1)} if latencies else None),
        "pass": bool(offsets) and len(within) == len(offsets) and len(offsets) >= 0.9 * len(keys),
    }
    hints = []
    if len(means) and float(means.max() - means.min()) < 5.0:
        hints.append(f"The captured monitor (#{manifest.get('monitor', 0)}) barely changed during the run. "
                     "Put the stopwatch page on that monitor, in front and fullscreen (F11).")
    if manifest.get("duration_s", 0) < 60:
        hints.append("Recording is shorter than 60 s; record about 2 minutes with a press every few seconds.")
    if hints:
        report["hints"] = hints
    return report
