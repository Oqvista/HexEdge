"""More than one frame per view: the settled frames of a view against animations over unit models.

A board view stays on screen for several frames after the board switch settles
(measured 2026-11-28: median 7-13 frames at 15 fps, ``cut_frame..f_last``); the
units stage used to look at one of them. Spell effects, item and gold pop-ups
and level-up flashes last a few hundred milliseconds, so the other frames
usually show the unit without them. Nothing is captured for this: the frames
are in the recording already.

Per planning view (units stand still; combat views are left as they are):

1. **Align**: decode up to ``MAX_EXTRA`` of the view's other settled frames and
   find each unit's health bar again within ``ALIGN_PX`` (its crop box moves
   with it). Far-bench units without a visible bar keep their box. A frame
   where the bar isn't found (moved, or hidden by an effect) is skipped.
2. **Median**: the per-pixel median of a unit's crops over those frames keeps
   the model (its idle animation barely moves) and drops short effects.
3. **Animation pixels**: a crop's pixels much brighter than the median
   (effects are mostly additive glows) are animation; ``animated`` is their
   share of the view's crop. The **repaired** crop replaces them by the median.
4. **Recognition** averages the embeddings of the view's crop and up to 4 more
   of the view's frames (``MEAN_FRAMES``), then classifies that average.

Why the average (``python -m hexedge_recorder multiframe-eval``, 2026-11-29, 4,658 labelled
crops of 5 sessions, each session classified against the other sessions' labels; 221 of them
at least 5 % animated):

| crops used        | fine-tuned: all / animated | base DINOv2: all / animated |
|-------------------|----------------------------|-----------------------------|
| the view's (old)  | 95.53 % / 90.95 %          | 72.05 % / 52.49 %           |
| mean of 5 frames  | 95.64 % / 91.86 %          | 73.22 % / 56.56 %           |
| cleanest frame    | 95.26 % / 85.99 %          | 72.54 % / 57.92 %           |
| median image      | 94.53 % / 80.54 %          | 71.22 % / 53.85 %           |
| repaired crop     | 95.41 % / 88.69 %          | 72.11 % / 50.64 %           |

The average is the only one better than the view's crop in every column. The fine-tuned
model was trained on exactly the view's crops of these labels, which favours the old way;
the base model has no such bias. Crops labelled "not visible" can't be scored, though they
are the ones extra frames could help most.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

MAX_EXTRA = 8          # extra frames per view (evenly spread over the settled frames)
MIN_FRAMES = 3         # crops needed for a median
ALIGN_PX = 6.0         # bar search radius at 1440p (scaled with the image)
DIFF_T = 40            # |crop - median| (max over channels) for an animation pixel ...
BRIGHT_T = 20          # ... that is also this much brighter than the median (effects glow)


def extra_frames(view: dict[str, Any], max_extra: int = MAX_EXTRA) -> list[int]:
    """The view's other settled frames (after the board switch), evenly spread, at most ``max_extra``."""
    fi = view.get("frame_idx")
    lo = view.get("cut_frame") if view.get("cut_frame") is not None else view.get("f_first")
    hi = view.get("f_last")
    if fi is None or lo is None or hi is None:
        return []
    cand = [f for f in range(int(lo), int(hi) + 1) if f != fi]
    if len(cand) <= max_extra:
        return cand
    pick = np.linspace(0, len(cand) - 1, max_extra).round().astype(int)
    return [cand[i] for i in sorted(set(pick.tolist()))]


def _box(img: np.ndarray, box: list[int], dx: int, dy: int) -> np.ndarray | None:
    x, y, w, h = box
    x, y = x + dx, y + dy
    if x < 0 or y < 0 or x + w > img.shape[1] or y + h > img.shape[0]:
        return None
    return img[y:y + h, x:x + w]


def mask_items(crop: np.ndarray, ignore: list[list[int]]) -> np.ndarray:
    """Grey out item icons (crop coordinates), like the view's own crop."""
    out = crop.copy()
    for bx, by, bw, bh in ignore:
        out[max(0, by):max(0, by + bh), max(0, bx):max(0, bx + bw)] = 128
    return out


def aligned_crops(frames: list[np.ndarray], units: list[Any], bars_of) -> list[list[np.ndarray]]:
    """Per unit, its crop in each extra frame where it can be found (``bars_of(frame)`` -> bars).

    ``units``: detections of the view (``bar`` [x, y, w, h], ``crop`` box, ``anchor``)."""
    out: list[list[np.ndarray]] = [[] for _ in units]
    for img in frames:
        s = img.shape[0] / 1440.0
        bars = None
        for k, u in enumerate(units):
            if u.anchor != "bar" or not u.bar:
                c = _box(img, u.crop, 0, 0)          # far bench: no bar, the slot doesn't move
            else:
                if bars is None:
                    bars = bars_of(img)
                bx, by = u.bar[0], u.bar[1]
                best = min(bars, key=lambda b: (b.x - bx) ** 2 + (b.y - by) ** 2, default=None)
                if best is None or abs(best.x - bx) > ALIGN_PX * s or abs(best.y - by) > ALIGN_PX * s:
                    continue
                c = _box(img, u.crop, best.x - bx, best.y - by)
            if c is not None:
                out[k].append(c)
    return out


# How recognition uses the view's other frames (decided by ``multiframe-eval``; see the table above)
VARIANT = "mean_frames"
MEAN_FRAMES = 5           # the view's crop + up to 4 more frames, spread over the settled ones


def variant(uf: "UnitFrames") -> list[np.ndarray] | None:
    """The extra crops whose embeddings are averaged with the view's crop (None: not enough frames)."""
    return uf.picks if uf.median is not None and uf.picks else None


def query_embeddings(main: np.ndarray, groups: dict[int, np.ndarray]) -> np.ndarray:
    """Embeddings to classify with: per unit ``i`` in ``groups``, the mean of its view-crop embedding and
    the embeddings of its extra crops (``groups[i]``, one row each); others keep the view-crop embedding."""
    q = main.astype(np.float32).copy()
    n = lambda e: e / np.maximum(np.linalg.norm(e, axis=-1, keepdims=True), 1e-6)
    for i, extra in groups.items():
        q[i] = np.vstack([n(main[i:i + 1]), n(extra)]).mean(axis=0)
    return n(q)


@dataclass
class UnitFrames:
    """What the extra frames say about one unit."""

    frames: int                       # crops used (the view's own + aligned extra ones)
    animated: float                   # share of the view's crop that is animation
    median: np.ndarray | None         # per-pixel median crop (None with fewer than MIN_FRAMES)
    repaired: np.ndarray | None       # the view's crop, animation pixels replaced by the median
    clean: np.ndarray | None          # the crop with the least animation
    clean_animated: float = 0.0
    picks: list[np.ndarray] | None = None   # up to MEAN_FRAMES - 1 extra crops (items masked) for the average


def animation_mask(crop: np.ndarray, median: np.ndarray, ignore: list[list[int]] | None = None) -> np.ndarray:
    """Pixels of ``crop`` that are an effect over the model: far from the median and brighter than it."""
    c, m = crop.astype(np.int16), median.astype(np.int16)
    diff = np.abs(c - m).max(axis=2)
    brighter = c.max(axis=2) - m.max(axis=2)
    mask = ((diff >= DIFF_T) & (brighter >= BRIGHT_T)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))   # single noisy pixels aren't effects
    for bx, by, bw, bh in ignore or []:
        mask[max(0, by):max(0, by + bh), max(0, bx):max(0, bx + bw)] = 0
    return mask.astype(bool)


def combine(main: np.ndarray, extra: list[np.ndarray], ignore: list[list[int]]) -> UnitFrames:
    """Median, animation share and repaired/clean crops of one unit (``main``: the view's crop, items masked)."""
    crops = [main] + [mask_items(c, ignore) for c in extra if c.shape == main.shape]
    if len(crops) < MIN_FRAMES:
        return UnitFrames(frames=len(crops), animated=0.0, median=None, repaired=None, clean=None)
    med = np.median(np.stack(crops), axis=0).astype(np.uint8)
    area = max(1, main.shape[0] * main.shape[1])
    masks = [animation_mask(c, med, ignore) for c in crops]
    shares = [float(m.sum()) / area for m in masks]
    rep = main.copy()
    rep[masks[0]] = med[masks[0]]
    k = int(np.argmin(shares))
    extra_c = crops[1:]
    pick = np.linspace(0, len(extra_c) - 1, min(MEAN_FRAMES - 1, len(extra_c))).round().astype(int)
    return UnitFrames(frames=len(crops), animated=round(shares[0], 4), median=med, repaired=rep,
                      clean=crops[k], clean_animated=round(shares[k], 4),
                      picks=[extra_c[i] for i in sorted(set(pick.tolist()))])
