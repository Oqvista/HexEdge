"""The item bench: the board owner's unused items, in the fixed column of slots at the left edge of the screen.

User request 2026-11-30: "they are always at fixed slots in every image, so no spatial detection: is the slot
filled, if yes image matching. An unfilled slot always looks the same. It's impossible to leave empty slots
between items, so scanning from top to bottom the first empty slot can stop."

Measured at 1440p (sessions 2026-11-27 .. 30): 10 slots, each 63 x 62 px at x 12, from y 347, 72 px apart, the
icon 52 px inside at +5. The column is the board owner's (it changes when you scout).

* **Empty or filled:** mean absolute difference to the empty slot's look. 400 random views of 9 games: empty
  slots 0-4.6 (two near-identical looks), filled ones 40 and up, so ``EMPTY_DIFF`` = 20. No view had a filled slot
  below an empty one. The empty look is the median of slot 10 (almost never filled) over the saved views, built
  on first use (``data/calibration/<profile>/item_bench_empty.png``). Without it: a slot is empty when its icon
  area is all near-black.
* **Which item:** the icon, scaled to the unit item-slot size, against MetaTFT's renders with
  :class:`.items.MetaItems` (consumables and armory items included: duplicators, removers, reforger, trait
  consumables). The slot is known to be filled, so a weak match gives an unnamed item, never "no item". Items
  MetaTFT doesn't list (the orange anvil with a count, seen in slot 1 of many views) come out unnamed.
"""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .items import PAD, MetaItems

log = logging.getLogger(__name__)

X, Y0, W, H, PITCH, N = 12, 347, 63, 62, 72, 10       # 1440p
ICON_OFF, ICON = 5, 52
EMPTY_DIFF = 20.0
NAME_SCORE, NAME_MARGIN = 0.70, 0.08                    # below both: an item, but unnamed
EMPTY_FILE = "item_bench_empty.png"


def slot_boxes(shape: tuple[int, ...]) -> list[tuple[int, int, int, int]]:
    """The 10 slot boxes ``(x, y, w, h)`` for a picture of this size (the UI scales with the height)."""
    s = shape[0] / 1440.0
    return [(round(X * s), round((Y0 + k * PITCH) * s), round(W * s), round(H * s)) for k in range(N)]


def build_empty(sessions_dir: Path, max_views: int = 200) -> np.ndarray | None:
    """The empty slot's look (1440p): the median of slot 10 over saved 1440p views."""
    files = sorted(sessions_dir.glob("*/views/view_*.png"))
    random.Random(0).shuffle(files)
    crops = []
    for f in files[:max_views * 2]:
        im = cv2.imread(str(f))
        if im is None or im.shape[0] != 1440:
            continue
        x, y, w, h = slot_boxes(im.shape)[N - 1]
        crops.append(im[y:y + h, x:x + w])
        if len(crops) >= max_views:
            break
    if len(crops) < 10:
        return None
    return np.median(np.stack(crops), axis=0).astype(np.uint8)


def ensure_empty(cfg: Any, profile_id: str | None) -> np.ndarray | None:
    p = cfg.calibration_dir / (profile_id or "default") / EMPTY_FILE
    if p.exists():
        im = cv2.imread(str(p))
        if im is not None:
            return im
    im = build_empty(cfg.sessions_dir)
    if im is not None:
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), im)
        log.info("item bench: empty-slot look built from your saved views -> %s", p)
    return im


class ItemBench:
    def __init__(self, matcher: MetaItems | None, empty: np.ndarray | None):
        self.matcher, self.empty = matcher, empty

    def is_empty(self, crop: np.ndarray) -> bool:
        if self.empty is not None:
            ref = self.empty if self.empty.shape[:2] == crop.shape[:2] else cv2.resize(self.empty, crop.shape[1::-1])
            return float(np.abs(crop.astype(np.float32) - ref.astype(np.float32)).mean()) < EMPTY_DIFF
        h, w = crop.shape[:2]
        o = int(round(ICON_OFF * h / H))
        inner = cv2.cvtColor(crop[o:h - o, o:w - o], cv2.COLOR_BGR2HSV)[..., 2]
        return float((inner < 30).mean()) > 0.9

    def name(self, img: np.ndarray, box: tuple[int, int, int, int]) -> tuple[str | None, str | None, float]:
        if self.matcher is None:
            return None, None, 0.0
        x, y, w, h = box
        s = h / H
        ix, iy, isz = x + round(ICON_OFF * s), y + round(ICON_OFF * s), round(ICON * s)
        f = self.matcher.slot / isz                                    # to the item-slot scale the renders are at
        m = int(round(PAD / f))
        crop = img[max(0, iy - m):iy + isz + m, max(0, ix - m):ix + isz + m]
        crop = cv2.resize(crop, (self.matcher.slot + 2 * PAD, self.matcher.slot + 2 * PAD), interpolation=cv2.INTER_AREA)
        sc = self.matcher.scores(crop)
        j, score, margin = self.matcher.decide(sc)
        conf = round(0.5 * min(1.0, max(0.0, score - 0.5) / 0.4) + 0.5 * min(1.0, max(0.0, margin) / 0.15), 3)
        if score < NAME_SCORE and margin < NAME_MARGIN:
            return None, None, conf
        return self.matcher.ids[j], self.matcher.names[j], conf

    def read(self, img: np.ndarray) -> list[dict[str, Any]]:
        """Filled slots from the top, stopping at the first empty one: ``[{slot, item_id, name, confidence, box}]``."""
        out = []
        for k, (x, y, w, h) in enumerate(slot_boxes(img.shape)):
            crop = img[y:y + h, x:x + w]
            if crop.shape[:2] != (h, w) or self.is_empty(crop):
                break
            item_id, name, conf = self.name(img, (x, y, w, h))
            out.append({"slot": k + 1, "item_id": item_id, "name": name, "confidence": conf, "box": [x, y, w, h]})
        return out
