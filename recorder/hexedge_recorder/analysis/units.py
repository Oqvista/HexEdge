"""Stage 4: units on board and bench, anchored on their health bars.

Geometry measured on ``20261127-204440`` (2560x1440, PBE, 2026-11-28); all
values are 1440p reference pixels, scaled with the frame height, and every one
can be overridden in the calibration profile's ``units`` section
(:class:`UnitParams`):

* **Health bar:** a fill 84 x 5-7 px (green: your units; red: everyone else's,
  from your point of view) inside a dark frame, split by HP tick marks into
  segments 1 px apart. A mana bar (blue) runs under it. Damaged bars are
  shorter from the right; the left end is the stable anchor.
* **Star marker** left of the bar: bronze single chevron = 1 star, silver
  diamond = 2, gold double chevron = 3 (the profile's ``star_N`` templates).
* **Items:** 0-3 icons of 32 px with a dark border, left-aligned under the
  bar from ``x0 - 14`` at a 35 px pitch, top at ``y + 16``.
* **Foot point** (where the unit stands): ``x0 + foot_dx``,
  ``y + foot_dy + slope * (y - 600)``. Fitted so the most bars land on a hex
  centre or bench slot: own board 83 % within 0.22 hex widths (dx 39, dy 132,
  slope -0.05), scouted board 75 % (dx 35, dy 122, slope 0; planning views).
* **Whose units:** on your board, green bars are yours and red bars are
  enemies (combat). On a scouted board the owner's units have red bars on the
  far half and far bench; green bars there are yours, visiting in combat.
  PvE minions have orange bars and are ignored. Tacticians have a larger bar
  (with name and level) and fail the size filter.

Positions are only meaningful while units stand on hexes, so during combat
``cell`` stays null and only ``foot`` is given.
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import calibrate as cal

log = logging.getLogger(__name__)

REF_H = 1440.0
DEFAULT_COLORS = {"own": (60, 232, 252), "other": (1, 228, 223)}   # HSV samples from the 2560x1440 profile


@dataclass
class UnitParams:
    """Detection geometry in 1440p reference pixels (see the module docstring for how each was measured)."""

    bar_h_min: float = 4
    bar_h_max: float = 9
    bar_full_w: float = 84
    # minimum fill size (2026-11-28): the frame is always full size, only the fill shrinks with lost HP, and in
    # planning every unit is at full HP. Shorter / squarer candidates were item-icon corners (e.g. Sterak's Gage)
    # and model fragments: 15 detections, 13 of them in planning; the 2 in combat are nearly dead units we lose.
    bar_min_w: float = 20
    bar_min_aspect: float = 2.5   # fill width / height
    bar_max_w: float = 100        # tactician bars are wider
    merge_gap: float = 6          # HP tick marks split the fill
    hue_tol: float = 8
    sat_min: float = 150
    val_min: float = 120
    ui_right: float = 0.88        # ignore bars right of this fraction of the width (player list)
    # foot point = where the unit stands: the centre of its hex / bench slot, estimated from the bar. Refit
    # 2026-11-29 on 775 units of 100 checked views (least squares to the true hex / slot centre, 10 % trimmed):
    # a unit with items carries its bar higher (the item row sits under the bar), by ``*_item_dy``. Cell + bench
    # right: 91.5 % -> 96.1 % (2-fold cross-validation over the views).
    own_foot_dx: float = 43
    own_foot_dy: float = 111.7
    own_foot_slope: float = -0.05
    own_item_dy: float = 24.6
    scout_foot_dx: float = 31.3
    scout_foot_dy: float = 116.9
    scout_foot_slope: float = 0.01
    scout_item_dy: float = 32.4
    foot_ref_y: float = 600
    # the crop's centre right of the bar's left end: NOT the foot dx. Crops must stay pixel-identical when the
    # foot model changes (labels follow their crops by image match; a 4 px shift detached them, 2026-11-29).
    own_crop_dx: float = 39
    scout_crop_dx: float = 35
    item_x0: float = -14
    item_y0: float = 16
    item_size: float = 32
    item_pitch: float = 35
    item_ring_dark: float = 75    # mean V of an icon's 2 px border ring must be below this (dark frame)
    item_min_sim: float = 0.45    # cross-correlation to a Data Dragon icon, else "unknown item" (no DINOv2 only)
    item_min_dino: float = 0.75   # DINOv2 similarity to the nearest icon; below that the slot holds no item
    star_x0: float = -58
    star_x1: float = 4
    star_y0: float = -14
    star_y1: float = 24
    star_min_score: float = 0.45
    crop_w: float = 150
    crop_y0: float = 14
    crop_h: float = 150
    cell_tol: float = 0.4         # hex widths: further from every hex centre / bench slot -> no position
    # tactician name plate (measured 2026-11-28): a saturated HP bar 100-260 x 8-20 px in a dark frame, the level
    # box 35-5 px left of it, the player's name 37-18 px above it. Masked out of unit crops like items.
    plate_min_w: float = 100
    plate_max_w: float = 260
    plate_min_h: float = 8
    plate_max_h: float = 20
    plate_pad_left: float = 40
    plate_pad_top: float = 42
    plate_pad: float = 8
    #: what to do with a plate inside a unit crop: 0 = leave it (default), 1 = grey box, 2 = inpaint.
    #: Measured 2026-11-28 on 28 labelled crops under a plate: unmasked 57 %, grey 50 %, inpaint 50 % top-1
    #: (noise level); the plate mostly hides part of the unit itself. Plates still mark crops as ``occluded``
    #: for the tracker (weaker vote, looser linking).
    plate_mask: float = 0
    # bar shape check (2026-11-28, on 681 labelled units vs 94 "not a unit"): a real bar has a star marker at its
    # left end and sits in a dark frame; a short (damaged) fill ends in a dark empty bar. Keeps 91 % of labelled
    # units (46 of the 61 dropped were second detections of a unit whose proper bar was also found) and rejects
    # 68 % of false detections (fragments on champion models).
    shape_star_strong: float = 0.5     # template score that alone proves a bar
    shape_star_min: float = 0.25       # ... otherwise needed together with the dark frame
    shape_top_dark: float = 60         # mean V of the 2 rows above the fill
    shape_rem_dark: float = 110        # mean V of the empty part of a short fill
    shape_full_w: float = 78           # a fill at least this wide has no empty part to check

    @classmethod
    def from_profile(cls, prof: cal.Profile | None) -> "UnitParams":
        p = cls()
        for k, v in (getattr(prof, "units", None) or {}).items():
            if hasattr(p, k):
                setattr(p, k, float(v))
        return p


@dataclass
class Bar:
    x: int
    y: int
    w: int
    h: int
    color: str                    # "own" (green) | "other" (red)


@dataclass
class ItemSlot:
    slot: int
    item_id: str | None
    name: str | None
    confidence: float
    box: list[int]
    alts: list[Any] = field(default_factory=list)   # [(id, name, score)] runner-ups (MetaTFT matcher only)


@dataclass
class Detection:
    """One unit: its bar, star, items, foot point and (if standing on one) its hex or bench slot."""

    idx: int
    bar: list[int]
    color: str
    side: str                       # "owner" (the board owner's unit) | "visitor" (someone else's, in combat)
    hp: float | None                # fill width / full width (1.0 = full HP); None without a visible bar
    anchor: str = "bar"             # "bar" | "slot" (a far-bench unit whose bar hides under the stage strip) |
    #                                 "heatmap" (no bar found: the slot model says a unit stands on this slot)
    star: int | None = None
    star_conf: float = 0.0
    items: list[dict[str, Any]] = field(default_factory=list)
    foot: list[float] = field(default_factory=list)
    zone: str = "board"             # board | bench
    screen_row: int | None = None
    screen_col: int | None = None
    row: int | None = None          # owner's perspective, row 0 = their back row
    col: int | None = None
    cell: str | None = None         # cell_N, N = 7 * row + col + 1
    bench_slot: int | None = None
    cell_dist: float | None = None
    slot_score: float | None = None   # the slot model's score where it placed or found this unit (occupancy.py)
    crop: list[int] = field(default_factory=list)   # x, y, w, h of the unit crop
    plates: list[list[int]] = field(default_factory=list)   # tactician name plates overlapping the crop (masked)
    occluded: float = 0.0           # share of the crop covered by name plates
    covered: float = 0.0            # share of the crop covered by units standing in front (see covered_shares)


# ---------------------------------------------------------------------------
# health bars
# ---------------------------------------------------------------------------

def _scale(img: np.ndarray) -> float:
    return img.shape[0] / REF_H


def bar_colors(prof: cal.Profile | None) -> dict[str, tuple[int, int, int]]:
    """HSV of the own (green) and other (red) bar fills from the profile's colour samples."""
    out = dict(DEFAULT_COLORS)
    for c in getattr(prof, "colors", None) or []:
        if c.label == "own_unit_bar":
            out["own"] = tuple(c.hsv)
        elif c.label in ("scouted_unit_bar", "enemy_unit_bar"):
            out["other"] = tuple(c.hsv)
    return out


def _mask(hsv: np.ndarray, sample: tuple[int, int, int], p: UnitParams) -> np.ndarray:
    h, s, v = sample
    smin, vmin = int(min(p.sat_min, s - 80)), int(min(p.val_min, v - 90))
    lo, hi = int(h - p.hue_tol), int(h + p.hue_tol)
    m = cv2.inRange(hsv, np.array([max(lo, 0), smin, vmin], np.uint8), np.array([min(hi, 179), 255, 255], np.uint8))
    if lo < 0:
        m |= cv2.inRange(hsv, np.array([180 + lo, smin, vmin], np.uint8), np.array([179, 255, 255], np.uint8))
    if hi > 179:
        m |= cv2.inRange(hsv, np.array([0, smin, vmin], np.uint8), np.array([hi - 180, 255, 255], np.uint8))
    return m


def find_bars(img: np.ndarray, prof: cal.Profile | None, p: UnitParams | None = None) -> list[Bar]:
    """Health-bar fills (own = green, other = red), tick-mark segments merged, size-filtered."""
    p = p or UnitParams.from_profile(prof)
    s = _scale(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    out: list[Bar] = []
    for color, sample in bar_colors(prof).items():
        n, _, st, _ = cv2.connectedComponentsWithStats(_mask(hsv, sample, p))
        segs = sorted((tuple(int(v) for v in st[i][:4]) for i in range(1, n)
                       if p.bar_h_min * s <= st[i][3] <= p.bar_h_max * s), key=lambda t: (t[0], t[1]))
        merged: list[list[int]] = []
        for x, y, w, h in segs:
            for b in merged:
                if abs(b[1] - y) <= 2 * s and 0 <= x - (b[0] + b[2]) <= p.merge_gap * s:
                    b[2] = x + w - b[0]
                    b[1], b[3] = min(b[1], y), max(b[3], h)
                    break
            else:
                merged.append([x, y, w, h])
        for x, y, w, h in merged:
            if (p.bar_min_w * s <= w <= p.bar_max_w * s and w >= p.bar_min_aspect * h
                    and x < p.ui_right * img.shape[1] and _framed(img, x, y, w, h, s)):
                out.append(Bar(x, y, w, h, color))
    return out


def bar_shape_ok(img: np.ndarray, bar: Bar, p: UnitParams, stars: "StarTemplates | None") -> bool:
    """Does this candidate have a health bar's fixed shape (see ``UnitParams.shape_*``)?"""
    s = _scale(img)
    V = cv2.cvtColor(img[max(0, bar.y - int(3 * s)):bar.y + bar.h + 1, max(0, bar.x):bar.x + int(86 * s)],
                     cv2.COLOR_BGR2HSV)[..., 2].astype(np.float32)
    top_rows = max(1, int(round(2 * s)))
    off = bar.y - max(0, bar.y - int(3 * s))
    top = float(V[max(0, off - top_rows):off, :int(84 * s)].mean()) if off > 0 else 255.0
    framed = top <= p.shape_top_dark
    if framed and bar.w < p.shape_full_w * s:
        rem = V[off:off + bar.h, bar.w + int(2 * s):int(82 * s)]
        framed = rem.size == 0 or float(rem.mean()) <= p.shape_rem_dark
    if stars is None or not stars.items:
        return framed
    star = max(stars.scores(img, bar, p).values() or [-1.0])
    return star >= p.shape_star_strong or (framed and star >= p.shape_star_min)


def _framed(img: np.ndarray, x: int, y: int, w: int, h: int, s: float) -> bool:
    """A real bar sits in a dark frame: the rows right above and below the fill are dark."""
    pad = max(1, int(round(2 * s)))
    above = img[max(0, y - pad):y, x:x + w]
    below = img[y + h:y + h + pad, x:x + w]
    if above.size == 0 or below.size == 0:
        return False
    v = lambda a: float(cv2.cvtColor(a, cv2.COLOR_BGR2HSV)[..., 2].mean())  # noqa: E731
    return min(v(above), v(below)) < 110


# ---------------------------------------------------------------------------
# star, items, crop
# ---------------------------------------------------------------------------

class StarTemplates:
    """The profile's ``star_1``/``star_2``/``star_3`` template crops (same resolution as the profile)."""

    def __init__(self, prof: cal.Profile | None, templates_dir: Path | None):
        self.items: list[tuple[int, np.ndarray]] = []
        for t in getattr(prof, "templates", None) or []:
            if not t.label.startswith("star_") or templates_dir is None:
                continue
            img = cv2.imread(str(templates_dir / t.file))
            if img is not None:
                self.items.append((int(t.label.split("_")[1]), img))

    def scores(self, img: np.ndarray, bar: Bar, p: UnitParams) -> dict[int, float]:
        """Best template score per star level in the marker window left of the bar."""
        s = _scale(img)
        x0, x1 = max(0, int(bar.x + p.star_x0 * s)), min(img.shape[1], int(bar.x + p.star_x1 * s))
        y0, y1 = max(0, int(bar.y + p.star_y0 * s)), min(img.shape[0], int(bar.y + p.star_y1 * s))
        win = img[y0:y1, x0:x1]
        best: dict[int, float] = {}
        for star, t in self.items:
            if t.shape[0] > win.shape[0] or t.shape[1] > win.shape[1]:
                continue
            r = float(cv2.matchTemplate(win, t, cv2.TM_CCOEFF_NORMED).max())
            best[star] = max(best.get(star, -1.0), r)
        return best

    def classify(self, img: np.ndarray, bar: Bar, p: UnitParams) -> tuple[int | None, float]:
        if not self.items:
            return None, 0.0
        best = self.scores(img, bar, p)
        if not best:
            return None, 0.0
        ranked = sorted(best.items(), key=lambda kv: -kv[1])
        star, score = ranked[0]
        if score < p.star_min_score:
            return None, 0.0
        margin = score - (ranked[1][1] if len(ranked) > 1 else 0.0)
        return star, round(min(1.0, max(0.0, 0.5 * score + margin)), 3)


_RADIANT = re.compile(r"^radiant\s+", re.I)


def item_family(name: str) -> str:
    """Items sharing the same art: "Radiant Sunfire Cape" -> "sunfire cape" (40 of 156 icons have a Radiant twin)."""
    return _RADIANT.sub("", name).strip().lower()


class ItemIcons:
    """Data Dragon item icons, matched against the item slots under a health bar.

    Measured 2026-11-28 (PBE footage vs. Data Dragon 16.23.1, the newest):

    * Your 8 corrected item slots: pixel cross-correlation alone got 5 right,
      DINOv2 image features 8, both combined 8. Cross-correlation failed by
      holding back whenever a Radiant twin (same art) came close, and by
      confusing similar fiery icons (Sunfire Cape vs Hand of Justice).
    * 40 random item crops judged by eye: combined about 30 of 31 real icons
      right; DINOv2 alone missed some that cross-correlation got (e.g.
      Archangel's Staff).
    * Blank crops (a slot detected where there is no item) have a best DINOv2
      similarity of at most 0.71; real icons at least 0.79 (the corrected ones
      at least 0.90). So below ``item_min_dino`` (0.75) a slot holds no item.

    Combined score: cross-correlation and DINOv2 similarity, each standardised
    over all icons, added up. Radiant twins form one family: the family is
    decided first, then the better-scoring member. Items missing from Data
    Dragon (new on the PBE) still come out as the nearest icon. Without DINOv2
    (no download allowed), cross-correlation alone, with a margin over the next
    family (``match``).
    """

    SIZES = (22, 24, 26)        # icon art inside the 32 px slot (1440p) after its frame
    SLOT = 28                   # the slot's inner area the icons slide over

    def __init__(self, icons: list[tuple[str, str, np.ndarray]], embedder: Any = None,
                 examples: list[tuple[str, str, np.ndarray]] | None = None):
        """``icons``: Data Dragon art. ``examples``: slot images from your footage (:mod:`.item_refs`), including
        custom items; matched the same way, one reference each."""
        examples = examples or []
        refs = icons + examples
        self.ids = [i for i, _, _ in refs]
        self.names = [n for _, n, _ in refs]
        self.fam = [item_family(n) for n in self.names]
        self.n_icons, self.n_examples = len(icons), len(examples)
        # cross-correlation templates: icon art as is; an example's art is its slot without the 2 px frame
        arts = [im for _, _, im in icons] + [im[2:-2, 2:-2] for _, _, im in examples]
        self.vecs = {k: np.stack([self._vec(cv2.resize(im, (k, k), interpolation=cv2.INTER_AREA))
                                  for im in arts]) for k in self.SIZES} if refs else {}
        use = refs and embedder is not None and str(getattr(embedder, "name", "")).startswith("dinov2")
        self.embedder = embedder if use else None
        # icons rendered at in-game size first, like the 32 px slots they are compared with; examples already are
        self.E = (self.embedder.embed([cv2.resize(cv2.resize(im, (28, 28), interpolation=cv2.INTER_AREA), (32, 32))
                                       for _, _, im in icons] + [im for _, _, im in examples])
                  if self.embedder is not None else None)

    @staticmethod
    def _vec(im: np.ndarray) -> np.ndarray:
        v = im.astype(np.float32).reshape(-1)
        v -= v.mean()
        n = np.linalg.norm(v)
        return v / n if n > 1e-6 else v

    @classmethod
    def load(cls, index: dict[str, Any] | None, cache_dir: Path, embedder: Any = None,
             examples: list[tuple[str, str, np.ndarray]] | None = None) -> "ItemIcons":
        icons = []
        for e in (index or {}).get("items") or []:
            p = cache_dir / "ddragon" / str(e.get("icon") or "")
            im = cv2.imread(str(p)) if e.get("icon") and p.exists() else None
            if im is not None:
                icons.append((e["id"], e["name"], im))
        return cls(icons, embedder, examples)

    def scores(self, inner: np.ndarray) -> np.ndarray:
        """Best cross-correlation per icon over all scales and shifts of the icon inside the slot."""
        slot = cv2.resize(inner, (self.SLOT, self.SLOT), interpolation=cv2.INTER_AREA)
        best = np.full(len(self.ids), -1.0, np.float32)
        for k, M in self.vecs.items():
            n = self.SLOT - k + 1
            wins = np.stack([self._vec(slot[y:y + k, x:x + k]) for y in range(0, n, 2) for x in range(0, n, 2)])
            best = np.maximum(best, (wins @ M.T).max(axis=0))
        return best

    def _by_family(self, sc: np.ndarray) -> tuple[int, float]:
        """Best icon and its margin over the best icon of any *other* family."""
        best: dict[str, int] = {}
        for j, f in enumerate(self.fam):
            if f not in best or sc[j] > sc[best[f]]:
                best[f] = j
        ranked = sorted(best.values(), key=lambda j: -sc[j])
        return ranked[0], float(sc[ranked[0]] - (sc[ranked[1]] if len(ranked) > 1 else 0.0))

    def match(self, inner: np.ndarray, min_margin: float = 0.03) -> tuple[str | None, str | None, float]:
        """Cross-correlation only: ``(id, name, similarity)``; None if no family is clearly best."""
        if not self.ids or inner.size == 0:
            return None, None, 0.0
        sc = self.scores(inner)
        j, margin = self._by_family(sc)
        sim = round(max(0.0, float(sc[j])), 3)
        if margin < min_margin:
            return None, None, sim
        return self.ids[j], self.names[j], sim

    def match_slots(self, slots: list[np.ndarray], inners: list[np.ndarray], p: "UnitParams",
                    padded: list[np.ndarray] | None = None) -> list[tuple[str | None, str | None, float, bool]]:
        """``(id, name, confidence, is_item)`` per slot (full 32 px slot crop + its inner area). ``padded`` is
        for :class:`.items.MetaItems` (the slot with a margin); this Data Dragon matcher doesn't use it."""
        if not self.ids or not slots:
            return [(None, None, 0.0, True) for _ in slots]
        if self.embedder is None:
            out = []
            for inner in inners:
                item_id, name, sim = self.match(inner)
                out.append((item_id, name, sim, True) if sim >= p.item_min_sim else (None, None, sim, True))
            return out
        D = self.embedder.embed(slots) @ self.E.T                  # type: ignore[union-attr]
        out = []
        for inner, d in zip(inners, D):
            if float(d.max()) < p.item_min_dino:
                out.append((None, None, round(float(d.max()), 3), False))   # no icon there: an empty slot
                continue
            n = self.scores(inner)
            z = (n - n.mean()) / (n.std() + 1e-6) + (d - d.mean()) / (d.std() + 1e-6)
            j, margin = self._by_family(z)
            out.append((self.ids[j], self.names[j], round(min(1.0, 0.5 + margin / 4), 3), True))
        return out


def item_slots(img: np.ndarray, bar: Bar, p: UnitParams, icons: ItemIcons | None) -> list[ItemSlot]:
    """Occupied item slots under a bar (left-aligned; stops at the first empty slot).

    The icons sit on a dark strip whose bottom border (``y + 48``) is solid
    dark exactly as far as the icons reach (measured: 100 px for 3 items, 30
    for 1, none for 0). A slot counts as occupied when most of its stretch of
    that border is dark and (with DINOv2) its picture looks like an item icon.
    """
    s = _scale(img)
    size = int(round(p.item_size * s))
    y = int(round(bar.y + p.item_y0 * s))
    bottom = y + size
    band = img[max(0, bottom - int(2 * s)):bottom + int(2 * s) + 1]
    if band.size == 0:
        return []
    v = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)[..., 2]
    boxes, slots, inners, padded = [], [], [], []
    pad = max(1, int(round(4 * s)))           # the MetaTFT matcher searches a few px around the box
    for k in range(3):
        x = int(round(bar.x + (p.item_x0 + k * p.item_pitch) * s))
        if x < 0 or x + size > img.shape[1] or bottom > img.shape[0]:
            break
        edge = v[:, x + int(3 * s):x + size - int(3 * s)]
        if edge.size == 0 or max(float((row < p.item_ring_dark - 15).mean()) for row in edge) < 0.7:
            break
        m = max(1, int(round(2 * s)))
        boxes.append([x, y, size, size])
        slots.append(img[y:y + size, x:x + size])
        inners.append(img[y + m:y + size - m, x + m:x + size - m])
        py0, px0 = max(0, y - pad), max(0, x - pad)
        pc = img[py0:min(img.shape[0], y + size + pad), px0:min(img.shape[1], x + size + pad)]
        if pc.shape[0] < size + 2 * pad or pc.shape[1] < size + 2 * pad:        # at the picture's edge
            pc = cv2.copyMakeBorder(slots[-1], pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        padded.append(pc)
    if icons is None:
        return [ItemSlot(k + 1, None, None, 0.0, b) for k, b in enumerate(boxes)]
    out = []
    res = icons.match_slots(slots, inners, p, padded)
    alts = getattr(icons, "last_alts", None) or [[] for _ in res]
    for k, (b, (item_id, name, conf, is_item), alt) in enumerate(zip(boxes, res, alts)):
        if not is_item:
            break                                                    # items are left-aligned: nothing after this
        out.append(ItemSlot(k + 1, item_id, name, conf, b, [list(a) for a in alt[:5]]))
    return out


def unit_crop_box(img: np.ndarray, bar: Bar, p: UnitParams, scouted: bool) -> list[int]:
    s = _scale(img)
    cx = bar.x + (p.scout_crop_dx if scouted else p.own_crop_dx) * s
    w, h = p.crop_w * s, p.crop_h * s
    x0, y0 = int(max(0, cx - w / 2)), int(max(0, bar.y + p.crop_y0 * s))
    x1, y1 = int(min(img.shape[1], cx + w / 2)), int(min(img.shape[0], y0 + h))
    return [x0, y0, x1 - x0, y1 - y0]


def find_plates(img: np.ndarray, p: UnitParams) -> list[list[int]]:
    """Mask boxes ``[x, y, w, h]`` of tactician name plates (level box + name + HP bar)."""
    s = _scale(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 1] > 120) & (hsv[..., 2] > 120)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 9), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    out = []
    for x, y, w, h, a in (tuple(int(v) for v in r) for r in st[1:]):
        if not (p.plate_min_w * s <= w <= p.plate_max_w * s and p.plate_min_h * s <= h <= p.plate_max_h * s):
            continue
        if a < 0.8 * w * h or x > p.ui_right * img.shape[1]:
            continue
        pad = max(1, int(3 * s))
        above, below = hsv[max(0, y - pad):y, x:x + w, 2], hsv[y + h:y + h + pad, x:x + w, 2]
        if above.size == 0 or below.size == 0 or min(float(above.mean()), float(below.mean())) >= 90:
            continue          # no dark frame: not a plate
        x0, y0 = int(x - p.plate_pad_left * s), int(y - p.plate_pad_top * s)
        out.append([max(0, x0), max(0, y0), int(x + w + p.plate_pad * s) - max(0, x0),
                    int(y + h + p.plate_pad * s) - max(0, y0)])
    return out


def _overlap(a: list[int], b: list[int]) -> list[int] | None:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    return [x0, y0, x1 - x0, y1 - y0] if x1 > x0 and y1 > y0 else None


def unit_crop(img: np.ndarray, det: Detection, plate_mask: float = 0) -> np.ndarray:
    """The unit's crop with item icons greyed out (items differ between copies of a champion).

    Tactician name plates: see ``UnitParams.plate_mask`` (left as they are by default).
    """
    x, y, w, h = det.crop
    out = img[y:y + h, x:x + w].copy()
    for bx, by, bw, bh in [it["box"] for it in det.items]:
        out[max(0, by - y):max(0, by - y + bh), max(0, bx - x):max(0, bx - x + bw)] = 128
    if det.plates and plate_mask:
        mask = np.zeros(out.shape[:2], np.uint8)
        for bx, by, bw, bh in det.plates:
            mask[max(0, by - y):max(0, by - y + bh), max(0, bx - x):max(0, bx - x + bw)] = 255
        out = cv2.inpaint(out, mask, 5, cv2.INPAINT_TELEA) if plate_mask >= 2 else np.where(mask[..., None] > 0, 128, out).astype(out.dtype)
    return out


def ignore_boxes(det: Detection) -> list[list[int]]:
    """Item and plate boxes in crop coordinates (areas that differ between masking variants)."""
    x, y = det.crop[0], det.crop[1]
    return [[bx - x, by - y, bw, bh] for bx, by, bw, bh in [it["box"] for it in det.items] + det.plates]


# ---------------------------------------------------------------------------
# positions
# ---------------------------------------------------------------------------

def _foot_model(p: UnitParams, scouted: bool, items: int) -> tuple[float, float, float]:
    """``(dx, dy, slope)`` of the foot point below the bar's left end (1440p px); items lift the bar."""
    if scouted:
        return p.scout_foot_dx, p.scout_foot_dy + (p.scout_item_dy if items else 0.0), p.scout_foot_slope
    return p.own_foot_dx, p.own_foot_dy + (p.own_item_dy if items else 0.0), p.own_foot_slope


def foot_point(img: np.ndarray, bar: Bar, p: UnitParams, scouted: bool, items: int = 0) -> tuple[float, float]:
    """Where a unit with this bar stands (``items``: how many item icons hang under the bar)."""
    s = _scale(img)
    dx, dy, slope = _foot_model(p, scouted, items)
    y = bar.y + dy * s + slope * (bar.y - p.foot_ref_y * s)
    return bar.x + dx * s, y


def cell_number(row: int, col: int) -> str:
    """``cell_N`` for an owner-perspective hex: N = 7 * row + col + 1 (row 0 = back row, col 0 = owner's left)."""
    return f"cell_{7 * row + col + 1}"


def assign_positions(dets: list[Detection], prof: cal.Profile, scouted: bool, p: UnitParams) -> None:
    """Snap the owner's units to free hexes of the owner's half or to bench slots (nearest first)."""
    grid = prof.board
    if grid is None:
        return
    Hinv = np.linalg.inv(cal.homography(grid))
    rows = range(4, 8) if scouted else range(4)
    cells = [(r, c, *cal.canonical(r, c, grid.shifted_rows)) for r in rows for c in range(cal.COLS)]
    bench = prof.bench_far if scouted else prof.bench
    slots = cal.bench_slots(bench) if bench else []
    pitch = (np.hypot(slots[-1]["x"] - slots[0]["x"], slots[-1]["y"] - slots[0]["y"]) / (len(slots) - 1)
             if len(slots) > 1 else 1.0)
    options = []   # (distance in hex widths, det index, kind, key)
    for i, d in enumerate(dets):
        if d.side != "owner":
            continue
        fx, fy = d.foot
        cx, cy = cv2.perspectiveTransform(np.array([[[fx, fy]]], np.float64), Hinv)[0, 0]
        for r, c, px, py in cells:
            dist = float(np.hypot(cx - px, (cy - py) * cal.ROW_PITCH))
            if dist <= p.cell_tol:
                options.append((dist, i, "cell", (r, c)))
        for sl in slots:
            dist = float(np.hypot(fx - sl["x"], fy - sl["y"]) / pitch)
            if dist <= p.cell_tol:
                options.append((dist, i, "bench", sl["slot"]))
    taken: set[tuple[str, Any]] = set()
    done: set[int] = set()
    for dist, i, kind, key in sorted(options):
        if i in done or (kind, key) in taken:
            continue
        d = dets[i]
        d.cell_dist = round(dist, 3)
        if kind == "cell":
            r, c = key
            d.zone, d.screen_row, d.screen_col = "board", r, c
            oc = cal.owner_cell(r, c, scouted)
            if oc is not None:
                d.row, d.col = oc
                d.cell = cell_number(*oc)
        else:
            d.zone, d.bench_slot = "bench", int(key)
        taken.add((kind, key))
        done.add(i)


# ---------------------------------------------------------------------------
# one view
# ---------------------------------------------------------------------------

@dataclass
class ViewUnits:
    combat: bool
    units: list[Detection]
    others: int                     # bars of other teams (enemies / visitors), not reported as units
    plates: list[list[int]] = field(default_factory=list)   # tactician name plates in the view
    bench_items: list[dict[str, Any]] = field(default_factory=list)   # the owner's unused items (item_bench.py)

    def to_json(self) -> dict[str, Any]:
        return {"combat": self.combat, "others": self.others, "units": [asdict(d) for d in self.units],
                "bench_items": self.bench_items}


#: Canonical board bounds (hex units) a foot point must fall in: the 8 rows plus the two benches.
BOARD_BOUNDS = (-1.5, 8.0, -2.2, 9.2)   # x min/max, y min/max
HALF_MARGIN = 0.9                       # hex rows past the half line (3.5) before a unit counts as across it


def _canon(prof: cal.Profile, pt: tuple[float, float]) -> tuple[float, float]:
    Hinv = np.linalg.inv(cal.homography(prof.board))   # type: ignore[arg-type]
    x, y = cv2.perspectiveTransform(np.array([[pt]], np.float64), Hinv)[0, 0]
    return float(x), float(y)


def _inside(box: list[int], b: Bar) -> bool:
    x, y, w, h = box
    return x <= b.x + b.w / 2 <= x + w and y <= b.y + b.h / 2 <= y + h


def detect_units(img: np.ndarray, prof: cal.Profile, scouted: bool, stars: StarTemplates | None = None,
                 icons: ItemIcons | None = None, p: UnitParams | None = None,
                 phase: str | None = None) -> ViewUnits:
    """All of the board owner's units in one view frame (BGR, full resolution).

    ``combat`` is true if the round timer says so, an enemy stands on the
    owner's half, or an owner unit stands on the other half. PvE minions on
    the far half during planning (verified, stage 1-4) don't count. Only
    outside combat are units snapped to hexes and bench slots.
    """
    p = p or UnitParams.from_profile(prof)
    if prof.board is None:
        return ViewUnits(combat=False, units=[], others=0)
    xmin, xmax, ymin, ymax = BOARD_BOUNDS
    bars = []
    for b in find_bars(img, prof, p):
        if not bar_shape_ok(img, b, p, stars):
            continue        # e.g. a green or red patch on a champion model
        # board bounds and the half-line (combat) test use the foot estimate that is furthest from the half line
        # (own board: as if the unit had items, i.e. lowest on screen; scouted: without), so the item refit
        # doesn't turn a big front-row unit into an "invader" (3 checked views flipped to combat, 2026-11-29)
        cx, cy = _canon(prof, foot_point(img, b, p, scouted, items=0 if scouted else 1))
        if xmin <= cx <= xmax and ymin <= cy <= ymax:   # drops shop, HUD, traits panel, player list
            bars.append((b, cy))
    owner_color = "other" if scouted else "own"
    plates = find_plates(img, p)
    dets: list[Detection] = []
    owner_y: list[float] = []
    for b, cy in sorted(((b, cy) for b, cy in bars if b.color == owner_color), key=lambda t: (t[0].y, t[0].x)):
        d = Detection(idx=len(dets), bar=[b.x, b.y, b.w, b.h], color=b.color, side="owner",
                      hp=round(min(1.0, b.w / (p.bar_full_w * _scale(img))), 3))
        if stars is not None:
            d.star, d.star_conf = stars.classify(img, b, p)
        d.items = [asdict(it) for it in item_slots(img, b, p, icons)]
        d.foot = [round(v, 1) for v in foot_point(img, b, p, scouted, len(d.items))]
        d.crop = unit_crop_box(img, b, p, scouted)
        d.plates = [o for o in (_overlap(d.crop, pl) for pl in plates) if o]
        area = max(1, d.crop[2] * d.crop[3])
        d.occluded = round(min(1.0, sum(o[2] * o[3] for o in d.plates) / area), 3)
        dets.append(d)
        owner_y.append(cy)
    item_boxes = [it["box"] for d in dets for it in d.items]
    # red strips inside item icons and tiny fragments aren't enemies (a nearly dead enemy is a loss we accept)
    others = [(b, cy) for b, cy in bars if b.color != owner_color and b.w >= 15 * _scale(img)
              and not any(_inside(bx, b) for bx in item_boxes)]
    # Big champions carry their bar higher, so their foot estimate lands up to ~0.8 hex too far back
    # (measured: front-row units at y = 3.8). Only clearly crossing the half line counts.
    deep_other_half = (lambda cy: cy < 3.5 - HALF_MARGIN) if scouted else (lambda cy: cy > 3.5 + HALF_MARGIN)
    deep_own_half = (lambda cy: cy > 3.5 + HALF_MARGIN) if scouted else (lambda cy: cy < 3.5 - HALF_MARGIN)
    # on a scouted board, bars of the owner's colour deep in the near half belong to their opponent (combat)
    for d, cy in zip(dets, owner_y):
        if scouted and deep_other_half(cy) and cy > -1.0:
            d.side = "visitor"
    wrong_half = any(deep_other_half(cy) and -1.0 < cy < 8.0 for d, cy in zip(dets, owner_y) if d.side == "owner")
    invaded = any(deep_own_half(cy) or (scouted and b.color == "own") for b, cy in others)
    combat = phase == "combat" or invaded or wrong_half or any(d.side == "visitor" for d in dets)
    if not combat:
        assign_positions(dets, prof, scouted, p)
    units = [d for d in dets if d.side == "owner"]
    for i, d in enumerate(units):
        d.idx = i
    return ViewUnits(combat=combat, units=units, others=len(others) + sum(d.side == "visitor" for d in dets),
                     plates=plates)


#: For a far-bench unit found by its slot (bar hidden): the slot point sits this far below where its bar would be.
#: (The scouted foot offset before the 2026-11-29 refit; kept so these crops stay as they were.)
SLOT_FOOT_BELOW_BAR = 122.0


def slot_crop_box(img: np.ndarray, slot: dict[str, float], p: UnitParams) -> list[int]:
    """The crop a unit standing on a bench slot would have (same geometry as a bar-anchored crop)."""
    s = _scale(img)
    foot_above = (SLOT_FOOT_BELOW_BAR - p.crop_y0) * s      # crop top is this far above the foot point
    x0, y0 = int(max(0, slot["x"] - p.crop_w * s / 2)), int(max(0, slot["y"] - foot_above))
    return [x0, y0, int(min(img.shape[1], slot["x"] + p.crop_w * s / 2)) - x0, int(min(img.shape[0], y0 + p.crop_h * s)) - y0]


#: Median foot point minus the centre of the hex / bench slot the unit was assigned to, in 1440p px. Re-measured
#: 2026-11-29 with the refit foot model over all 6 sessions (own cell 516 units, scouted cell 3,016, own bench
#: 236, far bench 1,961). Used to place a unit you put on a hex by hand like a detection.
PLACED_FOOT_OFFSET = {("cell", False): (-3.1, -13.3), ("cell", True): (-3.0, -2.2),
                      ("bench", False): (-4.5, -9.6), ("bench", True): (-0.2, 4.5)}


def placed_foot(img: np.ndarray, center: tuple[float, float], kind: str, scouted: bool) -> tuple[float, float]:
    """Where a detected unit standing on this hex (``kind`` "cell") or bench slot ("bench") has its foot point."""
    s = _scale(img)
    dx, dy = PLACED_FOOT_OFFSET[(kind, scouted)]
    return center[0] + dx * s, center[1] + dy * s


def point_crop_box(img: np.ndarray, foot: tuple[float, float], p: UnitParams, scouted: bool,
                   items: int = 0) -> list[int]:
    """The crop of a unit with this foot point: :func:`foot_point` solved for the bar, then :func:`unit_crop_box`."""
    s = _scale(img)
    dx, dy, slope = _foot_model(p, scouted, items)
    bar_y = (foot[1] - dy * s + slope * p.foot_ref_y * s) / (1 + slope)
    bar = Bar(int(round(foot[0] - dx * s)), int(round(bar_y)), 0, 0, "own")
    return unit_crop_box(img, bar, p, scouted)


def snap_item_box(img: np.ndarray, center: tuple[float, float], p: UnitParams, template: np.ndarray | None,
                  search: float = 10, min_score: float = 0.4) -> tuple[list[int], float | None]:
    """The item slot box around a point you clicked (``[x, y, w, h]``, ``score``).

    With the item's icon (``template``) the box snaps to where that icon matches best within ``search`` px:
    measured 2026-11-29 on 227 detected items with clicks off by up to 8 px, the snapped centre is within 2 px of
    the detector's box for 86 % (28 px icon art) and two different clicks agree within 1 px for 97 %. (Snapping
    to the dark frame did worse than the detector's boxes: the icons sit on a dark strip.) Without a template, or
    a match below ``min_score``, the box is centred on the click (score None).
    """
    s = _scale(img)
    size = int(round(p.item_size * s))
    cx, cy = center
    if template is not None and template.size:
        k = int(round(28 * s))
        r = int(round(search * s))
        t = cv2.resize(template, (k, k), interpolation=cv2.INTER_AREA)
        x0, y0 = int(round(cx - k / 2)) - r, int(round(cy - k / 2)) - r
        xa, ya = max(0, x0), max(0, y0)
        win = img[ya:y0 + k + 2 * r, xa:x0 + k + 2 * r]
        if win.shape[0] >= k and win.shape[1] >= k:
            res = cv2.matchTemplate(win, t, cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(res)
            if mx >= min_score:
                cx, cy = xa + loc[0] + k / 2, ya + loc[1] + k / 2
                return _box_at(img, cx, cy, size), round(float(mx), 3)
    return _box_at(img, cx, cy, size), None


def _box_at(img: np.ndarray, cx: float, cy: float, size: int) -> list[int]:
    x = int(min(max(0, round(cx - size / 2)), img.shape[1] - size))
    y = int(min(max(0, round(cy - size / 2)), img.shape[0] - size))
    return [x, y, size, size]


def overlap_share(a: list[int], b: list[int]) -> float:
    """Share of ``a``'s area covered by ``b``."""
    o = _overlap(a, b)
    return (o[2] * o[3]) / max(1, a[2] * a[3]) if o else 0.0


COVER_FOOT_MARGIN = 5.0   # px: a unit counts as "in front" when it stands at least this much lower on screen


def covered_shares(crops: list[list[int]], feet: list[list[float]]) -> list[float]:
    """Per unit: the share of its crop covered by the crops of units standing in front of it.

    The camera looks from below, so a unit whose foot point is lower on screen
    stands in front. Its crop (its body) hides that part of the unit behind.
    The union is counted, not the sum.

    Measured 2026-11-28 on far-bench crops (base DINOv2, held-out sessions):
    top-1 77 % uncovered, 68 % at 5-25 %, 39 % at 25-50 %, 26 % at 50 % or more.
    A quarter of far-bench crops are at least 25 % covered.
    """
    out = []
    for i, (a, fa) in enumerate(zip(crops, feet)):
        if not a or not fa or a[2] <= 0 or a[3] <= 0:
            out.append(0.0)
            continue
        m = np.zeros((a[3], a[2]), bool)
        for j, (b, fb) in enumerate(zip(crops, feet)):
            if j == i or not b or not fb or fb[1] <= fa[1] + COVER_FOOT_MARGIN:
                continue
            o = _overlap(a, b)
            if o:
                m[o[1] - a[1]:o[1] - a[1] + o[3], o[0] - a[0]:o[0] - a[0] + o[2]] = True
        out.append(round(float(m.mean()), 3))
    return out


#: a tall unit's bar sits high, so its bar-based foot lands about a row behind where it stands, and the slot model
#: finds it again on its real hex (user report 2026-11-30, Infernal Idol). Measured on 9 games: the same champion
#: from both, the slot model's 30-180 px lower at nearly the same x (Infernal Idol 77-170, Training Dummy
#: 136-159, Nunu & Willump 54, Sona/Seraphine 43-45); never side by side. Neighbouring hexes sit half a hex
#: (~60 px) apart sideways, so two real copies on them don't fit the window.
TALL_DY = (30, 180)
TALL_DX = 35
UNPLACED_DX, UNPLACED_DY = 80, 200     # an unplaced detection next to a placed one of the same champion


def merge_tall_duplicates(units: list[dict[str, Any]], scale: float = 1.0) -> int:
    """Merge a slot-model unit into the bar unit of the same champion just above it (units.json dicts, after
    classification): the bar unit keeps its star, items and HP and takes the slot model's hex (its own foot was a
    row off). Returns how many were merged."""
    bars = [u for u in units if u.get("anchor") == "bar" and u.get("champion")]
    drop, n = set(), 0
    for h in [u for u in units if u.get("anchor") == "heatmap" and u.get("champion")]:
        best = None
        for b in bars:
            if b.get("champion") != h["champion"] or b.get("merged_from") is not None or not b.get("foot"):
                continue
            dx, dy = h["foot"][0] - b["foot"][0], h["foot"][1] - b["foot"][1]
            if abs(dx) <= TALL_DX * scale and TALL_DY[0] * scale <= dy <= TALL_DY[1] * scale:
                if best is None or abs(dx) < abs(best[1]):
                    best = (b, dx)
        if best is None:
            continue
        b = best[0]
        b["bar_position"] = {k: b.get(k) for k in ("zone", "cell", "row", "col", "bench_slot", "screen_row",
                                                    "screen_col", "foot")}
        for k in ("zone", "cell", "row", "col", "bench_slot", "screen_row", "screen_col", "foot", "cell_dist"):
            b[k] = h.get(k)
        b["slot_score"] = h.get("slot_score")
        b["merged_from"] = h.get("crop_id") or h.get("idx")
        drop.add(id(h))
        n += 1
    # 2) a detection on no hex and no bench slot can't be a separate unit standing on the board: next to a placed
    # one of the same champion it's the same (tall) unit, its bar read twice or its foot a row off. Two placed
    # units are never merged here (they may really be two: a 3* and a 1* Infernal Idol in one view).
    def placed(u: dict[str, Any]) -> bool:
        return bool(u.get("cell") or u.get("bench_slot"))

    for x in [u for u in units if u.get("champion") and not placed(u) and u.get("foot")]:
        if id(x) in drop:
            continue
        best = None
        for b in units:
            if b is x or id(b) in drop or b.get("champion") != x["champion"] or not placed(b) or not b.get("foot"):
                continue
            dx, dy = b["foot"][0] - x["foot"][0], b["foot"][1] - x["foot"][1]
            if abs(dx) <= UNPLACED_DX * scale and -40 * scale <= dy <= UNPLACED_DY * scale:
                d = abs(dx) + abs(dy)
                if best is None or d < best[1]:
                    best = (b, d)
        if best is None:
            continue
        b = best[0]
        for k in ("star", "star_conf", "hp", "bar"):              # the placed one may be a slot-model unit: no bar info
            if b.get(k) is None and x.get(k) is not None:
                b[k] = x[k]
        if not b.get("items") and x.get("items"):
            b["items"] = x["items"]
        b.setdefault("merged_from", x.get("crop_id") or x.get("idx"))
        drop.add(id(x))
        n += 1
    if drop:
        units[:] = [u for u in units if id(u) not in drop]
    return n


#: units measured to stand far below their bar (user report 2026-11-30: Kobuko grows until no hex fits). For
#: Kobuko the slot model doesn't see his hex either (score < 0.1: nothing in training looked like him), so after
#: classification such a unit left without a hex takes the free hex just below its bar foot: on 9 games every
#: unplaced planning view of a grown Kobuko (18) landed on the hex his feet are on, 50-93 px lower as he grows.
#: Normal-sized units without a hex are more likely being dragged, so they stay as they are.
TALL_UNITS = ("kobuko", "infernalidol", "nunuwillump", "trainingdummy")
TALL_BELOW = (0, 220)      # px the hex may be below the bar foot (1440p)
TALL_SIDE = 70             # px sideways


def place_tall_unplaced(units: list[dict[str, Any]], cells: dict[str, tuple[float, float]], scale: float = 1.0) -> int:
    """Put a tall unit (``TALL_UNITS``) that has no hex on the nearest free owner's hex just below its bar foot.
    ``cells``: the owner's hex centres (``cell_N`` -> image point). Returns how many were placed."""
    taken = {u.get("cell") for u in units if u.get("cell")}
    n = 0
    for u in units:
        key = re.sub(r"[^a-z]", "", (u.get("champion") or "").lower())
        if u.get("zone") != "board" or u.get("cell") or not u.get("foot") or not key.startswith(TALL_UNITS):
            continue
        fx, fy = u["foot"]
        best = None
        for k, (x, y) in cells.items():
            if k in taken or not k.startswith("cell_"):
                continue
            if TALL_BELOW[0] * scale < y - fy <= TALL_BELOW[1] * scale and abs(x - fx) <= TALL_SIDE * scale:
                d = float(np.hypot(x - fx, y - fy))
                if best is None or d < best[0]:
                    best = (d, k)
        if best is None:
            continue
        num = int(best[1].split("_")[1]) - 1
        u["cell"], u["row"], u["col"] = best[1], num // 7, num % 7
        u["placed_by"] = "below_bar"
        taken.add(best[1])
        n += 1
    return n


def set_covered(units: list[Detection]) -> None:
    for d, c in zip(units, covered_shares([d.crop for d in units], [d.foot for d in units])):
        d.covered = c


def unit_params_dict() -> dict[str, float]:
    return {f.name: f.default for f in fields(UnitParams)}  # type: ignore[misc]
