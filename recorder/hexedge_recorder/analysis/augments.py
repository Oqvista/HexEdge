"""Augments of every player: find the augment strip on each board view, crop its icons, match them.

The game shows a board owner's augments as icons in a dark strip next to the board (measured 2026-11-29 at
1440p): your own board above its top-left corner (Calibrate region ``augments``), a scouted board near its
top-right corner (``augments_scouted``). Each icon cell is 50 x 51 px at a pitch of 51 px and the strip is
centred, so it grows with every augment (1 after 2-1, 2 after 3-2, 3 after 4-2).

* **Strip:** in each region (padded) the best box of 1..4 cells whose 2-px border is dark, whose surroundings
  left and right are not, and whose every cell holds a bright glyph. Both layouts are tried on every view; the
  one that fits also says whose board it is (the own layout means your board even when the owner stage
  couldn't tell).
* **Tier images:** MetaTFT publishes one picture per augment (``file/metatft/augments/<icon>.png``; red channel =
  fill, green = accents, blue = glow) and tints it per tier on metatft.com/augments with CSS: a fill gradient
  (silver, gold) or ``tiers/tier3.png`` under 12 % black (prismatic), and a glow colour for the accents
  (:data:`TIER_CSS`). :func:`render_tier` rebuilds that. A picture is built only in the tiers MetaTFT lists an
  augment for (311 images for Set 19). The board shows a 256-px picture at 58 px.
* **Matching:** plain template matching (normalised cross-correlation, in colour, so the tier counts) of each
  crop against every tier image, half size first, full size for the best 12. No model is trained. Augments
  that look the same (same picture and tier) are split by the round they're offered at (the round the slot
  first showed). Near-ties (< 0.05) go to the lobby's tier for that round: the game offers every player the
  same tier per round. Below 0.40: not recognised.
* **Per player** (post-game): augments never change once picked and keep their slot, so a player's slot is
  matched once for the game, on up to 4 of its crops that show the same augment as its reference crop; crops
  that don't (a wrongly identified owner) are matched on their own.
* **Labels** (``data/labels/augments/``): the Label page's Augments tab corrects a player's slot for a whole
  game at once. Labelled crops are matched like MetaTFT's images (for an augment MetaTFT lacks, or a better
  look-alike) and a labelled crop in a slot names it.

Never computes augment win rates or placements (project rule).
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from ..config import AppConfig
from . import calibrate as cal

log = logging.getLogger(__name__)
Progress = Callable[[int, int, str], None]

VERSION = "aug2"
CELL, PITCH, HEIGHT = 50, 51, 51          # 1440p px
MAX_SLOTS = 4
PAD_X, PAD_Y = 70, 12                     # search beyond the calibrated box (a 4th augment widens the strip)
REFINE_X = 15                             # px a found strip may move to centre its glyphs (see _centre_shift)
#: measured 2026-11-29 (own: your box in the profile; scouted: strip x 1777-1928, y 357-407)
DEFAULT_REGIONS = {"own": (594, 298, 271, 59), "scouted": (1700, 345, 310, 75)}
REGION_OF = {"own": "augments", "scouted": "augments_scouted"}
AUGMENT_ROUNDS = ("2-1", "3-2", "4-2")
NOT_AUGMENT = "__not_an_augment__"
CELL_KEYS = ("augment_id", "name", "tier", "tier_seen", "confidence", "source", "sim", "top3", "same_look")


# ---------------------------------------------------------------- strip ---------------------------------------------

@dataclass
class Strip:
    layout: str                           # "own" | "scouted"
    box: list[int]                        # x, y, w, h (image px)
    cells: list[list[int]]                # per slot: x, y, w, h
    score: float

    def to_json(self) -> dict[str, Any]:
        return {"layout": self.layout, "box": self.box, "cells": self.cells, "score": round(self.score, 3)}


def masks(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(glyph, dark): glyph = bright pixels of any tier's colour, dark = the strip's background."""
    mx = img.max(axis=2)
    return mx > 120, mx < 60


def regions(prof: cal.Profile | None, shape: tuple[int, ...]) -> dict[str, tuple[int, int, int, int]]:
    """Search windows per layout in image px (profile regions or the measured defaults, padded)."""
    sx = shape[1] / (prof.resolution[0] if prof else 2560)
    sy = shape[0] / (prof.resolution[1] if prof else 1440)
    out = {}
    for lay, name in REGION_OF.items():
        r = prof.regions.get(name) if prof else None
        x, y, w, h = (r.x, r.y, r.w, r.h) if r else DEFAULT_REGIONS[lay]
        x0, y0 = max(0, int((x - PAD_X) * sx)), max(0, int((y - PAD_Y) * sy))
        x1, y1 = min(shape[1], int((x + w + PAD_X) * sx)), min(shape[0], int((y + h + PAD_Y) * sy))
        out[lay] = (x0, y0, x1 - x0, y1 - y0)
    return out


def _ii(m: np.ndarray) -> np.ndarray:
    return np.pad(m.astype(np.int32), ((1, 0), (1, 0))).cumsum(0).cumsum(1)


def _sum(ii: np.ndarray, x: np.ndarray, y: Any, w: int, h: int) -> np.ndarray:
    """Sums of ``w x h`` boxes at columns ``x`` and rows ``y`` (arrays broadcast: rows x columns)."""
    return ii[y + h, x + w] - ii[y, x + w] - ii[y + h, x] + ii[y, x]


def _centre_shift(sub: np.ndarray, x: int, y: int, n: int, cell: int, pitch: float, hgt: int, r: int) -> int:
    """Horizontal correction of a found strip: on a dark board its dark border fits at several places, so the
    strip moves (within ``r`` px) to where the bright glyph content sits centred in its cells (measured
    2026-11-29: one game's strip 13 px off cut every icon in half)."""
    col = (sub[y:y + hgt].max(axis=2) > 120).sum(axis=0).astype(np.float32)
    best, best_cost, cost0 = 0, None, None
    for dx in range(-r, r + 1):
        cost, mass = 0.0, 0.0
        for k in range(n):
            a = x + dx + round(k * pitch)
            if a < 0 or a + cell > len(col):
                cost = None                                    # type: ignore[assignment]
                break
            c = col[a:a + cell]
            h = cell // 2
            cost += abs(float(c[:h].sum()) - float(c[cell - h:].sum())) + 2.0 * float(c[:3].sum() + c[-3:].sum())
            mass += float(c.sum())
        if cost is None or mass <= 0:
            continue
        cost /= mass
        if dx == 0:
            cost0 = cost
        if best_cost is None or cost < best_cost - 1e-6 or (abs(cost - best_cost) < 1e-6 and abs(dx) < abs(best)):
            best, best_cost = dx, cost
    # only a clearly off-centre strip moves (asymmetric icons make small shifts look better too)
    if cost0 is None or abs(best) < 4 or best_cost is None or best_cost > 0.6 * cost0:
        return 0
    return best


def find_in(img: np.ndarray, layout: str, win: tuple[int, int, int, int], s: float) -> Strip | None:
    x0w, y0w, ww, hw = win
    sub = img[y0w:y0w + hw, x0w:x0w + ww]
    if sub.size == 0:
        return None
    gold, dark = masks(sub)          # gold = glyph pixels of any tier
    iid, iig, iif = _ii(dark), _ii(gold), _ii(dark | gold)
    iib = _ii(sub.max(axis=2) > 165)  # a real glyph has truly bright pixels (dark wall patterns don't)
    cell, pitch, hgt = round(CELL * s), PITCH * s, round(HEIGHT * s)
    e = max(2, round(2 * s))
    best: tuple[float, int, int, int] | None = None
    for n in range(MAX_SLOTS, 0, -1):
        wpx = round(pitch * n - s)
        xs = np.arange(e, ww - wpx - e)[None, :]          # every left edge ...
        y = np.arange(e, hw - hgt - e)[:, None]           # ... at every top edge, in one go
        if xs.size == 0 or y.size == 0:
            continue
        inner = (_sum(iid, xs, y, wpx, hgt) - _sum(iid, xs + e, y + e, wpx - 2 * e, hgt - 2 * e)) / \
                (wpx * hgt - (wpx - 2 * e) * (hgt - 2 * e))
        side = (_sum(iid, xs - e, y + e, e, hgt - 2 * e) + _sum(iid, xs + wpx, y + e, e, hgt - 2 * e)) / \
               (2 * e * (hgt - 2 * e))
        fill = _sum(iif, xs, y, wpx, hgt) / (wpx * hgt)
        ok = (inner >= 0.9) & (side <= 0.7) & (fill >= 0.8)
        if not ok.any():
            continue
        mg = round(3 * s)
        area = (cell - 2 * mg) * (hgt - 2 * mg)
        for k in range(n):
            cx = xs + round(k * pitch) + mg
            gf = _sum(iig, cx, y + mg, cell - 2 * mg, hgt - 2 * mg) / area
            bf = _sum(iib, cx, y + mg, cell - 2 * mg, hgt - 2 * mg) / area
            # the cell's own left and right edges are background: the glyph sits inside its cell
            lx = xs + round(k * pitch)
            edges = (_sum(iid, lx, y + e, e, hgt - 2 * e) + _sum(iid, lx + cell - e, y + e, e, hgt - 2 * e)) / \
                    (2 * e * (hgt - 2 * e))
            ok &= (gf >= 0.02) & (gf <= 0.6) & (bf >= 0.01) & (edges >= 0.75)
        if not ok.any():
            continue
        sc = np.where(ok, inner - 0.5 * side, -9)
        jy, jx = np.unravel_index(int(np.argmax(sc)), sc.shape)
        best = (float(sc[jy, jx]), n, int(xs[0, jx]), int(y[jy, 0]))
        if best is not None and best[1] == n:
            break                                     # the most cells that fit
    if best is None:
        return None
    sc, n, x, y = best
    x += _centre_shift(sub, x, y, n, cell, pitch, hgt, round(REFINE_X * s))
    X, Y = x0w + x, y0w + y
    cells = [[X + round(k * pitch), Y, cell, hgt] for k in range(n)]
    return Strip(layout, [X, Y, round(pitch * n - s), hgt], cells, sc)


def find_strip(img: np.ndarray, prof: cal.Profile | None, prefer: str | None = None) -> Strip | None:
    """The augment strip in a view: both layouts tried, the better fit wins (``prefer`` breaks near-ties)."""
    s = img.shape[0] / 1440.0
    found = [st for lay, win in regions(prof, img.shape).items() if (st := find_in(img, lay, win, s))]
    if not found:
        return None
    return max(found, key=lambda st: (len(st.cells), st.score + (0.05 if st.layout == prefer else 0)))


def cell_crops(img: np.ndarray, strip: Strip) -> list[np.ndarray]:
    return [img[y:y + h, x:x + w].copy() for x, y, w, h in strip.cells]


# ---------------------------------------------------------------- MetaTFT's tier images ------------------------------

TIERS = ("Silver", "Gold", "Prismatic")
TIER_NUM = {t: i + 1 for i, t in enumerate(TIERS)}
BG = np.array([29, 29, 28], np.float32)       # the strip's background (BGR), measured
#: metatft.com/augments (2026-11-29): each tier's fill (top -> bottom) and glow, as the site's CSS sets them:
#: ``--augment-tier-fill`` and ``--augment-tier-glow``. Prismatic fills with tiers/tier3.png under 12 % black.
TIER_CSS: dict[str, dict[str, Any]] = {
    "Silver": {"fill": [(0.2, "#AABACE"), (0.5, "#9FB4CE"), (0.8, "#6886A5")], "glow": "#477DCB"},
    "Gold": {"fill": [(0.2, "#DEBA31"), (0.5, "#E7BA1E"), (0.8, "#D69C31")], "glow": "#A18E21"},
    "Prismatic": {"texture": "tier3.png", "shade": 0.12, "glow": "#6838FF"},
}
RENDER = 58           # px a 256-px MetaTFT picture usually takes on the board (47 of 52 player slots)
#: ... but not all: MetaTFT's pictures have different margins than the game's (Salvage Bin 66, Ascension 80), so
#: each image is tried at these sizes and its best counts. Measured 2026-11-29 on 52 player slots: mean best
#: match 0.853 at 58 only -> 0.877, 10th-percentile margin to the runner-up 0.083 -> 0.145.
SIZES = (54, 58, 62, 66, 72, 80)
RENDER_BASE = 256     # renders are cached at the picture's own size and scaled from there
TPL = 48              # template = the picture's centre ...
PAD = 4               # ... slides over the crop padded by this much (the strip isn't always pixel-exact)
COARSE_TOP = 12       # half-size pass over every image, full size for the best ones
MIN_SCORE = 0.40      # below: not recognised (a real augment scores 0.6-0.95; a wall pattern 0.28)
# below: an augment, but not one we can name: the slot stays empty (user request 2026-12-06: "if an augment can't be
# determined just leave it vacant"). Over 12 games 203 of 214 player slots matched at 0.75+; the rest (0.44-0.66)
# were augments MetaTFT doesn't list (Double Up's) or doubtful names. Its best guesses stay in ``top3``.
NAME_MIN = 0.70
TIE = 0.05            # closer than this: the lobby's tier for that round decides (everyone gets the same tier)
SAME = 0.70           # a crop this similar to its slot's reference crop shows the same augment
LABEL_BONUS = 0.01    # your labelled crop (a real board icon) beats a MetaTFT image it ties with
GROUP_CROPS = 4       # a slot is matched on this many of its crops (spread over the game)


def _slug(name: str) -> str:
    import re

    return re.sub(r"[^a-z0-9]+", "_", str(name).casefold().replace("+", " plus ")).strip("_")[:60]


def metatft_id(key: str | None) -> str | None:
    """MetaTFT's id of an augment key (``DA_GainGold@gain_28_gold`` -> ``DA_GainGold``)."""
    return key.split("@")[0] if key else key


def _hex(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)], np.float32)


def _gradient(stops: list[tuple[float, str]], h: int, w: int) -> np.ndarray:
    """CSS ``linear-gradient(180deg, ...)``: top to bottom, flat before the first and after the last stop."""
    ys = (np.arange(h, dtype=np.float32) + 0.5) / h
    cols = np.stack([_hex(c) for _, c in stops])
    col = np.stack([np.interp(ys, [p for p, _ in stops], cols[:, c]) for c in range(3)], axis=1)
    return np.repeat(col[:, None, :], w, axis=1).astype(np.float32)


def render_tier(picture: np.ndarray, tier: str, texture: np.ndarray | None = None, size: int = RENDER_BASE
                ) -> np.ndarray:
    """A MetaTFT augment picture in one tier, as the board shows it (``size`` x ``size``, BGR).

    The picture's channels are masks: red = the fill, green = the accents (inner lines), blue = the glow. The
    fill gets the tier's fill (gradient, or for prismatic the texture), the accents the tier's glow colour. The
    glow mask is the site's background: on the board the strip's own dark background is there instead (with it,
    the images matched the board icons far worse: 0.5 instead of 0.85)."""
    a = picture[:, :, :3].astype(np.float32) / 255.0
    accent, fill = a[:, :, 1:2], a[:, :, 2:3]
    h, w = fill.shape[:2]
    css = TIER_CSS[tier]
    if "texture" in css:
        if texture is None:
            raise ValueError("prismatic needs MetaTFT's tier3.png")
        col = cv2.resize(texture[:, :, :3], (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) * (1 - css["shade"])
    else:
        col = _gradient(css["fill"], h, w)
    out = np.broadcast_to(BG, (h, w, 3)) * (1 - fill) + col * fill
    out = out * (1 - accent) + _hex(css["glow"]) * accent
    out = np.clip(out, 0, 255).astype(np.uint8)
    return out if size == w else cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA)


def at_size(render: np.ndarray, size: int) -> np.ndarray:
    return cv2.resize(render, (size, size), interpolation=cv2.INTER_AREA)


def _centre(img: np.ndarray, n: int) -> np.ndarray:
    y, x = (img.shape[0] - n) // 2, (img.shape[1] - n) // 2
    return np.ascontiguousarray(img[y:y + n, x:x + n])


def as_cell(render: np.ndarray) -> np.ndarray:
    """A render placed like a board cell (50 x 51 on the strip background), for showing next to crops."""
    cell = np.full((HEIGHT, CELL, 3), BG, np.uint8)
    if render.shape[0] > 2 * RENDER:
        render = at_size(render, RENDER)
    c = _centre(render, min(CELL, render.shape[0]))
    y, x = (HEIGHT - c.shape[0]) // 2, (CELL - c.shape[1]) // 2
    cell[y:y + c.shape[0], x:x + c.shape[1]] = c
    return cell


def padded(crop: np.ndarray) -> np.ndarray:
    return cv2.copyMakeBorder(crop, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=BG.tolist())


def _half(img: np.ndarray) -> np.ndarray:
    return cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)


def _match(image: np.ndarray, tpl: np.ndarray) -> float:
    return float(cv2.matchTemplate(image, tpl, cv2.TM_CCOEFF_NORMED).max())


def same_augment(a: np.ndarray, b: np.ndarray) -> float:
    """How alike two board crops are (centre of ``a`` slid over ``b``)."""
    return _match(padded(b), _centre(a, TPL - 8))


# ---------------------------------------------------------------- vocabulary + labels ---------------------------------

def _excluded_from_lookups(root: Path, idx: dict[str, Any]) -> dict[str, list[str]]:
    """An index built before ``modes_excluded`` existed: the modes from MetaTFT's cached lookups file."""
    from ..static_data import metatft as MT

    f = root / f"lookups_{idx.get('set')}_{idx.get('variant')}.json"
    try:
        raw = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {a["apiName"]: MT.excluded_modes(a) for a in raw.get("augments") or [] if a.get("apiName")}


class Book:
    """MetaTFT's augments (``units.json`` index) and their pictures rebuilt in the tiers that exist: a picture is
    rendered in a tier only if MetaTFT lists an augment with that picture in that tier (311 of 825 for Set 19).
    Renders are cached in ``augment_rendered/<picture>__<tier>.png``."""

    def __init__(self, cfg: AppConfig, index: dict[str, Any] | None = None):
        from ..static_data import metatft as MT

        idx = index if index is not None else (MT.load(cfg) or {})
        self.root = MT.root(cfg)
        self.augments: dict[str, dict[str, Any]] = {}
        dup = Counter(a["augment_id"] for a in idx.get("augments") or [])
        modes = _excluded_from_lookups(MT.root(cfg), idx) if any(
            "modes_excluded" not in a for a in idx.get("augments") or []) else {}
        for a in idx.get("augments") or []:     # MetaTFT reuses ids (DA_GainGold: Gain 21 Gold, Gain 28 Gold, ...)
            key = a["augment_id"] if dup[a["augment_id"]] == 1 else f"{a['augment_id']}@{_slug(a['name'])}"
            self.augments[key] = {**a, "key": key, "metatft_id": a["augment_id"],
                                  "modes_excluded": a.get("modes_excluded", modes.get(a["augment_id"], []))}
        self.set = idx.get("set")
        self.by_icon: dict[str, list[str]] = defaultdict(list)
        self.by_look: dict[str, list[str]] = defaultdict(list)       # "picture|Tier" -> augments that look so
        for aid, a in self.augments.items():
            self.by_icon[self.icon_of(aid)].append(aid)
            if a.get("rarity") in TIERS:
                self.by_look[self.look_key(aid)].append(aid)
        self.rendered = self.root / "augment_rendered"
        self._texture: np.ndarray | None = None
        self.looks: list[str] = []
        full, half = [], []
        self._reset_cache_if_stale()
        for look in sorted(self.by_look):
            r = self.render(look)
            if r is not None:
                self.looks.append(look)
                for size in SIZES:
                    full.append(_centre(at_size(r, size), TPL))
                    half.append(_half(full[-1]))
        #: templates: row i = look ``i // len(SIZES)`` at size ``SIZES[i % len(SIZES)]``
        self.full, self.half = full, half

    def excluded_in(self, aid: str | None, mode: str | None) -> bool:
        """Never offered in this game mode (MetaTFT's tags; ``mode`` "double_up")."""
        if mode != "double_up" or not aid:
            return False
        return "DoubleUp" in ((self.augments.get(aid) or {}).get("modes_excluded") or [])

    def _reset_cache_if_stale(self) -> None:
        """Renders of an older recipe are deleted (the recipe is part of the module version)."""
        mark = self.rendered / "recipe.json"
        recipe = json.dumps([VERSION, RENDER_BASE, TIER_CSS], sort_keys=True)
        try:
            if mark.read_text(encoding="utf-8") == recipe:
                return
        except OSError:
            pass
        if self.rendered.exists():
            for f in self.rendered.glob("*.png"):
                f.unlink()
        self.rendered.mkdir(parents=True, exist_ok=True)
        mark.write_text(recipe, encoding="utf-8")

    def texture(self) -> np.ndarray | None:
        if self._texture is None:
            self._texture = cv2.imread(str(self.root / "augment_tiers" / TIER_CSS["Prismatic"]["texture"]))
        return self._texture

    def render(self, look: str) -> np.ndarray | None:
        """The picture of ``look`` ("picture|Tier") in its tier, from the cache or rebuilt now; None if MetaTFT
        has no augment that looks like this or the picture is missing."""
        if look not in self.by_look:
            return None
        icon, tier = look.split("|")
        f = self.rendered / f"{icon}__{tier.lower()}.png"
        img = cv2.imread(str(f)) if f.exists() else None
        if img is not None:
            return img
        rel = self.augments[self.by_look[look][0]].get("icon")
        pic = cv2.imread(str(self.root / rel), cv2.IMREAD_UNCHANGED) if rel else None
        if pic is None or pic.ndim != 3 or pic.shape[2] < 3:
            return None
        tex = self.texture() if tier == "Prismatic" else None
        if tier == "Prismatic" and tex is None:
            return None
        img = render_tier(pic, tier, tex)
        cv2.imwrite(str(f), img)
        return img

    def __bool__(self) -> bool:
        return bool(self.augments)

    def name(self, aid: str | None) -> str | None:
        return (self.augments.get(aid or "") or {}).get("name")

    def tier(self, aid: str | None) -> int | None:
        return (self.augments.get(aid or "") or {}).get("tier")

    def rarity(self, aid: str | None) -> str | None:
        return (self.augments.get(aid or "") or {}).get("rarity")

    def icon_of(self, aid: str) -> str:
        a = self.augments.get(aid) or {}
        return a.get("icon_name") or aid.lower()

    def look_key(self, aid: str) -> str:
        """Augments with the same key look the same on the board: same picture, same tier."""
        return f"{self.icon_of(aid)}|{self.rarity(aid)}"

    def vocab(self) -> list[dict[str, Any]]:
        return [{"augment_id": a["key"], "metatft_id": a["metatft_id"], "name": a["name"], "tier": a.get("tier"), "rarity": a.get("rarity"),
                 "rounds": a.get("rounds") or [], "tags": a.get("tags") or [], "type": a.get("type"),
                 "icon": a.get("icon_name"), "looks_the_same": len(self.by_look.get(self.look_key(a["key"]), [])) - 1}
                for a in self.augments.values()]


class AugmentLabels:
    """``data/labels/augments/``: ``labels.jsonl`` (append-only, last record per crop wins, ``augment_id: null``
    removes) and the labelled crops (``crops/<crop_id>.png``), so labels outlive re-analysis."""

    def __init__(self, cfg: AppConfig):
        self.dir = cfg.data_dir / "labels" / "augments"
        self.crops = self.dir / "crops"
        self.crops.mkdir(parents=True, exist_ok=True)
        self.file = self.dir / "labels.jsonl"
        self._lock = threading.Lock()

    def all(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        if self.file.exists():
            for line in self.file.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                    out[r["crop_id"]] = r
                except (ValueError, KeyError):
                    continue
        return {k: v for k, v in out.items() if v.get("augment_id")}

    def set_many(self, items: list[tuple[str, np.ndarray | None]], augment_id: str | None, **extra: Any) -> int:
        t = time.strftime("%Y-%m-%dT%H:%M:%S")
        with self._lock, self.file.open("a", encoding="utf-8") as f:
            for cid, crop in items:
                if crop is not None and augment_id:
                    cv2.imwrite(str(self.crops / f"{cid}.png"), crop)
                f.write(json.dumps({"crop_id": cid, "augment_id": augment_id, "t": t, **extra},
                                   ensure_ascii=False) + "\n")
        return len(items)

    def image(self, cid: str) -> np.ndarray | None:
        return cv2.imread(str(self.crops / f"{cid}.png"))


# ---------------------------------------------------------------- matching --------------------------------------------

def _stage_key(stage: str | None) -> tuple[int, int] | None:
    try:
        a, b = str(stage).split("-")
        return int(a), int(b)
    except (ValueError, AttributeError):
        return None


def pick_round(stage: str | None, slot: int | None = None) -> str | None:
    """The augment round a slot was picked at: the last augment round at or before the stage it first showed
    (an augment can grant another one, so the slot number alone can be off); else by slot number."""
    k = _stage_key(stage)
    if k is not None:
        done = [r for r in AUGMENT_ROUNDS if _stage_key(r) <= k]   # type: ignore[operator]
        if done:
            return done[-1]
    return AUGMENT_ROUNDS[slot - 1] if slot and 1 <= slot <= len(AUGMENT_ROUNDS) else None


class Matcher:
    """Crop -> augment by template matching (normalised cross-correlation, colour) against MetaTFT's pictures in
    their tiers, and against your labelled crops (a correction, e.g. for an augment MetaTFT lacks). No model is
    trained. A look's score is the best match of its image anywhere within ``PAD`` px."""

    def __init__(self, book: Book, labels: AugmentLabels | None = None, exclude_session: str | None = None):
        self.book = book
        self.custom: dict[str, dict[str, Any]] = {}        # custom:<slug> -> your name and tier
        #: the game's mode (2026-12-06): in "double_up" the augments MetaTFT marks as excluded from Double Up
        #: are never the answer
        self.mode: str | None = None
        self.ref_ids: list[str] = []
        self.refs: list[np.ndarray] = []
        for cid, r in (labels.all() if labels else {}).items():
            if exclude_session and cid.startswith(exclude_session + "_"):
                continue
            img = labels.image(cid) if labels else None    # type: ignore[union-attr]
            if img is None:
                continue
            self.ref_ids.append(r["augment_id"])
            self.refs.append(_centre(img, TPL - 8))
            if str(r["augment_id"]).startswith("custom:"):
                self.custom[r["augment_id"]] = {"name": r.get("name"), "rarity": r.get("rarity")}

    @property
    def labels(self) -> int:
        return len(self.ref_ids)

    def name(self, aid: str | None) -> str | None:
        return self.book.name(aid) or (self.custom.get(aid or "") or {}).get("name")

    def rarity(self, aid: str | None) -> str | None:
        return self.book.rarity(aid) or (self.custom.get(aid or "") or {}).get("rarity")

    def scores(self, crops: list[np.ndarray], cache_key: str | None = None,
               cache: dict[str, dict[str, float]] | None = None) -> dict[str, float]:
        """Mean score per look ("picture|Tier", or "label:<augment_id>") over ``crops`` (one augment's crops):
        a half-size pass over every image at every size, then full size for the best ``COARSE_TOP`` looks. The
        MetaTFT part is kept in ``cache`` under ``cache_key`` (it only changes with MetaTFT's images); the part
        against your labelled crops is always fresh."""
        if not crops:
            return {}
        P = [padded(c) for c in crops]
        hit = cache.get(cache_key) if cache is not None and cache_key else None
        if hit is not None:
            out = dict(hit)
        else:
            n = len(SIZES)
            cand: set[int] = set()
            for p in P:
                ph = _half(p)
                if not self.book.half:
                    break
                s = np.array([_match(ph, t) for t in self.book.half]).reshape(-1, n).max(axis=1)   # best size
                cand |= set(np.argsort(-s)[:COARSE_TOP].tolist())
            out = {self.book.looks[i]: max(float(np.mean([_match(p, self.book.full[i * n + j]) for p in P]))
                                           for j in range(n)) for i in cand}
            if cache is not None and cache_key:
                cache[cache_key] = dict(out)
        for aid, ref in zip(self.ref_ids, self.refs):
            k = f"label:{aid}"
            out[k] = max(out.get(k, -1.0), float(np.mean([_match(p, ref) for p in P])) + LABEL_BONUS)
        return out

    def ids_of(self, key: str) -> list[str]:
        return [key[6:]] if key.startswith("label:") else list(self.book.by_look.get(key, []))

    def tier_of_key(self, key: str) -> str | None:
        return self.rarity(key[6:]) if key.startswith("label:") else key.split("|")[1]

    def decide(self, sc: dict[str, float], slot: int | None = None, stage: str | None = None,
               lobby_tier: str | None = None) -> dict[str, Any]:
        """The augment from a look's scores. Near-ties (``TIE``) go to the lobby's tier for the round; augments
        that look the same are split by the round they're offered at."""
        empty = {"augment_id": None, "name": None, "tier": None, "tier_seen": None, "confidence": 0.0,
                 "source": None, "sim": None, "top3": [], "same_look": []}
        if self.mode == "double_up":
            sc = {k: v for k, v in sc.items()
                  if not self.ids_of(k) or not all(self.book.excluded_in(a, self.mode) for a in self.ids_of(k))}
        if not sc:
            return empty
        ranked = sorted(sc, key=lambda k: -sc[k])
        best = ranked[0]
        if lobby_tier and self.tier_of_key(best) != lobby_tier:
            alt = next((k for k in ranked[1:] if sc[best] - sc[k] < TIE and self.tier_of_key(k) == lobby_tier), None)
            if alt is not None:
                best = alt
        score = sc[best]
        rest = [k for k in ranked if k != best and self.ids_of(k) != self.ids_of(best)]
        second = sc[rest[0]] if rest else 0.0
        top3 = []
        for k in [best] + rest[:2]:
            aid = self.ids_of(k)[0] if self.ids_of(k) else None
            if aid:
                top3.append({"augment_id": aid, "name": self.name(aid), "rarity": self.tier_of_key(k),
                             "score": round(sc[k], 3)})
        if score < NAME_MIN or best == f"label:{NOT_AUGMENT}":
            return {**empty, "sim": round(score, 3), "top3": top3, "unnamed": MIN_SCORE <= score < NAME_MIN}
        rnd = pick_round(stage, slot)
        ids = self.ids_of(best)
        ids = [a for a in ids if not self.book.excluded_in(a, self.mode)] or ids
        fit = [a for a in ids if rnd is None or not (self.book.augments.get(a) or {}).get("rounds")
               or rnd in self.book.augments[a]["rounds"]] or ids
        aid = fit[0]
        conf = float(np.clip((score - MIN_SCORE) / 0.5, 0, 1) * np.clip(0.3 + 4 * (score - second), 0, 1) / len(fit))
        tier = self.tier_of_key(best)
        return {**empty, "augment_id": aid, "name": self.name(aid), "tier": TIER_NUM.get(tier or ""),
                "tier_seen": tier, "confidence": round(conf, 3), "source": "knn" if best.startswith("label:")
                else "template", "sim": round(score, 3), "top3": top3, "same_look": [a for a in fit if a != aid]}

    def classify(self, crops: list[np.ndarray], slot: int | None = None, stage: str | None = None,
                 lobby_tier: str | None = None) -> dict[str, Any]:
        return {**self.decide(self.scores(crops), slot, stage, lobby_tier), "scores": None}


# ---------------------------------------------------------------- per view / per game ---------------------------------

def augment_crop_id(session_id: str, view_idx: int, slot: int) -> str:
    return f"{session_id}_v{view_idx:04d}_a{slot}"


def owner_of(layout: str, owner: str | None) -> str | None:
    """Whose augments: the own layout is always your board; a scouted layout is the owner stage's player."""
    if layout == "own":
        return "self"
    return owner if owner and owner != "self" else None


@dataclass
class ViewAugments:
    view_idx: int
    owner: str | None
    player: str | None
    strip: Strip | None
    crops: list[np.ndarray] = field(default_factory=list)


def read_view(img: np.ndarray, prof: cal.Profile | None, view_idx: int, owner: str | None) -> ViewAugments:
    prefer = None if owner is None else ("own" if owner == "self" else "scouted")
    st = find_strip(img, prof, prefer)
    if st is None:
        return ViewAugments(view_idx, owner, None, None)
    return ViewAugments(view_idx, owner, owner_of(st.layout, owner), st, cell_crops(img, st))


def label_pred(book: Book, aid: str, n: int = 1, rec: dict[str, Any] | None = None) -> dict[str, Any]:
    """Your label as a prediction (``custom:<slug>`` = an augment MetaTFT doesn't list, named by you)."""
    rec = rec or {}
    return {"augment_id": None if aid == NOT_AUGMENT else aid, "name": book.name(aid) or rec.get("name"),
            "tier": book.tier(aid) or TIER_NUM.get(rec.get("rarity") or ""),
            "tier_seen": book.rarity(aid) or rec.get("rarity"), "confidence": 1.0 if aid != NOT_AUGMENT else 0.0,
            "source": "label", "sim": None, "top3": [], "same_look": [], "labelled": n}


def _sample(xs: list[Any], n: int) -> list[Any]:
    if len(xs) <= n:
        return list(xs)
    return [xs[round(i * (len(xs) - 1) / (n - 1))] for i in range(n)]


def lobby_tiers(named: dict[tuple[str, int], dict[str, Any]], stages: dict[int, str | None]) -> dict[str, str]:
    """Per augment round, the tier most clearly matched slots of that round show (the game offers every player
    the same tier in a round)."""
    votes: dict[str, Counter[str]] = defaultdict(Counter)
    for (_, slot), g in named.items():
        rnd = pick_round(stages.get(g["first_view"]), slot)
        top = g.get("top3") or []
        margin = (top[0]["score"] - top[1]["score"]) if len(top) > 1 else 1.0
        if rnd and g.get("tier_seen") and (g.get("sim") or 0) >= 0.75 and margin >= 0.1:
            votes[rnd][g["tier_seen"]] += 1
    return {r: c.most_common(1)[0][0] for r, c in votes.items() if c}


def name_groups(views: list[ViewAugments], m: Matcher, labelled: dict[str, dict[str, Any]],
                session_id: str, stages: dict[int, str | None] | None = None,
                cache: dict[str, dict[str, float]] | None = None) -> dict[tuple[str, int], dict[str, Any]]:
    """Name each (player, slot) of a game once. The slot's crops are compared with a reference crop (the one most
    like the others); those that show the same augment are matched together (up to 8), the rest are named on their
    own (another board). A labelled crop in the group decides it."""
    stages = stages or {}
    groups: dict[tuple[str, int], list[tuple[int, np.ndarray, str]]] = defaultdict(list)
    for va in views:
        if va.player is None:
            continue
        for k, c in enumerate(va.crops):
            groups[(va.player, k + 1)].append((va.view_idx, c, augment_crop_id(session_id, va.view_idx, k + 1)))
    out: dict[tuple[str, int], dict[str, Any]] = {}
    scores: dict[tuple[str, int], dict[str, float]] = {}
    for key, members in groups.items():
        sample = _sample(members, 6)
        sims = [[same_augment(a[1], b[1]) for b in sample] for a in sample]
        ref = sample[int(np.argmax([np.mean(r) for r in sims]))][1]
        inl = [mm for mm in members if same_augment(ref, mm[1]) >= SAME] or members
        first = min(mm[0] for mm in members)
        mine = Counter(labelled[mm[2]]["augment_id"] for mm in inl if mm[2] in labelled)
        base = {"members": {mm[2] for mm in inl}, "crops": len(members), "first_view": first}
        if mine:
            aid, n = mine.most_common(1)[0]
            out[key] = {**label_pred(m.book, aid, n, next(labelled[mm[2]] for mm in inl if mm[2] in labelled
                                                          and labelled[mm[2]]["augment_id"] == aid)), **base}
            continue
        pick = _sample(inl, GROUP_CROPS)
        scores[key] = m.scores([mm[1] for mm in pick], ",".join(mm[2] for mm in pick), cache)
        out[key] = {**m.decide(scores[key], key[1], stages.get(first)), **base}
    lobby = lobby_tiers(out, stages)
    for key, sc in scores.items():                         # near-ties: the lobby's tier for the round decides
        g = out[key]
        rnd = pick_round(stages.get(g["first_view"]), key[1])
        if rnd in lobby and g.get("tier_seen") != lobby[rnd]:
            out[key] = {**m.decide(sc, key[1], stages.get(g["first_view"]), lobby[rnd]),
                        **{k: g[k] for k in ("members", "crops", "first_view")}}
    return out


def _read(p: Path) -> Any:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def run_augments(session_dir: Path, cfg: AppConfig, progress: Progress | None = None,
                 book: Book | None = None) -> dict[str, Any]:
    """Post-game stage: ``views/augments.json`` (per view: strip, cells, names; per player: the game's augments)
    and the crops in ``augments/crops/``."""
    from .segment import load_views

    t0 = time.perf_counter()
    prof = cal.active_profile(cfg)
    vdir = session_dir / "views"
    doc, hud, own = load_views(session_dir), _read(vdir / "hud.json"), _read(vdir / "owner.json")
    if doc is None or hud is None or own is None:
        raise RuntimeError("run the segment, hud and owner stages first")
    book = book or Book(cfg)
    entries = {e["view_idx"]: e for e in hud["views"]}
    owners = {d["view_idx"]: d for d in own["views"]}
    crops_dir = session_dir / "augments" / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    for old in crops_dir.glob("*.png"):
        old.unlink()
    (session_dir / "augments" / "match_cache.json").unlink(missing_ok=True)   # crop ids now name new crops
    todo = [v for v in doc["views"] if v.get("frame_idx") is not None]
    read: list[ViewAugments] = []
    for k, v in enumerate(todo):
        vi = v["view_idx"]
        img = cv2.imread(str(vdir / f"view_{vi:04d}.png"))
        if img is None:
            continue
        va = read_view(img, prof, vi, (owners.get(vi) or {}).get("owner"))
        for j, c in enumerate(va.crops):
            cv2.imwrite(str(crops_dir / f"{augment_crop_id(session_dir.name, vi, j + 1)}.png"), c)
        read.append(va)
        if progress and k % 10 == 0:
            progress(k + 1, len(todo), "augments")
    return _name_and_write(session_dir, cfg, book, read, entries, t0)


def rename(session_dir: Path, cfg: AppConfig, book: Book | None = None) -> dict[str, Any]:
    """Name a session's augments again from its saved crops (after new labels): no view images read."""
    t0 = time.perf_counter()
    doc = load(session_dir)
    if doc is None:
        raise RuntimeError("run the augments stage first")
    hud = _read(session_dir / "views" / "hud.json") or {}
    entries = {e["view_idx"]: e for e in hud.get("views") or []}
    crops_dir = session_dir / "augments" / "crops"
    read: list[ViewAugments] = []
    for v in doc["views"]:
        st = Strip(**v["strip"]) if v.get("strip") else None
        if st is not None:
            st.cells = [c.get("box") or [0, 0, CELL, HEIGHT] for c in v.get("cells") or []]
        va = ViewAugments(v["view_idx"], v.get("owner"), v.get("player"), st)
        for c in v.get("cells") or []:
            img = cv2.imread(str(crops_dir / f"{c['crop_id']}.png"))
            va.crops.append(img if img is not None else np.zeros((HEIGHT, CELL, 3), np.uint8))
        read.append(va)
    return _name_and_write(session_dir, cfg, book or Book(cfg), read, entries, t0)


def _name_and_write(session_dir: Path, cfg: AppConfig, book: Book, read: list[ViewAugments],
                    entries: dict[int, dict[str, Any]], t0: float) -> dict[str, Any]:
    vdir = session_dir / "views"
    labels = AugmentLabels(cfg)
    labelled = labels.all()
    m = Matcher(book, labels)
    m.mode = (_read(vdir / "hud.json") or {}).get("mode")      # the hud stage's game-wide Double Up vote
    stages = {vi: (e or {}).get("stage") for vi, e in entries.items()}
    cache_file = session_dir / "augments" / "match_cache.json"
    stamp = json.dumps([VERSION, SIZES, TPL, PAD, COARSE_TOP, sorted(book.looks)])
    cached = _read(cache_file) or {}
    cache: dict[str, dict[str, float]] = cached.get("scores") or {} if cached.get("stamp") == stamp else {}
    named = name_groups(read, m, labelled, session_dir.name, stages, cache)
    lobby = lobby_tiers(named, stages)
    stats: Counter[str] = Counter()
    views_out = []
    for va in read:
        rec: dict[str, Any] = {"view_idx": va.view_idx, "owner": va.owner, "player": va.player,
                               "stage": (entries.get(va.view_idx) or {}).get("stage"),
                               "strip": va.strip.to_json() if va.strip else None, "cells": []}
        if va.strip is None:
            stats["no_strip"] += 1
        else:
            stats[f"layout_{va.strip.layout}"] += 1
            if va.strip.layout == "own" and va.owner not in (None, "self"):
                stats["own_layout_other_owner"] += 1
        for j, crop in enumerate(va.crops):
            slot, cid = j + 1, augment_crop_id(session_dir.name, va.view_idx, j + 1)
            grp = named.get((va.player, slot)) if va.player else None
            if cid in labelled:
                pred = label_pred(book, labelled[cid]["augment_id"], 1, labelled[cid])
            elif grp is not None and cid in grp["members"]:
                pred = {k2: v2 for k2, v2 in grp.items() if k2 not in ("members", "crops", "first_view")}
                if grp["source"] != "label":
                    pred["source"] = "inferred" if grp["crops"] > 1 else grp["source"]
            else:
                rnd = pick_round(stages.get(va.view_idx), slot)
                pred = m.decide(m.scores([crop], cid, cache), slot, stages.get(va.view_idx), lobby.get(rnd or ""))
                stats["named_alone"] += 1
            stats["cells"] += 1
            stats["named"] += pred.get("augment_id") is not None
            rec["cells"].append({"slot": slot, "crop_id": cid, "box": va.strip.cells[j],   # type: ignore[union-attr]
                                 **{k2: pred.get(k2) for k2 in CELL_KEYS}})
        views_out.append(rec)
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps({"stamp": stamp, "scores": cache}), encoding="utf-8")
    except OSError:
        log.warning("augments: match cache not written")
    players: dict[str, list[dict[str, Any]]] = defaultdict(list)
    in_slot: dict[tuple[str, int], list[str]] = defaultdict(list)
    for rec in views_out:
        for c in rec["cells"]:
            if rec["player"]:
                in_slot[(rec["player"], c["slot"])].append(c["crop_id"])
    for (player, slot), grp in sorted(named.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        players[player].append({"slot": slot, "augment_id": grp.get("augment_id"), "name": grp.get("name"),
                                "labelled": grp.get("labelled", 0), "sim": grp.get("sim"),
                                "crop_ids": sorted(grp["members"]),
                                "other_crops": sorted(set(in_slot[(player, slot)]) - grp["members"]),
                                "tier": grp.get("tier"), "confidence": grp.get("confidence") or 0.0,
                                "source": grp.get("source"), "same_look": grp.get("same_look") or [],
                                "tier_seen": grp.get("tier_seen"), "top3": grp.get("top3") or [],
                                "crops": grp["crops"], "first_view": grp["first_view"],
                                "first_stage": (entries.get(grp["first_view"]) or {}).get("stage")})
    out = {"session_id": session_dir.name, "version": VERSION, "set": book.set, "labels": m.labels,
           "lobby_tiers": lobby, "players": dict(players), "views": views_out}
    tmp = vdir / "augments.json.tmp"
    tmp.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    tmp.replace(vdir / "augments.json")
    summary = {**dict(stats), "views": len(views_out), "players": len(players),
               "player_slots": sum(len(v) for v in players.values()), "labels": m.labels,
               "vocabulary": len(book.augments), "tier_images": len(book.looks), "lobby_tiers": lobby,
               "seconds": round(time.perf_counter() - t0, 1)}
    log.info("augments %s: %s", session_dir.name, summary)
    return summary


def load(session_dir: Path) -> dict[str, Any] | None:
    return _read(session_dir / "views" / "augments.json")


# ---------------------------------------------------------------- live ------------------------------------------------

class LiveAugments:
    """Live: read each view's strip. A player's slot is matched once; later views only check the crop still shows
    the same augment (one comparison) and keep its name, so most views cost the strip search alone."""

    def __init__(self, cfg: AppConfig, prof: cal.Profile | None, book: Book | None = None):
        self.prof = prof
        self.book = book or Book(cfg)
        self.m = Matcher(self.book, AugmentLabels(cfg))
        self.known: dict[tuple[str, int], tuple[np.ndarray, dict[str, Any]]] = {}
        self.first_stage: dict[tuple[str, int], str | None] = {}
        self.tiers: dict[str, Counter[str]] = defaultdict(Counter)

    def read(self, img: np.ndarray, view_idx: int, owner: str | None, stage: str | None = None,
             mode: str | None = None) -> list[dict[str, Any]]:
        if mode and mode != self.m.mode:
            self.m.mode = mode                      # Double Up found: names decided from now on skip its excluded
        va = read_view(img, self.prof, view_idx, owner)
        out = []
        for j, crop in enumerate(va.crops):
            slot = j + 1
            key = (va.player, slot) if va.player else None
            if key is not None:
                self.first_stage.setdefault(key, stage)
            first = self.first_stage.get(key) if key else stage   # type: ignore[arg-type]
            hit = self.known.get(key) if key else None              # type: ignore[arg-type]
            if hit is not None and same_augment(hit[0], crop) >= SAME:
                pred = hit[1]
            else:
                rnd = pick_round(first, slot)
                lobby = self.tiers[rnd].most_common(1)[0][0] if rnd and self.tiers[rnd] else None
                pred = self.m.decide(self.m.scores([crop]), slot, first, lobby)
                if key is not None and pred.get("augment_id"):     # an unnamed slot is tried again next view
                    self.known[key] = (crop, pred)
                    top = pred.get("top3") or []
                    if rnd and pred.get("tier_seen") and (pred.get("sim") or 0) >= 0.75 and \
                            (len(top) < 2 or top[0]["score"] - top[1]["score"] >= 0.1):
                        self.tiers[rnd][pred["tier_seen"]] += 1
            out.append({"slot": slot, "box": va.strip.cells[j] if va.strip else None, "player": va.player,  # type: ignore[union-attr]
                        "layout": va.strip.layout if va.strip else None, **pred})
        return out
