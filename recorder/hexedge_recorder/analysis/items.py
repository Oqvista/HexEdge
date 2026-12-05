"""Item slots matched against MetaTFT's item art in its in-game frame (user request 2026-11-30: "like the augments").

Data Dragon only has the live set (16.23.1 = Set 18), so on the PBE every new or changed Set 19 item came out as
the nearest wrong icon. MetaTFT publishes the current set's items (lookups ``items``: 159 for Set 19 PBE) with a
picture each (``file/metatft/items/<apiName lower>.png``) and the frame the game draws around special items
(``overlays``: ``itemframes/t_item_frame_radiant|artifact|support.png``; 128 px, transparent inside). Fetched by
``python -m hexedge_recorder metatft`` into ``data/cache/metatft/item_icons`` and ``item_frames``.

* **Renders:** each picture is composed the way the slot shows it: the art at 128 px, its frame on top (radiant,
  artifact, support); normal items and components get the thin dark rim the game draws. A render is scaled to
  the slot size (32 px at 1440p) at 3 sizes around it.
* **Matching:** normalised cross-correlation in colour of the slot, padded by a few pixels so the box may be off
  by 1-3 px, against every render (one matrix product per size: about 6 ms a slot); the frame decides between
  an item and its Radiant twin,
  which share the art. The bottom middle of the slot is left out: stacking items (Guinsoo's, Archangel's,
  Kraken's, ...) show their stack count there. Your corrected slot images (:mod:`.item_refs` examples) are
  matched the same way, as extra renders of their item.
* **Empty slots:** the slot detector already requires the dark strip under the icons. Plain dark background can
  still correlate with dark art, so whether a slot holds an icon at all is decided as before, by DINOv2
  similarity to the nearest render (``UnitParams.item_min_dino`` 0.75; measured 2026-11-30 against these renders:
  empty slots 0.52-0.70, real items 0.758 and up). Without DINOv2 (classification off), a slot whose best match
  is below ``MIN_SCORE`` holds no item. Either way the left-aligned strip ends there.
* **No false items** (user 2026-11-30: "often items were detected where none were"). Icon-like slots that aren't
  items (health-bar crops, background, parts of units) match no render well: on 360 random slots of 9 games and
  your 115 checked views they scored 0.27-0.71 with margins up to 0.10, real items 0.74-0.99 with margins of 0.11
  or more, except Artifacts (0.68-0.72: the game's artifact frame differs a little from MetaTFT's), which DINOv2
  is sure of (0.91+, the false ones 0.77-0.79). So below ``SURE_SCORE`` with a margin under ``SURE_MARGIN`` a slot
  isn't an item unless DINOv2 says ``SURE_DINO`` or more. On the 115 checked views: false items 20 -> 0.
* **Confidence:** half from the score (0.55 -> 0, 0.90 -> 1), half from the margin over the best *other* item
  (0 -> 0, 0.15 -> 1).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

log = logging.getLogger(__name__)

R = 128                  # render size (MetaTFT frames are 128 px)
RIM = 5                  # dark rim of a normal item at 128 px (about 1.25 px of the 32 px slot)
PAD = 4                  # px searched around the detected slot box (1440p)
SIZES = (-2, 0, 2)       # template sizes around the slot size
MIN_SCORE = 0.55         # below: no item in this slot (measured 2026-11-30, below)
SURE_SCORE = 0.72        # below this, a margin under SURE_MARGIN means no item (precision first)
SURE_MARGIN = 0.11
SURE_DINO = 0.85         # ... unless DINOv2 is this sure it's an icon (artifacts match their frame less well)
COUNTER = (0.28, 0.72, 0.60)   # x0, x1, y0 (share of the slot) of the stack counter area, masked out


VERSION = "mt6"           # mt4: + the item bench (analysis/item_bench.py); mt5: who may hold an item; mt6: no quests


def tag_of(cfg: Any) -> str:
    """Identifies the item matcher in use (the units stage re-runs when it changes)."""
    from ..static_data import metatft as MT

    idx = MT.load(cfg) or {}
    n = sum(1 for e in idx.get("items") or [] if e.get("icon"))
    return f"{VERSION}/{idx.get('set')}/{idx.get('release')}/{n}" if n else "ddragon"


def _rgba(path: Path) -> np.ndarray | None:
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None:
        return None
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGRA)
    if im.shape[2] == 3:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2BGRA)
    return im


def _over(dst: np.ndarray, src: np.ndarray) -> np.ndarray:
    """``src`` (BGRA) over ``dst`` (BGR)."""
    a = src[..., 3:4].astype(np.float32) / 255.0
    return (src[..., :3].astype(np.float32) * a + dst.astype(np.float32) * (1 - a)).astype(np.uint8)


def render(art: np.ndarray, frame: np.ndarray | None) -> np.ndarray:
    """The slot as the game shows it, at ``R`` px (BGR): the art on black, its frame on top or a dark rim."""
    base = np.zeros((R, R, 3), np.uint8)
    out = _over(base, cv2.resize(art, (R, R), interpolation=cv2.INTER_AREA))
    if frame is not None:
        return _over(out, cv2.resize(frame, (R, R), interpolation=cv2.INTER_AREA))
    out[:RIM], out[-RIM:], out[:, :RIM], out[:, -RIM:] = 10, 10, 10, 10
    return out


def counter_mask(size: int) -> np.ndarray:
    m = np.full((size, size), 255, np.uint8)
    x0, x1, y0 = (int(round(v * size)) for v in COUNTER)
    m[y0:, x0:x1] = 0
    return m


class MetaItems:
    """MetaTFT item renders (+ your examples), with the interface of :class:`.units.ItemIcons`."""

    def __init__(self, refs: list[tuple[str, str, np.ndarray]], slot: int = 32, embedder: Any = None):
        """``refs``: ``(item id, name, R-px BGR render)``; an item may have several (its render, your examples).
        ``embedder``: DINOv2, for the empty-slot gate."""
        self.ids = [i for i, _, _ in refs]
        self.names = [n for _, n, _ in refs]
        self.slot = slot
        self.n_icons = len(refs)
        use = refs and embedder is not None and str(getattr(embedder, "name", "")).startswith("dinov2")
        self.embedder = embedder if use else None
        self.E = (self.embedder.embed([cv2.resize(im, (slot, slot), interpolation=cv2.INTER_AREA) for _, _, im in refs])
                  if self.embedder is not None else None)
        # per size: the masked pixels of every render as zero-mean unit vectors (one matrix product scores all)
        self.T: dict[int, np.ndarray] = {}
        self.keep: dict[int, np.ndarray] = {}
        for d in SIZES:
            k = slot + d
            keep = counter_mask(k).reshape(-1) > 0
            self.keep[k] = keep
            self.T[k] = np.stack([self._vecs(cv2.resize(im, (k, k), interpolation=cv2.INTER_AREA)[None], keep)[0]
                                  for _, _, im in refs]) if refs else np.zeros((0, int(keep.sum()) * 3), np.float32)

    @staticmethod
    def _vecs(wins: np.ndarray, keep: np.ndarray) -> np.ndarray:
        """(n, k, k, 3) windows -> (n, masked px * 3) zero-mean unit vectors."""
        v = wins.reshape(len(wins), -1, 3)[:, keep].reshape(len(wins), -1).astype(np.float32)
        v -= v.mean(axis=1, keepdims=True)
        v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-6
        return v

    def __bool__(self) -> bool:
        return bool(self.ids)

    @classmethod
    def load(cls, index: dict[str, Any] | None, root: Path, examples: list[tuple[str, str, np.ndarray]] | None = None,
             slot: int = 32, embedder: Any = None, consumables: bool = False) -> "MetaItems | None":
        """From the MetaTFT index (``data/cache/metatft/units.json``); None if it has no item pictures yet.
        ``consumables``: also the items a unit never holds (the item bench has them)."""
        items = [e for e in (index or {}).get("items") or [] if e.get("icon")]
        if not items:
            return None
        frames: dict[str, np.ndarray | None] = {}
        refs: list[tuple[str, str, np.ndarray]] = []
        for e in items:
            if e.get("kind") == "quest":
                # Prismatic Quests (2026-11-30): sources describe them as quests a Prismatic Tour augment starts
                # (complete it -> the band's Prismatic tier), not items a unit holds; Heartsteel's and K/DA's use
                # their emblem's picture pixel for pixel, so matching them would steal real emblems
                continue
            if e.get("kind") == "consumable" and not consumables:
                continue                      # never held by a unit
            art = _rgba(root / e["icon"])
            if art is None:
                continue
            fr = e.get("frame_icon")
            if fr and fr not in frames:
                frames[fr] = _rgba(root / fr)
            refs.append((e["item_id"], e["name"], render(art, frames.get(fr) if fr else None)))
            for extra in e.get("extra_icons") or []:       # the game's own icon from tftflow.com (static_data/tftflow.py)
                im = _rgba(root / extra)
                if im is not None:
                    refs.append((e["item_id"], e["name"], render(im, frames.get(fr) if fr else None)))
        for item_id, name, im in examples or []:          # your corrected 32 px slots, already framed
            refs.append((item_id, name, cv2.resize(im, (R, R), interpolation=cv2.INTER_CUBIC)))
        log.info("items: %d MetaTFT renders + %d of your examples", len(refs) - len(examples or []), len(examples or []))
        return cls(refs, slot, embedder)

    def scores(self, padded: np.ndarray) -> np.ndarray:
        """Best masked NCC per reference over the sizes and the shifts inside the padded slot crop."""
        best = np.full(len(self.ids), -1.0, np.float32)
        H, W = padded.shape[:2]
        for k, T in self.T.items():
            if H < k or W < k or not len(T):
                continue
            wins = np.lib.stride_tricks.sliding_window_view(padded, (k, k, 3))[:, :, 0]   # (H-k+1, W-k+1, k, k, 3)
            V = self._vecs(np.ascontiguousarray(wins.reshape(-1, k, k, 3)), self.keep[k])
            best = np.maximum(best, (V @ T.T).max(axis=0))
        return best

    def decide(self, sc: np.ndarray) -> tuple[int, float, float]:
        """``(best ref, score, margin over the best other item)``."""
        order = np.argsort(-sc)
        j = int(order[0])
        other = next((float(sc[i]) for i in order[1:] if self.ids[i] != self.ids[j]), -1.0)
        return j, float(sc[j]), float(sc[j]) - other

    def top(self, sc: np.ndarray, n: int = 3) -> list[tuple[str, str, float]]:
        out, seen = [], set()
        for i in np.argsort(-sc):
            if self.ids[i] in seen:
                continue
            seen.add(self.ids[i])
            out.append((self.ids[i], self.names[i], round(float(sc[i]), 3)))
            if len(out) == n:
                break
        return out

    def match_padded(self, padded: np.ndarray, dino: float | None = None) -> tuple[str | None, str | None, float, bool]:
        self.last_top: list[tuple[str, str, float]] = []
        if not self.ids or padded.size == 0:
            return None, None, 0.0, True
        sc = self.scores(padded)
        self.last_top = self.top(sc, 6)            # the runner-ups, for items this unit can't hold (fix_holders)
        j, score, margin = self.decide(sc)
        if score < MIN_SCORE:
            return None, None, round(max(0.0, score), 3), False
        conf = 0.5 * min(1.0, (score - MIN_SCORE) / 0.35) + 0.5 * min(1.0, max(0.0, margin) / 0.15)
        if score < SURE_SCORE and margin < SURE_MARGIN and (dino is None or dino < SURE_DINO):
            # looks like no item well: in the measured slots these were health-bar crops and parts of units, not
            # items (user 2026-11-30: false items were the big problem), so it isn't an item
            return None, None, round(conf, 3), False
        return self.ids[j], self.names[j], round(conf, 3), True

    def match_slots(self, slots: list[np.ndarray], inners: list[np.ndarray], p: Any,
                    padded: list[np.ndarray] | None = None) -> list[tuple[str | None, str | None, float, bool]]:
        """``(id, name, confidence, is_item)`` per slot. ``padded``: the slots with ``PAD`` px around them."""
        crops = padded if padded is not None else [cv2.copyMakeBorder(s, PAD, PAD, PAD, PAD, cv2.BORDER_REPLICATE)
                                                   for s in slots]
        self.last_alts: list[list[tuple[str, str, float]]] = []
        if self.embedder is None or not slots:
            out0 = []
            for c in crops:
                out0.append(self.match_padded(c))
                self.last_alts.append(self.last_top)
            return out0
        gate = getattr(p, "item_min_dino", 0.75)
        sims = (self.embedder.embed(slots) @ self.E.T).max(axis=1)           # type: ignore[union-attr]
        out = []
        for c, d in zip(crops, sims):
            if float(d) < gate:
                out.append((None, None, round(float(d), 3), False))         # no icon there: an empty slot
                self.last_alts.append([])
                continue
            out.append(self.match_padded(c, float(d)))                       # icon-like: named, or rejected
            self.last_alts.append(self.last_top)
        return out


# ---------------------------------------------------------------------------
# who may hold an item (user 2026-11-30)
# ---------------------------------------------------------------------------

def holder_index(mt: dict[str, Any] | None) -> tuple[dict[str, dict[str, str]], dict[str, tuple[str, set[str]]]]:
    """``(item id -> holder rule, champion name -> (unit id, natural trait ids))`` from the MetaTFT index."""
    rules = {e["item_id"]: e["holder"] for e in (mt or {}).get("items") or [] if e.get("holder")}
    units = {u["name"]: (u.get("unit_id") or "", set(u.get("trait_ids") or [])) for u in (mt or {}).get("units") or []
             if u.get("name")}
    return rules, units


def may_hold(rule: dict[str, str] | None, unit_id: str, traits: set[str]) -> bool:
    if not rule:
        return True
    if "only_unit" in rule:
        return unit_id == rule["only_unit"]
    if "only_trait" in rule:
        return rule["only_trait"] in traits
    if "not_trait" in rule:
        return rule["not_trait"] not in traits
    return True


def fix_holders(units: list[dict[str, Any]], mt: dict[str, Any] | None) -> int:
    """Items a recognised unit can't hold (Bard's item off Bard, Gu Feng's scrolls off non-Gu Feng units, an
    emblem on a unit with that trait) become the slot's best runner-up it can hold, else an unnamed item.
    The item slot is matched before the champion is known, so this runs after. Returns how many changed."""
    rules, by_name = holder_index(mt)
    if not rules:
        return 0
    n = 0
    for u in units:
        info = by_name.get(u.get("champion") or "")
        if info is None:
            continue
        uid, traits = info
        for it in u.get("items") or []:
            if may_hold(rules.get(it.get("item_id") or ""), uid, traits):
                continue
            alt = next(((i, nm, s) for i, nm, s in it.get("alts") or []
                        if i != it.get("item_id") and s >= MIN_SCORE and may_hold(rules.get(i), uid, traits)), None)
            it["holder_fix"] = it.get("name")
            it["item_id"], it["name"] = (alt[0], alt[1]) if alt else (None, None)
            it["confidence"] = round(float(it.get("confidence") or 0) * 0.8, 3)
            n += 1
    return n
