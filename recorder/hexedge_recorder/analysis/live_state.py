"""Live interpretation: each OCR'd board view becomes standardized records in the live feed right away.

User decision 2026-11-28: every OCR/analysis result, opponents included, is
exported the moment its view is read, not after Stop.

The parsers are the post-game ones (:mod:`.hud`). What differs live is that
only the past is known:

* **Stage** only moves forward. A reading is accepted at once if it's a
  plausible next stage and confident, otherwise when a second view confirms it.
* **Phase** is ``combat`` once the round timer has restarted within the stage
  (verified pattern, see :func:`.hud.assign_phases`), else ``unknown``.
* **Owner** combines your own HUD (its "Lvl N" text only exists on your own
  board), the scouting button (similarity to the most typical crop so far),
  the gold highlight in the player list and the position in the ``next_board``
  cycle (:mod:`.owner`).
* **Names** are clustered over the views so far, and trait/shop names snap to
  the catalog built so far, so early records can differ from the final export.

The post-game export (``export/match.json``) recomputes all of it over the
whole game and is the reference.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from ..store.export import StaticIds, view_snapshots
from ..store.live_feed import LiveFeedWriter
from . import catalog as cat
from . import hud as H
from . import owner as O
from .calibrate import Profile
from .ocr import OcrLine

log = logging.getLogger(__name__)


def _plausible_next(a: tuple[int, int], b: tuple[int, int]) -> bool:
    """``b`` can follow ``a`` within a few rounds (``2-3`` -> ``2-5``, ``2-7`` -> ``3-1``)."""
    return (b[0] == a[0] and 0 < b[1] - a[1] <= 3) or (b[0] == a[0] + 1 and b[1] <= 3)


class StageTracker:
    """Forward-only stage from per-view readings."""

    def __init__(self, min_conf: float = 0.8):
        self.min_conf = min_conf
        self.stage: str | None = None
        self.conf = 0.0
        self._cand: str | None = None

    def update(self, raw: str | None, conf: float) -> tuple[str | None, str | None, float, str | None, bool]:
        """``(stage, source, confidence, previous, changed)`` after this view's reading."""
        prev = self.stage
        if raw is not None:
            k = H.stage_key(raw)
            cur = H.stage_key(self.stage) if self.stage else None
            if cur is not None and k == cur:
                self._cand = None
                self.conf = conf
                return self.stage, "ocr", round(conf, 3), prev, False
            forward = cur is None or k > cur
            first_ok = cur is None and conf >= self.min_conf
            next_ok = cur is not None and _plausible_next(cur, k) and conf >= self.min_conf
            if forward and (first_ok or next_ok or self._cand == raw):
                self.stage, self.conf, self._cand = raw, conf, None
                return raw, "ocr", round(conf, 3), prev, True
            if forward:
                self._cand = raw   # needs a second view to confirm
        if self.stage is None:
            return None, None, 0.0, prev, False
        return self.stage, "inferred", round(min(self.conf, 0.9), 3), prev, False


class PhaseTracker:
    def __init__(self, jump: int = 3):
        self.jump = jump
        self._stage: str | None = None
        self._last: int | None = None
        self._combat = False

    def update(self, stage: str | None, timer: int | None) -> str:
        if stage != self._stage:
            self._stage, self._last, self._combat = stage, None, False
        if timer is not None:
            if self._last is not None and timer >= self._last + self.jump:
                self._combat = True
            self._last = timer
        return "combat" if self._combat else "unknown"


class ScoutTracker:
    """Scouting-button similarity against the most typical crop of the views so far."""

    MIN_VIEWS = 6

    def __init__(self) -> None:
        self._ids: list[int] = []
        self._F: list[np.ndarray] = []

    def add(self, view_idx: int, crop: np.ndarray) -> None:
        if crop is None or not crop.size:
            return
        self._ids.append(view_idx)
        self._F.append(O.scout_feature(crop))

    def classify(self, view_idx: int) -> tuple[bool | None, float]:
        """``(scouted, confidence)``; ``None`` while too few views or no clear split exist."""
        if len(self._F) < self.MIN_VIEWS or view_idx not in self._ids:
            return None, 0.0
        scores, thr, separated = O.scout_split(np.stack(self._F))
        if not separated:
            return None, 0.0
        s = scores[self._ids.index(view_idx)]
        return s >= thr, round(min(1.0, 0.5 + abs(s - thr) * 2), 3)


def combine_scouted(hud_self: bool, button: bool | None, button_conf: float) -> tuple[bool, float, str]:
    """``(scouted, confidence, method)`` from the own-HUD text and the scouting button."""
    if hud_self:
        return False, (0.95 if button is False else 0.75 if button is None else 0.6), "own_hud"
    if button is None:
        return True, 0.6, "own_hud"           # no "Lvl" text: most views are scouted ones
    if button:
        return True, button_conf, "scout_button"
    return False, min(button_conf, 0.6), "scout_button"


class CycleTracker:
    """Position of each key-press view in its ``next_board`` burst, and which list order fits best."""

    VARIANTS = ("top", "after_self")

    def __init__(self, gap_s: float = O.BURST_GAP_S):
        self.gap_s = gap_s
        self._pos: dict[int, tuple[int, int]] = {}
        self._burst = -1
        self._n = 0
        self._last_t: int | None = None
        self._start_rows: dict[int, list[dict[str, Any]]] = {}
        self.hits = {v: [0, 0] for v in self.VARIANTS}

    def on_view(self, kind: str, view_idx: int, t_key_ns: int) -> None:
        if kind != "key":
            return
        if self._last_t is None or (t_key_ns - self._last_t) / 1e9 > self.gap_s:
            self._burst, self._n = self._burst + 1, 0
        else:
            self._n += 1
        self._last_t = t_key_ns
        self._pos[view_idx] = (self._burst, self._n)

    def expected(self, view_idx: int, rows: list[dict[str, Any]], mapping: dict[str, str]) -> dict[str, str]:
        if view_idx not in self._pos:
            return {}
        b, k = self._pos[view_idx]
        if b not in self._start_rows and rows:
            self._start_rows[b] = [{"name": r.get("name"), "self": r.get("self"), "hp": r.get("hp")} for r in rows]
        start = self._start_rows.get(b)
        if not start:
            return {}
        named = [{**r, "player": mapping.get(r["name"]) if r.get("name") else None} for r in start]
        out = {}
        for v in self.VARIANTS:
            order = O.cycle_order(named, v)
            pos = k % (len(order) + 1) if order else 0
            out[v] = order[pos] if pos < len(order) else "self"
        return out

    def learn(self, expected: dict[str, str], highlight: str | None, conf: float) -> None:
        if highlight is None or conf < 0.7:
            return
        for v in self.VARIANTS:
            self.hits[v][1] += 1
            self.hits[v][0] += int(expected.get(v) == highlight)

    def best(self) -> str:
        return max(self.VARIANTS, key=lambda v: (self.hits[v][0] / max(self.hits[v][1], 1), self.hits[v][1]))


class AliveTracker:
    """Players still in the game, for the scout macro's number of presses.

    One read of the player list usually misses rows (in game ``20261130-140937`` only 5 of 201 reads had all 8),
    so counting one read's rows made the macro stop 2-3 boards short (user report 2026-11-30). Instead every
    player seen with HP > 0 in the last ``window_s`` counts, and one seen at 0 HP is out. Too many presses are
    harmless (the cycle wraps, then returns home); too few skip boards. The current read is the floor."""

    def __init__(self, window_s: float = 180.0):
        self.window_ns = int(window_s * 1e9)
        self.seen: dict[str, tuple[int, int | None]] = {}      # player -> (t_ns, hp) of the last read

    def update(self, t_ns: int, rows: list[dict[str, Any]]) -> int:
        for r in rows:
            p = r.get("player") or ("self" if r.get("self") else None)
            if p:
                self.seen[p] = (t_ns, r.get("hp"))
        self.seen.setdefault("self", (t_ns, None))
        self.seen["self"] = (t_ns, self.seen["self"][1])     # you're in while the game runs, row read or not
        opp_now = sum(1 for r in rows if not r.get("self") and (r.get("hp") is None or r["hp"] > 0))
        recent = sum(1 for t, hp in self.seen.values() if t_ns - t <= self.window_ns and (hp is None or hp > 0))
        return min(8, max(opp_now + 1, recent))


class LiveInterpreter:
    """Parses each live-OCR'd view and emits its records (thread-safe).

    ``units_factory`` builds the unit detector/classifier (:class:`.units_stage.UnitsContext`)
    on first use, on the OCR thread, so starting a recording never waits for it.
    """

    def __init__(self, feed: LiveFeedWriter, profile: Profile, t0_ns: int, index: dict[str, Any] | None = None,
                 units_factory: Callable[[], Any] | None = None, metatft: dict[str, Any] | None = None,
                 augments_factory: Callable[[], Any] | None = None):
        self.feed = feed
        self.profile = profile
        self.t0_ns = t0_ns
        self.index = index
        self.metatft = metatft
        self._units_factory = units_factory
        self._units_ctx: Any = None
        self._augments_factory = augments_factory
        self._augments: Any = None
        self.augments_error: str | None = None
        from .tracks import LiveTracker

        self.tracker = LiveTracker()
        self.units_error: str | None = None
        self._lock = threading.Lock()
        self.stage = StageTracker()
        self.phase = PhaseTracker()
        self.scout = ScoutTracker()
        self.cycle = CycleTracker()
        self._names: list[str] = []
        self._cat_views: list[dict[str, Any]] = []
        self.counts = {"own": 0, "scouted": 0, "unknown": 0, "failed": 0}
        self.alive: int | None = None    # players still in (player list), for the scout macro
        self._alive = AliveTracker()
        self._players = O.PlayerTracker()
        self._du = O.DoubleUp()

    def _rect(self, name: str) -> tuple[int, int, int, int] | None:
        r = self.profile.regions.get(name)
        return (r.x, r.y, r.w, r.h) if r else None

    def on_view_decided(self, kind: str, view_idx: int, t_key_ns: int) -> None:
        """Selector thread: every decided view, in order (also the ones OCR never reads)."""
        with self._lock:
            self.cycle.on_view(kind, view_idx, t_key_ns)

    def on_ocr(self, view: dict[str, Any], by: dict[str, list[OcrLine]], image: Path) -> list[dict[str, Any]]:
        """OCR thread: parse one view and emit its records. Returns the emitted records."""
        with self._lock:
            return self._on_ocr(view, by, image)

    def _on_ocr(self, view: dict[str, Any], by: dict[str, list[OcrLine]], image: Path) -> list[dict[str, Any]]:
        vi = int(view["view_idx"])
        st = H.parse_stage(by["stage"]) if "stage" in by else {"stage": None, "conf": 0.0, "timer": None}
        stage, s_src, s_conf, prev, changed = self.stage.update(st["stage"], st["conf"])
        phase = self.phase.update(stage, st["timer"])
        img = cv2.imread(str(image), cv2.IMREAD_REDUCED_COLOR_2)
        pr0 = self._rect("player_list")
        # Double Up (2026-12-05): four teams of two with one HP badge per team; told by the team brackets
        du = self._du.vote(O.double_up_score(img, pr0, 0.5)) if img is not None and pr0 else self._du.active
        parse = H.parse_player_list_du if du else H.parse_player_list
        pl = parse(by["player_list"]) if "player_list" in by else {"rows": [], "row_h": None}
        pl["mode"] = "double_up" if du else "standard"
        traits = H.parse_traits(by["traits_panel"]) if "traits_panel" in by else []
        own_hud = H.parse_own_hud(by["own_hud"]) if "own_hud" in by else None
        shop_rect = self._rect("shop")
        shop = H.parse_shop(by["shop"], shop_rect) if "shop" in by and shop_rect else None

        rows = pl["rows"]
        self._names.extend(r["name"] for r in rows if r.get("name"))
        # Double Up lists your own name too: 8 names
        mapping = O.canonical_players(self._names, max_players=8 if du else 7)
        if du:
            self._du.mark(img, pr0, rows, 0.5, mapping)
            pl["self_name"] = self._du.self_name
        # players tracked by name, HP, level, portrait and position (2026-12-01): unreadable names get a stable
        # stand-in; live a readable name counts from its first read
        feats = ([None if r.get("self") else O.row_portrait(img, pr0, r, 0.5, du) for r in rows]
                 if img is not None and pr0 else None)
        self._players.assign(rows, mapping, feats)
        pnames = self._players.names(min_reads=1)
        for r in rows:
            r["player"] = pnames.get(r["pid"]) if r.get("pid") else None
        if 2 <= len(rows) <= 8:          # eliminated players leave the list or show 0 HP
            self.alive = self._alive.update(int(view.get("t_key_ns") or 0), rows)

        sr = self._rect("scout_indicator")
        if img is not None and sr:
            x, y, w, h = (v // 2 for v in sr)
            self.scout.add(vi, img[y:y + h, x:x + w])
        button, b_conf = self.scout.classify(vi)
        hud_self = bool(own_hud and own_hud.get("level") is not None)
        scouted, sc_conf, method = combine_scouted(hud_self, button, b_conf)

        hl, hl_conf = None, 0.0
        pr = self._rect("player_list")
        if img is not None and rows and pr:
            if du:      # the scouted portrait darkens under an eye (the gold arrow's strip holds the team brackets)
                i, hl_conf = O.pick_highlight(self._du.highlight(img, pr, rows, 0.5), *O.DU_PICK)
            else:
                i, hl_conf = O.pick_highlight(O.highlight_scores(img, pr, rows, pl.get("row_h"), scale=0.5))
            hl = rows[i].get("player") if i is not None else None
        expected = self.cycle.expected(vi, rows, mapping)
        self.cycle.learn(expected, hl, hl_conf)
        d = O.decide(scouted, sc_conf, hl, hl_conf, expected.get(self.cycle.best()))
        if d["owner"] == "self":
            d["source"] = method
        d["signals"] = {"highlight": hl}
        own_board = d["owner"] == "self"
        self.counts["own" if own_board else "scouted" if d["owner"] else "unknown"] += 1

        self._cat_views.append({"traits": traits, "shop": shop if own_board else None})
        catalog = cat.build_catalog(self._cat_views)
        tv = [t["name"] for t in catalog["traits"]]
        cv = [c["name"] for c in catalog["champions"]]
        for t in traits:
            t["trait"], t["match"] = cat.snap(t["name"], tv)
        for card in shop or []:
            if card:
                card["champion"], card["match"] = cat.snap(card["name"], cv)
        ids = StaticIds(self.index, tv, self.metatft)

        entry = {"stage": stage, "stage_source": s_src, "stage_conf_smoothed": s_conf, "phase": phase,
                 "player_list": pl, "traits": traits, "own_hud": own_hud, "shop": shop, "status": "ok"}
        units = self._units(image, vi, d["owner"], phase, traits,
                            {c["name"]: c.get("traits") or [] for c in catalog["champions"]}, scouted=scouted)
        augs = self._read_augments(image, vi, d["owner"], stage)
        snaps = view_snapshots(view, entry, d, mapping, ids, self.t0_ns, units, augs)
        t = snaps.board["t_ns"]
        out = []
        if changed and stage:
            out.append(self.feed.emit("stage", t, {"stage": stage, "previous": prev, "view_idx": vi,
                                                   "confidence": s_conf, "source": "ocr"}))
        if snaps.players:
            out.append(self.feed.emit("player_status", t, snaps.players))
        out.append(self.feed.emit("board_snapshot", t, snaps.board))
        if snaps.self_:
            out.append(self.feed.emit("self_snapshot", t, snaps.self_))
        if snaps.shop:
            out.append(self.feed.emit("shop_snapshot", t, snaps.shop))
        return out

    def _read_augments(self, image: Path, view_idx: int, owner: str | None, stage: str | None
                       ) -> list[dict[str, Any]] | None:
        """The board's augment strip, named with everything seen of each player's slot so far."""
        if self._augments_factory is None or self.augments_error:
            return None
        try:
            if self._augments is None:
                self._augments = self._augments_factory()
            img = cv2.imread(str(image))
            if img is None:
                return None
            cells = self._augments.read(img, view_idx, owner, stage,
                                        mode="double_up" if self._du.active else "standard")
            for c in cells:
                c["crop_id"] = f"{self.feed.session_id}_v{view_idx:04d}_a{c['slot']}"
            return cells
        except Exception as e:
            self.augments_error = f"{type(e).__name__}: {e}"
            log.exception("live augments disabled for this recording")
            return None

    def _units(self, image: Path, view_idx: int, owner: str | None, phase: str, traits: list[dict[str, Any]],
               champ_traits: dict[str, list[str]], scouted: bool | None = None) -> dict[str, Any] | None:
        """The owner's units in this view (``views/units.json`` shape), or None if unavailable. An unknown owner
        is read too when the scout signal says which board it is (2026-12-01); it then joins no track."""
        if owner is not None:
            scouted = owner != "self"
        if self._units_factory is None or scouted is None or self.units_error:
            return None
        from .units import unit_crop
        from .units_stage import trait_consistency

        try:
            if self._units_ctx is None:
                self._units_ctx = self._units_factory()
            ctx = self._units_ctx
            img = cv2.imread(str(image))
            if img is None:
                return None
            vu = ctx.detect(img, bool(scouted), phase)
            rec = {"status": "ok", **vu.to_json()}
            if ctx.knn is not None and ctx.knn.size and vu.units:
                emb, preds = ctx.classify([unit_crop(img, u, ctx.params.plate_mask) for u in vu.units])
                for u, p in zip(rec["units"], preds):
                    u["champion"], u["prediction"] = p.get("champion"), p or None
                    u["crop_id"] = f"{self.feed.session_id}_v{view_idx:04d}_u{u['idx']:02d}"
                if emb is not None and not vu.combat and owner is not None:     # no track for an unknown owner
                    # running per-hex vote: a unit keeps what its hex showed before until clean views disagree
                    self.tracker.update(owner, rec["units"], {u["crop_id"]: e for u, e in zip(rec["units"], emb)})
            from .items import fix_holders
            from .units import merge_tall_duplicates

            merge_tall_duplicates(rec["units"], img.shape[0] / 1440.0)
            if rec.get("combat") is False and ctx.prof is not None and ctx.prof.board is not None:
                from .occupancy import slot_points
                from .units import place_tall_unplaced

                place_tall_unplaced(rec["units"], slot_points(ctx.prof, owner != "self"), img.shape[0] / 1440.0)
            fix_holders(rec["units"], getattr(ctx, "metatft", None))
            rec["trait_consistency"] = trait_consistency(rec["units"], traits, champ_traits)
            return rec
        except Exception as e:
            self.units_error = f"{type(e).__name__}: {e}"
            log.exception("live units disabled for this recording")
            return None
