"""The ``units`` stage: units on every view, champion predictions, trait cross-check, label icons.

Outputs:

* ``views/units.json``: per view, the owner's units (bar, star, items, foot
  point, cell or bench slot, champion prediction with top 3), whether units
  were fighting (then no cells), and the traits-panel cross-check.
* ``units/crops/<crop_id>.jpg``: each unit crop, item icons greyed out (Label page).
* ``units/embeddings.npz``: crop embeddings (Label page: "similar crops").
* ``units/icons/<name>.jpg``: one shop card per catalog champion (Label page
  icons; the PBE set has no Data Dragon portraits).
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from ..config import AppConfig
from ..store.export import load_index
from . import calibrate as cal
from . import units as U
from .classify import (NOT_UNIT, NOT_VISIBLE, LabelStore, build_classifier, crop_id, get_embedder, is_manual,
                       get_item_embedder)
from . import multiframe as MF
from . import removed as R
from .segment import load_views

log = logging.getLogger(__name__)
Progress = Callable[[int, int, str], None]
_SAFE = re.compile(r"[^A-Za-z0-9_.'-]+")
HIDDEN_MIN_SIM = 0.72        # far-bench slot crop -> nearest labelled champion; see UnitsContext.hidden_bench_units


def icon_name(name: str) -> str:
    return _SAFE.sub("_", name).strip("_")[:60] or "x"


def _read(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def trait_consistency(units: list[dict[str, Any]], panel: list[dict[str, Any]],
                      champ_traits: dict[str, list[str]]) -> dict[str, Any] | None:
    """Compare the traits panel with the traits of the recognised board units (not the bench).

    ``score`` = share of the panel's traits whose unit count equals the count
    computed from the recognised units (each champion counts once). Only given
    when every board unit was recognised; otherwise ``score`` is null and
    ``unknown_units`` says how many weren't.
    """
    board = [u for u in units if u.get("zone") == "board"]
    if not panel or not board:
        return None
    names = [u.get("champion") for u in board]
    unknown = sum(n is None for n in names)
    counts: Counter[str] = Counter()
    for n in set(n for n in names if n and n != NOT_UNIT):
        for t in champ_traits.get(n, []):
            counts[t] += 1
    rows = [(t.get("trait") or t["name"], t.get("count")) for t in panel if t.get("count") is not None]
    if unknown or not rows:
        return {"score": None, "compared": len(rows), "unknown_units": unknown}
    ok = sum(counts.get(name, 0) == c for name, c in rows)
    return {"score": round(ok / len(rows), 3), "compared": len(rows), "unknown_units": 0}


def save_shop_icons(session_dir: Path, hud: dict[str, Any], prof: cal.Profile) -> int:
    """One shop-card image per catalog champion (the most confident read), for the Label page."""
    r = prof.regions.get("shop")
    if r is None:
        return 0
    best: dict[str, tuple[float, int, int]] = {}
    for e in hud.get("views") or []:
        for k, card in enumerate(e.get("shop") or []):
            if card and card.get("champion") and card.get("conf", 0) >= best.get(card["champion"], (0.0,))[0]:
                best[card["champion"]] = (card["conf"], e["view_idx"], k)
    out = session_dir / "units" / "icons"
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for name, (_, vi, k) in best.items():
        img = cv2.imread(str(session_dir / "views" / f"view_{vi:04d}.png"))
        if img is None:
            continue
        w = r.w / 5
        card = img[r.y:r.y + r.h, int(r.x + k * w):int(r.x + (k + 1) * w)]
        cv2.imwrite(str(out / f"{icon_name(name)}.jpg"), card, [cv2.IMWRITE_JPEG_QUALITY, 90])
        n += 1
    return n


def reconcile_labels(store: LabelStore, session_id: str, crops_dir: Path) -> dict[str, int]:
    """Keep labels attached to the right detection after the detector changed.

    Crop ids number the units of a view in detection order, so removing a
    detection shifts the ids after it. Each label's stored image is matched
    against the view's current crops (same box -> same pixels up to JPEG
    noise): a match keeps or moves the label; no match means its detection
    no longer exists, and the label is removed (the label file is
    append-only, so this is recorded, not erased).
    """
    labels = {c: r for c, r in store.all().items() if c.startswith(session_id + "_v") and not is_manual(c)}
    if not labels:
        return {"kept": 0, "moved": 0, "removed": 0}
    by_view: dict[str, list[Path]] = {}
    for p in crops_dir.glob(f"{session_id}_v*.jpg"):
        by_view.setdefault(p.stem.rsplit("_u", 1)[0], []).append(p)
    cache: dict[Path, np.ndarray] = {}

    def gray(p: Path) -> np.ndarray | None:
        if p not in cache:
            im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            cache[p] = im.astype(np.int16) if im is not None else None   # type: ignore[assignment]
        return cache[p]

    moves: dict[str, str] = {}
    removed: list[str] = []
    taken: set[str] = set()
    for cid in sorted(labels):
        old = store.image(cid)
        if old is None:
            continue
        old_g = cv2.cvtColor(old, cv2.COLOR_BGR2GRAY).astype(np.int16)
        best, best_d = None, 1e9
        for p in by_view.get(cid.rsplit("_u", 1)[0], []):
            g = gray(p)
            if g is None or g.shape != old_g.shape or p.stem in taken:
                continue
            # ignore areas greyed out (item icons) in either image: masks change when item detection changes
            keep = (np.abs(old_g - 128) > 3) & (np.abs(g - 128) > 3)
            if keep.mean() < 0.15:      # (a grey stone arena is mid-grey too, so keep the bar low; d <= 6 stays strict)
                continue
            d = float(np.abs(g - old_g)[keep].mean())
            if d < best_d:
                best, best_d = p.stem, d
        if best is not None and best_d <= 6.0:
            taken.add(best)
            if best != cid:
                moves[cid] = best
        else:
            removed.append(cid)
    images = {cid: store.image(cid) for cid in moves}   # read all before writing: a target may be another's source
    for cid in list(moves) + removed:              # first detach every changed id, then attach the new ones
        store.set(cid, None, reason="reconcile")
    for cid, new in moves.items():
        rec = labels[cid]
        extra = {k: v for k, v in rec.items() if k not in ("crop_id", "label", "t", "moved_from", "reason")}
        extra["unit_idx"] = int(new.rsplit("_u", 1)[1])
        store.set(new, rec["label"], images[cid], moved_from=cid, **extra)
    if moves or removed:
        for cache_file in store.dir.glob("emb_*.npz"):
            cache_file.unlink()                    # ids changed: re-embed the (few hundred) labelled crops
    return {"kept": len(labels) - len(moves) - len(removed), "moved": len(moves), "removed": len(removed)}


class UnitsContext:
    """What detecting and classifying need, loaded once (stars, item icons, classifier)."""

    def __init__(self, cfg: AppConfig, prof: cal.Profile, index: dict[str, Any] | None = None,
                 classify: bool = True, slots: bool | None = None):
        self.cfg, self.prof = cfg, prof
        # the trained slot model (analysis/occupancy.py), post-game by default; None = bar detection only
        self.slot_model = None
        if cfg.classify.slot_model if slots is None else slots:
            from .occupancy import SlotModel

            try:
                self.slot_model = SlotModel.load(cfg, prof)
            except Exception:                  # a broken model file only costs the extra units
                log.exception("units: slot model not loaded; bar detection only")
        self.params = U.UnitParams.from_profile(prof)
        self.stars = U.StarTemplates(prof, cal.templates_dir(cfg, prof.id))
        self.embedder = get_embedder(cfg) if classify else None
        idx = index if index is not None else load_index(cfg)
        from .item_refs import ItemRefs

        self.item_refs = ItemRefs(cfg)      # your custom items and corrected item slots
        # items (2026-11-30): MetaTFT's art in its in-game frame for the current set (analysis/items.py); Data
        # Dragon's icons only cover the live set, so they're the fallback when no MetaTFT item art is downloaded
        from ..static_data import metatft as MT
        from .items import MetaItems

        mt = MT.load(cfg)
        self.metatft = mt                    # who may hold which item (items.fix_holders)
        slot = int(round(U.UnitParams.from_profile(prof).item_size * prof.resolution[1] / 1440.0))
        item_emb = get_item_embedder(cfg) if classify else None
        meta_items = MetaItems.load(mt, MT.root(cfg), self.item_refs.references(idx, mt), slot=slot, embedder=item_emb)
        # the item bench (fixed slots at the left edge): MetaTFT renders incl. consumables, empty look from your views
        from .item_bench import ItemBench, ensure_empty

        try:
            bench_matcher = MetaItems.load(mt, MT.root(cfg), self.item_refs.references(idx, mt), slot=slot,
                                           consumables=True)
            self.bench = ItemBench(bench_matcher, ensure_empty(cfg, prof.id))
        except Exception:                      # a broken cache only costs the bench
            log.exception("units: item bench not loaded")
            self.bench = None
        self.icons = meta_items if meta_items else U.ItemIcons.load(
            idx, cfg.cache_dir, item_emb, self.item_refs.references(idx))
        self.store = LabelStore(cfg)
        self.knn = build_classifier(self.store, self.embedder, cfg) if self.embedder is not None else None

    def detect(self, img: np.ndarray, scouted: bool, phase: str | None) -> U.ViewUnits:
        vu = U.detect_units(img, self.prof, scouted, self.stars, self.icons, self.params, phase=phase)
        if self.bench is not None:
            try:
                vu.bench_items = self.bench.read(img)
            except Exception:
                log.exception("units: item bench read failed")
        if vu.combat is False and self.slot_model is not None:
            vu.units += self.slot_units(img, vu, scouted)
        elif scouted and vu.combat is False:
            vu.units += self.hidden_bench_units(img, vu)
        U.set_covered(vu.units)
        return vu

    def slot_units(self, img: np.ndarray, vu: U.ViewUnits, scouted: bool,
                   scores: dict[str, float] | None = None) -> list[U.Detection]:
        """Board-aware second look (2026-11-29): the slot model says which of the owner's hexes and bench slots
        are occupied. A bar detection without a position takes the nearest occupied free slot (within
        ``SLOT_SNAP`` hex widths); every other occupied free slot becomes a unit of its own (anchor "heatmap",
        no bar, so no star or items; on the far bench anchor "slot" with the slot crop as before). Measured on
        the 100 test views: occupied slots found 89.7 % -> 99.6 %, 5 false; boards fully right 45 -> 94."""
        sm = self.slot_model
        sc = scores if scores is not None else sm.scores(img, scouted)
        pts = sm.slots[scouted]
        pos = lambda d: d.cell or (f"bench_{d.bench_slot}" if d.zone == "bench" and d.bench_slot else None)  # noqa: E731
        taken = {pos(d) for d in vu.units if d.side == "owner"} - {None}
        free = {k: v for k, v in sc.items() if v >= sm.threshold and k not in taken}
        s = img.shape[0] / 1440.0
        for d in vu.units:                     # bar units the geometry left without a position
            if d.side != "owner" or pos(d) or not d.foot or not free:
                continue
            k = min(free, key=lambda k: np.hypot(pts[k][0] - d.foot[0], pts[k][1] - d.foot[1]))
            if np.hypot(pts[k][0] - d.foot[0], pts[k][1] - d.foot[1]) <= SLOT_SNAP_PX * s:
                _place(d, k, scouted)
                d.slot_score = round(free.pop(k), 3)
        order = sorted(free, key=lambda k: (not (scouted and k.startswith("bench")), k.startswith("bench"),
                                            int(k.split("_")[1])))
        out = []
        for k in order:
            kind = "bench" if k.startswith("bench") else "cell"
            if scouted and kind == "bench":       # far bench: the same crop the slot fallback always cut
                crop = U.slot_crop_box(img, {"x": pts[k][0], "y": pts[k][1]}, self.params)
                foot, anchor = [round(pts[k][0], 1), round(pts[k][1], 1)], "slot"
            else:
                f = U.placed_foot(img, pts[k], kind, scouted)
                crop, foot, anchor = U.point_crop_box(img, f, self.params, scouted), [round(f[0], 1), round(f[1], 1)], "heatmap"
            d = U.Detection(idx=len(vu.units) + len(out), bar=[], color="other" if scouted else "own", side="owner",
                            hp=None, anchor=anchor, foot=foot, crop=crop)
            _place(d, k, scouted)
            d.slot_score = round(free[k], 3)
            out.append(d)
        return out

    def hidden_bench_units(self, img: np.ndarray, vu: U.ViewUnits) -> list[U.Detection]:
        """Far-bench units whose bar hides under the stage strip at the top of the screen.

        Measured 2026-11-28 on 365 free far-bench slots (scouted planning views,
        not overlapped by a detected unit or a name plate): crops whose nearest
        labelled crop is a champion at similarity >= ``HIDDEN_MIN_SIM`` (0.72)
        showed a unit standing on the slot; below about 0.70 they were empty
        tiles or tacticians. Comparing a slot with its usual look in the
        player's other views did not work as the main signal: a unit parked
        there all game *is* the usual look. Needs labels (the classifier).
        """
        prof = self.prof
        if self.knn is None or not self.knn.size or self.embedder is None or prof.bench_far is None:
            return []
        taken = {u.bench_slot for u in vu.units if u.bench_slot}
        cands = []
        for sl in cal.bench_slots(prof.bench_far):
            if sl["slot"] in taken:
                continue
            box = U.slot_crop_box(img, sl, self.params)
            if any(U.overlap_share(box, u.crop) > 0.15 for u in vu.units) or                     any(U.overlap_share(box, pl) > 0 for pl in vu.plates):
                continue                 # a back-row unit or a tactician stands in front of the slot
            cands.append((sl, box))
        if not cands:
            return []
        crops = [img[y:y + h, x:x + w] for _, (x, y, w, h) in cands]
        preds = self.knn.predict(self.embedder.embed(crops))
        out = []
        for (sl, box), pr in zip(cands, preds):
            top = pr.top3[0][0] if pr.top3 else None
            if pr.nearest_sim >= HIDDEN_MIN_SIM and top and top != NOT_UNIT:
                out.append(U.Detection(idx=len(vu.units) + len(out), bar=[], color="other", side="owner", hp=None,
                                       anchor="slot", foot=[round(sl["x"], 1), round(sl["y"], 1)], zone="bench",
                                       bench_slot=int(sl["slot"]), crop=box))
        return out

    def classify(self, crops: list[np.ndarray], alt: list[list[np.ndarray] | None] | None = None
                 ) -> tuple[np.ndarray | None, list[dict[str, Any]]]:
        """Embeddings (of ``crops``) and predictions for unit crops (predictions are empty without labels).

        ``alt``: per crop, the same unit in the view's other frames (:func:`.multiframe.variant`) or None;
        where given, the prediction uses the mean embedding (:func:`.multiframe.query_embeddings`). The
        returned embeddings stay those of ``crops``: labels, "similar crops" and tracks compare the view's
        own crops."""
        if self.embedder is None or not crops:
            return None, [{} for _ in crops]
        emb = self.embedder.embed(crops)
        query = emb
        if alt is not None and any(a for a in alt):
            flat, owner = [], []
            for i, a in enumerate(alt):
                for c in a or []:
                    flat.append(c)
                    owner.append(i)
            E = np.asarray(self.embedder.embed(flat), np.float32)
            own = np.array(owner)
            query = MF.query_embeddings(np.asarray(emb, np.float32),
                                        {i: E[own == i] for i in sorted(set(owner))})
        preds = self.knn.predict(query) if self.knn is not None and self.knn.size else []
        return emb, [p.to_json() for p in preds] if preds else [{} for _ in crops]


#: a bar unit without a position snaps to an occupied free slot this close to its foot point (1440p px; about
#: 0.6 hex widths on the near board)
SLOT_SNAP_PX = 85.0


def _place(d: U.Detection, pos: str, scouted: bool) -> None:
    kind, n = pos.split("_")
    if kind == "bench":
        d.zone, d.bench_slot = "bench", int(n)
        return
    row, col = divmod(int(n) - 1, cal.COLS)
    d.zone, d.cell, d.row, d.col = "board", pos, row, col
    d.screen_row, d.screen_col = (2 * cal.ROWS_PER_HALF - 1 - row, cal.COLS - 1 - col) if scouted else (row, col)


def is_sure(pred: dict[str, Any] | None, min_sim: float) -> bool:
    """A guess sure enough to become a label: a champion, no second candidate, the nearest labelled crop close."""
    if not pred or not pred.get("champion") or pred["champion"] in (NOT_UNIT, NOT_VISIBLE):
        return False
    return len(pred.get("top3") or []) == 1 and float(pred.get("nearest_sim") or 0) >= min_sim


def auto_accept(session_dir: Path, cfg: AppConfig, store: LabelStore, views: list[dict[str, Any]] | None = None) -> int:
    """Sure guesses of a session's unlabelled crops become labels (``auto: true``, see ``classify.auto_accept``).
    They count for recognition like any label; the champion score and fine-tuning leave them out."""
    if not cfg.classify.auto_accept:
        return 0
    if views is None:
        views = (_read(session_dir / "views" / "units.json") or {}).get("views") or []
    hud = {e["view_idx"]: e for e in (_read(session_dir / "views" / "hud.json") or {}).get("views") or []}
    known = store.all()
    removed_by_you = store.removed_by_user()   # a label you took away stays away
    n = 0
    for v in views:
        for u in v.get("units") or []:
            cid = u.get("crop_id")
            if not cid or cid in known or cid in removed_by_you or u.get("visible") is False:
                continue
            pred = u.get("prediction")
            if not is_sure(pred, cfg.classify.auto_accept_sim):
                continue
            img = cv2.imread(str(session_dir / "units" / "crops" / f"{cid}.jpg"))
            if img is None:
                continue
            store.set(cid, pred["champion"], img, session=session_dir.name, view_idx=v["view_idx"],
                      unit_idx=u["idx"], star=u.get("star"), star_detected=u.get("star"),
                      stage=(hud.get(v["view_idx"]) or {}).get("stage"), predicted=pred["champion"], auto=True,
                      auto_sim=pred.get("nearest_sim"))
            n += 1
    return n


def multi_frames(reader: Any, view: dict[str, Any], vu: U.ViewUnits, img: np.ndarray, ctx: "UnitsContext",
                 max_extra: int) -> list[MF.UnitFrames] | None:
    """The view's other settled frames for each unit (planning views only: in combat units move)."""
    if vu.combat or not vu.units:
        return None
    ex = MF.extra_frames(view, max_extra)
    if not ex:
        return None
    keep = set(ex)
    try:
        frames = [im for f, im in reader.iter_range(min(ex), max(ex), "bgr24") if f in keep]
    except Exception:
        log.exception("units: extra frames of view %s not decoded", view.get("view_idx"))
        return None
    al = MF.aligned_crops(frames, vu.units, lambda im: U.find_bars(im, ctx.prof, ctx.params))
    out = []
    for u, extra in zip(vu.units, al):
        x, y = u.crop[0], u.crop[1]
        items = [[bx - x, by - y, bw, bh] for bx, by, bw, bh in [it["box"] for it in u.items]]
        main = MF.mask_items(img[y:y + u.crop[3], x:x + u.crop[2]], items)
        out.append(MF.combine(main, extra, items))
    return out


def run_units(session_dir: Path, cfg: AppConfig, progress: Progress | None = None,
              ctx: UnitsContext | None = None) -> dict[str, Any]:
    t_start = time.perf_counter()
    prof = cal.active_profile(cfg)
    if prof is None or prof.board is None:
        raise RuntimeError("the calibration profile needs the hex grid (Calibrate page)")
    vdir = session_dir / "views"
    doc, hud, own = load_views(session_dir), _read(vdir / "hud.json"), _read(vdir / "owner.json")
    if doc is None or hud is None or own is None:
        raise RuntimeError("run the segment, hud and owner stages first")
    catalog = _read(vdir / "catalog.json") or {}
    ctx = ctx or UnitsContext(cfg, prof)
    entries = {e["view_idx"]: e for e in hud["views"]}
    owners = {d["view_idx"]: d for d in own["views"]}
    crops_dir = session_dir / "units" / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    for old in crops_dir.glob("*.jpg"):     # regenerated every run; leftovers with shifted ids would look like matches
        old.unlink()
    views_out, crops, crop_ids, where = [], [], [], []
    alt: list[list[np.ndarray] | None] = []
    labelled = set(ctx.store.all())
    removed = R.load(session_dir)            # detections you removed: dropped again on every run
    n_removed = 0
    refreshed = 0
    t_det = time.perf_counter()
    todo = [v for v in doc["views"] if v.get("frame_idx") is not None]
    reader = None
    if cfg.classify.multiframe and ctx.embedder is not None and (session_dir / "video.mp4").exists():
        from .video import VideoReader

        try:
            manifest = _read(session_dir / "manifest.json") or {}
            reader = VideoReader(session_dir / "video.mp4", int(manifest.get("fps") or cfg.capture.fps))
        except Exception:                          # an unreadable video only costs the extra frames
            log.exception("units: video not readable; one frame per view")
    mf_stats: Counter[str] = Counter()
    t_mf = 0.0
    for k, v in enumerate(todo):
        vi = v["view_idx"]
        od = owners.get(vi) or {}
        owner = od.get("owner")
        # own board or scouted decides the geometry. An unknown owner (user report 2026-12-01: the opponent whose
        # name OCR can't read, so the highlighted player-list row has no name) still has a scout signal: the
        # board is read all the same, and the owner stays unknown
        scouted = (owner != "self") if owner is not None else (od.get("signals") or {}).get("scouted")
        rec: dict[str, Any] = {"view_idx": vi, "owner": owner, "status": "ok", "combat": None, "units": []}
        try:
            img = cv2.imread(str(vdir / f"view_{vi:04d}.png"))
            if img is None:
                raise OSError("view image missing")
            if scouted is None:
                rec["status"] = "owner_unknown"
            else:
                rec["scouted"] = bool(scouted)
                if owner is None:
                    rec["owner_unknown"] = True
                vu = ctx.detect(img, bool(scouted), (entries.get(vi) or {}).get("phase"))
                rec.update(vu.to_json())
                if removed.get(vi):          # keep the others' idx (and so their crop ids): a gap where it was
                    keep = [j for j, uj in enumerate(rec["units"])
                            if not R.matches(removed[vi], uj, img.shape[0] / 1440.0)]
                    n_removed += len(rec["units"]) - len(keep)
                    vu.units = [vu.units[j] for j in keep]
                    rec["units"] = [rec["units"][j] for j in keep]
                t0 = time.perf_counter()
                per_unit = multi_frames(reader, v, vu, img, ctx, cfg.classify.multiframe_frames) if reader else None
                t_mf += time.perf_counter() - t0
                for k_u, u in enumerate(vu.units):
                    cid = crop_id(session_dir.name, vi, u.idx)
                    crop = U.unit_crop(img, u, ctx.params.plate_mask)
                    uf = per_unit[k_u] if per_unit else None
                    rec["units"][k_u]["animated"] = uf.animated if uf else 0.0
                    rec["units"][k_u]["frames"] = uf.frames if uf and uf.median is not None else 1
                    alt.append(MF.variant(uf) if uf else None)
                    if uf is not None:
                        mf_stats["units_multiframe"] += uf.median is not None
                        mf_stats["animated_5pct"] += uf.animated >= 0.05
                    cv2.imwrite(str(crops_dir / f"{cid}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    crops.append(crop)
                    crop_ids.append(cid)
                    where.append((len(views_out), k_u))
                    if u.occluded and cid in labelled and ctx.store.refresh(cid, crop, U.ignore_boxes(u)):
                        refreshed += 1      # your label now trains on the masked crop
        except Exception as e:   # one bad view never stops the stage
            log.exception("units: view %d failed", vi)
            rec.update(status="failed", error=f"{type(e).__name__}: {e}")
        views_out.append(rec)
        if progress and k % 5 == 0:
            progress(k + 1, len(todo), "units")
    t_det = time.perf_counter() - t_det
    if reader is not None:
        reader.close()

    if progress:
        progress(len(todo), len(todo), "classifying")
    label_sync = reconcile_labels(ctx.store, session_dir.name, crops_dir)
    if (refreshed or label_sync["moved"] or label_sync["removed"]) and ctx.embedder is not None:
        ctx.knn = build_classifier(ctx.store, ctx.embedder, cfg)   # labelled crops changed: re-embed them
    t_cls = time.perf_counter()
    emb, preds = ctx.classify(crops, alt if reader is not None else None)
    t_cls = time.perf_counter() - t_cls
    if emb is not None:
        np.savez(session_dir / "units" / "embeddings.npz", ids=np.array(crop_ids), emb=emb,
                 embedder=np.array(ctx.embedder.name))   # type: ignore[union-attr]
    champ_traits = {c["name"]: c.get("traits") or [] for c in catalog.get("champions") or []}
    known = ctx.store.all()
    for (vpos, ui), cid, pred in zip(where, crop_ids, preds):
        u = views_out[vpos]["units"][ui]
        u["crop_id"] = cid
        u["champion"] = pred.get("champion")
        u["prediction"] = pred or None
        if (known.get(cid) or {}).get("label") == NOT_VISIBLE:   # you said: a unit, but its champion can't be seen
            u["champion"], u["prediction"], u["visible"] = None, None, False
    scale = ctx.prof.resolution[1] / 1440.0 if ctx.prof else 1.0
    merged_tall = sum(U.merge_tall_duplicates(rec.get("units") or [], scale) for rec in views_out)
    if ctx.prof is not None and ctx.prof.board is not None:     # a grown Kobuko has no hex: the free one below
        from .occupancy import slot_points

        cells = {False: slot_points(ctx.prof, False), True: slot_points(ctx.prof, True)}
        for rec in views_out:
            if rec.get("combat") is False:
                sc = rec.get("scouted", rec.get("owner") not in (None, "self"))
                merged_tall += U.place_tall_unplaced(rec.get("units") or [], cells[bool(sc)],
                                                     scale)
    track_stats = None
    if emb is not None and ctx.knn is not None and ctx.knn.size:
        from .tracks import apply_tracks

        track_stats = apply_tracks(views_out, dict(zip(crop_ids, emb)), [v["view_idx"] for v in views_out])
    stats: Counter[str] = Counter()
    stats["merged_tall_duplicates"] = merged_tall
    from .items import fix_holders

    for rec in views_out:            # items the recognised champion can't hold -> the slot's next fit
        stats["item_holder_fixes"] += fix_holders(rec.get("units") or [], getattr(ctx, "metatft", None))
    for rec in views_out:
        if rec["status"] != "ok":
            stats[rec["status"]] += 1
            continue
        rec["trait_consistency"] = trait_consistency(rec["units"], (entries.get(rec["view_idx"]) or {}).get("traits")
                                                     or [], champ_traits)
        stats["combat_views" if rec["combat"] else "placed_views"] += 1
        for u in rec["units"]:
            stats["units"] += 1
            stats["recognised"] += u.get("champion") is not None
            stats["placed"] += bool(u.get("cell") or u.get("bench_slot"))
            stats["with_star"] += u.get("star") is not None
            stats["items"] += len(u.get("items") or [])
            stats["items_known"] += sum(1 for it in u.get("items") or [] if it.get("item_id"))
    n_auto = auto_accept(session_dir, cfg, ctx.store, views_out)
    icons = save_shop_icons(session_dir, hud, prof)
    out = {"session_id": session_dir.name, "embedder": ctx.embedder.name if ctx.embedder else None,
           "labels": ctx.knn.size if ctx.knn else 0, "params": U.unit_params_dict() | (prof.units or {}),
           "views": views_out}
    tmp = vdir / "units.json.tmp"
    tmp.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    tmp.replace(vdir / "units.json")
    cons = [r["trait_consistency"]["score"] for r in views_out
            if r.get("trait_consistency") and r["trait_consistency"].get("score") is not None]
    summary = {**dict(stats), "views": len(views_out), "embedder": out["embedder"], "labels": out["labels"],
               "shop_icons": icons, "tracks": track_stats, "removed_by_you": n_removed, "auto_labelled": n_auto, "labels_remasked": refreshed, "label_sync": label_sync,
               "occluded_units": sum(1 for v in views_out for u in v["units"] if u.get("occluded")),
               "trait_consistency_mean": round(float(np.mean(cons)), 3) if cons else None,
               "multiframe": {"variant": MF.VARIANT, **dict(mf_stats)} if reader is not None else None,
               "timing_s": {"detect": round(t_det, 1), "multiframe": round(t_mf, 1), "classify": round(t_cls, 1),
                            "total": round(time.perf_counter() - t_start, 1)}}
    log.info("units %s: %s", session_dir.name, summary)
    return summary
