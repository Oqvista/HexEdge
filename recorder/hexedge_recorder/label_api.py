"""Label page API: champion labels for unit crops, and the view check (ground truth for recall, cells, items).

* **Bulk labelling** (the Label page, user decision 2026-11-28): you pick a label, the page shows bulks of
  unlabelled crops from **all sessions**, most likely that label first, and you tick the ones that fit
  (``/api/labels/candidates``, then ``/api/labels/bulk``). Likelihood = similarity to the crops already
  labelled that way (mean of the 3 best, current model's embeddings), else the model's guess score.
* The **queue** (per session, kept for the API) serves unlabelled crops of a session, most useful first:
  guessed champions with few labels (over all sessions), uncertain guesses, and
  crops unlike anything labelled. A batch holds at most 3 crops of one guessed
  champion and no near-duplicates, so it isn't 20 copies of the same unit.
* After a label, the response lists the **most similar unlabelled crops** of
  that session, so one click can label a whole group (``/api/labels/bulk``).
  That works with the session's own embeddings even when they come from an
  older model (they only need to agree with each other); the queue then says
  ``stale`` so the page can offer to update the guesses (re-run ``units``).
* A label is a catalog champion name, or ``__not_a_unit__`` for a false
  detection. The star you confirm is stored with it (star ground truth).
* The **view check** (``ground_truth/units.json``) records per checked view
  how many units the detector missed and, per detected unit, whether its cell
  and items are right. ``python -m hexedge_recorder.eval`` reads it.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse, Response

from .analysis import checks as CK
from .analysis.classify import NOT_UNIT, NOT_VISIBLE, LabelStore, embedder_name, is_manual, manual_crop_id
from .analysis.units_stage import icon_name
from .static_data import metatft as MT
from .capture.session import atomic_write_json, valid_session_id
from .config import AppConfig

log = logging.getLogger(__name__)

POS_RE = re.compile(r"^(cell_([1-9]|1\d|2[0-8])|bench_[1-9])$")
# detected unit (_uNN) or a unit you placed by hand on the view check (_mNN)
CROP_RE = re.compile(r"^(\d{8}-\d{6}(?:-\d+)?)_v(\d{4})_([um])(\d{2})$")
# label names are never used as file names (crops are stored by crop id), so "/" is fine: "Akali (K/DA)"
LABEL_RE = re.compile(r"^[^\x00-\x1f\\]{1,40}$")


PER_CHAMP = 3   # queue batch: at most this many crops of the same guessed champion
# Similar crops at or above this similarity are pre-ticked. Measured 2026-11-28 on the top 24 same-session
# neighbours of labelled crops (same label = right): base DINOv2 at 0.93 ticks 4.7 % of them at 100 % precision;
# the fine-tuned model is far more compact per champion, at 0.90 it ticks 28 % at 100 % precision (in-sample:
# those labels trained it, so it was kept higher than 0.80, where it already ticks 63 % at 99.9 %).
TICK_AT = {"base": 0.93, "finetuned": 0.90}


def tick_at(embedder: str) -> float:
    return TICK_AT["finetuned" if "_ft_" in embedder else "base"]


def _read(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def label_counts(labels: dict[str, dict[str, Any]]) -> dict[str, int]:
    """Labels per champion over all sessions."""
    out: dict[str, int] = {}
    for r in labels.values():
        out[r["label"]] = out.get(r["label"], 0) + 1
    return out


def guess(prediction: dict[str, Any] | None) -> str | None:
    """The guessed champion, also when it's below the confidence threshold (then the top-3 leader)."""
    p = prediction or {}
    return p.get("champion") or next((n for n, _ in p.get("top3") or []), None)


def expected_count(prediction: dict[str, Any] | None, counts: dict[str, int]) -> float:
    """How many labels the crop's champion probably has already: the guess's top-3 weighed by their shares
    (an uncertain guess between a common and a rare champion counts as half rare). No guess: 0."""
    p = prediction or {}
    top = [(n, float(s)) for n, s in p.get("top3") or [] if s]
    if not top and p.get("champion"):
        top = [(p["champion"], 1.0)]
    total = sum(s for _, s in top)
    return sum(s * counts.get(n, 0) for n, s in top) / total if total > 0 else 0.0


def rank_queue(todo: list[dict[str, Any]], counts: dict[str, int], X: np.ndarray | None, L: np.ndarray | None,
               limit: int) -> list[dict[str, Any]]:
    """Pick and order a queue batch from unlabelled crops ``todo`` (``X``: their embeddings, ``L``: those of
    all labelled crops; either may be None).

    Priority = rarity of the guessed champion (``1 / (1 + log2(1 + labels it has))``: 0 labels -> 1,
    1 -> 0.5, 500 -> 0.1) + 0.8 x uncertainty (1 - confidence) + 0.6 x novelty (1 - similarity to the
    nearest labelled crop). At most ``PER_CHAMP`` crops per guessed champion and no near-duplicates
    (similarity > 0.97) per batch; if that leaves the batch short, it's filled up beyond the cap.
    """
    if not todo:
        return []
    lc = [expected_count(u.get("prediction"), counts) for u in todo]
    rarity = np.array([1 / (1 + np.log2(1 + c)) for c in lc])
    conf = np.array([float((u.get("prediction") or {}).get("confidence") or 0.0) for u in todo])
    score = rarity + 0.8 * (1 - conf)
    has = np.linalg.norm(X, axis=1) > 0 if X is not None else None
    if X is not None and L is not None:
        novelty = 1 - (X @ L.T).max(axis=1) if len(L) else np.ones(len(todo))
        score = score + 0.6 * np.where(has, np.clip(novelty, 0, 1), 0.0)
    order = [int(i) for i in np.argsort(-score, kind="stable")]

    def dup(i: int, chosen: list[int]) -> bool:
        return X is not None and bool(has[i]) and bool(chosen) and float((X[chosen] @ X[i]).max()) > 0.97

    chosen: list[int] = []
    per: dict[str, int] = {}
    for i in order:
        if len(chosen) >= limit:
            break
        champ = guess(todo[i].get("prediction")) or ""
        if (champ and per.get(champ, 0) >= PER_CHAMP) or dup(i, chosen):
            continue
        chosen.append(i)
        per[champ] = per.get(champ, 0) + 1
    for i in order:          # only a few champions left: fill up beyond the cap
        if len(chosen) >= limit:
            break
        if i not in chosen and not dup(i, chosen):
            chosen.append(i)
    return [{**todo[i], "guess": guess(todo[i].get("prediction")), "label_count": round(lc[i], 1),
             "priority": round(float(score[i]), 3)} for i in chosen]


BULK_MAX = 120          # crops per candidates request


def guess_score(prediction: dict[str, Any] | None, label: str) -> float:
    """How strongly the model's guess says ``label`` (its top-3 score, or the confidence of a sure guess)."""
    p = prediction or {}
    for n, sc in p.get("top3") or []:
        if n == label:
            return float(sc or 0.0)
    return float(p.get("confidence") or 0.0) if p.get("champion") == label else 0.0


def rank_candidates(pool: list[tuple[dict[str, Any], np.ndarray | None]], label: str, protos: np.ndarray | None,
                    limit: int) -> list[dict[str, Any]]:
    """Order unlabelled crops by how likely they show ``label``: similarity to its labelled crops (mean of the
    3 most similar) where the crop has an embedding in the current model, else the guess score. Ties (e.g. no
    labels and no guess yet): least confident guesses first, which is where unrecognised champions are."""
    rows = []
    k = 0 if protos is None else min(3, len(protos))
    for u, e in pool:
        sim = None
        if k and e is not None:
            sim = float(np.sort(protos @ e)[-k:].mean())
        g = guess_score(u.get("prediction"), label)
        score = sim if sim is not None else g
        conf = float((u.get("prediction") or {}).get("confidence") or 0.0)
        rows.append((score, conf, u, sim, g))
    rows.sort(key=lambda r: (-r[0], r[1]))
    return [{**u, "similarity": None if sim is None else round(sim, 3), "guess_score": round(g, 3),
             "guess": guess(u.get("prediction"))} for _, _, u, sim, g in rows[:limit]]


def register_label_routes(app: FastAPI, cfg: AppConfig) -> None:
    store = LabelStore(cfg)
    _memo: dict[str, tuple[tuple, Any]] = {}

    def memo(key: str, paths: list[Path], fn):
        """``fn()``, recomputed only when one of ``paths`` changed (crop lists of all sessions per request)."""
        stamp = tuple(q.stat().st_mtime_ns if q.exists() else 0 for q in paths)
        hit = _memo.get(key)
        if hit is not None and hit[0] == stamp:
            return hit[1]
        v = fn()
        _memo[key] = (stamp, v)
        return v

    def unit_sessions() -> list[str]:
        """Sessions with units (``views/units.json``), newest first."""
        if not cfg.sessions_dir.exists():
            return []
        return [d.name for d in sorted(cfg.sessions_dir.iterdir(), reverse=True)
                if d.is_dir() and valid_session_id(d.name) and (d / "views" / "units.json").exists()]

    def session_dir(sid: str) -> Path:
        if not valid_session_id(sid):
            raise HTTPException(status_code=400, detail="invalid session id")
        d = cfg.sessions_dir / sid
        if not d.is_dir():
            raise HTTPException(status_code=404, detail="session not found")
        return d

    def units_doc(sid: str) -> dict[str, Any]:
        doc = _read(session_dir(sid) / "views" / "units.json")
        if doc is None:
            raise HTTPException(status_code=404, detail="no units yet: run Analyse (stage units)")
        return doc

    def parse_crop(cid: str) -> tuple[str, int, int]:
        m = CROP_RE.match(cid)
        if not m:
            raise HTTPException(status_code=400, detail="invalid crop id")
        return m.group(1), int(m.group(2)), int(m.group(4))

    def flat_units(sid: str) -> list[dict[str, Any]]:
        d = session_dir(sid)
        return memo(f"units:{sid}", [d / "views" / "units.json", d / "views" / "hud.json"], lambda: _flat_units(sid))

    def _flat_units(sid: str) -> list[dict[str, Any]]:
        doc = units_doc(sid)
        hud = {e["view_idx"]: e for e in (_read(session_dir(sid) / "views" / "hud.json") or {}).get("views") or []}
        out = []
        for v in doc["views"]:
            for u in v.get("units") or []:
                if not u.get("crop_id"):
                    continue
                out.append({"crop_id": u["crop_id"], "view_idx": v["view_idx"], "unit_idx": u["idx"],
                            "owner": v.get("owner"), "stage": (hud.get(v["view_idx"]) or {}).get("stage"),
                            "combat": v.get("combat"), "zone": u.get("zone"), "cell": u.get("cell"),
                            "bench_slot": u.get("bench_slot"), "star": u.get("star"), "covered": u.get("covered"),
                            "items": [it.get("name") for it in u.get("items") or []],
                            "prediction": u.get("prediction"), "url": f"/api/labels/crop/{u['crop_id']}",
                            "session": sid})
        return out

    def session_embeddings(sid: str) -> tuple[dict[str, int], np.ndarray, bool] | None:
        """``(crop id -> row, embeddings, current)``; ``current`` is false if they come from another model."""
        p = session_dir(sid) / "units" / "embeddings.npz"
        if not p.exists():
            return None

        def load() -> tuple[dict[str, int], np.ndarray, str]:
            z = np.load(p, allow_pickle=False)
            return {c: i for i, c in enumerate(z["ids"].tolist())}, z["emb"], str(z["embedder"])

        pos, E, name = memo(f"emb:{sid}", [p], load)
        return pos, E, name == embedder_name(cfg)

    @app.get("/api/labels/sessions")
    def label_sessions() -> list[dict[str, Any]]:
        labels = store.all()
        out = []
        if cfg.sessions_dir.exists():
            for d in sorted(cfg.sessions_dir.iterdir(), reverse=True):
                doc = _read(d / "views" / "units.json") if d.is_dir() and valid_session_id(d.name) else None
                if doc is None:
                    continue
                n = sum(len(v.get("units") or []) for v in doc["views"])
                out.append({"id": d.name, "units": n, "labelled": sum(c.startswith(d.name + "_v") for c in labels),
                            "embedder": doc.get("embedder"), "labels_at_run": doc.get("labels"),
                            "stale": doc.get("embedder") != embedder_name(cfg)})
        return out

    def labelled_embeddings(pos: dict[str, int], E: np.ndarray, labels: dict[str, Any],
                            current: bool = True) -> np.ndarray:
        """Embeddings of every labelled crop: this session's from its own file, the others' from the label
        cache (only what's cached; never runs the embedder inside a request). With embeddings from an
        older model (``current`` false) only this session's, since the cache is in the current model's space."""
        rows = [E[pos[c]] for c in labels if c in pos]
        cache = store.dir / f"emb_{embedder_name(cfg)}.npz"
        if current and cache.exists():
            z = np.load(cache, allow_pickle=False)
            rows += [e for c, e in zip(z["ids"].tolist(), z["emb"]) if c in labels and c not in pos
                     and e.shape == E.shape[1:]]
        return np.stack(rows) if rows else np.zeros((0, E.shape[1]), E.dtype)

    @app.get("/api/labels/queue")
    def label_queue(session: str | None = None, limit: int = 24) -> dict[str, Any]:
        """Unlabelled crops, most useful first (:func:`rank_queue`), label counts over all sessions.
        Without ``session``: the crops of all sessions (the Queue tab)."""
        if not session:
            return queue_all(max(1, min(limit, 200)))
        units = flat_units(session)
        labels = store.all()
        todo = [u for u in units if u["crop_id"] not in labels]
        emb = session_embeddings(session)
        X = L = None
        if emb is not None and todo:
            pos, E, current = emb
            todo = [u for u in todo if u["crop_id"] in pos]
            X = E[[pos[u["crop_id"]] for u in todo]] if todo else None
            L = labelled_embeddings(pos, E, labels, current)
        items = rank_queue(todo, label_counts(labels), X, L, max(1, min(limit, 200)))
        run_with = units_doc(session).get("embedder")
        return {"session": session, "total": len(units), "labelled": sum(u["crop_id"] in labels for u in units),
                "embedder": embedder_name(cfg), "guesses_from": run_with, "stale": run_with != embedder_name(cfg),
                "items": items}

    def current_space() -> tuple[list[str], np.ndarray | None, dict[str, list[dict[str, Any]]]]:
        """Crop ids and embeddings of every session analysed with the current model, plus each session's
        crops (``flat_units``), for comparisons across sessions."""
        ids: list[str] = []
        mats = []
        units: dict[str, list[dict[str, Any]]] = {}
        for sid in unit_sessions():
            units[sid] = flat_units(sid)
            emb = session_embeddings(sid)
            if emb is not None and emb[2]:
                pos, E, _ = emb
                ids += list(pos)
                mats.append(E)
        return ids, (np.concatenate(mats) if mats else None), units

    def queue_all(limit: int) -> dict[str, Any]:
        ids, E, units = current_space()
        labels = store.all()
        allu = [u for us in units.values() for u in us]
        todo = [u for u in allu if u["crop_id"] not in labels]
        X = L = None
        stale = [sid for sid in units if (session_embeddings(sid) or (None, None, False))[2] is False]
        if E is not None and todo:
            pos = {c: i for i, c in enumerate(ids)}
            X = np.stack([E[pos[u["crop_id"]]] if u["crop_id"] in pos else np.zeros(E.shape[1], E.dtype)
                          for u in todo])
            L = labelled_embeddings(pos, E, labels, True)
        items = rank_queue(todo, label_counts(labels), X, L, limit)
        return {"session": None, "sessions": len(units), "total": len(allu), "labelled": len(allu) - len(todo),
                "embedder": embedder_name(cfg), "stale": bool(stale), "stale_sessions": stale,
                "guesses_from": None, "items": items}

    @app.get("/api/labels/crop/{cid}")
    def label_crop(cid: str) -> FileResponse:
        sid, _, _ = parse_crop(cid)
        for p in (cfg.sessions_dir / sid / "units" / "crops" / f"{cid}.jpg", store.crops / f"{cid}.jpg"):
            if p.is_file():
                return FileResponse(p, media_type="image/jpeg")
        raise HTTPException(status_code=404, detail="crop not found")

    @app.get("/api/labels/catalog")
    def label_catalog(session: str | None = None) -> dict[str, Any]:
        """Champions to label with: one session's catalog, or (no ``session``) all sessions' merged, with the
        number of unlabelled crops the model guesses as each (``todo``)."""
        sids = [session_dir(session).name] if session else unit_sessions()
        labels = store.all()
        counts = label_counts(labels)
        idx = MT.load(cfg)
        names = MT.Names(idx)
        todo: dict[str, int] = {}
        for sid in sids:
            if not (cfg.sessions_dir / sid / "views" / "units.json").exists():
                continue
            for u in flat_units(sid):
                if u["crop_id"] not in labels:
                    g = guess(u.get("prediction")) or ""
                    todo[g] = todo.get(g, 0) + 1
        champs: list[dict[str, Any]] = []
        by_name: dict[str, dict[str, Any]] = {}
        # MetaTFT's unit list is the vocabulary (shop units, then summons); shop cards from your footage
        # are preferred as pictures, MetaTFT's icons fill the rest
        for e in (idx or {}).get("units", []) + (idx or {}).get("extras", []):
            by_name[e["name"]] = {"name": e["name"], "cost": e.get("cost") or None, "traits": e.get("traits") or [],
                                  "icon": f"/api/labels/mticon/{Path(e['icon']).name}" if e.get("icon") else None,
                                  "labelled": counts.get(e["name"], 0), "todo": todo.get(e["name"], 0),
                                  "unit_id": e.get("unit_id"), "shop": e.get("shop", False),
                                  "locked": e.get("locked"), "source": "metatft"}
            champs.append(by_name[e["name"]])
        for sid in sids:
            d = cfg.sessions_dir / sid
            for c in (_read(d / "views" / "catalog.json") or {}).get("champions") or []:
                has_icon = (d / "units" / "icons" / f"{icon_name(c['name'])}.jpg").exists()
                icon = f"/api/labels/icon/{sid}/{icon_name(c['name'])}" if has_icon else None
                canon = names.canonical(c["name"], c.get("traits")) if names else None
                if canon in by_name or c["name"] in by_name:
                    e = by_name[canon if canon in by_name else c["name"]]
                    if icon and not e.get("shop_card"):
                        e["icon"], e["shop_card"] = icon, True
                    continue
                if names:
                    continue                        # an OCR spelling MetaTFT doesn't know: not a label to offer
                by_name[c["name"]] = {"name": c["name"], "cost": c.get("cost"), "traits": c.get("traits") or [],
                                      "icon": icon, "labelled": counts.get(c["name"], 0), "todo": todo.get(c["name"], 0),
                                      "source": "footage"}
                champs.append(by_name[c["name"]])
        for name, n in sorted(counts.items()):
            if name not in by_name and name not in (NOT_UNIT, NOT_VISIBLE):
                champs.append({"name": name, "cost": None, "traits": [], "icon": None, "labelled": n,
                               "todo": todo.get(name, 0), "source": "label",
                               "suggest": names.canonical(name) if names else None})
        champs.sort(key=lambda c: (c["cost"] or 9, c["name"]))
        from .store.export import load_index

        from .analysis.item_refs import ItemRefs

        items = sorted({str(e["name"]) for e in (load_index(cfg) or {}).get("items") or [] if e.get("name")}
                       | {c["name"] for c in ItemRefs(cfg).custom().values()})
        return {"champions": champs, "items": items, "not_unit": NOT_UNIT, "not_unit_labelled": counts.get(NOT_UNIT, 0),
                "not_visible": NOT_VISIBLE, "not_visible_labelled": counts.get(NOT_VISIBLE, 0),
                "unlabelled": sum(todo.values()), "sessions": len(sids),
                "metatft": None if idx is None else {k: idx.get(k) for k in ("set", "variant", "release", "built")}}

    @app.get("/api/labels/mticon/{name}")
    def label_mticon(name: str) -> FileResponse:
        if not re.fullmatch(r"[a-z0-9_]{1,80}\.png", name):
            raise HTTPException(status_code=400, detail="invalid icon name")
        p = MT.root(cfg) / "icons" / name
        if not p.is_file():
            raise HTTPException(status_code=404, detail="no icon")
        return FileResponse(p, media_type="image/png")

    def canon_label(label: str) -> str:
        """New labels use MetaTFT's spelling when the index knows the name (no new typo labels)."""
        if label in (NOT_UNIT, NOT_VISIBLE):
            return label
        names = MT.Names(MT.load(cfg))
        return (names.canonical(label) or label) if names else label

    @app.post("/api/labels/candidates")
    def label_candidates(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        """A bulk of unlabelled crops from all sessions, most likely ``label`` first (:func:`rank_candidates`).
        ``exclude``: crops already shown for this label and not ticked (so the next bulk shows new ones)."""
        label = body.get("label")
        exclude = body.get("exclude") or []
        if not isinstance(label, str) or not LABEL_RE.match(label) or not isinstance(exclude, list):
            raise HTTPException(status_code=400, detail="label (string) and exclude (list) required")
        try:
            limit = max(1, min(int(body.get("limit") or 40), BULK_MAX))
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="limit must be a number") from None
        skip = {str(c) for c in exclude[:20000]}
        labels = store.all()
        protos: list[np.ndarray] = []
        have: set[str] = set()
        pool: list[tuple[dict[str, Any], np.ndarray | None]] = []
        stale = []
        for sid in unit_sessions():
            emb = session_embeddings(sid)
            pos, E, current = emb if emb is not None else ({}, None, False)
            if not current:
                stale.append(sid)
            for u in flat_units(sid):
                c = u["crop_id"]
                e = E[pos[c]] if current and c in pos else None
                if c in labels:
                    if labels[c]["label"] == label and e is not None:
                        protos.append(e)
                        have.add(c)
                elif c not in skip:
                    pool.append((u, e))
        cache = store.dir / f"emb_{embedder_name(cfg)}.npz"
        if cache.exists():                     # labelled crops whose session is gone or on an older model
            z = np.load(cache, allow_pickle=False)
            for c, e in zip(z["ids"].tolist(), z["emb"]):
                if c not in have and labels.get(c, {}).get("label") == label and \
                        (not protos or e.shape == protos[0].shape):
                    protos.append(e)
        P = np.stack(protos) if protos else None
        dim = next((e.shape[0] for _, e in pool if e is not None), None)
        if P is not None and dim is not None and dim != P.shape[1]:
            P = None
        items = rank_candidates(pool, label, P, limit)
        examples = [c for c, r in labels.items() if r.get("label") == label][-8:]
        return {"label": label, "items": items, "example_urls": [f"/api/labels/crop/{c}" for c in examples], "unlabelled": len(pool), "examples": 0 if P is None else len(P),
                "stale_sessions": stale, "embedder": embedder_name(cfg)}

    _reclass: dict[str, Any] = {"state": "idle"}

    @app.post("/api/labels/reclassify")
    def label_reclassify() -> dict[str, Any]:
        """Re-run owner, units, augments, build and export for every session with units, one after another (background)."""
        import threading
        import time as _time

        pipeline = getattr(app.state, "pipeline", None)
        if pipeline is None:
            raise HTTPException(status_code=503, detail="no analysis pipeline")
        manager = getattr(app.state, "manager", None)
        if manager is not None and manager.recording:
            raise HTTPException(status_code=409, detail="recording in progress: re-classify after Stop")
        if _reclass.get("state") == "running":
            return dict(_reclass)
        sids = unit_sessions()
        _reclass.update(state="running", sessions=sids, done=[], error=None)

        def run() -> None:
            try:
                for sid in sids:
                    while pipeline.running():
                        _time.sleep(1.0)
                    pipeline.start(cfg.sessions_dir / sid, ("owner", "units", "augments", "build", "export"), force=True)
                    _time.sleep(0.5)
                    while pipeline.running():
                        _time.sleep(1.0)
                    _reclass["done"].append(sid)
                _reclass["state"] = "done"
            except Exception as e:                    # refused (game running, recording) or failed
                _reclass.update(state="error", error=str(e))

        threading.Thread(target=run, name="reclassify-all", daemon=True).start()
        return dict(_reclass)

    @app.get("/api/labels/reclassify")
    def label_reclassify_status() -> dict[str, Any]:
        return dict(_reclass)

    @app.get("/api/labels/icon/{sid}/{name}")
    def label_icon(sid: str, name: str) -> FileResponse:
        if name != icon_name(name):
            raise HTTPException(status_code=400, detail="invalid name")
        p = session_dir(sid) / "units" / "icons" / f"{name}.jpg"
        if not p.is_file():
            raise HTTPException(status_code=404, detail="no icon")
        return FileResponse(p, media_type="image/jpeg")

    def _set(cid: str, label: str | None, star: Any = None) -> dict[str, Any]:
        sid, vi, ui = parse_crop(cid)
        if label is not None and not LABEL_RE.match(label):
            raise HTTPException(status_code=400, detail="invalid label")
        if star is not None and star not in (1, 2, 3):
            raise HTTPException(status_code=400, detail="star must be 1, 2 or 3")
        crop = cv2.imread(str(cfg.sessions_dir / sid / "units" / "crops" / f"{cid}.jpg")) if label else None
        if label is not None and crop is None and store.image(cid) is None:
            raise HTTPException(status_code=404, detail="crop not found")
        pred = next((u for u in flat_units(sid) if u["crop_id"] == cid), None) if label else None
        extra = {"session": sid, "view_idx": vi, "unit_idx": None if is_manual(cid) else ui}
        if is_manual(cid):
            old = store.all().get(cid) or {}
            extra.update({k: old[k] for k in ("manual", "pos", "box", "foot", "stage", "star") if k in old})
        if pred is not None:
            extra.update(star=star if star is not None else pred.get("star"), star_detected=pred.get("star"),
                         stage=pred.get("stage"), predicted=(pred.get("prediction") or {}).get("champion"))
        return store.set(cid, label, crop, **extra)

    @app.post("/api/labels")
    def label_set(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        cid, label = str(body.get("crop_id", "")), body.get("label")
        if not isinstance(label, str):
            raise HTTPException(status_code=400, detail="label must be a string")
        label = canon_label(label)
        rec = _set(cid, label, body.get("star"))
        similar: list[dict[str, Any]] = []
        sid = parse_crop(cid)[0]
        emb = session_embeddings(sid)
        tick = TICK_AT["base"]
        if body.get("similar_scope") == "all" and emb is not None and emb[2] and cid in emb[0]:
            # the Queue tab: similar crops from every session on the current model
            ids, E, units_by = current_space()
            tick = tick_at(embedder_name(cfg))
            if E is not None:
                labels = store.all()
                units = {u["crop_id"]: u for us in units_by.values() for u in us}
                sims = E @ emb[1][emb[0][cid]]
                for i in np.argsort(-sims)[:300]:
                    c = ids[i]
                    if c == cid or c in labels or c not in units:
                        continue
                    similar.append({**units[c], "similarity": round(float(sims[i]), 3)})
                    if len(similar) >= 36:
                        break
        elif emb is not None and cid in emb[0]:
            pos, E, _ = emb          # same-session similarity: fine with an older model's embeddings too
            tick = tick_at(str(np.load(session_dir(sid) / "units" / "embeddings.npz")["embedder"]))
            labels = store.all()
            units = {u["crop_id"]: u for u in flat_units(sid)}
            sims = E @ E[pos[cid]]
            ids = list(pos)
            for i in np.argsort(-sims)[1:200]:
                c = ids[i]
                if c in labels or c not in units:
                    continue
                similar.append({**units[c], "similarity": round(float(sims[i]), 3)})
                if len(similar) >= 24:
                    break
        return {"label": rec, "similar": similar, "tick_at": tick}

    @app.post("/api/labels/bulk")
    def label_bulk(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        ids, label = body.get("crop_ids"), body.get("label")
        if not isinstance(ids, list) or not isinstance(label, str) or len(ids) > 200:
            raise HTTPException(status_code=400, detail="crop_ids (max 200) and label required")
        label = canon_label(label)
        return {"labelled": [_set(str(c), label)["crop_id"] for c in ids]}

    @app.post("/api/labels/dataset")
    def labels_dataset(body: dict[str, Any] = Body(default={})) -> dict[str, Any]:
        """Export the views with unit and item boxes for whole-image training (:mod:`.analysis.dataset`)."""
        from .analysis.dataset import export_dataset

        return export_dataset(cfg, checked_only=bool(body.get("checked_only")),
                              include_combat=bool(body.get("include_combat")))

    @app.get("/api/labels/labelled")
    def labels_of(label: str, limit: int = 500) -> dict[str, Any]:
        """Every crop labelled ``label`` (newest first), to find and remove wrong labels."""
        recs = [r for r in store.all().values() if r["label"] == label]
        recs.sort(key=lambda r: r.get("t") or "", reverse=True)
        return {"label": label, "total": len(recs), "items": [
            {"crop_id": r["crop_id"], "url": f"/api/labels/crop/{r['crop_id']}", "session": r.get("session"),
             "view_idx": r.get("view_idx"), "star": r.get("star"), "t": r.get("t"),
             "source": "placed by hand" if r.get("manual") else "accepted guess" if r.get("accepted_guess")
             else "auto-accepted (sure guess)" if r.get("auto")
             else "moved" if r.get("moved_from") else "labelled"} for r in recs[:max(1, min(limit, 5000))]]}

    @app.post("/api/labels/remove")
    def labels_remove(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        """Remove the labels of several crops (``{"crop_ids": [...]}``, max 500). The label file is append-only,
        so this is recorded, not erased; the crops go back to unlabelled."""
        ids = body.get("crop_ids")
        if not isinstance(ids, list) or len(ids) > 500:
            raise HTTPException(status_code=400, detail="crop_ids (max 500) required")
        labels = store.all()
        done = []
        for c in map(str, ids):
            parse_crop(c)
            if c in labels:
                store.set(c, None, reason="removed by you")
                done.append(c)
        return {"removed": done}

    _rebuild: dict[str, Any] = {"pending": set(), "thread": None}

    def rebuild_later(sids: set[str]) -> None:
        """Re-run build + export of sessions whose units changed by hand (in the background, one at a time)."""
        import threading
        import time as _time

        pipeline = getattr(app.state, "pipeline", None)
        if pipeline is None:
            return
        _rebuild["pending"] |= sids
        if _rebuild["thread"] is not None and _rebuild["thread"].is_alive():
            return

        def run() -> None:
            while _rebuild["pending"]:
                sid = _rebuild["pending"].pop()
                while pipeline.running():
                    _time.sleep(1.0)
                try:
                    pipeline.start(cfg.sessions_dir / sid, ("build", "export"))
                    pipeline.wait()
                except Exception as e:                   # refused (recording) or failed: the next Analyse does it
                    log.warning("rebuild of %s after removing detections not done: %s", sid, e)

        _rebuild["thread"] = threading.Thread(target=run, name="rebuild-after-remove", daemon=True)
        _rebuild["thread"].start()

    @app.post("/api/detections/remove")
    def detections_remove(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        """Remove false detections for good (``{"crop_ids": [...]}``, max 500): out of ``units.json`` now, out of
        every later units run (:mod:`.analysis.removed`), their label and view-check entry dropped, the game's
        export rebuilt. Units you placed by hand are removed on the view check instead."""
        from .analysis import removed as R

        ids = body.get("crop_ids")
        if not isinstance(ids, list) or not ids or len(ids) > 500:
            raise HTTPException(status_code=400, detail="crop_ids (1-500) required")
        by_sid: dict[str, list[tuple[int, int, str]]] = {}
        for c in map(str, ids):
            sid, vi, ui = parse_crop(c)
            if is_manual(c):
                raise HTTPException(status_code=400, detail="a unit you placed: remove it on the view check")
            by_sid.setdefault(sid, []).append((vi, ui, c))
        labels = store.all()
        done: list[str] = []
        for sid, todo in by_sid.items():
            d = session_dir(sid)
            doc = units_doc(sid)
            views = {v["view_idx"]: v for v in doc["views"]}
            gt = _read(gt_path(sid))
            for vi, ui, c in todo:
                v = views.get(vi)
                u = next((u for u in (v or {}).get("units") or [] if u["idx"] == ui), None)
                if u is None:                            # detection already gone (e.g. an older detector's)
                    if c in labels:
                        store.set(c, None, reason="detection removed")
                        done.append(c)
                    continue
                R.add(d, vi, u)
                v["units"] = [x for x in v["units"] if x["idx"] != ui]
                if c in labels:
                    store.set(c, None, reason="detection removed")
                (d / "units" / "crops" / f"{c}.jpg").unlink(missing_ok=True)
                if gt and str(vi) in gt["views"]:
                    (gt["views"][str(vi)].get("units") or {}).pop(str(ui), None)
                done.append(c)
            atomic_write_json(d / "views" / "units.json", doc)
            if gt:
                atomic_write_json(gt_path(sid), gt)
        rebuild_later({c.split("_v")[0] for c in done})
        return {"removed": done}

    @app.post("/api/detections/restore")
    def detections_restore(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        """Undo removals (``{"crop_ids": [...]}``): the detections come back on the next units run (Re-classify)."""
        from .analysis import removed as R

        ids = body.get("crop_ids")
        if not isinstance(ids, list) or not ids or len(ids) > 500:
            raise HTTPException(status_code=400, detail="crop_ids (1-500) required")
        done: list[str] = []
        for sid in {parse_crop(str(c))[0] for c in ids}:
            done += R.restore(session_dir(sid), {str(c) for c in ids})
        return {"restored": done, "note": "they come back when the units stage runs again (Re-classify)"}

    @app.delete("/api/labels/{cid}")
    def label_delete(cid: str) -> dict[str, Any]:
        parse_crop(cid)
        store.set(cid, None)
        return {"removed": cid}

    @app.get("/api/labels/stats")
    def label_stats() -> dict[str, Any]:
        labels = store.all()
        per: dict[str, int] = {}
        for r in labels.values():
            per[r["label"]] = per.get(r["label"], 0) + 1
        return {"total": len(labels), "not_unit": per.pop(NOT_UNIT, 0), "not_visible": per.pop(NOT_VISIBLE, 0),
                "champions": len(per), "per_label": per, "auto": sum(bool(r.get("auto")) for r in labels.values())}

    # -- view overlay + view check ---------------------------------------------------
    @app.get("/api/sessions/{sid}/units/overlay/{vi}")
    def units_overlay(sid: str, vi: int) -> Response:
        d = session_dir(sid)
        v = next((v for v in units_doc(sid)["views"] if v["view_idx"] == vi), None)
        img = cv2.imread(str(d / "views" / f"view_{vi:04d}.png"))
        if v is None or img is None:
            raise HTTPException(status_code=404, detail="view not found")
        for u in v.get("units") or []:
            if u.get("bar"):
                x, y, w, h = u["bar"]
                cv2.rectangle(img, (x - 3, y - 3), (x + w + 3, y + h + 3), (255, 255, 255), 2)
            else:                     # slot-anchored (bar hidden under the stage strip): outline the crop instead
                x, y, w, h = u["crop"]
                cv2.rectangle(img, (x, y), (x + w, y + h), (255, 200, 0), 2)
                y = y + 30
            for it in u.get("items") or []:
                bx, by, bw, bh = it["box"]
                cv2.rectangle(img, (bx, by), (bx + bw, by + bh), (255, 160, 0), 2)
            fx, fy = (int(c) for c in u["foot"])
            cv2.circle(img, (fx, fy), 9, (0, 255, 0), -1)
            tag = f"{u['idx']}"
            for col, th in (((0, 0, 0), 7), ((0, 255, 255), 2)):
                cv2.putText(img, tag, (x - 30, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 1.1, col, th)
        ok, buf = cv2.imencode(".jpg", cv2.resize(img, None, fx=0.5, fy=0.5), [cv2.IMWRITE_JPEG_QUALITY, 85])
        return Response(buf.tobytes(), media_type="image/jpeg")

    def gt_path(sid: str) -> Path:
        return session_dir(sid) / "ground_truth" / "units.json"

    @app.get("/api/sessions/{sid}/units/check")
    def units_check(sid: str) -> dict[str, Any]:
        """Views to check (not combat, with units), checked ones first marked, plus what's saved."""
        gt = _read(gt_path(sid)) or {"views": {}}
        hud = {e["view_idx"]: e for e in (_read(session_dir(sid) / "views" / "hud.json") or {}).get("views") or []}
        labels = store.all()
        views = []
        for v in units_doc(sid)["views"]:
            if v.get("combat") is not False:
                continue
            views.append({"view_idx": v["view_idx"], "owner": v.get("owner"),
                          "stage": (hud.get(v["view_idx"]) or {}).get("stage"),
                          "overlay": f"/api/sessions/{sid}/units/overlay/{v['view_idx']}",
                          "units": [{"idx": u["idx"], "champion": u.get("champion"), "star": u.get("star"),
                                     "zone": u.get("zone"), "cell": u.get("cell"), "bench_slot": u.get("bench_slot"),
                                     "items": [it.get("name") or "?" for it in u.get("items") or []],
                                     "crop": f"/api/labels/crop/{u['crop_id']}" if u.get("crop_id") else None,
                                     "crop_id": u.get("crop_id"), "anchor": u.get("anchor") or "bar",
                                     "label": (labels.get(u.get("crop_id") or "") or {}).get("label"),
                                     "label_star": (labels.get(u.get("crop_id") or "") or {}).get("star"),
                                     "bar": u.get("bar"), "item_boxes": [it.get("box") for it in u.get("items") or []]}
                                    for u in v["units"]],
                          "checked": gt["views"].get(str(v["view_idx"]))})
            for a in (views[-1]["checked"] or {}).get("added") or []:   # units you placed by hand
                a["crop"] = f"/api/labels/crop/{a['crop_id']}" if a.get("crop_id") else None
                a["label"] = (labels.get(a.get("crop_id") or "") or {}).get("label")
        return {"session": sid, "checked": len(gt["views"]), "views": views}

    def _save_item_examples(sid: str, vi: int, checks: dict[str, Any]) -> None:
        """Every corrected item slot becomes an example; a name not in Data Dragon becomes a custom item."""
        from .analysis.item_refs import NO_ITEM, ItemRefs
        from .analysis.units import UnitParams
        from .store.export import load_index

        todo = {k: c["true_items"] for k, c in checks.items() if c.get("true_items")}
        if not todo:
            return
        v = next((v for v in units_doc(sid)["views"] if v["view_idx"] == vi), None)
        img = cv2.imread(str(session_dir(sid) / "views" / f"view_{vi:04d}.png"))
        if v is None or img is None:
            return
        from .analysis.units import snap_item_box

        refs = ItemRefs(cfg)
        dd = {str(e["name"]).lower(): e["id"] for e in (load_index(cfg) or {}).get("items") or [] if e.get("name")}
        p, s = UnitParams(), img.shape[0] / 1440.0
        for k, names in todo.items():
            u = next((u for u in v["units"] if u["idx"] == int(k)), None)
            points = checks[k].get("item_points") or []
            if u is None or (not u.get("bar") and not any(points)):
                continue                       # a slot-anchored unit: only items you clicked on the picture
            for slot, name in enumerate(names[:3]):
                source = f"{sid}/{vi}/{k}/{slot + 1}"
                if name in (NO_ITEM, "?") or not name.strip():
                    refs.remove_example(source)
                    continue
                items = u.get("items") or []
                if not u.get("bar"):
                    if slot >= len(points) or points[slot] is None:
                        continue
                    item_id, shown = refs.resolve(name, dd)
                    (x, y, w, h), _ = snap_item_box(img, tuple(points[slot]), p, item_template(item_id, refs))
                    refs.add_example(item_id, shown, img[y:y + h, x:x + w], source)
                    continue
                if slot < len(items):
                    x, y, w, h = items[slot]["box"]
                else:                          # a slot the detector missed: where it would be under the bar
                    w = h = int(round(p.item_size * s))
                    x = int(round(u["bar"][0] + (p.item_x0 + slot * p.item_pitch) * s))
                    y = int(round(u["bar"][1] + p.item_y0 * s))
                item_id, shown = refs.resolve(name, dd)
                refs.add_example(item_id, shown, img[y:y + h, x:x + w], source)

    @app.get("/api/items")
    def items_overview() -> dict[str, Any]:
        """Data Dragon items, your custom items (with links) and how many slot examples each has."""
        from .analysis.item_refs import ItemRefs
        from .store.export import load_index

        refs = ItemRefs(cfg)
        per: dict[str, int] = {}
        for e in refs.examples():
            per[e["id"]] = per.get(e["id"], 0) + 1
        from .static_data import metatft as MT

        idx = load_index(cfg) or {}
        mt = MT.load(cfg) or {}
        return {"ddragon_version": idx.get("version"),
                "ddragon": [{"id": e["id"], "name": e["name"]} for e in idx.get("items") or []],
                "metatft_set": mt.get("set"),
                "metatft": [{"id": e["item_id"], "name": e["name"], "kind": e.get("kind")}
                            for e in mt.get("items") or [] if e.get("kind") != "consumable"],
                "custom": [{"id": cid, **c, "examples": per.get(cid, 0)} for cid, c in sorted(refs.custom().items())],
                "examples": len(refs.examples())}

    @app.post("/api/items/custom/{cid:path}/map")
    def items_map(cid: str, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        """Link a custom item to a Data Dragon item (``{"ddragon_id": "..."}``; null unlinks)."""
        from .analysis.item_refs import ItemRefs
        from .store.export import load_index

        target = body.get("ddragon_id")
        ids = {e["id"] for e in (load_index(cfg) or {}).get("items") or []}
        if target is not None and target not in ids:
            raise HTTPException(status_code=400, detail="unknown Data Dragon item id")
        try:
            return ItemRefs(cfg).map_to(cid, target)
        except KeyError as e:
            raise HTTPException(status_code=404, detail="no such custom item") from e

    @app.get("/api/sessions/{sid}/units/geometry/{vi}")
    def units_geometry(sid: str, vi: int) -> dict[str, Any]:
        """Clickable positions of the board owner of view ``vi``, in full-resolution image pixels:
        their 4 rows of hexes (named cell_N from the owner's side) and their bench slots (bench_N)."""
        from .analysis import calibrate as cal
        from .analysis.units import cell_number

        v = next((v for v in units_doc(sid)["views"] if v["view_idx"] == vi), None)
        prof = cal.active_profile(cfg)
        if v is None or prof is None or prof.board is None:
            raise HTTPException(status_code=404, detail="no view or no calibrated grid")
        scouted = v.get("owner") not in (None, "self")
        cells = []
        for c in cal.cell_polygons(prof.board):
            oc = cal.owner_cell(c["row"], c["col"], scouted)
            if oc is not None:
                cells.append({"name": cell_number(*oc), "points": c["points"]})
        bench = prof.bench_far if scouted else prof.bench
        slots = [{"name": f"bench_{s['slot']}", "x": round(s["x"], 1), "y": round(s["y"], 1)}
                 for s in (cal.bench_slots(bench) if bench else [])]
        from .analysis.units import UnitParams

        p, s = UnitParams.from_profile(prof), prof.resolution[1] / 1440.0
        # item slots under a bar: slot k (0-2) spans x = bar_x + (x0 + k * pitch) * s ... + size * s
        items = {"x0": p.item_x0 * s, "y0": p.item_y0 * s, "pitch": p.item_pitch * s, "size": p.item_size * s}
        return {"resolution": prof.resolution, "scouted": scouted, "cells": cells, "bench": slots, "item": items}

    def position_center(prof: Any, pos: str, scouted: bool) -> tuple[str, tuple[float, float]]:
        """``("cell" | "bench", image point)`` of an owner position name (cell_N / bench_N)."""
        from .analysis import calibrate as cal

        kind, n = pos.split("_")
        if kind == "bench":
            bench = prof.bench_far if scouted else prof.bench
            sl = next((b for b in (cal.bench_slots(bench) if bench else []) if b["slot"] == int(n)), None)
            if sl is None:
                raise HTTPException(status_code=400, detail=f"no bench slot {n} in the calibration")
            return "bench", (sl["x"], sl["y"])
        row, col = divmod(int(n) - 1, 7)
        sr, sc = (cal.ROWS_PER_HALF * 2 - 1 - row, cal.COLS - 1 - col) if scouted else (row, col)
        c = next(c for c in cal.cell_centers(prof.board) if c["row"] == sr and c["col"] == sc)
        return "cell", (c["x"], c["y"])

    def item_template(item_id: str, refs: Any) -> np.ndarray | None:
        """The icon art to snap a clicked item to: its MetaTFT render (current set), its Data Dragon icon, else one
        of your examples of it."""
        from .analysis.items import _rgba, render
        from .static_data import metatft as MT
        from .store.export import load_index

        for e in (MT.load(cfg) or {}).get("items") or []:
            if e.get("item_id") == item_id and e.get("icon"):
                art = _rgba(MT.root(cfg) / e["icon"])
                fr = _rgba(MT.root(cfg) / e["frame_icon"]) if e.get("frame_icon") else None
                if art is not None:
                    return render(art, fr)[8:-8, 8:-8]        # the art inside the frame, like the DD icon

        for e in (load_index(cfg) or {}).get("items") or []:
            if e.get("id") == item_id and e.get("icon"):
                im = cv2.imread(str(cfg.cache_dir / "ddragon" / str(e["icon"])))
                if im is not None:
                    return im
        for rid, _, im in refs.references(load_index(cfg)):
            if rid == item_id and im.shape[0] > 6:
                return im[2:-2, 2:-2]
        return None

    def _save_added(sid: str, vi: int, added: list[dict[str, Any]], before: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Units you placed by hand: crop (like a detection standing on that hex), champion label, item boxes
        snapped to their icons and kept as item examples. Units removed since the last save lose their label."""
        from .analysis import calibrate as cal
        from .analysis import units as U
        from .analysis.item_refs import ItemRefs
        from .store.export import load_index

        v = next((v for v in units_doc(sid)["views"] if v["view_idx"] == vi), None)
        img = cv2.imread(str(session_dir(sid) / "views" / f"view_{vi:04d}.png"))
        prof = cal.active_profile(cfg)
        if v is None or img is None or prof is None or prof.board is None:
            raise HTTPException(status_code=404, detail="view, picture or calibrated grid missing")
        scouted = v.get("owner") not in (None, "self")
        p = U.UnitParams.from_profile(prof)
        refs = ItemRefs(cfg)
        dd = {str(e["name"]).lower(): e["id"] for e in (load_index(cfg) or {}).get("items") or [] if e.get("name")}
        stage = ((next((e for e in (_read(session_dir(sid) / "views" / "hud.json") or {}).get("views") or []
                        if e["view_idx"] == vi), None)) or {}).get("stage")
        used = {int(a["n"]) for a in added if isinstance(a.get("n"), int)}
        nxt = max([0, *used, *(int(b.get("n", 0)) for b in before)]) + 1
        out = []
        for a in added:
            n = a.get("n") if isinstance(a.get("n"), int) and 1 <= a["n"] <= 99 else None
            if n is None:
                n, nxt = nxt, nxt + 1
            kind, center = position_center(prof, a["pos"], scouted)
            foot = U.placed_foot(img, center, kind, scouted)
            box = U.point_crop_box(img, foot, p, scouted, len(a.get("items") or []))
            items = []
            for slot, it in enumerate(a.get("items") or []):
                item_id, shown = refs.resolve(it["name"], dd)
                ibox, score = U.snap_item_box(img, (it["x"], it["y"]), p, item_template(item_id, refs))
                items.append({"name": shown, "id": item_id, "box": ibox, "snap": score})
                bx, by, bw, bh = ibox
                refs.add_example(item_id, shown, img[by:by + bh, bx:bx + bw], f"{sid}/{vi}/m{n}/{slot + 1}")
            for slot in range(len(items), 3):
                refs.remove_example(f"{sid}/{vi}/m{n}/{slot + 1}")
            cid = manual_crop_id(sid, vi, n)
            x, y, w, h = box
            crop = img[y:y + h, x:x + w].copy()
            for bx, by, bw, bh in (i["box"] for i in items):     # items greyed out, as in detected crops
                crop[max(0, by - y):max(0, by - y + bh), max(0, bx - x):max(0, bx - x + bw)] = 128
            champ = canon_label(a["champion"]) if a.get("champion") else None
            if champ:
                store.set(cid, champ, crop, session=sid, view_idx=vi, unit_idx=None, manual=True, pos=a["pos"],
                          star=a.get("star"), stage=stage, box=box, foot=[round(foot[0], 1), round(foot[1], 1)])
            elif cid in store.all():
                store.set(cid, None, reason="champion cleared on the view check")
            out.append({"n": n, "pos": a["pos"], "champion": champ, "star": a.get("star"), "crop_id": cid if champ else None,
                        "box": box, "foot": [round(foot[0], 1), round(foot[1], 1)], "items": items})
        keep = {o["n"] for o in out}
        labels = store.all()
        for b in before:                         # removed since the last save
            if int(b.get("n", 0)) in keep:
                continue
            cid = manual_crop_id(sid, vi, int(b["n"]))
            if cid in labels:
                store.set(cid, None, reason="removed on the view check")
            for slot in range(3):
                refs.remove_example(f"{sid}/{vi}/m{b['n']}/{slot + 1}")
        return out

    @app.put("/api/sessions/{sid}/units/check/{vi}")
    def units_check_put(sid: str, vi: int, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        missed = body.get("missed", 0)
        units = body.get("units", {})
        if not isinstance(missed, int) or missed < 0 or not isinstance(units, dict):
            raise HTTPException(status_code=400, detail="missed (int >= 0) and units ({idx: {...}}) required")
        clean = {str(int(k)): {f: bool(v.get(f)) for f in ("cell_ok", "items_ok", "star_ok", "not_unit") if f in v}
                 for k, v in units.items() if isinstance(v, dict)}
        for k, v in units.items():              # the unit's true position, clicked on the picture
            pos = v.get("true_pos") if isinstance(v, dict) else None
            if pos is not None:
                if not isinstance(pos, str) or not POS_RE.match(pos):
                    raise HTTPException(status_code=400, detail="true_pos must be cell_N or bench_N")
                clean[str(int(k))]["true_pos"] = pos
            its = v.get("true_items") if isinstance(v, dict) else None
            if its is not None:                 # what the 3 item slots really hold ("no item" = empty)
                if not isinstance(its, list) or len(its) > 3 or not all(isinstance(x, str) and 0 < len(x) <= 40 for x in its):
                    raise HTTPException(status_code=400, detail="true_items: up to 3 names (or 'no item')")
                clean[str(int(k))]["true_items"] = its
            pts = v.get("item_points") if isinstance(v, dict) else None
            if pts is not None:                 # where you clicked a unit's items (units without a visible bar)
                if not isinstance(pts, list) or len(pts) > 3 or not all(q is None or _point(q) for q in pts):
                    raise HTTPException(status_code=400, detail="item_points: up to 3 [x, y] (or null)")
                clean[str(int(k))]["item_points"] = pts
        try:                                    # what you checked: positions, champions, stars, items (default all)
            aspects = CK.clean_aspects(body.get("aspects"))
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        added = _clean_added(body.get("added", []))
        if "items" in aspects:
            _save_item_examples(sid, vi, clean)
        accepted = (_accept_guesses(sid, vi, clean, body.get("stars") or {})
                    if body.get("accept_guesses") and "champion" in aspects else 0)
        p = gt_path(sid)
        p.parent.mkdir(exist_ok=True)
        gt = _read(p) or {"views": {}}
        old = gt["views"].get(str(vi))
        added = _save_added(sid, vi, added, (old or {}).get("added") or [])
        _freeze_truth(sid, vi, clean, aspects)
        gt["views"][str(vi)] = CK.merge(old, {"missed": max(missed, len(added)), "units": clean, "added": added,
                                              "checked": datetime.now(timezone.utc).isoformat(timespec="seconds")},
                                        aspects)
        atomic_write_json(p, gt)
        return {"saved": vi, "checked": len(gt["views"]), "accepted_guesses": accepted, "added": len(added),
                "aspects": gt["views"][str(vi)]["aspects"]}

    def _freeze_truth(sid: str, vi: int, clean: dict[str, Any], aspects: tuple[str, ...] = CK.ASPECTS) -> None:
        """Store what you confirmed as values, not as "the detector was right": a ticked cell becomes ``true_pos``
        (the shown position), the star ``true_star`` (the label's star). A later detector change (e.g. the
        2026-11-29 foot refit) then can't silently turn a confirmed position into a different one."""
        v = next((v for v in units_doc(sid)["views"] if v["view_idx"] == vi), None)
        if v is None:
            return
        labels = store.all()
        for u in v.get("units") or []:
            c = clean.get(str(u["idx"]))
            if c is None or c.get("not_unit"):
                continue
            pred = u.get("cell") or (f"bench_{u['bench_slot']}" if u.get("zone") == "bench" and u.get("bench_slot") else None)
            if "pos" in aspects and not c.get("true_pos") and c.get("cell_ok") and pred:
                c["true_pos"] = pred
            star = (labels.get(u.get("crop_id") or "") or {}).get("star") or (u.get("star") if c.get("star_ok") else None)
            if "star" in aspects and star in (1, 2, 3):
                c["true_star"] = int(star)
            c["crop_id"] = u.get("crop_id")

    def _point(q: Any) -> bool:
        return isinstance(q, list) and len(q) == 2 and all(isinstance(c, (int, float)) and 0 <= c <= 10000 for c in q)

    def _clean_added(added: Any) -> list[dict[str, Any]]:
        """Validate the units you placed by hand: ``[{n?, pos, champion?, star?, items: [{name, x, y}]}]``."""
        if not isinstance(added, list) or len(added) > 40:
            raise HTTPException(status_code=400, detail="added: a list of up to 40 units")
        out = []
        for a in added:
            if not isinstance(a, dict) or not isinstance(a.get("pos"), str) or not POS_RE.match(a["pos"]):
                raise HTTPException(status_code=400, detail="added: every unit needs pos (cell_N or bench_N)")
            champ = a.get("champion")
            if champ is not None and (not isinstance(champ, str) or not LABEL_RE.match(champ)
                                      or champ in (NOT_UNIT, NOT_VISIBLE)):
                raise HTTPException(status_code=400, detail="added: champion must be a champion name")
            star = a.get("star")
            if star is not None and star not in (1, 2, 3):
                raise HTTPException(status_code=400, detail="added: star must be 1, 2 or 3")
            items = a.get("items") or []
            if not isinstance(items, list) or len(items) > 3 or not all(
                    isinstance(i, dict) and isinstance(i.get("name"), str) and 0 < len(i["name"].strip()) <= 40
                    and _point([i.get("x"), i.get("y")]) for i in items):
                raise HTTPException(status_code=400, detail="added: items are up to 3 {name, x, y}")
            out.append({"n": a.get("n") if isinstance(a.get("n"), int) else None, "pos": a["pos"],
                        "champion": champ.strip() if champ else None, "star": star,
                        "items": [{"name": i["name"].strip(), "x": float(i["x"]), "y": float(i["y"])} for i in items]})
        if len({a["pos"] for a in out}) < len(out):
            raise HTTPException(status_code=400, detail="added: two units on the same position")
        return out

    def _accept_guesses(sid: str, vi: int, checks: dict[str, Any], stars: dict[str, Any]) -> int:
        """You checked the view and left a guessed champion as it was: take it as a label (with the row's star).
        Skips units already labelled, ticked "not a unit", or without a guess."""
        v = next((v for v in units_doc(sid)["views"] if v["view_idx"] == vi), None)
        if v is None:
            return 0
        labels = store.all()
        stage = ((next((e for e in (_read(session_dir(sid) / "views" / "hud.json") or {}).get("views") or []
                        if e["view_idx"] == vi), None)) or {}).get("stage")
        n = 0
        for u in v["units"]:
            cid, champ = u.get("crop_id"), u.get("champion")
            if not cid or not champ or cid in labels or (checks.get(str(u["idx"])) or {}).get("not_unit"):
                continue
            crop = cv2.imread(str(session_dir(sid) / "units" / "crops" / f"{cid}.jpg"))
            if crop is None:
                continue
            star = stars.get(str(u["idx"]))
            star = int(star) if star in (1, 2, 3, "1", "2", "3") else u.get("star")
            store.set(cid, champ, crop, session=sid, view_idx=vi, unit_idx=u["idx"], star=star,
                      star_detected=u.get("star"), stage=stage, predicted=champ, accepted_guess=True)
            n += 1
        return n
