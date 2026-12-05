"""Augment routes: MetaTFT's augment list and tier pictures, every player's augments per game, labelling.

* ``GET  /api/augments/vocab``                      MetaTFT's augments (name, tier, rounds, tags, picture).
* ``GET  /api/augments/picture/{icon}/{tier}``      a MetaTFT picture rebuilt in a tier (silver | gold | prismatic),
                                                    only for tiers MetaTFT lists an augment with that picture in.
* ``GET  /api/augments/sessions``                   games with augments, newest first, with what's still open.
* ``GET  /api/sessions/{sid}/augments``             one game: every player's augments (slot, name, tier, crops).
* ``GET  /api/augments/crop/{crop_id}``             one icon crop.
* ``POST /api/augments/label``                      label crops (``augment_id``, or ``name`` for one MetaTFT lacks,
                                                    or ``null`` to remove); the games involved are named again and
                                                    re-exported right away.

The per-view augments are in every board snapshot of the export and of the live feed (``augments``), and every
player's augments for the whole game in ``player_augments`` of ``export/match.json``.
"""

from __future__ import annotations

import logging
import re
import threading
from typing import Any

import cv2
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse, Response

from .analysis import augments as A
from .capture.session import valid_session_id
from .config import AppConfig

log = logging.getLogger(__name__)
CROP_RE = re.compile(r"^(\d{8}-\d{6}(?:-\d+)?)_v(\d{4})_a(\d)$")
ICON_RE = re.compile(r"^[a-z0-9_.\-]{1,120}$")


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.casefold()).strip("_")[:60]


def register_augment_routes(app: FastAPI, cfg: AppConfig) -> None:
    labels = A.AugmentLabels(cfg)
    _book: dict[str, Any] = {}
    lock = threading.Lock()

    def book() -> A.Book:
        """The MetaTFT augment book, rebuilt when the index changes (``python -m hexedge_recorder metatft``)."""
        from .static_data import metatft as MT

        p = MT.index_path(cfg)
        stamp = p.stat().st_mtime_ns if p.exists() else 0
        with lock:
            if _book.get("stamp") != stamp:
                _book.update(stamp=stamp, book=A.Book(cfg))
            return _book["book"]

    def session_dir(sid: str):
        if not valid_session_id(sid):
            raise HTTPException(status_code=400, detail="invalid session id")
        d = cfg.sessions_dir / sid
        if not d.is_dir():
            raise HTTPException(status_code=404, detail="session not found")
        return d

    def sessions() -> list[str]:
        if not cfg.sessions_dir.exists():
            return []
        return [d.name for d in sorted(cfg.sessions_dir.iterdir(), reverse=True)
                if d.is_dir() and valid_session_id(d.name) and (d / "views" / "augments.json").exists()]

    @app.get("/api/augments/vocab")
    def augment_vocab() -> dict[str, Any]:
        b = book()
        return {"set": b.set, "tiers": list(A.TIERS), "augments": sorted(b.vocab(), key=lambda a: a["name"].casefold()),
                "custom": sorted({(r.get("name"), r.get("rarity")) for r in labels.all().values()
                                  if str(r.get("augment_id", "")).startswith("custom:")}, key=str)}

    @app.get("/api/augments/picture/{icon}/{tier}")
    def augment_picture(icon: str, tier: str) -> Response:
        if not ICON_RE.match(icon) or tier.capitalize() not in A.TIERS:
            raise HTTPException(status_code=400, detail="invalid picture")
        img = book().render(f"{icon}|{tier.capitalize()}")
        if img is None:
            raise HTTPException(status_code=404, detail="MetaTFT has no augment with this picture in this tier")
        ok, buf = cv2.imencode(".png", A.as_cell(img))
        return Response(buf.tobytes(), media_type="image/png", headers={"Cache-Control": "max-age=86400"})

    @app.get("/api/augments/crop/{cid}")
    def augment_crop(cid: str) -> FileResponse:
        m = CROP_RE.match(cid)
        if not m:
            raise HTTPException(status_code=400, detail="invalid crop id")
        p = cfg.sessions_dir / m.group(1) / "augments" / "crops" / f"{cid}.png"
        if not p.is_file():
            p = labels.crops / f"{cid}.png"
        if not p.is_file():
            raise HTTPException(status_code=404, detail="no crop")
        return FileResponse(p, media_type="image/png")

    def slot_view(b: A.Book, x: dict[str, Any], mine: dict[str, dict[str, Any]]) -> dict[str, Any]:
        aid = x.get("augment_id")
        icon = b.icon_of(aid) if aid in b.augments else None
        tier = (b.rarity(aid) if aid in b.augments else x.get("tier_seen")) or None
        return {**{k: x.get(k) for k in ("slot", "augment_id", "name", "tier", "tier_seen", "confidence", "source",
                                          "sim", "first_stage", "crops", "labelled")},
                "picture": f"/api/augments/picture/{icon}/{tier.lower()}" if icon and tier else None,
                "same_look": [{"augment_id": a, "name": b.name(a)} for a in x.get("same_look") or []],
                "top3": [{**t, "picture": f"/api/augments/picture/{b.icon_of(t['augment_id'])}/"
                                         f"{(t.get('rarity') or 'gold').lower()}" if t["augment_id"] in b.augments
                          else None} for t in x.get("top3") or []],
                "crop_ids": x.get("crop_ids") or [], "other_crops": x.get("other_crops") or [],
                "my_label": next((mine[c]["augment_id"] for c in x.get("crop_ids") or [] if c in mine), None)}

    @app.get("/api/sessions/{sid}/augments")
    def session_augments(sid: str) -> dict[str, Any]:
        doc = A.load(session_dir(sid))
        if doc is None:
            raise HTTPException(status_code=404, detail="no augments yet: run Analyse (stage augments)")
        b, mine = book(), labels.all()
        players = sorted((doc.get("players") or {}).items(), key=lambda kv: (kv[0] != "self", kv[0].casefold()))
        return {"session_id": sid, "set": doc.get("set"), "labels": doc.get("labels"),
                "lobby_tiers": doc.get("lobby_tiers") or {},
                "players": [{"player": p, "augments": [slot_view(b, x, mine) for x in slots]} for p, slots in players],
                "views_without_strip": sum(1 for v in doc.get("views") or [] if not v.get("strip"))}

    @app.get("/api/augments/sessions")
    def augment_sessions() -> list[dict[str, Any]]:
        out = []
        for sid in sessions():
            doc = A.load(cfg.sessions_dir / sid) or {}
            slots = [x for v in (doc.get("players") or {}).values() for x in v]
            out.append({"session_id": sid, "players": len(doc.get("players") or {}), "slots": len(slots),
                        "unknown": sum(1 for x in slots if not x.get("augment_id")),
                        "labelled": sum(1 for x in slots if x.get("labelled")),
                        "unsure": sum(1 for x in slots if x.get("augment_id") and not x.get("labelled")
                                      and (x.get("confidence") or 0) < 0.6)})
        return out

    @app.post("/api/augments/label")
    def augment_label(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        cids = [c for c in body.get("crop_ids") or [] if isinstance(c, str)]
        if not cids or not all(CROP_RE.match(c) for c in cids):
            raise HTTPException(status_code=400, detail="crop_ids: one or more augment crop ids")
        b = book()
        aid = body.get("augment_id")
        extra: dict[str, Any] = {}
        if aid in (None, ""):
            name = (body.get("name") or "").strip()
            if name:                                            # an augment MetaTFT doesn't list
                rarity = body.get("rarity") if body.get("rarity") in A.TIERS else None
                aid, extra = f"custom:{_slug(name)}", {"name": name[:80], "rarity": rarity}
            else:
                aid = None                                      # remove the label
        elif aid != A.NOT_AUGMENT and aid not in b.augments and not str(aid).startswith("custom:"):
            raise HTTPException(status_code=400, detail="unknown augment id")
        items = []
        for c in cids:
            sid = CROP_RE.match(c).group(1)                     # type: ignore[union-attr]
            img = cv2.imread(str(cfg.sessions_dir / sid / "augments" / "crops" / f"{c}.png"))
            items.append((c, img))
        n = labels.set_many(items, aid, session=CROP_RE.match(cids[0]).group(1), player=body.get("player"),  # type: ignore[union-attr]
                            slot=body.get("slot"), **extra)
        # name the games involved again from their crops and re-export (fast: no view images)
        from .store.export import write_export

        done = []
        for sid in sorted({CROP_RE.match(c).group(1) for c in cids}):   # type: ignore[union-attr]
            d = cfg.sessions_dir / sid
            if not (d / "views" / "augments.json").exists():
                continue
            try:
                A.rename(d, cfg, b)
                if (d / "export" / "match.json").exists():
                    write_export(d, cfg)
                done.append(sid)
            except Exception:                                   # the label is saved either way
                log.exception("augments: re-naming %s after a label failed", sid)
        return {"labelled": n, "augment_id": aid, "renamed": done}
