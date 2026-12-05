"""Convert analysis results into the export vocabulary (:mod:`.models`).

:func:`view_snapshots` turns one parsed view (a ``hud.json``-style entry plus
an owner decision) into snapshots. The live feed calls it once per view while
you play; :func:`build_export` calls it for every view after the game, on
the post-game stages' results (stage smoothing over the whole game, canonical
player names, catalog snapping, duplicate checks) and writes ``export/match.json``.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..capture.session import atomic_write_json, read_manifest
from ..config import AppConfig
from .models import SCHEMA_VERSION, MatchExport

log = logging.getLogger(__name__)

EXPORT_DIR = "export"
MATCH_FILE = "match.json"
LIVE_FILE = "live.jsonl"
#: owner decision source -> (export source, method)
_OWNER_SOURCE = {"scout_button": "template", "own_hud": "ocr", "highlight": "template", "cycle": "inferred"}
_STAGE_SOURCE = {"ocr": "ocr", "inferred": "inferred", "ambiguous": "inferred"}
#: share of the footage's trait names that must exist in the cached Data Dragon set before ids are filled
IDS_MIN_TRAIT_MATCH = 0.6


def _conf(x: Any) -> float:
    try:
        return round(min(1.0, max(0.0, float(x))), 3)
    except (TypeError, ValueError):
        return 0.0


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


# ---------------------------------------------------------------------------
# static ids
# ---------------------------------------------------------------------------

class StaticIds:
    """Name -> Data Dragon id, only used when the footage is from the cached set.

    The PBE plays a set Data Dragon doesn't have yet. Many champion names carry
    over between sets, so a name match alone would attach last set's ids. The
    trait names are the set's fingerprint: ids are only filled if enough of
    the footage's traits exist in the cached set.
    """

    KINDS = ("champions", "traits", "items", "augments")

    def __init__(self, index: dict[str, Any] | None, footage_traits: list[str] | None = None,
                 metatft: dict[str, Any] | None = None):
        index = index or {}
        self.version: str | None = index.get("version")
        self.set: int | None = index.get("set")
        self._m = {k: {str(e["name"]).casefold(): e["id"] for e in index.get(k) or [] if e.get("name")}
                   for k in self.KINDS}
        names = {t.casefold() for t in footage_traits or [] if t}
        hit = sum(n in self._m["traits"] for n in names)
        self.enabled = bool(names) and hit / len(names) >= IDS_MIN_TRAIT_MATCH
        self.source: str | None = "ddragon" if self.enabled else None
        self.metatft_set: str | None = None
        if not self.enabled and metatft and names:
            # the PBE set isn't in Data Dragon: MetaTFT's ids (DA_Annie19), if its traits match the footage
            mt_traits = {str(t["name"]).casefold(): t["trait_id"] for t in metatft.get("traits") or []}
            if sum(n in mt_traits for n in names) / len(names) >= IDS_MIN_TRAIT_MATCH:
                from ..static_data.metatft import Names

                self._names = Names(metatft)
                self._m = {k: {} for k in self.KINDS}
                self._m["traits"] = mt_traits
                self.enabled, self.source, self.metatft_set = True, "metatft", metatft.get("set")

    def _get(self, kind: str, name: str | None) -> str | None:
        if not self.enabled or not name:
            return None
        return self._m[kind].get(name.casefold())

    def champion(self, name: str | None) -> str | None:
        if self.source == "metatft":
            return self._names.unit_id(name) if name else None
        return self._get("champions", name)

    def trait(self, name: str | None) -> str | None:
        return self._get("traits", name)

    def static_data(self) -> dict[str, Any]:
        return {"ddragon_version": self.version, "set": self.set, "ids_used": self.enabled,
                "id_source": self.source, "metatft_set": self.metatft_set}


def load_index(cfg: AppConfig) -> dict[str, Any] | None:
    from ..static_data.ddragon import load_current

    try:
        return load_current(cfg)
    except Exception:
        log.exception("could not read the Data Dragon index")
        return None


# ---------------------------------------------------------------------------
# one view -> snapshots
# ---------------------------------------------------------------------------

@dataclass
class ViewSnapshots:
    board: dict[str, Any]
    players: dict[str, Any] | None
    self_: dict[str, Any] | None
    shop: dict[str, Any] | None


def view_ref(view: dict[str, Any], entry: dict[str, Any], t0_ns: int) -> dict[str, Any]:
    t = int(view.get("t_ns") or view["t_key_ns"])
    stage = entry.get("stage")
    src = _STAGE_SOURCE.get(entry.get("stage_source") or "") if stage else None
    conf = entry.get("stage_conf_smoothed", entry.get("stage_conf")) if stage else 0.0
    return {"view_idx": int(view["view_idx"]), "frame_idx": view.get("frame_idx"), "t_ns": t,
            "t_s": round((t - t0_ns) / 1e9, 3), "stage": stage, "stage_source": src or ("inferred" if stage else None),
            "stage_confidence": _conf(conf), "phase": entry.get("phase") or "unknown"}


def owner_dict(d: dict[str, Any] | None) -> dict[str, Any]:
    if not d or d.get("source") not in _OWNER_SOURCE:
        return {"player": None, "is_self": None, "confidence": 0.0, "source": None, "method": None,
                "duplicate_in_round": False}
    player = d.get("owner")
    return {"player": player, "is_self": (player == "self") if player is not None else None,
            "confidence": _conf(d.get("conf")), "source": _OWNER_SOURCE[d["source"]], "method": d["source"],
            "duplicate_in_round": bool(d.get("duplicate_in_round"))}


NOT_UNIT = "__not_a_unit__"   # same as analysis.classify.NOT_UNIT (not imported: keeps torch out of this module)


def unit_dict(u: dict[str, Any], ids: StaticIds) -> dict[str, Any] | None:
    """A ``views/units.json`` unit -> export ``Unit``; None if your labels say it isn't a unit."""
    pred = u.get("prediction") or {}
    name = u.get("champion")
    if name == NOT_UNIT:
        return None
    inferred = u.get("champion_source") == "inferred"
    conf = (u.get("track") or {}).get("share") if inferred else pred.get("confidence")
    return {"unit_idx": int(u["idx"]), "champion_id": ids.champion(name), "name": name,
            "confidence": _conf(conf) if name else 0.0,
            "source": ("inferred" if inferred else "knn") if name else None,
            "track_id": u.get("track_id"), "track_len": int(u.get("track_len") or 1),
            "occluded": _conf(u.get("occluded")), "covered": _conf(u.get("covered")),
            "animated": _conf(u.get("animated")), "frames": int(u.get("frames") or 1),
            "top3": [{"name": n, "score": _conf(s)} for n, s in pred.get("top3") or [] if n != NOT_UNIT],
            "star": u.get("star"), "star_confidence": _conf(u.get("star_conf")),
            "items": [{"slot": it["slot"], "item_id": it.get("item_id"), "name": it.get("name"),
                       "confidence": _conf(it.get("confidence")), "source": "template"} for it in u.get("items") or []],
            "zone": u.get("zone") or "board", "cell": u.get("cell"), "row": u.get("row"), "col": u.get("col"),
            "bench_slot": u.get("bench_slot"), "hp": _conf(u["hp"]) if u.get("hp") is not None else None,
            "anchor": u.get("anchor") or "bar", "visible": u.get("visible", True), "foot": list(u.get("foot") or []),
            "crop_id": u.get("crop_id")}


def augment_dict(c: dict[str, Any]) -> dict[str, Any]:
    """A ``views/augments.json`` cell (or a live read) as an export ``Augment``."""
    aid = c.get("augment_id")
    aid = aid.split("@")[0] if aid else aid            # MetaTFT's id (several augments share some, see augments.Book)
    return {"slot": int(c.get("slot") or 1), "augment_id": aid, "name": c.get("name"),
            "tier": c.get("tier"), "tier_seen": c.get("tier_seen"), "confidence": _conf(c.get("confidence")),
            "source": c.get("source") if c.get("augment_id") else None,
            "same_look": [a.split("@")[0] for a in c.get("same_look") or []],
            "top3": [{"augment_id": t["augment_id"].split("@")[0], "name": t.get("name"), "rarity": t.get("rarity"),
                      "score": float(t.get("score") or 0)} for t in c.get("top3") or []],
            "crop_id": c.get("crop_id")}


def view_snapshots(view: dict[str, Any], entry: dict[str, Any], owner: dict[str, Any] | None,
                   mapping: dict[str, str], ids: StaticIds, t0_ns: int,
                   units: dict[str, Any] | None = None, augments: list[dict[str, Any]] | None = None
                   ) -> ViewSnapshots:
    """Snapshots of one view.

    ``entry`` has the shape of a ``views/hud.json`` entry (``stage``,
    ``stage_source``, ``phase``, ``player_list``, ``traits``, ``own_hud``,
    ``shop``, ``status``). ``owner`` has the shape of a ``views/owner.json``
    decision. ``mapping`` maps raw OCR names to canonical player names.
    ``units`` has the shape of a ``views/units.json`` view (None = not analysed).
    ``augments``: the cells of the view's augment strip (``views/augments.json``).
    """
    ref = view_ref(view, entry, t0_ns)
    own = owner_dict(owner)
    own_board = own["player"] == "self"
    highlight = ((owner or {}).get("signals") or {}).get("highlight")

    traits = []
    for t in entry.get("traits") or []:
        name = t.get("trait") or t["name"]
        traits.append({"trait_id": ids.trait(name), "name": name, "name_ocr": t["name"], "count": t.get("count"),
                       "active": bool(t.get("active")), "detail": t.get("detail"), "confidence": _conf(t.get("conf")),
                       "source": "ocr"})
    ok_units = units is not None and units.get("status") == "ok"
    unit_list = [x for x in (unit_dict(u, ids) for u in (units or {}).get("units") or []) if x] if ok_units else []
    board = {**ref, "status": "failed" if entry.get("status") == "failed" else "ok", "owner": own, "traits": traits,
             "units": unit_list, "combat": units.get("combat") if ok_units else None,   # type: ignore[union-attr]
             "trait_consistency": units.get("trait_consistency") if ok_units else None,   # type: ignore[union-attr]
             "augments": [augment_dict(c) for c in augments or []],
             "item_bench": [{"slot": int(b["slot"]), "item_id": b.get("item_id"), "name": b.get("name"),
                             "confidence": _conf(b.get("confidence"))}
                            for b in (units or {}).get("bench_items") or []] if ok_units else []}

    rows = (entry.get("player_list") or {}).get("rows") or []
    players = None
    if rows:
        out_rows = []
        for i, r in enumerate(rows):
            is_self = bool(r.get("self"))
            player = "self" if is_self else (r.get("player") or (mapping.get(r["name"]) if r.get("name") else None))
            row = {"position": i + 1, "player": player, "is_self": is_self, "name_ocr": r.get("name"),
                   "health": r.get("hp"), "level": r.get("level"),
                   "highlighted": bool(highlight and player == highlight), "confidence": _conf(r.get("conf"))}
            if r.get("team") is not None or r.get("teammate"):          # Double Up (2026-12-05)
                row.update(team=r.get("team"), team_colour=r.get("team_colour"), teammate=bool(r.get("teammate")))
            out_rows.append(row)
        pl = entry.get("player_list") or {}
        players = {**ref, "rows": out_rows, "source": "ocr", "mode": pl.get("mode") or "standard"}
        if pl.get("self_name"):
            players["self_name"] = pl["self_name"]

    me = next((r for r in rows if r.get("self")), None)
    hud = (entry.get("own_hud") or {}) if own_board else {}
    if hud and "odds_source" not in hud:              # HUD read before 2026-11-30: complete its odds from the level
        from ..analysis.hud import complete_odds

        hud = complete_odds(dict(hud))
    vals = {"health": me.get("hp") if me else None, "gold": hud.get("gold"),
            "level": hud.get("level") if hud.get("level") is not None else (me.get("level") if me else None),
            "xp": hud.get("xp"), "xp_max": hud.get("xp_max"), "streak": hud.get("streak")}
    self_ = None
    if any(v is not None for v in vals.values()):
        confs = ([me["conf"]] if me and me.get("hp") is not None else []) + \
                ([hud["conf"]] if any(hud.get(k) is not None for k in ("gold", "level", "xp")) else [])
        self_ = {**ref, "own_board": own_board, **vals, "confidence": _conf(min(confs) if confs else 0.0),
                 "source": "ocr",
                 "level_source": (hud.get("level_source") if hud.get("level") is not None
                                  else ("ocr" if vals["level"] is not None else None)),
                 "shop_odds": list(hud["odds"]) if len(hud.get("odds") or []) == 5 else None,
                 "shop_odds_source": hud.get("odds_source") if len(hud.get("odds") or []) == 5 else None}

    shop = None
    cards = entry.get("shop") if own_board else None
    if cards:
        slots = []
        for k, c in enumerate(cards[:5]):
            if not c:
                slots.append(None)
                continue
            name = c.get("champion") or c["name"]
            slots.append({"slot": k + 1, "champion_id": ids.champion(name), "name": name, "name_ocr": c["name"],
                          "cost": c.get("cost"), "traits": list(c.get("traits") or []), "confidence": _conf(c.get("conf")),
                          "source": "ocr"})
        slots += [None] * (5 - len(slots))
        shop = {**ref, "slots": slots}
    return ViewSnapshots(board, players, self_, shop)


# ---------------------------------------------------------------------------
# post-game match document
# ---------------------------------------------------------------------------

def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    except (OSError, ValueError):
        log.warning("export: could not read %s", path.name)
        return None


def _catalog(catalog: dict[str, Any] | None, ids: StaticIds) -> dict[str, Any] | None:
    if not catalog:
        return None
    return {"source": catalog.get("source") or "footage",
            "champions": [{"champion_id": ids.champion(c["name"]), "name": c["name"], "cost": c.get("cost"),
                           "traits": list(c.get("traits") or []), "seen": int(c.get("seen") or 0)}
                          for c in catalog.get("champions") or []],
            "traits": [{"trait_id": ids.trait(t["name"]), "name": t["name"], "breakpoints": t.get("breakpoints"),
                        "seen": int(t.get("seen") or 0)} for t in catalog.get("traits") or []]}


def session_info(session_dir: Path, manifest: dict[str, Any], t0_ns: int, ids: StaticIds) -> dict[str, Any]:
    m = manifest
    res = m.get("resolution")
    return {"session_id": session_dir.name, "recorder_version": m.get("app_version"), "status": m.get("status"),
            "t0_ns": t0_ns, "t0_wall": m.get("t0_wall"), "stopped_wall": m.get("stopped_wall"),
            "stop_reason": m.get("stop_reason"), "duration_s": m.get("duration_s"),
            "resolution": list(res) if res else None, "fps": m.get("fps"),
            "calibration_profile": m.get("calibration_profile"), "static_data": ids.static_data()}


@dataclass
class Collected:
    """Everything the post-game stages produced for one session, as export snapshots (per view)."""

    manifest: dict[str, Any]
    t0: int
    ids: StaticIds
    mapping: dict[str, str]
    players: list[str]
    boards: list[dict[str, Any]]
    player_status: list[dict[str, Any]]
    selfs: list[dict[str, Any]]
    shops: list[dict[str, Any]]
    rounds: list[dict[str, Any]]
    catalog: dict[str, Any] | None
    coverage: dict[str, bool]
    player_augments: list[dict[str, Any]] = field(default_factory=list)


def player_augments(aug_doc: dict[str, Any] | None) -> list[dict[str, Any]]:
    """``views/augments.json`` players -> export ``PlayerAugments`` (you first, then by name)."""
    out = []
    for player, slots in sorted(((aug_doc or {}).get("players") or {}).items(), key=lambda kv: (kv[0] != "self", kv[0])):
        slots = sorted(slots, key=lambda x: x["slot"])
        out.append({"player": player, "augments": [augment_dict(x) for x in slots],
                    "first_stages": [x.get("first_stage") for x in slots]})
    return out


def collect(session_dir: Path, cfg: AppConfig, index: dict[str, Any] | None = None) -> Collected:
    """Snapshots of every view from the post-game stages' outputs in ``views/`` (missing parts stay empty)."""
    from ..analysis.owner import canonical_players
    from ..analysis.segment import load_views

    vdir = session_dir / "views"
    manifest = read_manifest(session_dir) or {}
    vdoc = load_views(session_dir) or {}
    hud, own, rounds_doc, catalog, units_doc, aug_doc = (_read(vdir / f"{n}.json") for n in
                                                         ("hud", "owner", "rounds", "catalog", "units", "augments"))
    t0 = int(vdoc.get("t0_ns") or manifest.get("t0_ns") or 0)
    views = {int(v["view_idx"]): v for v in vdoc.get("views") or []}
    entries = {int(e["view_idx"]): e for e in (hud or {}).get("views") or []}
    owners = {int(d["view_idx"]): d for d in (own or {}).get("views") or []}
    units_by = {int(u["view_idx"]): u for u in (units_doc or {}).get("views") or []}
    aug_by = {int(a["view_idx"]): a.get("cells") or [] for a in (aug_doc or {}).get("views") or []}
    mapping = canonical_players([r["name"] for e in entries.values()
                                 for r in (e.get("player_list") or {}).get("rows") or [] if r.get("name")])
    from ..static_data.metatft import load as load_metatft

    ids = StaticIds(index if index is not None else load_index(cfg),
                    [t["name"] for t in (catalog or {}).get("traits") or []], load_metatft(cfg))

    boards, players, selfs, shops = [], [], [], []
    for vi in sorted(entries):
        if vi not in views:
            continue
        rows_players = (owners.get(vi) or {}).get("rows")
        prow = ((entries[vi].get("player_list") or {}).get("rows") or [])
        if rows_players is not None and len(rows_players) == len(prow):      # the owner stage's tracked players
            entries[vi] = {**entries[vi], "player_list": {**entries[vi]["player_list"],
                                                          "rows": [{**r, "player": p} for r, p in zip(prow, rows_players)]}}
        s = view_snapshots(views[vi], entries[vi], owners.get(vi), mapping, ids, t0,
                           units_by.get(vi) if units_doc is not None else None, aug_by.get(vi))
        boards.append(s.board)
        for lst, item in ((players, s.players), (selfs, s.self_), (shops, s.shop)):
            if item is not None:
                lst.append(item)

    by_vi = {b["view_idx"]: b for b in boards}
    rounds = []
    for r in (rounds_doc or {}).get("rounds") or []:
        vis = [vi for vi in r.get("views") or [] if vi in by_vi]
        if not vis:
            continue
        ts = [by_vi[vi]["t_ns"] for vi in vis]
        seen: list[str] = []
        for vi in vis:
            pl = by_vi[vi]["owner"]["player"]
            if pl and pl not in seen:
                seen.append(pl)
        rounds.append({"stage": r.get("stage"), "t_start_ns": min(ts), "t_end_ns": max(ts),
                       "t_start_s": round((min(ts) - t0) / 1e9, 3), "t_end_s": round((max(ts) - t0) / 1e9, 3),
                       "views": vis, "owners": seen})

    has = lambda key: any(e.get(key) for e in entries.values())  # noqa: E731
    coverage = {"stage": hud is not None, "phase": hud is not None, "owner": own is not None,
                "player_list": has("player_list"), "own_hud": has("own_hud"), "traits": has("traits"),
                "shop": has("shop"), "units": units_doc is not None,
                "stars": any(u.get("star") for v in units_by.values() for u in v.get("units") or []),
                "items": units_doc is not None, "augments": aug_doc is not None}
    return Collected(manifest=manifest, t0=t0, ids=ids, mapping=mapping,
                     players=list((own or {}).get("players") or sorted(set(mapping.values()))),
                     boards=boards, player_status=players, selfs=selfs, shops=shops, rounds=rounds,
                     catalog=catalog, coverage=coverage, player_augments=player_augments(aug_doc))


def build_export(session_dir: Path, cfg: AppConfig, index: dict[str, Any] | None = None) -> MatchExport:
    """The match document: per-view snapshots plus (once the build stage ran) the per-round player boards."""
    c = collect(session_dir, cfg, index)
    build = _read(session_dir / "views" / "build.json")
    doc = {
        "schema": "hexedge-recorder-export/1", "schema_version": SCHEMA_VERSION, "generated_wall": _now_iso(),
        "provisional": False, "session": session_info(session_dir, c.manifest, c.t0, c.ids),
        "coverage": {**c.coverage, "player_rounds": build is not None},
        "players": c.players, "rounds": c.rounds, "board_snapshots": c.boards, "player_status": c.player_status,
        "self_snapshots": c.selfs, "shop_snapshots": c.shops, "catalog": _catalog(c.catalog, c.ids),
        "player_rounds": (build or {}).get("player_rounds") or [],
        "player_augments": c.player_augments,
    }
    return MatchExport.model_validate(doc)


def match_path(session_dir: Path) -> Path:
    return session_dir / EXPORT_DIR / MATCH_FILE


def export_ok(session_dir: Path) -> bool:
    return match_path(session_dir).exists()


def write_export(session_dir: Path, cfg: AppConfig) -> dict[str, Any]:
    """Build and write ``export/match.json``; announce it in the live feed if the session has one."""
    from .live_feed import append_record

    doc = build_export(session_dir, cfg)
    out = match_path(session_dir)
    out.parent.mkdir(exist_ok=True)
    atomic_write_json(out, doc.model_dump(mode="json", by_alias=True))
    summary = {"board_snapshots": len(doc.board_snapshots), "player_status": len(doc.player_status),
               "self_snapshots": len(doc.self_snapshots), "shop_snapshots": len(doc.shop_snapshots),
               "rounds": len(doc.rounds), "players": len(doc.players), "player_rounds": len(doc.player_rounds),
               "ids_used": doc.session.static_data.ids_used}
    if (session_dir / EXPORT_DIR / LIVE_FILE).exists():
        append_record(session_dir, "export_ready",
                      {"path": f"{EXPORT_DIR}/{MATCH_FILE}", "url": f"/api/sessions/{session_dir.name}/export",
                       "board_snapshots": len(doc.board_snapshots)})
    log.info("export %s: %s", session_dir.name, summary)   # counts only, never names
    return summary
