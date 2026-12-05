"""The coach engine: MetaTFT data + your recorded games + the live game state -> one view for the page."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

from . import advice, augment_pick, comps, duo, enemies, itemplan, lobby, meta, plan
from .config import Config
from .metatft import MetaClient, MetaError
from .recorder import Recorder, RecorderError
from .state import GameState, records_from_export

log = logging.getLogger(__name__)
# the view's shape; the page shows a "restart the coach" banner when its own number differs (a server
# left running across an update serves new pages with an old view)
VIEW_SCHEMA = 9


def view(m: meta.Meta, st: GameState, base: lobby.Baseline, target: int | None = None,
         watch: list[str] | tuple[str, ...] = ()) -> dict[str, Any]:
    """The page's whole state. ``target``: the comp you locked; ``watch``: units added to the 3★ planner."""
    if target is not None and m.comp(target) is None:
        target = None
    lob = lobby.lobby(m, st, base)                 # the lobby and comps as read ...
    rc = comps.reachable(m, st, target=target)
    ef = rc["profile"].effects                      # your augments' standing effects
    fc, nxt = plan.forecast(m, st, ef)              # ... every call for the next round (reads come at round end)
    free_rolls = nxt["free_rolls"] if nxt else 0
    nu = comps.next_units(m, fc, rc)
    adv = advice.advise(m, fc, lob, rc, ef, free_rolls)
    if nxt is not None:
        adv["round"] = nxt["round"]
        bits = []
        if nxt["gold"] is not None:
            over = (f" over {nxt['rounds']} rounds: your gold was last read at {nxt['read_in']}"
                    if nxt["rounds"] > 1 else "")
            bits.append(f"~{nxt['gold']} gold (+{nxt['income']} income{over}, no win gold)")
        if nxt["xp"] is not None:
            bits.append(f"level {nxt['level']} {nxt['xp']}/{nxt['xp_max']} XP"
                        + (" (levelled by passive XP)" if nxt["levelled"] else ""))
        adv.setdefault("reasons", []).insert(0, f"called for {nxt['round']}, the next round (read at the end of "
                                                f"{nxt['from']}): " + ", ".join(bits)
                                             + "; this round's fight isn't counted yet")
    classes = {}
    for row in lob["players"]:
        p = st.players.get(row["player"])
        row["comp"] = classes[row["player"]] = comps.classify(m, p) if p else None
        row["units"] = comps.unit_brief(m, p.board.units, p.board.traits) if p and p.board else []
    mine = rc["mine"]
    me = st.me
    focus = m.comp(rc["comps"][0]["comp_id"]) if rc["comps"] else None
    need = {u for u in comps.core(focus) if mine.copies.get(u, 0) < comps.COPIES.get(focus.star_target(u), 1)}         if focus is not None else set()
    var = comps.variations(m, m.comp(target), mine, st, classes) if target is not None else None
    for i, row in enumerate(rc["comps"]):           # MetaTFT-style cards, expandable in place: full for the
        c = m.comp(row["comp_id"])                  # top 3 (keeps each push small), the header for the rest
        if c is None:
            row["card"] = None
        elif var is not None and row["comp_id"] == target:
            row["card"] = var
        else:
            row["card"] = comps.variations(m, c, mine, st, classes) if i < 3 else comps.head(m, c, mine)
    if var is not None:
        by = {x["player"]: x for x in var["matchups"]}
        for row in lob["players"]:
            row["matchup"] = by.get(row["player"])
    return {
        "schema": VIEW_SCHEMA,
        "session_id": st.session_id, "seq": st.seq, "stage": st.stage, "t_s": round(st.t_s, 1),
        "ended": st.ended, "phase": st.phase,
        "me": {"hp": st.hp, "gold": st.gold, "level": st.level or me.level, "xp": st.xp, "xp_max": st.xp_max,
               "streak": st.streak, "board_stage": me.board.stage if me.board else None,
               "units": comps.unit_brief(m, me.board.units, me.board.traits) if me.board else [],
               "traits": [t for t in (me.board.traits if me.board else []) if t.get("name")],
               "unknown_units": mine.unknown,
               "comp": classes.get("self") if me.board else None,
               "augments": rc["profile"].brief(m), "effects": plan.effect_chips(ef)},
        "advice": adv, "lobby": lob, "comps": rc["comps"], "next_units": nu,
        "target": rc["target"], "variations": var,
        "forecast": nxt,
        "timers": plan.timers(m, fc, focus, ef=ef),
        "augment_pick": augment_pick.pick(m, fc, fc.stage, lob, rc, base),
        "items": itemplan.plan(m, st, m.comp(target) if target is not None and m.comp(target) else focus,
                               fc.stage if nxt else None, plan.round_type(m, fc.stage) if nxt else None),
        "three_star": plan.three_star(m, fc, mine, rc["open_units"], watch, ef=ef, free_rolls=free_rolls),
        "catalog": comps.catalog(m, rc["all"]),
        "enemies": enemies.breakdown(m, st, base, mine, focus, need),
        "mode": st.mode,
        "duo": duo.view(m, st, lob, rc, focus) if st.double_up else None,
        "data": {"set": m.set_key, "pbe": m.pbe, "double_up": m.double_up, "cluster_id": m.cluster_id,
                 "comps": len(m.comps),
                 "pool_source": m.pool_source, "fetched_age_s": m.fetched,
                 "baseline": {"sessions": len(base.sessions),
                              "damage_measured": {s: len(v) for s, v in base.damage.items()}}},
    }


class Engine:
    """Holds MetaTFT data, the baseline from your recorded games and the live state; thread-safe view()."""

    def __init__(self, cfg: Config, client: MetaClient | None = None, recorder: Recorder | None = None):
        self.cfg = cfg
        self.client = client or MetaClient(cfg.cache_dir)
        self.recorder = recorder or Recorder(cfg.recorder_url)
        # (pbe, double_up) -> data. Double Up is a live-queue mode: its MetaTFT stats (queue 1160) are live only
        self.metas: dict[tuple[bool, bool], meta.Meta] = {}
        self.lookups: dict[bool, dict] = {}
        self.pbe: bool | None = {"pbe": True, "live": False}.get(cfg.data_set)
        # one baseline per game mode: Double Up games are only compared with Double Up games
        self.bases: dict[str, lobby.Baseline] = {md: lobby.Baseline(mode=md) for md in lobby.MODES}
        self.du_error: str | None = None
        self._base_sig: str | None = None
        self.state = GameState()
        self.lock = threading.RLock()
        self.refreshing: dict[str, Any] | None = None
        self.last_error: str | None = None
        # the comp you locked and the units you added to the 3★ planner (live game only; replay passes its own)
        self.target: dict[str, Any] | None = None
        self.watch: list[str] = []

    # ------------------------------------------------------------------ MetaTFT

    @property
    def base(self) -> lobby.Baseline:
        """The baseline of the mode being played."""
        return self.bases.get(self.state.mode) or self.bases["standard"]

    def pbe_now(self) -> bool:
        """The set in use: the configured one, else the one your game's names show, else live (2026-12-05: Set 19
        went live with PBE on the same set, so names can't tell them apart; live has the ranked stats)."""
        return False if self.pbe is None else self.pbe

    def meta(self, mode: str | None = None) -> meta.Meta | None:
        """The data for the set being played and the game's mode (``mode`` None: the live game's).

        Double Up uses MetaTFT's Double Up stats (its comps, places and unit rates differ from ranked) when
        they're loaded and of the same set; otherwise the standard data."""
        pbe = self.pbe_now()
        std = self.metas.get((pbe, False))
        if (mode or self.state.mode) == "double_up":
            du = self.metas.get((False, True))
            if du is not None and (std is None or du.set_key == std.set_key):
                return du
        return std

    def load_meta(self, offline: bool, pbe: bool | None = None, double_up: bool = False) -> None:
        """Load (``offline``: from the cache only) the data for one set; fetching takes about a minute."""
        pbe = self.pbe_now() if pbe is None else pbe
        pbe = pbe and not double_up
        name = "double up" if double_up else "pbe" if pbe else "live"
        self.refreshing = {"set": name, "done": 0, "total": None}

        def prog(i: int, n: int) -> None:
            self.refreshing = {"set": name, "done": i, "total": n}

        try:
            m = meta.load(self.client, pbe, offline=offline, progress=prog, double_up=double_up)
            with self.lock:
                self.metas[(pbe, double_up)] = m
                self._base_sig = None          # rebuild the baseline with this set's units
                if double_up:
                    self.du_error = None
            log.info("metatft data: %s", {k: v for k, v in m.summary().items() if k != "fetched"})
        except MetaError as e:
            if double_up:                       # ranked data still coaches a Double Up game
                self.du_error = f"Double Up stats unavailable ({e}): using ranked data"
                log.info(self.du_error)
            else:
                self.last_error = f"MetaTFT data unavailable: {e}"
                log.warning(self.last_error)
        finally:
            self.refreshing = None

    def load_all(self, offline: bool) -> None:
        """The set being played, then Double Up's stats."""
        self.load_meta(offline)
        self.load_meta(offline, double_up=True)

    def detect_set(self) -> None:
        """Pick PBE or live from the names in your game (``data_set = auto``)."""
        if self.cfg.data_set != "auto":
            return
        cands = {}
        for pbe in (True, False):
            try:
                cands[pbe] = meta.lookups(self.client, pbe, offline=True)[1]
            except MetaError:
                try:
                    cands[pbe] = meta.lookups(self.client, pbe)[1]
                except MetaError:
                    continue
        if len(cands) < 2:
            return
        got = meta.choose_set(self.state.names_seen, cands)
        if got is not None and got != self.pbe:
            log.info("set detected from the game: %s", "PBE" if got else "live")
            self.pbe = got
            if (got, False) not in self.metas:
                threading.Thread(target=self.load_meta, args=(False, got), daemon=True).start()

    # ------------------------------------------------------------------ baseline

    def refresh_baseline(self, force: bool = False) -> None:
        m = self.meta("standard")
        if m is None:
            return
        m_du = self.meta("double_up")
        try:
            sess = [s for s in self.recorder.sessions() if s.get("export") and not s.get("active")]
        except RecorderError as e:
            self.last_error = str(e)
            return
        sig = (hashlib.sha1(json.dumps(sorted(s["id"] for s in sess)).encode()).hexdigest() + m.set_key
               + str(m_du.double_up))
        if sig == self._base_sig and not force:
            return
        cache = self.cfg.data_dir / "exports"
        cache.mkdir(parents=True, exist_ok=True)
        exports = {}
        for s in sess:
            f = cache / f"{s['id']}.json"
            doc = None
            if f.exists():
                try:
                    doc = json.loads(f.read_text(encoding="utf-8"))
                except ValueError:
                    doc = None
            if doc is not None and ("player_augments" not in doc or _lacks_mode(doc)):
                try:                       # cached before the recorder exported augments / the game mode
                    doc = self.recorder.export(s["id"]) or doc
                except RecorderError:
                    pass
                else:
                    f.write_text(json.dumps(doc), encoding="utf-8")
            if doc is None:
                try:
                    doc = self.recorder.export(s["id"])
                except RecorderError:
                    doc = None
                if doc:
                    f.write_text(json.dumps(doc), encoding="utf-8")
            if doc:
                exports[s["id"]] = doc
        bases = lobby.baselines_from_exports(m, exports, m_du)
        with self.lock:
            self.bases, self._base_sig = bases, sig
        for md, b in bases.items():
            log.info("baseline (%s): %s", md, b.to_dict())

    # ------------------------------------------------------------------ live

    def reset(self, session_id: str | None) -> None:
        """A new game. A comp locked between games carries into it; one locked in an earlier game doesn't."""
        with self.lock:
            if self.target and self.target.get("session") not in (None, session_id):
                self.target = None
            elif self.target:
                self.target["session"] = session_id
            if self.state.session_id not in (None, session_id):
                self.watch = []
            self.state = GameState(session_id=session_id)

    def adopt_export(self, sid: str) -> bool:
        """A finished game whose live feed was written before the recorder read the game mode, analysed again
        since: its export says Double Up, so the live game is folded from the export instead (2026-12-06)."""
        if self.state.session_id != sid or self.state.double_up:
            return False
        try:
            doc = self.recorder.export(sid)
        except RecorderError:
            return False
        if not doc or lobby.doc_mode(doc) != "double_up":
            return False
        st = GameState(session_id=sid)
        for r in records_from_export(doc):
            st.apply(r)
        with self.lock:
            if self.state.session_id != sid:
                return False
            st.seq = max(st.seq, self.state.seq)
            st.clock = self.state.clock
            self.state = st
        self._rec_cache = {k: v for k, v in getattr(self, "_rec_cache", {}).items() if k != sid}
        log.info("session %s: live feed has no game mode, its export says Double Up: using the export", sid)
        return True

    def set_target(self, comp_id: int | None, in_game: bool) -> dict[str, Any] | None:
        """Lock a comp (``None`` unlocks). Locked between games (``in_game`` False), it's for the next game."""
        m = self.meta()
        with self.lock:
            if comp_id is None:
                self.target = None
            else:
                if m is None or m.comp(comp_id) is None:
                    raise KeyError(comp_id)
                self.target = {"comp_id": comp_id, "set_at": time.time(),
                               "session": self.state.session_id if in_game else None}
            return self.target

    def set_watch(self, unit_id: str, on: bool) -> list[str]:
        m = self.meta()
        with self.lock:
            if on:
                if m is None or unit_id not in m.units:
                    raise KeyError(unit_id)
                if unit_id not in self.watch:
                    self.watch = [*self.watch, unit_id][-6:]
            else:
                self.watch = [u for u in self.watch if u != unit_id]
            return self.watch

    def apply(self, records: list[dict[str, Any]]) -> bool:
        changed = False
        with self.lock:
            for r in records:
                changed |= self.state.apply(r)
        return changed

    def view(self, st: GameState | None = None, target: int | None = None,
             watch: list[str] | None = None) -> dict[str, Any]:
        """``st`` None: the live game, with your locked comp and watch list; else a replayed state with
        the ``target`` and ``watch`` the page passes."""
        with self.lock:
            if st is None:
                st = self.state
                target = self.target["comp_id"] if self.target else None
                watch = list(self.watch)
            m = self.meta(st.mode)
            if m is None:
                return {"error": self.last_error or "MetaTFT data not loaded yet", "refreshing": self.refreshing}
            if target is not None and m.comp(target) is None:
                target = None                       # a comp locked in the other mode's data
            base = self.bases.get(st.mode) or self.bases["standard"]
            try:
                v = view(m, st, base, target, watch or [])
            except Exception as e:                       # never take the page down over one bad record
                log.exception("coach view failed")
                return {"error": f"coach failed on this game state: {type(e).__name__}: {e}"}
        v["refreshing"] = self.refreshing
        v["generated"] = time.time()
        if st.double_up and not m.double_up:
            v["data"]["notice"] = self.du_error or "Double Up stats not loaded: using ranked data"
        return v

    def replay(self, sid: str, seq: int | None, target: int | None = None,
               watch: list[str] | None = None) -> dict[str, Any]:
        """The coach as it would have looked at ``seq`` of a recorded game (live feed, else the export)."""
        recs = self._records(sid)
        if not recs:
            return {"error": f"no records for session {sid}"}
        last = recs[-1]["seq"]
        upto = last if seq is None else seq
        st = GameState(session_id=sid)
        for r in recs:
            if r["seq"] > upto:
                break
            st.apply(r)
        self.detect_names(st)
        v = self.view(st, target, watch)
        v["replay"] = {"session": sid, "seq": upto, "last_seq": last,
                       "stages": _stage_marks(recs)}
        return v

    def detect_names(self, st: GameState) -> None:
        if self.cfg.data_set == "auto" and st.names_seen:
            saved = self.state
            self.state = st
            try:
                self.detect_set()
            finally:
                self.state = saved

    def _records(self, sid: str) -> list[dict[str, Any]]:
        if not hasattr(self, "_rec_cache"):
            self._rec_cache: dict[str, list[dict[str, Any]]] = {}
        if sid in self._rec_cache:
            return self._rec_cache[sid]
        recs = []
        try:
            recs = self.recorder.session_records(sid)
        except RecorderError:
            recs = []
        # a live feed from before the recorder read augments or the game mode: the export (analysed after the
        # game, possibly again with newer code) has them
        has_aug = any(r.get("type") == "board_snapshot" and (r.get("data") or {}).get("augments") for r in recs)
        has_mode = _feed_has_mode(recs)
        if not recs or not has_aug or not has_mode:
            f = self.cfg.data_dir / "exports" / f"{sid}.json"
            doc = None
            try:
                doc = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
                if doc is None or "player_augments" not in doc or _lacks_mode(doc) or                         (not has_mode and lobby.doc_mode(doc) != "double_up"):
                    doc = self.recorder.export(sid) or doc
            except (RecorderError, ValueError):
                pass
            if doc and (not recs or (not has_aug and doc.get("player_augments"))
                        or (not has_mode and lobby.doc_mode(doc) == "double_up")):
                recs = records_from_export(doc)
        if recs and sid != self.state.session_id:     # the game in progress keeps growing: never cached
            self._rec_cache[sid] = recs
        return recs


def _feed_has_mode(recs: list[dict[str, Any]]) -> bool:
    """Live-feed records from a recorder that reads the game mode."""
    return any(r.get("type") == "player_status" and "mode" in (r.get("data") or {}) for r in recs)


def _lacks_mode(doc: dict[str, Any]) -> bool:
    """Exported before the recorder read the game mode (Double Up support, 2026-12-05)."""
    ps = doc.get("player_status") or []
    return bool(ps) and not any("mode" in p for p in ps)


def _stage_marks(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out, last = [], None
    for r in recs:
        s = (r.get("data") or {}).get("stage")
        if s and s != last:
            out.append({"stage": s, "seq": r["seq"]})
            last = s
    return out
