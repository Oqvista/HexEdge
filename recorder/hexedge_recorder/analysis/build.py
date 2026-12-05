"""M5 build: views -> rounds -> one board per player per round, smoothed across rounds.

Input: the per-view snapshots of the export (:func:`..store.export.collect`),
so a unit here is exactly what the export calls a unit. Output:
``views/build.json`` (``player_rounds``, validated as
:class:`..store.models.PlayerRound`) and the SQLite database (:mod:`..store.db`).

Per round (stage) and player:

* **Board:** the latest planning view of that player in the round (closest to
  the fight; hexes known). Only combat views: the latest one, flagged
  ``combat_only`` (no hexes then).
* **Health / level:** the latest player-list reading in the round. Your gold,
  XP and streak: the latest own-board HUD in the round.

Across rounds, per player (spec "temporal smoothing"):

* **Same unit (``uid``):** its view-to-view track (:mod:`.tracks`, which
  already links the same unit on the same hex, or moved a little, by image
  similarity); otherwise the same hex (bench: same slot) with the same
  champion as in that player's previous round.
* **Borrowing:** a board unit whose champion is unknown, or a weak guess
  (confidence < ``BORROW_BELOW``), takes the champion that the same hex had
  in the previous or next round, if that one was confident (>=
  ``BORROW_FROM``) and is among this unit's top 3 (or it has no guess). It is
  marked ``source = inferred``, flag ``borrowed``, ``inferred_from`` = that
  round, never silently. Bench units don't borrow: they get moved too often.
* **Star drops:** a unit (same ``uid``, or same hex and champion) with fewer
  stars than in the player's previous round is flagged ``star_drop``. Stars
  don't go down unless the unit was sold, so it's a misread or a new copy.
* **Level check (soft):** more units on hexes than the player's level in a
  planning view -> ``units_over_level``. One extra is often real (Tactician's
  Crown and similar); more points at a false detection or a misread level.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from ..capture.session import atomic_write_json
from ..config import AppConfig

log = logging.getLogger(__name__)

BORROW_BELOW = 0.5
BORROW_FROM = 0.7


def _stage_key(stage: str | None) -> tuple[int, int]:
    if not stage:
        return (99, 99)
    a, b = stage.split("-")
    return int(a), int(b)


def _pick_view(boards: list[dict[str, Any]]) -> tuple[dict[str, Any], bool]:
    """The board to use for a player's round, and whether it's a combat-only pick."""
    ok = [b for b in boards if b["status"] == "ok"] or boards
    planning = [b for b in ok if b.get("combat") is False]
    if planning:
        return max(planning, key=lambda b: b["t_ns"]), False
    return max(ok, key=lambda b: b["t_ns"]), any(b.get("combat") for b in ok)


def _latest_row(status: list[dict[str, Any]], player: str) -> dict[str, Any] | None:
    for snap in sorted(status, key=lambda s: -s["t_ns"]):
        for r in snap["rows"]:
            if r["player"] == player and (r.get("health") is not None or r.get("level") is not None):
                return r
    return None


def _slot_key(u: dict[str, Any]) -> tuple[str, Any] | None:
    if u.get("cell"):
        return ("cell", u["cell"])
    if u.get("bench_slot"):
        return ("bench", u["bench_slot"])
    return None


def build_rounds(boards: list[dict[str, Any]], player_status: list[dict[str, Any]], selfs: list[dict[str, Any]],
                 rounds: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """``(player_rounds, summary)`` from export snapshots (pure: no files)."""
    by_vi = {b["view_idx"]: b for b in boards}
    stage_of_view: dict[int, str | None] = {}
    for r in rounds:
        for vi in r["views"]:
            stage_of_view[vi] = r["stage"]
    # -- one board per (round, player) ---------------------------------------------------------------
    out: list[dict[str, Any]] = []
    for r in sorted(rounds, key=lambda r: _stage_key(r["stage"])):
        per: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for vi in r["views"]:
            b = by_vi.get(vi)
            if b is not None and b["owner"]["player"]:
                per[b["owner"]["player"]].append(b)
        in_round = set(r["views"])
        status = [s for s in player_status if s["view_idx"] in in_round]
        own = sorted((s for s in selfs if s["view_idx"] in in_round and s["own_board"]), key=lambda s: -s["t_ns"])
        for player, bs in per.items():
            b, combat_only = _pick_view(bs)
            row = _latest_row(status, player)
            me = own[0] if player == "self" and own else None
            units = [{**u, "uid": "", "first_stage": None, "flags": [], "inferred_from": None} for u in b["units"]]
            level = row.get("level") if row else None
            if level is None and me is not None:
                level = me.get("level")
            flags = []
            n_board = sum(1 for u in units if u["zone"] == "board")
            on_hex = sum(1 for u in units if u.get("cell"))
            if level is not None and not combat_only and on_hex > level:
                flags.append("units_over_level")
            if combat_only:
                flags.append("combat_only")
            if len(bs) > 1:
                flags.append("several_views")
            out.append({"stage": r["stage"], "player": player, "is_self": player == "self", "view_idx": b["view_idx"],
                        "views": sorted(x["view_idx"] for x in bs), "t_s": b["t_s"], "phase": b["phase"],
                        "combat": b.get("combat"), "owner_confidence": b["owner"]["confidence"],
                        "health": row.get("health") if row else (me.get("health") if me else None), "level": level,
                        "gold": me.get("gold") if me else None, "xp": me.get("xp") if me else None,
                        "xp_max": me.get("xp_max") if me else None, "streak": me.get("streak") if me else None,
                        "board_units": n_board, "bench_units": sum(1 for u in units if u["zone"] == "bench"),
                        "units": units, "traits": b["traits"], "flags": flags})

    # -- smoothing across rounds, per player ---------------------------------------------------------
    stats = {"linked": 0, "borrowed": 0, "star_drops": 0}
    seq = 0
    by_player: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pr in out:
        by_player[pr["player"]].append(pr)
    for prs in by_player.values():
        prs.sort(key=lambda pr: _stage_key(pr["stage"]))
        orig = [{_slot_key(u): dict(u) for u in pr["units"] if _slot_key(u)} for pr in prs]   # before borrowing
        # borrowing (board hexes only), decided on the original guesses of the neighbouring rounds
        for i, pr in enumerate(prs):
            for u in pr["units"]:
                k = _slot_key(u)
                if not k or k[0] != "cell" or (u["name"] and u["confidence"] >= BORROW_BELOW):
                    continue
                top = {c["name"] for c in u["top3"]}
                for j in (i - 1, i + 1):
                    n = orig[j].get(k) if 0 <= j < len(prs) else None
                    if (n and n["name"] and n["confidence"] >= BORROW_FROM and n["source"] != "inferred"
                            and (not u["name"] or n["name"] in top)):
                        u.update(name=n["name"], champion_id=n["champion_id"], source="inferred",
                                 confidence=round(n["confidence"] * 0.8, 3), inferred_from=prs[j]["stage"])
                        u["flags"].append("borrowed")
                        stats["borrowed"] += 1
                        break
        # identity and star drops
        prev: dict[Any, dict[str, Any]] = {}
        prev_track: dict[str, dict[str, Any]] = {}
        for pr in prs:
            cur: dict[Any, dict[str, Any]] = {}
            cur_track: dict[str, dict[str, Any]] = {}
            for u in pr["units"]:
                k = _slot_key(u)
                before = prev_track.get(u["track_id"]) if u.get("track_id") else None
                if before is None and k and k in prev and prev[k]["name"] and prev[k]["name"] == u["name"]:
                    before = prev[k]
                if before is not None:
                    u["uid"], u["first_stage"] = before["uid"], before["first_stage"]
                    stats["linked"] += 1
                    if u["star"] and before["star"] and u["star"] < before["star"]:
                        u["flags"].append("star_drop")
                        stats["star_drops"] += 1
                else:
                    seq += 1
                    u["uid"] = u["track_id"] or f"r{seq:04d}"
                    u["first_stage"] = pr["stage"]
                if k:
                    cur[k] = u
                if u.get("track_id"):
                    cur_track[u["track_id"]] = u
            prev, prev_track = cur, cur_track
    out.sort(key=lambda pr: (_stage_key(pr["stage"]), not pr["is_self"], pr["player"]))
    summary = {"player_rounds": len(out), "rounds": len(rounds), "players": len(by_player),
               "units": sum(len(pr["units"]) for pr in out), **stats,
               "over_level": sum("units_over_level" in pr["flags"] for pr in out),
               "combat_only": sum("combat_only" in pr["flags"] for pr in out)}
    return out, summary


def run_build(session_dir: Path, cfg: AppConfig, progress: Callable[[int, int, str], None] | None = None
              ) -> dict[str, Any]:
    """The pipeline's ``build`` stage: ``views/build.json`` + the SQLite database."""
    from ..store.db import Database
    from ..store.export import collect
    from ..store.models import PlayerRound

    t = time.perf_counter()
    if progress:
        progress(0, 2, "building rounds")
    c = collect(session_dir, cfg)
    prs, summary = build_rounds(c.boards, c.player_status, c.selfs, c.rounds)
    prs = [PlayerRound.model_validate(pr).model_dump(mode="json") for pr in prs]
    atomic_write_json(session_dir / "views" / "build.json", {"session_id": session_dir.name, "summary": summary,
                                                              "player_rounds": prs})
    if progress:
        progress(1, 2, "writing the database")
    Database(cfg).write_session(session_dir.name, c.manifest, c.rounds, prs, c.t0)
    summary["duration_s"] = round(time.perf_counter() - t, 2)
    log.info("build %s: %s", session_dir.name, {k: v for k, v in summary.items()})   # counts only
    return summary
