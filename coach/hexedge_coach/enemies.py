"""Per-enemy breakdown (user request 2026-11-29): what each opponent plays, their tempo, and what it means
for you. Only what the game doesn't show at a glance: no raw HP or level (the player list has them).

Per opponent, from their last scouted board and the player list:

* **Comp:** MetaTFT's nearest comps to their board (cosine, as for yours) with the runner-ups, so a
  board that's still between two lines says so; the comp's plan (reroll level or fast 8/9) and the
  carry items they already have.
* **Tempo:** three signals, each scaled to -1..+1 and averaged:
  - level against the usual level for this round (their comp's curve when the match is clear, else
    MetaTFT's average over all comps): ±0.75 levels = ±1;
  - board strength: percentile of their board value against your recorded games at this stage;
  - streak: ±4 = ±1.
  ``fast`` above +0.3, ``greedy`` below -0.3, else ``on curve``; ``rerolling`` when their comp is a
  reroll comp and they sit at its reroll level before stage 5.
* **State:** ``bleeding`` (lose streak of 3+ or ≤ 2 lives), ``streaking`` (win streak of 3+), else
  ``stable``; plus HP lost over the last 3 rounds.
* **For you:** units they hold that you hold or need (contest), how your comp's average place moves
  when theirs is in the lobby (MetaTFT ``counters``, + is worse for you), and when their comp usually
  spikes (its roll round and level, against their level now).
* **Freshness:** every board says how many rounds ago it was scouted; older than 3 rounds is "stale".
* **Augments** (user request 2026-11-29, :mod:`.augments`): a trait or hero augment says what they're
  building before the board does: the nearest comps are re-ranked by board similarity + ``AUG_CLASS`` ×
  how strongly the augment points at each (a crown with a half-built board is a clear read); their
  lean (reroll / fast 8-9) comes from their augments; in stages 2-3 econ vs combat augments are a fourth
  tempo signal; an augment pointing at your comp counts as contest; augment spikes still to come
  (Epic Rolldown's rolls at 8, Time Skip's XP, Golden Egg's hatch) are listed; and combat augments add
  to their board's strength like an item.
"""

from __future__ import annotations

import statistics
from typing import Any

from . import advice, comps
from . import augments as A
from .lobby import Baseline, streak_of, strength, usual_level
from .meta import Comp, Meta
from .strength import ratio_label
from .state import GameState, Player, rounds_between, stage_key, stage_num

STALE_ROUNDS = 3
CLEAR_MATCH = 0.5          # similarity from which a comp's own curve is used for the level signal
AUG_CLASS = 0.25           # weight of an augment pointing at a comp, next to board similarity


def _clip(x: float) -> float:
    return max(-1.0, min(1.0, x))


def hp_lost(p: Player, stage: str | None, rounds: int = 3) -> int | None:
    """HP lost over the last ``rounds`` rounds (by stage number, from the player-list readings)."""
    pts = sorted(((s, h) for s, h in p.hp_by_round.items() if stage_key(s)), key=lambda x: stage_key(x[0]))
    if len(pts) < 2 or stage_key(stage) is None:
        return None
    now = pts[-1][1]
    before = [h for s, h in pts if (rounds_between(s, stage) or 0) >= rounds]
    ref = before[-1] if before else pts[0][1]
    return max(0, ref - now)


def tempo(m: Meta, p: Player, stage: str | None, comp: Comp | None, sim: float, pct: float | None,
          streak: int, prof: A.Profile | None = None) -> dict[str, Any]:
    parts, drivers = [], []
    lvl = p.level
    usual = None
    if comp is not None and sim >= CLEAR_MATCH:
        usual = advice.usual_level_at(comp, stage)
        src = f"{comp.name}'s curve"
    if usual is None:
        usual = usual_level(m, stage)
        src = "the usual level"
    level_delta = None
    if lvl and usual is not None:
        level_delta = round(lvl - usual, 1)
        parts.append(_clip(level_delta / 0.75))
        drivers.append(f"level {'+' if level_delta >= 0 else ''}{level_delta:g} vs {src} at {stage}")
    if pct is not None:
        parts.append((pct - 50) / 50)
        drivers.append(f"board at percentile {pct:.0f} of your recorded games in stage {stage_num(stage)}")
    if streak:
        parts.append(_clip(streak / 4))
        drivers.append(f"{abs(streak)}-round {'win' if streak > 0 else 'lose'} streak")
    if prof is not None and prof.augs and (stage_num(stage) or 9) <= 3:
        c = prof.counts()
        if c["econ"] or c["combat"]:
            parts.append(_clip((c["combat"] - c["econ"]) / max(1, c["known"])))
            drivers.append(f"augments: {c['econ']} econ, {c['combat']} combat")
    score = statistics.fmean(parts) if parts else None
    label = None
    if score is not None:
        label = "fast" if score > 0.3 else "greedy" if score < -0.3 else "on curve"
    if (comp is not None and sim >= CLEAR_MATCH and comp.reroll_level and lvl == comp.reroll_level
            and (stage_num(stage) or 9) <= 4):
        label = "rerolling"
        drivers.append(f"{comp.name} rerolls at level {comp.reroll_level}")
    return {"label": label, "score": None if score is None else round(score, 2), "level_delta": level_delta,
            "drivers": drivers}


def spike(c: Comp | None, p: Player, stage: str | None) -> dict[str, Any] | None:
    """When their comp usually spends: its roll round and level, against their level and the round."""
    if c is None:
        return None
    rr = advice.roll_round(c)
    lvl = c.reroll_level or c.main_level
    if rr is None:
        return None
    away = rounds_between(stage, rr)
    if c.reroll_level and p.level and p.level > lvl:
        status = "past"                # a reroll comp that has levelled on: its slow roll is over
    elif p.level and p.level >= lvl and away is not None and away <= 0:
        status = "spending"            # at its roll level, past its roll round: rolling or done
    elif away is not None and away <= 0:
        status = "late"                # its round has passed but they're below its level
    else:
        status = "coming"
    return {"round": rr, "level": lvl, "in": away, "status": status,
            "kind": "slow roll" if c.reroll_level else "rolldown"}


def breakdown(m: Meta, st: GameState, base: Baseline, mine: comps.Held, my_comp: Comp | None,
              need: set[str]) -> dict[str, Any]:
    """Every opponent, alive first in player-list order. ``need``: unit ids your comp still wants."""
    stage = st.stage
    dmg, _ = base.damage_per_loss(stage)
    rows = []
    fresh_values = []
    for name, p in st.players.items():
        if name == "self" or p.teammate:        # your Double Up teammate has the Duo tab
            continue
        bv = strength(m, p)
        age = rounds_between(p.board.stage, stage) if p.board and p.board.stage else None
        if bv and bv.get("strength") and (age is None or age <= STALE_ROUNDS) and p.alive:
            fresh_values.append((name, bv["strength"]))
        rows.append((name, p, bv, age))
    # strongest boards by fighting strength (2026-12-05; was gold value)
    order = {n: i + 1 for i, (n, _) in enumerate(sorted(fresh_values, key=lambda x: -x[1]))}
    mine_s = strength(m, st.me)
    my_strength = mine_s["strength"] if mine_s else None

    out = []
    for name, p, bv, age in rows:
        h = comps.held(m, p.board.units, p.board.traits) if p.board else None
        prof = A.profile(m, p)
        cands: list[dict[str, Any]] = []
        top: Comp | None = None
        sim = 0.0
        if h and h.board:
            nn = comps.nearest(m, comps.encode(m, h.board, comps.trait_counts(m, p.board.traits)), 8)
            if prof.augs:      # their augments break ties between lines the board alone can't tell apart
                nn = sorted(nn, key=lambda cs: -(cs[1] + AUG_CLASS * A.points_to(m, cs[0], prof)))
            nn = nn[:3]
            cands = [{"comp_id": c.id, "name": c.name, "similarity": round(s, 2), "avg": round(c.avg, 2),
                      "augment": A.points_to(m, c, prof) >= 0.3}
                     for c, s in nn]
            if nn:
                top, sim = nn[0]
        pct = base.board_percentile(p.board.stage, bv["value"]) if bv and p.board else None
        streak = streak_of(p, m.pve_rounds)
        lives = round(p.hp / dmg, 1) if p.hp is not None and dmg else None
        tm = tempo(m, p, stage, top, sim, pct, streak, prof) if p.alive else {"label": None, "score": None,
                                                                         "level_delta": None, "drivers": []}
        state = ("dead" if not p.alive else "bleeding" if streak <= -3 or (lives is not None and lives <= 2)
                 else "streaking" if streak >= 3 else "stable")
        contest = []
        if h:
            for uid, n in sorted(h.copies.items(), key=lambda kv: -kv[1]):
                if uid in mine.copies or uid in need:
                    contest.append({**comps._brief(m, uid), "copies": n, "yours": mine.copies.get(uid, 0),
                                    "needed": uid in need})
        aug_contest = [a.name for a in prof.augs
                       if my_comp is not None and A.points_to(m, my_comp, A.Profile([a], A.Effects())) >= 0.3]
        style = prof.style()
        lean = max(style, key=style.get) if style else None
        clear = bool(cands) and (sim >= CLEAR_MATCH and (len(cands) < 2 or sim - cands[1]["similarity"] >= 0.05))
        if cands and not clear and cands[0].get("augment") and sim >= 0.35:
            clear = True                    # a half-built board plus a trait / hero augment for it
        carries = []
        if p.board and top is not None:
            ub = comps.unit_brief(m, p.board.units, p.board.traits)
            carries = [u for u in sorted(ub, key=lambda u: (-len(u["items"]), -(u["cost"] or 0)))
                       if u["items"] and u["zone"] == "board"][:2]
        out.append({
            "player": name, "position": p.position, "alive": p.alive, "lives": lives,
            "hp_lost_3": hp_lost(p, stage), "streak": streak, "state": state,
            "board_stage": p.board.stage if p.board else None, "rounds_ago": age,
            "stale": age is not None and age > STALE_ROUNDS,
            "units": comps.unit_brief(m, p.board.units, p.board.traits) if p.board else [],
            "board_value": bv["value"] if bv else None, "percentile": pct,
            "strength": bv["strength"] if bv else None, "fight": bv["fight"] if bv else None,
            "strength_rank": order.get(name), "of": len(order),
            # their fighting strength over yours (1.3 = 30 % stronger) and in words
            "vs_you": None if not my_strength or not bv or not bv.get("strength") else round(bv["strength"] / my_strength, 2),
            "vs_you_label": None if not my_strength or not bv or not bv.get("strength")
            else ratio_label(bv["strength"] / my_strength),
            "team": p.team,
            "comp": cands[0] if cands else None, "alternatives": cands[1:],
            "clear": clear,
            "plan": None if top is None else {"reroll_level": top.reroll_level, "main_level": top.main_level},
            "carries": carries, "tempo": tm, "spike": spike(top if clear else None, p, stage),
            "contest": contest,
            "matchup": None if my_comp is None or top is None or not clear
            else {"comp": my_comp.name, "place_change": round(my_comp.counters.get(top.id, 0.0), 2),
                  "same": top.id == my_comp.id},
            "augments": prof.brief(m), "aug_contest": aug_contest, "lean": lean,
            "aug_power": bv["aug_power"] if bv else None,
            "aug_spikes": A.spikes(m, prof, p, stage) if p.alive else [],
        })
    out.sort(key=lambda r: (not r["alive"], r["position"] or 99, r["player"]))

    # the lobby in one line each: comps played by more than one opponent, and the tempo mix
    by_comp: dict[str, list[str]] = {}
    for r in out:
        if r["alive"] and r["comp"] and r["clear"]:
            by_comp.setdefault(r["comp"]["name"], []).append(r["player"])
    mix: dict[str, int] = {}
    for r in out:
        if r["alive"] and r["tempo"]["label"]:
            mix[r["tempo"]["label"]] = mix.get(r["tempo"]["label"], 0) + 1
    return {"players": out, "shared_comps": {c: ps for c, ps in by_comp.items() if len(ps) > 1},
            "tempo_mix": mix, "my_comp": my_comp.name if my_comp else None, "stage": stage,
            "my_strength": my_strength, "mode": st.mode}
