"""Looking ahead: the next round's state, round timers on your comp's curve, a gold projection, and the
cheapest way to a 3★ 4- or 5-cost.

* **Next round, not now** (user decision 2026-11-29): reads come from scouting at the END of a round,
  so by the time the coach speaks that round's planning is over. :func:`forecast` moves your state to
  the start of the next round (+ income, + 2 passive XP, levelling up if that crosses the bar) and every
  call (decision, timers, 3★ planner, look-for odds) is made for that round. This round's fight
  result isn't known, so HP and streak stay as read and PvP win gold isn't added.
* **Timers** (user request 2026-11-29): the next level step and the rolldown of the comp you're
  playing (your locked comp, else the best one), from MetaTFT's usual level per round (``levels``) and
  the level it rolls at most (``rerolls``). Rounds are counted from the round you were read in, so
  ``in == 1`` is the next round. A step whose round has already come is due next round.
  Without a comp the standard curve is used (4 @ 2-1, 5 @ 2-5, 6 @ 3-2, 7 @ 4-1, 8 @ 4-2, 9 @ 5-1).
* **Gold projection:** 5 a round, interest 1 per 10 up to 5, and the streak bonus from MetaTFT's
  table at your current streak. PvP win gold and gold from orbs aren't counted, so it's a floor.
* **Augments** (user request 2026-11-29, :mod:`.augments`): your augments' gold, XP and free rolls per
  round or stage, interest changes, cheaper or bigger XP buys, rolls or gold for reaching a level,
  Prismatic Ticket's refunded rolls and Time Skip's shop pause all go into the projection, the timers
  and the 3★ planner. Free rolls you already hold can't be read, so only those still to come count.
* **3★ planner:** for each 4- or 5-cost you hold (and any you add), the expected gold to find the
  missing copies when you roll at your level or after buying levels. Shop odds per level, copies left
  (pool minus every copy seen on any board) and the rest of the same cost's pool give the chance per
  slot; each copy is a geometric wait on a shop with at least one copy. The expected total is XP gold +
  2 × rolls + the copies' cost; the chance to make it on next round's gold is simulated (4,000 runs,
  fixed seed, so it doesn't flicker between pushes).
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Iterable

import numpy as np

from .augments import Effects
from .comps import Held, lobby_copies, pool_left
from .meta import Comp, Meta
from .state import GameState, rounds_between, stage_key

ROUND_XP = 2
ROLL_COST = 2
STANDARD_CURVE = [("2-1", 4), ("2-5", 5), ("3-2", 6), ("4-1", 7), ("4-2", 8), ("5-1", 9)]
SIMS = 4000
STAR3 = 9


def upcoming(m: Meta, after: str | None, n: int) -> list[tuple[str, str]]:
    """The next ``n`` rounds after ``after`` as (round id, type)."""
    k = stage_key(after)
    ordered = [r for s in sorted(m.rounds) for r in m.rounds[s]]
    return [r for r in ordered if k is None or stage_key(r[0]) > k][:n]


def xp_between(m: Meta, level: int, xp: int | None, target: int, xp_max: int | None = None) -> int:
    """XP from ``level`` (+``xp`` into it) to ``target``."""
    if target <= level:
        return 0
    need = (xp_max or m.xp_to_next.get(level, 0)) - (xp or 0)
    for lv in range(level + 1, target):
        need += m.xp_to_next.get(lv, 0)
    return max(0, need)


NO_AUG = Effects()


def xp_gold(need_xp: float, ef: Effects = NO_AUG) -> int:
    """Gold to buy ``need_xp`` XP (4 gold for 4 XP; Level Up! and Upward Mobility change both sides)."""
    g, x = ef.xp_buy()
    return g * math.ceil(max(0, need_xp) / x)


def income(m: Meta, gold: int, streak: int | None, ef: Effects = NO_AUG) -> int:
    s = min(6, abs(streak or 0))
    return 5 + ef.interest(gold) + (m.streak_gold.get(s, 0) if s else 0)


def first_of_stage(m: Meta, rid: str | None) -> bool:
    k = stage_key(rid)
    return k is not None and bool(m.rounds.get(k[0])) and m.rounds[k[0]][0][0] == rid


def round_gain(m: Meta, ef: Effects, rid: str, typ: str, gold: int, streak: int | None,
               interest_est: float = 0.0) -> tuple[int, float, float]:
    """(gold, XP, free rolls) arriving with round ``rid`` (passive income included)."""
    pvp = typ in ("combat", "augment")
    first = first_of_stage(m, rid)
    g = (income(m, gold, streak, ef) + ef.gold_round + (ef.gold_pvp if pvp else 0) + (ef.gold_stage if first else 0)
         + (ef.gold_carousel if typ == "carousel" else 0))
    if ef.capital_gains and ef.capital_gains[0] == rid:
        g += interest_est * ef.capital_gains[1]
    xp = ROUND_XP + (ef.xp_pvp if pvp else 0) + (ef.xp_stage if first else 0)
    xp += sum(v for last, v in ef.xp_until if stage_key(rid) <= stage_key(last))
    xp += sum(v for r, v in ef.xp_at if r == rid)
    rolls = ef.rolls_round + (ef.rolls_stage if first else 0)
    if ef.invested and gold > 50:
        rolls += (min(gold, 80) - 50) // 10
    return int(round(g)), xp, rolls


def level_rewards(ef: Effects, old: int, new: int) -> tuple[float, float]:
    """(gold, free rolls) for levelling from ``old`` to ``new``."""
    g = r = 0.0
    for lv in range(old + 1, new + 1):
        g += ef.gold_at_level.get(lv, 0) + ef.gold_per_level
        r += ef.rolls_at_level.get(lv, 0) + ef.rolls_per_level + (lv if ef.rolls_level_plus else 0)
    return g, r


def free_xp(m: Meta, ef: Effects, stage: str | None, n: int) -> float:
    """XP that arrives on its own over the ``n`` rounds after ``stage``."""
    return sum(round_gain(m, ef, r, t, 0, 0)[1] for r, t in upcoming(m, stage, n))


def shop_off(ef: Effects, rid: str | None) -> bool:
    return bool(ef.shop_off_until and stage_key(rid) and stage_key(rid) <= stage_key(ef.shop_off_until))


def effect_chips(ef: Effects) -> list[dict[str, Any]]:
    """Your augments' standing effects in a few words each (numbers, no prose)."""
    out = []
    if ef.no_interest:
        out.append({"k": "gold", "v": "no interest"})
    elif ef.interest_cap != 5:
        out.append({"k": "gold", "v": f"interest max {ef.interest_cap}"})
    g = ef.gold_round + ef.gold_pvp
    if g:
        out.append({"k": "gold", "v": f"+{g:g} gold/round"})
    if ef.gold_stage:
        out.append({"k": "gold", "v": f"+{ef.gold_stage:g} gold/stage"})
    if ef.xp_pvp:
        out.append({"k": "xp", "v": f"+{ef.xp_pvp:g} XP/round"})
    if ef.xp_stage:
        out.append({"k": "xp", "v": f"+{ef.xp_stage:g} XP/stage"})
    for last, v in ef.xp_until:
        out.append({"k": "xp", "v": f"+{v:g} XP/round to {last}"})
    for r, v in ef.xp_at:
        out.append({"k": "xp", "v": f"+{v:g} XP at {r}"})
    gb, xb = ef.xp_buy()
    if (gb, xb) != (4, 4):
        out.append({"k": "xp", "v": f"{gb} gold → {xb} XP"})
    if ef.rolls_round:
        out.append({"k": "rolls", "v": f"{ef.rolls_round:g} free roll{'s' if ef.rolls_round != 1 else ''}/round"})
    if ef.rolls_stage:
        out.append({"k": "rolls", "v": f"{ef.rolls_stage:g} free rolls/stage"})
    if ef.roll_refund:
        out.append({"k": "rolls", "v": f"roll ≈ {ef.roll_cost:.1f} gold"})
    for lv, n in sorted(ef.rolls_at_level.items()):
        out.append({"k": "rolls", "v": f"{n:g} rolls at {lv}"})
    for lv, n in sorted(ef.gold_at_level.items()):
        out.append({"k": "gold", "v": f"+{n:g} gold at {lv}"})
    if ef.rolls_per_level or ef.rolls_level_plus:
        out.append({"k": "rolls", "v": "rolls per level"})
    if ef.capital_gains:
        out.append({"k": "gold", "v": f"stored interest at {ef.capital_gains[0]}"})
    if ef.shop_off_until:
        out.append({"k": "shop", "v": f"shop off to {ef.shop_off_until}"})
    if ef.no_3star:
        out.append({"k": "star", "v": "no 3★"})
    return out


def curve(c: Comp | None) -> tuple[list[tuple[str, int]], str]:
    if c is not None and c.levels:
        steps = sorted(c.levels, key=lambda x: (stage_key(x[0]) or (0, 0), x[1]))
        return [(r, lv) for r, lv in steps if stage_key(r)], "comp"
    return list(STANDARD_CURVE), "standard"


def roll_plan(c: Comp | None) -> tuple[str | None, int | None, str]:
    """(round, level, kind) of the comp's main spend: a slow roll for reroll comps, else the rolldown."""
    if c is None:
        return "4-2", 8, "rolldown"
    lvl = c.reroll_level or c.main_level
    rr = next((s for s, lv in sorted(c.levels, key=lambda x: stage_key(x[0]) or (0, 0)) if lv >= lvl), None)
    return rr, lvl, "slow_roll" if c.reroll_level else "rolldown"


def round_type(m: Meta, rid: str | None) -> str:
    k = stage_key(rid)
    if k is None:
        return "combat"
    return next((t for r, t in m.rounds.get(k[0], []) if r == rid), "combat")


def forecast(m: Meta, st: GameState, ef: Effects = NO_AUG) -> tuple[GameState, dict[str, Any] | None]:
    """Your state at the start of the next round, and what changed. Unchanged state (and None) when the
    round or the game's end makes a forecast meaningless."""
    if st.ended or stage_key(st.stage) is None:
        return st, None
    nxt = upcoming(m, st.stage, 1)
    if not nxt:
        return st, None
    fc = dataclasses.replace(st)
    fc.stage = nxt[0][0]
    # rounds from the round your gold/XP were read in to the target round, by stage number: usually 1;
    # 2 when your HUD was read a round before the latest (scouting-only) read; never more per capture
    read_in = st.self_stage if stage_key(st.self_stage) else st.stage
    steps = max(1, rounds_between(read_in, fc.stage) or 1)
    rounds = upcoming(m, read_in, steps) if stage_key(read_in) else []
    rounds = rounds or [(fc.stage, nxt[0][1])]
    g = st.gold
    xp_gain = rolls = 0.0
    for rid, typ in rounds:
        gg, gx, gr = round_gain(m, ef, rid, typ, g or 0, st.streak)
        xp_gain, rolls = xp_gain + gx, rolls + gr
        if g is not None:
            g += gg
    level, xp, xm = st.level or st.me.level, st.xp, st.xp_max
    up = False
    start = level
    if level is not None and xp is not None:
        xp += int(round(xp_gain))
        xm = xm or m.xp_to_next.get(level, 0)
        while xm and xp >= xm and level < 10:
            xp, level, up = xp - xm, level + 1, True
            xm = m.xp_to_next.get(level, 0)
        if up:
            rg, rr = level_rewards(ef, start, level)
            rolls += rr
            if g is not None:
                g += int(rg)
    inc = None if st.gold is None else g - st.gold
    fc.gold = g
    fc.level, fc.xp, fc.xp_max = level, xp, xm
    fc.self_stage = fc.stage
    return fc, {"from": st.stage, "round": fc.stage, "type": nxt[0][1], "gold": fc.gold, "income": inc,
                "gold_now": st.gold, "level": level, "xp": xp, "xp_max": xm, "levelled": up,
                "read_in": read_in, "rounds": steps,
                "xp_gain": int(round(xp_gain)) if st.xp is not None else None,
                "free_rolls": int(rolls), "shop_off": shop_off(ef, fc.stage), "effects": effect_chips(ef)}


def timers(m: Meta, st: GameState, c: Comp | None, horizon: int = 9, ef: Effects = NO_AUG) -> dict[str, Any] | None:
    """Timers from ``st`` = the forecast for the next round (round index 0 of the track)."""
    level = st.level or st.me.level
    stage = st.stage
    if level is None or stage_key(stage) is None:
        return None
    gold = st.gold if st.gold is not None else 0
    steps, source = curve(c)
    rr, rlvl, rkind = roll_plan(c)
    rounds = [(stage, round_type(m, stage))] + upcoming(m, stage, horizon - 1)

    # the next step above your level; one whose round has come is due next round
    nxt = next(((r, lv) for r, lv in steps if lv > level), None)
    level_ev = None
    if nxt is not None:
        r, lv = nxt
        away = max(0, rounds_between(stage, r) or 0)
        need = xp_between(m, level, st.xp, lv, st.xp_max)
        level_ev = {"target": lv, "round": r if away else stage, "in": away + 1, "next": away == 0, "xp": need,
                    "gold": xp_gold(need - free_xp(m, ef, stage, away), ef), "behind": stage_key(r) < stage_key(stage),
                    "curve_round": r}

    g, lv_proj, xp_bought = gold, level, 0.0
    free = 0.0                      # XP that came on its own since round 0
    rolls = 0.0                     # free rolls collected from round 0 on (augments)
    stored = 0.0                    # Capital Gains: interest stored from now on
    pending = None
    roll_past = rr is not None and stage_key(rr) <= stage_key(stage)
    roll_ev = None
    track = []
    for i, (rid, typ) in enumerate(rounds):
        evs = []
        if i:
            gg, gx, gr = round_gain(m, ef, rid, typ, g, st.streak, stored)
            if ef.capital_gains and stage_key(rid) < stage_key(ef.capital_gains[0]):
                stored += ef.interest(g)
            if ef.capital_gains and rid == ef.capital_gains[0] and stored:
                evs.append({"kind": "aug", "label": f"+{int(stored * ef.capital_gains[1])} stored"})
            g, free, rolls = g + gg, free + gx, rolls + gr
            for r, v in ef.xp_at:
                if r == rid:
                    evs.append({"kind": "aug", "label": f"+{v:g} XP"})
        # passive XP may carry you up a level on its own
        while lv_proj < 10 and xp_between(m, level, st.xp, lv_proj + 1, st.xp_max) <= free + xp_bought:
            rg, rr_ = level_rewards(ef, lv_proj, lv_proj + 1)
            g, rolls, lv_proj = g + int(rg), rolls + rr_, lv_proj + 1
        # steps on the curve at this round, or (next round) every step whose round has already come
        targets = [lv for r, lv in steps if lv > lv_proj and (r == rid or (i == 0 and stage_key(r) < stage_key(stage)))]
        if pending is not None:
            targets.append(pending)
        if targets:
            t = max(targets)
            need = xp_between(m, level, st.xp, t, st.xp_max) - free - xp_bought
            cost = xp_gold(need, ef)
            if cost <= g:
                g -= cost
                xp_bought += cost / ef.xp_buy()[0] * ef.xp_buy()[1]
                rg, rr_ = level_rewards(ef, lv_proj, t)
                g, rolls = g + int(rg), rolls + rr_
                lv_proj, pending = t, None
                bonus = ef.rolls_at_level.get(t, 0) + ef.gold_at_level.get(t, 0)
                evs.append({"kind": "level", "label": f"Lvl {t}", "gold": cost, "aug": bool(bonus)})
            else:
                pending = t
        if shop_off(ef, rid):
            evs.append({"kind": "aug", "label": "Shop off"})
        elif roll_ev is None and rlvl is not None and lv_proj >= rlvl and (rr == rid or roll_past):
            roll_ev = {"round": rid, "in": i + 1, "next": i == 0, "level": rlvl, "kind": rkind, "gold_then": g,
                       "free_rolls": int(rolls), "curve_round": rr, "late": roll_past and i == 0 and rr != rid}
            evs.append({"kind": "roll", "label": "Slow roll" if rkind == "slow_roll" else "Roll", "gold": g,
                        "free_rolls": int(rolls)})
        if rid in m.augment_rounds or typ == "augment":
            evs.append({"kind": "augment", "label": "Augment"})
        if typ == "carousel":
            evs.append({"kind": "carousel", "label": "Carousel"})
        track.append({"round": rid, "type": typ, "in": i + 1, "next": i == 0, "gold": g, "level": lv_proj,
                      "free_rolls": int(rolls), "events": evs})

    if roll_ev is None and rr is not None:        # further out than the track: still say when
        away = rounds_between(stage, rr) or 0
        # past its round but not at its level yet: it waits for the level, not for a round
        roll_ev = {"round": rr, "in": away + 1 if away > 0 else None, "next": False, "level": rlvl, "kind": rkind,
                   "gold_then": None, "beyond": True, "waits_for_level": away <= 0, "curve_round": rr}

    def first(kind: str) -> dict[str, Any] | None:
        t = next((t for t in track if any(e["kind"] == kind for e in t["events"])), None)
        return {"round": t["round"], "in": t["in"], "next": t["next"]} if t else None

    return {"comp": c.name if c else None, "source": source, "round": stage, "level": level_ev, "roll": roll_ev,
            "augment": first("augment"), "carousel": first("carousel"), "track": track,
            "income_next": income(m, gold, st.streak, ef), "curve": steps, "effects": effect_chips(ef)}


# ---------------------------------------------------------------------------
# 3★ planner
# ---------------------------------------------------------------------------

def _hit_probs(odds: float, left: int, tier_left: int, need: int) -> list[float]:
    """Chance per roll (5 slots) to see at least one copy, for each copy still missing."""
    out = []
    for j in range(need):
        lj, tj = left - j, tier_left - j
        p = odds * lj / tj if tj > 0 and lj > 0 else 0.0
        out.append(1 - (1 - p) ** 5)
    return out


def star3_cost(m: Meta, uid: str, have: int, gold: int, level: int, xp: int | None, xp_max: int | None,
               seen: dict[str, int], open_units: set[str], sims: int = SIMS, ef: Effects = NO_AUG,
               free_rolls: float = 0.0) -> dict[str, Any]:
    """``free_rolls``: free rolls you'll have next round from augments (level-up rolls are added per level);
    a roll costs ``ef.roll_cost`` on average (Prismatic Ticket)."""
    u = m.units[uid]
    need = max(0, STAR3 - have)
    left = pool_left(m, uid, seen)
    tier = [x for x in m.units.values() if x.tier == u.tier and (not x.unlock or x.id in open_units)]
    tier_left = sum(pool_left(m, x.id, seen) for x in tier)
    out: dict[str, Any] = {"id": uid, "unit": u.name, "cost": u.cost, "copies": have, "need": need, "left": left,
                           "tier_left": tier_left, "levels": [], "best": None, "best_chance": None}
    if need == 0:
        out["status"] = "done"
        return out
    if ef.no_3star:
        out["status"] = "blocked"
        out["note"] = "no 3★ with Duplicator Deal"
        return out
    if u.unlock and uid not in open_units:
        out["status"] = "locked"
        out["note"] = f"locked: {u.unlock.get('condition') or 'quest'}"
        return out
    if left < need:
        out["status"] = "impossible"
        out["note"] = f"only {left} left in the pool, {need} needed"
        return out
    rng = np.random.default_rng(9)
    for lv in range(max(1, level), min(10, level + 3) + 1):
        odds = m.odds(lv)[u.tier - 1]
        if odds <= 0:
            continue
        q = np.asarray(_hit_probs(odds, left, tier_left, need))
        if (q <= 0).any():
            continue
        lg = xp_gold(xp_between(m, level, xp, lv, xp_max), ef)
        rg, rr = level_rewards(ef, level, lv)              # gold and rolls for the levels bought
        free = free_rolls + rr
        buy = need * u.cost
        rolls = rng.geometric(q, size=(sims, need)).sum(axis=1)
        paid = np.maximum(0.0, rolls - free) * ef.roll_cost      # gold spent on rolls, per run
        exp_rolls = float((1 / q).sum())
        chance = float((paid <= gold + rg - lg - buy).mean()) if gold + rg - lg - buy >= 0 else 0.0
        out["levels"].append({"level": lv, "xp_gold": lg, "buy_gold": buy, "rolls": round(exp_rolls, 1),
                              "free_rolls": int(free), "level_gold": int(rg),
                              "gold": round(lg + buy + float(paid.mean()) - rg),
                              "gold_p50": int(lg + buy + np.quantile(paid, 0.5) - rg),
                              "gold_p80": int(lg + buy + np.quantile(paid, 0.8) - rg),
                              "chance_now": round(chance, 3), "odds": odds})
    if out["levels"]:
        best = min(out["levels"], key=lambda r: r["gold"])
        bc = max(out["levels"], key=lambda r: (r["chance_now"], -r["gold"]))
        out["best"], out["best_chance"] = best["level"], bc["level"]
        out["status"] = "ok"
        out["note"] = (f"cheapest on average: level {best['level']}, ~{best['gold']} gold"
                       + (f" ({best['xp_gold']} of it XP)" if best["xp_gold"] else "")
                       + f"; with your {gold} gold: {bc['chance_now']:.0%} at level {bc['level']}")
    else:
        out["status"] = "no_odds"
        out["note"] = f"{u.cost}-costs don't show up at levels {level}–{min(10, level + 3)}"
    return out


def three_star(m: Meta, st: GameState, mine: Held, open_units: set[str], watch: Iterable[str] = (),
               ef: Effects = NO_AUG, free_rolls: float = 0.0) -> dict[str, Any]:
    """3★ plans for held 4/5-costs (and ``watch``: unit ids you added), most copies first."""
    seen, per = lobby_copies(m, st)
    level = st.level or st.me.level or 1
    gold = st.gold if st.gold is not None else 0
    held_ids = [u for u in mine.copies if u in m.units and m.units[u].cost >= 4 and mine.copies[u] < STAR3]
    held_ids.sort(key=lambda u: (-mine.copies[u], -m.units[u].cost))
    watch = [u for u in watch if u in m.units and u not in held_ids]
    rows = []
    for uid in held_ids + watch:
        r = star3_cost(m, uid, mine.copies.get(uid, 0), gold, level, st.xp, st.xp_max, seen, open_units,
                       ef=ef, free_rolls=free_rolls)
        r["watched"] = uid in watch
        r["holders"] = sorted(({"player": n, "copies": c[uid]} for n, c in per.items()
                               if c.get(uid) and st.players[n].alive), key=lambda x: -x["copies"])
        rows.append(r)
    return {"units": rows, "gold": gold, "level": level, "round": st.stage,
            "pickable": sorted(({"id": u.id, "unit": u.name, "cost": u.cost} for u in m.units.values() if u.cost >= 4),
                               key=lambda x: (x["cost"], x["unit"]))}
