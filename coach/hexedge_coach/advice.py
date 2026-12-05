"""Roll / level advice (design/coach.md §3.4): one recommendation per planning phase, with its reasons.

The state passed in is the coach's forecast for the NEXT round (:func:`.plan.forecast`): reads come
from scouting at the end of a round, so every call is made for the round that starts next.

Inputs: your gold, level and XP; lives (HP ÷ the damage a loss costs at this stage); where your board
ranks in the lobby; the lobby's tempo; and your best comp's MetaTFT profile: its usual level per round,
the level it rolls at most (``rerolls``), and the gold you need to hit its next key upgrade.

Kinds: ``all_in`` (roll to ~0), ``roll`` (roll to ~N), ``slow_roll`` (roll the gold above N),
``level`` (level this round, roll the next), ``greed`` (hold, you're ahead), ``hold`` (stay on the curve).

Your augments (:mod:`.augments`) change the numbers and some calls:

* the gold worth banking is the interest cap × 10 (50; 100 with Hedge Fund, 70 with Investment
  Strategy II, 80 with Invested+ for its rolls); with no interest (Hustler, Going Long) nothing is worth
  banking, so idle gold goes into levels or rolls;
* XP costs follow Level Up! / Upward Mobility; free rolls still to come are named in roll calls;
* a level that pays out (Epic Rolldown's rolls at 8, Max Build's at 9, Late Game Specialist's gold at 9)
  is called as soon as your comp's curve reaches it within two rounds;
* while Time Skip has your shop off there's no roll call.
"""

from __future__ import annotations

import math
from typing import Any

from .augments import Effects
from .comps import COPIES, Held, lobby_copies, shop_odds
from .meta import Comp, Meta
from .plan import NO_AUG, shop_off, upcoming
from .state import GameState, rounds_between, stage_key

XP_PER_BUY = 4          # 4 gold buys 4 XP
ROLL_COST = 2


def roll_round(c: Comp) -> str | None:
    """The round this comp usually reaches the level it rolls at most."""
    lvl = c.reroll_level or c.main_level
    for s, lv in c.levels:
        if lv >= lvl:
            return s
    return None


def usual_level_at(c: Comp, stage: str | None) -> int | None:
    k = stage_key(stage)
    if k is None or not c.levels:
        return None
    lvl = c.levels[0][1] - 1
    for s, lv in c.levels:
        if stage_key(s) <= k:
            lvl = lv
    return lvl


def next_level_round(c: Comp, stage: str | None) -> tuple[str, int] | None:
    k = stage_key(stage)
    for s, lv in c.levels:
        if k is None or stage_key(s) > k:
            return s, lv
    return None


def key_upgrade(m: Meta, c: Comp, mine: Held, level: int, st: GameState, open_units: set[str]) -> dict[str, Any] | None:
    """The comp's most important unit that's short of its usual star, and the gold to hit it at ``level``."""
    seen, _ = lobby_copies(m, st)
    best = None
    for uid, s in sorted(c.unit_stats.items(), key=lambda x: -x[1].get("pcnt", 0)):
        if s.get("pcnt", 0) < 0.5:
            continue
        tgt = c.star_target(uid)
        need = COPIES.get(tgt, 1) - mine.copies.get(uid, 0)
        if need <= 0:
            continue
        o = shop_odds(m, uid, level, seen, open_units)
        if o["left"] < need:
            gold = math.inf
        else:
            gold = need * (o["rolls_per_copy"] * ROLL_COST + m.units[uid].cost)
        cand = {"unit": m.unit_name(uid), "star": tgt, "copies_needed": need, "left": o["left"],
                "per_shop": round(o["per_shop"], 3), "gold": None if math.isinf(gold) else round(gold),
                "level": level, "locked": bool(m.units[uid].unlock and uid not in open_units)}
        # most important first, but skip units that are out of reach (locked or pool too thin)
        if best is None or (best["gold"] is None and cand["gold"] is not None):
            best = cand
        if best["gold"] is not None:
            break
    return best


def advise(m: Meta, st: GameState, lob: dict[str, Any], rc: dict[str, Any], ef: Effects = NO_AUG,
           free_rolls: int = 0) -> dict[str, Any]:
    gold, level = st.gold, st.level or st.me.level
    hp = st.hp if st.hp is not None else st.me.hp
    stage = st.stage
    if gold is None or level is None or hp is None or stage is None:
        return {"kind": "waiting", "title": "Waiting for your own board",
                "reasons": ["gold, level and HP are read from your own board's HUD"], "numbers": {}}
    if (stage_key(stage) or (1, 0))[0] == 1:
        return {"kind": "waiting", "title": "Stage 1: nothing to decide yet", "reasons": [], "numbers": {}}
    dmg = lob["damage_per_loss"] or 1
    lives = hp / dmg
    best = m.comp(rc["comps"][0]["comp_id"]) if rc["comps"] else None
    mine: Held = rc["mine"]
    rank = lob.get("my_board_rank")
    alive = lob.get("alive") or 8
    behind = rank is not None and rank["rank"] > math.ceil(rank["of"] / 2)
    ahead = rank is not None and rank["rank"] <= 2 and rank["of"] >= 4
    tempo = (lob.get("tempo") or {}).get("label")

    nums: dict[str, Any] = {"gold": gold, "level": level, "hp": hp, "lives": round(lives, 1),
                            "damage_per_loss": round(dmg, 1), "board_rank": rank, "lobby_tempo": tempo}
    reasons: list[str] = [f"{hp} HP ≈ {lives:.1f} lives at ~{dmg:.0f} HP per loss ({lob.get('damage_source')})"]
    if rank:
        reasons.append(f"your board is #{rank['rank']} of {rank['of']} scouted by value")
    if tempo:
        reasons.append(f"lobby tempo: {tempo}")

    up = up_next = None
    if best is not None:
        up = key_upgrade(m, best, mine, level, st, rc["open_units"])
        up_next = key_upgrade(m, best, mine, level + 1, st, rc["open_units"]) if level < 10 else None
        usual = usual_level_at(best, stage)
        rr = roll_round(best)
        nxt = next_level_round(best, stage)
        nums.update({"comp": best.name, "comp_usual_level": usual, "comp_roll_round": rr,
                     "comp_roll_level": best.reroll_level or best.main_level,
                     "key_upgrade": up, "key_upgrade_next_level": up_next})
        if usual is not None:
            reasons.append(f"{best.name} is usually level {usual} at {stage}"
                           + (f", rolls most at level {best.reroll_level or best.main_level} (from {rr})" if rr else ""))
        if up:
            g = f"~{up['gold']} gold" if up["gold"] is not None else "not reachable at this level"
            reasons.append(f"next key upgrade: {up['unit']} {up['star']}★ needs {up['copies_needed']} more "
                           f"({up['left']} left in the pool): {g} at level {level}"
                           + (f", ~{up_next['gold']} at level {level + 1}" if up_next and up_next["gold"] is not None
                              else ""))
    else:
        usual = rr = nxt = None

    xp_cost = None
    if st.xp is not None and st.xp_max:
        g_buy, x_buy = ef.xp_buy()
        xp_cost = g_buy * math.ceil(max(0, st.xp_max - st.xp) / x_buy)
        nums["gold_to_level"] = xp_cost
    # gold worth banking: up to max interest (nothing without interest; Invested+ pays rolls up to 80)
    bank = 0 if ef.no_interest else 80 if ef.invested else 10 * ef.interest_cap
    nums.update({"bank": bank, "free_rolls": free_rolls})
    off = shop_off(ef, stage)
    free = f" (+{free_rolls} free)" if free_rolls else ""

    def out(kind: str, title: str, keep: int | None = None) -> dict[str, Any]:
        if off and kind in ("all_in", "roll", "slow_roll"):
            kind, keep = "hold", None
            title = f"Shop off until {ef.shop_off_until}: hold"
        elif kind in ("all_in", "roll", "slow_roll"):
            title += free
        if keep is not None:
            nums["roll_to"] = keep
            nums["roll_gold"] = max(0, gold - keep)
        return {"kind": kind, "title": title, "reasons": reasons, "numbers": nums}

    spend = gold >= 10
    at_roll = rr is not None and stage_key(stage) >= stage_key(rr)
    rr_next = rr is not None and rounds_between(stage, rr) == 1
    reroll = best.reroll_level if best is not None else None

    if lives <= 1.5 and spend:
        return out("all_in", "Roll to ~0", 0)
    if lives <= 2.5 and behind and spend:
        return out("roll", "Roll to ~20: you can't afford another loss streak", 20)
    if reroll is not None and level >= reroll and up is not None and stage_key(stage) < (5, 1) and not ef.no_3star:
        keep = bank if lives >= 3 else min(30, bank)
        if gold > keep:
            return out("slow_roll", f"Slow roll above {keep}" if keep else "Roll: no interest to keep", keep)
        return out("hold", f"Hold to {keep}, then slow roll above it (reroll comp, level {reroll})")
    # a level that pays out (Epic Rolldown, Max Build, Late Game Specialist): take it once the comp's curve
    # gets there within two rounds
    if best is not None and xp_cost is not None and gold >= xp_cost:
        soon = [r for r, _ in upcoming(m, stage, 2)]
        reach_lv = max([usual_level_at(best, r) or 0 for r in [stage, *soon]] + [0])
        for lv in sorted(set(ef.rolls_at_level) | set(ef.gold_at_level)):
            if level == lv - 1 and (reach_lv >= lv or best.main_level >= lv and stage_key(stage) >= (4, 1)):
                bits = ([f"{ef.rolls_at_level[lv]:g} free rolls"] if lv in ef.rolls_at_level else []) + \
                       ([f"+{ef.gold_at_level[lv]:g} gold"] if lv in ef.gold_at_level else [])
                return out("level", f"Level to {lv} ({xp_cost} gold): " + ", ".join(bits))
    if at_roll and level >= (best.main_level if best else 8) and up is not None:
        keep = 10 if (behind or tempo == "fast" or lives <= 3 or ef.no_interest) else min(30, bank)
        if gold >= keep + 10:
            first = rr == stage or rounds_between(rr, stage) == 0
            return out("roll", f"Roll to ~{keep}: " + (f"{best.name}'s rolldown" if first else
                               f"{up['unit']} {up['star']}★ still missing at {best.name}'s roll level"), keep)
    if tempo == "fast" and behind and stage_key(stage) >= (3, 2) and gold >= 30:
        return out("roll", "Roll to ~20: the lobby is fast and your board is behind", 20)
    if (rr_next or (nxt is not None and usual is not None and level < usual)) and xp_cost is not None \
            and gold >= xp_cost:
        if rr_next:
            return out("level", f"Level ({xp_cost} gold), roll at {rr}")
        return out("level", f"Level ({xp_cost} gold): {best.name} is usually level {usual} by {stage}")
    if ef.no_interest and gold >= 20 and best is not None and stage_key(stage) >= (2, 5):
        if xp_cost is not None and gold >= xp_cost and level < best.main_level:
            return out("level", f"Level ({xp_cost} gold): no interest to keep")
        if up is not None and stage_key(stage) >= (3, 2):
            return out("roll", f"Roll to ~10 for {up['unit']} {up['star']}★: no interest to keep", 10)
    if ahead and lives >= 4 and best is not None and best.main_level >= 9 and level < best.main_level:
        return out("greed", f"Hold / greed: you're ahead, {best.name} wants level {best.main_level}")
    if best is not None and level >= best.main_level and up is not None and up["gold"] is not None             and gold >= 30 and lives >= 3:
        return out("hold", f"Hold above ~30, roll for {up['unit']} {up['star']}★ when it's cheaper than "
                           f"the next level ({up['gold']} gold to hit at this level)")
    if nxt is not None:
        return out("hold", f"Hold: next level step is {nxt[1]} at {nxt[0]}")
    return out("hold", "Hold")
