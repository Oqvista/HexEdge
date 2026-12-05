"""Double Up: what your teammate needs and how the two of you split the game (user request 2026-12-05).

Rules (senseos.gg "How Double Up works", TFTSense Double Up guide; checked against patch 18.6, Nov 2026):

* one shared champion pool, shared team HP, you never fight your teammate;
* the **Teamwork Cannon** sends units (1★ only) and items to your teammate: 1-3 costs every 3 rounds,
  4-5 costs every 5 rounds; items go one for one;
* after you win your fight you may jump in to help your teammate (reinforcement); the Assist Armory at
  x-3 and x-6 of stages 3-7 hands both of you items.

Coordination advice from the same guides and Mobalytics' Double Up guide: play two lines that want
different champions and different components; one player stabilises early (tempo) while the other greeds
for the stronger late board, and you don't both roll down in the same round; the stronger late board is the
primary carry and gets the items you can spare.

Everything here comes from what your screen shows: your teammate's board and bench when you or the game
showed them (the player list's scouting), so it's as fresh as that view (``rounds_ago``).
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

from . import augments as A
from . import comps, itemplan
from .lobby import strength
from .meta import Comp, Meta
from .state import GameState, rounds_between, stage_num
from .strength import ratio_label

CANNON_CD = {1: 3, 2: 3, 3: 3, 4: 5, 5: 5}     # rounds between Teamwork Cannon shots by unit cost
STALE = 3                                     # rounds after which a scouted board is old
LOW_TEAM_HP = 40


def _uid(m: Meta, slot: dict[str, Any] | None) -> str | None:
    if not slot or not slot.get("name"):
        return None
    return m.unit_id(slot["name"], [t for t in (m.trait_id(x) for x in slot.get("traits") or []) if t])


def _item_ids(m: Meta, items: list[dict[str, Any]]) -> list[str]:
    return [i for i in (m.item_id(it.get("item_id"), it.get("name")) for it in items) if i]


def _need_units(m: Meta, st: GameState, pc: Comp, pcopies: dict[str, int], mine: comps.Held,
                my_core: dict[str, float], my_need: set[str], open_units: set[str]) -> list[dict[str, Any]]:
    """Their line's missing core units, with the odds per shop at THEIR level (the Look for card's teammate
    half, 2026-12-06) and what you can send."""
    shop = Counter(u for u in (_uid(m, s) for s in st.shop) if u)
    seen, _ = comps.lobby_copies(m, st)
    level = (st.partner.level if st.partner else None) or st.level or 1
    out = []
    for uid, w in comps.core(pc).items():
        tgt = pc.star_target(uid)
        need = comps.COPIES.get(tgt, 1) - pcopies.get(uid, 0)
        if need <= 0:
            continue
        you = mine.copies.get(uid, 0)
        ones = you % 3                               # copies not merged into a 2★ (the cannon sends 1★ only)
        cost = m.units[uid].cost if uid in m.units else None
        o = comps.shop_odds(m, uid, level, seen, open_units)
        locked = bool(m.units[uid].unlock and uid not in open_units) if uid in m.units else False
        out.append({"left": o["left"], "per_shop": round(o["per_shop"], 3), "locked": locked, "level": level,
                    "id": uid, "unit": m.unit_name(uid), "cost": cost, "weight": round(w, 2), "star_target": tgt,
                    "copies_held": pcopies.get(uid, 0), "copies_needed": need,
                    "you_hold": you, "in_shop": shop.get(uid, 0),
                    # sendable: a 1★ copy of a unit your own line doesn't need
                    "send": bool(ones) and uid not in my_need and my_core.get(uid, 0) < 0.5,
                    "contested": uid in my_core,
                    "cannon_rounds": CANNON_CD.get(cost or 1, 3)})
    out.sort(key=lambda x: (-(x["send"] or x["in_shop"] > 0), -x["weight"], -(x["cost"] or 0)))
    return out[:8]


def _need_items(m: Meta, partner, pc: Comp, my_spare: Counter, my_finished_spare: Counter
                ) -> list[dict[str, Any]]:
    on_units = [i for u in (partner.board.units if partner.board else []) for i in _item_ids(m, u.items)]
    pbench = Counter(i for i in itemplan.bench_ids(m, partner.bench) if i)
    have = Counter(on_units) + Counter({i: n for i, n in pbench.items() if m.item_kind(i) != "component"})
    rec = itemplan.recipes(m)
    free = Counter({i: n for i, n in pbench.items() if m.item_kind(i) == "component"})
    spare, fin = Counter(my_spare), Counter(my_finished_spare)
    out = []
    for n in itemplan.needs(m, pc, have)[:6]:
        r = rec.get(n["item"]) or ()
        has = [x for x in r if free[x] > 0]
        for x in has:
            free[x] -= 1
        missing = [x for x in r if x not in has] if has else list(r)
        send = []
        if fin[n["item"]] > 0:                       # you hold the finished item and your line doesn't use it
            fin[n["item"]] -= 1
            send = [n["item"]]
        else:
            for x in missing:
                if spare[x] > 0:
                    spare[x] -= 1
                    send.append(x)
        out.append({"item": itemplan._name(m, n["item"]), "id": n["item"], "for": m.unit_name(n["unit"]),
                    "weight": n["weight"], "has": [itemplan._name(m, x) for x in has],
                    "missing": [itemplan._name(m, x) for x in missing],
                    "send": [itemplan._name(m, x) for x in send], "send_ids": send})
    return out


def _my_spares(m: Meta, st: GameState, focus: Comp | None) -> tuple[Counter, Counter]:
    """Your bench components that your own line's next items don't use, and finished items it doesn't want."""
    ip = itemplan.plan(m, st, focus, None, None)
    ids = [i for i in itemplan.bench_ids(m, st.me.bench) if i]
    comps_ = Counter(i for i in ids if m.item_kind(i) == "component")
    used = Counter(x for b in ip["build_now"] for x in b["from_ids"])
    for nd in ip["needs"]:                     # a component that half-builds your next item stays with you
        r = itemplan.recipes(m).get(nd["id"]) or ()
        for x in r:
            if comps_[x] - used[x] > 0:
                used[x] += 1
    spare = Counter({i: n - used[i] for i, n in comps_.items() if n - used[i] > 0})
    fin = Counter(s["id"] for s in ip["slam"] if s.get("for") is None and s.get("id"))
    return spare, fin


def _augments(m: Meta, me_prof: A.Profile, p_prof: A.Profile, my_comp: Comp | None, pc: Comp | None,
              pname: str) -> list[dict[str, Any]]:
    """Augments that help the other's line (send the trait's units / emblems) or pull you both to one trait."""
    out = []
    for a in me_prof.augs:
        if pc is not None and A.points_to(m, pc, A.Profile([a], A.Effects())) >= 0.3 and not (
                my_comp is not None and A.points_to(m, my_comp, A.Profile([a], A.Effects())) >= 0.3):
            out.append({"kind": "synergy", "augment": a.name, "icon": A.icon_name(a),
                        "text": f"your {a.name} fits {pname}'s line: send what it hands out"})
    for a in p_prof.augs:
        if my_comp is not None and A.points_to(m, my_comp, A.Profile([a], A.Effects())) >= 0.3 and not (
                pc is not None and A.points_to(m, pc, A.Profile([a], A.Effects())) >= 0.3):
            out.append({"kind": "synergy", "augment": a.name, "icon": A.icon_name(a),
                        "text": f"{pname}'s {a.name} fits your line: ask for what it hands out"})
    mine_t, theirs_t = set(me_prof.traits), set(p_prof.traits)
    for t in mine_t & theirs_t:
        tn = (m.traits.get(t) or {}).get("name", t)
        out.append({"kind": "conflict", "augment": tn, "icon": None,
                    "text": f"you both have {tn} augments: one line plays {tn}, the other sends its units"})
    if me_prof.effects.no_3star and pc is not None and pc.reroll_level:
        out.append({"kind": "note", "augment": "Duplicator Deal", "icon": None,
                    "text": f"your Duplicator Deal copies: send the extras to {pname}'s reroll line"})
    return out


def _roll_plan(c: Comp | None) -> tuple[int | None, str]:
    if c is None:
        return None, "unknown"
    if c.reroll_level:
        return c.reroll_level, "reroll"
    return c.main_level, "fast"


def _economy(st: GameState, my_comp: Comp | None, pc: Comp | None, me_s: float | None, p_s: float | None,
             pname: str) -> dict[str, Any]:
    my_lv, my_style = _roll_plan(my_comp)
    p_lv, p_style = _roll_plan(pc)
    hp = st.hp
    s = stage_num(st.stage) or 0
    lv_me = st.level or st.me.level
    lv_p = st.partner.level if st.partner else None
    at_me = my_lv is not None and lv_me is not None and lv_me >= my_lv
    at_p = p_lv is not None and lv_p is not None and lv_p >= p_lv
    weaker = "you" if (me_s or 0) < (p_s or 0) else pname
    if hp is not None and hp <= LOW_TEAM_HP and s >= 3:
        call = "team HP low: both stabilise now"
    elif at_me and at_p:
        call = f"both at your roll levels: don't roll the same round, {weaker} rolls first (weaker board)"
    elif at_me or at_p:
        call = f"{'you roll' if at_me else pname + ' rolls'} at level {my_lv if at_me else p_lv}; "                f"{pname if at_me else 'you'} keep{'s' if at_me else ''} levelling"
    elif my_lv is not None and p_lv is not None and my_lv == p_lv:
        first = "you" if (me_s or 0) < (p_s or 0) else pname
        call = f"same roll level ({my_lv}): don't roll the same round, {first} rolls first (weaker board)"
    elif my_lv is not None and p_lv is not None:
        first = "you" if my_lv < p_lv else pname
        call = f"{first} rolls first (level {min(my_lv, p_lv)}); the other greeds to {max(my_lv, p_lv)}"
    else:
        call = None
    return {"you": {"level": my_lv, "style": my_style}, "partner": {"level": p_lv, "style": p_style}, "call": call}


def _carry(my_comp: Comp | None, pc: Comp | None, me_s: float | None, p_s: float | None,
           my_have: float | None, p_have: float | None, pname: str) -> dict[str, Any] | None:
    """The primary carry: the line that ends stronger (MetaTFT's Double Up place), weighted by how built it is."""
    if my_comp is None or pc is None:
        return None
    # lower average place is better; a built line is worth more than a better line still to build
    # and today's fight: a board twice as strong counts about 0.35 places
    sr = math.log(me_s / p_s) if me_s and p_s else 0.0
    score_me = -my_comp.avg + 0.6 * (my_have or 0.0) + 0.5 * sr
    score_p = -pc.avg + 0.6 * (p_have or 0.0)
    who = "you" if score_me >= score_p else pname
    return {"primary": who, "is_you": who == "you",
            "you": {"comp": my_comp.name, "avg": round(my_comp.avg, 2), "built": round(my_have or 0, 2)},
            "partner": {"comp": pc.name, "avg": round(pc.avg, 2), "built": round(p_have or 0, 2)},
            "text": f"{'your' if who == 'you' else pname + chr(39) + 's'} line carries: it gets spare items first"}


def _threats(m: Meta, st: GameState, my_s: float | None, p_s: float | None) -> list[dict[str, Any]]:
    """Enemy teams by how hard their boards hit you and your teammate."""
    by_team: dict[str, list[dict[str, Any]]] = {}
    me_team = st.me.team or (st.partner.team if st.partner else None)
    for name, p in st.players.items():
        if name == "self" or p.teammate or not p.alive:
            continue
        bv = strength(m, p)
        age = rounds_between(p.board.stage, st.stage) if p.board and p.board.stage else None
        by_team.setdefault(p.team or f"?{name}", []).append(
            {"player": name, "hp": p.hp, "strength": bv["strength"] if bv else None, "rounds_ago": age,
             "stale": age is None or age > STALE})
    out = []
    for team, ps in by_team.items():
        if team == me_team:
            continue
        top = max((x["strength"] for x in ps if x["strength"]), default=None)
        vs_you = round(top / my_s, 2) if top and my_s else None
        vs_p = round(top / p_s, 2) if top and p_s else None
        danger = max(x for x in (vs_you, vs_p, 0.0) if x is not None)
        out.append({"team": None if team.startswith("?") else team, "players": ps,
                    "vs_you": vs_you, "vs_you_label": ratio_label(vs_you),
                    "vs_partner": vs_p, "vs_partner_label": ratio_label(vs_p), "danger": round(danger, 2),
                    "hp": max((x["hp"] or 0) for x in ps) or None})
    out.sort(key=lambda t: -t["danger"])
    return out


def view(m: Meta, st: GameState, lob: dict[str, Any], rc: dict[str, Any], focus: Comp | None
         ) -> dict[str, Any] | None:
    """The Duo tab: your teammate's line and needs, and the team calls. None outside Double Up."""
    if not st.double_up:
        return None
    pp = st.partner
    partner = rc.get("partner")
    mine: comps.Held = rc["mine"]
    rows = {r["player"]: r for r in lob["players"]}
    me_row = rows.get("self") or {}
    out: dict[str, Any] = {"team": st.me.team, "team_hp": st.hp if st.hp is not None else st.me.hp,
                           "partner": None, "units": [], "items": [], "overlap": None, "augments": [],
                           "economy": None, "carry": None, "threats": _threats(m, st, me_row.get("strength"), None),
                           "scout": []}
    if pp is None:
        return out
    prow = rows.get(pp.name) or {}
    pc: Comp | None = partner.get("comp") if partner else None
    age = rounds_between(pp.board.stage, st.stage) if pp.board and pp.board.stage else None
    out["partner"] = {
        "name": pp.name, "level": pp.level, "hp": pp.hp, "rounds_ago": age, "stale": age is None or age > STALE,
        "board_stage": pp.board.stage if pp.board else None,
        "comp": {"comp_id": pc.id, "name": pc.name, "avg": round(pc.avg, 2),
                 "similarity": partner.get("similarity"), "sure": partner.get("certainty", 0) >= 0.5}
        if pc else None,
        "strength": prow.get("strength"),
        "vs_you": round(prow["strength"] / me_row["strength"], 2)
        if prow.get("strength") and me_row.get("strength") else None,
        "units": comps.unit_brief(m, pp.board.units, pp.board.traits) if pp.board else [],
        "augments": A.profile(m, pp).brief(m),
        "bench": [{"id": i, "name": itemplan._name(m, i)} for i in itemplan.bench_ids(m, pp.bench) if i],
    }
    out["threats"] = _threats(m, st, me_row.get("strength"), prow.get("strength"))
    my_core = comps.core(focus) if focus is not None else {}
    my_need = {u for u in my_core if mine.copies.get(u, 0) < comps.COPIES.get(focus.star_target(u), 1)} \
        if focus is not None else set()
    if pc is not None:
        out["units"] = _need_units(m, st, pc, partner["copies"], mine, my_core, my_need, rc["open_units"])
        spare, fin = _my_spares(m, st, focus)
        out["items"] = _need_items(m, pp, pc, spare, fin)
        pw = comps.core(pc)
        shared = [u for u in my_core if u in pw]
        out["overlap"] = {
            "you": focus.name if focus else None, "partner": pc.name, "same": focus is not None and focus.id == pc.id,
            "share": next((r["partner_overlap"] for r in rc["comps"] if focus and r["comp_id"] == focus.id), None),
            "units": [{"id": u, "unit": m.unit_name(u), "cost": m.units[u].cost if u in m.units else None,
                       "you": mine.copies.get(u, 0), "partner": partner["copies"].get(u, 0),
                       "keeps": "you" if mine.copies.get(u, 0) >= partner["copies"].get(u, 0) else pp.name}
                      for u in sorted(shared, key=lambda u: -(my_core[u] + pw[u]))]}
        me_prof, p_prof = rc["profile"], A.profile(m, pp)
        out["augments"] = _augments(m, me_prof, p_prof, focus, pc, pp.name)
        out["economy"] = _economy(st, focus, pc, me_row.get("strength"), prow.get("strength"), pp.name)
        my_have = comps.unit_fit(focus, mine)[0] if focus is not None else None
        p_held = comps.held(m, pp.board.units, pp.board.traits) if pp.board else None
        p_have = comps.unit_fit(pc, p_held)[0] if p_held else None
        out["carry"] = _carry(focus, pc, me_row.get("strength"), prow.get("strength"), my_have, p_have, pp.name)
    # scouting: the enemy boards neither of you has looked at lately (the player list shows what you scout)
    out["scout"] = [x["player"] for t in out["threats"] for x in t["players"] if x["stale"]]
    return out
