"""Comps: which MetaTFT comp a board is, which endgame comps you can still reach, and which units help.

* **Classification** uses MetaTFT's cluster model: a board becomes its feature vector (unit =
  items × 1 + stars × 0.5, trait = 0.4 per unit, from ``constants``) and the most similar centroid is
  its comp. Similarity is cosine, not distance: on MetaTFT's own final boards both put 79 % into the
  right comp, but on partial boards (4 units, no items, 1★) distance gets 1 % right and cosine 44 %,
  because distance pulls small early boards to the smallest centroids (measured 2026-11-28, 730 boards).
* **Reach** from your spot: how much of a comp's core you already own (weighted by how often the comp
  plays each unit, stars counted as copies), how well your completed items fit it, how contested its
  units are by the boards you've scouted, and which of its units are still locked (Set 19 quests).
* **Augments** (user request 2026-11-29): your trait and hero augments pull towards comps that play
  that trait or unit, reroll augments towards reroll comps, econ/XP augments towards fast 8/9, and
  Duplicator Deal away from comps that 3-star (:func:`.augments.comp_fit`, weight ``AUG_WEIGHT``). An
  opponent whose trait or hero augment points at a comp contests it even before their board shows it
  (half as much as holding its units).
* **Next units**: for each unit in your shop, the gain in reach for your best comps, with the unit's
  MetaTFT stats and copies left in the pool.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from . import augments as A
from .meta import Comp, Meta
from .state import GameState, Player, UnitObs, stage_key, stage_num

COPIES = {1: 1, 2: 3, 3: 9, 4: 27}
CORE_MIN = 0.25          # a unit is part of a comp's core if at least this share of its boards play it
CONFIRM_FIT = 0.4        # a locked comp is confirmed by your board at this share of its core (or when it's
                         # the comp your board classifies as)


@dataclass
class Held:
    """Units one player holds (board and bench), as MetaTFT ids."""

    copies: dict[str, int]                   # id -> copies (1★ = 1, 2★ = 3, 3★ = 9)
    best_star: dict[str, int]
    board: list[tuple[str, int, int]]        # (id, star, items) of board units
    items: list[str]                         # completed items held by units
    unknown: int


def held(m: Meta, units: Iterable[UnitObs], traits: Iterable[dict[str, Any]] = ()) -> Held:
    hint = [t for t in (m.trait_id(x.get("name")) for x in traits) if t]
    h = Held({}, {}, [], [], 0)
    for u in units:
        uid = m.unit_id(u.name, hint)
        if uid is None:
            h.unknown += 1
            continue
        star = u.star or 1
        h.copies[uid] = h.copies.get(uid, 0) + COPIES.get(star, 1)
        h.best_star[uid] = max(h.best_star.get(uid, 0), star)
        n_items = 0
        for it in u.items:
            iid = m.item_id(it.get("item_id"), it.get("name"))
            n_items += 1
            if iid and m.item_kind(iid) in ("completed", "emblem", "artifact", "radiant"):
                h.items.append(iid)
        if u.zone == "board":
            h.board.append((uid, star, n_items))
    return h


# ---------------------------------------------------------------------------
# MetaTFT feature vector and nearest centroid
# ---------------------------------------------------------------------------

def encode(m: Meta, board: Iterable[tuple[str, int, int]], trait_counts: dict[str, int] | None = None) -> np.ndarray:
    """MetaTFT's cluster features for a board: ``board`` = (unit id, star, items)."""
    v = np.zeros(m.n_columns, dtype=np.float32)
    ku = m.constants.get("units", {"num_items": 1, "tier": 0.5, "constant": 0})
    kt = m.constants.get("traits", {"num_units": 0.4, "tier": 0, "constant": 0})
    counts: dict[str, int] = {}
    seen: set[str] = set()
    for uid, star, n_items in board:
        col = m.columns.get(uid)
        if col is not None:
            v[col] = max(v[col], ku.get("num_items", 1) * min(n_items, 3) + ku.get("tier", 0.5) * star
                         + ku.get("constant", 0))
        if uid not in seen and uid in m.units:
            seen.add(uid)
            for t in m.units[uid].traits:
                counts[t] = counts.get(t, 0) + 1
    if trait_counts:
        counts.update(trait_counts)
    for t, n in counts.items():
        col = m.columns.get(t)
        if col is not None and n > 0:
            v[col] = kt.get("num_units", 0.4) * n + kt.get("constant", 0)
    return v


def _unit_centroids(m: Meta) -> np.ndarray:
    C = getattr(m, "_cn", None)
    if C is None or C.shape[0] != len(m.comps):
        C = np.stack([c.centroid for c in m.comps]).astype(np.float32)
        C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-9
        m._cn = C
    return C


def similarities(m: Meta, vec: np.ndarray) -> np.ndarray:
    """Cosine similarity of a board vector to every comp centroid (order of ``m.comps``)."""
    n = float(np.linalg.norm(vec))
    if not m.comps or n == 0:
        return np.zeros(len(m.comps), dtype=np.float32)
    return _unit_centroids(m) @ (vec / n)


def nearest(m: Meta, vec: np.ndarray, k: int = 3) -> list[tuple[Comp, float]]:
    """The ``k`` most similar comps and their cosine similarity."""
    sim = similarities(m, vec)
    order = np.argsort(-sim)[:k]
    return [(m.comps[i], float(sim[i])) for i in order]


def trait_counts(m: Meta, traits: Iterable[dict[str, Any]]) -> dict[str, int]:
    out = {}
    for t in traits:
        tid = m.trait_id(t.get("name"))
        if tid and t.get("count"):
            out[tid] = int(t["count"])
    return out


def classify(m: Meta, p: Player) -> dict[str, Any] | None:
    """The comp a player's board is closest to (MetaTFT's method), with the margin to the runner-up."""
    if p.board is None or not p.board.units:
        return None
    h = held(m, p.board.units, p.board.traits)
    if not h.board:
        return None
    nn = nearest(m, encode(m, h.board, trait_counts(m, p.board.traits)), 2)
    if not nn:
        return None
    (c1, s1), s2 = nn[0], (nn[1][1] if len(nn) > 1 else 0.0)
    return {"comp_id": c1.id, "name": c1.name, "similarity": round(s1, 2), "margin": round(s1 - s2, 2)}


# ---------------------------------------------------------------------------
# reach
# ---------------------------------------------------------------------------

def core(c: Comp) -> dict[str, float]:
    w = {u: s["pcnt"] for u, s in c.unit_stats.items() if s.get("pcnt", 0) >= CORE_MIN}
    if not w:
        w = {u: 0.8 for u in c.units}
    return w


def pool_left(m: Meta, uid: str, seen: dict[str, int]) -> int:
    u = m.units.get(uid)
    return 0 if u is None else max(0, m.copies.get(u.tier, 0) - seen.get(uid, 0))


def lobby_copies(m: Meta, st: GameState) -> tuple[dict[str, int], dict[str, dict[str, int]]]:
    """Copies of each unit seen on any board/bench (latest view per player), and per opponent."""
    tot: dict[str, int] = {}
    per: dict[str, dict[str, int]] = {}
    for name, p in st.players.items():
        if p.board is None:
            continue
        h = held(m, p.board.units, p.board.traits)
        if name != "self":
            per[name] = h.copies
        for uid, n in h.copies.items():
            tot[uid] = tot.get(uid, 0) + n
    return tot, per


def unlocked(m: Meta, st: GameState, mine: Held) -> set[str]:
    """Locked units you can buy: seen in your shop, or already on your board or bench."""
    out = set(mine.copies)
    for n in st.shop_names_seen:
        uid = m.unit_id(n)
        if uid:
            out.add(uid)
    return out


def item_share(m: Meta, item: str) -> float:
    """The most any comp uses this item (per board), to make item fit relative across comps."""
    cache = getattr(m, "_item_max", None)
    if cache is None:
        cache = m._item_max = {}
        for c in m.comps:
            for i, v in c.items.items():
                cache[i] = max(cache.get(i, 0.0), v)
    return cache.get(item, 0.0)


# how much your augments move a comp's score: a crown / trait augment (fit 1.0) is worth about what a third
# of the comp's core on your bench is at stage 2 (REACH_WEIGHT 1.6 x 0.33)
AUG_WEIGHT = 0.55
AUG_CONTEST = 0.5             # an opponent's augment pointing at a comp, against holding its units (1.0)

# Double Up (2026-12-05, TFTSense Double Up strategy: "pick two lines that want different champions and different
# components"): a comp that shares core units with your teammate's line splits one pool between you. Worth about
# as much as one opponent fully on the comp (contest is capped at 1.5).
PARTNER_OVERLAP = 0.8

# How much what you hold counts against the comp's MetaTFT strength: early you're flexible and the
# strongest comps matter most; from stage 4 on you mostly finish what you've got.
REACH_WEIGHT = {1: 1.2, 2: 1.6, 3: 3.0}


def unit_fit(c: Comp, mine: Held) -> tuple[float, list[str], list[str]]:
    """Share of the comp's core you hold (weighted by how often the comp plays each unit; a unit counts
    0.6 for owning it and up to 0.4 more for its copies towards the comp's usual star level)."""
    w = core(c)
    tw = sum(w.values()) or 1.0
    have = 0.0
    missing, owned = [], []
    for uid, wu in sorted(w.items(), key=lambda x: -x[1]):
        cp = mine.copies.get(uid, 0)
        tgt = COPIES.get(c.star_target(uid), 1)
        if cp:
            have += wu * (0.6 + 0.4 * min(1.0, cp / tgt))
            owned.append(uid)
        else:
            missing.append(uid)
    return have / tw, owned, missing


def partner_info(m: Meta, st: GameState, per: dict[str, dict[str, int]]) -> dict[str, Any] | None:
    """Double Up: your teammate's held copies and the comp their board is closest to."""
    pp = st.partner
    if pp is None:
        return None
    pc = classify(m, pp)
    return {"name": pp.name, "copies": per.get(pp.name, {}), "comp": m.comp(pc["comp_id"]) if pc else None,
            "comp_name": pc["name"] if pc else None, "similarity": pc["similarity"] if pc else None,
            "certainty": min(1.0, max(0.0, (pc["similarity"] - 0.3) / 0.3)) if pc else 0.0}


def partner_needs(partner: dict[str, Any], m: Meta) -> dict[str, int]:
    """Core units of the teammate's comp they still need, with the copies missing."""
    c: Comp | None = partner.get("comp")
    if c is None or partner.get("certainty", 0) <= 0:
        return {}
    out = {}
    for uid in core(c):
        need = COPIES.get(c.star_target(uid), 1) - partner["copies"].get(uid, 0)
        if need > 0:
            out[uid] = need
    return out


def partner_overlap(c: Comp, w: dict[str, float], partner: dict[str, Any] | None) -> float:
    """Share of comp ``c``'s core your Double Up teammate holds or their line plays (0..1)."""
    if not partner:
        return 0.0
    tw = sum(w.values()) or 1.0
    held_share = sum(w[u] * min(1.0, partner["copies"].get(u, 0) / 3) for u in w) / tw
    pc: Comp | None = partner.get("comp")
    line = 0.0
    if pc is not None and pc.id != c.id:
        pw = core(pc)
        line = sum(min(w[u], pw[u]) for u in w if u in pw) / tw
    elif pc is not None:
        line = 1.0                                   # the very same comp
    return round(max(held_share, 0.7 * line * partner.get("certainty", 1.0)), 3)


def reach(m: Meta, c: Comp, mine: Held, opp: dict[str, dict[str, int]], open_units: set[str],
          sim: float = 0.0, stage: int | None = None, commit: float = 0.0,
          prof: A.Profile | None = None, opp_aug: dict[str, A.Profile] | None = None,
          partner: dict[str, Any] | None = None) -> dict[str, Any]:
    """``commit``: how much of this comp your previous rounds' boards held (keeps the advice steady).
    ``prof``: your augments; ``opp_aug``: the opponents' (alive) augments. ``partner`` (Double Up): your
    teammate's ``{"name", "copies", "comp", "certainty"}``."""
    w = core(c)
    tw = sum(w.values()) or 1.0
    unit_fit_v, owned, missing = unit_fit(c, mine)
    item_fit = None
    if mine.items:
        item_fit = sum(c.items.get(i, 0.0) / (item_share(m, i) or 1.0) for i in mine.items) / len(mine.items)
    contest = 0.0
    contesters = []
    for name, cps in opp.items():
        share = sum(w[u] * min(1.0, cps.get(u, 0) / 3) for u in w) / tw
        pts = A.points_to(m, c, opp_aug[name]) if opp_aug and name in opp_aug else 0.0
        if pts >= 0.3:
            share = max(share, AUG_CONTEST * pts) if share < 0.25 else share + 0.25 * pts
        if share >= 0.25:
            contesters.append({"player": name, "share": round(share, 2), "augment": pts >= 0.3})
        contest += share
    for name, pr in (opp_aug or {}).items():       # opponents not scouted yet: their augments alone
        if name in opp:
            continue
        pts = A.points_to(m, c, pr)
        if pts >= 0.3:
            contesters.append({"player": name, "share": round(AUG_CONTEST * pts, 2), "augment": True})
            contest += AUG_CONTEST * pts
    locked = [u for u in w if m.units.get(u) and m.units[u].unlock and u not in open_units and w[u] >= 0.5]
    locked_share = sum(w[u] for u in locked) / tw
    sim = max(0.0, sim)
    reach_v = 0.55 * unit_fit_v + 0.45 * sim if item_fit is None else 0.45 * unit_fit_v + 0.35 * sim + 0.2 * item_fit
    strength = 4.5 - c.avg
    rw = REACH_WEIGHT.get(stage or 2, 5.0)
    aug_fit, aug_why = A.comp_fit(m, c, prof) if prof is not None else (0.0, [])
    overlap = partner_overlap(c, w, partner)
    if overlap >= 0.25 and partner:
        contesters.append({"player": partner["name"], "share": overlap, "augment": False, "partner": True})
    score = (rw * (reach_v + 0.5 * commit) + 0.4 * strength - 0.4 * min(1.5, contest) - 0.5 * locked_share
             + AUG_WEIGHT * aug_fit - PARTNER_OVERLAP * overlap)
    return {"comp_id": c.id, "name": c.name, "avg": round(c.avg, 2), "count": c.count,
            "units": [_u(m, c, u, mine) for u in sorted(w, key=lambda x: -w[x]) if u in m.units],
            "score": round(score, 3), "reach": round(reach_v, 3), "unit_fit": round(unit_fit_v, 2),
            "commit": round(commit, 2), "aug_fit": round(aug_fit, 2), "augments": aug_why,
            "similarity": round(sim, 2), "locked_share": round(locked_share, 2),
            "item_fit": None if item_fit is None else round(item_fit, 2), "contest": round(contest, 2),
            "partner_overlap": overlap,
            "contesters": sorted(contesters, key=lambda x: -x["share"]),
            "owned": [_u(m, c, u, mine) for u in owned], "missing": [_u(m, c, u, mine) for u in missing],
            "locked": [{"unit": m.unit_name(u), "level": m.units[u].unlock.get("level"),
                        "condition": m.units[u].unlock.get("condition")} for u in locked],
            "main_level": c.main_level, "reroll_level": c.reroll_level,
            "levels": c.levels, "carry_items": {m.unit_name(u): [m.items.get(i, {}).get("name", i) for i in b]
                                                for u, b in list(c.carry_items.items())[:2]}}


def _u(m: Meta, c: Comp, uid: str, mine: Held) -> dict[str, Any]:
    u = m.units[uid]
    st = c.unit_stats.get(uid, {})
    return {"id": uid, "unit": u.name, "cost": u.cost, "weight": round(c.unit_weight(uid), 2),
            "star_target": c.star_target(uid),
            "have_star": mine.best_star.get(uid), "copies": mine.copies.get(uid, 0), "avg_in_comp": st.get("avg")}


def reachable(m: Meta, st: GameState, k: int = 5, target: int | None = None) -> dict[str, Any]:
    """Comps ranked by reach. ``target``: the comp you locked; it goes first, and once your board
    confirms it (classifies as it, or holds ``CONFIRM_FIT`` of its core) the others aren't suggested."""
    me = st.me
    units = me.board.units if me.board else []
    mine = held(m, units, me.board.traits if me.board else [])
    _, per = lobby_copies(m, st)
    partner = partner_info(m, st, per)
    pname = partner["name"] if partner else None
    opp = {n: c for n, c in per.items() if st.players[n].alive and n != pname}
    open_units = unlocked(m, st, mine)
    sims = similarities(m, encode(m, mine_vector(mine)))
    sn = stage_num(st.stage)
    # the two rounds before your current board: what you were building towards
    prev = [b for s, b in sorted(me.history.items(), key=lambda x: stage_key(x[0]) or (0, 0))
            if me.board and stage_key(s) and stage_key(me.board.stage) and stage_key(s) < stage_key(me.board.stage)][-2:]
    prev_held = [held(m, b.units, b.traits) for b in prev]
    commit = {c.id: (sum(unit_fit(c, h)[0] for h in prev_held) / len(prev_held)) if prev_held else 0.0
              for c in m.comps}
    prof = A.profile(m, me)
    opp_aug = {n: pr for n, p in st.players.items() if n != "self" and p.alive and not p.teammate
               for pr in [A.profile(m, p)] if pr.augs}
    ranked = sorted((reach(m, c, mine, opp, open_units, float(sims[i]), sn, commit[c.id], prof, opp_aug, partner)
                     for i, c in enumerate(m.comps)),
                    key=lambda r: -r["score"])
    out_comps, tgt = ranked[:k], None
    row = next((r for r in ranked if r["comp_id"] == target), None) if target is not None else None
    if row is not None:
        cls = classify(m, me) if me.board else None
        on_board = bool(cls and cls["comp_id"] == target)
        confirmed = bool(mine.board) and (on_board or row["unit_fit"] >= CONFIRM_FIT)
        tgt = {"comp_id": target, "name": row["name"], "confirmed": confirmed, "on_board": on_board,
               "unit_fit": row["unit_fit"], "rank": ranked.index(row) + 1,
               "board_comp": cls["name"] if cls else None}
        row = dict(row, target=True)
        out_comps = [row] if confirmed else [row] + [r for r in ranked if r["comp_id"] != target][:k - 1]
    return {"comps": out_comps, "all": ranked, "mine": mine, "open_units": open_units, "target": tgt,
            "partner": partner,
            "sims": {c.id: float(sims[i]) for i, c in enumerate(m.comps)}, "profile": prof, "opp_aug": opp_aug}


def mine_vector(h: Held) -> list[tuple[str, int, int]]:
    """Board and bench together: the bench is where your board is going."""
    on_board = {u for u, _, _ in h.board}
    return h.board + [(u, h.best_star.get(u, 1), 0) for u in h.copies if u not in on_board]


# ---------------------------------------------------------------------------
# odds and next units
# ---------------------------------------------------------------------------

def shop_odds(m: Meta, uid: str, level: int, seen: dict[str, int], open_units: set[str]) -> dict[str, float]:
    """Chance per shop to see ``uid`` and expected rolls (2 gold each) per copy, at ``level``."""
    u = m.units[uid]
    if u.unlock and uid not in open_units:
        return {"per_slot": 0.0, "per_shop": 0.0, "rolls_per_copy": math.inf, "left": pool_left(m, uid, seen)}
    left = pool_left(m, uid, seen)
    tier_units = [x for x in m.units.values() if x.tier == u.tier and (not x.unlock or x.id in open_units)]
    tier_left = sum(pool_left(m, x.id, seen) for x in tier_units) or 1
    p = m.odds(level)[u.tier - 1] * left / tier_left
    per_shop = 1 - (1 - p) ** 5
    return {"per_slot": p, "per_shop": per_shop, "rolls_per_copy": (1 / (5 * p)) if p > 0 else math.inf,
            "left": left}


def next_units(m: Meta, st: GameState, rc: dict[str, Any], k_comps: int = 5) -> dict[str, Any]:
    mine: Held = rc["mine"]
    seen, _ = lobby_copies(m, st)
    level = st.level or st.me.level or 1
    best_score = rc["comps"][0]["score"] if rc["comps"] else 0.0
    # comps count by how close they are to your best one (a far-off comp's units don't win the shop)
    top = [(m.comp(r["comp_id"]), math.exp((r["score"] - best_score) / 0.25)) for r in rc["comps"][:k_comps]]
    if rc.get("target") and top:              # your locked comp leads; others count a little until confirmed
        top = [(top[0][0], 1.0)] + [(c, 0.35 * min(1.0, w)) for c, w in top[1:]]
    top = [(c, w) for c, w in top if c is not None]
    partner = rc.get("partner")
    pneed = partner_needs(partner, m) if partner else {}

    def gain(uid: str) -> tuple[float, Comp | None]:
        best, which = 0.0, None
        after = Held(dict(mine.copies), dict(mine.best_star), mine.board, mine.items, mine.unknown)
        after.copies[uid] = after.copies.get(uid, 0) + 1
        after.best_star.setdefault(uid, 1)
        cp = mine.copies.get(uid, 0)
        for c, wc in top:
            g = (unit_fit(c, after)[0] - unit_fit(c, mine)[0]) * (1 + max(0.0, 4.5 - c.avg)) * wc
            if cp + 1 in (3, 9) and c.unit_weight(uid) >= CORE_MIN:
                g += 0.15 * wc                      # completes a star level of a unit the comp plays
            if g > best:
                best, which = g, c
        return best, which

    shop = []
    for slot in st.shop:
        if not slot or not slot.get("name"):
            continue
        uid = m.unit_id(slot["name"], [t for t in (m.trait_id(x) for x in slot.get("traits") or []) if t])
        if uid is None:
            shop.append({"unit": slot["name"], "known": False})
            continue
        g, c = gain(uid)
        cp = mine.copies.get(uid, 0)
        why = []
        if c is not None and g > 0:
            tgt = c.star_target(uid)
            if cp + 1 in (3, 9):
                why.append(f"completes {m.unit_name(uid)} {2 if cp + 1 == 3 else 3}★ ({c.name} plays it "
                           f"{c.unit_weight(uid):.0%})")
            elif cp:
                why.append(f"copy {cp + 1} of {COPIES.get(tgt, 1)} for {m.unit_name(uid)} {tgt}★ in {c.name}")
            else:
                why.append(f"{'core' if c.unit_weight(uid) >= 0.5 else 'flex'} unit of {c.name} "
                           f"({c.unit_weight(uid):.0%} of its boards)")
        elif cp in (2, 8):
            why.append(f"completes {m.unit_name(uid)} {3 if cp == 8 else 2}★ (not in your top comps)")
        for_partner = uid in pneed
        if for_partner:
            why.append(f"{partner['name']} needs it for {partner['comp_name']} (Teamwork Cannon)")
        shop.append({"id": uid, "unit": m.unit_name(uid), "cost": m.units[uid].cost, "known": True,
                     "gain": round(g, 3),
                     "for_comp": c.name if c is not None and g > 0 else None, "copies_held": cp,
                     "left": pool_left(m, uid, seen), "stats": m.units[uid].stats,
                     "in_comp": (c.unit_stats.get(uid) or {}).get("avg") if c is not None else None,
                     "why": "; ".join(why) or "not part of your top comps",
                     "for_partner": for_partner,
                     "buy": g > 0.02 or cp in (2, 8) or for_partner})
    shop.sort(key=lambda s: (-(s.get("gain") or 0), -(s.get("cost") or 0)))

    look = []
    if top:
        c = top[0][0]
        for uid, w in sorted(core(c).items(), key=lambda x: -x[1]):
            cp = mine.copies.get(uid, 0)
            tgt = COPIES.get(c.star_target(uid), 1)
            if cp >= tgt:
                continue
            o = shop_odds(m, uid, level, seen, rc["open_units"])
            look.append({"id": uid, "unit": m.unit_name(uid), "cost": m.units[uid].cost, "weight": round(w, 2),
                         "copies_held": cp, "copies_needed": tgt - cp, "star_target": c.star_target(uid),
                         "left": o["left"], "per_shop": round(o["per_shop"], 3),
                         "locked": bool(m.units[uid].unlock and uid not in rc["open_units"]),
                         "stats": m.units[uid].stats, "in_comp": (c.unit_stats.get(uid) or {}).get("avg")})
        look = look[:8]
    return {"shop": shop, "look_for": look, "level": level, "shop_stage": st.shop_stage}


# ---------------------------------------------------------------------------
# self-test: does the encoder put MetaTFT's own boards into their comp?
# ---------------------------------------------------------------------------

def self_test(m: Meta) -> dict[str, Any]:
    """Encode each comp's final-board options (MetaTFT's ``comp_details.options``) is not cached here;
    use the comps' own core units at their usual stars/items and check the nearest centroid."""
    ok = n = 0
    for c in m.comps:
        units = [(u, c.star_target(u), int(round(s.get("items", 0)))) for u, s in c.unit_stats.items()
                 if s.get("pcnt", 0) >= 0.5]
        if not units:
            continue
        n += 1
        got = nearest(m, encode(m, units), 1)
        ok += int(bool(got) and got[0][0].id == c.id)
    return {"comps": n, "top1": round(ok / n, 3) if n else None}


# ---------------------------------------------------------------------------
# locked comp: variations, builds, stars, matchups; picker catalog; unit lists for the page
# ---------------------------------------------------------------------------

def unit_brief(m: Meta, units: Iterable[UnitObs], traits: Iterable[dict[str, Any]] = ()) -> list[dict[str, Any]]:
    hint = [t for t in (m.trait_id(x.get("name")) for x in traits) if t]
    out = []
    for u in units:
        uid = m.unit_id(u.name, hint)
        items = []
        for i in u.items:
            iid = m.item_id(i.get("item_id"), i.get("name"))
            items.append({"id": iid, "name": m.items.get(iid or "", {}).get("name") or i.get("name") or i.get("item_id")})
        out.append({"id": uid, "name": m.unit_name(uid) if uid else (u.name or None), "star": u.star,
                    "cost": m.units[uid].cost if uid else None, "zone": u.zone, "items": items})
    return out


def _brief(m: Meta, uid: str, have: set[str] | None = None) -> dict[str, Any]:
    u = m.units.get(uid)
    d: dict[str, Any] = {"id": uid, "unit": u.name if u else uid, "cost": u.cost if u else None}
    if have is not None:
        d["have"] = uid in have
    return d


# tiers by MetaTFT average place (our cut-offs, about the top 10 % / 25 % / 45 % / 75 % of Set 19's comps)
TIERS = ((4.10, "S"), (4.30, "A"), (4.55, "B"), (4.95, "C"))
TRAIT_STYLE = {1: "bronze", 2: "silver", 3: "gold"}


def tier(avg: float) -> str:
    return next((t for cut, t in TIERS if avg < cut), "D")


def _item(m: Meta, iid: str) -> dict[str, Any]:
    return {"id": iid, "name": m.items.get(iid, {}).get("name", iid)}


def head(m: Meta, c: Comp, mine: Held | None = None) -> dict[str, Any]:
    """MetaTFT's comp row: tier, plan, pick rate, active traits, and the units with their carries' items."""
    have = set(mine.copies) if mine else set()
    w = core(c)
    units = [u for u in sorted(w, key=lambda x: -w[x]) if u in m.units][:10]
    carries = [u for u, _ in sorted(((u, sum(b["count"] for b in c.builds.get(u, []))) for u in units),
                                    key=lambda x: -x[1]) if c.builds.get(u)][:3]
    order = carries + sorted((u for u in units if u not in carries), key=lambda u: (-m.units[u].cost, m.unit_name(u)))
    out_units = []
    for u in order:
        d = _brief(m, u, have)
        d.update({"star_target": c.star_target(u), "have_star": mine.best_star.get(u) if mine else None,
                  "items": [_item(m, i) for i in c.builds[u][0]["items"]] if u in carries else []})
        out_units.append(d)
    counts: dict[str, int] = {}
    for u in units:
        if w[u] >= 0.5:
            for t in m.units[u].traits:
                counts[t] = counts.get(t, 0) + 1
    traits = []
    for t, n in counts.items():
        bps = (m.traits.get(t) or {}).get("breakpoints") or []
        idx = sum(1 for b in bps if b <= n)
        if idx == 0:
            continue
        style = "unique" if len(bps) == 1 else TRAIT_STYLE.get(idx, "prismatic")
        traits.append({"id": t, "name": (m.traits.get(t) or {}).get("name", t), "count": n, "style": style, "tier": idx})
    traits.sort(key=lambda t: (t["style"] == "unique", -t["tier"], -t["count"]))
    games = (m.total_boards or 0) / 8
    return {"comp_id": c.id, "name": c.name, "tier": tier(c.avg), "avg": round(c.avg, 2), "count": c.count,
            "pick": round(c.count / games, 2) if games else None,
            "plan": {"kind": "reroll", "level": c.reroll_level} if c.reroll_level else {"kind": "fast", "level": c.main_level},
            "traits": traits, "units": out_units}


def positioning(m: Meta, c: Comp, units: list[str]) -> list[dict[str, Any]]:
    """Each unit on its most played hex (cell_N: N = 7·row + col + 1, row 0 = back row); a taken hex goes to
    the unit that's played there more, the other takes its next most played one."""
    taken: dict[int, str] = {}
    out = []
    for u in units:
        for cell, _ in c.positions.get(u, []):
            if cell not in taken and 1 <= cell <= 28:
                taken[cell] = u
                out.append({**_brief(m, u), "cell": cell})
                break
    return out


def variations(m: Meta, c: Comp, mine: Held, st: GameState,
               players: dict[str, dict[str, Any] | None]) -> dict[str, Any]:
    """What the locked comp looks like in MetaTFT's games: final boards per level with their average
    place, early boards (with win rates), carry builds, the value of each star level, and how the comp
    does when the lobby's comps are in the game (MetaTFT ``counters``: + is worse for you)."""
    have = set(mine.copies)
    level = st.level or st.me.level or 0

    def row(o: dict[str, Any]) -> dict[str, Any]:
        units = sorted((_brief(m, u, have) for u in o["units"]), key=lambda x: (-(x["cost"] or 0), x["unit"]))
        n_have = sum(1 for x in units if x["have"])
        return {"units": units, "avg": None if o.get("avg") is None else round(o["avg"], 2), "count": o["count"],
                "win": o.get("win"), "have": n_have, "missing": len(units) - n_have}

    opts: dict[int, list[dict[str, Any]]] = {}
    for lv, rows in sorted(c.options.items()):
        rs = [row(o) for o in rows]
        if not rs:
            continue
        floor = max(30, 0.02 * max(r["count"] for r in rs))
        solid = [r for r in rs if r["count"] >= floor] or rs
        best = min(solid, key=lambda r: r["avg"] if r["avg"] is not None else 9)
        close = max(rs, key=lambda r: (r["have"] / max(1, len(r["units"])), r["count"]))
        for r in rs:
            r["best"] = r is best
            r["closest"] = r is close and r["have"] > 0
        opts[lv] = rs[:8]
    levels = sorted(opts)
    want = max(level, c.main_level)               # the endgame you're heading for, or where you already are
    default = next((lv for lv in levels if lv >= want), levels[-1] if levels else None)
    early = {lv: [row(o) for o in rows[:4]] for lv, rows in sorted(c.early.items())}

    carries = sorted(c.builds.items(), key=lambda kv: -sum(b["count"] for b in kv[1]))[:3]
    builds = [{**_brief(m, uid, have),
               "builds": [{"items": [_item(m, i) for i in b["items"]],
                           "avg": None if b["avg"] is None else round(b["avg"], 2), "count": b["count"]}
                          for b in bs]} for uid, bs in carries]

    stars = []
    for uid, s in sorted(c.unit_stats.items(), key=lambda kv: -kv[1].get("pcnt", 0)):
        if s.get("pcnt", 0) < CORE_MIN or uid not in m.units:
            continue
        tiers = {int(t["tier"]): {"avg": None if t.get("avg") is None else round(t["avg"], 2),
                                  "share": round(t.get("pcnt", 0), 3)} for t in s.get("tiers") or [] if t.get("tier")}
        stars.append({**_brief(m, uid, have), "play": round(s.get("pcnt", 0), 2), "tiers": tiers,
                      "have_star": mine.best_star.get(uid), "target": c.star_target(uid)})

    matchups = []
    for name, cls in players.items():
        if name == "self" or not cls or name not in st.players or not st.players[name].alive:
            continue
        pc = c.counters.get(cls["comp_id"])
        if pc is not None:
            matchups.append({"player": name, "comp": cls["name"], "place_change": round(pc, 2),
                             "same": cls["comp_id"] == c.id})
    matchups.sort(key=lambda x: -x["place_change"])
    hd = head(m, c, mine)
    # MetaTFT counters: the comps whose presence moves this comp's average place the most (not itself)
    cnt = [(cid, pc) for cid, pc in c.counters.items() if cid != c.id and m.comp(cid) is not None]
    counters = {"worst": [{"comp_id": cid, "name": m.comp(cid).name, "place_change": round(pc, 2)}
                          for cid, pc in sorted(cnt, key=lambda x: -x[1])[:5] if pc > 0],
                "best": [{"comp_id": cid, "name": m.comp(cid).name, "place_change": round(pc, 2)}
                         for cid, pc in sorted(cnt, key=lambda x: x[1])[:5] if pc < 0],
                "self": round(c.counters[c.id], 2) if c.id in c.counters else None}
    trait_stats = []
    for t in c.trait_stats[:10]:
        info = m.traits.get(t["trait"]) or {}
        trait_stats.append({"id": t["trait"], "name": info.get("name", t["trait"]), "count": t["count"],
                            "share": round(t["count"] / c.count, 2) if c.count else None,
                            "levels": [{"level": lv["level"], "units": (info.get("breakpoints") or [None] * 9)[lv["level"] - 1]
                                        if lv["level"] - 1 < len(info.get("breakpoints") or []) else None,
                                        "avg": None if lv["avg"] is None else round(lv["avg"], 2),
                                        "share": round(lv["count"] / t["count"], 2) if t["count"] else None}
                                       for lv in t["levels"]]})
    return {**hd, "levels": levels,
            "default_level": default, "options": opts, "early": early, "builds": builds, "stars": stars,
            "matchups": matchups, "main_level": c.main_level, "reroll_level": c.reroll_level,
            "final_levels": {k: round(v, 3) for k, v in sorted(c.final_levels.items())},
            "positioning": positioning(m, c, [u["id"] for u in hd["units"]]),
            "levelling": [{"level": lv, "round": r} for r, lv in sorted(c.levels, key=lambda x: x[1])],
            "rerolls": {lv: round(n, 1) for lv, n in sorted(c.rerolls.items()) if n >= 1.0},
            "trait_stats": trait_stats, "counters": counters}


def catalog(m: Meta, ranked: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every comp for the picker, in reach order, with its core units."""
    out = []
    for i, r in enumerate(ranked):
        c = m.comp(r["comp_id"])
        if c is None:
            continue
        w = core(c)
        units = [_brief(m, u) for u in sorted(w, key=lambda x: -w[x]) if u in m.units][:9]
        out.append({"comp_id": c.id, "name": c.name, "avg": round(c.avg, 2), "count": c.count, "rank": i + 1,
                    "score": r["score"], "unit_fit": r["unit_fit"], "main_level": c.main_level,
                    "reroll_level": c.reroll_level, "units": units, "tier": tier(c.avg),
                    "search": search_keys(m, c)})
    return out


SEARCH_UNIT_MIN = 0.15      # a unit the comp plays on at least this share of its boards is searchable


def search_keys(m: Meta, c: Comp) -> dict[str, list[str]]:
    """What the picker's search matches besides the comp's name (user request 2026-12-06: search comps by units
    and traits): every unit the comp plays on 15 %+ of its boards, and its traits (its own, and any it runs on
    30 %+ of its boards)."""
    us = {u for u, st in c.unit_stats.items() if st.get("pcnt", 0) >= SEARCH_UNIT_MIN} | set(c.units)
    tids = {re.sub(r"_\d+$", "", t) for t in c.traits}
    tids |= {t["trait"] for t in c.trait_stats if c.count and t.get("count", 0) >= 0.3 * c.count}
    units = sorted({m.unit_name(u) for u in us if u in m.units})
    traits = sorted({(m.traits.get(t) or {}).get("name") or t for t in tids if t in m.traits})
    return {"units": units, "traits": traits}

