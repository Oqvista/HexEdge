"""Board strength: how hard a board fights (user request 2026-12-05: "rework the strongest board evaluation").

The old measure was gold value (unit cost × 1/3/9 for the stars + 4 per item). Gold isn't fighting power: a
4-cost 1★ isn't four 1-cost 1★s, and three items on one carry are worth far more than three items spread out.

Research (2026-12-05):

* What decides a TFT fight is the board itself: units, star levels, items, traits and positions. A round
  predictor trained on ~4.8 M ranked rounds (hubkrieb/tft-round-prediction, patches 16.1-16.4) reaches
  ROC AUC 0.80 from the units, traits and total board cost alone; adding where units and items stand gets
  it to 0.91. Augments are invisible to it, and fight randomness caps every model.
* Scouting guides judge a board by its star levels first, then the items on its main carry and tank, then
  trait breakpoints and combat augments (haiana, GameTruth, EONSR; ElbroC).
* **Lanchester's square law** (aimed fire: every unit can hit every enemy): a side's fighting strength is
  its total durability times its total damage output, so two boards compare by ΣEHP × ΣDPS. That gives
  each extra unit, star and item its due weight, which a sum of gold values doesn't.

The model (``Params``; weights fitted on your recorded games, see :func:`calibrate`):

* per unit, from MetaTFT's unit stats: **EHP** = HP × (1 + mean(armor, MR)/100) plus the ability's heals
  and shields per cast; **DPS** = AD × attack speed × crit + ``spell`` × ability damage per cast × casts per
  second (10 mana per attack, plus mana from taking hits). Stars: HP × 1.8 per star (Riot's standard
  scaling), AD and ability values from MetaTFT's per-star tables;
* what the stats miss: a pricier unit's ability (× (1 + ``cost`` × (cost − 1))) and star levels growing
  abilities faster than stats (× (1 + ``star`` × (stars − 1))), both on EHP and DPS;
* each completed item multiplies its holder's EHP and DPS by (1 + ``item``) (a radiant counts 1.5, an
  artifact 1.25, a component 0.35);
* each active trait breakpoint multiplies the team by (1 + ``trait``) (by tier: bronze 1, silver 2, ...);
* combat augments are items on the board's best unit (silver 3 / gold 4 / prismatic 6 "gold" ÷ 4);
* strength = √(ΣEHP × ΣDPS) × trait multiplier. Unrecognised units count as the board's average unit.

Unused items on the bench aren't fighting yet, so they're not in strength (they stay in the board's gold
value, which still drives lobby tempo).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable

from .meta import Meta

STAR_HP = {1: 1.0, 2: 1.8, 3: 3.24, 4: 5.832}
ITEM_WEIGHT = {"completed": 1.0, "emblem": 0.6, "artifact": 1.25, "radiant": 1.5, "component": 0.35,
               "other": 0.5, "unknown": 0.8}
DEFAULT_COMBAT = {"hp": 750.0, "armor": 40.0, "mr": 40.0, "ad": [50.0, 75.0, 112.5, 168.75], "as": 0.7,
                  "range": 2, "mana": 60.0, "mana0": 20.0, "crit": 0.25, "crit_mult": 1.4,
                  "spell": [200.0, 300.0, 450.0, 900.0], "sustain": [0.0] * 4}


@dataclass(frozen=True)
class Params:
    """Fitted 2026-12-05 on 12 recorded standard games (1,591 boards): of two boards in the same round, the
    stronger loses less HP next round in 69 % of pairs (gold value: 64 %), over the next 3 rounds 66 % (62 %),
    each game scored with weights fitted on the other 11. Near-ties were broken towards item and trait weight
    (every source stresses both; the data is indifferent between item 0.1 and 0.22)."""

    item: float = 0.22        # per completed item on a unit: its EHP and DPS × (1 + item)
    trait: float = 0.02       # per active trait tier: the team × (1 + trait)
    spell: float = 0.1        # weight of ability damage next to auto attacks (ability tables are noisy)
    fight_s: float = 20.0     # seconds a fight lasts (casts per fight)
    hit_mana: float = 1.5     # mana gained per second from being hit, as a multiple of attack mana
    cost: float = 0.5         # unit × (1 + cost × (cost - 1)): what stats miss of a pricier unit's ability
    star: float = 0.7         # unit × (1 + star × (stars - 1)): abilities grow faster than stats
    aug: float = 0.5          # weight of combat augments (as items on the best unit)


PARAMS = Params()


@dataclass
class UnitPower:
    name: str | None
    ehp: float
    dps: float
    items: int = 0
    known: bool = True

    @property
    def power(self) -> float:
        return math.sqrt(max(self.ehp, 0.0) * max(self.dps, 0.0))


@dataclass
class Strength:
    strength: float
    ehp: float
    dps: float
    trait_mult: float
    units: list[UnitPower] = field(default_factory=list)
    unknown: int = 0
    aug_items: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        carry = max((u for u in self.units if u.known), key=lambda u: u.dps, default=None)
        tank = max((u for u in self.units if u.known), key=lambda u: u.ehp, default=None)
        return {"strength": round(self.strength, 1), "ehp": round(self.ehp), "dps": round(self.dps),
                "trait_mult": round(self.trait_mult, 3), "units": len(self.units), "unknown": self.unknown,
                "carry": carry.name if carry else None, "tank": tank.name if tank else None,
                "aug_items": round(self.aug_items, 2)}


def unit_power(m: Meta, name: str | None, star: int | None, items: Iterable[dict[str, Any]] = (),
               p: Params = PARAMS) -> UnitPower | None:
    uid = m.unit_id(name)
    if uid is None:
        return None
    u = m.units[uid]
    c = u.combat or DEFAULT_COMBAT
    s = max(1, min(int(star or 1), 4))
    hp = c["hp"] * STAR_HP[s]
    resist = (c["armor"] + c["mr"]) / 2.0
    attacks_ps = c["as"]
    # casts per fight: 10 mana per attack plus mana from taking hits, starting from initial mana
    mana_ps = 10.0 * attacks_ps * (1.0 + p.hit_mana * (1.0 if c["range"] <= 1 else 0.5))
    casts = 0.0
    if c["mana"] > 0:
        casts = max(0.0, (c["mana0"] + mana_ps * p.fight_s) / c["mana"])
    sustain = c["sustain"][s - 1] * min(casts, 3.0)
    ehp = hp * (1.0 + resist / 100.0) + sustain
    crit = 1.0 + c["crit"] * (c["crit_mult"] - 1.0)
    dps = c["ad"][s - 1] * attacks_ps * crit + p.spell * c["spell"][s - 1] * casts / p.fight_s
    n = 0
    mult = (1.0 + p.cost * (min(u.cost, 5) - 1)) * (1.0 + p.star * (s - 1))
    for it in items:
        kind = m.item_kind(m.item_id(it.get("item_id"), it.get("name")))
        w = ITEM_WEIGHT.get(kind, 0.8)
        mult *= 1.0 + p.item * w
        n += 1
    return UnitPower(name=u.name, ehp=ehp * mult, dps=dps * mult, items=n)


def trait_tiers(m: Meta, traits: Iterable[dict[str, Any]]) -> int:
    """Active trait breakpoints, by tier (a trait at its second breakpoint counts 2)."""
    n = 0
    for t in traits or []:
        if not t.get("active"):
            continue
        tid = t.get("trait_id") or m.trait_id(t.get("name"))
        bps = (m.traits.get(tid or "") or {}).get("breakpoints") or []
        cnt = t.get("count") or 0
        n += max(1, sum(1 for b in bps if cnt >= b)) if bps else 1
    return n


def board_strength(m: Meta, units: Iterable[Any], traits: Iterable[dict[str, Any]] = (),
                   aug_power: float = 0.0, p: Params = PARAMS) -> Strength | None:
    """Fighting strength of the units on the board (``zone == "board"``); None without a recognised unit."""
    known: list[UnitPower] = []
    unknown = 0
    for u in units:
        g = (lambda k: getattr(u, k, None)) if not isinstance(u, dict) else u.get
        if (g("zone") or "board") != "board":
            continue
        up = unit_power(m, g("name"), g("star"), g("items") or [], p)
        if up is None:
            unknown += 1
        else:
            known.append(up)
    if not known:
        return None
    ehp = sum(u.ehp for u in known)
    dps = sum(u.dps for u in known)
    if unknown:
        ehp += unknown * ehp / len(known)
        dps += unknown * dps / len(known)
    aug_items = p.aug * max(0.0, aug_power) / 4.0
    if aug_items:
        best = max(known, key=lambda u: u.dps)
        gain = (1.0 + p.item) ** aug_items - 1.0
        ehp += best.ehp * gain
        dps += best.dps * gain
    tm = (1.0 + p.trait) ** trait_tiers(m, traits)
    return Strength(strength=math.sqrt(ehp * dps) * tm / 10.0, ehp=ehp, dps=dps, trait_mult=tm,
                    units=known, unknown=unknown, aug_items=aug_items)


def ratio_label(r: float | None) -> str | None:
    """How a board compares with yours, in words a glance takes in."""
    if r is None:
        return None
    if r >= 1.35:
        return "much stronger"
    if r >= 1.1:
        return "stronger"
    if r > 0.91:
        return "even"
    if r > 0.74:
        return "weaker"
    return "much weaker"
