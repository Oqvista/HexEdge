"""What augments do to a game, for every evaluation that can use them (user request 2026-11-29).

Augments are read for every player (the recorder's augment stage; slots voted in :mod:`.state`). This
module turns them into effects; the evaluations use those effects:

* **Economy** (:mod:`.plan`): gold, XP and free rerolls that arrive every round or stage (Hustler +3 a
  combat round and no interest, Money Monsoon, Royalties, Money Hungry per stage, Late Game Scaling and
  Going Long XP, Epoch XP + rolls per stage, Trade Sector / Commerce Core rolls per round, Explosive
  Growth for 3 rounds, Time Skip's shop pause and XP lump, Capital Gains' payout), interest changes
  (none for Hustler / Going Long, a cap of 10 for Hedge Fund, +2 for Investment Strategy II), cheaper or
  better XP (Level Up! +2 XP per buy, Upward Mobility 1 gold off), rolls when levelling (Shopping
  Spree, Upward Mobility), at a level (Epic Rolldown at 8, Max Build at 9) and gold at a level (Late
  Game Specialist at 9), and refunded rolls (Prismatic Ticket: a roll is free with chance p, so a shop
  costs 2·(1-p) gold on average). One-off gold, XP and units are not modelled: they're already in what
  the recorder reads afterwards.
* **Plan** (:mod:`.comps`, :mod:`.advice`): trait augments (MetaTFT ``associatedTraits``: crowns,
  circlets, trait augments) and hero augments (the unit they grant) pull towards comps that play that
  trait or unit; reroll augments (MetaTFT's ``Augment.Category.Reroll`` and those that hand out copies)
  towards reroll comps; econ and XP augments towards fast 8/9 (an econ augment is weak in stages 2-3 and
  spikes in stage 4; a second one or a prismatic one points to fast 9). Duplicator Deal forbids 3★.
* **Opponents** (:mod:`.enemies`, :mod:`.lobby`): the same signals say what an opponent is building
  before the board shows it (a trait augment locks a line; two players on one trait contest each other),
  how greedy they are (econ vs combat), when they spike (Epic Rolldown at 8, Time Skip's XP, Golden Egg's
  hatch), and how much stronger their board is than its units (a combat augment counts as an item:
  silver 3, gold 4, prismatic 6 gold, the scale of :data:`.lobby.ITEM_VALUE`).

Never computed: augment win rates or average placements (standing rule; MetaTFT has none for this set).
Which mechanic an augment has comes from the table below; its numbers come from MetaTFT's curve values,
so a patch that changes a number needs no code change.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from .meta import Meta, norm
from .state import Player, rounds_between, stage_key

POWER = {"Silver": 3.0, "Gold": 4.0, "Prismatic": 6.0}       # combat augment as board value (gold)
TIER = {1: "Silver", 2: "Gold", 3: "Prismatic"}


def cv(e: dict[str, Any], *keys: str, default: float = 0.0) -> float:
    """A curve value of a MetaTFT augment entry (first key that exists)."""
    for k in keys:
        for src in (e.get("curveValues") or {}, e.get("curveTable") or {}):
            v = src.get(k)
            if v:
                try:
                    return float(v[0][1])
                except (TypeError, ValueError, IndexError):
                    continue
    return default


@dataclass
class Effects:
    """Summed economic effects of one player's augments."""

    gold_round: float = 0.0            # every round
    gold_pvp: float = 0.0              # every player-combat round (Hustler)
    gold_stage: float = 0.0            # at the first round of each stage (Money Hungry)
    gold_carousel: float = 0.0         # Hard Bargain
    xp_pvp: float = 0.0                # every player-combat round (Late Game Scaling, Going Long, Patient Study)
    xp_stage: float = 0.0              # Epoch
    xp_until: list[tuple[str, float]] = field(default_factory=list)   # (last round, XP per round): Explosive Growth
    xp_at: list[tuple[str, float]] = field(default_factory=list)      # (round, XP): Time Skip's lump
    shop_off_until: str | None = None  # Time Skip: no shop up to this round
    no_interest: bool = False
    interest_cap: int = 5
    xp_buy_bonus: int = 0              # Level Up!
    xp_cost_cut: int = 0               # Upward Mobility
    rolls_round: float = 0.0           # Trade Sector, Commerce Core
    rolls_stage: float = 0.0           # Epoch, reroll.exe
    roll_refund: float = 0.0           # Prismatic Ticket
    rolls_per_level: float = 0.0       # Upward Mobility (+2), Shopping Spree (level + 1, see rolls_level_plus)
    rolls_level_plus: bool = False
    rolls_at_level: dict[int, float] = field(default_factory=dict)    # Epic Rolldown {8: 20}, Max Build {9: 3}
    gold_at_level: dict[int, float] = field(default_factory=dict)     # Late Game Specialist {9: 27}
    gold_per_level: float = 0.0        # Birthday Present
    invested: bool = False             # Invested+: a roll per 10 gold above 50 (max 80) each round
    capital_gains: tuple[str, float] | None = None   # (payout round, ratio of the stored interest)
    no_3star: bool = False             # Duplicator Deal

    @property
    def roll_cost(self) -> float:
        return 2.0 * (1.0 - self.roll_refund)

    def xp_buy(self) -> tuple[int, int]:
        """(gold, XP) of one XP purchase."""
        return 4 - self.xp_cost_cut, 4 + self.xp_buy_bonus

    def interest(self, gold: int) -> int:
        return 0 if self.no_interest else min(self.interest_cap, max(0, gold) // 10)

    def active(self) -> bool:
        return self != Effects()


@dataclass
class Aug:
    """One recognised augment and what it means."""

    id: str | None
    name: str
    tier: str | None
    slot: Any
    round: str | None                  # the augment round it was picked in
    icon: str | None
    kinds: set[str]                    # econ / xp / rolls / combat / items / trait / hero / emblem / misc
    traits: list[str]                  # trait ids it's tied to
    units: list[str]                   # unit ids it grants or turns into a hero
    hero: str | None = None
    style: str | None = None           # reroll | fast | one_cost
    power: float = 0.0
    inferred: bool = False             # not read: implied by its hero on the board

    def brief(self, m: Meta) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "tier": self.tier, "round": self.round, "icon": icon_name(self),
                "kinds": sorted(self.kinds), "style": self.style,
                "traits": [(m.traits.get(t) or {}).get("name", t) for t in self.traits],
                "units": [m.unit_name(u) for u in self.units], "hero": m.unit_name(self.hero) if self.hero else None,
                "inferred": self.inferred}


def icon_file(picture: str | None, tier: str | None) -> str | None:
    """Stored name of an augment's tier picture: the recorder's render ``<picture>__<tier>.png`` with
    anything but a-z, 0-9 and _ made _ (``static/icons/augments/``)."""
    if not picture or not tier:
        return None
    return re.sub(r"[^a-z0-9_]", "_", f"{picture.lower()}__{tier.lower()}") + ".png"


def icon_name(a: Aug) -> str | None:
    return a.icon


# ---------------------------------------------------------------------------
# reading MetaTFT entries
# ---------------------------------------------------------------------------

def _units_in(m: Meta, e: dict[str, Any]) -> list[str]:
    """Shop units an augment's text hands out ("Gain a Varus, an Olaf, and a Camille"), in text order."""
    desc = re.sub(r"<[^>]+>", " ", e.get("desc") or "")
    if "Gain" not in desc:
        return []
    found = []
    for u in m.units.values():
        hit = re.search(r"\b(?:a|an|\d)\s+(?:\d-star\s+)?" + re.escape(u.name) + r"(?![\w'])", desc)
        if hit:
            found.append((hit.start(), u.id))
    return [uid for _, uid in sorted(found)]


def _style(api: str, tags: set[str], manual: set[str], e: dict[str, Any]) -> str | None:
    if re.match(r"DA_EarlyLearnings", api):
        return "one_cost"
    if ("Augment.Category.Reroll" in tags or re.match(r"DA_(WorththeWait|Cloning|18_WeightTheWorth|"
                                                     r"KDA19_StarPower|DoubleTrouble|InvestmentStrategy)", api)):
        return "reroll"
    if re.match(r"DA_(DuplicatorDeal|LateGame|EpicRolldown|MaxBuild|GildedSteel|GoingLong|LevelUp|"
                r"UpwardMobility|ShoppingSpree|KnowledgeDownload|TimeSkip|ExplosiveGrowth|Epoch|SilverSpoon|"
                r"HedgeFund|MoneyMonsoon|Royalties|GoldenEgg)", api) or "Augment.Property.GrantsXP" in tags:
        return "fast"
    if "Augment.Category.Economic" in tags:
        return "fast"                      # an econ augment points to a later, bigger spend
    return None


def parse(m: Meta, raw: dict[str, Any], slot: Any = None) -> Aug | None:
    """An augment as the recorder reports it (``augment_id``, ``name``, ``tier_seen``, ``slot``)."""
    e = m.augment_entry(raw.get("augment_id"), raw.get("name"))
    name = raw.get("name") or (e or {}).get("name")
    if not name:
        return None
    tier = raw.get("tier_seen") or (e or {}).get("rarity") or TIER.get(raw.get("tier"))
    slot = raw.get("slot", slot)
    rnd = None
    if isinstance(slot, int) and 1 <= slot <= len(m.augment_rounds):
        rnd = m.augment_rounds[slot - 1]
    if e is None:
        return Aug(raw.get("augment_id"), name, tier, slot, rnd, None, {"misc"}, [], [])
    api = e.get("apiName") or ""
    tags = set(e.get("tags") or [])
    manual = set(e.get("manual_tags") or [])
    kinds = set(manual) - {"scaling"}
    if "Augment.Property.GrantsXP" in tags:
        kinds.add("xp")
    if "Augment.Category.Reroll" in tags:
        kinds.add("rolls")
    if "Augment.Category.GrantsEmblem" in tags or "Emblem" in (e.get("desc") or ""):
        kinds.add("emblem")
    traits = [t for t in e.get("associatedTraits") or [] if t in m.traits]
    if traits:
        kinds.add("trait")
    units = _units_in(m, e)
    hero = None
    if "Augment.Category.Hero" in tags or re.search(r"HeroAugment", api):
        kinds.add("hero")
        hero = units[0] if units else None
    power = POWER.get(tier or "", 0.0) if ("combat" in manual or "scaling" in manual) and not (
        "econ" in manual and "combat" not in manual) else 0.0
    pic = icon_file(e.get("icon"), e.get("rarity") or tier)
    return Aug(raw.get("augment_id") or api, name, tier, slot, rnd, pic, kinds, traits, units, hero,
               _style(api, tags, manual, e), power)


def effects(m: Meta, augs: Iterable[Aug]) -> Effects:
    """The economic effects of a set of augments (numbers from MetaTFT's curve values)."""
    ef = Effects()
    for a in augs:
        e = m.augment_entry(a.id, a.name)
        if e is None:
            continue
        api = e.get("apiName") or ""
        if api == "DA_Hustler":
            ef.no_interest = True
            ef.gold_pvp += cv(e, "RoundStartBonusGold", default=3)
        elif api == "DA_GoingLong":
            ef.no_interest = True
            ef.xp_pvp += cv(e, "RoundStartBonusXp", default=4)
        elif api == "DA_HedgeFund":
            ef.interest_cap = max(ef.interest_cap, 10)
        elif api == "DA_InvestmentStrategy":
            ef.interest_cap = max(ef.interest_cap, 5 + int(cv(e, "MaxInterestInc", default=2)))
        elif api == "DA_MoneyMonsoon":
            ef.gold_round += cv(e, "GoldPerRoundMonsoon", default=7)
        elif api == "DA_Royalties":
            ef.gold_round += cv(e, "RecurringGold", default=2)
        elif api.startswith("DA_MoneyHungry"):
            ef.gold_stage += cv(e, "GoldPerStage", "GoldPerStagePlus", default=7)
        elif api == "DA_HardBargain":
            ef.gold_carousel += cv(e, "Gold", default=8)
        elif api == "DA_LateGameScaling":
            ef.xp_pvp += cv(e, "XPGain", default=2)
        elif api == "DA_PatientStudy":
            ef.xp_pvp += (cv(e, "XPBonusWin", default=2) + cv(e, "XPBonusLose", default=3)) / 2
        elif api.startswith("DA_Epoch"):
            ef.xp_stage += cv(e, "EpochXP", "EpochPlusXP", default=4)
            ef.rolls_stage += cv(e, "EpochRerolls", "EpochPlusRerolls", default=2)
        elif api == "DA_Glitterbomb19_RerollExe":
            ef.rolls_stage += cv(e, "BaseRerolls", default=2)
        elif api.startswith("DA_ExplosiveGrowth") and a.round:
            n = int(cv(e, "Rounds", default=3))
            last = _after(m, a.round, n)
            if last:
                ef.xp_until.append((last, cv(e, "XPPerRound", "XPPerRound_Plus", default=7)))
        elif api == "DA_TimeSkip" and a.round:
            n = int(cv(e, "RoundsSkipped", default=3))
            last = _after(m, a.round, n)
            if last:
                ef.shop_off_until = last
                nxt = _after(m, last, 1)
                if nxt:
                    ef.xp_at.append((nxt, cv(e, "ExperienceToAdd", default=32)))
        elif api.startswith("DA_CapitalGains"):
            r = f"{int(cv(e, 'Stage', default=3))}-{int(cv(e, 'Round', default=3))}"
            ef.capital_gains = (r, cv(e, "InterestRatio", default=1))
        elif api == "DA_LevelUp":
            ef.xp_buy_bonus += int(cv(e, "AdditionalXP", default=2))
        elif api == "DA_UpwardMobility":
            ef.xp_cost_cut += int(cv(e, "ReducedXPCost", default=1))
            ef.rolls_per_level += cv(e, "RerollsOnLevelUp", default=2)
        elif api == "DA_ShoppingSpree":
            ef.rolls_level_plus = True
            ef.rolls_per_level += cv(e, "BonusRollPerLevel", default=1)
        elif api.startswith("DA_TradeSector"):
            ef.rolls_round += 1
        elif api == "DA_CommerceCore":
            ef.rolls_round += cv(e, "PerTurnRerolls", default=3)
        elif api == "DA_PrismaticTicket":
            ef.roll_refund = max(ef.roll_refund, cv(e, "PrismaticChance", default=45) / 100.0)
        elif api == "DA_EpicRolldown":
            lv = int(cv(e, "Level", default=8))
            ef.rolls_at_level[lv] = ef.rolls_at_level.get(lv, 0) + cv(e, "Rerolls", default=20)
        elif api == "DA_MaxBuild":
            lv = int(cv(e, "Level", default=9))
            ef.rolls_at_level[lv] = ef.rolls_at_level.get(lv, 0) + cv(e, "RewardRolls", default=3)
        elif api == "DA_LateGameSpecialist":
            lv = int(cv(e, "LevelReq", default=9))
            ef.gold_at_level[lv] = ef.gold_at_level.get(lv, 0) + cv(e, "NumGold", default=27)
        elif api == "DA_BirthdayPresent":
            ef.gold_per_level += cv(e, "Gold", default=1)
        elif api.startswith("DA_Invested"):
            ef.invested = True
        elif api == "DA_DuplicatorDeal":
            ef.no_3star = True
    return ef


def _after(m: Meta, rid: str, n: int) -> str | None:
    """The round ``n`` rounds after ``rid``."""
    k = stage_key(rid)
    ordered = [r for s in sorted(m.rounds) for r, _ in m.rounds[s]]
    later = [r for r in ordered if k is not None and stage_key(r) > k]
    return later[n - 1] if 0 < n <= len(later) else None


# ---------------------------------------------------------------------------
# a player's augments
# ---------------------------------------------------------------------------

@dataclass
class Profile:
    augs: list[Aug]
    effects: Effects

    @property
    def traits(self) -> dict[str, float]:
        """Trait id -> pull (crown/circlet/trait augment 1.0 each)."""
        out: dict[str, float] = {}
        for a in self.augs:
            for t in a.traits:
                out[t] = out.get(t, 0.0) + 1.0
        return out

    @property
    def units(self) -> dict[str, float]:
        """Unit id -> pull (hero augment 1.0, a unit a trait augment hands out 0.3)."""
        out: dict[str, float] = {}
        for a in self.augs:
            if a.hero:
                out[a.hero] = out.get(a.hero, 0.0) + 1.0
            elif "trait" in a.kinds:
                for u in a.units:
                    out[u] = out.get(u, 0.0) + 0.3
        return out

    def style(self) -> dict[str, float]:
        """reroll / fast / one_cost lean (each augment 1.0; a prismatic econ augment 1.5)."""
        out: dict[str, float] = {}
        for a in self.augs:
            if a.style:
                out[a.style] = out.get(a.style, 0.0) + (1.5 if a.tier == "Prismatic" and a.style == "fast" else 1.0)
        return out

    @property
    def power(self) -> float:
        return sum(a.power for a in self.augs)

    def counts(self) -> dict[str, int]:
        """econ (gold, XP, rolls: greed now) vs combat (fight, items, a committed trait or hero: tempo now)."""
        econ = combat = 0
        for a in self.augs:
            if a.kinds & {"trait", "hero", "combat"} or ("items" in a.kinds and "econ" not in a.kinds):
                combat += 1
            elif a.kinds & {"econ", "xp", "rolls"}:
                econ += 1
        return {"econ": econ, "combat": combat, "known": len(self.augs)}

    def brief(self, m: Meta) -> list[dict[str, Any]]:
        return [a.brief(m) for a in self.augs]


def hero_augment_of(m: Meta, uid: str | None) -> dict[str, Any] | None:
    """The hero augment that turns ``uid`` into its hero (MetaTFT ``Augment.Category.Hero``; Bite Marks for
    Elise in Set 19), or None."""
    if not uid:
        return None
    cache = getattr(m, "_hero_aug", None)
    if cache is None:
        cache = {}
        for e in (getattr(m, "aug_entries", None) or {}).values():      # MetaTFT's full entries (desc, tags)
            api = e.get("apiName") or ""
            if "Augment.Category.Hero" in set(e.get("tags") or []) or re.search(r"HeroAugment", api):
                units = _units_in(m, e)
                if units:
                    cache.setdefault(units[0], e)
        m._hero_aug = cache                      # type: ignore[attr-defined]
    return cache.get(uid)


def profile(m: Meta, p: Player | None, upto: str | None = None) -> Profile:
    """``p``'s augments (slot order); ``upto``: only those picked by that round (for past boards). A hero unit
    on their board (your label "X (Hero Augment)", 2026-11-30) adds its hero augment if no augment read says so:
    the strip may not have been read, but the hero only exists with it."""
    augs: list[Aug] = []
    if p is not None:
        for slot, raw in sorted(p.augments.items(), key=lambda kv: (not isinstance(kv[0], int), str(kv[0]))):
            a = parse(m, raw, slot)
            if a is None:
                continue
            if upto is not None and a.round and stage_key(a.round) and stage_key(upto) \
                    and stage_key(a.round) > stage_key(upto):
                continue
            augs.append(a)
        for base, seen in (getattr(p, "hero_units", None) or {}).items():
            uid = m.unit_id(base)
            if uid is None or any(a.hero == uid for a in augs):
                continue
            if upto is not None and seen and stage_key(seen) and stage_key(upto) and stage_key(seen) > stage_key(upto):
                continue
            e = hero_augment_of(m, uid)
            a = parse(m, {"augment_id": e.get("apiName"), "name": e.get("name")}, f"hero:{base}") if e else None
            if a is not None:
                a.round, a.inferred = seen, True
                augs.append(a)
    return Profile(augs, effects(m, augs))


def profile_from(m: Meta, raws: Iterable[dict[str, Any]], upto: str | None = None,
                 firsts: Iterable[str | None] = ()) -> Profile:
    """From an export's ``player_augments`` entry (``firsts``: the stage each was first seen)."""
    augs = []
    firsts = list(firsts)
    for i, raw in enumerate(raws):
        a = parse(m, raw)
        if a is None:
            continue
        seen = firsts[i] if i < len(firsts) else a.round
        if upto is not None and seen and stage_key(seen) and stage_key(upto) and stage_key(seen) > stage_key(upto):
            continue
        augs.append(a)
    return Profile(augs, effects(m, augs))


# ---------------------------------------------------------------------------
# augments and comps
# ---------------------------------------------------------------------------

def comp_traits(c: Any) -> dict[str, float]:
    """Trait id -> share of the comp's boards that play it (MetaTFT trait stats), else its listed traits."""
    out: dict[str, float] = {}
    for t in getattr(c, "trait_stats", None) or []:
        if c.count:
            out[t["trait"]] = max(out.get(t["trait"], 0.0), min(1.0, t["count"] / c.count))
    if not out:
        for t in getattr(c, "traits", None) or []:
            tid = re.sub(r"_\d+$", "", t)
            out[tid] = 1.0
    return out


def comp_fit(m: Meta, c: Any, prof: Profile) -> tuple[float, list[dict[str, Any]]]:
    """How well a comp uses a player's augments, -1..+1 per augment-signal, and which augments count.

    trait: the comp plays the augment's trait (share of its boards); hero: the comp plays the unit
    (MetaTFT play rate); style: reroll augments on reroll comps, econ/XP augments on fast 8/9 comps
    (half weight: they fit every comp a little), Duplicator Deal against comps that 3-star."""
    if not prof.augs:
        return 0.0, []
    ct = comp_traits(c)
    fit = 0.0
    why: list[dict[str, Any]] = []
    for a in prof.augs:
        v = 0.0
        if a.traits:
            v = max(ct.get(t, 0.0) for t in a.traits)
            v = v if v >= 0.3 else -0.25                      # a trait augment the comp doesn't use is wasted
        if a.hero:
            w = c.unit_weight(a.hero)
            v = max(v, w) if w >= 0.3 else (v if a.traits else -0.25)
        reroll = bool(getattr(c, "reroll_level", None))
        if a.style == "reroll":
            v += 0.5 if reroll else -0.15
        elif a.style == "one_cost":
            v += 0.6 if reroll and (c.reroll_level or 9) <= 5 else -0.1
        elif a.style == "fast":
            v += 0.25 if not reroll and c.main_level >= 8 else -0.1
        if v:
            fit += v
            if v >= 0.3:                                   # weak style hints count, unshown
                why.append({"augment": a.name, "icon": icon_name(a), "tier": a.tier,
                            "why": "trait" if a.traits else "hero" if a.hero else a.style})
    if prof.effects.no_3star and getattr(c, "reroll_level", None):
        fit -= 1.0
    return max(-1.5, min(2.0, fit)), why


def points_to(m: Meta, c: Any, prof: Profile) -> float:
    """How strongly an opponent's trait / hero augments point at comp ``c`` (0..1): for contest."""
    ct = comp_traits(c)
    best = 0.0
    for a in prof.augs:
        if a.traits:
            best = max(best, max(ct.get(t, 0.0) for t in a.traits))
        if a.hero and c.unit_weight(a.hero) >= 0.3:
            best = max(best, c.unit_weight(a.hero))
    return best


# ---------------------------------------------------------------------------
# augment spikes (opponents and you)
# ---------------------------------------------------------------------------

def spikes(m: Meta, prof: Profile, p: Player, stage: str | None) -> list[dict[str, Any]]:
    """Moments an augment makes a player suddenly stronger or richer, still to come."""
    out = []
    ef = prof.effects
    lvl = p.level or 0
    for lv, n in sorted(ef.rolls_at_level.items()):
        if lvl < lv:
            out.append({"kind": "rolls", "level": lv, "rolls": int(n), "label": f"{int(n)} rolls at {lv}"})
    for lv, g in sorted(ef.gold_at_level.items()):
        if lvl < lv:
            out.append({"kind": "gold", "level": lv, "gold": int(g), "label": f"+{int(g)} gold at {lv}"})
    for r, xp in ef.xp_at:
        if stage_key(stage) is None or stage_key(r) >= stage_key(stage):
            out.append({"kind": "xp", "round": r, "xp": int(xp), "in": rounds_between(stage, r),
                        "label": f"+{int(xp)} XP at {r}"})
    for a in prof.augs:
        e = m.augment_entry(a.id, a.name) or {}
        if e.get("apiName") == "DA_GoldenEgg" and a.round:
            hatch = _after(m, a.round, int(cv(e, "Rounds", default=11)))
            if hatch and (stage_key(stage) is None or stage_key(hatch) >= stage_key(stage)):
                out.append({"kind": "loot", "round": hatch, "in": rounds_between(stage, hatch),
                            "label": f"Golden Egg by {hatch}"})
    return out
