"""Which kind of augment to take next (user request 2026-11-30): econ (can you greed?), items, combat (do you
need power to keep up with the lobby?), direction, a trait augment (is the trait yours and uncontested?) or
a hero augment. It's a pick between kinds for the next augment round, never a ranking of augments by how
they place (no augment win rates, standing rule).

Sources (read 2026-11-30):

* TFTSense Study Hall (Set 18, patches 18.3-18.6): `augments guide`_ ("type first, OP second"), `HP
  management`_, `streaking`_, `tempo vs economy`_.
* MetaTFT's `economy guide`_ (Set 12, 2024) and BunnyMuffins' augment guides (`Set 13`_, `2-1`_).

Rules:

* **Items vs combat** (TFTSense): item augments "before carries are fully itemized", combat augments after;
  a combat augment on a 3-item carry "acts like a fourth item", on a 1-item carry it "multiplies a small
  number". Combat is the weak pick at 2-1 (both sources).
* **Strong vs weak board** at 2-1 / 3-2: strong (upgrades, a board ahead of the lobby, a win streak) takes
  items, "the default"; weak (no pairs, no upgrades, a board behind) takes econ, "the safe choice", to
  recover and 2-star later (TFTSense; MetaTFT: lose-streak "with little to no pairs or 2 stars, no items to
  slam, and an augment that gives you gold"). At 3-2 / 4-2: need to hit -> econ, need board strength ->
  items, items done but need power -> combat.
* **Can you greed?** Only with HP to bleed: TFTSense's floor is "two losses at the next stage's prices"
  (a loss = the stage's base damage + 1 per unit left; your recorded games' losses when measured). Below
  it, no econ; four or more such losses is healthy. Stage 4 "is where the bank goes to work", so a 4-2
  econ augment only pays for fast 9 (a second econ augment is what fast 9 needs: BunnyMuffins).
* **Streaks** (TFTSense): a win streak is worth holding (items keep it); a lose streak pays no more than
  winning until the 5th loss, so it's an econ plan only with the HP for it.
* **Contest:** a contested 4-cost line wants to roll before its contester, so econ helps (MetaTFT); a narrow
  trait augment wants nobody else on the trait (BunnyMuffins, Bamboo Gaming's search summary).
* **Direction** (TFTSense): when "you need a game plan, or you're doubling down on one"; a random emblem
  on a settled board only adds randomness. Trait augments need 1-2 of the trait's units first ("a naked
  trait augment is very risky": BunnyMuffins); hero augments need copies of the unit.
* **Comp plan:** XP augments for fast 8/9, reroll augments for reroll comps, gold while the direction is
  open (BunnyMuffins).

Scores are relative (the best kind first), not chances; the weights are ours.

.. _augments guide: https://tftsense.gg/study-hall/tft-augments-guide/
.. _HP management: https://tftsense.gg/study-hall/tft-hp-management/
.. _streaking: https://tftsense.gg/study-hall/tft-streaking-guide/
.. _tempo vs economy: https://tftsense.gg/study-hall/tft-tempo-vs-economy/
.. _economy guide: https://ghost.metatft.com/tft-economy-guide
.. _Set 13: https://bunnymuffins.lol/augment-guide-for-set-13/
.. _2-1: https://bunnymuffins.lol/?p=6753
"""

from __future__ import annotations

from typing import Any

from .augments import Effects, Profile, comp_traits, parse
from .meta import Meta
from .state import GameState, rounds_between, stage_key, stage_num

KINDS = ("econ", "items", "combat", "direction", "trait", "hero")
FLOOR_LOSSES = 2.0          # TFTSense: keep HP above two losses at the next stage's prices
HEALTHY_LOSSES = 4.0        # room to bleed a lose streak / an econ augment's slow start
FULL_ITEMS = 3              # a carry with 3 items is itemized
TIER_ORDER = {"Silver": 0, "Gold": 1, "Prismatic": 2}


def next_round(m: Meta, stage: str | None) -> str | None:
    """The first augment round at or after ``stage`` (the forecast's round, so the pick can be next round)."""
    k = stage_key(stage)
    later = [r for r in m.augment_rounds if stage_key(r) and (k is None or stage_key(r) >= k)]
    return min(later, key=stage_key) if later else None


def upcoming_round(m: Meta, stage: str | None, prof: Profile) -> str | None:
    """The augment round still to pick (user request 2026-12-05: the card stays until the last augment is
    picked). An augment round already picked (by its round, or because you hold as many augments as rounds up
    to it) hands over to the next one; None only once the last augment is in."""
    k = stage_key(stage)
    rounds = sorted((r for r in m.augment_rounds if stage_key(r)), key=stage_key)
    picked = {a.round for a in prof.augs if a.round}
    n = len([a for a in prof.augs if not a.inferred])
    for i, r in enumerate(rounds):
        if r in picked or n >= i + 1:
            continue
        if k is not None and stage_key(r) < k and i + 1 < len(rounds):
            continue                                      # an earlier round never read: look ahead
        return r
    return None


def offered(m: Meta, rnd: str, trait: str | None = None, hero: str | None = None) -> list[dict[str, Any]]:
    """MetaTFT's trait augments for ``trait`` (or hero augments for unit ``hero``) that show up at ``rnd``."""
    out = []
    for e in m.aug_entries.values():
        if rnd not in (e.get("rounds") or []):
            continue
        if m.double_up and "Augment.Mode.ExcludeDoubleUp" in (e.get("tags") or []):
            continue                            # never offered in Double Up (MetaTFT's mode tag, 2026-12-06)
        a = parse(m, {"augment_id": e.get("apiName"), "name": e.get("name")})
        if a is None or (trait and trait not in a.traits) or (hero and a.hero != hero):
            continue
        out.append({"name": a.name, "icon": a.icon, "tier": a.tier})
    return sorted(out, key=lambda x: (TIER_ORDER.get(x["tier"] or "", 3), x["name"]))[:4]


def pick(m: Meta, st: GameState, stage: str | None, lob: dict[str, Any], rc: dict[str, Any],
         base: Any = None) -> dict[str, Any] | None:
    """``stage``: the round the call is for (the forecast's); ``lob``: :func:`.lobby.lobby`; ``rc``:
    :func:`.comps.reachable` (your comp, holdings, augments and the opponents'); ``base``: the
    :class:`.lobby.Baseline` (what a loss costs per stage)."""
    prof: Profile = rc.get("profile") or Profile([], Effects())
    rnd = upcoming_round(m, stage, prof)
    if rnd is None:
        return None                                       # every augment is picked: the card goes away
    mine = rc["mine"]
    idx = m.augment_rounds.index(rnd)
    late = idx >= 2
    hp = st.hp if st.hp is not None else st.me.hp
    # HP in losses at the next stage's prices (the stage after the pick)
    nxt_stage = (stage_num(rnd) or 2) + 1
    if base is not None:
        dmg = base.damage_per_loss(f"{nxt_stage}-1")[0]
    else:
        from .lobby import ASSUMED_UNITS_LEFT, STAGE_BASE_DAMAGE
        dmg = STAGE_BASE_DAMAGE.get(nxt_stage, 17) + ASSUMED_UNITS_LEFT
    losses = hp / dmg if hp is not None and dmg else None
    rank = lob.get("my_board_rank")
    behind = bool(rank and rank["of"] >= 4 and rank["rank"] > (rank["of"] + 1) // 2)
    ahead = bool(rank and rank["of"] >= 4 and rank["rank"] <= 2)
    tempo = (lob.get("tempo") or {}).get("label")
    streak = st.streak or 0
    upgrades = sum(1 for s in mine.best_star.values() if s >= 2)
    pairs = sum(1 for n in mine.copies.values() if n % 3 == 2)          # one copy short of the next star
    itemized = sum(1 for _, _, n in mine.board if n >= FULL_ITEMS)
    rows = rc.get("comps") or []
    row = rows[0] if rows else None
    c = m.comp(row["comp_id"]) if row else None
    reroll = bool(c and c.reroll_level)
    fast9 = bool(c and not reroll and c.main_level >= 9)
    econ_held = prof.counts()["econ"]
    tgt = rc.get("target") or {}
    settled = bool(tgt.get("confirmed")) or bool(row and row.get("unit_fit", 0) >= 0.45)
    undecided = not settled and (not row or row.get("unit_fit", 0) < 0.3 or
                                 (len(rows) > 1 and rows[0]["score"] - rows[1]["score"] < 0.15))
    contested = bool(row and row.get("contest", 0) >= 0.5)
    strong = (not late) and (upgrades >= 2 or ahead or streak >= 3)
    weak = (not late) and (behind or (upgrades == 0 and pairs <= 1)) and not strong

    S = {k: 0.5 for k in KINDS}
    T: dict[str, list[str]] = {k: [] for k in KINDS}

    def add(k: str, v: float, tag: str | None = None) -> None:
        S[k] += v
        if tag and tag not in T[k]:
            T[k].append(tag)

    rank_tag = f"board #{rank['rank']}/{rank['of']}" if rank else None
    # items before the carry is itemized, combat after
    if itemized:
        add("combat", 0.45, "carry itemized" if itemized == 1 else f"{itemized} units itemized")
        add("items", -0.3)
    else:
        add("items", 0.3, "no 3-item carry")
        add("combat", -0.25)
    if idx == 0:
        add("combat", -0.4, "weak at 2-1")
    elif late:
        add("combat", 0.15)
    # strong board: items keep the streak; weak board: econ to recover
    if strong:
        add("items", 0.3, f"{upgrades} upgrades" if upgrades >= 2 else rank_tag if ahead else f"win streak {streak}")
        add("econ", -0.1)
    elif weak:
        add("econ", 0.4, "no pairs" if upgrades == 0 and pairs <= 1 else rank_tag)
        add("items", -0.1)
    if late and behind:
        add("combat" if itemized else "items", 0.3, rank_tag)
    if streak >= 2:
        add("items", 0.2, f"win streak {streak}")
    elif streak <= -3:
        add("econ", 0.25 if losses is None or losses >= HEALTHY_LOSSES else 0.0, f"lose streak {-streak}")
    # can you greed: HP in losses at the next stage's prices
    if losses is not None:
        ltag = f"{losses:.1f} losses @S{nxt_stage}"
        if losses < FLOOR_LOSSES:
            add("econ", -0.8, ltag)
            add("combat" if itemized else "items", 0.3, ltag)
        elif losses < HEALTHY_LOSSES:
            add("econ", -0.15, ltag)
        else:
            add("econ", 0.15, ltag)
    if tempo == "fast":
        add("econ", -0.15)
        add("combat" if itemized else "items", 0.1, "lobby fast")
    elif tempo == "greedy":
        add("econ", 0.15, "lobby greedy")
    if contested and not reroll:
        add("econ", 0.15, "contested: roll first")
    # comp plan and the econ you already hold
    econ_kind = "gold"
    if fast9:
        econ_kind = "XP"
        add("econ", 0.2, "fast 9")
        if econ_held == 1:
            add("econ", 0.2, "2nd econ for 9")
    elif reroll:
        econ_kind = "rolls"
        add("econ", 0.1, f"reroll {c.reroll_level}")
    if late and not fast9:
        add("econ", -0.35, "4-2: bank's at work")
    if econ_held >= 2:
        add("econ", -0.3, f"{econ_held} econ held")
    # direction: a plan when you have none, nothing random on a settled board
    if undecided:
        add("direction", 0.35, "no clear comp")
    elif settled:
        add("direction", -0.4, "comp settled")
    if late:
        add("direction", -0.2)

    # trait augments: your comp's main traits, their units you hold, who else is on them
    trait_opts = []
    if c is not None:
        held_traits: dict[str, int] = {}
        for uid in mine.copies:
            for t in (m.units[uid].traits if uid in m.units else []):
                held_traits[t] = held_traits.get(t, 0) + 1
        opp = rc.get("opp_aug") or {}
        board_c = [x["player"] for x in (row or {}).get("contesters", []) if x.get("share", 0) >= 0.4]
        for t, share in sorted(comp_traits(c).items(), key=lambda x: -x[1]):
            if share < 0.5 or t not in m.traits:
                continue
            here = offered(m, rnd, trait=t)
            if not here:
                continue
            on = [n for n, pr in opp.items() if t in pr.traits]
            n_units = held_traits.get(t, 0)
            # more of its units in hand, more reason to commit (BunnyMuffins: "a lot of units for that trait")
            v = (-0.05 + 0.17 * min(3, n_units) + (0.15 if settled else 0.1 if undecided else 0.0)
                 - 0.45 * bool(on) - 0.2 * bool(board_c) - (0.3 if n_units == 0 else 0.0))
            tags = [f"{n_units} unit{'s' if n_units != 1 else ''}" if n_units else "no units",
                    f"{on[0]} on it" if on else f"{board_c[0]} contests" if board_c else "uncontested"]
            trait_opts.append({"trait": m.traits[t]["name"], "score": round(v, 2), "tags": tags, "augments": here})
        trait_opts.sort(key=lambda x: -x["score"])
    if trait_opts:
        S["trait"] = 0.5 + trait_opts[0]["score"]
        T["trait"] = [trait_opts[0]["trait"], *trait_opts[0]["tags"]]

    # hero augments: a unit your comp plays that you hold copies of
    hero_opts = []
    if c is not None:
        for uid, n in sorted(mine.copies.items(), key=lambda x: -x[1]):
            if c.unit_weight(uid) < 0.3:
                continue
            here = offered(m, rnd, hero=uid)
            if here:
                hero_opts.append({"unit": m.unit_name(uid), "copies": n, "augments": here,
                                  "score": round(0.2 + 0.2 * min(3, n) + (0.15 if mine.items else 0.0), 2)})
    if hero_opts:
        h = max(hero_opts, key=lambda x: x["score"])
        S["hero"] = 0.5 + h["score"]
        T["hero"] = [h["unit"], f"{h['copies']} cop{'ies' if h['copies'] != 1 else 'y'}"]

    present = [k for k in KINDS if (k != "trait" or trait_opts) and (k != "hero" or hero_opts)]
    labels = {"econ": f"Econ · {econ_kind}", "items": "Items", "combat": "Combat", "direction": "Direction",
              "trait": "Trait", "hero": "Hero"}
    kinds = [{"kind": k, "label": labels[k], "score": round(S[k], 2), "tags": T[k][:3]}
             for k in sorted(present, key=lambda k: -S[k])]
    top_other = max(S[k] for k in present if k != "econ")
    if losses is not None and losses < FLOOR_LOSSES:
        greed = "no"
    elif S["econ"] >= top_other - 0.05 and (losses is None or losses >= HEALTHY_LOSSES):
        greed = "yes"
    elif S["econ"] < 0.45:
        greed = "no"
    else:
        greed = "maybe"
    return {"round": rnd, "in": max(0, rounds_between(stage, rnd) or 0) + 1,
            "next": stage == rnd or (stage_key(stage) or (0, 0)) > (stage_key(rnd) or (0, 0)),   # due, not read yet
            "best": kinds[0]["kind"], "greed": greed, "kinds": kinds,
            "traits": trait_opts[:3], "heroes": sorted(hero_opts, key=lambda x: -x["score"])[:2],
            "losses": None if losses is None else round(losses, 1), "loss_stage": nxt_stage,
            "damage": round(dmg, 1) if dmg else None, "rank": rank}
