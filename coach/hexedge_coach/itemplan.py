"""Items: what your unused items build, and which item to take on a carousel (user request 2026-11-30).

The recorder reads every board owner's item bench (the fixed slot column at the left edge, ``item_bench`` on the
board snapshot). From your own bench and the comp you're going for (the top comp; your locked one if you locked
one) this works out:

* **Needs:** the comp's most played 3-item build per carry (MetaTFT ``builds``/``carry_items``), carries in order
  of how often the comp plays them, the first item of a build weighted most. Finished items you already have,
  on a unit or on the bench, are crossed off.
* **Build now:** needed finished items your bench components make (recipes from MetaTFT's ``composition``),
  most important first, each component used once; finished items lying on the bench are listed to slam.
* **Carousel:** when the next round is a carousel, every component scored by what it does for the remaining
  needs: completing an item with a component on your bench counts fully, starting one counts 0.4 (its weight).
  The top three, with the item each one makes or starts.

Only standing data: the carousel's actual items aren't read, so the picks say what to look for.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from .meta import Comp, Meta
from .state import GameState

POS_WEIGHT = (1.0, 0.8, 0.6)       # first, second, third item of a carry's build
START_SHARE = 0.4                  # a component that only starts an item, vs one that completes it
TOP_CARRIES = 3


def recipes(m: Meta) -> dict[str, tuple[str, str]]:
    return {iid: tuple(it["composition"]) for iid, it in m.items.items()       # type: ignore[misc]
            if len(it.get("composition") or []) == 2}


def components(m: Meta) -> list[str]:
    return sorted(i for i, it in m.items.items() if it.get("kind") == "component")


def _name(m: Meta, iid: str | None) -> str:
    return (m.items.get(iid or "") or {}).get("name") or (iid or "?")


def bench_ids(m: Meta, bench: list[dict[str, Any]]) -> list[str | None]:
    return [m.item_id(b.get("item_id"), b.get("name")) for b in bench]


def needs(m: Meta, c: Comp, have: Counter) -> list[dict[str, Any]]:
    """Finished items the comp's carries want and you don't have yet, most important first."""
    carries = sorted(c.carry_items, key=lambda u: (-c.unit_weight(u), -(m.units[u].cost if u in m.units else 0)))
    out, left = [], Counter(have)
    for u in carries[:TOP_CARRIES]:
        for pos, iid in enumerate(c.carry_items[u][:3]):
            if left[iid] > 0:
                left[iid] -= 1                     # already have it: crossed off
                continue
            w = round(max(0.05, c.unit_weight(u)) * POS_WEIGHT[min(pos, 2)], 3)
            out.append({"item": iid, "unit": u, "weight": w})
    out.sort(key=lambda x: -x["weight"])
    return out


def plan(m: Meta, st: GameState, focus: Comp | None, next_round: str | None, next_type: str | None
         ) -> dict[str, Any]:
    me = st.me
    bench = list(getattr(me, "bench", None) or [])
    ids = bench_ids(m, bench)
    kinds = [m.item_kind(i) if i else "unknown" for i in ids]
    rec = recipes(m)
    comps_free = Counter(i for i, k in zip(ids, kinds) if i and k == "component")
    finished_bench = [i for i, k in zip(ids, kinds) if i and k not in ("component", "unknown", "other")]
    on_units = [m.item_id(it.get("item_id"), it.get("name")) for u in (me.board.units if me.board else [])
                for it in u.items]
    have = Counter(i for i in on_units + finished_bench if i)
    out: dict[str, Any] = {
        "bench": [{"id": i, "name": b.get("name") or _name(m, i), "kind": k} for b, i, k in zip(bench, ids, kinds)],
        "bench_stage": getattr(me, "bench_stage", None), "comp": focus.name if focus else None,
        "build_now": [], "slam": [], "needs": [], "carousel": None}
    if focus is None or not focus.carry_items:
        return out
    want = needs(m, focus, have)
    unit_name = lambda u: m.units[u].name if u in m.units else u      # noqa: E731
    # finished items on the bench: who in the comp wants them
    left_want = list(want)
    for i in finished_bench:
        holder = next((n for n in left_want if n["item"] == i), None)
        out["slam"].append({"item": _name(m, i), "id": i, "for": unit_name(holder["unit"]) if holder else None})
    # what the bench components make now, most important need first
    free = Counter(comps_free)
    remaining = []
    for n in want:
        r = rec.get(n["item"])
        if r and all(free[x] >= Counter(r)[x] for x in r):
            free.subtract(Counter(r))
            out["build_now"].append({"item": _name(m, n["item"]), "id": n["item"], "from": [_name(m, x) for x in r],
                                     "from_ids": list(r), "for": unit_name(n["unit"])})
        else:
            remaining.append(n)
    for n in remaining[:6]:
        r = rec.get(n["item"]) or ()
        have_part = [x for x in r if free[x] > 0]
        out["needs"].append({"item": _name(m, n["item"]), "id": n["item"], "for": unit_name(n["unit"]),
                             "weight": n["weight"],
                             "have": [_name(m, x) for x in have_part],
                             "missing": [_name(m, x) for x in r if x not in have_part] or [_name(m, x) for x in r]})
    out["spare"] = [_name(m, x) for x, k in free.items() for _ in range(max(0, k))]
    if next_type == "carousel":
        scores: dict[str, dict[str, Any]] = {}
        for comp_id in components(m):
            best, total = None, 0.0
            for n in remaining:
                r = rec.get(n["item"]) or ()
                if comp_id not in r:
                    continue
                other = r[1] if r[0] == comp_id else r[0]
                completes = free[other] > 0 if other != comp_id else free[comp_id] > 0
                v = n["weight"] * (1.0 if completes else START_SHARE)
                total += v
                if best is None or v > best[0]:
                    best = (v, n, completes, other)
            if best:
                _, n, completes, other = best
                scores[comp_id] = {"component": _name(m, comp_id), "component_id": comp_id, "score": round(total, 2),
                                   "item": _name(m, n["item"]), "item_id": n["item"], "for": unit_name(n["unit"]),
                                   "completes": completes, "with": _name(m, other), "with_id": other,
                                   "reason": (f"completes {_name(m, n['item'])} for {unit_name(n['unit'])} with your "
                                              f"{_name(m, other)}") if completes else
                                             (f"starts {_name(m, n['item'])} for {unit_name(n['unit'])} "
                                              f"(+ {_name(m, other)})")}
        picks = sorted(scores.values(), key=lambda x: -x["score"])[:3]
        out["carousel"] = {"round": next_round, "picks": picks}
    return out
