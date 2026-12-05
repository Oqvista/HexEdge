"""MetaTFT data, normalised for the coach: units, traits, items, augments, shop odds, pool and comps.

Built from the cached responses of :mod:`.metatft` (``refresh`` fetches them, ``load`` only reads the
cache). Ids are the stats ids MetaTFT uses everywhere (``DA_Annie19``, ``DA_19_Ahri``); recorder names
are mapped onto them by spelling (exact after normalising, else fuzzy).
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from . import metatft as M

log = logging.getLogger(__name__)

MAX_AGE = {"static": 6 * 3600, "comps": 3 * 3600, "details": 6 * 3600, "stats": 3 * 3600, "config": 3600}


def norm(s: str | None) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", s.lower())


def hist_stats(places: list[int] | None) -> dict[str, float] | None:
    """avg place, top-4 and win rate from an 8-bucket placement histogram (MetaTFT's formulas)."""
    if not places or sum(places) == 0:
        return None
    n = sum(places)
    return {"avg": round(sum(p * (i + 1) for i, p in enumerate(places)) / n, 3),
            "top4": round(sum(places[:4]) / n, 4), "win": round(places[0] / n, 4), "count": n}


def _json(v: Any) -> Any:
    return json.loads(v) if isinstance(v, str) else v


@dataclass
class Unit:
    id: str
    name: str
    cost: int                    # shop price (7 for the 7-costs)
    tier: int                    # pool tier: copies and shop odds (7-costs use tier 5)
    traits: list[str]
    unlock: dict[str, Any] | None = None   # Set 19 quest: {"level", "condition"}
    stats: dict[str, float] | None = None  # MetaTFT avg/top4/win over all boards
    #: combat stats from the lookups (board strength, :mod:`.strength`): hp, armor, mr, ad (per star 1..4),
    #: attack speed, range, mana, initial mana, crit, and the ability's damage / heal+shield per cast per star
    combat: dict[str, Any] | None = None


@dataclass
class Comp:
    id: int
    name: str
    centroid: np.ndarray
    units: list[str]             # units_string: the comp's core units
    traits: list[str]
    avg: float
    count: int
    levelling: str
    stars: list[str]
    items: dict[str, float]      # item -> uses per board (build_items pcnt)
    carry_items: dict[str, list[str]] = field(default_factory=dict)   # unit -> most played 3-item build
    # from comp_details (optional)
    unit_stats: dict[str, dict[str, Any]] = field(default_factory=dict)
    levels: list[tuple[str, int]] = field(default_factory=list)       # ("3-2", 6): usual level by round
    rerolls: dict[int, float] = field(default_factory=dict)            # level -> rerolls per game at it
    final_levels: dict[int, float] = field(default_factory=dict)       # level -> share of games ending there
    # variations: final boards by level -> [{"units": [ids], "avg", "count"}] (MetaTFT ``options``)
    options: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    # early boards by level 4..7 -> [{"units", "avg", "count", "win"}] (``early_options``)
    early: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    builds: dict[str, list[dict[str, Any]]] = field(default_factory=dict)  # unit -> [{"items", "avg", "count"}]
    counters: dict[int, float] = field(default_factory=dict)          # comp id -> place change when it's in the lobby
    positions: dict[str, list[tuple[int, int]]] = field(default_factory=dict)   # unit -> [(cell, boards)], most first
    trait_stats: list[dict[str, Any]] = field(default_factory=list)    # [{"trait", "count", "levels": [...]}]

    def unit_weight(self, u: str) -> float:
        """How often the comp plays this unit (0..1); core units without details count 0.8."""
        st = self.unit_stats.get(u)
        if st is not None:
            return float(st.get("pcnt", 0.0))
        return 0.8 if u in self.units else 0.0

    def star_target(self, u: str) -> int:
        """The star level most boards of this comp end with for ``u``."""
        st = self.unit_stats.get(u)
        if st and st.get("tiers"):
            return int(max(st["tiers"], key=lambda t: t.get("pcnt", 0))["tier"])
        return 2 if u in self.stars else 1

    @property
    def rolls_per_game(self) -> dict[int, float]:
        """Rerolls at each level per game. MetaTFT's ``rerolls`` count only the games that reach the level
        (2026-12-05: Set 19's level 10 showed ~20 rolls in the 8 % of games that get there), so each is
        weighted by the share of games that reach it (``final_levels``)."""
        if not self.final_levels:
            return dict(self.rerolls)
        return {lv: r * sum(v for k, v in self.final_levels.items() if k >= lv) for lv, r in self.rerolls.items()}

    @property
    def reroll_level(self) -> int | None:
        """Level of most rerolls if it's 7 or below and clearly above the next level's (a reroll comp)."""
        rr = self.rolls_per_game
        if not rr:
            return None
        lvl = max(rr, key=rr.get)
        return lvl if lvl <= 7 and rr[lvl] >= 3.0 else None

    @property
    def main_level(self) -> int:
        """The level the comp mostly rolls at (rerolls peak), else from 'levelling'."""
        rr = self.rolls_per_game
        if rr:
            return max(rr, key=rr.get)
        m = re.search(r"\d+", self.levelling or "")
        return int(m.group()) if m else 8


class Meta:
    """Everything the coach knows about the set, from MetaTFT."""

    def __init__(self, set_key: str, pbe: bool, double_up: bool = False):
        self.set_key, self.pbe = set_key, pbe
        #: Double Up's stats (MetaTFT queue 1160): same comps, their own placements, levelling, builds
        self.double_up = double_up
        self.units: dict[str, Unit] = {}
        self.alias: dict[str, str] = {}              # any MetaTFT unit id -> canonical id
        self._by_name: dict[str, list[str]] = {}
        self.traits: dict[str, dict[str, Any]] = {}  # trait id -> {name, breakpoints}
        self._trait_by_name: dict[str, str] = {}
        self.items: dict[str, dict[str, Any]] = {}   # item id -> {name, kind}
        self._item_by_name: dict[str, str] = {}
        self.augments: dict[str, dict[str, Any]] = {}
        self._aug_by_name: dict[str, str] = {}
        # full MetaTFT entries (desc, curve values, tags, trait links): MetaTFT reuses some ids for several
        # augments (DA_GainGold = Gain 21 Gold, Gain 28 Gold, Knowledge Download II), so by name first
        self.aug_entries: dict[str, dict[str, Any]] = {}          # norm(name) -> entry
        self.aug_by_api: dict[str, list[dict[str, Any]]] = {}     # apiName -> entries
        self.shop_odds: dict[int, list[float]] = {}  # level -> P(cost tier 1..5)
        self.copies: dict[int, int] = {1: 30, 2: 25, 3: 18, 4: 10, 5: 9}
        self.units_per_tier: dict[int, int] = {}
        self.pool_source = "assumed (Set 18 sizes)"
        self.cluster_id: int | None = None
        self.columns: dict[str, int] = {}
        self.n_columns = 0
        self.constants: dict[str, dict[str, float]] = {}
        self.comps: list[Comp] = []
        self.augment_rounds: list[str] = ["2-1", "3-2", "4-2"]
        self.pve_rounds: set[str] = set()
        # round layout: stage -> [(round id, type)]; types from MetaTFT (combat, augment, carousel, krugs, ...)
        self.rounds: dict[int, list[tuple[str, str]]] = default_rounds()
        # XP to the next level, per level (Set 19 table; MetaTFT ``expPerLevel`` replaces it)
        self.xp_to_next: dict[int, int] = {1: 2, 2: 2, 3: 6, 4: 10, 5: 20, 6: 36, 7: 60, 8: 68, 9: 68, 10: 0}
        self.streak_gold: dict[int, int] = {1: 0, 2: 1, 3: 1, 4: 1, 5: 1, 6: 3}   # |streak| -> bonus gold
        self.fetched: dict[str, float | None] = {}
        self.total_boards: int | None = None         # all boards in the comp model (8 per game): pick rates

    # ------------------------------------------------------------------ names

    def unit_id(self, name: str | None, traits_hint: Iterable[str] = ()) -> str | None:
        """MetaTFT unit id for a recorder champion name; ``traits_hint`` (trait ids) splits look-alikes."""
        m = re.match(r"^(.*?)\s*\((.+)\)$", name or "")
        if m:                       # recorder label names for look-alikes: "Akali (K/DA)", "Akali (True Damage)"
            name = m.group(1)
            traits_hint = [*traits_hint, *(t for t in [self.trait_id(m.group(2))] if t)]
        key = norm(name)
        if not key:
            return None
        ids = self._by_name.get(key)
        if ids is None:
            from rapidfuzz import process

            m = process.extractOne(key, list(self._by_name), score_cutoff=85)
            if m is None:
                return None
            ids = self._by_name[m[0]]
        if len(ids) > 1:
            hint = set(traits_hint)
            ids = sorted(ids, key=lambda i: -len(hint & set(self.units[i].traits)))
        return ids[0]

    def trait_id(self, name: str | None) -> str | None:
        key = norm(name)
        if key in self._trait_by_name:
            return self._trait_by_name[key]
        if not key:
            return None
        from rapidfuzz import process

        m = process.extractOne(key, list(self._trait_by_name), score_cutoff=88)
        return self._trait_by_name[m[0]] if m else None

    def item_id(self, item_id: str | None, name: str | None) -> str | None:
        if item_id and item_id in self.items:
            return item_id
        key = norm(name)
        if key in self._item_by_name:
            return self._item_by_name[key]
        if item_id:                                   # recorder ids can carry another set's number
            k2 = norm(re.sub(r"^DA_\d+_", "DA_", item_id))
            for iid in self.items:
                if norm(iid) == k2:
                    return iid
        return None

    def augment_entry(self, augment_id: str | None, name: str | None) -> dict[str, Any] | None:
        """MetaTFT's full entry for a recognised augment: by name (ids are shared), else by id."""
        e = self.aug_entries.get(norm(name)) if name else None
        if e is not None and (not augment_id or e.get("apiName") == augment_id or augment_id not in self.aug_by_api):
            return e
        cands = self.aug_by_api.get(augment_id or "") or []
        return cands[0] if cands else e

    def augment_id(self, augment_id: str | None, name: str | None) -> str | None:
        if augment_id and augment_id in self.augments:
            return augment_id
        return self._aug_by_name.get(norm(name))

    def item_kind(self, item: str | None) -> str:
        return self.items.get(item or "", {}).get("kind", "unknown")

    # ------------------------------------------------------------------ shop

    def odds(self, level: int) -> list[float]:
        lv = max(1, min(int(level or 1), max(self.shop_odds) if self.shop_odds else 1))
        return self.shop_odds.get(lv, [1.0, 0, 0, 0, 0])

    def comp(self, cid: int) -> Comp | None:
        return next((c for c in self.comps if c.id == cid), None)

    def unit_name(self, uid: str) -> str:
        u = self.units.get(uid)
        return u.name if u else uid

    def comp_label(self, c: Comp) -> str:
        return c.name

    def summary(self) -> dict[str, Any]:
        return {"set": self.set_key, "pbe": self.pbe, "double_up": self.double_up, "cluster_id": self.cluster_id,
                "units": len(self.units),
                "comps": len(self.comps), "comps_with_details": sum(1 for c in self.comps if c.unit_stats),
                "augments": len(self.augments), "pool": self.copies, "pool_source": self.pool_source,
                "fetched": self.fetched}


# ---------------------------------------------------------------------------
# building
# ---------------------------------------------------------------------------

def default_rounds() -> dict[int, list[tuple[str, str]]]:
    out = {1: [(f"1-{r}", "pve") for r in range(1, 5)]}
    for s in range(2, 9):
        out[s] = [(f"{s}-{r}", "carousel" if r == 4 else "pve" if r == 7 else
                   "augment" if (s, r) in ((2, 1), (3, 2), (4, 2)) else "combat") for r in range(1, 8)]
    return out


def _steps(rows: list[list[float]], lo: int = 1, hi: int = 11) -> dict[int, float]:
    """MetaTFT curve rows ``[[from_level, value], ...]`` as a value per level."""
    out, cur = {}, 0.0
    rows = sorted(rows or [], key=lambda r: r[0])
    for lv in range(lo, hi + 1):
        for r in rows:
            if r[0] <= lv:
                cur = r[1]
        out[lv] = float(cur)
    return out


def _per_star(vals: Any, cap_mult: float = 6.0) -> list[float] | None:
    """An ability value per star (1..4) with sentinels (9999) and one-shot outliers capped at ``cap_mult`` × 1★."""
    if not isinstance(vals, list) or not vals:
        return None
    try:
        v = [float(x) for x in vals[:4]]
    except (TypeError, ValueError):
        return None
    v += [v[-1]] * (4 - len(v))
    base = max(v[0], 1.0)
    return [min(x, cap_mult * base * (i + 1)) for i, x in enumerate(v)]


def _combat(u: dict[str, Any]) -> dict[str, Any] | None:
    """The unit's fighting numbers (MetaTFT lookups ``stats`` + ability ``attributeValues``)."""
    s = u.get("stats") or {}
    if not s.get("hp"):
        return None
    ad = s.get("damageByStar") or [s.get("damage") or 0]
    ad = [float(x) for x in ad][:4]
    while len(ad) < 4:
        ad.append(ad[-1] * 1.5)
    dmg, sustain = [0.0] * 4, [0.0] * 4
    attrs = u.get("attributeValues") or (u.get("ability") or {}).get("attributeValues") or {}
    for k, vals in attrs.items():
        name = k.split(".")[-1]
        ps = _per_star(vals)
        if ps is None:
            continue
        if "DamageCalc" in name:
            dmg = [a + b for a, b in zip(dmg, ps)]
        elif name.startswith(("HealthCalc", "ShieldCalc")):
            sustain = [a + b for a, b in zip(sustain, ps)]
    return {"hp": float(s["hp"]), "armor": float(s.get("armor") or 0), "mr": float(s.get("magicResist") or 0),
            "ad": ad, "as": float(s.get("attackSpeed") or 0.7), "range": int(s.get("range") or 1),
            "mana": float(s.get("mana") or 0), "mana0": float(s.get("initialMana") or 0),
            "crit": float(s.get("critChance") or 0.25), "crit_mult": float(s.get("critMultiplier") or 1.4),
            "spell": dmg, "sustain": sustain}


ITEM_KINDS = (("Component", "component"), ("Emblem", "emblem"), ("Artifact", "artifact"), ("Radiant", "radiant"))


def _item_kind(it: dict[str, Any]) -> str:
    api = it.get("apiName") or ""
    tags = " ".join(it.get("tags") or []) + " " + " ".join(it.get("itemTags") or [])
    for frag, kind in ITEM_KINDS:
        if frag in api or frag in tags:
            return kind
    if it.get("composition"):
        return "completed"
    return "other"


def build(set_key: str, pbe: bool, lookups: dict, tables: dict | None, comps_data: dict | None,
          cluster_info: dict | None, unit_stats: dict | None, details: dict[int, dict] | None,
          double_up: bool = False) -> Meta:
    m = Meta(set_key, pbe, double_up)
    # units: shop units only (no summons, eggs, instruments)
    for u in lookups.get("units", []):
        if not u.get("shopUnit") or not u.get("name"):
            continue
        tier = int(u.get("shopTier") or u.get("poolCost") or u.get("cost") or 1)
        unlock = None
        if u.get("unlock"):
            conds = u["unlock"].get("conditions") or []
            unlock = {"level": u["unlock"].get("levelRequired"),
                      "condition": u["unlock"].get("manual_conditions") or (conds[0].get("text") if conds else "")}
        unit = Unit(id=u["apiName"], name=u["name"], cost=int(u.get("cost") or tier), tier=min(5, max(1, tier)),
                    traits=list(u.get("traitApiNames") or []), unlock=unlock, combat=_combat(u))
        m.units[unit.id] = unit
        m._by_name.setdefault(norm(unit.name), []).append(unit.id)
        for a in [unit.id, *(u.get("assetNames") or [])]:
            m.alias[a] = unit.id
    for a, api in (lookups.get("unitAssetNames") or {}).items():
        if api in m.units:
            m.alias.setdefault(a, api)
    for t in lookups.get("traits", []):
        bps = sorted({int(e.get("minUnits") or 0) for e in (_json(t.get("effects")) or []) if e.get("minUnits")})
        m.traits[t["apiName"]] = {"name": t.get("name") or t["apiName"], "breakpoints": bps}
        if t.get("name"):
            m._trait_by_name.setdefault(norm(t["name"]), t["apiName"])
    for it in lookups.get("items", []):
        if not it.get("apiName"):
            continue
        m.items[it["apiName"]] = {"name": it.get("name") or it["apiName"], "kind": _item_kind(it),
                                  "composition": list(it.get("composition") or [])}
        if it.get("name"):
            m._item_by_name.setdefault(norm(it["name"]), it["apiName"])
    for a in lookups.get("augments", []):
        if not a.get("apiName"):
            continue
        tags = set(a.get("manual_tags") or [])
        for t in a.get("tags") or []:
            if t == "Augment.Category.Economic":
                tags.add("econ")
        m.augments[a["apiName"]] = {"name": a.get("name") or a["apiName"], "rarity": a.get("rarity"),
                                    "tags": sorted(tags), "icon": a.get("icon"), "type": a.get("type")}
        if a.get("name"):
            m._aug_by_name.setdefault(norm(a["name"]), a["apiName"])
            m.aug_entries.setdefault(norm(a["name"]), a)
        m.aug_by_api.setdefault(a["apiName"], []).append(a)

    if tables:
        so = tables.get("shopOdds") or {}
        names = ["OneCostOdds", "TwoCostOdds", "ThreeCostOdds", "FourCostOdds", "FiveCostOdds"]
        if all(n in so for n in names):
            per = [_steps(so[n]) for n in names]
            m.shop_odds = {lv: [per[i][lv] for i in range(5)] for lv in range(1, 12)}
        pool = tables.get("shopPool") or {}
        if pool.get("copiesByCost"):
            m.copies = {int(k): int(v) for k, v in pool["copiesByCost"].items()}
            m.pool_source = f"MetaTFT tables ({set_key})"
        m.augment_rounds = list(tables.get("augmentRounds") or m.augment_rounds)
        layout = {}
        for st in tables.get("stages") or []:
            for r in st.get("rounds") or []:
                if r.get("type") not in ("combat", "augment"):
                    m.pve_rounds.add(r["id"])
                if r.get("id") and st.get("stage"):
                    layout.setdefault(int(st["stage"]), []).append((r["id"], str(r.get("type") or "combat")))
        if layout:
            m.rounds = {**m.rounds, **layout}
        xp = (tables.get("expPerLevel") or {}).get("ExpBreakpoints")
        if xp:
            m.xp_to_next = {lv: int(v) for lv, v in _steps(xp, 1, 10).items()}
        ws = (tables.get("winStreakIncome") or {}).get("WinStreakCount")
        if ws:
            m.streak_gold = {n: int(v) for n, v in _steps(ws, 1, 6).items()}
    for u in m.units.values():
        m.units_per_tier[u.tier] = m.units_per_tier.get(u.tier, 0) + 1

    if unit_stats:
        for row in unit_stats.get("results") or []:
            uid = m.alias.get(row.get("unit"))
            if uid:
                m.units[uid].stats = hist_stats(row.get("places"))

    if cluster_info:
        cd = (cluster_info.get("cluster_info") or {}).get("cluster_details") or {}
        m.cluster_id = (cluster_info.get("cluster_info") or {}).get("cluster_id")
        m.columns = {k: int(v["value"]) for k, v in (cd.get("column_mappings") or {}).items()}
        m.n_columns = int(cd.get("columns") or (max(m.columns.values()) + 1 if m.columns else 0))
        m.constants = cd.get("constants") or {}
    if comps_data:
        games = (comps_data.get("results") or {}).get("games") or {}
        ov = (games.get("Overall") or [{}])[0]
        m.total_boards = int(ov.get("count") or 0) or None
        d = (comps_data.get("results") or {}).get("data") or {}
        m.cluster_id = m.cluster_id or d.get("cluster_id")
        for cid, x in (d.get("cluster_details") or {}).items():
            cen = np.asarray(_json(x.get("centroid")) or [], dtype=np.float32)
            if m.n_columns and cen.size != m.n_columns:
                continue
            units = [m.alias.get(s.strip(), s.strip()) for s in (x.get("units_string") or "").split(",") if s.strip()]
            traits = [s.strip() for s in (x.get("traits_string") or "").split(",") if s.strip()]
            builds = _json(x.get("builds")) or []
            carry: dict[str, list[str]] = {}
            for b in sorted(builds, key=lambda b: -b.get("count", 0)):
                uid = m.alias.get(b.get("unit"), b.get("unit"))
                if uid and uid not in carry and len(b.get("buildName") or []) == 3:
                    carry[uid] = list(b["buildName"])
            items = {k: float(v.get("pcnt", 0)) for k, v in (_json(x.get("build_items")) or {}).items()}
            ov = x.get("overall") or {}
            comp = Comp(id=int(cid), name=_comp_name(m, x, units), centroid=cen, units=units, traits=traits,
                        avg=float(ov.get("avg") or 4.5), count=int(ov.get("count") or 0),
                        levelling=x.get("levelling") or "", stars=[m.alias.get(s, s) for s in x.get("stars") or []],
                        items=items, carry_items=carry)
            det = (details or {}).get(comp.id)
            if det:
                _add_details(m, comp, det)
            m.comps.append(comp)
        m.comps.sort(key=lambda c: c.avg)
    return m


def _comp_name(m: Meta, x: dict[str, Any], units: list[str]) -> str:
    """'Heartsteel Ezreal' style, from MetaTFT's name parts (a trait and/or carry units)."""
    parts = []
    for p in sorted(x.get("name") or [], key=lambda p: (p.get("type") != "trait", -p.get("score", 0))):
        if p.get("type") == "trait":
            parts.append(m.traits.get(p["name"], {}).get("name", p["name"]))
        else:
            parts.append(m.unit_name(m.alias.get(p["name"], p["name"])))
    return " ".join(parts) or ", ".join(m.unit_name(u) for u in units[:2])


def _add_details(m: Meta, comp: Comp, det: dict[str, Any]) -> None:
    r = det.get("results") or det
    for us in r.get("unit_stats") or []:
        uid = m.alias.get(us.get("unit"), us.get("unit"))
        ni = us.get("num_items") or []
        tot = sum(x.get("pcnt", 0) for x in ni) or 1.0
        comp.unit_stats[uid] = {"pcnt": us.get("pcnt", 0), "avg": us.get("avg"),
                                "items": round(sum(x["num_items"] * x.get("pcnt", 0) for x in ni) / tot, 2),
                                "tiers": [{"tier": t["tier"], "avg": t.get("avg"), "pcnt": t.get("pcnt", 0)}
                                          for t in us.get("tiers") or []]}
    for lv in r.get("levels") or []:
        if lv.get("stage") and lv.get("round"):
            comp.levels.append((f"{lv['stage']}-{lv['round']}", int(lv["level"])))
    comp.levels.sort(key=lambda x: x[1])
    for k, v in (r.get("rerolls") or {}).items():
        try:
            lvl = int(k)
        except ValueError:
            continue
        if lvl >= 3 and v.get("matches"):
            comp.rerolls[lvl] = max(0.0, v["rerolls"] / v["matches"])
    fl = r.get("final_levels") or []
    tot = sum(f.get("count", 0) for f in fl) or 1
    comp.final_levels = {int(f["level"]): f.get("count", 0) / tot for f in fl}

    def ids(s: str | None) -> list[str]:
        return [m.alias.get(u, u) for u in (s or "").split("&") if u]

    for lv, rows in (r.get("options") or {}).items():
        try:
            lvl = int(lv)
        except ValueError:
            continue
        rows = [{"units": ids(o.get("units_list")), "avg": o.get("avg"), "count": int(o.get("count") or 0)}
                for o in rows or [] if o.get("units_list")]
        if rows:
            comp.options[lvl] = sorted(rows, key=lambda o: -o["count"])[:12]
    for lv, rows in (r.get("early_options") or {}).items():
        try:
            lvl = int(lv)
        except ValueError:
            continue
        rows = [{"units": ids(o.get("unit_list")), "avg": o.get("avg"), "count": int(o.get("count") or 0),
                 "win": o.get("win")} for o in rows or [] if o.get("unit_list")]
        if rows:
            comp.early[lvl] = sorted(rows, key=lambda o: -o["count"])[:6]
    for b in sorted(r.get("builds") or [], key=lambda b: -(b.get("count") or 0)):
        uid = m.alias.get(b.get("unit"), b.get("unit"))
        if not uid or len(b.get("buildName") or []) != 3:
            continue
        lst = comp.builds.setdefault(uid, [])
        if len(lst) < 4:
            lst.append({"items": list(b["buildName"]), "avg": b.get("avg"), "count": int(b.get("count") or 0)})
    for uid, pu in ((r.get("positioning") or {}).get("units") or {}).items():
        cells = []
        for p in pu.get("positions") or []:
            try:
                cells.append((int(str(p["cell"]).split("_")[-1]), int(p.get("count") or 0)))
            except (KeyError, ValueError):
                continue
        if cells:
            comp.positions[m.alias.get(uid, uid)] = sorted(cells, key=lambda x: -x[1])
    for t in r.get("traits") or []:
        if t.get("trait"):
            comp.trait_stats.append({"trait": t["trait"], "count": int(t.get("count") or 0),
                                     "levels": sorted(({"level": int(lv["level"]), "count": int(lv.get("count") or 0),
                                                        "avg": lv.get("avg")} for lv in t.get("levels") or []
                                                       if lv.get("level") is not None), key=lambda x: x["level"])})
    for c in r.get("counters") or []:
        try:
            comp.counters[int(c["against"])] = float(c.get("place_change") or 0.0)
        except (KeyError, TypeError, ValueError):
            continue


# ---------------------------------------------------------------------------
# fetching and loading
# ---------------------------------------------------------------------------

def set_keys(client: M.MetaClient, offline: bool = False) -> dict[str, str]:
    """``{"live": "TFTSet19", "pbe": "TFTSet19"}`` from MetaTFT's set config (the fallback: what it said on
    2026-12-05, when Set 19 went live)."""
    try:
        sc = client.get(M.url_set_config(), MAX_AGE["config"], offline=offline)
        return {"live": sc["live"]["name"], "pbe": sc["pbe"]["name"]}
    except (M.MetaError, KeyError, TypeError):
        return {"live": "TFTSet19", "pbe": "TFTSet19"}


def lookups(client: M.MetaClient, pbe: bool, offline: bool = False) -> tuple[str, dict]:
    key = set_keys(client, offline)["pbe" if pbe else "live"]
    return key, client.get(M.url_lookups(key, pbe), MAX_AGE["static"], offline=offline)


def load(client: M.MetaClient, pbe: bool, offline: bool = False, with_details: bool = True,
         progress=None, double_up: bool = False) -> Meta:
    """The coach's data for the PBE or live set (``double_up``: Double Up's stats, live set only).
    ``offline``: cache only (raises if the basics are missing)."""
    pbe = pbe and not double_up
    key, lk = lookups(client, pbe, offline)

    def opt(url: str, age: float) -> Any:
        try:
            return client.get(url, age, offline=offline)
        except M.MetaError as e:
            log.warning("metatft: %s unavailable (%s)", url, e)
            return None

    tables = opt(M.url_tables(key, pbe), MAX_AGE["static"])
    comps = opt(M.url_comps_data(pbe, double_up), MAX_AGE["comps"])
    info = opt(M.url_cluster_info(pbe, double_up), MAX_AGE["comps"])
    ustats = opt(M.url_units(pbe, double_up), MAX_AGE["stats"])
    if double_up and (comps is None or info is None):
        raise M.MetaError("Double Up comps not cached" if offline else "Double Up comps unavailable")
    details: dict[int, dict] = {}
    if with_details and comps and info:
        cid = info["cluster_info"]["cluster_id"]
        ids = sorted(int(k) for k in comps["results"]["data"]["cluster_details"])
        for i, comp in enumerate(ids):
            d = opt(M.url_comp_details(comp, cid, double_up), MAX_AGE["details"])
            if d:
                details[comp] = d
            if progress:
                progress(i + 1, len(ids))
    m = build(key, pbe, lk, tables, comps, info, ustats, details, double_up)
    for name, url in (("lookups", M.url_lookups(key, pbe)), ("comps", M.url_comps_data(pbe, double_up)),
                      ("unit_stats", M.url_units(pbe, double_up))):
        m.fetched[name] = client.age_s(url)
    return m


def choose_set(names: Iterable[str], candidates: dict[bool, dict]) -> bool | None:
    """PBE (True) or live (False): the lookups whose champion and trait names match more of ``names``."""
    seen = {norm(n) for n in names if n}
    if len(seen) < 5:
        return None
    score = {}
    for pbe, lk in candidates.items():
        known = {norm(u.get("name")) for u in lk.get("units", []) if u.get("shopUnit")} | \
                {norm(t.get("name")) for t in lk.get("traits", [])}
        score[pbe] = len(seen & known)
    best = max(score, key=score.get)
    return best if score[best] > min(score.values()) else None
