"""MetaTFT's unit list as the label vocabulary (``python -m hexedge_recorder metatft``).

User decision 2026-11-28: labels are created, updated and connected from MetaTFT's set data (what
https://www.metatft.com/new-set#Units shows; its data is ``data.metatft.com/lookups/<set>_<pbe|latest>_en_us.json``).

* **Index** ``data/cache/metatft/units.json``: every unit with its label name, MetaTFT id (``DA_Annie19``),
  cost, traits, whether it's in the shop, its quest lock and a local icon (``icons/<id>.png`` from
  MetaTFT's CDN). Shop units first; summons (Infernal Idol, Training Dummy, instruments, ...) are kept
  too because they stand on boards. Two shop units with the same name (Set 19: Akali) get the trait in
  brackets: ``Akali (K/DA)``, ``Akali (True Damage)``. A few board units MetaTFT doesn't list as units
  are kept as ``extras`` (Voidspawn, summoned by the Zz'Rot Portal item).
* **Set**: PBE or live, whichever lookups' trait names match more of the traits in your recorded games.
* **Requests**: plain GETs, at most one per second, generic User-Agent, nothing about you; files and
  icons are cached and only re-fetched with ``--refresh``.
* **Augments** (2026-11-29, what https://www.metatft.com/augments lists): every augment of the set with its
  MetaTFT id (``DA_AdvancedLoan``), name, tier (silver/gold/prismatic), the rounds it's offered at, MetaTFT's
  tags and a local icon (``augment_icons/<icon>.png``; augments with the same picture share one file). The board
  shows these pictures as gold glyphs, which is what :mod:`..analysis.augments` matches against.
* :func:`canonical` maps any spelling (``Nunu &Willump5``, ``Nidaleé``, asset ids) to the label name;
  :func:`migrate_labels` renames existing labels to it (``labels.jsonl`` is backed up first).
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ..config import AppConfig

log = logging.getLogger(__name__)

HC = "https://api-hc.metatft.com"
DATA = "https://data.metatft.com"
CDN = "https://cdn.metatft.com/file/metatft/champions"
CDN_AUGMENTS = "https://cdn.metatft.com/file/metatft/augments"
CDN_FILES = "https://cdn.metatft.com/file/metatft"          # items/<id>.png, itemframes/<frame>.png
TIERS = {"Silver": 1, "Gold": 2, "Prismatic": 3}
PNG = bytes([0x89]) + b"PNG"
USER_AGENT = "hexedge-recorder/0.1 (local post-game analysis tool)"
FUZZY_MIN = 88
HERO_LABEL = re.compile(r"^(.*?)\s*\((?:hero(?: augment)?)\)\s*$", re.I)   # "Elise (Hero Augment)"

# board units MetaTFT doesn't list as units (label name -> what they are)
EXTRAS = {"Voidspawn": {"note": "summoned by the Zz'Rot Portal item", "item_id": "DA_ZZRotPortal"}}

Fetch = Callable[[str], tuple[int, bytes]]


def norm(s: str | None) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _httpx_fetch(url: str) -> tuple[int, bytes]:
    import httpx

    r = httpx.get(url, headers={"User-Agent": USER_AGENT}, timeout=30.0, follow_redirects=True)
    return r.status_code, r.content


class Polite:
    """At most one request per ``interval`` seconds."""

    def __init__(self, fetch: Fetch | None = None, interval: float = 1.0, sleep=time.sleep, clock=time.monotonic):
        self.fetch, self.interval, self.sleep, self.clock = fetch or _httpx_fetch, interval, sleep, clock
        self._last = -1e9
        self.requests = 0

    def get(self, url: str) -> tuple[int, bytes]:
        wait = self._last + self.interval - self.clock()
        if wait > 0:
            self.sleep(wait)
        self._last = self.clock()
        self.requests += 1
        return self.fetch(url)


def root(cfg: AppConfig) -> Path:
    return cfg.cache_dir / "metatft"


def index_path(cfg: AppConfig) -> Path:
    return root(cfg) / "units.json"


def _json(http: Polite, url: str, cache: Path, refresh: bool) -> Any:
    if cache.exists() and not refresh:
        return json.loads(cache.read_text(encoding="utf-8"))
    status, body = http.get(url)
    if status != 200:
        if cache.exists():
            log.warning("metatft %s -> HTTP %s; using the cached copy", url, status)
            return json.loads(cache.read_text(encoding="utf-8"))
        raise RuntimeError(f"MetaTFT {url} -> HTTP {status}")
    data = json.loads(body)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data), encoding="utf-8")
    return data


def recorded_traits(cfg: AppConfig) -> set[str]:
    """Trait names seen in your recorded games (session catalogs): the set's fingerprint."""
    out: set[str] = set()
    if cfg.sessions_dir.exists():
        for f in cfg.sessions_dir.glob("*/views/catalog.json"):
            try:
                out |= {t["name"] for t in json.loads(f.read_text(encoding="utf-8")).get("traits") or [] if t.get("name")}
            except (OSError, ValueError, KeyError, TypeError):
                continue
    return out


def build_index(lookups: dict[str, Any], set_key: str, variant: str, source: str) -> dict[str, Any]:
    """Label vocabulary from a MetaTFT lookups file (no icons yet)."""
    trait_names = {t["apiName"]: t.get("name") for t in lookups.get("traits") or [] if t.get("apiName")}
    shop = [u for u in lookups.get("units") or [] if u.get("shopUnit") and u.get("name")]
    same = {}
    for u in shop:
        same.setdefault(u["name"], []).append(u)
    units: list[dict[str, Any]] = []
    taken: set[str] = set()

    def entry(u: dict[str, Any], name: str, is_shop: bool) -> dict[str, Any]:
        unlock = u.get("unlock") or None
        return {"name": name, "unit_id": u["apiName"], "cost": int(u.get("cost") or 0),
                "traits": list(u.get("traits") or []), "trait_ids": list(u.get("traitApiNames") or []),
                "shop": is_shop, "aliases": sorted({u["apiName"], *(u.get("assetNames") or [])}),
                "locked": None if not unlock else {"level": unlock.get("levelRequired"),
                                                   "condition": unlock.get("manual_conditions")},
                "icon": None}

    for name, group in same.items():
        for u in group:
            label = name
            if len(group) > 1:                      # same name, different champion (Set 19: two Akalis)
                tag = next((t for t in u.get("traits") or [] if t), None) or u["apiName"]
                label = f"{name} ({tag})"
            units.append(entry(u, label, True))
            taken.add(norm(label))
    units.sort(key=lambda e: (e["cost"], e["name"]))
    shop_names = {norm(u["name"]) for u in shop}
    summons: dict[str, dict[str, Any]] = {}
    for u in lookups.get("units") or []:
        n = u.get("name")
        if u.get("shopUnit") or not n:
            continue
        if norm(n) in shop_names:
            # a non-shop variant of a shop unit (Nidalee's cougar form, ...): its ids point to that unit
            target = [e for e in units if e["shop"] and norm(e["name"]) == norm(n)]
            if len(target) == 1:
                target[0]["aliases"] = sorted({*target[0]["aliases"], u["apiName"], *(u.get("assetNames") or [])})
            continue
        prev = summons.get(norm(n))
        if prev is None or (u["apiName"].startswith("DA_") and not prev["unit_id"].startswith("DA_")):
            summons[norm(n)] = entry(u, n, False)
    units += sorted(summons.values(), key=lambda e: e["name"])
    extras = [{"name": k, "unit_id": None, **v} for k, v in EXTRAS.items()]
    augments = [{"augment_id": a["apiName"], "name": a.get("name") or a["apiName"], "rarity": a.get("rarity"),
                 "tier": TIERS.get(a.get("rarity") or ""), "type": a.get("type"), "rounds": list(a.get("rounds") or []),
                 "tags": [t.split(".")[-1] for t in a.get("tags") or [] if t.startswith("Augment.Category.")],
                 # game modes it's never offered in ("Augment.Mode.ExcludeDoubleUp" -> "DoubleUp"; 2026-12-06)
                 "modes_excluded": excluded_modes(a),
                 "manual_tags": list(a.get("manual_tags") or []), "traits": list(a.get("associatedTraits") or []),
                 "unique": bool(a.get("unique")), "icon_name": (a.get("icon") or "").lower() or None, "icon": None}
                for a in lookups.get("augments") or [] if a.get("apiName")]
    augments.sort(key=lambda e: e["name"].casefold())
    items = [item_entry(i) for i in lookups.get("items") or [] if i.get("apiName")]
    # armory items (duplicators, removers, reforger, boosters, trait consumables): they wait on the item bench
    seen_ids = {e["item_id"] for e in items}
    items += [{**item_entry(i), "kind": "consumable", "armory": True} for i in lookups.get("armory_items") or []
              if i.get("apiName") and i["apiName"] not in seen_ids]
    items.sort(key=lambda e: e["name"].casefold())
    holder_rules(items, units, trait_names)
    md = lookups.get("_metadata") or {}
    return {"set": set_key, "variant": variant, "release": md.get("release"), "set_name": md.get("setName"),
            "source": source, "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "units": units, "extras": extras, "augments": augments, "items": items,
            "traits": [{"name": n, "trait_id": k} for k, n in sorted(trait_names.items()) if n]}


def excluded_modes(a: dict[str, Any]) -> list[str]:
    """MetaTFT's ``Augment.Mode.Exclude<Mode>`` tags as mode names (DoubleUp, Tockers, ChonccsTreasure)."""
    return sorted(t.split(".")[-1][len("Exclude"):] for t in a.get("tags") or []
                  if t.startswith("Augment.Mode.Exclude"))


def refresh(cfg: AppConfig, variant: str = "auto", icons: bool = True, refresh_files: bool = False,
            fetch: Fetch | None = None, sleep=time.sleep) -> dict[str, Any]:
    """Fetch MetaTFT's lookups (and icons), write the index. ``variant``: auto | pbe | live."""
    http = Polite(fetch, sleep=sleep)
    d = root(cfg)
    conf = _json(http, f"{HC}/tft-stat-api/tft_set_config", d / "tft_set_config.json", refresh_files)
    keys = {"pbe": conf["pbe"]["name"], "live": conf["live"]["name"]}
    cands = ["pbe", "live"] if variant == "auto" else [variant]
    looks = {}
    for v in cands:
        url = f"{DATA}/lookups/{keys[v]}_{'pbe' if v == 'pbe' else 'latest'}_en_us.json"
        looks[v] = (url, _json(http, url, d / f"lookups_{keys[v]}_{v}.json", refresh_files))
    chosen = cands[0]
    seen = {norm(t) for t in recorded_traits(cfg)}
    if len(cands) > 1 and seen:
        def hits(v: str) -> int:
            return len(seen & {norm(t.get("name")) for t in looks[v][1].get("traits") or []})
        chosen = max(cands, key=hits)
        log.info("metatft: set chosen from your games' traits: %s (%s)", keys[chosen],
                 {v: hits(v) for v in cands})
    url, lookups = looks[chosen]
    idx = build_index(lookups, keys[chosen], chosen, url)
    if icons:
        (d / "icons").mkdir(parents=True, exist_ok=True)
        for e in idx["units"]:
            f = d / "icons" / f"{e['unit_id'].lower()}.png"
            if not f.exists():
                status, body = http.get(f"{CDN}/{e['unit_id'].lower()}.png")
                if status == 200 and body[:4] == b"\x89PNG":
                    f.write_bytes(body)
            if f.exists():
                e["icon"] = f"icons/{f.name}"
        fetch_augment_icons(http, d, idx["augments"])
        fetch_item_icons(http, d, idx["items"])
        from . import tftflow           # the game's own consumable / selector icons (user request 2026-11-30)

        try:
            idx["tftflow"] = tftflow.fetch(cfg, http, idx["items"], refresh_files)
        except Exception as e:                      # a second source; MetaTFT's pictures still work without it
            log.warning("tftflow: %s", e)
    idx["requests"] = http.requests
    d.mkdir(parents=True, exist_ok=True)
    tmp = index_path(cfg).with_suffix(".tmp")
    tmp.write_text(json.dumps(idx, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(index_path(cfg))
    return idx


def holder_rules(items: list[dict[str, Any]], units: list[dict[str, Any]], trait_names: dict[str, Any]) -> None:
    """Who may hold each item (user 2026-11-30), as ``holder`` on the item, from MetaTFT's ids:

    * ``only_unit``: an item whose id starts with a unit's id (``DA_Bard19_UniqueItem`` -> Bard).
    * ``only_trait``: an item whose id starts with a trait's id (Gu Feng's scrolls ``DA_Heavenscale19_*``). Not
      emblems, and not the Prismatic Quest items (not confirmed to be restricted).
    * ``not_trait``: an emblem can't go on a unit that has its trait naturally (``associatedTraits``, else the
      trait whose id starts the emblem's).
    """
    unit_ids = sorted({u["unit_id"] for u in units if u.get("unit_id")}, key=len, reverse=True)
    trait_ids = sorted(trait_names, key=len, reverse=True)

    def prefix(api: str, ids: list[str]) -> str | None:
        low = api.lower()
        return next((i for i in ids if low.startswith(i.lower() + "_")), None)

    for e in items:
        api = e["item_id"]
        if e.get("kind") == "emblem":
            t = (e.get("traits") or [None])[0] or prefix(api, trait_ids)
            if t:
                e["holder"] = {"not_trait": t}
            continue
        u = prefix(api, unit_ids)
        if u:
            e["holder"] = {"only_unit": u}
        elif "prismaticquest" not in api.lower():
            t = prefix(api, trait_ids)
            if t:
                e["holder"] = {"only_trait": t}


def item_kind(tags: list[str]) -> str:
    """component | emblem | radiant | artifact | support | consumable | quest | item (from MetaTFT's item tags)."""
    t = " ".join(tags)
    if "PrismaticQuestItem" in t:
        return "quest"          # a quest tracker (Prismatic Tour augments), not a held item; see analysis/items.py
    for key, kind in (("Component", "component"), ("Emblem", "emblem"), ("Radiant", "radiant"), ("Artifact", "artifact"),
                      ("Support", "support"), ("Consumable", "consumable")):
        if key in t:
            return kind
    return "item"


def item_entry(i: dict[str, Any]) -> dict[str, Any]:
    """An item of the lookups: MetaTFT's picture is ``items/<apiName lower>.png``; ``frame`` is the in-game border
    MetaTFT overlays on it (radiant, artifact, support; none for normal items and components)."""
    frames = [o.get("url") for o in i.get("overlays") or [] if o.get("url")]
    return {"item_id": i["apiName"], "name": i.get("name") or i["apiName"],
            "kind": item_kind(list(i.get("tags") or []) + list(i.get("itemTags") or [])),
            "frame": frames[0].rsplit("/", 1)[-1] if frames else None,
            "icon_name": i["apiName"].lower(), "icon_alt": (i.get("icon") or "").lower() or None,
            "traits": list(i.get("associatedTraits") or []),
            "composition": list(i.get("composition") or []), "icon": None}


def fetch_item_icons(http: Polite, d: Path, items: list[dict[str, Any]]) -> int:
    """Download each item picture once (``item_icons/``) and every frame they use (``item_frames/``); sets ``icon``
    (and ``frame_icon``) on every entry. User request 2026-11-30: match item slots like augments, on MetaTFT's art."""
    (d / "item_icons").mkdir(parents=True, exist_ok=True)
    (d / "item_frames").mkdir(parents=True, exist_ok=True)
    got = 0
    for frame in sorted({e["frame"] for e in items if e.get("frame")}):
        f = d / "item_frames" / frame
        if not f.exists():
            status, body = http.get(f"{CDN_FILES}/itemframes/{frame}")
            if status == 200 and body[:4] == PNG:
                f.write_bytes(body)
    for e in items:
        f = d / "item_icons" / f"{e['icon_name']}.png"
        if not f.exists():
            for name in [e["icon_name"]] + ([e["icon_alt"]] if e.get("icon_alt") else []):
                status, body = http.get(f"{CDN_FILES}/items/{name}.png")
                if status == 200 and body[:4] == PNG:
                    f.write_bytes(body)
                    got += 1
                    break
        if f.exists():
            e["icon"] = f"item_icons/{f.name}"
        if e.get("frame") and (d / "item_frames" / e["frame"]).exists():
            e["frame_icon"] = f"item_frames/{e['frame']}"
    return got


#: the prismatic fill texture metatft.com/augments uses (silver and gold are CSS gradients)
TIER_TEXTURES = ("tier3.png",)


def fetch_augment_icons(http: Polite, d: Path, augments: list[dict[str, Any]]) -> int:
    """Download each augment picture once (cached in ``augment_icons/``); sets ``icon`` on every entry. Also the
    tier texture(s) into ``augment_tiers/``."""
    (d / "augment_icons").mkdir(parents=True, exist_ok=True)
    (d / "augment_tiers").mkdir(parents=True, exist_ok=True)
    got = 0
    for name in TIER_TEXTURES:
        f = d / "augment_tiers" / name
        if not f.exists():
            status, body = http.get(f"{CDN_AUGMENTS}/tiers/{name}")
            if status == 200 and body[:4] == PNG:
                f.write_bytes(body)
    for e in augments:
        name = e.get("icon_name") or e["augment_id"].lower()
        f = d / "augment_icons" / f"{name}.png"
        if not f.exists():
            status, body = http.get(f"{CDN_AUGMENTS}/{name}.png")
            if status != 200 or body[:4] != PNG:
                status, body = http.get(f"{CDN_AUGMENTS}/{e['augment_id'].lower()}.png")
            if status == 200 and body[:4] == PNG:
                f.write_bytes(body)
                got += 1
        if f.exists():
            e["icon"] = f"augment_icons/{f.name}"
    return got


def load(cfg: AppConfig) -> dict[str, Any] | None:
    try:
        return json.loads(index_path(cfg).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


class Names:
    """Any spelling -> the index's label name (exact after normalising, aliases/ids, then fuzzy)."""

    def __init__(self, idx: dict[str, Any] | None):
        self.idx = idx or {}
        self.by: dict[str, str] = {}
        self.unit: dict[str, dict[str, Any]] = {}
        base: dict[str, list[str]] = {}
        for e in [*self.idx.get("units", []), *self.idx.get("extras", [])]:
            self.unit[e["name"]] = e
            self.by[norm(e["name"])] = e["name"]
            for a in e.get("aliases") or []:
                self.by.setdefault(norm(a), e["name"])
            base.setdefault(norm(e["name"].split(" (")[0]), []).append(e["name"])
        self.ambiguous = {k: v for k, v in base.items() if len(v) > 1}

    def __bool__(self) -> bool:
        return bool(self.unit)

    def canonical(self, name: str | None, traits: list[str] | None = None) -> str | None:
        """The label name for ``name``; None if unknown or ambiguous (``Akali`` without a trait to tell)."""
        k = norm(name)
        if not k:
            return None
        if k in self.ambiguous:
            hint = {norm(t) for t in traits or []}
            hits = [n for n in self.ambiguous[k] if hint & {norm(t) for t in self.unit[n]["traits"]}]
            return hits[0] if len(hits) == 1 else None
        if k in self.by:
            return self.by[k]
        from rapidfuzz import fuzz, process

        m = process.extractOne(k, list(self.by), scorer=fuzz.ratio, score_cutoff=FUZZY_MIN)
        return self.by[m[0]] if m else None

    def unit_id(self, name: str | None) -> str | None:
        """MetaTFT unit id. Your label for a hero augment's unit ("Elise (Hero Augment)", 2026-11-30) is that shop
        unit (only its look differs). Only the id: :meth:`canonical` keeps the label as you wrote it."""
        hero = HERO_LABEL.match(name or "")
        n = self.canonical(hero.group(1).strip() if hero else name)
        return (self.unit.get(n) or {}).get("unit_id") if n else None


def canonical(cfg: AppConfig, name: str | None) -> str | None:
    return Names(load(cfg)).canonical(name)


def migrate_labels(cfg: AppConfig, dry_run: bool = False) -> dict[str, Any]:
    """Rename labels to the index's names (typos, accents, ids). Backs up ``labels.jsonl`` first.
    Special labels (not a unit, not visible) and names that match nothing are left as they are."""
    from ..analysis.classify import NOT_UNIT, NOT_VISIBLE, LabelStore

    names = Names(load(cfg))
    if not names:
        raise RuntimeError("no MetaTFT index: run `python -m hexedge_recorder metatft` first")
    store = LabelStore(cfg)
    labels = store.all()
    plan: dict[str, str] = {}
    unmatched: dict[str, int] = {}
    counts: dict[str, int] = {}
    for r in labels.values():
        counts[r["label"]] = counts.get(r["label"], 0) + 1
    for lab in counts:
        if lab in (NOT_UNIT, NOT_VISIBLE):
            continue
        c = names.canonical(lab)
        if c is None:
            unmatched[lab] = counts[lab]
        elif c != lab:
            plan[lab] = c
    report = {"labels": len(labels), "renames": {k: {"to": v, "crops": counts[k]} for k, v in plan.items()},
              "unmatched": unmatched, "connected": sum(n for k, n in counts.items() if names.canonical(k)),
              "backup": None}
    if dry_run or not plan:
        return report
    backup = store.file.with_name(f"labels.jsonl.bak-{datetime.now().strftime('%Y%m%d-%H%M%S')}")
    shutil.copy2(store.file, backup)
    report["backup"] = str(backup)
    for cid, r in labels.items():
        if r["label"] in plan:
            extra = {k: v for k, v in r.items() if k not in ("crop_id", "label", "t")}
            store.set(cid, plan[r["label"]], None, **extra, renamed_from=r["label"])
    return report
