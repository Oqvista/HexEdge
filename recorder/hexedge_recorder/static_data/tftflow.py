"""Extra item pictures from tftflow.com (user request 2026-11-30): the consumables and two Heartsteel selectors.

tftflow.com/items/set19 links the game's own item icons (``/wp-content/uploads/tftImages/items/icon/<asset>.png``,
named by Riot's asset name, e.g. ``t_consumable_itemremover``). MetaTFT's lookups carry the same asset name per
item (``icon``: ``T_Consumable_ItemRemover``), so each picture is attached to its MetaTFT item as a second
reference (``extra_icons`` in the MetaTFT index); :class:`..analysis.items.MetaItems` matches it alongside
MetaTFT's own picture. Taken from the page: every ``t_consumable_*`` and ``t_ionicspark19_*`` icon (the Ionic Spark
consumables), every emblem (``t_<trait>_emblem``), plus :data:`EXTRA` (Heartsteel selectors, Bard's unique item, the two Guofeng scrolls). Cached in
``data/cache/tftflow/items/``; polite (1 request a second, via :class:`.metatft.Polite`).
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

PAGE = "https://tftflow.com/items/set19"
ICONS = "https://tftflow.com/wp-content/uploads/tftImages/items/icon"
EXTRA = ("t_heartsteel19_selector1", "t_heartsteel19_selector2", "t_bard19_uniqueitemicon",
         "t_guofeng19_heavenlyscroll_itemicon", "t_guofeng19_beastscroll_itemicon")
PREFIXES = ("t_consumable_", "t_ionicspark19_")    # every icon of these families the page links ...
SUFFIXES = ("_emblem",)                              # ... and every emblem (t_<trait>_emblem)
PNG = bytes([0x89]) + b"PNG"
_ICON_RE = re.compile(r"/wp-content/uploads/tftImages/items/icon/([A-Za-z0-9_\-]+)\.png")


def root(cfg: Any) -> Path:
    return cfg.cache_dir / "tftflow" / "items"


def wanted(page_html: str) -> list[str]:
    """Asset names to fetch: every consumable icon the page links, and the extras."""
    names = {m.lower() for m in _ICON_RE.findall(page_html)}
    return sorted({n for n in names if n.startswith(PREFIXES) or n.endswith(SUFFIXES)} | set(EXTRA))


def fetch(cfg: Any, http: Any, items: list[dict[str, Any]], refresh: bool = False) -> dict[str, Any]:
    """Download the pictures (once) and set ``extra_icons`` (paths relative to the cache dir) on the MetaTFT items
    with the same asset name. Returns a summary."""
    d = root(cfg)
    d.mkdir(parents=True, exist_ok=True)
    listing = d / "wanted.txt"
    if listing.exists() and not refresh:
        names = [n for n in listing.read_text(encoding="utf-8").split() if n]
    else:
        status, body = http.get(PAGE)
        if status != 200:
            log.warning("tftflow: %s -> HTTP %s; only the extras", PAGE, status)
            names = list(EXTRA)
        else:
            names = wanted(body.decode("utf-8", "replace"))
            listing.write_text("\n".join(names), encoding="utf-8")
    got, missing = 0, []
    for n in names:
        f = d / f"{n}.png"
        if not f.exists():
            status, body = http.get(f"{ICONS}/{n}.png")
            if status == 200 and body[:4] == PNG:
                f.write_bytes(body)
                got += 1
            else:
                missing.append(n)
    by_asset: dict[str, list[dict[str, Any]]] = {}
    for e in items:                       # several items can share one picture (small / large charms)
        by_asset.setdefault((e.get("icon_alt") or "").lower(), []).append(e)
    linked, unlinked = 0, []
    for n in names:
        f = d / f"{n}.png"
        if not f.exists():
            continue
        if n not in by_asset:
            unlinked.append(n)
            continue
        for e in by_asset[n]:
            e["extra_icons"] = sorted({*(e.get("extra_icons") or []), f"../tftflow/items/{f.name}"})
            linked += 1
    if unlinked:
        log.warning("tftflow: no MetaTFT item for %s", unlinked)
    return {"wanted": len(names), "downloaded": got, "linked": linked, "unlinked": unlinked, "missing": missing}
