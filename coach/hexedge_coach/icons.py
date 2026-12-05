"""Icons stored with the page, so showing one never needs a request to another site or to the recorder
(user request 2026-11-29):

* champions: ``static/icons/<unit id>.png``
* items:     ``static/icons/items/<item id>.png``
* traits:    ``static/icons/traits/<trait id>.png``
* augments:  ``static/icons/augments/<picture>__<tier>.png``: the recorder's tier renders (built from
  MetaTFT's own tier assets, the pictures its augment matching uses), copied from
  ``recorder/data/cache/metatft/augment_rendered``; never downloaded (run the recorder's ``metatft``
  command first if they're missing)

``sync_all`` makes sure every shop champion, item and trait of the PBE and the live set has an icon:

1. already stored: kept;
2. champions only: in the recorder's MetaTFT icon cache on this disk (``recorder/data/cache/metatft/icons``):
   copied, no request;
3. otherwise downloaded once from MetaTFT's CDN through :class:`.metatft.MetaClient` (at most one request
   per second, generic User-Agent; MetaTFT data was approved 2026-11-28). Only PNGs are stored.

It runs with ``python -m hexedge_coach icons`` and after every MetaTFT refresh (which never happens while
the recorder is recording), so a new set's icons arrive between games.
"""

from __future__ import annotations

import logging
import re
import shutil
from pathlib import Path
from typing import Any, Callable

from . import meta
from . import metatft as M
from .config import ROOT

log = logging.getLogger(__name__)

ICON_DIR = Path(__file__).parent / "static" / "icons"
KINDS = ("items", "traits", "augments")                       # sub-folders of ICON_DIR; champions sit in ICON_DIR itself
RECORDER_ICONS = ROOT.parent / "recorder" / "data" / "cache" / "metatft" / "icons"
RECORDER_AUGMENTS = ROOT.parent / "recorder" / "data" / "cache" / "metatft" / "augment_rendered"
NAME = re.compile(r"[a-z0-9_]{1,80}\.png")
PNG = b"\x89PNG"


def file_name(any_id: str) -> str:
    return any_id.lower() + ".png"


def _lookups(client: M.MetaClient) -> list[dict[str, Any]]:
    out = []
    for pbe in (True, False):
        for offline in (True, False):
            try:
                out.append(meta.lookups(client, pbe, offline=offline)[1])
                break
            except M.MetaError:
                continue
    return out


def unit_ids(client: M.MetaClient) -> set[str]:
    """Shop champions of the PBE and the live set, from MetaTFT's lookups."""
    return {u["apiName"] for lk in _lookups(client) for u in lk.get("units", [])
            if u.get("shopUnit") and u.get("apiName")}


def item_ids(client: M.MetaClient) -> set[str]:
    return {i["apiName"] for lk in _lookups(client) for i in lk.get("items", []) if i.get("apiName")}


def trait_ids(client: M.MetaClient) -> set[str]:
    return {t["apiName"] for lk in _lookups(client) for t in lk.get("traits", []) if t.get("apiName")}


def sync(client: M.MetaClient, ids: set[str] | None = None, offline: bool = False,
         icon_dir: Path = ICON_DIR, recorder_dir: Path | None = RECORDER_ICONS,
         url: Callable[[str], str] = M.url_champion_icon) -> dict[str, Any]:
    """Store an icon for every id in ``ids`` (default: both sets' champions); ``offline`` never downloads."""
    ids = unit_ids(client) if ids is None else ids
    icon_dir.mkdir(parents=True, exist_ok=True)
    have = copied = downloaded = 0
    missing: list[str] = []
    for any_id in sorted(ids):
        name = file_name(any_id)
        if not NAME.fullmatch(name):
            continue
        dst = icon_dir / name
        if dst.is_file():
            have += 1
            continue
        src = recorder_dir / name if recorder_dir else None
        if src is not None and src.is_file() and src.read_bytes()[:4] == PNG:
            shutil.copyfile(src, dst)
            copied += 1
            continue
        if offline:
            missing.append(any_id)
            continue
        try:
            data = client.get_bytes(url(any_id))
        except M.MetaError as e:
            log.info("icon %s: %s", any_id, e)
            missing.append(any_id)
            continue
        if data[:4] != PNG:
            missing.append(any_id)
            continue
        tmp = dst.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(dst)
        downloaded += 1
    out = {"icons": len(ids), "had": have, "copied": copied, "downloaded": downloaded, "missing": missing}
    log.info("icons %s: %s", icon_dir.name, {k: (len(v) if isinstance(v, list) else v) for k, v in out.items()})
    return out


def sync_augments(client: M.MetaClient, icon_dir: Path = ICON_DIR / "augments",
                  src_dir: Path = RECORDER_AUGMENTS) -> dict[str, Any]:
    """Every augment's tier picture of both sets, copied from the recorder's renders (no download)."""
    from .augments import icon_file

    icon_dir.mkdir(parents=True, exist_ok=True)
    have = copied = 0
    missing = []
    for lk in _lookups(client):
        for a in lk.get("augments", []):
            pic, tier = a.get("icon"), a.get("rarity")
            name = icon_file(pic, tier)
            if not name or not NAME.fullmatch(name):
                continue
            dst = icon_dir / name
            if dst.is_file():
                have += 1
                continue
            src = src_dir / f"{pic.lower()}__{tier.lower()}.png"
            if src.is_file() and src.read_bytes()[:4] == PNG:
                shutil.copyfile(src, dst)
                copied += 1
            else:
                missing.append(a.get("name"))
    out = {"had": have, "copied": copied, "missing": sorted(set(missing))}
    log.info("icons augments: %s", {k: (len(v) if isinstance(v, list) else v) for k, v in out.items()})
    return out


def sync_all(client: M.MetaClient, offline: bool = False) -> dict[str, Any]:
    """Champions, items, traits and augments of both sets."""
    return {"champions": sync(client, unit_ids(client), offline),
            "items": sync(client, item_ids(client), offline, ICON_DIR / "items", None, M.url_item_icon),
            "traits": sync(client, trait_ids(client), offline, ICON_DIR / "traits", None, M.url_trait_icon),
            "augments": sync_augments(client)}
