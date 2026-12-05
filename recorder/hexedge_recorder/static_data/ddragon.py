"""Download and cache Data Dragon TFT static data (champions, traits, items, augments) + icons.

See ``docs/riot-api/static-data.md``. Data Dragon is a public CDN: no API key,
not rate-limited by the Riot API limits. Files are cached per version under
``data/cache/ddragon/<version>/``; ``data/cache/ddragon/current.json`` is a
compact index of the **current set** used by the rest of the app.

Current-set filter (verified on 16.23.1, 2026-11-27):

* Current set ``N`` = highest number in ``DA_<N>_*`` champion ids (18 on 16.23.1).
* Champions/traits: ``DA_<N>_*`` plus un-numbered ``DA_*`` ids containing ``N``
  (``DA_Gromp18_AP``, ``DA_Primal18``). Older-set ids (``TFT15_*``...) are dropped.
* Items/augments: every ``DA_*`` id except ones numbered for another set. The
  generic ``DA_InfinityEdge`` family carries over between sets.

From Set 19.1 (announced for 2026-12-01) each release contains only the live
set, ids become ``DA_19_*``, spritesheets go away and images may have an extra
``image.icon``. The code reads ``image.full``/``image.group`` (and ``icon`` if
present), skips empty names, and never assumes a sprite layout.
"""

from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx

from ..config import AppConfig

log = logging.getLogger(__name__)

BASE = "https://ddragon.leagueoflegends.com"
FILES = ("tft-champion", "tft-trait", "tft-item", "tft-augments", "tft-queues")
USER_AGENT = "hexedge-recorder/0.1 (local post-game analysis tool)"
_SET_RE = re.compile(r"^DA_(\d+)_")


def _client() -> httpx.Client:
    return httpx.Client(base_url=BASE, headers={"User-Agent": USER_AGENT}, timeout=30.0, follow_redirects=True)


def latest_version(client: httpx.Client) -> str:
    r = client.get("/api/versions.json")
    r.raise_for_status()
    return r.json()[0]


def current_set_number(champions: dict[str, Any]) -> int:
    nums = [int(m.group(1)) for v in champions.values() if (m := _SET_RE.match(v.get("id", "")))]
    if not nums:
        raise ValueError("no DA_<N>_ champion ids found; Data Dragon format changed?")
    return max(nums)


def _is_set_scoped(id_: str, n: int) -> bool:
    """Champion/trait id belongs to set ``n``."""
    m = _SET_RE.match(id_)
    if m:
        return int(m.group(1)) == n
    return id_.startswith("DA_") and str(n) in id_


def _is_generic_or_set(id_: str, n: int) -> bool:
    """Item/augment id is generic ``DA_*`` or numbered for set ``n``."""
    if not id_.startswith("DA_"):
        return False
    m = _SET_RE.match(id_)
    return m is None or int(m.group(1)) == n


def filter_current(data: dict[str, dict], n: int) -> dict[str, dict[str, Any]]:
    """Reduce raw Data Dragon files to the current set, keyed by ``id``."""
    out: dict[str, dict[str, Any]] = {}
    for kind, fname, pred in (
        ("champions", "tft-champion", _is_set_scoped),
        ("traits", "tft-trait", _is_set_scoped),
        ("items", "tft-item", _is_generic_or_set),
        ("augments", "tft-augments", _is_generic_or_set),
    ):
        entries = {}
        for v in data[fname]["data"].values():
            id_ = v.get("id", "")
            if id_ and pred(id_, n):
                entries[id_] = v
        out[kind] = entries
    return out


def _image_paths(entry: dict[str, Any]) -> list[str]:
    img = entry.get("image") or {}
    group = img.get("group") or ""
    paths = []
    for field in ("full", "icon"):
        name = img.get(field) or ""
        if name and group:
            paths.append(f"{group}/{name}")
    return paths


def _download(client: httpx.Client, url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    try:
        r = client.get(url)
        if r.status_code != 200:
            log.warning("ddragon %s -> HTTP %s", url, r.status_code)
            return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(r.content)
        tmp.replace(dest)
        return True
    except httpx.HTTPError as e:
        log.warning("ddragon %s failed: %s", url, e)
        return False


def fetch_static_data(cfg: AppConfig, version: str | None = None, icons: bool = True,
                      locale: str = "en_US") -> dict[str, Any]:
    """Fetch (or reuse cached) Data Dragon files, filter to the current set, cache icons.

    Returns a summary dict and writes ``data/cache/ddragon/current.json``.
    """
    root = cfg.cache_dir / "ddragon"
    with _client() as client:
        version = version or latest_version(client)
        vdir = root / version
        vdir.mkdir(parents=True, exist_ok=True)
        raw: dict[str, dict] = {}
        for f in FILES:
            p = vdir / f"{f}.json"
            if not p.exists():
                r = client.get(f"/cdn/{version}/data/{locale}/{f}.json")
                if r.status_code != 200 and locale != "en_US":
                    r = client.get(f"/cdn/{version}/data/en_US/{f}.json")
                r.raise_for_status()
                p.write_bytes(r.content)
            raw[f] = json.loads(p.read_text(encoding="utf-8"))

        n = current_set_number(raw["tft-champion"]["data"])
        cur = filter_current(raw, n)

        failed: list[str] = []
        if icons:
            wanted = sorted({path for kind in cur.values() for e in kind.values() for path in _image_paths(e)})

            def job(path: str) -> tuple[str, bool]:
                return path, _download(client, f"/cdn/{version}/img/{path}", vdir / "img" / path)

            with ThreadPoolExecutor(max_workers=8) as pool:
                for path, ok in pool.map(job, wanted):
                    if not ok:
                        failed.append(path)

    def slim(kind: str, e: dict[str, Any]) -> dict[str, Any]:
        paths = _image_paths(e)
        d: dict[str, Any] = {"id": e["id"], "name": e.get("name", ""),
                             "icon": f"{version}/img/{paths[0]}" if paths else None}
        if kind == "champions":
            d["cost"] = e.get("cost", e.get("tier"))
        if kind == "augments" and "description" in e:
            d["description"] = e["description"]
        return d

    index = {
        "version": version,
        "set": n,
        "locale": locale,
        **{kind: sorted((slim(kind, e) for e in entries.values()), key=lambda x: x["id"])
           for kind, entries in cur.items()},
    }
    (root / "current.json").write_text(json.dumps(index, indent=1, ensure_ascii=False), encoding="utf-8")
    summary = {"version": version, "set": n, **{k: len(v) for k, v in cur.items()},
               "icons_failed": len(failed), "cache": str(vdir)}
    log.info("ddragon: %s", summary)
    return summary


def load_current(cfg: AppConfig) -> dict[str, Any] | None:
    """Load the cached current-set index, or None if ``ddragon`` hasn't been run."""
    p = cfg.cache_dir / "ddragon" / "current.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))
