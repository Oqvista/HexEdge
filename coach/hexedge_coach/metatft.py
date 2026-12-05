"""MetaTFT client: plain GETs, at most one request per second, cached on disk.

Approved by the user 2026-11-28 (internal endpoints, see ``docs/metatft``). Nothing
about the user is sent: no names, ids or region hints, and a generic User-Agent.
Each response is stored as ``<cache>/<key>.json`` with its URL and fetch time; a
failed request falls back to the cached copy, however old.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger(__name__)

HC = "https://api-hc.metatft.com"
DATA = "https://data.metatft.com"
API = "https://api.metatft.com"
USER_AGENT = "HexEdge-coach/0.1"

Fetch = Callable[[str], tuple[int, bytes]]


class MetaError(RuntimeError):
    pass


def _httpx_fetch(url: str) -> tuple[int, bytes]:
    import httpx

    accept = "image/png" if url.endswith(".png") else "application/json"
    r = httpx.get(url, headers={"User-Agent": USER_AGENT, "Accept": accept}, timeout=30.0,
                  follow_redirects=True)
    return r.status_code, r.content


def cache_key(url: str) -> str:
    tail = re.sub(r"[^A-Za-z0-9]+", "_", url.split("//", 1)[-1])[-80:].strip("_")
    return f"{tail}_{hashlib.sha1(url.encode()).hexdigest()[:8]}"


class MetaClient:
    def __init__(self, cache_dir: Path, fetch: Fetch | None = None, min_interval: float = 1.0,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
                 now: Callable[[], float] = time.time):
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.fetch = fetch or _httpx_fetch
        self.min_interval, self.sleep, self.clock, self.now = min_interval, sleep, clock, now
        self._last = -1e9
        self._lock = threading.Lock()
        self.requests = 0

    def _path(self, url: str) -> Path:
        return self.dir / f"{cache_key(url)}.json"

    def cached(self, url: str) -> dict[str, Any] | None:
        try:
            return json.loads(self._path(url).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def age_s(self, url: str) -> float | None:
        c = self.cached(url)
        return None if c is None else self.now() - float(c.get("fetched_at", 0))

    def get(self, url: str, max_age_s: float = 6 * 3600, offline: bool = False) -> Any:
        """The JSON body of ``url``: from the cache if younger than ``max_age_s``, else fetched."""
        c = self.cached(url)
        if c is not None and (offline or self.now() - float(c.get("fetched_at", 0)) < max_age_s):
            return c["body"]
        if offline:
            raise MetaError(f"not cached: {url}")
        try:
            body = self._fetch(url)
        except MetaError as e:
            if c is not None:
                log.warning("metatft %s failed (%s); using the cached copy", url, e)
                return c["body"]
            raise
        tmp = self._path(url).with_suffix(".tmp")
        tmp.write_text(json.dumps({"url": url, "fetched_at": self.now(), "body": body}), encoding="utf-8")
        tmp.replace(self._path(url))
        return body

    def get_bytes(self, url: str) -> bytes:
        """A file (an icon) as bytes, under the same rate limit; not cached here (the caller stores it)."""
        return self._raw(url)

    def _fetch(self, url: str) -> Any:
        data = self._raw(url)
        try:
            return json.loads(data)
        except ValueError as e:
            raise MetaError("not JSON") from e

    def _raw(self, url: str) -> bytes:
        with self._lock:
            wait = self._last + self.min_interval - self.clock()
            if wait > 0:
                self.sleep(wait)
            self._last = self.clock()
            self.requests += 1
            try:
                status, data = self.fetch(url)
            except Exception as e:                      # network errors
                raise MetaError(str(e)) from e
        if status != 200:
            raise MetaError(f"HTTP {status}")
        return data


# ---------------------------------------------------------------------------
# URLs
# ---------------------------------------------------------------------------

STD_RANKS = "CHALLENGER,DIAMOND,EMERALD,GRANDMASTER,MASTER,PLATINUM"


#: Riot queue ids MetaTFT filters by: ranked (1100) and ranked Double Up (1160; same comp model, its own stats,
#: levelling and builds, checked 2026-12-05: comps_data/comp_details/units all take ``queue=1160``)
QUEUE_RANKED, QUEUE_DOUBLE_UP = "1100", "1160"


def queue_param(pbe: bool, double_up: bool = False) -> str:
    if double_up:
        return QUEUE_DOUBLE_UP          # Double Up exists on the live set only
    return "PBE" if pbe else QUEUE_RANKED


def url_set_config() -> str:
    return f"{HC}/tft-stat-api/tft_set_config"


def url_lookups(set_key: str, pbe: bool) -> str:
    return f"{DATA}/lookups/{set_key}_{'pbe' if pbe else 'latest'}_en_us.json"


def url_tables(set_key: str, pbe: bool) -> str:
    return f"{DATA}/lookups/{'pbe' if pbe else 'latest'}_{set_key}_tables.json"


def url_comps_data(pbe: bool, double_up: bool = False) -> str:
    return f"{HC}/tft-comps-api/comps_data?queue={queue_param(pbe, double_up)}"


def url_cluster_info(pbe: bool, double_up: bool = False) -> str:
    if double_up:
        return f"{HC}/tft-comps-api/latest_cluster_info?queue={QUEUE_DOUBLE_UP}"
    return f"{HC}/tft-comps-api/latest_cluster_info" + ("?queue=PBE" if pbe else "")


def url_comp_details(comp: int | str, cluster_id: int | str, double_up: bool = False) -> str:
    return f"{HC}/tft-comps-api/comp_details?comp={comp}&cluster_id={cluster_id}" +         (f"&queue={QUEUE_DOUBLE_UP}" if double_up else "")


def std(pbe: bool, double_up: bool = False) -> str:
    q = f"queue={queue_param(pbe, double_up)}&patch=current&days=3"
    return q if pbe and not double_up else f"{q}&rank={STD_RANKS}&permit_filter_adjustment=true"


def url_units(pbe: bool, double_up: bool = False) -> str:
    return f"{HC}/tft-stat-api/units?{std(pbe, double_up)}"


def url_units_distribution(pbe: bool) -> str:
    return f"{HC}/tft-stat-api/units_distribution?queue={queue_param(pbe)}&patch=current&days=3" + \
        ("" if pbe else f"&rank={STD_RANKS}")


def url_unit_detail(unit: str, pbe: bool) -> str:
    return f"{HC}/tft-stat-api/unit_detail_overall?{std(pbe)}&unit={unit}"


def url_augment_tiers(set_key: str | None = None) -> str:
    return f"{HC}/tft-stat-api/augments_tiers" + (f"?tft_set={set_key}" if set_key else "")


CDN_CHAMPIONS = "https://cdn.metatft.com/file/metatft/champions"


def url_champion_icon(unit_id: str) -> str:
    return f"{CDN_CHAMPIONS}/{unit_id.lower()}.png"


def url_item_icon(item_id: str) -> str:
    return f"https://cdn.metatft.com/file/metatft/items/{item_id.lower()}.png"


def url_trait_icon(trait_id: str) -> str:
    return f"https://cdn.metatft.com/file/metatft/traits/{trait_id.lower()}.png"


def url_early_comps() -> str:
    return f"{API}/tft-early-comps/comps_overview"
