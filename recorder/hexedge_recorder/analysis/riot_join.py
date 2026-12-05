"""Optional Match-V1 join (``python -m hexedge_recorder riot-join SESSION [--labels]``).

Needs ``RIOT_API_KEY`` (environment only; never printed, logged or written)
and ``[riot] riot_id`` / ``region`` in config.toml. **PBE games are not in
Match-V1**: this only works for live-server games.

1. Account-V1 ``by-riot-id`` -> your PUUID; TFT-Match-V1 ``by-puuid/ids`` for
   the recording's time window -> candidate matches; the one whose game
   overlaps the recording most (``gameCreation`` .. + ``game_length``).
2. Players: you by PUUID, opponents by the closest ``riotIdGameName`` to the
   names read from the player list (one-to-one, similarity >= ``NAME_MIN``).
3. **Agreement** (spec M5 acceptance): Match-V1 has every participant's final
   board (units, star tier, items). It's compared with the last board the
   recorder built for that player (``views/build.json``): champions matched
   one-to-one, then star and items of the matched units. The gap between that
   round and the player's last round (``last_round``) is reported; the board
   may have changed after the last time you looked.
4. **Auto-labels** (``--labels``): in each player's last board, crops are
   assigned to the final units by the classifier's top-3 scores. Only
   confident one-to-one matches (score >= ``LABEL_MIN`` and a margin of
   ``LABEL_MARGIN`` over the next final champion) become labels, tagged
   ``source = riot``. Crops you labelled yourself are never touched.

Requests follow ``docs/riot-api/rate-limits.md``: at most 20 per second and 100
per 2 minutes, ``Retry-After`` honoured on 429, the key in the
``X-Riot-Token`` header. Matches and the PUUID are cached in
``data/cache/riot/`` (match data never changes).
"""

from __future__ import annotations

import collections
import difflib
import json
import logging
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..config import AppConfig

log = logging.getLogger(__name__)

NAME_MIN = 0.75
LABEL_MIN = 0.5
LABEL_MARGIN = 0.2
REGIONS = {"americas", "asia", "europe", "sea"}


class RiotError(RuntimeError):
    pass


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.casefold())


# -- HTTP ----------------------------------------------------------------------------------------

Fetch = Callable[[str, dict[str, str]], tuple[int, dict[str, str], bytes]]


def _urllib_fetch(url: str, headers: dict[str, str]) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers or {}), e.read() or b""


class RiotClient:
    """Rate-limited Riot API client. The key only ever goes into the request header."""

    LIMITS = ((20, 1.0), (100, 120.0))

    def __init__(self, key: str, cache_dir: Path, fetch: Fetch | None = None,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic):
        if not key:
            raise RiotError("RIOT_API_KEY is not set")
        self._key = key
        self.cache = cache_dir
        self.cache.mkdir(parents=True, exist_ok=True)
        self._fetch = fetch or _urllib_fetch
        self._sleep, self._clock = sleep, clock
        self._sent: collections.deque[float] = collections.deque()
        self.requests = 0

    def _wait_for_slot(self) -> None:
        while True:
            now = self._clock()
            while self._sent and now - self._sent[0] > 120.0:
                self._sent.popleft()
            waits = [w - (now - self._sent[-n]) for n, w in self.LIMITS if len(self._sent) >= n]
            wait = max([0.0, *waits])
            if wait <= 0:
                self._sent.append(now)
                return
            self._sleep(wait + 0.01)

    def get(self, region: str, path: str, params: dict[str, Any] | None = None) -> Any:
        q = f"?{urllib.parse.urlencode(params)}" if params else ""
        url = f"https://{region}.api.riotgames.com{path}{q}"
        for attempt in range(4):
            self._wait_for_slot()
            status, headers, body = self._fetch(url, {"X-Riot-Token": self._key, "Accept": "application/json"})
            self.requests += 1
            if status == 200:
                return json.loads(body)
            if status == 429 and attempt < 3:
                retry = float({k.lower(): v for k, v in headers.items()}.get("retry-after") or 5)
                log.warning("riot api: rate limited, waiting %.0f s", retry)
                self._sleep(retry)
                continue
            if status in (500, 502, 503, 504) and attempt < 3:
                self._sleep(2 ** attempt)
                continue
            raise RiotError(f"Riot API {status} for {path.split('/by-')[0]}")   # never the key, never names
        raise RiotError("Riot API: too many retries")

    def cached(self, name: str, region: str, path: str, params: dict[str, Any] | None = None) -> Any:
        p = self.cache / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', name)}.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        data = self.get(region, path, params)
        p.write_text(json.dumps(data), encoding="utf-8")
        return data


# -- finding the match ---------------------------------------------------------------------------

def _epoch(iso: str | None) -> float | None:
    if not iso:
        return None
    try:
        return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def find_match(client: RiotClient, region: str, puuid: str, t0: float, t1: float) -> dict[str, Any]:
    """The match that overlaps the recording ``[t0, t1]`` (epoch seconds) most."""
    ids = client.get(region, f"/tft/match/v1/matches/by-puuid/{puuid}/ids",
                     {"startTime": int(t0 - 3 * 3600), "endTime": int(t1 + 3600), "count": 20})
    best, best_overlap = None, 0.0
    for mid in ids:
        m = client.cached(f"match_{mid}", region, f"/tft/match/v1/matches/{mid}")
        info = m.get("info") or {}
        start = (info.get("gameCreation") or info.get("game_datetime") or 0) / 1000
        end = start + float(info.get("game_length") or 0)
        overlap = max(0.0, min(end, t1) - max(start, t0))
        if overlap > best_overlap:
            best, best_overlap = m, overlap
    if best is None or best_overlap < 0.5 * min(t1 - t0, 600):
        raise RiotError(f"no match of yours overlaps the recording ({len(ids)} candidates); PBE games aren't in Match-V1")
    return best


# -- mapping -------------------------------------------------------------------------------------

def champion_names(index: dict[str, Any] | None) -> dict[str, str]:
    """Match-V1 ``character_id`` (``TFT18_Ahri``) -> champion name, from the Data Dragon icons."""
    out = {}
    for e in (index or {}).get("champions") or []:
        m = re.search(r"(TFT\d+_[A-Za-z0-9]+?)_splash", str(e.get("icon") or ""))
        if m:
            out[m.group(1).casefold()] = e["name"]
    return out


def champ_of(character_id: str, by_id: dict[str, str], known: list[str]) -> str:
    """Champion name of a ``character_id``: Data Dragon first, else the known name with the same letters."""
    if character_id.casefold() in by_id:
        return by_id[character_id.casefold()]
    bare = norm(character_id.split("_", 1)[-1])
    return next((k for k in known if norm(k) == bare), character_id.split("_", 1)[-1])


def item_key(name: str) -> str:
    """``TFT_Item_InfinityEdge`` / ``TFT18_Item_X`` / "Infinity Edge" -> ``infinityedge``."""
    return norm(re.sub(r"^TFT\d*_Item_", "", name))


def map_players(ours: list[str], riot: dict[str, str]) -> dict[str, str]:
    """Our player names -> Riot puuid, one-to-one by name similarity. ``riot``: puuid -> riotIdGameName."""
    pu = list(riot)
    if not ours or not pu:
        return {}
    S = np.array([[difflib.SequenceMatcher(None, norm(a), norm(riot[p])).ratio() for p in pu] for a in ours])
    r, c = linear_sum_assignment(-S)
    return {ours[i]: pu[j] for i, j in zip(r, c) if S[i, j] >= NAME_MIN}


def compare(ours: list[dict[str, Any]], final: list[dict[str, Any]]) -> dict[str, Any]:
    """One player's board (our units on hexes) vs Match-V1 final units ``{"name", "star", "items"}``."""
    names_o, names_f = [u["name"] for u in ours], [u["name"] for u in final]
    pairs: list[tuple[int, int]] = []
    if ours and final:
        S = np.array([[(2.0 if a["name"] and a["name"] == b["name"] else 0.0) + (0.1 if a["star"] == b["star"] else 0)
                       for b in final] for a in ours])
        r, c = linear_sum_assignment(-S)
        pairs = [(i, j) for i, j in zip(r, c) if S[i, j] >= 2.0]
    star_ok = sum(ours[i]["star"] == final[j]["star"] for i, j in pairs)
    items_ok = sum(sorted(map(item_key, ours[i]["items"])) == sorted(map(item_key, final[j]["items"])) for i, j in pairs)
    return {"final_units": len(final), "seen_units": len(ours), "matched": len(pairs),
            "recall": round(len(pairs) / max(1, len(final)), 3), "precision": round(len(pairs) / max(1, len(ours)), 3),
            "star_agree": star_ok, "items_agree": items_ok,
            "missing": sorted(collections.Counter(names_f) - collections.Counter(names_o[i] for i, _ in pairs)),
            "extra": sorted(n or "?" for k, n in enumerate(names_o) if k not in {i for i, _ in pairs})}


# -- the join ------------------------------------------------------------------------------------

def last_boards(build: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Per player, the last round's board, preferring a planning view (hexes known)."""
    def key(pr: dict[str, Any]) -> tuple[int, int, int]:
        a, b = (pr["stage"] or "0-0").split("-")
        return (0 if "combat_only" in pr["flags"] else 1, int(a), int(b))
    out: dict[str, dict[str, Any]] = {}
    for pr in build.get("player_rounds") or []:
        if pr["player"] not in out or key(pr) > key(out[pr["player"]]):
            out[pr["player"]] = pr
    return out


def join(session_dir: Path, cfg: AppConfig, client: RiotClient | None = None, labels: bool = False,
         index: dict[str, Any] | None = None) -> dict[str, Any]:
    from ..capture.session import atomic_write_json, read_manifest
    from ..store.export import load_index

    rc = cfg.riot
    region = (rc.region or "").strip().lower()
    if region not in REGIONS:
        raise RiotError('set [riot] region in config.toml (e.g. "EUROPE")')
    if "#" not in (rc.riot_id or ""):
        raise RiotError('set [riot] riot_id in config.toml (e.g. "Name#TAG")')
    build = json.loads((session_dir / "views" / "build.json").read_text(encoding="utf-8"))
    m = read_manifest(session_dir) or {}
    t0, t1 = _epoch(m.get("t0_wall")), _epoch(m.get("stopped_wall"))
    if t0 is None:
        raise RiotError("the session has no start time")
    t1 = t1 or t0 + float(m.get("duration_s") or 0)
    client = client or RiotClient(os.environ.get("RIOT_API_KEY", ""), cfg.cache_dir / "riot")
    name, tag = rc.riot_id.split("#", 1)
    acct = client.cached(f"account_{norm(name)}_{norm(tag)}", region,
                         f"/riot/account/v1/accounts/by-riot-id/{urllib.parse.quote(name)}/{urllib.parse.quote(tag)}")
    me = acct["puuid"]
    match = find_match(client, region, me, t0, t1)
    info = match["info"]
    index = index if index is not None else load_index(cfg)
    by_id = champion_names(index)
    boards = last_boards(build)
    known = sorted({u["name"] for pr in build["player_rounds"] for u in pr["units"] if u["name"]})
    parts = {p["puuid"]: p for p in info["participants"] if p.get("puuid")}
    mapping = map_players([p for p in boards if p != "self"],
                          {pu: p.get("riotIdGameName") or "" for pu, p in parts.items() if pu != me})
    mapping["self"] = me
    players, totals = [], collections.Counter()
    label_cands: list[tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]] = []
    for player, pr in sorted(boards.items()):
        p = parts.get(mapping.get(player, ""))
        if p is None:
            players.append({"player": player, "matched_to_riot": False})
            continue
        final = [{"name": champ_of(u["character_id"], by_id, known), "star": int(u.get("tier") or 1),
                  "items": list(u.get("itemNames") or [])} for u in p.get("units") or []]
        ours = [{"name": u["name"], "star": u["star"], "items": [i["name"] or "" for i in u["items"]]}
                for u in pr["units"] if u["zone"] == "board"]
        cmp = compare(ours, final)
        totals.update({k: cmp[k] for k in ("final_units", "seen_units", "matched", "star_agree", "items_agree")})
        players.append({"player": player, "matched_to_riot": True, "placement": p.get("placement"),
                        "riot_last_round": p.get("last_round"), "our_stage": pr["stage"],
                        "our_view": pr["view_idx"], **cmp})
        label_cands.append((pr, final, p))
    report = {"session_id": session_dir.name, "match_id": match["metadata"]["match_id"],
              "tft_set_number": info.get("tft_set_number"), "players": players,
              "agreement": {"players_joined": sum(1 for p in players if p["matched_to_riot"]),
                            **dict(totals),
                            "recall": round(totals["matched"] / max(1, totals["final_units"]), 3),
                            "precision": round(totals["matched"] / max(1, totals["seen_units"]), 3),
                            "star_agree": round(totals["star_agree"] / max(1, totals["matched"]), 3),
                            "items_agree": round(totals["items_agree"] / max(1, totals["matched"]), 3)},
              "requests": client.requests}
    if labels:
        report["labels"] = auto_labels(session_dir, cfg, label_cands)
    out = session_dir / "riot"
    out.mkdir(exist_ok=True)
    atomic_write_json(out / "report.json", report)
    log.info("riot join %s: %s", session_dir.name, report["agreement"])     # counts only
    return report


def auto_labels(session_dir: Path, cfg: AppConfig,
                cands: list[tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]]) -> dict[str, int]:
    """Label the crops of each player's last board that match a final unit confidently and one-to-one."""
    import cv2

    from .classify import LabelStore

    store = LabelStore(cfg)
    have = store.all()
    added = skipped_labelled = unsure = 0
    for pr, final, _ in cands:
        units = [u for u in pr["units"] if u["zone"] == "board" and u.get("crop_id")]
        champs = sorted({f["name"] for f in final})
        if not units or not champs:
            continue
        S = np.array([[next((c["score"] for c in u["top3"] if c["name"] == ch), 0.0) for ch in champs] for u in units])
        need = collections.Counter(f["name"] for f in final)
        cols = [j for j, ch in enumerate(champs) for _ in range(need[ch])]        # one column per final unit
        r, c = linear_sum_assignment(-S[:, cols])
        for i, k in zip(r, c):
            j = cols[k]
            score = S[i, j]
            others = [S[i, jj] for jj in range(len(champs)) if jj != j]
            if score < LABEL_MIN or (others and score - max(others) < LABEL_MARGIN):
                unsure += 1
                continue
            u = units[i]
            cid = u["crop_id"]
            if cid in have:
                skipped_labelled += 1
                continue
            crop = cv2.imread(str(session_dir / "units" / "crops" / f"{cid}.jpg"))
            if crop is None:
                continue
            star = next((f["star"] for f in final if f["name"] == champs[j]), None)
            store.set(cid, champs[j], crop, session=session_dir.name, view_idx=pr["view_idx"], unit_idx=u["unit_idx"],
                      star=star, star_detected=u["star"], stage=pr["stage"], source="riot")
            added += 1
    return {"added": added, "already_labelled": skipped_labelled, "not_confident": unsure}
