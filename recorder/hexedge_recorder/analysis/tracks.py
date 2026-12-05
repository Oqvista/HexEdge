"""Unit tracks: the same unit seen again in later views of the same player's board, classified as a whole.

Measured on ``20261127-204440`` / ``20261128-102818`` (2026-11-28):

* An occupied hex is still occupied the next time that player's board is
  seen in 86 % of cases (88-94 % 1-2 rounds apart). On a kept hex, two
  independent per-image guesses named the same champion 92 % of the time.
* DINOv2 similarity of the same unit on the same hex in consecutive sightings:
  median 0.93, 5th percentile 0.72. Two different units: median 0.59.
* Voting over clean images did not raise accuracy: a misrecognised unit is
  misrecognised in every view. It does help where an image is temporarily
  bad. A tactician's name plate covers 4 % of crops, and those were
  recognised 57 % of the time against 80 % for clean crops.

Linking (per owner, consecutive non-combat views of their board, board hexes only):

* same hex and similarity >= ``SAME_HEX_SIM`` (0.70); if either image is
  partly covered by a name plate (``occluded``), >= ``OCCLUDED_SIM`` (0.50)
  is enough on the same hex, provided the star level and identified items agree;
* or a moved unit: another hex at most ``MOVE_MAX_HEX`` away and similarity >= ``MOVE_SIM``;
* never if the star level went down (sold or replaced);
* one optimal assignment per pair of views; a track survives one missed view.

Voting: per-image k-NN top-3 shares, weighted by the image's nearest-neighbour
similarity, and by ``OCCLUDED_WEIGHT`` (0.2) if a plate covers part of it. The
top label with >= ``MIN_SHARE`` of the votes is the track's champion. Images
whose own guess differs or is missing take it, marked ``inferred``.

Post-game (:func:`apply_tracks`) votes over the whole track; live
(:class:`LiveTracker`) keeps a running vote, so a unit takes what its hex
showed before until clean views say otherwise.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

SAME_HEX_SIM = 0.70
OCCLUDED_SIM = 0.50
OCCLUDED_MIN = 0.03           # share of a crop covered by a plate before it counts as occluded
OCCLUDED_WEIGHT = 0.2
MOVE_SIM = 0.85
MOVE_MAX_HEX = 3.0
MAX_MISSES = 1
MIN_SHARE = 0.5
NOT_UNIT = "__not_a_unit__"
_BIG = 1e6


def hex_distance(a: tuple[int, int], b: tuple[int, int]) -> float:
    """Approximate distance between two board hexes (row, col) in hex widths."""
    (r1, c1), (r2, c2) = a, b
    x1, x2 = c1 + 0.5 * (r1 % 2), c2 + 0.5 * (r2 % 2)
    return float(np.hypot(x1 - x2, (r1 - r2) * 0.866))


def occluded(u: dict[str, Any]) -> bool:
    return float(u.get("occluded") or 0.0) >= OCCLUDED_MIN


def _items(u: dict[str, Any]) -> set[str]:
    return {it["item_id"] for it in u.get("items") or [] if it.get("item_id")}


def link_cost(a: dict[str, Any], d: dict[str, Any], emb: dict[str, np.ndarray]) -> float:
    """Cost of ``d`` being the same unit as ``a`` (``_BIG`` = impossible)."""
    if a.get("star") and d.get("star") and d["star"] < a["star"]:
        return _BIG
    sim = float(emb[a["crop_id"]] @ emb[d["crop_id"]])
    dist = hex_distance((a["row"], a["col"]), (d["row"], d["col"]))
    if dist == 0:
        if sim >= SAME_HEX_SIM:
            return 1 - sim
        if (occluded(a) or occluded(d)) and sim >= OCCLUDED_SIM:
            if (a.get("star") and d.get("star") and a["star"] != d["star"]) or not _items(a) <= _items(d):
                return _BIG     # with weak appearance evidence, star and items must agree (items only get added)
            return 1 - sim + 0.1
        return _BIG
    if dist <= MOVE_MAX_HEX and sim >= MOVE_SIM:
        return 1 - sim + 0.1 * dist
    return _BIG


class TrackSet:
    """Open tracks per owner; :meth:`step` links one view's board units to them."""

    def __init__(self) -> None:
        self.active: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.n = 0

    def step(self, owner: str, dets: list[dict[str, Any]], emb: dict[str, np.ndarray]) -> list[str]:
        """Track id for each of ``dets`` (board units with ``crop_id``, ``row``, ``col``, ``star``)."""
        tracks = self.active[owner]
        ids: list[str | None] = [None] * len(dets)
        matched: set[int] = set()
        if tracks and dets:
            C = np.array([[link_cost(t["last"], d, emb) for d in dets] for t in tracks])
            for i, j in zip(*linear_sum_assignment(C)):
                if C[i, j] < _BIG / 2:
                    tracks[i]["last"], tracks[i]["misses"] = dets[j], 0
                    ids[j] = tracks[i]["id"]
                    matched.add(i)
        for i, t in enumerate(tracks):
            if i not in matched:
                t["misses"] += 1
        for j, d in enumerate(dets):
            if ids[j] is None:
                self.n += 1
                ids[j] = f"t{self.n:04d}"
                tracks.append({"id": ids[j], "last": d, "misses": 0})
        self.active[owner] = [t for t in tracks if t["misses"] <= MAX_MISSES]
        return ids   # type: ignore[return-value]


def _board_units(v: dict[str, Any], emb: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    if v.get("status") != "ok" or v.get("combat") is not False or not v.get("owner"):
        return []
    return [u for u in v.get("units") or [] if u.get("cell") and u.get("crop_id") in emb]


def build_tracks(views: list[dict[str, Any]], emb: dict[str, np.ndarray], order: list[int]) -> dict[str, str]:
    """``{crop_id: track_id}`` for board units of non-combat views, in time ``order``."""
    by_vi = {v["view_idx"]: v for v in views}
    ts = TrackSet()
    out: dict[str, str] = {}
    for vi in order:
        v = by_vi.get(vi)
        dets = _board_units(v, emb) if v else []
        if dets:
            for d, tid in zip(dets, ts.step(v["owner"], dets, emb)):   # type: ignore[index]
                out[d["crop_id"]] = tid
    return out


def _weight(u: dict[str, Any]) -> float:
    p = u.get("prediction") or {}
    return max(float(p.get("nearest_sim") or 0.0), 0.0) * (OCCLUDED_WEIGHT if occluded(u) else 1.0)


def add_votes(votes: dict[str, float], u: dict[str, Any]) -> None:
    w = _weight(u)
    for name, share in (u.get("prediction") or {}).get("top3") or []:
        votes[name] += w * float(share)


def decide(votes: dict[str, float], min_share: float = MIN_SHARE) -> tuple[str | None, float, list[tuple[str, float]]]:
    total = sum(votes.values())
    if not total:
        return None, 0.0, []
    top = sorted(((k, round(v / total, 3)) for k, v in votes.items()), key=lambda kv: -kv[1])[:3]
    name, share = top[0]
    return (name if share >= min_share else None), share, top


def vote(preds: list[dict[str, Any]], min_share: float = MIN_SHARE) -> tuple[str | None, float, list[tuple[str, float]]]:
    """Combine per-image predictions (``top3`` + ``nearest_sim``) into ``(champion, share, top3)``."""
    votes: dict[str, float] = defaultdict(float)
    for p in preds:
        add_votes(votes, {"prediction": p})
    return decide(votes, min_share)


def _set_track(u: dict[str, Any], tid: str, n: int, champ: str | None, share: float, top: list) -> str | None:
    """Write the track's result onto a unit; returns "inferred"/"overridden" if it changed the champion."""
    u["track_id"], u["track_len"] = tid, n
    u["track"] = {"champion": champ, "share": share, "top3": [[a, b] for a, b in top]}
    if n > 1 and champ is not None and champ != u.get("champion"):
        kind = "overridden" if u.get("champion") else "inferred"
        u["champion_image"], u["champion"], u["champion_source"] = u.get("champion"), champ, "inferred"
        return kind
    return None


def apply_tracks(views: list[dict[str, Any]], emb: dict[str, np.ndarray], order: list[int]) -> dict[str, Any]:
    """Post-game: link tracks, vote over each whole track, write the result onto every unit."""
    tid_of = build_tracks(views, emb, order)
    members: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for v in views:
        for u in v.get("units") or []:
            if u.get("crop_id") in tid_of:
                members[tid_of[u["crop_id"]]].append(u)
    stats = {"tracks": len(members), "multi_view_tracks": 0, "units_in_tracks": 0, "inferred": 0, "overridden": 0,
             "occluded_inferred": 0}
    for tid, us in members.items():
        votes: dict[str, float] = defaultdict(float)
        for u in us:
            add_votes(votes, u)
        champ, share, top = decide(votes)
        stats["multi_view_tracks"] += len(us) > 1
        stats["units_in_tracks"] += len(us)
        for u in us:
            kind = _set_track(u, tid, len(us), champ, share, top)
            if kind:
                stats[kind] += 1
                stats["occluded_inferred"] += occluded(u)
    return stats


class LiveTracker:
    """Live: link each new view to the earlier ones and use the running vote (only the past is known)."""

    def __init__(self) -> None:
        self.ts = TrackSet()
        self.votes: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.seen: dict[str, int] = defaultdict(int)
        self.emb: dict[str, np.ndarray] = {}

    def update(self, owner: str, units: list[dict[str, Any]], emb: dict[str, np.ndarray]) -> int:
        """Units of one non-combat view (with ``crop_id`` and ``prediction``). Returns how many it changed."""
        self.emb.update(emb)
        dets = [u for u in units if u.get("cell") and u.get("crop_id") in self.emb]
        if not dets:
            return 0
        changed = 0
        for u, tid in zip(dets, self.ts.step(owner, dets, self.emb)):
            add_votes(self.votes[tid], u)
            self.seen[tid] += 1
            champ, share, top = decide(self.votes[tid])
            changed += _set_track(u, tid, self.seen[tid], champ, share, top) is not None
        live = {t["last"]["crop_id"] for ts in self.ts.active.values() for t in ts}
        self.emb = {k: v for k, v in self.emb.items() if k in live}   # keep only what open tracks still need
        return changed
