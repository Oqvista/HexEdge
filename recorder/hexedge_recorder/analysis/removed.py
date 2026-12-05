"""Detections you removed: false detections (not a unit), dropped from the session instead of labelled.

Stored per session in ``ground_truth/removed_detections.json``::

    {"views": {"12": [{"idx": 4, "anchor": "bar", "bar": [x, y, w, h], "crop": [x, y, w, h],
                       "foot": [x, y], "crop_id": "..._v0012_u04", "t": "..."}]}}

The units stage drops a detection that matches one of these on every run. It matches by **position**, not by
crop id (ids shift when the detector changes): same anchor, and the bar (or, for a slot-anchored unit, the crop)
within ``MATCH_PX`` px. The other units keep their numbers (``idx`` has a gap where the removed one was), so
crop ids, labels and view checks of the rest stay put.

A removed detection counts as a false detection for the eval of a checked view, and is a hard negative in the
training-set export.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from ..capture.session import atomic_write_json

MATCH_PX = 6.0          # at 1440p
_lock = threading.Lock()


def path(session_dir: Path) -> Path:
    return session_dir / "ground_truth" / "removed_detections.json"


def load(session_dir: Path) -> dict[int, list[dict[str, Any]]]:
    try:
        doc = json.loads(path(session_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {int(k): v for k, v in (doc.get("views") or {}).items() if v}


def _save(session_dir: Path, views: dict[int, list[dict[str, Any]]]) -> None:
    p = path(session_dir)
    p.parent.mkdir(exist_ok=True)
    atomic_write_json(p, {"views": {str(k): v for k, v in sorted(views.items()) if v}})


def matches(removed: list[dict[str, Any]], unit: dict[str, Any], scale: float = 1.0) -> bool:
    """Is ``unit`` (a units.json unit) one of the ``removed`` detections of its view?"""
    tol = MATCH_PX * scale
    anchor = unit.get("anchor") or "bar"
    key = "bar" if anchor == "bar" else "crop"
    box = unit.get(key)
    if not box:
        return False
    for r in removed:
        rb = r.get(key)
        if (r.get("anchor") or "bar") == anchor and rb and abs(rb[0] - box[0]) <= tol and abs(rb[1] - box[1]) <= tol:
            return True
    return False


def add(session_dir: Path, view_idx: int, unit: dict[str, Any]) -> dict[str, Any]:
    rec = {"idx": unit["idx"], "anchor": unit.get("anchor") or "bar", "bar": unit.get("bar") or None,
           "crop": unit.get("crop"), "foot": unit.get("foot"), "crop_id": unit.get("crop_id"),
           "champion": unit.get("champion"), "t": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with _lock:
        views = load(session_dir)
        if not matches(views.get(view_idx, []), unit):
            views.setdefault(view_idx, []).append(rec)
            _save(session_dir, views)
    return rec


def restore(session_dir: Path, crop_ids: set[str]) -> list[str]:
    """Forget removals (by the crop id the detection had); they come back on the next units run."""
    done = []
    with _lock:
        views = load(session_dir)
        for vi, rs in views.items():
            keep = [r for r in rs if r.get("crop_id") not in crop_ids]
            done += [r["crop_id"] for r in rs if r.get("crop_id") in crop_ids]
            views[vi] = keep
        if done:
            _save(session_dir, views)
    return done
