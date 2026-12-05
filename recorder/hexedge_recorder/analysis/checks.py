"""View checks by aspect: you choose what you check in a view (positions, champions, stars, items), one at a time
or all together. A check record in ``ground_truth/units.json`` lists the aspects it covers::

    {"aspects": ["pos"], "missed": 1, "units": {"3": {"cell_ok": true, "true_pos": "cell_9", ...}}, "added": [...]}

A record without ``aspects`` (saved before 2026-11-29) covers all four. Saving a check for some aspects keeps
what an earlier check of the same view said about the others (:func:`merge`). Champions themselves live in the
label store (each unit's crop label), so the "champion" aspect only says the view's labels were checked.

What each aspect makes complete:

* ``pos``: every unit of the board owner is accounted for: detections confirmed or moved (``true_pos``), false
  detections removed, missed units placed (``added``, with their position) or counted (``missed``). This is the
  ground truth for detection recall and for which hexes / bench slots are occupied.
* ``champion``: every unit has a champion label.
* ``star``: ``true_star`` per unit.
* ``items``: ``items_ok`` / ``true_items`` per unit.
"""

from __future__ import annotations

from typing import Any

ASPECTS = ("pos", "champion", "star", "items")

#: the per-unit fields each aspect owns (``not_unit`` and ``crop_id`` belong to every check)
FIELDS = {"pos": ("cell_ok", "true_pos"), "champion": (), "star": ("star_ok", "true_star"),
          "items": ("items_ok", "true_items", "item_points")}


def aspects_of(check: dict[str, Any] | None) -> tuple[str, ...]:
    """The aspects a check record covers (none for no record; all four for a record from before aspects)."""
    if not check:
        return ()
    a = check.get("aspects")
    return tuple(x for x in ASPECTS if x in a) if isinstance(a, list) else ASPECTS


def has(check: dict[str, Any] | None, aspect: str) -> bool:
    return aspect in aspects_of(check)


def clean_aspects(value: Any) -> tuple[str, ...]:
    """Validate the aspects of a save (``None`` = all four)."""
    if value is None:
        return ASPECTS
    if not isinstance(value, list) or not value or any(a not in ASPECTS for a in value):
        raise ValueError(f"aspects: a non-empty list of {', '.join(ASPECTS)}")
    return tuple(a for a in ASPECTS if a in value)


def merge(old: dict[str, Any] | None, new: dict[str, Any], aspects: tuple[str, ...]) -> dict[str, Any]:
    """``new`` (a check of ``aspects``) on top of ``old``: per unit, the fields of the other aspects stay as the
    earlier check left them; ``missed`` and ``added`` follow the newer check only if it covers positions."""
    old = old or {}
    prev = aspects_of(old)
    mine = {f for a in aspects for f in FIELDS[a]}
    units: dict[str, dict[str, Any]] = {}
    for k in set(old.get("units") or {}) | set(new.get("units") or {}):
        o = {f: v for f, v in ((old.get("units") or {}).get(k) or {}).items() if f not in mine}
        units[k] = o | ((new.get("units") or {}).get(k) or {})
    out = dict(new)
    out["units"] = units
    out["aspects"] = [a for a in ASPECTS if a in aspects or a in prev]
    if "pos" not in aspects and old:
        out["missed"] = max(int(old.get("missed", 0)), len(new.get("added") or []))
    return out
