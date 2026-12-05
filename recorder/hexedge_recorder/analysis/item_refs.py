"""Your own item references: custom items (not in Data Dragon yet) and item images taken from your footage.

Data Dragon only has the live set (16.23.1 = Set 18 on 2026-11-28); new PBE items
(Set 19) aren't there. So:

* A **custom item** is a name you define while correcting item slots on the
  Check views tab. Its id is ``custom:<slug>`` until you link it to a Data
  Dragon item (``mapped_to``). That happens automatically when a Data Dragon
  refresh brings an item of the same name (:func:`ItemRefs.auto_map`), or by
  hand. After linking, its images count for the official item and the export
  uses the official id.
* Every corrected slot is saved as an **example**: the 32 px slot image with
  its item id. Examples are matched alongside the Data Dragon icons, so the
  recogniser also learns how known items look in game.

Stored in ``data/labels/items.json`` plus ``data/labels/item_examples/*.png``.
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..config import AppConfig

NO_ITEM = "no item"
_SLUG = re.compile(r"[^a-z0-9]+")


def slug(name: str) -> str:
    return _SLUG.sub("-", name.strip().lower()).strip("-")[:48] or "item"


class ItemRefs:
    def __init__(self, cfg: AppConfig):
        self.dir = cfg.data_dir / "labels"
        self.examples_dir = self.dir / "item_examples"
        self.examples_dir.mkdir(parents=True, exist_ok=True)
        self.file = self.dir / "items.json"
        self._lock = threading.Lock()

    # -- storage ------------------------------------------------------------------
    def _load(self) -> dict[str, Any]:
        try:
            return json.loads(self.file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"custom": {}, "examples": []}

    def _save(self, doc: dict[str, Any]) -> None:
        tmp = self.file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.file)

    def custom(self) -> dict[str, dict[str, Any]]:
        return self._load()["custom"]

    def examples(self) -> list[dict[str, Any]]:
        return self._load()["examples"]

    # -- custom items -------------------------------------------------------------
    def resolve(self, name: str, ddragon: dict[str, str]) -> tuple[str, str]:
        """``(id, name)`` for a name typed by you: a Data Dragon item, an existing custom item, or a new one.

        ``ddragon`` maps lower-case name -> id.
        """
        key = name.strip().lower()
        if key in ddragon:
            return ddragon[key], name.strip()
        with self._lock:
            doc = self._load()
            for cid, c in doc["custom"].items():
                if c["name"].lower() == key:
                    return (c["mapped_to"] or cid), c["name"]
            cid = f"custom:{slug(name)}"
            n = 2
            while cid in doc["custom"]:
                cid, n = f"custom:{slug(name)}-{n}", n + 1
            doc["custom"][cid] = {"name": name.strip(), "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "mapped_to": None}
            self._save(doc)
            return cid, name.strip()

    def map_to(self, cid: str, ddragon_id: str | None) -> dict[str, Any]:
        """Link a custom item to a Data Dragon item (or unlink with None)."""
        with self._lock:
            doc = self._load()
            if cid not in doc["custom"]:
                raise KeyError(cid)
            doc["custom"][cid]["mapped_to"] = ddragon_id
            self._save(doc)
            return doc["custom"][cid]

    def auto_map(self, index: dict[str, Any] | None) -> list[tuple[str, str]]:
        """Link every unlinked custom item whose name now exists in Data Dragon. Returns ``[(custom id, ddragon id)]``."""
        by_name = {str(e["name"]).lower(): e["id"] for e in (index or {}).get("items") or [] if e.get("name")}
        done = []
        with self._lock:
            doc = self._load()
            for cid, c in doc["custom"].items():
                if not c.get("mapped_to") and c["name"].lower() in by_name:
                    c["mapped_to"] = by_name[c["name"].lower()]
                    done.append((cid, c["mapped_to"]))
            if done:
                self._save(doc)
        return done

    # -- examples -----------------------------------------------------------------
    def add_example(self, item_id: str, name: str, slot_img: np.ndarray, source: str) -> dict[str, Any] | None:
        """Save one slot image as an example of ``item_id`` (replaces an earlier example from the same slot)."""
        if slot_img is None or slot_img.size == 0:
            return None
        with self._lock:
            doc = self._load()
            old = [e for e in doc["examples"] if e["source"] == source]
            for e in old:
                (self.dir / e["file"]).unlink(missing_ok=True)
            doc["examples"] = [e for e in doc["examples"] if e["source"] != source]
            f = f"item_examples/{uuid.uuid4().hex[:12]}.png"
            cv2.imwrite(str(self.dir / f), slot_img)
            ex = {"id": item_id, "name": name, "file": f, "source": source, "t": time.strftime("%Y-%m-%dT%H:%M:%S")}
            doc["examples"].append(ex)
            self._save(doc)
            return ex

    def remove_example(self, source: str) -> None:
        with self._lock:
            doc = self._load()
            for e in doc["examples"]:
                if e["source"] == source:
                    (self.dir / e["file"]).unlink(missing_ok=True)
            doc["examples"] = [e for e in doc["examples"] if e["source"] != source]
            self._save(doc)

    def references(self, index: dict[str, Any] | None, metatft: dict[str, Any] | None = None
                   ) -> list[tuple[str, str, np.ndarray]]:
        """``(id, name, slot image)`` of every example, with linked custom items shown under the official item
        (a Data Dragon item, or a MetaTFT one: ``metatft`` is the MetaTFT index)."""
        doc = self._load()
        dd = {e["id"]: e["name"] for e in (index or {}).get("items") or []}
        dd.update({e["item_id"]: e["name"] for e in (metatft or {}).get("items") or []})
        out = []
        for e in doc["examples"]:
            item_id, name = e["id"], e["name"]
            c = doc["custom"].get(item_id)
            if c is not None:
                name = c["name"]
                if c.get("mapped_to"):
                    item_id, name = c["mapped_to"], dd.get(c["mapped_to"], name)
            img = cv2.imread(str(self.dir / e["file"]))
            if img is not None:
                out.append((item_id, name, img))
        return out
