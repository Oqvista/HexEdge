"""Training set for whole-image models: the saved views with every unit and item as a box in image pixels.

``python -m hexedge_recorder dataset`` (or the Label page's *Export training set*) writes
``data/datasets/<timestamp>/``:

* ``images/<session>_v<NNNN>.png``: the view pictures (hard links to ``views/view_NNNN.png`` where the file
  system allows, so they take no extra space; copies otherwise).
* ``annotations.json``: COCO format (``images``, ``annotations``, ``categories``) plus HexEdge fields. Category
  = the champion when the unit is labelled, else ``unit`` (a unit nobody named yet); items are ``item``. Each
  unit annotation also has its foot point, health bar, star, board position, item names and ``source``
  (``detected`` or ``placed``: a unit you put on its hex by hand on the view check).
* ``yolo/``: the same boxes as YOLO text files, two label sets: ``units/`` (classes ``unit``, ``item``: where
  things are) and ``champions/`` (every champion, ``unit`` and ``item``).

Which annotations are complete matters for training a detector: only **checked views** (``checked: true``)
have every unit marked, including the ones the detector missed (placed by hand or at least counted:
``missed_unplaced``). In unchecked views the boxes are the detector's own output, so a detector trained on them
also learns its misses. Detections you removed (or labelled "not a unit") are left out of the annotations and
listed per image as ``negatives`` (hard negatives).

A unit box is the classifier's crop (150 x 150 px at 1440p, from just below the health bar down past the
foot point), the same for detected and hand-placed units.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any

from ..capture.session import valid_session_id
from ..config import AppConfig
from . import checks as CK
from . import removed as R
from .classify import NOT_UNIT, NOT_VISIBLE, LabelStore

log = logging.getLogger(__name__)

UNIT, ITEM = "unit", "item"


def _read(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _place(src: Path, dst: Path, link: bool) -> str:
    if link:
        try:
            os.link(src, dst)
            return "link"
        except OSError:
            pass
    shutil.copy2(src, dst)
    return "copy"


def view_annotations(units_view: dict[str, Any], check: dict[str, Any] | None, labels: dict[str, dict[str, Any]],
                     stage: str | None) -> tuple[list[dict[str, Any]], list[list[int]]]:
    """``(annotations without ids, negatives)`` of one view: its detected units (with your corrections) and the
    units you placed by hand, each followed by its items."""
    chk = (check or {}).get("units") or {}
    out: list[dict[str, Any]] = []
    neg: list[list[int]] = []
    for u in units_view.get("units") or []:
        c = chk.get(str(u["idx"])) or {}
        lab = labels.get(u.get("crop_id") or "") or {}
        if c.get("not_unit") or lab.get("label") == NOT_UNIT:
            neg.append(u["crop"])
            continue
        champ = lab.get("label") if lab.get("label") not in (None, NOT_VISIBLE) else None
        found = [it.get("name") or "?" for it in u.get("items") or []]
        names = list(c["true_items"]) if c.get("true_items") else found
        pos = c.get("true_pos") or (f"bench_{u['bench_slot']}" if u.get("zone") == "bench" and u.get("bench_slot")
                                    else u.get("cell"))
        out.append({"kind": UNIT, "bbox": u["crop"], "champion": champ, "labelled": bool(lab),
                    "predicted": u.get("champion"), "star": lab.get("star") or u.get("star"), "pos": pos,
                    "foot": u.get("foot"), "bar": u.get("bar"), "items": [n for n in names if n not in ("no item", "?")],
                    "source": "detected", "crop_id": u.get("crop_id"), "covered": u.get("covered"), "stage": stage})
        boxes = [it.get("box") for it in u.get("items") or []]
        for k, name in enumerate(names[:3]):
            if name in ("no item",) or k >= len(boxes) or not boxes[k]:
                continue                       # a corrected slot the detector didn't box: no reliable box
            out.append({"kind": ITEM, "bbox": boxes[k], "item": None if name == "?" else name, "slot": k + 1,
                        "unit_crop_id": u.get("crop_id")})
    for a in (check or {}).get("added") or []:
        out.append({"kind": UNIT, "bbox": a["box"], "champion": a.get("champion"), "labelled": bool(a.get("champion")),
                    "predicted": None, "star": a.get("star"), "pos": a["pos"], "foot": a.get("foot"), "bar": None,
                    "items": [i["name"] for i in a.get("items") or []], "source": "placed",
                    "crop_id": a.get("crop_id"), "covered": None, "stage": stage})
        for k, it in enumerate(a.get("items") or []):
            out.append({"kind": ITEM, "bbox": it["box"], "item": it["name"], "slot": k + 1, "unit_crop_id": a.get("crop_id")})
    return out, neg


def export_dataset(cfg: AppConfig, out_dir: Path | None = None, *, checked_only: bool = False,
                   include_combat: bool = False, link: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    out = out_dir or cfg.data_dir / "datasets" / time.strftime("%Y%m%d-%H%M%S")
    (out / "images").mkdir(parents=True, exist_ok=True)
    labels = LabelStore(cfg).all()
    images, anns, records = [], [], []
    placed = {"link": 0, "copy": 0}
    sessions = []
    for d in sorted(cfg.sessions_dir.iterdir()) if cfg.sessions_dir.exists() else []:
        if not d.is_dir() or not valid_session_id(d.name):
            continue
        doc = _read(d / "views" / "units.json")
        if doc is None:
            continue
        gt = (_read(d / "ground_truth" / "units.json") or {}).get("views") or {}
        hud = {e["view_idx"]: e for e in (_read(d / "views" / "hud.json") or {}).get("views") or []}
        gone = R.load(d)
        n_before = len(images)
        for v in doc["views"]:
            vi = v["view_idx"]
            check = gt.get(str(vi))
            if (v.get("combat") is not False and not include_combat) or (checked_only and not CK.has(check, "pos")):
                continue
            src = d / "views" / f"view_{vi:04d}.png"
            if not src.exists():
                continue
            stage = (hud.get(vi) or {}).get("stage")
            a, neg = view_annotations(v, check, labels, stage)
            complete = CK.has(check, "pos")      # every unit accounted for only if you checked positions
            neg = neg + [r["crop"] for r in gone.get(vi, []) if r.get("crop")]   # detections you removed
            name = f"{d.name}_v{vi:04d}.png"
            dst = out / "images" / name
            if not dst.exists():
                placed[_place(src, dst, link)] += 1
            res = (_read(d / "manifest.json") or {}).get("resolution") or [2560, 1440]
            n_placed = len((check or {}).get("added") or [])
            images.append({"id": len(images) + 1, "file_name": f"images/{name}", "width": res[0], "height": res[1],
                           "session": d.name, "view_idx": vi, "owner": v.get("owner"),
                           "scouted": v.get("owner") not in (None, "self"), "stage": stage,
                           "combat": bool(v.get("combat")), "checked": complete,
                           "check_aspects": list(CK.aspects_of(check)),
                           "missed_unplaced": max(0, int((check or {}).get("missed", 0)) - n_placed) if complete else None,
                           "negatives": neg})
            records.append((images[-1], a))
        if len(images) > n_before:
            sessions.append({"id": d.name, "images": len(images) - n_before})
    champs = sorted({x["champion"] for _, a in records for x in a if x["kind"] == UNIT and x.get("champion")})
    cats = [UNIT, ITEM] + champs
    cat_id = {n: i + 1 for i, n in enumerate(cats)}
    for img, a in records:
        for x in a:
            cat = x["champion"] if x["kind"] == UNIT and x.get("champion") else x["kind"]
            bx, by, bw, bh = x["bbox"]
            anns.append({"id": len(anns) + 1, "image_id": img["id"], "category_id": cat_id[cat], "bbox": [bx, by, bw, bh],
                         "area": bw * bh, "iscrowd": 0, **x})
    coco = {"info": {"description": "HexEdge views with unit and item boxes", "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                     "checked_only": checked_only, "include_combat": include_combat, "sessions": sessions},
            "images": images, "annotations": anns,
            "categories": [{"id": cat_id[n], "name": n, "supercategory": n if n in (UNIT, ITEM) else UNIT} for n in cats]}
    (out / "annotations.json").write_text(json.dumps(coco, ensure_ascii=False), encoding="utf-8")
    yolo_linked = _write_yolo(out, images, anns, cats)
    summary = {"dir": str(out), "images": len(images), "checked_images": sum(i["checked"] for i in images),
               "units": sum(a["kind"] == UNIT for a in anns),
               "units_labelled": sum(a["kind"] == UNIT and bool(a.get("champion")) for a in anns),
               "units_placed": sum(a.get("source") == "placed" for a in anns),
               "items": sum(a["kind"] == ITEM for a in anns), "champions": len(champs),
               "negatives": sum(len(i["negatives"]) for i in images), "sessions": len(sessions),
               "images_linked": placed["link"], "images_copied": placed["copy"], "yolo_images_linked": yolo_linked,
               "duration_s": round(time.perf_counter() - t0, 1)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    log.info("dataset exported: %s", summary)
    return summary


def _write_yolo(out: Path, images: list[dict[str, Any]], anns: list[dict[str, Any]], cats: list[str]) -> bool:
    """YOLO layout per label set: ``images/`` (hard links, free) next to ``labels/``. Returns False if the file
    system can't hard-link (then ``data.yaml`` points at the shared ``images/``; configure the label directory)."""
    by_img: dict[int, list[dict[str, Any]]] = {}
    for a in anns:
        by_img.setdefault(a["image_id"], []).append(a)
    linked = True
    for name, classes in {"units": [UNIT, ITEM], "champions": cats}.items():
        root = out / "yolo" / name
        (root / "labels").mkdir(parents=True, exist_ok=True)
        (root / "images").mkdir(exist_ok=True)
        (root / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")
        idx = {c: i for i, c in enumerate(classes)}
        for img in images:
            dst = root / "images" / Path(img["file_name"]).name
            if linked and not dst.exists():
                try:
                    os.link(out / img["file_name"], dst)
                except OSError:
                    linked = False
            lines = []
            for a in by_img.get(img["id"], []):
                cls = a["kind"] if name == "units" else (a["champion"] if a["kind"] == UNIT and a.get("champion") else a["kind"])
                x, y, w, h = a["bbox"]
                W, H = img["width"], img["height"]
                lines.append(f"{idx[cls]} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
            (root / "labels" / (Path(img["file_name"]).stem + ".txt")).write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        names = "".join(f"  {i}: {json.dumps(c, ensure_ascii=False)}\n" for i, c in enumerate(classes))
        (root / "data.yaml").write_text(f"path: {(root if linked else out).as_posix()}\ntrain: images\nval: images\n"
                                        f"names:\n{names}", encoding="utf-8")
    return linked
