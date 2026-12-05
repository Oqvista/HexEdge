"""Whole-image unit detector: finds and names every unit in a view in one pass (``python -m hexedge_recorder detector``).

The pipeline finds units by their health bars and names each crop separately (DINOv2 k-NN). This model is an
experiment next to it: a Faster R-CNN (torchvision ``fasterrcnn_resnet50_fpn_v2``, COCO weights, about 167 MB,
downloaded once to the torch hub cache) whose classes are the champions. It sees the whole picture, so it can find
units whose bar is hidden or missed, and it does not depend on where the bar sits.

**Split.** Test = every view you checked (``ground_truth/units.json``): complete answers, including the units you
added by hand. Train = every other non-combat view with units, with the labels as they are now; a unit nobody
labelled takes the pipeline's guess (a pseudo label), a unit labelled "not visible" is left out. Removed
detections and units the bar detector missed in unchecked views are background to the model (it can't know).
Consecutive views of a game show the same boards, so test views of a session that also has training views are
not fully independent of training.

**Boxes** are the classifier's crops (150 x 150 px at 1440p, under the health bar), for placed units the crop
derived from the hex you clicked. Training uses random 1024 x 768 crops at full resolution (no resizing), centred
on a unit most of the time; evaluation runs on the whole 2560 x 1440 view.

**Eval.** Predictions above a score threshold, class-agnostic NMS, matched to the true units greedily by box
centre (within 0.3 box widths). The threshold is chosen on a validation share of the *training* views (best F1),
never on the test views. Reported: unit recall and precision, champion accuracy of the matched units, and the
same for the units you placed by hand (the ones the bar detector missed); the pipeline's numbers on the same
views are next to it.
"""

from __future__ import annotations

import json
import logging
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from ..capture.session import valid_session_id
from ..config import AppConfig
from . import checks as CK
from . import removed as R
from .classify import NOT_UNIT, NOT_VISIBLE, LabelStore
from .dataset import UNIT, view_annotations

log = logging.getLogger(__name__)

CROP_W, CROP_H = 1024, 768
MATCH_FRAC = 0.3          # of the box width: centre distance for a prediction to count as that unit
NMS_IOU = 0.5


def model_dir(cfg: AppConfig) -> Path:
    return cfg.data_dir / "models" / "detector"


@dataclass
class Sample:
    path: Path
    session: str
    view_idx: int
    boxes: list[list[float]] = field(default_factory=list)     # x0, y0, x1, y1
    names: list[str] = field(default_factory=list)            # champion per box (training targets)
    truth: list[dict[str, Any]] = field(default_factory=list)  # every true unit (test): box, champion, source, ...
    checked: bool = False


def _read(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def collect(cfg: AppConfig) -> tuple[list[Sample], list[Sample]]:
    """``(train, test)``: test = the checked views, train = all other non-combat views with units."""
    labels = LabelStore(cfg).all()
    train, test = [], []
    for d in sorted(cfg.sessions_dir.iterdir()) if cfg.sessions_dir.exists() else []:
        if not d.is_dir() or not valid_session_id(d.name):
            continue
        doc = _read(d / "views" / "units.json")
        if doc is None:
            continue
        gt = (_read(d / "ground_truth" / "units.json") or {}).get("views") or {}
        hud = {e["view_idx"]: e for e in (_read(d / "views" / "hud.json") or {}).get("views") or []}
        for v in doc["views"]:
            vi = v["view_idx"]
            check = gt.get(str(vi))
            src = d / "views" / f"view_{vi:04d}.png"
            if v.get("combat") is not False or not src.exists():
                continue
            anns, _ = view_annotations(v, check, labels, (hud.get(vi) or {}).get("stage"))
            s = Sample(src, d.name, vi, checked=CK.has(check, "pos"))   # complete: positions checked
            for a in anns:
                if a["kind"] != UNIT:
                    continue
                x, y, w, h = a["bbox"]
                box = [float(x), float(y), float(x + w), float(y + h)]
                lab = labels.get(a.get("crop_id") or "") or {}
                s.truth.append({"box": box, "champion": a.get("champion"), "source": a["source"],
                                "predicted": a.get("predicted"), "crop_id": a.get("crop_id"),
                                "star": a.get("star"), "pos": a.get("pos"),
                                "not_visible": lab.get("label") == NOT_VISIBLE})
                name = a.get("champion") or (a.get("predicted") if not a.get("labelled") else None)
                if name and name not in (NOT_UNIT, NOT_VISIBLE):
                    s.boxes.append(box)
                    s.names.append(name)
            (test if s.checked else train).append(s)
    return train, test


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------

def build_model(num_classes: int, pretrained: bool = True) -> Any:
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    m = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1 if pretrained else None,
                                   min_size=CROP_H, max_size=CROP_W, box_detections_per_img=100,
                                   box_score_thresh=0.05)
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, num_classes + 1)
    return m


def _native(model: Any, h: int, w: int) -> None:
    """No resizing inside the model: the picture goes in at its own size."""
    model.transform.min_size = (h,)
    model.transform.max_size = max(h, w)


def load(cfg: AppConfig, path: Path | None = None, device: str = "cuda") -> tuple[Any, list[str], dict[str, Any]]:
    import torch

    ck = torch.load(path or model_dir(cfg) / "frcnn_r50.pt", map_location="cpu", weights_only=False)
    m = build_model(len(ck["classes"]), pretrained=False)
    m.load_state_dict(ck["model"])
    return m.to(device).eval(), ck["classes"], ck.get("meta") or {}


class _CropSet:
    """Random training crops (map-style; the index is ignored, every call draws a new crop)."""

    def __init__(self, samples: list[Sample], cls: dict[str, int], length: int, unit_share: float = 0.85):
        self.samples, self.cls, self.length, self.unit_share = samples, cls, length, unit_share
        self.with_units = [s for s in samples if s.boxes]

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, _i: int) -> tuple[Any, dict[str, Any]]:
        import torch

        s = random.choice(self.with_units if self.with_units and random.random() < self.unit_share else self.samples)
        img = cv2.imread(str(s.path))
        H, W = img.shape[:2]
        if s.boxes and random.random() < self.unit_share:
            b = random.choice(s.boxes)
            cx = (b[0] + b[2]) / 2 + random.uniform(-0.4, 0.4) * CROP_W
            cy = (b[1] + b[3]) / 2 + random.uniform(-0.4, 0.4) * CROP_H
        else:
            cx, cy = random.uniform(0, W), random.uniform(0, H)
        x0 = int(min(max(0, cx - CROP_W / 2), W - CROP_W))
        y0 = int(min(max(0, cy - CROP_H / 2), H - CROP_H))
        crop = img[y0:y0 + CROP_H, x0:x0 + CROP_W]
        boxes, labels = [], []
        for b, n in zip(s.boxes, s.names):
            c = [max(b[0] - x0, 0), max(b[1] - y0, 0), min(b[2] - x0, CROP_W), min(b[3] - y0, CROP_H)]
            if c[2] - c[0] < 8 or c[3] - c[1] < 8:
                continue
            if (c[2] - c[0]) * (c[3] - c[1]) < 0.5 * (b[2] - b[0]) * (b[3] - b[1]):
                continue            # mostly outside: dropped (it still is background, a small cost)
            if n in self.cls:
                boxes.append(c)
                labels.append(self.cls[n])
        # light photometric jitter (no flips: champions aren't symmetric and the board isn't either)
        crop = crop.astype(np.float32) * random.uniform(0.85, 1.15) + random.uniform(-12, 12)
        t = torch.from_numpy(np.ascontiguousarray(np.clip(crop, 0, 255)[:, :, ::-1] / 255.0)).permute(2, 0, 1).float()
        return t, {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                   "labels": torch.tensor(labels, dtype=torch.int64)}


def _collate(batch: list[Any]) -> tuple[list[Any], list[Any]]:
    return [b[0] for b in batch], [b[1] for b in batch]


# ---------------------------------------------------------------------------
# prediction + scoring
# ---------------------------------------------------------------------------

def predict(model: Any, classes: list[str], path: Path, device: str = "cuda") -> list[dict[str, Any]]:
    """Units in one view: ``[{box, champion, score}]``, one per place (class-agnostic NMS)."""
    import torch
    from torchvision.ops import nms

    img = cv2.imread(str(path))
    _native(model, *img.shape[:2])
    t = torch.from_numpy(np.ascontiguousarray(img[:, :, ::-1] / 255.0)).permute(2, 0, 1).float().to(device)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
        out = model([t])[0]
    boxes, scores, labels = out["boxes"].float(), out["scores"].float(), out["labels"]
    keep = nms(boxes, scores, NMS_IOU)
    return [{"box": [round(float(v), 1) for v in boxes[k]], "champion": classes[int(labels[k]) - 1],
             "score": round(float(scores[k]), 4)} for k in keep.tolist()]


def match(truth: list[dict[str, Any]], preds: list[dict[str, Any]], thr: float) -> list[tuple[int, int | None]]:
    """Greedy by score: each prediction above ``thr`` takes the nearest free true unit within MATCH_FRAC box
    widths. Returns ``(truth index, prediction index or None)`` for every true unit, then ``(-1, p)`` for the
    unmatched predictions (false detections)."""
    taken: dict[int, int] = {}
    extra = []
    for pi, p in sorted(enumerate(preds), key=lambda kv: -kv[1]["score"]):
        if p["score"] < thr:
            continue
        px, py = (p["box"][0] + p["box"][2]) / 2, (p["box"][1] + p["box"][3]) / 2
        best, bd = None, None
        for ti, t in enumerate(truth):
            if ti in taken:
                continue
            b = t["box"]
            d = math.hypot((b[0] + b[2]) / 2 - px, (b[1] + b[3]) / 2 - py)
            if d <= MATCH_FRAC * (b[2] - b[0]) and (bd is None or d < bd):
                best, bd = ti, d
        if best is None:
            extra.append(pi)
        else:
            taken[best] = pi
    return [(ti, taken.get(ti)) for ti in range(len(truth))] + [(-1, pi) for pi in extra]


def score(samples: list[Sample], preds: list[list[dict[str, Any]]], thr: float) -> dict[str, Any]:
    n_true = n_found = n_false = 0
    ch_n = ch_ok = 0
    placed = {"total": 0, "found": 0, "champion_right": 0, "champion_known": 0}
    for s, ps in zip(samples, preds):
        for ti, pi in match(s.truth, ps, thr):
            if ti < 0:
                n_false += 1
                continue
            t = s.truth[ti]
            n_true += 1
            hit = pi is not None
            n_found += hit
            if t["source"] == "placed":
                placed["total"] += 1
                placed["found"] += hit
            if t.get("champion") and not t.get("not_visible"):
                if t["source"] == "placed":
                    placed["champion_known"] += 1
                if hit:
                    ch_n += 1
                    ok = ps[pi]["champion"] == t["champion"]
                    ch_ok += ok
                    if t["source"] == "placed":
                        placed["champion_right"] += ok
    rec = n_found / max(1, n_true)
    prec = n_found / max(1, n_found + n_false)
    return {"threshold": thr, "units": n_true, "found": n_found, "false": n_false,
            "recall": round(rec, 4), "precision": round(prec, 4),
            "f1": round(2 * rec * prec / max(1e-9, rec + prec), 4),
            "champion_accuracy_found": round(ch_ok / max(1, ch_n), 4), "champion_checked": ch_n,
            "found_and_right": ch_ok, "placed": placed}


def pipeline_score(samples: list[Sample]) -> dict[str, Any]:
    """The bar detector + crop classifier on the same views: it found every unit except the placed ones."""
    n = found = ch_n = ch_ok = 0
    for s in samples:
        for t in s.truth:
            n += 1
            if t["source"] != "detected":
                continue
            found += 1
            if t.get("champion") and not t.get("not_visible"):
                ch_n += 1
                ch_ok += t.get("predicted") == t["champion"]
    return {"units": n, "found": found, "recall": round(found / max(1, n), 4),
            "champion_accuracy_found": round(ch_ok / max(1, ch_n), 4), "champion_checked": ch_n,
            "found_and_right": ch_ok,
            "note": "false detections you removed are not counted here; precision is not comparable"}


# ---------------------------------------------------------------------------
# train / evaluate
# ---------------------------------------------------------------------------

def train(cfg: AppConfig, *, iters: int = 4000, batch: int = 4, lr: float = 0.01, val_share: float = 0.06,
          workers: int = 4, seed: int = 0, progress: Callable[[str], None] = print) -> dict[str, Any]:
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    tr_all, test = collect(cfg)
    rng = random.Random(seed)
    val = [s for s in tr_all if rng.random() < val_share]
    tr = [s for s in tr_all if s not in val]
    counts: dict[str, int] = {}
    for s in tr:
        for n in s.names:
            counts[n] = counts.get(n, 0) + 1
    classes = sorted(counts)
    cls = {n: i + 1 for i, n in enumerate(classes)}
    progress(f"train {len(tr)} views / {sum(len(s.boxes) for s in tr)} units, val {len(val)} views, "
             f"test {len(test)} views / {sum(len(s.truth) for s in test)} units, {len(classes)} classes")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(len(classes)).to(dev)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=1e-4)
    warm = min(300, iters // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: (i + 1) / warm if i < warm else 0.5 * (1 + math.cos(math.pi * (i - warm) / max(1, iters - warm))))
    dl = torch.utils.data.DataLoader(_CropSet(tr, cls, iters * batch), batch_size=batch, num_workers=workers,
                                     collate_fn=_collate, persistent_workers=workers > 0)
    out = model_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    run_loss = None
    for it, (imgs, tgts) in enumerate(dl):
        imgs = [i.to(dev, non_blocking=True) for i in imgs]
        tgts = [{k: v.to(dev) for k, v in t.items()} for t in tgts]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            losses = model(imgs, tgts)
        loss = sum(losses.values())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 10.0)
        opt.step()
        sched.step()
        run_loss = float(loss) if run_loss is None else 0.98 * run_loss + 0.02 * float(loss)
        if (it + 1) % 50 == 0 or it == 0:
            el = time.perf_counter() - t0
            progress(f"iter {it + 1}/{iters} loss {run_loss:.3f} "
                     + " ".join(f"{k.replace('loss_', '')} {float(v):.3f}" for k, v in losses.items())
                     + f" lr {sched.get_last_lr()[0]:.4f} {el / 60:.1f} min, eta {el / (it + 1) * (iters - it - 1) / 60:.0f} min")
    meta = {"trained": time.strftime("%Y-%m-%dT%H:%M:%S"), "iters": iters, "batch": batch, "lr": lr,
            "train_views": len(tr), "train_units": sum(len(s.boxes) for s in tr), "class_counts": counts,
            "val_views": [f"{s.session}/{s.view_idx}" for s in val],
            "test_views": [f"{s.session}/{s.view_idx}" for s in test],
            "minutes": round((time.perf_counter() - t0) / 60, 1)}
    path = out / "frcnn_r50.pt"
    torch.save({"model": model.state_dict(), "classes": classes, "meta": meta}, path)
    progress(f"saved {path}")
    return meta


def evaluate(cfg: AppConfig, path: Path | None = None, progress: Callable[[str], None] = print,
             write_preds: bool = True) -> dict[str, Any]:
    model, classes, meta = load(cfg, path)
    tr_all, test = collect(cfg)
    val_ids = set(meta.get("val_views") or [])
    val = [s for s in tr_all if f"{s.session}/{s.view_idx}" in val_ids]
    t0 = time.perf_counter()
    pv = [predict(model, classes, s.path) for s in val]
    pt = [predict(model, classes, s.path) for s in test]
    ms = (time.perf_counter() - t0) / max(1, len(pv) + len(pt)) * 1000
    sweep = [round(x, 2) for x in np.arange(0.2, 0.96, 0.05)]
    vals = [score(val, pv, t) for t in sweep]
    best = max(vals, key=lambda r: (r["f1"], r["threshold"]))
    tests = [score(test, pt, t) for t in sweep]
    at = next(r for r in tests if r["threshold"] == best["threshold"])
    unseen = sorted({t["champion"] for s in test for t in s.truth if t.get("champion")} - set(classes))
    placed_detail = []
    for s, ps in zip(test, pt):
        for ti, pi in match(s.truth, ps, best["threshold"]):
            if ti >= 0 and s.truth[ti]["source"] == "placed":
                t = s.truth[ti]
                placed_detail.append({"view": f"{s.session}/{s.view_idx}", "pos": t["pos"], "champion": t["champion"],
                                      "found": pi is not None,
                                      "predicted": ps[pi]["champion"] if pi is not None else None,
                                      "score": ps[pi]["score"] if pi is not None else None})
    report = {"model": meta, "classes": len(classes), "ms_per_view": round(ms),
              "threshold": best["threshold"], "val_at_threshold": best, "test": at,
              "pipeline_test": pipeline_score(test), "test_sweep": tests,
              "test_champions_not_in_training": unseen, "placed_units": placed_detail}
    out = model_dir(cfg) / f"eval_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    if write_preds:
        (model_dir(cfg) / "test_predictions.json").write_text(json.dumps(
            {f"{s.session}/{s.view_idx}": ps for s, ps in zip(test, pt)}, ensure_ascii=False), encoding="utf-8")
    progress(f"report: {out}")
    return report
