"""``python -m hexedge_recorder multiframe-eval``: does using a view's other frames recognise champions better?

For every labelled unit crop in a planning view: align the view's other settled frames
(:mod:`.multiframe`) and build the variants below, embed them, and classify each by
k-NN over the labels of the **other** sessions (the same unit sits in many views of one
session, so same-session labels would flatter every variant).

Variants: ``main`` (the view's crop: what the units stage used), ``median``, ``clean``
(least animated frame), ``repaired``, ``mean_frames`` (mean embedding over all aligned
frames), ``main+median`` (mean of those two embeddings), ``switch`` (main, or median
when the view's crop is at least 3 % animated).

Measured with the configured embedder and with base DINOv2: the fine-tuned model was
trained on exactly the ``main`` crops of these labels, which favours ``main``.
"""

from __future__ import annotations

import json
import logging
import time
from types import SimpleNamespace
from typing import Any, Callable

import cv2
import numpy as np

from ..config import AppConfig
from . import calibrate as cal
from . import multiframe as MF
from . import units as U
from .classify import NOT_UNIT, NOT_VISIBLE, Dinov2Embedder, LabelStore, get_embedder
from .finetune import knn_scores
from .segment import load_views
from .video import VideoReader

log = logging.getLogger(__name__)
SWITCH_AT = 0.03
VARIANTS = ("main", "median", "clean", "repaired", "mean_frames", "main+median", "switch")


def _norm(e: np.ndarray) -> np.ndarray:
    return e / np.maximum(np.linalg.norm(e, axis=-1, keepdims=True), 1e-6)


def collect(cfg: AppConfig, sid: str, labels: dict[str, dict[str, Any]],
            progress: Callable[[str], None] = print) -> list[dict[str, Any]]:
    """Labelled units of a session's planning views, with their multi-frame crops."""
    d = cfg.sessions_dir / sid
    prof = cal.active_profile(cfg)
    params = U.UnitParams.from_profile(prof)
    views = {v["view_idx"]: v for v in (load_views(d) or {}).get("views") or []}
    ud = json.loads((d / "views" / "units.json").read_text(encoding="utf-8"))
    fps = int(json.loads((d / "manifest.json").read_text(encoding="utf-8")).get("fps") or 15)
    todo = [v for v in ud["views"] if v.get("combat") is False and v.get("units")
            and any(labels.get(u.get("crop_id"), {}).get("label") not in (None, NOT_VISIBLE) for u in v["units"])]
    out = []
    t0 = time.time()
    with VideoReader(d / "video.mp4", fps) as vr:
        for k, v in enumerate(todo):
            vi = v["view_idx"]
            base = cv2.imread(str(d / "views" / f"view_{vi:04d}.png"))
            if base is None or vi not in views:
                continue
            ex = MF.extra_frames(views[vi])
            frames = []
            if ex:
                keep = set(ex)
                frames = [im for f, im in vr.iter_range(min(ex), max(ex), "bgr24") if f in keep]
            units = [SimpleNamespace(**u) for u in v["units"]]
            al = MF.aligned_crops(frames, units, lambda im: U.find_bars(im, prof, params))
            for u, extra in zip(units, al):
                lab = labels.get(u.crop_id, {}).get("label")
                if lab in (None, NOT_VISIBLE):
                    continue
                x, y, w, h = u.crop
                ign = [[bx - x, by - y, bw, bh] for bx, by, bw, bh in [it["box"] for it in u.items]]
                main = MF.mask_items(base[y:y + h, x:x + w], ign)
                uf = MF.combine(main, extra, ign)
                same = [c for c in extra if c.shape == main.shape]
                pick = np.linspace(0, len(same) - 1, min(4, len(same))).round().astype(int) if same else []
                frames_all = [main] + [MF.mask_items(same[i], ign) for i in sorted(set(pick))]   # memory: 5 at most
                out.append({"crop_id": u.crop_id, "label": lab, "animated": uf.animated, "frames": uf.frames,
                            "main": main, "median": uf.median, "clean": uf.clean, "repaired": uf.repaired,
                            "all": frames_all})
            if k % 25 == 0:
                progress(f"{sid}: {k + 1}/{len(todo)} views, {len(out)} labelled units, {time.time() - t0:.0f}s")
    return out


def embed_variants(units: list[dict[str, Any]], embedder: Any) -> dict[str, np.ndarray]:
    def emb(ims: list[np.ndarray]) -> np.ndarray:
        return _norm(np.asarray(embedder.embed(ims), dtype=np.float32))

    main = emb([u["main"] for u in units])
    out = {"main": main}
    for key in ("median", "clean", "repaired"):
        ims = [u[key] if u[key] is not None else u["main"] for u in units]
        out[key] = emb(ims)
    flat, owner = [], []
    for i, u in enumerate(units):
        flat += u["all"]
        owner += [i] * len(u["all"])
    E = emb(flat)
    owner_a = np.array(owner)
    out["mean_frames"] = _norm(np.stack([E[owner_a == i].mean(axis=0) for i in range(len(units))]))
    out["main+median"] = _norm(out["main"] + out["median"])
    sw = np.array([u["animated"] >= SWITCH_AT and u["median"] is not None for u in units])
    out["switch"] = np.where(sw[:, None], out["median"], out["main"])
    return out


def run(cfg: AppConfig, sessions: list[str] | None = None, progress: Callable[[str], None] = print) -> dict[str, Any]:
    store = LabelStore(cfg)
    labels = store.all()
    sids = sessions or sorted({c.split("_v")[0] for c in labels})
    sids = [s for s in sids if (cfg.sessions_dir / s / "views" / "units.json").exists()
            and (cfg.sessions_dir / s / "video.mp4").exists()]
    models = [get_embedder(cfg), Dinov2Embedder()]
    refs = {}
    for embedder in models:
        ids, ylab, Lemb = store.embeddings(embedder)
        refs[embedder.name] = (np.array([c.split("_v")[0] for c in ids]), ylab, _norm(np.asarray(Lemb, np.float32)))
    report: dict[str, Any] = {"sessions": {}, "switch_at": SWITCH_AT, "models": {}}
    res = {e.name: {v: {"all": [0, 0, 0], "animated": [0, 0, 0]} for v in VARIANTS} for e in models}
    shares, nframes = [], []
    for s in sids:                                   # one session at a time: its crops take a lot of memory
        units = collect(cfg, s, labels, progress)
        report["sessions"][s] = len(units)
        shares += [u["animated"] for u in units]
        nframes += [u["frames"] for u in units]
        if not units:
            continue
        for embedder in models:
            lsess, ylab, Lemb = refs[embedder.name]
            ev = embed_variants(units, embedder)
            tr = np.where(lsess != s)[0]
            ytr = [ylab[i] for i in tr]
            yte = [u["label"] for u in units]
            anim = np.array([u["animated"] >= 0.05 for u in units])
            for v in VARIANTS:
                for part, sel in (("all", np.ones(len(units), bool)), ("animated", anim)):
                    if not sel.any():
                        continue
                    sc = knn_scores(Lemb[tr], ytr, ev[v][sel], [y for y, k in zip(yte, sel) if k], cfg)
                    r = res[embedder.name][v][part]
                    r[0] += sc["top1"] * sc["n"]
                    r[1] += sc["top1_no_threshold"] * sc["n"]
                    r[2] += sc["n"]
        del units
    an = np.array(shares)
    report["animated_share"] = {f">={t:.0%}": round(float(np.mean(an >= t)), 4) for t in (0.01, 0.03, 0.05, 0.1, 0.2)}
    report["frames_median"] = float(np.median(nframes)) if nframes else 0
    for name, r in res.items():
        report["models"][name] = {
            v: {part: {"n": n, "top1": round(a / max(1, n), 4), "top1_no_threshold": round(b / max(1, n), 4)}
                for part, (a, b, n) in parts.items()} for v, parts in r.items()}
    return report
