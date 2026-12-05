"""Fine-tune DINOv2 on your champion labels (``python -m hexedge_recorder finetune``).

What is trained: the last ``blocks`` transformer blocks and the final norm of
DINOv2 ViT-S/14, with a cosine classifier with a margin (CosFace) on the CLS
embedding. Only the backbone is kept. Recognition stays a k-NN over your
labelled crops (:class:`.classify.KnnClassifier`), so labels you add later
count at once, and champions it never saw in training still work like before.

Data: every labelled crop except ``__not_visible__`` (``__not_a_unit__`` is a
class of its own). Classes are sampled ~1/sqrt(count) so 160 Annies don't
drown out 3 Ziggs. Augmentation: random crop 80-100 %, horizontal flip,
brightness/contrast, a grey box like the item/plate masks, and (``occlusion``,
the share of training crops) a fake unit in front: the top part of another
labelled crop pasted over the lower 25-60 % of the crop, shifted sideways, the
way a back-row unit hides a far-bench unit.

Evaluation (``--eval``): leave one session out. For each session, train on the
others, then classify that session's crops by k-NN over the other sessions'
labels, with the base model and with the fine-tuned one. A random split would
flatter both: the same unit sits in many consecutive views.

The weights go to ``data/models/dinov2_ft.pt`` (+ ``.json`` with the metrics,
``.crops.txt`` with the crops it was trained on). ``[classify] embedder = "dinov2_ft"``
uses them; item matching keeps the base model (its thresholds were measured on it).

**Only a better model replaces the current one** (user decision 2026-11-28). One whole game is held out:
the newest game with at least ``GATE_MIN`` labels that the current model never trained on (else the newest
one with enough labels; the report says how many of its crops the current model saw, which favours the
current model). A candidate is trained the way a new model would be, on **every other label, the new ones
included**, and both are scored by k-NN on the held-out game with the same reference crops (every label outside
that game). If the candidate is at least as good, the new model is trained on all labels and replaces the
current one; otherwise nothing is saved (the report goes to ``.last_run.json``) and the current model stays.

Until 2026-11-29 the candidate was trained on exactly the crops the current model had and scored against them
only, so new labels could never show: it measured the training recipe, not the data, and kept the current
model on noise (0.870 vs 0.873 with 5,274 new labels). Holding out a whole game also keeps the same unit in
the next view of that game out of the reference crops.

New labels count for recognition either way, since it is a k-NN over all labels. No game with ``GATE_MIN``
labels (or no other labels to train on): nothing to measure on, so the new model replaces the current one and
the report says so. ``--replace`` skips the comparison.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from ..config import AppConfig
from .classify import HUB_MODEL, HUB_REPO, NOT_UNIT, NOT_VISIBLE, Dinov2Embedder, KnnClassifier, LabelStore

log = logging.getLogger(__name__)


GATE_MIN = 30          # new (held-out) labels needed to compare the current model with a candidate


def model_path(cfg: AppConfig) -> Path:
    return cfg.data_dir / "models" / "dinov2_ft.pt"


def crops_path(cfg: AppConfig) -> Path:
    return model_path(cfg).with_suffix(".crops.txt")


def first_labelled(cfg: AppConfig) -> dict[str, str]:
    """When each crop got its first label (``t`` of its earliest record in ``labels.jsonl``)."""
    out: dict[str, str] = {}
    f = LabelStore(cfg).file
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            c, t = r.get("crop_id"), r.get("t")
            if c and t and (c not in out or t < out[c]):
                out[c] = t
    return out


def previous_training_set(cfg: AppConfig) -> set[str] | None:
    """Crops the current model was trained on: its ``.crops.txt``, else (models trained before that file
    existed) every crop first labelled before its training time. None if there is no current model."""
    path = model_path(cfg)
    if not path.exists():
        return None
    if crops_path(cfg).exists():
        return set(crops_path(cfg).read_text(encoding="utf-8").split())
    try:
        trained = json.loads(path.with_suffix(".json").read_text(encoding="utf-8")).get("trained")
    except (OSError, ValueError):
        trained = None
    if not trained:
        return None
    return {c for c, t in first_labelled(cfg).items() if t <= trained}


def holdout(data: list[tuple[str, str, str, np.ndarray]], seen: set[str]
            ) -> tuple[list[int], list[int], str | None]:
    """``(train, held out, game)``: the held-out game is the newest with ``GATE_MIN`` labels the current model
    never trained on, else the newest with ``GATE_MIN`` labels; train = every crop of the other games."""
    per = Counter(d[1] for d in data)
    games = sorted(g for g, n in per.items() if n >= GATE_MIN)
    unseen = [g for g in games if not any(d[0] in seen for d in data if d[1] == g)]
    game = (unseen or games or [None])[-1]
    if game is None:
        return list(range(len(data))), [], None
    return ([i for i, d in enumerate(data) if d[1] != game], [i for i, d in enumerate(data) if d[1] == game], game)


def decide(scores: dict[str, dict[str, Any]]) -> str:
    """``replace`` if the candidate is at least as good as the current model on the held-out crops (top-1,
    then top-1 without the confidence threshold), else ``keep_previous``."""
    c, p = scores["candidate"], scores["previous"]
    return "replace" if (c["top1"], c["top1_no_threshold"]) >= (p["top1"], p["top1_no_threshold"]) else "keep_previous"


def weights_tag(path: Path) -> str:
    """Short hash of the weights file: part of the embedder name, so caches of older weights don't mix in."""
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:8]


# -- data ----------------------------------------------------------------------------------------

def load_dataset(cfg: AppConfig) -> list[tuple[str, str, str, np.ndarray]]:
    """``(crop_id, session, label, image)`` of every usable labelled crop."""
    store = LabelStore(cfg)
    out = []
    for cid, r in sorted(store.all().items()):
        if r["label"] == NOT_VISIBLE or r.get("auto"):     # auto-accepted guesses: what the model already knows
            continue
        img = store.image(cid)
        if img is not None:
            out.append((cid, cid.split("_v")[0], r["label"], img))
    return out


def occlude(img: np.ndarray, other: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Paste the top part of ``other`` (a unit's head and upper body) over the lower part of ``img``."""
    h, w = img.shape[:2]
    o = cv2.resize(other, (w, h), interpolation=cv2.INTER_AREA)
    k = int(h * rng.uniform(0.25, 0.6))
    dx = int(w * rng.uniform(-0.3, 0.3))
    out = img.copy()
    x0, x1 = max(0, dx), min(w, w + dx)
    out[h - k:, x0:x1] = o[:k, x0 - dx:x1 - dx]
    return out


def augment(img: np.ndarray, rng: np.random.Generator, pool: list[np.ndarray] | None = None,
            occlusion: float = 0.0) -> np.ndarray:
    if pool and rng.random() < occlusion:
        img = occlude(img, pool[int(rng.integers(len(pool)))], rng)
    h, w = img.shape[:2]
    s = rng.uniform(0.8, 1.0)
    ch, cw = max(8, int(h * s)), max(8, int(w * s))
    y, x = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
    out = img[y:y + ch, x:x + cw].astype(np.float32)
    if rng.random() < 0.5:
        out = out[:, ::-1]
    out = (out - 128) * rng.uniform(0.85, 1.15) + 128 + rng.uniform(-15, 15)
    if rng.random() < 0.3:                      # a grey box, like the masked item icons / name plates
        bh, bw = int(ch * rng.uniform(0.15, 0.35)), int(cw * rng.uniform(0.15, 0.35))
        by, bx = rng.integers(0, ch - bh + 1), rng.integers(0, cw - bw + 1)
        out[by:by + bh, bx:bx + bw] = 128
    return np.clip(out, 0, 255).astype(np.uint8)


# -- model ---------------------------------------------------------------------------------------

def load_backbone(device: str, weights: Path | None = None) -> Any:
    import torch

    model = torch.hub.load(HUB_REPO, HUB_MODEL, trust_repo=True, verbose=False)
    if weights is not None:
        state = torch.load(weights, map_location="cpu", weights_only=True)
        model.load_state_dict({k: v.float() for k, v in state["backbone"].items()})
    return model.to(device)


def embed(model: Any, images: list[np.ndarray], device: str, batch: int = 64) -> np.ndarray:
    import torch

    prep = Dinov2Embedder()._prep
    model.eval()
    out = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
        for i in range(0, len(images), batch):
            x = torch.from_numpy(np.stack([prep(im) for im in images[i:i + batch]])).to(device)
            out.append(model(x).float().cpu().numpy())
    e = np.concatenate(out) if out else np.zeros((0, 384), np.float32)
    return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-6)


def train(data: list[tuple[str, str, str, np.ndarray]], device: str = "cuda", epochs: int = 12, blocks: int = 4,
          batch: int = 48, lr: float = 3e-5, seed: int = 0, occlusion: float = 0.0,
          progress: Callable[[str], None] = print) -> Any:
    """Fine-tune on ``data``; returns the backbone (in eval mode)."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    classes = sorted({lab for _, _, lab, _ in data})
    y = np.array([classes.index(lab) for _, _, lab, _ in data])
    imgs = [im for *_, im in data]
    model = load_backbone(device)
    for p in model.parameters():
        p.requires_grad = False
    trainable = [*model.blocks[-blocks:], model.norm]
    for m in trainable:
        for p in m.parameters():
            p.requires_grad = True
    # cosine classifier, started at the class means of the untrained features
    E0 = embed(model, imgs, device)
    W0 = np.stack([E0[y == c].mean(axis=0) for c in range(len(classes))])
    W = torch.nn.Parameter(torch.from_numpy(W0 / np.linalg.norm(W0, axis=1, keepdims=True)).float().to(device))
    opt = torch.optim.AdamW([{"params": [p for m in trainable for p in m.parameters()], "lr": lr},
                             {"params": [W], "lr": 5e-3}], weight_decay=0.05)
    counts = Counter(y.tolist())
    pw = np.array([1 / math.sqrt(counts[c]) for c in y])
    pw /= pw.sum()
    steps_per_epoch = max(1, len(data) // batch)
    total = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, steps_per_epoch)) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    prep = Dinov2Embedder()._prep
    scale, margin = 16.0, 0.2
    step = 0
    for ep in range(epochs):
        model.train()
        t = time.perf_counter()
        losses = []
        for _ in range(steps_per_epoch):
            idx = rng.choice(len(data), size=batch, p=pw)
            x = torch.from_numpy(np.stack([prep(augment(imgs[i], rng, imgs, occlusion)) for i in idx])).to(device)
            yt = torch.from_numpy(y[idx]).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                f = model(x)
            cos = F.normalize(f.float(), dim=1) @ F.normalize(W, dim=1).T
            logits = scale * (cos - margin * F.one_hot(yt, len(classes)))
            loss = F.cross_entropy(logits, yt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            losses.append(loss.detach().item())
        progress(f"epoch {ep + 1}/{epochs}: loss {np.mean(losses):.3f} ({time.perf_counter() - t:.0f} s)")
    model.eval()
    return model


# -- evaluation ----------------------------------------------------------------------------------

COVER_BUCKETS = (("none", 0.0, 0.05), ("5-25%", 0.05, 0.25), ("25-50%", 0.25, 0.5), (">=50%", 0.5, 1.01))


def crop_covered(cfg: AppConfig, crop_ids: set[str]) -> dict[str, float]:
    """``units.covered_shares`` for labelled crops, recomputed from each session's ``units.json``."""
    from .units import covered_shares

    out: dict[str, float] = {}
    for sid in sorted({c.split("_v")[0] for c in crop_ids}):
        p = cfg.sessions_dir / sid / "views" / "units.json"
        if not p.exists():
            continue
        for v in json.loads(p.read_text(encoding="utf-8"))["views"]:
            us = v.get("units") or []
            for u, c in zip(us, covered_shares([u.get("crop") or [] for u in us], [u.get("foot") or [] for u in us])):
                if u.get("crop_id") in crop_ids:
                    out[u["crop_id"]] = c
    return out


def knn_scores(E_train: np.ndarray, y_train: list[str], E_test: np.ndarray, y_test: list[str],
               cfg: AppConfig, covered: list[float] | None = None) -> dict[str, Any]:
    c = cfg.classify
    knn = KnnClassifier([str(i) for i in range(len(y_train))], y_train, E_train, k=c.k, min_share=c.min_share,
                        min_sim=c.min_sim)
    keep = [i for i, lab in enumerate(y_test) if lab != NOT_UNIT]
    preds = knn.predict(E_test[keep])
    seen = set(y_train)
    top1 = sum(p.champion == y_test[i] for p, i in zip(preds, keep))
    raw = sum(bool(p.top3) and p.top3[0][0] == y_test[i] for p, i in zip(preds, keep))
    top3 = sum(y_test[i] in [n for n, _ in p.top3] for p, i in zip(preds, keep))
    ks = [j for j, i in enumerate(keep) if y_test[i] in seen]
    by_cover = {}
    for name, lo, hi in COVER_BUCKETS if covered is not None else ():
        js = [j for j, i in enumerate(keep) if lo <= covered[i] < hi]
        ans = [j for j in js if preds[j].champion is not None]
        ok = sum(preds[j].champion == y_test[keep[j]] for j in js)
        by_cover[name] = {"n": len(js), "top1": round(ok / max(1, len(js)), 3), "answered": len(ans),
                          "right_when_answered": round(ok / max(1, len(ans)), 3)}
    return {"by_cover": by_cover, "n": len(keep), "top1": round(top1 / max(1, len(keep)), 3),
            "top1_no_threshold": round(raw / max(1, len(keep)), 3), "top3": round(top3 / max(1, len(keep)), 3),
            "unknown": sum(p.champion is None for p in preds),
            "seen_n": len(ks), "seen_top1": round(sum(preds[j].champion == y_test[keep[j]] for j in ks) / max(1, len(ks)), 3)}


def leave_one_session_out(cfg: AppConfig, epochs: int, blocks: int, device: str,
                          variants: dict[str, dict[str, Any]] | None = None,
                          progress: Callable[[str], None] = print) -> dict[str, Any]:
    """Base model vs each fine-tuning variant (``{name: train() kwargs}``), one held-out session at a time."""
    variants = variants if variants is not None else {"finetuned": {}}
    data = load_dataset(cfg)
    cov = crop_covered(cfg, {d[0] for d in data})
    covered = [cov.get(d[0], 0.0) for d in data]
    sessions = sorted({s for _, s, _, _ in data})
    base = load_backbone(device)
    E_base = embed(base, [im for *_, im in data], device)
    del base
    folds: dict[str, Any] = {}
    names = ["base", *variants]
    tot = {k: [0.0, 0] for k in names}
    cover_tot = {k: {b: [0.0, 0] for b, _, _ in COVER_BUCKETS} for k in names}
    for s in sessions:
        tr = [i for i, d in enumerate(data) if d[1] != s]
        te = [i for i, d in enumerate(data) if d[1] == s]
        progress(f"fold {s}: train {len(tr)}, test {len(te)}")
        ytr, yte, cte = [data[i][2] for i in tr], [data[i][2] for i in te], [covered[i] for i in te]
        res = {"base": knn_scores(E_base[tr], ytr, E_base[te], yte, cfg, cte)}
        for name, kw in variants.items():
            model = train([data[i] for i in tr], device, epochs, blocks, progress=progress, **kw)
            E = embed(model, [im for *_, im in data], device)
            del model
            _free(device)
            res[name] = knn_scores(E[tr], ytr, E[te], yte, cfg, cte)
        folds[s] = res
        for k in names:
            tot[k][0] += res[k]["top1"] * res[k]["n"]
            tot[k][1] += res[k]["n"]
            for b, v in res[k]["by_cover"].items():
                cover_tot[k][b][0] += v["top1"] * v["n"]
                cover_tot[k][b][1] += v["n"]
            progress(f"  {k}: top1 {res[k]['top1']} "
                     + " ".join(f"{b} {v['top1']}({v['n']})" for b, v in res[k]["by_cover"].items()))
    return {"folds": folds, "top1": {k: round(a / max(1, n), 3) for k, (a, n) in tot.items()},
            "top1_by_cover": {k: {b: [round(a / max(1, n), 3), n] for b, (a, n) in v.items()}
                              for k, v in cover_tot.items()}}


def _free(device: str) -> None:
    if device == "cuda":
        import torch

        torch.cuda.empty_cache()


def gate(cfg: AppConfig, data: list[tuple[str, str, str, np.ndarray]], epochs: int, blocks: int, occlusion: float,
         device: str, progress: Callable[[str], None] = print) -> dict[str, Any]:
    """Current model vs a candidate trained on every label outside one held-out game, scored on that game."""
    seen = previous_training_set(cfg)
    if seen is None:
        return {"decision": "replace", "reason": "no current model"}
    tr, held, game = holdout(data, seen)
    if game is None or not tr:
        return {"decision": "replace", "reason": f"no game with {GATE_MIN} labels and others to train on: "
                                                 "nothing to compare on", "new_labels": sum(d[0] not in seen for d in data)}
    saw = sum(data[i][0] in seen for i in held)
    progress(f"comparison: game {game} held out ({len(held)} labelled crops, the current model trained on {saw}); "
             f"candidate trained on the other {len(tr)}")
    imgs = [im for *_, im in data]
    emb: dict[str, np.ndarray] = {}
    old = load_backbone(device, model_path(cfg))
    emb["previous"] = embed(old, imgs, device)
    del old
    base = load_backbone(device)
    emb["base"] = embed(base, imgs, device)
    del base
    _free(device)
    progress("comparison: training the candidate on every label outside the held-out game")
    cand = train([data[i] for i in tr], device, epochs, blocks, occlusion=occlusion, progress=progress)
    emb["candidate"] = embed(cand, imgs, device)
    del cand
    _free(device)
    out = score_gate(cfg, data, tr, held, emb)
    out.update(held_out_game=game, current_model_saw=saw, candidate_trained_on=len(tr),
               new_labels=sum(d[0] not in seen for d in data))
    return out


def score_gate(cfg: AppConfig, data: list[tuple[str, str, str, np.ndarray]], tr: list[int], held: list[int],
               emb: dict[str, np.ndarray]) -> dict[str, Any]:
    ytr, yh = [data[i][2] for i in tr], [data[i][2] for i in held]
    scores = {k: knn_scores(E[tr], ytr, E[held], yh, cfg) for k, E in emb.items()}
    keep = ("n", "top1", "top1_no_threshold", "top3", "unknown")
    out = {"held_out": len(held), "sessions": sorted({data[i][1] for i in held}),
           "scores": {k: {f: v[f] for f in keep} for k, v in scores.items()}}
    out["decision"] = decide(scores)
    out["reason"] = (f"candidate top-1 {scores['candidate']['top1']} vs current {scores['previous']['top1']} "
                     f"on {scores['candidate']['n']} crops of a held-out game")
    return out


def run(cfg: AppConfig, epochs: int = 12, blocks: int = 4, evaluate: bool = True, occlusion: float = 0.4,
        compare: bool = False, replace: bool = False, progress: Callable[[str], None] = print) -> dict[str, Any]:
    """Optionally evaluate (leave one session out), compare with the current model (:func:`gate`), and if the
    new one is at least as good (or ``replace``), train on all labels and save the weights.

    ``compare``: also evaluate fine-tuning without the fake occlusion."""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    report: dict[str, Any] = {"epochs": epochs, "blocks": blocks, "device": device, "occlusion": occlusion}
    if evaluate:
        variants: dict[str, dict[str, Any]] = {"finetuned": {"occlusion": occlusion}}
        if compare and occlusion:
            variants = {"finetuned_plain": {"occlusion": 0.0}, **variants}
        report["eval"] = leave_one_session_out(cfg, epochs, blocks, device, variants, progress)
    data = load_dataset(cfg)
    path = model_path(cfg)
    if replace:
        report["gate"] = {"decision": "replace", "reason": "--replace: no comparison"}
    else:
        report["gate"] = gate(cfg, data, epochs, blocks, occlusion, device, progress)
    progress(f"comparison: {report['gate']['decision']} ({report['gate']['reason']})")
    if report["gate"]["decision"] != "replace":
        report.update(saved=False, current_tag=weights_tag(path), labels=len(data),
                      run=time.strftime("%Y-%m-%dT%H:%M:%S"))
        path.with_suffix(".last_run.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        return report
    progress(f"final: training on all {len(data)} labelled crops")
    model = train(data, device, epochs, blocks, occlusion=occlusion, progress=progress)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"backbone": {k: v.half().cpu() for k, v in model.state_dict().items()}}, path)
    report.update(labels=len(data), classes=len({d[2] for d in data}), trained=time.strftime("%Y-%m-%dT%H:%M:%S"),
                  tag=weights_tag(path), saved=True)
    path.with_suffix(".json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    crops_path(cfg).write_text("\n".join(d[0] for d in data), encoding="utf-8")
    path.with_suffix(".last_run.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report
