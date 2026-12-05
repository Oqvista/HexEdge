"""Two-stage board reading: (1) which of the board owner's hexes and bench slots are occupied, from the whole
picture; (2) which champion stands on each occupied slot, from its crop (``python -m hexedge_recorder occupancy``).

**Stage 1** is a heatmap network: the backbone + FPN of the whole-image detector (``detector.py``, itself from
COCO weights) and a small head on the stride-4 level. It is trained to light up at the *centre of the hex or bench
slot* a unit stands on, so it learns where units stand from their bodies, not from their health bars (hidden
bars, items lifting the bar, ...). Reading it is board-aware: the score of a slot is the heatmap maximum within
``READ_R`` heatmap pixels of that slot's calibrated centre; a slot is occupied above a threshold. Only the board
owner's 28 hexes and 9 bench slots are read.

**Certain cases only.** Training uses only views whose positions you checked (every unit accounted for, so the
empty slots are really empty). Pictures go in at half resolution (1280 x 720); the heatmap has one pixel per 8 px
of the 1440p picture.

**Stage 2** names each occupied slot with the existing crop classifier (fine-tuned DINOv2 + k-NN over your
labels): the crop of the bar detection standing there if there is one, else the crop a unit standing on that
slot would have (:func:`.units.point_crop_box`).

**Held-out views** (user decision 2026-11-30: the 100 test views of ``data/models/test_views.json`` are no longer
kept apart; they are training data like every other checked view). A fixed ``HOLD_PCT`` % of all position-checked
views is held out instead, chosen by a hash of the view's id, so a view keeps its side across retrains and new
views fall on either side. The model never trains on them; the threshold is chosen on them and they are scored
per slot (occupied or not) for the bar pipeline, the heatmap, and both combined (pipeline positions plus the
slots the heatmap adds above its threshold), then champions end to end (k-NN without the held-out views' own
labels). They come from the same games as the training views (and neighbouring views show nearly the same board),
so the numbers are higher than on a new game; comparing two models on the same held-out views is fair
(:func:`compare_models`, used to keep a retrained model only if it isn't worse).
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
from . import calibrate as cal
from . import checks as CK
from . import units as U
from .classify import NOT_UNIT, NOT_VISIBLE, LabelStore

log = logging.getLogger(__name__)

SCALE = 0.5            # picture scale fed to the network
STRIDE = 4             # FPN level "0"
SIGMA = 1.5            # target gaussian, heatmap px
READ_R = 2             # heatmap px around a slot centre
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def model_dir(cfg: AppConfig) -> Path:
    return cfg.data_dir / "models" / "occupancy"


HOLD_PCT = 10          # share of the checked views held out (never trained on), by a stable hash of the view id


def held_out(key: str) -> bool:
    """Whether view ``session/view_idx`` is held out: fixed per view, so retrains agree on it."""
    import zlib

    return zlib.crc32(key.encode("utf-8")) % 100 < HOLD_PCT


def slot_points(prof: cal.Profile, scouted: bool) -> dict[str, tuple[float, float]]:
    """The board owner's positions (``cell_N`` in the owner's numbering, ``bench_N``) -> picture point."""
    out: dict[str, tuple[float, float]] = {}
    for c in cal.cell_centers(prof.board):
        oc = cal.owner_cell(c["row"], c["col"], scouted)
        if oc is not None:
            out[U.cell_number(*oc)] = (c["x"], c["y"])
    bench = prof.bench_far if scouted else prof.bench
    for sl in cal.bench_slots(bench) if bench else []:
        out[f"bench_{sl['slot']}"] = (sl["x"], sl["y"])
    return out


def _pos(u: dict[str, Any]) -> str | None:
    return u.get("cell") or (f"bench_{u['bench_slot']}" if u.get("zone") == "bench" and u.get("bench_slot") else None)


@dataclass
class View:
    path: Path
    session: str
    view_idx: int
    scouted: bool
    truth: dict[str, dict[str, Any]] = field(default_factory=dict)   # occupied slot -> {source, crop_id, champion}
    pipeline: dict[str, str | None] = field(default_factory=dict)     # slot the bar pipeline put a unit on -> crop id

    @property
    def key(self) -> str:
        return f"{self.session}/{self.view_idx}"


def view_truth(v: dict[str, Any], check: dict[str, Any], labels: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Occupied slots of a position-checked view, from what you confirmed: each checked unit's ``true_pos``
    (stored on save; older entries fall back to the unit with that number) and the units you placed. Units
    the analysis found after you checked the view (e.g. by the slot model) have no entry and don't count."""
    by_idx = {u["idx"]: u for u in v.get("units") or []}
    out: dict[str, dict[str, Any]] = {}
    for k, c in (check.get("units") or {}).items():
        if c.get("not_unit"):
            continue
        u = by_idx.get(int(k)) or {}
        pos = c.get("true_pos") or (_pos(u) if u and c.get("cell_ok", True) else None)
        if pos:
            cid = c.get("crop_id") or u.get("crop_id")
            lab = (labels.get(cid or "") or {}).get("label")
            out[pos] = {"source": "detected", "crop_id": cid,
                        "champion": lab if lab not in (None, NOT_UNIT, NOT_VISIBLE) else None}
    for a in check.get("added") or []:
        out[a["pos"]] = {"source": "placed", "crop_id": a.get("crop_id"), "champion": a.get("champion")}
    return out


def collect(cfg: AppConfig) -> tuple[list[View], list[View]]:
    """``(train, held_out)``: every position-checked view, split by :func:`held_out`."""
    labels = LabelStore(cfg).all()
    train, test = [], []
    for d in sorted(cfg.sessions_dir.iterdir()) if cfg.sessions_dir.exists() else []:
        if not d.is_dir() or not valid_session_id(d.name) or not (d / "views" / "units.json").exists():
            continue
        gt = json.loads((d / "ground_truth" / "units.json").read_text(encoding="utf-8"))["views"] \
            if (d / "ground_truth" / "units.json").exists() else {}
        for v in json.loads((d / "views" / "units.json").read_text(encoding="utf-8"))["views"]:
            check = gt.get(str(v["view_idx"]))
            path = d / "views" / f"view_{v['view_idx']:04d}.png"
            if v.get("combat") is not False or not CK.has(check, "pos") or not path.exists():
                continue
            x = View(path, d.name, v["view_idx"], v.get("owner") not in (None, "self"),
                     truth=view_truth(v, check, labels),
                     pipeline={p: u.get("crop_id") for u in v.get("units") or [] if (p := _pos(u))})
            (test if held_out(x.key) else train).append(x)
    return train, test


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------

def build_model(backbone_from: Path | None = None) -> Any:
    import torch
    from torch import nn

    from . import detector

    det = detector.build_model(1, pretrained=backbone_from is None)
    if backbone_from is not None and backbone_from.exists():
        ck = torch.load(backbone_from, map_location="cpu", weights_only=False)
        state = {k[len("backbone."):]: v for k, v in ck["model"].items() if k.startswith("backbone.")}
        det.backbone.load_state_dict(state)

    class HeatNet(nn.Module):
        def __init__(self, backbone: nn.Module):
            super().__init__()
            self.backbone = backbone
            self.head = nn.Sequential(nn.Conv2d(256, 128, 3, padding=1), nn.ReLU(inplace=True),
                                      nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(inplace=True),
                                      nn.Conv2d(128, 1, 1))
            nn.init.constant_(self.head[-1].bias, -2.19)       # start at p = 0.1
            self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return self.head(self.backbone((x - self.mean) / self.std)["0"])

    return HeatNet(det.backbone)


def _focal(logits: Any, target: Any) -> Any:
    """CenterNet focal loss (penalty-reduced near the peaks), per positive."""
    import torch

    p = torch.sigmoid(logits.float()).clamp(1e-4, 1 - 1e-4)
    pos = target.eq(1).float()
    pos_l = torch.log(p) * (1 - p) ** 2 * pos
    neg_l = torch.log(1 - p) * p ** 2 * (1 - target) ** 4 * (1 - pos)
    return -(pos_l.sum() + neg_l.sum()) / pos.sum().clamp(min=1)


def _load(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    return cv2.resize(img, None, fx=SCALE * 1440 / img.shape[0], fy=SCALE * 1440 / img.shape[0],
                      interpolation=cv2.INTER_AREA)


class _Set:
    def __init__(self, views: list[View], slots: dict[bool, dict[str, tuple[float, float]]], augment: bool):
        self.views, self.slots, self.augment = views, slots, augment

    def __len__(self) -> int:
        return len(self.views)

    def __getitem__(self, i: int) -> tuple[Any, Any]:
        import torch

        v = self.views[i]
        img = _load(v.path)
        h, w = img.shape[:2]
        pts = [(x * SCALE, y * SCALE) for p, (x, y) in self.slots[v.scouted].items() if p in v.truth]
        if self.augment:                    # small shift / zoom (calibration and camera jitter) + photometric
            s = random.uniform(0.95, 1.05)
            tx, ty = random.uniform(-16, 16), random.uniform(-12, 12)
            M = np.array([[s, 0, (1 - s) * w / 2 + tx], [0, s, (1 - s) * h / 2 + ty]], np.float32)
            img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
            pts = [(M[0, 0] * x + M[0, 2], M[1, 1] * y + M[1, 2]) for x, y in pts]
            img = np.clip(img.astype(np.float32) * random.uniform(0.85, 1.15) + random.uniform(-12, 12), 0, 255)
        H, W = h // STRIDE, w // STRIDE
        tgt = np.zeros((H, W), np.float32)
        yy, xx = np.mgrid[0:H, 0:W]
        for x, y in pts:
            cx, cy = x / STRIDE, y / STRIDE
            tgt = np.maximum(tgt, np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * SIGMA ** 2)))
            ix, iy = int(round(cx)), int(round(cy))
            if 0 <= ix < W and 0 <= iy < H:
                tgt[iy, ix] = 1.0
        t = torch.from_numpy(np.ascontiguousarray(img[:, :, ::-1] / 255.0)).permute(2, 0, 1).float()
        return t, torch.from_numpy(tgt)[None]


def slot_scores(hm: np.ndarray, slots: dict[str, tuple[float, float]]) -> dict[str, float]:
    """Heatmap (probabilities, stride-4 at SCALE) -> score per slot."""
    H, W = hm.shape
    out = {}
    for p, (x, y) in slots.items():
        cx, cy = int(round(x * SCALE / STRIDE)), int(round(y * SCALE / STRIDE))
        win = hm[max(0, cy - READ_R):min(H, cy + READ_R + 1), max(0, cx - READ_R):min(W, cx + READ_R + 1)]
        out[p] = float(win.max()) if win.size else 0.0
    return out


def predict(model: Any, views: list[View], slots: dict[bool, dict[str, tuple[float, float]]],
            device: str = "cuda") -> list[dict[str, float]]:
    import torch

    out = []
    for v in views:
        t = torch.from_numpy(np.ascontiguousarray(_load(v.path)[:, :, ::-1] / 255.0)).permute(2, 0, 1).float()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            hm = torch.sigmoid(model(t[None].to(device)).float())[0, 0].cpu().numpy()
        out.append(slot_scores(hm, slots[v.scouted]))
    return out


def _fmt_s(s: float) -> str:
    s = max(0, int(round(s)))
    return f"{s // 60}:{s % 60:02d}" if s < 3600 else f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def train(cfg: AppConfig, *, epochs: int = 40, batch: int = 4, lr: float = 2e-4, eval_every: int = 5,
          seed: int = 0, progress: Callable[[str], None] = print) -> dict[str, Any]:
    """Train the slot heatmap. Reports (user request 2026-11-30: "more verbose") the setup, every epoch (loss,
    learning rate, speed, GPU memory, time left), quarter-epoch progress on long epochs, and the held-out score
    every ``eval_every`` epochs (and the last)."""
    import torch
    from collections import Counter

    random.seed(seed)
    torch.manual_seed(seed)
    prof = cal.active_profile(cfg)
    slots = {False: slot_points(prof, False), True: slot_points(prof, True)}
    tr, val = collect(cfg)
    progress(f"data: {len(tr)} training views ({sum(len(v.truth) for v in tr)} occupied slots, "
             f"{sum(v.scouted for v in tr)} scouted boards), {len(val)} held out ({sum(len(v.truth) for v in val)} "
             f"occupied slots, {HOLD_PCT} % by view-id hash)")
    per_game = Counter(v.session for v in tr)
    held_game = Counter(v.session for v in val)
    for g in sorted(set(per_game) | set(held_game)):
        progress(f"  {g}: {per_game[g]} train, {held_game[g]} held out")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        p = torch.cuda.get_device_properties(0)
        progress(f"device: {p.name}, {p.total_memory / 2**30:.1f} GB, bf16 autocast")
    else:
        progress("device: CPU (no CUDA): this will be slow")
    t_build = time.perf_counter()
    model = build_model(cfg.data_dir / "models" / "detector" / "frcnn_r50.pt").to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    progress(f"model: backbone + FPN from the detector, heatmap head; {n_par / 1e6:.1f} M parameters "
             f"(built in {time.perf_counter() - t_build:.1f} s)")
    opt = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": lr},
                             {"params": model.head.parameters(), "lr": lr * 5}], weight_decay=1e-4)
    steps = epochs * math.ceil(len(tr) / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr, lr * 5], total_steps=steps, pct_start=0.1)
    dl = torch.utils.data.DataLoader(_Set(tr, slots, True), batch_size=batch, shuffle=True, num_workers=4,
                                     drop_last=True, persistent_workers=True)
    per_ep = len(dl)
    progress(f"plan: {epochs} epochs x {per_ep} batches of {batch} = {steps} steps; lr {lr:g} (backbone) / "
             f"{lr * 5:g} (head), one-cycle, warm-up 10 %; held-out check every {eval_every} epochs")
    t0, it = time.perf_counter(), 0
    best: tuple[float, int] | None = None
    for ep in range(epochs):
        model.train()
        tot = 0.0
        t_ep = time.perf_counter()
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        quarter = max(1, per_ep // 4)
        for b, (x, y) in enumerate(dl, 1):
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                logits = model(x)
            loss = _focal(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if it < steps - 1:
                sched.step()
            it += 1
            tot += float(loss.detach())
            if b % quarter == 0 and b < per_ep and time.perf_counter() - t_ep > 20:   # long epochs: a heartbeat
                progress(f"  epoch {ep + 1}: {b}/{per_ep} batches, loss {tot / b:.4f}")
        dt = time.perf_counter() - t_ep
        done = time.perf_counter() - t0
        left = done / (ep + 1) * (epochs - ep - 1)
        mem = f", GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if dev == "cuda" else ""
        progress(f"epoch {ep + 1}/{epochs}: loss {tot / max(1, per_ep):.4f}, lr {opt.param_groups[0]['lr']:.2e}, "
                 f"{dt:.0f} s ({per_ep * batch / max(dt, 1e-6):.1f} img/s{mem}); elapsed {_fmt_s(done)}, "
                 f"about {_fmt_s(left)} left")
        if (eval_every and (ep + 1) % eval_every == 0) or ep == epochs - 1:
            model.eval()
            t_v = time.perf_counter()
            r = score_slots(val, predict(model, val, slots, dev), 0.5)
            mark = ""
            if best is None or r["f1"] > best[0]:
                best, mark = (r["f1"], ep + 1), "  (best so far)"
            progress(f"  held out @0.5: recall {r['recall']}, precision {r['precision']}, F1 {r['f1']}, boards all "
                     f"right {r['boards_all_right']} ({time.perf_counter() - t_v:.0f} s){mark}")
    meta = {"trained": time.strftime("%Y-%m-%dT%H:%M:%S"), "epochs": epochs, "train_views": [v.key for v in tr],
            "val_views": [v.key for v in val], "split": f"held out: crc32 % 100 < {HOLD_PCT}",
            "minutes": round((time.perf_counter() - t0) / 60, 1)}
    out = model_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "meta": meta}, out / "heatmap.pt")
    progress(f"saved {out / 'heatmap.pt'} after {_fmt_s(time.perf_counter() - t0)}"
             + (f"; best held-out F1 {best[0]} at epoch {best[1]} (the last epoch's model is saved)" if best else ""))
    return meta


def load(cfg: AppConfig, device: str = "cuda", path: Path | None = None) -> tuple[Any, dict[str, Any]]:
    import torch

    ck = torch.load(path or model_dir(cfg) / "heatmap.pt", map_location="cpu", weights_only=False)
    m = build_model(Path("-"))          # architecture only; weights below
    m.load_state_dict(ck["model"])
    return m.to(device).eval(), ck["meta"]


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------

def score_sets(views: list[View], occupied: list[set[str]]) -> dict[str, Any]:
    tp = fp = fn = boards_ok = 0
    placed = placed_found = 0
    for v, occ in zip(views, occupied):
        t = set(v.truth)
        tp += len(t & occ)
        fp += len(occ - t)
        fn += len(t - occ)
        boards_ok += occ == t
        for p, x in v.truth.items():
            if x["source"] == "placed":
                placed += 1
                placed_found += p in occ
    rec, prec = tp / max(1, tp + fn), tp / max(1, tp + fp)
    return {"occupied": tp + fn, "found": tp, "false": fp, "recall": round(rec, 4), "precision": round(prec, 4),
            "f1": round(2 * rec * prec / max(1e-9, rec + prec), 4),
            "boards_all_right": f"{boards_ok}/{len(views)}", "placed_found": f"{placed_found}/{placed}"}


def score_slots(views: list[View], scores: list[dict[str, float]], thr: float) -> dict[str, Any]:
    return score_sets(views, [{p for p, s in sc.items() if s >= thr} for sc in scores]) | {"threshold": thr}


#: threshold rule (2026-11-29): among the thresholds within this of the best validation F1, the lowest. The
#: validation views come from the training games and are easy: their F1 is flat over the thresholds, and taking
#: the highest of the tied ones (0.9) left a model that had not seen the test game at 94.8 % of its occupied
#: slots found; at 0.1 it found 99.4 % at the same precision. On a new game (other arenas) the scores are lower
#: but still separate, so ties go to the low end.
F1_TIE = 0.002


def _best(views: list[View], occupied_at: Callable[[float], list[set[str]]]) -> float:
    grid = [round(x, 2) for x in np.arange(0.1, 0.96, 0.05)]
    f1 = {t: score_sets(views, occupied_at(t))["f1"] for t in grid}
    return min(t for t in grid if f1[t] >= max(f1.values()) - F1_TIE)


def _scored(views: list[View], sc: list[dict[str, float]]) -> tuple[float, dict[str, Any]]:
    """Threshold (chosen on these views) and the pipeline-plus-heatmap score at it."""
    def both(t: float) -> list[set[str]]:
        return [set(v.pipeline) | {p for p, x in s.items() if x >= t} for v, s in zip(views, sc)]

    t = _best(views, both)
    return t, score_sets(views, both(t))


def evaluate(cfg: AppConfig, progress: Callable[[str], None] = print) -> dict[str, Any]:
    prof = cal.active_profile(cfg)
    slots = {False: slot_points(prof, False), True: slot_points(prof, True)}
    model, meta = load(cfg)
    _, held = collect(cfg)
    seen = set(meta["train_views"])
    n_all = len(held)
    held = [v for v in held if v.key not in seen]          # never score a view the model trained on
    progress(f"evaluating the model trained {meta['trained']} on {len(held)} held-out views"
             + (f" ({n_all - len(held)} more held out, but this model trained on them)" if n_all > len(held) else ""))
    t_p = time.perf_counter()
    sh = predict(model, held, slots)
    progress(f"  slot scores: {time.perf_counter() - t_p:.0f} s")
    heat_at = lambda sc: (lambda t: [{p for p, s in x.items() if s >= t} for x in sc])  # noqa: E731
    both_at = lambda views, sc: (lambda t: [set(v.pipeline) | {p for p, s in x.items() if s >= t}  # noqa: E731
                                            for v, x in zip(views, sc)])
    t_heat = _best(held, heat_at(sh))
    t_both = _best(held, both_at(held, sh))
    progress(f"  thresholds: heatmap {t_heat}, pipeline + heatmap {t_both} (best held-out F1, ties to the low end)")
    report = {"model": {"trained": meta["trained"], "epochs": meta["epochs"], "minutes": meta["minutes"],
                        "split": meta.get("split", "fixed 100 test views (before 2026-11-30)")},
              "train_views": len(meta["train_views"]), "held_out_views": len(held),
              "thresholds": {"heatmap": t_heat, "pipeline_plus_heatmap": t_both},
              "held_out": {"pipeline": score_sets(held, [set(v.pipeline) for v in held]),
                           "heatmap": score_sets(held, heat_at(sh)(t_heat)),
                           "pipeline_plus_heatmap": score_sets(held, both_at(held, sh)(t_both))},
              "held_out_heatmap_sweep": [score_slots(held, sh, t) for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)],
              "note": "held-out views come from the training games: higher than on a new game"}
    progress("stage 1 done; naming champions (stage 2)")
    report["champions"] = stage2(cfg, held, {"pipeline": [set(v.pipeline) for v in held],
                                             "heatmap": heat_at(sh)(t_heat),
                                             "pipeline_plus_heatmap": both_at(held, sh)(t_both)}, prof)
    out = model_dir(cfg) / f"eval_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    write_sidecar(cfg, report)
    (model_dir(cfg) / "test_scores.json").write_text(json.dumps({v.key: s for v, s in zip(held, sh)}), encoding="utf-8")
    progress(f"report: {out}")
    return report


def compare_models(cfg: AppConfig, paths: list[Path], progress: Callable[[str], None] = print) -> dict[str, Any]:
    """Score several model files on the same held-out views: the ones none of them trained on. Each gets its
    own threshold chosen on those views, as :func:`evaluate` does."""
    import torch

    prof = cal.active_profile(cfg)
    slots = {False: slot_points(prof, False), True: slot_points(prof, True)}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    metas = [load(cfg, "cpu", p)[1] for p in paths]
    seen = set().union(*(set(m["train_views"]) for m in metas))
    _, held = collect(cfg)
    views = [v for v in held if v.key not in seen]
    out: dict[str, Any] = {"views": len(views), "models": []}
    for p, meta in zip(paths, metas):
        t, sc = None, None
        if views:
            model, _ = load(cfg, dev, p)
            t, sc = _scored(views, predict(model, views, slots, dev))
            del model
        out["models"].append({"file": p.name, "trained": meta["trained"], "threshold": t, "score": sc})
    progress(f"compared on {len(views)} held-out views none of the models trained on")
    return out


def stage2(cfg: AppConfig, views: list[View], occupied: dict[str, list[set[str]]], prof: cal.Profile) -> dict[str, Any]:
    """Champion per occupied slot (k-NN without the labels of these views themselves); scored end to end over the
    true units with a known champion: right = slot found and named right."""
    from .classify import KnnClassifier, get_embedder

    keys = {v.key for v in views}

    def view_of(cid: str) -> str:
        sid, _, rest = cid.partition("_v")
        return f"{sid}/{int(rest[:4])}" if rest[:4].isdigit() else cid

    emb = get_embedder(cfg)
    ids, labs, E = LabelStore(cfg).embeddings(emb)
    keep = [i for i, c in enumerate(ids) if view_of(c) not in keys]
    knn = KnnClassifier([ids[i] for i in keep], [labs[i] for i in keep], E[keep], k=cfg.classify.k,
                        min_share=cfg.classify.min_share, min_sim=cfg.classify.min_sim)
    p = U.UnitParams.from_profile(prof)
    cache: dict[tuple[str, str], str | None] = {}

    def name_all(v: View, slots: set[str]) -> dict[str, str | None]:
        todo = [s for s in slots if (v.key, s) not in cache]
        if todo:
            img = cv2.imread(str(v.path))
            crops = []
            for s in todo:
                cid = v.pipeline.get(s)
                f = cfg.sessions_dir / v.session / "units" / "crops" / f"{cid}.jpg" if cid else None
                if f is not None and f.exists():
                    crops.append(cv2.imread(str(f)))
                else:               # no bar detection on this slot: the crop of a unit standing there
                    kind = "bench" if s.startswith("bench") else "cell"
                    foot = U.placed_foot(img, slot_points(prof, v.scouted)[s], kind, v.scouted)
                    x, y, w, h = U.point_crop_box(img, foot, p, v.scouted)
                    crops.append(img[y:y + h, x:x + w].copy())
            for s, pr in zip(todo, knn.predict(emb.embed(crops))):
                cache[(v.key, s)] = pr.champion
        return {s: cache[(v.key, s)] for s in slots}

    out = {}
    for method, occs in occupied.items():
        n = right = found = 0
        placed_n = placed_right = 0
        for v, occ in zip(views, occs):
            names = name_all(v, occ & set(v.truth))
            for s, t in v.truth.items():
                if not t.get("champion"):
                    continue
                n += 1
                ok = names.get(s) == t["champion"]
                found += s in occ
                right += ok
                if t["source"] == "placed":
                    placed_n += 1
                    placed_right += ok
        out[method] = {"units_with_champion": n, "slot_found": found, "found_and_named_right": right,
                       "end_to_end": round(right / max(1, n), 4), "named_right_of_found": round(right / max(1, found), 4),
                       "placed_named_right": f"{placed_right}/{placed_n}"}
    return out


# ---------------------------------------------------------------------------
# use in the analysis
# ---------------------------------------------------------------------------

class SlotModel:
    """The trained heatmap, ready for the units stage: slot scores of one picture and the threshold the
    evaluation chose (pipeline positions plus slots above it, best F1 on the validation views)."""

    def __init__(self, model: Any, prof: cal.Profile, threshold: float, device: str, tag: str):
        self.model, self.threshold, self.device, self.tag = model, threshold, device, tag
        self.slots = {False: slot_points(prof, False), True: slot_points(prof, True)}

    @classmethod
    def load(cls, cfg: AppConfig, prof: cal.Profile) -> "SlotModel | None":
        """None without a trained model (``python -m hexedge_recorder occupancy both``) or its threshold."""
        f, side = model_dir(cfg) / "heatmap.pt", model_dir(cfg) / "heatmap.json"
        if not f.exists() or not side.exists():
            return None
        import torch

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model, _ = load(cfg, dev)
        info = json.loads(side.read_text(encoding="utf-8"))
        return cls(model, prof, float(info["threshold"]), dev, tag_of(cfg))

    def scores(self, img: np.ndarray, scouted: bool) -> dict[str, float]:
        import torch

        small = cv2.resize(img, None, fx=SCALE * 1440 / img.shape[0], fy=SCALE * 1440 / img.shape[0],
                           interpolation=cv2.INTER_AREA)
        t = torch.from_numpy(np.ascontiguousarray(small[:, :, ::-1] / 255.0)).permute(2, 0, 1).float()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
            hm = torch.sigmoid(self.model(t[None].to(self.device)).float())[0, 0].cpu().numpy()
        return slot_scores(hm, self.slots[scouted])        # slot points: profile = picture resolution (1440p)


def tag_of(cfg: AppConfig) -> str | None:
    """Identifies the trained slot model (re-run the units stage when it changes)."""
    side = model_dir(cfg) / "heatmap.json"
    if not side.exists() or not (model_dir(cfg) / "heatmap.pt").exists():
        return None
    info = json.loads(side.read_text(encoding="utf-8"))
    return f"{info.get('trained')}/{info.get('threshold')}"


def write_sidecar(cfg: AppConfig, report: dict[str, Any]) -> None:
    """Make the evaluated model the one the analysis uses, with the evaluation's threshold."""
    (model_dir(cfg) / "heatmap.json").write_text(json.dumps({
        "trained": report["model"]["trained"], "threshold": report["thresholds"]["pipeline_plus_heatmap"],
        "split": report["model"]["split"], "held_out": report["held_out"]["pipeline_plus_heatmap"],
        "champions": report["champions"].get("pipeline_plus_heatmap"),
    }, indent=1), encoding="utf-8")
