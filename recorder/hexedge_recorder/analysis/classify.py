"""Champion classifier: image embeddings + k-nearest-neighbour vote over your labelled crops.

* **Embedder:** DINOv2 ViT-S/14 (``facebookresearch/dinov2``, ``dinov2_vits14``,
  about 88 MB, via ``torch.hub``) on the GPU, fp16, 224 px input, L2-normalised
  CLS token (384 values). Loaded lazily on first use.
* **Labels** live in ``data/labels/`` and outlive sessions: ``labels.jsonl``
  (append-only, the last record per crop wins; ``label: null`` removes one),
  each labelled crop copied to ``crops/<crop_id>.jpg``, and an embedding cache
  per embedder (``emb_<name>.npz``). A label is a champion name from the
  footage catalog or :data:`NOT_UNIT`.
* **Vote:** the ``k`` most similar labelled crops vote with their similarity.
  ``top3`` gives labels with their vote share. The champion is reported only
  if the top share is >= ``min_share`` and the nearest neighbour is at least
  ``min_sim`` similar; otherwise it's unknown.

Everything sits behind :class:`Embedder` / :class:`Classifier`, so a
detector-classifier (YOLO) can replace it later.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from ..config import AppConfig

log = logging.getLogger(__name__)

NOT_UNIT = "__not_a_unit__"
#: A real unit whose champion can't be seen (e.g. a bench unit fully behind a champion with full items).
#: Not a training example: the crop mostly shows whatever is in front. Counts as a unit in the evaluation.
NOT_VISIBLE = "__not_visible__"
HUB_REPO = "facebookresearch/dinov2"
HUB_MODEL = "dinov2_vits14"


class Embedder(Protocol):
    name: str

    def embed(self, images: list[np.ndarray]) -> np.ndarray: ...


class Dinov2Embedder:
    """DINOv2-small on CUDA (CPU fallback). Thread-safe; loads on first use."""

    name = "dinov2_vits14"
    SIZE = 224
    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)

    def __init__(self, device: str | None = None, batch: int = 32):
        self._device = device
        self.batch = batch
        self._model: Any = None
        self._lock = threading.Lock()
        self.load_s: float | None = None

    def _load(self) -> None:
        import torch

        t = time.perf_counter()
        dev = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = torch.hub.load(HUB_REPO, HUB_MODEL, trust_repo=True, verbose=False)
        model.eval().to(dev)
        if dev == "cuda":
            model.half()
        self._model, self._device = model, dev
        self.load_s = round(time.perf_counter() - t, 1)
        log.info("embedder %s loaded on %s in %ss", HUB_MODEL, dev, self.load_s)

    def _prep(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        side = max(h, w)
        sq = np.full((side, side, 3), 128, np.uint8)        # pad to square, keep the aspect ratio
        sq[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = img[..., :3]
        rgb = cv2.cvtColor(cv2.resize(sq, (self.SIZE, self.SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        return ((rgb.astype(np.float32) / 255.0 - self.MEAN) / self.STD).transpose(2, 0, 1)

    def embed(self, images: list[np.ndarray]) -> np.ndarray:
        import torch

        if not images:
            return np.zeros((0, 384), np.float32)
        with self._lock:
            if self._model is None:
                self._load()
            out = []
            for i in range(0, len(images), self.batch):
                x = torch.from_numpy(np.stack([self._prep(im) for im in images[i:i + self.batch]])).to(self._device)
                if self._device == "cuda":
                    x = x.half()
                with torch.inference_mode():
                    out.append(self._model(x).float().cpu().numpy())
        e = np.concatenate(out)
        return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-6)


class HandcraftedEmbedder:
    """No model, no download: an HSV colour histogram plus HOG of a 64 px greyscale crop.

    A stand-in while no learned embedder is available (and for tests). It tells
    champions with distinct colours apart, but much worse than DINOv2. Its
    accuracy is measured separately; see the README.
    """

    name = "hist_hog_v1"

    @staticmethod
    def _hog(gray: np.ndarray, cell: int = 8, bins: int = 9) -> np.ndarray:
        """Histograms of gradient orientation per 8x8 cell, each L2-normalised (OpenCV 5 has no HOGDescriptor)."""
        g = gray.astype(np.float32)
        gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=1), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=1)
        mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
        b = ((ang % 180) / (180 / bins)).astype(np.int32) % bins
        n = g.shape[0] // cell
        out = np.zeros((n, n, bins), np.float32)
        for i in range(n):
            for j in range(n):
                sl = (slice(i * cell, (i + 1) * cell), slice(j * cell, (j + 1) * cell))
                out[i, j] = np.bincount(b[sl].ravel(), weights=mag[sl].ravel(), minlength=bins)
        out /= np.maximum(np.linalg.norm(out, axis=2, keepdims=True), 1e-6)
        return out.ravel()

    def embed(self, images: list[np.ndarray]) -> np.ndarray:
        out = []
        for im in images:
            sq = cv2.resize(im[..., :3], (64, 64), interpolation=cv2.INTER_AREA)
            hsv = cv2.cvtColor(sq, cv2.COLOR_BGR2HSV)
            mask = ((hsv[..., 1] > 40) | (hsv[..., 2] < 60)).astype(np.uint8)   # skip the grey item mask
            hist = cv2.calcHist([hsv], [0, 1], mask, [18, 4], [0, 180, 0, 256]).ravel()
            hist /= max(float(hist.sum()), 1.0)
            hog = self._hog(cv2.cvtColor(sq, cv2.COLOR_BGR2GRAY))
            hog /= max(float(np.linalg.norm(hog)), 1e-6)
            v = np.concatenate([np.sqrt(hist) * 1.5, hog]).astype(np.float32)
            out.append(v / max(float(np.linalg.norm(v)), 1e-6))
        return np.stack(out) if out else np.zeros((0, 72 + 576), np.float32)


class Dinov2FtEmbedder(Dinov2Embedder):
    """DINOv2-small fine-tuned on your labels (``python -m hexedge_recorder finetune``, :mod:`.finetune`).

    Its name carries a hash of the weights, so labelled-crop and session
    embeddings of older weights are never mixed with new ones."""

    def __init__(self, weights: Path, tag: str, device: str | None = None, batch: int = 32):
        super().__init__(device, batch)
        self.weights = weights
        self.name = f"dinov2_vits14_ft_{tag}"

    def _load(self) -> None:
        import torch

        t = time.perf_counter()
        dev = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = torch.hub.load(HUB_REPO, HUB_MODEL, trust_repo=True, verbose=False)
        state = torch.load(self.weights, map_location="cpu", weights_only=True)
        model.load_state_dict({k: v.float() for k, v in state["backbone"].items()})
        model.eval().to(dev)
        if dev == "cuda":
            model.half()
        self._model, self._device = model, dev
        self.load_s = round(time.perf_counter() - t, 1)
        log.info("embedder %s loaded on %s in %ss", self.name, dev, self.load_s)


def finetuned_weights(cfg: AppConfig) -> tuple[Path, str] | None:
    """``(weights file, tag)`` of the fine-tuned model, if one was trained."""
    p = cfg.data_dir / "models" / "dinov2_ft.pt"
    if not p.exists():
        return None
    try:
        tag = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))["tag"]
    except (OSError, ValueError, KeyError):
        from .finetune import weights_tag

        tag = weights_tag(p)
    return p, str(tag)


EMBEDDERS = {"dinov2": Dinov2Embedder, "handcrafted": HandcraftedEmbedder}
_embedder_cache: dict[str, Embedder] = {}


def _resolve(cfg: AppConfig) -> tuple[str, tuple[Path, str] | None]:
    """Which embedder ``[classify] embedder`` comes down to: ``(kind, fine-tuned weights)``."""
    name = cfg.classify.embedder
    if name == "dinov2_ft":
        ft = finetuned_weights(cfg)
        if ft is not None and dinov2_cached():
            return "dinov2_ft", ft
        name = "dinov2"
    if name == "dinov2" and not (cfg.classify.allow_download or dinov2_cached()):
        name = "handcrafted"
    return name, None


def embedder_name(cfg: AppConfig) -> str:
    """The name :func:`get_embedder` would return, without loading a model (cheap; for staleness checks)."""
    kind, ft = _resolve(cfg)
    if ft is not None:
        return f"{Dinov2Embedder.name}_ft_{ft[1]}"
    return EMBEDDERS[kind].name


def get_embedder(cfg: AppConfig) -> Embedder:
    """The configured embedder (``[classify] embedder``), shared per process.

    DINOv2 is only used if it's already in the torch hub cache or
    ``classify.allow_download`` is true. Its loader fetches the model code from
    GitHub, which needs your go-ahead (README "Champion classifier").
    Otherwise the handcrafted embedder stands in, and every prediction carries
    the embedder's name. ``dinov2_ft`` without trained weights falls back to the
    base DINOv2.
    """
    kind, ft = _resolve(cfg)
    if ft is not None:
        key = f"dinov2_ft:{ft[1]}"
        if key not in _embedder_cache:
            _embedder_cache[key] = Dinov2FtEmbedder(*ft)
        return _embedder_cache[key]
    if cfg.classify.embedder == "dinov2_ft":
        log.warning("no fine-tuned model in data/models/ (run: python -m hexedge_recorder finetune); using base DINOv2")
    if kind not in _embedder_cache:
        _embedder_cache[kind] = EMBEDDERS[kind]()
    return _embedder_cache[kind]


def get_item_embedder(cfg: AppConfig) -> Embedder | None:
    """Item icons are always matched with the base DINOv2: their thresholds (``item_min_dino``) were
    measured on it, and the fine-tuned model only learned champions. Measured 2026-11-28 on the 202
    view-checked units: all items right on 99.0 % with the base model, 96.5 % with the fine-tuned one."""
    if not str(get_embedder(cfg).name).startswith("dinov2"):
        return None
    if "dinov2" not in _embedder_cache:
        _embedder_cache["dinov2"] = Dinov2Embedder()
    return _embedder_cache["dinov2"]


def dinov2_cached() -> bool:
    try:
        import torch

        hub = Path(torch.hub.get_dir())
    except Exception:
        return False
    return any(hub.glob("facebookresearch_dinov2_*")) and any((hub / "checkpoints").glob("dinov2_vits14*"))


# ---------------------------------------------------------------------------
# labels
# ---------------------------------------------------------------------------

def crop_id(session_id: str, view_idx: int, unit_idx: int) -> str:
    return f"{session_id}_v{view_idx:04d}_u{unit_idx:02d}"


def manual_crop_id(session_id: str, view_idx: int, n: int) -> str:
    """A unit you placed by hand on the view check (one the detector missed): ``_mNN`` instead of ``_uNN``.
    Not tied to a detection, so re-running the units stage never moves or removes its label."""
    return f"{session_id}_v{view_idx:04d}_m{n:02d}"


def is_manual(cid: str) -> bool:
    return cid[-4:-2] == "_m"


class LabelStore:
    """``data/labels/``: labels, the labelled crops themselves, and cached embeddings."""

    def __init__(self, cfg: AppConfig):
        self.dir = cfg.data_dir / "labels"
        self.crops = self.dir / "crops"
        self.crops.mkdir(parents=True, exist_ok=True)
        self.file = self.dir / "labels.jsonl"
        self._lock = threading.Lock()

    def all(self) -> dict[str, dict[str, Any]]:
        """``{crop_id: record}`` (last record per crop wins; removed labels left out)."""
        out: dict[str, dict[str, Any]] = {}
        if self.file.exists():
            for line in self.file.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                    out[r["crop_id"]] = r
                except (ValueError, KeyError):
                    continue
        return {k: v for k, v in out.items() if v.get("label") is not None}

    def set(self, cid: str, label: str | None, crop: np.ndarray | None = None, **extra: Any) -> dict[str, Any]:
        rec = {"crop_id": cid, "label": label, "t": time.strftime("%Y-%m-%dT%H:%M:%S"), **extra}
        with self._lock:
            if crop is not None and label is not None:
                cv2.imwrite(str(self.crops / f"{cid}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            with self.file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def removed_by_user(self) -> set[str]:
        """Crops whose label you removed (✕ on the view check, Review labelled), last record per crop."""
        last: dict[str, dict[str, Any]] = {}
        if self.file.exists():
            for line in self.file.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                last[r["crop_id"]] = r
        return {c for c, r in last.items() if r.get("label") is None and r.get("reason") in (None, "removed by you")}

    def image(self, cid: str) -> np.ndarray | None:
        return cv2.imread(str(self.crops / f"{cid}.jpg"))

    def refresh(self, cid: str, crop: np.ndarray, ignore: list[list[int]] | None = None) -> bool:
        """Replace a labelled crop's stored image (after the crop's masking changed) and drop its cached
        embeddings. Only if it is the same unit: same size and nearly the same pixels outside ``ignore``
        (item and plate boxes in crop coordinates, which differ between masking variants)."""
        old = self.image(cid)
        if old is None or old.shape != crop.shape:
            return False
        keep = np.ones(crop.shape[:2], bool)
        for bx, by, bw, bh in ignore or []:
            keep[max(0, by):max(0, by + bh), max(0, bx):max(0, bx + bw)] = False
        diff = np.abs(old.astype(np.int16) - crop.astype(np.int16)).mean(axis=2)
        if keep.mean() < 0.3 or float(diff[keep].mean()) > 12:
            return False                     # not the same unit: never move a label to another crop
        if float(diff[~keep].mean() if (~keep).any() else 0.0) < 4:
            return False                     # nothing changed beyond JPEG noise
        with self._lock:
            cv2.imwrite(str(self.crops / f"{cid}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            for cache in self.dir.glob("emb_*.npz"):
                z = np.load(cache, allow_pickle=False)
                ids = z["ids"].tolist()
                if cid in ids:
                    k = [i for i, c in enumerate(ids) if c != cid]
                    np.savez(cache, ids=np.array([ids[i] for i in k]), emb=z["emb"][k])
        return True

    def embeddings(self, embedder: Embedder) -> tuple[list[str], list[str], np.ndarray]:
        """``(crop_ids, labels, embeddings)`` of every labelled crop (cached per embedder)."""
        labels = {c: r for c, r in self.all().items() if r["label"] != NOT_VISIBLE}   # nothing to learn from those
        cache = self.dir / f"emb_{embedder.name}.npz"
        known: dict[str, np.ndarray] = {}
        if cache.exists():
            z = np.load(cache, allow_pickle=False)
            known = dict(zip(z["ids"].tolist(), z["emb"]))
        todo = [c for c in labels if c not in known]
        imgs = [(c, self.image(c)) for c in todo]
        imgs = [(c, im) for c, im in imgs if im is not None]
        if imgs:
            for (c, _), e in zip(imgs, embedder.embed([im for _, im in imgs])):
                known[c] = e
            ids = sorted(known)
            np.savez(cache, ids=np.array(ids), emb=np.stack([known[i] for i in ids]))
        ids = [c for c in labels if c in known]
        return ids, [labels[c]["label"] for c in ids], (np.stack([known[c] for c in ids]) if ids
                                                         else np.zeros((0, 384), np.float32))


# ---------------------------------------------------------------------------
# classifier
# ---------------------------------------------------------------------------

@dataclass
class Prediction:
    champion: str | None
    confidence: float
    top3: list[tuple[str, float]]
    nearest_sim: float

    def to_json(self) -> dict[str, Any]:
        return {"champion": self.champion, "confidence": self.confidence,
                "top3": [[n, s] for n, s in self.top3], "nearest_sim": self.nearest_sim}


class Classifier(Protocol):
    def predict(self, embeddings: np.ndarray, exclude: list[set[int]] | None = None) -> list[Prediction]: ...


class KnnClassifier:
    """Similarity-weighted k-NN over labelled embeddings."""

    def __init__(self, ids: list[str], labels: list[str], emb: np.ndarray, k: int = 7,
                 min_share: float = 0.5, min_sim: float = 0.55):
        self.ids, self.labels, self.emb = ids, labels, emb
        self.k, self.min_share, self.min_sim = k, min_share, min_sim

    @property
    def size(self) -> int:
        return len(self.ids)

    def predict(self, embeddings: np.ndarray, exclude: list[set[int]] | None = None) -> list[Prediction]:
        """One prediction per row. ``exclude[i]``: indices into the labelled set row i may not use (evaluation)."""
        if self.size == 0 or len(embeddings) == 0:
            return [Prediction(None, 0.0, [], 0.0) for _ in range(len(embeddings))]
        S = embeddings @ self.emb.T
        out = []
        for i, row in enumerate(S):
            if exclude and exclude[i]:
                row = row.copy()
                row[list(exclude[i])] = -2.0
            nn = np.argsort(-row)[:self.k]
            nn = [j for j in nn if row[j] > -1.5]
            if not nn:
                out.append(Prediction(None, 0.0, [], 0.0))
                continue
            votes: dict[str, float] = {}
            for j in nn:
                votes[self.labels[j]] = votes.get(self.labels[j], 0.0) + max(float(row[j]), 0.0)
            total = sum(votes.values()) or 1.0
            top = sorted(((n, round(v / total, 3)) for n, v in votes.items()), key=lambda t: -t[1])[:3]
            best_sim = round(float(row[nn[0]]), 3)
            name, share = top[0]
            ok = share >= self.min_share and best_sim >= self.min_sim
            out.append(Prediction(name if ok else None, round(share * min(1.0, best_sim / 0.9), 3) if ok else 0.0,
                                  top, best_sim))
        return out


def build_classifier(store: LabelStore, embedder: Embedder, cfg: AppConfig | None = None) -> KnnClassifier:
    ids, labels, emb = store.embeddings(embedder)
    c = cfg.classify if cfg is not None else None
    return KnnClassifier(ids, labels, emb, k=c.k if c else 7, min_share=c.min_share if c else 0.5,
                         min_sim=c.min_sim if c else 0.55)
