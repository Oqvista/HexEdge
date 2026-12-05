"""PaddleOCR worker process. Runs inside ``.venv-paddle`` (PaddleOCR pins its own OpenCV/NumPy).

It must stay standalone: it imports nothing from ``hexedge_recorder``.

**Fixed input shapes.** On the GPU, Paddle compiles kernels for every new input
shape (2026-11-27: new views took 16-107 s, a repeated view 0.8 s). So:

* detection runs on the calibrated region crops, which always have the same size;
* every detected text line is resized to height 48 and padded to one of a few
  bucket widths (multiples of 48, so Paddle's ``int(48 * w / h)`` is exact);
* recognition runs one line at a time (fixed batch size 1).

A ``warmup`` request runs all those shapes once on blank images, so the
compiling happens before any real analysis.

Protocol (JSON lines):
  stdin  -> {"id", "image": "<png>", "rects": [[x, y, w, h], ...], "scale": 1.0}
            {"id", "warmup": [[w, h], ...]}                        (region sizes)
  stdout <- {"ready": true, "device", "det", "rec"}                (once, at start)
            {"id", "results": [[{"text", "conf", "box": [[x, y] * 4]}, ...] per rect]}
            {"id", "warmed": n_shapes, "seconds": s}
            {"id", "error": "..."}
Boxes are in full-image pixel coordinates. Everything Paddle prints goes to stderr.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback

REC_H = 48
BUCKETS = (336, 672, 960, 1296, 1920)   # rec widths; multiples of 48, the first >= Paddle's minimum of 320
DET_ARGS = {"limit_side_len": 64, "limit_type": "min", "thresh": 0.3, "box_thresh": 0.6, "unclip_ratio": 1.5}
DEFAULT_DET = "PP-OCRv6_medium_det"
DEFAULT_REC = "PP-OCRv6_medium_rec"


def bucket_line(line, cv2, np):  # type: ignore[no-untyped-def]
    """Resize a text-line crop to height 48 and pad it to the next bucket width (exact shape)."""
    h, w = line.shape[:2]
    nw = max(1, int(round(REC_H * w / max(h, 1))))
    b = next((b for b in BUCKETS if b >= nw), BUCKETS[-1])
    nw = min(nw, b)
    interp = cv2.INTER_CUBIC if h < REC_H else cv2.INTER_AREA
    resized = cv2.resize(line, (nw, REC_H), interpolation=interp)
    edge = np.concatenate([resized[:, :1].reshape(-1, 3), resized[:, -1:].reshape(-1, 3)])
    canvas = np.empty((REC_H, b, 3), np.uint8)
    canvas[:] = np.median(edge, axis=0).astype(np.uint8)
    canvas[:, :nw] = resized
    return canvas


def _add_nvidia_dll_dirs() -> None:
    """Make the CUDA/cuDNN DLLs from the ``nvidia-*`` pip packages loadable on Windows.

    ``paddlepaddle-gpu`` depends on them, but doesn't add their ``bin`` folders to
    the DLL search path, so cuBLAS fails to load.
    """
    if sys.platform != "win32":
        return
    import site

    for sp in site.getsitepackages():
        root = os.path.join(sp, "nvidia")
        if not os.path.isdir(root):
            continue
        for dirpath, _dirs, files in os.walk(root):
            if any(f.lower().endswith(".dll") for f in files):
                os.add_dll_directory(dirpath)
                os.environ["PATH"] = dirpath + os.pathsep + os.environ.get("PATH", "")


def main() -> int:
    proto = sys.stdout
    sys.stdout = sys.stderr  # Paddle logs to stdout; keep the protocol channel clean
    _add_nvidia_dll_dirs()
    os.environ.setdefault("FLAGS_allocator_strategy", "auto_growth")   # don't grab the whole GPU
    os.environ.setdefault("CUDA_CACHE_MAXSIZE", str(4 * 1024 ** 3))    # keep driver-JIT kernels on disk
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

    device = os.environ.get("HEXEDGE_OCR_DEVICE", "gpu")
    det_name = os.environ.get("HEXEDGE_OCR_DET") or DEFAULT_DET
    rec_name = os.environ.get("HEXEDGE_OCR_REC") or DEFAULT_REC

    import cv2
    import numpy as np
    from paddleocr import TextDetection, TextRecognition

    common = {"device": device}
    if device == "cpu":
        common["enable_mkldnn"] = False   # oneDNN crashes on these models on Windows (paddle 3.3)
    det = TextDetection(model_name=det_name, **common)
    rec = TextRecognition(model_name=rec_name, **common)

    def send(obj: dict) -> None:
        # ASCII-escaped JSON: -I ignores PYTHONIOENCODING, so stdout may be a legacy code page
        proto.write(json.dumps(obj, ensure_ascii=True) + "\n")
        proto.flush()

    def read_lines(crop, ox: float, oy: float, scale: float) -> list[dict]:
        res = next(iter(det.predict(crop, **DET_ARGS))).json["res"]
        polys = res.get("dt_polys") or []
        out = []
        H, W = crop.shape[:2]
        for poly in polys:
            xs = [float(p[0]) for p in poly]
            ys = [float(p[1]) for p in poly]
            x0, x1 = max(0, int(min(xs)) - 1), min(W, int(max(xs)) + 2)
            y0, y1 = max(0, int(min(ys)) - 1), min(H, int(max(ys)) + 2)
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            line = bucket_line(crop[y0:y1, x0:x1], cv2, np)
            r = next(iter(rec.predict(line, batch_size=1))).json["res"]
            out.append({"text": r.get("rec_text", ""), "conf": round(float(r.get("rec_score", 0.0)), 4),
                        "box": [[round(ox + float(px) / scale, 1), round(oy + float(py) / scale, 1)]
                                for px, py in poly]})
        return out

    send({"ready": True, "device": device, "det": det_name, "rec": rec_name})
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        req = {}
        try:
            req = json.loads(raw)
            if "warmup" in req:
                t0 = time.perf_counter()
                n = 0
                for w, h in req["warmup"]:
                    blank = np.full((int(h), int(w), 3), 127, np.uint8)
                    cv2.putText(blank, "Warm 1-2", (4, max(12, int(h) // 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (255, 255, 255), 1)
                    next(iter(det.predict(blank, **DET_ARGS)))
                    n += 1
                for b in BUCKETS:
                    next(iter(rec.predict(np.full((REC_H, b, 3), 127, np.uint8), batch_size=1)))
                    n += 1
                send({"id": req.get("id"), "warmed": n, "seconds": round(time.perf_counter() - t0, 1)})
                continue
            img = cv2.imread(req["image"], cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(req["image"])
            scale = float(req.get("scale", 1.0))
            Hh, Ww = img.shape[:2]
            results = []
            for x, y, w, h in req["rects"]:
                x0, y0, x1, y1 = max(0, x), max(0, y), min(Ww, x + w), min(Hh, y + h)
                crop = img[y0:y1, x0:x1]
                if scale != 1.0:
                    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                results.append(read_lines(crop, x0, y0, scale))
            send({"id": req.get("id"), "results": results})
        except Exception as e:  # report and keep serving
            traceback.print_exc()
            send({"id": req.get("id"), "error": f"{type(e).__name__}: {e}"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
