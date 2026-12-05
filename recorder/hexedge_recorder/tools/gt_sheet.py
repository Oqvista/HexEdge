"""Sheets of labelled region crops for quick hand checks (ground truth).

``python -m hexedge_recorder.tools.gt_sheet <session> [region] [--left PX]`` writes
``<session>/ground_truth/<region>_sheet_NN.jpg``. Each tile is the region
crop of one view, labelled with its view index. Read the values off the sheet and
write ``<session>/ground_truth/<field>.json`` (format in ``hexedge_recorder/eval.py``).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np

from ..analysis.calibrate import active_profile
from ..analysis.segment import load_views
from ..config import load_config


def make_sheets(session: Path, region: str, left: int | None = None, cols: int = 6, rows: int = 17) -> list[Path]:
    cfg = load_config()
    prof = active_profile(cfg)
    if prof is None or region not in prof.regions:
        raise SystemExit(f"active profile has no region {region!r}")
    r = prof.regions[region]
    w = min(r.w, left) if left else r.w
    doc = load_views(session)
    views = [v for v in doc["views"] if v.get("frame_idx") is not None]
    out_dir = session / "ground_truth"
    out_dir.mkdir(exist_ok=True)
    label_h = 22
    tw, th = w, r.h + label_h
    per = cols * rows
    paths = []
    for page in range(math.ceil(len(views) / per)):
        sheet = np.full((rows * th, cols * tw, 3), 30, np.uint8)
        for k, v in enumerate(views[page * per:(page + 1) * per]):
            img = cv2.imread(str(session / "views" / f"view_{v['view_idx']:04d}.png"))
            gy, gx = divmod(k, cols)
            y0, x0 = gy * th, gx * tw
            cv2.putText(sheet, f"#{v['view_idx']}", (x0 + 4, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1,
                        cv2.LINE_AA)
            if img is not None:
                sheet[y0 + label_h:y0 + th, x0:x0 + tw] = img[r.y:r.y + r.h, r.x:r.x + w]
        p = out_dir / f"{region}_sheet_{page + 1:02d}.jpg"
        cv2.imwrite(str(p), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
        paths.append(p)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("region", nargs="?", default="stage")
    ap.add_argument("--left", type=int, default=None, help="only the leftmost PX pixels of the region")
    a = ap.parse_args()
    cfg = load_config()
    for p in make_sheets(cfg.sessions_dir / a.session, a.region, a.left):
        print(p)


if __name__ == "__main__":
    main()
