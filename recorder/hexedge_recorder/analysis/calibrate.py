"""Calibration profiles: screen regions, hex-grid homography, bench slots, colour samples, templates.

Every screen position, colour range and threshold used by recognition lives in
a profile (``data/calibration/<id>.json``) keyed by resolution and edited on
the Calibrate page. Nothing about TFT's UI layout is hard-coded.

Hex grid convention (geometry only; the ``cell_N`` numbering is defined in M4):

* Screen coordinates: ``row`` 0 is the bottom row on screen (closest to the
  camera), row 7 the top row; ``col`` 0 is the leftmost hex on screen. Both
  halves lie on one ground plane, so one homography covers all 8 rows.
* Canonical plane coordinates: ``x = col + 0.5 * shifted(row)``, ``y = row``.
  ``shifted_rows`` says whether odd or even rows sit half a hex to the right.
* The profile stores the image positions of the centres of 4 corner hexes
  (r0c0, r0c6, r3c0, r3c6). The user may fit the grid on either half and in
  either orientation; :func:`normalize_board` relabels it on save so the
  stored labels always follow the screen convention above.

Whose units are where (verified 2026-11-27, PBE):

* **Own board:** your units are on screen rows 0-3 (row 0 = your back row,
  next to your bench at the bottom).
* **Scouted board:** you see the other player's board **from the opposite
  side**: their units are on screen rows 4-7 and their bench runs along the
  top edge. A 3D camera can't mirror a scene, so this is a 180° rotation:
  owner cell = ``(7 - row, 6 - col)`` (:func:`owner_cell`).
* Benches: ``bench`` is the near bench (bottom; slot 1 = leftmost on screen).
  ``bench_far`` is the far bench (top; slot 1 = rightmost on screen, which is
  the owner's leftmost).
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field, model_validator

from ..config import AppConfig

PROFILE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
LABEL_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
COLS = 7
ROWS_PER_HALF = 4
ROW_PITCH = np.sqrt(3) / 2  # hex row spacing in units of hex width (pointy-top hexes)

#: Regions the Calibrate page offers. Recognition stages read them by name.
REGION_NAMES = (
    "stage", "player_list", "traits_panel", "own_hud", "shop", "augments", "augments_scouted",
    "scout_indicator", "owner_label", "bench_area",
)


class Rect(BaseModel):
    x: int
    y: int
    w: int = Field(gt=0)
    h: int = Field(gt=0)


class Pt(BaseModel):
    x: float
    y: float


class BoardGrid(BaseModel):
    r0c0: Pt
    r0c6: Pt
    r3c0: Pt
    r3c6: Pt
    shifted_rows: Literal["odd", "even"] = "odd"


class Bench(BaseModel):
    first: Pt
    last: Pt
    slots: int = Field(9, ge=1, le=12)
    estimated: bool = False  # derived by symmetry from the other bench; check it on a frame


class ColorSample(BaseModel):
    label: str
    x: int
    y: int
    bgr: list[int]
    hsv: list[int]      # OpenCV convention: H 0-179, S/V 0-255
    source: str = ""    # "<session>/<view>"


class Template(BaseModel):
    label: str
    file: str
    rect: Rect
    source: str = ""


class Profile(BaseModel):
    id: str
    resolution: list[int]                      # [width, height]
    created: str = ""
    updated: str = ""
    source: str = ""                           # session/view the profile was drawn on
    regions: dict[str, Rect] = Field(default_factory=dict)
    board: BoardGrid | None = None
    bench: Bench | None = None                 # near bench (bottom of the screen)
    bench_far: Bench | None = None             # far bench (top; the scouted player's bench)
    colors: list[ColorSample] = Field(default_factory=list)
    templates: list[Template] = Field(default_factory=list)
    segmentation: dict[str, float] = Field(default_factory=dict)  # SegmentParams overrides
    units: dict[str, float] = Field(default_factory=dict)         # units.UnitParams overrides (1440p pixels)
    notes: str = ""

    @model_validator(mode="after")
    def _normalize(self) -> "Profile":
        """Store the grid in screen convention and sort benches into near/far (idempotent)."""
        if self.board is None:
            return self
        self.board = normalize_board(self.board)
        near, far = None, None
        for b in (self.bench, self.bench_far):
            if b is None:
                continue
            side = bench_side(self.board, b)
            b = orient_bench(b, side)
            if side == "near":
                near = b if near is None or near.estimated else near
            else:
                far = b if far is None or far.estimated else far
        self.bench, self.bench_far = near, far
        return self


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------

def is_shifted(row: int, shifted_rows: str) -> bool:
    return (row % 2 == 1) if shifted_rows == "odd" else (row % 2 == 0)


def canonical(row: int, col: int, shifted_rows: str) -> tuple[float, float]:
    return col + (0.5 if is_shifted(row, shifted_rows) else 0.0), float(row)


def homography(grid: BoardGrid) -> np.ndarray:
    """3x3 matrix mapping canonical (x, y) -> image pixels."""
    src = np.float32([canonical(r, c, grid.shifted_rows) for r, c in ((0, 0), (0, 6), (3, 0), (3, 6))])
    dst = np.float32([[p.x, p.y] for p in (grid.r0c0, grid.r0c6, grid.r3c0, grid.r3c6)])
    return cv2.getPerspectiveTransform(src, dst)


def _project(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2)


def cell_centers(grid: BoardGrid, rows: int = 2 * ROWS_PER_HALF) -> list[dict]:
    """Image positions of all hex centres: ``[{row, col, x, y}]``."""
    H = homography(grid)
    rc = [(r, c) for r in range(rows) for c in range(COLS)]
    pts = _project(H, np.array([canonical(r, c, grid.shifted_rows) for r, c in rc]))
    return [{"row": r, "col": c, "x": float(x), "y": float(y)} for (r, c), (x, y) in zip(rc, pts)]


# pointy-top hex outline in canonical units (width 1, row pitch 1 -> vertical half-height 2/3)
_HEX = np.array([(0, -2 / 3), (0.5, -1 / 3), (0.5, 1 / 3), (0, 2 / 3), (-0.5, 1 / 3), (-0.5, -1 / 3)])


def cell_polygons(grid: BoardGrid, rows: int = 2 * ROWS_PER_HALF) -> list[dict]:
    """Hex outlines in image pixels: ``[{row, col, points: [[x, y] * 6]}]``."""
    H = homography(grid)
    out = []
    for r in range(rows):
        for c in range(COLS):
            cx, cy = canonical(r, c, grid.shifted_rows)
            poly = _project(H, _HEX + np.array([cx, cy]))
            out.append({"row": r, "col": c, "points": poly.round(1).tolist()})
    return out


def image_to_cell(grid: BoardGrid, x: float, y: float, rows: int = 2 * ROWS_PER_HALF) -> tuple[int, int, float]:
    """Nearest hex ``(row, col, distance)`` for an image point; distance in hex widths."""
    Hinv = np.linalg.inv(homography(grid))
    cx, cy = _project(Hinv, np.array([[x, y]]))[0]
    best = (0, 0, float("inf"))
    for r in range(rows):
        for c in range(COLS):
            px, py = canonical(r, c, grid.shifted_rows)
            d = float(np.hypot(cx - px, (cy - py) * ROW_PITCH))
            if d < best[2]:
                best = (r, c, d)
    return best


def normalize_board(grid: BoardGrid) -> BoardGrid:
    """Relabel a grid fitted upside down and/or mirrored so row 0 is the bottom row, col 0 the left.

    The 8-row grid maps onto itself under both flips, so the same hexes are
    kept and only their labels change. Each flip toggles the shifted-row parity.
    """
    H = homography(grid)

    def img(r: int, c: int) -> np.ndarray:
        return _project(H, np.array([canonical(r, c, grid.shifted_rows)]))[0]

    flip_v = (img(0, 0)[1] + img(0, 6)[1]) < (img(3, 0)[1] + img(3, 6)[1])   # row 0 drawn above row 3
    flip_h = img(0, 0)[0] > img(0, 6)[0]                                       # col 0 drawn right of col 6
    if not (flip_v or flip_h):
        return grid
    parity = grid.shifted_rows
    if flip_v != flip_h:
        parity = "even" if parity == "odd" else "odd"
    pts = {}
    for key, (r, c) in {"r0c0": (0, 0), "r0c6": (0, 6), "r3c0": (3, 0), "r3c6": (3, 6)}.items():
        x, y = canonical(r, c, parity)
        old = np.array([[6.5 - x if flip_h else x, 7.0 - y if flip_v else y]])
        px, py = _project(H, old)[0]
        pts[key] = Pt(x=round(float(px), 1), y=round(float(py), 1))
    return BoardGrid(**pts, shifted_rows=parity)


def _to_canonical(grid: BoardGrid, p: Pt) -> np.ndarray:
    return _project(np.linalg.inv(homography(grid)), np.array([[p.x, p.y]]))[0]


def bench_side(grid: BoardGrid, bench: Bench) -> Literal["near", "far"]:
    """``near`` if the bench lies below the board's middle on screen, else ``far``."""
    mid = Pt(x=(bench.first.x + bench.last.x) / 2, y=(bench.first.y + bench.last.y) / 2)
    return "far" if _to_canonical(grid, mid)[1] > 3.5 else "near"


def orient_bench(bench: Bench, side: str) -> Bench:
    """Near bench: slot 1 leftmost on screen. Far bench: slot 1 rightmost (the owner's leftmost)."""
    left_first = bench.first.x <= bench.last.x
    if (side == "near") != left_first:
        return bench.model_copy(update={"first": bench.last, "last": bench.first})
    return bench


def mirror_bench(grid: BoardGrid, bench: Bench) -> Bench:
    """Estimate the opposite bench by 180° symmetry of the board (marked ``estimated``)."""
    H = homography(grid)
    out = []
    for p in (bench.first, bench.last):
        x, y = _to_canonical(grid, p)
        px, py = _project(H, np.array([[6.5 - x, 7.0 - y]]))[0]
        out.append(Pt(x=round(float(px), 1), y=round(float(py), 1)))
    return Bench(first=out[0], last=out[1], slots=bench.slots, estimated=True)


def owner_cell(row: int, col: int, scouted: bool) -> tuple[int, int] | None:
    """Screen cell -> ``(row, col)`` from the board owner's point of view (row 0 = their back row).

    Own board: the owner's half is screen rows 0-3, unchanged. Scouted board: the
    owner's half is screen rows 4-7, seen from the opposite side (180°). Cells
    outside the owner's half return None.
    """
    if not scouted:
        return (row, col) if row < ROWS_PER_HALF else None
    if row < ROWS_PER_HALF:
        return None
    return 2 * ROWS_PER_HALF - 1 - row, COLS - 1 - col


def bench_slots(bench: Bench) -> list[dict]:
    """Bench slot centres, linearly interpolated between the first and last slot."""
    n = bench.slots
    out = []
    for i in range(n):
        t = i / (n - 1) if n > 1 else 0.0
        out.append({"slot": i + 1, "x": bench.first.x + t * (bench.last.x - bench.first.x),
                    "y": bench.first.y + t * (bench.last.y - bench.first.y)})
    return out


# ---------------------------------------------------------------------------
# storage
# ---------------------------------------------------------------------------

def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def profile_path(cfg: AppConfig, pid: str) -> Path:
    if not PROFILE_ID_RE.match(pid):
        raise ValueError("invalid profile id")
    return cfg.calibration_dir / f"{pid}.json"


def list_profiles(cfg: AppConfig) -> list[dict]:
    out = []
    if cfg.calibration_dir.exists():
        for p in sorted(cfg.calibration_dir.glob("*.json")):
            if p.stem == "active" or not PROFILE_ID_RE.match(p.stem):
                continue
            try:
                prof = Profile.model_validate_json(p.read_text(encoding="utf-8"))
            except ValueError:
                continue
            out.append({"id": prof.id, "resolution": prof.resolution, "updated": prof.updated,
                        "regions": sorted(prof.regions), "board": prof.board is not None,
                        "bench": prof.bench is not None, "bench_far": prof.bench_far is not None,
                        "colors": len(prof.colors), "templates": len(prof.templates)})
    return out


def load_profile(cfg: AppConfig, pid: str) -> Profile | None:
    p = profile_path(cfg, pid)
    if not p.exists():
        return None
    return Profile.model_validate_json(p.read_text(encoding="utf-8"))


def save_profile(cfg: AppConfig, prof: Profile) -> Profile:
    p = profile_path(cfg, prof.id)
    p.parent.mkdir(parents=True, exist_ok=True)
    old = load_profile(cfg, prof.id)
    prof.created = old.created if old and old.created else (prof.created or _now())
    prof.updated = _now()
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(prof.model_dump_json(indent=1), encoding="utf-8")
    tmp.replace(p)
    return prof


def active_profile_id(cfg: AppConfig) -> str | None:
    """``calibration.profile`` from config if set, else the one chosen on the Calibrate page."""
    if cfg.calibration.profile:
        return cfg.calibration.profile
    p = cfg.calibration_dir / "active.json"
    try:
        pid = json.loads(p.read_text(encoding="utf-8")).get("profile")
    except (OSError, ValueError):
        return None
    return pid if isinstance(pid, str) and PROFILE_ID_RE.match(pid) else None


def set_active_profile(cfg: AppConfig, pid: str) -> None:
    if load_profile(cfg, pid) is None:
        raise ValueError("unknown profile")
    cfg.calibration_dir.mkdir(parents=True, exist_ok=True)
    (cfg.calibration_dir / "active.json").write_text(json.dumps({"profile": pid}), encoding="utf-8")


def active_profile(cfg: AppConfig) -> Profile | None:
    pid = active_profile_id(cfg)
    return load_profile(cfg, pid) if pid else None


def templates_dir(cfg: AppConfig, pid: str) -> Path:
    profile_path(cfg, pid)  # validates id
    return cfg.calibration_dir / pid / "templates"


def save_template(cfg: AppConfig, pid: str, label: str, image: np.ndarray, rect: Rect, source: str) -> Template:
    """Crop ``rect`` from ``image`` and add it to profile ``pid`` as a template."""
    if not LABEL_RE.match(label):
        raise ValueError("label must be 1-40 chars of [A-Za-z0-9_-]")
    prof = load_profile(cfg, pid)
    if prof is None:
        raise ValueError("save the profile before adding templates")
    h, w = image.shape[:2]
    x0, y0 = max(0, rect.x), max(0, rect.y)
    x1, y1 = min(w, rect.x + rect.w), min(h, rect.y + rect.h)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("template rectangle is outside the image")
    d = templates_dir(cfg, pid)
    d.mkdir(parents=True, exist_ok=True)
    n = sum(1 for t in prof.templates if t.label == label) + 1
    name = f"{label}_{n:02d}.png"
    while (d / name).exists():
        n += 1
        name = f"{label}_{n:02d}.png"
    cv2.imwrite(str(d / name), image[y0:y1, x0:x1])
    t = Template(label=label, file=name, rect=Rect(x=x0, y=y0, w=x1 - x0, h=y1 - y0), source=source)
    prof.templates.append(t)
    save_profile(cfg, prof)
    return t
