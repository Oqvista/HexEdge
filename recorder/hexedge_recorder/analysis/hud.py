"""Stage 2: parse OCR lines of the HUD regions into structured values (pure functions, unit-tested).

Every parser takes ``OcrLine`` objects in full-image coordinates plus the
region rectangle, and returns plain dicts. The layout rules (what sits where in
a region) come from reading real PBE frames on 2026-11-27, not from guesses
about TFT. They use relative order and alignment of text, never absolute
pixel positions, so they survive resolution changes. Values carry a
``conf`` (the OCR confidence of the tokens used).
"""

from __future__ import annotations

import re
from statistics import median
from typing import Any, Iterable

from .ocr import OcrLine

MIN_CONF = 0.5
_ASCII_RE = re.compile(r"[A-Za-z0-9]")
_STAGE_RE = re.compile(r"(?<!\d)([1-9])\s*[-–—]\s*([1-9])(?!\d)")
_INT_RE = re.compile(r"^\D{0,2}?(\d{1,3})\D{0,2}$")
_FRAC_RE = re.compile(r"^([0-9Il|]{1,2})\s*/\s*([0-9Il|]{1,2})$")
_CHAIN_RE = re.compile(r"^[0-9Il|]{1,2}(\s*>\s*[0-9Il|]{1,2})+\s*>?$")
_LVL_RE = re.compile(r"L\s*v\s*l\W*(\d{1,2})", re.I)
_PCT_RE = re.compile(r"^\d{0,3}\s*%$")
_ALPHA2_RE = re.compile(r"[A-Za-z].*[A-Za-z]")


def clean(lines: Iterable[OcrLine], min_conf: float = MIN_CONF) -> list[OcrLine]:
    """Drop low-confidence lines and icon noise (PaddleOCR reads icons as stray CJK glyphs)."""
    out = []
    for ln in lines:
        t = ln.text.strip()
        if ln.conf < min_conf or not t or not _ASCII_RE.search(t):
            continue
        if sum(ord(c) > 0x2E7F for c in t) > len(t) / 3:
            continue
        out.append(OcrLine(text=t, conf=ln.conf, box=ln.box))
    return out


def _digits(s: str) -> str:
    """OCR digit confusions inside numeric tokens: I/l/| -> 1, O/o -> 0."""
    return s.translate(str.maketrans({"I": "1", "l": "1", "|": "1", "O": "0", "o": "0"}))


def as_int(text: str) -> int | None:
    """The integer in a numeric token, tolerating OCR confusions.

    A token needs a real digit, or must be at most 2 characters of confusable
    letters only ("I" -> 1, "O" -> 0). Without that rule, names became numbers
    via the O/l/I mapping: on ``20261127-204440`` (2026-11-28), 249 tokens such
    as the traits "Rock" and "Collab" and the champions "Zoe" and "Olaf" read
    as 0, 11 or 1.
    """
    t = text.strip()
    if not any(c.isdigit() for c in t) and not (len(t) <= 2 and all(c in "IlOo|" for c in t)):
        return None
    m = _INT_RE.match(_digits(t))
    return int(m.group(1)) if m else None


def is_name(text: str) -> bool:
    return bool(_ALPHA2_RE.search(text))


# ---------------------------------------------------------------------------
# stage
# ---------------------------------------------------------------------------

def parse_stage(lines: list[OcrLine]) -> dict[str, Any]:
    """``{"stage": "X-Y" | None, "conf", "timer": int | None}`` from the stage region."""
    ls = sorted(clean(lines, 0.3), key=lambda ln: ln.x0)
    stage, conf, sx = None, 0.0, None
    for ln in ls:
        m = _STAGE_RE.search(ln.text)
        if m:
            stage, conf, sx = f"{m.group(1)}-{m.group(2)}", ln.conf, ln.x1
            break
    timer = None
    if sx is not None:
        nums = [(ln, as_int(ln.text)) for ln in ls if ln.x0 > sx and len(_digits(ln.text).strip("^ ")) <= 3]
        nums = [(ln, n) for ln, n in nums if n is not None and n <= 120]
        if nums:
            timer = nums[-1][1]
    return {"stage": stage, "conf": round(conf, 3), "timer": timer}


def stage_key(s: str) -> tuple[int, int]:
    a, b = s.split("-")
    return int(a), int(b)


def smooth_stages(raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Make stages monotonic over time (stages only go forward).

    ``raw`` is a time-ordered list of ``{"stage", "conf"}``. The heaviest
    non-decreasing subsequence (weighted by confidence) is kept as ``ocr``;
    the other views get the stage of their neighbours, marked ``inferred``
    (``ambiguous`` when the neighbours disagree).
    """
    n = len(raw)
    keys = [stage_key(r["stage"]) if r.get("stage") else None for r in raw]
    weight = [max(r.get("conf") or 0.0, 1e-3) for r in raw]
    best = [0.0] * n
    prev = [-1] * n
    for i in range(n):
        if keys[i] is None:
            continue
        best[i] = weight[i]
        for j in range(i):
            if keys[j] is not None and keys[j] <= keys[i] and best[j] + weight[i] > best[i]:
                best[i] = best[j] + weight[i]
                prev[i] = j
    keep: set[int] = set()
    if any(k is not None for k in keys):
        i = max((i for i in range(n) if keys[i] is not None), key=lambda i: best[i])
        while i != -1:
            keep.add(i)
            i = prev[i]
    out = []
    kept = sorted(keep)
    for i in range(n):
        if i in keep:
            out.append({"stage": raw[i]["stage"], "conf": raw[i]["conf"], "source": "ocr"})
            continue
        before = [k for k in kept if k < i]
        after = [k for k in kept if k > i]
        b = raw[before[-1]]["stage"] if before else None
        a = raw[after[0]]["stage"] if after else None
        if b and a and b == a:
            out.append({"stage": b, "conf": 0.9, "source": "inferred"})
        elif b or a:
            out.append({"stage": b or a, "conf": 0.5, "source": "inferred" if not (a and b) else "ambiguous"})
        else:
            out.append({"stage": None, "conf": 0.0, "source": "missing"})
    return out


def assign_phases(items: list[dict[str, Any]], jump: int = 3) -> list[str]:
    """``planning`` / ``combat`` / ``unknown`` per view from the round timer.

    ``items`` is time-ordered ``{"stage", "timer"}``. The timer counts down in
    both phases; within one stage an upward jump marks the start of the next
    phase (planning, then combat), verified on PBE footage 2026-11-27 (e.g.
    1-3: 8, 6, 5, 4, 2, 1, then 4, 3). If only one countdown is seen in a stage,
    the phase can't be told and stays ``unknown``.
    """
    phases = ["unknown"] * len(items)
    i = 0
    while i < len(items):
        j = i
        while j < len(items) and items[j].get("stage") == items[i].get("stage"):
            j += 1
        seg, last, segs = 0, None, []
        for k in range(i, j):
            t = items[k].get("timer")
            if t is not None and last is not None and t >= last + jump:
                seg += 1
            if t is not None:
                last = t
            segs.append(seg)
        if seg >= 1:
            for k, s in zip(range(i, j), segs):
                phases[k] = "planning" if s == 0 else "combat"
        i = j
    return phases


def group_rounds(stages: list[str | None]) -> list[dict[str, Any]]:
    """Consecutive runs of the same stage -> ``[{"stage", "views": [i, ...]}]``."""
    rounds: list[dict[str, Any]] = []
    for i, s in enumerate(stages):
        if rounds and rounds[-1]["stage"] == s:
            rounds[-1]["views"].append(i)
        else:
            rounds.append({"stage": s, "views": [i]})
    return rounds


# ---------------------------------------------------------------------------
# player list
# ---------------------------------------------------------------------------

_TOAST_RE = re.compile(r"^level\s*\d+\s*!?$", re.I)


def parse_player_list(lines: list[OcrLine]) -> dict[str, Any]:
    """Rows top-to-bottom: ``{"rows": [{"name"|None, "hp", "level", "y", "self", "conf"}], "row_h"}``.

    Each opponent row is a name plate with an HP badge to its right and a
    level digit under the portrait. Your own row has no name, only a large HP
    number (about 1.5x the height of name text).
    """
    ls = clean(lines)
    names = [ln for ln in ls if is_name(ln.text) and as_int(ln.text) is None]
    nums = [(ln, as_int(ln.text)) for ln in ls if as_int(ln.text) is not None]
    if not names:
        return {"rows": [], "row_h": None}
    name_h = median(ln.h for ln in names)
    ys = sorted(ln.cy for ln in names)
    gaps = [b - a for a, b in zip(ys, ys[1:]) if b - a > name_h]
    row_h = median(gaps) if gaps else 3 * name_h
    rows: list[dict[str, Any]] = []
    used: set[int] = set()
    named_hp: list[float] = []                  # x of the HP badges beside names (the badge column)
    for nm in sorted(names, key=lambda ln: ln.cy):
        cand = [(i, ln, v) for i, (ln, v) in enumerate(nums)
                if i not in used and abs(ln.cy - nm.cy) < 0.35 * row_h and ln.x0 > nm.x1 - 2 and v <= 200]
        hp, hp_x1 = None, None
        text = nm.text
        cand.sort(key=lambda c: c[1].x0)
        # a number right after the name, almost touching it, is part of the name: "T G T12" read as "TG" + "T12"
        # (2026-12-01: the "12" had been taken for the HP and the real HP badge, 17 px further, became a row of
        # its own); the HP badge sits about 17 px right of the name
        while len(cand) > 1 and cand[0][1].x0 - nm.x1 < 0.5 * max(nm.h, 1):
            j, part, _ = cand.pop(0)
            used.add(j)
            text = f"{text} {part.text}"
        if cand:
            i, ln, v = cand[0]
            used.add(i)
            named_hp.append(ln.x0)
            hp, hp_x1 = v, round(ln.x1, 1)
        toast = bool(_TOAST_RE.match(text.strip()))         # "Level 6!" covers that player's name for a moment
        rows.append({"name": None if toast else text, "hp": hp, "level": None, "y": round(nm.cy, 1),
                     "self": False, "conf": round(nm.conf, 3), "hp_x1": hp_x1})
    # own row: a tall number with no name at its height
    for i, (ln, v) in enumerate(nums):
        if i in used or v > 200 or ln.h < 1.3 * name_h:
            continue
        if all(abs(r["y"] - ln.cy) > 0.35 * row_h for r in rows):
            rows.append({"name": None, "hp": v, "level": None, "y": round(ln.cy, 1), "self": True,
                         "conf": round(ln.conf, 3)})
            used.add(i)
            break
    # opponents whose names OCR can't read (Korean, Chinese... the model reads Latin script only; user report
    # 2026-11-30: 2 of 8 rows were dropped, so the scout macro stopped 2 boards short): an HP badge in the
    # column of the other rows' badges, at a height with no row yet, is a row with an unknown name
    if named_hp:
        col = median(named_hp)
        for i, (ln, v) in enumerate(nums):
            if i in used or v > 200 or abs(ln.x0 - col) > 45 or ln.h >= 1.3 * name_h:
                continue
            if all(abs(r["y"] - ln.cy) > 0.35 * row_h for r in rows):
                rows.append({"name": None, "hp": v, "level": None, "y": round(ln.cy, 1), "self": False,
                             "conf": round(ln.conf, 3), "hp_x1": round(ln.x1, 1)})
                used.add(i)
    # level digit: small number just below a row, right of its HP (under the portrait)
    for r in rows:
        below = [(i, ln, v) for i, (ln, v) in enumerate(nums)
                 if i not in used and v <= 10 and 0.1 * row_h < ln.cy - r["y"] < 0.6 * row_h]
        if below:
            i, ln, v = max(below, key=lambda c: c[1].x0)
            used.add(i)
            r["level"] = v
    rows.sort(key=lambda r: r["y"])
    return {"rows": rows, "row_h": round(row_h, 1)}


def parse_player_list_du(lines: list[OcrLine]) -> dict[str, Any]:
    """Double Up's player list (2026-12-05, verified on ``20261205-142149``): four teams of two. Each team has ONE
    HP badge (the team's shared HP) between its two names; every player has a level badge on the portrait's
    right, above it for the upper teammate and below it for the lower one; your own name has no row of its own
    (it's a normal name, gold while you scout). Rows: ``{"name", "hp" (team HP), "level", "y", "team" (1.. top
    to bottom), "team_y" (the badge's y), "team_badge_h", "box", "self": False, "conf"}``. A team badge with only
    one readable name beside it gets a nameless row for the other teammate.
    """
    ls = clean(lines)
    names = [ln for ln in ls if is_name(ln.text) and as_int(ln.text) is None and not _TOAST_RE.match(ln.text.strip())]
    nums = [(ln, as_int(ln.text)) for ln in ls if as_int(ln.text) is not None]
    if not names:
        return {"rows": [], "row_h": None, "mode": "double_up"}
    name_h = median(ln.h for ln in names)
    name_x1 = median(ln.x1 for ln in names)
    ys = sorted(ln.cy for ln in names)
    gaps = [b - a for a, b in zip(ys, ys[1:]) if b - a > 2 * name_h]
    pitch = median(gaps) if gaps else 4.5 * name_h
    # team HP badges: numbers right of the names, left of the level badges; level badges: the right-most column
    xs = sorted(ln.x0 for ln, v in nums)
    lvl_x = max(xs) if xs else 0.0
    badges = [(ln, v) for ln, v in nums if v <= 200 and ln.x0 > name_x1 - 5 and ln.x0 < lvl_x - 25]
    levels = [(ln, v) for ln, v in nums if 1 <= v <= 10 and ln.x0 >= lvl_x - 25]
    # a 3★ banner covers a row: the champion's name in big letters, the player's name small above it -> keep the
    # smaller text of two on one row (view 120 of the reference game: "Gragas" over "...AutumnLeaf")
    keep: list[OcrLine] = []
    for ln in sorted(names, key=lambda n: n.cy):
        if keep and abs(ln.cy - keep[-1].cy) < 0.4 * pitch and max(ln.h, keep[-1].h) > 1.15 * min(ln.h, keep[-1].h):
            if ln.h < keep[-1].h:
                keep[-1] = ln
            continue
        keep.append(ln)
    rows: list[dict[str, Any]] = []
    for ln in keep:
        rows.append({"name": ln.text, "hp": None, "level": None, "y": round(ln.cy, 1), "self": False,
                     "conf": round(ln.conf, 3), "team": None, "team_y": None, "team_badge_h": None,
                     "box": [round(ln.x0, 1), round(ln.y0, 1), round(ln.x1, 1), round(ln.y1, 1)]})
    for t, (b, v) in enumerate(sorted(badges, key=lambda x: x[0].cy), start=1):
        # 0.9 pitch: a "Level 4!" toast pushes the name up (87 px from the badge); the next team is ~1.6 away
        above = [r for r in rows if r["team"] is None and 0 < b.cy - r["y"] < 0.9 * pitch]
        below = [r for r in rows if r["team"] is None and 0 < r["y"] - b.cy < 0.9 * pitch]
        mates = ([max(above, key=lambda r: r["y"])] if above else []) + ([min(below, key=lambda r: r["y"])] if below else [])
        for side, r in (("up", above), ("down", below)):
            if not r:               # a teammate whose name OCR can't read
                mates.append({"name": None, "hp": None, "level": None, "self": False, "conf": 0.0, "box": None,
                              "y": round(b.cy + (-0.5 if side == "up" else 0.5) * pitch, 1), "team": None,
                              "team_y": None, "team_badge_h": None})
                rows.append(mates[-1])
        for r in mates:
            r.update(hp=v, team=t, team_y=round(b.cy, 1), team_badge_h=round(b.h, 1))
    # a name pushed further away (a toast, a banner) left a nameless stand-in beside it: it's that teammate
    for r in [r for r in rows if r["team"] is None and r["name"]]:
        near = [s for s in rows if s["team"] is not None and s["name"] is None and abs(s["y"] - r["y"]) < 0.6 * pitch]
        if near:
            s = min(near, key=lambda s: abs(s["y"] - r["y"]))
            s.update(name=r["name"], conf=r["conf"], box=r["box"], y=r["y"])
            rows.remove(r)
    used: set[int] = set()
    for r in sorted(rows, key=lambda r: r["y"]):
        cand = [(i, ln, v) for i, (ln, v) in enumerate(levels) if i not in used and abs(ln.cy - r["y"]) < 0.45 * pitch]
        if cand:
            i, ln, v = min(cand, key=lambda c: abs(c[1].cy - r["y"]))
            used.add(i)
            r["level"] = v
    rows.sort(key=lambda r: r["y"])
    return {"rows": rows, "row_h": round(pitch / 2, 1), "mode": "double_up"}


# ---------------------------------------------------------------------------
# own HUD
# ---------------------------------------------------------------------------

#: Shop odds (%, 1- to 5-cost) per level, Set 19 PBE: every complete read in your 9 games agreed per level
#: (2026-11-30; level 1 = 2). OCR often misses one value (a "0%" most of all: 22 of 34 reads at level 4), so the
#: odds come from the level, and a complete read whose level wasn't read gives the level.
SHOP_ODDS: dict[int, tuple[int, int, int, int, int]] = {
    1: (100, 0, 0, 0, 0), 2: (100, 0, 0, 0, 0), 3: (75, 25, 0, 0, 0), 4: (55, 30, 15, 0, 0), 5: (45, 33, 20, 2, 0),
    6: (30, 40, 25, 5, 0), 7: (16, 30, 43, 10, 1), 8: (15, 20, 32, 30, 3), 9: (10, 17, 25, 33, 15),
    10: (5, 10, 20, 40, 25)}


def complete_odds(out: dict[str, Any]) -> dict[str, Any]:
    """Fill ``odds`` from the level (``odds_source`` "ocr" if the read agrees, else "level"); set the level from a
    complete odds read when it wasn't read (``level_source`` "odds"). ``odds_read`` keeps what OCR saw."""
    read = list(out.get("odds") or [])
    out["odds_read"] = read
    out["level_source"] = "ocr" if out.get("level") is not None else None
    if out.get("level") is None and len(read) == 5:
        levels = [lv for lv, od in SHOP_ODDS.items() if list(od) == read]
        if levels and len({SHOP_ODDS[lv] for lv in levels}) == 1 and len(levels) == 1:
            out["level"], out["level_source"] = levels[0], "odds"
    table = SHOP_ODDS.get(out.get("level"))          # type: ignore[arg-type]
    if table is not None:
        out["odds"] = list(table)
        out["odds_source"] = "ocr" if read == list(table) else "level"
    else:
        out["odds"] = read if len(read) == 5 else []
        out["odds_source"] = "ocr" if len(read) == 5 else None
    return out


def parse_own_hud(lines: list[OcrLine]) -> dict[str, Any]:
    """Level, XP, shop odds, gold and streak from the strip above the shop (own board only)."""
    ls = sorted(clean(lines, 0.4), key=lambda ln: ln.x0)
    out: dict[str, Any] = {"level": None, "xp": None, "xp_max": None, "odds": [], "gold": None, "streak": None}
    confs = []
    lvl_x = xp_x = None
    for ln in ls:
        m = _LVL_RE.search(ln.text)
        if m and out["level"] is None:
            out["level"], lvl_x = int(m.group(1)), ln.x1
            confs.append(ln.conf)
            continue
        m = _FRAC_RE.match(ln.text.replace(" ", "")) or re.match(r"^(\d{1,3})\s*/\s*(\d{1,3})$", _digits(ln.text))
        if m and out["xp"] is None and (lvl_x is None or ln.x0 > lvl_x):
            out["xp"], out["xp_max"], xp_x = int(_digits(m.group(1))), int(_digits(m.group(2))), ln.x1
            confs.append(ln.conf)
    pcts = [ln for ln in ls if _PCT_RE.match(ln.text.replace(" ", ""))]
    out["odds"] = [int(p.text.replace("%", "").strip() or 0) for p in pcts if p.text.replace("%", "").strip().isdigit()]
    start = max([p.x1 for p in pcts] + [xp_x or 0])
    after = [(ln, as_int(ln.text)) for ln in ls if ln.x0 > start and as_int(ln.text) is not None]
    if after:
        g, gv = after[0]
        if gv <= 300:
            out["gold"] = gv
            confs.append(g.conf)
            if len(after) > 1:
                s, sv = after[1]
                if s.x0 - g.x1 < 6 * max(g.h, 1) and sv <= 50:   # real frames: ~4.5 text heights apart
                    out["streak"] = sv
    if out["level"] is not None and not 1 <= out["level"] <= 11:
        out["level"] = None
    if out["xp"] is not None and out["xp_max"] and out["xp"] > out["xp_max"]:
        out["xp"] = out["xp_max"] = None
    out["conf"] = round(min(confs), 3) if confs else 0.0
    return complete_odds(out)


# ---------------------------------------------------------------------------
# traits panel
# ---------------------------------------------------------------------------

_DETAIL_JUNK = re.compile(r"[^0-9Il|/>]")


def _detail(text: str) -> tuple[str, int | None] | None:
    """``("n/m", n)`` or ``("2>4>6", None)`` from a trait detail line, tolerating OCR noise.

    Seen on real frames: "I/1" (1/1), "1★/3★" (1/3), and "113" where the slash was read as a 1.
    """
    t = _DETAIL_JUNK.sub("", text.replace(" ", ""))
    m = _FRAC_RE.match(t)
    if m:
        return f"{_digits(m.group(1))}/{_digits(m.group(2))}", int(_digits(m.group(1)))
    if _CHAIN_RE.match(t):
        return _digits(t).rstrip(">"), None
    m = re.match(r"^([0-9])1([0-9])$", _digits(t)) if len(text.strip()) == 3 else None
    if m and int(m.group(1)) <= int(m.group(2)):
        return f"{m.group(1)}/{m.group(2)}", int(m.group(1))
    return None


def parse_traits(lines: list[OcrLine]) -> list[dict[str, Any]]:
    """``[{"name", "count", "active", "detail", "conf"}]`` top to bottom.

    Layout (real PBE frames, 2026-11-27): each row has the trait name and a
    detail line under it ("1/3", or the breakpoints "2>4>6"). **Active** traits
    have the name indented, with the unit count in a small hex right before it.
    A big trait icon sits further left; OCR reads it as junk or even as a
    confident digit, so only a digit right next to the name counts.
    """
    ls = clean(lines)
    names = sorted((ln for ln in ls if is_name(ln.text) and _detail(ln.text) is None), key=lambda ln: ln.cy)
    if not names:
        return []
    nh = median(ln.h for ln in names)
    base_x = min(ln.x0 for ln in names)
    details = [(ln, _detail(ln.text)) for ln in ls if _detail(ln.text)]
    digits = [(ln, as_int(ln.text)) for ln in ls if as_int(ln.text) is not None and _detail(ln.text) is None]
    out = []
    used: set[int] = set()
    for nm in names:
        d = [(ln, v) for ln, v in details if 0 < ln.cy - nm.cy < 2.2 * nh and ln.x0 < nm.x1 and ln.x1 > nm.x0 - nh]
        detail, count = (d[0][1] if d else (None, None))
        active = nm.x0 - base_x > 0.8 * nh
        icon = [(id(ln), ln, v) for ln, v in digits
                if id(ln) not in used and v <= 15 and ln.x1 <= nm.x0 + 2 and nm.x0 - ln.x0 < 1.8 * nh
                and -0.5 * nh < ln.cy - nm.cy < 1.5 * nh]
        if active and icon:
            k, ln, v = min(icon, key=lambda c: nm.x0 - c[1].x1)
            used.add(k)
            count = v
        out.append({"name": nm.text, "count": count, "active": active, "detail": detail, "conf": round(nm.conf, 3)})
    return out


# ---------------------------------------------------------------------------
# shop
# ---------------------------------------------------------------------------

def parse_shop(lines: list[OcrLine], region: tuple[int, int, int, int], cards: int = 5) -> list[dict[str, Any] | None]:
    """5 cards: ``{"name", "cost", "traits": [...], "conf"}`` or None for an empty/sold slot.

    Card layout (verified on own-board frames): trait names stacked on the
    left of the art, the champion name at the bottom left and the gold cost
    at the bottom right.
    """
    x, y, w, h = region
    ls = clean(lines)
    out: list[dict[str, Any] | None] = []
    for k in range(cards):
        cx0, cx1 = x + k * w / cards, x + (k + 1) * w / cards
        inside = [ln for ln in ls if cx0 <= ln.cx < cx1]
        words = [ln for ln in inside if is_name(ln.text)]
        if not words:
            out.append(None)
            continue
        name = max(words, key=lambda ln: ln.cy)
        cost_c = [(ln, as_int(ln.text)) for ln in inside if as_int(ln.text) is not None and abs(ln.cy - name.cy) < name.h
                  and ln.x0 > name.x1]
        cost = cost_c[0][1] if cost_c and 1 <= cost_c[0][1] <= 6 else None
        traits = [ln.text for ln in sorted(words, key=lambda ln: ln.cy) if ln is not name and ln.cy < name.y0]
        out.append({"name": name.text, "cost": cost, "traits": traits, "conf": round(name.conf, 3)})
    return out
