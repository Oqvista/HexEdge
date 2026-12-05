"""Stage 3: whose board is on screen (own vs scouted, and which player), with a confidence.

Signals (verified on PBE footage 2026-11-27, see README "Verified UI facts"):

1. **Scouting button**: a fixed blue button (region ``scout_indicator``) shows
   only while scouting. It looks identical on every scouted view, so the most
   typical crop of a session (the medoid) *is* the button, and similarity to it
   separates scouted from own views. No colour thresholds are hard-coded.
2. **Player-list highlight**: the scouted player's row gets a gold portrait
   ring and a gold arrow at the right edge; other opponents have red rings.
3. **Cycle position**: within a burst of ``next_board`` presses, the k-th press
   shows the k-th opponent in list order; the press after the last opponent
   returns to your own board. Which list order the game uses is not verified,
   so both variants are tested against the highlight and the better one is used.
4. **Round consistency**: each opponent appears at most once per burst.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

import cv2
import numpy as np
from rapidfuzz import fuzz

BURST_GAP_S = 5.0
GOLD_LO = np.array([15, 90, 150], np.uint8)    # OpenCV HSV, gold/yellow portrait ring + arrow
GOLD_HI = np.array([35, 255, 255], np.uint8)


# ---------------------------------------------------------------------------
# scouting button
# ---------------------------------------------------------------------------

def _feature(crop: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    v = cv2.resize(g, (64, 24), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    v -= v.mean()
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else v


def scout_feature(crop: np.ndarray) -> np.ndarray:
    """Normalised feature of a ``scout_indicator`` crop (for :func:`scout_split`)."""
    return _feature(crop)


def scout_split(F: np.ndarray) -> tuple[list[float], float, bool]:
    """Similarity of each feature row to the most typical one (the medoid), a split threshold,
    and whether a clear gap separated the two groups (False = fallback threshold 0.6)."""
    S = F @ F.T
    medoid = int(np.argmax(S.sum(axis=1)))
    scores = S[medoid].astype(float)
    s = np.sort(scores)
    lo, hi = 0.2, 0.95
    gaps = [(s[i + 1] - s[i], (s[i + 1] + s[i]) / 2) for i in range(len(s) - 1) if lo <= (s[i] + s[i + 1]) / 2 <= hi]
    separated = bool(gaps) and max(gaps)[0] > 0.1
    thr = max(gaps)[1] if separated else 0.6
    return [round(float(x), 4) for x in scores], round(float(thr), 4), separated


def scout_scores(crops: Sequence[np.ndarray]) -> tuple[list[float], float]:
    """Similarity of each crop to the session's most typical crop, and a split threshold."""
    if not crops:
        return [], 0.5
    scores, thr, _ = scout_split(np.stack([_feature(c) for c in crops]))
    return scores, thr


# ---------------------------------------------------------------------------
# highlighted row
# ---------------------------------------------------------------------------

#: The gold arrow sits in the right-most strip of the player-list region (from this fraction of its width).
ARROW_X0 = 0.93


def highlight_scores(img: np.ndarray, region: tuple[int, int, int, int], rows: list[dict[str, Any]],
                     row_h: float | None, scale: float = 1.0) -> list[float | None]:
    """Fraction of gold pixels in the arrow strip at the right edge of each opponent row (None for your row).

    Verified on ``20261127-204440`` (2026-11-28): every row has gold in its
    portrait area (HP-badge border, portrait rim, yellow portrait art), so the
    portrait band scored 0.04-0.10 on every row and found the highlight on only
    22 of 168 scouted views. The arrow next to the highlighted row is the only
    gold in the strip: median margin 0.17 over the next row, under 0.05 on 6 of
    168 views (all of them rows whose "name" was a tooltip, not a player).

    ``scale`` maps full-resolution coordinates to ``img`` (0.5 for a half-size image).
    """
    x, y, w, h = (int(round(v * scale)) for v in region)
    rh = (row_h or h / 8) * scale
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    out: list[float | None] = []
    for r in rows:
        if r.get("self"):
            out.append(None)
            continue
        cy = r["y"] * scale
        y0, y1 = int(max(y, cy - 0.45 * rh)), int(min(y + h, cy + 0.45 * rh))
        x0, x1 = int(x + ARROW_X0 * w), int(x + w)
        band = hsv[y0:y1, x0:x1]
        if band.size == 0:
            out.append(0.0)
            continue
        mask = cv2.inRange(band, GOLD_LO, GOLD_HI)
        out.append(round(float((mask > 0).mean()), 4))
    return out


def pick_highlight(scores: list[float | None], min_frac: float = 0.06,
                   min_margin: float = 0.05) -> tuple[int | None, float]:
    """Index of the highlighted row and a margin-based confidence (0..1).

    The best row needs at least ``min_frac`` gold and ``min_margin`` more than the next row.
    """
    vals = [(s, i) for i, s in enumerate(scores) if s is not None]
    if not vals:
        return None, 0.0
    vals.sort(reverse=True)
    best, i = vals[0]
    second = vals[1][0] if len(vals) > 1 else 0.0
    margin = best - second
    if best < min_frac or margin < min_margin:
        return None, 0.0
    conf = min(1.0, 0.5 + 0.5 * min(1.0, margin / 0.12))
    return i, round(conf, 3)


# ---------------------------------------------------------------------------
# Double Up (2026-12-05, verified on 20261205-142149 against 4 ranked games)
# ---------------------------------------------------------------------------

#: the coloured team brackets right of the portraits, as a fraction of the player-list region's width (1440p:
#: x 2541-2546 of 2164 + 395). Share of the list's height in vivid runs of 40+ px (S > 150, V > 120): Double Up
#: median 0.35 (0 on carousel and end screens); 0 on every view of 5 ranked games (other art there is duller or
#: shorter).
BRACKET_X = (0.955, 0.967)
DU_MIN_FRAC = 0.08
BRACKET_RUN_PX = 40
#: portrait centre in Double Up rows: 299 px right of the region's left edge (1440p), 4 px below the name
DU_PORTRAIT_X = 299 / 395
DU_PORTRAIT_DY = 4
DU_PORTRAIT_R = 18
#: team bracket hues (OpenCV H 0..180): the four Double Up team colours
TEAM_HUES = (("yellow", 25), ("cyan", 93), ("purple", 136), ("pink", 160))
_EYE: np.ndarray | None = None


def _eye_template() -> np.ndarray | None:
    """The "being scouted" eye drawn over a portrait in Double Up (40×40 px at 1440p, grey)."""
    global _EYE
    if _EYE is None:
        from pathlib import Path

        p = Path(__file__).parent / "assets" / "du_eye.png"
        _EYE = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) if p.exists() else np.zeros((0, 0), np.uint8)
    return _EYE if _EYE.size else None


def _bracket_strip(img: np.ndarray, region: tuple[int, int, int, int], scale: float) -> tuple[np.ndarray, int, int]:
    x, y, w, h = region
    x0, x1 = int((x + BRACKET_X[0] * w) * scale), int(round((x + BRACKET_X[1] * w) * scale))
    y0, y1 = int(y * scale), int((y + h) * scale)
    return img[y0:y1, x0:max(x1, x0 + 1)], y0, x0


def double_up_score(img: np.ndarray, region: tuple[int, int, int, int], scale: float = 1.0) -> float:
    """Share of the list's height covered by the vivid team-bracket strip (Double Up ~0.35, standard 0)."""
    strip, _, _ = _bracket_strip(img, region, scale)
    if strip.size == 0:
        return 0.0
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    on = ((hsv[..., 1] > 150) & (hsv[..., 2] > 120)).mean(axis=1) > 0.5
    min_run = BRACKET_RUN_PX * scale
    covered = n = 0
    for v in [*on.tolist(), False]:
        if v:
            n += 1
            continue
        if n >= min_run:
            covered += n
        n = 0
    return round(covered / len(on), 4)


def team_colour(img: np.ndarray, region: tuple[int, int, int, int], y: float, scale: float = 1.0) -> str | None:
    """The bracket colour beside a team's HP badge (``y`` full-resolution): yellow / cyan / purple / pink."""
    strip, y0, _ = _bracket_strip(img, region, scale)
    cy = int(y * scale) - y0
    half = max(2, int(12 * scale))
    band = strip[max(0, cy - half):cy + half]
    if band.size == 0:
        return None
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    px = hsv[(hsv[:, 1] > 90) & (hsv[:, 2] > 60)]
    if len(px) < 4:
        return None
    hue = float(np.median(px[:, 0]))
    name, h0 = min(TEAM_HUES, key=lambda t: min(abs(hue - t[1]), 180 - abs(hue - t[1])))
    return name if min(abs(hue - h0), 180 - abs(hue - h0)) <= 18 else None


def gold_name(img: np.ndarray, box: list[float] | None, scale: float = 1.0) -> float | None:
    """Share of the bright text pixels in a name box that are gold: your own name while you scout (1.0; others 0)."""
    if not box:
        return None
    x0, y0, x1, y1 = (int(v * scale) for v in box)
    crop = img[max(0, y0):y1, max(0, x0):x1]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    bright = hsv[hsv[:, 2] > 140]
    if len(bright) < 6:
        return None
    return round(float(((bright[:, 0] >= 12) & (bright[:, 0] <= 32) & (bright[:, 1] > 70)).mean()), 3)


def du_portrait(img: np.ndarray, region: tuple[int, int, int, int], y: float, scale: float = 1.0
                ) -> tuple[float, float] | None:
    """(eye match 0..1, mean brightness) of the portrait in the Double Up row at ``y``."""
    x, _, w, h = region
    s = scale * h / 929.0 if h else scale          # templates are 1440p: the profile's list is 929 px tall there
    cx, cy = (x + DU_PORTRAIT_X * w) * scale, (y + DU_PORTRAIT_DY) * scale
    r, pad = DU_PORTRAIT_R * s, 12 * s
    x0, y0, x1, y1 = int(cx - r - pad), int(cy - r - pad), int(cx + r + pad), int(cy + r + pad)
    if x0 < 0 or y0 < 0 or x1 > img.shape[1] or y1 > img.shape[0]:
        return None
    win = img[y0:y1, x0:x1]
    core = img[int(cy - r):int(cy + r), int(cx - r):int(cx + r)]
    v = float(cv2.cvtColor(core, cv2.COLOR_BGR2HSV)[..., 2].mean()) if core.size else 0.0
    t = _eye_template()
    ncc = 0.0
    if t is not None:
        size = max(8, int(round(t.shape[0] * s)))
        tt = cv2.resize(t, (size, size), interpolation=cv2.INTER_AREA) if size != t.shape[0] else t
        g = cv2.cvtColor(win, cv2.COLOR_BGR2GRAY)
        if g.shape[0] >= size and g.shape[1] >= size:
            ncc = float(cv2.matchTemplate(g, tt, cv2.TM_CCOEFF_NORMED).max())
    return round(ncc, 3), round(v, 1)


#: pick_highlight thresholds for :meth:`DoubleUp.highlight` (scouted 1.1-2.0, others <= 0.35 on the reference game)
DU_PICK = (0.6, 0.3)


def row_portrait(img: np.ndarray, region: tuple[int, int, int, int], r: dict[str, Any], scale: float,
                 double_up: bool = False) -> np.ndarray | None:
    """:func:`portrait_feature` of a player-list row, standard or Double Up layout."""
    if double_up:
        x = region[0] + DU_PORTRAIT_X * region[2]
        return portrait_feature(img, region, r["y"] + DU_PORTRAIT_DY, scale, x - PORTRAIT_DX)
    return portrait_feature(img, region, r["y"], scale, r.get("hp_x1"))


class DoubleUp:
    """Game-long Double Up facts (2026-12-05): whether this game is Double Up (bracket strip vote), your own name
    (gold while you scout; on your own board it's white, so it's learned from scouting views), and each player's
    usual portrait brightness (the scouted portrait darkens under an eye)."""

    def __init__(self) -> None:
        self.votes: list[bool] = []
        self.self_votes: Counter = Counter()
        self.bright: dict[str, list[float]] = {}
        self.colours: dict[str, Counter] = {}       # player -> team colour votes (a scouted team's bracket goes gold)

    def vote(self, score: float | None) -> bool:
        if score is not None:
            self.votes = (self.votes + [score >= DU_MIN_FRAC])[-15:]
        return self.active

    @property
    def active(self) -> bool:
        return bool(self.votes) and sum(self.votes) * 2 > len(self.votes)

    @property
    def self_name(self) -> str | None:
        top = self.self_votes.most_common(1)
        return top[0][0] if top and top[0][1] >= 1 else None

    def mark(self, img: np.ndarray | None, region: tuple[int, int, int, int] | None, rows: list[dict[str, Any]],
             scale: float, canon: dict[str, str] | None = None) -> None:
        """Team colours, your row (``self``) and the teammate flag on Double Up rows, in place."""
        canon = canon or {}
        if img is not None and region is not None:
            for r in rows:
                if r.get("team_y") is not None:
                    c = team_colour(img, region, r["team_y"], scale)
                    if c and r.get("name"):
                        self.colours.setdefault(canon.get(r["name"], r["name"]), Counter())[c] += 1
                    r["team_colour"] = c
            # a team's colour is what most views showed for its players
            by_team: dict[Any, Counter] = {}
            for r in rows:
                if r.get("team") is not None and r.get("name"):
                    by_team.setdefault(r["team"], Counter()).update(self.colours.get(canon.get(r["name"], r["name"])) or {})
            for r in rows:
                votes = by_team.get(r.get("team"))
                if votes:
                    r["team_colour"] = votes.most_common(1)[0][0]
            gold = [(gold_name(img, r.get("box"), scale) or 0.0, r) for r in rows if r.get("name")]
            g = [x for x in gold if x[0] >= 0.6]
            if len(g) == 1:
                self.self_votes[canon.get(g[0][1]["name"], g[0][1]["name"])] += 1
        me = self.self_name
        mine = None
        for r in rows:
            if me and r.get("name") and _same_name(canon.get(r["name"], r["name"]), me):
                r["self"] = True
                mine = r.get("team")
        for r in rows:
            r["teammate"] = bool(mine is not None and r.get("team") == mine and not r.get("self"))

    def highlight(self, img: np.ndarray, region: tuple[int, int, int, int], rows: list[dict[str, Any]],
                  scale: float = 1.0) -> list[float | None]:
        """Per row (None for yours): eye match + how much darker the portrait is than that player's usual."""
        out: list[float | None] = []
        reads = []
        for r in rows:
            if r.get("self"):
                out.append(None)
                reads.append(None)
                continue
            pr = du_portrait(img, region, r["y"], scale)
            reads.append(pr)
            if pr is None:
                out.append(0.0)
                continue
            ncc, v = pr
            key = r.get("player") or r.get("name") or ""
            hist = self.bright.get(key) or []
            usual = float(np.median(hist)) if len(hist) >= 2 else None
            drop = max(0.0, (usual - v)) / 60.0 if usual is not None else 0.0
            out.append(round(max(0.0, ncc - 0.45) * 2.0 + drop, 3))
        for r, pr in zip(rows, reads):
            if pr is not None:
                key = r.get("player") or r.get("name") or ""
                self.bright[key] = (self.bright.get(key, []) + [pr[1]])[-9:]
        return out


def _same_name(a: str, b: str) -> bool:
    a, b = a.casefold().replace(" ", ""), b.casefold().replace(" ", "")
    return a == b or (len(min(a, b, key=len)) >= 4 and (a in b or b in a))


# ---------------------------------------------------------------------------
# player names across a session
# ---------------------------------------------------------------------------

def canonical_players(names: list[str], max_players: int = 7, min_share: float = 0.1) -> dict[str, str]:
    """Cluster OCR spellings of player names; map each raw spelling to its cluster's most common spelling.

    Rare clusters (< ``min_share`` of the largest) are OCR noise such as tooltips and are left unmapped.
    """
    counts = Counter(n.strip() for n in names if n and n.strip())
    clusters: list[list[str]] = []
    for name, _ in counts.most_common():
        key = name.casefold().replace(" ", "")
        for cl in clusters:
            if fuzz.ratio(key, cl[0].casefold().replace(" ", "")) >= 80:
                cl.append(name)
                break
        else:
            clusters.append([name])
    sized = sorted(clusters, key=lambda cl: -sum(counts[n] for n in cl))
    top = sum(counts[n] for n in sized[0]) if sized else 0
    mapping: dict[str, str] = {}
    for cl in sized[:max_players]:
        if sum(counts[n] for n in cl) < min_share * top:
            continue
        for n in cl:
            mapping[n] = cl[0]
    return mapping


# ---------------------------------------------------------------------------
# players without (readable) names
# ---------------------------------------------------------------------------

#: portrait art of an opponent row (1440p): a circle right of the HP badge, centred on the row (2026-12-01).
#: The highlighted row sits ~25 px further left, so the HP badge's right edge places it (``PORTRAIT_DX``).
PORTRAIT_X = 2505 - 2164            # px from the player list region's left edge (when the badge isn't known)
PORTRAIT_DX = 37                    # px from the HP badge's right edge to the portrait centre
PORTRAIT_R = 24                     # half the inner square (inside the HP-coloured ring)
UNREADABLE = "Player {n} (name unreadable)"
PORTRAIT_SAME, PORTRAIT_W = 0.965, 10.0
#: chosen 2026-12-01 on 11 games with every name blanked: level 0.3 / position 0.15 -> 96.1 % of rows right
#: (position 0.3: 95.1 %, 0.6: 88.4 %; no level weight: 94.3 %)
LEVEL_W, POS_W = 0.3, 0.15
_BIG = 1e6


def portrait_feature(img: np.ndarray, region: tuple[int, int, int, int], y: float, scale: float = 1.0,
                     hp_x1: float | None = None) -> np.ndarray | None:
    """Colour feature of the tactician portrait in the row at ``y`` (full-resolution px; ``hp_x1``: the row's HP
    badge right edge, if read); None off the picture."""
    x = hp_x1 + PORTRAIT_DX if hp_x1 else region[0] + PORTRAIT_X
    cx, cy, r = x * scale, y * scale, PORTRAIT_R * scale
    x0, y0, x1, y1 = int(cx - r), int(cy - r), int(cx + r), int(cy + r)
    if x0 < 0 or y0 < 0 or x1 > img.shape[1] or y1 > img.shape[0] or x1 - x0 < 6:
        return None
    crop = img[y0:y1, x0:x1]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [12, 4], [0, 180, 0, 256]).ravel()
    small = cv2.resize(crop, (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32).ravel() / 255.0
    v = np.concatenate([hist / (hist.sum() + 1e-6), small * 0.15])
    return v / (np.linalg.norm(v) + 1e-6)


class PlayerTracker:
    """Who each opponent row of the player list is, all game, without needing a readable name (2026-12-01).

    OCR can't read every name (Korean, Chinese, ...), and in a lobby of them none at all; several players can
    have the same portrait. Each read of the list is matched to the players seen so far (Hungarian assignment)
    on what can't change the wrong way: a readable name (two different names never match), HP (only goes down;
    a few points of misread allowed), level (only goes up), plus the portrait and the row position as hints.
    A row that fits no one becomes a new player while fewer than ``max_opponents`` are known.

    ``names()`` is each player's name: their most read spelling, else ``Player N (name unreadable)`` with N
    the order they were first seen in (stable for the whole game).
    """

    NEW_COST = 2.5

    def __init__(self, max_opponents: int = 7):
        self.max_opponents = max_opponents
        self.players: list[dict[str, Any]] = []

    @staticmethod
    def _top(p: dict[str, Any]) -> str | None:
        return p["names"].most_common(1)[0][0] if p["names"] else None

    def _cost(self, r: dict[str, Any], i: int, p: dict[str, Any]) -> float:
        c = 0.0
        name, pname = r.get("_canon"), self._top(p)
        if name and pname:
            a, b = name.casefold().replace(" ", ""), pname.casefold().replace(" ", "")
            if a == b:
                c += -3.0
            elif len(min(a, b, key=len)) >= 2 and (a in b or b in a):
                c += -1.0                                  # an OCR fragment ("TG" of "T G T12")
            else:
                c += _BIG                                  # two readable names that differ: never the same player
        elif name and not pname:
            c += 0.5
        hp, php = r.get("hp"), p.get("hp")
        if hp is not None and php is not None:
            drop = php - hp
            c += 4.0 if drop < -3 else max(0.0, drop) / 25.0
        lv, plv = r.get("level"), p.get("level")
        if lv is not None and plv is not None:
            # levels only go up; how far they went is a hint for nameless rows (a readable name outweighs it)
            c += 2.0 if lv < plv else (1.0 if lv - plv > 2 else (0.0 if name and pname else LEVEL_W * (lv - plv)))
        f, pf = r.get("_feat"), p.get("feat")
        if f is not None and pf is not None:
            # measured 2026-12-01 on 11 games: the same player 0.988 median (p25 0.974), different players 0.825
            # median (p95 0.937); identical default portraits do occur (1-3 pairs a game), so a match is weak
            # evidence and a mismatch strong
            sim = float(f @ pf)
            c += PORTRAIT_W * max(0.0, PORTRAIT_SAME - sim) - (0.5 if sim >= 0.975 else 0.0)
        c += POS_W * abs(i - p["idx"])
        return c

    def assign(self, rows: list[dict[str, Any]], canon: dict[str, str] | None = None,
               feats: list[np.ndarray | None] | None = None) -> list[int | None]:
        """Player number (1..) per row (None for your row and for rows without HP); also sets ``r["pid"]``."""
        from scipy.optimize import linear_sum_assignment

        canon = canon or {}
        opp = [k for k, r in enumerate(rows) if not r.get("self") and r.get("hp") is not None]
        for k in opp:
            rows[k]["_canon"] = canon.get(rows[k].get("name") or "")
            rows[k]["_feat"] = feats[k] if feats is not None and k < len(feats) else None
        out: list[int | None] = [None] * len(rows)
        if opp:
            n_new = max(0, self.max_opponents - len(self.players))
            cost = np.full((len(opp), len(self.players) + n_new), _BIG)
            for a, k in enumerate(opp):
                for b, p in enumerate(self.players):
                    cost[a, b] = self._cost(rows[k], k, p)
                cost[a, len(self.players):] = self.NEW_COST
            ra, ca = linear_sum_assignment(cost)
            for a, b in zip(ra, ca):
                if cost[a, b] >= _BIG:
                    continue                                    # nobody it can be (a stray row)
                k = opp[a]
                r = rows[k]
                if b >= len(self.players):
                    self.players.append({"pid": len(self.players) + 1, "names": Counter(), "hp": None, "level": None,
                                         "idx": k, "feat": None, "n": 0})
                    b = len(self.players) - 1
                p = self.players[b]
                if r.get("_canon"):
                    p["names"][r["_canon"]] += 1
                p["hps"] = (p.get("hps") or [])[-2:] + [r["hp"]]      # median of the last 3: one misread can't stick
                p["hp"] = float(np.median(p["hps"]))
                if r.get("level") is not None:
                    p["level"] = max(p["level"] or 0, r["level"])
                if r.get("_feat") is not None:
                    p["feat"] = r["_feat"] if p["feat"] is None else \
                        (lambda v: v / (np.linalg.norm(v) + 1e-6))(0.8 * p["feat"] + 0.2 * r["_feat"])
                p["idx"], p["n"] = k, p["n"] + 1
                out[k] = p["pid"]
        for k, r in enumerate(rows):
            r.pop("_canon", None)
            r.pop("_feat", None)
            r["pid"] = out[k]
        return out

    def names(self, min_reads: int = 2, min_share: float = 0.25) -> dict[int, str]:
        """Player number -> name: the most read spelling if it was read at least ``min_reads`` times and in at
        least ``min_share`` of the player's reads (a player whose name OCR can't read gets the odd stray
        fragment), else a stand-in."""
        out = {}
        for p in self.players:
            top = p["names"].most_common(1)[0] if p["names"] else None
            ok = top is not None and top[1] >= min_reads and top[1] >= min_share * max(1, p["n"])
            out[p["pid"]] = top[0] if ok else UNREADABLE.format(n=p["pid"])
        return out


# ---------------------------------------------------------------------------
# cycle position
# ---------------------------------------------------------------------------

def bursts(views: list[dict[str, Any]], gap_s: float = BURST_GAP_S) -> list[list[int]]:
    """Group key-press views into bursts (presses less than ``gap_s`` apart)."""
    out: list[list[int]] = []
    last_t = None
    for i, v in enumerate(views):
        if v["kind"] != "key":
            continue
        if last_t is None or (v["t_key_ns"] - last_t) / 1e9 > gap_s:
            out.append([i])
        else:
            out[-1].append(i)
        last_t = v["t_key_ns"]
    return out


def cycle_order(rows: list[dict[str, Any]], variant: str) -> list[str]:
    """Opponents in the order ``next_board`` visits them.

    ``top``: list order from the top, skipping your own row.
    ``after_self``: starting with the row below yours, wrapping around.
    """
    rows = [r for r in rows if r.get("hp") != 0 or r.get("self")]      # knocked-out players aren't visited
    names = [r["player"] for r in rows if not r.get("self") and r.get("player")]
    if variant == "top":
        return names
    idx = next((i for i, r in enumerate(rows) if r.get("self")), None)
    if idx is None:
        return names
    after = [r["player"] for r in rows[idx + 1:] if r.get("player")]
    before = [r["player"] for r in rows[:idx] if r.get("player")]
    return after + before


def expected_by_cycle(burst: list[int], rows_at_start: list[dict[str, Any]], variant: str) -> dict[int, str]:
    """``{view_index: player | "self"}`` for one burst."""
    order = cycle_order(rows_at_start, variant)
    out = {}
    for k, vi in enumerate(burst):
        pos = k % (len(order) + 1) if order else 0
        out[vi] = order[pos] if pos < len(order) else "self"
    return out


# ---------------------------------------------------------------------------
# decision
# ---------------------------------------------------------------------------

def decide(scouted: bool, scout_conf: float, highlight: str | None, hl_conf: float,
           cycle: str | None) -> dict[str, Any]:
    """Combine signals into ``{"owner", "conf", "source"}``."""
    if not scouted:
        conf = scout_conf
        if cycle is not None and cycle != "self":
            conf *= 0.6
        return {"owner": "self", "conf": round(conf, 3), "source": "scout_button"}
    if highlight is not None:
        conf = 0.6 + 0.3 * hl_conf
        if cycle == highlight:
            conf += 0.1
        elif cycle is not None:
            conf -= 0.15
        return {"owner": highlight, "conf": round(min(conf, 1.0), 3), "source": "highlight"}
    if cycle not in (None, "self"):
        return {"owner": cycle, "conf": 0.5, "source": "cycle"}
    return {"owner": None, "conf": 0.0, "source": "none"}
