"""Runners for the M3 stages: ``hud`` (OCR + parsing + stages/rounds + catalog) and ``owner``.

Outputs in ``<session>/views/``: ``hud.json``, ``ocr_raw.json``, ``rounds.json``,
``catalog.json`` and ``owner.json``. They contain other players' names, so
they stay local, and the log only ever gets counts.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Callable

import cv2

from ..config import AppConfig
from . import catalog as cat
from . import hud as H
from . import owner as O
from .calibrate import Profile, active_profile
from .live import load_live_ocr
from .ocr import OcrEngine, OcrLine, PaddleWorker
from .segment import load_views

log = logging.getLogger(__name__)
Progress = Callable[[int, int, str], None]
REQUIRED = ("stage", "player_list", "traits_panel", "scout_indicator")


def _write(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _rect(prof: Profile, name: str) -> tuple[int, int, int, int] | None:
    r = prof.regions.get(name)
    return (r.x, r.y, r.w, r.h) if r else None


def _profile(cfg: AppConfig) -> Profile:
    prof = active_profile(cfg)
    if prof is None:
        raise RuntimeError("no active calibration profile (Calibrate page)")
    missing = [r for r in REQUIRED if r not in prof.regions]
    if missing:
        raise RuntimeError(f"calibration profile lacks regions: {missing}")
    return prof


def _half(png: Path):
    return cv2.imread(str(png), cv2.IMREAD_REDUCED_COLOR_2)


def run_hud(session_dir: Path, cfg: AppConfig, progress: Progress | None = None,
            engine: OcrEngine | None = None,
            engine_factory: Callable[[], OcrEngine] | None = None) -> dict[str, Any]:
    """OCR + parse every view. Views already OCR'd live (same frame) reuse ``views/live_ocr.jsonl``;
    the OCR engine is only started if some view still needs it."""
    t_start = time.perf_counter()
    prof = _profile(cfg)
    doc = load_views(session_dir)
    if doc is None:
        raise RuntimeError("run the segment stage first")
    vdir = session_dir / "views"
    views = [v for v in doc["views"] if v.get("frame_idx") is not None]

    # 1. scouting button (CPU, half-resolution images)
    sx, sy, sw, sh = (v // 2 for v in _rect(prof, "scout_indicator"))  # type: ignore[misc]
    crops = []
    plr = _rect(prof, "player_list")
    du_votes = []                    # Double Up team brackets (2026-12-05), decided for the whole game
    for v in views:
        img = _half(vdir / f"view_{v['view_idx']:04d}.png")
        crops.append(img[sy:sy + sh, sx:sx + sw] if img is not None else None)
        if img is not None and plr:
            du_votes.append(O.double_up_score(img, plr, 0.5) >= O.DU_MIN_FRAC)
    double_up = bool(du_votes) and sum(du_votes) * 2 > len(du_votes)
    parse_players = H.parse_player_list_du if double_up else H.parse_player_list
    ok = [i for i, c in enumerate(crops) if c is not None and c.size]
    scores_ok, thr = O.scout_scores([crops[i] for i in ok])
    scores: list[float | None] = [None] * len(views)
    for i, s in zip(ok, scores_ok):
        scores[i] = s

    # 2. OCR + parsing (live OCR results reused where available)
    live = load_live_ocr(vdir)
    own_engine = False
    entries, raw = [], {}
    reused = 0
    t_ocr = time.perf_counter()
    try:
        for k, v in enumerate(views):
            vi = v["view_idx"]
            scouted = scores[k] is not None and scores[k] >= thr
            names = ["stage", "player_list", "traits_panel"] + ([] if scouted else ["own_hud", "shop"])
            names = [n for n in names if _rect(prof, n)]
            entry: dict[str, Any] = {"view_idx": vi, "scout_score": scores[k], "scouted": scouted, "status": "ok"}
            try:
                lv = live.get(vi)
                if lv and lv.get("frame_idx") == v["frame_idx"] and all(n in lv["raw"] for n in names):
                    by = {n: [OcrLine.from_json(d) for d in lv["raw"][n]] for n in names}
                    entry["ocr_source"] = "live"
                    reused += 1
                else:
                    if engine is None:
                        if engine_factory is not None:
                            engine = engine_factory()
                        else:
                            engine, own_engine = PaddleWorker(cfg), True
                    res = engine.read(vdir / f"view_{vi:04d}.png", [_rect(prof, n) for n in names])  # type: ignore[misc]
                    by = dict(zip(names, res))
                    entry["ocr_source"] = "post"
                raw[str(vi)] = {n: [ln.to_json() for ln in lines] for n, lines in by.items()}
                st = H.parse_stage(by["stage"])
                entry.update(stage_raw=st["stage"], stage_conf=st["conf"], timer=st["timer"],
                             player_list={**parse_players(by["player_list"]),
                                          "mode": "double_up" if double_up else "standard"},
                             traits=H.parse_traits(by["traits_panel"]))
                if "own_hud" in by:
                    entry["own_hud"] = H.parse_own_hud(by["own_hud"])
                if "shop" in by:
                    entry["shop"] = H.parse_shop(by["shop"], _rect(prof, "shop"))  # type: ignore[arg-type]
            except Exception as e:  # one bad view never stops the stage
                log.exception("hud: view %d failed", vi)
                entry.update(status="failed", error=f"{type(e).__name__}: {e}", stage_raw=None, stage_conf=0.0)
            entries.append(entry)
            if progress:
                progress(k + 1, len(views), "OCR")
    finally:
        if own_engine and engine is not None:
            engine.close()
    t_ocr = time.perf_counter() - t_ocr

    # 3. stages are monotonic -> rounds
    smooth = H.smooth_stages([{"stage": e.get("stage_raw"), "conf": e.get("stage_conf") or 0.0} for e in entries])
    for e, s in zip(entries, smooth):
        e["stage"], e["stage_source"], e["stage_conf_smoothed"] = s["stage"], s["source"], s["conf"]
    for e, ph in zip(entries, H.assign_phases(entries)):
        e["phase"] = ph
    rounds = [{"stage": r["stage"], "views": [entries[i]["view_idx"] for i in r["views"]]}
              for r in H.group_rounds([e["stage"] for e in entries])]

    # 4. catalog from the footage, then snap OCR names to it
    catalog = cat.build_catalog(entries)
    tv = [t["name"] for t in catalog["traits"]]
    cv = [c["name"] for c in catalog["champions"]]
    for e in entries:
        for t in e.get("traits") or []:
            t["trait"], t["match"] = cat.snap(t["name"], tv)
        for card in e.get("shop") or []:
            if card:
                card["champion"], card["match"] = cat.snap(card["name"], cv)

    _write(vdir / "hud.json", {"session_id": session_dir.name, "scout_threshold": thr,
                               "mode": "double_up" if double_up else "standard", "views": entries})
    _write(vdir / "ocr_raw.json", raw)
    _write(vdir / "rounds.json", {"rounds": rounds})
    _write(vdir / "catalog.json", catalog)
    n_stage = sum(1 for e in entries if e.get("stage_raw"))
    summary = {"views": len(entries), "failed": sum(e["status"] == "failed" for e in entries),
               "scouted": sum(bool(e["scouted"]) for e in entries), "scout_threshold": thr,
               "stage_read": n_stage, "stage_inferred": sum(e["stage_source"] != "ocr" for e in entries),
               "rounds": len(rounds), "catalog": {"champions": len(cv), "traits": len(tv)},
               "ocr_reused_live": reused, "mode": "double_up" if double_up else "standard",
               "timing_s": {"ocr": round(t_ocr, 1), "total": round(time.perf_counter() - t_start, 1)}}
    log.info("hud %s: %s", session_dir.name, summary)
    return summary


def run_owner(session_dir: Path, cfg: AppConfig, progress: Progress | None = None) -> dict[str, Any]:
    t_start = time.perf_counter()
    prof = _profile(cfg)
    doc = load_views(session_dir)
    hud = _read(session_dir / "views" / "hud.json")
    if doc is None or hud is None:
        raise RuntimeError("run the segment and hud stages first")
    vdir = session_dir / "views"
    entries = {e["view_idx"]: e for e in hud["views"]}
    views = doc["views"]

    double_up = hud.get("mode") == "double_up"
    # canonical spellings of the names OCR can read (Double Up lists your own name too: 8)
    mapping = O.canonical_players([r["name"] for e in entries.values()
                                   for r in (e.get("player_list") or {}).get("rows", []) if r.get("name")],
                                  max_players=8 if double_up else 7)
    du = O.DoubleUp() if double_up else None
    region0 = _rect(prof, "player_list")
    if du is not None and region0:
        # learn your name (gold while you scout) and the team colours over the whole game first, so the views
        # before your first scout know which row is yours too
        for vi, e in entries.items():
            img = _half(vdir / f"view_{vi:04d}.png")
            du.mark(img, region0, (e.get("player_list") or {}).get("rows", []), 0.5, mapping)

    # who each row is (2026-12-01): tracked over the game by name, HP, level, portrait and position, so players
    # whose names can't be read (or a lobby of them) are still the same player in every view; highlighted row
    region = _rect(prof, "player_list")
    tracker = O.PlayerTracker()
    hl_idx: dict[int, tuple[int | None, float]] = {}
    for k, (vi, e) in enumerate(entries.items()):
        rows = (e.get("player_list") or {}).get("rows", [])
        img = _half(vdir / f"view_{vi:04d}.png")
        if du is not None:
            du.mark(img, region, rows, 0.5, mapping)   # type: ignore[arg-type]
            e["player_list"]["self_name"] = du.self_name
        feats = ([None if r.get("self") else O.row_portrait(img, region, r, 0.5, du is not None)  # type: ignore[arg-type]
                  for r in rows] if img is not None and region else None)
        tracker.assign(rows, mapping, feats)
        if img is None or not rows:
            hl_idx[vi] = (None, 0.0)
            continue
        if du is not None:      # the scouted portrait darkens under an eye
            for r in rows:
                r["player"] = f"pid{r['pid']}" if r.get("pid") else r.get("name")     # brightness history key
            sc = du.highlight(img, region, rows, 0.5)   # type: ignore[arg-type]
            hl_idx[vi] = O.pick_highlight(sc, *O.DU_PICK)
        else:
            sc = O.highlight_scores(img, region, rows, e["player_list"].get("row_h"), scale=0.5)  # type: ignore[arg-type]
            hl_idx[vi] = O.pick_highlight(sc)
        e["highlight_scores"] = sc
        if progress and k % 10 == 0:
            progress(k, len(entries), "highlight")
    names = tracker.names()
    for e in entries.values():
        for r in (e.get("player_list") or {}).get("rows", []):
            r["player"] = names.get(r["pid"]) if r.get("pid") else None
    players = sorted(set(names.values()))
    hl: dict[int, tuple[str | None, float]] = {}
    for vi, (i, conf) in hl_idx.items():
        rows = (entries[vi].get("player_list") or {}).get("rows", [])
        hl[vi] = (rows[i].get("player") if i is not None and i < len(rows) else None, conf)

    # cycle position: pick the list-order variant that agrees best with confident highlights
    bursts = O.bursts(views)
    expect: dict[str, dict[int, str]] = {}
    agree: dict[str, list[int]] = {}
    for variant in ("top", "after_self"):
        expect[variant], hits = {}, [0, 0]
        for b in bursts:
            first = entries.get(views[b[0]]["view_idx"])
            rows = (first or {}).get("player_list", {}).get("rows", [])
            for pos, who in O.expected_by_cycle(b, rows, variant).items():
                vi = views[pos]["view_idx"]
                expect[variant][vi] = who
                h, c = hl.get(vi, (None, 0.0))
                if h is not None and c >= 0.7:
                    hits[1] += 1
                    hits[0] += int(h == who)
        agree[variant] = hits
    variant = max(agree, key=lambda v: (agree[v][0] / max(agree[v][1], 1), agree[v][1]))
    cyc = expect[variant]

    # decide per view, then flag duplicates inside a burst
    out = []
    for v in views:
        vi = v["view_idx"]
        e = entries.get(vi)
        if e is None:
            out.append({"view_idx": vi, "owner": None, "conf": 0.0, "source": "no_frame"})
            continue
        thr = hud["scout_threshold"]
        s = e.get("scout_score")
        scouted = bool(e.get("scouted"))
        scout_conf = 0.5 if s is None else min(1.0, 0.5 + abs(s - thr) * 2)
        h, hc = hl.get(vi, (None, 0.0))
        d = O.decide(scouted, scout_conf, h, hc, cyc.get(vi))
        d.update(view_idx=vi, signals={"scouted": scouted, "scout_score": s, "highlight": h, "highlight_conf": hc,
                                       "cycle": cyc.get(vi)},
                 rows=[r.get("player") for r in (e.get("player_list") or {}).get("rows", [])])
        out.append(d)
    by_vi = {d["view_idx"]: d for d in out}
    dupes = 0
    for b in bursts:
        seen: dict[str, dict[str, Any]] = {}
        for pos in b:
            d = by_vi[views[pos]["view_idx"]]
            o = d.get("owner")
            if o in (None, "self"):
                continue
            if o in seen:
                weaker = min(d, seen[o], key=lambda x: x["conf"])
                weaker["conf"] = round(weaker["conf"] * 0.5, 3)
                weaker["duplicate_in_round"] = True
                dupes += 1
            else:
                seen[o] = d
    if du is not None:              # hud.json keeps its parse plus the Double Up marks (self, teammate, colour)
        _write(vdir / "hud.json", {**hud, "views": [
            {**e, "player_list": {**e["player_list"], "rows": [{k: v for k, v in r.items() if k not in ("pid", "player")}
                                                               for r in e["player_list"].get("rows", [])]}}
            if e.get("player_list") else e for e in hud["views"]]})
    _write(vdir / "owner.json", {"players": players, "cycle_variant": variant, "mode": hud.get("mode") or "standard",
                                 "self_name": du.self_name if du is not None else None,
                                 "cycle_agreement": {k: {"agree": a, "of": n} for k, (a, n) in agree.items()},
                                 "views": out})
    summary = {"views": len(out), "players": len(players), "self": sum(d["owner"] == "self" for d in out),
               "unreadable_players": sum(1 for n in players if n.endswith("(name unreadable)")),
               "unknown": sum(d["owner"] is None for d in out), "duplicates_in_round": dupes,
               "cycle_variant": variant, "cycle_agreement": {k: f"{a}/{n}" for k, (a, n) in agree.items()},
               "low_conf": sum(d["conf"] < 0.6 for d in out),
               "timing_s": round(time.perf_counter() - t_start, 1)}
    log.info("owner %s: %s", session_dir.name, {k: v for k, v in summary.items()})
    return summary
