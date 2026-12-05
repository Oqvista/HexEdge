"""``python -m hexedge_coach eval``: how well each part works, measured, not assumed.

1. **Comp matcher** on MetaTFT's own final boards (``comp_details.options``): is the most similar
   centroid the board's comp? Also on partial boards (fewer units, no items, 1★) like early game.
2. **Board value** on your recorded games: of two players seen in the same round, does the one with the
   higher board value lose less HP over the next 3 rounds? (concordance; 0.5 = no better than chance)
3. **Damage per loss** by stage, measured from the player list.
4. **Advice** over each recorded game: what the coach would have said, per round.
"""

from __future__ import annotations

import random
import shutil
import statistics
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from . import comps as C, metatft as M
from . import strength as S
from .config import Config
from .engine import Engine
from .lobby import board_value, doc_mode, hp_series_from_feed
from .recorder import FileRecorder
from .state import records_from_export, rounds_between, stage_key


def comp_matcher(eng: Engine) -> dict[str, Any]:
    m = eng.meta()
    boards = []
    for comp in m.comps:
        try:
            d = eng.client.get(M.url_comp_details(comp.id, m.cluster_id, m.double_up), offline=True)["results"]
        except M.MetaError:
            continue
        for opts in (d.get("options") or {}).values():
            for o in opts[:3]:
                boards.append((comp, [m.alias.get(u, u) for u in o["units_list"].split("&")]))
    rng = random.Random(1)
    out = {"boards": len(boards)}
    for name, keep, items, star in (("final boards", None, 1.0, None), ("no items", None, 0.0, None),
                                    ("5 units, half items, 1★", 5, 0.5, 1), ("4 units, no items, 1★", 4, 0.0, 1)):
        ok = ok3 = 0
        for comp, units in boards:
            us = units if keep is None else rng.sample(units, min(keep, len(units)))
            b = [(u, star or comp.star_target(u), int(round(comp.unit_stats.get(u, {}).get("items", 0) * items)))
                 for u in us]
            nn = C.nearest(m, C.encode(m, b), 3)
            ok += nn[0][0].id == comp.id
            ok3 += comp.id in [c.id for c, _ in nn]
        out[name] = {"top1": round(ok / max(1, len(boards)), 3), "top3": round(ok3 / max(1, len(boards)), 3)}
    return out


def board_value_check(eng: Engine, exports: dict[str, dict[str, Any]], horizon: int = 3,
                      measure: str = "gold") -> dict[str, Any]:
    """Of two boards in the same round, does the higher one lose less HP over the next ``horizon`` rounds?
    ``measure``: "gold" (board value; lobby tempo) or "strength" (fighting strength; board ranks, vs you).
    Standard games only: Double Up HP is the team's."""
    m = eng.meta("standard")
    exports = {k: d for k, d in exports.items() if doc_mode(d) == "standard"}
    conc = disc = 0
    per_stage: dict[int, list[int]] = {}
    for doc in exports.values():
        hp = hp_series_from_feed(records_from_export(doc))
        hp_at = {p: dict(seq) for p, seq in hp.items()}
        by_round: dict[str, list[tuple[str, float]]] = {}
        for pr in doc.get("player_rounds") or []:
            if pr.get("combat") or not pr.get("units") or not stage_key(pr.get("stage")):
                continue
            bv = board_value(m, pr["units"])
            if bv["known"] < max(1, bv["unknown"]):
                continue
            if measure == "strength":
                fs = S.board_strength(m, pr["units"], pr.get("traits") or [])
                if fs is None:
                    continue
                val = fs.strength
            else:
                val = bv["value"]
            by_round.setdefault(pr["stage"], []).append((pr["player"], val))
        for stage, rows in by_round.items():
            loss = {}
            for p, _ in rows:
                seq = hp_at.get(p, {})
                start = seq.get(stage)
                later = [h for s, h in seq.items() if (rounds_between(stage, s) or 0) in range(1, horizon + 1)]
                if start is not None and later:
                    loss[p] = start - min(later)
            for i in range(len(rows)):
                for j in range(i + 1, len(rows)):
                    (a, va), (b, vb) = rows[i], rows[j]
                    if va == vb or a not in loss or b not in loss or loss[a] == loss[b]:
                        continue
                    good = (va > vb) == (loss[a] < loss[b])
                    conc += good
                    disc += not good
                    per_stage.setdefault(stage_key(stage)[0], []).append(int(good))
    n = conc + disc
    return {"pairs": n, "concordance": round(conc / n, 3) if n else None,
            "by_stage": {s: {"pairs": len(v), "concordance": round(sum(v) / len(v), 3)}
                         for s, v in sorted(per_stage.items())},
            "horizon_rounds": horizon}


def advice_replay(eng: Engine, sid: str) -> list[dict[str, Any]]:
    recs = eng._records(sid)
    marks = []
    last = None
    for r in recs:
        s = (r.get("data") or {}).get("stage")
        if s and s != last:
            marks.append(r["seq"])
            last = s
    out = []
    for i, start in enumerate(marks):
        end = (marks[i + 1] - 1) if i + 1 < len(marks) else recs[-1]["seq"]
        v = eng.replay(sid, end)
        if "advice" not in v:
            continue
        a = v["advice"]
        out.append({"stage": v["stage"], "advice": a["title"], "kind": a["kind"],
                    "hp": v["me"]["hp"], "gold": v["me"]["gold"], "level": v["me"]["level"],
                    "top_comp": v["comps"][0]["name"] if v["comps"] else None,
                    "tempo": v["lobby"]["tempo"]["label"]})
    return out


def run(cfg: Config, sessions_dir: Path) -> dict[str, Any]:
    tmp = Path(tempfile.mkdtemp(prefix="coach-eval-"))
    try:
        c2 = Config(data_dir=tmp, data_set=cfg.data_set)
        shutil.copytree(cfg.cache_dir, c2.cache_dir)
        eng = Engine(c2, recorder=FileRecorder(sessions_dir))
        eng.load_all(offline=True)
        if eng.meta() is None:
            return {"error": "no MetaTFT data cached: run `python -m hexedge_coach refresh` first"}
        eng.refresh_baseline(force=True)
        exports = {s["id"]: eng.recorder.export(s["id"]) for s in eng.recorder.sessions() if s.get("export")}
        exports = {k: v for k, v in exports.items() if v}
        return {
            "data": eng.meta().summary(),
            "comp_matcher": comp_matcher(eng),
            "board_value_vs_hp_loss": board_value_check(eng, exports),
            "strength_vs_hp_loss": {h: board_value_check(eng, exports, h, "strength") for h in (1, 3)},
            "baseline": eng.base.to_dict(),
            "advice": {sid: advice_replay(eng, sid) for sid in sorted(exports)},
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
