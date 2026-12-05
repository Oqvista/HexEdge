"""Lobby state: board value, damage per loss, lives, streaks and the lobby's tempo.

Decisions (design/coach.md §3.1):
* **Board value** = gold the board units are worth (cost × 1/3/9 for 1/2/3 stars) plus a fixed value per
  item. Unrecognised units count as the average recognised unit of the same board.
* **Damage per loss** by stage is measured from your recorded games (HP drops between rounds). When too
  few drops exist for a stage it falls back to the nearest measured stage, scaled, and says so.
* **Tempo** compares the lobby's boards with your recorded games at the same stage (percentile), and its
  levels with MetaTFT's usual level for the round. Augments and streaks add to it.
* **Item bench** (user request 2026-11-30): unused items are strength the player hasn't slammed yet, so they
  count in the board value like items on units (same values; consumables count nothing), live and in the
  recorded boards (the board snapshot of each round's view; exports before 2026-11-30 have no bench).
* **Augments** (user request 2026-11-29): a combat augment makes a board stronger than its units, so it
  counts in the board value like an item (silver 3, gold 4, prismatic 6 gold; :mod:`.augments`), in the
  live lobby and in the recorded boards it's compared with (each player's augments as of that round). In
  stages 2-3 the lobby's econ vs combat augments are a tempo signal (econ augments are weak early and
  spike in stage 4, so from stage 4 they no longer say "greedy").
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Any, Iterable

from . import augments as A
from . import strength as S
from .meta import Meta
from .state import GameState, Player, rounds_between, stage_key, stage_num

STAR_COPIES = {1: 1, 2: 3, 3: 9, 4: 27}
# A loss costs the stage's base damage + 1 per enemy unit left (TFTSense HP guide, Set 18 patch 18.6, from
# Riot's 14.9 list with 16.1's stage 3-4 changes). Used where your recorded games have too few losses:
# steps between stages, and the cost at ~4-5 units left when nothing is measured.
STAGE_BASE_DAMAGE = {2: 2, 3: 6, 4: 7, 5: 10, 6: 12, 7: 17}
ASSUMED_UNITS_LEFT = 4.5
# Double Up (senseos.gg "How Double Up works", checked against patch 18.6, 2026-11-04: Riot 14.9 / 14.18 values):
# a lost fight costs the TEAM's shared HP this base + the units left. Measured in the Double Up game of
# 2026-12-05: 3-6 HP per lost round in stage 2, 5-13 in stages 3-4 (both teammates can lose the same round).
DU_STAGE_BASE_DAMAGE = {2: 3, 3: 5, 4: 7, 5: 10, 6: 12, 7: 17}
DU_ASSUMED_UNITS_LEFT = 2.0
MODES = ("standard", "double_up")


def doc_mode(doc: dict[str, Any]) -> str:
    """A recorder export's game mode: Double Up when its player list was read as teams."""
    return "double_up" if any((ps.get("mode") == "double_up") for ps in doc.get("player_status") or []) else "standard"
ITEM_VALUE = {"completed": 4.0, "emblem": 4.0, "artifact": 6.0, "radiant": 8.0, "component": 2.0,
              "other": 3.0, "unknown": 3.0}


def unit_value(m: Meta, name: str | None, star: int | None, items: Iterable[dict[str, Any]] = (),
               traits_hint: Iterable[str] = ()) -> float | None:
    uid = m.unit_id(name, traits_hint)
    if uid is None:
        return None
    v = m.units[uid].cost * STAR_COPIES.get(star or 1, 1)
    for it in items:
        v += ITEM_VALUE.get(m.item_kind(m.item_id(it.get("item_id"), it.get("name"))), 3.0)
    return float(v)


def bench_value(m: Meta, bench: Iterable[dict[str, Any]]) -> float:
    """Gold-equivalent of unused items (consumables and unidentified slots: nothing)."""
    v = 0.0
    for b in bench:
        kind = m.item_kind(m.item_id(b.get("item_id"), b.get("name")))
        v += ITEM_VALUE.get(kind, 0.0) if kind not in ("other", "unknown") else 0.0
    return v


def board_value(m: Meta, units: Iterable[Any], board_only: bool = True) -> dict[str, Any]:
    """``{"value", "known", "unknown"}`` for a board (units as :class:`UnitObs` or export dicts)."""
    known, n_unknown = [], 0
    for u in units:
        g = (lambda k: getattr(u, k, None)) if not isinstance(u, dict) else u.get
        if board_only and g("zone") != "board":
            continue
        v = unit_value(m, g("name"), g("star"), g("items") or [])
        if v is None:
            n_unknown += 1
        else:
            known.append(v)
    avg = statistics.fmean(known) if known else 0.0
    return {"value": round(sum(known) + n_unknown * avg, 1), "known": len(known), "unknown": n_unknown}


# ---------------------------------------------------------------------------
# baseline from recorded games
# ---------------------------------------------------------------------------

@dataclass
class Baseline:
    """What your recorded games say: board values and damage per loss, by stage."""

    board_values: dict[int, list[float]] = field(default_factory=dict)      # stage -> values
    damage: dict[int, list[int]] = field(default_factory=dict)              # stage -> HP lost in a loss
    sessions: list[str] = field(default_factory=list)
    #: which games these are: Double Up games are only compared with Double Up games (shared team HP, own pace)
    mode: str = "standard"

    def damage_per_loss(self, stage: str | None) -> tuple[float, str]:
        """Median HP a loss costs at this stage (in Double Up: the team's HP per lost round), and its source."""
        s = stage_num(stage) or 2
        if len(self.damage.get(s, [])) >= 5:
            return float(statistics.median(self.damage[s])), f"measured: {len(self.damage[s])} losses in stage {s}"
        measured = {k: statistics.median(v) for k, v in self.damage.items() if len(v) >= 5}
        table = DU_STAGE_BASE_DAMAGE if self.mode == "double_up" else STAGE_BASE_DAMAGE
        left = DU_ASSUMED_UNITS_LEFT if self.mode == "double_up" else ASSUMED_UNITS_LEFT
        base = lambda k: table.get(k, table[7] if k > 7 else table[2])
        if measured:
            near = min(measured, key=lambda k: abs(k - s))
            # from the nearest measured stage, moved by the difference in the stages' base damage
            est = max(2.0, measured[near] + base(s) - base(near))
            return est, f"estimated from stage {near} (only {len(self.damage.get(s, []))} losses measured in stage {s})"
        return float(base(s) + left), "assumed (no recorded losses yet)"

    def board_percentile(self, stage: str | None, value: float) -> float | None:
        s = stage_num(stage)
        vals = self.board_values.get(s or -1, [])
        if len(vals) < 15:
            return None
        return round(100.0 * sum(1 for v in vals if v < value) / len(vals) + 50.0 * sum(1 for v in vals if v == value)
                     / len(vals), 1)

    def to_dict(self) -> dict[str, Any]:
        return {"sessions": self.sessions,
                "board_values": {s: {"n": len(v), "median": statistics.median(v)} for s, v in
                                 sorted(self.board_values.items()) if v},
                "damage": {s: {"n": len(v), "median": statistics.median(v)} for s, v in
                           sorted(self.damage.items()) if v}}


def baselines_from_exports(m: Meta, exports: dict[str, dict[str, Any]], m_du: Meta | None = None
                           ) -> dict[str, Baseline]:
    """One baseline per game mode, each from that mode's games only (``m_du``: Double Up's MetaTFT data)."""
    out = {}
    for mode in MODES:
        docs = {k: d for k, d in exports.items() if doc_mode(d) == mode}
        b = baseline_from_exports(m_du if mode == "double_up" and m_du is not None else m, docs)
        b.mode = mode
        out[mode] = b
    return out


def baseline_from_exports(m: Meta, exports: dict[str, dict[str, Any]]) -> Baseline:
    """From recorder match exports (``export/match.json``).

    Board values: one board per player and round (``player_rounds``, planning views). Damage: the
    player list's HP readings (``player_status``, all 8 players in every view), last reading per round.
    """
    from .state import records_from_export

    b = Baseline(sessions=sorted(exports))
    for doc in exports.values():
        augs = {pa.get("player"): pa for pa in doc.get("player_augments") or []}
        bench = {bs.get("view_idx"): bs.get("item_bench") or [] for bs in doc.get("board_snapshots") or []}
        for pr in doc.get("player_rounds") or []:
            s = stage_num(pr.get("stage"))
            if s and pr.get("units") and not pr.get("combat"):
                bv = board_value(m, pr["units"])
                if bv["known"] >= max(1, bv["unknown"]):
                    pa = augs.get("self" if pr.get("is_self") else pr.get("player"))
                    power = A.profile_from(m, pa.get("augments") or [], pr.get("stage"),
                                           pa.get("first_stages") or []).power if pa else 0.0
                    bench_v = bench_value(m, bench.get(pr.get("view_idx")) or [])
                    b.board_values.setdefault(s, []).append(bv["value"] + power + bench_v)
        for seq in hp_series_from_feed(records_from_export(doc)).values():
            add_losses(b.damage, seq, m.pve_rounds)
    return b


def add_losses(out: dict[int, list[int]], seq: list[tuple[str | None, int | None]], pve: set[str]) -> None:
    """HP drops between consecutive rounds (one round apart, PvP) are losses at the later round's stage."""
    pts = sorted(((s, h) for s, h in seq if stage_key(s) and h is not None), key=lambda x: stage_key(x[0]))
    for (s0, h0), (s1, h1) in zip(pts, pts[1:]):
        if rounds_between(s0, s1) != 1 or s1 in pve or h1 >= h0 or h1 <= 0:
            continue
        out.setdefault(stage_num(s1), []).append(h0 - h1)


def hp_series_from_feed(records: list[dict[str, Any]]) -> dict[str, list[tuple[str, int]]]:
    """Last HP reading per player and round, from a live feed's ``player_status`` records."""
    from .state import GameState

    st = GameState()
    for r in records:
        if r.get("type") == "player_status":
            st.apply(r)
    return {n: sorted(p.hp_by_round.items(), key=lambda x: stage_key(x[0])) for n, p in st.players.items()}


# ---------------------------------------------------------------------------
# live lobby
# ---------------------------------------------------------------------------

def streak_of(p: Player, pve: set[str]) -> int:
    """+N = N PvP rounds in a row without losing HP, -N = N losses in a row (from the HP readings)."""
    pts = sorted(((s, h) for s, h in p.hp_by_round.items() if stage_key(s)), key=lambda x: stage_key(x[0]))
    res = []
    for (s0, h0), (s1, h1) in zip(pts, pts[1:]):
        if rounds_between(s0, s1) != 1 or s1 in pve or stage_num(s1) == 1:
            continue
        res.append(-1 if h1 < h0 else 1)
    n = 0
    for r in reversed(res):
        if n == 0 or (r > 0) == (n > 0):
            n += r
        else:
            break
    return n


def usual_level(m: Meta, stage: str | None) -> float | None:
    """MetaTFT's usual level at this round, weighted over all comps by games."""
    k = stage_key(stage)
    if k is None:
        return None
    tot = w = 0.0
    for c in m.comps:
        if not c.levels:
            continue
        lvl = c.levels[0][1] - 1
        for s, lv in c.levels:
            if stage_key(s) <= k:
                lvl = lv
        tot += lvl * c.count
        w += c.count
    return round(tot / w, 2) if w else None


def augment_mix(m: Meta, players: Iterable[Player]) -> dict[str, int]:
    out = {"econ": 0, "combat": 0, "other": 0, "known": 0}
    for p in players:
        c = A.profile(m, p).counts()
        out["econ"] += c["econ"]
        out["combat"] += c["combat"]
        out["known"] += c["known"]
        out["other"] += c["known"] - c["econ"] - c["combat"]
    return out


def strength(m: Meta, p: Player) -> dict[str, Any] | None:
    """``p``'s last board: its gold value (units, items, combat augments and unslammed items; lobby tempo) and
    its fighting ``strength`` (:mod:`.strength`, 2026-12-05; ranks boards: strongest, yours vs theirs)."""
    if p.board is None or not p.board.units:
        return None
    bv = board_value(m, p.board.units)
    power = A.profile(m, p, p.board.stage).power
    # the bench as last read, if it's from the board's round or later (a stale bench may have been slammed)
    fresh = p.bench_stage is not None and (p.board.stage is None or
                                           (stage_key(p.bench_stage) or (0, 0)) >= (stage_key(p.board.stage) or (0, 0)))
    bench_v = bench_value(m, p.bench) if fresh else 0.0
    fs = S.board_strength(m, p.board.units, p.board.traits, power)
    return {**bv, "value": round(bv["value"] + power + bench_v, 1), "aug_power": power, "bench_value": bench_v,
            "bench_items": len(p.bench) if fresh else 0,
            "strength": fs.strength if fs else None, "fight": fs.to_dict() if fs else None}


def lobby(m: Meta, st: GameState, base: Baseline) -> dict[str, Any]:
    dmg, dmg_src = base.damage_per_loss(st.stage)
    rows, values = [], []
    for name, p in st.players.items():
        bv = strength(m, p)
        age = rounds_between(p.board.stage, st.stage) if p.board and p.board.stage else None
        if bv and (age is None or age <= 3) and p.alive:
            values.append(bv["value"])
        rows.append({
            "player": name, "is_self": name == "self", "hp": p.hp, "level": p.level, "alive": p.alive,
            "lives": round(p.hp / dmg, 1) if p.hp is not None and dmg else None,
            "team": p.team, "teammate": p.teammate,
            "board_value": bv["value"] if bv else None, "unknown_units": bv["unknown"] if bv else None,
            "strength": bv["strength"] if bv else None,
            "bench_value": bv["bench_value"] if bv else None, "bench_items": bv["bench_items"] if bv else None,
            "board_stage": p.board.stage if p.board else None, "rounds_ago": age,
            "percentile": base.board_percentile(p.board.stage, bv["value"]) if bv and p.board else None,
            "streak": streak_of(p, m.pve_rounds),
            "augments": A.profile(m, p).brief(m),
            "position": p.position,
        })
    rows.sort(key=lambda r: (r["position"] or 99, r["player"]))
    alive = [p for p in st.players.values() if p.alive]
    drivers, parts = [], []

    med = statistics.median(values) if values else None
    pct = base.board_percentile(st.stage, med) if med is not None else None
    if pct is not None:
        parts.append((pct - 50) / 50)
        drivers.append(f"boards: lobby median {med:.0f} gold, percentile {pct:.0f} of your recorded games "
                       f"in stage {stage_num(st.stage)}")
    elif med is not None:
        drivers.append(f"boards: lobby median {med:.0f} gold (too few recorded boards in this stage to compare)")

    lv = [p.level for p in alive if p.level]
    std = usual_level(m, st.stage)
    if lv and std is not None:
        d = statistics.fmean(lv) - std
        parts.append(max(-1.0, min(1.0, d / 0.75)))
        drivers.append(f"levels: lobby average {statistics.fmean(lv):.1f} vs usual {std:.1f} at {st.stage}")

    mix = augment_mix(m, st.opponents())
    if mix["known"] >= 2 and (stage_num(st.stage) or 9) <= 3:
        parts.append(max(-1.0, min(1.0, (mix["combat"] - mix["econ"]) / mix["known"])))
        drivers.append(f"augments: {mix['econ']} econ, {mix['combat']} combat/items of {mix['known']} seen")

    held = [r for r in rows if r["alive"] and not r["is_self"] and (r.get("bench_value") or 0) > 0]
    if held:
        tot = sum(r["bench_value"] for r in held)
        drivers.append(f"item benches: {len(held)} opponent(s) hold unused items worth {tot:.0f} gold "
                       f"(counted in their boards)")

    streaks = [r["streak"] for r in rows if r["alive"] and r["streak"] is not None]
    ws, ls = sum(1 for s in streaks if s >= 3), sum(1 for s in streaks if s <= -3)
    if streaks and (ws or ls):
        parts.append(max(-1.0, min(1.0, (ws - ls) / 3)))
        drivers.append(f"streaks: {ws} win streak(s), {ls} lose streak(s) of 3+")

    score = statistics.fmean(parts) if parts else None
    label = None if score is None else ("fast" if score > 0.25 else "greedy" if score < -0.25 else "normal")
    me = next((r for r in rows if r["is_self"]), None)
    rank = None
    # your fighting strength against the opponents' fresh boards (your Double Up teammate isn't an opponent)
    if me and me["strength"] is not None:
        others = [r["strength"] for r in rows if not r["is_self"] and not r["teammate"] and r["strength"] is not None
                  and r["alive"] and (r["rounds_ago"] is None or r["rounds_ago"] <= 3)]
        rank = 1 + sum(1 for v in others if v > me["strength"])
        rank = {"rank": rank, "of": len(others) + 1}
    return {"tempo": {"label": label, "score": None if score is None else round(score, 2), "drivers": drivers},
            "damage_per_loss": round(dmg, 1), "damage_source": dmg_src, "usual_level": std,
            "median_board": med, "my_board_rank": rank, "players": rows,
            "alive": len(alive), "augments": mix, "mode": st.mode}
