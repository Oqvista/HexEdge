"""Game state from the recorder's live feed (``hexedge-recorder-live/1`` records).

Records are folded in order; the state always holds the latest known value per player and when it
was seen. Opponents only update when you scout them, so each board carries the stage it's from.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

STAGE_RE = re.compile(r"^(\d+)-(\d+)$")


def stage_key(stage: str | None) -> tuple[int, int] | None:
    m = STAGE_RE.match(stage or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def stage_num(stage: str | None) -> int | None:
    k = stage_key(stage)
    return k[0] if k else None


def rounds_between(a: str | None, b: str | None) -> int | None:
    """How many rounds ``b`` is after ``a`` (stage 1 has 4 rounds, later stages 7)."""
    ka, kb = stage_key(a), stage_key(b)
    if ka is None or kb is None:
        return None

    def idx(k: tuple[int, int]) -> int:
        return k[1] if k[0] == 1 else 4 + (k[0] - 2) * 7 + k[1]

    return idx(kb) - idx(ka)


HERO_LABEL = re.compile(r"^(.*?)\s*\((?:hero(?: augment)?)\)\s*$", re.I)


def hero_base(name: str | None) -> str | None:
    """"Elise (Hero Augment)" -> "Elise": your label for a hero augment's version of a unit (2026-11-30). The
    unit is the shop unit (same cost, traits, copies); only its look differs."""
    m = HERO_LABEL.match(name or "")
    return m.group(1).strip() if m else None


@dataclass
class UnitObs:
    name: str | None
    star: int | None
    items: list[dict[str, Any]]            # {"item_id", "name"}
    zone: str                              # board | bench
    confidence: float
    top: str | None = None                 # best guess when name is None
    hero: bool = False                     # a hero augment's version of the unit (label "Elise (Hero Augment)")

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "star": self.star, "items": self.items, "zone": self.zone,
                "confidence": self.confidence, "top": self.top, "hero": self.hero}


@dataclass
class Board:
    stage: str | None
    t_s: float
    combat: bool | None
    units: list[UnitObs]
    traits: list[dict[str, Any]]           # {"name", "count", "active"}
    augments: list[dict[str, Any]]


@dataclass
class Player:
    name: str
    is_self: bool = False
    hp: int | None = None
    level: int | None = None
    alive: bool = True
    hp_by_round: dict[str, int] = field(default_factory=dict)   # last reading in each round
    board: Board | None = None
    history: dict[str, Board] = field(default_factory=dict)    # round -> board (planning view preferred)
    # slot (1..3) -> the augment most views named in it; an augment never changes once picked, so a
    # single view naming something else (a stray template match, a misread owner) is outvoted
    augments: dict[Any, dict[str, Any]] = field(default_factory=dict)
    aug_votes: dict[Any, dict[str, list]] = field(default_factory=dict)  # slot -> name -> [votes, entry, first]
    position: int | None = None
    #: Double Up (2026-12-05): the team's bracket colour (stable all game) and whether this is your teammate
    team: str | None = None
    teammate: bool = False
    #: unused items on the player's item bench (recorder ``item_bench``, 2026-11-30): [{"item_id", "name"}]
    bench: list[dict[str, Any]] = field(default_factory=list)
    bench_stage: str | None = None
    #: hero units seen on the player's board (label base name -> first stage): they took that hero augment
    hero_units: dict[str, str | None] = field(default_factory=dict)
    _pending: tuple[int, int] | None = None      # (hp, readings) of a change not confirmed yet

    def vote_augment(self, a: dict[str, Any], stage: str | None) -> None:
        slot = a.get("slot") or a["name"]
        votes = self.aug_votes.setdefault(slot, {})
        v = votes.get(a["name"])
        if v is None:
            v = votes[a["name"]] = [0.0, a, stage]
        v[0] += 1.0 + float(a.get("confidence") or 0)
        best = max(votes.values(), key=lambda x: x[0])
        self.augments[slot] = {**best[1], "first_seen": best[2]}

    def read_hp(self, hp: int, stage: str | None) -> None:
        """HP from one player-list reading. A change only counts once the next reading repeats it (a
        rise needs 3): single-view misreads (93 -> 7 at 0.99 OCR confidence) happen."""
        if self.hp is None:
            self.hp = hp
        elif hp == self.hp:
            self._pending = None
        else:
            n = self._pending[1] + 1 if self._pending and self._pending[0] == hp else 1
            self._pending = (hp, n)
            if n >= (2 if hp < self.hp else 3):
                self.hp, self._pending = hp, None
        if stage and self.hp is not None:
            self.hp_by_round[stage] = self.hp
        self.alive = self.hp is None or self.hp > 0


@dataclass
class GameState:
    session_id: str | None = None
    recording: bool = False
    stage: str | None = None
    phase: str = "unknown"
    t_s: float = 0.0
    seq: int = -1
    players: dict[str, Player] = field(default_factory=dict)
    gold: int | None = None
    level: int | None = None
    xp: int | None = None
    xp_max: int | None = None
    streak: int | None = None
    hp: int | None = None
    shop: list[dict[str, Any] | None] = field(default_factory=list)
    shop_stage: str | None = None
    shop_names_seen: set[str] = field(default_factory=set)
    names_seen: set[str] = field(default_factory=set)      # champion/trait names, for set detection
    ended: bool = False
    #: "standard" or "double_up" (the recorder's player list, 2026-12-05); your name as Double Up lists it
    mode: str = "standard"
    self_name: str | None = None
    #: the recorder's last ``round_clock`` record (scout reminder, 2026-11-30): its data plus ``seq``
    clock: dict[str, Any] | None = None
    # the round your gold/level/XP were read in: projections count rounds from here, by stage number,
    # never by how many captures came in (two captures in one round mustn't move anything twice)
    self_stage: str | None = None
    _stage_pending: tuple[str, int] | None = None          # a big stage jump waiting for a second read

    MAX_STAGE_STEP = 2      # rounds a single read may move the stage forward; more needs a second read

    def _advance_stage(self, s: str | None) -> None:
        """Move the stage forward to ``s`` (never back). Several captures of one round leave it as is; a
        jump of more than ``MAX_STAGE_STEP`` rounds (an OCR misread like 3-2 -> 5-1, or a gap in the feed)
        only counts once the next read shows the same round."""
        if not s or stage_key(s) is None:
            return
        if self.stage is None or stage_key(self.stage) is None:
            self.stage = s
            return
        step = rounds_between(self.stage, s)
        if step is None or step <= 0:
            self._stage_pending = None          # a read of this round (or earlier) breaks a pending jump
            return
        if step <= self.MAX_STAGE_STEP:
            self.stage, self._stage_pending = s, None
            return
        n = self._stage_pending[1] + 1 if self._stage_pending and self._stage_pending[0] == s else 1
        self._stage_pending = (s, n)
        if n >= 2:
            self.stage, self._stage_pending = s, None

    def player(self, name: str, is_self: bool = False) -> Player:
        p = self.players.get(name)
        if p is None:
            p = self.players[name] = Player(name=name, is_self=is_self)
        p.is_self = p.is_self or is_self
        return p

    @property
    def me(self) -> Player:
        return self.player("self", True)

    def opponents(self) -> list[Player]:
        """Everyone you can face: in Double Up your teammate isn't one."""
        return [p for n, p in self.players.items() if n != "self" and not p.teammate]

    @property
    def double_up(self) -> bool:
        return self.mode == "double_up"

    @property
    def partner(self) -> Player | None:
        """Your Double Up teammate (None in a standard game or before the list was read)."""
        return next((p for n, p in self.players.items() if n != "self" and p.teammate), None)

    def team_of(self, name: str) -> str | None:
        p = self.players.get(name)
        return p.team if p else None

    def teams(self) -> dict[str, list[str]]:
        """Double Up teams: colour -> player names (yours includes "self")."""
        out: dict[str, list[str]] = {}
        for n, p in self.players.items():
            if p.team:
                out.setdefault(p.team, []).append(n)
        return out

    def _fold_self_name(self) -> None:
        """Double Up lists your own name: a player of that name read before the recorder knew it is you."""
        if not self.self_name:
            return
        ghost = self.players.pop(self.self_name, None)
        if ghost is None:
            return
        me = self.me
        if me.board is None or (ghost.board and (stage_key(ghost.board.stage) or (0, 0)) > (stage_key(me.board.stage) or (0, 0))):
            me.board = ghost.board
        for k, b in ghost.history.items():
            me.history.setdefault(k, b)
        me.team = me.team or ghost.team

    # ------------------------------------------------------------------ fold

    def apply(self, rec: dict[str, Any]) -> bool:
        """Fold one live record in; returns whether anything the coach shows changed."""
        typ, d = rec.get("type"), rec.get("data") or {}
        if rec.get("session_id") and rec["session_id"] != self.session_id and self.session_id is not None:
            return False                       # the caller resets the state for a new session
        self.session_id = rec.get("session_id") or self.session_id
        self.seq = max(self.seq, int(rec.get("seq", -1)))
        self.t_s = max(self.t_s, float(rec.get("t_s") or 0))
        before = self.stage
        self._advance_stage(d.get("stage"))
        if typ == "round_clock":
            # read from the HUD several times a second, so it also moves the stage on rounds you don't scout
            self.clock = {**d, "seq": rec.get("seq")}
            return self.stage != before
        if d.get("phase"):
            self.phase = d["phase"]
        if typ == "stage":
            return True
        if typ == "player_status":
            return self._players(d)
        if typ == "board_snapshot":
            return self._board(d)
        if typ == "self_snapshot":
            for k in ("gold", "level", "xp", "xp_max", "streak"):
                if d.get(k) is not None:
                    setattr(self, k, d[k])
            if any(d.get(k) is not None for k in ("gold", "level", "xp")):
                # the read's own round, unless it's ahead of the accepted stage (an unconfirmed jump)
                s = d.get("stage")
                ok = stage_key(s) is not None and (self.stage is None or stage_key(s) <= stage_key(self.stage))
                self.self_stage = s if ok else self.stage
            if d.get("health") is not None and self.me.hp is None:
                self.hp = d["health"]          # the player list is the HP source; the HUD only fills in
            if d.get("level") is not None:
                self.me.level = d["level"]
            return True
        if typ == "shop_snapshot":
            self.shop = list(d.get("slots") or [])
            self.shop_stage = d.get("stage")
            for s in self.shop:
                if s and s.get("name"):
                    self.shop_names_seen.add(s["name"])
                    self.names_seen.add(s["name"])
            return True
        if typ == "session_end":
            self.ended = True
            return True
        return False

    def _players(self, d: dict[str, Any]) -> bool:
        stage = d.get("stage")
        if d.get("mode") == "double_up":
            self.mode = "double_up"
        if d.get("self_name") and d["self_name"] != self.self_name:
            self.self_name = d["self_name"]
            self._fold_self_name()
        for row in d.get("rows") or []:
            name = "self" if row.get("is_self") else row.get("player")
            if not name or (self.self_name and name == self.self_name):
                continue
            p = self.player(name, bool(row.get("is_self")))
            p.position = row.get("position")
            if row.get("team_colour"):
                p.team = row["team_colour"]
            if row.get("teammate"):
                p.teammate = True
            hp = row.get("health")
            if hp is not None and 0 <= hp <= 150:
                p.read_hp(int(hp), stage)
            if row.get("level"):
                p.level = row["level"]
            if name == "self" and p.hp is not None:
                self.hp = p.hp
        return True

    def _board(self, d: dict[str, Any]) -> bool:
        if d.get("status") != "ok":
            return False
        owner = (d.get("owner") or {}).get("player")
        if not owner:
            return False
        if self.self_name and owner == self.self_name:
            owner = "self"
        p = self.player(owner, bool((d.get("owner") or {}).get("is_self")))
        if "item_bench" in d:                  # the bench column shows in combat views too
            p.bench = [{"item_id": b.get("item_id"), "name": b.get("name")} for b in d.get("item_bench") or []]
            p.bench_stage = d.get("stage")
        units = []
        for u in d.get("units") or []:
            if not u.get("visible", True):
                continue
            top = (u.get("top3") or [{}])[0].get("name") if u.get("top3") else None
            hero = hero_base(u.get("name"))
            if hero:
                p.hero_units.setdefault(hero, d.get("stage"))
            units.append(UnitObs(name=u.get("name"), star=u.get("star"), zone=u.get("zone") or "board",
                                 confidence=float(u.get("confidence") or 0), top=top, hero=bool(hero),
                                 items=[{"item_id": i.get("item_id"), "name": i.get("name")}
                                        for i in u.get("items") or [] if i.get("item_id") or i.get("name")]))
            if u.get("name"):
                self.names_seen.add(u["name"])
        traits = [{"name": t.get("name"), "count": t.get("count"), "active": t.get("active")}
                  for t in d.get("traits") or []]
        for t in traits:
            if t["name"]:
                self.names_seen.add(t["name"])
        augs = [a for a in d.get("augments") or [] if a.get("name")]
        for a in augs:
            p.vote_augment(a, d.get("stage"))
        # keep a planning board over a later combat board of the same round (combat has no bench info),
        # and never let a view without recognised units replace a board that had them
        if p.board is not None and d.get("combat") and not p.board.combat and p.board.stage == d.get("stage"):
            return bool(augs)
        if not units and p.board is not None and p.board.units:
            return bool(augs)
        p.board = Board(stage=d.get("stage"), t_s=float(d.get("t_s") or 0), combat=d.get("combat"),
                        units=units, traits=traits, augments=augs)
        if p.board.stage and units:
            p.history[p.board.stage] = p.board
        return True


def fold(records: list[dict[str, Any]], state: GameState | None = None) -> GameState:
    st = state or GameState()
    for r in records:
        st.apply(r)
    return st


SNAPSHOT_TYPES = (("board_snapshots", "board_snapshot"), ("player_status", "player_status"),
                  ("self_snapshots", "self_snapshot"), ("shop_snapshots", "shop_snapshot"))


def records_from_export(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """A match export's snapshots as live-feed records, in time order (for baselines and replay)."""
    sid = (doc.get("session") or {}).get("session_id")
    recs = []
    for key, typ in SNAPSHOT_TYPES:
        for s in doc.get(key) or []:
            recs.append({"type": typ, "session_id": sid, "t_ns": s.get("t_ns", 0), "t_s": s.get("t_s", 0),
                         "data": s})
    recs.sort(key=lambda r: (r["t_ns"], [t for _, t in SNAPSHOT_TYPES].index(r["type"])))
    for i, r in enumerate(recs):
        r["seq"] = i
    return recs
