"""SQLite store of the built data: ``data/hexedge.sqlite`` (one database for all sessions).

Written by the pipeline's ``build`` stage; a session's rows are replaced as a
whole each time it is built, so re-running is idempotent. Query it with any
SQLite tool, e.g. every 3-star unit you've seen::

    SELECT s.session_id, pr.stage, pr.player, u.champion, u.items_json
    FROM units u JOIN player_rounds pr ON pr.id = u.player_round_id
    JOIN sessions s ON s.session_id = pr.session_id WHERE u.star = 3;

Migrations: ``PRAGMA user_version``; each entry of ``MIGRATIONS`` runs once, in order.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import AppConfig

MIGRATIONS = [
    """
    CREATE TABLE sessions (
        session_id TEXT PRIMARY KEY,
        t0_wall TEXT, duration_s REAL, status TEXT, built_wall TEXT NOT NULL
    );
    CREATE TABLE rounds (
        session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
        stage TEXT, t_start_s REAL, t_end_s REAL, views INTEGER,
        PRIMARY KEY (session_id, stage)
    );
    CREATE TABLE player_rounds (
        id INTEGER PRIMARY KEY,
        session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
        stage TEXT, player TEXT NOT NULL, is_self INTEGER NOT NULL, view_idx INTEGER, t_s REAL, phase TEXT,
        combat INTEGER, owner_confidence REAL, health INTEGER, level INTEGER, gold INTEGER, xp INTEGER,
        xp_max INTEGER, streak INTEGER, board_units INTEGER, bench_units INTEGER, flags TEXT
    );
    CREATE INDEX player_rounds_session ON player_rounds(session_id, stage);
    CREATE TABLE units (
        player_round_id INTEGER NOT NULL REFERENCES player_rounds(id) ON DELETE CASCADE,
        uid TEXT, champion TEXT, champion_id TEXT, confidence REAL, source TEXT, star INTEGER,
        zone TEXT, cell TEXT, bench_slot INTEGER, first_stage TEXT, inferred_from TEXT, flags TEXT,
        items_json TEXT, crop_id TEXT, covered REAL
    );
    CREATE INDEX units_round ON units(player_round_id);
    CREATE INDEX units_champion ON units(champion);
    CREATE TABLE traits (
        player_round_id INTEGER NOT NULL REFERENCES player_rounds(id) ON DELETE CASCADE,
        name TEXT, trait_id TEXT, count INTEGER, active INTEGER, confidence REAL
    );
    """,
]


class Database:
    _lock = threading.Lock()

    def __init__(self, cfg: AppConfig, path: Path | None = None):
        self.path = path or cfg.data_dir / "hexedge.sqlite"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as con:
            self._migrate(con)

    def connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")
        return con

    @staticmethod
    def _migrate(con: sqlite3.Connection) -> None:
        v = con.execute("PRAGMA user_version").fetchone()[0]
        for i, sql in enumerate(MIGRATIONS[v:], start=v + 1):
            with con:
                con.executescript(sql)
                con.execute(f"PRAGMA user_version = {i}")

    def write_session(self, session_id: str, manifest: dict[str, Any], rounds: list[dict[str, Any]],
                      player_rounds: list[dict[str, Any]], t0: int) -> None:
        """Replace everything stored for this session."""
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock, closing(self.connect()) as con, con:
            con.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            con.execute("INSERT INTO sessions VALUES (?, ?, ?, ?, ?)",
                        (session_id, manifest.get("t0_wall"), manifest.get("duration_s"), manifest.get("status"), now))
            seen: set[Any] = set()
            for r in rounds:
                if r["stage"] in seen:
                    continue
                seen.add(r["stage"])
                con.execute("INSERT INTO rounds VALUES (?, ?, ?, ?, ?)",
                            (session_id, r["stage"], r["t_start_s"], r["t_end_s"], len(r["views"])))
            for pr in player_rounds:
                cur = con.execute(
                    "INSERT INTO player_rounds (session_id, stage, player, is_self, view_idx, t_s, phase, combat, "
                    "owner_confidence, health, level, gold, xp, xp_max, streak, board_units, bench_units, flags) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (session_id, pr["stage"], pr["player"], int(pr["is_self"]), pr["view_idx"], pr["t_s"], pr["phase"],
                     None if pr["combat"] is None else int(pr["combat"]), pr["owner_confidence"], pr["health"],
                     pr["level"], pr["gold"], pr["xp"], pr["xp_max"], pr["streak"], pr["board_units"],
                     pr["bench_units"], ",".join(pr["flags"])))
                rid = cur.lastrowid
                con.executemany(
                    "INSERT INTO units VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [(rid, u["uid"], u["name"], u["champion_id"], u["confidence"], u["source"], u["star"], u["zone"],
                      u["cell"], u["bench_slot"], u["first_stage"], u["inferred_from"], ",".join(u["flags"]),
                      json.dumps(u["items"], ensure_ascii=False), u["crop_id"], u.get("covered"))
                     for u in pr["units"]])
                con.executemany("INSERT INTO traits VALUES (?, ?, ?, ?, ?, ?)",
                                [(rid, t["name"], t["trait_id"], t["count"], int(t["active"]), t["confidence"])
                                 for t in pr["traits"]])

    def delete_session(self, session_id: str) -> None:
        with self._lock, closing(self.connect()) as con, con:
            con.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))

    def query(self, sql: str, args: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with closing(self.connect()) as con:
            return [dict(r) for r in con.execute(sql, args).fetchall()]
