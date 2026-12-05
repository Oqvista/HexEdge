"""The live feed: ``<session>/export/live.jsonl``, written while you play.

* One JSON record per line (``hexedge-recorder-live/1``, see :mod:`.models`),
  validated before it's written. ``seq`` counts 0, 1, 2, ... per session, so a
  consumer resumes with "everything after the last ``seq`` I have".
* Each line is flushed as soon as it's written, so a crash keeps every record
  up to the crash, and another process can tail the file.
* After the game the ``export`` stage appends ``export_ready`` when
  ``export/match.json`` is written.

Readers (:class:`FeedTail`) only consume complete lines, so a line that is
still being written is picked up on the next poll.
"""

from __future__ import annotations

import bisect
import json
import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .models import LIVE_ADAPTER, LIVE_SCHEMA

log = logging.getLogger(__name__)


def feed_path(session_dir: Path) -> Path:
    return session_dir / "export" / "live.jsonl"


def _last_seq(path: Path) -> int:
    last = -1
    try:
        with path.open("rb") as f:
            for line in f:
                try:
                    last = max(last, int(json.loads(line)["seq"]))
                except (ValueError, KeyError, TypeError):
                    continue
    except FileNotFoundError:
        pass
    return last


class LiveFeedWriter:
    """Thread-safe appender. ``emit`` validates the record against the live schema, writes and flushes it."""

    def __init__(self, session_dir: Path, t0_ns: int, t0_wall: datetime):
        self.path = feed_path(session_dir)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.session_id = session_dir.name
        self.t0_ns = t0_ns
        self.t0_wall = t0_wall if t0_wall.tzinfo else t0_wall.replace(tzinfo=timezone.utc)
        self._lock = threading.Lock()
        self.seq = _last_seq(self.path) + 1
        self._f = self.path.open("a", encoding="utf-8", newline="\n")

    def t_now_ns(self) -> int:
        """Session-clock time of 'now' via the wall clock (valid even in a later app run)."""
        return self.t0_ns + int((datetime.now(timezone.utc) - self.t0_wall).total_seconds() * 1e9)

    def emit(self, type_: str, t_ns: int, data: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._f.closed:
                raise RuntimeError("live feed is closed")
            rec = {"schema": LIVE_SCHEMA, "seq": self.seq, "type": type_, "session_id": self.session_id,
                   "t_ns": int(t_ns), "t_s": round((t_ns - self.t0_ns) / 1e9, 3),
                   "wall": (self.t0_wall + timedelta(microseconds=(t_ns - self.t0_ns) / 1000))
                   .isoformat(timespec="milliseconds"),
                   "data": data}
            line = LIVE_ADAPTER.dump_json(LIVE_ADAPTER.validate_python(rec), by_alias=True).decode("utf-8")
            self._f.write(line + "\n")
            self._f.flush()
            self.seq += 1
            return json.loads(line)

    def close(self) -> None:
        with self._lock:
            if not self._f.closed:
                self._f.close()


def append_record(session_dir: Path, type_: str, data: dict[str, Any]) -> dict[str, Any] | None:
    """Append one record to an existing feed (used after the game, possibly in a later app run)."""
    from ..capture.session import read_manifest

    m = read_manifest(session_dir) or {}
    try:
        t0_ns, t0_wall = int(m["t0_ns"]), datetime.fromisoformat(m["t0_wall"])
    except (KeyError, TypeError, ValueError):
        log.warning("live feed of %s: manifest lacks t0; record %s not appended", session_dir.name, type_)
        return None
    w = LiveFeedWriter(session_dir, t0_ns, t0_wall)
    try:
        return w.emit(type_, w.t_now_ns(), data)
    finally:
        w.close()


class FeedTail:
    """Incremental reader of one ``live.jsonl``. Thread-safe; re-reads only what was appended."""

    def __init__(self, path: Path):
        self.path = path
        self._off = 0
        self._recs: list[dict[str, Any]] = []
        self._seqs: list[int] = []
        self._lock = threading.Lock()

    def poll(self) -> int:
        """Read newly appended complete lines; returns how many records were added."""
        with self._lock:
            try:
                size = self.path.stat().st_size
            except OSError:
                return 0
            if size < self._off:                      # replaced or truncated: start over
                self._off, self._recs, self._seqs = 0, [], []
            if size == self._off:
                return 0
            with self.path.open("rb") as f:
                f.seek(self._off)
                chunk = f.read(size - self._off)
            end = chunk.rfind(b"\n")
            if end < 0:
                return 0
            n = 0
            for line in chunk[:end].split(b"\n"):
                try:
                    rec = json.loads(line)
                    seq = int(rec["seq"])
                except (ValueError, KeyError, TypeError):
                    continue
                if self._seqs and seq <= self._seqs[-1]:
                    continue
                self._recs.append(rec)
                self._seqs.append(seq)
                n += 1
            self._off += end + 1
            return n

    @property
    def next_seq(self) -> int:
        return self._seqs[-1] + 1 if self._seqs else 0

    def since(self, seq: int, limit: int = 1000) -> list[dict[str, Any]]:
        self.poll()
        with self._lock:
            i = bisect.bisect_left(self._seqs, seq)
            return self._recs[i:i + limit]

    def wait(self, seq: int, timeout: float, limit: int = 1000, step: float = 0.2) -> list[dict[str, Any]]:
        """Like :meth:`since`, but block up to ``timeout`` seconds until there is something."""
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            out = self.since(seq, limit)
            if out or time.monotonic() >= deadline:
                return out
            time.sleep(step)
