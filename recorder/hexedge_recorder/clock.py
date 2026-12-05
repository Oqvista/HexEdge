"""Single monotonic clock shared by frames and key events.

Everything in a session is timestamped with :func:`now_ns`, which is
``time.perf_counter_ns()``. On Windows this is QueryPerformanceCounter, the same
clock DXGI uses for present times, so frame and key timestamps are directly
comparable. A :class:`ClockAnchor` ties the monotonic clock to wall-clock time
once per session so results can be joined with Riot match timestamps.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone


def now_ns() -> int:
    """Return the session clock in nanoseconds (monotonic, high resolution)."""
    return time.perf_counter_ns()


@dataclass(frozen=True)
class ClockAnchor:
    """A pair (monotonic ns, wall-clock UTC) sampled at the same instant."""

    t0_ns: int
    wall_utc: datetime

    @classmethod
    def capture(cls) -> "ClockAnchor":
        """Sample both clocks back-to-back; take the midpoint of two monotonic reads."""
        a = time.perf_counter_ns()
        wall = datetime.now(timezone.utc)
        b = time.perf_counter_ns()
        return cls(t0_ns=(a + b) // 2, wall_utc=wall)

    @property
    def wall_iso(self) -> str:
        """Wall-clock time of ``t0_ns`` as ISO 8601 with UTC offset."""
        return self.wall_utc.isoformat(timespec="milliseconds")

    def to_wall(self, t_ns: int) -> datetime:
        """Convert a session-clock timestamp to wall-clock UTC."""
        return self.wall_utc + timedelta(microseconds=(t_ns - self.t0_ns) / 1000)

    def rel_s(self, t_ns: int) -> float:
        """Seconds since ``t0_ns``."""
        return (t_ns - self.t0_ns) / 1e9
