"""Is the game running? (process-name check only; the game process is never touched).

``analysis.game_process`` is a comma-separated list of process names. TFT runs
as ``TFTClient-Win64-Shipping.exe`` (seen 2026-11-28, PBE); ``League of
Legends.exe`` is the older client.
"""

from __future__ import annotations

import psutil


def process_names(setting: str) -> list[str]:
    """``"A.exe, B.exe"`` -> ``["a.exe", "b.exe"]`` (lower case)."""
    return [n.strip().lower() for n in setting.split(",") if n.strip()]


def find_game(setting: str) -> int | None:
    """PID of the first running process whose name is in ``setting``, or None."""
    names = process_names(setting)
    for p in psutil.process_iter(["name"]):
        try:
            if (p.info.get("name") or "").lower() in names:
                return p.pid
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return None


def game_running(setting: str) -> bool:
    """True if any process named in ``setting`` (case-insensitive) exists."""
    return find_game(setting) is not None
