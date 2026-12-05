"""Sounds the recorder plays on this PC (the scout reminder's chime).

Played asynchronously through ``winsound`` (Windows' own player), so it never blocks a reader thread and
needs nothing installed. The built-in chime is generated once into the cache as a small WAV.
"""

from __future__ import annotations

import logging
import sys
import wave
from pathlib import Path
from typing import Callable

import numpy as np

log = logging.getLogger(__name__)
RATE = 44100


def chime_wav(path: Path, volume: float = 0.5) -> Path:
    """Two rising notes, twice (about 0.6 s): clear over game audio without being harsh."""
    notes = [(1046.5, 0.11), (1568.0, 0.16), (0.0, 0.06), (1046.5, 0.11), (1568.0, 0.18)]
    parts = []
    for f, d in notes:
        t = np.arange(int(RATE * d)) / RATE
        if f == 0:
            parts.append(np.zeros_like(t))
            continue
        env = np.minimum(1.0, t / 0.008) * np.exp(-t * 9.0)               # quick attack, bell-like decay
        tone = np.sin(2 * np.pi * f * t) + 0.25 * np.sin(2 * np.pi * 2 * f * t)
        parts.append(tone * env)
    sig = np.concatenate(parts)
    sig = sig / max(1e-9, float(np.abs(sig).max())) * float(np.clip(volume, 0.05, 1.0))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((sig * 32767).astype("<i2").tobytes())
    return path


def make_chime(cache_dir: Path, sound_file: str = "", volume: float = 0.5) -> Callable[[], None] | None:
    """A function that plays the reminder sound without blocking; None off Windows or if no file can be made."""
    if sys.platform != "win32":
        return None
    try:
        import winsound
    except ImportError:
        return None
    if sound_file:
        p = Path(sound_file)
        if not p.is_file():
            log.warning("scout_reminder.sound_file %s not found; using the built-in chime", sound_file)
            p = None
    else:
        p = None
    if p is None:
        try:
            p = chime_wav(cache_dir / f"scout_chime_{int(round(volume * 100))}.wav", volume)
        except OSError:
            log.exception("could not write the chime")
            return None
    flags = winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT
    path = str(p)

    def play() -> None:
        winsound.PlaySound(path, flags)

    return play
