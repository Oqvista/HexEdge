"""Scout macro: one hotkey press cycles once through the lobby with the ``next_board`` key.

User request 2026-11-28. This is the only part of the recorder that **sends**
input (the key listener still only observes). It is off unless ``keys.scout``
is bound, and it only presses keys while TFT is the foreground window.

Pacing: after each press it waits until the recording has a settled frame of
the new board, by the same rule the live view picker uses (``segment.select_frame``):
the camera cut has happened (or ``settle_ms`` passed) and then three frames in
a row are still. Then it presses again at once. So it runs as fast as the game
allows (about 0.5 s per board in planning) and only as slow as needed (combat
boards never stand still; they get their share of the time budget, then it
moves on). The whole cycle never takes longer than ``scout.max_total_s``
(at most 10 s): each press gets ``remaining time / remaining presses``.

Presses: one ``next_board`` per opponent still alive (from the live player
list; 7 if unknown), then ``own_board`` (if bound, else one more
``next_board``) to return to your board. Pressing the hotkey again cancels.
"""

from __future__ import annotations

import ctypes
import logging
import sys
import threading
import time
from typing import Any, Callable

from ..config import AppConfig

log = logging.getLogger(__name__)

_VK_SPECIAL = {"space": 0x20, "tab": 0x09, "enter": 0x0D, "esc": 0x1B, "backspace": 0x08, "delete": 0x2E,
               "insert": 0x2D, "home": 0x24, "end": 0x23, "page_up": 0x21, "page_down": 0x22, "up": 0x26,
               "down": 0x28, "left": 0x25, "right": 0x27, **{f"f{i}": 0x6F + i for i in range(1, 25)}}


def vk_of(name: str) -> int | None:
    """Windows virtual-key code of a canonical key name (``"3"``, ``"a"``, ``"num3"``, ``"f8"``...)."""
    if len(name) == 1 and (name.isdigit() or "a" <= name <= "z"):
        return ord(name.upper())
    if name.startswith("num") and name[3:].isdigit():
        return 0x60 + int(name[3:])
    return _VK_SPECIAL.get(name)


# -- Windows input -------------------------------------------------------------------------------

if sys.platform == "win32":
    from ctypes import wintypes

    class _KEYBDINPUT(ctypes.Structure):
        _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                    ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]

    class _MOUSEINPUT(ctypes.Structure):     # only for the union's size
        _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                    ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]

    class _INPUTUNION(ctypes.Union):
        _fields_ = [("ki", _KEYBDINPUT), ("mi", _MOUSEINPUT)]

    class _INPUT(ctypes.Structure):
        _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]

    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int)
    _user32.MapVirtualKeyW.argtypes = (wintypes.UINT, wintypes.UINT)
    _user32.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))


def _send(scan: int, up: bool) -> None:
    KEYEVENTF_SCANCODE, KEYEVENTF_KEYUP, INPUT_KEYBOARD = 0x0008, 0x0002, 1
    inp = _INPUT(type=INPUT_KEYBOARD)
    inp.u.ki = _KEYBDINPUT(wVk=0, wScan=scan, dwFlags=KEYEVENTF_SCANCODE | (KEYEVENTF_KEYUP if up else 0),
                           time=0, dwExtraInfo=0)
    if _user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT)) != 1:
        raise OSError(ctypes.get_last_error(), "SendInput failed")


def press_key(name: str, hold_s: float = 0.03) -> None:
    """Tap a key by scan code (games read scan codes, not virtual keys)."""
    vk = vk_of(name)
    if vk is None:
        raise ValueError(f"can't send key {name!r}")
    scan = _user32.MapVirtualKeyW(vk, 0)      # MAPVK_VK_TO_VSC
    _send(scan, up=False)
    time.sleep(hold_s)
    _send(scan, up=True)


def foreground_process() -> str | None:
    """Executable name of the foreground window's process."""
    try:
        import psutil

        hwnd = _user32.GetForegroundWindow()
        pid = wintypes.DWORD()
        _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return psutil.Process(pid.value).name() if pid.value else None
    except Exception:
        return None


# -- the macro -----------------------------------------------------------------------------------

class ScoutMacro:
    """Runs one lobby cycle per :meth:`trigger` on its own thread (a second trigger cancels)."""

    def __init__(self, cfg: AppConfig, recording: Callable[[], bool], live: Callable[[], Any],
                 press: Callable[[str], None] | None = None, foreground: Callable[[], str | None] | None = None,
                 clock: Callable[[], float] = time.monotonic):
        self.cfg = cfg
        self._recording = recording
        self._live = live                 # -> the active LiveAnalyzer (or None: no recording / live off)
        self._press = press or (lambda k: press_key(k, cfg.scout.hold_ms / 1000))
        self._foreground = foreground or foreground_process
        self._clock = clock
        self._games = {n.strip().lower() for n in cfg.analysis.game_process.split(",") if n.strip()}
        self._thread: threading.Thread | None = None
        self._cancel = threading.Event()
        self.last: dict[str, Any] | None = None     # summary of the last run (status API, tests)

    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def trigger(self) -> None:
        if self.running():
            self._cancel.set()
            return
        self._cancel.clear()
        self._thread = threading.Thread(target=self._safe_run, name="scout-macro", daemon=True)
        self._thread.start()

    def wait(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    def _game_in_front(self) -> bool:
        if not self.cfg.scout.require_foreground:
            return True
        fg = self._foreground()
        return bool(fg) and fg.lower() in self._games

    def plan(self, live: Any) -> list[str]:
        """Keys to press: one ``next_board`` per opponent alive, then back to your own board."""
        alive = live.alive_players() if live is not None and hasattr(live, "alive_players") else None
        opponents = max(1, min(7, (alive or 8) - 1))
        keys = [self.cfg.keys.next_board] * opponents
        if self.cfg.scout.return_home:
            keys.append(self.cfg.keys.own_board or self.cfg.keys.next_board)
        return keys

    def _safe_run(self) -> None:
        try:
            self.last = self.run()
        except Exception as e:
            log.exception("scout macro failed")
            self.last = {"status": "failed", "error": f"{type(e).__name__}: {e}"}

    def run(self) -> dict[str, Any]:
        live = self._live()
        if self.cfg.scout.require_recording and not self._recording():
            log.info("scout macro: not recording, nothing pressed")
            return {"status": "not_recording", "presses": 0}
        if not self._game_in_front():
            log.info("scout macro: the game is not the foreground window, nothing pressed")
            return {"status": "not_foreground", "presses": 0}
        keys = self.plan(live)
        t0 = self._clock()
        deadline = t0 + self.cfg.scout.max_total_s
        waits: list[dict[str, Any]] = []
        status = "done"
        for n, key in enumerate(keys):
            if self._cancel.is_set():
                status = "cancelled"
                break
            if not self._game_in_front():
                status = "not_foreground"
                break
            before = live.view_count() if live is not None else 0
            self._press(key)
            budget = (deadline - self._clock()) / (len(keys) - n)
            if live is not None:
                ok, ms = live.wait_settled(before, max(0.0, budget), self._cancel)
            else:                           # no live frame picker: a fixed pace that fits settle + 3 frames
                ms = min(budget, self.cfg.scout.fallback_gap_s) * 1000
                self._cancel.wait(ms / 1000)
                ok = None
            waits.append({"key": key, "settled": ok, "ms": round(ms)})
        out = {"status": status, "presses": len(waits), "planned": len(keys),
               "duration_s": round(self._clock() - t0, 2), "steps": waits}
        log.info("scout macro: %s, %d/%d presses in %.2f s (%d settled)", status, len(waits), len(keys),
                 out["duration_s"], sum(1 for w in waits if w["settled"]))
        return out
