"""Listen-only global keyboard hook that records **mapped keys only**.

Hard rules implemented here:

* The pynput listener is created with ``suppress=False``: it never blocks,
  remaps, sends or simulates input. It only observes. (The opt-in scout
  macro in :mod:`.scout` is the one part that sends keys; the listener sees
  and records those presses like yours.)
* Only keys bound in the keymap produce events. Every other keystroke is
  discarded inside the hook callback, before anything is queued, logged or
  written. This is not a keylogger, and ``tests/test_keys.py`` asserts it.
* The hook callback does a dict lookup and a non-blocking queue put, nothing
  else. Windows silently removes low-level hooks whose callback is slow
  (LowLevelHooksTimeout), so all real work happens on a dispatcher thread.
"""

from __future__ import annotations

import logging
import queue
import threading
from dataclasses import dataclass
from typing import Any, Callable

from ..clock import now_ns
from .keynames import name_from_vk

log = logging.getLogger(__name__)

VK_F1, VK_F24 = 0x70, 0x87


@dataclass(frozen=True)
class KeyEvent:
    """One press of a mapped key."""

    t_ns: int
    key: str
    action: str

    def to_json(self) -> dict[str, Any]:
        return {"t_ns": self.t_ns, "key": self.key, "action": self.action}


def key_name(key: Any) -> str | None:
    """Canonical name of a pynput key object, or None if it can't be named.

    Digits and letters are identified by virtual-key code so Shift and
    keyboard layout don't change the name. Special keys use the pynput
    ``Key`` enum name (``f9``, ``space``...).
    """
    # pynput.keyboard.Key members: have .name and .value (a KeyCode).
    name = getattr(key, "name", None)
    if isinstance(name, str) and name:
        return name.lower()
    vk = getattr(key, "vk", None)
    by_vk = name_from_vk(vk)
    if by_vk is not None:
        return by_vk
    if isinstance(vk, int) and VK_F1 <= vk <= VK_F24:
        return f"f{vk - VK_F1 + 1}"
    char = getattr(key, "char", None)
    if isinstance(char, str) and len(char) == 1 and (char.isdigit() or "a" <= char.lower() <= "z"):
        return char.lower()
    return None


class KeyFilter:
    """Maps pynput key objects to keymap actions; everything unmapped maps to None."""

    def __init__(self, keymap: dict[str, str]):
        self._keymap = dict(keymap)

    @property
    def keymap(self) -> dict[str, str]:
        return dict(self._keymap)

    def match(self, key: Any) -> tuple[str, str] | None:
        """Return ``(key_name, action)`` for a mapped key, else None."""
        name = key_name(key)
        if name is None:
            return None
        action = self._keymap.get(name)
        if action is None:
            return None
        return name, action


class KeyListener:
    """Global listen-only hook. Delivers :class:`KeyEvent` for mapped keys to ``on_event``.

    ``on_event`` runs on a dispatcher thread, never inside the OS hook.
    Auto-repeat while a key is held is suppressed: one event per physical press.
    """

    def __init__(self, keymap: dict[str, str], on_event: Callable[[KeyEvent], None]):
        self._filter = KeyFilter(keymap)
        self._on_event = on_event
        self._queue: queue.SimpleQueue[KeyEvent | None] = queue.SimpleQueue()
        self._held: set[str] = set()  # only ever contains mapped key names
        self._listener: Any = None
        self._dispatcher: threading.Thread | None = None
        self.hook_events = 0  # mapped presses seen by the hook (diagnostics)

    # -- hook callbacks (must stay fast) ---------------------------------
    def handle_press(self, key: Any) -> None:
        """Hook callback for key-down. Public so tests can drive it without OS input."""
        t = now_ns()
        m = self._filter.match(key)
        if m is None:
            return  # unmapped: dropped here, never stored
        name, action = m
        if name in self._held:
            return  # auto-repeat
        self._held.add(name)
        self.hook_events += 1
        self._queue.put(KeyEvent(t_ns=t, key=name, action=action))

    def handle_release(self, key: Any) -> None:
        """Hook callback for key-up."""
        m = self._filter.match(key)
        if m is not None:
            self._held.discard(m[0])

    # -- lifecycle --------------------------------------------------------
    def start(self) -> None:
        """Start the OS hook and the dispatcher thread."""
        from pynput import keyboard  # imported lazily so tests don't need a hook

        self._dispatcher = threading.Thread(target=self._dispatch, name="key-dispatch", daemon=True)
        self._dispatcher.start()
        self._listener = keyboard.Listener(
            on_press=self.handle_press,
            on_release=self.handle_release,
            suppress=False,  # hard rule: observe only, never block input
        )
        self._listener.start()
        log.info("key listener started (suppress=False); mapped keys: %s", sorted(self._filter.keymap))

    def start_dispatcher_only(self) -> None:
        """Start only the dispatcher (tests feed events via handle_press)."""
        self._dispatcher = threading.Thread(target=self._dispatch, name="key-dispatch", daemon=True)
        self._dispatcher.start()

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
        self._queue.put(None)
        if self._dispatcher is not None:
            self._dispatcher.join(timeout=2)
            self._dispatcher = None

    def flush(self, timeout: float = 1.0) -> None:
        """Block until all queued events have been dispatched (tests)."""
        done = threading.Event()
        self._queue.put(_Barrier(done))  # type: ignore[arg-type]
        done.wait(timeout)

    def _dispatch(self) -> None:
        while True:
            ev = self._queue.get()
            if ev is None:
                return
            if isinstance(ev, _Barrier):
                ev.done.set()
                continue
            try:
                self._on_event(ev)
            except Exception:  # never let a handler kill the dispatcher
                log.exception("key event handler failed for action %s", ev.action)


@dataclass
class _Barrier:
    done: threading.Event
