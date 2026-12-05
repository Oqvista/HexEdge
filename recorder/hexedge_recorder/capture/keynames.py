"""Canonical key names shared by the config and the key listener.

Names are lowercase strings: ``"3"``, ``"a"``, ``"f9"``, ``"num3"``, ``"space"``.
Digits and letters are identified by their Windows virtual-key code, so a
mapping of ``"3"`` still matches when Shift or a non-US layout changes the
character the key produces.
"""

from __future__ import annotations

import re

# Named keys accepted in the config (subset of pynput.keyboard.Key names).
SPECIAL_KEYS: frozenset[str] = frozenset(
    {f"f{i}" for i in range(1, 25)}
    | {
        "space", "tab", "enter", "esc", "backspace", "delete", "insert",
        "home", "end", "page_up", "page_down", "up", "down", "left", "right",
        "pause", "scroll_lock", "print_screen", "caps_lock", "num_lock", "menu",
        "shift", "shift_r", "ctrl_l", "ctrl_r", "alt_l", "alt_r", "alt_gr",
        "cmd", "cmd_r",
    }
)

_NAME_RE = re.compile(r"^(?:[0-9a-z]|num[0-9])$")

# Windows virtual-key codes.
VK_DIGIT_0, VK_DIGIT_9 = 0x30, 0x39
VK_A, VK_Z = 0x41, 0x5A
VK_NUMPAD0, VK_NUMPAD9 = 0x60, 0x69


def normalize_key_name(name: str) -> str:
    """Return the canonical form of a configured key name, or raise ``ValueError``."""
    n = name.strip().lower().replace(" ", "_")
    aliases = {"escape": "esc", "return": "enter", "pgup": "page_up", "pgdn": "page_down",
               "del": "delete", "ins": "insert", "numpad": "num"}
    n = aliases.get(n, n)
    if n.startswith("numpad") and n[6:].isdigit():
        n = "num" + n[6:]
    if _NAME_RE.match(n) or n in SPECIAL_KEYS:
        return n
    raise ValueError(f"unsupported key name: {name!r}")


def name_from_vk(vk: int | None) -> str | None:
    """Map a Windows virtual-key code for a digit, letter or numpad digit to its name."""
    if vk is None:
        return None
    if VK_DIGIT_0 <= vk <= VK_DIGIT_9:
        return chr(vk)
    if VK_A <= vk <= VK_Z:
        return chr(vk).lower()
    if VK_NUMPAD0 <= vk <= VK_NUMPAD9:
        return f"num{vk - VK_NUMPAD0}"
    return None
