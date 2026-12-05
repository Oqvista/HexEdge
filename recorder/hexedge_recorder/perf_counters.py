"""Windows performance counters (PDH) via ctypes: per-process GPU engine load and GPU memory.

These are the counters Task Manager's GPU columns use. ``nvidia-smi`` can't
split load per process under Windows (WDDM): ``pmon`` prints ``-``.

* ``\\GPU Engine(*)\\Utilization Percentage``: one instance per process and
  engine, named ``pid_<pid>_luid_..._eng_<n>_engtype_<type>`` (types: 3D,
  Compute_0, Copy, VideoEncode, VideoDecode, ...). Per process and type the
  busiest engine counts, like Task Manager.
* ``\\GPU Process Memory(*)\\Dedicated Usage``: VRAM per process (bytes).

Wildcard instances are re-read on every sample, so processes started later
(the OCR worker, the game) show up.
"""

from __future__ import annotations

import ctypes
import re
import sys
from ctypes import wintypes
from typing import Any

PDH_FMT_DOUBLE = 0x00000200
PDH_FMT_LARGE = 0x00000400
PDH_MORE_DATA = 0x800007D2
_PID_RE = re.compile(r"pid_(\d+)_.*engtype_([A-Za-z0-9_]+)")
_PID_MEM_RE = re.compile(r"pid_(\d+)_")


class _Value(ctypes.Structure):
    class _U(ctypes.Union):
        _fields_ = [("longValue", ctypes.c_long), ("doubleValue", ctypes.c_double),
                    ("largeValue", ctypes.c_longlong), ("str", ctypes.c_wchar_p)]

    _fields_ = [("CStatus", wintypes.DWORD), ("u", _U)]


class _Item(ctypes.Structure):
    _fields_ = [("szName", ctypes.c_wchar_p), ("FmtValue", _Value)]


class PdhQuery:
    """A PDH query with named wildcard counters. ``sample()`` returns ``{counter: {instance: value}}``."""

    def __init__(self, counters: dict[str, tuple[str, int]]):
        if sys.platform != "win32":
            raise OSError("PDH is Windows-only")
        self._pdh = ctypes.WinDLL("pdh")
        self._q = wintypes.HANDLE()
        self._check(self._pdh.PdhOpenQueryW(None, None, ctypes.byref(self._q)), "PdhOpenQuery")
        self._c: dict[str, tuple[wintypes.HANDLE, int]] = {}
        for name, (path, fmt) in counters.items():
            h = wintypes.HANDLE()
            self._check(self._pdh.PdhAddEnglishCounterW(self._q, path, None, ctypes.byref(h)), f"add {path}")
            self._c[name] = (h, fmt)
        self._pdh.PdhCollectQueryData(self._q)        # rates need two samples; the first primes them

    @staticmethod
    def _check(status: int, what: str) -> None:
        if status & 0xFFFFFFFF:
            raise OSError(f"{what} failed: 0x{status & 0xFFFFFFFF:08X}")

    def _array(self, h: wintypes.HANDLE, fmt: int) -> dict[str, float]:
        size, count = wintypes.DWORD(0), wintypes.DWORD(0)
        st = self._pdh.PdhGetFormattedCounterArrayW(h, fmt, ctypes.byref(size), ctypes.byref(count), None)
        if (st & 0xFFFFFFFF) != PDH_MORE_DATA or size.value == 0:
            return {}
        buf = (ctypes.c_byte * size.value)()
        st = self._pdh.PdhGetFormattedCounterArrayW(h, fmt, ctypes.byref(size), ctypes.byref(count), buf)
        if st & 0xFFFFFFFF:
            return {}
        items = ctypes.cast(buf, ctypes.POINTER(_Item))
        out = {}
        for i in range(count.value):
            it = items[i]
            if it.FmtValue.CStatus not in (0, 1):     # PDH_CSTATUS_VALID_DATA / NEW_DATA
                continue
            out[it.szName] = float(it.FmtValue.u.doubleValue if fmt == PDH_FMT_DOUBLE else it.FmtValue.u.largeValue)
        return out

    def sample(self) -> dict[str, dict[str, float]]:
        self._pdh.PdhCollectQueryData(self._q)
        return {name: self._array(h, fmt) for name, (h, fmt) in self._c.items()}

    def close(self) -> None:
        if self._q:
            self._pdh.PdhCloseQuery(self._q)
            self._q = wintypes.HANDLE()


class GpuCounters:
    """Per-process GPU load by engine type (%) and dedicated VRAM (MB)."""

    def __init__(self) -> None:
        self._q = PdhQuery({"eng": (r"\GPU Engine(*)\Utilization Percentage", PDH_FMT_DOUBLE),
                            "mem": (r"\GPU Process Memory(*)\Dedicated Usage", PDH_FMT_LARGE)})

    def sample(self) -> dict[int, dict[str, Any]]:
        """``{pid: {"engines": {type: percent}, "vram_mb": float}}``."""
        raw = self._q.sample()
        out: dict[int, dict[str, Any]] = {}
        for inst, v in raw["eng"].items():
            m = _PID_RE.search(inst)
            if not m:
                continue
            pid, typ = int(m.group(1)), m.group(2).split("_")[0]   # Compute_0 -> Compute
            eng = out.setdefault(pid, {"engines": {}, "vram_mb": 0.0})["engines"]
            eng[typ] = max(eng.get(typ, 0.0), v)
        for inst, v in raw["mem"].items():
            m = _PID_MEM_RE.search(inst)
            if m:
                out.setdefault(int(m.group(1)), {"engines": {}, "vram_mb": 0.0})["vram_mb"] += v / 1e6
        return out

    def close(self) -> None:
        self._q.close()
