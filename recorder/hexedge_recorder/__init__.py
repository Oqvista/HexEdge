"""HexEdge Board Recorder: passive TFT screen + hotkey recorder for post-game analysis."""

from pathlib import Path

__version__ = "0.1.0"

#: Root of the recorder project (the directory that contains ``hexedge_recorder/``).
RECORDER_ROOT: Path = Path(__file__).resolve().parent.parent


def code_mtime() -> float:
    """Newest modification time of the package's Python files."""
    return max(p.stat().st_mtime for p in Path(__file__).resolve().parent.rglob("*.py"))


#: Code timestamp when this process imported the package. If the files on disk are newer,
#: the running server is stale and must be restarted (the UI shows a banner).
STARTED_CODE_MTIME: float = code_mtime()


def restart_needed() -> bool:
    return code_mtime() > STARTED_CODE_MTIME + 0.5
