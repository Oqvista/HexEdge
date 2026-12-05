"""Logging to ``data/logs/`` with a redaction filter for secrets.

Logs never contain the Riot API key (redacted if it ever appears) and must not
contain other players' names: analysis code logs ids and counts, never OCR text.
"""

from __future__ import annotations

import logging
import logging.handlers
from pathlib import Path

from .config import riot_api_key


class RedactSecrets(logging.Filter):
    """Replace the Riot API key with ``<redacted>`` in every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        key = riot_api_key()
        if key:
            msg = record.getMessage()
            if key in msg:
                record.msg = msg.replace(key, "<redacted>")
                record.args = None
        return True


def setup_logging(logs_dir: Path, level: int = logging.INFO, console: bool = True) -> None:
    logs_dir.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(level)
    for h in list(root.handlers):
        root.removeHandler(h)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    fh = logging.handlers.RotatingFileHandler(logs_dir / "recorder.log", maxBytes=5_000_000, backupCount=5,
                                              encoding="utf-8")
    fh.setFormatter(fmt)
    fh.addFilter(RedactSecrets())
    root.addHandler(fh)
    if console:
        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        ch.addFilter(RedactSecrets())
        root.addHandler(ch)
    for noisy in ("comtypes", "httpx", "httpcore", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
