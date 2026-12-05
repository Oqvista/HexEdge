"""Coach settings: ``coach/config.toml`` (copied from ``config.example.toml`` on first run)."""

from __future__ import annotations

import shutil
import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOOPBACK = {"127.0.0.1", "localhost"}


@dataclass
class Config:
    host: str = "127.0.0.1"
    port: int = 8766
    recorder_url: str = "http://127.0.0.1:8765"
    data_set: str = "auto"            # auto | pbe | live
    data_dir: Path = ROOT / "data"
    refresh_hours: float = 6.0

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache" / "metatft"


def load(path: Path | None = None) -> Config:
    path = path or ROOT / "config.toml"
    if not path.exists() and (ROOT / "config.example.toml").exists() and path == ROOT / "config.toml":
        shutil.copyfile(ROOT / "config.example.toml", path)
    raw = tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    srv, rec, meta = raw.get("server", {}), raw.get("recorder", {}), raw.get("metatft", {})
    cfg = Config(host=srv.get("host", "127.0.0.1"), port=int(srv.get("port", 8766)),
                 recorder_url=rec.get("url", "http://127.0.0.1:8765").rstrip("/"),
                 data_set=meta.get("data_set", "auto"), refresh_hours=float(meta.get("refresh_hours", 6.0)))
    if raw.get("storage", {}).get("data_dir"):
        d = Path(raw["storage"]["data_dir"])
        cfg.data_dir = d if d.is_absolute() else ROOT / d
    if cfg.host not in LOOPBACK:
        raise ValueError(f"server.host must be loopback (127.0.0.1), not {cfg.host!r}")
    host = cfg.recorder_url.split("//", 1)[-1].split(":", 1)[0].split("/", 1)[0]
    if host not in LOOPBACK:
        raise ValueError(f"recorder.url must point at this machine, not {host!r}")
    if cfg.data_set not in ("auto", "pbe", "live"):
        raise ValueError("metatft.data_set must be auto, pbe or live")
    return cfg
