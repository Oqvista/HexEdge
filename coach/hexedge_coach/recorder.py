"""Client for the recorder's HTTP API (read-only GETs on 127.0.0.1)."""

from __future__ import annotations

import logging
from typing import Any

import httpx

log = logging.getLogger(__name__)


class RecorderError(RuntimeError):
    pass


class Recorder:
    def __init__(self, base: str, client: httpx.Client | None = None):
        self.base = base.rstrip("/")
        self.http = client or httpx.Client(timeout=httpx.Timeout(35.0, connect=3.0))

    def _get(self, path: str, **params: Any) -> Any:
        try:
            r = self.http.get(f"{self.base}{path}", params=params or None)
        except httpx.HTTPError as e:
            raise RecorderError(f"recorder not reachable at {self.base} ({type(e).__name__})") from e
        if r.status_code == 404:
            return None
        if r.status_code != 200:
            raise RecorderError(f"recorder {path}: HTTP {r.status_code}")
        return r.json()

    def status(self) -> dict[str, Any] | None:
        return self._get("/api/status")

    def live(self, since: int, wait: float = 10.0) -> dict[str, Any] | None:
        """``{"session_id", "recording", "next_seq", "records"}`` of the active (or newest) live feed."""
        return self._get("/api/live", since=since, wait=wait, limit=1000)

    def session_live(self, sid: str, since: int = 0, limit: int = 1000) -> dict[str, Any] | None:
        return self._get(f"/api/sessions/{sid}/live", since=since, limit=limit)

    def session_records(self, sid: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        since = 0
        while True:
            r = self.session_live(sid, since)
            if not r or not r["records"]:
                return out
            out.extend(r["records"])
            since = r["next_seq"]
            if since >= r.get("available", since):
                return out

    def sessions(self) -> list[dict[str, Any]]:
        return self._get("/api/sessions") or []

    def export(self, sid: str) -> dict[str, Any] | None:
        return self._get(f"/api/sessions/{sid}/export")


class FileRecorder(Recorder):
    """Reads a recorder's data folder directly (tests, and ``eval`` without the recorder running)."""

    def __init__(self, sessions_dir):
        from pathlib import Path

        self.dir = Path(sessions_dir)
        self.base = str(self.dir)

    def _feed(self, sid: str) -> list[dict[str, Any]]:
        import json

        f = self.dir / sid / "export" / "live.jsonl"
        if not f.exists():
            return []
        out = []
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
        return out

    def status(self) -> dict[str, Any] | None:
        return {"state": "idle"}

    def session_live(self, sid: str, since: int = 0, limit: int = 1000) -> dict[str, Any] | None:
        recs = [r for r in self._feed(sid) if r["seq"] >= since][:limit]
        if not (self.dir / sid / "export" / "live.jsonl").exists():
            return None
        return {"session_id": sid, "recording": False, "next_seq": recs[-1]["seq"] + 1 if recs else since,
                "available": len(self._feed(sid)), "records": recs}

    def live(self, since: int, wait: float = 0.0) -> dict[str, Any] | None:
        ids = sorted((d.name for d in self.dir.iterdir() if (d / "export" / "live.jsonl").exists()), reverse=True)
        return self.session_live(ids[0], since) if ids else None

    def sessions(self) -> list[dict[str, Any]]:
        import json

        out = []
        for d in sorted(self.dir.iterdir(), reverse=True):
            if not d.is_dir():
                continue
            try:
                status = json.loads((d / "manifest.json").read_text(encoding="utf-8")).get("status")
            except (OSError, ValueError):
                status = None
            out.append({"id": d.name, "status": status, "active": status == "recording",
                        "live_feed": (d / "export" / "live.jsonl").exists(),
                        "export": (d / "export" / "match.json").exists()})
        return out

    def export(self, sid: str) -> dict[str, Any] | None:
        import json

        f = self.dir / sid / "export" / "match.json"
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
