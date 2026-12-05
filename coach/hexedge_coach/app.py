"""The coach web app (FastAPI on 127.0.0.1:8766), separate from the recorder.

* Follows the recorder's live feed (``GET /api/live`` long-poll on 127.0.0.1:8765) in a thread and
  keeps the game state; ``/api/state`` and ``/ws/coach`` give the coach's view of it.
* ``/api/replay`` shows the coach at any point of a recorded game.
* MetaTFT data loads from the cache at start; it's fetched when missing or older than
  ``refresh_hours``, and never while the recorder is recording.
* Same local-only rules as the recorder: loopback only, the ``Host`` header must be this server, and
  state-changing requests need the header ``X-HexEdge-Coach: 1``. Nothing is drawn over the game.
"""

from __future__ import annotations

import asyncio
import logging
import re
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse

from . import __version__
from . import icons as ICONS
from .config import Config
from .engine import Engine
from .recorder import RecorderError

log = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"
CSRF = "X-HexEdge-Coach"
SAFE = {"GET", "HEAD", "OPTIONS"}
ICON_ID = re.compile(r"[A-Za-z0-9_]{1,80}")


class Follower:
    """Thread that long-polls the recorder's live feed and folds new records into the engine."""

    def __init__(self, engine: Engine, cfg: Config):
        self.engine, self.cfg = engine, cfg
        self.version = 0
        self.recording = False
        self.connected = False
        self.error: str | None = None
        self.last_record_wall: float | None = None
        self._stop = threading.Event()
        self._t: threading.Thread | None = None
        self._since = 0
        self._adopt_checked: str | None = None             # finished game whose export was checked for its mode
        #: the latest scout reminder / phase record, sent to the page on its own (no view recompute)
        self.clock: dict[str, Any] | None = None
        self.clock_version = 0

    def start(self) -> "Follower":
        self._t = threading.Thread(target=self._run, name="coach-follow", daemon=True)
        self._t.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        last_base = 0.0
        while not self._stop.is_set():
            try:
                r = self.engine.recorder.live(self._since, wait=10.0)
                self.connected, self.error = True, None
            except RecorderError as e:
                self.connected, self.error = False, str(e)
                self._stop.wait(3.0)
                continue
            if r is None:                                       # recorder up, no feed yet
                self._stop.wait(2.0)
                continue
            self.recording = bool(r.get("recording"))
            if r["session_id"] != self.engine.state.session_id:
                self.engine.reset(r["session_id"])
                self.version += 1
                self.clock = None
                if self._since != 0:
                    self._since = 0
                    continue                                    # refetch the new session from its start
            recs = r.get("records") or []
            if recs:
                self._since = r["next_seq"]
                self.last_record_wall = time.time()
                if self.engine.apply(recs):
                    self.version += 1
                clocks = [x for x in recs if x.get("type") == "round_clock"]
                if clocks:
                    self.clock = {**(clocks[-1].get("data") or {}), "seq": clocks[-1].get("seq"),
                                  "session_id": clocks[-1].get("session_id")}
                    self.clock_version += 1
                self.engine.detect_set()
                if any(x.get("type") in ("session_end", "export_ready") for x in recs):
                    self._adopt_checked = None                  # analysed (again): check its export
                    threading.Thread(target=self.engine.refresh_baseline, daemon=True).start()
            if not self.recording and time.time() - last_base > 600:
                last_base = time.time()
                threading.Thread(target=self.engine.refresh_baseline, daemon=True).start()
            sid = self.engine.state.session_id
            if not recs and not self.recording and sid and self._adopt_checked != sid:
                self._adopt_checked = sid                       # caught up on a finished game: once per game
                if self.engine.adopt_export(sid):
                    self.version += 1
            if not recs:
                self._stop.wait(0.5)


def create_app(cfg: Config, engine: Engine | None = None, follow: bool = True) -> FastAPI:
    engine = engine or Engine(cfg)
    follower = Follower(engine, cfg)
    allowed = {f"127.0.0.1:{cfg.port}", f"localhost:{cfg.port}"}

    def maybe_fetch() -> None:
        def stale(m) -> bool:
            age = None if m is None else (m.fetched.get("comps") or 0)
            return m is None or age is None or age > cfg.refresh_hours * 3600

        if stale(engine.meta("standard")) or stale(engine.metas.get((False, True))):
            if follower.recording:
                log.info("MetaTFT refresh postponed: the recorder is recording")
                return
            engine.load_all(offline=False)
            engine.refresh_baseline(force=True)
            ICONS.sync_all(engine.client)                   # icons for any new champions; between games only

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await asyncio.to_thread(engine.load_all, True)
        if follow:
            follower.start()
            threading.Thread(target=lambda: (engine.refresh_baseline(), maybe_fetch()), daemon=True).start()
        yield
        follower.stop()

    app = FastAPI(title="HexEdge Coach", version=__version__, lifespan=lifespan,
                  docs_url=None, redoc_url=None, openapi_url=None)
    app.state.engine, app.state.follower = engine, follower

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        if request.headers.get("host", "") not in allowed:
            return JSONResponse({"detail": "forbidden host"}, status_code=403)
        if request.method not in SAFE and request.headers.get(CSRF) != "1":
            return JSONResponse({"detail": f"missing {CSRF} header"}, status_code=403)
        return await call_next(request)

    def status() -> dict[str, Any]:
        m = engine.meta()
        return {"recorder": {"url": cfg.recorder_url, "connected": follower.connected, "error": follower.error,
                             "recording": follower.recording, "session_id": engine.state.session_id,
                             "last_record_s_ago": None if follower.last_record_wall is None
                             else round(time.time() - follower.last_record_wall, 1)},
                "meta": m.summary() if m else None, "refreshing": engine.refreshing,
                "error": engine.last_error, "baseline": engine.base.to_dict(), "version": __version__}

    # the page and its script/styles are revalidated on every load (2026-12-06: a browser kept a cached old
    # coach.js under a new index.html and drew the old Shop card's "Look for" table a second time)
    NO_CACHE = {"Cache-Control": "no-cache"}

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html", headers=NO_CACHE)

    @app.get("/static/{name}")
    def static(name: str) -> FileResponse:
        f = STATIC / name
        if "/" in name or "\\" in name or not f.is_file():
            raise HTTPException(status_code=404)
        return FileResponse(f, headers=NO_CACHE)

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "version": __version__}

    @app.get("/api/status")
    def get_status() -> dict[str, Any]:
        return status()

    @app.get("/api/state")
    def state() -> dict[str, Any]:
        v = engine.view()
        v["status"] = status()["recorder"]
        v["clock"] = follower.clock
        return v

    @app.get("/api/replay")
    def replay(session: str, seq: int | None = None, target: int | None = None, watch: str = "") -> dict[str, Any]:
        if not session.replace("-", "").isdigit():
            raise HTTPException(status_code=400, detail="bad session id")
        units = [u for u in watch.split(",") if ICON_ID.fullmatch(u)][:6]
        return engine.replay(session, seq, target, units)

    @app.post("/api/target")
    async def set_target(request: Request) -> dict[str, Any]:
        """Lock the comp you're going for (``{"comp_id": 429003}``) or unlock it (``{"comp_id": null}``)."""
        body = await request.json()
        cid = body.get("comp_id") if isinstance(body, dict) else None
        if cid is not None and not isinstance(cid, int):
            raise HTTPException(status_code=400, detail="comp_id must be an integer or null")
        try:
            t = engine.set_target(cid, in_game=follower.recording)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"no comp {cid}")
        follower.version += 1
        return {"target": t}

    @app.post("/api/watch")
    async def set_watch(request: Request) -> dict[str, Any]:
        """Add (``on``) or remove a unit from the 3★ planner: ``{"unit": "DA_Ezreal19", "on": true}``."""
        body = await request.json()
        uid = body.get("unit") if isinstance(body, dict) else None
        if not isinstance(uid, str) or not ICON_ID.fullmatch(uid):
            raise HTTPException(status_code=400, detail="unit must be a MetaTFT unit id")
        try:
            w = engine.set_watch(uid, bool(body.get("on", True)))
        except KeyError:
            raise HTTPException(status_code=404, detail=f"no unit {uid}")
        follower.version += 1
        return {"watch": w}

    def icon_file(f) -> FileResponse:
        return FileResponse(f, media_type="image/png", headers={"Cache-Control": "max-age=604800"})

    @app.get("/static/icons/{name}")
    def icon(name: str) -> FileResponse:
        """Icons stored with the page (``python -m hexedge_coach icons``); no request elsewhere."""
        f = ICONS.ICON_DIR / name
        if not ICONS.NAME.fullmatch(name) or not f.is_file():
            raise HTTPException(status_code=404)
        return icon_file(f)

    @app.get("/static/icons/{kind}/{name}")
    def icon_kind(kind: str, name: str) -> FileResponse:
        f = ICONS.ICON_DIR / kind / name
        if kind not in ICONS.KINDS or not ICONS.NAME.fullmatch(name) or not f.is_file():
            raise HTTPException(status_code=404)
        return icon_file(f)

    @app.get("/api/sessions")
    def sessions() -> list[dict[str, Any]]:
        try:
            rows = engine.recorder.sessions()
        except RecorderError as e:
            raise HTTPException(status_code=503, detail=str(e))
        return [{"id": s["id"], "live_feed": s.get("live_feed"), "export": s.get("export"), "active": s.get("active")}
                for s in rows if s.get("live_feed") or s.get("export")]

    @app.post("/api/meta/refresh")
    def refresh() -> dict[str, Any]:
        if follower.recording:
            raise HTTPException(status_code=409, detail="the recorder is recording; MetaTFT data is fetched "
                                                        "between games")
        if engine.refreshing:
            return {"started": False, "refreshing": engine.refreshing}

        def run() -> None:
            engine.load_all(offline=False)
            engine.refresh_baseline(force=True)
            ICONS.sync_all(engine.client)                   # icons for any new champions
            follower.version += 1

        threading.Thread(target=run, daemon=True).start()
        return {"started": True}

    @app.websocket("/ws/coach")
    async def ws_coach(ws: WebSocket) -> None:
        origin = ws.headers.get("origin")
        if ws.headers.get("host", "") not in allowed or (origin and origin.split("//", 1)[-1] not in allowed):
            await ws.close(code=1008)
            return
        await ws.accept()
        seen = -1
        seen_clock = -1
        try:
            while True:
                if follower.clock_version != seen_clock:
                    # the page decides from ends_wall whether it's still running (old ones are ignored)
                    seen_clock = follower.clock_version
                    if follower.clock is not None:
                        await ws.send_json({"type": "clock", **follower.clock})
                if follower.version != seen:
                    seen = follower.version
                    v = await asyncio.to_thread(engine.view)
                    v["status"] = status()["recorder"]
                    await ws.send_json(v)
                await asyncio.sleep(0.1 if follower.clock_version == seen_clock else 0)
        except (WebSocketDisconnect, RuntimeError):
            return

    return app
