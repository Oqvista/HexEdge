"""FastAPI app: static UI, JSON API and the ``/ws/status`` WebSocket.

Local-only hardening:

* The server binds to loopback only (validated in config).
* Requests whose ``Host`` isn't ``127.0.0.1:<port>`` / ``localhost:<port>``
  are rejected (DNS-rebinding protection).
* State-changing requests need the header ``X-HexEdge: 1``. A cross-origin web
  page can't send it without a CORS preflight, which this app never allows.
* WebSockets accept only same-origin connections (or none, for local scripts).

Data export (README "Data export"): the live feed of every session
(``/api/live``, ``/api/sessions/{id}/live``, ``/ws/live``) is available while
recording, as are the view images. The match document
(``/api/sessions/{id}/export``) follows after the game. The JSON Schemas are
at ``/api/schemas/{export|live}``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import shutil
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from fastapi import Body, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from . import RECORDER_ROOT, __version__, restart_needed
from .analysis import calibrate as cal
from .analysis.ocr import OcrService, region_sizes
from .analysis.pipeline import (
    STAGES,
    AnalysisRefused,
    Pipeline,
    game_running,
    read_status,
    recover_interrupted_analysis,
    unanalysed_interrupted,
)
from .analysis.segment import load_views
from .analysis.video import FrameCache
from .capture.keys import KeyListener
from .capture.screen import FrameSource, list_monitors
from .capture.session import (
    SessionManager,
    free_gb,
    read_manifest,
    recover_interrupted,
    valid_session_id,
)
from .config import AppConfig, load_config
from .store.export import match_path
from .store.live_feed import FeedTail, feed_path
from .store.models import json_schemas

log = logging.getLogger(__name__)

STATIC_DIR = RECORDER_ROOT / "static"
CSRF_HEADER = "x-hexedge"
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
MAX_WAIT_S = 25.0      # long-poll limit for the live endpoints
MAX_LIMIT = 5000
#: Session files the API may serve (relative to the session dir). Nothing else is reachable.
SESSION_FILE_RE = re.compile(r"^views/(?:view_\d{4}\.png|thumbs/view_\d{4}\.jpg|contact_sheet_\d{2}\.jpg)$")
TEMPLATE_FILE_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}_\d{2,}\.png$")


def _dir_size_mb(d: Path) -> float:
    total = 0
    for p in d.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            pass
    return round(total / 1e6, 1)


def create_app(cfg: AppConfig | None = None, *, source_factory: Callable[[], FrameSource] | None = None,
               enable_hotkeys: bool = True, extra_hosts: frozenset[str] = frozenset()) -> FastAPI:
    """Build the app. Tests pass a fake ``source_factory``, ``enable_hotkeys=False``
    and ``extra_hosts={"testserver"}``."""
    cfg = cfg or load_config()
    ocr = OcrService(cfg)
    pipe_ref: dict[str, Pipeline] = {}
    live_on = cfg.live.enabled and source_factory is None   # never in tests with a fake source

    def live_factory(sess):  # type: ignore[no-untyped-def]
        from .analysis.live import LiveAnalyzer
        from .analysis.pipeline import segment_params

        return LiveAnalyzer(sess.dir, cfg, ocr, sess.anchor.t0_ns, params=segment_params(cfg),
                            t0_wall=sess.anchor.wall_utc)

    manager = SessionManager(cfg, source_factory, live_factory=live_factory if live_on else None,
                             on_stopped=(lambda d: pipe_ref["p"].start_after_stop(d)) if live_on else None)
    pipeline = Pipeline(cfg, is_recording=lambda: manager.recording, ocr=ocr)
    pipe_ref["p"] = pipeline
    frames = FrameCache()
    from .capture.scout import ScoutMacro

    scout = ScoutMacro(cfg, recording=lambda: manager.recording,
                       live=lambda: manager.active.live if manager.active is not None else None)

    def on_key(ev: Any) -> None:
        manager.on_key(ev)                     # records it (also the scout hotkey) like any mapped key
        if ev.action == "scout":
            scout.trigger()                    # a second press cancels a running cycle

    listener = KeyListener(cfg.keys.keymap(), on_key) if enable_hotkeys else None
    allowed_hosts = {f"127.0.0.1:{cfg.server.port}", f"localhost:{cfg.server.port}", *extra_hosts}
    allowed_origins = {f"http://{h}" for h in allowed_hosts}

    perf_ref: dict[str, Any] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        recover_interrupted(cfg)
        cut_off = recover_interrupted_analysis(cfg.sessions_dir)
        cut_off += [d for d in unanalysed_interrupted(cfg.sessions_dir) if d not in cut_off]
        if live_on:                                        # never in tests with a fake source
            pipeline.resume(cut_off)
        if cfg.perf.enabled and source_factory is None:     # never in tests with a fake source
            from .perfmon import PerfMonitor

            try:
                perf_ref["m"] = PerfMonitor(cfg, manager, lambda: ocr.pid, interval=cfg.perf.interval_s).start()
            except Exception:
                log.exception("performance monitor could not start")
        if listener is not None:
            try:
                listener.start()
            except Exception:
                log.exception("could not start the keyboard hook; hotkeys and key events are unavailable")
        if cfg.ocr.prewarm and source_factory is None:
            prof = cal.active_profile(cfg)
            if prof is None:
                log.info("OCR prewarm skipped: no calibration profile")
            elif manager.recording or game_running(cfg.analysis.game_process):
                log.info("OCR prewarm skipped: a game or recording is running")
            else:
                ocr.prewarm_async(region_sizes(prof))
        yield
        await asyncio.to_thread(manager.shutdown)
        if "m" in perf_ref:
            await asyncio.to_thread(perf_ref["m"].close)
        await asyncio.to_thread(ocr.close)
        frames.close()
        if listener is not None:
            listener.stop()

    app = FastAPI(title="HexEdge Board Recorder", version=__version__, lifespan=lifespan,
                  docs_url=None, redoc_url=None, openapi_url=None)
    app.state.cfg = cfg
    app.state.manager = manager
    app.state.pipeline = pipeline
    app.state.listener = listener
    app.state.scout = scout

    def no_recording() -> None:
        """Post-game analysis and calibration wait for Stop (they decode video and compete with the game).
        Live results are not affected: see the live feed endpoints."""
        if manager.recording:
            raise HTTPException(status_code=409, detail="recording in progress: post-game analysis and calibration "
                                                        "are unavailable until you stop (rule 3); live results are "
                                                        "at /api/live")

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        host = request.headers.get("host", "")
        if host not in allowed_hosts:
            return JSONResponse({"detail": "forbidden host"}, status_code=403)
        if request.method not in SAFE_METHODS and request.headers.get(CSRF_HEADER) != "1":
            return JSONResponse({"detail": f"missing {CSRF_HEADER} header"}, status_code=403)
        resp = await call_next(request)
        if request.url.path.startswith("/static/") and "cache-control" not in resp.headers:
            # pages and app.js change with the recorder; without this a browser keeps old copies for hours
            # (2026-11-30: the new Inspect nav link didn't show). ETag revalidation keeps it cheap.
            resp.headers["Cache-Control"] = "no-cache"
        return resp

    app.mount("/static", StaticFiles(directory=STATIC_DIR, html=True), name="static")

    @app.get("/")
    def root() -> RedirectResponse:
        return RedirectResponse("/static/index.html")

    # -- status / recording ----------------------------------------------------
    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "version": __version__, "restart_needed": restart_needed()}

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        return {**manager.status(), "scout": {"running": scout.running(), "last": scout.last}}

    @app.get("/api/info")
    def info() -> dict[str, Any]:
        """Static setup info for the Record page (no game data)."""
        return {
            "version": __version__,
            "keymap": cfg.keys.keymap(),
            "capture": {"monitor": cfg.capture.monitor, "fps": cfg.capture.fps, "backend": cfg.capture.backend},
            "monitors": list_monitors(),
            "hook_running": bool(listener is not None and listener._listener is not None),
            "free_gb": round(free_gb(cfg.sessions_dir), 1),
        }

    @app.post("/api/record/start")
    def record_start() -> dict[str, Any]:
        try:
            manager.start()
        except RuntimeError as e:
            raise HTTPException(status_code=500, detail=str(e)) from e
        return manager.status()

    @app.post("/api/record/stop")
    def record_stop() -> dict[str, Any]:
        sess = manager.stop()
        return {"stopped": sess.id if sess else None, "status": manager.status()}

    @app.post("/api/record/abort")
    def record_abort() -> dict[str, Any]:
        sess = manager.stop(status="aborted")
        return {"stopped": sess.id if sess else None, "status": manager.status()}

    # -- sessions -----------------------------------------------------------------
    def _session_dir(sid: str) -> Path:
        if not valid_session_id(sid):
            raise HTTPException(status_code=400, detail="invalid session id")
        d = cfg.sessions_dir / sid
        if not d.is_dir():
            raise HTTPException(status_code=404, detail="session not found")
        return d

    @app.get("/api/sessions/digest")
    def sessions_digest() -> dict[str, Any]:
        """Cheap overview for pages that pick up newly analysed games by themselves (polled every few seconds):
        per session whether its units (Label page) and its export (Review page) are done, plus the job running."""
        rows = []
        if cfg.sessions_dir.exists():
            for d in sorted(cfg.sessions_dir.iterdir(), reverse=True):
                if not d.is_dir() or not valid_session_id(d.name):
                    continue
                st = read_status(d).get("stages", {})
                rows.append({"id": d.name, "units": (d / "views" / "units.json").exists()
                             and (st.get("units") or {}).get("state") != "running",
                             "export": match_path(d).exists() and (st.get("export") or {}).get("state") != "running",
                             "recording": manager.active is not None and manager.active.id == d.name})
        job = pipeline.snapshot()
        return {"sessions": rows, "analysis": {k: job.get(k) for k in ("session", "stage", "state")} if job else None}

    @app.get("/api/sessions")
    def sessions() -> list[dict[str, Any]]:
        out = []
        if not cfg.sessions_dir.exists():
            return out
        for d in sorted(cfg.sessions_dir.iterdir(), reverse=True):
            if not d.is_dir() or not valid_session_id(d.name):
                continue
            m = read_manifest(d) or {}
            drops = m.get("dropped_frames") or {}
            stages = read_status(d).get("stages", {})
            out.append({
                "id": d.name,
                "analysis": {k: v.get("state") for k, v in stages.items()},
                "status": m.get("status", "unknown"),
                "t0_wall": m.get("t0_wall"),
                "duration_s": m.get("duration_s"),
                "resolution": m.get("resolution"),
                "frame_count": m.get("frame_count"),
                "dropped_percent": drops.get("percent"),
                "key_count": m.get("key_count"),
                "encoder": m.get("encoder"),
                "size_mb": _dir_size_mb(d),
                "active": manager.active is not None and manager.active.id == d.name,
                "live_feed": feed_path(d).exists(),
                "export": match_path(d).exists(),
            })
        return out

    @app.get("/api/sessions/{sid}")
    def session_detail(sid: str) -> dict[str, Any]:
        d = _session_dir(sid)
        m = read_manifest(d)
        if m is None:
            raise HTTPException(status_code=404, detail="manifest missing")
        return m

    @app.delete("/api/sessions/{sid}")
    def session_delete(sid: str, confirm: str = "") -> dict[str, Any]:
        d = _session_dir(sid)
        if confirm != sid:
            raise HTTPException(status_code=400, detail="pass ?confirm=<session id> to delete")
        if manager.active is not None and manager.active.id == sid:
            raise HTTPException(status_code=409, detail="session is recording")
        live = pipeline.snapshot()
        if pipeline.running() and live and live.get("session") == sid:
            raise HTTPException(status_code=409, detail="session is being analysed")
        frames.close(d)  # Windows can't delete a file that is still open
        with tails_lock:
            tails.pop(sid, None)
        shutil.rmtree(d)
        try:
            from .store.db import Database

            Database(cfg).delete_session(sid)
        except Exception:
            log.exception("could not remove session %s from the database", sid)
        log.info("session %s deleted", sid)
        return {"deleted": sid}

    # -- analysis -----------------------------------------------------------------
    @app.post("/api/sessions/{sid}/analyze")
    def analyze(sid: str, force: bool = False, stages: str = "") -> dict[str, Any]:
        no_recording()
        d = _session_dir(sid)
        wanted = tuple(s for s in stages.split(",") if s) or STAGES
        try:
            pipeline.start(d, wanted, force=force)
        except AnalysisRefused as e:
            raise HTTPException(status_code=409, detail=str(e)) from e
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return {"started": sid, "stages": list(wanted)}

    @app.get("/api/sessions/{sid}/analysis")
    def analysis_status(sid: str) -> dict[str, Any]:
        d = _session_dir(sid)
        live = pipeline.snapshot()
        return {"stored": read_status(d), "live": live if live and live.get("session") == sid else None}

    @app.get("/api/sessions/{sid}/views")
    def views(sid: str) -> dict[str, Any]:
        doc = load_views(_session_dir(sid))
        if doc is None:
            raise HTTPException(status_code=404, detail="no views.json yet: it's written at Stop (live views are in "
                                                        "the live feed) or by the segment stage")
        return doc

    @app.get("/api/sessions/{sid}/inspect")
    def inspect_info(sid: str) -> dict[str, Any]:
        """What the Inspect page needs besides the records: which sources exist, and the session's screen
        regions (read-only, so also while recording, unlike the calibration endpoints)."""
        d = _session_dir(sid)
        m = read_manifest(d) or {}
        pid = m.get("calibration_profile")
        prof = (cal.load_profile(cfg, pid) if pid else None) or cal.active_profile(cfg)
        return {"session_id": sid, "status": m.get("status"), "t0_ns": m.get("t0_ns"), "t0_wall": m.get("t0_wall"),
                "resolution": m.get("resolution"),
                "recording": manager.active is not None and manager.active.id == sid,
                "live_feed": feed_path(d).exists(), "export": match_path(d).exists(),
                "views_json": (d / "views" / "views.json").exists(),
                "profile": None if prof is None else {
                    "id": prof.id, "resolution": prof.resolution,
                    "regions": {k: {"x": r.x, "y": r.y, "w": r.w, "h": r.h} for k, r in prof.regions.items()}}}

    geo_cache: dict[tuple[str, str], tuple[float, Any]] = {}

    def _doc(d: Path, rel: str) -> Any:
        """A session's JSON/JSONL analysis file, cached until it changes on disk (they're a few MB)."""
        f = d / rel
        try:
            mt = f.stat().st_mtime
        except OSError:
            return None
        hit = geo_cache.get((d.name, rel))
        if hit and hit[0] == mt:
            return hit[1]
        try:
            if rel.endswith(".jsonl"):
                doc: Any = {}
                for line in f.read_text(encoding="utf-8").splitlines():
                    try:
                        r = json.loads(line)
                        doc[str(r["view_idx"])] = r.get("raw") or {}
                    except (ValueError, KeyError):
                        continue
            else:
                doc = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        geo_cache[(d.name, rel)] = (mt, doc)
        return doc

    @app.get("/api/sessions/{sid}/inspect/geometry/{vi}")
    def inspect_geometry(sid: str, vi: int) -> dict[str, Any]:
        """Where things were recognised in view ``vi`` (image pixels): every OCR line with its text, the units'
        bars, crops and item icons, and the augment strip. Post-game files when they exist, else what the live
        analysis wrote (OCR lines only; the live units come with their foot points in the feed)."""
        d = _session_dir(sid)
        ocr_doc = _doc(d, "views/ocr_raw.json")
        src = "post-game"
        if ocr_doc is None or str(vi) not in ocr_doc:
            ocr_doc, src = _doc(d, "views/live_ocr.jsonl"), "live"
        ocr: dict[str, list[dict[str, Any]]] = {}
        for region, lines in ((ocr_doc or {}).get(str(vi)) or {}).items():
            out = []
            for ln in lines or []:
                xs, ys = [p[0] for p in ln["box"]], [p[1] for p in ln["box"]]
                out.append({"text": ln.get("text", ""), "conf": ln.get("conf"),
                            "box": [round(min(xs)), round(min(ys)), round(max(xs) - min(xs)), round(max(ys) - min(ys))]})
            ocr[region] = out
        units = None
        udoc = _doc(d, "views/units.json")
        uv = next((v for v in (udoc or {}).get("views") or [] if v.get("view_idx") == vi), None)
        if uv is not None:
            units = [{k: u.get(k) for k in ("idx", "bar", "crop", "foot", "anchor", "zone", "cell", "bench_slot", "star",
                                            "star_conf", "champion", "hp", "plates", "covered", "crop_id")}
                     | {"confidence": (u.get("prediction") or {}).get("confidence"),
                        "items": [{k: it.get(k) for k in ("slot", "name", "item_id", "confidence", "box")}
                                  for it in u.get("items") or []]}
                     for u in uv.get("units") or []]
        aug = None
        adoc = _doc(d, "views/augments.json")
        av = next((v for v in (adoc or {}).get("views") or [] if v.get("view_idx") == vi), None)
        if av is not None and av.get("strip"):
            aug = {"strip": av["strip"].get("box"), "layout": av["strip"].get("layout"),
                   "cells": [{k: c.get(k) for k in ("slot", "box", "name", "tier_seen", "confidence", "source")}
                             for c in av.get("cells") or []]}
        return {"view_idx": vi, "ocr_source": src if ocr else None, "ocr": ocr, "units": units,
                "units_source": "post-game" if units is not None else None, "augments": aug}

    def _decode_frame(sid: str, idx: int) -> np.ndarray:
        d = _session_dir(sid)
        m = read_manifest(d) or {}
        n = int(m.get("frame_count") or 0)
        if m.get("status") == "recording":
            raise HTTPException(status_code=409, detail="session is still recording")
        if not 0 <= idx < n:
            raise HTTPException(status_code=404, detail=f"frame {idx} out of range (0..{n - 1})")
        try:
            return frames.read(d, int(m.get("fps") or 15), idx)
        except (IndexError, OSError) as e:
            raise HTTPException(status_code=404, detail=f"frame {idx} could not be decoded") from e

    @app.get("/api/sessions/{sid}/frame/{idx}")
    def session_frame(sid: str, idx: int) -> Response:
        """Any frame of the video as PNG (lossless w.r.t. the video), for calibration."""
        no_recording()
        img = _decode_frame(sid, idx)
        ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise HTTPException(status_code=500, detail="encoding failed")
        return Response(buf.tobytes(), media_type="image/png", headers={"Cache-Control": "max-age=3600"})

    @app.get("/api/sessions/{sid}/data/{name}")
    def analysis_data(sid: str, name: str) -> Any:
        """Post-game stage outputs: hud, owner, rounds, catalog, build or augments (raw OCR is not served)."""
        if name not in ("hud", "owner", "rounds", "catalog", "build", "augments"):
            raise HTTPException(status_code=404, detail="unknown data set")
        f = _session_dir(sid) / "views" / f"{name}.json"
        if not f.is_file():
            raise HTTPException(status_code=404, detail=f"no {name} data yet: run Analyse")
        return JSONResponse(json.loads(f.read_text(encoding="utf-8")))

    @app.get("/api/sessions/{sid}/files/{path:path}")
    def session_file(sid: str, path: str) -> FileResponse:
        """View images (also while recording: they're written atomically before their records), contact sheets."""
        if not SESSION_FILE_RE.match(path):
            raise HTTPException(status_code=404, detail="not found")
        f = _session_dir(sid) / path
        if not f.is_file():
            raise HTTPException(status_code=404, detail="not found")
        return FileResponse(f)

    # -- data export ------------------------------------------------------------------
    schemas = json_schemas()
    tails: dict[str, FeedTail] = {}
    tails_lock = threading.Lock()

    def _tail(d: Path) -> FeedTail:
        with tails_lock:
            t = tails.get(d.name)
            if t is None:
                t = tails[d.name] = FeedTail(feed_path(d))
            return t

    def _latest_feed_dir() -> Path | None:
        """The active recording's session, else the newest session that has a live feed."""
        sess = manager.active
        if sess is not None and feed_path(sess.dir).exists():
            return sess.dir
        if not cfg.sessions_dir.exists():
            return None
        for d in sorted(cfg.sessions_dir.iterdir(), reverse=True):
            if d.is_dir() and valid_session_id(d.name) and feed_path(d).exists():
                return d
        return None

    def _feed_response(d: Path, since: int, wait: float, limit: int) -> dict[str, Any]:
        if not feed_path(d).exists():
            raise HTTPException(status_code=404, detail="this session has no live feed (recorded without live analysis)")
        t = _tail(d)
        since, limit = max(0, since), max(1, min(limit, MAX_LIMIT))
        recs = t.wait(since, min(wait, MAX_WAIT_S), limit) if wait > 0 else t.since(since, limit)
        return {"session_id": d.name, "recording": manager.active is not None and manager.active.id == d.name,
                "next_seq": recs[-1]["seq"] + 1 if recs else since, "available": t.next_seq, "records": recs}

    @app.get("/api/schemas/{name}")
    def schema(name: str) -> dict[str, Any]:
        """JSON Schema of the match export (``export``) or of one live record (``live``)."""
        if name not in schemas:
            raise HTTPException(status_code=404, detail=f"unknown schema; one of {sorted(schemas)}")
        return schemas[name]

    @app.get("/api/live")
    def live_current(since: int = 0, wait: float = 0.0, limit: int = 1000) -> dict[str, Any]:
        """Live records of the active recording (or, when idle, of the newest session with a feed).

        ``since``: first ``seq`` wanted (pass the previous ``next_seq``). ``wait``: block up to that many
        seconds (max 25) until a record arrives.
        """
        d = _latest_feed_dir()
        if d is None:
            raise HTTPException(status_code=404, detail="no live feed yet: start a recording")
        return _feed_response(d, since, wait, limit)

    @app.get("/api/sessions/{sid}/live")
    def session_live(sid: str, since: int = 0, wait: float = 0.0, limit: int = 1000) -> dict[str, Any]:
        return _feed_response(_session_dir(sid), since, wait, limit)

    @app.get("/api/sessions/{sid}/export")
    def session_export(sid: str) -> FileResponse:
        """The match document (``hexedge-recorder-export/1``), written by the export stage after the game."""
        f = match_path(_session_dir(sid))
        if not f.is_file():
            raise HTTPException(status_code=404, detail="no match export yet: the export stage runs after the game "
                                                        "(automatically after Stop, or Sessions → Analyse)")
        return FileResponse(f, media_type="application/json")

    # -- calibration ----------------------------------------------------------------
    def _profile_or_404(pid: str) -> cal.Profile:
        try:
            prof = cal.load_profile(cfg, pid)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        if prof is None:
            raise HTTPException(status_code=404, detail="profile not found")
        return prof

    @app.get("/api/calibration")
    def calibration_overview() -> dict[str, Any]:
        no_recording()
        return {"profiles": cal.list_profiles(cfg), "active": cal.active_profile_id(cfg),
                "regions": list(cal.REGION_NAMES), "config_override": bool(cfg.calibration.profile)}

    @app.get("/api/calibration/profiles/{pid}")
    def profile_get(pid: str) -> dict[str, Any]:
        no_recording()
        return _profile_or_404(pid).model_dump()

    @app.put("/api/calibration/profiles/{pid}")
    def profile_put(pid: str, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        no_recording()
        if restart_needed():
            raise HTTPException(status_code=409, detail="the recorder's code changed after the app started; "
                                                        "restart the app before saving (an outdated server can drop fields)")
        body["id"] = pid
        try:
            prof = cal.Profile.model_validate(body)
            old = cal.load_profile(cfg, pid)
            if old is not None:
                prof.templates = old.templates  # templates are managed by their own endpoint
            saved = cal.save_profile(cfg, prof)
        except (ValidationError, ValueError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return saved.model_dump()

    @app.post("/api/calibration/active")
    def profile_activate(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        no_recording()
        try:
            cal.set_active_profile(cfg, str(body.get("profile", "")))
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return {"active": cal.active_profile_id(cfg)}

    @app.post("/api/calibration/grid")
    def grid_preview(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        """Hex centres/outlines (and bench slots) for the live overlay."""
        no_recording()
        out: dict[str, Any] = {}
        try:
            if body.get("board"):
                g = cal.BoardGrid.model_validate(body["board"])
                rows = 8 if body.get("full", True) else 4
                out["cells"] = cal.cell_polygons(g, rows)
                out["centers"] = cal.cell_centers(g, rows)
            for key in ("bench", "bench_far"):
                if body.get(key):
                    out[key] = cal.bench_slots(cal.Bench.model_validate(body[key]))
        except (ValidationError, ValueError, cv2.error) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return out

    @app.post("/api/calibration/mirror-bench")
    def mirror_bench(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        """Estimate the opposite bench from one bench by the board's 180° symmetry."""
        no_recording()
        try:
            g = cal.BoardGrid.model_validate(body["board"])
            b = cal.Bench.model_validate(body["bench"])
            m = cal.mirror_bench(g, b)
            side = cal.bench_side(g, m)
            m = cal.orient_bench(m, side)
        except (KeyError, ValidationError, ValueError, cv2.error) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return {"side": side, "bench": m.model_dump()}

    @app.post("/api/calibration/profiles/{pid}/templates")
    def template_add(pid: str, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        no_recording()
        _profile_or_404(pid)
        sid, frame = str(body.get("session", "")), body.get("frame")
        if not isinstance(frame, int) or frame < 0:
            raise HTTPException(status_code=400, detail="frame must be a frame index")
        img = _decode_frame(sid, frame)
        try:
            t = cal.save_template(cfg, pid, str(body.get("label", "")), img, cal.Rect.model_validate(body.get("rect")),
                                  f"{sid}/{frame}")
        except (ValidationError, ValueError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return t.model_dump()

    @app.get("/api/calibration/profiles/{pid}/templates/{name}")
    def template_file(pid: str, name: str) -> FileResponse:
        no_recording()
        _profile_or_404(pid)
        if not TEMPLATE_FILE_RE.match(name):
            raise HTTPException(status_code=404, detail="not found")
        f = cal.templates_dir(cfg, pid) / name
        if not f.is_file():
            raise HTTPException(status_code=404, detail="not found")
        return FileResponse(f)

    # -- performance monitor ------------------------------------------------------------
    @app.get("/api/perf")
    def perf_recent(since: float = 0.0) -> dict[str, Any]:
        """Samples of the last 15 minutes (newer than ``since``, a unix time)."""
        m = perf_ref.get("m")
        if m is None:
            raise HTTPException(status_code=404, detail="performance monitor is off ([perf] enabled)")
        return {"session": manager.active.id if manager.active else None, "error": m.error,
                "samples": m.recent(since)}

    @app.get("/api/sessions/{sid}/perf")
    def perf_session(sid: str) -> dict[str, Any]:
        from .perfmon import load_samples, summarize

        d = _session_dir(sid)
        samples = load_samples(d)
        if not samples:
            raise HTTPException(status_code=404, detail="no performance data for this session")
        p = d / "perf_summary.json"
        active = manager.active is not None and manager.active.id == sid
        summary = json.loads(p.read_text(encoding="utf-8")) if p.exists() and not active else summarize(samples)
        return {"session": sid, "recording": active, "summary": summary, "samples": samples}

    @app.websocket("/ws/perf")
    async def ws_perf(ws: WebSocket) -> None:
        """Pushes each new sample (same JSON as ``/api/perf``'s ``samples``)."""
        if not await _accept_same_origin(ws):
            return
        m = perf_ref.get("m")
        if m is None:
            await ws.close(code=1011)
            return
        last = 0.0
        try:
            while True:
                new = await asyncio.to_thread(m.wait_newer, last, 2.0)
                for s in new:
                    await ws.send_json(s)
                    last = s["t"]
        except (WebSocketDisconnect, RuntimeError):
            return

    # -- labels (M4) ------------------------------------------------------------------
    from .label_api import register_label_routes

    register_label_routes(app, cfg)
    from .augment_api import register_augment_routes

    register_augment_routes(app, cfg)

    # -- websockets -----------------------------------------------------------------
    async def _accept_same_origin(ws: WebSocket) -> bool:
        origin = ws.headers.get("origin")
        if origin is not None and origin not in allowed_origins:
            await ws.close(code=1008)
            return False
        await ws.accept()
        return True

    @app.websocket("/ws/status")
    async def ws_status(ws: WebSocket) -> None:
        if not await _accept_same_origin(ws):
            return
        try:
            while True:
                await ws.send_json(manager.status())
                await asyncio.sleep(0.5)
        except (WebSocketDisconnect, RuntimeError):
            return

    @app.websocket("/ws/live")
    async def ws_live(ws: WebSocket) -> None:
        """Pushes every live record as it's written (same JSON as ``/api/live``'s ``records``).

        Follows the active recording, or the newest session with a feed while idle, and moves on to the
        next recording when it starts (watch ``session_id``). ``?since=N`` resumes the first session
        followed; ``?session=<id>`` follows only that session.
        """
        if not await _accept_same_origin(ws):
            return
        try:
            since = max(0, int(ws.query_params.get("since") or 0))
        except ValueError:
            since = 0
        only = ws.query_params.get("session")
        if only is not None and not valid_session_id(only):
            await ws.close(code=1008)
            return
        cur: str | None = None
        seq = 0
        try:
            while True:
                d = (cfg.sessions_dir / only) if only else _latest_feed_dir()
                if d is not None and feed_path(d).exists():
                    if d.name != cur:
                        seq, cur = (since if cur is None else 0), d.name
                    recs = await asyncio.to_thread(_tail(d).since, seq, 500)
                    for r in recs:
                        await ws.send_json(r)
                    if recs:
                        seq = recs[-1]["seq"] + 1
                        continue
                await asyncio.sleep(0.25)
        except (WebSocketDisconnect, RuntimeError):
            return

    @app.websocket("/ws/analysis")
    async def ws_analysis(ws: WebSocket) -> None:
        """Progress of the running analysis job (None when idle)."""
        if not await _accept_same_origin(ws):
            return
        try:
            while True:
                await ws.send_json({"job": pipeline.snapshot(), "running": pipeline.running(),
                                    "ocr": {"state": ocr.state, "warmup_s": ocr.warmup_s, "error": ocr.error}})
                await asyncio.sleep(0.5)
        except (WebSocketDisconnect, RuntimeError):
            return

    return app
