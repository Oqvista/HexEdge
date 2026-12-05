"""Orchestrates analysis stages for a session: resumable, one job at a time, progress for the UI.

Guards (rule 3): analysis never starts while a recording is active. If
``analysis.allow_analysis_while_game_running`` is false, it also refuses while
the game process is running.

Per-stage state is persisted in ``<session>/analysis/status.json``. A finished
stage whose parameters are unchanged is skipped unless ``force`` is set.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import traceback
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ..capture.session import atomic_write_json, read_manifest
from ..config import AppConfig
from ..gameproc import game_running
from ..store.export import export_ok, write_export
from ..store.models import SCHEMA_VERSION
from .calibrate import active_profile
from .ocr import OcrService, region_sizes
from .recognize import run_hud, run_owner
from .segment import SegmentParams, load_views, run_segmentation

log = logging.getLogger(__name__)

STAGES = ("segment", "hud", "owner", "units", "augments", "build", "export")
__all__ = ["STAGES", "AnalysisRefused", "Pipeline", "game_running", "read_status", "segment_params"]


class AnalysisRefused(RuntimeError):
    """Raised when a guard forbids starting analysis."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_status(session_dir: Path) -> dict[str, Any]:
    p = session_dir / "analysis" / "status.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"stages": {}}


INTERRUPTED = "interrupted: the app stopped while this stage ran"


def recover_interrupted_analysis(sessions_dir: Path) -> list[Path]:
    """At startup no job runs, so a stage still marked ``running`` was cut off by an app restart or crash.
    Mark it failed (so it re-runs; the Label/Review pages never list a session whose units never finished)
    and return those sessions, newest first."""
    found: list[Path] = []
    if not sessions_dir.exists():
        return found
    for d in sorted(sessions_dir.iterdir(), reverse=True):
        p = d / "analysis" / "status.json"
        if not p.is_file():
            continue
        status = read_status(d)
        stale = [n for n, st in status.get("stages", {}).items() if (st or {}).get("state") == "running"]
        if not stale:
            continue
        for n in stale:
            status["stages"][n].update(state="failed", error=INTERRUPTED, finished=_now())
        atomic_write_json(p, status)
        found.append(d)
        log.warning("analysis of %s was interrupted at stage %s; marked failed", d.name, ", ".join(stale))
    return found


def unanalysed_interrupted(sessions_dir: Path) -> list[Path]:
    """Recordings cut off by closing the app (status ``interrupted``) whose post-game analysis never started: their
    video is intact (fragmented MP4), so they're analysed like any other game. Newest first."""
    found: list[Path] = []
    if not sessions_dir.exists():
        return found
    for d in sorted(sessions_dir.iterdir(), reverse=True):
        if not d.is_dir() or (d / "analysis" / "status.json").is_file() or not (d / "video.mp4").is_file():
            continue
        m = read_manifest(d)
        if m and m.get("status") == "interrupted":
            found.append(d)
    return found


def prune_media(session_dir: Path) -> int:
    """Delete a fully analysed game's video and view pictures (``storage.keep_video = false``); everything the
    coach and the export need stays. Returns the bytes freed."""
    files = [session_dir / "video.mp4", *(session_dir / "views").glob("view_*.png")]
    freed = 0
    for f in files:
        try:
            size = f.stat().st_size
            f.unlink()
            freed += size
        except OSError:
            continue
    return freed


def segment_params(cfg: AppConfig) -> SegmentParams:
    prof = active_profile(cfg)
    return SegmentParams.from_dict(prof.segmentation if prof else None)


class Pipeline:
    """Runs analysis jobs on a background thread; at most one at a time."""

    def __init__(self, cfg: AppConfig, is_recording: Callable[[], bool], ocr: OcrService | None = None):
        self.cfg = cfg
        self.ocr = ocr or OcrService(cfg)
        self._is_recording = is_recording
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._force = False
        self.current: dict[str, Any] | None = None  # live progress of the running job

    # -- guards ------------------------------------------------------------------
    def check_allowed(self) -> None:
        if self._is_recording():
            raise AnalysisRefused("a recording is active; its own analysis runs live, the post-game stages after Stop")
        if not self.cfg.analysis.allow_analysis_while_game_running and game_running(self.cfg.analysis.game_process):
            raise AnalysisRefused(f"{self.cfg.analysis.game_process} is running; analysis is disabled while the game runs "
                                  "(analysis.allow_analysis_while_game_running = false)")

    # -- control -----------------------------------------------------------------
    def start(self, session_dir: Path, stages: tuple[str, ...] = STAGES, force: bool = False) -> None:
        unknown = [s for s in stages if s not in STAGES]
        if unknown:
            raise ValueError(f"unknown stages: {unknown}")
        self.check_allowed()
        m = read_manifest(session_dir)
        if m is None or m.get("status") == "recording":
            raise AnalysisRefused("session is not finished")
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise AnalysisRefused(f"analysis already running for {self.current and self.current.get('session')}")
            self.current = {"session": session_dir.name, "stage": None, "done": 0, "total": 0, "message": "starting",
                            "state": "running"}
            self._thread = threading.Thread(target=self._run, args=(session_dir, stages, force),
                                            name="analysis", daemon=True)
            self._thread.start()

    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def snapshot(self) -> dict[str, Any] | None:
        return dict(self.current) if self.current else None

    def wait(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    # -- worker ------------------------------------------------------------------
    def _run(self, session_dir: Path, stages: tuple[str, ...], force: bool) -> None:
        self._force = force
        status = read_status(session_dir)
        status.setdefault("stages", {})
        out_dir = session_dir / "analysis"
        out_dir.mkdir(exist_ok=True)
        try:
            for stage in stages:
                if self._is_recording():
                    raise AnalysisRefused("recording started; analysis aborted (rule 3)")
                st = status["stages"].get(stage, {})
                params = self._params(stage, status)
                if not force and st.get("state") == "done" and st.get("params") == params and self._outputs_ok(stage, session_dir):
                    log.info("analysis %s: stage %s up to date, skipping", session_dir.name, stage)
                    continue
                st = {"state": "running", "started": _now(), "params": params, "error": None}
                status["stages"][stage] = st
                atomic_write_json(out_dir / "status.json", status)
                assert self.current is not None
                self.current.update(stage=stage, done=0, total=0, message="")

                def progress(done: int, total: int, msg: str) -> None:
                    assert self.current is not None
                    self.current.update(done=done, total=total, message=msg)

                t0 = time.perf_counter()
                try:
                    summary = self._run_stage(stage, session_dir, progress)
                except Exception as e:
                    st.update(state="failed", error=f"{type(e).__name__}: {e}", finished=_now(),
                              duration_s=round(time.perf_counter() - t0, 1))
                    log.error("analysis %s: stage %s failed\n%s", session_dir.name, stage, traceback.format_exc())
                    atomic_write_json(out_dir / "status.json", status)
                    raise
                st.update(state="done", finished=_now(), duration_s=round(time.perf_counter() - t0, 1), summary=summary)
                atomic_write_json(out_dir / "status.json", status)
            if self.current is not None:
                self.current.update(state="done", message="finished")
            if not self.cfg.storage.keep_video and all(status["stages"].get(s, {}).get("state") == "done"
                                                       for s in STAGES):
                freed = prune_media(session_dir)
                if freed:
                    log.info("analysis %s complete: video and view pictures deleted (%.1f GB, storage.keep_video "
                             "= false)", session_dir.name, freed / 1e9)
        except Exception as e:
            if self.current is not None:
                self.current.update(state="failed", message=str(e))

    def _params(self, stage: str, status: dict[str, Any]) -> dict[str, Any]:
        """Inputs that invalidate a finished stage: its settings plus when the stage before it finished."""
        prev = {"hud": "segment", "owner": "hud", "units": "owner", "augments": "units", "build": "augments",
                "export": "build"}.get(stage)
        upstream = status["stages"].get(prev, {}).get("finished") if prev else None
        if stage == "segment":
            return asdict(segment_params(self.cfg))
        if stage == "export":
            return {"after": upstream, "schema_version": SCHEMA_VERSION}
        if stage == "build":
            from .build import BORROW_BELOW, BORROW_FROM

            return {"after": upstream, "borrow": [BORROW_BELOW, BORROW_FROM]}
        if stage == "units":
            from . import multiframe as MF
            from .classify import LabelStore, embedder_name
            from .occupancy import tag_of as occupancy_tag
            from .item_refs import ItemRefs
            from .items import tag_of as items_tag

            prof = active_profile(self.cfg)
            return {"after": upstream, "profile": prof.id if prof else None,
                    "profile_updated": prof.updated if prof else None, "classify": self.cfg.classify.model_dump(),
                    "embedder": embedder_name(self.cfg),          # a newly fine-tuned model -> re-classify
                    "slot_model": occupancy_tag(self.cfg) if self.cfg.classify.slot_model else None,
                    "multiframe": f"{MF.VARIANT}/{MF.MEAN_FRAMES}",  # how the view's other frames are used
                    # new labels -> re-classify (not the ones the stage accepted itself: that would never settle)
                    "labels": sum(not r.get("auto") for r in LabelStore(self.cfg).all().values()),
                    "item_examples": len(ItemRefs(self.cfg).examples()), "custom_items": ItemRefs(self.cfg).custom(),
                    "items": items_tag(self.cfg), "merge": "tall3"}   # units.merge_tall_duplicates
        if stage == "augments":
            from .augments import VERSION, AugmentLabels
            from ..static_data.metatft import load as load_metatft

            prof = active_profile(self.cfg)
            mt = load_metatft(self.cfg) or {}
            return {"after": upstream, "version": VERSION,
                    "regions": {k: prof.regions[k].model_dump() for k in ("augments", "augments_scouted")
                                if prof and k in prof.regions},
                    "metatft": [mt.get("release"), len(mt.get("augments") or [])],
                    "labels": len(AugmentLabels(self.cfg).all())}      # new labels -> re-name
        prof = active_profile(self.cfg)
        p: dict[str, Any] = {"after": upstream, "profile": prof.id if prof else None,
                             "profile_updated": prof.updated if prof else None}
        if stage == "hud":
            p["ocr"] = self.cfg.ocr.model_dump()
        return p

    def resume(self, session_dirs: list[Path], poll_s: float = 1.0) -> threading.Thread | None:
        """Re-run the unfinished stages of interrupted sessions one after another (background).
        Finished stages are skipped as usual. Gives up quietly when a guard refuses (recording, game)."""
        if not session_dirs or not self.cfg.live.auto_analyze:
            return None

        def run() -> None:
            for d in session_dirs:
                try:
                    while True:
                        while self.running():
                            time.sleep(poll_s)
                        try:
                            self.start(d)
                            break
                        except AnalysisRefused:
                            if not self.running():     # a real guard, not another job that just started
                                raise
                except AnalysisRefused as e:
                    log.warning("resuming analysis of %s not started: %s", d.name, e)
                    return
                except ValueError as e:
                    log.warning("resuming analysis of %s not started: %s", d.name, e)
                    continue
                log.info("resuming interrupted analysis of %s", d.name)
                self.wait()

        t = threading.Thread(target=run, name="analysis-resume", daemon=True)
        t.start()
        return t

    def start_after_stop(self, session_dir: Path) -> None:
        """Called once a recording (and its live analysis) has finished: run the post-game stages."""
        if not self.cfg.live.auto_analyze:
            return
        try:
            self.start(session_dir)
        except (AnalysisRefused, ValueError) as e:
            log.warning("automatic analysis of %s not started: %s", session_dir.name, e)

    def _run_stage(self, stage: str, session_dir: Path, progress) -> dict[str, Any]:
        if stage == "segment":
            doc = load_views(session_dir)
            if doc and doc.get("summary", {}).get("source") == "live" and not self._force:
                return doc["summary"]          # views were picked live while recording
            return run_segmentation(session_dir, segment_params(self.cfg), progress)
        if stage == "hud":
            prof = active_profile(self.cfg)

            def factory():
                progress(0, 0, "starting / warming up OCR")
                return self.ocr.get(region_sizes(prof))   # shared, already-warm worker

            return run_hud(session_dir, self.cfg, progress, engine_factory=factory if prof else None)
        if stage == "owner":
            return run_owner(session_dir, self.cfg, progress)
        if stage == "units":
            from .units_stage import run_units

            return run_units(session_dir, self.cfg, progress)
        if stage == "augments":
            from .augments import run_augments

            return run_augments(session_dir, self.cfg, progress)
        if stage == "build":
            from .build import run_build

            return run_build(session_dir, self.cfg, progress)
        if stage == "export":
            return write_export(session_dir, self.cfg)
        raise ValueError(stage)

    @staticmethod
    def _outputs_ok(stage: str, session_dir: Path) -> bool:
        if stage == "segment":
            doc = load_views(session_dir)
            if not doc:
                return False
            return all((session_dir / "views" / f"view_{v['view_idx']:04d}.png").exists()
                       for v in doc["views"] if v.get("frame_idx") is not None)
        if stage == "hud":
            return all((session_dir / "views" / f).exists() for f in ("hud.json", "rounds.json", "catalog.json"))
        if stage == "owner":
            return (session_dir / "views" / "owner.json").exists()
        if stage == "units":
            return (session_dir / "views" / "units.json").exists()
        if stage == "augments":
            return (session_dir / "views" / "augments.json").exists()
        if stage == "build":
            return (session_dir / "views" / "build.json").exists()
        if stage == "export":
            return export_ok(session_dir)
        return False
