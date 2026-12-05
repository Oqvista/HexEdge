"""Configuration: pydantic models loaded from ``config.toml``.

On first run ``config.example.toml`` is copied to ``config.toml``. Secrets are
never read from or written to the config: the Riot API key comes only from the
``RIOT_API_KEY`` environment variable (see :func:`riot_api_key`).
"""

from __future__ import annotations

import ipaddress
import os
import shutil
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from . import RECORDER_ROOT
from .capture.keynames import normalize_key_name

CONFIG_PATH = RECORDER_ROOT / "config.toml"
EXAMPLE_CONFIG_PATH = RECORDER_ROOT / "config.example.toml"

#: Keymap actions. Only keys bound to one of these are ever recorded.
BOARD_ACTIONS = ("next_board", "prev_board", "own_board")
ALL_ACTIONS = (*BOARD_ACTIONS, "round_marker", "start_stop", "abort", "scout")


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = Field(8765, ge=1024, le=65535)

    @field_validator("host")
    @classmethod
    def _loopback_only(cls, v: str) -> str:
        """Hard rule: the app only ever listens on loopback."""
        if v == "localhost":
            return "127.0.0.1"
        try:
            ip = ipaddress.ip_address(v)
        except ValueError as e:
            raise ValueError(f"server.host must be a loopback IP, got {v!r}") from e
        if not ip.is_loopback:
            raise ValueError(f"server.host must be loopback (127.0.0.1), got {v!r}")
        return v


class CaptureConfig(BaseModel):
    monitor: int = Field(0, ge=0, description="Monitor index (0 = primary for dxcam)")
    fps: int = Field(15, ge=1, le=60)
    backend: Literal["auto", "dxcam", "mss"] = "auto"
    #: Optional capture region [left, top, right, bottom] in monitor pixels; empty = full monitor.
    region: list[int] = Field(default_factory=list)
    queue_size: int = Field(30, ge=2, le=300, description="Encoder queue length in frames")
    #: a screen larger than the calibration profile with the same aspect ratio (4K with a 2560x1440 profile) is
    #: scaled down to the profile's size as it's captured, so the profile, templates and models see the picture
    #: they were made on (2026-12-06, for a friend playing at 4K)
    fit_profile: bool = True

    @field_validator("region")
    @classmethod
    def _region_shape(cls, v: list[int]) -> list[int]:
        if v and (len(v) != 4 or v[2] <= v[0] or v[3] <= v[1] or min(v) < 0):
            raise ValueError("capture.region must be [] or [left, top, right, bottom] with right>left, bottom>top")
        return v


class VideoConfig(BaseModel):
    encoder: Literal["auto", "h264_nvenc", "libx264"] = "auto"
    pix_fmt: Literal["yuv420p", "yuv444p"] = "yuv420p"
    #: NVENC constant-quality value (-cq) or x264 CRF. Lower = better quality, bigger files.
    quality: int = Field(21, ge=0, le=51)
    gop_seconds: float = Field(2.0, gt=0, le=10)


class KeysConfig(BaseModel):
    """Keymap action -> key name. Empty string = action unbound."""

    next_board: str = "3"
    prev_board: str = ""
    own_board: str = ""
    round_marker: str = ""
    start_stop: str = "f9"
    abort: str = "f10"
    scout: str = ""      # hotkey for the scout macro (capture/scout.py); empty = off

    @field_validator("*")
    @classmethod
    def _normalize(cls, v: str) -> str:
        return normalize_key_name(v) if v.strip() else ""

    @model_validator(mode="after")
    def _unique(self) -> "KeysConfig":
        seen: dict[str, str] = {}
        for action in ALL_ACTIONS:
            key = getattr(self, action)
            if not key:
                continue
            if key in seen:
                raise ValueError(f"key {key!r} is bound to both {seen[key]!r} and {action!r}")
            seen[key] = action
        if not self.next_board:
            raise ValueError("keys.next_board must be bound")
        if not self.start_stop:
            raise ValueError("keys.start_stop must be bound")
        return self

    def keymap(self) -> dict[str, str]:
        """Return ``{key_name: action}`` for all bound actions."""
        return {getattr(self, a): a for a in ALL_ACTIONS if getattr(self, a)}


class ScoutConfig(BaseModel):
    """Scout macro (``keys.scout``): cycle once through the lobby, pacing each press by the frames."""

    max_total_s: float = Field(10.0, gt=0, le=10)   # hard cap for one cycle (user: "absolute max 10 seconds")
    hold_ms: int = Field(30, ge=10, le=200)         # how long each key is held down
    return_home: bool = True                         # end on your own board (own_board key, else next_board)
    require_foreground: bool = True                  # only press keys while the game window is in front
    require_recording: bool = True                   # only while recording (the point is the frames)
    fallback_gap_s: float = Field(0.7, gt=0, le=2)   # pace without live analysis: settle 350 ms + 3 frames + margin


class ScoutReminderConfig(BaseModel):
    """Scout reminder (user request 2026-11-30): reads the HUD round timer while recording and, at ``lead_s``
    seconds left in planning, plays a chime and sends a ``round_clock`` record (the coach shows a banner)."""

    enabled: bool = True
    lead_s: int = Field(10, ge=3, le=30)            # seconds left in planning when the reminder fires
    sound: bool = True                               # play the chime on this PC (the recorder plays it)
    sound_file: str = ""                             # your own .wav; empty = the built-in two-note chime
    volume: float = Field(0.5, ge=0.05, le=1.0)      # built-in chime only
    skip_carousel: bool = True                       # no reminder on carousel rounds (1-1, x-4)
    skip_pve: bool = False                           # also none on PvE rounds (stage 1, x-7)
    read_hz: float = Field(4.0, ge=1, le=10)         # timer reads per second (about 1.5 ms each, CPU)


class AnalysisConfig(BaseModel):
    #: Spec default is true (user decision 2026-11-27); the guard only applies when false.
    allow_analysis_while_game_running: bool = True
    #: comma-separated process names; TFT runs as TFTClient-Win64-Shipping.exe (seen 2026-11-28)
    game_process: str = "TFTClient-Win64-Shipping.exe, League of Legends.exe"


class CalibrationConfig(BaseModel):
    #: Active calibration profile id (file stem in data/calibration/); empty = none yet.
    profile: str = ""


class RiotConfig(BaseModel):
    """Optional Match-V1 join. The API key is NOT here; it comes from RIOT_API_KEY."""

    riot_id: str = Field("", description="Your Riot ID, e.g. 'Name#TAG'")
    platform: str = Field("", description="Platform routing, e.g. EUW1")
    region: str = Field("", description="Regional routing for Match-V1, e.g. EUROPE")


class OcrConfig(BaseModel):
    """PaddleOCR worker (separate venv; see README "OCR setup")."""

    python: str = ".venv-paddle/Scripts/python.exe"   # relative to recorder/
    device: Literal["gpu", "cpu"] = "gpu"
    det_model: str = ""   # empty = PaddleOCR default (PP-OCRv6_medium_det)
    rec_model: str = ""   # empty = PaddleOCR default (PP-OCRv6_medium_rec)
    #: Start the worker and compile its GPU kernels when the app starts (skipped while a game or recording runs)
    prewarm: bool = True


class LiveConfig(BaseModel):
    """Live analysis and export during recording.

    User decisions: 2026-11-27 (spec rule 3 waived for processing) and
    2026-11-28 (every result, all players, is exported live to
    ``export/live.jsonl`` and the live API the moment it exists).
    """

    enabled: bool = True
    ocr: bool = True              # OCR each board view while playing (GPU)
    augments: bool = True         # read every board's augment strip while playing (numpy only, no GPU)
    max_view_s: float = 15.0      # OCR of a view slower than this 3x in a row -> back off
    max_queue: int = 40           # more views than this waiting for OCR -> back off
    backoff_s: float = 60.0       # first back-off pause; doubles each time. Views of that time are read post-game
    max_backoffs: int = Field(3, ge=0)   # after this many back-offs live OCR stays off for the rest of the game
    pause_s: float = 0.0          # pause between OCR requests (gives the GPU back to the game)
    drain_s: float = 120.0        # after Stop, wait this long for queued OCR before deferring the rest
    auto_analyze: bool = True     # run the post-game stages (and the final export) automatically after Stop
    #: stop the recording when the game process (analysis.game_process) exits, if it ran during the recording
    auto_stop_on_game_exit: bool = True
    game_exit_grace_s: float = Field(30.0, ge=0)   # gone this long first (a crash + reconnect stays one session)


class ClassifyConfig(BaseModel):
    """Champion classifier (M4): embeddings + k-NN over your labels in data/labels/."""

    #: dinov2 = DINOv2 ViT-S/14 via torch.hub (README "Champion classifier"); handcrafted = no model
    embedder: Literal["dinov2", "dinov2_ft", "handcrafted"] = "dinov2"
    #: torch.hub downloads DINOv2's code from GitHub and runs it; only with your go-ahead
    allow_download: bool = False
    k: int = Field(3, ge=1, le=50)              # median 3 labels per champion (2026-11-28): k=3 beat 5 and 7
    min_share: float = Field(0.5, ge=0, le=1)     # vote share of the top champion
    min_sim: float = Field(0.5, ge=-1, le=1)      # similarity of the nearest labelled crop
    live: bool = True                             # classify units live while playing (needs labels)
    #: post-game: also look at a view's other settled frames against animations over units (analysis/multiframe.py)
    multiframe: bool = True
    multiframe_frames: int = Field(8, ge=2, le=20)  # extra frames per view
    #: post-game: the trained slot model (data/models/occupancy/, analysis/occupancy.py) finds the units the
    #: health-bar detector missed and places the ones it couldn't; not live (GPU time while you play)
    slot_model: bool = True
    #: after classifying: take sure guesses as labels (``auto: true``): one candidate among the k nearest labelled
    #: crops and the nearest at least ``auto_accept_sim`` similar. Measured 2026-11-29 on 7,252 labels leaving
    #: each label's game out: 1,372 of 1,373 right at 0.92 (99.9 %). Never "not a unit".
    #: Off since 2026-12-01 (user): that measurement only had champions you'd labelled. A champion with no labels
    #: of its own (a new unit, a hero look) got the nearest labelled one at 100 %, and as a label it then pulled
    #: more crops along. All 4,148 automatic labels were removed (backup labels.jsonl.bak-20261201-*).
    auto_accept: bool = False
    auto_accept_sim: float = Field(0.92, ge=0.5, le=1.0)


class PerfConfig(BaseModel):
    """Performance monitor (Monitor page): FPS, GPU and CPU per process, once per second."""

    enabled: bool = True
    interval_s: float = Field(1.0, ge=0.25, le=10)


class StorageConfig(BaseModel):
    data_dir: str = "data"
    min_free_gb: float = Field(10.0, ge=0)
    #: false: once a game's post-game analysis is complete, its video and view pictures (about 3.6 GB a game) are
    #: deleted; the export, live feed and analysis results stay, so the coach keeps its history and replays, but
    #: the game can't be analysed again (2026-12-06, for a friend who only uses the coach)
    keep_video: bool = True

    def data_path(self) -> Path:
        p = Path(self.data_dir)
        return p if p.is_absolute() else (RECORDER_ROOT / p)


class AppConfig(BaseModel):
    server: ServerConfig = Field(default_factory=ServerConfig)
    capture: CaptureConfig = Field(default_factory=CaptureConfig)
    video: VideoConfig = Field(default_factory=VideoConfig)
    keys: KeysConfig = Field(default_factory=KeysConfig)
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    riot: RiotConfig = Field(default_factory=RiotConfig)
    ocr: OcrConfig = Field(default_factory=OcrConfig)
    live: LiveConfig = Field(default_factory=LiveConfig)
    scout: ScoutConfig = Field(default_factory=ScoutConfig)
    scout_reminder: ScoutReminderConfig = Field(default_factory=ScoutReminderConfig)
    classify: ClassifyConfig = Field(default_factory=ClassifyConfig)
    perf: PerfConfig = Field(default_factory=PerfConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)

    @property
    def data_dir(self) -> Path:
        return self.storage.data_path()

    @property
    def sessions_dir(self) -> Path:
        return self.data_dir / "sessions"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def calibration_dir(self) -> Path:
        return self.data_dir / "calibration"

    def snapshot(self) -> dict:
        """Config as a plain dict for the session manifest. Contains no secrets."""
        return self.model_dump(mode="json")


def load_config(path: Path | None = None) -> AppConfig:
    """Load ``config.toml``, creating it from the example on first run."""
    path = path or CONFIG_PATH
    if not path.exists():
        if path == CONFIG_PATH and EXAMPLE_CONFIG_PATH.exists():
            shutil.copyfile(EXAMPLE_CONFIG_PATH, path)
        else:
            return AppConfig()
    with path.open("rb") as f:
        raw = tomllib.load(f)
    return AppConfig.model_validate(raw)


def riot_api_key() -> str | None:
    """Return the Riot API key from the environment, or None. Never log or persist it."""
    key = os.environ.get("RIOT_API_KEY", "").strip()
    return key or None
