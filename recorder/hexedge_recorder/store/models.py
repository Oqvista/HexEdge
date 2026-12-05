"""The export vocabulary: one set of models for the live feed and the post-game match document.

Both outputs validate against JSON Schemas generated from these models
(``recorder/schemas/``, ``python -m hexedge_recorder schema``):

* ``hexedge-recorder-live/1``: records in ``export/live.jsonl``, written **while you play**.
* ``hexedge-recorder-export/1``: ``export/match.json``, written after the game.

Conventions (``docs/overwolf-gep/data-models.md``):

* Stages are ``"X-Y"``. Ids are Data Dragon ids (``DA_18_Ahri``) when the
  footage matches the cached set, else null (PBE). Board cells will be
  ``cell_N`` (M4).
* Every derived value carries ``confidence`` (0..1) and ``source``:
  ``ocr`` | ``template`` | ``knn`` | ``inferred`` | ``riot``.
* ``t_ns`` is the session clock (``perf_counter_ns``, as in ``frames.csv`` and
  ``events.jsonl``), ``t_s`` is seconds since recording start, ``wall`` is UTC
  ISO 8601.
* ``player`` is ``"self"`` for you, an opponent's in-game name, or null when unknown.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

SCHEMA_VERSION = 1
EXPORT_SCHEMA = "hexedge-recorder-export/1"
LIVE_SCHEMA = "hexedge-recorder-live/1"

Source = Literal["ocr", "template", "knn", "inferred", "riot", "label"]
Phase = Literal["planning", "combat", "unknown"]
OwnerMethod = Literal["scout_button", "own_hud", "highlight", "cycle"]
Stage = Annotated[str, Field(pattern=r"^[1-9]-[1-9]$")]
Conf = Annotated[float, Field(ge=0.0, le=1.0)]


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True,
                              json_schema_serialization_defaults_required=True)


# ---------------------------------------------------------------------------
# per-view snapshots (shared by live records and the match document)
# ---------------------------------------------------------------------------

class ViewRef(_M):
    """Which board view a snapshot comes from, and when."""

    view_idx: int = Field(ge=0, description="index into the session's views (image: views/view_NNNN.png)")
    frame_idx: int | None = Field(description="video frame of the view (row of frames.csv)")
    t_ns: int = Field(description="session clock of the view's frame")
    t_s: float = Field(description="seconds since recording start")
    stage: Stage | None
    stage_source: Source | None
    stage_confidence: Conf
    phase: Phase = Field(description="live: 'combat' once the round timer has restarted within the stage, else "
                                     "'unknown'; post-game: from the whole stage")


class Owner(_M):
    player: str | None = Field(description='"self", the opponent\'s in-game name, or null if unknown')
    is_self: bool | None
    confidence: Conf
    source: Source | None
    method: OwnerMethod | None = Field(description="the signal that decided it")
    duplicate_in_round: bool = Field(False, description="the same player was already seen in this scouting cycle")


class Trait(_M):
    trait_id: str | None
    name: str = Field(description="catalog spelling if it snapped to one, else the OCR text")
    name_ocr: str
    count: int | None = Field(description="units counting for the trait (active traits)")
    active: bool
    detail: str | None = Field(description='as shown: "1/3", or the breakpoints "2>4>6"')
    confidence: Conf
    source: Source


class UnitItem(_M):
    slot: int = Field(ge=1, le=3)
    item_id: str | None = Field(description="Data Dragon id; null = an item is there but wasn't identified")
    name: str | None
    confidence: Conf
    source: Source


class Candidate(_M):
    name: str
    score: Conf


class Unit(_M):
    """One of the board owner's units, anchored on its health bar."""

    unit_idx: int = Field(ge=0)
    champion_id: str | None
    name: str | None = Field(description="champion (catalog spelling); null = not recognised")
    confidence: Conf = Field(description="of the champion")
    source: Source | None = Field(description="of the champion: knn (this image) or inferred (its track's vote)")
    track_id: str | None = Field(description="the same unit across this player's views (board units, not in combat)")
    track_len: int = Field(ge=1, description="views in the track")
    occluded: Conf = Field(description="share of the unit's crop covered by a tactician name plate (masked out)")
    animated: Conf = Field(0.0, description="share of the unit's crop covered by an animation (spell effect, "
                                            "flash) in the view's frame, from the view's other frames; 0 = not measured "
                                            "or clear")
    frames: int = Field(1, ge=1, description="frames of the view the champion was recognised from")
    covered: Conf = Field(0.0, description="share of the unit's crop covered by units standing in front of it "
                                           "(champion recognition gets unreliable from about 0.25)")
    top3: list[Candidate]
    star: Annotated[int, Field(ge=1, le=3)] | None
    star_confidence: Conf
    items: list[UnitItem]
    zone: Literal["board", "bench"]
    cell: Annotated[str, Field(pattern=r"^cell_\d+$")] | None = Field(
        description="owner's view: N = 7 * row + col + 1, row 0 = their back row, col 0 = their left; "
                    "null during combat or when the unit isn't on a hex")
    row: Annotated[int, Field(ge=0, le=3)] | None
    col: Annotated[int, Field(ge=0, le=6)] | None
    bench_slot: Annotated[int, Field(ge=1, le=9)] | None = Field(description="1 = the owner's leftmost")
    hp: Conf | None = Field(description="health-bar fill (1 = full); null when the bar isn't visible")
    visible: bool = Field(description="false: you labelled it 'not visible' (a unit, but covered, so no champion)")
    anchor: Literal["bar", "slot", "heatmap"] = Field(
        description="bar: found by its health bar; slot: a far-bench unit whose bar hides under the stage strip, "
                    "found on its bench slot; heatmap: no bar found, the slot model (whole picture) says a unit "
                    "stands on this hex or bench slot (no star, items or HP)")
    foot: list[float] = Field(description="image pixels where the unit stands (estimated from its bar)")
    crop_id: str | None


class TraitConsistency(_M):
    score: Conf | None = Field(description="share of the panel's traits whose count matches the recognised units")
    compared: int
    unknown_units: int


class AugmentTop(_M):
    augment_id: str
    name: str | None
    rarity: str | None
    score: float


class Augment(_M):
    """One augment icon on the board's augment strip (analysis/augments.py)."""

    slot: int = Field(1, ge=1, description="position in the strip from the left: the order the player picked them")
    augment_id: str | None = Field(description="MetaTFT id (DA_AdvancedLoan); custom:<slug> = named by you, not in "
                                               "MetaTFT's list; null = not recognised")
    name: str | None
    tier: int | None = Field(None, ge=1, le=3, description="1 silver, 2 gold, 3 prismatic (of the named augment, "
                                                           "else as seen)")
    tier_seen: Literal["Silver", "Gold", "Prismatic"] | None = Field(None, description="the tier of the MetaTFT image the icon matched")
    confidence: Conf
    source: Source | None = Field(description="label: you labelled it; template: its MetaTFT picture in its tier; "
                                              "knn: your labelled crops; inferred: named from all crops of this "
                                              "player's slot in the game")
    same_look: list[str] = Field([], description="other augments that look the same on the board (same picture "
                                                 "and tier); the round decided between them")
    top3: list[AugmentTop] = []
    crop_id: str | None = None


class PlayerAugments(_M):
    """A player's augments in the game: each slot named once from all its crops (they never change)."""

    player: str = Field(description='"self" or the opponent\'s canonical in-game name')
    augments: list[Augment]
    first_stages: list[Stage | None] = Field([], description="per augment: the stage it was first seen")


class BenchItem(_M):
    """An unused item on the board owner's item bench (the slot column at the left edge, analysis/item_bench.py)."""

    slot: int = Field(ge=1, le=10, description="from the top; filled slots are always contiguous from slot 1")
    item_id: str | None = Field(description="MetaTFT id; null = an item is there but wasn't identified")
    name: str | None
    confidence: Conf


class BoardSnapshot(ViewRef):
    """The board on screen in one view: whose it is, its traits panel and (from M4) its units."""

    status: Literal["ok", "failed"]
    owner: Owner
    traits: list[Trait]
    units: list[Unit]
    combat: bool | None = Field(description="units are fighting (no cells given); null = units not analysed")
    trait_consistency: TraitConsistency | None
    augments: list[Augment]
    item_bench: list[BenchItem] = Field([], description="the owner's unused items (null in old exports: empty)")


class PlayerRow(_M):
    position: int = Field(ge=1, description="row in the player list from the top (the game sorts it by HP)")
    player: str | None
    is_self: bool
    name_ocr: str | None
    health: int | None
    level: int | None
    highlighted: bool = Field(description="the row the game highlights as the board on screen")
    confidence: Conf
    team: int | None = Field(None, description="Double Up: the team's place in the list (1 = top) in this read; "
                                               "health is the team's shared HP")
    team_colour: Literal["yellow", "cyan", "purple", "pink"] | None = Field(
        None, description="Double Up: the team's bracket colour (stable for the game)")
    teammate: bool | None = Field(None, description="Double Up: your teammate's row")


class PlayerStatus(ViewRef):
    """The player list (all players' HP and level) as read in one view."""

    rows: list[PlayerRow]
    source: Source
    mode: Literal["standard", "double_up"] = Field("standard", description="Double Up: four teams of two")
    self_name: str | None = Field(None, description="Double Up: your own name (it's listed there)")


class SelfSnapshot(ViewRef):
    """Your own state in one view. Gold/level/XP/streak are only readable on your own board."""

    own_board: bool
    health: int | None
    gold: int | None
    level: int | None
    xp: int | None
    xp_max: int | None
    streak: int | None
    confidence: Conf
    source: Source
    level_source: Literal["ocr", "odds"] | None = Field(None, description="odds: read from the shop odds (the level "
                                                                          "text wasn't read)")
    shop_odds: list[int] | None = Field(None, description="% for a 1- to 5-cost champion per shop slot")
    shop_odds_source: Literal["ocr", "level"] | None = Field(None, description="level: from the level (OCR missed "
                                                                               "or misread a value), ocr: as read")


class ShopSlot(_M):
    slot: int = Field(ge=1, le=5)
    champion_id: str | None
    name: str = Field(description="catalog spelling if it snapped to one, else the OCR text")
    name_ocr: str
    cost: int | None
    traits: list[str]
    confidence: Conf
    source: Source


class ShopSnapshot(ViewRef):
    slots: list[ShopSlot | None] = Field(description="5 slots; null = empty or sold")


class StageChange(_M):
    stage: Stage
    previous: Stage | None
    view_idx: int
    confidence: Conf
    source: Source


# ---------------------------------------------------------------------------
# match document
# ---------------------------------------------------------------------------

class Round(_M):
    stage: Stage | None
    t_start_ns: int
    t_end_ns: int
    t_start_s: float
    t_end_s: float
    views: list[int]
    owners: list[str] = Field(description="players whose board was seen in this round, in viewing order")


UnitFlag = Literal["star_drop", "borrowed"]
RoundFlag = Literal["units_over_level", "combat_only", "several_views"]


class RoundUnit(Unit):
    """A unit of a player's board in one round, linked to the same unit in other rounds (M5 build)."""

    uid: str = Field(description="the same unit across rounds of this player: its track, or same hex/slot and "
                                 "champion as in the round before")
    first_stage: Stage | None = Field(description="first round this unit (uid) was seen in")
    flags: list[UnitFlag] = Field(description="star_drop: lower star than this hex/unit had the round before "
                                              "(sold or replaced?); borrowed: champion taken from the same hex in a "
                                              "neighbouring round (source inferred)")
    inferred_from: Stage | None = Field(description="the round a borrowed champion came from")


class PlayerRound(_M):
    """One player's board in one round (stage), built from the views of it (M5 build)."""

    stage: Stage | None
    player: str = Field(description='"self" or the opponent\'s canonical in-game name')
    is_self: bool
    view_idx: int = Field(description="the view the board comes from: the latest planning view of the round")
    views: list[int] = Field(description="all views of this player in this round")
    t_s: float
    phase: Phase
    combat: bool | None
    owner_confidence: Conf
    health: int | None = Field(description="from the player list, the latest reading in the round")
    level: int | None
    gold: int | None = Field(description="your own board only")
    xp: int | None
    xp_max: int | None
    streak: int | None
    board_units: int
    bench_units: int
    units: list[RoundUnit]
    traits: list[Trait]
    flags: list[RoundFlag] = Field(description="units_over_level: more board units than the player's level "
                                               "(soft check); combat_only: no planning view, so no hexes; "
                                               "several_views: the player was seen more than once")


class CatalogChampion(_M):
    champion_id: str | None
    name: str
    cost: int | None
    traits: list[str]
    seen: int


class CatalogTrait(_M):
    trait_id: str | None
    name: str
    breakpoints: list[int] | None
    seen: int


class Catalog(_M):
    """Champions and traits read from the footage itself (the PBE set isn't in Data Dragon)."""

    source: str
    champions: list[CatalogChampion]
    traits: list[CatalogTrait]


class StaticData(_M):
    ddragon_version: str | None
    set: int | None
    ids_used: bool = Field(description="ids are filled only if the footage's traits match the cached set")
    id_source: Literal["ddragon", "metatft"] | None = Field(
        None, description="ddragon: Data Dragon ids; metatft: MetaTFT ids (DA_Annie19), used when Data Dragon "
                          "doesn't have the footage's set yet (PBE)")
    metatft_set: str | None = Field(None, description="MetaTFT set the ids come from, e.g. TFTSet19")


class SessionInfo(_M):
    session_id: str
    recorder_version: str | None
    status: str | None
    t0_ns: int
    t0_wall: str | None
    stopped_wall: str | None
    stop_reason: str | None
    duration_s: float | None
    resolution: list[int] | None
    fps: int | None
    calibration_profile: str | None
    static_data: StaticData


class Coverage(_M):
    """What this export contains. False = not recognised (yet); the matching lists stay empty or null."""

    stage: bool
    phase: bool
    owner: bool
    player_list: bool
    own_hud: bool
    traits: bool
    shop: bool
    units: bool
    stars: bool
    items: bool
    augments: bool
    player_rounds: bool = False


class MatchExport(_M):
    schema_: Literal["hexedge-recorder-export/1"] = Field(EXPORT_SCHEMA, alias="schema")
    schema_version: Literal[1] = SCHEMA_VERSION
    generated_wall: str
    provisional: bool = Field(description="false once built from the post-game stages")
    session: SessionInfo
    coverage: Coverage
    players: list[str] = Field(description="opponents' canonical in-game names")
    rounds: list[Round]
    board_snapshots: list[BoardSnapshot]
    player_status: list[PlayerStatus]
    self_snapshots: list[SelfSnapshot]
    shop_snapshots: list[ShopSnapshot]
    catalog: Catalog | None
    player_rounds: list[PlayerRound] = Field([], description="per round and player: the board, HP and level, "
                                                             "smoothed across rounds (M5 build)")
    player_augments: list[PlayerAugments] = Field([], description="every player's augments in the game")


# ---------------------------------------------------------------------------
# live feed records
# ---------------------------------------------------------------------------

class _Live(_M):
    schema_: Literal["hexedge-recorder-live/1"] = Field(LIVE_SCHEMA, alias="schema")
    seq: int = Field(ge=0, description="0, 1, 2, ... per session, no gaps")
    session_id: str
    t_ns: int
    t_s: float
    wall: str


class SessionStartData(_M):
    recorder_version: str
    t0_ns: int
    t0_wall: str
    fps: int
    calibration_profile: str | None
    ocr: bool = Field(description="false: no live OCR (no calibration profile, or disabled); only views are picked")


class SessionEndData(_M):
    stop_reason: str | None
    views: int
    ocr_done: int
    ocr_skipped: int = Field(description="views not read live (OCR backed off); the post-game export has them")
    ocr_state: str


class ExportReadyData(_M):
    path: str = Field(description="session-relative path of the match document")
    url: str
    board_snapshots: int


class RoundClockData(_M):
    event: Literal["phase", "scout"] = Field(description="phase: a countdown started; scout: the scout reminder "
                                                         "(planning has lead_s seconds left)")
    stage: Stage | None = Field(description="the HUD's stage label, read from the frames")
    round_phase: Literal["planning", "combat", "unknown"]
    seconds_left: int = Field(ge=0, description="the HUD timer when the record was made")
    ends_wall: str = Field(description="when that countdown reaches 0 (wall clock, ISO 8601)")
    lead_s: int | None = Field(None, description="the configured lead time; on a planning phase record only "
                                                 "when the round gets a reminder (at ends_wall - lead_s)")


class LiveSessionStart(_Live):
    type: Literal["session_start"]
    data: SessionStartData


class LiveStage(_Live):
    type: Literal["stage"]
    data: StageChange


class LiveBoard(_Live):
    type: Literal["board_snapshot"]
    data: BoardSnapshot


class LivePlayers(_Live):
    type: Literal["player_status"]
    data: PlayerStatus


class LiveSelf(_Live):
    type: Literal["self_snapshot"]
    data: SelfSnapshot


class LiveShop(_Live):
    type: Literal["shop_snapshot"]
    data: ShopSnapshot


class LiveRoundClock(_Live):
    type: Literal["round_clock"]
    data: RoundClockData


class LiveSessionEnd(_Live):
    type: Literal["session_end"]
    data: SessionEndData


class LiveExportReady(_Live):
    type: Literal["export_ready"]
    data: ExportReadyData


LiveRecord = Annotated[Union[LiveSessionStart, LiveStage, LiveBoard, LivePlayers, LiveSelf, LiveShop,
                             LiveRoundClock, LiveSessionEnd, LiveExportReady], Field(discriminator="type")]
LIVE_ADAPTER: TypeAdapter[Any] = TypeAdapter(LiveRecord)
LIVE_TYPES = ("session_start", "stage", "board_snapshot", "player_status", "self_snapshot", "shop_snapshot",
              "round_clock", "session_end", "export_ready")

SCHEMA_FILES = {"export": "recorder-export.v1.schema.json", "live": "recorder-live.v1.schema.json"}


def json_schemas() -> dict[str, dict[str, Any]]:
    """``{"export": schema, "live": schema}`` (JSON Schema 2020-12, generated from the models)."""
    head = {"$schema": "https://json-schema.org/draft/2020-12/schema"}
    exp = MatchExport.model_json_schema(by_alias=True, mode="serialization")
    exp = {**head, "title": "HexEdge Board Recorder match export (hexedge-recorder-export/1)", **exp}
    live = LIVE_ADAPTER.json_schema(by_alias=True, mode="serialization")
    live = {**head, "title": "HexEdge Board Recorder live record (hexedge-recorder-live/1), one per line of "
                             "export/live.jsonl", **live}
    return {"export": exp, "live": live}
