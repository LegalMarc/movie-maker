"""
Project manifest: everything trip-specific lives here, not in the engine (plan D16, D17).

A project is a directory holding ``story.yaml``. The engine reads it into a
:class:`ProjectManifest` and stays asset-agnostic. Chapters claim assets through
declarative match rules with the same semantics the engine always had: chapters are
evaluated in order and the first matching chapter claims the asset.

Match rule grammar (exactly one key per rule node)::

    all: [rule, ...]            every sub-rule matches
    any: [rule, ...]            at least one sub-rule matches
    not: rule                   the sub-rule does not match
    date: {days: ["2025-05-24"], hour_lt: 15, hour_gte: 9, start: ..., end: ...}
    gps:  {center: [lat, lon], radius_km: 6.0, lat_gt: .., lat_lt: .., lon_gt: .., lon_lt: ..,
           bbox: [min_lat, max_lat, min_lon, max_lon]}      # requires a GPS fix
    no_gps: true                the asset has no GPS fix
    anything: true              matches every asset (catch-all)

A chapter with fewer than ``min_assets`` claimed assets additionally claims
unclaimed assets matching its optional ``fallback_match`` rule.
"""

from __future__ import annotations

import fnmatch
import math
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_serializer, model_validator

from src.core.models import MediaAsset
from src.render.correction import CameraMatchSpec, CorrectionSpec
from src.render.mood import MoodSpec


def _iter_strings(obj: Any):
    """Yield every string (dict keys included) in a nested dump."""
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _iter_strings(k)
            yield from _iter_strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _iter_strings(v)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km."""
    r = 6371.0
    d_lat = math.radians(lat2 - lat1)
    d_lon = math.radians(lon2 - lon1)
    a = (
        math.sin(d_lat / 2.0) ** 2
        + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(d_lon / 2.0) ** 2
    )
    return r * 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


# ---------------------------------------------------------------------------- rules

class DateRule(BaseModel):
    model_config = ConfigDict(extra="forbid")
    days: Optional[List[str]] = None  # ISO dates, e.g. "2025-05-24"
    start: Optional[datetime] = None
    end: Optional[datetime] = None
    hour_lt: Optional[int] = None
    hour_gte: Optional[int] = None

    @field_validator("days", mode="before")
    @classmethod
    def _days_to_str(cls, v):
        if v is None:
            return v
        return [d.isoformat() if isinstance(d, (date, datetime)) and not isinstance(d, str) else str(d) for d in v]

    def matches(self, a: MediaAsset) -> bool:
        t = a.created_at
        if t is None:
            return False
        if self.days is not None and t.date().isoformat() not in self.days:
            return False
        if self.start is not None and t < self.start:
            return False
        if self.end is not None and t >= self.end:
            return False
        if self.hour_lt is not None and not t.hour < self.hour_lt:
            return False
        if self.hour_gte is not None and not t.hour >= self.hour_gte:
            return False
        return True


class GpsRule(BaseModel):
    model_config = ConfigDict(extra="forbid")
    center: Optional[Tuple[float, float]] = None
    radius_km: Optional[float] = None
    lat_gt: Optional[float] = None
    lat_lt: Optional[float] = None
    lon_gt: Optional[float] = None
    lon_lt: Optional[float] = None
    bbox: Optional[Tuple[float, float, float, float]] = None  # min_lat, max_lat, min_lon, max_lon

    @model_validator(mode="after")
    def _check(self):
        if (self.center is None) != (self.radius_km is None):
            raise ValueError("gps rule: center and radius_km go together")
        return self

    def matches(self, a: MediaAsset) -> bool:
        if a.gps_lat is None or a.gps_lon is None:
            return False
        lat, lon = a.gps_lat, a.gps_lon
        if self.center is not None and haversine_km(lat, lon, self.center[0], self.center[1]) > self.radius_km:
            return False
        if self.lat_gt is not None and not lat > self.lat_gt:
            return False
        if self.lat_lt is not None and not lat < self.lat_lt:
            return False
        if self.lon_gt is not None and not lon > self.lon_gt:
            return False
        if self.lon_lt is not None and not lon < self.lon_lt:
            return False
        if self.bbox is not None:
            mn_lat, mx_lat, mn_lon, mx_lon = self.bbox
            if not (mn_lat <= lat <= mx_lat and mn_lon <= lon <= mx_lon):
                return False
        return True


class Rule(BaseModel):
    """One node of the match grammar. Exactly one field is set."""
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    all: Optional[List["Rule"]] = None
    any: Optional[List["Rule"]] = None
    not_: Optional["Rule"] = Field(default=None, alias="not")
    date: Optional[DateRule] = None
    gps: Optional[GpsRule] = None
    no_gps: Optional[bool] = None
    anything: Optional[bool] = None

    @model_validator(mode="after")
    def _one_key(self):
        set_keys = [k for k in ("all", "any", "not_", "date", "gps", "no_gps", "anything") if getattr(self, k) is not None]
        if len(set_keys) != 1:
            raise ValueError(f"a match rule needs exactly one key, got {set_keys or 'none'}")
        return self

    def matches(self, a: MediaAsset) -> bool:
        if self.all is not None:
            return all(r.matches(a) for r in self.all)
        if self.any is not None:
            return any(r.matches(a) for r in self.any)
        if self.not_ is not None:
            return not self.not_.matches(a)
        if self.date is not None:
            return self.date.matches(a)
        if self.gps is not None:
            return self.gps.matches(a)
        if self.no_gps is not None:
            return (a.gps_lat is None) == bool(self.no_gps)
        return bool(self.anything)


Rule.model_rebuild()


# ------------------------------------------------------------------------ content

class Card(BaseModel):
    kicker: Optional[str] = None
    title: str = ""
    subtitle: Optional[str] = None
    duration_sec: Optional[float] = None


class LatLon(BaseModel):
    lat: float
    lon: float


class MapSpec(BaseModel):
    """Per-chapter map scene. ``origin`` is a coordinate or the string "previous"."""
    origin: Union[LatLon, str] = Field(default="previous", alias="from")
    pin_label: Optional[str] = None
    title: Optional[str] = None      # overrides the place name shown as the map title (default: the chapter card title)
    kicker: Optional[str] = None     # overrides "CHAPTER N . BY ROAD"
    subtitle: Optional[str] = None   # overrides the route line; "" drops it
    model_config = ConfigDict(populate_by_name=True)

    @field_validator("origin")
    @classmethod
    def _origin(cls, v):
        if isinstance(v, str) and v != "previous":
            raise ValueError('map.from must be a {lat, lon} object or "previous"')
        return v


class Chapter(BaseModel):
    id: str
    name: str
    center: LatLon
    card: Card = Field(default_factory=Card)
    script: str = ""
    match: Rule
    min_assets: int = 6
    fallback_match: Optional[Rule] = None
    ambience_hint: Optional[str] = None
    prefer: List[str] = Field(default_factory=list)  # asset id globs the planner should strongly favour
    contact_sheet: Optional[str] = None  # image of the chapter's assets, written by `init` for the director to look at
    map: MapSpec = Field(default_factory=MapSpec)
    mood: Optional[MoodSpec] = None  # creative grade of this chapter's shots on top of the look (src/render/mood.py); default none
    camera_match: Optional[CameraMatchSpec] = None  # the chapter's colour reference for matching the two phones (src/render/camera_match.py); default automatic

    @model_serializer(mode="wrap")
    def _omit_unset_mood(self, handler):
        """A chapter without a mood or a camera match setting dumps exactly as it did before they existed (stage fingerprints, YAML)."""
        data = handler(self)
        if data.get("mood") is None:
            data.pop("mood", None)
        if data.get("camera_match") is None:
            data.pop("camera_match", None)
        return data


class Movement(BaseModel):
    key: str
    prompt: str
    seed: int
    chapters: List[str]


class SectionSpec(BaseModel):
    """A montage section outside the chapters (cold open, reprise): best moments from the whole pool."""
    duration_sec: float
    max_per_chapter: int = 2     # at most this many assets taken from any one chapter
    min_faces: int = 0           # require at least this many detected faces in a shot
    min_principals: int = 0      # require at least this many recurrent people (principals) in a shot
    picks: List[str] = Field(default_factory=list)  # asset ids pinned into the section, in order
    prefer: List[str] = Field(default_factory=list)


class MusicSpec(BaseModel):
    movements: List[Movement] = Field(default_factory=list)
    crossfade_sec: float = 4.0
    palette: Optional[Dict[str, Any]] = None  # per-section musical intent for the cue-sheet composer


class TileRegion(BaseModel):
    """Basemap tile window: the tiles covering this bbox at this zoom."""
    zoom: int
    bbox: Tuple[float, float, float, float]  # min_lat, max_lat, min_lon, max_lon


class MapSettings(BaseModel):
    ground: Optional[TileRegion] = None
    flight: Optional[TileRegion] = None
    hud_text: str = ""               # legacy: only shown when subtitle_mode is "hud"
    subtitle_mode: str = "auto"      # auto: origin and road distance, else the trip day | route | day | hud | none


class Region(BaseModel):
    """Assets with a GPS fix outside this bbox are dropped (assets without GPS stay)."""
    bbox: Tuple[float, float, float, float]  # min_lat, max_lat, min_lon, max_lon

    def contains(self, a: MediaAsset) -> bool:
        if a.gps_lat is None:
            return True
        mn_lat, mx_lat, mn_lon, mx_lon = self.bbox
        return mn_lat <= a.gps_lat <= mx_lat and mn_lon <= (a.gps_lon if a.gps_lon is not None else mn_lon) <= mx_lon


class EditorialSettings(BaseModel):
    """Knobs of the editorial intelligence (sync, dialogue, pacing, focus, camera band, reaction pairs)."""
    model_config = ConfigDict(extra="forbid")
    # V8: secondary camera share is a soft band of screen time, never a quota
    camera_share_band: Tuple[float, float] = (0.15, 0.35)
    # V8: focus gate and face grading
    focus_gate: bool = True
    focus_min_rel: float = 0.35          # a still under this fraction of its camera's median subject sharpness is out (no exceptions)
    face_weight: float = 0.35            # weight of the face grade (eyes, expression, size, framing) in a still's relevance
    # V8: reaction pairs (cross-camera, same moment, photographer visible)
    reaction_pairs: bool = True
    reaction_window_sec: float = 75.0
    reaction_max_km: float = 0.08
    # V6: narration-picture sync
    sync: bool = True
    sync_min_confidence: float = 0.30    # under this a sentence keeps its shots but is flagged for the human
    sync_review_below: float = 0.45
    sync_min_coverage: float = 0.5       # a unit is flagged when under this share of its showable concrete nouns is on screen
    sync_captions: bool = True           # use cached local-VLM captions when present
    sentence_gap_sec: float = 0.25       # silence modelled between sentences when timings are estimated
    # V5: clip dialogue
    dialogue: bool = True
    dialogue_max_features: int = 10
    dialogue_min_words: int = 6
    dialogue_min_sec: float = 2.0
    dialogue_max_sec: float = 9.0
    dialogue_min_score: float = 0.62
    # V7: pacing
    hold_max_sec: float = 8.0
    slow_motion: bool = True
    slow_motion_factor: float = 0.4      # playback speed of a 120 fps or faster source kept as slow motion
    time_lapse: bool = True
    pacing: bool = True
    runtime_range: Tuple[float, float] = (420.0, 840.0)   # the film may land anywhere from 7 to 14 minutes if the material earns it


DEFAULT_RESOLUTION = (3840, 2160)                 # a modern 4K TV is the default target; [1920, 1080] stays available
DEFAULT_OUTPUTS = ("sdr709", "hlg2020")           # the SDR master and an HLG master beside it; `outputs: [sdr709]` asks for the SDR master only


class DeliverySpec(BaseModel):
    """``delivery:`` in story.yaml. ``auto`` names presets (src/render/delivery.py) that ``render`` encodes from the
    finished master, for example ``[family-preview]``. Empty by default: nothing extra is encoded."""
    auto: List[str] = Field(default_factory=list)

    @field_validator("auto")
    @classmethod
    def _known(cls, v):
        from src.render.delivery import PRESETS
        bad = [n for n in v if n not in PRESETS]
        if bad:
            raise ValueError(f"unknown delivery preset {bad}; choose from {sorted(PRESETS)}")
        return v


class ProjectManifest(BaseModel):
    title: str
    project_id: str = ""
    people: Dict[str, str] = Field(default_factory=dict)  # camera model -> photographer name (optional)
    cast: List[str] = Field(default_factory=list)  # names, for credits
    pronunciations: Dict[str, str] = Field(default_factory=dict)
    forbidden_spellings: List[str] = Field(default_factory=list)  # whole words that must never appear in any project text (e.g. a misspelled name)
    look: str = "atlantic"
    target_duration_sec: float = 420.0
    fps: int = 30
    resolution: Tuple[int, int] = DEFAULT_RESOLUTION
    media_dir: Optional[str] = None
    output_filename: str = "movie.mp4"
    description: Optional[str] = None  # one paragraph: the MP4 description tag and the YouTube description
    date: Optional[str] = None  # ISO date of the film's subject (the MP4 date tag); default is the earliest capture among the shots used
    opening_card: Optional[Card] = None
    end_card: Optional[Card] = None
    region: Optional[Region] = None
    plan_lock: Optional[str] = None  # JSON file {chapter_id: post-map seconds} from an earlier plan; keeps chapter lengths (and so the cached score) fixed while shots are swapped
    orientation_overrides: Dict[str, str] = Field(default_factory=dict)  # video asset id -> "coded" | "matrix" (pin a rotation decision)
    editorial: EditorialSettings = Field(default_factory=EditorialSettings)
    delivery: DeliverySpec = Field(default_factory=DeliverySpec)  # presets `render` encodes automatically from the master (default: none)
    voice: Dict[str, Any] = Field(default_factory=dict)  # voice settings section read by voice.VoiceSettings.for_project (defaults reproduce v5)
    exclude: List[str] = Field(default_factory=list)  # asset id globs that must never appear (receipts, private frames)
    camera_offsets: Dict[str, float] = Field(default_factory=dict)  # camera model -> seconds added to capture time
    map: MapSettings = Field(default_factory=MapSettings)
    cold_open: Optional[SectionSpec] = None
    reprise: Optional[SectionSpec] = None
    chapters: List[Chapter] = Field(default_factory=list)
    music: MusicSpec = Field(default_factory=MusicSpec)
    correction: Optional[CorrectionSpec] = None  # per-shot white balance and exposure before the look (src/render/correction.py); default per DEFAULT_SPEC
    cache: str = "auto"   # which render intermediates stay on disk: full | lean | auto (lean above 1440p). Never changes a pixel (src/render/diskbudget.py)
    outputs: List[str] = Field(default_factory=lambda: list(DEFAULT_OUTPUTS))  # masters to render (src/render/working.py OUTPUTS): sdr709 always, plus hlg2020 (the default) for an HDR master beside it

    # set by load(); not part of the file
    root: Optional[Path] = Field(default=None, exclude=True)

    @model_serializer(mode="wrap")
    def _omit_unset_correction(self, handler):
        """A manifest without a ``correction:`` section dumps exactly as it did before corrections existed (stage fingerprints, YAML),
        and so does one with the default ``outputs:`` (only the SDR master)."""
        data = handler(self)
        if data.get("correction") is None:
            data.pop("correction", None)
        if data.get("outputs") == list(DEFAULT_OUTPUTS):
            data.pop("outputs", None)
        if data.get("cache") == "auto":
            data.pop("cache", None)
        return data

    @field_validator("cache")
    @classmethod
    def _known_cache(cls, v):
        from src.render.diskbudget import CACHE_MODES
        v = str(v).strip().lower()
        if v not in CACHE_MODES:
            raise ValueError(f"cache must be one of {list(CACHE_MODES)}, got {v!r}")
        return v

    @field_validator("outputs")
    @classmethod
    def _known_outputs(cls, v):
        """``outputs: [sdr709, hlg2020]``: the SDR master is the film and is always rendered (it is what the film QA, the captions and
        every delivery preset but the HDR one read); an HDR output is an addition. Order is normalised, repeats dropped."""
        from src.render import color, working
        bad = [n for n in v if n not in working.OUTPUTS]
        if bad:
            raise ValueError(f"unknown output {bad}; choose from {sorted(working.OUTPUTS)}")
        if color.DEFAULT_OUTPUT not in v:
            raise ValueError(f"outputs must include {color.DEFAULT_OUTPUT}: the HDR master is rendered beside the SDR one, not instead of it")
        return [color.DEFAULT_OUTPUT] + [n for n in dict.fromkeys(v) if n != color.DEFAULT_OUTPUT]

    def hdr_outputs(self) -> List[str]:
        """The HDR outputs this project asks for (empty by default)."""
        from src.render import color, working   # color registers the outputs
        return [n for n in self.outputs if working.OUTPUTS[n].hdr]

    @field_validator("date", mode="before")
    @classmethod
    def _date_to_str(cls, v):
        return v.isoformat() if isinstance(v, (date, datetime)) else v

    @model_validator(mode="after")
    def _check(self):
        ids = [c.id for c in self.chapters]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate chapter ids")
        known = set(ids)
        for m in self.music.movements:
            for cid in m.chapters:
                if cid not in known:
                    raise ValueError(f"movement {m.key}: unknown chapter {cid}")
        if self.forbidden_spellings:
            pattern = re.compile(r"\b(" + "|".join(map(re.escape, self.forbidden_spellings)) + r")\b")
            data = self.model_dump(exclude={"forbidden_spellings", "pronunciations"})
            hits = sorted({m.group(1) for s in _iter_strings(data) for m in pattern.finditer(s)})
            if hits:
                raise ValueError(f"forbidden spellings in project text: {', '.join(hits)}")
        return self

    # ------------------------------------------------------------------ io
    @classmethod
    def load(cls, path: Union[str, Path]) -> "ProjectManifest":
        """Load from a story.yaml path or a project directory."""
        p = Path(path)
        if p.is_dir():
            p = p / "story.yaml"
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        m = cls.model_validate(data)
        m.root = p.parent
        return m

    def dump_yaml(self) -> str:
        data = self.model_dump(mode="json", by_alias=True, exclude_none=True)
        data.setdefault("outputs", list(self.outputs))   # a file written for people names its masters, although the default dumps without them
        return yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100)

    # --------------------------------------------------------------- helpers
    def is_excluded(self, asset_id: str) -> bool:
        return any(fnmatch.fnmatch(asset_id, pat) for pat in self.exclude)

    def chapter(self, chapter_id: str) -> Chapter:
        for c in self.chapters:
            if c.id == chapter_id:
                return c
        raise KeyError(chapter_id)

    def movement_chapters(self) -> List[Tuple[Movement, List[str]]]:
        return [(m, m.chapters) for m in self.music.movements]


def default_project_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "projects"
