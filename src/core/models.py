"""
Core Data Models for Movie Maker.
Defines universal schemas for media assets, spatio-temporal clustering,
aesthetic star ratings, narrative arcs, and deterministic timelines.
"""

from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class MediaType(str, Enum):
    PHOTO = "photo"
    LIVE_PHOTO = "live_photo"
    VIDEO = "video"
    MAP_SCENE = "map_scene"
    TITLE_CARD = "title_card"


class MediaAsset(BaseModel):
    id: str
    file_path: str
    media_type: MediaType
    companion_video_path: Optional[str] = None  # For Live Photos
    created_at: Optional[datetime] = None
    gps_lat: Optional[float] = None
    gps_lon: Optional[float] = None
    altitude_m: Optional[float] = None
    width: int = 1920
    height: int = 1080
    orientation: int = 1  # EXIF orientation tag
    duration_sec: float = 0.0  # 0 for photos, >0 for video
    is_hdr: bool = False
    color_space: Optional[str] = None  # e.g., "bt2020", "bt709"
    camera_model: Optional[str] = None  # EXIF Model / QuickTime model, e.g. "iPhone 15 Pro Max"
    gps_inferred: bool = False  # True when gps_lat/lon were inherited from a neighbouring geotagged asset
    
    # Perception & Curation Fields
    star_rating: float = Field(default=3.0, ge=1.0, le=5.0)
    rating_reasons: List[str] = Field(default_factory=list)
    has_speech: bool = False
    speech_transcript: Optional[str] = None
    speech_confidence: Optional[float] = None
    saliency_bbox: Optional[List[float]] = None  # [ymin, xmin, ymax, xmax] normalized
    
    # Sub-clip trimming
    best_subclip_in: float = 0.0
    best_subclip_out: float = 0.0


class LocationCluster(BaseModel):
    cluster_id: str
    name: str  # Human-readable POI (e.g., "Sete Verdades, São Vicente")
    lat: float
    lon: float
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    script: str = ""  # first-person narration for the chapter (empty when auto-derived)
    ambience_hint: Optional[str] = None  # soft hint for the ambience bed ("coast", "wind", ...)
    prefer: List[str] = Field(default_factory=list)  # asset id globs to favour in selection
    media_ids: List[str] = Field(default_factory=list)
    # Chapter card (lower-third) text: kicker / title / subtitle
    card_kicker: Optional[str] = None
    card_title: Optional[str] = None
    card_subtitle: Optional[str] = None


class MotionEffect(str, Enum):
    KEN_BURNS_ZOOM_IN = "ken_burns_zoom_in"
    KEN_BURNS_ZOOM_OUT = "ken_burns_zoom_out"
    KEN_BURNS_PAN_LEFT = "ken_burns_pan_left"
    KEN_BURNS_PAN_RIGHT = "ken_burns_pan_right"
    STATIC = "static"


class Decision(BaseModel):
    """Why a shot is in the cut: shown by the edit database and the review page."""
    scores: Dict[str, float] = Field(default_factory=dict)
    reasons: List[str] = Field(default_factory=list)
    alternatives: List[str] = Field(default_factory=list)  # asset ids considered for the same slot
    matched_sentence: Optional[str] = None
    match_confidence: Optional[float] = None
    needs_review: bool = False  # low-confidence sync or other spot flagged for the human
    moment_exempt: bool = False  # not counted by the per-moment cap: reaction pair, must-use, dialogue, a shot the narration asks for
    pinned: bool = False  # source slice pinned by the human: never resized or re-timed


class TimelineClip(BaseModel):
    clip_id: str
    asset_id: str
    source_path: str
    media_type: MediaType
    source_in_sec: float = 0.0
    source_out_sec: float = 0.0
    timeline_start_sec: float = 0.0
    duration_sec: float = 3.0
    motion_effect: MotionEffect = MotionEffect.STATIC
    duck_music: bool = False
    audio_duck_amount_db: float = -14.0
    caption: Optional[str] = None
    lower_third_text: Optional[str] = None
    shot_kind: str = "still"  # "video" | "pano" | "people" | "detail" | "still"
    is_breathing: bool = False  # the chapter's narration-free panoramic shot
    transition_in: str = "dissolve"  # "cut" | "dissolve": how this shot is entered from the previous shot
    section: str = "chapter"  # "cold_open" | "chapter" | "reprise"
    camera_model: Optional[str] = None
    speed: float = 1.0  # playback speed of video sources: 0.25 plays a 120 fps source in slow motion, >1 speeds it up
    speed_kind: Optional[str] = None  # "slow_motion" | "time_lapse" when the shot is deliberately retimed or kept for it
    dialogue_feature: bool = False  # the shot features the clip's own speech (narration yields around it)
    dialogue_text: Optional[str] = None
    motion_pace: str = "calm"  # Ken Burns pace of a still: calm | deliberate | energetic (framing.PACES)
    pair_id: Optional[str] = None  # reaction pair shared by two back-to-back shots
    decision: Decision = Field(default_factory=Decision)


class MapSceneSpec(BaseModel):
    scene_id: str
    title: str
    from_lat: float
    from_lon: float
    to_lat: float
    to_lon: float
    duration_sec: float = 4.0
    pin_label: str
    output_path: Optional[str] = None
    kicker: Optional[str] = None    # E11: the map carries the chapter card, e.g. "CHAPTER III · BY ROAD"
    subtitle: Optional[str] = None  # E12: route info (origin and road distance) or the trip day; "" drops it


class SentenceSpan(BaseModel):
    """One narrated sentence with its time inside the chapter voiceover and the shot placed under it."""
    index: int
    text: str
    start_sec: float  # relative to the start of the voiceover
    end_sec: float
    timing_source: str = "estimate"  # "estimate" | "transcribe" | "synthesize"
    clip_ids: List[str] = Field(default_factory=list)  # shots planned under the sentence
    best_asset_id: Optional[str] = None
    confidence: float = 0.0
    needs_review: bool = False
    reason: str = ""


class VoiceoverSegment(BaseModel):
    segment_id: str
    chapter_id: str
    timeline_start_sec: float
    duration_sec: float
    script_text: str
    audio_file_path: Optional[str] = None
    sentences: List[SentenceSpan] = Field(default_factory=list)
    gaps: List[List[float]] = Field(default_factory=list)  # [start, end] voiceover-relative windows where narration yields to dialogue


class Chapter(BaseModel):
    chapter_id: str
    title: str
    location_name: str
    historical_summary: Optional[str] = None
    map_scene: Optional[MapSceneSpec] = None
    voiceover: Optional[VoiceoverSegment] = None
    clips: List[TimelineClip] = Field(default_factory=list)
    cluster_id: Optional[str] = None
    card_kicker: Optional[str] = None
    card_title: Optional[str] = None
    card_subtitle: Optional[str] = None
    ambience_hint: Optional[str] = None
    ambience_sources: List[str] = Field(default_factory=list)  # all video files of the chapter, for the ambience bed


class NarrativeStoryboard(BaseModel):
    title: str
    theme: str
    user_prompt: str
    target_duration_sec: float = 180.0
    actual_duration_sec: float = 0.0
    music_track_path: Optional[str] = None
    voice_sample_path: Optional[str] = None
    chapters: List[Chapter] = Field(default_factory=list)
    youtube_description: Optional[str] = None
    cold_open: List[TimelineClip] = Field(default_factory=list)
    reprise: List[TimelineClip] = Field(default_factory=list)
    opening_card: Optional[Dict[str, Any]] = None  # kicker, title, subtitle (strings) and the manifest card duration_sec
    end_card: Optional[Dict[str, Any]] = None
    opening_card_sec: float = 4.5
    end_card_sec: float = 6.0
    fps: int = 30
    width: int = 1920
    height: int = 1080


class MovieProject(BaseModel):
    project_id: str
    media_dir: str
    user_prompt: str
    target_duration_sec: float = 180.0
    created_at: datetime = Field(default_factory=datetime.now)
    assets: List[MediaAsset] = Field(default_factory=list)
    clusters: List[LocationCluster] = Field(default_factory=list)
    storyboard: Optional[NarrativeStoryboard] = None
    output_video_path: Optional[str] = None
