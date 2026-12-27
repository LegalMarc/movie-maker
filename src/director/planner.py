"""
Story planner: a dynamic cut built from manifest-driven sections.

Film structure (all section sizes come from the manifest)::

    cold open montage -> title -> [map -> montage with narration -> breathing panorama -> closing beat]
    per chapter -> reprise montage -> end card

For every chapter the planner

1. learns the real narration length (synthesized and cached, or estimated from the word count),
2. allocates the chapter a share of the runtime that holds its narration, one breathing shot
   and a closing beat, then spreads the rest in proportion to the footage available,
3. picks shots with greedy maximal marginal relevance over rating and Vision feature distance
   (also penalising the same capture-time window), with a bonus for moving video and a mild
   bonus for shots with faces so every person in the story appears,
4. gives shots short, kind-dependent lengths (montage 1.6 to 3.2 s, panoramas 4.8 to 6 s), enters
   them with hard cuts in the montage and dissolves in calm passages, and places the breathing
   shot after the narration ends,
5. solves the whole film to the manifest target runtime accounting for transition overlaps.

Cold open and reprise draw the best moments (and the couple shots) from the whole pool. Everything
project specific arrives through the manifest and the clusters.
"""

from __future__ import annotations

import dataclasses
import fnmatch
import logging
import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.core.manifest import ProjectManifest, SectionSpec, haversine_km
from src.core.models import (
    Chapter,
    Decision,
    LocationCluster,
    MapSceneSpec,
    MediaAsset,
    MediaType,
    MotionEffect,
    NarrativeStoryboard,
    TimelineClip,
    VoiceoverSegment,
)
from src.director.layout import DEFAULT_POLICY, VO_DELAY_SEC, LayoutPolicy, apply_layout
from src.director.layout import breathing_windows as L_breathing

logger = logging.getLogger(__name__)

MAP_SEC = 3.0
WORDS_PER_SEC = 2.4
MIN_SHOT_SEC = 1.6
BURST_MIN_SEC = 1.3         # fast sequences may cut this short (V7)
HOLD_BASE_SEC = 4.6         # base length of a shot that earned a long hold (V7)
MAX_PAIRS_PER_CHAPTER = 2   # reaction pairs cut back to back per chapter (E10)
PAIR_BONUS = 0.55           # relevance of a reaction pair's members: the owner's favourite
DELIBERATE_BONUS = 0.30     # slow motion and time lapse are chosen on purpose (V7)
HUMAN_RATING_W = 0.30       # weight of a human star rating around the 3-star baseline
CAM_GAIN = 1.1              # relevance per unit of share below the secondary camera's band
CAM_OVER_GAIN = 0.5         # and the soft pull-back above the band
SHARP_W = 0.40              # relevance for subject sharpness (log scale around its camera's median): the sharper take of a burst wins
SYNC_EXTRA_MATCH = 0.75     # a shot matching its narration this well is not capped by the moment rule (up to SYNC_EXTRA_MAX per moment)
SYNC_EXTRA_MAX = 4
SYNC_KEEP_W = 0.5           # how much sync affinity protects a shot in the per-moment cut
BREATH_RANGE = (4.8, 5.4, 6.0)  # min, base, max seconds of the breathing panorama
BREATH_GAP_SEC = 0.6            # silence between the end of the VO and the start of the breathing shot
CLOSING_SHOTS = 3
MMR_LAMBDA = 0.62
FACE_BONUS = 0.12
VIDEO_BONUS = 0.32
PREFER_BONUS = 0.6
CAMERA_BONUS = 0.12
CAM_BOOST = 0.36            # bonus for a camera below its minimum share of screen time (D39)
STRANGER_PENALTY = 0.35     # frames whose only faces belong to nobody recurring (D37)
DIM_LUMA = 95.0             # mean luma under this is a dim or night frame (not for chapter openers)
HERO_W = 1.0
BLUR_REL = 0.30             # a still under this fraction of its camera's median still sharpness is dropped
BREATH_MIN_LSTD = 45.0      # a breathing shot needs texture: luma spread of the frame
MOMENT_SEC = 180.0           # shots this close in capture time ...
MOMENT_KM = 0.15             # ... and this close in space are the same moment (any camera) (D41)
MAX_PER_MOMENT_CHAPTER = 2   # counting any shot of the moment already used in the cold open or reprise
MAX_PER_MOMENT_SECTIONS = 1  # cold open and reprise together may show one shot of a moment
LANDSCAPE_LABELS = ("hill", "water_body", "ocean", "lake", "land", "grass", "forest", "sea", "rocks", "mountain", "valley")
TIME_WINDOW_SEC = 180.0
SAME_SUBJECT_SIM = 0.5        # adjacent stills at least this similar count as the same subject

# kind -> (min, base, max) seconds for montage shots
DURATIONS: Dict[str, Tuple[float, float, float]] = {
    "pano": (2.2, 2.8, 3.2),
    "people": (1.8, 2.4, 3.0),
    "detail": (1.6, 2.0, 2.6),
    "video": (1.8, 2.6, 3.2),
}
INDOOR_LABELS = ("interior_room", "restaurant", "interior_shop", "store", "kitchen", "furniture", "tableware", "table", "window", "document")
SCENIC_LABELS = ("sky", "blue_sky", "cloudy", "hill", "water_body", "ocean", "lake", "land", "rocks", "grass", "forest", "sea")


def _frames(sec: float) -> float:
    return round(sec * 30) / 30.0


def estimate_vo_seconds(text: str) -> float:
    words = len(re.findall(r"\b\w[\w'’-]*\b", text))
    return words / WORDS_PER_SEC if words else 0.0


# ------------------------------------------------------------------ candidates

@dataclass
class Cand:
    asset: MediaAsset
    kind: str
    star: float
    faces: int
    humans: int
    aspect: float
    pano_score: float
    scenic: float
    indoor: float
    vec: Optional[np.ndarray]
    t: Optional[datetime]
    base_dur: float = 0.0
    min_dur: float = 0.0
    max_dur: float = 0.0
    window: Optional[Tuple[float, float]] = None   # video: (start, length) in the source
    breathing: bool = False
    preferred: bool = False
    chapter: Optional[str] = None
    pface: int = 0               # faces that belong to recurrent people
    stranger_faces: int = 0
    sharp: float = 0.0
    sharp_peak: float = 0.0
    luma: float = 128.0
    lstd: float = 40.0
    land: float = 0.0
    blurry: bool = False
    cam_boost: float = 0.0
    moment: int = -1
    # v6 editorial fields
    tags: Optional[object] = None          # curate.tags.ShotTags
    face_score: float = 0.0                # curate.focus: eyes, expression, size, framing (0 when no faces)
    focus_rel: float = 1.0                 # subject sharpness over its camera's median
    motion_kind: str = "normal"            # "normal" | "slow_motion" | "time_lapse"
    speed: float = 1.0                     # playback speed of the source (slow motion < 1)
    must: bool = False                     # human must-use
    human_star: Optional[float] = None
    bonus: float = 0.0                     # sum of the named relevance bonuses below
    bonuses: Dict[str, float] = field(default_factory=dict)
    pair: Optional[str] = None             # reaction pair id
    pair_role: str = ""                    # "scene" | "shooter"
    dialogue: Optional[object] = None      # director.dialogue.DialogueCandidate
    long_window: Optional[Tuple[float, float]] = None   # video: (start, length) of the best long take
    long_score: float = 0.0
    hold: float = 0.0                      # 0..1 earned long hold
    pinned: bool = False                   # source slice pinned by the human
    sync_best: float = 0.0                 # best match against any narration unit of the chapter
    reasons: List[str] = field(default_factory=list)
    alts: List[str] = field(default_factory=list)
    sentence: Optional[str] = None
    match: Optional[float] = None
    review: bool = False
    unit_top: bool = False                 # among the three best matches for some narration unit
    fallback: bool = False                 # added to fill a chapter that ran short of footage (may exceed the moment cap)
    borrowed: bool = False                 # moved in from a neighbouring chapter (never moved again)
    extra: bool = False                    # kept beyond the per-moment cap because the narration asks for it: anchors only
    reserved: bool = False                 # best match of a sentence: kept out of the cold open and the reprise


def _thumb_aspect(info) -> float:
    try:
        from PIL import Image
        with Image.open(info.thumb_path) as im:
            return im.width / max(1, im.height)
    except Exception:
        return 1.5


HIGHLIGHT_TARGET_SEC = DURATIONS["video"][2]
LONG_TAKE_SEC = 8.0


def video_window(asset: MediaAsset, target: float = HIGHLIGHT_TARGET_SEC) -> Optional[Tuple[float, float]]:
    """Most interesting (start, length) of a video's source, ``target`` seconds long (source time).

    Uses ``curate.highlights`` (motion, shake, faces, audio events); falls back to the scorer's
    stable-window heuristic when the analysis is unavailable."""
    try:
        from src.curate import highlights
        vi = highlights.analyze_video(asset.file_path)
        if vi is not None and not vi.error:
            a, b, _ = highlights.best_windows(vi, target, max_windows=1)[0]
            if b - a > 0.2:
                return a, b - a
    except Exception as e:  # never block planning on the optional analysis
        logger.warning("highlights unavailable for %s: %s", asset.id, e)
    if asset.best_subclip_out > asset.best_subclip_in:
        return asset.best_subclip_in, min(asset.best_subclip_out - asset.best_subclip_in, target)
    if asset.duration_sec > 0.6:
        return 0.3, max(0.0, min(asset.duration_sec - 0.6, target))
    return None


def long_take(asset: MediaAsset, length: float = LONG_TAKE_SEC) -> Tuple[Optional[Tuple[float, float]], float]:
    """((start, length), score) of the best long calm take of a video, for the pacing's earned holds."""
    if asset.duration_sec < length * 0.75:
        return None, 0.0
    try:
        from src.curate import highlights
        vi = highlights.analyze_video(asset.file_path)
        if vi is not None and not vi.error:
            a, b, sc = highlights.best_windows(vi, min(length, asset.duration_sec - 0.6), max_windows=1, check_distinct=False)[0]
            return (a, b - a), float(sc)
    except Exception:
        pass
    return None, 0.0


def make_candidate(asset: MediaAsset, principals=None, ed=None, human=None) -> Optional[Cand]:
    from src.curate.dedupe import analyze

    info = analyze(asset)
    aspect = _thumb_aspect(info)
    people = info.faces > 0 or info.humans > 0
    scenic = max((info.labels.get(k, 0.0) for k in SCENIC_LABELS), default=0.0)
    window = None
    mkind, speed = "normal", 1.0
    pinned = None if human is None else human.pinned_for(asset.id)
    if asset.media_type == MediaType.VIDEO:
        kind = "video"
        if ed is None or ed.slow_motion or ed.time_lapse:
            try:
                from src.curate import motion_kind
                mk = motion_kind.kind_of(asset, measure=(ed is None or ed.time_lapse))
                if mk.kind == "slow_motion" and (ed is None or ed.slow_motion):
                    mkind, speed = "slow_motion", (ed.slow_motion_factor if ed else 0.5)
                elif mk.kind == "time_lapse" and (ed is None or ed.time_lapse):
                    mkind = "time_lapse"
            except Exception as e:
                logger.warning("motion kind unavailable for %s: %s", asset.id, e)
        if pinned is not None and pinned.end - pinned.start > 0.3:
            window = (pinned.start, pinned.end - pinned.start)
        else:
            # source seconds needed for the longest montage shot (slow motion consumes less source per output second)
            window = video_window(asset, HIGHLIGHT_TARGET_SEC * speed + (0.4 if speed < 1 else 0.0))
        if window is None or window[1] < MIN_SHOT_SEC * speed:
            return None
    elif people:
        kind = "people"
    elif aspect >= 1.3:
        kind = "pano"
    else:
        kind = "detail"
    indoor = max((info.labels.get(k, 0.0) for k in INDOOR_LABELS), default=0.0)
    pano_score = 0.0 if people else 2.0 * scenic + 0.4 * (min(aspect, 1.9) - 1.0) - 1.5 * indoor
    lo, base, hi = DURATIONS[kind]
    if window:
        out_len = window[1] / speed                  # seconds on screen the source window can fill
        hi = min(hi if speed >= 1.0 else hi + 1.2, out_len)
        lo = min(lo, hi)
        base = min(base if speed >= 1.0 else base + 0.8, hi)
        if pinned is not None:                       # a pinned slice is used exactly as given
            lo = base = hi = out_len
    c = Cand(asset, kind, asset.star_rating, info.faces, info.humans, aspect, pano_score, scenic, indoor,
             info.vec, asset.created_at, base, lo, hi, window)
    c.motion_kind, c.speed, c.pinned = mkind, speed, pinned is not None
    c.sharp, c.luma, c.lstd = info.sharpness, max(info.luma, 0.0), info.luma_std
    c.sharp_peak = info.sharp_peak if info.sharp_peak >= 0 else info.sharpness
    c.land = max((info.labels.get(k, 0.0) for k in LANDSCAPE_LABELS), default=0.0) * (1.0 if info.labels.get("outdoor", 0.0) >= 0.5 else 0.5)
    if principals is not None and info.faces > 0:
        pr = principals.presence(asset)
        c.pface, c.stranger_faces = pr.principal_faces, pr.strangers
    if human is not None:
        r = human.rating(asset.id)
        if r:
            c.human_star = float(r)
            c.star = max(1.0, min(5.0, float(r)))
            c.bonuses["human rating"] = HUMAN_RATING_W * (c.star - 3.0) / 2.0
        c.must = human.must(asset.id)
        if c.must:
            c.preferred = True
    if mkind != "normal":
        c.bonuses["deliberate " + mkind.replace("_", " ")] = DELIBERATE_BONUS
    if kind == "video" and pinned is None and ed is not None and ed.pacing and asset.duration_sec >= LONG_TAKE_SEC * 0.75:
        c.long_window, c.long_score = long_take(asset)
    c.bonus = sum(c.bonuses.values())
    return c


def assign_moments(cands: Sequence[Cand]) -> int:
    """Group shots of the same moment: within MOMENT_SEC of the moment's first shot and within MOMENT_KM of it,
    regardless of camera (inferred GPS allowed, a missing position counts as near). Anchored on the first shot so
    a long run of photos does not chain into one giant moment. Returns the number of moments."""
    from src.core.manifest import haversine_km

    order = sorted((c for c in cands if c.t), key=lambda c: (c.t, c.asset.id))
    n = 0
    anchor: Optional[Cand] = None
    for c in order:
        if anchor is not None and (c.t - anchor.t).total_seconds() <= MOMENT_SEC:
            ga, gb = anchor.asset, c.asset
            near = True
            if None not in (ga.gps_lat, ga.gps_lon, gb.gps_lat, gb.gps_lon):
                near = haversine_km(ga.gps_lat, ga.gps_lon, gb.gps_lat, gb.gps_lon) <= MOMENT_KM
            if near:
                c.moment = anchor.moment
                continue
        anchor = c
        c.moment = n
        n += 1
    for c in cands:
        if c.moment < 0:  # no capture time: its own moment
            c.moment = n
            n += 1
    return n


def limit_per_moment(pool: Sequence[Cand], limit: int, taken: Optional[Dict[int, int]] = None) -> List[Cand]:
    """Keep at most ``limit`` shots of each moment, best first, preferring one video plus one still."""
    taken = dict(taken or {})
    kept: List[Cand] = [c for c in pool if c.pair or c.must]   # E10: reaction pairs and must-use shots do not count against the moment
    by_moment: Dict[int, List[Cand]] = {}
    for c in sorted((c for c in pool if not (c.pair or c.must)), key=lambda c: -(relevance(c) + SYNC_KEEP_W * c.sync_best)):
        by_moment.setdefault(c.moment, []).append(c)
    for m, cs in by_moment.items():
        room = limit - taken.get(m, 0)
        if room <= 0:
            continue
        chosen = [cs[0]]
        for c in cs[1:]:
            if len(chosen) >= room:
                break
            if all(c.kind != x.kind or similarity(c, x) < 0.5 for x in chosen):
                chosen.append(c)
        # a sentence that dwells on one place may show it from a few angles: shots the narration asks for are not capped
        tops = [c for c in cs if c not in chosen and c.unit_top]     # the best matches of a sentence stay, whatever else shares their moment
        extra = (tops + [c for c in cs if c not in chosen and c not in tops and c.sync_best >= SYNC_EXTRA_MATCH
                         and all(similarity(c, x) < 0.62 for x in chosen)])[:SYNC_EXTRA_MAX]
        for c in extra:
            c.extra = True
        kept.extend(chosen + extra)
    return kept


def mark_blurry(cands: Sequence[Cand]) -> int:
    """Relative sharpness gate on peak-tile sharpness (focus where the subject is), judged per camera and kind.

    Plain stills fall under 7 % of their camera's median, stills with faces under 2.5 % (portrait-mode
    backgrounds are legitimately soft), video frames under 12 %."""
    groups: Dict[Tuple[Optional[str], bool], List[float]] = {}
    for c in cands:
        groups.setdefault((c.asset.camera_model, c.kind == "video"), []).append(c.sharp_peak)
    med = {k: float(np.median(v)) for k, v in groups.items() if len(v) >= 8}
    n = 0
    for c in cands:
        m = med.get((c.asset.camera_model, c.kind == "video"))
        if not m:
            continue
        rel = 0.12 if c.kind == "video" else (0.025 if c.faces > 0 else 0.07)
        if c.sharp_peak < rel * m:
            c.blurry = True
            n += 1
    return n


def hero(c: Cand) -> float:
    """How well a shot can carry the cold open or the reprise (D37): recurrent people (both > one > none),
    scenery, motion and sharpness; strangers-only frames and dim or blurry ones are penalised."""
    people = min(c.pface, 2) / 2.0
    scenery = 0.0 if c.faces else min(c.land, 1.0) * 0.55
    motion = 0.25 if c.kind == "video" else 0.0
    sharp = min(c.sharp / 600.0, 1.0) * 0.2
    pen = (STRANGER_PENALTY * 2 if (c.faces > 0 and c.pface == 0) else 0.0)
    pen += 0.4 if c.luma < DIM_LUMA else 0.0
    pen += 0.8 if c.blurry else 0.0
    pen += 0.5 if c.indoor >= 0.4 and c.pface == 0 else 0.0
    return 0.9 * people + scenery + motion + sharp - pen


def similarity(a: Cand, b: Cand) -> float:
    """0..1, 1 means indistinguishable. Feature distance plus same-time-window penalty."""
    if a.vec is None or b.vec is None:
        s = 0.0
    else:
        d = float(np.linalg.norm(a.vec - b.vec))
        s = 1.0 - min(d, 1.2) / 1.2
    if a.t and b.t and abs((a.t - b.t).total_seconds()) <= TIME_WINDOW_SEC:
        s = min(1.0, s + 0.25)
    return s


def relevance(c: Cand) -> float:
    r = ((c.star - 1.0) / 4.0 + (FACE_BONUS if c.faces > 0 else 0.0)
         + (VIDEO_BONUS if c.kind == "video" else 0.0) + (PREFER_BONUS if c.preferred else 0.0) + c.cam_boost + c.bonus)
    if c.faces > 0 and c.pface == 0:
        r -= STRANGER_PENALTY
    if c.blurry:
        r -= 0.6
    return r


def mmr_order(cands: Sequence[Cand], limit: Optional[int] = None, balance_cameras: bool = False,
              eligible=None, rel_fn=None, band: Tuple[float, float] = (0.15, 0.35), primary_cam: Optional[str] = None) -> List[Cand]:
    """Greedy MMR ranking of candidates (most valuable and most different first).

    ``balance_cameras`` is the soft camera band: a small bonus for a secondary camera below ``band[0]`` of the picks so
    far, a small penalty above ``band[1]``, nothing in between (no quota). ``eligible(c, chosen)`` can veto candidates,
    and
    ``eligible(c, chosen)`` can veto candidates (per-chapter caps)."""
    rel = {id(c): (rel_fn or relevance)(c) for c in cands}
    remaining = list(cands)
    chosen: List[Cand] = []
    max_sim = {id(c): 0.0 for c in remaining}
    n = min(limit or len(remaining), len(remaining))
    cams = {c.asset.camera_model for c in cands}
    counts: Dict[Optional[str], int] = {}
    for c in cands:
        counts[c.asset.camera_model] = counts.get(c.asset.camera_model, 0) + 1
    primary = primary_cam if primary_cam is not None else (max(counts, key=lambda k: counts[k]) if counts else None)
    while remaining and len(chosen) < n:
        pool = [c for c in remaining if eligible is None or eligible(c, chosen)]
        if not pool:
            break

        def score(c: Cand) -> float:
            s = MMR_LAMBDA * rel[id(c)] - (1 - MMR_LAMBDA) * max_sim[id(c)]
            if balance_cameras and len(cams) > 1 and chosen and c.asset.camera_model != primary:
                share = sum(1 for x in chosen if x.asset.camera_model != primary) / len(chosen)   # secondary cameras together
                if share < band[0]:
                    s += CAMERA_BONUS
                elif share > band[1]:
                    s -= CAMERA_BONUS
            return s

        best = max(pool, key=lambda c: (score(c), c.asset.id))
        remaining.remove(best)
        chosen.append(best)
        for c in remaining:
            max_sim[id(c)] = max(max_sim[id(c)], similarity(c, best))
    return chosen


# ------------------------------------------------------------------- duration fit

def fit_durations(items: List[Cand], target_len: float, overlap_each: float = 0.0, skip_first_overlap: bool = False,
                  stretch: float = 1.0) -> None:
    """Scale shot durations (within their ranges) so sum(d) - overlaps == target_len.

    ``overlap_each`` is subtracted once per shot (per dissolve); with ``skip_first_overlap`` the
    first shot carries none."""
    n = len(items)
    if n == 0:
        return
    ov = overlap_each * (n - 1 if skip_first_overlap else n)
    need = target_len + ov
    durs = [c.base_dur for c in items]
    for _ in range(60):
        diff = need - sum(durs)
        if abs(diff) < 0.02:
            break
        mx = [items[i].max_dur * (stretch if items[i].kind != "video" else 1.0) for i in range(n)]
        free = [i for i in range(n) if (durs[i] < mx[i] - 1e-6 if diff > 0 else durs[i] > items[i].min_dur + 1e-6)]
        if not free:
            break
        step = diff / len(free)
        for i in free:
            durs[i] = min(max(durs[i] + step, items[i].min_dur), mx[i])
    for c, d in zip(items, durs):
        c.base_dur = _frames(d)


def separate_same_subject(order: List[Cand]) -> None:
    """Never two stills of the same subject back to back: swap in a different shot from a few ahead."""
    for i in range(1, len(order)):
        a, b = order[i - 1], order[i]
        if a.kind == "video" or b.kind == "video":
            continue
        if similarity(a, b) >= SAME_SUBJECT_SIM:
            for j in range(i + 1, min(len(order), i + 5)):
                c = order[j]
                if c.kind == "video" or similarity(a, c) < SAME_SUBJECT_SIM:
                    order[i], order[j] = order[j], order[i]
                    break


# ------------------------------------------------------------------- planning

@dataclass
class ChapterPlan:
    cluster: LocationCluster
    pool: List[Cand]
    vo_sec: float = 0.0
    script: str = ""
    budget: float = 0.0   # post-map length L (first shot start to last shot end)
    a_clips: List[Cand] = field(default_factory=list)
    breath: Optional[Cand] = None
    c_clips: List[Cand] = field(default_factory=list)
    vo_wav: Optional[str] = None
    sentences: List = field(default_factory=list)       # SentenceSpan, timed inside the voiceover
    dialogue: List[Cand] = field(default_factory=list)  # clip-dialogue features chosen for the chapter
    unit_results: List = field(default_factory=list)    # syncplan.UnitResult after filling

    @property
    def dialogue_sec(self) -> float:
        return sum(c.base_dur for c in self.dialogue)

    @property
    def min_budget(self) -> float:
        """Narration, the clear gap, the breathing shot, a two-shot closing beat and the chapter's dialogue."""
        if not self.pool:
            return 0.0
        calm = DEFAULT_POLICY.calm_dissolve_sec
        vo_part = (VO_DELAY_SEC + self.vo_sec + BREATH_GAP_SEC + calm) if self.vo_sec > 0 else 6.0
        vo_part += self.dialogue_sec
        return vo_part + (BREATH_RANGE[1] - calm) + 2 * (2.0 - calm) + 0.4

    @property
    def capacity(self) -> float:
        return sum(c.max_dur for c in self.pool) * 0.9


class StoryPlanner:
    """Plans narrative structure and solves the runtime to the manifest target."""

    def __init__(self, target_duration_sec: float = 420.0, policy: LayoutPolicy = DEFAULT_POLICY):
        self.target_duration_sec = target_duration_sec
        self.policy = policy

    # ------------------------------------------------------------------ public
    def plan_storyboard(
        self,
        prompt: str,
        clusters: List[LocationCluster],
        assets: List[MediaAsset],
        manifest: Optional[ProjectManifest] = None,
        synthesizer=None,
        voice_sample_path: Optional[str] = None,
        music_track_path: Optional[str] = None,
        human=None,
        lineage: Sequence[str] = (),
    ) -> NarrativeStoryboard:
        title = manifest.title if manifest else (prompt or "Untitled")
        target = manifest.target_duration_sec if manifest else self.target_duration_sec
        sb = NarrativeStoryboard(
            title=title, theme=prompt, user_prompt=prompt, target_duration_sec=target,
            music_track_path=music_track_path, voice_sample_path=voice_sample_path,
        )
        cold_spec = reprise_spec = None
        if manifest:
            sb.fps = manifest.fps
            sb.width, sb.height = manifest.resolution
            if manifest.opening_card:
                sb.opening_card = manifest.opening_card.model_dump(exclude_none=True)
                sb.opening_card_sec = manifest.opening_card.duration_sec or sb.opening_card_sec
            if manifest.end_card:
                sb.end_card = manifest.end_card.model_dump(exclude_none=True)
                sb.end_card_sec = manifest.end_card.duration_sec or sb.end_card_sec
            cold_spec, reprise_spec = manifest.cold_open, manifest.reprise

        asset_map = {a.id: a for a in assets}
        from src.core.manifest import EditorialSettings
        from src.director import human as H
        ed = manifest.editorial if manifest else EditorialSettings()
        self.ed = ed
        self.human = human if human is not None else H.load(manifest.root if manifest else None)
        self.palette = manifest.music.palette if manifest else None
        self.must_seen: set = set()
        self.lineage = list(lineage)
        self.asset_map = asset_map
        self.swap_origin: Dict[str, str] = {}
        self.notes: Dict[str, list] = {"never": [], "focus_out": [], "must_unplaced": [], "pairs": [], "dialogue": [], "review": [], "swaps": [], "soft_order": []}
        try:  # one cached pass over every video that can appear in the film
            from src.curate import highlights
            highlights.analyze_all([asset_map[i].file_path for cl in clusters for i in cl.media_ids
                                    if i in asset_map and asset_map[i].media_type == MediaType.VIDEO])
        except Exception as e:
            logger.warning("highlight analysis skipped: %s", e)
        principals = None
        try:  # recurring people, from every face in the pool (D37)
            from src.curate.people import PrincipalModel
            principals = PrincipalModel.build([asset_map[i] for cl in clusters for i in cl.media_ids if i in asset_map])
            logger.info("principal clusters (assets each): %s of %s", principals.sizes, principals.all_sizes[:8])
        except Exception as e:
            logger.warning("principal people analysis skipped: %s", e)
        self.principals = principals
        self.cam_band = tuple(ed.camera_share_band)
        self.cam_time: Dict[Optional[str], float] = {}
        plans: List[ChapterPlan] = []
        for cl in clusters:
            pool = []
            for i in cl.media_ids:
                a = asset_map.get(i)
                if a is None:
                    continue
                if self.human.never(a.id):
                    self.notes["never"].append(a.id)
                    continue
                if a.star_rating < 1.0 and not self.human.must(a.id):
                    continue
                c = make_candidate(a, principals, ed, self.human)
                if c is not None and c.must:
                    self.must_seen.add(a.id)
                if c is None or c.max_dur < MIN_SHOT_SEC * min(1.0, c.speed):
                    continue
                c.chapter = cl.cluster_id
                c.preferred = c.preferred or any(fnmatch.fnmatch(a.id, g) for g in cl.prefer)
                pool.append(c)
            plans.append(ChapterPlan(cl, pool, script=cl.script))
        plans = [p for p in plans if p.pool]
        self._apply_swaps(plans, asset_map, ed, principals)
        everything = [c for p in plans for c in p.pool]
        # V8: the focus gate on every still, no exceptions except a human must-use (flagged), then face grades
        if ed.focus_gate:
            try:
                self._focus_gate(plans, ed)
            except Exception as e:   # Vision unavailable: plan without the gate, loudly
                logger.warning("focus gate skipped: %s", e)
            everything = [c for p in plans for c in p.pool]
        nblur = mark_blurry([c for c in everything if c.kind == "video"])
        for p in plans:  # drop blurry video frames while the chapter keeps enough footage
            ok = [c for c in p.pool if not (c.blurry and c.kind == "video")]
            if len(ok) >= 20:
                p.pool = ok
        everything = [c for p in plans for c in p.pool]
        logger.info("blurry video frames flagged: %d", nblur)
        logger.info("moments: %d", assign_moments(everything))
        if ed.reaction_pairs:
            try:
                self._reaction_pairs(plans, ed)
            except Exception as e:
                logger.warning("reaction pairs skipped: %s", e)
        self.moment_sections: Dict[int, int] = {}
        self.moment_of = {c.asset.id: c.moment for c in everything}
        cam_counts: Dict[Optional[str], int] = {}
        for c in everything:
            cam_counts[c.asset.camera_model] = cam_counts.get(c.asset.camera_model, 0) + 1
        self.cams = {k for k, v in cam_counts.items() if v >= 0.1 * len(everything)}
        self.primary_cam = max(cam_counts, key=lambda k: cam_counts[k]) if cam_counts else None

        # V5: the clips' own voices, chosen before the shots are because they take screen time
        if ed.dialogue:
            claimed = {i for cl in clusters for i in cl.media_ids}
            orphans = [a for a in assets if a.id not in claimed and a.media_type == MediaType.VIDEO and not self.human.never(a.id)
                       and not (manifest and manifest.is_excluded(a.id))]
            self._select_dialogue(plans, manifest, ed, orphans, principals)
        plans = [p for p in plans if p.pool]       # dialogue selection may have emptied a small chapter
        # 1. narration first: length, wav and timed sentences
        for p in plans:
            p.vo_sec = self._vo_duration(p, synthesizer, voice_sample_path)
            if ed.sync and p.script.strip():
                self._time_sentences(p, ed, synthesizer, voice_sample_path)
        # V6: tag every candidate and measure how well it fits the chapter's sentences, so the per-moment cut keeps the match
        if ed.sync:
            try:
                self._prepare_sync(plans, manifest, ed)
            except Exception as e:
                logger.warning("sync preparation skipped: %s", e)

        # 2. montage sections draw from the whole pool
        self._update_boosts(plans)
        lock0 = self._load_lock(manifest) or {}
        if cold_spec and "cold_open" in lock0:
            cold_spec = cold_spec.model_copy(update={"duration_sec": lock0["cold_open"]})
        if reprise_spec and "reprise" in lock0:
            reprise_spec = reprise_spec.model_copy(update={"duration_sec": lock0["reprise"]})
        cold = self._section(plans, cold_spec, exclude=set(), kind="cold_open") if cold_spec else []
        self._tally(cold)
        used = {id(c) for c in cold}
        self._update_boosts(plans)
        reprise = self._section(plans, reprise_spec, exclude=used, kind="reprise") if reprise_spec else []
        self._tally(reprise)
        sb.cold_open = [self._clip(c, i, "cold_open", "cut") for i, c in enumerate(cold)]
        sb.reprise = [self._clip(c, i, "reprise", "cut") for i, c in enumerate(reprise)]
        self._vary_motion(sb.cold_open, cold)   # E8: the montage sections follow the same no-same-axis rule as the chapters
        self._vary_motion(sb.reprise, reprise)

        for p in plans:  # a moment shows at most twice per chapter (D41); reaction pairs and must-use shots are exempt (E10)
            p.pool = limit_per_moment(p.pool, MAX_PER_MOMENT_CHAPTER - 0, self.moment_sections)
        # 3. borrow assets for chapters that cannot fill their minimum
        self._borrow(plans)
        for p in plans:
            p.pool = limit_per_moment(p.pool, MAX_PER_MOMENT_CHAPTER - 0, self.moment_sections)
        # 4. allocate runtime (or take the locked budgets of an earlier plan)
        lock = self._load_lock(manifest)
        if lock:
            for p in plans:
                p.budget = float(lock[p.cluster.cluster_id])
        else:
            target = self._earned_target(plans, sb, target, cold_spec, reprise_spec, ed)
            sb.target_duration_sec = target
            self._allocate(plans, sb, target, cold_spec, reprise_spec)
        # 5. select, time and order shots
        for p in plans:
            self._update_boosts(plans)
            self._fill_chapter(p)
            self._tally(p.a_clips + [p.breath] + p.c_clips + p.dialogue)
        # 6. assemble chapters
        sb.chapters = [self._chapter(i, p, plans, manifest) for i, p in enumerate(plans, start=1)]
        if self.human.shot_order() and not self.human.order_applies(self.lineage):
            self.notes["soft_order"].append((self.human.order_run(), len(self.human.shot_order())))
            logger.info("human shot order was made on run %s, not this lineage: kept as a soft preference", self.human.order_run())
        self._place_must(sb, plans)
        self._repair_pairs(sb)
        if lock:
            apply_layout(sb, self.policy)
        else:
            self._fit_residual(sb, target)
            apply_layout(sb, self.policy)
        self._drop_overlapping_dialogue(sb)
        self.assert_clean(sb, asset_map, manifest, self.moment_of, self.human)
        self._collect_notes(sb, plans)
        sb.youtube_description = self._youtube_description(sb)
        return sb

    @staticmethod
    def _load_lock(manifest: Optional[ProjectManifest]) -> Optional[Dict[str, float]]:
        if manifest is None or not manifest.plan_lock or manifest.root is None:
            return None
        import json
        f = Path(manifest.root) / manifest.plan_lock
        return json.loads(f.read_text()) if f.exists() else None

    # --------------------------------------------------------------- editorial passes
    def _apply_swaps(self, plans: List["ChapterPlan"], asset_map, ed, principals) -> None:
        """Human swaps (X -> Y): asset Y takes the place asset X had. X leaves the pools unless it is must-used itself; Y is
        placed like a must-use shot, under the narration unit X matched best (sync re-runs for that sentence), in X's chapter."""
        for x, y in self.human.swaps().items():
            if y not in asset_map or self.human.never(y):
                self.notes["swaps"].append((x, y, "target unavailable"))
                continue
            host = next((p for p in plans if any(c.asset.id == x for c in p.pool)), None)
            if host is None:
                host = next((p for p in plans if any(c.asset.id == y for c in p.pool)), None)
            if host is None:
                self.notes["swaps"].append((x, y, "neither asset is in a chapter"))
                continue
            ycand = next((c for p in plans for c in p.pool if c.asset.id == y), None)
            if ycand is None:
                ycand = make_candidate(asset_map[y], principals, ed, self.human)
                if ycand is None:
                    self.notes["swaps"].append((x, y, "target cannot be used"))
                    continue
            else:
                for p in plans:
                    if ycand in p.pool:
                        p.pool.remove(ycand)
            ycand.chapter = host.cluster.cluster_id
            ycand.must = True
            ycand.preferred = True
            ycand.reasons.append(f"human swap: used in place of {x}")
            host.pool.append(ycand)
            self.swap_origin[y] = x
            if not self.human.must(x):
                for p in plans:
                    p.pool = [c for c in p.pool if c.asset.id != x]
            self.must_seen.add(y)
            self.notes["swaps"].append((x, y, f"placed in {host.cluster.cluster_id}"))

    def _focus_gate(self, plans: List["ChapterPlan"], ed) -> None:
        """V8: every still must be in focus (subject and face region, per camera), then grade the faces that are in it.
        A human must-use overrides the gate and is flagged for review."""
        from src.curate import focus

        stills = [c for p in plans for c in p.pool if c.kind != "video"]
        verdicts = focus.assess([c.asset for c in stills], ed.focus_min_rel)
        for p in plans:
            keep: List[Cand] = []
            for c in p.pool:
                v = verdicts.get(c.asset.id) if c.kind != "video" else None
                if v is None:
                    keep.append(c)
                    continue
                c.focus_rel, c.face_score = v.rel, v.face_score
                c.bonuses["sharpness"] = round(SHARP_W * max(-1.0, min(1.0, math.log2(max(v.rel, 0.1)) / 2.0)), 3)
                c.bonus = sum(c.bonuses.values())
                if v.out:
                    if not c.must:
                        self.notes["focus_out"].append(c.asset.id)
                        continue
                    c.review = True
                    c.reasons.append("soft focus, kept because a human marked it must-use")
                fs = focus.still_focus(c.asset)
                prominent = [f for f in fs.faces if f.height >= focus.MIN_FACE_FRAC]
                if prominent:
                    b = ed.face_weight * (v.face_score - 0.55) * 2.0
                    if min(f.eyes_open for f in prominent) < 0.3:
                        b -= 0.25
                        c.reasons.append("eyes look closed")
                    if any(f.cropped for f in prominent):
                        c.reasons.append("a face touches the frame edge")
                    c.bonuses["face grade"] = round(b, 3)
                    c.bonus = sum(c.bonuses.values())
                keep.append(c)
            p.pool = keep
        logger.info("focus gate: %d stills out of focus", len(self.notes["focus_out"]))

    def _reaction_pairs(self, plans: List["ChapterPlan"], ed) -> None:
        """E10: find cross-camera reaction pairs inside each chapter's pool and tie their members together."""
        from src.curate import pose as PO
        from src.curate.dedupe import analyze
        from src.director import reaction as RX

        for p in plans:
            frames = []
            for c in p.pool:
                info = analyze(c.asset)
                po = PO.pose_of(c.asset) if (info.humans > 0 or info.faces > 0) else PO.PoseInfo(c.asset.id)
                frames.append(RX.ReactionFrame(c.asset.id, c.asset.camera_model, c.asset.created_at, c.asset.gps_lat,
                                               c.asset.gps_lon, c.vec, info.humans, info.faces, po.shooting, po.bent_over, po.prominent))
            byid = {c.asset.id: c for c in p.pool}
            for pr in RX.detect_pairs(frames, ed.reaction_window_sec, ed.reaction_max_km)[:MAX_PAIRS_PER_CHAPTER]:
                a, b = byid[pr.scene_id], byid[pr.shooter_id]
                a.pair = b.pair = pr.pair_id
                a.pair_role, b.pair_role = "scene", "shooter"
                for c in (a, b):
                    c.bonuses["reaction pair"] = round(PAIR_BONUS * pr.score, 3)
                    c.bonus = sum(c.bonuses.values())
                    c.reasons.append("reaction pair: " + "; ".join(pr.reasons))
                self.notes["pairs"].append((p.cluster.cluster_id, pr.scene_id, pr.shooter_id, round(pr.score, 2), pr.reasons))
        self.pair_partner = {id(c): next((o for o in (q for p in plans for q in p.pool) if o.pair == c.pair and o is not c), None)
                             for p in plans for c in p.pool if c.pair}

    def _select_dialogue(self, plans: List["ChapterPlan"], manifest: Optional[ProjectManifest], ed, orphans=(), principals=None) -> None:
        """V5: transcribe the clips that carry speech, find complete thoughts, keep the ones that earn their place."""
        try:
            from src.audio.transcribe import transcribe
            from src.curate import highlights
        except Exception as e:
            logger.warning("dialogue skipped (no transcriber): %s", e)
            return
        from src.director import dialogue as D

        forbidden = list(manifest.forbidden_spellings) if manifest else []
        cast = list(manifest.cast) if manifest else []
        cands: List[D.DialogueCandidate] = []
        where: Dict[Tuple[str, str], Tuple["ChapterPlan", Cand]] = {}
        # clips no chapter claimed can still carry a voice: they join the chapter nearest to them in time
        extra: Dict[str, List[Cand]] = {}
        for a in orphans:
            if a.created_at is None:
                continue
            def gap(p: "ChapterPlan") -> float:
                st, en = p.cluster.start_time or a.created_at, p.cluster.end_time or p.cluster.start_time or a.created_at
                return 0.0 if st <= a.created_at <= en else min(abs((a.created_at - st).total_seconds()), abs((a.created_at - en).total_seconds()))
            near = min(plans, key=gap, default=None)
            if near is None or gap(near) > 3 * 3600:
                continue
            oc = make_candidate(a, principals, ed, self.human)
            if oc is not None:
                oc.chapter = near.cluster.cluster_id
                extra.setdefault(near.cluster.cluster_id, []).append(oc)
        for p in plans:
            terms = D.content_words(p.script)
            for c in list(p.pool) + extra.get(p.cluster.cluster_id, []):
                if c.kind != "video" or c.pinned or c.pair:
                    continue
                try:
                    vi = highlights.analyze_video(c.asset.file_path)
                    sp = vi.signals.get("audio_speech") if (vi and not vi.error and vi.has_audio) else None
                    if sp is None or float((sp > 0.3).mean()) < 0.15:
                        continue
                    tr = transcribe(c.asset.file_path)
                except Exception as e:
                    logger.warning("dialogue: %s: %s", c.asset.id, e)
                    continue
                for d in D.candidates_from_transcript(c.asset.id, tr, c.asset.duration_sec, terms, "en",
                                                      ed.dialogue_min_words, ed.dialogue_min_sec, ed.dialogue_max_sec):
                    d.chapter = p.cluster.cluster_id
                    d.text = D.fix_names(d.text, forbidden, cast)
                    cands.append(D.blend(d))
                where[(p.cluster.cluster_id, c.asset.id)] = (p, c)
        for d in D.select(cands, ed.dialogue_max_features, 3, ed.dialogue_min_score):
            p, c = where[(d.chapter, d.asset_id)]
            dur = math.ceil(d.duration * 30 - 1e-9) / 30.0   # round up: never shave the last word
            dc = dataclasses.replace(c, bonuses={}, bonus=0.0, reasons=list(c.reasons), alts=[])
            dc.window, dc.min_dur, dc.base_dur, dc.max_dur, dc.speed = (d.start, d.duration), dur, dur, dur, 1.0
            dc.dialogue, dc.motion_kind = d, "normal"
            dc.reasons.append(f"dialogue: “{d.text}” ({', '.join(d.reasons) or 'complete thought'}; score {d.score:.2f})")
            dc.review = "clear speech" not in d.reasons
            if c in p.pool:
                p.pool.remove(c)
            p.dialogue.append(dc)
            self.notes["dialogue"].append((d.chapter, d.asset_id, round(d.start, 2), round(d.end, 2), round(d.score, 2), d.text))
        logger.info("dialogue: %d candidates, %d selected", len(cands), len(self.notes["dialogue"]))

    def _time_sentences(self, p: "ChapterPlan", ed, synthesizer, voice_sample_path) -> None:
        from src.director import sentences as SE
        p.sentences = SE.time_sentences(p.script, p.vo_sec, p.vo_wav, synthesizer, ed.sentence_gap_sec,
                                        voice_sample_path, p.cluster.cluster_id)

    def _prepare_sync(self, plans: List["ChapterPlan"], manifest: Optional[ProjectManifest], ed) -> None:
        """Tag every candidate, measure each against the chapter's narration units, and reserve the best match of each
        sentence so the cold open, the reprise and the moment cut cannot take it."""
        from src.curate import tags as T
        from src.director import sync as Sy
        from src.director import syncplan as SP

        sem = Sy.semantic()
        cast = list(manifest.cast) if manifest else []
        for p in plans:
            for c in p.pool + p.dialogue:
                c.tags = T.tags_for(c.asset, self.principals)
        everything = [c for p in plans for c in p.pool]
        step = max(1, len(everything) // 140)
        sample = [c.tags for c in everything[::step]]
        self.sem, self.cast = sem, cast
        self.idf: Dict[str, float] = {}
        unit_terms: Dict[str, list] = {}
        for p in plans:
            units = SP.make_units(p.sentences, 0.0)
            unit_terms[p.cluster.cluster_id] = [(u, Sy.terms_of(u.text, cast)) for u in units]
            for u, terms in unit_terms[p.cluster.cluster_id]:
                for k, v in Sy.idf_for([t for t in terms if t.stem not in self.idf], sample, sem).items():
                    self.idf[k] = v
        for p in plans:
            best_for_unit: List[Tuple[float, Cand]] = []
            for u, terms in unit_terms[p.cluster.cluster_id]:
                mts = [(Sy.match_unit(terms, c.tags, sem, self.idf), c) for c in p.pool]
                scored = sorted(((mt.score, c) for mt, c in mts), key=lambda x: -x[0])
                for sc, c in scored:
                    c.sync_best = max(c.sync_best, sc)
                scored = sorted(((mt.key, c) for mt, c in mts if mt.score >= max(ed.sync_review_below, 0.6)), key=lambda x: -x[0])
                for sc, c in scored[:3]:   # the best few for each sentence are not given to the cold open or the reprise
                    c.reserved = True
                    c.unit_top = True
        logger.info("sync: %d candidates tagged, %d reserved as sentence anchors", len(everything),
                    sum(1 for c in everything if c.reserved))

    def _earned_target(self, plans, sb, target: float, cold_spec, reprise_spec, ed) -> float:
        """V7: the runtime the material earns, inside the manifest's range. Narration, breathing, dialogue and the
        deliberate extras (slow motion, time lapse, reaction pairs, long holds) set a floor; the manifest target is
        the ceiling of what is padded."""
        pol = self.policy
        n = len(plans)
        fixed = (cold_spec.duration_sec if cold_spec else 0.0) + (reprise_spec.duration_sec if reprise_spec else 0.0)
        if sb.opening_card:
            fixed += sb.opening_card_sec - pol.title_dip_sec
        if sb.end_card:
            fixed += sb.end_card_sec - pol.end_dip_sec
        fixed += n * (MAP_SEC - pol.map_dip_sec)
        floor = fixed + sum(p.min_budget for p in plans)
        extras = 0.0
        for p in plans:
            extras += sum(3.0 for c in p.pool if c.motion_kind != "normal")
            extras += sum(2.5 for c in p.pool if c.pair and c.pair_role == "scene") * 2
            extras += sum(1.5 for c in p.pool if c.hold >= 0.6 and c.kind == "video")
        earned = floor + extras * 0.8
        lo, hi = ed.runtime_range
        out = float(min(max(max(target, earned), lo), hi))
        logger.info("runtime: manifest target %.0fs, floor %.0fs, earned %.0fs -> %.0fs", target, floor, earned, out)
        return out

    def _drop_overlapping_dialogue(self, sb: NarrativeStoryboard) -> None:
        """Narration never overlaps clip dialogue. A dialogue clip that the layout put over the voiceover (a tight or locked
        budget) is dropped from the chapter rather than failing the plan; the layout is recomputed."""
        apply_layout(sb, self.policy)
        changed = False
        for ch in sb.chapters:
            if not ch.voiceover:
                continue
            v0 = ch.voiceover.timeline_start_sec
            v1 = v0 + ch.voiceover.duration_sec
            keep = []
            for c in ch.clips:
                if c.dialogue_feature and not (c.timeline_start_sec + c.duration_sec <= v0 + 0.05 or c.timeline_start_sec >= v1 - 0.05):
                    logger.warning("dialogue %s dropped: it would overlap the narration of %s", c.asset_id, ch.chapter_id)
                    getattr(self, "notes", {}).setdefault("dialogue", []).append(("dropped", ch.chapter_id, c.asset_id))
                    changed = True
                    continue
                keep.append(c)
            ch.clips = keep
        if changed:
            apply_layout(sb, self.policy)

    @staticmethod
    def _repair_pairs(sb: NarrativeStoryboard) -> None:
        """A reaction pair must be two shots back to back. Move the shooter next to its scene when both are in the same
        chapter; otherwise the pair is dissolved (its shots keep their places and lose the pair flag)."""
        for ch in sb.chapters:
            clips = ch.clips
            for pid in {c.pair_id for c in clips if c.pair_id}:
                idx = [i for i, c in enumerate(clips) if c.pair_id == pid]
                if len(idx) == 2 and idx[1] != idx[0] + 1 and not clips[idx[0]].is_breathing and not clips[idx[1]].is_breathing:
                    clips.insert(idx[0] + 1, clips.pop(idx[1]))
                    idx = [i for i, c in enumerate(clips) if c.pair_id == pid]
                if len(idx) != 2 or idx[1] != idx[0] + 1:
                    for i in idx:
                        clips[i].pair_id = None
        for sec in (sb.cold_open, sb.reprise):
            for c in sec:
                c.pair_id = None

    def _place_must(self, sb: NarrativeStoryboard, plans) -> None:
        from src.director.layout import all_clips
        used = {c.asset_id for c in all_clips(sb)}
        for aid in sorted(set(self.human.must_ids()) | self.must_seen):
            if aid not in used:
                self.notes["must_unplaced"].append(aid)
                logger.warning("must-use asset %s could not be placed (not in any chapter pool, or dropped by curation)", aid)

    def _collect_notes(self, sb: NarrativeStoryboard, plans) -> None:
        for p in plans:
            for r in p.unit_results:
                if r.needs_review:
                    self.notes["review"].append((p.cluster.cluster_id, r.unit.text, round(r.confidence, 2), r.note or "weak match"))

    # ------------------------------------------------------------- camera balance
    def _tally(self, cands) -> None:
        for c in cands:
            if c is not None:
                self.cam_time[c.asset.camera_model] = self.cam_time.get(c.asset.camera_model, 0.0) + c.base_dur

    def _update_boosts(self, plans: List[ChapterPlan]) -> None:
        """V8: the secondary cameras together are held to a soft band of the planned screen time (15 to 35 %), judged on
        merit: a small pull in when under the band, a small push back when over, nothing inside it. No quota."""
        lo, hi = self.cam_band
        total = sum(self.cam_time.values())
        share = (sum(v for k, v in self.cam_time.items() if k != self.primary_cam) / total) if total > 0 else None
        for p in plans:
            for c in p.pool:
                secondary = len(self.cams) > 1 and c.asset.camera_model != self.primary_cam and c.asset.camera_model in self.cams
                c.cam_boost = 0.0
                if secondary and share is not None:
                    if share < lo:
                        c.cam_boost = min(0.3, CAM_GAIN * (lo - share))
                    elif share > hi:
                        c.cam_boost = -min(0.3, CAM_OVER_GAIN * (share - hi))

    # --------------------------------------------------------------- montage sections
    def _section(self, plans: List[ChapterPlan], spec: SectionSpec, exclude: set, kind: str) -> List[Cand]:
        """Pick the shots of a montage section from every chapter's pool, remove them from the pools."""
        counts: Dict[str, int] = {}
        donors = {p.cluster.cluster_id: p for p in plans}
        everyone = [c for p in plans for c in p.pool
                    if id(c) not in exclude and c.faces >= spec.min_faces and c.pface >= spec.min_principals
                    and not c.blurry and c.luma >= 60.0 and not c.pair and not c.reserved and not c.must]
        for c in everyone:
            c.preferred = c.preferred or any(fnmatch.fnmatch(c.asset.id, g) for g in spec.prefer)
        # V7: the sections cut to the music's energy: the cold open (and a high-energy reprise) as fast bursts
        from src.director import pacing as PA
        key = "cold_open" if kind == "cold_open" else "reprise"
        fast = self.ed.pacing and PA.section_energy(self.palette, key) >= 6.5
        saved = {id(c): (c.min_dur, c.base_dur) for c in everyone}
        if fast:
            m = PA.mean_duration(PA.section_energy(self.palette, key))
            for c in everyone:
                if c.hold < 0.5:
                    c.min_dur = min(c.min_dur, BURST_MIN_SEC)
                    c.base_dur = min(c.base_dur, m)

        def eligible(c: Cand, chosen: List[Cand]) -> bool:
            if counts.get(c.chapter, 0) >= spec.max_per_chapter:
                return False
            if self.moment_sections.get(c.moment, 0) + sum(1 for x in chosen if x.moment == c.moment) >= MAX_PER_MOMENT_SECTIONS:
                return False
            return len(donors[c.chapter].pool) - counts.get(c.chapter, 0) > 16

        ranked = mmr_order(everyone, balance_cameras=True, rel_fn=lambda c: relevance(c) + HERO_W * hero(c), band=self.cam_band, primary_cam=self.primary_cam)
        picked: List[Cand] = []
        length = 0.0
        pinned = []
        for pid in spec.picks:
            hit = next((c for c in (x for p in plans for x in p.pool) if c.asset.id == pid and id(c) not in exclude), None)
            if hit is not None:
                pinned.append(hit)
                counts[hit.chapter] = counts.get(hit.chapter, 0) + 1
                length += hit.base_dur
        picked.extend(pinned)
        ranked = [c for c in ranked if c not in pinned]
        for c in ranked:
            if length >= spec.duration_sec:
                break
            if not eligible(c, picked):
                continue
            picked.append(c)
            counts[c.chapter] = counts.get(c.chapter, 0) + 1
            length += c.base_dur
            if length >= spec.duration_sec:
                break
        if sum(c.base_dur for c in picked) < 0.75 * spec.duration_sec and (spec.min_principals > 0 or spec.min_faces > 0):
            # the sentence anchors took the shots this section wanted: relax the people requirement a step rather than
            # end up with a stub (a one-shot reprise)
            for c in everyone:
                c.min_dur, c.base_dur = saved[id(c)]
            logger.info("%s: only %.1fs of %.1fs with min_principals=%d; relaxing", kind, sum(c.base_dur for c in picked),
                        spec.duration_sec, spec.min_principals)
            return self._section(plans, spec.model_copy(update={"min_principals": max(0, spec.min_principals - 1),
                                                                "min_faces": max(0, spec.min_faces - 1) if spec.min_principals == 0 else spec.min_faces}),
                                 exclude, kind)
        for c in picked:
            donors[c.chapter].pool.remove(c)
            self.moment_sections[c.moment] = self.moment_sections.get(c.moment, 0) + 1
        fit_durations(picked, spec.duration_sec)
        for c in everyone:       # shots that stay in their chapters keep their own ranges
            if c not in picked and id(c) in saved:
                c.min_dur, c.base_dur = saved[id(c)]
        picked.sort(key=lambda c: (c.t or datetime.min, c.asset.id))
        if kind == "cold_open":
            # open on the strongest moving shot, then follow the trip in time order
            lead = max((c for c in picked if c.kind == "video"), key=hero, default=None)
            if lead:
                picked.remove(lead)
                picked.insert(0, lead)
        separate_same_subject(picked)
        logger.info("%s: %d shots, %.1fs", kind, len(picked), sum(c.base_dur for c in picked))
        return picked

    # --------------------------------------------------------------- narration
    @staticmethod
    def _wav_seconds(path: str) -> float:
        import subprocess
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                           capture_output=True, text=True)
        try:
            return float(r.stdout.strip())
        except ValueError:
            return 0.0

    def _vo_duration(self, p: ChapterPlan, synthesizer, voice_sample_path) -> float:
        """Seconds of narration. With a synthesizer the chapter is synthesized (cached); without one the newest cached
        voiceover of the chapter gives the real length and the wav for sentence timing, else a word-count estimate."""
        if not p.script.strip():
            return 0.0
        if synthesizer is None:
            from src.core.config import CACHE_DIR
            hits = sorted((f for f in (Path(CACHE_DIR) / "voiceover").glob(f"vo_{p.cluster.cluster_id}_*.wav")
                           if re.fullmatch(r"[0-9a-f]{8}", f.stem[len(f"vo_{p.cluster.cluster_id}_"):])), key=lambda f: f.stat().st_mtime)
            if hits:
                p.vo_wav = str(hits[-1])
                d = self._wav_seconds(p.vo_wav)
                if d > 0:
                    return d
            return estimate_vo_seconds(p.script)
        seg = VoiceoverSegment(segment_id=f"vo_{p.cluster.cluster_id}", chapter_id=p.cluster.cluster_id,
                               timeline_start_sec=0.0, duration_sec=0.0, script_text=p.script)
        synthesizer.synthesize(seg, voice_sample_path=Path(voice_sample_path) if voice_sample_path else None)
        p.vo_wav = seg.audio_file_path
        return float(seg.duration_sec)

    # ------------------------------------------------------------------ borrow
    @staticmethod
    def _borrow(plans: List[ChapterPlan]) -> None:
        """A chapter whose own shots cannot fill its minimum borrows the nearest-in-time unused
        shots from the chronologically adjacent chapters."""
        for i, p in enumerate(plans):
            if p.capacity >= p.min_budget * 2.2:
                continue
            anchor = p.cluster.start_time or p.cluster.end_time
            neighbours = [plans[j] for j in (i - 1, i + 1) if 0 <= j < len(plans)]
            options = [(n, c) for n in neighbours for c in n.pool]
            if anchor:
                options.sort(key=lambda nc: abs(((nc[1].t or anchor) - anchor).total_seconds()))
            for thr, factor in ((0.45, 2.2), (SYNC_EXTRA_MATCH, 2.2), (0.93, 1.25)):   # shots nobody's narration asks for, then weaker matches, then (only to make the chapter feasible) the rest
                for n, c in options:
                    if p.capacity >= p.min_budget * factor:
                        break
                    if len(n.pool) <= 16 or c not in n.pool or c.borrowed or c.reserved or c.pair or c.must or c.sync_best >= thr:
                        continue
                    n.pool.remove(c)
                    c.chapter, c.borrowed = p.cluster.cluster_id, True
                    p.pool.append(c)
                    logger.info("chapter %s borrowed %s from %s", p.cluster.cluster_id, c.asset.id, n.cluster.cluster_id)

    # ---------------------------------------------------------------- allocate
    def _allocate(self, plans, sb: NarrativeStoryboard, target: float, cold_spec, reprise_spec) -> None:
        n = len(plans)
        pol = self.policy
        cold = cold_spec.duration_sec if cold_spec else 0.0
        rep = reprise_spec.duration_sec if reprise_spec else 0.0
        fixed = cold + rep
        if sb.opening_card:
            fixed += sb.opening_card_sec - (pol.title_dip_sec if n else 0.0)
        if rep and n:
            fixed -= pol.reprise_dissolve_sec
        if sb.end_card:
            fixed += sb.end_card_sec - pol.end_dip_sec
        fixed += n * (MAP_SEC - pol.map_dip_sec)
        shots_total = target - fixed
        w = [math.sqrt(len(p.pool)) for p in plans]
        lo = [p.min_budget for p in plans]
        hi = [max(p.capacity, p.min_budget) for p in plans]

        def total(lam: float) -> float:
            return sum(min(max(lam * wi, l), h) for wi, l, h in zip(w, lo, hi))

        a, b = 0.0, 1000.0
        for _ in range(60):
            m = (a + b) / 2
            if total(m) < shots_total:
                a = m
            else:
                b = m
        lam = (a + b) / 2
        for p, wi, l, h in zip(plans, w, lo, hi):
            p.budget = min(max(lam * wi, l), h)
        got = sum(p.budget for p in plans)
        if abs(got - shots_total) > 1.0:
            logger.warning("allocation %.1fs differs from required %.1fs (capacity or narration limits)", got, shots_total)

    # -------------------------------------------------------------- fill chapter
    def _fill_chapter(self, p: ChapterPlan) -> None:
        """Choose, time and order a chapter's shots: breathing shot, dialogue, the montage under the narration (matched to
        its sentences when the script is timed, else by merit), then the closing beat."""
        from src.director import pacing as PA
        from src.director import sync as Sy
        from src.director import syncplan as SP

        ed = self.ed
        calm = self.policy.calm_dissolve_sec
        pool = list(p.pool)

        # breathing panorama: the most panoramic still without people
        def scenic_ok(c: Cand, strict: bool) -> bool:
            if c.kind == "video" or c.faces or c.humans or c.indoor >= 0.3 or c.blurry or c.pair or c.must or c.reserved or c.extra:
                return False
            if c.luma < DIM_LUMA or c.lstd < BREATH_MIN_LSTD:
                return False
            return c.land >= (0.5 if strict else 0.3)

        panos = [c for c in pool if scenic_ok(c, True)] or [c for c in pool if scenic_ok(c, False)]
        breath = max(panos, key=lambda c: c.pano_score + c.land + min(c.sharp / 1500.0, 0.5)) if panos else max(
            (c for c in pool if c.kind != "video" and not (c.pair or c.must or c.extra)), key=lambda c: c.pano_score, default=None)
        if breath is None:
            breath = max((c for c in pool if not c.extra) or pool, key=lambda c: c.pano_score)
        pool.remove(breath)
        breath.breathing = True
        breath.min_dur, breath.base_dur, breath.max_dur = BREATH_RANGE
        if breath.kind == "video":
            breath.max_dur = min(breath.max_dur, breath.window[1] / breath.speed)
            breath.min_dur = min(breath.min_dur, breath.max_dur)
            breath.base_dur = min(breath.base_dur, breath.max_dur)

        # dialogue: with two or more, the earliest opens the chapter before the narration starts; the rest follow it
        dlg = sorted(p.dialogue, key=lambda c: (c.t or datetime.min, c.asset.id))
        opener = dlg[0] if len(dlg) >= 2 else None
        post = [c for c in dlg if c is not opener]
        O = opener.base_dur if opener else 0.0
        Dp = sum(c.base_dur for c in post)
        vo_end = (O + VO_DELAY_SEC + p.vo_sec) if p.vo_sec > 0 else O
        rest = p.budget - (breath.base_dur - calm)
        if p.vo_sec > 0:
            a_target = max(vo_end + BREATH_GAP_SEC + calm + Dp, rest * 0.62)
        else:
            a_target = max(O + Dp + 4.0, rest * 0.6)
        a_target = min(a_target, rest - 2 * (2.0 - calm) - 0.5)
        c_target = rest - a_target
        montage_end = a_target - Dp                 # where the dialogue after the narration begins
        closers: List[Cand] = []

        def take_closers(free: Sequence[Cand], room=None, take=None) -> List[Cand]:
            """The closing beat: people-forward shots that end the chapter on a human note (never a pair member or a
            sentence anchor)."""
            cand = [c for c in free if not (c.pair or c.must or c.reserved or c.extra) and (room is None or room(c))]
            faces = sorted((c for c in cand if c.faces > 0 and not c.blurry and c.luma >= 60),
                           key=lambda c: -(relevance(c) + 0.4 * min(c.pface, 2)))
            n_close = CLOSING_SHOTS if c_target > CLOSING_SHOTS * (2.2 - calm) else 2
            n_close = min(7, max(n_close, int(c_target // 2.8) + 1))   # a long closing beat needs more shots, not longer ones
            got = mmr_order(faces if len(faces) >= n_close else cand, limit=n_close, band=self.cam_band, primary_cam=self.primary_cam)
            got.sort(key=lambda c: (c.t or datetime.min, c.asset.id))
            for c in got:
                c.min_dur, c.max_dur = max(c.min_dur, 1.8), min(max(c.max_dur, 2.4), 3.4)
                if c.kind == "video":
                    c.max_dur = min(c.max_dur, c.window[1] / c.speed)
                    c.min_dur = min(c.min_dur, c.max_dur)
                c.base_dur = min(max(c.base_dur, 2.0), c.max_dur)
            for c in got:
                if take is not None:
                    take(c)
            closers.extend(got)
            return got

        def finish_closers() -> None:
            fit_durations(closers, c_target, overlap_each=calm)

        use_sync = bool(ed.sync and p.sentences and any(c.tags is not None for c in pool))
        energy = PA.section_energy(self.palette, p.cluster.cluster_id)
        mean_d = PA.mean_duration(energy) if ed.pacing else 2.6
        bpm = PA.section_bpm(self.palette, p.cluster.cluster_id) if ed.pacing else None
        for c in pool:     # a shot that earned a long hold (V7)
            c.hold = PA.earned_hold(c.kind, hero(c), c.long_score, c.motion_kind != "normal", c.human_star or c.star) if ed.pacing else 0.0

        if use_sync:
            units = SP.make_units(p.sentences, O + VO_DELAY_SEC)
            t_end_words = O + VO_DELAY_SEC + p.vo_sec + 0.3
            last_end = montage_end if (montage_end - t_end_words) < 1.6 else t_end_words
            segs = SP.segments(units, O, last_end)
            if montage_end - last_end >= 1.6:   # silent tail after the narration: context shots
                units.append(SP.Unit(len(units), -1, "", last_end, montage_end))
                segs.append((last_end, montage_end))
            for u, (a, b) in zip(units, segs):
                u.n = SP.shots_for(b - a, mean_d)
                u.terms = Sy.terms_of(u.text, self.cast) if u.text else []
            idf = self.idf
            tags_ok = {id(c): c.tags for c in pool if c.tags is not None}

            def match_fn(u: "SP.Unit", c: Cand) -> "Sy.Match":
                if not u.terms or c.tags is None:
                    return Sy.Match(0.0)
                return Sy.match_unit(u.terms, c.tags, self.sem, idf)

            def term_pos(u: "SP.Unit", word: str) -> float:
                i = u.text.lower().find(word.lower()) if word else -1
                return 0.5 if i < 0 else i / max(1, len(u.text))

            partner = getattr(self, "pair_partner", {})
            results = SP.assign(
                units, pool, match_fn, relevance, similarity, lambda c: c.t.timestamp() if c.t else None,
                ed.sync_min_confidence, ed.sync_review_below, must=[c for c in pool if c.must], term_pos_fn=term_pos,
                partner_fn=lambda c: (partner.get(id(c)) if partner.get(id(c)) in pool else None), between=take_closers,
                moment_fn=lambda c: c.moment, moment_cap=MAX_PER_MOMENT_CHAPTER, moment_taken=dict(self.moment_sections), exempt_match=SYNC_EXTRA_MATCH,
                must_unit_fn=lambda c: self._swap_unit(c, units, match_fn))
            finish_closers()
            p.unit_results = results
            self._score_coverage(p, results, pool)
            picked: List[Cand] = []
            drift = 0.0
            for r, (a, b) in zip(results, segs):
                items = [pk.cand for pk in r.picks]
                L = b - a + drift
                if not items:
                    drift = L
                    continue
                burst = len(items) >= 3 and energy >= 6.0
                los, his, ws = [], [], []
                for pk in r.picks:
                    c = pk.cand
                    hi = c.max_dur
                    if ed.pacing and c.hold >= 0.5:
                        hi = max(hi, min(ed.hold_max_sec, (c.long_window[1] / c.speed) if (c.kind == "video" and c.long_window) else 6.0))
                        hi = min(hi, c.window[1] / c.speed) if (c.kind == "video" and c.window and not c.long_window) else hi
                    lo = min(BURST_MIN_SEC if burst else c.min_dur, hi)
                    los.append(lo)
                    his.append(hi)
                    ws.append((1.25 if pk.role == "anchor" else 1.0) * (1.0 + 1.8 * c.hold))
                if sum(his) < L:    # fewer related shots than slots: hold the ones we have longer rather than pad with filler
                    for k, pk in enumerate(r.picks):
                        c = pk.cand
                        cap = min(ed.hold_max_sec, 5.0)
                        his[k] = max(his[k], min(cap, (c.window[1] / c.speed) if (c.kind == "video" and c.window) else cap))
                durs = PA.fit_weighted(los, his, ws, L)
                durs = PA.quantize(durs, los, his, bpm, min(L, sum(his)))
                for c, d in zip(items, durs):
                    c.base_dur, c.max_dur = d, max(c.max_dur, d)
                drift = L - sum(durs)
                picked.extend(items)
                for pk in r.picks:
                    pk.cand.sentence = r.unit.text or None
                    pk.cand.match = round(pk.match, 3) if r.unit.text else None
                    pk.cand.review = pk.cand.review or r.needs_review
                    pk.cand.alts = list(r.alternatives)
                    pk.cand.reasons.append(
                        (f"under “{r.unit.text}”: {pk.why}" if pk.role == "anchor" else f"under “{r.unit.text}”: {pk.why}")
                        if r.unit.text else pk.why)
            def moment_room() -> Dict[int, int]:
                cnt: Dict[int, int] = dict(self.moment_sections)
                for c in picked + closers + [breath]:
                    if not (c.pair or (c.match or 0.0) >= SYNC_EXTRA_MATCH):
                        cnt[c.moment] = cnt.get(c.moment, 0) + 1
                return cnt

            spare = [c for c in mmr_order([c for c in pool if c not in picked and c not in closers and not c.extra], band=self.cam_band, primary_cam=self.primary_cam)]
            target_len = montage_end - O
            for _ in range(30):
                got = sum(c.base_dur for c in picked)
                if got < target_len - 0.05 and spare:
                    cnt = moment_room()
                    ok = next((i for i, c in enumerate(spare) if c.pair or cnt.get(c.moment, 0) < MAX_PER_MOMENT_CHAPTER), None)
                    if ok is None:   # the chapter would end short of its narration: a third shot of a moment beats a broken timeline
                        ok = 0 if (sum(c.base_dur for c in picked) + 1.0 < target_len * 0.9 and spare) else None
                    if ok is None:
                        break
                    n = spare.pop(ok)
                    n.fallback = cnt.get(n.moment, 0) >= MAX_PER_MOMENT_CHAPTER
                    n.reasons.append("added to fill the chapter: footage ran short")
                    picked.append(n)
                    n.base_dur = min(max(n.base_dur, n.min_dur), n.max_dur)
                    continue
                if abs(got - target_len) > 0.05:
                    fit_durations(picked, target_len)
                break
            if sum(c.base_dur for c in picked) < target_len - 0.05:
                fit_durations(picked, target_len, stretch=1.35)
            if sum(c.base_dur for c in picked) < target_len - 0.05:   # still short: hold the stills longer rather than break the timeline
                fit_durations(picked, target_len, stretch=2.0)
        else:
            closers_taken = take_closers([c for c in pool if not c.extra])
            for c in closers_taken:
                pool.remove(c)
            finish_closers()
            target_len = montage_end - O
            picked = []
            length = 0.0
            for c in mmr_order(pool, band=self.cam_band, primary_cam=self.primary_cam):
                if length + c.base_dur > target_len + 0.35 * c.base_dur and picked:
                    continue
                picked.append(c)
                length += c.base_dur
                if length >= target_len:
                    break
            picked = self._balance_video(picked, pool)
            spare = [c for c in mmr_order(pool, band=self.cam_band, primary_cam=self.primary_cam) if c not in picked]
            for _ in range(30):
                fit_durations(picked, target_len)
                got = sum(c.base_dur for c in picked)
                if got < target_len - 0.05 and spare:
                    picked.append(spare.pop(0))
                elif got > target_len + 0.05 and len(picked) > 2:
                    droppable = [c for c in picked if not (c.preferred or c.pair or c.must)]
                    if not droppable:
                        break
                    picked.remove(min(droppable, key=relevance))
                else:
                    break
            if sum(c.base_dur for c in picked) < target_len - 0.05:   # footage ran out: hold stills a little longer
                fit_durations(picked, target_len, stretch=1.35)
            for c in pool:       # human must-use shots are placed whatever the ranking says
                if c.must and c not in picked:
                    picked.append(c)
            picked.sort(key=lambda c: (c.t or datetime.min, c.asset.id))
            if picked and picked[0].luma < DIM_LUMA:     # a chapter never opens on a dim or night shot
                j = next((i for i, c in enumerate(picked) if c.luma >= DIM_LUMA), None)
                if j:
                    picked.insert(0, picked.pop(j))
            separate_same_subject(picked)
            self._keep_pairs_together(picked)
        # the human's shot order, where feasible (V9)
        if not self.human.empty and self.human.shot_order() and self.human.order_applies(self.lineage):
            order = self.human.apply_order([c.asset.id for c in picked])
            byid = {c.asset.id: c for c in picked}
            picked = [byid[i] for i in order]
        for c in picked:   # frame-accurate lengths
            c.base_dur = _frames(c.base_dur)
        a_all = ([opener] if opener else []) + picked + post
        p.a_clips, p.breath, p.c_clips = a_all, breath, closers

    @staticmethod
    def _keep_pairs_together(order: List[Cand]) -> None:
        """Reaction pairs back to back, the scene first and then the person shooting it."""
        i = 0
        while i < len(order):
            c = order[i]
            if c.pair and c.pair_role == "scene":
                j = next((k for k, o in enumerate(order) if o.pair == c.pair and o is not c), None)
                if j is not None and j != i + 1:
                    o = order.pop(j)
                    order.insert(order.index(c) + 1, o)
            i += 1

    @staticmethod
    def _balance_video(picked: List[Cand], pool: List[Cand], floor: float = 0.72) -> List[Cand]:
        """Keep at least ``floor`` of the montage time on moving footage by swapping weak stills for unused clips."""
        def share(cs):
            t = sum(c.base_dur for c in cs) or 1.0
            return sum(c.base_dur for c in cs if c.kind == "video") / t

        spare = sorted((c for c in pool if c.kind == "video" and c not in picked), key=lambda c: -relevance(c))
        while spare and share(picked) < floor:
            stills = [c for c in picked if c.kind != "video" and not c.preferred]
            if not stills:
                break
            picked.remove(min(stills, key=relevance))
            picked.append(spare.pop(0))
        return picked

    # --------------------------------------------------------------- chapters
    def _chapter(self, idx: int, p: ChapterPlan, plans: List[ChapterPlan], manifest: Optional[ProjectManifest]) -> Chapter:
        cl = p.cluster
        mc = None
        if manifest:
            try:
                mc = manifest.chapter(cl.cluster_id)
            except KeyError:
                mc = None
        base_name = cl.name.split("(")[0].split("&")[0].strip()
        place = (mc.card.title if mc and mc.card.title else base_name)
        pin = (mc.map.pin_label if mc and mc.map.pin_label else base_name)
        if mc and not isinstance(mc.map.origin, str):
            f_lat, f_lon = mc.map.origin.lat, mc.map.origin.lon
        elif idx > 1:
            f_lat, f_lon = plans[idx - 2].cluster.lat, plans[idx - 2].cluster.lon
        else:
            f_lat, f_lon = cl.lat, cl.lon
        # E11 and E12: the map carries the chapter card, with route or day copy instead of "Transit to ..."
        from src.core.config import CACHE_DIR
        from src.director import mapcopy as MC
        flight = MC.is_flight(f_lat, f_lon, cl.lat, cl.lon)
        km = None if flight else MC.cached_road_km(Path(CACHE_DIR) / "maps", f_lat, f_lon, cl.lat, cl.lon)
        est = False
        if km is None:
            km, est = haversine_km(f_lat, f_lon, cl.lat, cl.lon) * (1.0 if flight else MC.ROAD_FACTOR), not flight
        prev = plans[idx - 2] if idx > 1 else None
        origin_name = None
        if prev is not None:
            pmc = None
            try:
                pmc = manifest.chapter(prev.cluster.cluster_id) if manifest else None
            except KeyError:
                pass
            origin_name = (pmc.card.title if pmc and pmc.card.title else prev.cluster.name.split("(")[0].split("&")[0].strip())
        starts = [q.cluster.start_time for q in plans if q.cluster.start_time]
        kicker, place, subtitle = MC.map_copy(
            idx, cl.card_kicker, place, flight, (manifest.map.subtitle_mode if manifest else "auto"), origin_name, km, est,
            cl.start_time, min(starts) if starts else None, (mc.map.kicker if mc else None),
            (mc.map.subtitle if mc else None), (manifest.map.hud_text if manifest else ""))
        if mc and mc.map.title:
            place = mc.map.title
        map_spec = MapSceneSpec(scene_id=f"map_to_{cl.cluster_id}", title=place,
                                from_lat=f_lat, from_lon=f_lon, to_lat=cl.lat, to_lon=cl.lon,
                                duration_sec=MAP_SEC, pin_label=pin, kicker=kicker, subtitle=subtitle)
        clips: List[TimelineClip] = []
        for i, c in enumerate(p.a_clips):
            clips.append(self._clip(c, i, "chapter", "cut"))
        self._link_sentences(p, clips)
        clips.append(self._clip(p.breath, len(clips), "chapter", "dissolve"))
        for c in p.c_clips:
            clips.append(self._clip(c, len(clips), "chapter", "dissolve"))
        self._vary_motion(clips, list(p.a_clips) + [p.breath] + list(p.c_clips))
        videos = sorted({c.asset.file_path for c in p.pool if c.kind == "video"})
        chap = Chapter(
            chapter_id=cl.cluster_id, cluster_id=cl.cluster_id, title=cl.name, location_name=cl.name,
            historical_summary=cl.script or None, map_scene=map_spec, clips=clips,
            card_kicker=cl.card_kicker, card_title=cl.card_title, card_subtitle=cl.card_subtitle,
            ambience_hint=cl.ambience_hint, ambience_sources=videos,
        )
        if p.script.strip():
            chap.voiceover = VoiceoverSegment(
                segment_id=f"vo_{cl.cluster_id}", chapter_id=cl.cluster_id, timeline_start_sec=0.0,
                duration_sec=p.vo_sec, script_text=p.script, audio_file_path=p.vo_wav, sentences=p.sentences)
        return chap

    @staticmethod
    def _vary_motion(clips: List[TimelineClip], cands: Sequence[Cand]) -> None:
        """No two consecutive stills move on the same axis (framing.vary_motion_axes); a still that carries a flagged
        deliberate pace keeps its move. Portrait stills never tilt."""
        from src.render import framing
        idx = [i for i, (cl, c) in enumerate(zip(clips, cands)) if c.kind != "video" and cl.motion_pace == "calm"]
        if not idx:
            return
        run: List[int] = []
        runs: List[List[int]] = []
        for i in range(len(clips)):  # consecutive clips only: a video between two stills breaks the run
            if i in idx:
                run.append(i)
            elif run:
                runs.append(run)
                run = []
        if run:
            runs.append(run)
        for r in runs:
            new = framing.vary_motion_axes([clips[i].motion_effect for i in r], portrait=[cands[i].aspect < 0.9 for i in r])
            for i, m in zip(r, new):
                clips[i].motion_effect = MotionEffect(m) if not isinstance(m, MotionEffect) else m

    def _swap_unit(self, c: Cand, units, match_fn) -> Optional[int]:
        """The unit a swapped-in shot goes under: the one its predecessor matched best."""
        x = self.swap_origin.get(c.asset.id)
        if x is None or x not in self.asset_map or not units:
            return None
        from src.curate import tags as T
        xc = Cand(self.asset_map[x], "detail", 3.0, 0, 0, 1.0, 0.0, 0.0, 0.0, None, None)
        xc.tags = T.tags_for(self.asset_map[x], self.principals)
        best = max(units, key=lambda u: match_fn(u, xc).key)
        return best.index if match_fn(best, xc).key > 0 else None

    def _score_coverage(self, p: "ChapterPlan", results, pool: Sequence[Cand]) -> None:
        """Calibrate each unit by coverage: the share (rarity weighted) of its showable concrete nouns that a shot under it shows.
        A unit is flagged when it has no anchor, or when nouns that exist in the footage are not on screen under it."""
        from src.director import sync as Sy

        pool_tags = [c.tags for c in pool if c.tags is not None]
        for r in results:
            if not r.unit.text or not r.unit.terms or not r.picks:
                continue
            shown = [pk.cand.tags for pk in r.picks if pk.cand.tags is not None]
            cov, missing, unshowable = Sy.term_coverage(r.unit.terms, shown, pool_tags, self.sem, self.idf)
            r.coverage, r.missing = cov, missing
            anchors = [pk for pk in r.picks if pk.role == "anchor"]
            concrete = any(t.kind in ("thing", "time") for t in r.unit.terms)
            if concrete and anchors and cov < self.ed.sync_min_coverage:
                r.needs_review = True
                r.note = "not on screen: " + ", ".join(missing[:5]) + " (the footage has them)"
            elif concrete and anchors and unshowable and cov >= self.ed.sync_min_coverage:
                r.note = r.note or ("no shot shows: " + ", ".join(unshowable[:4]))
            r.confidence = round(min(r.confidence, 0.35 + 0.65 * cov) if anchors else r.confidence, 3)

    @staticmethod
    def _link_sentences(p: "ChapterPlan", clips: List[TimelineClip]) -> None:
        """Record on each narrated sentence which shots sit under it, how well they match, and whether the human should look."""
        by_asset = {c.asset_id: c for c in clips}
        for r in p.unit_results:
            if r.unit.sentence < 0 or r.unit.sentence >= len(p.sentences):
                continue
            sp = p.sentences[r.unit.sentence]
            sp.clip_ids += [by_asset[pk.cand.asset.id].clip_id for pk in r.picks if pk.cand.asset.id in by_asset]
            if r.confidence > sp.confidence or sp.best_asset_id is None:
                anchors = [pk for pk in r.picks if pk.role == "anchor"]
                if anchors:
                    best = max(anchors, key=lambda pk: pk.match)
                    sp.best_asset_id, sp.confidence = best.cand.asset.id, round(best.match, 3)
                    sp.reason = best.why
            if r.note and (r.needs_review or not sp.reason):
                sp.reason = r.note
        for sp in p.sentences:   # a sentence is flagged when none of its concrete clauses found a shot
            flags = [r.needs_review for r in p.unit_results if r.unit.sentence == sp.index and r.unit.terms]
            sp.needs_review = bool(flags) and all(flags)

    @staticmethod
    def _describe(c: Cand) -> List[str]:
        out: List[str] = []
        if c.human_star:
            out.append(f"human rating {c.human_star:.0f} stars")
        else:
            out.append(f"{c.star:.1f} star rating")
        if c.kind != "video":
            out.append(f"in focus: {c.focus_rel:.2f} times its camera's median")
            if c.face_score > 0:
                out.append(f"face grade {c.face_score:.2f} (eyes, expression, size, framing)")
        if c.motion_kind != "normal":
            out.append("slow motion (120 fps source, retimed)" if c.motion_kind == "slow_motion" else "time lapse, kept on purpose")
        if c.must:
            out.append("human must-use")
        if c.hold >= 0.5:
            out.append("held longer: it earned the time")
        if c.cam_boost > 0.01:
            out.append("secondary camera, below its share band")
        elif c.cam_boost < -0.01:
            out.append("secondary camera, above its share band")
        if c.pinned:
            out.append("slice pinned by the human")
        return out

    @staticmethod
    def _clip(c: Cand, i: int, section: str, transition_in: str) -> TimelineClip:
        a = c.asset
        dur = c.base_dur
        speed = c.speed if c.kind == "video" else 1.0
        if c.kind == "video":
            w_start, w_len = c.window
            need = dur * speed
            if need > w_len + 1e-6 and c.long_window and c.long_window[1] >= need - 1e-6:
                w_start, w_len = c.long_window
            if need > w_len + 1e-6:      # extend the window around its centre inside the source
                start = max(0.0, min(w_start - (need - w_len) / 2.0, max(0.0, a.duration_sec - need)))
                w_start, w_len = start, need
            start = w_start + max(0.0, (w_len - need) / 2.0)
            if c.dialogue is not None or c.pinned:
                start = c.window[0]                      # dialogue and pinned slices are used exactly as given
            src_in, src_out = round(start, 3), round(start + need, 3)
            motion = MotionEffect.STATIC
        else:
            src_in, src_out = 0.0, dur
            if c.faces > 0:
                motion = MotionEffect.KEN_BURNS_ZOOM_IN
            elif c.aspect < 0.9 or c.kind == "pano":
                motion = MotionEffect.KEN_BURNS_PAN_RIGHT if i % 2 == 0 else MotionEffect.KEN_BURNS_PAN_LEFT
            else:
                motion = MotionEffect.KEN_BURNS_ZOOM_IN if i % 2 == 0 else MotionEffect.KEN_BURNS_ZOOM_OUT
        scores = {"star": round(c.star, 2), "relevance": round(relevance(c), 3)}
        if c.kind != "video":
            scores.update({"focus_rel": round(c.focus_rel, 3), "face_grade": round(c.face_score, 3)})
        if c.match is not None:
            scores["sync_match"] = c.match
        if c.hold:
            scores["hold"] = round(c.hold, 2)
        for k, v in c.bonuses.items():
            scores["bonus: " + k] = v
        decision = Decision(scores=scores, reasons=PlannerHelpers.dedupe(StoryPlanner._describe(c) + c.reasons)[:10],
                            alternatives=list(c.alts), matched_sentence=c.sentence, match_confidence=c.match, needs_review=c.review,
                            moment_exempt=bool(c.pair or c.must or c.dialogue is not None or c.fallback or (c.match or 0.0) >= SYNC_EXTRA_MATCH),
                            pinned=c.pinned)
        return TimelineClip(
            clip_id=f"clip_{a.id}", asset_id=a.id, source_path=a.file_path, media_type=a.media_type,
            source_in_sec=src_in, source_out_sec=src_out, duration_sec=dur, motion_effect=motion,
            duck_music=a.has_speech or c.dialogue is not None, caption=(a.rating_reasons[0] if a.rating_reasons else None),
            shot_kind=c.kind, is_breathing=c.breathing, transition_in=transition_in, section=section,
            camera_model=a.camera_model, speed=speed, speed_kind=(c.motion_kind if c.motion_kind != "normal" else None),
            dialogue_feature=c.dialogue is not None, dialogue_text=(c.dialogue.text if c.dialogue is not None else None),
            pair_id=c.pair, decision=decision,
        )

    # ---------------------------------------------------------------- residual
    def _fit_residual(self, sb: NarrativeStoryboard, target: float) -> None:
        """Absorb the last seconds into flexible montage shots so the runtime lands on the target."""
        apply_layout(sb, self.policy)
        for _ in range(8):
            diff = target - sb.actual_duration_sec
            if abs(diff) < 0.05:
                break
            flex = []
            for clip in list(sb.cold_open) + [c for ch in sb.chapters for c in ch.clips if not c.is_breathing] + list(sb.reprise):
                if clip.dialogue_feature or clip.decision.pinned:
                    continue      # a clip's own voice and a pinned slice keep their length
                lo, _, hi = DURATIONS.get(clip.shot_kind, (1.6, 2.2, 3.0))
                if clip.media_type == MediaType.VIDEO:
                    hi = min(hi, 3.2)
                room = (hi - clip.duration_sec) if diff > 0 else (clip.duration_sec - lo)
                if room > 0.05:
                    flex.append((clip, room))
            if not flex:
                break
            step = diff / len(flex)
            for clip, room in flex:
                d = _frames(clip.duration_sec + max(-room, min(room, step)))
                clip.source_out_sec = round(clip.source_in_sec + d * clip.speed, 3) if clip.media_type == MediaType.VIDEO else d
                clip.duration_sec = d
            apply_layout(sb, self.policy)
        logger.info("planned runtime %.2fs (target %.1fs)", sb.actual_duration_sec, target)

    # ----------------------------------------------------------------- checks
    @staticmethod
    def assert_clean(sb: NarrativeStoryboard, asset_map: Dict[str, MediaAsset], manifest: Optional[ProjectManifest] = None,
                     moments: Optional[Dict[str, int]] = None, human=None) -> None:
        """No excluded asset, no asset used twice, no two shots near-duplicates of each other."""
        from src.curate.dedupe import is_duplicate_pair
        from src.director.layout import all_clips

        ids = [c.asset_id for c in all_clips(sb)]
        if manifest is not None:
            bad = [i for i in ids if manifest.is_excluded(i)]
            assert not bad, f"excluded assets are in the cut: {bad}"
        assert len(ids) == len(set(ids)), "an asset is used twice"
        if moments:
            for ch in sb.chapters:
                cnt: Dict[int, int] = {}
                for c in ch.clips:
                    if c.decision.moment_exempt or c.pair_id or c.dialogue_feature:
                        continue   # E10: reaction pairs are an explicit exception; so are must-use shots and shots the narration asks for
                    m = moments.get(c.asset_id, -1)
                    cnt[m] = cnt.get(m, 0) + 1
                secs = {}
                for c in list(sb.cold_open) + list(sb.reprise):
                    secs[moments.get(c.asset_id, -1)] = secs.get(moments.get(c.asset_id, -1), 0) + 1
                over = [m for m, v in cnt.items() if m >= 0 and v + secs.get(m, 0) > MAX_PER_MOMENT_CHAPTER]
                assert not over, f"{ch.chapter_id}: a moment shows more than twice: " + str(
                    {m: [c.asset_id for c in ch.clips if moments.get(c.asset_id) == m] for m in over})
            sec: Dict[int, int] = {}
            for c in list(sb.cold_open) + list(sb.reprise):
                m = moments.get(c.asset_id, -1)
                sec[m] = sec.get(m, 0) + 1
            reused = {m: [c.asset_id for c in list(sb.cold_open) + list(sb.reprise) if moments.get(c.asset_id, -1) == m]
                      for m, v in sec.items() if m >= 0 and v > MAX_PER_MOMENT_SECTIONS}
            assert not reused, f"cold open and reprise reuse a moment: {reused}"
        if human is not None:
            bad = [i for i in ids if human.never(i)]
            assert not bad, f"never-use assets are in the cut: {bad}"
        for chap in sb.chapters:   # narration yields to clip dialogue: no overlap (V5)
            if chap.voiceover and any(c.dialogue_feature for c in chap.clips):
                v0 = chap.voiceover.timeline_start_sec
                v1 = v0 + chap.voiceover.duration_sec
                for c in chap.clips:
                    if c.dialogue_feature:
                        assert c.timeline_start_sec + c.duration_sec <= v0 + 0.05 or c.timeline_start_sec >= v1 - 0.05, \
                            f"{chap.chapter_id}: dialogue {c.asset_id} overlaps the narration"
        for pid in {c.pair_id for c in all_clips(sb) if c.pair_id}:   # reaction pairs stay back to back
            idx = [i for i, c in enumerate(list(all_clips(sb))) if c.pair_id == pid]
            assert len(idx) == 2 and idx[1] - idx[0] == 1, f"reaction pair {pid} is not back to back: {idx}"
        for cid, a, b in L_breathing(sb):
            chap = next(c for c in sb.chapters if c.chapter_id == cid)
            if chap.voiceover:
                end = chap.voiceover.timeline_start_sec + chap.voiceover.duration_sec
                assert end + 0.3 <= a, f"{cid}: narration ends {end:.2f}s, breathing window starts {a:.2f}s"
            assert b - a >= 4.0, f"{cid}: breathing window {b - a:.2f}s"
        shots = [asset_map[i] for i in ids]
        for i in range(len(shots)):
            for j in range(i + 1, len(shots)):
                if is_duplicate_pair(shots[i], shots[j]):
                    raise AssertionError(f"near-duplicate shots in the film: {shots[i].id} and {shots[j].id}")

    @staticmethod
    def _youtube_description(sb: NarrativeStoryboard) -> str:
        """The YouTube description for this plan; render_run rewrites it after beat snapping from the final layout."""
        from src.render.metadata import chapter_marks, youtube_description
        return youtube_description(sb.title, None, chapter_marks(sb))[0]


class PlannerHelpers:
    @staticmethod
    def dedupe(items: Sequence[str]) -> List[str]:
        seen, out = set(), []
        for x in items:
            if x and x not in seen:
                seen.add(x)
                out.append(x)
        return out
