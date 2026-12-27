"""The film as an editor's timeline: whole frames, one primary storyline, transitions centred on the cut, markers.

``director.layout`` and ``render.transitions`` lay the film out as segments that overlap where a transition joins them
(segment i+1 starts ``overlap`` frames before segment i ends). Editing programs do not lay clips out like that. Their
clips sit end to end on the storyline and a transition is centred on the cut, using the media that lies beyond each
clip's trimmed edge. This module converts one into the other without changing a single frame of the result:

    render:   |---------- A ----------|
                                |-------- B --------|            transition = overlap frames
    editor:   |------- A -------|--------- B --------|           cut c = start(B) + overlap // 2

A is shortened by the part of the overlap after the cut and B by the part before it. The media that was trimmed is
still the clip's own, so no extra handles are needed from the files. The total length is the render's total to the frame.

Nothing here reads or writes media. Probing the originals is done by :func:`probe_source`, which the caller can replace.
"""

from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from src.core.models import MediaType, NarrativeStoryboard, TimelineClip
from src.director import layout as L
from src.render import transitions as TR

logger = logging.getLogger(__name__)

FPS = TR.FPS
LOWER_THIRD_DELAY_SEC = 0.6   # render.assembler: a chapter lower third appears this long after the chapter's first shot starts
FINAL_FADE_SEC = 2.0          # render_run: the film fades to black over its last seconds
HLG = "arib-std-b67"


def frac(x: float, den: int = 1000) -> Fraction:
    """A time in seconds with millisecond precision as an exact fraction (the render reads source times to 3 decimals)."""
    return Fraction(round(x * den), den)


@dataclass
class Source:
    """One media file an item refers to, with what the editor's program needs to know about it."""
    path: str
    kind: str                       # video | still | card | map | audio
    exists: bool = True
    duration: Optional[Fraction] = None   # seconds; None for a still image
    start: Fraction = Fraction(0)         # media start time (timecode origin) in seconds
    width: Optional[int] = None     # as displayed (rotation applied)
    height: Optional[int] = None
    fps: Optional[Fraction] = None
    has_audio: bool = False
    audio_rate: Optional[int] = None
    audio_channels: Optional[int] = None
    rotation: int = 0               # display-matrix rotation as ffprobe reports it
    hlg: bool = False
    rotation_ignored: bool = False  # the render ignores this file's rotation tag (it contradicts the picture); an editor honours it
    notes: List[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return Path(self.path).name


Probe = Callable[[str, str], Source]


def _ff_fraction(text: str) -> Optional[Fraction]:
    try:
        f = Fraction(text)
        return f if f > 0 else None
    except (ValueError, ZeroDivisionError):
        return None


def probe_source(path: str, kind: str) -> Source:
    """Facts about one file from ffprobe (video, cards, maps, audio) or its image header (stills). Never raises."""
    p = Path(path)
    if not p.exists():
        return Source(path, kind, exists=False)
    if kind == "still":
        return _probe_still(p)
    src = Source(path, kind)
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "format=duration,start_time:stream=codec_type,width,height,r_frame_rate,avg_frame_rate,color_transfer,sample_rate,channels"
             ":stream_side_data=rotation:stream_tags=rotate", "-of", "json", str(p)],
            capture_output=True, text=True, check=True, timeout=60).stdout
        info = json.loads(out)
    except Exception as e:  # noqa: BLE001
        src.notes.append(f"could not read {p.name} with ffprobe: {e}")
        return src
    fmt = info.get("format", {})
    if fmt.get("duration"):
        src.duration = frac(float(fmt["duration"]))
    if fmt.get("start_time"):
        src.start = frac(float(fmt["start_time"]))
    for st in info.get("streams", []):
        if st.get("codec_type") == "video" and src.width is None:
            w, h = int(st.get("width", 0)), int(st.get("height", 0))
            rot = 0
            for sd in st.get("side_data_list", []) or []:
                if "rotation" in sd:
                    rot = int(round(float(sd["rotation"])))
            if not rot:
                rot = int(st.get("tags", {}).get("rotate", 0) or 0)
            src.rotation = rot
            src.width, src.height = (h, w) if abs(rot) % 180 == 90 else (w, h)
            src.fps = _ff_fraction(st.get("r_frame_rate", "")) or _ff_fraction(st.get("avg_frame_rate", ""))
            src.hlg = st.get("color_transfer") == HLG
        elif st.get("codec_type") == "audio" and not src.has_audio:
            src.has_audio = True
            src.audio_rate = int(st["sample_rate"]) if st.get("sample_rate") else None
            src.audio_channels = int(st["channels"]) if st.get("channels") else None
    return src


def _probe_still(p: Path) -> Source:
    src = Source(str(p), "still")
    if p.suffix.lower() in {".dng"}:   # the image header of a RAW file describes a thumbnail, not the picture
        return src
    try:
        from PIL import Image
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
        except Exception:  # noqa: BLE001
            pass
        with Image.open(p) as im:
            w, h = im.size
            orient = im.getexif().get(0x0112, 1)
        src.width, src.height = (h, w) if orient in (5, 6, 7, 8) else (w, h)
    except Exception as e:  # noqa: BLE001
        src.notes.append(f"could not read the image size of {p.name}: {e}")
    return src


@dataclass
class Item:
    """One element of the primary storyline."""
    index: int
    seg_key: str                    # "clip:<id>" | "title" | "map:<chapter>" | "end"
    kind: str                       # shot | title | map | end
    name: str
    source: Optional[Source]        # None: a gap stands in for a card or map that is not in the cache
    start_f: int                    # where the render starts it (frames)
    dur_f: int                      # how long the render shows it
    lead_f: int                     # frames the previous transition's centre takes off the head
    tail_f: int                     # frames the next transition's centre takes off the tail
    chapter: Optional[str] = None
    clip: Optional[TimelineClip] = None
    gap_reason: Optional[str] = None
    kb: Optional[dict] = None       # Ken Burns of a still: start and end rect as fractions of the picture, plus the move
    notes: List[str] = field(default_factory=list)

    @property
    def spine_start_f(self) -> int:
        return self.start_f + self.lead_f

    @property
    def spine_dur_f(self) -> int:
        return self.dur_f - self.lead_f - self.tail_f

    @property
    def spine_end_f(self) -> int:
        return self.spine_start_f + self.spine_dur_f

    @property
    def is_gap(self) -> bool:
        return self.source is None

    @property
    def still(self) -> bool:
        return self.source is not None and self.source.kind == "still"

    @property
    def speed(self) -> Fraction:
        if self.clip is None or self.clip.media_type != MediaType.VIDEO:
            return Fraction(1)
        return Fraction(self.clip.speed).limit_denominator(1000)

    @property
    def retimed(self) -> bool:
        return self.speed != 1

    @property
    def source_in(self) -> Fraction:
        """Source time (seconds from the file's start) of the first frame of the storyline part: the shot's in point plus the
        head the transition centre took off, scaled by the speed. For a card or map it is the head taken off its file."""
        head = Fraction(self.lead_f, FPS)
        if self.clip is not None and self.source is not None and self.source.kind == "video":
            return frac(self.clip.source_in_sec) + head * self.speed
        return head

    @property
    def source_span(self) -> Fraction:
        """Seconds of source the storyline part uses (its duration times the speed)."""
        return Fraction(self.spine_dur_f, FPS) * self.speed


@dataclass
class Join:
    """The join between ``items[after]`` and ``items[after + 1]``."""
    after: int
    kind: str                       # cut | dissolve | dip_black
    overlap_f: int
    start_f: int                    # first frame of the overlap
    cut_f: int                      # the cut the editor's transition is centred on

    @property
    def in_f(self) -> int:
        """Frames of the transition before the cut."""
        return self.cut_f - self.start_f

    @property
    def out_f(self) -> int:
        return self.overlap_f - self.in_f


@dataclass
class Marker:
    frame: int
    name: str
    note: str = ""
    kind: str = "note"              # chapter | note
    duration_f: int = 1


@dataclass
class StemRef:
    name: str
    path: str
    description: str = ""
    enabled: bool = True
    role: str = ""


@dataclass
class Timeline:
    name: str
    fps: int
    width: int
    height: int
    total_f: int
    items: List[Item]
    joins: List[Join]
    markers: List[Marker] = field(default_factory=list)
    stems: List[StemRef] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def item_at(self, frame: int) -> Item:
        """The storyline item showing ``frame`` (the nearest one when the frame falls in a transition's trimmed edge)."""
        for it in self.items:
            if it.spine_start_f <= frame < it.spine_end_f:
                return it
        return self.items[0] if frame < 0 else self.items[-1]

    @property
    def total_sec(self) -> Fraction:
        return Fraction(self.total_f, self.fps)


# --------------------------------------------------------------------------------------------
# building
# --------------------------------------------------------------------------------------------

def kb_rects(clip: TimelineClip, path: str, width: int, height: int) -> Optional[dict]:
    """The Ken Burns rectangles of a still as the renderer solves them, as fractions of the upright picture.

    Uses the cached focal analysis only (never runs Vision). None when the picture has not been analysed or the clip has no move."""
    if clip.motion_effect.value == "static":
        return None
    try:
        from src.render import framing
        if not framing.is_cached(path):
            return None
        focal = framing.analyze(path)
        if focal.aspect <= 0:
            return None
        ih = 1000.0
        iw = focal.aspect * ih
        s, e = framing.solve_ken_burns(iw, ih, width, height, clip.motion_effect, focal, clip.duration_sec, pace=clip.motion_pace)
    except Exception as ex:  # noqa: BLE001
        logger.debug("no Ken Burns rectangles for %s: %s", path, ex)
        return None

    def norm(r):
        return [round(r.x / iw, 5), round(r.y / ih, 5), round(r.w / iw, 5), round(r.h / ih, 5)]
    return {"effect": clip.motion_effect.value, "pace": clip.motion_pace, "aspect": round(focal.aspect, 5),
            "start": norm(s), "end": norm(e)}


def build_timeline(
    sb: NarrativeStoryboard,
    *,
    probe: Probe = probe_source,
    card_path: Optional[Callable[[str, dict, float], Optional[Path]]] = None,
    map_path: Optional[Callable[[object], Optional[Path]]] = None,
    kb: Callable[[TimelineClip, str, int, int], Optional[dict]] = kb_rects,
    rotation_check: Optional[Callable[[Source], bool]] = None,
    policy: L.LayoutPolicy = L.DEFAULT_POLICY,
) -> Timeline:
    """Convert the storyboard's layout to a storyline.

    ``card_path(kind, card, seconds)`` and ``map_path(map_scene)`` return where the rendered title, end card and map clips live
    in the cache (None, or a file that does not exist, leaves a gap with a marker). ``probe(path, kind)`` describes a file.
    ``rotation_check(source)`` says whether the render ignores a rotated video's tag (``render.orientation``)."""
    segs, trans = L.build(sb, policy)
    starts_f, total_f = TR.layout_frames(segs, trans)
    clips = {f"clip:{c.clip_id}": c for c in L.all_clips(sb)}
    chapters = {c.chapter_id: c for c in sb.chapters}
    n = len(segs)
    overlaps = [t.frames for t in trans]
    half = [o // 2 for o in overlaps]
    warnings: List[str] = []
    probed: Dict[Tuple[str, str], Source] = {}

    def src_of(path: str, kind: str) -> Source:
        key = (path, kind)
        if key not in probed:
            probed[key] = probe(path, kind)
            s = probed[key]
            if kind == "video" and s.exists and s.rotation and rotation_check is not None:
                s.rotation_ignored = bool(rotation_check(s))
        return probed[key]

    items: List[Item] = []
    for i, seg in enumerate(segs):
        lead = half[i - 1] if i > 0 else 0
        tail = (overlaps[i] - half[i]) if i < n - 1 else 0
        key = seg.path
        item = Item(index=i, seg_key=key, kind="shot", name=key, source=None, start_f=starts_f[i], dur_f=seg.frames,
                    lead_f=lead, tail_f=tail, chapter=seg.chapter)
        if key in clips:
            clip = clips[key]
            item.clip = clip
            item.name = Path(clip.source_path).name
            kind = "video" if clip.media_type == MediaType.VIDEO else "still"
            item.source = src_of(clip.source_path, kind)
            if kind == "still":
                item.kb = kb(clip, clip.source_path, sb.width, sb.height)
        else:
            card_file: Optional[Path] = None
            if key == "title":
                item.kind, item.name = "title", "Title card"
                card_file = card_path("title", sb.opening_card, seg.duration_sec) if card_path and sb.opening_card else None
            elif key == "end":
                item.kind, item.name = "end", "End card"
                card_file = card_path("end", sb.end_card, seg.duration_sec) if card_path and sb.end_card else None
            elif key.startswith("map:"):
                chap = chapters[key[4:]]
                item.kind, item.name = "map", f"Map: {chap.card_title or chap.title}"
                card_file = map_path(chap.map_scene) if map_path else None
            if card_file is not None and Path(card_file).exists():
                item.source = src_of(str(card_file), "map" if item.kind == "map" else "card")
            else:
                where = f" ({Path(card_file).name})" if card_file is not None else ""
                item.gap_reason = f"its rendered clip is not in the cache{where}; `movie-maker render` creates it"
                warnings.append(f"{item.name}: {item.gap_reason}; a gap stands in for it")
        if item.spine_dur_f < 1:
            raise ValueError(f"{item.name} is too short to carry its transitions ({seg.frames} frames)")
        items.append(item)

    joins: List[Join] = []
    for i, t in enumerate(trans):
        start = starts_f[i + 1]
        joins.append(Join(i, t.type, overlaps[i], start, start + half[i]))

    tl = Timeline(name=sb.title, fps=FPS, width=sb.width, height=sb.height, total_f=total_f, items=items, joins=joins, warnings=warnings)
    _check_sources(tl)
    tl.markers = _markers(sb, tl, policy)
    return tl


def _check_sources(tl: Timeline) -> None:
    """Warnings for what the editor would trip over: missing originals and source ranges past the end of a file."""
    seen = set()
    for it in tl.items:
        s = it.source
        if s is None:
            continue
        if not s.exists:
            if s.path not in seen:
                tl.warnings.append(f"original not found: {s.path}")
                seen.add(s.path)
            continue
        for note in s.notes:
            tl.warnings.append(note)
        if it.clip is not None and s.kind == "video" and s.duration is not None:
            end = it.source_in + it.source_span
            if end > s.duration + s.start + Fraction(1, 10):
                tl.warnings.append(f"{it.name}: the shot runs to {float(end):.2f}s but the file is {float(s.duration):.2f}s long")


def _frame(sec: float) -> int:
    return int(round(sec * FPS))


def _markers(sb: NarrativeStoryboard, tl: Timeline, policy: L.LayoutPolicy) -> List[Marker]:
    m: List[Marker] = []
    first_clip_start = {}
    for it in tl.items:
        if it.clip is not None and it.chapter and it.chapter not in first_clip_start:
            first_clip_start[it.chapter] = it
    spans = {cid: a for cid, a, _ in L.chapter_spans(sb, policy)}
    for chap in sb.chapters:
        if not chap.clips:
            continue
        title = chap.card_title or chap.title
        label = f"{chap.card_kicker} · {title}" if chap.card_kicker else title
        m.append(Marker(_frame(spans[chap.chapter_id]), label, chap.card_subtitle or "", "chapter"))
        if chap.card_title and chap.map_scene is None:   # the lower third that the render overlays on the chapter's first shot
            first = first_clip_start[chap.chapter_id]
            m.append(Marker(first.start_f + _frame(LOWER_THIRD_DELAY_SEC), f"Lower third: {title}",
                            " / ".join(x for x in (chap.card_kicker, chap.card_title, chap.card_subtitle) if x)))
    if tl.items and sb.cold_open:
        m.append(Marker(0, "Cold open", "montage before the title card"))
    if sb.reprise:
        first = next(it for it in tl.items if it.clip is not None and it.clip.section == "reprise")
        m.append(Marker(first.start_f, "Reprise", "closing montage"))
    for it in tl.items:
        if it.kind in ("title", "end"):
            m.append(Marker(it.start_f, it.name, "" if not it.is_gap else f"missing from the cache: {it.gap_reason}"))
        if it.is_gap and it.kind == "map":
            m.append(Marker(it.start_f, f"{it.name} (missing)", it.gap_reason or ""))
        if it.clip is not None and it.clip.dialogue_feature:
            m.append(Marker(it.spine_start_f, "Dialogue", it.clip.dialogue_text or "the clip's own voice is featured"))
    for j in tl.joins:
        if j.kind == "dip_black":
            m.append(Marker(j.cut_f, f"Dip to black ({j.overlap_f / FPS:g} s)",
                            "The render dips through black here. The file has a cross dissolve; replace it with a dip to color."))
    fade_f = _frame(FINAL_FADE_SEC)
    if tl.total_f > fade_f:
        m.append(Marker(tl.total_f - fade_f, f"Fade to black ({FINAL_FADE_SEC:g} s)", "The render fades the whole film to black over its last seconds."))
    m.sort(key=lambda x: (x.frame, x.kind != "chapter"))
    return m


def item_note(it: Item) -> str:
    """Plain text for the clip's note field: what the render did that the file cannot carry."""
    bits: List[str] = []
    c = it.clip
    if c is not None:
        if it.still and it.kb:
            r = it.kb
            bits.append(f"Ken Burns {r['effect'].replace('ken_burns_', '').replace('_', ' ')}, {r['pace']} pace. "
                        f"Start rect x,y,w,h = {r['start']}, end rect = {r['end']} (fractions of the picture, top left origin).")
        elif it.still and c.motion_effect.value != "static":
            bits.append(f"Ken Burns {c.motion_effect.value.replace('ken_burns_', '').replace('_', ' ')}, {c.motion_pace} pace (picture not analysed, no rectangles).")
        if it.retimed:
            kind = {"slow_motion": "slow motion", "time_lapse": "time lapse"}.get(c.speed_kind or "", "retimed")
            bits.append(f"{kind} at {float(it.speed) * 100:g}% ({float(it.speed):g}x).")
        if c.dialogue_feature:
            bits.append("Featured clip dialogue" + (f": {c.dialogue_text}" if c.dialogue_text else "."))
        if c.is_breathing:
            bits.append("Breathing shot: narration-free, the music lifts here.")
        s = it.source
        if s is not None and s.kind == "video":
            if s.rotation_ignored:
                bits.append(f"The camera's {s.rotation} degree rotation tag is ignored by the render (the picture is upright as coded); "
                            "an editing program honours the tag, so rotate this clip back.")
            if s.width and s.height and abs(s.width / s.height - 16 / 9) >= 0.02:
                bits.append("Not 16:9: the render fits it inside the frame over a blurred copy of itself; the file shows it fitted on black.")
    if it.is_gap:
        bits.append(f"Not in the cache: {it.gap_reason}")
    return " ".join(bits)
