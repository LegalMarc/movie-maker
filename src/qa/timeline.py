"""Where everything sits on the final timeline, read from the storyboard.

One place turns a storyboard into shots, cards, maps, transitions, narration sentences and dialogue clips with absolute
times, using the same ``director.layout`` the assembler and the mixer use, so the QA checks the master against the
plan and never against its own idea of the timing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from src.core.models import NarrativeStoryboard
from src.director import layout as L
from src.director.sections import film_sections


@dataclass
class Shot:
    clip_id: str
    asset_id: str
    source_path: str
    media_type: str                  # "video" | "photo"
    section: str                     # "cold_open" | "chapter" | "reprise"
    chapter_id: Optional[str]
    start: float                     # first frame on the timeline
    end: float                       # start + duration (the next shot may already be dissolving in)
    mid: float                       # middle of the stretch where this shot is on screen alone
    source_in: float
    source_out: float
    speed: float
    motion: str                      # motion_effect value
    dialogue_feature: bool
    is_breathing: bool
    index: int                       # position among all shots

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def is_still(self) -> bool:
        return self.media_type != "video"


@dataclass
class Span:
    kind: str                        # "title" | "end" | "map" | "dip"
    start: float
    end: float
    label: str = ""


@dataclass
class Cut:
    """A hard cut between two shots (no dissolve or dip): the time on the timeline and the shot indices each side."""
    t: float
    before: int
    after: int


@dataclass
class Narration:
    chapter_id: str
    index: int                       # sentence number
    start: float
    end: float
    text: str = ""


@dataclass
class Timeline:
    total: float
    shots: List[Shot]
    spans: List[Span]                # cards, maps and the dips through black
    sections: List[Dict]             # film_sections(): id, kind, start_sec, duration_sec ...
    narration: List[Narration]
    dialogue: List[Tuple[float, float, str]]   # (start, end, clip_id) of clips whose own voice is featured
    chapters: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    cuts: List[Cut] = field(default_factory=list)

    def spans_of(self, *kinds: str) -> List[Span]:
        return [s for s in self.spans if s.kind in kinds]

    def shot_at(self, t: float) -> Optional[Shot]:
        for s in self.shots:
            if s.start <= t < s.end:
                return s
        return None


def _enum_value(x) -> str:
    return x.value if hasattr(x, "value") else str(x)


def build_timeline(sb: NarrativeStoryboard, policy: L.LayoutPolicy = L.DEFAULT_POLICY) -> Timeline:
    segs, trans, starts, total = L.layout(sb, policy)
    st = {s.path: t for s, t in zip(segs, starts)}
    # trans[i] joins segs[i] to segs[i + 1]; the overlap is the time the two pictures share
    ov_in = {segs[i + 1].path: (trans[i].duration_sec if trans[i].type != "cut" else 0.0) for i in range(len(trans))}
    ov_out = {segs[i].path: (trans[i].duration_sec if trans[i].type != "cut" else 0.0) for i in range(len(trans))}
    chap_of = {c.clip_id: ch.chapter_id for ch in sb.chapters for c in ch.clips}

    shots: List[Shot] = []
    for i, c in enumerate(L.all_clips(sb)):
        key = f"clip:{c.clip_id}"
        a = st[key]
        b = a + c.duration_sec
        lo, hi = a + ov_in.get(key, 0.0), b - ov_out.get(key, 0.0)
        mid = (lo + hi) / 2 if hi > lo else (a + b) / 2
        shots.append(Shot(c.clip_id, c.asset_id, c.source_path, _enum_value(c.media_type), c.section, chap_of.get(c.clip_id),
                          a, b, mid, c.source_in_sec, c.source_out_sec, c.speed, _enum_value(c.motion_effect),
                          bool(c.dialogue_feature), bool(c.is_breathing), i))

    spans: List[Span] = []
    for seg, t0 in zip(segs, starts):
        if seg.path in ("title", "end"):
            spans.append(Span(seg.path, t0, t0 + seg.duration_sec, seg.path))
        elif seg.path.startswith("map:"):
            spans.append(Span("map", t0, t0 + seg.duration_sec, seg.path[4:]))
    for i, tr in enumerate(trans):
        if tr.type == "dip_black":
            b0 = starts[i + 1]
            spans.append(Span("dip", b0, b0 + tr.duration_sec, f"{segs[i].path} -> {segs[i + 1].path}"))

    narration: List[Narration] = []
    for ch in sb.chapters:
        vo = ch.voiceover
        if not vo or not ch.clips:
            continue
        t0 = L.vo_start(ch, st)
        if vo.sentences:
            for s in vo.sentences:
                narration.append(Narration(ch.chapter_id, s.index, t0 + s.start_sec, t0 + s.end_sec, s.text))
        else:
            narration.append(Narration(ch.chapter_id, 0, t0, t0 + vo.duration_sec, vo.script_text))

    index_of = {f"clip:{s.clip_id}": s.index for s in shots}
    cuts = [Cut(starts[i + 1], index_of[segs[i].path], index_of[segs[i + 1].path]) for i, tr in enumerate(trans)
            if tr.type == "cut" and segs[i].path in index_of and segs[i + 1].path in index_of]

    dialogue = [(s.start, s.end, s.clip_id) for s in shots if s.dialogue_feature and s.media_type == "video"]
    chapters = {cid: (a, b) for cid, a, b in L.chapter_spans(sb, policy)}
    try:
        sections = film_sections(sb, policy)
    except (KeyError, StopIteration):   # a chapter without a map scene or a breathing shot: sections from the chapter spans
        sections = [{"id": cid, "kind": "chapter", "start_sec": a, "duration_sec": b - a} for cid, (a, b) in chapters.items()]
    return Timeline(total, shots, spans, sections, narration, dialogue, chapters, cuts)
