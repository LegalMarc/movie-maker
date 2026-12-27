"""Timeline structure shared by the planner and the assembler.

One function turns a storyboard into the ordered segment list and the transitions
between them, so planning (which solves for the target runtime) and rendering (which
places audio) agree on every start time.

    cold open montage -> title card -> [map -> shots] per chapter -> reprise montage -> end card

Transition policy (configurable through ``LayoutPolicy``):
  * montage shots enter with a hard cut, calm shots (breathing panorama and its neighbours,
    the chapter's closing beat) with a short dissolve: ``clip.transition_in``
  * hard cut into every map, dip through black out of a map into the chapter's first shot
  * cold open cuts to black into the title card, title dips into the first map
  * the last chapter dissolves into the reprise, and the film dips into the end card
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from src.core.models import NarrativeStoryboard
from src.render.transitions import Segment, Transition, compute_layout


@dataclass(frozen=True)
class LayoutPolicy:
    calm_dissolve_sec: float = 0.4
    map_dip_sec: float = 0.4
    title_dip_sec: float = 0.8
    reprise_dissolve_sec: float = 0.6
    end_dip_sec: float = 1.0


DEFAULT_POLICY = LayoutPolicy()
VO_DELAY_SEC = 0.8


def build(sb: NarrativeStoryboard, policy: LayoutPolicy = DEFAULT_POLICY) -> Tuple[List[Segment], List[Transition]]:
    """Segments with symbolic paths ("title", "map:<chapter>", "clip:<id>", "end") and their transitions."""
    segs: List[Segment] = []
    ins: List[Transition] = []  # transition INTO segs[i]; ins[0] is a placeholder

    def add(seg: Segment, tr: Transition) -> None:
        segs.append(seg)
        ins.append(tr)

    def clip_tr(clip, first_in_section: bool, first_tr: Transition) -> Transition:
        if first_in_section:
            return first_tr
        if clip.transition_in == "cut":
            return Transition("cut", 0.0)
        return Transition("dissolve", policy.calm_dissolve_sec)

    CUT = Transition("cut", 0.0)
    for i, clip in enumerate(sb.cold_open):
        add(Segment(f"clip:{clip.clip_id}", clip.duration_sec, "shot", None), clip_tr(clip, i == 0, CUT))
    if sb.opening_card:
        add(Segment("title", sb.opening_card_sec, "title"), CUT)
    for ci, chap in enumerate(sb.chapters):
        if chap.map_scene:
            first_map = ci == 0 and sb.opening_card
            add(Segment(f"map:{chap.chapter_id}", chap.map_scene.duration_sec, "map", chap.chapter_id),
                Transition("dip_black", policy.title_dip_sec) if first_map else CUT)
        for j, clip in enumerate(chap.clips):
            add(Segment(f"clip:{clip.clip_id}", clip.duration_sec, "shot", chap.chapter_id),
                clip_tr(clip, j == 0, Transition("dip_black", policy.map_dip_sec) if chap.map_scene else CUT))
    for i, clip in enumerate(sb.reprise):
        add(Segment(f"clip:{clip.clip_id}", clip.duration_sec, "shot", None),
            clip_tr(clip, i == 0, Transition("dissolve", policy.reprise_dissolve_sec)))
    if sb.end_card:
        add(Segment("end", sb.end_card_sec, "end"), Transition("dip_black", policy.end_dip_sec))
    return segs, ins[1:]


def layout(sb: NarrativeStoryboard, policy: LayoutPolicy = DEFAULT_POLICY):
    segs, trans = build(sb, policy)
    starts, total = compute_layout(segs, trans)
    return segs, trans, starts, total


def all_clips(sb: NarrativeStoryboard):
    yield from sb.cold_open
    for chap in sb.chapters:
        yield from chap.clips
    yield from sb.reprise


def vo_anchor(chap):
    """The clip the narration is timed from: the first clip that is not a leading dialogue feature. A chapter that
    opens on clip dialogue starts its voiceover after it, so narration and dialogue never overlap."""
    for c in chap.clips:
        if not c.dialogue_feature:
            return c
    return chap.clips[0]


def vo_start(chap, starts: Dict[str, float]) -> float:
    return starts[f"clip:{vo_anchor(chap).clip_id}"] + VO_DELAY_SEC


def apply_layout(sb: NarrativeStoryboard, policy: LayoutPolicy = DEFAULT_POLICY) -> float:
    """Write absolute timeline_start_sec into clips and VO, return the total length."""
    segs, trans, starts, total = layout(sb, policy)
    by_key = {s.path: t for s, t in zip(segs, starts)}
    for clip in all_clips(sb):
        clip.timeline_start_sec = by_key[f"clip:{clip.clip_id}"]
    for chap in sb.chapters:
        if chap.voiceover and chap.clips:
            chap.voiceover.timeline_start_sec = vo_anchor(chap).timeline_start_sec + VO_DELAY_SEC
    sb.actual_duration_sec = round(total, 3)
    return total


def segment_starts(sb: NarrativeStoryboard, policy: LayoutPolicy = DEFAULT_POLICY) -> Dict[str, float]:
    segs, _, starts, _ = layout(sb, policy)
    return {s.path: t for s, t in zip(segs, starts)}


def chapter_spans(sb: NarrativeStoryboard, policy: LayoutPolicy = DEFAULT_POLICY) -> List[Tuple[str, float, float]]:
    """(chapter_id, start of its map, end of its last shot) on the final timeline."""
    st = segment_starts(sb, policy)
    out = []
    for chap in sb.chapters:
        a = st[f"map:{chap.chapter_id}"] if chap.map_scene else st[f"clip:{chap.clips[0].clip_id}"]
        last = chap.clips[-1]
        out.append((chap.chapter_id, a, st[f"clip:{last.clip_id}"] + last.duration_sec))
    return out


def breathing_windows(sb: NarrativeStoryboard, policy: LayoutPolicy = DEFAULT_POLICY, inset: float = 0.2) -> List[Tuple[str, float, float]]:
    """Narration-free windows: the breathing shot's span minus a small inset each side."""
    st = segment_starts(sb, policy)
    out = []
    for chap in sb.chapters:
        for c in chap.clips:
            if c.is_breathing:
                s = st[f"clip:{c.clip_id}"]
                out.append((chap.chapter_id, s + inset, s + c.duration_sec - inset))
    return out
