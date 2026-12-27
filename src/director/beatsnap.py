"""Cut the montage on the music (D29): snap hard cuts to the nearest beat of the composed score.

Only boundaries between two shots joined by a hard cut move. The shot before gains what the shot
after loses, so every chapter and section keeps its length and nothing else on the timeline shifts.
The cold open's last cut (into the black title card) may move farther, to a downbeat, with the
title card absorbing the difference.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Tuple

from src.core.models import MediaType, NarrativeStoryboard, TimelineClip
from src.director import layout as L

logger = logging.getLogger(__name__)


def _frames(sec: float) -> float:
    return round(sec * 30) / 30.0


def _source_len(clip: TimelineClip, durations: Dict[str, float]) -> Optional[float]:
    return durations.get(clip.source_path) if clip.media_type == MediaType.VIDEO else None


def cut_pairs(sb: NarrativeStoryboard) -> List[Tuple[TimelineClip, TimelineClip]]:
    """(previous, next) clip pairs joined by a hard cut inside a section."""
    pairs = []
    sections = [sb.cold_open] + [c.clips for c in sb.chapters] + [sb.reprise]
    for clips in sections:
        for a, b in zip(clips, clips[1:]):
            if b.transition_in == "cut":
                pairs.append((a, b))
    return pairs


def snap_storyboard(sb: NarrativeStoryboard, grid, source_durations: Dict[str, float],
                    policy: L.LayoutPolicy = L.DEFAULT_POLICY, max_shift: float = 0.15,
                    title_max_shift: float = 0.6, min_shot: float = 1.4) -> dict:
    """Snap in place. Returns a report with the number and size of the moves."""
    from src.audio.beats import snap_cuts

    L.apply_layout(sb, policy)
    pairs = cut_pairs(sb)
    cuts = [b.timeline_start_sec for _, b in pairs]
    boundaries = [a for _, a, _ in L.chapter_spans(sb, policy)] + [b for _, _, b in L.chapter_spans(sb, policy)]
    new = snap_cuts(cuts, grid, max_shift=max_shift, protected=boundaries, min_shot=min_shot)
    moved, shifts = 0, []
    for (a, b), c0, c1 in zip(pairs, cuts, new):
        d = _frames(c1 - c0)
        if abs(d) < 1 / 30.0 - 1e-6:
            continue
        if any(x.dialogue_feature or x.decision.pinned for x in (a, b)):
            continue          # a clip's own voice and a pinned slice are used exactly as given
        # shot after starts later by d: it loses d seconds at its head; shot before gains d at its tail
        if a.media_type == MediaType.VIDEO:
            room = (source_durations.get(a.source_path) or 0.0) - a.source_out_sec - 0.05
            if d * a.speed > room:
                continue
        if b.media_type == MediaType.VIDEO and b.source_in_sec + d * b.speed < 0.0:
            continue
        if a.duration_sec + d < min_shot or b.duration_sec - d < min_shot:
            continue
        a.duration_sec = _frames(a.duration_sec + d)
        b.duration_sec = _frames(b.duration_sec - d)
        if a.media_type == MediaType.VIDEO:
            a.source_out_sec = round(a.source_in_sec + a.duration_sec * a.speed, 3)
        else:
            a.source_out_sec = a.duration_sec
        if b.media_type == MediaType.VIDEO:
            b.source_in_sec = round(b.source_in_sec + d * b.speed, 3)
            b.source_out_sec = round(b.source_in_sec + b.duration_sec * b.speed, 3)
        else:
            b.source_out_sec = b.duration_sec
        moved += 1
        shifts.append(round(d, 3))
        L.apply_layout(sb, policy)

    # the cold open ends on a downbeat: black title card follows
    title_move = 0.0
    if sb.cold_open and sb.opening_card:
        last = sb.cold_open[-1]
        end = last.timeline_start_sec + last.duration_sec
        (snapped,) = snap_cuts([end], grid, max_shift=title_max_shift, protected=[], min_shot=min_shot)
        d = _frames(snapped - end)
        ok = abs(d) >= 1 / 30.0 and not last.dialogue_feature and last.duration_sec + d >= min_shot and sb.opening_card_sec - d >= 3.0
        if ok and last.media_type == MediaType.VIDEO:
            ok = d <= (source_durations.get(last.source_path) or 0.0) - last.source_out_sec - 0.05
        if ok:
            last.duration_sec = _frames(last.duration_sec + d)
            last.source_out_sec = round(last.source_in_sec + last.duration_sec * last.speed, 3) if last.media_type == MediaType.VIDEO else last.duration_sec
            sb.opening_card_sec = _frames(sb.opening_card_sec - d)
            title_move = d
    total = L.apply_layout(sb, policy)
    return {"cuts": len(cuts), "moved": moved, "mean_abs_shift": round(sum(abs(x) for x in shifts) / max(1, len(shifts)), 3),
            "title_move": round(title_move, 3), "total": round(total, 3)}


def align_title_to_hit(sb: NarrativeStoryboard, hit_sec: float, source_durations: Dict[str, float],
                       policy: L.LayoutPolicy = L.DEFAULT_POLICY, max_move: float = 0.9, min_shot: float = 1.4) -> float:
    """Land the cut to black on the score's entry hit: the last cold-open shot gives up (or gains) the difference
    and the title card takes the opposite amount, so nothing after the title moves. Returns the move in seconds."""
    if not (sb.cold_open and sb.opening_card):
        return 0.0
    L.apply_layout(sb, policy)
    last = sb.cold_open[-1]
    d = _frames(hit_sec - (last.timeline_start_sec + last.duration_sec))
    if abs(d) < 1 / 30.0 or abs(d) > max_move or last.duration_sec + d < min_shot or sb.opening_card_sec - d < 3.0:
        return 0.0
    if last.media_type == MediaType.VIDEO and d > (source_durations.get(last.source_path) or 0.0) - last.source_out_sec - 0.05:
        return 0.0
    last.duration_sec = _frames(last.duration_sec + d)
    last.source_out_sec = round(last.source_in_sec + last.duration_sec, 3) if last.media_type == MediaType.VIDEO else last.duration_sec
    sb.opening_card_sec = _frames(sb.opening_card_sec - d)
    L.apply_layout(sb, policy)
    return d
