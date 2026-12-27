"""OpenTimelineIO JSON (``.otio``) for the same timeline, written by hand to the published schema.

The file uses ``Timeline.1``, ``Stack.1``, ``Track.1``, ``Clip.2`` with ``ExternalReference.1``, ``Gap.1``,
``Transition.1``, ``Marker.2`` and ``LinearTimeWarp.1``, with every field the OpenTimelineIO 0.18 writer emits, so the
``opentimelineio`` package is not needed to produce it (it pulls native code). Loading it with the real package is how it
is validated: ``opentimelineio.adapters.read_from_file`` or ``opentimelineio.core.deserialize_json_from_file``.

Layout
  tracks[0]   Video: the storyline (clips, gaps for missing cards, a transition between clips the render joins)
  tracks[1..] Audio, one per stem, each a single clip over the whole film (the muted ones have ``enabled`` false)
  markers     on the tracks stack: the chapters and notes (the timeline markers an editor shows)

Times are ``RationalTime`` at the timeline rate (30) for video and at 48000 for the stems. A clip's ``source_range`` is its
duration on the storyline and the media in point; a retimed clip carries a ``LinearTimeWarp`` whose ``time_scalar`` is the
speed (0.4 plays 0.4 s of source per second), and the exact source in and out are repeated in the clip's metadata.
Transitions are centred on the cut (``in_offset`` before it, ``out_offset`` after it) like in the FCPXML.
"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional

from src.handoff.timeline import FPS, Item, Marker, Timeline, item_note

NS = "movie_maker"


def rt(value: float, rate: float = FPS) -> dict:
    return {"OTIO_SCHEMA": "RationalTime.1", "rate": float(rate), "value": float(value)}


def tr(start: float, duration: float, rate: float = FPS) -> dict:
    return {"OTIO_SCHEMA": "TimeRange.1", "duration": rt(duration, rate), "start_time": rt(start, rate)}


def _sec_frames(x: Fraction) -> float:
    """Seconds as a (possibly fractional) frame count at the timeline rate, to 3 decimals."""
    return round(float(x) * FPS, 3)


def marker(mk: Marker) -> dict:
    return {"OTIO_SCHEMA": "Marker.2", "metadata": {NS: {"kind": mk.kind}}, "name": mk.name,
            "color": "RED" if mk.kind == "chapter" else "YELLOW", "marked_range": tr(mk.frame, mk.duration_f), "comment": mk.note}


def _media_ref(it: Item) -> dict:
    s = it.source
    avail = None
    if s is not None and s.duration is not None:
        avail = tr(_sec_frames(s.start), _sec_frames(s.duration))
    return {"OTIO_SCHEMA": "ExternalReference.1", "metadata": {}, "name": s.name if s is not None else "",
            "available_range": avail, "available_image_bounds": None,
            "target_url": Path(s.path).absolute().as_uri() if s is not None else ""}


def _clip(it: Item) -> dict:
    s = it.source
    start = _sec_frames(s.start + it.source_in) if (s is not None and s.kind != "still") else 0.0
    effects: List[dict] = []
    meta = {"kind": it.kind, "name": it.name, "start_frame": it.start_f, "render_frames": it.dur_f,
            "head_trim_frames": it.lead_f, "tail_trim_frames": it.tail_f}
    if it.clip is not None:
        meta.update(clip_id=it.clip.clip_id, chapter=it.chapter, source_in_sec=round(it.clip.source_in_sec, 3),
                    source_out_sec=round(it.clip.source_in_sec + it.clip.duration_sec * float(it.speed), 3),
                    speed=float(it.speed))
        if it.kb:
            meta["ken_burns"] = it.kb
    if it.retimed:
        effects.append({"OTIO_SCHEMA": "LinearTimeWarp.1", "metadata": {}, "name": it.clip.speed_kind or "retime",
                        "effect_name": "LinearTimeWarp", "enabled": True, "time_scalar": float(it.speed)})
    note = item_note(it)
    if note:
        meta["note"] = note
    return {"OTIO_SCHEMA": "Clip.2", "metadata": {NS: meta}, "name": it.name, "source_range": tr(start, it.spine_dur_f),
            "effects": effects, "markers": [], "enabled": True, "color": None,
            "media_references": {"DEFAULT_MEDIA": _media_ref(it)}, "active_media_reference_key": "DEFAULT_MEDIA"}


def _gap(it: Item) -> dict:
    return {"OTIO_SCHEMA": "Gap.1", "metadata": {NS: {"kind": it.kind, "missing": it.name, "reason": it.gap_reason}},
            "name": f"{it.name} (missing)", "source_range": tr(0, it.spine_dur_f), "effects": [], "markers": [], "enabled": True,
            "color": None}


def _transition(j) -> dict:
    return {"OTIO_SCHEMA": "Transition.1", "metadata": {NS: {"render": j.kind}}, "name": "Cross Dissolve" if j.kind == "dissolve" else "Dip to black",
            "in_offset": rt(j.in_f), "out_offset": rt(j.out_f),
            "transition_type": "SMPTE_Dissolve" if j.kind == "dissolve" else "Custom_Transition"}


def _track(name: str, kind: str, children: List[dict]) -> dict:
    return {"OTIO_SCHEMA": "Track.1", "metadata": {}, "name": name, "source_range": None, "effects": [], "markers": [],
            "enabled": True, "color": None, "children": children, "kind": kind}


def to_dict(tl: Timeline) -> dict:
    joins = {j.after: j for j in tl.joins}
    video: List[dict] = []
    for it in tl.items:
        video.append(_gap(it) if it.is_gap else _clip(it))
        j = joins.get(it.index)
        if j is not None and j.kind != "cut":
            video.append(_transition(j))
    tracks = [_track("Storyline", "Video", video)]
    total_samples = tl.total_f * 48000 // tl.fps
    for stem in tl.stems:
        ref = {"OTIO_SCHEMA": "ExternalReference.1", "metadata": {}, "name": Path(stem.path).name,
               "available_range": tr(0, total_samples, 48000), "available_image_bounds": None,
               "target_url": Path(stem.path).absolute().as_uri()}
        clip = {"OTIO_SCHEMA": "Clip.2", "metadata": {NS: {"stem": stem.name, "description": stem.description}}, "name": stem.name,
                "source_range": tr(0, total_samples, 48000), "effects": [], "markers": [], "enabled": stem.enabled, "color": None,
                "media_references": {"DEFAULT_MEDIA": ref}, "active_media_reference_key": "DEFAULT_MEDIA"}
        tracks.append(_track(stem.name, "Audio", [clip]))
    stack = {"OTIO_SCHEMA": "Stack.1", "metadata": {}, "name": "tracks", "source_range": None, "effects": [],
             "markers": [marker(m) for m in tl.markers], "enabled": True, "color": None, "children": tracks}
    return {"OTIO_SCHEMA": "Timeline.1",
            "metadata": {NS: {"frame_rate": tl.fps, "width": tl.width, "height": tl.height, "total_frames": tl.total_f,
                              "transitions": "centred on the cut; dissolves and dips are both written as transitions, "
                                             "the dip kind is in the transition metadata",
                              "warnings": list(tl.warnings)}},
            "name": tl.name, "global_start_time": rt(0), "tracks": stack}


def write(tl: Timeline, path: Path) -> Path:
    path = Path(path)
    path.write_text(json.dumps(to_dict(tl), indent=4, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
