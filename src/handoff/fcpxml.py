"""FCPXML 1.10 for Final Cut Pro and DaVinci Resolve.

Version 1.10 is the one both import: Final Cut Pro 10.6 and later read it (it added ``media-rep``, which this file uses
for every asset), and Resolve reads 1.8 through 1.13 and newer. Later versions only add elements this file does not
need, and Final Cut Pro still opens 1.10 files. The files are checked against Apple's own DTD (``FCPXMLv1_10.dtd``).

Layout
  library / event / project / sequence at the film's frame rate and size
  resources: one ``asset`` per original media file (a ``file://`` URL to the original, never a copy), one per rendered
             title, end card and map clip in the cache, one per audio stem, the formats and the Cross Dissolve effect
  spine:     the primary storyline, each shot with its source in point and duration (``timeMap`` for slow motion), still
             images as ``video`` elements with their duration, a cross dissolve centred on every cut the render dissolves
             or dips through, a gap where a rendered card or map is not in the cache
  on the first clip: the stems as connected audio on lanes -1 to -5
  on the clips: chapter markers and notes (``marker``, ``chapter-marker``, ``note``)

Ken Burns on stills is written as FCP's own ``adjust-crop mode="pan"`` pair of rectangles. The rectangles are the
renderer's, exact to five decimals; how Final Cut reads their units was not verified, see the report.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.handoff.timeline import FPS, Item, Join, Marker, Source, Timeline, item_note

VERSION = "1.10"
CROSS_DISSOLVE_UID = "FxPlug:4731E73A-8DAC-4113-9A30-AE85B1761265"
STILL_START = "3600s"            # Final Cut's own origin for still images
MARKER_FRAMES = 1


def t_frames(f: int) -> str:
    """A time in whole timeline frames, kept in the sequence's timebase."""
    return "0s" if f == 0 else f"{f}/{FPS}s"


def t_frac(x: Fraction) -> str:
    x = Fraction(x)
    return f"{x.numerator}s" if x.denominator == 1 else f"{x.numerator}/{x.denominator}s"


def file_url(path: str) -> str:
    return Path(path).absolute().as_uri()


def _fmt_pct(v: float) -> str:
    s = f"{v:.5f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def pan_rects(kb: dict, aspect: float) -> List[Dict[str, str]]:
    """The two ``pan-rect`` attribute sets for a Ken Burns move.

    A pan rect is the crop that leaves the rectangle visible, in percent of the picture's height (the unit the DTD gives for
    crop rectangles): left and top are the distances from the left and top edges, right and bottom from the right and bottom."""
    out = []
    for r in (kb["start"], kb["end"]):
        x, y, w, h = r
        out.append({"left": _fmt_pct(x * aspect * 100), "top": _fmt_pct(y * 100),
                    "right": _fmt_pct((1 - x - w) * aspect * 100), "bottom": _fmt_pct((1 - y - h) * 100)})
    return out


def _colour(src: Source) -> Optional[str]:
    return "9-18-9 (Rec. 2020 HLG)" if src.hlg else None


class _Resources:
    def __init__(self, tl: Timeline):
        self.root = ET.Element("resources")
        self._n = 0
        self.seq_format = self.new_id()
        ET.SubElement(self.root, "format", id=self.seq_format, name="FFVideoFormat1080p30" if (tl.width, tl.height, tl.fps) == (1920, 1080, 30) else f"{tl.width}x{tl.height}p{tl.fps}",
                      frameDuration=f"1/{tl.fps}s", width=str(tl.width), height=str(tl.height), colorSpace="1-1-1 (Rec. 709)")
        self.formats: Dict[tuple, str] = {}
        self.assets: Dict[str, str] = {}
        self.dissolve: Optional[str] = None

    def new_id(self) -> str:
        self._n += 1
        return f"r{self._n}"

    def format_for(self, src: Source) -> str:
        key = (src.kind, src.width, src.height, src.fps, src.hlg)
        if key in self.formats:
            return self.formats[key]
        fid = self.new_id()
        attrs = {"id": fid}
        if src.fps:
            attrs["name"] = f"{src.width}x{src.height}@{float(src.fps):g}"
            attrs["frameDuration"] = t_frac(1 / src.fps)
        else:
            attrs["name"] = "FFVideoFormatRateUndefined"
        if src.width and src.height:
            attrs["width"], attrs["height"] = str(src.width), str(src.height)
        cs = _colour(src)
        if cs:
            attrs["colorSpace"] = cs
        ET.SubElement(self.root, "format", attrs)
        self.formats[key] = fid
        return fid

    def asset_for(self, src: Source, name: Optional[str] = None) -> str:
        if src.path in self.assets:
            return self.assets[src.path]
        aid = self.new_id()
        attrs: Dict[str, str] = {"id": aid, "name": name or src.name}
        if src.kind == "audio":
            attrs.update(start="0s", duration=t_frac(src.duration or 0), hasAudio="1", audioSources="1",
                         audioChannels=str(src.audio_channels or 2), audioRate=str(src.audio_rate or 48000))
        else:
            attrs.update(hasVideo="1", format=self.format_for(src), videoSources="1")
            if src.kind == "still":
                attrs.update(start="0s", duration="0s")
            else:
                attrs.update(start=t_frac(src.start), duration=t_frac(src.duration or 0))
            if src.has_audio:
                attrs.update(hasAudio="1", audioSources="1", audioChannels=str(src.audio_channels or 2), audioRate=str(src.audio_rate or 48000))
        a = ET.SubElement(self.root, "asset", attrs)
        ET.SubElement(a, "media-rep", kind="original-media", src=file_url(src.path))
        self.assets[src.path] = aid
        return aid

    def dissolve_effect(self) -> str:
        if self.dissolve is None:
            self.dissolve = self.new_id()
            ET.SubElement(self.root, "effect", id=self.dissolve, name="Cross Dissolve", uid=CROSS_DISSOLVE_UID)
        return self.dissolve


def _local(it: Item, frame: int, base: Fraction) -> Fraction:
    """A timeline frame as a time in the clip's own timebase (the one ``start`` and marker and anchor times use)."""
    frame = min(max(frame, it.spine_start_f), it.spine_end_f - 1)
    return base + Fraction(frame - it.spine_start_f, FPS)


def _item_element(it: Item, res: _Resources) -> Tuple[ET.Element, Fraction]:
    """The storyline element for one item and the time its ``start`` gives the clip's first frame (the base of every
    marker and anchor time inside it). Children are added in the order the DTD requires."""
    s = it.source
    name = it.name
    off = t_frames(it.spine_start_f)
    dur = t_frames(it.spine_dur_f)
    note = item_note(it)
    if s is None:
        el = ET.Element("gap", name=f"{name} (missing)", offset=off, start=STILL_START, duration=dur)
        base = Fraction(3600)
    else:
        aid = res.asset_for(s, name if it.kind != "shot" else None)
        timemap = None
        if it.still:
            el = ET.Element("video", ref=aid, name=name, offset=off, start=STILL_START, duration=dur)
            base = Fraction(3600)
        elif it.kind == "shot" and it.retimed:
            # slow motion or time lapse: the clip's own time runs at timeline speed and the map sends it to source time
            first = s.start + it.source_in
            el = ET.Element("asset-clip", ref=aid, name=name, offset=off, start=t_frac(s.start), duration=dur, srcEnable="video")
            timemap = [(s.start, first), (s.start + Fraction(it.spine_dur_f, FPS), first + it.source_span)]
            base = s.start
        else:
            base = s.start + it.source_in   # a shot at normal speed, or a rendered card or map from its trimmed head
            el = ET.Element("asset-clip", ref=aid, name=name, offset=off, start=t_frac(base), duration=dur, srcEnable="video")
    if note:
        ET.SubElement(el, "note").text = note
    if s is not None:
        if timemap:
            tm = ET.SubElement(el, "timeMap")
            for time, value in timemap:
                ET.SubElement(tm, "timept", time=t_frac(time), value=t_frac(value), interp="linear")
        if it.still:
            if it.kb:
                crop = ET.SubElement(el, "adjust-crop", mode="pan")
                for attrs in pan_rects(it.kb, it.kb["aspect"]):
                    ET.SubElement(crop, "pan-rect", attrs)
            ET.SubElement(el, "adjust-conform", type="fill")
    return el, base


def _marker(it: Item, mk: Marker, base: Fraction) -> ET.Element:
    attrs = {"start": t_frac(_local(it, mk.frame, base)), "duration": t_frames(mk.duration_f), "value": mk.name}
    if mk.note:
        attrs["note"] = mk.note
    return ET.Element("chapter-marker" if mk.kind == "chapter" else "marker", attrs)


def to_element(tl: Timeline) -> ET.Element:
    root = ET.Element("fcpxml", version=VERSION)
    res = _Resources(tl)
    root.append(res.root)

    spine = ET.Element("spine")
    elements: Dict[int, Tuple[ET.Element, Fraction]] = {}
    joins = {j.after: j for j in tl.joins}
    for it in tl.items:
        el, base = _item_element(it, res)
        elements[it.index] = (el, base)
        spine.append(el)
        j: Optional[Join] = joins.get(it.index)
        if j is not None and j.kind != "cut":
            tr = ET.SubElement(spine, "transition", name="Cross Dissolve" if j.kind == "dissolve" else "Cross Dissolve (render: dip to black)",
                               offset=t_frames(j.start_f), duration=t_frames(j.overlap_f))
            ET.SubElement(tr, "filter-video", ref=res.dissolve_effect(), name="Cross Dissolve")

    # stems: connected audio on lanes below the first clip
    first = tl.items[0]
    fe, base0 = elements[first.index]
    for lane, stem in enumerate(tl.stems, start=1):
        src = Source(stem.path, "audio", duration=tl.total_sec, audio_channels=2, audio_rate=48000, has_audio=True)
        aid = res.asset_for(src, stem.name)
        a = ET.Element("audio", ref=aid, lane=str(-lane), offset=t_frac(_local(first, first.spine_start_f, base0)), name=stem.name,
                       start="0s", duration=t_frames(tl.total_f), enabled="1" if stem.enabled else "0")
        if stem.role:
            a.set("role", stem.role)
        fe.append(a)
    # markers go last in each clip (the DTD orders anchored items before markers)
    for mk in tl.markers:
        it = tl.item_at(mk.frame)
        el, base = elements[it.index]
        el.append(_marker(it, mk, base))

    seq = ET.Element("sequence", format=res.seq_format, duration=t_frames(tl.total_f), tcStart="0s", tcFormat="NDF",
                     audioLayout="stereo", audioRate="48k")
    seq.append(spine)
    lib = ET.SubElement(root, "library")
    ev = ET.SubElement(lib, "event", name=tl.name)
    proj = ET.SubElement(ev, "project", name=f"{tl.name} (hand-off)")
    proj.append(seq)
    return root


def to_string(tl: Timeline) -> str:
    root = to_element(tl)
    ET.indent(root, space="  ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n' + ET.tostring(root, encoding="unicode") + "\n"


def write(tl: Timeline, path: Path) -> Path:
    path = Path(path)
    path.write_text(to_string(tl), encoding="utf-8")
    return path
