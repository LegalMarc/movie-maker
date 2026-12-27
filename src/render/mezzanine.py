"""Cached graded copies of the source video (P6): decode and colour-convert each used source range ONCE.

A shot render used to decode the 4K HLG source, rotate it, apply the HLG-to-709 LUT grade at the target size and encode.
A retrim or a slow-motion change re-did all of it, although the grade of a source frame does not depend on the trim. Now
each source file gets a **mezzanine**: a ProRes file of the used range plus a margin, already rotated, graded and scaled to
the target size, at the source's own frame rate and timestamps. Shots (trim, retime, ``fps`` conversion, the portrait
blurred fill) are cut from it.

This module holds the pure parts: which ranges a storyboard needs, how they are padded and merged, how a cached file is
named and found again, and the ffprobe helpers that keep the cut frame accurate. ``assembler.py`` runs the ffmpeg commands.

Cache layout and keys
    ``<cache>/mezz/mezz_<family>_<start_ms>_<end_ms>.mov``. ``family`` is a hash of everything that decides the pixels of
    a source frame in the file: the source identity (resolved path, size, mtime), the rotation decision, the frame size,
    whether it is HLG, the exact grade filter (look fingerprint, LUT name and filter text), the codec id and
    :data:`VERSION`. The range is in the name, so coverage is a directory listing: no index to corrupt. Two files of one
    family may overlap. A need is served by the smallest file that covers it.

Extension
    A shot whose range is not covered gets a **new** file for its padded range (``MARGIN_SEC`` each side, merged with
    other uncovered needs of the same source when the gap is under ``MERGE_GAP_SEC``). Files that exist are never
    rewritten, so a shot cut from an old file keeps its pixels and its cache key (the shot key does not name the mezzanine
    file, only what it was graded with).

Frame accuracy
    The mezzanine keeps the source frames and their time stamps exactly: no ``fps`` filter, ``-fps_mode passthrough``, the
    encoder time base is the source's (``-enc_time_base:v demux``; the encoder's own default is 1/frame rate, which rounds
    the few-millisecond jitter of a phone's variable frame rate away) and the mov time scale is the source's. The file's
    first frame is the first source frame at or after the range start (``P_s``) and the container starts at it, so a shot
    that starts at source second ``t`` seeks to ``t - P_s`` in the mezzanine and decodes the same frames at the same stamps
    as the direct path does. The ``fps`` step of the shot then makes the same slot choices (a 60 fps source puts every frame
    on a half slot, so a millisecond of drift would pick the other frame of each pair). :func:`aligned` checks this on the
    first frames of every new file, and a file that fails is deleted and the shot is rendered from the source instead.
    The shot's ``fps`` filter has ``start_time=0``: it makes the file start at 0 with the first frame held until the next
    slot. The direct path does that on iPhone files but some containers leave an empty first slot instead.
    Where it differs from the direct path: a shot whose cut falls a few milliseconds after a source frame (the planner's
    millisecond-rounded frame times often do) starts on that frame, the one on screen at the cut, because ffmpeg's ``-ss`` keeps
    it for a ProRes file. The direct path on an iPhone file drops it, starts the shot on the next frame and so plays the whole
    shot one frame (33 ms) earlier. The mezzanine path is the consistent one; ``tests/test_mezzanine.py``
    compares it with the direct path.

Decoding
    The source is decoded with VideoToolbox on macOS (:func:`decode_args`). HEVC and H.264 decoding is exactly specified, so
    the frames are the software decoder's (SSIM 1.0 on a 4K HLG clip) and the CPU time is a third.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from src.render import intermediate

VERSION = 1                 # bump when the mezzanine's graph or its alignment rules change in a way the key does not see
SUBDIR = "mezz"
SUFFIX = ".mov"
MARGIN_SEC = 2.0            # padding each side of the uncovered need
MERGE_GAP_SEC = 2.0         # two padded ranges of one source closer than this are one file
TAIL_SEC = 0.2              # the direct path reads this much past the shot (the fps filter needs the next frame)
ENV = "MOVIE_MAKER_MEZZANINE"            # "0" renders shots straight from the source (the pre-P6 path)
ENV_PROFILE = "MOVIE_MAKER_MEZZANINE_PROFILE"
ENV_HWDECODE = "MOVIE_MAKER_HWDECODE"    # "0" decodes the source in software (default on macOS: VideoToolbox)
ALIGN_FRAMES = 8
ALIGN_TOLERANCE = Fraction(1, 2000)      # 0.5 ms; a source time tick is 1/600 s or finer

_NAME = re.compile(r"^mezz_(?P<family>[0-9a-f]{16})_(?P<a>\d+)_(?P<b>\d+)\.mov$")


def enabled() -> bool:
    """Shots come from mezzanines unless ``MOVIE_MAKER_MEZZANINE`` is 0, off, false or no."""
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "off", "false", "no")


def decode_args() -> List[str]:
    """Input options for decoding a source: the VideoToolbox decoder on macOS. It gives the same frames as the software
    decoder (HEVC and H.264 decoding is exact; measured: SSIM 1.0, inf dB, on a 4K HLG clip) for a third of the CPU time, and
    ffmpeg falls back to software by itself for a codec the hardware cannot do."""
    if sys.platform != "darwin" or os.environ.get(ENV_HWDECODE, "1").strip().lower() in ("0", "off", "false", "no"):
        return []
    return ["-hwaccel", "videotoolbox"]


def codec(frame_height: int = 0, output: str = intermediate.DEFAULT_OUTPUT) -> intermediate.Codec:
    """The mezzanine's codec: the intermediate encoder with ``MOVIE_MAKER_MEZZANINE_PROFILE`` (default: the profile the
    film's intermediates get at ``frame_height``), tagged for ``output``."""
    base = intermediate.select(frame_height, output)
    profile = os.environ.get(ENV_PROFILE, "").strip().lower()
    if not profile:
        return base
    if profile not in intermediate.PROFILES:
        raise ValueError(f"{ENV_PROFILE} must be one of {intermediate.PROFILES}, got {profile!r}")
    return intermediate.Codec(base.encoder, profile, output=output)


def codec_id(frame_height: int = 0, output: str = intermediate.DEFAULT_OUTPUT) -> str:
    return codec(frame_height, output).id


# ------------------------------------------------------------------------------------------------ ranges

Range = Tuple[int, int]   # (start_ms, end_ms) of source time


def clip_need(source_in: float, duration: float, speed: float, source_duration: float) -> Range:
    """The source range one shot reads, in whole milliseconds, clamped to the file: ``source_in`` to
    ``source_in + duration * speed`` plus the tail the direct path also reads."""
    a = max(0.0, source_in)
    b = source_in + duration * speed + TAIL_SEC
    a_ms = int(math.floor(a * 1000 + 1e-6))
    b_ms = int(math.ceil(min(b, source_duration) * 1000 - 1e-6))
    return a_ms, max(b_ms, a_ms + 1)


def pad_merge(needs: Iterable[Range], source_duration: float, margin: Optional[float] = None,
              gap: Optional[float] = None) -> List[Range]:
    """Pad every need by ``margin`` seconds each side (clamped to ``[0, source_duration]``), then merge the ranges that
    overlap or lie closer than ``gap`` seconds. The result is sorted and disjoint. Defaults: ``MARGIN_SEC``, ``MERGE_GAP_SEC``."""
    margin = MARGIN_SEC if margin is None else margin
    gap = MERGE_GAP_SEC if gap is None else gap
    m, g, end = int(round(margin * 1000)), int(round(gap * 1000)), int(math.ceil(source_duration * 1000 - 1e-6))
    padded = sorted((max(0, a - m), min(end, b + m)) for a, b in needs)
    out: List[List[int]] = []
    for a, b in padded:
        if out and a - out[-1][1] <= g:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


@dataclass(frozen=True)
class MezzFile:
    path: Path
    family: str
    a_ms: int
    b_ms: int

    @property
    def span(self) -> int:
        return self.b_ms - self.a_ms

    def covers(self, need: Range) -> bool:
        return self.a_ms <= need[0] and need[1] <= self.b_ms


def file_name(family: str, a_ms: int, b_ms: int) -> str:
    return f"mezz_{family}_{a_ms}_{b_ms}{SUFFIX}"


def parse_name(name: str) -> Optional[Tuple[str, int, int]]:
    m = _NAME.match(name)
    return (m.group("family"), int(m.group("a")), int(m.group("b"))) if m else None


def list_files(directory: Path, family: Optional[str] = None) -> List[MezzFile]:
    """The finished mezzanine files in ``directory`` (``.part`` files and anything else are ignored), optionally of one family."""
    out: List[MezzFile] = []
    d = Path(directory)
    if not d.is_dir():
        return out
    for e in os.scandir(d):
        p = parse_name(e.name)
        if p is None or (family is not None and p[0] != family):
            continue
        try:
            if not e.is_file(follow_symlinks=False) or e.stat().st_size <= 1000:
                continue
        except OSError:
            continue
        out.append(MezzFile(Path(e.path), *p))
    return sorted(out, key=lambda f: (f.family, f.a_ms, f.b_ms))


def find_covering(files: Sequence[MezzFile], need: Range) -> Optional[MezzFile]:
    """The smallest file that covers ``need`` (ties: the earliest start), or None."""
    best = [f for f in files if f.covers(need)]
    return min(best, key=lambda f: (f.span, f.a_ms, f.b_ms)) if best else None


def uncovered(files: Sequence[MezzFile], needs: Iterable[Range]) -> List[Range]:
    """The needs no file covers."""
    return [n for n in needs if find_covering(files, n) is None]


# ------------------------------------------------------------------------------------------------ keys

def family_key(*, stat_key: str, rotation: int, use_matrix: bool, size: Tuple[int, int], hlg: bool, grade_sig: str,
               codec_id_: Optional[str] = None) -> str:
    import hashlib

    h = hashlib.sha256()
    for p in (VERSION, stat_key, rotation, use_matrix, tuple(size), hlg, grade_sig, codec_id_ or codec_id()):
        h.update(str(p).encode())
        h.update(b"\x1f")
    return h.hexdigest()[:16]


# ------------------------------------------------------------------------------------------------ probing

@dataclass(frozen=True)
class SourceFacts:
    hlg: bool
    duration: float
    tb: Fraction            # video stream time base, e.g. 1/600
    pix_fmt: str = ""

    @property
    def timescale(self) -> int:
        """Movie time scale that keeps this source's time stamps exactly (the time base's denominator for 1/N bases)."""
        return self.tb.denominator if self.tb.numerator == 1 else 90000


def _ffprobe(args: Sequence[str]) -> dict:
    r = subprocess.run(["ffprobe", "-v", "error", *args, "-of", "json"], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {r.stderr[-300:]}")
    return json.loads(r.stdout or "{}")


@lru_cache(maxsize=1024)
def _facts(path: str, size: int, mtime: int) -> SourceFacts:
    d = _ffprobe(["-select_streams", "v:0", "-show_entries",
                  "stream=color_transfer,time_base,duration,pix_fmt:format=duration", path])
    st = (d.get("streams") or [None])[0]
    if st is None:
        raise ValueError(f"{path} has no video stream")
    dur = None
    for v in (d.get("format", {}).get("duration"), st.get("duration")):
        try:
            if v is not None and float(v) > 0:
                dur = float(v)
                break
        except ValueError:
            pass
    if dur is None:
        raise ValueError(f"{path}: no duration")
    n, _, den = str(st.get("time_base", "1/90000")).partition("/")
    return SourceFacts(st.get("color_transfer") == "arib-std-b67", dur, Fraction(int(n), int(den or 1)), st.get("pix_fmt", ""))


def facts(path) -> SourceFacts:
    """HLG flag, duration and time base of a source's first video stream (one ffprobe per file and mtime)."""
    p = Path(path)
    st = p.stat()
    return _facts(str(p.resolve()), st.st_size, int(st.st_mtime))


def _time_base(path) -> Fraction:
    d = _ffprobe(["-select_streams", "v:0", "-show_entries", "stream=time_base", str(path)])
    n, _, den = str((d.get("streams") or [{}])[0].get("time_base", "1/90000")).partition("/")
    return Fraction(int(n), int(den or 1))


def packet_times(path, start: Fraction, count: int) -> List[Fraction]:
    """The ``count`` lowest packet time stamps at or after ``start`` seconds of a video file, exact (integer stamps times the
    stream time base; fewer if the file ends). Reads packets only, no decode. ffprobe starts at the keyframe before ``start``
    and its window is counted from that keyframe, so the window grows until enough stamps at or after ``start`` are seen."""
    tb = _time_base(path)
    for window in (3.0, 12.0, 60.0):
        d = _ffprobe(["-select_streams", "v:0", "-show_entries", "packet=pts",
                      "-read_intervals", f"{float(start):.6f}%+{window}", str(path)])
        times = sorted({Fraction(int(p["pts"])) * tb for p in d.get("packets", []) if p.get("pts") not in (None, "N/A")})
        later = [t for t in times if t >= start]
        if len(later) >= count + 2:    # the last few packets of a window may be incomplete GOPs: ask for margin
            return later[:count]
    return later[:count]


def first_frame_time(path, a_ms: int) -> Fraction:
    """``P_s``: the time of the first source frame at or after ``a_ms``."""
    t = packet_times(path, Fraction(a_ms, 1000), 1)
    if not t:
        raise ValueError(f"{path}: no frame at or after {a_ms / 1000:.3f}s")
    return t[0]


@lru_cache(maxsize=4096)
def _first_frame_time(path: str, size: int, mtime: int, a_ms: int) -> Fraction:
    return first_frame_time(path, a_ms)


def source_first_frame(path, a_ms: int) -> Fraction:
    p = Path(path)
    st = p.stat()
    return _first_frame_time(str(p.resolve()), st.st_size, int(st.st_mtime), a_ms)


def aligned(source_times: Sequence[Fraction], mezz_times: Sequence[Fraction], mezz_start: Optional[Fraction] = None) -> bool:
    """True when the mezzanine's first frames are the source's first frames at the same spacing (to 0.5 ms), and the file
    starts at its first frame (``mezz_start``, the container start time: ffmpeg's ``-ss`` counts from it, so the cut would
    shift if it were not the first frame's time)."""
    n = min(len(source_times), len(mezz_times), ALIGN_FRAMES)
    if n < 1:
        return False
    if mezz_start is not None and abs(mezz_times[0] - mezz_start) > ALIGN_TOLERANCE:
        return False
    return all(abs((mezz_times[i] - mezz_times[0]) - (source_times[i] - source_times[0])) <= ALIGN_TOLERANCE for i in range(n))


def mezzanine_times(path, count: int = ALIGN_FRAMES) -> Tuple[List[Fraction], Fraction]:
    """(first ``count`` frame times, container start time) of a mezzanine file."""
    d = _ffprobe(["-select_streams", "v:0", "-show_entries", "format=start_time", str(path)])
    start = Fraction(str(d.get("format", {}).get("start_time", "0")))
    return packet_times(path, Fraction(0), count), start


def describe(files: Sequence[MezzFile]) -> Dict[str, List[Range]]:
    """family -> its ranges (for logs and tests)."""
    out: Dict[str, List[Range]] = {}
    for f in files:
        out.setdefault(f.family, []).append((f.a_ms, f.b_ms))
    return out
