"""Intermediate codec for shots, cards and joined groups: ProRes 422 (10-bit 4:2:2) in a QuickTime ``.mov``.

Everything between the source files and the delivery encode is a render intermediate. They used to be H.264 (crf 15),
so a frame went through three lossy generations before the master. ProRes is intra-only, so a join can cut and
stream-copy on any frame, and it holds 10 bits, so the grade keeps its precision until the one delivery encode.

The encoder is decided once per process: ``prores_videotoolbox`` (the hardware engine on Apple silicon) when this ffmpeg
has it and a two-frame test encode works, otherwise ``prores_ks`` (software). The choice, the profile and the pixel
format are part of :func:`codec_id`, which every cache key that names an intermediate includes, so files made by
different encoders or profiles never mix.

Profile by frame size (O3): ProRes 422 HQ at 3840x2160 is about 105 MB per second of picture, 422 standard about 69. A 4K
film keeps shots, join groups and mezzanines at once, which does not fit the disk in HQ, so a frame taller than
``LARGE_FRAME_HEIGHT`` defaults to ``DEFAULT_PROFILE_LARGE``. The
profile is in :func:`codec_id`, so 1080p (HQ) and 4K (standard) intermediates never mix. ``select(frame_height)`` takes the
film's frame height; the environment variable below overrides it for every size.

Join groups are the intermediates that stay on disk in ``lean`` cache mode (``render.diskbudget``), so a 4K film gives them their own,
lighter profile (``DEFAULT_PROFILE_GROUP_LARGE``) while the mezzanines and shots, which a window of groups uses and then drops, keep the
shot profile. ``select(..., role="group")`` is that
codec; ``MOVIE_MAKER_GROUP_PROFILE`` overrides it.

Environment, for measuring and for tests: ``MOVIE_MAKER_INTERMEDIATE`` = ``prores_videotoolbox`` | ``prores_ks`` forces
the encoder (no probe) and ``MOVIE_MAKER_PRORES_PROFILE`` = ``proxy`` | ``lt`` | ``standard`` | ``hq`` forces the profile.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import List

from src.core import safety

SUFFIX = ".mov"
PIX_FMT = "yuv422p10le"
DEFAULT_PROFILE = "hq"
LARGE_FRAME_HEIGHT = 1440       # frames taller than this (2160p) default to the lighter profile
DEFAULT_PROFILE_LARGE = "standard"
DEFAULT_PROFILE_GROUP_LARGE = "lt"     # the join groups of a 4K film: the one ProRes generation that stays on disk
ENV_GROUP_PROFILE = "MOVIE_MAKER_GROUP_PROFILE"
# Literal argument lists on purpose: tests/test_doctor.py reads the encoder names out of them, so src/core/doctor.py cannot
# drift from what this module can ask ffmpeg for (prores_ks is required, prores_videotoolbox is optional and faster).
_ENCODER_ARGS = {
    "prores_videotoolbox": ["-c:v", "prores_videotoolbox"],
    "prores_ks": ["-c:v", "prores_ks", "-vendor", "apl0"],
}
ENCODERS = tuple(_ENCODER_ARGS)
PROFILES = ("proxy", "lt", "standard", "hq")
# The tags every intermediate carries: BT.709 primaries, transfer and matrix, limited (tv) range. setparams puts them on
# the frames, which is what the ProRes encoder writes into the stream; the -color_* output options alone do not survive.
TAG_FILTER = "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv"
TAG_ARGS = ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv"]


DEFAULT_OUTPUT = "sdr709"


@dataclass(frozen=True)
class Codec:
    """``output`` (a ``working.OUTPUTS`` name) decides the colour tags the frames carry: BT.709 for the SDR master, BT.2020 HLG for an
    HDR one. It is part of :attr:`id` for every output but the SDR one (whose ids did not change), so the intermediates of two
    outputs, which look nothing alike, never share a cache key."""
    encoder: str
    profile: str
    pix_fmt: str = PIX_FMT
    suffix: str = SUFFIX
    output: str = DEFAULT_OUTPUT

    @property
    def id(self) -> str:
        base = f"{self.encoder}:{self.profile}:{self.pix_fmt}"
        return base if self.output == DEFAULT_OUTPUT else f"{base}:{self.output}"

    @property
    def tags(self):
        from src.render import working
        return working.OUTPUTS[self.output].tags if self.output != DEFAULT_OUTPUT else working.SDR_TAGS

    def encode_args(self) -> List[str]:
        """``-c:v`` arguments for an intermediate (no input or output paths)."""
        return [*_ENCODER_ARGS[self.encoder], "-profile:v", self.profile, "-pix_fmt", self.pix_fmt, *self.tags.encoder_args()]

    def format_filter(self) -> str:
        """The last pixel-format step of a graph, with the colour tags: ``format=yuv422p10le,setparams=...``."""
        return f"format={self.pix_fmt},{self.tags.setparams()}"


def _ffmpeg() -> str:
    return "/opt/homebrew/bin/ffmpeg" if os.path.exists("/opt/homebrew/bin/ffmpeg") else (shutil.which("ffmpeg") or "ffmpeg")


def _works(encoder: str, profile: str) -> bool:
    """A two-frame encode to the null muxer succeeds (the hardware engine can be listed yet unusable, e.g. over ssh)."""
    codec = Codec(encoder, profile)
    cmd = [_ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin", "-f", "lavfi", "-i", "color=c=gray:s=640x360:r=30",
           "-vf", f"format={codec.pix_fmt}", "-frames:v", "2", *codec.encode_args(), "-f", "null", "-"]
    try:
        return safety.run(cmd, capture_output=True, timeout=60).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


# Measured on prores_videotoolbox at 3840x2160, megabytes per second of picture; other sizes scale
# with the pixel count. The three caches of a render (shots, join groups, mezzanines) each hold about this much per
# second of finished picture.
MB_PER_SEC_2160 = {"proxy": 22.0, "lt": 48.0, "standard": 69.0, "hq": 105.0}
CACHE_COPIES = 3


def estimate_cache_gib(picture_seconds: float, width: int, height: int, profile: str) -> float:
    """Rough GiB the shots, join groups and mezzanines of a render of ``picture_seconds`` take at this frame size: a warning
    sign for a disk that is nearly full, not a promise (cached files from an earlier render are not subtracted)."""
    rate = MB_PER_SEC_2160[profile] * (width * height) / (3840 * 2160) * 1e6
    return picture_seconds * rate * CACHE_COPIES / 2 ** 30


def default_profile(frame_height: int = 0) -> str:
    """The profile a film of this frame height gets when ``MOVIE_MAKER_PRORES_PROFILE`` is not set."""
    return DEFAULT_PROFILE_LARGE if frame_height > LARGE_FRAME_HEIGHT else DEFAULT_PROFILE


def group_profile(frame_height: int = 0) -> str:
    """The profile of the join groups of a film of this frame height: ``MOVIE_MAKER_GROUP_PROFILE``, else ``MOVIE_MAKER_PRORES_PROFILE``,
    else ``DEFAULT_PROFILE_GROUP_LARGE`` above 1440 pixels and the shot profile below it."""
    forced = os.environ.get(ENV_GROUP_PROFILE, "").strip().lower() or os.environ.get("MOVIE_MAKER_PRORES_PROFILE", "").strip().lower()
    if forced:
        return forced
    return DEFAULT_PROFILE_GROUP_LARGE if frame_height > LARGE_FRAME_HEIGHT else default_profile(frame_height)


def select(frame_height: int = 0, output: str = DEFAULT_OUTPUT, role: str = "shot") -> Codec:
    """The intermediate codec of a film whose frames are ``frame_height`` pixels tall (0 or 1080: the HQ default), for the master
    of ``output`` (its colour tags). ``role`` is ``"shot"`` (shots, cards, mezzanines) or ``"group"`` (the join groups, ``group_profile``).
    The encoder is decided once per process and profile."""
    if role not in ("shot", "group"):
        raise ValueError(f"role must be 'shot' or 'group', got {role!r}")
    profile = group_profile(frame_height) if role == "group" else (os.environ.get("MOVIE_MAKER_PRORES_PROFILE", "").strip().lower() or default_profile(frame_height))
    base = _select(profile)
    return base if output == DEFAULT_OUTPUT else replace(base, output=output)


@lru_cache(maxsize=8)
def _select(profile: str) -> Codec:
    if profile not in PROFILES:
        raise ValueError(f"MOVIE_MAKER_PRORES_PROFILE must be one of {PROFILES}, got {profile!r}")
    forced = os.environ.get("MOVIE_MAKER_INTERMEDIATE", "").strip()
    if forced:
        if forced not in ENCODERS:
            raise ValueError(f"MOVIE_MAKER_INTERMEDIATE must be one of {ENCODERS}, got {forced!r}")
        return Codec(forced, profile)
    for enc in ENCODERS:
        if _works(enc, profile):
            return Codec(enc, profile)
    raise RuntimeError("no ProRes encoder works in this ffmpeg (tried prores_videotoolbox and prores_ks)")


select.cache_clear = _select.cache_clear   # tests and the preview reset the choice after changing the environment


def codec_id(frame_height: int = 0, output: str = DEFAULT_OUTPUT) -> str:
    """Goes into every cache key of an intermediate, so H.264 and ProRes files, or two encoders, or two outputs, never mix."""
    return select(frame_height, output).id
