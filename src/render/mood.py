"""A mood per chapter (C4): a creative grade that sits on top of the film look.

A chapter in ``story.yaml`` may carry

    mood: {name: cool_mist, intensity: 0.7}

and the shots of that chapter are graded as ``mood(look(source))``: the source goes through the HLG or sRGB transform and
the Atlantic look exactly as before (``color.py``), and the mood is a second, small transform on the look's
display-referred Rec.709 output. Both are baked into ONE 3D LUT per (source kind, look, mood), so video (ffmpeg
``lut3d``) and stills (numpy) run the same table and cost no extra pass.

No mood is the default and changes nothing: no LUT is built, no cache key moves.

Parameters (all identity at the value in brackets; ``CAPS`` holds the allowed range, a manifest outside it is rejected)

``temperature``  -1 cool .. +1 warm [0]. A per-channel power curve (red against blue), so black and white never move
                 and the cast cannot clip a highlight; the common exponent keeps mid-grey luma where it was.
``tint``         -1 green .. +1 magenta [0]. The same kind of curve on the green channel.
``saturation``   multiplier of chroma around luma [1].
``contrast``     -0.4 flatter .. +0.4 punchier [0]. A blend toward the smoothstep S curve (the look uses the same curve).
``lift``         added to the blacks, fading to nothing at white, per channel or one number [0].
``gamma``        mid-tone brightness, per channel or one number, above 1 brighter [1].
``gain``         multiplier, per channel or one number, at most 1 so a highlight cannot be pushed over the top [1]. Use
                 ``gamma`` to brighten.
``highlight_softness``  0..1 [0]: pulls the upper mid-tones (0.7 to 1.0) down by at most 0.012 and leaves white at white,
                 for a hazier highlight shoulder.

The cast (temperature, tint) and the saturation change are held back on skin hues by ``SKIN_PROTECT``, so faces stay on the skin-tone line the
colour QA checks (``qa.colour``) while the scene around them moves.

``intensity`` (0..1) scales the whole resolved mood toward identity: temperature, tint, contrast, lift and softness
linearly, saturation, gain linearly toward 1, gamma geometrically toward 1. Intensity 0 is exactly no mood.
A named mood may be refined: ``{name: golden, intensity: 0.8, temperature: 0.3}`` takes the library values and replaces
the ones given, then scales the result by the intensity.

The library below is the documented set.
"""
from __future__ import annotations

from src.core import codeid

import hashlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Triple = Tuple[float, float, float]

# allowed range of each parameter in a manifest (checked, never silently clamped)
CAPS: Dict[str, Tuple[float, float]] = {
    "temperature": (-1.0, 1.0),
    "tint": (-1.0, 1.0),
    "saturation": (0.5, 1.3),
    "contrast": (-0.4, 0.4),
    "lift": (-0.03, 0.06),
    "gamma": (0.8, 1.25),
    "gain": (0.8, 1.0),
    "highlight_softness": (0.0, 1.0),
}

TEMP_STRENGTH = 0.30        # exponent change of the red and blue channels at temperature +-1 (log2 units)
TINT_STRENGTH = 0.20        # exponent change of the green channel at tint +-1
SKIN_PROTECT = 0.60         # share of the temperature, tint and saturation change held back on pure skin hue (HSV hue 0 to 62 degrees)
SOFT_KNEE = 0.70            # highlight softness works between this level and white
SOFT_PULL = 0.012           # the most a full highlight softness lowers any level (halfway between the knee and white)
LUMA = np.array([0.2126, 0.7152, 0.0722])

# The documented library. Values are the full-strength mood; the manifest intensity scales them.
MOODS: Dict[str, Dict[str, object]] = {
    "neutral": {},
    "cool_mist": dict(temperature=-0.55, tint=-0.10, saturation=0.80, contrast=-0.20, lift=(0.012, 0.018, 0.030),
                      gamma=1.06, highlight_softness=0.8),
    "golden": dict(temperature=0.55, tint=0.04, saturation=1.08, contrast=0.10, lift=(0.012, 0.006, 0.0),
                   gain=(1.0, 0.99, 0.95), highlight_softness=0.5),
    "overcast": dict(temperature=-0.20, saturation=0.82, contrast=-0.25, gamma=1.04, highlight_softness=0.6),
    "lush": dict(temperature=0.10, tint=-0.25, saturation=1.14, contrast=0.08),
    "faded": dict(temperature=0.20, saturation=0.76, contrast=-0.30, lift=(0.035, 0.030, 0.025), highlight_softness=0.5),
    "dusk": dict(temperature=0.35, tint=0.15, saturation=0.94, contrast=0.14, gamma=0.95, gain=(1.0, 0.97, 0.92),
                 highlight_softness=0.4),
}


def _triple(v) -> Triple:
    if isinstance(v, (int, float)):
        return (float(v),) * 3
    if len(v) != 3:
        raise ValueError("expected one number or three (red, green, blue)")
    return tuple(float(x) for x in v)  # type: ignore[return-value]


@dataclass(frozen=True)
class MoodParams:
    """A resolved mood at its final strength. All fields are identity by default."""
    temperature: float = 0.0
    tint: float = 0.0
    saturation: float = 1.0
    contrast: float = 0.0
    lift: Triple = (0.0, 0.0, 0.0)
    gamma: Triple = (1.0, 1.0, 1.0)
    gain: Triple = (1.0, 1.0, 1.0)
    highlight_softness: float = 0.0

    def is_identity(self) -> bool:
        return self == MoodParams()

    def signature(self) -> str:
        """The values rounded to 6 places, so float noise never moves a cache key."""
        parts = [f"{k}={np.round(np.asarray(getattr(self, k), dtype=np.float64), 6).tolist()}" for k in
                 ("temperature", "tint", "saturation", "contrast", "lift", "gamma", "gain", "highlight_softness")]
        return "|".join(parts)


class MoodSpec(BaseModel):
    """``mood:`` of a chapter in story.yaml: a library name and/or explicit parameters, and an intensity."""
    model_config = ConfigDict(extra="forbid")
    name: Optional[str] = None
    intensity: float = Field(default=1.0, ge=0.0, le=1.0)
    temperature: Optional[float] = None
    tint: Optional[float] = None
    saturation: Optional[float] = None
    contrast: Optional[float] = None
    lift: Optional[Union[float, List[float]]] = None
    gamma: Optional[Union[float, List[float]]] = None
    gain: Optional[Union[float, List[float]]] = None
    highlight_softness: Optional[float] = None

    @field_validator("name")
    @classmethod
    def _known(cls, v):
        if v is not None and v not in MOODS:
            raise ValueError(f"unknown mood {v!r}; choose from {', '.join(sorted(MOODS))}")
        return v

    @model_validator(mode="after")
    def _ranges(self):
        for k, (lo, hi) in CAPS.items():
            v = getattr(self, k)
            if v is None:
                continue
            for x in (_triple(v) if k in ("lift", "gamma", "gain") else (float(v),)):
                if not lo <= x <= hi:
                    raise ValueError(f"mood {k} {x} is outside the allowed range {lo} to {hi}")
        return self


def _full_strength(spec: MoodSpec) -> MoodParams:
    base: Dict[str, object] = dict(MOODS[spec.name]) if spec.name else {}
    for k in CAPS:
        v = getattr(spec, k)
        if v is not None:
            base[k] = v
    kw: Dict[str, object] = {}
    for k, v in base.items():
        kw[k] = _triple(v) if k in ("lift", "gamma", "gain") else float(v)  # type: ignore[arg-type]
    return MoodParams(**kw)  # type: ignore[arg-type]


def scaled(p: MoodParams, intensity: float) -> MoodParams:
    """The mood at ``intensity`` (0..1) of its full strength. 0 returns the identity exactly."""
    i = float(intensity)
    if i <= 0.0:
        return MoodParams()
    return MoodParams(
        temperature=p.temperature * i, tint=p.tint * i,
        saturation=1.0 + (p.saturation - 1.0) * i, contrast=p.contrast * i,
        lift=tuple(x * i for x in p.lift),  # type: ignore[arg-type]
        gamma=tuple(x ** i for x in p.gamma),  # type: ignore[arg-type]
        gain=tuple(1.0 + (x - 1.0) * i for x in p.gain),  # type: ignore[arg-type]
        highlight_softness=p.highlight_softness * i)


def resolve(spec: Optional[MoodSpec]) -> Optional[MoodParams]:
    """The parameters a chapter is graded with, or None when it has no effective mood (no spec, the neutral mood,
    intensity 0, or parameters that all sit at identity)."""
    if spec is None:
        return None
    p = scaled(_full_strength(spec), spec.intensity)
    return None if p.is_identity() else p


def fingerprint(p: Optional[MoodParams]) -> Optional[str]:
    """Hash of the resolved parameters and of the transform code, for LUT names and render cache keys. None for no mood."""
    if p is None or p.is_identity():
        return None
    h = hashlib.sha256()
    h.update(p.signature().encode())
    h.update(f"{TEMP_STRENGTH}|{TINT_STRENGTH}|{SKIN_PROTECT}|{SOFT_KNEE}|{SOFT_PULL}".encode())
    for fn in (mood_transform, _exponents, _soften):
        h.update(codeid.source(fn).encode())
    return h.hexdigest()[:12]


# ------------------------------------------------------------------ the transform

def _exponents(temperature: float, tint: float) -> np.ndarray:
    """Per-channel power exponents of the cast. A common exponent is solved (bisection, deterministic) so that mid-grey
    keeps its luma: a cast changes colour, not exposure."""
    e = np.array([2.0 ** (-TEMP_STRENGTH * temperature), 2.0 ** (TINT_STRENGTH * tint), 2.0 ** (TEMP_STRENGTH * temperature)])
    lo, hi = 0.5, 2.0
    for _ in range(60):
        q = 0.5 * (lo + hi)
        luma = float((0.5 ** (e * q)) @ LUMA)
        if luma > 0.5:       # too bright: a larger exponent darkens
            lo = q
        else:
            hi = q
    return e * (0.5 * (lo + hi))


def _soften(v: np.ndarray, amount: float) -> np.ndarray:
    """Pull the upper mid-tones down by a bump that is zero at the knee and at white, so white stays white. The slope of
    the bump is at most 4 * SOFT_PULL / (1 - SOFT_KNEE) = 0.16, so the curve stays monotonic."""
    t = np.clip((v - SOFT_KNEE) / (1.0 - SOFT_KNEE), 0.0, 1.0)
    return v - amount * SOFT_PULL * 4.0 * t * (1.0 - t)


def mood_transform(rgb: np.ndarray, p: MoodParams) -> np.ndarray:
    """Display-referred gamma-encoded Rec.709 RGB (0..1), the look's output, -> mood-graded RGB (0..1)."""
    from src.render import color

    v = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    if p.is_identity():
        return v
    lift, gamma, gain = np.array(p.lift), np.array(p.gamma), np.array(p.gain)
    v = v + lift * (1.0 - v)
    v = np.clip(v, 0.0, 1.0) ** (1.0 / gamma)
    v = v * gain
    h, sat, _ = color._rgb_to_hsv(v)
    held = (SKIN_PROTECT * color._window(h, 28.0, 34.0) * np.clip(sat * 4.0, 0.0, 1.0))[..., None]   # 0 off skin hues
    if p.temperature or p.tint:
        cast = v ** _exponents(p.temperature, p.tint)
        v = cast + (v - cast) * held
    if p.contrast:
        s = v * v * (3.0 - 2.0 * v)
        v = v + (s - v) * p.contrast
    if p.saturation != 1.0:
        y = (v @ LUMA)[..., None]
        v = y + (v - y) * (1.0 + (p.saturation - 1.0) * (1.0 - held))
    if p.highlight_softness:
        v = _soften(np.clip(v, 0.0, 1.0), p.highlight_softness)
    return np.clip(v, 0.0, 1.0)


# ------------------------------------------------------------------ chapters and shots

def chapter_moods(manifest) -> Dict[str, MoodParams]:
    """{chapter id: resolved mood} of the manifest chapters that have an effective mood."""
    out: Dict[str, MoodParams] = {}
    for c in getattr(manifest, "chapters", None) or []:
        p = resolve(getattr(c, "mood", None))
        if p is not None:
            out[c.id] = p
    return out


def clip_moods(storyboard, manifest) -> Dict[str, MoodParams]:
    """{clip id: mood} for every shot of a storyboard chapter whose manifest chapter has a mood. Cold-open and reprise
    shots belong to no chapter and keep the plain look. Empty when no chapter has a mood (or there is no manifest)."""
    by_chapter = chapter_moods(manifest) if manifest is not None else {}
    if not by_chapter:
        return {}
    return {clip.clip_id: by_chapter[chap.chapter_id]
            for chap in storyboard.chapters if chap.chapter_id in by_chapter for clip in chap.clips}
