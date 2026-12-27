"""Correct first, then apply the look (C1): a per-shot technical correction that sits in front of the film look.

Every shot carries its own white balance and exposure errors. The correction removes them first, in the working space
(``working.py``: linear light, BT.2020 primaries, where they are simple multiplications), and the look and the chapter mood
then see pixels that already agree:

    source signal -> [input transform into the working space, log encoded]            (``working.py``, ``color.py``)
                  -> per-channel gain, then the per-clip tone-curve slot (C6)           (this module)
                  -> the lattice: render, the Atlantic look, the chapter mood, the output transform (``color.py``, ``mood.py``)
                  -> [saturation of a manual grade, a 3x3 matrix in the output encoding]

The correction is a *shaper*: a 1D lookup table per channel in the encoded working space, exactly "decode to linear,
multiply, apply the tone curve, re-encode". In the log encoding a gain is nearly a shift. It is applied between the input
transform and the lattice, by ffmpeg ``lut1d`` for video and by the same linear interpolation in numpy on the same table for
stills, so identical input gives identical output (``tests/test_correction.py``). The same table serves HLG video, SDR video
and every kind of still, because they all arrive in the working space. There is no per-shot 3D LUT: a 65^3 cube is 7 MB
of text and a minute of numpy to write, a shaper is 60 KB and a few milliseconds, and because the gain is per channel in
linear light the shaper is not an approximation of it.

The model
---------
``Correction.gain`` is three scene-linear multipliers (red, green, blue). They are the product of

* the white balance, three gains normalised to keep luma, bounded to ``WB_MAX`` (15 percent) per channel against green,
* the exposure, ``2 ** ev`` on all channels, bounded to ``EV_MAX`` (0.7 stops),
* a manual grade (``Grade``: exposure, temperature, tint), which is added on top and is not bound by the automatic limits.

``Correction.saturation`` (manual grade only) is a chroma multiplier around luma applied after the look.
``Correction.tone`` is the per-clip tone curve (C6, ``working.Tone``, the ``highlight`` curve of ``working.py``): chosen by the
measurement from the clip's highlights when they are at risk, moved by a manual ``highlights`` value, the identity otherwise.
A highlight that the gain pushes above white needs no knee here: the working space has two stops of headroom above photo white and the
lattice's shoulder rolls it off.

Where the numbers come from
---------------------------
``correction_measure.py`` measures each shot (a few frames, the C8 white-balance and exposure estimators) and stores the
result per source, range and estimator version under ``<cache>/correction/``. ``resolve`` turns that record, the manifest's
``correction:`` setting, the chapter's mood and the shot's manual grade into the ``Correction`` the render applies.

Manifest and decisions
----------------------
    correction: {enabled: true, strength: 1.0}      # project level; strength 0..1 scales the automatic part

    assets.<asset id>.grade: {exposure_ev: 0.3, temperature: -0.2, tint: 0.0, saturation: 1.1, look_strength: 1.0,
                              highlights: 0.0, auto: true}   # review/decisions.json or edit.sqlite, see editorial.decisions

A manual grade is an adjustment on top of the automatic correction. ``auto: false`` turns the automatic part off for that
shot so the grade is the whole correction (what a later reference-matching step, C2, will also do: it replaces ``auto``).
The grade applies whether or not the project's automatic correction is enabled, because it is a human decision.
``look_strength`` is stored and validated but not applied yet: blending the look needs the input transform as a table of
its own, which would move every shot's key.
"""
from __future__ import annotations

from src.core import codeid

import hashlib
import os
import threading
import dataclasses
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from src.render import working as W

Triple = Tuple[float, float, float]

EST_VERSION = 3            # bump when what the measurement stores or how the automatic correction is chosen changes
SHAPER_SIZE = 2048          # entries per channel of the 1D table (over the encoded working space, about 0.005 stops each)
WB_MAX = 0.15               # automatic white balance: the largest gain change of red or blue against green
EV_MAX = 0.7                # automatic exposure: stops either way
MOOD_WB_FACTOR = 0.5        # share of the automatic white balance a shot of a chapter with a mood keeps (exposure keeps all of it)
TEMP_GAIN = 0.20            # manual temperature +-1: red gain 1.2 ** t, blue gain 1.2 ** -t
TINT_GAIN = 0.15            # manual tint +-1: green gain 1.15 ** -t (plus is magenta)
GRADE_CAPS = {"exposure_ev": (-2.0, 2.0), "temperature": (-1.0, 1.0), "tint": (-1.0, 1.0), "saturation": (0.5, 1.5),
              "look_strength": (0.0, 1.0), "highlights": (-1.0, 1.0)}
HL_KNEE = round(0.18 * 2.0 ** 0.75, 6)   # default knee of the highlight curve (C6): 0.75 stop above mid grey (0.18), working light 0.303
HL_KNEE_STEP = 0.25              # the knee sits on a grid of quarter stops above mid grey (a chosen knee is quantised like the rest)
HL_STRENGTH_STEP = 0.05          # the automatic strength is quantised to this (rounded up, so the headroom asked for is kept)
HL_STRENGTH_MAX = 0.6            # largest automatic strength: the whole highlight range settles under 1 / 0.6 = 1.7 stops over the knee
HL_STRENGTH_MAX_MANUAL = 1.0     # what a manual grade may reach (one stop over the knee is the ceiling)
HL_STRENGTH_MIN = -0.10          # a manual grade may also expand the highlights a little (keeps the curve monotone to 10 stops over the knee)
HL_RANGE = 0.6                   # manual highlights -1..1 moves the strength by -+ this much
DEFAULT_OUTPUT = "sdr709"          # the output a correction is resolved and keyed for unless told otherwise (``color.DEFAULT_OUTPUT``)
HL_LIFT_MAX = 1.0                # the curve's shadow lift (a manual or future control, never chosen automatically): at most doubles the deepest shadows
LUMA_709 = W.LUMA_709
LUMA_2020 = W.LUMA_2020      # the weights of the working space: a gain normalised to keep luma keeps this luma


# ------------------------------------------------------------------------------------------------ settings

class CorrectionSpec(BaseModel):
    """``correction:`` of the project in story.yaml. ``enabled: false`` or strength 0 means no automatic correction."""
    model_config = ConfigDict(extra="forbid")
    enabled: bool = True
    strength: float = Field(default=1.0, ge=0.0, le=1.0)
    camera_match: float = Field(default=0.0, ge=0.0, le=1.0)   # C2: strength 0..1 of the match between the two phones; off by default (after C1 the phones measured within about 1 percent; the first bind costs a cold decode)


class CameraMatchSpec(BaseModel):
    """``camera_match:`` of a chapter in story.yaml: which asset is the chapter's colour reference for the camera match (C2).
    Without it the reference is chosen automatically (``camera_match.choose_references``); ``enabled: false`` leaves the
    chapter's shots out of the match."""
    model_config = ConfigDict(extra="forbid")
    reference: Optional[str] = None
    enabled: bool = True


class Grade(BaseModel):
    """``assets.<id>.grade`` of the decisions: what the Grade tab (C7) writes for one shot. All values are neutral at their
    default. Outside the caps is an error, never a silent clamp."""
    model_config = ConfigDict(extra="forbid")
    exposure_ev: float = Field(default=0.0, ge=GRADE_CAPS["exposure_ev"][0], le=GRADE_CAPS["exposure_ev"][1])
    temperature: float = Field(default=0.0, ge=-1.0, le=1.0)
    tint: float = Field(default=0.0, ge=-1.0, le=1.0)
    saturation: float = Field(default=1.0, ge=GRADE_CAPS["saturation"][0], le=GRADE_CAPS["saturation"][1])
    look_strength: float = Field(default=1.0, ge=0.0, le=1.0)    # stored, not applied yet (see the module docstring)
    highlights: float = Field(default=0.0, ge=-1.0, le=1.0)      # C6: minus recovers highlights (a stronger roll-off), plus lets them go
    auto: bool = True                                            # false: the automatic correction is off for this shot

    def is_neutral(self) -> bool:
        return self == Grade()


def settings(manifest) -> CorrectionSpec:
    """The project's correction settings; a manifest without a ``correction:`` section uses ``DEFAULT_SPEC``."""
    spec = getattr(manifest, "correction", None)
    return spec if spec is not None else DEFAULT_SPEC


DEFAULT_SPEC = CorrectionSpec(enabled=True, strength=1.0)   # on by default


# ------------------------------------------------------------------------------------------------ the model

@dataclass(frozen=True)
class Auto:
    """What the measurement chose for a shot at full strength, before the manifest strength, the mood and any grade."""
    wb: Triple = (1.0, 1.0, 1.0)      # luma-normalised white-balance gains
    ev: float = 0.0
    confidence: float = 0.0           # 0..1, how far the white balance was trusted
    reasons: Tuple[str, ...] = ()     # plain-language notes: why it is weak, off or limited
    tone: Optional[Triple] = None     # C6: (knee, strength, lift) of the clip's highlight curve, None for none (measured on the default output's lattice)
    ev_plain: Optional[float] = None  # C6: the exposure the hold-back chooses without the curve; ``ev`` assumes the curve holds the highlights, this is
    # what stays safe when a grade or an output takes the curve away. None when it equals ``ev`` (no curve, or the curve changed nothing)

    def to_json(self) -> dict:
        d = {"wb": [round(x, 6) for x in self.wb], "ev": round(self.ev, 4), "confidence": round(self.confidence, 3),
             "reasons": list(self.reasons)}
        if self.tone is not None:
            d["tone"] = [round(x, 6) for x in self.tone]
        if self.ev_plain is not None:
            d["ev_plain"] = round(self.ev_plain, 4)
        return d

    @staticmethod
    def from_json(d: dict) -> "Auto":
        tone = tuple(float(x) for x in d["tone"]) if d.get("tone") else None
        plain = float(d["ev_plain"]) if d.get("ev_plain") is not None else None
        return Auto(tuple(float(x) for x in d["wb"]), float(d["ev"]), float(d.get("confidence", 0.0)), tuple(d.get("reasons", ())), tone, plain)  # type: ignore[arg-type]


@dataclass(frozen=True)
class Correction:
    """The resolved correction of one shot: per-channel working-space gains, a manual saturation and the tone-curve slot (C6)."""
    gain: Triple = (1.0, 1.0, 1.0)
    saturation: float = 1.0
    tone: W.Tone = field(default_factory=W.Tone)    # the clip's highlight curve (C6), the identity for a clip without one

    def is_identity(self) -> bool:
        return self.signature() == Correction().signature()

    def signature(self) -> str:
        """Values rounded to 5 places, so float noise never moves a cache key. A tone curve adds to it only when there is one."""
        parts = [str(np.round(np.asarray(self.gain, dtype=np.float64), 5).tolist()), str(round(float(self.saturation), 5))]
        if not self.tone.is_identity():
            parts.append("tone=" + self.tone.signature())
        return "|".join(parts)

    @property
    def ev(self) -> float:
        """The overall exposure the gains amount to, in stops (luma-weighted)."""
        return float(np.log2(float(np.dot(LUMA_2020, self.gain))))


def has_table(corr: Optional[Correction]) -> bool:
    """Does this correction need a 1D shaper (a gain other than one)? The same rounding as ``signature`` (5 places), so a correction with
    no other part that ``is_identity`` never has a table. The tone curve is not in the shaper: it is a table of its own (``has_tone``)."""
    return corr is not None and bool(np.any(np.round(np.asarray(corr.gain, dtype=np.float64), 5) != 1.0))


def has_tone(corr: Optional[Correction], output: str = DEFAULT_OUTPUT) -> bool:
    """Does this correction need a tone table for ``output``? Only an output whose lattice a curve was chosen on (``working.TONE_OUTPUTS``)
    takes one; for any other output (an HDR master, O2) the tone is the identity."""
    return corr is not None and not corr.tone.is_identity() and output in W.TONE_OUTPUTS


def for_output(corr: Optional[Correction], output: str = DEFAULT_OUTPUT) -> Optional[Correction]:
    """The correction as ``output`` applies it: the same gains and saturation (they are shared by every output) and the tone only where the
    output has a chooser. A correction that is only a tone is the identity for the others."""
    if corr is None or corr.tone.is_identity() or output in W.TONE_OUTPUTS:
        return corr
    return dataclasses.replace(corr, tone=W.Tone())


def _norm_luma(g: np.ndarray) -> np.ndarray:
    return g / float(np.dot(LUMA_2020, g))


def bounded_wb(g: Triple, limit: float = WB_MAX) -> Triple:
    """White-balance gains with green fixed at 1, red and blue held within ``limit`` of it, then luma-normalised."""
    r = float(np.clip(g[0] / g[1], 1.0 / (1.0 + limit), 1.0 + limit))
    b = float(np.clip(g[2] / g[1], 1.0 / (1.0 + limit), 1.0 + limit))
    n = _norm_luma(np.array([r, 1.0, b]))
    return (float(n[0]), float(n[1]), float(n[2]))


def power_wb(wb: Triple, p: float) -> Triple:
    """``wb ** p`` (p = strength times confidence) renormalised, so half strength is half the cast removed."""
    if p <= 0.0:
        return (1.0, 1.0, 1.0)
    n = _norm_luma(np.power(np.asarray(wb, dtype=np.float64), p))
    return (float(n[0]), float(n[1]), float(n[2]))


def manual_wb(temperature: float, tint: float) -> Triple:
    g = np.array([(1.0 + TEMP_GAIN) ** temperature, (1.0 + TINT_GAIN) ** (-tint), (1.0 + TEMP_GAIN) ** (-temperature)])
    n = _norm_luma(g)
    return (float(n[0]), float(n[1]), float(n[2]))


def highlight_tone(auto_tone: Optional[Triple], strength: float = 1.0, highlights: float = 0.0) -> W.Tone:
    """The clip's tone curve from the measured one (``auto_tone``, scaled by the project strength) and a manual ``highlights``
    value (-1..1: minus adds roll-off, plus takes it away). The identity when nothing is left of either. The knee is the measured
    one, or the default when only the manual control is in use. Plus never takes a measured curve past zero (it would clip more than
    C1 did); on a clip with no measured curve it opens the highlights a little, down to ``HL_STRENGTH_MIN``."""
    knee, s, lift = auto_tone if auto_tone is not None else (HL_KNEE, 0.0, 0.0)
    measured = s > 0.0
    s, lift = s * strength, lift * strength
    if highlights:
        s = s - highlights * HL_RANGE
    s = float(np.clip(s, 0.0 if measured else HL_STRENGTH_MIN, HL_STRENGTH_MAX_MANUAL))
    lift = float(np.clip(lift, 0.0, HL_LIFT_MAX))
    if abs(s) < 1e-9 and lift < 1e-9:
        return W.Tone()
    return W.Tone("highlight", (round(float(knee), 6), round(s, 6), round(float(lift), 6)))


def resolve(auto: Optional[Auto], spec: Optional[CorrectionSpec] = None, grade: Optional[Grade] = None, mood: bool = False,
            tone: Optional[W.Tone] = None, output: str = DEFAULT_OUTPUT) -> Optional[Correction]:
    """The correction a shot is rendered with, or None for none (the key and the picture are then exactly what they were
    before corrections existed).

    ``auto``: the measured automatic correction (None when it is not available). ``spec``: the project setting.
    ``grade``: the shot's manual grade. ``mood``: the shot's chapter has a mood, which keeps half the white balance (the tone
    curve is technical and keeps all of it). ``tone``: a tone curve to use instead of the measured one and the grade's
    ``highlights`` (None for those). ``output``: the delivery the correction is for; an output without a tone chooser
    (``working.TONE_OUTPUTS``) gets the identity tone and the same gains as every other output: the exposure is a property of the shot
    and the grade, not of the output (an HDR master's own shoulder holds the highlights, so it needs neither the curve nor a lower exposure).

    The measured exposure assumes the curve holds the highlights (C1's hold-back would have kept it lower). Where a grade's ``highlights``
    takes part of the curve away, the exposure moves back toward ``auto.ev_plain`` by the same share, so removing the curve from the
    picture never leaves a raised exposure with nothing to catch the highlights. The share is taken from the grade alone, before
    ``for_output`` strips the tone."""
    spec = spec or DEFAULT_SPEC
    gain = np.ones(3)
    ev = 0.0
    sat = 1.0
    auto_tone: Optional[Triple] = None
    auto_ev = 0.0
    use_auto = auto is not None and spec.enabled and spec.strength > 0.0 and (grade is None or grade.auto)
    if use_auto:
        assert auto is not None
        share = spec.strength * (MOOD_WB_FACTOR if mood else 1.0)
        gain = gain * np.asarray(power_wb(auto.wb, share))
        auto_ev = auto.ev
        auto_tone = auto.tone
    hl = 0.0
    if grade is not None and not grade.is_neutral():
        gain = gain * np.asarray(manual_wb(grade.temperature, grade.tint))
        ev += grade.exposure_ev
        sat = grade.saturation
        hl = grade.highlights
    if tone is None:
        tone = highlight_tone(auto_tone, spec.strength if use_auto else 1.0, hl)
    if use_auto and auto is not None and auto.tone is not None and auto.ev_plain is not None and auto.tone[1] > 0.0:
        applied = tone.params[1] if (not tone.is_identity() and tone.name == "highlight") else 0.0   # before ``for_output``: an output's own policy never moves the exposure
        kept = float(np.clip(applied / (auto.tone[1] * spec.strength), 0.0, 1.0))
        auto_ev = auto.ev_plain + kept * (auto.ev - auto.ev_plain)
    ev += auto_ev * (spec.strength if use_auto else 0.0)
    gain = gain * 2.0 ** ev
    c = for_output(Correction((float(gain[0]), float(gain[1]), float(gain[2])), float(sat), tone), output)
    return None if c is None or c.is_identity() else c


# ------------------------------------------------------------------------------------------------ shaper

def shaper_table(corr: Correction, n: int = SHAPER_SIZE) -> np.ndarray:
    """(n, 3) float64 table: row i holds, for each channel, the output for input i / (n - 1), both in the encoded working
    space: decode to linear, multiply by the channel's gain, encode. A gain of 1 gives the identity table (up to float rounding).
    The tone curve is not here (it mixes channels): it is the tone table, ``tone_table`` in ``working``."""
    x = np.linspace(0.0, 1.0, n)
    lin = W.decode(x)
    cols = [W.encode(lin * g) for g in corr.gain]
    return np.clip(np.stack(cols, axis=-1), 0.0, 1.0)


def _curve_source(tone: W.Tone) -> str:
    curve = W.TONE_CURVES.get(tone.name)   # the curve's own code: a retuned C6 curve moves the keys of the shots that use it
    if curve is None or tone.is_identity():
        return ""
    try:
        return codeid.source(curve)
    except (OSError, TypeError):
        return getattr(curve, "__qualname__", repr(curve))


def fingerprint(corr: Optional[Correction], output: str = DEFAULT_OUTPUT) -> Optional[str]:
    """Hash of the resolved gains, saturation and (for an output that takes one) tone curve and of the code that turns them into pixels
    (for cache keys). None for no correction. A tone adds its output's name: the curve was chosen on that output's lattice and has its
    own table. For an output without a tone the fingerprint is the one of the correction without it, so the gains stay shared."""
    corr = for_output(corr, output)
    if corr is None or corr.is_identity():
        return None
    h = hashlib.sha256()
    h.update(corr.signature().encode())
    h.update(f"{SHAPER_SIZE}|{W.fingerprint()}".encode())
    for fn in (shaper_table, saturation_matrix, video_filters, has_table, has_tone, for_output, apply_shaper):
        h.update(codeid.source(fn).encode())
    if has_tone(corr, output):
        h.update(f"|tone-output={output}|{W.TONE_TABLE_SIZE}".encode())
        h.update(codeid.source(W.tone_table).encode())
        h.update(_curve_source(corr.tone).encode())
    return h.hexdigest()[:12]


def gain_fingerprint(corr: Correction) -> str:
    """Hash of the gains alone and the code that makes the shaper table: names the shaper file, which is shared by every output and
    by every tone (two clips with the same gains and different curves read one shaper)."""
    h = hashlib.sha256()
    h.update(str(np.round(np.asarray(corr.gain, dtype=np.float64), 5).tolist()).encode())
    h.update(f"{SHAPER_SIZE}|{W.fingerprint()}".encode())
    for fn in (shaper_table, apply_shaper):
        h.update(codeid.source(fn).encode())
    return h.hexdigest()[:12]


def tone_fingerprint(tone: W.Tone) -> str:
    """Hash of a tone curve's numbers and code and of the code that tabulates it: names its table file."""
    h = hashlib.sha256()
    h.update(f"{tone.signature()}|{W.TONE_TABLE_SIZE}|{W.fingerprint()}".encode())
    h.update(codeid.source(W.tone_table).encode())
    h.update(_curve_source(tone).encode())
    return h.hexdigest()[:12]


def shaper_dir() -> Path:
    from src.render import color
    return color.LUT_DIR / "shapers"


def shaper_path(corr: Correction) -> Path:
    """``work_<working-space fingerprint>_<gain fingerprint>.cube``: both are in the name, so ``movie-maker clean`` can tell a shaper
    of an older working space (stale) from one a current shot still names."""
    return shaper_dir() / f"work_{W.fingerprint()}_{gain_fingerprint(corr)}.cube"


def tone_path(corr: Correction, output: str = DEFAULT_OUTPUT) -> Path:
    """``tone_<working-space fingerprint>_<output>_<tone fingerprint>.cube``, beside the shapers: the output is in the name because the curve
    was chosen on that output's lattice, and a table of one output is never read for another."""
    return shaper_dir() / f"tone_{W.fingerprint()}_{output}_{tone_fingerprint(corr.tone)}.cube"


_write_lock = threading.Lock()


def ensure_shaper(corr: Correction) -> Path:
    """Path of the 1D .cube for this correction, written on first use (under a temporary name and renamed, so a render never
    reads half a table). One table serves every source kind: they all arrive in the working space."""
    if not has_table(corr):
        raise ValueError("a correction with no gain has no shaper")
    p = shaper_path(corr)
    if p.exists():
        return p
    tab = shaper_table(corr)
    lines = [f'TITLE "shaper {gain_fingerprint(corr)}"', f"LUT_1D_SIZE {len(tab)}", "DOMAIN_MIN 0.0 0.0 0.0", "DOMAIN_MAX 1.0 1.0 1.0", ""]
    lines += [f"{r:.7f} {g:.7f} {b:.7f}" for r, g, b in tab]
    with _write_lock:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".{os.getpid()}.{threading.get_ident()}.part")
        try:
            tmp.write_text("\n".join(lines) + "\n")
            tmp.replace(p)
        finally:
            tmp.unlink(missing_ok=True)   # a write that threw leaves no half table behind
    return p


@lru_cache(maxsize=64)
def read_shaper(path: str) -> np.ndarray:
    """The (n, 3) float32 table of a shaper file, exactly as ffmpeg's ``lut1d`` reads it."""
    rows = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "TITLE", "DOMAIN", "LUT_1D_SIZE")):
            continue
        rows.append([float(x) for x in line.split()])
    return np.asarray(rows, dtype=np.float32)


def ensure_tone(corr: Correction, output: str = DEFAULT_OUTPUT) -> Path:
    """Path of the 3D .cube of this correction's tone curve for ``output``, written on first use (under a temporary name and renamed)."""
    if not has_tone(corr, output):
        raise ValueError(f"this correction has no tone curve for the output {output!r}")
    p = tone_path(corr, output)
    if p.exists():
        return p
    from src.render import color
    table = W.tone_table(corr.tone)
    with _write_lock:
        color._write_atomic(p, table.reshape(-1, 3), f"tone {tone_fingerprint(corr.tone)} for {output}", W.TONE_TABLE_SIZE)
    return p


@lru_cache(maxsize=64)
def read_tone(path: str) -> np.ndarray:
    """The (n, n, n, 3) table of a tone file, indexed [b][g][r] as ffmpeg's ``lut3d`` and ``color.apply_lut`` read it."""
    from src.render import color
    return color.read_cube(Path(path))


def apply_tone_table(x: np.ndarray, tone: W.Tone) -> np.ndarray:
    """(..., 3) encoded working space through the tone table with the lattice's tetrahedral interpolation, in memory (the table that
    ``ensure_tone`` writes, without the file): what C1's measurement judges a clip with."""
    from src.render import color
    flat = np.ascontiguousarray(np.asarray(x, dtype=np.float32).reshape(1, -1, 3))
    return color._apply_lut_tetrahedral(flat, W.tone_table(tone)).reshape(np.shape(x))


def apply_shaper(sig: np.ndarray, table: np.ndarray) -> np.ndarray:
    """(…, 3) source signal through the table with linear interpolation, the same arithmetic as ``lut1d interp=linear``."""
    x = np.clip(np.asarray(sig, dtype=np.float32), 0.0, 1.0) * np.float32(len(table) - 1)
    i0 = np.minimum(x.astype(np.int32), len(table) - 2)
    f = x - i0
    out = np.empty_like(x)
    for c in range(3):
        col = table[:, c]
        out[..., c] = col[i0[..., c]] * (1.0 - f[..., c]) + col[i0[..., c] + 1] * f[..., c]
    return out


def saturation_matrix(s: float) -> np.ndarray:
    """3x3 matrix (rows = output channel) of ``y + s * (c - y)``: the saturation of a manual grade, linear in the output
    encoding, so ffmpeg ``colorchannelmixer`` and numpy compute the same thing."""
    return s * np.eye(3) + (1.0 - s) * np.outer(np.ones(3), LUMA_709)


def apply_saturation(rgb: np.ndarray, s: float) -> np.ndarray:
    if s == 1.0:
        return rgb
    m = saturation_matrix(s).astype(np.float32)
    return np.clip(rgb @ m.T, 0.0, 1.0)


def video_filters(corr: Optional[Correction], build_files: bool = True, output: str = DEFAULT_OUTPUT) -> Tuple[str, str]:
    """(filter before the lattice, filter after it) for ffmpeg, each empty or ending with a comma: before it the 1D shaper (a gain) and
    then the tone table (a 3D lookup, only for an output that takes a tone); after it the manual saturation. ``build_files`` false
    names the files without writing them (a cache key or a clean-up only needs the text)."""
    corr = for_output(corr, output)
    if corr is None:
        return "", ""
    pre = ""
    from src.render import color
    if has_table(corr):
        pre += f"lut1d=file='{color._ff_path(ensure_shaper(corr) if build_files else shaper_path(corr))}':interp=linear,"
    if has_tone(corr, output):
        pre += f"lut3d=file='{color._ff_path(ensure_tone(corr, output) if build_files else tone_path(corr, output))}':interp=tetrahedral,"
    post = ""
    if corr.saturation != 1.0:
        m = saturation_matrix(corr.saturation)
        names = ("rr", "rg", "rb", "gr", "gg", "gb", "br", "bg", "bb")
        post = "colorchannelmixer=" + ":".join(f"{n}={m[i // 3][i % 3]:.7f}" for i, n in enumerate(names)) + ","
    return pre, post


def key_part(corr: Optional[Correction], output: str = DEFAULT_OUTPUT) -> Tuple[str, ...]:
    """What a shot's cache key adds for its correction: nothing without one."""
    fp = fingerprint(corr, output)
    return () if fp is None else ("corr", fp)


# ------------------------------------------------------------------------------------------------ describing

def describe(corr: Optional[Correction]) -> str:
    """One plain line, for logs and the report."""
    if corr is None:
        return "no correction"
    g = np.asarray(corr.gain) / float(np.dot(LUMA_2020, corr.gain))
    bits = [f"exposure {corr.ev:+.2f} EV", f"red {g[0] / g[1]:.3f} blue {g[2] / g[1]:.3f} against green"]
    if corr.saturation != 1.0:
        bits.append(f"saturation {corr.saturation:.2f}")
    if not corr.tone.is_identity() and corr.tone.name == "highlight":
        knee, s, lift = corr.tone.params
        if s:
            bits.append(f"highlights {'eased' if s > 0 else 'opened'} from {knee:.2f} (strength {s:.2f})")
        if lift:
            bits.append(f"shadows lifted {lift:.2f}")
    return ", ".join(bits)


def grade_from_dict(d: Optional[dict]) -> Optional[Grade]:
    """A decisions ``grade`` value as a ``Grade`` (None for none); raises ``ValueError`` outside the caps or on unknown keys."""
    if not d:
        return None
    return Grade.model_validate(d)
