"""Measuring a shot for the automatic correction (C1): frames, estimators, the choice of gains, and the cache.

See ``correction.py`` for the model. This module decides what the automatic correction of a shot is.

Frames
    A video is read at 8, 50 and 92 percent of its source range (start, middle, end), a photo as the developed still, at a
    long side of ``FRAME_SIDE`` pixels, and both are brought into the encoded working space (``render.working``) by the
    input transform of their source type. The estimators therefore see what the grade sees, one space for every source, and
    the measurement costs a few hundred milliseconds a shot.

White balance (the C8 neutral estimator, ``qa.colour``)
    Of the pixels in the mid-tone to bright code range (``NEUTRAL_LUMA``), the ``NEUTRAL_TAKE`` share with the least
    CIELAB chroma are the neutral candidates (a display-referred proxy of the source is used for the selection, so the
    look's own warmth does not bias it). Their median scene-linear colour gives the gains that would make them grey. The
    estimate is trusted in proportion to four things: how neutral the candidates really are (``NEUTRAL_OK`` to
    ``NEUTRAL_BAD`` median chroma), how tight they are, how well the frames agree, and how small the needed cast is (a
    ``CAST_OK`` to ``CAST_BAD`` log cast; a sunset is not a camera error). Skin is a second witness: where Vision finds a
    face the correction is backed off until the graded face hue does not move away from the 123 degree skin line.

Exposure
    The median of working-space luma against one target, pulled ``EV_PULL`` of the way and bounded to
    plus or minus ``EV_MAX`` stops, then held back so the graded frame does not clip (or crush) more than it did.

Every decision that weakens or removes a correction leaves a plain reason in the record. The result is cached per source,
range, look and estimator version (``record_key``) under ``<cache>/correction/`` and is what ``correction.resolve`` turns
into the shot's correction together with the manifest strength, the chapter's mood and the shot's manual grade.
"""
from __future__ import annotations

from src.core import codeid

import hashlib
import json
import logging
import os
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from src.render import color, correction as C, working as W

logger = logging.getLogger(__name__)

FRAME_SIDE = 512                  # long side of the measured frames
FRACTIONS = (0.08, 0.5, 0.92)     # where in a video's source range the frames are taken
SUBSAMPLE = 3                     # the graded-frame searches use every third pixel in both directions

# ---- white balance
NEUTRAL_OK = 6.0                  # median CIELAB chroma of the candidates up to which they count as neutral
NEUTRAL_BAD = 16.0                # ... and beyond which there is no neutral in the frame (a green meadow)
SPREAD_OK = 0.10                  # inter-quartile spread (log gain) of the candidates up to which they agree
SPREAD_BAD = 0.35
AGREE_OK = 0.04                   # largest difference between two frames' log gains up to which they agree
AGREE_BAD = 0.15
CAST_OK = 0.14                    # log cast (about 15 percent) up to which the estimate is taken at face value
CAST_BAD = 0.30                   # ... and beyond which the colour is taken to be the scene's (a sunset)
SKIN_MARGIN = 2.0                 # degrees the corrected face hue may drift from the line before the correction is backed off
SKIN_FINE = 8.0                   # degrees from the line within which the face is fine whatever it did
SKIN_STEPS = (1.0, 0.75, 0.5, 0.25, 0.0)

# ---- exposure
EV_PULL = 0.6                     # share of the way to the target the exposure goes
TARGET = 0.14                     # median working-space luma the exposure is pulled toward (one target: every source lands in the same space)
DARK_FLOOR = {"sdr": 0.015, "hlg": 0.0076}   # a median under this is a night scene, a dip or a lens cap: no brightening. Per source
# type, as before C9: photos and SDR video 0.015 of photo-linear light, HLG 0.010 of its scene light (0.010 ** 1.2 * HLG_TO_WORKING
# = 0.0076 in the working space, where the OOTF has darkened it)
SPREAD_EV = 1.0                   # frames of one shot that differ by more than this many stops (a pan, a fade) halve the exposure change
CLIP_CODE = 250.0 / 255.0         # graded luma at or above this is clipped (qa.colour.CLIP_CODE)
CRUSH_CODE = 6.0 / 255.0
CLIP_OK = 0.01                    # clipped share the exposure may bring a frame to
CRUSH_OK = 0.03
EV_STEP = 0.05

# ---- highlights (C6): the clip's tone curve
TONE_TARGET_CODE = 244.0 / 255.0  # the code the clip's p99.5 is brought to (C8 calls 250 clipped, so six codes of headroom)
TONE_AT_RISK = 0.03               # a clip gets a highlight curve when this share of its worst frame is clipped after exposure (C8 warns at 3 percent: ``qa.colour.CLIP_WARN``)
TONE_CLIP_OK = 0.01               # clipped share a curve must reach (the exposure guard's CLIP_OK); the strength is raised a step until it does
TONE_PERCENTILE = 99.5            # the statistic that must land under the target
TONE_FACE_MARGIN = 1.1            # the knee sits at least this far above the brightest skin (90th percentile of the face's inner box)

# ---- the domain the white-balance gates are expressed in. The estimator solves a gain in the working space (BT.2020), but its
# gates (CAST_OK/BAD, SPREAD_OK/BAD, AGREE_OK/BAD, the WB_MAX bound in correction.py, the QUANT_WB step) were calibrated on photo
# gains in Rec.709 linear light, where a red gain moves a neutral about 1.8 times as far as the same number does in BT.2020. They
# are therefore read in Rec.709 terms for photos and SDR video (the neutral is converted to 709 before its log ratios are taken,
# and a bounded or snapped 709 gain is converted back to the 2020 gain that gives the same neutral). HLG video was calibrated on
# 2020 gains (its scene light is 2020) and keeps that domain, so nothing about HLG moves.
def gate_matrix(hlg: bool) -> np.ndarray:
    return np.eye(3) if hlg else W.M_2020_TO_709


def to_gate_gain(wb: Sequence[float], hlg: bool) -> Tuple[float, float, float]:
    """The working-space gain ``wb`` as the red and blue ratios (green 1) it makes of a neutral grey in the gate domain. Grey-based on
    purpose: the conversion depends on the gain alone, never on the measured neutral, so a snapped gain (``quantise``) is a function of
    the snapped gate gain only and measurement noise cannot move a shot's cache key. For a warm neutral the 2020 gain it gives
    neutralises it to within about 0.4 percent on a 10 percent cast, under one step."""
    g = gate_matrix(hlg) @ np.asarray(wb, dtype=np.float64)
    return (float(g[0] / g[1]), 1.0, float(g[2] / g[1]))


def from_gate_gain(g: Sequence[float], hlg: bool) -> Tuple[float, float, float]:
    """Inverse of ``to_gate_gain``: the luma-normalised working-space gain that does to a neutral grey what the gate-domain gain ``g``
    (red and blue against green) does."""
    target = np.linalg.solve(gate_matrix(hlg), np.asarray(g, dtype=np.float64))
    out = C._norm_luma(np.maximum(target, 1e-9))
    return (float(out[0]), float(out[1]), float(out[2]))


# ---- quantisation: the correction is part of a shot's cache key and of its graded mezzanine's family, so it must not move with
# float noise or with a retrim that shifts the measured frames by a few pixels. Gains snap to 1 percent, exposure to 0.1 stop
# (toward zero, so the clip guard above still holds). Neighbouring shots of one source then usually share one family.
QUANT_WB = 0.01
QUANT_EV = 0.1


@dataclass
class FrameStat:
    median: float                         # working-space luma
    p99: float
    neutral: Optional[Tuple[float, float, float]]   # median working-space colour of the neutral candidates
    chroma: float                         # median CIELAB chroma of the candidates
    spread: float                         # inter-quartile range of their log red and blue gains, larger of the two
    candidates: int = 0
    p995: float = 0.0                     # C6: working-space luma 99.5th and 99.9th percentile
    p999: float = 0.0
    chan995: Tuple[float, float, float] = (0.0, 0.0, 0.0)   # per channel 99.5th percentile of working light
    above_clip: float = 0.0               # share of pixels whose luma is at or over the light the lattice clips at (``clip_light``); 0 without a look

    def to_json(self) -> dict:
        return {"median": round(self.median, 5), "p99": round(self.p99, 5),
                "neutral": None if self.neutral is None else [round(x, 5) for x in self.neutral],
                "chroma": round(self.chroma, 2), "spread": round(self.spread, 4), "candidates": self.candidates,
                "p995": round(self.p995, 5), "p999": round(self.p999, 5), "chan995": [round(x, 5) for x in self.chan995],
                "above_clip": round(self.above_clip, 5)}


# ------------------------------------------------------------------------------------------------ frames

def source_stat_key(path) -> str:
    st = Path(path).stat()
    return f"{Path(path).resolve()}|{st.st_size}|{int(st.st_mtime)}"


def frame_times(source_in: float, duration: float, speed: float = 1.0) -> List[float]:
    """Source times of the frames of a video shot: start, middle, end of its source range."""
    span = duration * speed
    return [source_in + f * span for f in FRACTIONS]


def read_video_frames(src: Path, times: Sequence[float], info: dict) -> List[np.ndarray]:
    """Float32 (H, W, 3) frames, upright, in the encoded working space: the signal the grade reads (full range, HLG or
    BT.709 coded) through the input transform of its source type."""
    from src.core import safety
    from src.render import orientation

    w0, h0 = info["width"], info["height"]
    k = FRAME_SIDE / max(w0, h0)
    w, h = max(2, int(round(w0 * k / 2)) * 2), max(2, int(round(h0 * k / 2)) * 2)
    matrix = "bt2020" if info["hlg"] else "bt709"
    vf = (f"{orientation.display_filter(info['rotation'])}scale={w}:{h}:flags=bicubic+accurate_rnd+full_chroma_int:"
          f"in_color_matrix={matrix}:in_range=tv:out_range=pc,format=rgb48le")
    out = []
    for t in times:
        r = safety.run(["ffmpeg", "-v", "error", "-noautorotate", "-ss", f"{max(t, 0.0):.3f}", "-i", str(src), "-frames:v", "1",
                        "-vf", vf, "-f", "rawvideo", "-"], capture_output=True)
        a = np.frombuffer(r.stdout, dtype="<u2")
        if r.returncode == 0 and a.size == w * h * 3:
            sig = a.reshape(h, w, 3).astype(np.float32) / 65535.0
            out.append((color.input_hlg(sig) if info["hlg"] else color.input_sdr(sig)).astype(np.float32))
    return out


# ------------------------------------------------------------------------------------------------ estimators

def proxy_codes(lin: np.ndarray) -> np.ndarray:
    """Working-space linear light as display-referred 8-bit codes, only to choose neutral candidates the way C8 does on the
    master: 2020 to 709, soft gamut compression and the display gamma, at the exposure the source was captured at (no render
    gain and no shoulder, so a bright sky or cloud stays inside the usable code range and mixes no channels)."""
    return 255.0 * color.capture_picture(lin)


def frame_stat(enc: np.ndarray, hlg: bool = False, look: Optional[str] = None) -> FrameStat:
    """The statistics of one encoded-working-space frame. ``look`` (C6): also the share of the frame at or over the light the lattice
    of that look clips at."""
    from src.qa import colour as Q

    lin = W.decode(enc.astype(np.float64))
    y = lin @ C.LUMA_2020
    med, p99 = float(np.median(y)), float(np.percentile(y, 99))
    hi = dict(p995=float(np.percentile(y, TONE_PERCENTILE)), p999=float(np.percentile(y, 99.9)),
              chan995=tuple(float(np.percentile(lin[..., c], TONE_PERCENTILE)) for c in range(3)),
              above_clip=0.0 if look is None else float((y >= clip_light(look)).mean()))
    step = Q.STEP
    sub = lin[::step, ::step].reshape(-1, 3)
    codes = proxy_codes(lin[::step, ::step]).reshape(-1, 3)
    ys = Q.luma(codes)
    usable = (ys >= Q.NEUTRAL_LUMA[0]) & (ys <= Q.NEUTRAL_LUMA[1])
    k = int(Q.NEUTRAL_TAKE * len(ys))
    if k < 20 or usable.sum() < k:
        return FrameStat(med, p99, None, 99.0, 1.0, int(usable.sum()), **hi)
    lab = Q.rgb_to_lab(codes)
    cand = np.flatnonzero(usable)
    c_star = np.hypot(lab[cand, 1], lab[cand, 2])
    pick = cand[np.argpartition(c_star, k - 1)[:k]]
    px = np.maximum(sub[pick], 1e-6)
    neutral = tuple(float(v) for v in np.median(px, axis=0))
    pg = px @ gate_matrix(hlg).T                 # the spread of the candidates is a gate: read in the gate domain
    lr, lb = np.log(np.maximum(pg[:, 1], 1e-6) / np.maximum(pg[:, 0], 1e-6)), np.log(np.maximum(pg[:, 1], 1e-6) / np.maximum(pg[:, 2], 1e-6))
    iqr = lambda v: float(np.percentile(v, 75) - np.percentile(v, 25))   # noqa: E731
    return FrameStat(med, p99, neutral, float(np.median(np.hypot(lab[pick, 1], lab[pick, 2]))), max(iqr(lr), iqr(lb)), int(usable.sum()), **hi)


def _ramp(x: float, ok: float, bad: float) -> float:
    """1 up to ``ok``, 0 from ``bad``, linear between."""
    return float(np.clip(1.0 - (x - ok) / (bad - ok), 0.0, 1.0))


def white_balance(stats: Sequence[FrameStat], hlg: bool = False) -> Tuple[Tuple[float, float, float], float, List[str]]:
    """(raw gains with green 1 in the gate domain, confidence 0..1, reasons) from the frames' neutral candidates. The gains are
    ratios of the neutral in Rec.709 terms for photos and SDR video and in BT.2020 terms for HLG (see ``gate_matrix``);
    ``from_gate_gain`` turns them into working-space gains."""
    good = [s for s in stats if s.neutral is not None]
    if not good:
        return (1.0, 1.0, 1.0), 0.0, ["no neutral pixels in any frame"]
    d = gate_matrix(hlg)
    neutrals = [d @ np.asarray(s.neutral, dtype=np.float64) for s in good]
    lg = np.array([[np.log(max(n[1], 1e-9) / max(n[0], 1e-9)), np.log(max(n[1], 1e-9) / max(n[2], 1e-9))] for n in neutrals])
    cast = np.median(lg, axis=0)
    disagree = float(np.max(np.abs(lg - cast))) if len(good) > 1 else 0.0
    chroma = float(np.median([s.chroma for s in good]))
    spread = float(np.median([s.spread for s in good]))
    mag = float(np.max(np.abs(cast)))
    parts = {"the candidates are not neutral": _ramp(chroma, NEUTRAL_OK, NEUTRAL_BAD),
             "the candidates are scattered": _ramp(spread, SPREAD_OK, SPREAD_BAD),
             "the frames disagree": _ramp(disagree, AGREE_OK, AGREE_BAD),
             "the cast is large, likely the scene's own colour": _ramp(mag, CAST_OK, CAST_BAD)}
    conf = float(np.prod(list(parts.values())))
    reasons = [f"white balance weakened: {why} ({v * 100:.0f} percent kept)" for why, v in parts.items() if v < 0.95]
    return (float(np.exp(cast[0])), 1.0, float(np.exp(cast[1]))), conf, reasons


# ------------------------------------------------------------------------------------------------ the graded frame

def graded(enc: np.ndarray, corr: Optional[C.Correction], look: str, output: str = C.DEFAULT_OUTPUT) -> np.ndarray:
    """What the render makes of these encoded-working-space pixels (any shape ending in 3): shaper, tone table (for an output that takes
    one), lattice of ``output``. Float 0..1."""
    x = np.asarray(enc, dtype=np.float32)
    if C.has_table(corr):
        x = C.apply_shaper(x, C.shaper_table(corr).astype(np.float32))
    if C.has_tone(corr, output):
        x = C.apply_tone_table(x, corr.tone)
    flat = np.ascontiguousarray(x.reshape(1, -1, 3), dtype=np.float32)
    return color._apply_lut_tetrahedral(flat, color._grade_lut(look, None, output)).reshape(x.shape)


def _shares(out: np.ndarray) -> Tuple[float, float]:
    y = out @ C.LUMA_709.astype(np.float32)
    return float((y >= CLIP_CODE).mean()), float((y <= CRUSH_CODE).mean())


def _worst_shares(samples: Sequence[np.ndarray], corr: Optional[C.Correction], look: str, output: str = C.DEFAULT_OUTPUT) -> Tuple[float, float]:
    cs = [_shares(graded(s, corr, look, output)) for s in samples]
    return max(c for c, _ in cs), max(r for _, r in cs)


def quantise(wb: Tuple[float, float, float], ev: float, hlg: Optional[bool] = None) -> Tuple[Tuple[float, float, float], float]:
    """White-balance gains snapped to ``QUANT_WB`` (red and blue against green, then luma-normalised) and exposure snapped
    toward zero to ``QUANT_EV``. With ``hlg`` given the snap is in the gate domain (Rec.709 steps for photos and SDR video, 2020 for
    HLG), so a step means what it meant before the working space; the snapped gate gain is converted back without reference to any
    measurement, so equal snapped gains are equal gains (and equal cache keys). Without it, in working-space terms."""
    if hlg is not None:
        g = to_gate_gain(wb, hlg)
        r, b = (round(g[i] / QUANT_WB) * QUANT_WB for i in (0, 2))
        n = np.asarray(from_gate_gain((r, 1.0, b), hlg))
    else:
        r, b = (round((wb[i] / wb[1]) / QUANT_WB) * QUANT_WB for i in (0, 2))
        n = C._norm_luma(np.array([r, 1.0, b]))
    q = float(np.sign(ev) * np.floor(abs(ev) / QUANT_EV + 1e-9) * QUANT_EV) + 0.0   # + 0.0: no negative zero in the records
    return (float(n[0]), float(n[1]), float(n[2])), q


def _gain_for(wb: Tuple[float, float, float], ev: float, tone: Optional[Tuple[float, float, float]] = None) -> C.Correction:
    """The correction of a white balance, an exposure and (C6) a highlight curve ``(knee, strength, lift)``."""
    return C.Correction(tuple(float(g * 2.0 ** ev) for g in wb), 1.0,    # type: ignore[arg-type]
                        W.Tone("highlight", tuple(float(x) for x in tone)) if tone is not None else W.Tone())


def hold_back(samples: Sequence[np.ndarray], wb, ev: float, look: str, step: float,
              tone_for: Optional[Callable[[Tuple[float, float, float], float], Optional[Tuple[float, float, float]]]] = None) -> Tuple[float, float, float]:
    """(exposure, clipped share before, crushed share before): ``ev`` walked toward zero in steps of ``step`` until brightening
    does not take the worst frame's clipped share above max(its share before, ``CLIP_OK``) or darkening its crushed share above
    max(its share before, ``CRUSH_OK``). With ``tone_for`` (C6, ``ToneChooser``) the frame is judged with the highlight curve the clip
    would get at that exposure, so a curve can take over the job of holding the highlights and the exposure may stay at its target."""
    clip0, crush0 = _worst_shares(samples, _gain_for(wb, 0.0), look)
    used = ev
    while abs(used) > 1e-9:
        clip, crush = _worst_shares(samples, _gain_for(wb, used, tone_for(wb, used) if tone_for else None), look)
        if used > 0 and clip <= max(clip0, CLIP_OK) + 0.002:
            break
        if used < 0 and crush <= max(crush0, CRUSH_OK) + 0.002:
            break
        used = used - np.sign(used) * step if abs(used) > step + 1e-9 else 0.0
    return float(used), clip0, crush0


# ------------------------------------------------------------------------------------------------ highlights (C6)

@lru_cache(maxsize=8)
def _neutral_ramp(look: str, look_fp: str, output: str = C.DEFAULT_OUTPUT) -> Tuple[np.ndarray, np.ndarray]:
    """(working light, graded luma 0..1) of a neutral ramp through the look's lattice for ``output``, with no correction: what the lattice
    does to a grey, which says where it clips. ``look_fp`` only keys the cache (a changed look is a different ramp)."""
    w = np.geomspace(0.01, 4.0, 800)
    e = W.encode(w)
    out = graded(np.repeat(e[:, None], 3, axis=1), None, look, output) @ C.LUMA_709.astype(np.float32)
    return w, np.maximum.accumulate(out.astype(np.float64))


def light_of_code(look: str, code: float, output: str = C.DEFAULT_OUTPUT) -> float:
    """The working light of a neutral that the lattice of ``output`` shows as luma ``code`` (0..1)."""
    w, out = _neutral_ramp(look, color.look_fingerprint(look), output)
    return float(np.interp(code, out, w))


def clip_light(look: str, output: str = C.DEFAULT_OUTPUT) -> float:
    """Working light at and above which the lattice shows a neutral clipped (graded luma at ``CLIP_CODE``, render gain included)."""
    return light_of_code(look, CLIP_CODE, output)


def target_light(look: str, output: str = C.DEFAULT_OUTPUT) -> float:
    """Working light the clip's p99.5 is brought to: the lattice shows it at ``TONE_TARGET_CODE``."""
    return light_of_code(look, TONE_TARGET_CODE, output)


def _grid_knee(k: float) -> float:
    """``k`` rounded up onto the knee grid: quarter stops above mid grey, so a measured knee is as stable as the other quantised values."""
    n = np.ceil(np.log2(max(k, 1e-6) / 0.18) / C.HL_KNEE_STEP - 1e-9)
    return round(float(0.18 * 2.0 ** (n * C.HL_KNEE_STEP)), 6)


def _ceil_step(x: float, step: float) -> float:
    return round(float(np.ceil(x / step - 1e-9) * step), 6)


def face_light(rgb8: np.ndarray, faces, look: str, output: str = C.DEFAULT_OUTPUT) -> Optional[float]:
    """Working light a neutral needs to be shown as bright as the brightest skin of the faces (90th percentile of the luma of the inner
    box of each face Vision found, the box C8 reads) in a graded 8-bit frame; None without a usable face."""
    from src.qa import colour as Q
    h, w = rgb8.shape[:2]
    hi: List[float] = []
    for f in faces:
        if f.confidence < Q.SKIN_MIN_CONF or f.area < Q.SKIN_MIN_AREA:
            continue
        x, y, fw, fh = f.box
        top = 1.0 - (y + fh)
        x0, x1 = max(int((x + fw * Q.SKIN_INNER[0]) * w), 0), min(int(np.ceil((x + fw * Q.SKIN_INNER[1]) * w)), w)
        y0, y1 = max(int((top + fh * Q.SKIN_INNER[2]) * h), 0), min(int(np.ceil((top + fh * Q.SKIN_INNER[3]) * h)), h)
        if x1 > x0 and y1 > y0 and (x1 - x0) * (y1 - y0) >= Q.SKIN_MIN_PIXELS:
            hi.append(float(np.percentile(Q.luma(rgb8[y0:y1, x0:x1].reshape(-1, 3)), 90)) / 255.0)
    return light_of_code(look, max(hi), output) if hi else None


class ToneChooser:
    """Chooses a clip's highlight curve for a white balance and an exposure (C6), and remembers the choice.

    The highlights are at risk when the worst frame has ``TONE_AT_RISK`` of its pixels clipped after exposure. Then the knee is the
    default (``HL_KNEE``, 0.75 stop over mid grey), or higher where a face would otherwise sit under the curve (``TONE_FACE_MARGIN`` over the
    brightest skin, from ``faces``, a function that is only called once and only when a curve is needed), and the strength is the
    one that brings the worst frame's 99.5th percentile of luma to ``target_light``:

        u = log2(light / knee);  u' = u / (1 + s * u)   so   s = 1 / log2(target / knee) - 1 / log2(p99.5 / knee)

    rounded up to ``HL_STRENGTH_STEP``, at most ``HL_STRENGTH_MAX``, then raised a step at a time until the clipped share is
    under ``TONE_CLIP_OK``. A clip that is not at risk, or whose highlights already fit, gets none (the key does not move)."""

    def __init__(self, stats: Sequence[FrameStat], samples: Sequence[np.ndarray], look: str, faces: Optional[Callable[[], Optional[float]]] = None,
                 output: str = C.DEFAULT_OUTPUT):
        if output not in W.TONE_OUTPUTS:
            raise ValueError(f"no tone chooser for the output {output!r}: its lattice is not one a curve was calibrated on (working.TONE_OUTPUTS)")
        self.stats, self.samples, self.look, self._faces, self.output = stats, samples, look, faces, output
        self._face: Tuple[bool, Optional[float]] = (False, None)
        self._memo: Dict[Tuple, Tuple[Optional[Tuple[float, float, float]], List[str]]] = {}

    def face_light(self) -> Optional[float]:
        if not self._face[0]:
            self._face = (True, self._faces() if self._faces else None)
        return self._face[1]

    def choose(self, wb, ev: float) -> Tuple[Optional[Tuple[float, float, float]], List[str]]:
        key = (tuple(round(float(g), 6) for g in wb), round(float(ev), 6))
        if key not in self._memo:
            self._memo[key] = self._choose(wb, ev)
        return self._memo[key]

    def __call__(self, wb, ev: float) -> Optional[Tuple[float, float, float]]:
        return self.choose(wb, ev)[0]

    def _choose(self, wb, ev: float) -> Tuple[Optional[Tuple[float, float, float]], List[str]]:
        before = _worst_shares(self.samples, _gain_for(wb, ev), self.look, self.output)[0]
        if before < TONE_AT_RISK:
            return None, []
        high = max(s.p995 for s in self.stats) * 2.0 ** ev
        target = target_light(self.look, self.output)
        if high <= target:
            return None, []
        knee = C.HL_KNEE
        fl = self.face_light()
        if fl is not None:
            knee = max(knee, _grid_knee(TONE_FACE_MARGIN * fl * 2.0 ** ev))
        if knee * 1.15 >= target:
            return None, ["highlights left alone: a face is as bright as the highlights, a curve over it would flatten the skin"]
        need = 1.0 / np.log2(target / knee) - 1.0 / np.log2(high / knee)
        s = min(_ceil_step(need, C.HL_STRENGTH_STEP), C.HL_STRENGTH_MAX)
        while True:
            share = _worst_shares(self.samples, _gain_for(wb, ev, (knee, s, 0.0)), self.look, self.output)[0]
            if share <= TONE_CLIP_OK or s >= C.HL_STRENGTH_MAX - 1e-9:
                break
            s = min(round(s + C.HL_STRENGTH_STEP, 6), C.HL_STRENGTH_MAX)
        why = (f"highlights eased: {before * 100:.0f} percent of the frame would clip, the roll-off (knee {knee:.2f}, strength {s:.2f}) brings it to "
               f"{share * 100:.1f} percent")
        if share > TONE_CLIP_OK:
            why += f" (held at the largest strength allowed, {C.HL_STRENGTH_MAX})"
        return (knee, s, 0.0), [why]


def exposure(stats: Sequence[FrameStat], samples: Sequence[np.ndarray], wb, look: str, hlg: bool = False,
             tone_for: Optional[Callable] = None) -> Tuple[float, List[str], dict]:
    """(stops, reasons, numbers) for the exposure of a shot. ``tone_for``: the highlight-curve chooser (C6), see ``hold_back``."""
    meds = np.array([s.median for s in stats])
    med = float(np.median(meds))
    reasons: List[str] = []
    if med < DARK_FLOOR["hlg" if hlg else "sdr"]:
        return 0.0, ["exposure left alone: the shot is very dark (night, a dip or a covered lens)"], {"median": med}
    raw = float(np.log2(TARGET / med))
    ev = float(np.clip(EV_PULL * raw, -C.EV_MAX, C.EV_MAX))
    if len(meds) > 1 and float(np.log2(max(meds.max(), 1e-6) / max(meds.min(), 1e-6))) > SPREAD_EV:
        ev *= 0.5
        reasons.append(f"exposure halved: the frames differ by more than {SPREAD_EV:.0f} stop")
    used, clip0, crush0 = hold_back(samples, wb, ev, look, EV_STEP, tone_for)
    if abs(used) < abs(ev) - 1e-6:
        reasons.append(f"exposure held back from {ev:+.2f} to {used:+.2f} EV so the frame does not clip or crush further")
    return float(used), reasons, {"median": med, "raw_ev": raw, "target_ev": ev, "clip0": clip0, "crush0": crush0}


# ------------------------------------------------------------------------------------------------ skin witness

def _face_hue(rgb8: np.ndarray, faces) -> Optional[float]:
    from src.qa import colour as Q
    hues = []
    for f in faces:
        if f.confidence < Q.SKIN_MIN_CONF or f.area < Q.SKIN_MIN_AREA:
            continue
        fc = Q.face_colour(rgb8, f)
        if fc is not None and fc.chroma >= Q.SKIN_MIN_CHROMA:
            hues.append(fc.hue_deg)
    if not hues:
        return None
    return float(np.degrees(np.arctan2(np.median(np.sin(np.radians(hues))), np.median(np.cos(np.radians(hues))))) % 360.0)


def detect_faces(rgb8: np.ndarray):
    """Vision face rectangles of an upright 8-bit frame ([] when Vision is not available)."""
    try:
        from PIL import Image
        from src.qa import vision
        if not vision.available():
            return []
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "f.png"
            Image.fromarray(rgb8, "RGB").save(p)
            return vision.faces_upright(p)
    except Exception as e:  # noqa: BLE001  a missing witness never blocks a render
        logger.debug("face detection failed: %s", e)
        return []


def skin_backoff(sig: np.ndarray, wb, ev: float, look: str) -> Tuple[float, List[str], dict]:
    """Share (0..1) of the white balance the faces in the frame allow: the largest of ``SKIN_STEPS`` whose graded face hue
    is no further from the skin line than before (``SKIN_MARGIN``) or at most ``SKIN_FINE`` off it."""
    from src.qa import colour as Q

    out0 = np.clip(np.rint(graded(sig, None, look) * 255.0), 0, 255).astype(np.uint8)
    faces = detect_faces(out0)
    h0 = _face_hue(out0, faces) if faces else None
    if h0 is None:
        return 1.0, [], {"faces": len(faces)}
    off = lambda h: abs((h - Q.SKIN_LINE_DEG + 180.0) % 360.0 - 180.0)   # noqa: E731
    chosen, hue1 = 0.0, h0
    for k in SKIN_STEPS:
        corr = _gain_for(C.power_wb(wb, k), ev)
        o = np.clip(np.rint(graded(sig, corr, look) * 255.0), 0, 255).astype(np.uint8)
        h = _face_hue(o, faces)
        if h is None or off(h) <= off(h0) + SKIN_MARGIN or off(h) <= SKIN_FINE:   # a face that cannot be measured is no evidence
            chosen, hue1 = k, (h if h is not None else h0)
            break
    info = {"faces": len(faces), "hue_before": round(h0, 1), "hue_after": round(hue1, 1)}
    if chosen < 1.0:
        return chosen, [f"white balance backed off to {chosen * 100:.0f} percent: it would move the face hue ({h0:.0f} degrees) away from the {Q.SKIN_LINE_DEG:.0f} degree skin line"], info
    return 1.0, [], info


# ------------------------------------------------------------------------------------------------ the record

def estimator_signature() -> str:
    """Hash of the estimator version, its constants and the code that decides, so tuning invalidates the cache by itself."""
    h = hashlib.sha256()
    h.update(f"{C.EST_VERSION}|{FRAME_SIDE}|{FRACTIONS}|{SUBSAMPLE}|{NEUTRAL_OK}|{NEUTRAL_BAD}|{SPREAD_OK}|{SPREAD_BAD}|{AGREE_OK}|{AGREE_BAD}|"
             f"{CAST_OK}|{CAST_BAD}|{SKIN_MARGIN}|{SKIN_FINE}|{SKIN_STEPS}|{QUANT_WB}|{QUANT_EV}|{EV_PULL}|"
             f"{SPREAD_EV}|{CLIP_OK}|{CRUSH_OK}|{EV_STEP}|{C.WB_MAX}|{C.EV_MAX}|{TARGET}|{sorted(DARK_FLOOR.items())}|{W.fingerprint()}|"
             f"{TONE_TARGET_CODE}|{TONE_AT_RISK}|{TONE_CLIP_OK}|{TONE_PERCENTILE}|{TONE_FACE_MARGIN}|"
             f"{C.HL_KNEE}|{C.HL_KNEE_STEP}|{C.HL_STRENGTH_STEP}|{C.HL_STRENGTH_MAX}|{C.DEFAULT_OUTPUT}|{sorted(W.TONE_OUTPUTS)}".encode())
    from src.qa import colour as Q
    h.update(f"{CLIP_CODE}|{CRUSH_CODE}|{Q.NEUTRAL_LUMA}|{Q.NEUTRAL_TAKE}|{Q.STEP}|{Q.SKIN_LINE_DEG}|{Q.SKIN_MIN_CHROMA}|{Q.SKIN_MIN_AREA}|"
             f"{Q.SKIN_MIN_CONF}|{Q.SKIN_MIN_PIXELS}|{Q.SKIN_INNER}|{Q.SKIN_LUMA_RANGE}".encode())
    for fn in (frame_stat, ToneChooser, face_light, light_of_code, clip_light, target_light, _neutral_ramp, _grid_knee, _ceil_step, _gain_for, W.highlight_curve, W.tone_table, C.apply_tone_table, C.has_tone, C.for_output, proxy_codes, white_balance, gate_matrix, to_gate_gain, from_gate_gain, exposure, hold_back, skin_backoff, graded, analyse, quantise, _ramp, _shares, _worst_shares,
               _face_hue, detect_faces, read_video_frames, frame_times, C.bounded_wb, C.power_wb, C._norm_luma, color.still_encoded,
               color._pil_encoded, color._array16_encoded, color._decode_rows, color._to_encoded, color.sdr_picture, Q.rgb_to_lab,
               Q.luma, Q.face_colour, Q.ycbcr):
        h.update(codeid.source(fn).encode())
    return h.hexdigest()[:12]


def record_key(src: Path, kind: str, source_in: float, duration: float, speed: float, look: str, extra: str = "") -> str:
    """Key of a shot's measurement record. ``extra`` is anything else that shapes the measured pixels (the RAW developer)."""
    h = hashlib.sha256()
    for p in (estimator_signature(), source_stat_key(src), kind, f"{source_in:.3f}", f"{duration:.4f}", f"{speed:.4f}", color.look_fingerprint(look), extra):
        h.update(str(p).encode())
        h.update(b"\x1f")
    return h.hexdigest()[:20]


def cache_path(cache_dir: Path, key: str) -> Path:
    return Path(cache_dir) / "correction" / f"{key}.json"


def load_record(cache_dir: Path, key: str) -> Optional[dict]:
    p = cache_path(cache_dir, key)
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def store_record(cache_dir: Path, key: str, rec: dict) -> None:
    p = cache_path(cache_dir, key)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f".{os.getpid()}.{threading.get_ident()}.part")
    tmp.write_text(json.dumps(rec, indent=1, sort_keys=True))
    tmp.replace(p)


def analyse(frames: Sequence[np.ndarray], look: str, faces: bool = True, hlg: bool = False) -> dict:
    """The full measurement of a shot from its encoded-working-space frames: per-frame statistics and the automatic correction
    (white balance, exposure and, C6, the highlight curve)."""
    stats = [frame_stat(f, hlg, look) for f in frames]
    if not stats:
        return {"auto": C.Auto(reasons=("no frame could be read",)).to_json(), "frames": []}
    raw, conf, reasons = white_balance(stats, hlg)
    wb_gate = C.power_wb(C.bounded_wb(raw), conf)      # bounded, then damped, in the gate domain
    wb = from_gate_gain(wb_gate, hlg)
    samples = [f[::SUBSAMPLE, ::SUBSAMPLE].reshape(-1, 3) for f in frames]
    mid = frames[len(frames) // 2]

    def faces_light() -> Optional[float]:
        out0 = np.clip(np.rint(graded(mid, None, look) * 255.0), 0, 255).astype(np.uint8)
        found = detect_faces(out0)
        return face_light(out0, found, look) if found else None
    chooser = ToneChooser(stats, samples, look, faces_light if faces else None)   # the curve, chosen for whatever exposure is tried
    ev, ev_reasons, ev_info = exposure(stats, samples, wb, look, hlg, chooser)
    info: dict = {}
    if faces and conf > 0.0 and any(abs(w - 1.0) > 1e-4 for w in wb):
        k, skin_reasons, info = skin_backoff(mid, wb, ev, look)
        if k < 1.0:
            wb = C.power_wb(wb, k)
            conf *= k
        reasons += skin_reasons
    wb, ev = quantise(wb, ev, hlg)
    ev = hold_back(samples, wb, ev, look, QUANT_EV, chooser)[0]   # the white balance changed (skin back-off, snap): hold the guard again
    tone, tone_reasons = chooser.choose(wb, ev)
    ev_plain = None
    if tone is not None and "target_ev" in ev_info:
        # the exposure the hold-back would choose without the curve (C1 before C6): what stays safe when a grade or an output takes the curve away
        plain = hold_back(samples, wb, quantise(wb, ev_info["target_ev"], hlg)[1], look, QUANT_EV)[0]
        lo, hi = sorted((0.0, ev))
        plain = float(min(max(plain, lo), hi))
        ev_plain = plain if abs(plain - ev) > 1e-9 else None
    final = C.Auto(wb, ev, conf, tuple(reasons + ev_reasons + tone_reasons), tone, ev_plain)
    before = _worst_shares(samples, _gain_for(wb, ev), look)
    after = _worst_shares(samples, _gain_for(wb, ev, tone), look)
    return {"auto": final.to_json(), "frames": [s.to_json() for s in stats], "raw_wb": [round(x, 5) for x in raw],
            "exposure": {k: round(v, 5) for k, v in ev_info.items()}, "skin": info,
            "highlights": {"p995": round(max(s.p995 for s in stats) * 2.0 ** ev, 5), "face_light": chooser.face_light(),
                           "clip_without_curve": round(before[0], 5), "crush_without_curve": round(before[1], 5)},
            "clip_after": round(after[0], 5), "crush_after": round(after[1], 5)}


def measure_clip(clip, look: str, cache_dir: Path, probe: Callable, load_still: Callable, measure: bool = True) -> Optional[C.Auto]:
    """The automatic correction of a timeline clip at full strength, from the cache or (when ``measure``) measured now.
    None when the record is missing and ``measure`` is false. ``probe(path)`` returns ``{width, height, hlg, rotation}``
    and ``load_still(path)`` the PIL image or developed RAW array of a photo."""
    from src.core.models import MediaType

    src = Path(clip.source_path)
    video = clip.media_type == MediaType.VIDEO
    from src.ingest import raw
    # a photo's measurement does not depend on how long it is shown; a RAW still depends on the developer
    key = record_key(src, "video" if video else "photo", clip.source_in_sec if video else 0.0, clip.duration_sec if video else 0.0,
                     clip.speed if video else 1.0, look, "" if video or not raw.is_raw(src) else raw.cache_signature(src))
    rec = load_record(cache_dir, key)
    if rec is None:
        if not measure:
            return None
        hlg = False
        if video:
            info = probe(src)
            hlg = bool(info["hlg"])
            frames = read_video_frames(src, frame_times(clip.source_in_sec, clip.duration_sec, clip.speed), info)
        else:
            frames = [color.still_encoded(load_still(src), FRAME_SIDE)]
        rec = analyse(frames, look, hlg=hlg)
        rec["source"] = src.name
        store_record(cache_dir, key, rec)
    return C.Auto.from_json(rec["auto"])


# ------------------------------------------------------------------------------------------------ a storyboard

def corrections_for(clips: Sequence, spec: C.CorrectionSpec, grades: Dict[str, C.Grade], moods: Set[str], look: str, cache_dir: Path,
                    probe: Callable, load_still: Callable, jobs: int = 3, measure: bool = True) -> Tuple[Dict[str, C.Correction], Set[str]]:
    """({clip id: correction} for the clips that have one, {clip ids whose measurement is missing and was not made}).

    ``moods``: ids of clips whose chapter has a mood. ``grades``: manual grades by asset id (then file name). Shots are
    measured in a pool of ``jobs`` threads; a measurement that fails leaves the shot uncorrected with a warning."""
    def grade_of(c) -> Optional[C.Grade]:
        for k in (getattr(c, "asset_id", None), Path(c.source_path).name):
            if k in grades:
                return grades[k]
        return None

    want_auto = spec.enabled and spec.strength > 0.0
    todo = [c for c in clips if want_auto and (grade_of(c) is None or grade_of(c).auto)]
    autos: Dict[str, Optional[C.Auto]] = {}
    missing: Set[str] = set()

    def one(c):
        try:
            return c.clip_id, measure_clip(c, look, cache_dir, probe, load_still, measure)
        except Exception as e:  # noqa: BLE001  an unreadable source is reported by the render itself
            logger.warning("correction: could not measure %s: %s", c.clip_id, e)
            return c.clip_id, None
    if todo:
        if measure:
            color.ensure_luts(look)   # built once here, not by every worker thread on a fresh checkout
            color._grade_lut(look)
        with ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
            for cid, a in ex.map(one, todo):
                autos[cid] = a
                if a is None and not measure:
                    missing.add(cid)
    out: Dict[str, C.Correction] = {}
    for c in clips:
        corr = C.resolve(autos.get(c.clip_id), spec, grade_of(c), mood=c.clip_id in moods)
        if corr is not None:
            out[c.clip_id] = corr
    return out, missing
