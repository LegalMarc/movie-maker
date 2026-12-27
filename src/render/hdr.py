"""The HDR output (O2): an HLG BT.2020 master graded from the same working space as the SDR one.

Why HLG and not PQ
------------------
The sources are HLG (every iPhone video of the archive), Apple TV, the iPhone and a Mac with an XDR display play HLG with no
metadata, and an HLG master degrades gracefully on a screen that cannot show it. PQ would need a per-display tone map and static
metadata that this ffmpeg (no zscale, no libplacebo) cannot make faithfully. The registry holds any number of outputs, so a PQ entry
is one more ``Output`` (its ``picture`` is this one, its ``encode`` the ST 2084 curve), a tag set and a delivery preset.

The picture state
-----------------
The look (``color.atlantic_look``) and the chapter moods are defined on display-referred, gamma 2.2 encoded Rec.709 values from 0
to 1. The HDR output keeps that domain and extends it upward instead of re-expressing the look:

* the grade works in the SDR master's unit of light: 1.0 is the white of the SDR master. The grade itself (render, look, mood)
  is the SDR grade, so the shape of the picture is the SDR master's;
* the render is the SDR render (gain, 2020 to 709, soft gamut compression, the same slope-1 line up to ``KNEE``) with a long
  shoulder: where the SDR one folds everything above ``KNEE`` into 0.5 more of range, this one rolls off toward ``PEAK_NITS``
  (1000 nits). Below ``KNEE`` the grade has the same light as the SDR master;
* the look and the mood run on the picture divided by ``m = max(1, largest channel)``, and the result is multiplied by ``m``
  again (``extended``). A pixel inside the SDR range is graded exactly as in the SDR master; a highlight keeps its hue and
  saturation as the look would make them at diffuse white and carries its excess over 1.0 unchanged.

The HLG encode takes the graded picture to display light on BT.2020 (1.0 SDR white = 203/1000 of the HLG peak), the inverse of the
BT.2100 OOTF at a 1000 nit display (system gamma 1.2) and the HLG OETF. ``display_to_hlg`` is exactly the inverse of the HLG input
transform ``working.hlg_to_working`` (divided by ``working.HLG_TO_WORKING``), so a source HLG signal comes out at its own level when
the exposure the grade gives video is taken away (``PASSTHROUGH_GAIN``; ``tests/test_hdr.py``).

Graphics
--------
Cards, lower-thirds and map type are drawn as SDR images. ``graphics`` maps their gamma 2.2 Rec.709 values to HLG so that the
white of a title is 203 nits, not the peak: a 65 point table (``gfx_*.cube``) applied in the render where the graphic enters a
group, a card or a map clip.

Gamut
-----
The master is tagged and encoded in BT.2020, but the picture is graded inside Rec.709, like the SDR one: the look is defined there
and the soft gamut compression keeps wider colours from clipping. A wider-gamut HDR grade is a follow-up.
"""
from __future__ import annotations

from src.core import codeid

import hashlib
import math
import os
import threading
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np

from src.render import working as W

OUTPUT = "hlg2020"
GRAPHICS_WHITE_NITS = 203.0            # BT.2408 reference white: HLG signal 0.75
PEAK_NITS = 1000.0                     # the HLG reference display
PEAK_REL = PEAK_NITS / GRAPHICS_WHITE_NITS     # peak in units of graphics white (203 nits)
# The HDR master's exposure relative to the SDR master's, in light: the grade puts a neutral HLG diffuse white (signal 0.75) at 0.6315 of
# SDR white through the look (128.56 nits when SDR white is 203); this factor takes it to 203 nits, BT.2408 reference white. Measured with
# the base look on a neutral: ``tests/test_hdr_exposure.py`` holds the result to 1 percent.
DIFFUSE_LIFT = 1.579
GRADE_PEAK = PEAK_REL / DIFFUSE_LIFT    # the 1000 nit peak in the grade's units (before the lift)
KNEE = 0.5                             # as the SDR render: the slope-1 line up to here, the shoulder above
EXT_RAMP = 0.17                        # ``extended``: gamma-domain ramp from the grade's slope to slope 1, 2 ** (0.5 / 2.2) - 1, half a stop of light
EXT_A_MAX = 0.6                        # ``extended``: the largest hump (negative ease) the ramp adds for a grade whose luminance slope at white is above 1
EXT_SLOPE_FROM, EXT_SLOPE_TO = 0.985, 0.995    # factors of the pixel's ray between which the grade's slope is measured: both under the look's clip point at 1.0,
                                       # where the look's slope drops to about 0.55 in the last half percent (a chord reaching 1.0 averaged that in)
OUT_GAMMA = 2.2                        # the display gamma the SDR picture state assumes (color.OUT_GAMMA)
SDR_WHITE_REL = GRAPHICS_WHITE_NITS / PEAK_NITS     # SDR white as a share of the HLG peak (display light)
PASSTHROUGH_GAIN = PEAK_REL / W.HLG_TO_WORKING      # render gain at which HLG video comes out at its own signal with no look and no lift: ``encode(picture(w, PASSTHROUGH_GAIN, peak=PEAK_REL))``
GFX_LUT_SIZE = 65
GFX_LUT = "gfx_sdr709_to_hlg2020"
TAGS = W.Tags("bt2020", "arib-std-b67", "bt2020nc", "bt2020")

HLG_ALTERNATIVE_TRANSFER = 18          # ARIB STD-B67 in the alternative transfer characteristics SEI (BT.2100 HLG signalling)
ENCODER = "libx265"                    # the HDR master and the HDR delivery preset: HEVC Main10 (doctor.DELIVERY_FFMPEG_ENCODERS checks it)


# ------------------------------------------------------------------------------------------------ transfer

def display_to_hlg(d):
    """Display light (linear BT.2020, 1.0 = the HLG peak of 1000 nits) to the HLG signal: the inverse of the BT.2100 OOTF at a
    1000 nit display (system gamma 1.2 on the luminance), then the HLG OETF. Exactly the inverse of
    ``hlg_to_display`` (round trip below 1e-6)."""
    d = np.maximum(np.asarray(d, dtype=np.float64), 0.0)
    yd = np.maximum(d @ W.LUMA_2020, 1e-12)[..., None]
    return W.hlg_oetf(d * yd ** (-(W.HLG_SYSTEM_GAMMA - 1.0) / W.HLG_SYSTEM_GAMMA))


def hlg_to_display(sig):
    """HLG signal to display light on a 1000 nit display (the BT.2100 OOTF), 1.0 = 1000 nits. The HLG input transform of the
    working space, without its exposure scale."""
    return W.hlg_to_working(sig) / W.HLG_TO_WORKING


# ------------------------------------------------------------------------------------------------ the picture

def curve(x, knee: float = KNEE, peak: float = GRADE_PEAK):
    """Linear light (1.0 = SDR white) to HDR linear light: the line up to ``knee`` (what the SDR render does), a tanh shoulder above
    it that reaches ``peak`` only at infinity."""
    x = np.maximum(x, 0.0)
    head = peak - knee
    return np.where(x <= knee, x, knee + head * np.tanh(np.maximum(x - knee, 0.0) / head))


def picture(w, gain: Optional[float] = None, peak: float = GRADE_PEAK):
    """Working linear light (BT.2020) to the HDR grade's picture state: gamma 2.2 encoded Rec.709 RGB where 1.0 is the SDR master's white
    (before ``lift``) and values above 1.0 are highlights, up to ``peak ** (1 / 2.2)`` (``GRADE_PEAK``: 1000 nits once lifted). The render of
    ``color.sdr_picture`` with the long shoulder."""
    from src.render import color

    gain = W.RENDER_GAIN if gain is None else gain
    lin = (np.asarray(w, dtype=np.float64) * gain) @ W.M_2020_TO_709.T
    lin = color.soft_gamut_compress(lin)
    pc = curve(lin, peak=peak)
    luma = np.maximum(lin @ W.LUMA_709, 1e-9)[..., None]
    nm = lin * (curve(luma, peak=peak) / luma)
    mapped = 0.5 * pc + 0.5 * np.clip(nm, 0.0, None)
    return np.clip(mapped, 0.0, peak) ** (1.0 / OUT_GAMMA)


def extended(fn, v):
    """Apply a grade defined on 0..1 values to a picture whose highlights go above 1: divide by ``m = max(1, largest channel)``, grade,
    multiply by ``m``, and ease the slope. Inside the SDR range ``m`` is 1 and the grade is untouched; a highlight is graded for its hue
    and saturation and keeps its brightness.

    The grade's S-curve flattens toward 1 (its slope there is 0.5 to 0.7 of the line), the extension above 1 has slope 1, and joining
    them directly makes a corner at SDR white: highlights suddenly expand, a visible step in a sky. ``m`` is therefore multiplied by
    ``1 - a (m - 1) (1 - (m - 1) / EXT_RAMP) ** 2`` over ``m`` from 1 to ``1 + EXT_RAMP`` (about half a stop of light), where ``a`` is
    one minus the grade's own luminance slope (BT.709 weights, the look's domain) along the pixel's ray just under ``m = 1`` (measured under the look's clip point, ``EXT_SLOPE_FROM`` to ``EXT_SLOPE_TO``). The result has the grade's slope at 1, a continuous slope above,
    and is the plain extension from ``1 + EXT_RAMP`` up; it dips below the plain extension by at most a few percent in between (or, for a grade steeper than the line at white, rises above it by as much)."""
    v = np.maximum(np.asarray(v, dtype=np.float64), 0.0)
    m = np.maximum(v.max(axis=-1, keepdims=True), 1.0)
    base = fn(v / m)
    y_lo = fn(v / m * EXT_SLOPE_FROM) @ W.LUMA_709
    y_hi = fn(v / m * EXT_SLOPE_TO) @ W.LUMA_709
    # the luminance slope (log against log) of the grade along the pixel's ray just under the top of its range: the quantity the eye sees step
    # (the slope of the largest channel is not it for a saturated ray, whose channels clip at different points). Measured under the clip point:
    # a chord that reached 1.0 averaged in the kink where the look flattens into its clip and made the ease start too steep.
    slope = (np.log(np.maximum(y_hi, 1e-9)) - np.log(np.maximum(y_lo, 1e-9))) / (np.log(EXT_SLOPE_TO) - np.log(EXT_SLOPE_FROM))
    slope = slope[..., None]
    a = np.clip(1.0 - slope, -EXT_A_MAX, 1.0)      # a grade that steepens toward white (a saturated blue) gets a small hump instead of a step
    t = np.clip((m - 1.0) / EXT_RAMP, 0.0, 1.0)
    return base * (m - a * (m - 1.0) * (1.0 - t) ** 2)


def lift(v, factor: float = DIFFUSE_LIFT):
    """The HDR master's exposure: the graded picture state multiplied by ``factor`` in light (a gamma 2.2 value is scaled by the factor to
    the power 1 / 2.2). Takes HLG diffuse white from the SDR master's 128 nits to the 203 nits of BT.2408."""
    return np.asarray(v, dtype=np.float64) * factor ** (1.0 / OUT_GAMMA)


def encode(v):
    """A picture state in which 1.0 is 203 nits (graphics white; the graded picture after ``lift``) to the HLG signal in BT.2020, 0..1."""
    lin = np.maximum(np.asarray(v, dtype=np.float64), 0.0) ** OUT_GAMMA
    d = (lin @ W.M_709_TO_2020.T) * SDR_WHITE_REL
    return np.clip(display_to_hlg(d), 0.0, 1.0)


def lattice(e, mood=None):
    """Encoded working space (0..1 per channel, ``working.encode``) to the HLG signal: render, look, mood, exposure lift, HLG encode. What
    the HDR lattice stores."""
    from src.render import color
    from src.render import mood as M

    def grade(v):
        v = color.atlantic_look(v)
        return M.mood_transform(v, mood) if mood is not None and not mood.is_identity() else v

    v = picture(W.decode(np.asarray(e, dtype=np.float64)))
    return encode(lift(extended(grade, v)))


def graphics(sig):
    """A graphic drawn for the SDR master (gamma 2.2 Rec.709 R'G'B', 0..1) to the HLG signal that shows it the same on an HDR
    display with its white at graphics white, 203 nits."""
    return encode(np.clip(np.asarray(sig, dtype=np.float64), 0.0, 1.0))


# ------------------------------------------------------------------------------------------------ finishing

VIGNETTE_ANGLE = math.pi / 9           # the SDR finishing's ``vignette=angle=PI/9`` (color.finishing_filter)
TO_LINEAR_POINTS = 4096                # HLG signal -> scene light, smooth, so a short table
FROM_LINEAR_POINTS = 16384             # scene light -> HLG signal: a square root at the dark end, so a long one


def vignette_factor(width: int, height: int):
    """The SDR master's vignette as a gain on display light: ffmpeg's ``vignette`` filter multiplies the gamma 2.2 signal by
    ``cos(angle * d / dmax) ** 4`` (d the distance from the centre, dmax the distance to a corner), so it dims display light by that to
    the power 2.2. Returned as the factor on *scene* light that dims HLG display light by the same amount (the BT.2100 OOTF is homogeneous
    of degree ``HLG_SYSTEM_GAMMA``), as 16 bit integers for a PNG."""
    import numpy as np

    x, y = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    d = np.hypot(x - width / 2.0, y - height / 2.0) / math.hypot(width / 2.0, height / 2.0)
    f = np.cos(VIGNETTE_ANGLE * d) ** 4
    return np.clip(np.rint(f ** (OUT_GAMMA / W.HLG_SYSTEM_GAMMA) * 65535.0), 0, 65535).astype("<u2")


def _write_1d(path: Path, values) -> None:
    import os

    lines = [f"LUT_1D_SIZE {len(values)}", "DOMAIN_MIN 0.0 0.0 0.0", "DOMAIN_MAX 1.0 1.0 1.0"] + [f"{v:.8f} {v:.8f} {v:.8f}" for v in values]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.part")
    try:
        tmp.write_text("\n".join(lines) + "\n")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def finishing(lut_dir: Path, cache_dir: Path, width: int, height: int, sdr_finishing: str):
    """The HDR master's finishing look as a ``joins.MaskedFinish``: the SDR finishing's vignette (``vignette_factor``) and grain (the part
    of ``sdr_finishing`` after the vignette), on 10 bits in scene-linear light. Writes the two HLG tables to ``lut_dir`` and the mask for
    this frame size to ``cache_dir/finishing`` on first use."""
    import numpy as np
    from PIL import Image

    from src.render.joins import MaskedFinish

    fp = fingerprint()
    to_lin, from_lin = Path(lut_dir) / f"hlg_to_scene_n{TO_LINEAR_POINTS}_{fp}.cube", Path(lut_dir) / f"scene_to_hlg_n{FROM_LINEAR_POINTS}_{fp}.cube"
    if not to_lin.exists():
        _write_1d(to_lin, W.hlg_inverse_oetf(np.linspace(0.0, 1.0, TO_LINEAR_POINTS)))
    if not from_lin.exists():
        _write_1d(from_lin, W.hlg_oetf(np.linspace(0.0, 1.0, FROM_LINEAR_POINTS)))
    mask = Path(cache_dir) / "finishing" / f"vignette_{width}x{height}_{fp}.png"
    if not mask.exists():
        mask.parent.mkdir(parents=True, exist_ok=True)
        tmp = mask.with_suffix(f".{os.getpid()}.{threading.get_ident()}.part.png")
        Image.fromarray(vignette_factor(width, height)).save(tmp)
        tmp.replace(mask)
    head, _, tail = (sdr_finishing or "").partition(",")
    if not head.startswith("vignette"):
        tail = sdr_finishing or ""
    return MaskedFinish(mask, to_lin, from_lin, tail)


# ------------------------------------------------------------------------------------------------ the encode

def hevc_args(crf: int, preset: str, maxrate_kbps: int, fps: float) -> list:
    """Video encoder arguments of an HLG HEVC file (picture only), for the master and the HDR delivery preset: Main10, 10-bit 4:2:0, CRF
    with a VBV ceiling, a two second GOP, tagged BT.2020 / ARIB STD-B67 / BT.2020nc limited range in the stream (VUI) and the container
    (``hvc1``), with the alternative-transfer-characteristics SEI that BT.2100 asks of an HLG stream (a decoder that does not know HLG still
    sees ARIB STD-B67 there). HLG has no static metadata: no MaxCLL and no mastering display, those are PQ's."""
    params = {"colorprim": "bt2020", "transfer": "arib-std-b67", "colormatrix": "bt2020nc", "range": "limited",
              "atc-sei": HLG_ALTERNATIVE_TRANSFER, "pic-struct": 0, "vbv-maxrate": maxrate_kbps,
              "vbv-bufsize": 2 * maxrate_kbps, "keyint": max(1, int(round(min(fps, 60.0) * 2))), "log-level": "error"}
    return ["-c:v", ENCODER, "-preset", preset, "-crf", str(crf), "-profile:v", "main10", "-pix_fmt", "yuv420p10le", "-tag:v", "hvc1",
            "-x265-params", ":".join(f"{k}={v}" for k, v in params.items()), *TAGS.encoder_args()]


# ------------------------------------------------------------------------------------------------ files and keys

def fingerprint() -> str:
    """See ``_fingerprint``. The graphics table size is in the cache key of the value, so a test that shrinks it gets its own."""
    return _fingerprint(GFX_LUT_SIZE)


@lru_cache(maxsize=None)
def _fingerprint(gfx_lut_size: int) -> str:
    """Hash of everything that makes an HDR pixel besides the working space and the look (those are in the look fingerprint the
    lattice name already carries): the constants, this module's transforms and the HDR still and portrait-fill renderers. Part of the
    lattice name and of every cache key of the output. The SDR output has none (its keys did not move when this was added)."""
    from src.render import framing

    h = hashlib.sha256()
    h.update(f"{GRAPHICS_WHITE_NITS}|{PEAK_NITS}|{DIFFUSE_LIFT}|{KNEE}|{OUT_GAMMA}|{gfx_lut_size}|{TAGS}|{HLG_ALTERNATIVE_TRANSFER}|{EXT_RAMP}|{EXT_SLOPE_FROM}|{EXT_SLOPE_TO}|{EXT_A_MAX}".encode())
    h.update(f"{VIGNETTE_ANGLE}|{TO_LINEAR_POINTS}|{FROM_LINEAR_POINTS}".encode())
    for fn in (display_to_hlg, hlg_to_display, curve, picture, extended, lift, encode, lattice, graphics, vignette_factor, hevc_args,
               framing.render_ken_burns_hdr, framing.portrait_video_fill_filter_10bit):
        h.update(codeid.source(fn).encode())
    return h.hexdigest()[:12]


fingerprint.cache_clear = _fingerprint.cache_clear


MASTER_SUFFIX = ".hdr"                 # <stem>.hdr.mp4 beside the SDR master <stem>.mp4


def master_name(output_filename: str, output: str = OUTPUT) -> str:
    """File name of the HDR master of a film whose SDR master is ``output_filename``: ``movie.mp4`` -> ``movie.hdr.mp4``."""
    from pathlib import PurePath
    p = PurePath(output_filename)
    return f"{p.stem}{MASTER_SUFFIX}{p.suffix or '.mp4'}"


def master_path(sdr_master, output: str = OUTPUT):
    """The HDR master beside an SDR master (``movie.mp4`` -> ``movie.hdr.mp4``)."""
    from pathlib import Path
    sdr_master = Path(sdr_master)
    return sdr_master.with_name(master_name(sdr_master.name, output))


def gfx_name() -> str:
    return f"{GFX_LUT}_n{GFX_LUT_SIZE}_{fingerprint()}.cube"


def register() -> None:
    """Add the HLG output to the working space's registry (called by ``color`` once its render and look are defined)."""
    W.OUTPUTS[OUTPUT] = W.Output(OUTPUT, picture, encode, tags=TAGS, lattice=lattice, fingerprint=fingerprint, hdr=True)
