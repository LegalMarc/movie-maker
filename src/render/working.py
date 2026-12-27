"""The working space (C9): one place where photos and video meet before they are corrected, graded and delivered.

Why it exists
-------------
Until C9 an HLG clip and a photo went through two separate look LUTs, each with its own input handling and its own
version of the look, so the same scene shot as a photo and as a video came out differently (C8 flagged a lake cut at
2:07: a photo then a video of one lake, colour jump 20). Now every source type has an input transform into one space and
everything after that (per-shot correction, the per-clip tone-curve slot, the look, the chapter mood, the output
transform) is shared.

The space
---------
    linear light, BT.2020 primaries, D65 white, floating point, no clipping.

* BT.2020 is the primaries of the HLG video (so the video enters with no gamut conversion), it contains Display P3 (the
  iPhone's photos) and sRGB with room to spare (no input is ever clipped by being brought in), and it is the delivery
  gamut an HDR master (O2) needs. ACEScg (AP1) is only slightly wider than P3 and would add a conversion on every shot
  for nothing.
* The values are exposure-normalised picture light: 1.0 is the level an SDR photo renders full white and 0.18 is the
  photo's mid grey (an 18 percent grey P3 pixel, ``0.18`` linear, enters as ``0.18``). Phone photos are
  display-referred (the camera applied its tone curve), so the space is "as the camera rendered it", not scene light.
  HLG video is brought to the same state (see ``hlg_to_working``): its BT.2100 OOTF is part of its input transform.
* Every table that works inside the space (the per-shot shaper, the tone table, the lattice) is indexed by the
  log encoding ``encode`` below, not by linear light: 2048 samples of a 1D table or the 65 points of a 3D lattice on
  linear light would band badly in the shadows.

Order of operations (shared by photos and video)
------------------------------------------------
    source signal --input transform--> working linear --encode--> e (0..1)
      e --[C1 correction: one 1D table per channel, in e]--> e' --[C6 tone curve: a small 3D table, for a clip that has one]--> e''
      e'' --[the lattice: render (gain, 2020 to 709, gamut compression, shoulder, display gamma) -> the Atlantic look
            -> the chapter mood -> the output transform]--> delivered signal

Photos run the input transform in numpy, exactly. Video runs it as a 65-point 3D LUT per source type (HLG needs a 3D one,
its OOTF mixes the channels) in ffmpeg ``lut3d``. The 1D table is one file read by ffmpeg ``lut1d`` and by numpy with the
same linear interpolation. The lattice is one file read by ffmpeg ``lut3d interp=tetrahedral`` and by numpy with the same
tetrahedral interpolation (``color.apply_lut``), so photos and video run the same tables with the same arithmetic.

Exposure calibration
--------------------
``HLG_TO_WORKING`` and ``RENDER_GAIN`` are one measured fact in two numbers. iPhone HLG video is exposed about 1.65 stops
(plus or minus 0.15, 12 pairs higher than the same phone's photos of the same place in
raw light. The v6 look rendered HLG with an exposure of ``1000/203 * 0.58`` applied to display light, which took about 0.8
stop of that off, so in the v6 render video came out about 0.85 stop (a factor 1.8) brighter than photos. ``HLG_TO_WORKING``
brings HLG to the photo scale and ``RENDER_GAIN`` is the exposure the render stage gives every source, with their product
fixed at the v6 value so the video looks as it did and photos now match it. The gain is 1.5, not the 1.8 that would close the
whole 0.85 stop: with C1's exposure pull on (the default) the pairs meet best at 1.5 and photos change less. HLG therefore
sits about 0.27 stop above photos before C1, and the parity of photo and video exposure depends on C1 being on.
"""
from __future__ import annotations

from src.core import codeid

import hashlib
import struct
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Dict, Optional, Tuple

import numpy as np

VERSION = 1   # bump when anything in this module changes what a pixel becomes (the fingerprint also tracks the code)

LUMA_709 = np.array([0.2126, 0.7152, 0.0722])
LUMA_2020 = np.array([0.2627, 0.6780, 0.0593])

# ------------------------------------------------------------------------------------------------ primaries

WORKING_PRIMARIES = "bt2020"     # the key into PRIMARIES of the working space
D65 = (0.3127, 0.3290)
PRIMARIES = {
    "bt709": ((0.640, 0.330), (0.300, 0.600), (0.150, 0.060)),
    "p3": ((0.680, 0.320), (0.265, 0.690), (0.150, 0.060)),
    "bt2020": ((0.708, 0.292), (0.170, 0.797), (0.131, 0.046)),
}


def _xy_to_xyz(xy) -> np.ndarray:
    x, y = xy
    return np.array([x / y, 1.0, (1.0 - x - y) / y])


def rgb_to_xyz_matrix(primaries, white=D65) -> np.ndarray:
    """Linear RGB to CIE XYZ for the given xy primaries and white (the textbook construction)."""
    p = np.stack([_xy_to_xyz(c) for c in primaries], axis=1)
    s = np.linalg.solve(p, _xy_to_xyz(white))
    return p * s


M_2020_TO_XYZ = rgb_to_xyz_matrix(PRIMARIES["bt2020"])
M_709_TO_XYZ = rgb_to_xyz_matrix(PRIMARIES["bt709"])
M_P3_TO_XYZ = rgb_to_xyz_matrix(PRIMARIES["p3"])
M_709_TO_2020 = np.linalg.solve(M_2020_TO_XYZ, M_709_TO_XYZ)
M_P3_TO_2020 = np.linalg.solve(M_2020_TO_XYZ, M_P3_TO_XYZ)
M_2020_TO_709 = np.linalg.solve(M_709_TO_XYZ, M_2020_TO_XYZ)

D50_XYZ = np.array([0.96422, 1.0, 0.82521])
_BRADFORD = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])


def adaptation(src_white: np.ndarray, dst_white: np.ndarray) -> np.ndarray:
    """Bradford chromatic adaptation matrix between two XYZ white points."""
    s, d = _BRADFORD @ src_white, _BRADFORD @ dst_white
    return np.linalg.inv(_BRADFORD) @ np.diag(d / s) @ _BRADFORD



# ------------------------------------------------------------------------------------------------ encoding

ENC_W0 = 1.0 / 128.0      # the knee of the encoding: below it the curve is nearly linear (a toe through zero), above it, log2
ENC_WMAX = 4.0            # encoded 1.0: two stops above photo white, room for HLG highlights and a +2 EV manual grade
_ENC_L = float(np.log2(1.0 + ENC_WMAX / ENC_W0))   # stops spanned (about 10)


def encode(w):
    """Working-space linear light to the table index e in 0..1: ``log2(1 + w / W0) / L``. Zero stays zero, the dark end is
    approximately linear (log2(1 + x) is within 10 percent of x / ln 2 for x below 0.2, so for w below W0 / 5, and still
    within 30 percent at W0), the rest is logarithmic (about 0.1 per stop), so 1D tables and the 3D lattice keep their precision
    from the deepest shadow to the brightest highlight. Values above ``ENC_WMAX`` clip to 1."""
    w = np.maximum(np.asarray(w), 0.0)
    return np.minimum(np.log2(1.0 + w * (1.0 / ENC_W0)) * (1.0 / _ENC_L), 1.0)


def decode(e):
    """Inverse of ``encode``."""
    e = np.clip(np.asarray(e), 0.0, 1.0)
    return ENC_W0 * (np.exp2(e * _ENC_L) - 1.0)


# ------------------------------------------------------------------------------------------------ transfer functions

_A, _B, _C = 0.17883277, 0.28466892, 0.55991073
HLG_SYSTEM_GAMMA = 1.2          # BT.2100 OOTF gamma of a 1000 nit display
HLG_PEAK_NITS = 1000.0
HLG_REFERENCE_WHITE_NITS = 203.0
V6_HLG_EXPOSURE = 0.58          # v6 look: HLG reference white (signal 0.75, 203 nit) landed at 0.58 of SDR white
RENDER_GAIN = 1.5               # exposure of the render stage, see the module docstring
HLG_TO_WORKING = (HLG_PEAK_NITS / HLG_REFERENCE_WHITE_NITS) * V6_HLG_EXPOSURE / RENDER_GAIN


def hlg_inverse_oetf(e):
    """HLG signal -> normalised scene linear (0..1, 1 = peak)."""
    e = np.clip(e, 0.0, 1.0)
    lo = e * e / 3.0
    hi = (np.exp((e - _C) / _A) + _B) / 12.0
    return np.where(e <= 0.5, lo, hi)


def hlg_oetf(lin):
    """Scene linear (0..1) to HLG signal; inverse of ``hlg_inverse_oetf``."""
    lin = np.clip(lin, 0.0, 1.0)
    return np.where(lin <= 1.0 / 12.0, np.sqrt(3.0 * lin), _A * np.log(np.maximum(12.0 * lin - _B, 1e-12)) + _C)


def srgb_eotf(v):
    v = np.clip(v, 0.0, 1.0)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def srgb_oetf(lin):
    lin = np.clip(lin, 0.0, 1.0)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1.0 / 2.4) - 0.055)


# ------------------------------------------------------------------------------------------------ input transforms

def hlg_to_working(sig):
    """Full-range HLG BT.2020 R'G'B' (0..1) to working linear.

    The inverse OETF gives scene light, the BT.2100 OOTF (system gamma 1.2 on the luminance, a 1000 nit display) gives the
    picture the camera's HDR video is meant to show, and ``HLG_TO_WORKING`` puts that on the photo exposure scale.
    The primaries are BT.2020 already, so no matrix."""
    sig = np.asarray(sig, dtype=np.float64)
    scene = hlg_inverse_oetf(sig)
    ys = np.maximum(scene @ LUMA_2020, 1e-9)[..., None]
    return scene * ys ** (HLG_SYSTEM_GAMMA - 1.0) * HLG_TO_WORKING


def working_to_hlg(w):
    """Inverse of ``hlg_to_working`` (what an HLG output transform starts from; the round trip is exact for HLG input)."""
    w = np.asarray(w, dtype=np.float64) / HLG_TO_WORKING
    yd = np.maximum(w @ LUMA_2020, 1e-12)[..., None]
    scene = w * yd ** (-(HLG_SYSTEM_GAMMA - 1.0) / HLG_SYSTEM_GAMMA)
    return hlg_oetf(scene)


def srgb_to_working(sig):
    """sRGB-coded BT.709 R'G'B' (0..1), the SDR video and sRGB stills, to working linear: the sRGB curve, then 709 to 2020."""
    return srgb_eotf(np.asarray(sig, dtype=np.float64)) @ M_709_TO_2020.T


# ------------------------------------------------------------------------------------------------ ICC profiles (stills)

@dataclass(frozen=True)
class Trc:
    """A tone reproduction curve of an ICC profile: signal 0..1 to linear 0..1."""
    kind: str                         # "gamma", "para" or "table"
    params: Tuple[float, ...] = ()
    table: Optional[Tuple[float, ...]] = None

    def __call__(self, x):
        x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
        if self.kind == "gamma":
            return x ** self.params[0]
        if self.kind == "table":
            t = np.asarray(self.table, dtype=np.float64)
            return np.interp(x, np.linspace(0.0, 1.0, len(t)), t)
        g, a, b, c, d, e, f = (list(self.params) + [0.0] * 7)[:7]
        typ = int(self.params[7])
        if typ == 0:
            return x ** g
        if typ == 1:
            return np.where(x >= -b / a, np.maximum(a * x + b, 0.0) ** g, 0.0)
        if typ == 2:
            return np.where(x >= -b / a, np.maximum(a * x + b, 0.0) ** g + c, c)
        if typ == 3:
            return np.where(x >= d, np.maximum(a * x + b, 0.0) ** g, c * x)
        return np.where(x >= d, np.maximum(a * x + b, 0.0) ** g + e, c * x + f)


@dataclass(frozen=True)
class IccMatrixProfile:
    """The matrix and curves of an RGB ICC profile, with the matrix already taken to linear BT.2020."""
    curves: Tuple[Trc, Trc, Trc]
    to_working: Tuple[Tuple[float, ...], ...]     # 3x3, rows = output channel, working linear = M @ linear source
    description: str = ""

    def matrix(self) -> np.ndarray:
        return np.asarray(self.to_working, dtype=np.float64)


def _s15f16(b: bytes, off: int) -> float:
    return struct.unpack(">i", b[off:off + 4])[0] / 65536.0


def _read_curve(tag: bytes) -> Optional[Trc]:
    sig = tag[:4]
    if sig == b"curv":
        n = struct.unpack(">I", tag[8:12])[0]
        if n == 0:
            return Trc("gamma", (1.0,))
        if n == 1:
            return Trc("gamma", (struct.unpack(">H", tag[12:14])[0] / 256.0,))
        vals = struct.unpack(f">{n}H", tag[12:12 + 2 * n])
        return Trc("table", table=tuple(v / 65535.0 for v in vals))
    if sig == b"para":
        typ = struct.unpack(">H", tag[8:10])[0]
        count = {0: 1, 1: 3, 2: 4, 3: 5, 4: 7}.get(typ)
        if count is None:
            return None
        p = [_s15f16(tag, 12 + 4 * i) for i in range(count)]
        # normalise to (g, a, b, c, d, e, f, type)
        full = {0: lambda q: [q[0], 1, 0, 0, 0, 0, 0], 1: lambda q: [q[0], q[1], q[2], 0, 0, 0, 0],
                2: lambda q: [q[0], q[1], q[2], q[3], 0, 0, 0], 3: lambda q: [q[0], q[1], q[2], q[3], q[4], 0, 0],
                4: lambda q: [q[0], q[1], q[2], q[3], q[4], q[5], q[6]]}[typ](p)
        return Trc("para", tuple(float(v) for v in full) + (float(typ),))
    return None


def parse_icc(data: bytes) -> Optional[IccMatrixProfile]:
    """Matrix/TRC RGB profile (sRGB, Display P3, Adobe RGB and most camera and display profiles) to the parts the working
    space needs, or None for a profile this reader does not handle (LUT-based, grey, CMYK), which the caller treats as sRGB."""
    try:
        if len(data) < 132 or data[16:20] != b"RGB " or data[20:24] != b"XYZ ":
            return None
        n = struct.unpack(">I", data[128:132])[0]
        tags = {}
        for i in range(n):
            sig, off, size = struct.unpack(">4sII", data[132 + 12 * i:144 + 12 * i])
            tags[sig] = data[off:off + size]
        cols = []
        for k in (b"rXYZ", b"gXYZ", b"bXYZ"):
            t = tags[k]
            cols.append([_s15f16(t, 8), _s15f16(t, 12), _s15f16(t, 16)])
        curves = tuple(_read_curve(tags[k]) for k in (b"rTRC", b"gTRC", b"bTRC"))
        if any(c is None for c in curves):
            return None
        xyz50 = np.array(cols).T                        # columns = the primaries, XYZ relative to the profile's PCS white
        pcs = np.array([_s15f16(data, 68), _s15f16(data, 72), _s15f16(data, 76)])   # the PCS illuminant of the header (D50 in practice)
        if not (np.isfinite(pcs).all() and 0.5 < pcs[0] < 1.5 and abs(pcs[1] - 1.0) < 0.05 and 0.3 < pcs[2] < 1.5):
            pcs = D50_XYZ                                # a header without a usable illuminant: the standard D50
        m = np.linalg.solve(M_2020_TO_XYZ, adaptation(pcs, _xy_to_xyz(D65)) @ xyz50)
        desc = ""
        if b"desc" in tags:
            t = tags[b"desc"]
            desc = t[12:12 + struct.unpack(">I", t[8:12])[0] - 1].decode("ascii", "replace") if t[:4] == b"desc" else ""
        return IccMatrixProfile(curves, tuple(tuple(float(v) for v in row) for row in m), desc)  # type: ignore[arg-type]
    except Exception:  # noqa: BLE001  anything malformed is "not handled"
        return None


@lru_cache(maxsize=16)
def parse_icc_cached(data: bytes) -> Optional[IccMatrixProfile]:
    return parse_icc(data)


def icc_to_working(sig, profile: IccMatrixProfile):
    """Signal 0..1 (…, 3) coded in the profile's space to working linear (float32 in, float32 out)."""
    x = np.asarray(sig, dtype=np.float32)
    lin = np.stack([profile.curves[c](x[..., c]) for c in range(3)], axis=-1).astype(np.float32)
    return lin @ profile.matrix().T.astype(np.float32)


def p3_to_working(sig):
    """Display P3 (sRGB transfer curve) signal to working linear, for tests and the DNG path when no profile is read."""
    return srgb_eotf(np.asarray(sig, dtype=np.float64)) @ M_P3_TO_2020.T


# ------------------------------------------------------------------------------------------------ the tone-curve slot (C6)

@dataclass(frozen=True)
class Tone:
    """The per-clip tone curve (C6); the default is the identity.

    ``name`` selects a curve from ``TONE_CURVES`` and ``params`` are its numbers. A curve maps working-space linear RGB triples
    (``(..., 3)``) to triples and may mix the channels (the highlight curve keeps colour by blending a per-channel and a luminance-ratio
    roll-off). It runs after the shot's gain and before the lattice, as a small 3D table of its own (``tone_table``), because a map that
    mixes channels is not a 1D shaper. It is chosen against one output's lattice, so it only applies to the outputs in ``TONE_OUTPUTS``."""
    name: str = "identity"
    params: Tuple[float, ...] = ()

    def is_identity(self) -> bool:
        return self.name == "identity"

    def signature(self) -> str:
        return f"{self.name}:{[round(float(p), 6) for p in self.params]}"


HIGHLIGHT_SHADOW_W0 = 0.025     # the shadow lift of ``highlight_curve`` fades out over this much working light (about 3 stops under mid grey)
HIGHLIGHT_LUMA_BLEND = 0.5      # share of the roll-off applied as a luminance ratio (the rest per channel), as the lattice's own shoulder does
TONE_TABLE_SIZE = 49            # points per side of a tone table (over the encoded working space)
TONE_OUTPUTS = {"sdr709"}       # outputs whose lattice a tone curve is chosen on. Any other output (an HDR master, O2) gets the identity tone
# until its own chooser exists and its name is added here: the knee, the target and the clip level are read off the SDR lattice.


def highlight_curve(rgb, params):
    """The per-clip highlight roll-off and shadow lift (C6) on working-space linear RGB triples.

    ``params`` is ``(knee, strength, lift)``:

    * ``knee``: working light below which the highlight part is the identity (about 0.3, three quarters of a stop over mid grey 0.18).
    * ``strength``: above the knee the stops above it, ``u = log2(w / knee)``, become ``u / (1 + strength * u)``. The slope is 1 at
      the knee (no corner), falls smoothly, and the whole range above the knee settles under ``1 / strength`` stops over it, so a
      sky 3 stops over the knee and one 5 stops over stay apart (a ratio in light stays a distance in the picture) while both
      leave the lattice's clipping range. Zero is the identity. A small negative strength (down to ``HL_STRENGTH_MIN`` in
      ``correction``) expands the highlights instead, for a manual grade that wants them brighter.
    * The roll-off is applied half per channel and half as a luminance ratio (``HIGHLIGHT_LUMA_BLEND``): each channel ``c`` goes to
      ``0.5 * roll(c) + 0.5 * c * roll(Y) / Y`` with ``Y`` the BT.2020 luma. A neutral gets exactly ``roll`` either way. A bright saturated colour
      keeps most of its hue and chroma (per channel alone turned a sky blue by 14 degrees at the same level, the blend by 5), the way
      the lattice's own shoulder blends per-channel and luma-norm tone mapping.
    * ``lift``: the shadows are multiplied by ``1 + lift * exp(-c / HIGHLIGHT_SHADOW_W0)``, so black stays black, the deepest
      shadows come up by ``lift`` times and the effect is gone at mid grey (under 0.1 percent at 0.18 for a lift of 1).

    Monotone along any ray of colour (scale a colour up and every channel only goes up) and so along the neutral axis, for
    ``0 <= lift < 7`` and a strength above ``-1 / log2(wmax / knee)`` (the correction bounds both); the identity at
    ``strength == 0 and lift == 0``. Self-contained on purpose: the correction fingerprint hashes this function's source."""
    knee, strength, lift = params
    c = np.asarray(rgb, dtype=np.float64)
    out = c
    if strength:
        def roll(w):
            u = np.log2(np.maximum(w, knee) / knee)
            return np.where(w > knee, knee * np.exp2(u / (1.0 + strength * u)), w)
        y = np.maximum(c @ LUMA_2020, 1e-12)
        out = (1.0 - HIGHLIGHT_LUMA_BLEND) * roll(c) + HIGHLIGHT_LUMA_BLEND * c * (roll(y) / y)[..., None]
    return out * (1.0 + lift * np.exp(-np.maximum(c, 0.0) / HIGHLIGHT_SHADOW_W0)) if lift else out


TONE_CURVES: Dict[str, Callable[[np.ndarray, Tuple[float, ...]], np.ndarray]] = {"identity": lambda w, p: w, "highlight": highlight_curve}


def apply_tone(rgb, tone: Optional[Tone]):
    """Working linear RGB (``(..., 3)``) through the tone curve (identity for None or the identity curve)."""
    if tone is None or tone.is_identity():
        return rgb
    try:
        fn = TONE_CURVES[tone.name]
    except KeyError:
        raise ValueError(f"unknown tone curve {tone.name!r}; registered: {', '.join(sorted(TONE_CURVES))}") from None
    return fn(rgb, tone.params)


_TONE_TABLES: Dict[tuple, np.ndarray] = {}


def tone_table(tone: Tone, n: int = TONE_TABLE_SIZE) -> np.ndarray:
    """The tone curve as an ``(n, n, n, 3)`` float32 table over the encoded working space, indexed ``[b][g][r]`` like a ``.cube`` file
    (so ffmpeg ``lut3d`` and ``color.apply_lut`` read it): each node is decoded to linear light, put through the curve and
    encoded again. The curve is smooth in the log encoding, so 49 points per side with tetrahedral interpolation follow it to under
    one code (mean 0.02, 99.9th percentile 0.3, worst 0.7 on random colours through the lattice). Cached per curve."""
    fn = TONE_CURVES.get(tone.name)
    key = (tone.name, tuple(float(p) for p in tone.params), n, id(fn))
    t = _TONE_TABLES.get(key)
    if t is None:
        g = np.linspace(0.0, 1.0, n)
        bb, gg, rr = np.meshgrid(g, g, g, indexing="ij")
        e = np.stack([rr, gg, bb], axis=-1)
        t = np.clip(encode(apply_tone(decode(e), tone)), 0.0, 1.0).astype(np.float32)
        if len(_TONE_TABLES) >= 64:
            _TONE_TABLES.pop(next(iter(_TONE_TABLES)))
        _TONE_TABLES[key] = t
    return t


# ------------------------------------------------------------------------------------------------ output transforms

@dataclass(frozen=True)
class Tags:
    """The colour tags of a delivered signal, in the words ffmpeg uses: ``primaries``, ``trc`` and ``colorspace`` (the matrix tag of
    ``setparams``), and ``matrix`` (swscale's name for the same matrix, the ``out_color_matrix`` of the last scale)."""
    primaries: str
    trc: str
    colorspace: str
    matrix: str

    def setparams(self) -> str:
        return f"setparams=colorspace={self.colorspace}:color_primaries={self.primaries}:color_trc={self.trc}:range=tv"

    def encoder_args(self) -> list:
        return ["-color_primaries", self.primaries, "-color_trc", self.trc, "-colorspace", self.colorspace, "-color_range", "tv"]


SDR_TAGS = Tags("bt709", "bt709", "bt709", "bt709")


@dataclass(frozen=True)
class Output:
    """A delivery space. ``picture`` takes working linear light to the display-referred picture state the look and the mood
    work on; ``encode`` takes the graded picture state to the delivered signal. SDR BT.709 is the output of every film: the
    picture state already is the delivered signal (display gamma 2.2 on BT.709 primaries, tagged BT.709). An HDR entry
    (``render.hdr``, O2) has its own ``picture`` and ``encode`` and its own lattice (the file name carries the output name);
    everything in front of the lattice (input transforms, correction, tone slot) is shared and does not change.

    ``tags``: the colour tags of the delivered signal (intermediates, mezzanines and the master carry them).
    ``lattice``: an output whose look is not the plain ``picture -> atlantic_look -> mood -> encode`` of the SDR lattice supplies the
    whole function, ``lattice(e, mood) -> signal``; None uses the SDR one. ``fingerprint``: for an output other than SDR, a function
    returning a hash of the code that makes its pixels (it goes into the lattice name and every cache key of the output); the SDR
    output does not have one, its code is covered by ``color.look_fingerprint``, so adding outputs moved no existing key."""
    name: str
    picture: Callable[[np.ndarray], np.ndarray]
    encode: Callable[[np.ndarray], np.ndarray]
    tags: Tags = SDR_TAGS
    lattice: Optional[Callable] = None
    fingerprint: Optional[Callable[[], str]] = None
    hdr: bool = False


OUTPUTS: Dict[str, Output] = {}      # filled by color.py, which owns the render and the look


# ------------------------------------------------------------------------------------------------ fingerprint

@lru_cache(maxsize=None)
def fingerprint() -> str:
    """Hash of everything that decides what a source pixel becomes in the working space (constants and code), used in input LUT
    names and, through the look fingerprint, in every render cache key."""
    h = hashlib.sha256()
    h.update(f"{VERSION}|{ENC_W0}|{ENC_WMAX}|{HLG_SYSTEM_GAMMA}|{HLG_TO_WORKING}|{RENDER_GAIN}|{_A}|{_B}|{_C}".encode())
    for m in (M_709_TO_2020, M_P3_TO_2020, M_2020_TO_709, LUMA_2020, D50_XYZ, _BRADFORD, np.array(D65)):
        h.update(np.round(m, 9).tobytes())
    for fn in (encode, decode, hlg_inverse_oetf, hlg_oetf, srgb_eotf, srgb_oetf, hlg_to_working, working_to_hlg, srgb_to_working,
               icc_to_working, p3_to_working, rgb_to_xyz_matrix, adaptation, apply_tone, Trc.__call__, parse_icc, _read_curve, _s15f16, _xy_to_xyz):
        h.update(codeid.source(fn).encode())
    return h.hexdigest()[:12]
