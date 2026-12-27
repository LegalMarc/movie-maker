"""Colour science for the Director's Cut: one working space for photos and video, and the "Atlantic Kodachrome" look
(plan D1, D2; C9).

ffmpeg here has no zscale/libplacebo, so every transform is a table: a 3D LUT (`.cube`) applied with ffmpeg's `lut3d`
(video) or the same arithmetic in numpy (stills), and 1D tables with `lut1d`. Generation is deterministic; regenerate with

    .venv/bin/python -m src.render.color

The working space (``render.working``) is linear light with BT.2020 primaries. Every source type has an input transform
into it, and everything after that is shared by photos and video.

Public API
----------
is_hlg(path) -> bool
video_grade_filter(is_hlg, size=None, mood=None, correction=None) -> str  # ffmpeg -vf fragment
grade_image(pil_image_or_array, max_side=None, mood=None, correction=None) -> PIL.Image  # stills
still_encoded(pil_image_or_array, max_side=None) -> float32 array  # the working-space values grade_image feeds the tables
finishing_filter() -> str                           # optional master finish
ensure_luts(look, mood=None) -> dict[str, Path]
grade_signature(filter_text) -> str                 # a grade filter without the LUT folders, for cache keys

Order of operations
-------------------
Video:  [decode] -> video_grade_filter(is_hlg, size=(W, H), mood=..., correction=...) -> (optional portrait fill, see
        framing.portrait_video_fill_filter) -> encode.
Still:  PIL open (+EXIF transpose done inside grade_image) -> grade_image(mood=..., correction=...) ->
        framing.render_ken_burns (already graded pixels, BT.709 tagged).
Finishing (`finishing_filter`) is applied once on the final concatenated master.

A shot goes through, in order:
    1. the input transform of its source type into the working space (``working``): HLG BT.2020 video (inverse OETF,
       BT.2100 OOTF, photo exposure scale), SDR BT.709 video (sRGB curve, 709 to 2020), stills (the embedded ICC profile:
       Display P3 from the iPhone, sRGB, others; RAW is developed in Display P3). Video runs it as a 65-point 3D LUT
       (`in_hlg_bt2020_*.cube`, `in_sdr_bt709_*.cube`), stills in numpy. Both end in the log encoding ``working.encode``.
    2. the per-shot correction (``render.correction``, C1) and the tone-curve slot (``working.Tone``, C6): one 1D table
       per channel in the encoded working space, ffmpeg `lut1d` for video and the same linear interpolation for stills.
       The gain is a scene-linear multiplication, which the log encoding turns into (nearly) a shift. Absent for a shot
       without a gain. A clip's highlight curve (C6) follows it as a small 3D table (`lut3d`, `tone_*.cube`, 49 points),
       for the outputs that have a tone chooser.
    3. the lattice (`grade_sdr709_<look>_<fp>[_m<mood fp>].cube`, 65^3 over the encoded working space, tetrahedral
       interpolation in ffmpeg and in numpy), which bakes in order:
         a. the render: the render gain, working BT.2020 to Rec.709, soft gamut compression, a filmic shoulder (a blend of
            per-channel and luma-norm tone mapping), display gamma 2.2;
         b. the film look (`atlantic_look`, the manifest `look`), on the rendered picture;
         c. the chapter mood (`render.mood`, the chapter's `mood:` in story.yaml), relative to the finished look;
         d. the output transform (`working.OUTPUTS`): SDR BT.709, where the picture state already is the delivered signal.
    4. the saturation of a manual grade, a 3x3 matrix (ffmpeg `colorchannelmixer`, numpy) after the lattice.
The correction sits before the look so the look and the mood see corrected pixels. A chapter without a mood uses the table
without a mood suffix. An HDR output (O2) adds an entry to ``working.OUTPUTS`` and its own lattice; steps 1 and 2 do not change.

Display assumption: the SDR output is signal = display_linear ** (1/2.2), i.e. a ~2.2 gamma display (typical desktop/TV
viewing of an sRGB-like grade). The streams are tagged BT.709.
"""
from __future__ import annotations

from src.core import codeid

import json
import logging
import os
import subprocess
import threading
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np

from src.render import working as W

logger = logging.getLogger(__name__)

LUT_DIR = Path(__file__).resolve().parents[2] / "assets" / "luts"
LUT_SIZE = 97            # points per side of the lattice (97:, lattice precision)
INPUT_LUT_SIZE = 65      # points per side of the video input tables (smooth in the signal, 65 is enough)
IN_HLG_LUT = "in_hlg_bt2020"
IN_SDR_LUT = "in_sdr_bt709"
GRADE_LUT = "grade"       # the key of the lattice in the dict ensure_luts returns; its file name carries the output
GFX_LUT = "gfx"           # the key of the graphics table of an HDR output (cards, maps and lower-thirds drawn as SDR images)
LUT_KEYS = (IN_HLG_LUT, IN_SDR_LUT, GRADE_LUT)
DEFAULT_OUTPUT = "sdr709"

OUT_GAMMA = 2.2          # display gamma assumed for the graded output
HLG_SYSTEM_GAMMA = W.HLG_SYSTEM_GAMMA
M_2020_TO_709 = W.M_2020_TO_709
hlg_inverse_oetf = W.hlg_inverse_oetf
srgb_eotf = W.srgb_eotf


def encode_out(lin: np.ndarray) -> np.ndarray:
    return np.clip(lin, 0.0, 1.0) ** (1.0 / OUT_GAMMA)


# ------------------------------------------------------------------ tone / gamut

def soft_gamut_compress(rgb: np.ndarray, eps: float = 0.02) -> np.ndarray:
    """Pull negative / out-of-gamut linear colours toward their luma instead of
    clipping, so saturated 2020 colours keep hue.  Continuous (C0) mapping."""
    y = rgb @ np.array([0.2126, 0.7152, 0.0722])
    y = np.maximum(y, 1e-6)[..., None]
    mn = rgb.min(axis=-1, keepdims=True)
    t = np.clip((eps * y - mn) / (y - mn + 1e-9), 0.0, 1.0)
    # smooth the onset so the knee is not a corner
    return y + (rgb - y) * (1.0 - t)


def filmic_curve(x: np.ndarray, toe: float = 0.010, knee: float = 0.50) -> np.ndarray:
    """Scene/display linear (1.0 = diffuse white) -> SDR linear.

    Slope 1 around mid grey, tanh shoulder above `knee` asymptoting to 1.0 so
    1000 nit highlights roll off with no hard clip; a tiny quadratic toe keeps
    the very bottom from crushing."""
    x = np.maximum(x, 0.0)
    over = np.maximum(x - knee, 0.0)
    head = 1.0 - knee
    y = np.where(x <= knee, x, knee + head * np.tanh(over / head))
    # toe: blend toward x^1.0 -> gentle lift handled in look; here only soft-clamp tiny values
    return y


# ------------------------------------------------------------------------- look

def _rgb_to_hsv(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = rgb.max(-1)
    mn = rgb.min(-1)
    d = mx - mn
    h = np.zeros_like(mx)
    safe = np.where(d == 0, 1, d)
    h = np.where(mx == r, ((g - b) / safe) % 6, h)
    h = np.where(mx == g, (b - r) / safe + 2, h)
    h = np.where(mx == b, (r - g) / safe + 4, h)
    h = np.where(d == 0, 0, h) * 60.0
    s = np.where(mx == 0, 0, d / np.where(mx == 0, 1, mx))
    return h, s, mx


def _hsv_to_rgb(h, s, v):
    h = (h % 360.0) / 60.0
    i = np.floor(h).astype(int) % 6
    f = h - np.floor(h)
    p = v * (1 - s)
    q = v * (1 - s * f)
    t = v * (1 - s * (1 - f))
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b], -1)


def _window(h, center, half_width):
    """Raised-cosine hue window in degrees, 1 at centre, 0 beyond half_width."""
    d = np.abs((h - center + 180.0) % 360.0 - 180.0)
    w = np.clip(1.0 - d / half_width, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * w)


def atlantic_look(rgb: np.ndarray) -> np.ndarray:
    """Display-referred gamma-encoded Rec.709 RGB (0..1) -> graded RGB.

    Applies, in order: warm lifted blacks, warm midtones, gentle S contrast,
    hue-selective colour (emerald greens, deep teal-blue oceans, protected
    skin), restrained global saturation."""
    v = np.clip(rgb, 0.0, 1.0)
    luma = v @ np.array([0.2126, 0.7152, 0.0722])

    # 1. warm lifted blacks (not milky: ~2% and it fades out by ~25% luma)
    lift = np.array([0.026, 0.020, 0.013])
    fade = (1.0 - np.clip(luma / 0.25, 0, 1)) ** 2
    v = v + lift * fade[..., None] * (1.0 - v)

    # 2. warm midtones: bell centred on 0.5 luma
    mid = np.exp(-((luma - 0.5) ** 2) / (2 * 0.22 ** 2))[..., None]
    v = v * (1.0 + mid * np.array([0.030, 0.006, -0.040]))

    # 3. gentle S contrast around 0.5 in gamma space (smoothstep blend)
    s = v * v * (3.0 - 2.0 * v)
    v = v + (s - v) * 0.30

    # 4. hue-selective colour in HSV
    h, sat, val = _rgb_to_hsv(np.clip(v, 0, 1))
    skin = _window(h, 35.0, 28.0)                        # 7..63 degrees
    green = _window(h, 115.0, 50.0)                      # yellow-green .. green
    blue = _window(h, 218.0, 38.0)                       # azure .. ocean blue
    # greens: pull yellow-green toward emerald, richer but not neon
    h = h + green * 7.0
    sat = sat * (1.0 + 0.12 * green)
    # a touch deeper for a lush look, only where there is colour to be lush: a near-neutral pixel has an arbitrary hue (noise
    # decides it), so without the gate a white sky darkened by up to 8 percent wherever its noise fell in the green window
    val = val * (1.0 - 0.08 * green * np.clip(sat / 0.20, 0.0, 1.0))
    # blues: slightly toward teal-blue, deeper
    h = h - blue * 2.0
    sat = sat * (1.0 + 0.14 * blue)
    val = val * (1.0 - 0.10 * blue * np.clip(sat, 0, 1))
    # skin: protect (undo the global desat and hold hue)
    glob = 0.95 + 0.05 * skin
    sat = np.clip(sat * glob, 0.0, 1.0)
    # saturation rolls off in very bright, already-pale regions
    sat = sat * (1.0 - 0.15 * np.clip((val - 0.85) / 0.15, 0, 1))
    out = _hsv_to_rgb(h, sat, np.clip(val, 0, 1))
    return np.clip(out, 0.0, 1.0)


# ------------------------------------------------------------------ the render and the lattice

def sdr_picture(w: np.ndarray) -> np.ndarray:
    """Working linear light (BT.2020) -> the SDR picture state: display-gamma encoded Rec.709 RGB (0..1) before the look.

    The render gain (``working.RENDER_GAIN``), BT.2020 to Rec.709, soft gamut compression (a colour a P3 photo has outside
    Rec.709 is pulled toward its luma instead of clipped, so it keeps hue), and a shoulder on a blend of per-channel (natural
    highlight desaturation) and luma-norm (hue preserving) tone mapping, so highlights roll off with no hard clip."""
    lin = (np.asarray(w, dtype=np.float64) * W.RENDER_GAIN) @ W.M_2020_TO_709.T
    lin = soft_gamut_compress(lin)
    pc = filmic_curve(lin)
    luma = np.maximum(lin @ W.LUMA_709, 1e-9)[..., None]
    nm = lin * (filmic_curve(luma) / luma)
    mapped = 0.5 * pc + 0.5 * np.clip(nm, 0, 1.2)
    return encode_out(np.clip(mapped, 0.0, 1.0))


def capture_picture(w: np.ndarray) -> np.ndarray:
    """Working linear light -> display-gamma Rec.709 at the exposure the source was captured at: 2020 to 709, soft gamut compression,
    display gamma, and none of ``sdr_picture``'s render gain or shoulder. What the measurements that were calibrated on pictures as the
    camera rendered them (C1's neutral candidates, C2's neutral statistic) read, so a bright sky or cloud neither leaves their code
    range nor has its channels mixed by the shoulder."""
    lin = np.asarray(w, dtype=np.float64) @ W.M_2020_TO_709.T
    return encode_out(np.clip(soft_gamut_compress(lin), 0.0, 1.0))


W.OUTPUTS[DEFAULT_OUTPUT] = W.Output(DEFAULT_OUTPUT, sdr_picture, lambda v: np.clip(v, 0.0, 1.0))


def lattice_transform(e: np.ndarray, mood=None, output: str = DEFAULT_OUTPUT) -> np.ndarray:
    """Encoded working space (0..1 per channel, ``working.encode``) -> delivered signal: render, look, mood, output transform.
    This is exactly what the lattice stores."""
    out = W.OUTPUTS[output]
    v = atlantic_look(out.picture(W.decode(np.asarray(e, dtype=np.float64))))
    if mood is not None and not mood.is_identity():
        from src.render import mood as M
        v = M.mood_transform(v, mood)
    return out.encode(v)


def output_lattice(e: np.ndarray, mood=None, output: str = DEFAULT_OUTPUT) -> np.ndarray:
    """What the lattice of ``output`` stores: the SDR ``lattice_transform``, or the function the output supplies (the HDR outputs)."""
    out = W.OUTPUTS[output]
    return out.lattice(e, mood) if out.lattice is not None else lattice_transform(e, mood, output)


def hlg_transform(sig: np.ndarray, mood=None) -> np.ndarray:
    """Full-range HLG BT.2020 R'G'B' -> graded BT.709 gamma-encoded RGB, evaluated directly (what the HLG input table and the
    lattice produce together, without the table interpolation)."""
    return lattice_transform(W.encode(W.hlg_to_working(sig)), mood)


def srgb_transform(sig: np.ndarray, mood=None) -> np.ndarray:
    """sRGB-coded BT.709 R'G'B' (SDR video, sRGB stills) -> the same look, same output encoding."""
    return lattice_transform(W.encode(W.srgb_to_working(sig)), mood)


def input_hlg(sig: np.ndarray) -> np.ndarray:
    """HLG signal -> encoded working space (what the HLG input table stores)."""
    return W.encode(W.hlg_to_working(sig))


def input_sdr(sig: np.ndarray) -> np.ndarray:
    """sRGB-coded BT.709 signal -> encoded working space (what the SDR video input table stores)."""
    return W.encode(W.srgb_to_working(sig))


# ------------------------------------------------------------------ LUT builders

def _lattice(n: int) -> np.ndarray:
    """(n^3, 3) RGB lattice in .cube order (red index varies fastest)."""
    g = np.linspace(0.0, 1.0, n)
    b, gg, r = np.meshgrid(g, g, g, indexing="ij")
    return np.stack([r.ravel(), gg.ravel(), b.ravel()], -1)


def write_cube(path: Path, table: np.ndarray, title: str, n: int = LUT_SIZE) -> None:
    lines = [f'TITLE "{title}"', f"LUT_3D_SIZE {n}", "DOMAIN_MIN 0.0 0.0 0.0",
             "DOMAIN_MAX 1.0 1.0 1.0", ""]
    lines += [f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in table]
    path.write_text("\n".join(lines) + "\n")


def read_cube(path: Path) -> np.ndarray:
    """Return table of shape (n, n, n, 3) indexed [b][g][r]."""
    n = None
    rows = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "TITLE", "DOMAIN")):
            continue
        if line.startswith("LUT_3D_SIZE"):
            n = int(line.split()[1])
            continue
        rows.append([float(x) for x in line.split()])
    arr = np.asarray(rows, dtype=np.float32)
    assert n and arr.shape == (n ** 3, 3), "malformed cube"
    return arr.reshape(n, n, n, 3)




LOOKS = ("atlantic",)  # named film-look presets; the lattice builder below implements "atlantic"
DEFAULT_LOOK = "atlantic"


def look_fingerprint(look: str = DEFAULT_LOOK) -> str:
    """Hash of everything that determines the LUT contents (parameters and transform code, the working space included).

    Used in LUT file names and in render cache keys, so editing a look parameter, a transform or the working space
    regenerates the LUTs and re-renders exactly the clips it affects (D13). The table sizes are part of the cache key of the value, so a
    process that changes ``LUT_SIZE`` (a test with a small lattice) never gets the fingerprint, and so the file names, of the other size."""
    return _look_fingerprint(look, LUT_SIZE, INPUT_LUT_SIZE)


@lru_cache(maxsize=None)
def _look_fingerprint(look: str, lut_size: int, input_lut_size: int) -> str:
    import hashlib

    if look not in LOOKS:
        raise ValueError(f"unknown look {look!r}; available: {', '.join(LOOKS)}")
    h = hashlib.sha256()
    h.update(f"{look}|{lut_size}|{input_lut_size}|{OUT_GAMMA}|{DEFAULT_OUTPUT}|{W.fingerprint()}".encode())
    from src.render import correction as corr_lib
    for fn in (encode_out, soft_gamut_compress, filmic_curve, _rgb_to_hsv, _hsv_to_rgb, _window, atlantic_look, sdr_picture, capture_picture,
               lattice_transform, hlg_transform, srgb_transform, input_hlg, input_sdr,
               # the still path: how a photo reaches the working space, and the table arithmetic the numpy side shares with ffmpeg
               still_encoded, _pil_encoded, _grey16_encoded, _decode_rows, _to_encoded, _array16_encoded, _icc_to_srgb,
               _apply_lut_tetrahedral, corr_lib.apply_shaper):
        h.update(codeid.source(fn).encode())
    return h.hexdigest()[:12]


look_fingerprint.cache_clear = _look_fingerprint.cache_clear     # the tests that change the working space reset it


def _gfx_name(output: str) -> str:
    from src.render import hdr
    return hdr.gfx_name()


def _input_name(stem: str) -> str:
    return f"{stem}_n{INPUT_LUT_SIZE}_{W.fingerprint()}.cube"       # the size is part of the name: a table of another size is another file


def output_fingerprint(look: str = DEFAULT_LOOK, output: str = DEFAULT_OUTPUT) -> str:
    """The fingerprint a lattice, a shot or a group of ``output`` is named by. The SDR output's is ``look_fingerprint`` (so nothing of
    the SDR pipeline re-keyed when HDR was added); another output's also covers the code that makes its pixels."""
    fp = W.OUTPUTS[output].fingerprint
    if fp is None:
        return look_fingerprint(look)
    import hashlib
    return hashlib.sha256(f"{look_fingerprint(look)}|{output}|{fp()}".encode()).hexdigest()[:12]


def _grade_name(look: str, mood=None, output: str = DEFAULT_OUTPUT) -> str:
    name = f"grade_{output}_{look}_{output_fingerprint(look, output)}"
    if mood is not None and not mood.is_identity():
        from src.render import mood as M
        name += f"_m{M.fingerprint(mood)}"
    return f"{name}.cube"


def lut_paths(look: str = DEFAULT_LOOK, mood=None, output: str = DEFAULT_OUTPUT) -> dict[str, Path]:
    """Where the three tables of this look (and mood, and output) live, built or not. Keys are IN_HLG_LUT, IN_SDR_LUT and
    GRADE_LUT, plus GFX_LUT for an HDR output. The input tables are the same for every output."""
    paths = {IN_HLG_LUT: LUT_DIR / _input_name(IN_HLG_LUT), IN_SDR_LUT: LUT_DIR / _input_name(IN_SDR_LUT),
             GRADE_LUT: LUT_DIR / _grade_name(look, mood, output)}
    if W.OUTPUTS[output].hdr:
        paths[GFX_LUT] = LUT_DIR / _gfx_name(output)       # graphics (cards, maps, lower-thirds) to the HDR signal, at graphics white
    return paths


def _write_atomic(p: Path, table: np.ndarray, title: str, n: int) -> None:
    # written under a temporary name and renamed, so a render that reads the file never sees half a table
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f".{os.getpid()}.{threading.get_ident()}.part")
    try:
        write_cube(tmp, table, title, n)
        tmp.replace(p)
    finally:
        tmp.unlink(missing_ok=True)   # a write that threw (disk full) leaves no half table behind


def _build(key: str, path: Path, n: int, look: str, mood, output: str = DEFAULT_OUTPUT) -> None:
    n_in = min(n, INPUT_LUT_SIZE)
    if key == IN_HLG_LUT:
        _write_atomic(path, input_hlg(_lattice(n_in)), "HLG BT.2020 to working space (log encoded)", n_in)
    elif key == IN_SDR_LUT:
        _write_atomic(path, input_sdr(_lattice(n_in)), "sRGB BT.709 to working space (log encoded)", n_in)
    elif key == GFX_LUT:
        from src.render import hdr
        n_gfx = hdr.GFX_LUT_SIZE
        _write_atomic(path, hdr.graphics(_lattice(n_gfx)), "SDR graphics (Rec.709, gamma 2.2) to HLG BT.2020 at graphics white", n_gfx)
    else:
        title = f"working space to {output}, {look}"
        if mood is not None and not mood.is_identity():
            from src.render import mood as M
            title += f" + mood {M.fingerprint(mood)}"
        _write_atomic(path, output_lattice(_lattice(n), mood, output), title, n)


def generate_luts(out_dir: Optional[Path] = None, n: Optional[int] = None, look: str = DEFAULT_LOOK, mood=None,
                  output: str = DEFAULT_OUTPUT) -> dict[str, Path]:
    """Write the input tables and the lattice of the look (with a ``render.mood.MoodParams``, the lattice with that mood) to
    ``out_dir`` (default ``LUT_DIR``, read when called) at ``n`` points (default ``LUT_SIZE``)."""
    out_dir = LUT_DIR if out_dir is None else out_dir
    n = LUT_SIZE if n is None else n
    paths = {k: Path(out_dir) / p.name for k, p in lut_paths(look, mood, output).items()}
    for key, p in paths.items():
        _build(key, p, n, look, mood, output)
    return paths


def ensure_luts(look: str = DEFAULT_LOOK, mood=None, output: str = DEFAULT_OUTPUT) -> dict[str, Path]:
    """Paths of the tables for this look (and mood), each generated on first use. Keys are IN_HLG_LUT, IN_SDR_LUT, GRADE_LUT.
    The input tables do not depend on the mood, so a mood costs one lattice."""
    paths = lut_paths(look, mood, output)
    for key, p in paths.items():
        if not p.exists():
            _build(key, p, LUT_SIZE, look, mood, output)
    return paths


# ------------------------------------------------------------------- video side

def is_hlg(path) -> bool:
    """True if the first video stream is tagged ARIB STD-B67 (HLG)."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=color_transfer", "-of", "json", str(path)],
            capture_output=True, text=True, check=True).stdout
        streams = json.loads(out).get("streams", [])
        return bool(streams) and streams[0].get("color_transfer") == "arib-std-b67"
    except Exception:
        return False


def _ff_path(p: Path) -> str:
    # lut3d file= value: escape characters that are special in filtergraphs
    return str(p).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def grade_signature(filter_text: str) -> str:
    """A grade filter's text without the LUT and shaper folders, so a moved checkout keeps its cache but a changed filter, table
    or look does not (the file names carry the fingerprints)."""
    for d in (LUT_DIR / "shapers", LUT_DIR):
        filter_text = filter_text.replace(_ff_path(d) + "/", "")
    return filter_text


def video_grade_filter(is_hlg: bool, size: tuple[int, int] | None = None, look: str = DEFAULT_LOOK,
                       pix_fmt: str = "yuv420p", mood=None, correction=None, build_files: bool = True,
                       output: str = DEFAULT_OUTPUT) -> str:
    """ffmpeg -vf fragment: decoded source -> graded `pix_fmt` (default yuv420p), BT.709 tagged (the tags of ``output``: BT.2020 HLG for
    an HDR output, see ``render.hdr``, which is graded into 10-bit formats only).

    The grade runs in float, so asking for a 10-bit format (the ProRes intermediates use yuv422p10le) keeps the precision
    the 8-bit default throws away.

    HLG sources use the BT.2020 matrix and the HLG input table; SDR sources use the BT.709 matrix and the sRGB input
    table. Both go on through the same shaper (when the shot has a correction) and the same lattice.
    If `size` is given the frame is resized in the same swscale pass, before
    grading (4x cheaper than grading 4K).  Without `size` no resize happens.
    Output is limited range. ``mood`` (a ``render.mood.MoodParams`` or None) selects the lattice with that mood.
    ``correction`` (a ``render.correction.Correction`` or None) adds the shot's 1D shaper between the input table and the
    lattice and, for a manual saturation, a channel mixer after it; None leaves the filter exactly as it was. ``build_files``
    false only names the shaper file (a cache key does not need it written).
    """
    from src.render import correction as corr_lib

    paths = ensure_luts(look, mood, output)
    pre, post = corr_lib.video_filters(correction, build_files, output)
    matrix = "bt2020" if is_hlg else "bt709"
    wh = f"{size[0]}:{size[1]}:" if size else ""
    in_flags = "flags=bicubic+accurate_rnd+full_chroma_int"
    lut_in = _ff_path(paths[IN_HLG_LUT if is_hlg else IN_SDR_LUT])
    lut_grade = _ff_path(paths[GRADE_LUT])
    tags = W.OUTPUTS[output].tags
    return (
        f"scale={wh}{in_flags}:in_color_matrix={matrix}:in_range=tv:out_range=pc,"
        f"format=gbrpf32le,"
        f"lut3d=file='{lut_in}':interp=tetrahedral,{pre}lut3d=file='{lut_grade}':interp=tetrahedral,{post}"
        f"scale=flags=bicubic+accurate_rnd+full_chroma_int:out_color_matrix={tags.matrix}:out_range=tv,"
        f"format={pix_fmt},"
        f"{tags.setparams()}"
    )


def finishing_filter() -> str:
    """Optional master finish for yuv420p BT.709 input.

    * Vignette: `vignette=angle=PI/9` ~ a 6-8% corner falloff, enough to hold
      the eye in-frame but not visible as a dark ring.
    * Grain: temporal luma-only noise, strength 2 (of 100).  Dithers 8-bit
      gradient banding in skies and adds a filmic texture; at 2 the H.264
      bitrate cost measured in tests/notes is small (see report).
    """
    return "vignette=angle=PI/9:eval=init,noise=c0s=2:c0f=t"


# ---------------------------------------------------------------------- stills

def _apply_lut_tetrahedral(img: np.ndarray, lut: np.ndarray, chunk: int = 262_144) -> np.ndarray:
    """img float32 (H, W, 3) 0..1 -> graded float32 through a (n, n, n, 3) table indexed [b][g][r], with tetrahedral
    interpolation: the same four-corner arithmetic as ffmpeg's ``lut3d interp=tetrahedral`` (the cell is cut into six
    tetrahedra by the order of the three fractions; the weights are the gaps between the sorted fractions). Chunked to stay
    in cache."""
    n = lut.shape[0]
    h, w, _ = img.shape
    flat = img.reshape(-1, 3)
    out = np.empty_like(flat)
    tab = np.ascontiguousarray(lut, dtype=np.float32).reshape(-1, 3)
    strides = np.array([1, n, n * n], dtype=np.int64)
    far = 1 + n + n * n
    for s in range(0, flat.shape[0], chunk):
        p = np.clip(flat[s:s + chunk], 0.0, 1.0) * np.float32(n - 1)
        i0 = np.minimum(p.astype(np.int64), n - 2)
        d = p - i0
        order = np.argsort(-d, axis=1, kind="stable")        # axes by descending fraction
        ds = np.take_along_axis(d, order, axis=1)
        off = strides[order]
        base = i0 @ strides
        i1 = base + off[:, 0]
        i2 = i1 + off[:, 1]
        i3 = base + far
        out[s:s + chunk] = (tab[base] * (1.0 - ds[:, 0:1]) + tab[i1] * (ds[:, 0:1] - ds[:, 1:2])
                            + tab[i2] * (ds[:, 1:2] - ds[:, 2:3]) + tab[i3] * ds[:, 2:3])
    return out.reshape(h, w, 3)


def apply_lut(img: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Multi-threaded tetrahedral lookup (numpy gathers release the GIL)."""
    from concurrent.futures import ThreadPoolExecutor
    k = max(1, min(os.cpu_count() or 1, 12, img.shape[0] // 64))
    parts = np.array_split(img, k, axis=0)
    with ThreadPoolExecutor(k) as ex:
        return np.concatenate(list(ex.map(lambda q: _apply_lut_tetrahedral(q, lut), parts)), axis=0)


def _grade_lut(look: str = DEFAULT_LOOK, mood=None, output: str = DEFAULT_OUTPUT) -> np.ndarray:
    """The lattice of this look, mood and output as an array, read through the file ``ensure_luts`` names: the cache below is keyed by the
    path and the file's modification time and size, so a table from another ``LUT_DIR``, another size or another version of the code
    (a different name) is never served for this one."""
    path = ensure_luts(look, mood, output)[GRADE_LUT]
    st = Path(path).stat()
    return _read_lattice(str(path), st.st_mtime_ns, st.st_size)


@lru_cache(maxsize=8)
def _read_lattice(path: str, mtime_ns: int, size: int) -> np.ndarray:
    return read_cube(Path(path))


_grade_lut.cache_clear = _read_lattice.cache_clear


_ROWS = 256   # rows of a still converted to the working space at a time (bounds the float temporaries)


def _decode_rows(arr: np.ndarray, profile, space: str) -> np.ndarray:
    """Signal rows (uint8 or float 0..1, (h, w, 3)) to the encoded working space, float32.

    ``profile``: a parsed ICC matrix profile, or None for sRGB. ``space``: for float arrays that carry no profile
    (developed RAW), the name of the space they are coded in ("srgb" or "display-p3")."""
    if profile is None:
        curve = W.srgb_eotf
        matrix = (W.M_P3_TO_2020 if space == "display-p3" else W.M_709_TO_2020).T.astype(np.float32)
        curves = (curve, curve, curve)
    else:
        curves, matrix = profile.curves, profile.matrix().T.astype(np.float32)
    if arr.dtype == np.uint8:
        tabs = [np.asarray(c(np.arange(256) / 255.0), dtype=np.float32) for c in curves]
        lin = np.stack([tabs[c][arr[..., c]] for c in range(3)], axis=-1)
    else:
        lin = np.stack([np.asarray(curves[c](arr[..., c]), dtype=np.float32) for c in range(3)], axis=-1)
    return W.encode(lin @ matrix).astype(np.float32)


def _to_encoded(arr: np.ndarray, profile, space: str = "srgb") -> np.ndarray:
    out = np.empty(arr.shape, dtype=np.float32)
    for r in range(0, arr.shape[0], _ROWS):
        out[r:r + _ROWS] = _decode_rows(arr[r:r + _ROWS], profile, space)
    return out


def _array16_encoded(arr, max_side: int | None, space: str):
    """Developed RAW (uint16 RGB coded in ``space``, already upright, see src.ingest.raw) -> encoded working space, resized to
    ``max_side``."""
    from PIL import Image
    x = arr.astype(np.float32) / 65535.0
    if max_side and max(x.shape[:2]) > max_side:
        k = max_side / max(x.shape[:2])
        size = (round(x.shape[1] * k), round(x.shape[0] * k))
        x = np.stack([np.asarray(Image.fromarray(x[..., c], "F").resize(size, Image.LANCZOS)) for c in range(3)], axis=-1)
    return _to_encoded(np.ascontiguousarray(np.clip(x, 0.0, 1.0)), None, space)


# The CMYK profile a CMYK still without one is read with (macOS' own); elsewhere such a still is counted as unconverted.
DEFAULT_CMYK_PROFILE = Path("/System/Library/ColorSync/Profiles/Generic CMYK Profile.icc")

_FALLBACKS = {"lcms": 0, "unconverted": 0, "grey16": 0, "default_cmyk": 0}
_fallback_lock = threading.Lock()
_GREY16_MODES = ("I;16", "I;16L", "I;16B", "I")


def still_fallback_kind(img) -> str | None:
    """Which way a PIL still leaves the exact ICC path, decided from its header alone (no decoding): ``grey16`` (a 16-bit grey image,
    read as sRGB-coded grey), ``lcms`` (a profile ``working.parse_icc`` does not handle, or one on a grey or CMYK image, converted to
    sRGB by the colour management library in the image's own mode), ``default_cmyk`` (a CMYK image with no profile, read with the
    system's generic CMYK profile), ``unconverted`` (a CMYK image with no profile where that profile file does not exist: a naive
    conversion) or None (the exact path: an RGB image with a matrix profile, or none and so sRGB). The render uses
    it to record, once per shot, which stills were not read exactly (``provenance``); the counters below are the process's own
    diagnostics (they count each read, so a shot measured and rendered counts twice)."""
    if img.mode in _GREY16_MODES:
        return "grey16"
    mode = img.mode if img.mode in ("RGB", "L", "CMYK") else "RGB"      # as _pil_encoded: palette, alpha and 1-bit images are converted to RGB first
    prof = img.info.get("icc_profile")
    if prof:
        if mode == "RGB" and W.parse_icc_cached(bytes(prof)) is not None:
            return None
        try:
            import io
            from PIL import ImageCms
            # can lcms build the transform _icc_to_srgb will ask for (this profile, this mode, to sRGB)? A garbage profile or an
            # RGB profile on a grey image cannot, and is then read as sRGB
            ImageCms.buildTransform(ImageCms.ImageCmsProfile(io.BytesIO(bytes(prof))), ImageCms.createProfile("sRGB"), mode, "RGB")
        except Exception:  # noqa: BLE001
            return "unconverted"
        return "lcms"
    if mode == "CMYK":
        return "default_cmyk" if DEFAULT_CMYK_PROFILE.is_file() else "unconverted"
    return None


def icc_fallback_counts() -> dict:
    """How many stills of this process left the exact ICC path, by kind (see ``still_fallback_kind``; ``unconverted`` is a conversion
    that failed, the pixels were then read as sRGB). A still is counted each time it is read."""
    with _fallback_lock:
        return dict(_FALLBACKS)


def _count_fallback(kind: str, why: str) -> None:
    with _fallback_lock:
        _FALLBACKS[kind] += 1
        first = _FALLBACKS[kind] == 1
    if first:   # one line per kind and process; the count is in the provenance
        logger.warning("still colour: %s (%s); counted in the provenance", why, kind)


def _grey16_encoded(img, max_side: int | None):
    """A 16-bit grey still ("I;16" from a 16-bit grey PNG): full 16-bit precision, no clipping to 8 bits, read as sRGB-coded grey."""
    arr = np.asarray(img)
    if img.mode == "I":
        arr = np.clip(arr, 0, 65535)
    rgb = np.repeat(arr.astype(np.uint16)[..., None], 3, axis=2)
    _count_fallback("grey16", "16-bit grey image read as sRGB-coded grey")
    return _array16_encoded(rgb, max_side, "srgb")


def _pil_encoded(pil_image, max_side: int | None):
    """PIL still -> encoded working space: EXIF orientation, resize to ``max_side``, then the embedded ICC profile (Display P3 from
    an iPhone, sRGB, Adobe RGB, ...) read to linear light and the 3x3 matrix to BT.2020. A still without a profile is sRGB.
    A profile the reader does not handle (LUT-based, grey, CMYK) is converted to sRGB by the colour management library in the
    image's own mode, with a warning and a count (``icc_fallback_counts``); 16-bit grey keeps its 16 bits."""
    from PIL import Image, ImageOps
    img = ImageOps.exif_transpose(pil_image)
    prof = img.info.get("icc_profile")
    if img.mode in _GREY16_MODES:
        return _grey16_encoded(img, max_side)
    if img.mode not in ("RGB", "L", "CMYK"):
        img = img.convert("RGB")           # palette, alpha, 1-bit: no colour management on those
    if max_side and max(img.size) > max_side:
        k = max_side / max(img.size)
        img = img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS)
        if prof:
            img.info["icc_profile"] = prof   # resize drops info; ICC runs on the small image
    if not prof and img.mode == "CMYK" and DEFAULT_CMYK_PROFILE.is_file():
        prof = DEFAULT_CMYK_PROFILE.read_bytes()     # a CMYK image with no profile: the generic one, not a naive RGB conversion
        _count_fallback("default_cmyk", "a CMYK image without a profile was read with the generic CMYK profile")
    profile = W.parse_icc_cached(bytes(prof)) if prof else None
    if profile is not None and img.mode == "RGB":
        return _to_encoded(np.asarray(img, dtype=np.uint8), profile)
    if prof:
        img = _icc_to_srgb(img, prof)        # in the image's own mode (grey, CMYK, a LUT-based RGB profile), out as sRGB
    if img.mode != "RGB":
        if img.mode == "CMYK":
            _count_fallback("unconverted", "a CMYK image without a profile and no CMYK profile on this machine: naive conversion")
        img = img.convert("RGB")
    return _to_encoded(np.asarray(img, dtype=np.uint8), None)


def _icc_to_srgb(img, prof: bytes):
    """Fallback for a profile ``working.parse_icc`` does not handle (or one on an image that is not RGB): conversion to sRGB 8-bit
    through lcms, in the image's own mode so a grey or CMYK profile matches its image. A failure is counted and logged, and the
    pixels are then read as sRGB."""
    from PIL import ImageCms
    import io
    try:
        src = ImageCms.ImageCmsProfile(io.BytesIO(prof))
        out = ImageCms.profileToProfile(img, src, ImageCms.createProfile("sRGB"), renderingIntent=0, outputMode="RGB")
        _count_fallback("lcms", "an ICC profile the matrix reader does not handle was converted to sRGB by lcms")
        return out
    except Exception as e:  # noqa: BLE001
        _count_fallback("unconverted", f"the ICC profile could not be applied ({type(e).__name__}: {e}); the pixels are read as sRGB")
        return img


def still_encoded(pil_image, max_side: int | None = 3840):
    """The float32 (H, W, 3) encoded-working-space values ``grade_image`` feeds the tables for this still (a PIL image or the
    uint16 array of a developed RAW). The correction measurement reads the same values."""
    if isinstance(pil_image, np.ndarray):
        from src.ingest import raw
        return _array16_encoded(pil_image, max_side, raw.OUTPUT_SPACE)
    return _pil_encoded(pil_image, max_side)


def _graded_array(x, look: str, mood, correction, output: str = DEFAULT_OUTPUT):
    """Encoded working space -> shaper (the gain) -> tone table (C6, only for an output that takes one) -> lattice of ``output`` -> manual
    saturation, float32 0..1."""
    if correction is not None:
        from src.render import correction as corr_lib
        if corr_lib.has_table(correction):
            x = corr_lib.apply_shaper(x, corr_lib.read_shaper(str(corr_lib.ensure_shaper(correction))))
        x = np.ascontiguousarray(x, dtype=np.float32)
        if corr_lib.has_tone(correction, output):      # C6: the clip's tone table, between the shaper and the lattice (SDR outputs only)
            x = apply_lut(x, corr_lib.read_tone(str(corr_lib.ensure_tone(correction, output))))
    out = apply_lut(x, _grade_lut(look, mood, output))
    if correction is not None:
        out = corr_lib.apply_saturation(out, correction.saturation)
    return out


def _finish_still(x, look: str, mood, correction):
    """Encoded working space -> shaper -> lattice -> manual saturation -> 8-bit with the deterministic dither."""
    from PIL import Image
    out = _graded_array(x, look, mood, correction)
    rng = np.random.default_rng(1234)
    out = out * 255.0 + (rng.random(out.shape, dtype=np.float32) - 0.5)
    return Image.fromarray(np.clip(np.rint(out), 0, 255).astype(np.uint8), "RGB")


def grade_image(pil_image, max_side: int | None = 3840, look: str = DEFAULT_LOOK, mood=None, correction=None):
    """Still -> graded sRGB/709 PIL image (embedded ICC profile to the working space, then the shaper and the lattice).

    Orientation is applied from EXIF.  `max_side` (default 3840, None = off) downsizes
    first (LANCZOS); the Ken Burns renderer never needs more than ~4K.  Output has 8-bit quantisation with deterministic
    +/-0.5 LSB dither to avoid sky banding.  A uint16 (H, W, 3) numpy array is accepted as the developed form of a RAW
    still (Display P3 coded, upright; no EXIF or ICC step is needed). ``mood`` (a ``render.mood.MoodParams`` or None) grades
    with the lattice that has the mood, the same one the video of that chapter uses. ``correction`` (a
    ``render.correction.Correction`` or None) puts the shot's shaper before the lattice, the same table the video uses.
    """
    return _finish_still(still_encoded(pil_image, max_side), look, mood, correction)


from src.render import hdr as _hdr   # noqa: E402  (the HDR output registers itself once the render and the look above exist)

_hdr.register()


def grade_image_hdr(pil_image, max_side: int | None = 3840, look: str = DEFAULT_LOOK, mood=None, correction=None,
                    output: str = "hlg2020") -> np.ndarray:
    """``grade_image`` for an HDR output: the same shaper and the lattice of ``output``, returned as a uint16 (H, W, 3) array of the
    HDR signal. An HLG signal at 8 bits bands in skies at HDR brightness, so the Ken Burns renderer
    (``framing.render_ken_burns_hdr``) resamples these 16 bit values and the encoder gets 10 bits of picture."""
    out = _graded_array(still_encoded(pil_image, max_side), look, mood, correction, output)
    return np.clip(np.rint(out * 65535.0), 0, 65535).astype(np.uint16)


def graphics_filter(output: str, pix_fmt: str, from_yuv: bool = False, alpha: bool = False) -> str:
    """ffmpeg fragment that takes a graphic drawn for the SDR master to the signal of an HDR ``output`` at graphics white: RGB (or,
    with ``from_yuv``, BT.709 limited range YCbCr such as a map clip) through the graphics table, then the output's matrix, ``pix_fmt``
    and tags. The table is written on first use. ``alpha``: the picture has an alpha plane (a lower-third overlay), which is kept; ``pix_fmt``
    is then a format with alpha such as ``yuva444p10le``."""
    gfx = _ff_path(ensure_luts(output=output)[GFX_LUT])
    tags = W.OUTPUTS[output].tags
    head = "scale=flags=bicubic+accurate_rnd+full_chroma_int:in_color_matrix=bt709:in_range=tv:out_range=pc," if from_yuv else ""
    planar = "gbrapf32le" if alpha else "gbrpf32le"
    return (f"{head}format={planar},lut3d=file='{gfx}':interp=tetrahedral,"
            f"scale=flags=bicubic+accurate_rnd+full_chroma_int:out_color_matrix={tags.matrix}:out_range=tv,format={pix_fmt},{tags.setparams()}")


if __name__ == "__main__":
    for name, p in generate_luts().items():
        print("wrote", p)
