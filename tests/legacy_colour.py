"""The v6/C1 colour pipeline as it was before C9 (two separate look LUTs), kept as a reference for the tests.

Only the maths is kept (no LUT files, no ffmpeg): ``hlg_transform`` and ``srgb_transform`` map a source signal straight to the
graded output exactly as ``render.color`` did at commit 93d005d. Tests use it to show how far the single working-space pipeline
moved the look of video (not at all, within the look's green-gate fix) and how far apart photos and video used to be.
"""
from __future__ import annotations

import numpy as np

OUT_GAMMA = 2.2
HLG_SYSTEM_GAMMA = 1.2
HLG_EXPOSURE = 0.58

_A, _B, _C = 0.17883277, 0.28466892, 0.55991073


def hlg_inverse_oetf(e: np.ndarray) -> np.ndarray:
    """HLG signal -> normalised scene linear (0..1, 1 = peak)."""
    e = np.clip(e, 0.0, 1.0)
    lo = e * e / 3.0
    hi = (np.exp((e - _C) / _A) + _B) / 12.0
    return np.where(e <= 0.5, lo, hi)


M_2020_TO_709 = np.array(
    [[1.6605, -0.5876, -0.0728],
     [-0.1246, 1.1329, -0.0083],
     [-0.0182, -0.1006, 1.1187]], dtype=np.float64)

M_P3_TO_709 = None  # stills use ICC conversion, no matrix needed


def srgb_eotf(v: np.ndarray) -> np.ndarray:
    v = np.clip(v, 0.0, 1.0)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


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
    val = val * (1.0 - 0.08 * green)                     # a touch deeper for lush look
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


# ------------------------------------------------------------------ LUT builders

def hlg_transform(sig: np.ndarray) -> np.ndarray:
    """Full-range HLG BT.2020 R'G'B' -> graded BT.709 gamma-encoded RGB."""
    sig = sig.astype(np.float64)
    scene = hlg_inverse_oetf(sig)                       # 0..1, 1 == peak (1000 nit)
    ys = scene @ np.array([0.2627, 0.6780, 0.0593])
    ootf = np.power(np.maximum(ys, 1e-9), HLG_SYSTEM_GAMMA - 1.0)[..., None]
    disp = scene * ootf                                 # display light, 1 == 1000 nit
    lin = disp * (1000.0 / 203.0) * HLG_EXPOSURE        # 1 == diffuse white (x exposure)
    lin = lin @ M_2020_TO_709.T
    lin = soft_gamut_compress(lin)
    # shoulder on a blend of per-channel (natural highlight desaturation) and
    # luma-norm (hue preserving) tone mapping
    pc = filmic_curve(lin)
    luma = np.maximum(lin @ np.array([0.2126, 0.7152, 0.0722]), 1e-9)[..., None]
    nm = lin * (filmic_curve(luma) / luma)
    mapped = 0.5 * pc + 0.5 * np.clip(nm, 0, 1.2)
    mapped = np.clip(mapped, 0.0, 1.0)
    return atlantic_look(encode_out(mapped))


def srgb_transform(sig: np.ndarray) -> np.ndarray:
    """sRGB-encoded stills -> same look, same output encoding."""
    lin = srgb_eotf(sig.astype(np.float64))
    # stills are already display referred; apply only a very mild shoulder so
    # blown skies keep a little tone, then re-encode with the video gamma.
    lin = filmic_curve(lin * 1.0, knee=0.80)
    return atlantic_look(encode_out(lin))
