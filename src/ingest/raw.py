"""RAW development for Apple ProRAW (and other) DNG stills through Core Image's RAW pipeline (v7 C3).

Why this exists
---------------
``sips`` converted DNGs with settings nobody chose, took about 8 s per 48 MP file and produced an 8-bit
result. Core Image's ``CIRAWFilter`` is the engine behind Photos: it reads the file's own white balance
(``neutralTemperature`` and ``neutralTint`` come from the DNG) and baseline exposure, applies Apple's
default tone curve, and lets us choose the output colour space and bit depth.

Public API
----------
develop_raw_array(path, max_side=None, exposure_ev=0.0, auto_highlights=True, use_cache=True, cache_dir=None)
    -> numpy uint16 (H, W, 3), Display P3 primaries with the sRGB transfer curve, upright (EXIF orientation applied)
develop_raw(path, max_side=None, exposure_ev=0.0, ...) -> PIL.Image
    8-bit RGB version of the same pixels, with a tiny deterministic dither and the Display P3 ICC profile attached
fingerprint() / cache_signature(path) -> str
    Hashes for render cache keys. They change when the developer, its settings or the macOS RAW decoder change.
is_raw(path) -> bool

Colour contract (what ``src.render.color.grade_image`` expects)
---------------------------------------------------------------
Output is Display P3 primaries (``OUTPUT_SPACE``) with the sRGB transfer curve, full range, 16 bits per channel,
the same space an iPhone's HEIC and JPEG stills are in (C9: the working space is wide gamut, so a RAW is no longer
clipped to sRGB on the way in; before C9 the output was sRGB). Core Image does the conversion from its linear
extended-sRGB working space in half-float, so the gamut mapping happens before any quantisation. ``grade_image`` takes
either this uint16 array (read as ``OUTPUT_SPACE``) or the PIL image (which carries the Display P3 ICC profile and is
read like any other P3 still). The cached file is a 16-bit PNG with the Display P3 profile embedded.

Highlight latitude (measured on 127 real ProRAW DNGs
----------------------------------------------------------------------------------------------------------
Apple's defaults (boost 1.0, shadow boost 0.9, local tone map 1.0, highlight recovery on) already roll the
highlights off well, and every softer boost setting only flattened the image (p1 to p99 luminance spread from
0.82 to 0.75 at boost 0.5) without reducing clipping. The one real failure is a handful of frames whose sky or
sun still clips after the default curve. For those, ``auto_highlights`` probes a small render and steps the
exposure down in HIGHLIGHT_EV_STEPS until the clipped share is at most CLIP_TARGET_PCT, never past the
last step. Normal frames are untouched.
"""
from __future__ import annotations

import hashlib
import logging
import os
import platform
import threading
from pathlib import Path
from typing import Optional

import numpy as np

from src.core.config import CACHE_DIR

logger = logging.getLogger(__name__)

RAW_VERSION = 2            # bump when the developer's output changes in any way not captured by the constants below
RAW_EXTENSIONS = {".dng"}
CACHE_SUBDIR = "raw"

# --- Core Image RAW settings. Apple's defaults, written down so a future OS cannot change them silently. ---
BOOST_AMOUNT = 1.0               # Apple default tone curve strength (0 = flat, lower values only flattened the image)
BOOST_SHADOW_AMOUNT = 0.9        # shadow lift of Apple's default
LOCAL_TONE_MAP_AMOUNT = 1.0      # 0.5 clipped about four times more highlight pixels, so keep it at 1
HIGHLIGHT_RECOVERY = True        # no measured effect on SDR output, kept on for safety
GAMUT_MAPPING = True             # map into the output gamut in float instead of clipping channels
# --- Adaptive highlight protection (see module docstring) ---
CLIP_LEVEL = 0.995               # a pixel counts as clipped when its largest channel reaches this share of full scale
CLIP_TARGET_PCT = 0.25           # accepted share of clipped pixels, in percent of the frame
HIGHLIGHT_EV_STEPS = (0.0, -0.15, -0.30, -0.45)
PROBE_SIDE = 512                 # long side of the probe renders
# --- output ---
OUT_MAX = 65535
OUTPUT_SPACE = "display-p3"      # the colour space of the developed array: Display P3 primaries, sRGB transfer curve
JPEG_ICC = None  # filled lazily with the Display P3 profile bytes

_lock = threading.Lock()
_ctx = None
_out_space = None                     # the colour space the pixels are produced and tagged in (Display P3, see OUTPUT_SPACE)
_sem = threading.Semaphore(2)    # at most two developments at once, a 48 MP decode is large


class RawDevelopError(RuntimeError):
    """The file could not be developed."""


def is_raw(path) -> bool:
    return Path(path).suffix.lower() in RAW_EXTENSIONS


# ------------------------------------------------------------------ Core Image plumbing

def _init():
    """Create the shared CIContext once. pyobjc loads symbols lazily and that is not thread safe, so touch them here."""
    global _ctx, _out_space
    with _lock:
        if _ctx is not None:
            return _ctx
        import Quartz
        for n in ("CIRAWFilter", "CIContext", "CGColorSpaceCreateWithName", "kCGColorSpaceSRGB", "kCGColorSpaceExtendedLinearSRGB",
                  "kCIFormatRGBA16", "kCIFormatRGBAh", "kCIContextWorkingColorSpace", "kCIContextWorkingFormat",
                  "CGDataProviderCreateWithCFData", "CGImageCreate", "kCGColorSpaceDisplayP3", "CGColorSpaceCopyICCData", "CGImageDestinationCreateWithURL", "CGImageSourceCreateWithURL",
                  "CGImageSourceCreateImageAtIndex", "CGDataProviderCopyData", "kCGBitmapByteOrder16Little", "kCGImageAlphaNone",
                  "kCGRenderingIntentDefault"):
            getattr(Quartz, n)
        _out_space = Quartz.CGColorSpaceCreateWithName(Quartz.kCGColorSpaceDisplayP3)
        linear = Quartz.CGColorSpaceCreateWithName(Quartz.kCGColorSpaceExtendedLinearSRGB)
        _ctx = Quartz.CIContext.contextWithOptions_({Quartz.kCIContextWorkingColorSpace: linear,
                                                     Quartz.kCIContextWorkingFormat: Quartz.kCIFormatRGBAh})
        return _ctx


def _open_filter(path: Path):
    import Quartz
    from Foundation import NSURL
    _init()
    f = Quartz.CIRAWFilter.filterWithImageURL_(NSURL.fileURLWithPath_(str(path)))
    if f is None:
        raise RawDevelopError(f"Core Image cannot open {path}")
    return f


_decoder: Optional[str] = None


def decoder_version(path) -> str:
    """The RAW decoder Core Image uses ('8.dng' on macOS 27), part of every cache key. It is a property of the OS, so it is
    read from the first file and remembered for the process."""
    global _decoder
    if _decoder is None:
        try:
            _decoder = str(_open_filter(Path(path)).decoderVersion())
        except Exception:
            return "unknown"
    return _decoder


def _configure(f, scale: float, ev: float) -> None:
    f.setScaleFactor_(float(scale))
    f.setBoostAmount_(BOOST_AMOUNT)
    f.setBoostShadowAmount_(BOOST_SHADOW_AMOUNT)
    f.setLocalToneMapAmount_(LOCAL_TONE_MAP_AMOUNT)
    f.setHighlightRecoveryEnabled_(HIGHLIGHT_RECOVERY)
    f.setGamutMappingEnabled_(GAMUT_MAPPING)
    f.setExposure_(float(ev))
    # White balance (neutralTemperature, neutralTint) and baselineExposure are deliberately left at the values
    # Core Image reads from the DNG: those are the as-shot settings.


def _render(path: Path, scale: float, ev: float) -> np.ndarray:
    """One Core Image render to uint16 RGB (Display P3 primaries, sRGB curve), oriented upright."""
    import Quartz
    ctx = _init()
    f = _open_filter(path)
    _configure(f, scale, ev)
    img = f.outputImage()
    if img is None:
        raise RawDevelopError(f"Core Image produced no image for {path}")
    ext = img.extent()
    w, h = int(round(ext.size.width)), int(round(ext.size.height))
    if w <= 0 or h <= 0:
        raise RawDevelopError(f"Core Image produced an empty image for {path}")
    buf = np.zeros((h, w, 4), dtype=np.uint16)
    ctx.render_toBitmap_rowBytes_bounds_format_colorSpace_(img, buf, w * 8, ext, Quartz.kCIFormatRGBA16, _out_space)
    return np.ascontiguousarray(buf[..., :3])


def _native_long_side(path: Path) -> int:
    ns = _open_filter(path).nativeSize()
    return int(max(ns.width, ns.height))


def clipped_pct(arr: np.ndarray) -> float:
    """Percent of pixels whose largest channel is at or above CLIP_LEVEL of full scale."""
    return float((arr.max(axis=-1) >= CLIP_LEVEL * OUT_MAX).mean() * 100.0)


def highlight_ev(path: Path) -> float:
    """Exposure offset (EV, 0 or negative) the adaptive highlight rule picks for this file."""
    side = _native_long_side(path)
    scale = min(1.0, PROBE_SIDE / max(side, 1))
    chosen = HIGHLIGHT_EV_STEPS[-1]
    for ev in HIGHLIGHT_EV_STEPS:
        if clipped_pct(_render(path, scale, ev)) <= CLIP_TARGET_PCT:
            chosen = ev
            break
    return chosen


# ------------------------------------------------------------------ keys and cache

def fingerprint() -> str:
    """Hash of the developer version and every setting that shapes the pixels, for render and analysis cache keys."""
    h = hashlib.sha256()
    h.update(f"v{RAW_VERSION}|{BOOST_AMOUNT}|{BOOST_SHADOW_AMOUNT}|{LOCAL_TONE_MAP_AMOUNT}|{HIGHLIGHT_RECOVERY}|{GAMUT_MAPPING}|"
             f"{CLIP_LEVEL}|{CLIP_TARGET_PCT}|{HIGHLIGHT_EV_STEPS}|{PROBE_SIDE}|{OUTPUT_SPACE}16".encode())
    return h.hexdigest()[:10]


def cache_signature(path) -> str:
    """fingerprint() plus the macOS RAW decoder version for this file: changes when either the code or the OS decoder does."""
    return f"{fingerprint()}-{decoder_version(path)}"


def raw_cache_signature(path) -> str:
    """Empty for non-RAW files, so callers can append it to a key without disturbing existing keys."""
    return cache_signature(path) if is_raw(path) else ""


def _cache_path(path: Path, max_side: Optional[int], exposure_ev: float, auto: bool, cache_dir: Optional[Path]) -> Path:
    st = path.stat()
    raw = "|".join(str(x) for x in (cache_signature(path), path.resolve(), st.st_size, st.st_mtime_ns, max_side, f"{exposure_ev:.4f}", auto))
    d = Path(cache_dir) if cache_dir is not None else Path(CACHE_DIR) / CACHE_SUBDIR
    return d / f"{path.stem}_{hashlib.sha1(raw.encode()).hexdigest()[:16]}.png"


def _write_png(arr: np.ndarray, out: Path) -> None:
    import Quartz
    from Foundation import NSData, NSURL
    _init()
    h, w, _ = arr.shape
    data = NSData.dataWithBytes_length_(arr.tobytes(), arr.nbytes)
    img = Quartz.CGImageCreate(w, h, 16, 48, w * 6, _out_space, Quartz.kCGBitmapByteOrder16Little | Quartz.kCGImageAlphaNone,
                               Quartz.CGDataProviderCreateWithCFData(data), None, False, Quartz.kCGRenderingIntentDefault)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    dest = Quartz.CGImageDestinationCreateWithURL(NSURL.fileURLWithPath_(str(tmp)), "public.png", 1, None)
    Quartz.CGImageDestinationAddImage(dest, img, None)
    if not Quartz.CGImageDestinationFinalize(dest):
        tmp.unlink(missing_ok=True)
        raise RawDevelopError(f"cannot write {out}")
    os.replace(tmp, out)


def _read_png(path: Path) -> np.ndarray:
    import Quartz
    from Foundation import NSURL
    _init()
    src = Quartz.CGImageSourceCreateWithURL(NSURL.fileURLWithPath_(str(path)), None)
    img = Quartz.CGImageSourceCreateImageAtIndex(src, 0, None) if src is not None else None
    if img is None:
        raise RawDevelopError(f"cannot read {path}")
    if Quartz.CGImageGetBitsPerComponent(img) != 16:
        raise RawDevelopError(f"{path} is not a 16-bit image")
    w, h, bpp, bpr = (Quartz.CGImageGetWidth(img), Quartz.CGImageGetHeight(img), Quartz.CGImageGetBitsPerPixel(img),
                      Quartz.CGImageGetBytesPerRow(img))
    ch = bpp // 16
    order = Quartz.CGImageGetBitmapInfo(img) & Quartz.kCGBitmapByteOrderMask
    dtype = "<u2" if order in (Quartz.kCGBitmapByteOrder16Little, Quartz.kCGBitmapByteOrderDefault) else ">u2"
    data = np.frombuffer(Quartz.CGDataProviderCopyData(Quartz.CGImageGetDataProvider(img)), dtype=dtype)
    arr = data.reshape(h, bpr // 2)[:, :w * ch].reshape(h, w, ch)[..., :3]
    return np.ascontiguousarray(arr.astype(np.uint16))


# ------------------------------------------------------------------ public API

def develop_raw_array(path, max_side: Optional[int] = None, exposure_ev: float = 0.0, auto_highlights: bool = True,
                      use_cache: bool = True, cache_dir=None) -> np.ndarray:
    """Develop a RAW still to a 16-bit Display P3 array (see the module docstring for the colour contract).

    ``max_side`` limits the long side in pixels (None = native size, 390 MB for a 48 MP file). The resolution is
    chosen inside the RAW decode, which is cheaper and sharper than resizing afterwards. ``exposure_ev`` is added
    to the as-shot exposure on top of the adaptive highlight step."""
    p = Path(path)
    cache = _cache_path(p, max_side, exposure_ev, auto_highlights, cache_dir) if use_cache else None
    if cache is not None and cache.exists():
        try:
            return _read_png(cache)
        except Exception as e:
            logger.warning("raw: cache file %s unreadable (%s), developing again", cache, e)
    with _sem:
        side = _native_long_side(p)
        scale = 1.0 if not max_side else min(1.0, max_side / max(side, 1))
        ev = float(exposure_ev) + (highlight_ev(p) if auto_highlights else 0.0)
        arr = _render(p, scale, ev)
    if cache is not None:
        try:
            _write_png(arr, cache)
        except Exception as e:
            logger.warning("raw: cannot cache %s: %s", cache, e)
    return arr


def icc_profile() -> bytes:
    """ICC bytes of the Display P3 profile that the output is tagged with (Core Graphics' own)."""
    global JPEG_ICC
    if JPEG_ICC is None:
        import Quartz
        _init()
        JPEG_ICC = bytes(Quartz.CGColorSpaceCopyICCData(_out_space))
    return JPEG_ICC


def to_pil(arr16: np.ndarray):
    """uint16 Display P3 array to an 8-bit PIL image tagged with the Display P3 profile (deterministic +/-0.5 LSB dither against banding)."""
    from PIL import Image
    rng = np.random.default_rng(4321)
    x = arr16.astype(np.float32) * (255.0 / OUT_MAX) + (rng.random(arr16.shape, dtype=np.float32) - 0.5)
    img = Image.fromarray(np.clip(np.rint(x), 0, 255).astype(np.uint8), "RGB")
    img.info["icc_profile"] = icc_profile()
    return img


def develop_raw(path, max_side: Optional[int] = None, exposure_ev: float = 0.0, auto_highlights: bool = True,
                use_cache: bool = True, cache_dir=None):
    """Like develop_raw_array but returns an 8-bit PIL RGB image tagged with the Display P3 ICC profile."""
    return to_pil(develop_raw_array(path, max_side, exposure_ev, auto_highlights, use_cache, cache_dir))


def write_thumbnail(path, out, max_px: int, quality: int = 85) -> None:
    """Develop a RAW still at ``max_px`` and save it as a Display P3 tagged JPEG. For callers that keep their own thumbnail cache."""
    img = develop_raw(path, max_px, use_cache=False)
    img.save(out, "JPEG", quality=quality, icc_profile=img.info["icc_profile"])


def analysis_stats(arr16: np.ndarray) -> dict:
    """Numbers for reports: mean luminance, p1 and p99 luminance (0..1), clipped percentage."""
    x = arr16.astype(np.float32) / OUT_MAX
    y = x @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    return {"mean_luma": float(y.mean()), "p1": float(np.percentile(y, 1)), "p99": float(np.percentile(y, 99)),
            "range_used": float(np.percentile(y, 99) - np.percentile(y, 1)), "clipped_pct": clipped_pct(arr16),
            "min16": int(arr16.min()), "max16": int(arr16.max()), "platform": platform.mac_ver()[0]}
