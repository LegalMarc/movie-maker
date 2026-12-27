"""Interest-based clip trimming (plan D30).

`analyze_video` decodes a clip at low resolution and measures, five times a second:

  subject motion   frame difference after removing global (camera) translation, by phase
                   correlation, so a pan is not "action" but a wave or a steam burst is
  camera shake     high-frequency jitter of that global translation (a slow pan has none,
                   handheld walking has a lot)
  sharpness        variance of the Laplacian, judged relative to the clip's own best frames
  exposure         clipped and crushed pixel fractions, mean brightness
  faces, saliency  Apple Vision on every second sample (count, largest face, attention centre)
  audio interest   Apple SoundAnalysis labels (laughter, cheering, surf, water, wind positive;
                   speech mildly negative; handling noise negative) plus loudness rises

`best_windows` slides a window of the requested length over the clip and returns the best one
(or two, when both are strong and visually distinct). A window is preferred when it starts on a
calm frame, contains a "moment" (subject motion or audio peak), and avoids pocket and lens-cap
segments and the wobble of the camera starting and stopping.

Raw per-sample signals are cached under data/cache/highlights/. The composite interest curve is
computed from those signals at call time, so retuning the weights below never needs a re-analysis.

The module knows nothing about places or people: it only measures pixels and sound.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.core.config import CACHE_DIR

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Analysis constants
# ---------------------------------------------------------------------------

#: Bump to invalidate every cached analysis (change anything that alters raw signals).
ANALYSIS_VERSION = 3

#: Analysis frame width in pixels and sampling rate. Height follows the clip's aspect ratio.
ANALYSIS_W = 320
ANALYSIS_FPS = 5.0

#: Vision (faces, saliency) runs on every Nth sample.
VISION_STRIDE = 2

#: Moving-average length (samples) for removing intentional camera motion before measuring jitter.
SHAKE_SMOOTH = 5

HIGHLIGHT_CACHE_DIR = CACHE_DIR / "highlights"

# Rough HLG to SDR for analysis only (same approximation as dedupe._VIDEO_VF).
_HDR_TRANSFERS = ("arib-std-b67", "smpte2084")
_HDR_VF = "scale={w}:-2:in_color_matrix=bt2020:flags=bilinear,format=rgb24,eq=contrast=1.12:saturation=1.3:gamma=0.9,format=rgb24"
_SDR_VF = "scale={w}:-2:flags=bilinear,format=rgb24"

# ---------------------------------------------------------------------------
# Scoring weights
# ---------------------------------------------------------------------------

#: Reference scales. A signal at its reference counts as 1.0 (then clipped).
SUBJ_REF = 16.0          # subject residual (mean of mean-abs-diff and p90 block residual), 0..255 levels
SUBJ_FLOOR = 3.0         # residual below this is sensor noise, not motion
SHAKE_REF = 3.5          # jitter RMS in analysis pixels per sample
CAM_FAST = 0.55          # camera speed in frame widths per second above which a pan is too fast
SHARP_ABS_FLOOR = 25.0   # Laplacian variance under this is blur regardless of the clip
DARK_MEAN = 24.0         # mean luma (0..255) under this is a pocket or lens cap
FLAT_STD = 6.0           # luma standard deviation under this is a floor, sky, or covered lens
FACE_REF = 0.30          # sqrt of the largest face's area fraction that counts as a full face

#: Per-sample interest weights.
W_SUBJ = 0.80
W_AUDIO = 0.60
W_FACE = 0.50
W_SHARP = 0.40
W_STAB = 0.15
W_EXPO = 0.25
W_SHAKE = 1.10
W_FASTCAM = 0.50
W_SPEECH = 0.15          # speech is mildly negative (sign flips with speech_positive=True)
W_HANDLE = 0.60          # handling noise and microphone clipping
W_DEAD = 2.0             # pocket, lens-cap, floor, black frames
W_WOBBLE = 0.60          # first and last WOBBLE_SEC of the clip (camera start and stop)

WOBBLE_SEC = 0.5

#: Window-level terms.
W_MOMENT = 0.90          # strength of the best "moment" inside the window
W_CALM_START = 0.35      # window starts on a calm frame (no shake, no fast pan)
BURST_REF = 8.0          # residual rise above the clip's own 4 s running median that counts as a full burst
BURST_SUSTAINED = 0.4    # share of absolute subject motion that still counts as a moment (sustained action)
MOMENT_CENTRE = 0.55     # a moment is worth most when it sits at this fraction of the window
CALM_START_SEC = 0.6

#: Two-window selection.
MULTI_MIN_SCORE = 1.4    # both windows must score at least this
MULTI_MIN_REL = 0.80     # the second must reach this fraction of the first
MULTI_MIN_MOMENT = 0.50  # and each must contain a real moment, so a long boring take yields one
FEATURE_PX = 448         # width of the frames used for the distinctness feature prints
SEARCH_STEP = 0.1        # seconds between candidate window starts

# SoundAnalysis label weights (Apple SNClassifierIdentifierVersion1 vocabulary).
POSITIVE_AUDIO: Dict[str, float] = {
    "laughter": 1.0, "belly_laugh": 1.0, "giggling": 0.9, "chuckle_chortle": 0.8, "snicker": 0.7,
    "baby_laughter": 0.9, "cheering": 0.9, "applause": 0.7, "clapping": 0.5,
    "ocean": 0.8, "sea_waves": 0.9, "waterfall": 0.9, "water": 0.5, "liquid_splashing": 0.6,
    "boiling": 0.6, "underwater_bubbling": 0.5, "gurgling": 0.4, "stream_burbling": 0.5,
    "wind": 0.35, "wind_rustling_leaves": 0.3, "thunderstorm": 0.5, "fire_crackle": 0.4,
}
SPEECH_AUDIO = {"speech", "whispering", "chatter", "babble"}
#: Audio loudness rise (dB over the preceding second) that counts as a full event.
AUDIO_EVENT_DB = 9.0


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

@dataclass
class VideoInterest:
    """Raw per-sample signals for one clip. Sample i is at time i / fps."""
    path: str
    duration: float
    fps: float
    signals: Dict[str, np.ndarray] = field(default_factory=dict)
    has_audio: bool = False
    error: Optional[str] = None
    analysis_sec: float = 0.0

    @property
    def n(self) -> int:
        return len(next(iter(self.signals.values()))) if self.signals else 0

    @property
    def t(self) -> np.ndarray:
        return np.arange(self.n) / self.fps


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------

def _probe(path: str) -> dict:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,color_transfer,duration:stream_side_data=rotation:format=duration",
         "-of", "json", path], capture_output=True, text=True)
    d = json.loads(r.stdout or "{}")
    st = (d.get("streams") or [{}])[0]
    rot = 0
    for sd in st.get("side_data_list") or []:
        if "rotation" in sd:
            rot = int(round(float(sd["rotation"])))
    w, h = int(st.get("width", 0)), int(st.get("height", 0))
    if abs(rot) % 180 == 90:
        w, h = h, w
    dur = float(st.get("duration") or d.get("format", {}).get("duration") or 0.0)
    return {"w": w, "h": h, "hdr": st.get("color_transfer") in _HDR_TRANSFERS, "duration": dur}


def _decode_frames(path: str, info: dict, fps: float, width: int) -> np.ndarray:
    """(n, H, W, 3) uint8 frames at `fps`, `width` pixels wide, display-oriented."""
    vf = (_HDR_VF if info["hdr"] else _SDR_VF).format(w=width)
    base = ["ffmpeg", "-v", "error", "-nostdin"]
    cmd = base + ["-hwaccel", "videotoolbox", "-i", path, "-an", "-vf", f"fps={fps},{vf}",
                  "-f", "rawvideo", "-"]
    out = subprocess.run(cmd, capture_output=True).stdout
    if not out:  # no hardware decode for this stream
        out = subprocess.run(base + ["-i", path, "-an", "-vf", f"fps={fps},{vf}", "-f", "rawvideo", "-"],
                             capture_output=True).stdout
    if not out:
        raise RuntimeError("ffmpeg produced no frames")
    h0 = width * info["h"] / max(info["w"], 1)
    for h in sorted({int(round(h0 / 2) * 2), int(h0) // 2 * 2, int(h0) // 2 * 2 + 2}, key=lambda v: abs(v - h0)):
        if h > 0 and len(out) % (width * h * 3) == 0:
            return np.frombuffer(out, np.uint8).reshape(-1, h, width, 3)
    raise RuntimeError("cannot infer frame height from raw output")


# ---------------------------------------------------------------------------
# Per-frame measures
# ---------------------------------------------------------------------------

def _gray(rgb: np.ndarray) -> np.ndarray:
    return (rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114).astype(np.float32)


def _hann2(h: int, w: int) -> np.ndarray:
    return np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)


def phase_correlation(a: np.ndarray, b: np.ndarray, win: np.ndarray) -> Tuple[float, float, float]:
    """Translation (dy, dx) that maps `a` onto `b` (b(x) = a(x - d)) and the correlation peak
    height (0..1, a confidence). Sub-pixel by parabolic interpolation."""
    A = np.fft.rfft2(a * win)
    B = np.fft.rfft2(b * win)
    R = B * np.conj(A)
    R /= np.abs(R) + 1e-6
    r = np.fft.irfft2(R, s=a.shape)
    h, w = r.shape
    iy, ix = np.unravel_index(int(np.argmax(r)), r.shape)
    peak = float(r[iy, ix])

    def sub(arr_m, arr_0, arr_p):
        den = arr_m - 2 * arr_0 + arr_p
        return 0.0 if abs(den) < 1e-9 else 0.5 * (arr_m - arr_p) / den

    dy = iy + sub(r[(iy - 1) % h, ix], r[iy, ix], r[(iy + 1) % h, ix])
    dx = ix + sub(r[iy, (ix - 1) % w], r[iy, ix], r[iy, (ix + 1) % w])
    if dy > h / 2:
        dy -= h
    if dx > w / 2:
        dx -= w
    return float(dy), float(dx), peak


def _box3(x: np.ndarray) -> np.ndarray:
    from scipy.ndimage import uniform_filter
    return uniform_filter(x, size=3, mode="nearest")


def _subject_residual(a: np.ndarray, b: np.ndarray, dy: float, dx: float) -> Tuple[float, float, float]:
    """(coarse mean, coarse p90, fine mean) of the residual between `b` and `a` moved by the global
    translation. The signed difference is averaged over 8x8 blocks before taking the absolute
    value, so texture shimmer (foam, foliage, sensor noise) cancels and only coherent change in
    a region (a splash, a steam plume, a person stepping in) remains."""
    iy, ix = int(round(dy)), int(round(dx))
    h, w = a.shape
    my, mx = abs(iy) + 2, abs(ix) + 2
    if h - 2 * my < 24 or w - 2 * mx < 24:
        return 0.0, 0.0, 0.0
    # b(x) = a(x - d): compare b[y, x] with a[y - iy, x - ix] over the valid overlap
    bb = b[my:h - my, mx:w - mx]
    aa = a[my - iy:h - my - iy, mx - ix:w - mx - ix]
    d = _box3(bb) - _box3(aa)
    d = d - float(d.mean())
    bh, bw = d.shape[0] // 8, d.shape[1] // 8
    blocks = np.abs(d[:bh * 8, :bw * 8].reshape(bh, 8, bw, 8).mean(axis=(1, 3)))
    return float(blocks.mean()), float(np.percentile(blocks, 90)), float(np.abs(d).mean())


def _laplacian_var(g: np.ndarray) -> float:
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())


def _vision_frame(rgb: np.ndarray) -> Tuple[int, float, float, float, float]:
    """(faces, largest face area fraction, saliency cx, cy, size) from Apple Vision."""
    import objc
    import Vision
    from Foundation import NSData
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=85)
    data = NSData.dataWithBytes_length_(buf.getvalue(), len(buf.getvalue()))
    with objc.autorelease_pool():
        handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
        face = Vision.VNDetectFaceRectanglesRequest.alloc().init()
        sal = Vision.VNGenerateAttentionBasedSaliencyImageRequest.alloc().init()
        ok, _ = handler.performRequests_error_([face, sal], None)
        if not ok:
            return 0, 0.0, np.nan, np.nan, np.nan
        faces = face.results() or []
        area = max((f.boundingBox().size.width * f.boundingBox().size.height for f in faces), default=0.0)
        cx = cy = size = np.nan
        res = sal.results() or []
        objs = res[0].salientObjects() if res else None
        if objs:
            bb = objs[0].boundingBox()
            cx, cy = bb.origin.x + bb.size.width / 2, bb.origin.y + bb.size.height / 2
            size = float(np.sqrt(bb.size.width * bb.size.height))
        return len(faces), float(area), float(cx), float(cy), float(size)


# ---------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------

def _audio_signals(path: str, n: int, fps: float) -> Optional[Dict[str, np.ndarray]]:
    """Per-sample audio interest, or None when the clip has no usable audio track."""
    from src.audio import ambience
    from src.audio.loudness import SAMPLE_RATE
    audio = ambience.decode_audio(Path(path))
    if audio is None or audio.shape[0] < SAMPLE_RATE // 2:
        return None
    ts = np.arange(n) / fps

    # Loudness every 0.25 s (0.5 s window): level, clipping, rise over the previous second.
    hop = SAMPLE_RATE // 4
    win = SAMPLE_RATE // 2
    mono = audio.mean(axis=1)
    nwin = max(1, (len(mono) - win) // hop + 1)
    lvl = np.empty(nwin)
    clip = np.empty(nwin)
    for i in range(nwin):
        seg = mono[i * hop: i * hop + win]
        lvl[i] = 10 * np.log10(max(float(np.mean(seg * seg)), 1e-12))
        clip[i] = float(np.mean(np.abs(audio[i * hop: i * hop + win]) >= 0.99))
    tc = (np.arange(nwin) * hop + win / 2) / SAMPLE_RATE
    prev = np.array([lvl[max(0, i - 5): max(1, i - 1)].mean() if i > 1 else lvl[0] for i in range(nwin)])
    rise = np.clip(lvl - prev, 0, None)
    quiet = lvl < -58.0
    rise[quiet] = 0.0
    audio_event_loud = np.clip(rise / AUDIO_EVENT_DB, 0, 1)

    pos = np.zeros(n)
    pos_peak = np.zeros(n)
    speech = np.zeros(n)
    handle = np.zeros(n)
    try:
        rows = ambience.classify_file_cached(Path(path), HIGHLIGHT_CACHE_DIR / "sound")
    except Exception as e:  # SoundAnalysis can refuse odd tracks; loudness still works
        logger.debug("highlights: SoundAnalysis failed for %s: %s", path, e)
        rows = []
    if rows:
        t0 = np.array([r[0] for r in rows]) + 0.5
        pw = np.array([max([c * POSITIVE_AUDIO[k] for k, c in r[1].items() if k in POSITIVE_AUDIO] or [0.0])
                       for r in rows])
        sp = np.array([max([c for k, c in r[1].items() if k in SPEECH_AUDIO] or [0.0]) for r in rows])
        hd = np.array([max([c for k, c in r[1].items() if k in ambience.HANDLING_LABELS] or [0.0])
                       for r in rows])
        pos = np.interp(ts, t0, pw)
        speech = np.interp(ts, t0, sp)
        handle = np.interp(ts, t0, hd)
    clip_i = np.interp(ts, tc, np.clip(clip / 0.01, 0, 1))
    return {
        "audio_pos": np.clip(pos, 0, 1),
        "audio_speech": np.clip(speech, 0, 1),
        "audio_handle": np.clip(np.maximum(handle, clip_i), 0, 1),
        "audio_event": np.clip(np.maximum(np.interp(ts, tc, audio_event_loud), pos), 0, 1),
        "audio_db": np.interp(ts, tc, lvl),
    }


# ---------------------------------------------------------------------------
# Analysis and cache
# ---------------------------------------------------------------------------

def _cache_path(path: str) -> Path:
    p = Path(path)
    try:
        st = p.stat()
        sig = f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}"
    except OSError:
        sig = f"{p}|missing"
    key = hashlib.sha1(f"v{ANALYSIS_VERSION}|{ANALYSIS_W}|{ANALYSIS_FPS}|{VISION_STRIDE}|{sig}".encode()).hexdigest()[:20]
    return HIGHLIGHT_CACHE_DIR / f"{key}.npz"


def _store(vi: VideoInterest, f: Path) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp.npz")
    meta = json.dumps({"path": vi.path, "duration": vi.duration, "fps": vi.fps, "has_audio": vi.has_audio,
                       "analysis_sec": vi.analysis_sec})
    np.savez_compressed(tmp, __meta__=np.frombuffer(meta.encode(), np.uint8), **vi.signals)
    os.replace(tmp, f)


def _load(f: Path) -> Optional[VideoInterest]:
    try:
        with np.load(f) as z:
            meta = json.loads(bytes(z["__meta__"]).decode())
            sig = {k: z[k] for k in z.files if k != "__meta__"}
        return VideoInterest(path=meta["path"], duration=meta["duration"], fps=meta["fps"], signals=sig,
                             has_audio=meta["has_audio"], analysis_sec=meta.get("analysis_sec", 0.0))
    except Exception:
        return None


_mem: Dict[str, VideoInterest] = {}
_mem_lock = threading.Lock()


def _hold_fill(x: np.ndarray, fill: float) -> np.ndarray:
    """Replace NaN by the nearest earlier valid value (or `fill` before the first)."""
    out = x.copy()
    last = fill
    for i in range(out.size):
        if np.isnan(out[i]):
            out[i] = last
        else:
            last = out[i]
    return out


def _analyze_uncached(path: str) -> VideoInterest:
    t_start = time.time()
    info = _probe(path)
    frames = _decode_frames(path, info, ANALYSIS_FPS, ANALYSIS_W)
    n, h, w, _ = frames.shape
    fps = ANALYSIS_FPS
    win = _hann2(h, w)

    gray = [_gray(f) for f in frames]
    cam_dy = np.zeros(n)
    cam_dx = np.zeros(n)
    cam_conf = np.zeros(n)
    subj_mean = np.zeros(n)
    subj_p90 = np.zeros(n)
    subj_fine = np.zeros(n)
    sharp = np.zeros(n)
    clip_f = np.zeros(n)
    crush_f = np.zeros(n)
    luma = np.zeros(n)
    luma_std = np.zeros(n)
    for i in range(n):
        g = gray[i]
        sharp[i] = _laplacian_var(g)
        clip_f[i] = float((g >= 250).mean())
        crush_f[i] = float((g <= 5).mean())
        luma[i] = float(g.mean())
        luma_std[i] = float(g.std())
        if i == 0:
            continue
        dy, dx, peak = phase_correlation(gray[i - 1], g, win)
        # A weak peak means the dominant motion is not a translation (subject fills the frame,
        # zoom, scene change); keep the estimate but do not trust it for shake.
        cam_dy[i], cam_dx[i], cam_conf[i] = dy, dx, peak
        subj_mean[i], subj_p90[i], subj_fine[i] = _subject_residual(gray[i - 1], g, dy, dx)
    if n > 1:  # sample 0 mirrors sample 1 so curves have no artificial edge
        for arr in (cam_dy, cam_dx, cam_conf, subj_mean, subj_p90, subj_fine):
            arr[0] = arr[1]

    # Camera speed in frame widths per second and shake (jitter of the translation about its
    # moving average, RMS over the smoothing length).
    from scipy.ndimage import uniform_filter1d
    cam_speed = np.hypot(cam_dx, cam_dy) / w * fps
    jit = np.hypot(cam_dx - uniform_filter1d(cam_dx, SHAKE_SMOOTH, mode="nearest"),
                   cam_dy - uniform_filter1d(cam_dy, SHAKE_SMOOTH, mode="nearest"))
    shake = np.sqrt(np.maximum(uniform_filter1d(jit ** 2, SHAKE_SMOOTH, mode="nearest"), 0.0))

    # Vision on a subsample, held between samples.
    faces = np.full(n, np.nan)
    face_area = np.full(n, np.nan)
    sal_cx = np.full(n, np.nan)
    sal_cy = np.full(n, np.nan)
    sal_size = np.full(n, np.nan)
    try:
        for i in range(0, n, VISION_STRIDE):
            faces[i], face_area[i], sal_cx[i], sal_cy[i], sal_size[i] = _vision_frame(frames[i])
    except Exception as e:  # Vision missing or failing: the other signals still work
        logger.debug("highlights: Vision failed for %s: %s", path, e)
    faces = _hold_fill(faces, 0.0)
    face_area = _hold_fill(face_area, 0.0)
    sal_cx = _hold_fill(sal_cx, 0.5)
    sal_cy = _hold_fill(sal_cy, 0.5)
    sal_size = _hold_fill(sal_size, 0.5)

    signals: Dict[str, np.ndarray] = {
        "cam_dx": cam_dx, "cam_dy": cam_dy, "cam_conf": cam_conf, "cam_speed": cam_speed, "shake": shake,
        "subj_mean": subj_mean, "subj_p90": subj_p90, "subj_fine": subj_fine, "sharp": sharp,
        "clip_frac": clip_f, "crush_frac": crush_f, "luma": luma, "luma_std": luma_std,
        "faces": faces, "face_area": face_area, "sal_cx": sal_cx, "sal_cy": sal_cy, "sal_size": sal_size,
    }
    audio = _audio_signals(path, n, fps)
    if audio is not None:
        signals.update(audio)
    else:
        for k in ("audio_pos", "audio_speech", "audio_handle", "audio_event"):
            signals[k] = np.zeros(n)
        signals["audio_db"] = np.full(n, -120.0)
    dur = info["duration"] or n / fps
    return VideoInterest(path=path, duration=float(dur), fps=fps, signals=signals,
                         has_audio=audio is not None, analysis_sec=time.time() - t_start)


def is_cached(path: str) -> bool:
    """True when ``analyze_video(path)`` would be served from the cache. Never computes."""
    return _cache_path(str(path)).exists()


def analyze_video(path: str, use_cache: bool = True) -> VideoInterest:
    """Measure one clip (cached on path, size, mtime and ANALYSIS_VERSION).

    Never raises: on failure the result has `error` set and no signals, and `best_windows`
    falls back to a wobble-trimmed central window."""
    path = str(path)
    f = _cache_path(path)
    with _mem_lock:
        if use_cache and str(f) in _mem:
            return _mem[str(f)]
    vi = _load(f) if use_cache and f.exists() else None
    if vi is None:
        try:
            import objc
            with objc.autorelease_pool():
                vi = _analyze_uncached(path)
            if use_cache:
                _store(vi, f)
        except Exception as e:
            logger.warning("highlights: cannot analyze %s: %s", path, e)
            vi = VideoInterest(path=path, duration=0.0, fps=ANALYSIS_FPS, error=str(e))
    with _mem_lock:
        _mem[str(f)] = vi
    return vi


def analyze_all(paths: Sequence[str], workers: int = 6,
                progress: Optional[Callable[[int, int], None]] = None) -> Dict[str, VideoInterest]:
    """Analyze many clips with a thread pool (ffmpeg, FFT and Vision release the GIL)."""
    paths = [str(p) for p in paths]
    done = [0]

    def one(p: str) -> VideoInterest:
        vi = analyze_video(p)
        done[0] += 1
        if progress:
            progress(done[0], len(paths))
        return vi

    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(one, paths))
    return dict(zip(paths, res))


# ---------------------------------------------------------------------------
# Interest curve
# ---------------------------------------------------------------------------

@dataclass
class InterestCurve:
    t: np.ndarray
    interest: np.ndarray     # per-sample composite
    moment: np.ndarray       # 0..1, how much each sample looks like "the moment"
    calm: np.ndarray         # 0..1, 1 = no shake and no fast pan
    dead: np.ndarray         # bool, pocket / lens cap / floor / black
    wobble: np.ndarray       # bool, first and last WOBBLE_SEC
    parts: Dict[str, np.ndarray] = field(default_factory=dict)


def interest_curve(vi: VideoInterest, speech_positive: bool = False) -> InterestCurve:
    """Combine the raw signals into the composite curve using the module weights."""
    s = vi.signals
    n = vi.n
    t = vi.t
    from scipy.ndimage import uniform_filter1d, maximum_filter1d

    subj = 0.5 * s["subj_mean"] + 0.5 * s["subj_p90"]
    subj_n = np.clip((subj - SUBJ_FLOOR) / (SUBJ_REF - SUBJ_FLOOR), 0, 1)
    shake_n = np.clip(s["shake"] / SHAKE_REF, 0, 1.5)
    fast_n = np.clip((s["cam_speed"] - CAM_FAST) / CAM_FAST, 0, 1)
    sharp_ref = max(float(np.percentile(s["sharp"], 90)), SHARP_ABS_FLOOR * 2)
    sharp_n = np.clip(s["sharp"] / sharp_ref, 0, 1) * (s["sharp"] > SHARP_ABS_FLOOR)
    expo_bad = np.clip((s["clip_frac"] + s["crush_frac"]) / 0.30, 0, 1)
    face_n = np.where(s["faces"] > 0, np.clip(np.sqrt(np.maximum(s["face_area"], 0)) / FACE_REF, 0.35, 1.0), 0.0)
    # Saliency stability: how little the attention centre moved between Vision samples.
    jump = np.hypot(np.diff(s["sal_cx"], prepend=s["sal_cx"][:1]), np.diff(s["sal_cy"], prepend=s["sal_cy"][:1]))
    stab = 1.0 - np.clip(uniform_filter1d(jump, 3, mode="nearest") / 0.25, 0, 1)

    dead = ((s["luma"] < DARK_MEAN) | (s["luma_std"] < FLAT_STD)
            | ((s["sharp"] < SHARP_ABS_FLOOR) & (shake_n > 0.6)))
    wob = np.zeros(n, bool)
    if vi.duration > 2.0 * WOBBLE_SEC + 1.0:
        wob = (t < WOBBLE_SEC) | (t > vi.duration - WOBBLE_SEC - 1.0 / vi.fps)

    speech_term = (W_SPEECH if speech_positive else -W_SPEECH) * s["audio_speech"]
    parts = {
        "subj": W_SUBJ * subj_n,
        "audio": W_AUDIO * s["audio_pos"],
        "face": W_FACE * face_n,
        "sharp": W_SHARP * sharp_n,
        "stab": W_STAB * stab,
        "expo": W_EXPO * (1 - expo_bad),
        "shake": -W_SHAKE * shake_n,
        "fastcam": -W_FASTCAM * fast_n,
        "speech": speech_term,
        "handle": -W_HANDLE * s["audio_handle"],
        "dead": -W_DEAD * dead.astype(float),
        "wobble": -W_WOBBLE * wob.astype(float),
    }
    interest = sum(parts.values())

    # Moment: subject motion that is not caused by shake, or an audio event, on a live frame.
    # A burst is subject motion well above the clip's own running median (a wave breaking, steam
    # venting), so a scene that is busy throughout (grass, leaves) does not read as one long moment.
    from scipy.ndimage import median_filter
    subj_sm = uniform_filter1d(subj, 3, mode="nearest")
    base = median_filter(subj_sm, size=max(3, int(4.0 * vi.fps)) | 1, mode="nearest")
    burst = np.clip((subj_sm - base) / BURST_REF, 0, 1)
    subj_moment = np.maximum(burst, BURST_SUSTAINED * subj_n)
    moment = np.maximum(subj_moment * np.clip(1.2 - shake_n, 0, 1), s["audio_event"])
    moment = moment * (~dead) * (~wob)
    calm = 1.0 - np.clip(np.maximum(shake_n, fast_n), 0, 1)
    return InterestCurve(t=t, interest=interest, moment=moment, calm=calm, dead=dead, wobble=wob, parts=parts)


# ---------------------------------------------------------------------------
# Window selection
# ---------------------------------------------------------------------------

def _fallback_window(duration: float, target: float) -> Tuple[float, float, float]:
    """Wobble-trimmed central window used when no signals exist."""
    if duration <= target:
        return 0.0, round(duration, 2), 0.0
    lo = WOBBLE_SEC if duration > target + 2 * WOBBLE_SEC else 0.0
    hi = duration - (WOBBLE_SEC if duration > target + 2 * WOBBLE_SEC else 0.0)
    a = lo + (hi - lo - target) / 2.0
    return round(a, 2), round(a + target, 2), 0.0


def _score_windows(curve: InterestCurve, duration: float, target: float) -> Tuple[np.ndarray, np.ndarray]:
    """(starts, scores) over all candidate window starts on a SEARCH_STEP grid."""
    tg = np.arange(0.0, max(duration, curve.t[-1]) + 1e-9, SEARCH_STEP)
    ig = np.interp(tg, curve.t, curve.interest)
    mg = np.interp(tg, curve.t, curve.moment)
    cg = np.interp(tg, curve.t, curve.calm)
    L = int(round(target / SEARCH_STEP))
    last_start = int(round((duration - target) / SEARCH_STEP))
    starts_i = np.arange(0, max(last_start, 0) + 1)
    cs = np.concatenate([[0.0], np.cumsum(ig)])
    calm_n = max(1, int(round(CALM_START_SEC / SEARCH_STEP)))
    scores = np.empty(starts_i.size)
    for k, i in enumerate(starts_i):
        j = min(i + L, ig.size)
        mean = (cs[j] - cs[i]) / max(j - i, 1)
        seg_m = mg[i:j]
        if seg_m.size:
            pos = (np.arange(seg_m.size) / max(seg_m.size - 1, 1))
            centred = 1.0 - 0.5 * np.abs(pos - MOMENT_CENTRE) / max(MOMENT_CENTRE, 1 - MOMENT_CENTRE)
            moment = float((seg_m * centred).max())
        else:
            moment = 0.0
        calm = float(cg[i:i + calm_n].min()) if i < cg.size else 1.0
        scores[k] = mean + W_MOMENT * moment + W_CALM_START * calm
    return starts_i * SEARCH_STEP, scores


_distinct_cache: Dict[Tuple[str, float, float], bool] = {}
_distinct_lock = threading.Lock()


def _frame_vector(path: str, t: float) -> Optional[np.ndarray]:
    """Vision feature print of the frame at time `t`. The frame filter and the vector format are
    dedupe's (same thresholds apply); only the feature print request runs, at a smaller size."""
    import tempfile
    import objc
    import Vision
    from Foundation import NSURL
    from src.curate import dedupe
    vf = dedupe._VIDEO_VF.format(px=FEATURE_PX).replace("fps=3,", "")
    with tempfile.TemporaryDirectory(prefix="hl_") as td:
        jpg = Path(td) / "f.jpg"
        r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-hwaccel", "videotoolbox", "-ss", f"{t:.3f}",
                            "-i", path, "-an", "-frames:v", "1", "-vf", vf, "-q:v", "3", str(jpg)],
                           capture_output=True)
        if r.returncode != 0 or not jpg.exists():
            return None
        with objc.autorelease_pool():
            handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(NSURL.fileURLWithPath_(str(jpg)), None)
            fp = Vision.VNGenerateImageFeaturePrintRequest.alloc().init()
            ok, _ = handler.performRequests_error_([fp], None)
            obs = fp.results() if ok else None
            if not obs:
                return None
            return np.frombuffer(bytes(obs[0].data()), dtype=np.float32).copy()


def windows_distinct(path: str, a: Tuple[float, float], b: Tuple[float, float]) -> bool:
    """True when the mid frames of two windows are different shots per dedupe's feature-print
    threshold (`dedupe.DUP_DISTANCE`). Unknown (analysis failure) counts as distinct."""
    from src.curate import dedupe
    ta, tb = (a[0] + a[1]) / 2.0, (b[0] + b[1]) / 2.0
    key = (path, round(ta, 2), round(tb, 2))
    with _distinct_lock:
        if key in _distinct_cache:
            return _distinct_cache[key]
    try:
        va, vb = _frame_vector(path, ta), _frame_vector(path, tb)
        ok = True if va is None or vb is None else float(np.linalg.norm(va - vb)) > dedupe.DUP_DISTANCE
    except Exception as e:
        logger.debug("highlights: distinctness check failed: %s", e)
        ok = True
    with _distinct_lock:
        _distinct_cache[key] = ok
    return ok


def best_windows(interest: VideoInterest, target_sec: float, max_windows: int = 2,
                 min_gap_sec: float = 1.0, speech_positive: bool = False,
                 check_distinct: bool = True) -> List[Tuple[float, float, float]]:
    """Best `(in_sec, out_sec, score)` windows of `target_sec` seconds, best first.

    A second window is returned only when it does not overlap the first (min_gap_sec apart),
    both score at least MULTI_MIN_SCORE, the second reaches MULTI_MIN_REL of the first, both
    contain a real moment, and their mid frames are distinct shots (dedupe feature print, skipped
    when `check_distinct` is False). Always returns at least one window."""
    dur = interest.duration
    if dur <= 0:
        return [(0.0, round(max(target_sec, 0.0), 2), 0.0)]
    if interest.error or not interest.signals or interest.n < 3:
        return [_fallback_window(dur, target_sec)]
    if dur <= target_sec + 0.05:
        curve = interest_curve(interest, speech_positive)
        _, sc = _score_windows(curve, max(dur, target_sec), min(target_sec, dur))
        return [(0.0, round(dur, 2), float(sc[0]) if sc.size else 0.0)]

    curve = interest_curve(interest, speech_positive)
    starts, scores = _score_windows(curve, dur, target_sec)
    if starts.size == 0:
        return [_fallback_window(dur, target_sec)]
    # Window starts inside the camera-start wobble are scored down already; also keep the whole
    # window inside the clip.
    taken: List[Tuple[float, float, float]] = []
    avail = np.ones(starts.size, bool)
    for _ in range(max(1, max_windows)):
        if not avail.any():
            break
        k = int(np.argmax(np.where(avail, scores, -np.inf)))
        w = (float(starts[k]), float(starts[k]) + target_sec, float(scores[k]))
        if taken:
            first = taken[0]
            moment = float(curve.moment[(curve.t >= w[0]) & (curve.t <= w[1])].max(initial=0.0))
            if (w[2] < MULTI_MIN_SCORE or w[2] < MULTI_MIN_REL * first[2] or moment < MULTI_MIN_MOMENT):
                break
            if check_distinct and not windows_distinct(interest.path, (first[0], first[1]), (w[0], w[1])):
                avail &= np.abs(starts - starts[k]) > target_sec / 2
                continue
        elif len(taken) == 0:
            pass
        taken.append(w)
        # exclude starts whose windows would overlap this one or sit within the gap
        avail &= (starts + target_sec + min_gap_sec <= w[0]) | (starts >= w[1] + min_gap_sec)
    if len(taken) > 1:
        # the first window must itself qualify as a "moment" window for two to be returned
        m1 = float(curve.moment[(curve.t >= taken[0][0]) & (curve.t <= taken[0][1])].max(initial=0.0))
        if m1 < MULTI_MIN_MOMENT:
            taken = taken[:1]
    return [(round(a, 2), round(b, 2), round(s, 3)) for a, b, s in taken]
