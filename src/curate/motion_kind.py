"""Slow-motion and time-lapse detection (V7), generic and metadata first.

*Slow motion* is a high frame rate capture: the stream's frame rate is 100 fps or more (iPhone 120 and 240 fps
modes). The file holds real time at that rate, so it only looks slow when played back retimed. The renderer
therefore needs a ``TimelineClip.speed`` below 1 (``slow_factor``), not just a clip: played at its own speed
a 120 fps clip shows ordinary real-time motion, which is why such clips never looked like slow motion.

*Time lapse* is a clip that compresses a long event into seconds. The capture leaves little metadata (no sound,
often no camera tags), so the decision combines weak metadata with a measured signature: in real-time video
neighbouring frames differ far less than frames half a second apart, in a time lapse they differ almost as much
(``temporal_ratio``). Handheld walking also raises the ratio, so the camera must be nearly still (small absolute
frame-to-frame change, ``TIMELAPSE_MAX_STEP``). Quiet clips need a lower ratio than clips with sound.

All of it is cached under ``data/cache/motion_kind``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from src.core.config import CACHE_DIR
from src.core.models import MediaAsset, MediaType

logger = logging.getLogger(__name__)

CACHE_VERSION = 2   # 2: the iPhone time-lapse container signature decides before the frame measure
_DIR = Path(CACHE_DIR) / "motion_kind"

HFR_MIN_FPS = 100.0          # at or above this a clip is a slow-motion capture
TIMELAPSE_RATIO = 0.55       # neighbour-frame to half-second-apart difference ratio of a time lapse
TIMELAPSE_RATIO_SILENT = 0.45  # a lower bar when the clip also has no audio track
TIMELAPSE_MAX_STEP = 10.0    # median neighbouring-frame difference (0..255 levels): above this the camera moves, it is not a time lapse
LAG_FRAMES = 15


@dataclass
class MotionKind:
    asset_id: str
    kind: str = "normal"          # "normal" | "slow_motion" | "time_lapse"
    capture_fps: float = 30.0
    has_audio: bool = True
    ratio: Optional[float] = None  # temporal ratio, when measured
    step: Optional[float] = None   # median neighbouring-frame difference, when measured
    reasons: List[str] = field(default_factory=list)


def _fps(s: str) -> float:
    try:
        a, _, b = s.partition("/")
        return float(a) / float(b) if b else float(a)
    except Exception:
        return 0.0


def probe_meta(path: str) -> dict:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "stream=codec_type,r_frame_rate,avg_frame_rate,nb_frames,width,height:format=duration:format_tags",
                        "-of", "json", path], capture_output=True, text=True)
    d = json.loads(r.stdout or "{}")
    vs = [s for s in d.get("streams", []) if s.get("codec_type") == "video"]
    v = vs[0] if vs else {}
    tags = {k.lower(): str(val) for k, val in ((d.get("format") or {}).get("tags") or {}).items()}
    return {
        "fps": _fps(v.get("r_frame_rate", "0/1")), "avg_fps": _fps(v.get("avg_frame_rate", "0/1")),
        "has_audio": any(s.get("codec_type") == "audio" for s in d.get("streams", [])),
        "duration": float(d.get("format", {}).get("duration") or 0.0),
        "width": v.get("width"), "height": v.get("height"),
        "streams": len(d.get("streams", [])),
        "apple": tags.get("com.apple.quicktime.make", "").lower() == "apple",
        "playback_intent": "com.apple.quicktime.full-frame-rate-playback-intent" in tags,
    }


def apple_time_lapse(meta: dict) -> bool:
    """The container signature of the iPhone Camera app's time-lapse and hyperlapse: the QuickTime ``make`` tag says Apple,
    there is no audio, the file holds the video stream and nothing else (a normal iPhone clip also carries timed metadata
    tracks) and it lacks the ``full-frame-rate-playback-intent`` tag every normal iPhone clip has. A walking hyperlapse
    fails the frame measure below (the camera moves), so this decides first. A time-lapse from another camera, or one
    edited and re-exported, is not recognised by it."""
    return bool(meta.get("apple")) and not meta.get("has_audio", True) and meta.get("streams") == 1 and not meta.get("playback_intent")


def temporal_ratio(path: str, seconds: float = 12.0) -> Optional[Tuple[float, float]]:
    """(ratio, step): median difference between consecutive frames over the median difference of frames ``LAG_FRAMES``
    apart at 30 fps, and the median consecutive-frame difference itself."""
    try:
        p = subprocess.run(["ffmpeg", "-v", "error", "-hwaccel", "videotoolbox", "-t", f"{seconds}", "-i", path, "-an",
                            "-vf", "scale=96:54:flags=area,format=gray", "-r", "30", "-f", "rawvideo", "-"],
                           capture_output=True, timeout=180)
        a = np.frombuffer(p.stdout, dtype=np.uint8)
        a = a[: (len(a) // (96 * 54)) * 96 * 54].reshape(-1, 54, 96).astype(np.float32)
    except Exception as e:
        logger.warning("temporal ratio failed for %s: %s", path, e)
        return None
    if len(a) < 2 * LAG_FRAMES:
        return None
    d1 = np.abs(a[1:] - a[:-1]).mean((1, 2))
    dk = np.abs(a[LAG_FRAMES:] - a[:-LAG_FRAMES]).mean((1, 2))
    return float(np.median(d1) / max(float(np.median(dk)), 1e-3)), float(np.median(d1))


def classify(asset_id: str, meta: dict, ratio: Optional[float], step: Optional[float] = None) -> MotionKind:
    """Pure decision from probe metadata and the measured ratio."""
    mk = MotionKind(asset_id, capture_fps=meta.get("fps") or 30.0, has_audio=bool(meta.get("has_audio", True)), ratio=ratio, step=step)
    fps = max(meta.get("fps", 0.0), meta.get("avg_fps", 0.0))
    if fps >= HFR_MIN_FPS:
        mk.kind = "slow_motion"
        mk.reasons.append(f"captured at {fps:.0f} fps: real time until it is retimed")
        return mk
    if apple_time_lapse(meta):
        mk.kind = "time_lapse"
        mk.reasons.append("iPhone time-lapse (container signature)")
        return mk
    if ratio is not None:
        bar = TIMELAPSE_RATIO_SILENT if not mk.has_audio else TIMELAPSE_RATIO
        if ratio >= bar and (step is None or step <= TIMELAPSE_MAX_STEP):
            mk.kind = "time_lapse"
            mk.reasons.append(f"neighbouring frames differ like frames half a second apart (ratio {ratio:.2f})"
                              + ("" if mk.has_audio else ", no audio track"))
    return mk


def _key(path: str) -> str:
    p = Path(path)
    try:
        st = p.stat()
        sig = f"{p}|{st.st_size}|{st.st_mtime_ns}"
    except OSError:
        sig = f"{p}|missing"
    return hashlib.sha1(f"v{CACHE_VERSION}|{sig}".encode()).hexdigest()[:20]


def kind_of(asset: MediaAsset, measure: bool = True) -> MotionKind:
    """Motion kind of a video asset (cached). Photos are always normal."""
    if asset.media_type != MediaType.VIDEO:
        return MotionKind(asset.id)
    _DIR.mkdir(parents=True, exist_ok=True)
    f = _DIR / f"{_key(asset.file_path)}.json"
    if f.exists():
        try:
            return MotionKind(**json.loads(f.read_text()))
        except Exception:
            pass
    meta = probe_meta(asset.file_path)
    ratio = step = None
    if measure and meta["fps"] < HFR_MIN_FPS and meta["duration"] <= 60.0 and not apple_time_lapse(meta):
        res = temporal_ratio(asset.file_path)
        ratio, step = res if res else (None, None)
    mk = classify(asset.id, meta, ratio, step)
    f.write_text(json.dumps(asdict(mk)))
    return mk
