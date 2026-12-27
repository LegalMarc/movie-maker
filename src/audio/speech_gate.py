"""Cheap speech gate: which videos, and which stretches of them, are worth sending to Whisper.

Transcribing every video with the large model costs minutes per clip and most clips hold wind, surf, music or room
tone. This module finds the speech first, with a detector that costs a fraction of a second per clip, and hands
Whisper only the windows that have speech.

Detector, in order of preference:

1. Apple SoundAnalysis (the same classifier ``audio.ambience`` and ``curate.highlights`` use). A one second window is
   speech when its strongest speech label (``curate.highlights.SPEECH_AUDIO``) is at least ``SPEECH_CONF``. The raw
   classifier rows are cached in ``data/cache/highlights/sound``, shared with the highlights analysis, so the work is
   done once for both.
2. An energy plus spectral voice activity detector (``vad_rows``), used when SoundAnalysis is not available or
   refuses the file. Frames count as speech when they are clearly above the clip's noise floor, hold most of their
   energy in the speech band and are not flat like noise.

The verdict per file is cached in ``data/cache/speechgate`` (keyed by path, size, mtime, the gate parameters), so it is
never recomputed::

    verdict = gate(path)
    verdict.speech        # worth transcribing
    verdict.windows       # [[start, end], ...] seconds in the source file, padded and merged
    verdict.whole_file    # the windows cover most of the clip, so transcribe the whole file

The thresholds mirror the planner's own dialogue gate (a clip with at least 15 % speech), loosened so the gate never
skips a clip the planner would have transcribed.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from src.core import config

logger = logging.getLogger(__name__)

GATE_VERSION = 1
SPEECH_CONF = 0.30         # a one second window is speech when its strongest speech label is at least this
ROW_SEC = 1.0              # SoundAnalysis window length (audio.ambience.classify_file)
MERGE_GAP_SEC = 1.0        # speech windows closer than this are one stretch
PAD_SEC = 0.5              # padding around each stretch so a sentence is not cut at its first or last word
MIN_SPEECH_SEC = 1.5       # a clip needs at least this much speech ...
MIN_SPEECH_FRACTION = 0.15  # ... or this fraction of its length (the planner's own rule)
WHOLE_FILE_FRACTION = 0.8  # padded windows covering this much of the clip become one whole-file window
VAD_RATE = 16000
VAD_MARGIN_DB = 3.0        # frame level over the clip's noise floor
VAD_BAND_RATIO = 0.4       # share of the frame's energy inside 300 to 3400 Hz
VAD_MAX_FLATNESS = 0.35    # spectral flatness in that band (1 is white noise)

Rows = List[Tuple[float, Dict[str, float]]]


@dataclass
class GateVerdict:
    path: str
    duration: float = 0.0
    has_audio: bool = False
    speech: bool = False
    speech_sec: float = 0.0
    windows: List[List[float]] = field(default_factory=list)
    whole_file: bool = False
    method: str = "none"            # soundanalysis, vad, none (no audio) or error
    error: Optional[str] = None

    @property
    def window_sec(self) -> float:
        return float(sum(e - s for s, e in self.windows))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "GateVerdict":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# --------------------------------------------------------------------------- pure window logic

def speech_intervals(rows: Rows, labels: Optional[Sequence[str]] = None, conf: float = SPEECH_CONF,
                     row_sec: float = ROW_SEC) -> List[Tuple[float, float]]:
    """[start, end] of every classifier window whose strongest speech label reaches ``conf``."""
    if labels is None:
        from src.curate.highlights import SPEECH_AUDIO
        labels = SPEECH_AUDIO
    out = []
    for t0, lab in rows:
        c = max((v for k, v in lab.items() if k in labels), default=0.0)
        if c >= conf:
            out.append((float(t0), float(t0) + row_sec))
    return out


def merge_intervals(iv: Sequence[Tuple[float, float]], gap: float = 0.0) -> List[List[float]]:
    """Sort and merge intervals that overlap or lie within ``gap`` seconds of each other."""
    out: List[List[float]] = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def plan_windows(intervals: Sequence[Tuple[float, float]], duration: float) -> Tuple[bool, float, List[List[float]], bool]:
    """(speech, speech_sec, windows, whole_file) from speech intervals and the clip length."""
    if duration <= 0:
        return False, 0.0, [], False
    clipped = [(max(0.0, s), min(duration, e)) for s, e in intervals if min(duration, e) > max(0.0, s)]
    stretches = merge_intervals(clipped, MERGE_GAP_SEC)
    speech_sec = float(sum(e - s for s, e in merge_intervals(clipped)))
    if speech_sec < MIN_SPEECH_SEC and speech_sec / duration < MIN_SPEECH_FRACTION:
        return False, speech_sec, [], False
    padded = merge_intervals([(max(0.0, s - PAD_SEC), min(duration, e + PAD_SEC)) for s, e in stretches])
    windows = [[round(s, 2), round(e, 2)] for s, e in padded]
    if sum(e - s for s, e in windows) >= WHOLE_FILE_FRACTION * duration:
        return True, speech_sec, [[0.0, round(duration, 2)]], True
    return True, speech_sec, windows, False


# --------------------------------------------------------------------------- energy plus spectral VAD

def vad_rows(audio: np.ndarray, rate: int = VAD_RATE) -> Rows:
    """Classifier-shaped rows ``(t0, {"speech": fraction})`` from a mono float signal, with 1 s windows and 0.5 s hop.

    A 32 ms frame is speech-like when its level is over the clip's noise floor (10th percentile of the frame levels) by
    ``VAD_MARGIN_DB``, enough of its energy is in 300 to 3400 Hz and its spectrum in that band is not flat (noise is
    flat, voiced speech has harmonics). Phone clips of distant talk overlap with wind in all three features, so the
    thresholds lean toward recall (Whisper filters the false alarms); on 20 real clips this agreed with SoundAnalysis
    on 17, missing one and adding two."""
    n = 512
    hop = 256
    if audio.size < n * 4:
        return []
    frames = np.lib.stride_tricks.sliding_window_view(audio.astype(np.float32), n)[::hop] * np.hanning(n).astype(np.float32)
    spec = np.abs(np.fft.rfft(frames, axis=1)) ** 2 + 1e-12
    freqs = np.fft.rfftfreq(n, 1.0 / rate)
    band = (freqs >= 300) & (freqs <= 3400)
    total = spec.sum(axis=1)
    level = 10 * np.log10(total / n)
    floor = float(np.percentile(level, 10))
    ratio = spec[:, band].sum(axis=1) / total
    b = spec[:, band]
    flat = np.exp(np.log(b).mean(axis=1)) / b.mean(axis=1)
    voiced = (level > floor + VAD_MARGIN_DB) & (level > -60.0) & (ratio >= VAD_BAND_RATIO) & (flat < VAD_MAX_FLATNESS)
    fps = rate / hop
    per_row = int(round(ROW_SEC * fps))
    step = int(round(0.5 * fps))
    rows: Rows = []
    for i in range(0, max(1, len(voiced) - per_row + 1), step):
        seg = voiced[i:i + per_row]
        rows.append((i / fps, {"speech": float(seg.mean())}))
    return rows


# --------------------------------------------------------------------------- probing and detection

def _probe(path: Path) -> Tuple[bool, float]:
    """(has an audio stream, duration in seconds) in one ffprobe call."""
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type:format=duration", "-of", "json", str(path)],
                       capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        return False, 0.0
    try:
        d = json.loads(r.stdout)
    except ValueError:
        return False, 0.0
    has_audio = any(s.get("codec_type") == "audio" for s in d.get("streams", []))
    try:
        dur = float(d.get("format", {}).get("duration", 0.0))
    except (TypeError, ValueError):
        dur = 0.0
    return has_audio, dur


def _soundanalysis_rows(path: Path) -> Rows:
    from src.audio import ambience
    from src.curate import highlights

    if not ambience.soundanalysis_available():
        raise RuntimeError("SoundAnalysis is not available")
    return ambience.classify_file_cached(path, Path(highlights.HIGHLIGHT_CACHE_DIR) / "sound")


def _vad_rows_for(path: Path) -> Rows:
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(VAD_RATE),
                        "-f", "f32le", "-"], capture_output=True, timeout=600)
    if r.returncode != 0 or not r.stdout:
        return []
    return vad_rows(np.frombuffer(r.stdout, dtype="<f4").copy())


def _params_sig() -> str:
    from src.curate.highlights import SPEECH_AUDIO
    return (f"{sorted(SPEECH_AUDIO)}|{SPEECH_CONF}|{MERGE_GAP_SEC}|{PAD_SEC}|{MIN_SPEECH_SEC}|{MIN_SPEECH_FRACTION}|"
            f"{WHOLE_FILE_FRACTION}|{VAD_MARGIN_DB}|{VAD_BAND_RATIO}|{VAD_MAX_FLATNESS}")


def cache_dir() -> Path:
    return Path(config.CACHE_DIR) / "speechgate"


def _cache_file(path: Path) -> Path:
    st = path.stat()
    key = hashlib.sha1(f"g{GATE_VERSION}|{path.resolve()}|{st.st_size}|{st.st_mtime_ns}|{_params_sig()}".encode()).hexdigest()[:24]
    return cache_dir() / f"{key}.json"


def is_cached(path: Union[str, Path]) -> bool:
    """True when ``gate(path)`` would be served from the cache. Never computes."""
    try:
        return _cache_file(Path(path)).exists()
    except OSError:
        return False


def gate(path: Union[str, Path], use_cache: bool = True,
         detector: Optional[Callable[[Path], Rows]] = None) -> GateVerdict:
    """The speech verdict for one media file (cached). Never raises: a failure is a verdict with ``error`` set and
    ``speech`` False, cached so a broken file is not retried on every run."""
    p = Path(path)
    cf = _cache_file(p)
    if use_cache and cf.exists():
        try:
            return GateVerdict.from_dict(json.loads(cf.read_text()))
        except Exception:
            logger.warning("bad speech gate cache %s, recomputing", cf)
    v = GateVerdict(path=str(p))
    try:
        v.has_audio, v.duration = _probe(p)
        if v.has_audio and v.duration > 0:
            if detector is not None:
                rows, v.method = detector(p), "custom"
            else:
                try:
                    rows, v.method = _soundanalysis_rows(p), "soundanalysis"
                except Exception as e:  # SoundAnalysis missing or refusing the track: fall back to the energy VAD
                    logger.debug("speech gate: SoundAnalysis failed for %s (%s), using the VAD", p.name, e)
                    rows, v.method = _vad_rows_for(p), "vad"
            iv = speech_intervals(rows, labels=("speech",) if v.method == "vad" else None)
            v.speech, v.speech_sec, v.windows, v.whole_file = plan_windows(iv, v.duration)
    except Exception as e:
        logger.warning("speech gate: %s: %s", p.name, e)
        v.method, v.error, v.speech, v.windows = "error", str(e), False, []
    if use_cache:
        cf.parent.mkdir(parents=True, exist_ok=True)
        tmp = cf.with_name(f".{cf.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(v.to_dict()))
        os.replace(tmp, cf)
    return v
