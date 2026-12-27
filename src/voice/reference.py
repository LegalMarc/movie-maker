"""Choose a voice-cloning reference stretch by measured quality, never by habit.

``rank_stretches(path)`` transcribes the file (word timestamps), cuts candidate stretches of 8 to 15 s
at word boundaries, and scores each on:

* SNR: loud-frame level against the quietest 10 % of frames (higher is cleaner)
* clipping: share of samples at full scale (any clipping is penalised hard)
* room/noise floor: absolute noise floor in dBFS
* fluency: words per minute near the narration target and no long internal gaps
* transcript confidence: mean word probability (a wrong reference transcript degrades cloning)
* brightness: share of energy above 4 kHz (dull recordings clone dull)

The result is advisory. The manifest chooses: ``voice: {reference: <file>, ref_start: s, ref_end: s}``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np

TARGET_WPM = 157.0


@dataclass
class Stretch:
    file: str
    start: float
    end: float
    text: str
    wpm: float
    snr_db: float
    noise_floor_db: float
    clip_pct: float
    max_gap_sec: float
    confidence: float
    hf_pct: float
    score: float = 0.0
    pitch_st: float = 0.0
    artic_wps: float = 0.0
    liveliness: float = 0.0
    boundary: float = 0.0   # 1 when the stretch starts and ends on a pause or sentence end
    parts: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def _audio_stats(y: np.ndarray, sr: int):
    frame = int(0.03 * sr)
    n = len(y) // frame
    fr = y[: n * frame].reshape(n, frame)
    rms = np.sqrt((fr ** 2).mean(1)) + 1e-9
    db = 20 * np.log10(rms)
    noise = float(np.percentile(db, 10))
    speech = float(np.percentile(db, 90))
    return speech - noise, noise


def _hf_pct(y: np.ndarray, sr: int) -> float:
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2
    f = np.fft.rfftfreq(len(y), 1 / sr)
    return float(100 * spec[f > 4000].sum() / max(spec.sum(), 1e-12))


def score(s: Stretch) -> float:
    """0 to 100. Weights: SNR 25, fluency 20, confidence 20, clipping 15, brightness 10, clean boundaries 10."""
    snr = min(max((s.snr_db - 15) / 25, 0), 1)
    flu = max(0.0, 1 - abs(s.wpm - TARGET_WPM) / 50) * (1.0 if s.max_gap_sec < 0.7 else 0.6)
    conf = min(max((s.confidence - 0.6) / 0.35, 0), 1)
    clip = 0.0 if s.clip_pct > 0.05 else 1.0 - min(s.clip_pct / 0.05, 1)
    bright = min(s.hf_pct / 4.0, 1)
    s.parts = {"snr": snr, "fluency": flu, "confidence": conf, "no_clipping": clip, "brightness": bright, "boundary": s.boundary}
    return round(100 * (0.25 * snr + 0.20 * flu + 0.20 * conf + 0.15 * clip + 0.10 * bright + 0.10 * s.boundary), 1)


def rank_stretches(path: Path, min_sec: float = 8.0, max_sec: float = 15.0, step_words: int = 3, top: int = 8) -> List[Stretch]:
    import soundfile as sf
    import subprocess, tempfile

    from src.audio.transcribe import transcribe

    path = Path(path)
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "a.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-ar", "24000", "-ac", "1", str(wav)], check=True)
        y, sr = sf.read(str(wav))
    words = [w for seg in transcribe(path).segments for w in seg.words]
    out: List[Stretch] = []
    for i in range(0, len(words), step_words):
        for j in range(i + 1, len(words)):
            a, b = words[i].start, words[j].end
            if b - a > max_sec:
                break
            if b - a < min_sec:
                continue
            seg = words[i:j + 1]
            a0, b0 = max(0.0, a - 0.05), b + 0.08
            clip = y[int(a0 * sr):int(b0 * sr)]
            snr, noise = _audio_stats(clip, sr)
            gaps = [seg[k + 1].start - seg[k].end for k in range(len(seg) - 1)]
            st = Stretch(file=path.name, start=round(a0, 2), end=round(b0, 2), text=" ".join(w.text.strip() for w in seg),
                         wpm=len(seg) / (b - a) * 60, snr_db=snr, noise_floor_db=noise,
                         clip_pct=float(100 * np.mean(np.abs(clip) > 0.99)), max_gap_sec=max(gaps) if gaps else 0.0,
                         confidence=float(np.mean([w.prob for w in seg])), hf_pct=_hf_pct(clip, sr))
            before = a - words[i - 1].end if i > 0 else 1.0
            after = words[j + 1].start - b if j + 1 < len(words) else 1.0
            ends_sentence = seg[-1].text.strip()[-1:] in ".!?"
            st.boundary = (0.5 if before >= 0.3 else 0.0) + (0.5 if (after >= 0.3 or ends_sentence) else 0.0)
            st.score = score(st)
            out.append(st)
    out.sort(key=lambda s: -s.score)
    keep: List[Stretch] = []
    for c in out:  # suppress near-duplicates: overlapping more than half of a better stretch
        if all(min(c.end, k.end) - max(c.start, k.start) < 0.5 * min(c.end - c.start, k.end - k.start) for k in keep):
            keep.append(c)
    return keep[:top]


def liveliness(path: Path, s: Stretch) -> Stretch:
    """Add pitch spread (semitone std of voiced f0) and articulation rate (words per second of active speech) to ``s``."""
    import subprocess, tempfile
    import soundfile as sf

    from src.voice.audition import pitch_spread_semitones

    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "a.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(s.start), "-t", str(s.end - s.start), "-i", str(path),
                        "-ar", "24000", "-ac", "1", str(wav)], check=True)
        y, sr = sf.read(str(wav))
    s.pitch_st = pitch_spread_semitones(y, sr)
    frame = int(0.02 * sr)
    n = len(y) // frame
    db = 20 * np.log10(np.sqrt((y[: n * frame].reshape(n, frame) ** 2).mean(1)) + 1e-9)
    active = float((db > db.max() - 35).sum() * 0.02)
    s.artic_wps = len(s.text.split()) / max(active, 1e-3)
    return s


def rank_lively(path: Path, min_score: float = 70.0, pool: int = 12, top: int = 5) -> List[Stretch]:
    """Cleanest stretches (quality score at least ``min_score``) ordered by liveliness: pitch spread (60 %) and
    articulation rate (40 %), each normalised across the pool."""
    cands = [liveliness(path, s) for s in rank_stretches(Path(path), min_sec=10, max_sec=15, top=pool) if s.score >= min_score]
    if not cands:
        return []
    p = np.array([c.pitch_st for c in cands])
    a = np.array([c.artic_wps for c in cands])
    z = lambda v: (v - v.min()) / (np.ptp(v) or 1.0)
    for c, v in zip(cands, 0.6 * z(p) + 0.4 * z(a)):
        c.liveliness = float(v)
    cands.sort(key=lambda c: -c.liveliness)
    return cands[:top]
