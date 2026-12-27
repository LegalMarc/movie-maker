"""Check a voice sample before it becomes the cloning reference (guided new project, step 3).

``measure_sample(path)`` decodes the file and measures, in Python only (no model, no transcription):

* duration
* integrated loudness (ITU BS.1770 K-weighting with the two gates, mono), in LUFS
* peak and clipping: the share of samples at full scale and the number of clipped runs
* noise floor: the 10th percentile of 30 ms frame levels (the convention of ``src/voice/reference.py``) and the
  speech-to-noise spread (90th minus 10th percentile)
* pauses and the spread of the frame levels, which separate speech (breaths, gaps, a 9 to 15 dB swing) from continuous music
* optionally the Apple sound classifier's music share (a second opinion, macOS only, cached)

and turns them into flags a person can read: too short for an F5 reference, clipped, noisy, music in it, mostly silence,
too quiet. A flag has a ``level`` of ``error`` (do not use as is) or ``warn`` (listen first). Long files also get a list of
10 s windows with their own flags, so a clean stretch of a recording with a bad start can be picked (``ref_start`` and
``ref_end`` of the manifest's ``voice:`` section).

Thresholds are constants below, calibrated on synthetic signals (tests/test_voice_sample_check.py) and on the owner's real
recordings. They are advisory: the page shows the numbers next to the flags and the owner
decides.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

SR = 48000                       # decode rate: the BS.1770 filter coefficients below are the 48 kHz ones
FRAME_SEC = 0.03                 # level frames (noise floor, pauses)
BLOCK_SEC, BLOCK_HOP_SEC = 0.4, 0.1   # BS.1770 gating blocks
WINDOW_SEC, WINDOW_STEP_SEC = 10.0, 5.0
MAX_WINDOWS = 80

TOO_SHORT_SEC = 5.0              # F5 clones from about 5 to 12 s of clean speech; under this it has too little to copy
SHORT_SEC = 8.0
CLIP_LEVEL = 0.985               # |sample| at or over this counts as full scale (AAC decoding overshoots a little)
CLIP_ERROR_PCT = 0.10            # share of samples in clipped runs
CLIP_WARN_PCT = 0.01
NOISE_WARN_DBFS, NOISE_ERROR_DBFS = -50.0, -42.0
SNR_WARN_DB, SNR_ERROR_DB = 22.0, 15.0
QUIET_LUFS = -45.0
PAUSE_DB = 20.0                  # a frame this far under the loud frames is a pause or a breath
MUSIC_PAUSE_PCT = 4.0            # speech has pauses (15 to 35 % of frames on the owner's recordings); under this the sound is continuous
MUSIC_LEVEL_STD_DB = 6.0         # ... and its frame level swings by 9 to 15 dB (std); a held chord or a track stays within a few dB
SILENCE_ACTIVE_PCT = 30.0        # under this share of frames within 25 dB of the loud frames, the clip is mostly silence
CLASSIFIER_MUSIC_SHARE = 0.35    # the classifier alone only raises a warning: it fires on 14 to 23 % of plain speech
MUSIC_LABELS = ("music", "singing", "musical_instrument", "guitar", "piano", "drum", "synthesizer", "orchestra", "choir")

# BS.1770 K-weighting at 48 kHz: a high shelf, then a 38 Hz high-pass
_K1 = (np.array([1.53512485958697, -2.69169618940638, 1.19839281085285]), np.array([1.0, -1.69065929318241, 0.73248077421585]))
_K2 = (np.array([1.0, -2.0, 1.0]), np.array([1.0, -1.99004745483398, 0.99007225036621]))


@dataclass
class Flag:
    code: str
    level: str          # "error" or "warn"
    text: str

    def to_dict(self) -> dict:
        return {"code": self.code, "level": self.level, "text": self.text}


@dataclass
class Window:
    start: float
    end: float
    loudness_lufs: Optional[float]
    noise_floor_dbfs: float
    snr_db: float
    clip_pct: float
    pause_pct: float
    flags: List[Flag] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(f.level == "error" for f in self.flags)

    def to_dict(self) -> dict:
        return {"start": round(self.start, 2), "end": round(self.end, 2), "loudness_lufs": _r(self.loudness_lufs, 1), "noise_floor_dbfs": _r(self.noise_floor_dbfs, 1),
                "snr_db": _r(self.snr_db, 1), "clip_pct": _r(self.clip_pct, 3), "pause_pct": _r(self.pause_pct, 1), "ok": self.ok,
                "flags": [f.to_dict() for f in self.flags]}


@dataclass
class SampleReport:
    name: str
    path: str
    duration_sec: float = 0.0
    loudness_lufs: Optional[float] = None
    peak_dbfs: float = -120.0
    noise_floor_dbfs: float = -120.0
    snr_db: float = 0.0
    clip_pct: float = 0.0
    clipped_runs: int = 0
    pause_pct: float = 0.0
    active_pct: float = 0.0
    level_std_db: float = 0.0
    music_share: Optional[float] = None          # the sound classifier's share of music windows, None when unavailable
    flags: List[Flag] = field(default_factory=list)
    windows: List[Window] = field(default_factory=list)
    best_window: Optional[Window] = None
    error: Optional[str] = None

    @property
    def usable(self) -> bool:
        return self.error is None and not any(f.level == "error" for f in self.flags)

    def to_dict(self) -> dict:
        return {"name": self.name, "path": self.path, "duration_sec": round(self.duration_sec, 2), "loudness_lufs": _r(self.loudness_lufs, 1),
                "peak_dbfs": _r(self.peak_dbfs, 1), "noise_floor_dbfs": _r(self.noise_floor_dbfs, 1), "snr_db": _r(self.snr_db, 1),
                "clip_pct": _r(self.clip_pct, 3), "clipped_runs": self.clipped_runs, "pause_pct": _r(self.pause_pct, 1), "active_pct": _r(self.active_pct, 1),
                "level_std_db": _r(self.level_std_db, 1),"music_share": _r(self.music_share, 2), "usable": self.usable, "error": self.error,
                "flags": [f.to_dict() for f in self.flags], "windows": [w.to_dict() for w in self.windows],
                "best_window": self.best_window.to_dict() if self.best_window else None}


def _r(v: Optional[float], n: int) -> Optional[float]:
    return None if v is None else round(float(v), n)


# --------------------------------------------------------------------------------------------- decoding

def decode(path: Path, sr: int = SR) -> np.ndarray:
    """Mono float32 samples in -1..1 (and a little beyond for AAC) at ``sr``."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    r = subprocess.run(cmd, capture_output=True, timeout=300)
    if r.returncode != 0 or not r.stdout:
        raise RuntimeError((r.stderr or b"").decode("utf-8", "replace")[-200:] or "ffmpeg decoded no audio")
    return np.frombuffer(r.stdout, dtype="<f4").astype(np.float64)


# --------------------------------------------------------------------------------------------- measures

def _db(x: float, floor: float = 1e-9) -> float:
    return 20.0 * np.log10(max(float(x), floor))


def frame_db(y: np.ndarray, sr: int, sec: float = FRAME_SEC) -> np.ndarray:
    n = max(int(sec * sr), 1)
    k = len(y) // n
    if k == 0:
        return np.array([_db(np.sqrt(np.mean(y ** 2)) if len(y) else 0.0)])
    fr = y[: k * n].reshape(k, n)
    return 20.0 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-9)


def _kweighted_blocks(y: np.ndarray, sr: int) -> np.ndarray:
    """Mean-square energy of each 400 ms block (100 ms hop) of the K-weighted signal."""
    from scipy.signal import lfilter
    z = lfilter(*_K2, lfilter(*_K1, y))
    n, hop = int(BLOCK_SEC * sr), int(BLOCK_HOP_SEC * sr)
    if len(z) < n:
        return np.array([float(np.mean(z ** 2))]) if len(z) else np.array([])
    sq = z ** 2
    c = np.concatenate([[0.0], np.cumsum(sq)])
    starts = np.arange(0, len(z) - n + 1, hop)
    return (c[starts + n] - c[starts]) / n


def gated_loudness(blocks: np.ndarray) -> Optional[float]:
    """BS.1770 integrated loudness of the given block energies (absolute gate -70 LUFS, relative gate -10 LU), mono."""
    if blocks.size == 0:
        return None
    lk = -0.691 + 10.0 * np.log10(blocks + 1e-12)
    keep = blocks[lk > -70.0]
    if keep.size == 0:
        return None
    rel = -0.691 + 10.0 * np.log10(keep.mean()) - 10.0
    keep2 = blocks[lk > max(rel, -70.0)]
    return float(-0.691 + 10.0 * np.log10(keep2.mean())) if keep2.size else None


def clipping(y: np.ndarray) -> tuple:
    """(share of samples in clipped runs as a percentage, number of runs). A run is two or more neighbouring samples at full scale."""
    if len(y) == 0:
        return 0.0, 0
    hot = np.abs(y) >= CLIP_LEVEL
    if not hot.any():
        return 0.0, 0
    edge = np.diff(np.concatenate([[0], hot.astype(np.int8), [0]]))
    starts, ends = np.where(edge == 1)[0], np.where(edge == -1)[0]
    lens = ends - starts
    runs = lens >= 2
    return float(100.0 * lens[runs].sum() / len(y)), int(runs.sum())


def _stats(db: np.ndarray) -> dict:
    noise, loud = float(np.percentile(db, 10)), float(np.percentile(db, 90))
    active = float(100.0 * np.mean(db > loud - 25.0))
    pause = float(100.0 * np.mean(db < loud - PAUSE_DB))
    return {"noise": noise, "loud": loud, "snr": loud - noise, "active_pct": active, "pause_pct": pause, "std": float(db.std())}


def _flags(duration: float, st: dict, clip_pct: float, runs: int, lufs: Optional[float], music_share: Optional[float],
           dur_label: str = "clip") -> List[Flag]:
    out: List[Flag] = []
    if duration < TOO_SHORT_SEC:
        out.append(Flag("too_short", "error", f"Only {duration:.1f} s: too short for a voice reference (F5 needs about 5 to 12 s of clean speech)."))
    elif duration < SHORT_SEC:
        out.append(Flag("short", "warn", f"{duration:.1f} s is short. 8 to 12 s of steady speech clones best."))
    if clip_pct >= CLIP_ERROR_PCT:
        out.append(Flag("clipped", "error", f"Clipped: {clip_pct:.2f} % of samples at full scale in {runs} run(s). The clone copies the distortion."))
    elif clip_pct >= CLIP_WARN_PCT and runs >= 3:
        out.append(Flag("clipped", "warn", f"A little clipping ({clip_pct:.3f} % of samples, {runs} runs). Listen for crackle."))
    if st["noise"] > NOISE_ERROR_DBFS or st["snr"] < SNR_ERROR_DB:
        out.append(Flag("noisy", "error", f"Noisy: noise floor {st['noise']:.0f} dBFS, only {st['snr']:.0f} dB between speech and noise. Re-record somewhere quieter."))
    elif st["noise"] > NOISE_WARN_DBFS or st["snr"] < SNR_WARN_DB:
        out.append(Flag("noisy", "warn", f"Some background noise: floor {st['noise']:.0f} dBFS, {st['snr']:.0f} dB of speech over noise."))
    heuristic = st["pause_pct"] < MUSIC_PAUSE_PCT and st["std"] < MUSIC_LEVEL_STD_DB and duration >= 3.0
    heard = music_share is not None and music_share >= CLASSIFIER_MUSIC_SHARE
    if heuristic:
        why = [f"no pauses ({st['pause_pct']:.1f} % of frames) and a level that hardly moves ({st['std']:.1f} dB)"]
        if heard:
            why.append(f"the sound classifier hears music in {100 * music_share:.0f} % of it")
        out.append(Flag("music", "error", "Possible music or continuous sound: " + "; ".join(why) + ". A reference must be speech alone."))
    elif heard:
        out.append(Flag("music", "warn", f"The sound classifier hears music in {100 * music_share:.0f} % of this. Listen for a track under the voice."))
    if st["active_pct"] < SILENCE_ACTIVE_PCT and duration >= 3.0:
        out.append(Flag("silence", "warn", f"Mostly silence: speech fills only {st['active_pct']:.0f} % of the {dur_label}."))
    if lufs is not None and lufs < QUIET_LUFS:
        out.append(Flag("quiet", "warn", f"Very quiet ({lufs:.0f} LUFS). Gain will lift the noise with it."))
    return out


def classifier_music_share(path: Path, cache_dir: Optional[Path] = None) -> Optional[float]:
    """Share of the sound classifier's 1 s windows whose strongest music label is at least 0.4, or None when SoundAnalysis
    is not available (not macOS, or the file will not open)."""
    try:
        from src.audio import ambience
        rows = ambience.classify_file_cached(path, cache_dir) if cache_dir is not None else ambience.classify_file(path)
    except Exception:
        return None
    if not rows:
        return None
    hits = sum(1 for _, labels in rows if max([c for k, c in labels.items() if k in MUSIC_LABELS] or [0.0]) >= 0.4)
    return hits / len(rows)


# --------------------------------------------------------------------------------------------- the entry points

def measure_signal(y: np.ndarray, sr: int = SR, name: str = "signal", classifier_share: Optional[float] = None, windows: bool = True) -> SampleReport:
    """Measure and flag decoded samples (the part of ``measure_sample`` that needs no file)."""
    rep = SampleReport(name=name, path="", duration_sec=len(y) / sr)
    if len(y) < sr // 2:
        rep.error = "less than half a second of audio"
        rep.flags.append(Flag("too_short", "error", f"Only {rep.duration_sec:.2f} s of audio."))
        return rep
    rep.peak_dbfs = _db(np.max(np.abs(y)))
    rep.clip_pct, rep.clipped_runs = clipping(y)
    db = frame_db(y, sr)
    st = _stats(db)
    blocks = _kweighted_blocks(y, sr)
    rep.loudness_lufs = gated_loudness(blocks)
    rep.noise_floor_dbfs, rep.snr_db, rep.pause_pct, rep.active_pct = st["noise"], st["snr"], st["pause_pct"], st["active_pct"]
    rep.level_std_db = st["std"]
    rep.music_share = classifier_share
    rep.flags = _flags(rep.duration_sec, st, rep.clip_pct, rep.clipped_runs, rep.loudness_lufs, classifier_share, "file")
    if windows and rep.duration_sec > WINDOW_SEC + WINDOW_STEP_SEC / 2:
        rep.windows = _windows(y, sr, db, blocks, classifier_share)
        ok = [w for w in rep.windows if w.ok and not any(f.code == "silence" for f in w.flags)]
        # cleanest stretch of steady speech: a window that is mostly pause reads as a high SNR, so long pauses count against it
        rep.best_window = max(ok, key=lambda w: (w.snr_db - 0.2 * max(0.0, w.pause_pct - 30.0), -w.clip_pct), default=None) if ok else None
    return rep


def _windows(y: np.ndarray, sr: int, db: np.ndarray, blocks: np.ndarray, classifier_share: Optional[float]) -> List[Window]:
    out: List[Window] = []
    dur = len(y) / sr
    fsec, bhop = FRAME_SEC, BLOCK_HOP_SEC
    t = 0.0
    while t + WINDOW_SEC <= dur + 1e-6 and len(out) < MAX_WINDOWS:
        a, b = t, t + WINDOW_SEC
        seg = y[int(a * sr):int(b * sr)]
        d = db[int(a / fsec):int(b / fsec)]
        if len(d) < 16:
            break
        st = _stats(d)
        bl = blocks[int(a / bhop):max(int((b - BLOCK_SEC) / bhop) + 1, int(a / bhop) + 1)]
        lufs = gated_loudness(bl)
        cp, runs = clipping(seg)
        fl = _flags(WINDOW_SEC, st, cp, runs, lufs, classifier_share, "window")
        out.append(Window(a, b, lufs, st["noise"], st["snr"], cp, st["pause_pct"], fl))
        t += WINDOW_STEP_SEC
    return out


def measure_sample(path: Path, classifier: bool = True, cache_dir: Optional[Path] = None) -> SampleReport:
    """Decode ``path`` and measure it. Never raises: an unreadable file comes back with ``error`` set."""
    path = Path(path)
    try:
        y = decode(path)
    except Exception as e:  # noqa: BLE001  one broken file must not hide the others
        rep = SampleReport(name=path.name, path=str(path), error=f"cannot read: {e}")
        rep.flags.append(Flag("unreadable", "error", "The file cannot be decoded."))
        return rep
    share = classifier_music_share(path, cache_dir) if classifier else None
    rep = measure_signal(y, SR, path.name, share)
    rep.path = str(path)
    return rep


def list_samples(folder: Path) -> List[Path]:
    from src.core.config import AUDIO_EXTENSIONS
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS and not p.name.startswith("."))


def check_folder(folder: Path, classifier: bool = True, cache_dir: Optional[Path] = None) -> List[SampleReport]:
    return [measure_sample(p, classifier, cache_dir) for p in list_samples(folder)]
