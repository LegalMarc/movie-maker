"""Beat grid and cut snapping for the composed score (plan D29).

Pipeline (numpy and scipy only):
  1. mono mix, STFT (hann, 2048 / hop 512), mel filterbank, log compression
  2. onset envelope = mean positive spectral flux over mel bands, locally normalised
  3. tempo per region by autocorrelation of the envelope with a log-normal tempo prior
     (regions are the caller supplied sections, or a sliding window when none are given)
  4. beat tracking by dynamic programming (Ellis 2007) with a per-frame period, so the
     grid follows tempo changes between crossfaded movements
  5. downbeats: the beat phase (mod meter) with the strongest low-band energy, per run

`snap_cuts` then moves montage cut points onto the grid without touching protected
times (chapter boundaries) or creating shots shorter than `min_shot`.

The module is asset-agnostic: it only sees audio samples and times.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: STFT size and hop in samples at the analysis sample rate.
N_FFT = 2048
HOP = 512
#: Analysis sample rate. Audio is resampled to this before the STFT (integer ratios
#: or polyphase), so frame times are identical for 44.1 kHz and 48 kHz inputs.
ANALYSIS_SR = 22050
N_MELS = 48
FMIN, FMAX = 30.0, 10000.0

#: Tempo search range and prior (log-normal in BPM, Ellis uses 120 BPM).
BPM_MIN, BPM_MAX = 60.0, 180.0
BPM_PRIOR = 112.0
BPM_PRIOR_SIGMA_OCT = 0.9

#: A slower tempo is halved in score when its double-speed pulse reaches this share of its
#: autocorrelation and the double tempo does not exceed DOUBLE_MAX_BPM.
DOUBLE_RATIO = 0.75
DOUBLE_MAX_BPM = 150.0

#: Regions used when no sections are supplied: analysis window and hop in seconds.
WINDOW_SEC = 24.0
WINDOW_HOP_SEC = 6.0
#: Two neighbouring window tempos are merged into one segment when they agree within this fraction.
TEMPO_MERGE_FRAC = 0.04

#: Ellis DP tightness (higher = steadier tempo).
DP_TIGHTNESS = 100.0


#: snap_cuts tier penalties in seconds added to |shift| (downbeat preferred, then beat, then onset).
TIER_PENALTY = {"downbeat": 0.0, "beat": 0.04, "onset": 0.09}
#: Onsets count as snap targets when their strength is at least this percentile of all onset peaks.
STRONG_ONSET_PERCENTILE = 75.0


@dataclass
class TempoSegment:
    start: float
    end: float
    bpm: float
    confidence: float = 0.0


@dataclass
class BeatGrid:
    duration: float
    frame_rate: float                    # envelope frames per second
    tempos: List[TempoSegment]
    beats: np.ndarray                    # seconds, ascending
    downbeats: np.ndarray                # subset of beats, seconds
    onset_times: np.ndarray              # seconds, onset envelope peaks
    onset_strengths: np.ndarray          # same length, local-normalised strength
    envelope: np.ndarray = field(default_factory=lambda: np.zeros(0))  # onset envelope, one value per frame
    meters: List[Tuple[float, int]] = field(default_factory=list)      # (run start sec, beats per bar)

    @property
    def tempo(self) -> float:
        """Duration-weighted median tempo in BPM."""
        if not self.tempos:
            return 0.0
        w = np.array([max(t.end - t.start, 1e-6) for t in self.tempos])
        b = np.array([t.bpm for t in self.tempos])
        o = np.argsort(b)
        cw = np.cumsum(w[o])
        return float(b[o][np.searchsorted(cw, cw[-1] / 2.0)])

    def tempo_at(self, t: float) -> float:
        for s in self.tempos:
            if s.start <= t < s.end:
                return s.bpm
        return self.tempos[-1].bpm if self.tempos else 0.0


# ---------------------------------------------------------------------------
# Onset envelope
# ---------------------------------------------------------------------------

def _mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)

    def mel2hz(m):
        return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)

    fmax = min(fmax, sr / 2.0)
    pts = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2))
    freqs = np.linspace(0, sr / 2.0, n_fft // 2 + 1)
    fb = np.zeros((n_mels, freqs.size))
    for i in range(n_mels):
        lo, ce, hi = pts[i], pts[i + 1], pts[i + 2]
        up = (freqs - lo) / max(ce - lo, 1e-9)
        dn = (hi - freqs) / max(hi - ce, 1e-9)
        fb[i] = np.maximum(0.0, np.minimum(up, dn))
    fb /= np.maximum(fb.sum(axis=1, keepdims=True), 1e-9)  # area-normalised
    return fb


def _load_mono(path: Path) -> Tuple[np.ndarray, int]:
    import soundfile as sf
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return x.mean(axis=1), int(sr)


def _resample(x: np.ndarray, sr: int, target: int) -> np.ndarray:
    if sr == target:
        return x
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(sr, target)
    return resample_poly(x, target // g, sr // g).astype(np.float32)


def _local_normalise(env: np.ndarray, frame_rate: float, window_sec: float = 1.5) -> np.ndarray:
    """Subtract a local mean (zero floor) and scale to unit standard deviation."""
    from scipy.ndimage import uniform_filter1d
    w = max(3, int(window_sec * frame_rate))
    local = uniform_filter1d(env, size=w, mode="nearest")
    e = np.maximum(env - local, 0.0)
    s = e.std()
    return e / s if s > 1e-12 else e


def onset_envelope(x: np.ndarray, sr: int) -> Tuple[np.ndarray, np.ndarray, float]:
    """(envelope, low_band_envelope, frame_rate) from a mono signal.

    The envelope is the mean over mel bands of the half-wave rectified first difference of
    log-compressed band energy. `low_band_envelope` uses only bands under about 200 Hz and is
    used for downbeat decisions (kick weight)."""
    from scipy.signal import stft
    x = _resample(np.asarray(x, dtype=np.float32), sr, ANALYSIS_SR)
    frame_rate = ANALYSIS_SR / HOP
    if x.size < N_FFT:
        x = np.pad(x, (0, N_FFT - x.size))
    _, _, Z = stft(x, fs=ANALYSIS_SR, window="hann", nperseg=N_FFT, noverlap=N_FFT - HOP,
                   boundary="zeros", padded=True)
    mag = np.abs(Z)  # (freq, frames)
    fb = _mel_filterbank(ANALYSIS_SR, N_FFT, N_MELS, FMIN, FMAX)
    mel = fb @ mag
    logmel = np.log1p(1000.0 * mel)
    flux = np.maximum(np.diff(logmel, axis=1, prepend=logmel[:, :1]), 0.0)
    env = flux.mean(axis=0)
    centers = fb @ np.linspace(0, ANALYSIS_SR / 2.0, mag.shape[0])
    low = flux[centers < 200.0].mean(axis=0) if np.any(centers < 200.0) else env
    return _local_normalise(env, frame_rate), _local_normalise(low, frame_rate), frame_rate


# ---------------------------------------------------------------------------
# Tempo
# ---------------------------------------------------------------------------

def _autocorr(env: np.ndarray) -> np.ndarray:
    n = env.size
    e = env - env.mean()
    f = np.fft.rfft(e, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    return ac / max(ac[0], 1e-12)


def _lag_range(n: int, frame_rate: float) -> np.ndarray:
    lo = int(np.ceil(frame_rate * 60.0 / BPM_MAX))
    hi = min(int(frame_rate * 60.0 / BPM_MIN), n - 1)
    return np.arange(lo, hi + 1)


def _lag_scores(ac: np.ndarray, frame_rate: float) -> Tuple[np.ndarray, np.ndarray]:
    """(candidate lags, tempo score). The score is the autocorrelation reinforced by its 2x, 3x
    and 4x multiples (so the beat level beats sub-beat clutter), times a log-normal prior."""
    n = ac.size
    cand = _lag_range(n, frame_rate)
    bpm = 60.0 * frame_rate / cand

    def at(l):
        out = np.zeros(l.shape, dtype=np.float64)
        ok = l < n
        out[ok] = ac[l[ok]]
        return out

    prior = np.exp(-0.5 * (np.log2(bpm / BPM_PRIOR) / BPM_PRIOR_SIGMA_OCT) ** 2)
    comb = at(cand) + 0.5 * at(cand * 2) + 0.33 * at(cand * 3) + 0.25 * at(cand * 4)
    score = np.maximum(comb, 0.0) * prior
    # Octave correction: a slow candidate whose double-speed pulse is nearly as periodic is
    # probably the half-time reading (accent patterns make the bar-level lag look stronger).
    half = np.round(cand / 2.0).astype(int)
    ok = (60.0 * frame_rate / (cand / 2.0) <= DOUBLE_MAX_BPM) & (half >= 1)
    ratio = at(half) / np.maximum(at(cand), 1e-6)
    score = np.where(ok & (ratio >= DOUBLE_RATIO), score * 0.5, score)
    return cand, score


def _refine_lag(ac: np.ndarray, lag: int, frame_rate: float, tol: float = 0.08) -> float:
    """Parabolic peak of the raw autocorrelation within +-tol of `lag`, in fractional frames."""
    lo = max(1, int(lag * (1 - tol)))
    hi = min(ac.size - 2, int(np.ceil(lag * (1 + tol))))
    if hi <= lo:
        return float(lag)
    k = lo + int(np.argmax(ac[lo:hi + 1]))
    y0, y1, y2 = ac[k - 1], ac[k], ac[k + 1]
    den = y0 - 2 * y1 + y2
    return float(k + (0.5 * (y0 - y2) / den if abs(den) > 1e-12 else 0.0))


def _comb_refine(env: np.ndarray, frame_rate: float, bpm0: float, span: float = 0.04,
                 steps: int = 161) -> float:
    """Fine tempo search around `bpm0` (+-span as a fraction): maximise the mean smoothed
    envelope sampled on a regular pulse train, over all phases. Integer autocorrelation lags
    are too coarse at 43 fps (0.5 BPM at 90 BPM becomes 1.5 BPM at 125)."""
    from scipy.ndimage import gaussian_filter1d
    n = env.size
    if n < int(frame_rate * 8):
        return bpm0
    sm = gaussian_filter1d(env, 1.0)
    best_bpm, best = bpm0, -1.0
    for bpm in bpm0 * np.linspace(1 - span, 1 + span, steps):
        per = 60.0 * frame_rate / bpm
        m = int((n - 1) // per)
        if m < 4:
            continue
        ph = np.linspace(0.0, per, 24, endpoint=False)
        pos = ph[:, None] + per * np.arange(m)[None, :]
        i0 = np.floor(pos).astype(int)
        fr_ = pos - i0
        i1 = np.minimum(i0 + 1, n - 1)
        val = (sm[i0] * (1 - fr_) + sm[i1] * fr_).mean(axis=1).max()
        if val > best:
            best, best_bpm = val, float(bpm)
    return best_bpm


def _tempo_from_env(env: np.ndarray, frame_rate: float) -> Tuple[float, float]:
    """Dominant tempo (BPM) and confidence of an envelope slice by weighted autocorrelation."""
    n = env.size
    if n < int(frame_rate * 4):
        return BPM_PRIOR, 0.0
    ac = _autocorr(env)
    cand, score = _lag_scores(ac, frame_rate)
    k = int(np.argmax(score))
    lag = _refine_lag(ac, int(cand[k]), frame_rate, tol=0.03)
    conf = float(score[k] / (score.mean() + 1e-12))
    return _comb_refine(env, frame_rate, 60.0 * frame_rate / lag), conf


#: Viterbi penalty per octave of tempo change between neighbouring windows. High enough that a
#: window with a noisy estimate (an octave error, a triplet reading) stays on the established
#: tempo, low enough that a real change between movements (strong evidence) wins.
TEMPO_CHANGE_PENALTY = 0.35


def _tempo_regions(env: np.ndarray, frame_rate: float, sections: Optional[Sequence[float]]
                   ) -> List[TempoSegment]:
    dur = env.size / frame_rate
    if sections:
        edges = sorted({0.0, *[float(s) for s in sections if 0.0 < s < dur], dur})
        segs = []
        for a, b in zip(edges[:-1], edges[1:]):
            bpm, conf = _tempo_from_env(env[int(a * frame_rate): int(b * frame_rate)], frame_rate)
            segs.append(TempoSegment(a, b, bpm, conf))
        return segs

    # Windowed tempogram, then Viterbi over tempo bins for continuity.
    starts = []
    t = 0.0
    while t + WINDOW_SEC < dur:
        starts.append(t)
        t += WINDOW_HOP_SEC
    starts.append(max(0.0, dur - WINDOW_SEC))   # last window is anchored to the end of the file
    if len(starts) > 1 and starts[-1] - starts[-2] < 1e-6:
        starts.pop()
    wlen = int(WINDOW_SEC * frame_rate)
    cand = _lag_range(wlen, frame_rate)
    S = np.zeros((len(starts), cand.size))
    ACs = []
    for i, a in enumerate(starts):
        sl = env[int(a * frame_rate): int(a * frame_rate) + wlen]
        if sl.size < int(frame_rate * 4):
            S[i] = 1.0 / cand.size
            ACs.append(None)
            continue
        ac = _autocorr(sl)
        ACs.append(ac)
        c, sc = _lag_scores(ac, frame_rate)
        sc = np.pad(sc, (0, cand.size - sc.size))
        S[i] = sc / max(sc.sum(), 1e-12)
    logS = np.log(S + 1e-6)
    bpm_bins = 60.0 * frame_rate / cand
    trans = TEMPO_CHANGE_PENALTY * np.abs(np.log2(bpm_bins[:, None] / bpm_bins[None, :]))
    # Viterbi (maximise sum of log scores minus change cost)
    dp = logS[0].copy()
    bp = np.zeros((len(starts), cand.size), dtype=np.int64)
    for i in range(1, len(starts)):
        cost = dp[None, :] - trans * 10.0   # x10: log scores span a few units, keep changes deliberate
        bp[i] = np.argmax(cost, axis=1)
        dp = logS[i] + np.max(cost, axis=1)
    path = np.zeros(len(starts), dtype=np.int64)
    path[-1] = int(np.argmax(dp))
    for i in range(len(starts) - 1, 0, -1):
        path[i - 1] = bp[i, path[i]]

    # Each hop interval takes the tempo of the window centred on it.
    centres = [a + WINDOW_SEC / 2.0 for a in starts]
    edges = [0.0] + [(centres[i] + centres[i + 1]) / 2.0 for i in range(len(centres) - 1)] + [dur]
    segs: List[TempoSegment] = []
    for i, (s_, e_) in enumerate(zip(edges[:-1], edges[1:])):
        if segs and path[i] == path[i - 1]:
            segs[-1].end = e_
        else:
            segs.append(TempoSegment(s_, e_, 0.0, 0.0))
    # Refine each segment's tempo on its own envelope slice, searching near the Viterbi bin.
    k = 0
    for sg in segs:
        sl = env[int(sg.start * frame_rate): int(sg.end * frame_rate)]
        while k < len(starts) and centres[k] < sg.start:
            k += 1
        lag0 = int(cand[path[min(k, len(path) - 1)]])
        if sl.size >= int(frame_rate * 4):
            ac = _autocorr(sl)
            lag = _refine_lag(ac, lag0, frame_rate)
            sg.confidence = float(ac[int(round(lag))] if int(round(lag)) < ac.size else 0.0)
        else:
            lag = float(lag0)
        sg.bpm = _comb_refine(sl, frame_rate, 60.0 * frame_rate / lag)
    # Merge neighbours that ended up within the same tempo.
    merged: List[TempoSegment] = []
    for sg in segs:
        if merged and abs(merged[-1].bpm - sg.bpm) / merged[-1].bpm < TEMPO_MERGE_FRAC:
            p = merged[-1]
            w0, w1 = p.end - p.start, sg.end - sg.start
            p.bpm = (p.bpm * w0 + sg.bpm * w1) / (w0 + w1)
            p.confidence = (p.confidence * w0 + sg.confidence * w1) / (w0 + w1)
            p.end = sg.end
        else:
            merged.append(sg)
    return merged


# ---------------------------------------------------------------------------
# Beat tracking (Ellis 2007) with a per-frame period
# ---------------------------------------------------------------------------

def _period_frames(segs: Sequence[TempoSegment], n: int, frame_rate: float) -> np.ndarray:
    per = np.zeros(n)
    for i in range(n):
        t = i / frame_rate
        bpm = segs[-1].bpm
        for s in segs:
            if s.start <= t < s.end:
                bpm = s.bpm
                break
        per[i] = 60.0 * frame_rate / bpm
    return per


def _track(env: np.ndarray, period: np.ndarray, start: int, end: int) -> List[int]:
    """Dynamic programming beat tracker over env[start:end]."""
    seg = env[start:end]
    n = seg.size
    if n < 4:
        return []
    per = period[start:end]
    cum = np.zeros(n)
    back = np.full(n, -1, dtype=np.int64)
    for t in range(n):
        T = per[t]
        lo = max(0, int(t - 2.0 * T))
        hi = int(t - 0.5 * T)
        if hi < lo or hi < 0:
            cum[t] = seg[t]
            continue
        prev = np.arange(lo, hi + 1)
        pen = -DP_TIGHTNESS * np.log((t - prev) / T) ** 2
        cand = cum[prev] + pen
        j = int(np.argmax(cand))
        if cand[j] > 0.0:
            cum[t] = seg[t] + cand[j]
            back[t] = prev[j]
        else:
            cum[t] = seg[t]
    # Start backtracking at the best local maximum in the last beat period of the segment.
    tail = max(0, n - int(per[-1]))
    k = tail + int(np.argmax(cum[tail:]))
    out = [k]
    while back[k] >= 0:
        k = int(back[k])
        out.append(k)
    return [start + i for i in reversed(out)]


def _refine(beats_f: Sequence[int], env: np.ndarray, frame_rate: float) -> np.ndarray:
    """Beat times in seconds, with sub-frame parabolic refinement on the envelope."""
    out = []
    for b in beats_f:
        t = float(b)
        if 1 <= b < env.size - 1:
            y0, y1, y2 = env[b - 1], env[b], env[b + 1]
            den = y0 - 2 * y1 + y2
            if den < -1e-9:
                t += float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5))
        out.append(t / frame_rate)
    return np.asarray(out)


def _bar_length(strength: np.ndarray, default: int = 4) -> int:
    """Beats per bar from the autocorrelation of beat-synchronous onset strength at lags 3..7.
    `default` (4) wins unless another length beats it by BAR_MARGIN."""
    if strength.size < 24:
        return default
    st = strength - strength.mean()
    den = float((st * st).mean())
    if den < 1e-12:
        return default
    ac = {l: float((st[:-l] * st[l:]).mean() / den) for l in range(3, 8)}
    best = max(ac, key=ac.get)
    return best if ac[best] > ac[default] + BAR_MARGIN else default


#: A bar length other than 4 must beat 4 by this much in beat-synchronous autocorrelation.
BAR_MARGIN = 0.15


def _downbeats(beats: np.ndarray, low: np.ndarray, env: np.ndarray, frame_rate: float,
               bars: Optional[int], breaks: Sequence[float]) -> Tuple[np.ndarray, List[Tuple[float, int]]]:
    """Per run of beats between `breaks` (section boundaries): choose the bar length (unless
    given) and the phase with the strongest mean low-band onset strength. Returns the downbeat
    times and [(run_start, beats_per_bar)]."""
    if beats.size == 0:
        return beats, []
    idx = np.clip(np.round(beats * frame_rate).astype(int), 0, low.size - 1)
    # max within +-1 frame tolerates small offsets between the tracked beat and the envelope peak
    s_low = np.array([low[max(0, i - 1): i + 2].max() for i in idx])
    s_all = np.array([env[max(0, i - 1): i + 2].max() for i in idx])
    strength = s_low / max(s_low.std(), 1e-9) + s_all / max(s_all.std(), 1e-9)
    edges = [-np.inf, *sorted(breaks), np.inf]
    out: List[float] = []
    meters: List[Tuple[float, int]] = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = np.where((beats >= a) & (beats < b))[0]
        if m.size == 0:
            continue
        nb = bars or _bar_length(strength[m])
        best_phase, best = 0, -1e9
        for p in range(nb):
            sel = strength[m[p::nb]]
            v = float(sel.mean()) if sel.size else -1e9
            if v > best:
                best, best_phase = v, p
        out.extend(beats[m[best_phase::nb]].tolist())
        meters.append((float(beats[m[0]]), nb))
    return np.asarray(out), meters


def beat_grid(wav_path, sections: Optional[Sequence[float]] = None,
              beats_per_bar: Optional[int] = None) -> BeatGrid:
    """Detect tempo, beats, downbeats and onsets of an audio file.

    `sections` are optional boundary times in seconds (for example the starts of the crossfaded
    score movements). Tempo is estimated and the beat tracker is restarted inside each section,
    so a tempo change at a boundary is followed exactly. Without sections a sliding window
    follows tempo drift."""
    x, sr = _load_mono(Path(wav_path))
    return beat_grid_from_samples(x, sr, sections, beats_per_bar)


def beat_grid_from_samples(x: np.ndarray, sr: int, sections: Optional[Sequence[float]] = None,
                           beats_per_bar: Optional[int] = None) -> BeatGrid:
    from scipy.signal import find_peaks
    env, low, fr = onset_envelope(x, sr)
    dur = len(x) / float(sr)
    segs = _tempo_regions(env, fr, sections)
    period = _period_frames(segs, env.size, fr)
    breaks = sorted({s.start for s in segs if s.start > 0.0}) if (sections or len(segs) > 1) else []
    bounds = [0] + [int(round(b * fr)) for b in breaks] + [env.size]
    frames: List[int] = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        frames.extend(_track(env, period, a, b))
    beats = _refine(frames, env, fr)
    db_breaks = [float(b) for b in sections] if sections else []
    # Bar length and phase are re-estimated per tempo segment so each movement gets its own meter.
    db_breaks = sorted({*db_breaks, *[sg.start for sg in segs if sg.start > 0.0]})
    downbeats, meters = _downbeats(beats, low, env, fr, beats_per_bar, db_breaks)

    # Onset peaks: local maxima above a floor, at least 60 ms apart.
    pk, _ = find_peaks(env, height=0.5, distance=max(1, int(0.06 * fr)))
    onset_times = pk / fr
    onset_strengths = env[pk] if pk.size else np.zeros(0)
    return BeatGrid(duration=dur, frame_rate=fr, tempos=segs, beats=beats, downbeats=downbeats,
                    onset_times=onset_times, onset_strengths=onset_strengths, envelope=env,
                    meters=meters)


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def beat_onset_alignment(grid: BeatGrid) -> dict:
    """Numeric alignment diagnostics: strength of the envelope at beats vs elsewhere, the share
    of beats that have an onset peak within 50 ms, and inter-beat interval spread per segment."""
    env, fr = grid.envelope, grid.frame_rate
    idx = np.clip(np.round(grid.beats * fr).astype(int), 0, env.size - 1)
    at_beats = np.array([env[max(0, i - 2): i + 3].max() for i in idx]) if idx.size else np.zeros(0)
    near = 0
    if grid.onset_times.size and grid.beats.size:
        pos = np.searchsorted(grid.onset_times, grid.beats)
        for b, p in zip(grid.beats, pos):
            d = min(abs(grid.onset_times[min(p, len(grid.onset_times) - 1)] - b),
                    abs(grid.onset_times[max(p - 1, 0)] - b))
            near += d <= 0.05
    ibi = np.diff(grid.beats)
    return {
        "n_beats": int(grid.beats.size),
        "mean_env_at_beats": float(at_beats.mean()) if at_beats.size else 0.0,
        "mean_env_overall": float(env.mean()),
        "beat_with_onset_within_50ms": float(near / max(grid.beats.size, 1)),
        "ibi_median_s": float(np.median(ibi)) if ibi.size else 0.0,
        "ibi_cv": float(ibi.std() / ibi.mean()) if ibi.size else 0.0,
    }


# ---------------------------------------------------------------------------
# Cut snapping
# ---------------------------------------------------------------------------

def _targets(grid: BeatGrid) -> Tuple[np.ndarray, np.ndarray]:
    """(times, tier penalty) sorted by time. A time that is both a downbeat and a beat keeps the
    lowest penalty."""
    times: List[float] = []
    pens: List[float] = []
    for t in grid.downbeats:
        times.append(float(t)); pens.append(TIER_PENALTY["downbeat"])
    db = set(np.round(grid.downbeats, 4).tolist())
    for t in grid.beats:
        if round(float(t), 4) not in db:
            times.append(float(t)); pens.append(TIER_PENALTY["beat"])
    if grid.onset_times.size:
        thr = np.percentile(grid.onset_strengths, STRONG_ONSET_PERCENTILE)
        for t, s in zip(grid.onset_times, grid.onset_strengths):
            if s >= thr:
                times.append(float(t)); pens.append(TIER_PENALTY["onset"])
    o = np.argsort(times)
    return np.asarray(times)[o], np.asarray(pens)[o]


def snap_cuts(cut_times: Sequence[float], grid: BeatGrid, max_shift: float = 0.15,
              protected: Sequence[float] = (), min_shot: float = 1.4,
              protect_tol: float = 1e-3) -> List[float]:
    """Move each cut to the best nearby musical event.

    cut_times  ascending times of the boundaries between shots (first and last edges of the
               timeline may be included; if they are in `protected` they stay put).
    protected  times that must not move (chapter and movement boundaries). A cut within
               `protect_tol` seconds of a protected time is protected.
    max_shift  largest allowed movement in seconds.
    min_shot   no neighbouring pair of output cuts may be closer than min(min_shot, their
               original spacing), so a snap never creates a shot shorter than `min_shot`.

    Candidates inside +-max_shift are downbeats, beats and strong onsets, ranked by
    |shift| plus a small tier penalty (TIER_PENALTY). Output order equals input order."""
    cuts = [float(c) for c in cut_times]
    n = len(cuts)
    if n == 0:
        return []
    prot = [float(p) for p in protected]
    is_prot = [any(abs(c - p) <= protect_tol for p in prot) for c in cuts]
    times, pens = _targets(grid)
    if times.size == 0:
        return cuts

    out = list(cuts)
    for i, c in enumerate(cuts):
        if is_prot[i]:
            continue
        lo, hi = np.searchsorted(times, [c - max_shift, c + max_shift + 1e-9])
        if hi <= lo:
            continue
        cost = np.abs(times[lo:hi] - c) + pens[lo:hi]
        out[i] = float(times[lo + int(np.argmin(cost))])

    def floor_gap(a: int, b: int) -> float:
        return min(min_shot, cuts[b] - cuts[a])

    # Repair: undo snaps that shorten a shot below what is allowed or break the order.
    for _ in range(n + 2):
        bad = False
        for i in range(n - 1):
            if out[i + 1] - out[i] < floor_gap(i, i + 1) - 1e-9:
                bad = True
                # revert the movable cut with the larger shift first
                cand = [j for j in (i, i + 1) if not is_prot[j] and out[j] != cuts[j]]
                if not cand:
                    continue
                j = max(cand, key=lambda k: abs(out[k] - cuts[k]))
                out[j] = cuts[j]
        if not bad:
            break
    return out
