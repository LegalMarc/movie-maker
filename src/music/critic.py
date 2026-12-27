"""
Automatic music critic for ACE-Step candidates (D34).

A candidate is a rendered WAV for one cue. The critic measures how well it follows the cue's
target arc and whether it is usable, returns a score breakdown (each term 0..1) and a weighted
total, and hard-rejects anything with singing/speech, clipping, or too little music.

Everything except the vocal check works on a numpy array, so it is unit-testable on synthetic
signals. The vocal check uses SoundAnalysis (SNClassifySoundRequest) through helpers from
src/audio/ambience.py and is skipped (flagged) when SoundAnalysis is not importable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .cue_sheet import Cue

ANALYSIS_SR = 22050
ENV_HOP_SEC = 0.25
ENV_WIN_SEC = 1.0
SILENCE_DB = -50.0

WEIGHTS: Dict[str, float] = {
    "density": 0.25,   # D36: textural density (onsets, percussive ratio, bandwidth, low end, bands) follows the arc
    "arc": 0.15,       # RMS envelope correlation and dynamic range against the target arc
    "peak": 0.10,      # where the loudest passage lands vs where the arc wants it
    "tempo": 0.15,     # pulse strength at the requested bpm
    "onsets": 0.05,    # busier where the arc is higher
    "fullness": 0.05,  # no thin, band-limited renders
    "movement": 0.05,  # brightness follows energy
    "dead_air": 0.10,  # no internal holes
    "reach": 0.10,     # the music fills the required length
}
DEAD_WIN_SEC, DEAD_HOP_SEC = 0.25, 0.125  # fine envelope: a 1 s dropout must not be averaged away
STRICT_KINDS = ("cold_open", "reprise")  # montage cues: any internal dropout is a reject
STRICT_GAP_SEC = 0.9
LOOSE_GAP_SEC = 4.0

VOCAL_LABELS = (
    "singing", "speech", "humming", "choir_singing", "rapping", "whispering", "chant", "shout",
    "yodeling", "male_singing", "female_singing", "child_singing", "conversation", "narration_monologue",
    "laughter", "crowd",
)
VOCAL_CONF = 0.45
VOCAL_MAX_FRACTION = 0.04
CLIP_LEVEL = 0.995
CLIP_MAX_FRACTION = 1e-3


@dataclass
class SegmentRow:
    tag: str
    t0: float
    t1: float
    target_energy: float
    level_db: float  # mean smoothed RMS dBFS in the segment
    onset_density: float  # onsets per second


@dataclass
class CriticReport:
    score: float = 0.0
    terms: Dict[str, float] = field(default_factory=dict)
    rejected: Optional[str] = None
    metrics: Dict[str, float] = field(default_factory=dict)
    segments: List[SegmentRow] = field(default_factory=list)
    vocal: Dict[str, float] = field(default_factory=dict)
    # dense arrays for plotting
    env_times: List[float] = field(default_factory=list)
    env_db: List[float] = field(default_factory=list)
    target: List[float] = field(default_factory=list)
    dens_t: List[float] = field(default_factory=list)
    dens: List[float] = field(default_factory=list)
    dens_target: List[float] = field(default_factory=list)

    @staticmethod
    def from_dict(d: dict) -> "CriticReport":
        r = CriticReport(score=d["score"], terms=d["terms"], rejected=d["rejected"], metrics=d["metrics"],
                         segments=[SegmentRow(**x) for x in d["segments"]], vocal=d["vocal"])
        for k in ("env_times", "env_db", "target", "dens_t", "dens", "dens_target"):
            setattr(r, k, d.get(k, []))
        return r

    def to_dict(self, arrays: bool = False) -> dict:
        d = asdict(self)
        if not arrays:
            for k in ("env_times", "env_db", "target", "dens_t", "dens", "dens_target"):
                d.pop(k)
        return d

    def table(self) -> str:
        lines = ["term         value  weight  contribution"]
        for k, w in WEIGHTS.items():
            v = self.terms.get(k, 0.0)
            lines.append(f"{k:<11} {v:6.3f}  {w:5.2f}  {v*w:6.3f}")
        lines.append(f"total        {self.score:6.3f}   " + (f"REJECTED: {self.rejected}" if self.rejected else "ok"))
        return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# loading and low-level features
# ---------------------------------------------------------------------------------------------


def load_audio(path: Path) -> Tuple[np.ndarray, int]:
    import soundfile as sf

    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return x, sr


def to_mono_analysis(x: np.ndarray, sr: int) -> np.ndarray:
    from math import gcd
    from scipy.signal import resample_poly

    m = x.mean(axis=1) if x.ndim > 1 else x
    if sr != ANALYSIS_SR:
        g = gcd(sr, ANALYSIS_SR)
        m = resample_poly(m, ANALYSIS_SR // g, sr // g)
    return m.astype(np.float32)


def rms_envelope(m: np.ndarray, sr: int = ANALYSIS_SR, win: float = ENV_WIN_SEC, hop: float = ENV_HOP_SEC) -> Tuple[np.ndarray, np.ndarray]:
    """(times_of_window_centres, rms_dbfs)."""
    w, h = int(win * sr), int(hop * sr)
    if m.size < w:
        w = max(1, m.size)
    n = max(1, 1 + (m.size - w) // h)
    c = np.concatenate([[0.0], np.cumsum(m.astype(np.float64) ** 2)])
    starts = np.arange(n) * h
    ms = (c[starts + w] - c[starts]) / w
    db = 10 * np.log10(np.maximum(ms, 1e-12))
    t = (starts + w / 2) / sr
    return t, db


def _smooth(y: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or y.size < 3:
        return y
    pad = np.pad(y, (k, k), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="same")[k:-k]


def trailing_silence_cut(m: np.ndarray, sr: int, threshold_db: float = SILENCE_DB, block_sec: float = 0.25) -> int:
    """Index (samples) just past the last block whose RMS exceeds threshold_db."""
    blk = max(1, int(block_sec * sr))
    n = m.size // blk
    if n == 0:
        return m.size
    x = m[: n * blk].astype(np.float64).reshape(n, blk)
    db = 10 * np.log10(np.maximum((x * x).mean(axis=1), 1e-12))
    loud = np.nonzero(db > threshold_db)[0]
    if loud.size == 0:
        return 0
    return (int(loud[-1]) + 1) * blk


def onset_strength(m: np.ndarray, sr: int = ANALYSIS_SR, nfft: int = 1024, hop: int = 256) -> Tuple[np.ndarray, float]:
    """Log-magnitude spectral flux. Returns (flux per frame, frame rate in Hz)."""
    from scipy.signal import stft

    _, _, Z = stft(m, fs=sr, nperseg=nfft, noverlap=nfft - hop, boundary=None, padded=False)
    mag = np.log1p(20.0 * np.abs(Z))
    d = np.diff(mag, axis=1)
    flux = np.maximum(d, 0).sum(axis=0)
    flux = np.concatenate([[0.0], flux])
    # remove slow trend
    k = int(0.4 * sr / hop)
    flux = np.maximum(flux - _smooth(flux, k), 0)
    return flux, sr / hop


def pick_onsets(flux: np.ndarray, fps: float, min_gap_sec: float = 0.08) -> np.ndarray:
    """Frame indices of local maxima above an adaptive threshold."""
    if flux.size < 5:
        return np.array([], dtype=int)
    thr = _smooth(flux, int(0.5 * fps)) * 1.3 + 0.2 * flux.std()
    gap = max(1, int(min_gap_sec * fps))
    idx = []
    for i in range(1, flux.size - 1):
        if flux[i] > thr[i] and flux[i] >= flux[i - 1] and flux[i] > flux[i + 1]:
            if not idx or i - idx[-1] >= gap:
                idx.append(i)
            elif flux[i] > flux[idx[-1]]:
                idx[-1] = i
    return np.array(idx, dtype=int)


# ---------------------------------------------------------------------------------------------
# tempo and beat phase
# ---------------------------------------------------------------------------------------------


def comb_strength(flux: np.ndarray, fps: float, bpm: float, phase_steps: int = 24) -> Tuple[float, float]:
    """Best comb sum of the onset curve for a beat period, and the phase (sec of first beat)."""
    period = 60.0 / bpm * fps
    n = flux.size
    best, best_ph = -1.0, 0.0
    for s in range(phase_steps):
        ph = period * s / phase_steps
        pos = np.arange(ph, n - 1, period)
        lo = np.floor(pos).astype(int)
        fr = pos - lo
        val = flux[lo] * (1 - fr) + flux[np.minimum(lo + 1, n - 1)] * fr
        sc = val.mean()
        if sc > best:
            best, best_ph = sc, ph / fps
    return best, best_ph


def estimate_tempo(flux: np.ndarray, fps: float, lo: float = 55.0, hi: float = 190.0) -> float:
    """Unbiased tempo estimate (autocorrelation of the onset curve), no prior on the request."""
    f = flux - flux.mean()
    if f.std() < 1e-9:
        return 0.0
    n = f.size
    nfft = 1 << (2 * n - 1).bit_length()
    F = np.fft.rfft(f, nfft)
    ac = np.fft.irfft(F * np.conj(F))[:n]
    ac /= max(ac[0], 1e-12)
    lags = np.arange(n) / fps
    bpm = np.where(lags > 0, 60.0 / np.maximum(lags, 1e-9), 0)
    sel = (bpm >= lo) & (bpm <= hi)
    if not sel.any():
        return 0.0
    # sum the first harmonics so the beat period beats its sub-multiples
    cand = np.nonzero(sel)[0]
    score = []
    for i in cand:
        s = ac[i]
        for k in (2, 3, 4):
            j = i * k
            if j < n:
                s += 0.5 * ac[j]
        score.append(s)
    return float(bpm[cand[int(np.argmax(score))]])


def tempo_report(m: np.ndarray, requested_bpm: float, sr: int = ANALYSIS_SR, beats_per_bar: int = 4) -> Dict[str, float]:
    """Estimated tempo, effective bpm near the request, pulse clarity, beat/downbeat phase."""
    flux, fps = onset_strength(m, sr)
    est = estimate_tempo(flux, fps)
    # refine around the request: the comb is sharp so a 0.1 bpm scan finds the true local tempo
    cands = np.arange(requested_bpm * 0.94, requested_bpm * 1.06, 0.1)
    combs = [comb_strength(flux, fps, b, phase_steps=12)[0] for b in cands]
    bi = int(np.argmax(combs))
    bpm_eff = float(cands[bi])
    comb, phase = comb_strength(flux, fps, bpm_eff, phase_steps=48)
    # compare against the pulse at off-grid periods to get a clarity ratio
    off = [comb_strength(flux, fps, bpm_eff * r, phase_steps=12)[0] for r in (0.8, 0.9, 1.1, 1.25)]
    clarity = comb / max(np.mean(off), 1e-9)
    # downbeat: the beat of the bar whose onsets are strongest
    beat = 60.0 / bpm_eff
    pos = phase + beat * np.arange(int((flux.size / fps - phase) / beat))
    idx = np.minimum((pos * fps).astype(int), flux.size - 1)
    vals = flux[idx]
    sums = [vals[k::beats_per_bar].mean() if vals[k::beats_per_bar].size else 0.0 for k in range(beats_per_bar)]
    down = int(np.argmax(sums))
    downbeat_phase = phase + down * beat
    return {
        "tempo_est": est, "bpm_eff": bpm_eff, "pulse_clarity": float(clarity),
        "beat_phase_sec": float(phase), "downbeat_phase_sec": float(downbeat_phase),
    }


def tempo_score(rep: Dict[str, float], requested_bpm: float, tol: float = 0.035) -> float:
    """1.0 when the effective tempo is within tol of the request and the pulse is clear."""
    dev = abs(rep["bpm_eff"] - requested_bpm) / requested_bpm
    s_dev = max(0.0, 1.0 - max(0.0, dev - tol) / 0.03)
    s_clear = min(1.0, max(0.0, (rep["pulse_clarity"] - 1.0) / 0.6))
    est = rep["tempo_est"]
    octave_ok = est > 0 and any(abs(est / requested_bpm - r) < 0.04 for r in (1.0, 2.0, 0.5, 1.5, 2 / 3))
    return float(0.5 * s_dev + 0.35 * s_clear + 0.15 * (1.0 if octave_ok else 0.0))


# ---------------------------------------------------------------------------------------------
# arc terms
# ---------------------------------------------------------------------------------------------


def arc_scores(env_t: np.ndarray, env_db: np.ndarray, cue_dur: float, cue: Cue) -> Dict[str, float]:
    sel = env_t <= cue_dur
    t, db = env_t[sel], env_db[sel]
    if t.size < 6:
        return {"arc": 0.0, "peak": 0.0, "corr": 0.0, "range_ratio": 0.0, "peak_err_sec": cue_dur}
    k = max(1, int(round(1.5 / ENV_HOP_SEC)))
    dbs = _smooth(np.maximum(db, -70), k)
    tgt = np.array(cue.target_curve(t, smooth_sec=1.5))
    if tgt.std() < 1e-6 or dbs.std() < 1e-6:
        corr = 1.0 if tgt.std() < 1e-6 and (dbs.max() - dbs.min()) < 6 else 0.0
    else:
        corr = float(np.corrcoef(tgt, dbs)[0, 1])
    t_range = float(np.percentile(tgt, 95) - np.percentile(tgt, 5))
    o_range = float(np.percentile(dbs, 95) - np.percentile(dbs, 5))
    ratio = 1.0 if t_range < 0.5 else min(1.0, o_range / (1.6 * t_range))
    arc = 0.7 * max(0.0, corr) + 0.3 * ratio
    # peak placement
    want = t[tgt >= tgt.max() - 0.5]
    t_peak = float(t[int(np.argmax(dbs))])
    err = float(np.min(np.abs(want - t_peak))) if want.size else 0.0
    if want.size and want.min() <= t_peak <= want.max():
        err = 0.0
    peak = max(0.0, 1.0 - err / max(1e-6, 0.25 * cue_dur))
    return {"arc": float(arc), "peak": float(peak), "corr": corr, "range_ratio": float(ratio), "peak_err_sec": err}


def onset_terms(onset_times: np.ndarray, cue: Cue) -> Tuple[float, List[float]]:
    """Onset density per arc segment and a score for 'busier where the arc is higher'."""
    dens, en = [], []
    for a, b, p in cue.segment_spans():
        n = int(((onset_times >= a) & (onset_times < b)).sum())
        dens.append(n / max(b - a, 1e-6))
        en.append(p.energy)
    en_a, d_a = np.array(en), np.array(dens)
    if en_a.max() - en_a.min() < 1.0 or len(en_a) < 2:
        return 1.0, dens
    hi = d_a[en_a >= en_a.mean()].mean() if (en_a >= en_a.mean()).any() else 0.0
    lo = d_a[en_a < en_a.mean()].mean() if (en_a < en_a.mean()).any() else hi
    ratio = (hi + 0.5) / (lo + 0.5)
    return float(min(1.0, max(0.0, 0.5 + 0.5 * math.tanh(2.0 * math.log(ratio)) + 0.1))), dens


BANDS = [(40, 120), (120, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000)]


def spectral_terms(m: np.ndarray, cue: Cue, sr: int = ANALYSIS_SR) -> Dict[str, float]:
    from scipy.signal import stft

    nfft = 2048
    f, t, Z = stft(m, fs=sr, nperseg=nfft, noverlap=nfft // 2, boundary=None, padded=False)
    P = np.abs(Z) ** 2
    band_e = []
    for lo, hi in BANDS:
        sel = (f >= lo) & (f < hi)
        band_e.append(P[sel].sum(axis=0))
    band_e = np.array(band_e)  # (nb, nt)
    mean_db = 10 * np.log10(np.maximum(band_e.mean(axis=1), 1e-12))
    # fullness: bands within 32 dB of the loudest band (octave bands naturally tilt, so be lenient)
    full = float(np.mean(mean_db >= mean_db.max() - 32.0))
    low_share = float(band_e[:2].sum() / max(band_e.sum(), 1e-12))
    full = full * (1.0 if low_share >= 0.02 else 0.7)
    cen = (f[:, None] * P).sum(axis=0) / np.maximum(P.sum(axis=0), 1e-12)
    k = max(1, int(round(1.5 / (nfft / 2 / sr))))
    cen_s = _smooth(cen, k)
    rel = float(cen_s.std() / max(cen_s.mean(), 1.0))
    move = min(1.0, rel / 0.12)
    tt = np.minimum(t, cue.duration_sec)
    tgt = np.array(cue.target_curve(tt, smooth_sec=1.5))
    sel = t <= cue.duration_sec
    corr = 0.0
    if sel.sum() > 6 and tgt[sel].std() > 1e-6 and cen_s[sel].std() > 1e-6:
        corr = float(np.corrcoef(tgt[sel], cen_s[sel])[0, 1])
    movement = 0.5 * move + 0.5 * max(0.0, corr)
    return {"fullness": full, "movement": float(movement), "centroid_mean_hz": float(cen_s.mean()), "centroid_corr": corr, "low_share": low_share}


def dead_air(env_t: np.ndarray, env_db: np.ndarray, upto: float, floor_db: float = -45.0, rel_db: float = 18.0, hop: float = DEAD_HOP_SEC) -> Tuple[float, float]:
    """(score, longest quiet stretch in seconds) inside [0, upto].

    Quiet means below ``floor_db`` or ``rel_db`` under the cue's median level: a rendered dropout
    is a hole even when it is not near digital silence (renders are peak-normalised)."""
    sel = env_t <= upto
    db = env_db[sel]
    if db.size == 0:
        return 0.0, 0.0
    thr = max(floor_db, float(np.median(db)) - rel_db)
    q = db < thr
    best = cur = 0
    for v in q:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    gap = best * hop
    return float(1.0 - min(1.0, max(0.0, gap - 0.75) / 2.5)), gap



# ---------------------------------------------------------------------------------------------
# textural density (D36): measured on the raw, un-ridden render
# ---------------------------------------------------------------------------------------------

DENSITY_WEIGHTS = {"onset": 0.25, "perc": 0.20, "bandwidth": 0.15, "low": 0.10, "bands": 0.15, "flatness": 0.15}
DENSITY_WIN_SEC = 1.0
DENSITY_HOP_SEC = 0.5


def hpss_masks(mag: np.ndarray, harm_frames: int = 17, perc_bins: int = 17) -> Tuple[np.ndarray, np.ndarray]:
    """Median-filter HPSS (Fitzgerald 2010): harmonic = median across time, percussive = median
    across frequency, soft (Wiener, power 2) masks. ``mag`` is (freq, time)."""
    from scipy.ndimage import median_filter

    H = median_filter(mag, size=(1, harm_frames), mode="nearest")
    P = median_filter(mag, size=(perc_bins, 1), mode="nearest")
    h2, p2 = H ** 2, P ** 2
    tot = h2 + p2 + 1e-12
    return h2 / tot, p2 / tot


def density_features(m: np.ndarray, sr: int = ANALYSIS_SR, nfft: int = 1024, hop: int = 512) -> Dict[str, np.ndarray]:
    """Per-window texture features of a mono signal, on a DENSITY_HOP_SEC grid. Returns arrays
    ``t, onset, perc, bandwidth, low, bands, flatness`` (raw units) plus the composite ``density``
    (0..1, each feature rank-normalised over the signal so only the SHAPE of the texture matters,
    not the loudness)."""
    from scipy.signal import stft

    f, t, Z = stft(m, fs=sr, nperseg=nfft, noverlap=nfft - hop, boundary=None, padded=False)
    mag = np.abs(Z)
    mh, mp = hpss_masks(mag)
    P = mag ** 2
    Pp, Ph = P * mp, P * mh
    # per-frame features
    tot = P.sum(axis=0) + 1e-12
    cen = (f[:, None] * P).sum(axis=0) / tot
    bw = np.sqrt((((f[:, None] - cen[None, :]) ** 2) * P).sum(axis=0) / tot)
    geo = np.exp(np.mean(np.log(P + 1e-12), axis=0))
    flat = geo / (P.mean(axis=0) + 1e-12)
    low = P[f < 150].sum(axis=0) / tot
    perc = Pp.sum(axis=0) / (Pp.sum(axis=0) + Ph.sum(axis=0) + 1e-12)
    logm = np.log1p(20.0 * mag)
    flux = np.concatenate([[0.0], np.maximum(np.diff(logm, axis=1), 0).sum(axis=0)])
    flux = flux / (logm.sum(axis=0) + 1e-9)  # level-independent
    # active octave bands: bands within 35 dB of the frame's total power (level independent)
    band_p = np.array([P[(f >= lo) & (f < hi)].sum(axis=0) for lo, hi in BANDS])
    band_active = (10 * np.log10((band_p + 1e-15) / (tot[None, :])) > -35.0).sum(axis=0).astype(float)
    # aggregate to windows
    fps = sr / hop
    w, h = int(DENSITY_WIN_SEC * fps), int(DENSITY_HOP_SEC * fps)
    n = max(1, 1 + (t.size - w) // h)
    out = {k: np.zeros(n) for k in ("onset", "perc", "bandwidth", "low", "bands", "flatness")}
    src = {"onset": flux, "perc": perc, "bandwidth": bw, "low": low, "bands": band_active, "flatness": flat}
    for i in range(n):
        for k, v in src.items():
            out[k][i] = v[i * h:i * h + w].mean()
    out["t"] = (np.arange(n) * h + w / 2) / fps + nfft / 2 / sr
    out["density"] = density_composite(out)
    return out


def _rank01(x: np.ndarray) -> np.ndarray:
    if x.size < 2:
        return np.zeros_like(x)
    r = np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(float)
    return r / (x.size - 1)


def density_composite(feats: Dict[str, np.ndarray]) -> np.ndarray:
    """Weighted mean of rank-normalised features. A feature that hardly varies over the signal
    (relative p10..p90 spread under 8 %, e.g. every window equally noisy) contributes in proportion
    to that spread, so a flat texture yields a flat curve instead of ranked noise."""
    acc = np.zeros_like(feats["onset"])
    tot = 0.0
    for k, w in DENSITY_WEIGHTS.items():
        x = feats[k]
        spread = float((np.percentile(x, 90) - np.percentile(x, 10)) / (abs(np.median(x)) + 1e-9))
        sig = min(1.0, spread / 0.08)
        acc += w * (0.5 + sig * (_rank01(x) - 0.5))
        tot += w
    return acc / tot


def density_report(m: np.ndarray, cue: Cue, lead_sec: float = 0.0, sr: int = ANALYSIS_SR) -> Dict[str, object]:
    """Density curve vs the cue's target arc. ``m`` starts at the cue start (pre-roll already cut)."""
    ft = density_features(m, sr)
    t = ft["t"]
    sel = t <= cue.duration_sec
    tgt = np.array(cue.target_curve(np.clip(t[sel], 0, cue.duration_sec), smooth_sec=1.5))
    d = _smooth(ft["density"][sel], max(1, int(round(3.0 / DENSITY_HOP_SEC))))
    corr = float(np.corrcoef(tgt, d)[0, 1]) if tgt.std() > 1e-6 and d.std() > 0.02 else 0.0
    # contrast: density at the peak region minus density at the quietest region, in rank units
    hi = d[tgt >= tgt.max() - 0.75].mean() if (tgt >= tgt.max() - 0.75).any() else d.max()
    lo = d[tgt <= tgt.min() + 0.75].mean() if (tgt <= tgt.min() + 0.75).any() else d.min()
    return {"t": t[sel].tolist(), "density": d.tolist(), "target": tgt.tolist(), "corr": corr,
            "contrast": float(hi - lo), "features": {k: ft[k][sel].tolist() for k in ("onset", "perc", "bandwidth", "low", "bands", "flatness")}}

# ---------------------------------------------------------------------------------------------
# vocals (SoundAnalysis)
# ---------------------------------------------------------------------------------------------


def vocal_report(path: Path, cache_dir: Optional[Path] = None) -> Dict[str, float]:
    """Fraction of 1 s windows with a vocal label above VOCAL_CONF, and the strongest label."""
    try:
        from src.audio.ambience import classify_file, classify_file_cached, soundanalysis_available
    except Exception:
        return {"available": 0.0}
    if not soundanalysis_available():
        return {"available": 0.0}
    try:
        rows = classify_file_cached(path, cache_dir) if cache_dir else classify_file(path)
    except Exception as e:  # pragma: no cover - platform dependent
        return {"available": 0.0, "error": hash(str(e)) % 1000}
    if not rows:
        return {"available": 1.0, "fraction": 0.0, "max": 0.0}
    vmax = []
    for _, labels in rows:
        vmax.append(max([labels.get(l, 0.0) for l in VOCAL_LABELS if l not in ("laughter", "crowd")] + [0.0]))
    v = np.array(vmax)
    return {"available": 1.0, "fraction": float((v >= VOCAL_CONF).mean()), "max": float(v.max())}


def label_summary(path: Path, cache_dir: Optional[Path] = None, top: int = 12) -> Dict[str, float]:
    """Mean confidence per SoundAnalysis label across windows (for the report)."""
    from src.audio.ambience import classify_file, classify_file_cached

    rows = classify_file_cached(path, cache_dir) if cache_dir else classify_file(path)
    acc: Dict[str, float] = {}
    for _, labels in rows:
        for k, v in labels.items():
            acc[k] = acc.get(k, 0.0) + v
    n = max(1, len(rows))
    return dict(sorted(((k, v / n) for k, v in acc.items()), key=lambda kv: -kv[1])[:top])


# ---------------------------------------------------------------------------------------------
# top level
# ---------------------------------------------------------------------------------------------


def analyze_signal(
    x: np.ndarray,
    sr: int,
    cue: Cue,
    need_sec: Optional[float] = None,
    vocals: Optional[Dict[str, float]] = None,
    weights: Optional[Dict[str, float]] = None,
    lead_sec: Optional[float] = None,
) -> CriticReport:
    """Score one candidate. ``x`` is (n,) or (n, ch) and starts with the cue's pre-roll
    (``lead_sec``, default ``cue.lead_sec``), which is sliced off before analysis. ``need_sec`` is
    the music length the assembly needs after the pre-roll; it defaults to the cue duration."""
    w = weights or WEIGHTS
    rep = CriticReport()
    need = need_sec if need_sec is not None else cue.duration_sec
    lead = cue.lead_sec if lead_sec is None else lead_sec
    if lead > 0:  # the pre-roll belongs to the previous cue's crossfade, not to this cue's arc
        x = x[int(round(lead * sr)):]
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    clip_frac = float(np.mean(np.abs(x) >= CLIP_LEVEL)) if x.size else 0.0
    m = to_mono_analysis(x, sr)
    cut = trailing_silence_cut(m, ANALYSIS_SR)
    music_sec = cut / ANALYSIS_SR
    rep.metrics.update({"peak": peak, "clip_fraction": clip_frac, "music_sec": music_sec, "total_sec": m.size / ANALYSIS_SR})
    t, db = rms_envelope(m)
    rep.env_times, rep.env_db = t.tolist(), db.tolist()
    rep.target = cue.target_curve(np.minimum(t, cue.duration_sec), smooth_sec=0.0)

    a = arc_scores(t, db, min(cue.duration_sec, music_sec), cue)
    rep.metrics.update({"arc_corr": a["corr"], "range_ratio": a["range_ratio"], "peak_err_sec": a["peak_err_sec"]})
    tr = tempo_report(m, cue.bpm, beats_per_bar=cue.timesignature)
    rep.metrics.update(tr)
    flux, fps = onset_strength(m)
    ons = pick_onsets(flux, fps) / fps
    o_score, dens = onset_terms(ons, cue)
    sp = spectral_terms(m, cue)
    rep.metrics.update({k: v for k, v in sp.items() if k not in ("fullness", "movement")})
    tf, dbf = rms_envelope(m, win=DEAD_WIN_SEC, hop=DEAD_HOP_SEC)
    da, gap = dead_air(tf, dbf, min(need, music_sec))
    rep.metrics["longest_quiet_sec"] = gap
    reach = 1.0 if music_sec >= need - 0.25 else max(0.0, 1.0 - (need - 0.25 - music_sec) / 6.0)
    if cue.ending == "cadence":  # the real cadence must land near the film end: too much music shifts the arc
        reach = min(reach, max(0.0, 1.0 - max(0.0, music_sec - need - 1.5) / 4.0))

    dr = density_report(m[: int(min(cue.duration_sec, music_sec) * ANALYSIS_SR)] if music_sec > 3 else m, cue)
    rep.dens_t, rep.dens, rep.dens_target = dr["t"], dr["density"], dr["target"]
    rep.metrics.update({"density_corr": dr["corr"], "density_contrast": dr["contrast"]})
    d_score = float(min(1.0, max(0.0, dr["corr"])) * 0.7 + min(1.0, max(0.0, dr["contrast"]) / 0.35) * 0.3)

    rep.terms = {
        "density": d_score, "arc": a["arc"], "peak": a["peak"], "tempo": tempo_score(tr, cue.bpm), "onsets": o_score,
        "fullness": sp["fullness"], "movement": sp["movement"], "dead_air": da, "reach": reach,
    }
    rep.score = float(sum(w[k] * rep.terms[k] for k in w))

    rows = []
    for (s0, s1, p), d in zip(cue.segment_spans(), dens):
        sel = (t >= s0) & (t < max(s1, s0 + ENV_HOP_SEC))
        lvl = float(db[sel].mean()) if sel.any() else float("nan")
        rows.append(SegmentRow(p.tag, s0, s1, p.energy, lvl, float(d)))
    rep.segments = rows

    if vocals:
        rep.vocal = dict(vocals)
        if vocals.get("available", 0.0) and vocals.get("fraction", 0.0) > VOCAL_MAX_FRACTION:
            rep.rejected = f"vocals/speech in {vocals['fraction']*100:.0f}% of windows (max conf {vocals['max']:.2f})"
    if clip_frac > CLIP_MAX_FRACTION:
        rep.rejected = rep.rejected or f"clipping ({clip_frac*100:.3f}% of samples)"
    strict = any(k in STRICT_KINDS for k in cue.kinds)
    if gap > (STRICT_GAP_SEC if strict else LOOSE_GAP_SEC):
        rep.rejected = rep.rejected or f"dropout of {gap:.1f}s inside the cue" + (" (montage cue)" if strict else "")
    if music_sec < need - 0.5:
        rep.rejected = rep.rejected or f"only {music_sec:.1f}s of music, need {need:.1f}s"
    return rep


def analyze_file(path: Path, cue: Cue, need_sec: Optional[float] = None, cache_dir: Optional[Path] = None, check_vocals: bool = True) -> CriticReport:
    x, sr = load_audio(Path(path))
    voc = vocal_report(Path(path), cache_dir) if check_vocals else None
    return analyze_signal(x, sr, cue, need_sec=need_sec, vocals=voc)


def weakest_segment(rep: CriticReport, cue: Cue, min_sec: float = 8.0) -> Optional[Tuple[float, float]]:
    """Time span of the arc region that follows its target worst, for repaint. None if fine.

    The envelope and target are standardised; the region with the largest mean absolute error
    over a window of at least ``min_sec`` is returned, snapped outward to bar lines."""
    t = np.array(rep.env_times)
    if t.size < 8:
        return None
    sel = t <= cue.duration_sec
    db = _smooth(np.maximum(np.array(rep.env_db)[sel], -70), 6)
    tg = np.array(cue.target_curve(t[sel], smooth_sec=1.5))
    if db.std() < 1e-6 or tg.std() < 1e-6:
        return None
    z = (db - db.mean()) / db.std() - (tg - tg.mean()) / tg.std()
    k = int(min_sec / ENV_HOP_SEC)
    if z.size <= k:
        return None
    err = np.convolve(np.abs(z), np.ones(k) / k, mode="valid")
    i = int(np.argmax(err))
    if err[i] < 0.55:
        return None
    a, b = float(t[sel][i]), float(t[sel][min(i + k, z.size - 1)])
    bar = cue.bar_sec
    a = math.floor(a / bar) * bar
    b = min(cue.duration_sec, math.ceil(b / bar) * bar)
    return (a, b) if b - a >= bar else None
