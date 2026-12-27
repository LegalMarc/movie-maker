"""ITU-R BS.1770 integrated loudness in numpy (48 kHz), plus small DSP helpers."""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter, sosfilt, butter

SAMPLE_RATE = 48000

# BS.1770-4 K-weighting biquads, valid at 48 kHz.
_K1_B = np.array([1.53512485958697, -2.69169618940638, 1.19839281085285])
_K1_A = np.array([1.0, -1.69065929318241, 0.73248077421585])
_K2_B = np.array([1.0, -2.0, 1.0])
_K2_A = np.array([1.0, -1.99004745483398, 0.99007225036621])


def _as_2d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x[:, None] if x.ndim == 1 else x


def k_weight(x: np.ndarray) -> np.ndarray:
    x = _as_2d(x)
    y = lfilter(_K1_B, _K1_A, x, axis=0)
    return lfilter(_K2_B, _K2_A, y, axis=0)


def integrated_lufs(x: np.ndarray, sr: int = SAMPLE_RATE) -> float:
    """Gated integrated loudness (LUFS). Returns -inf for silence / too-short input."""
    if sr != SAMPLE_RATE:
        raise ValueError("integrated_lufs expects 48 kHz audio")
    x = _as_2d(x)
    blk, hop = int(0.4 * sr), int(0.1 * sr)
    if x.shape[0] < blk:
        pad = np.zeros((blk - x.shape[0], x.shape[1]))
        x = np.concatenate([x, pad], axis=0)
    y = k_weight(x)
    sq = y * y
    csum = np.concatenate([np.zeros((1, sq.shape[1])), np.cumsum(sq, axis=0)], axis=0)
    starts = np.arange(0, sq.shape[0] - blk + 1, hop)
    ms = (csum[starts + blk] - csum[starts]) / blk  # (nblocks, channels)
    z = ms.sum(axis=1)  # channel weights are 1 for L/R
    with np.errstate(divide="ignore"):
        lk = -0.691 + 10 * np.log10(z)
    keep = lk > -70.0
    if not keep.any():
        return float("-inf")
    rel = -0.691 + 10 * np.log10(z[keep].mean()) - 10.0
    keep = lk > max(rel, -70.0)
    if not keep.any():
        return float("-inf")
    return float(-0.691 + 10 * np.log10(z[keep].mean()))


def gain_to_lufs(x: np.ndarray, target_lufs: float, max_gain_db: float = 40.0) -> np.ndarray:
    """Return x scaled so its integrated loudness is target_lufs (gain clamped)."""
    cur = integrated_lufs(x)
    if not np.isfinite(cur):
        return x
    g = float(np.clip(target_lufs - cur, -max_gain_db, max_gain_db))
    return (np.asarray(x) * (10 ** (g / 20))).astype(np.asarray(x).dtype, copy=False)


def db_to_gain(db):
    return 10.0 ** (np.asarray(db, dtype=np.float64) / 20.0)


def rms_dbfs(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return -120.0
    return float(10 * np.log10(max(np.mean(x * x), 1e-12)))


def highpass(x: np.ndarray, hz: float, sr: int = SAMPLE_RATE, order: int = 4) -> np.ndarray:
    sos = butter(order, hz, btype="highpass", fs=sr, output="sos")
    return sosfilt(sos, x, axis=0)


def high_shelf(x: np.ndarray, hz: float, gain_db: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """RBJ high-shelf biquad (S=1)."""
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * hz / sr
    cosw, sinw = np.cos(w0), np.sin(w0)
    alpha = sinw / 2 * np.sqrt(2.0)
    sA = 2 * np.sqrt(A) * alpha
    b0 = A * ((A + 1) + (A - 1) * cosw + sA)
    b1 = -2 * A * ((A - 1) + (A + 1) * cosw)
    b2 = A * ((A + 1) + (A - 1) * cosw - sA)
    a0 = (A + 1) - (A - 1) * cosw + sA
    a1 = 2 * ((A - 1) - (A + 1) * cosw)
    a2 = (A + 1) - (A - 1) * cosw - sA
    return lfilter([b0 / a0, b1 / a0, b2 / a0], [1, a1 / a0, a2 / a0], x, axis=0)
