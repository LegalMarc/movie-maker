"""Gentle post chain for cloned narration (no compression, no limiting beyond peak safety).

F5 output is band-limited (24 kHz model, nothing above 12 kHz) and can sound slightly dull next to a
real voice. The ``natural`` chain adds, in this order:

  1. de-ess: a split-band cut of 5 to 9 kHz that only engages on sibilant peaks (max 3 dB)
  2. presence: +2 dB peaking EQ at 4 kHz (Q 0.7, about 3 to 5 kHz)
  3. air: +2 dB high shelf at 9 kHz
  4. room: a very short synthetic room (decaying noise IR, RT60 0.25 s, pre-delay 6 ms) mixed at -28 dB wet
  5. peak safety: scale down only if the peak exceeds -1 dBFS

All filters are RBJ biquads applied with scipy; nothing is dynamic except the de-esser.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict

import numpy as np
from scipy import signal


@dataclass(frozen=True)
class Chain:
    presence_hz: float = 4000.0
    presence_db: float = 2.0
    presence_q: float = 0.7
    air_hz: float = 9000.0
    air_db: float = 2.0
    deess_lo_hz: float = 5000.0
    deess_hi_hz: float = 9000.0
    deess_threshold_db: float = -30.0   # sibilant band level above which it is reduced
    deess_max_cut_db: float = 3.0
    room_rt60_sec: float = 0.25
    room_wet_db: float = -28.0
    room_predelay_ms: float = 6.0
    peak_ceiling_db: float = -1.0


CHAINS: Dict[str, Chain] = {
    "natural": Chain(),
    # "lift": for livelier narration. No room, a modest presence (+1.5 dB at 3.5 kHz) and air (+1.5 dB at 9 kHz) lift, de-ess kept
    "lift": Chain(presence_hz=3500.0, presence_db=1.5, air_db=1.5, room_wet_db=-120.0),
}


def _peaking(f0: float, db: float, q: float, sr: int):
    a = 10 ** (db / 40)
    w = 2 * np.pi * f0 / sr
    al = np.sin(w) / (2 * q)
    b = [1 + al * a, -2 * np.cos(w), 1 - al * a]
    aa = [1 + al / a, -2 * np.cos(w), 1 - al / a]
    return np.array(b) / aa[0], np.array(aa) / aa[0]


def _highshelf(f0: float, db: float, sr: int):
    a = 10 ** (db / 40)
    w = 2 * np.pi * f0 / sr
    cw, sw = np.cos(w), np.sin(w)
    beta = 2 * np.sqrt(a) * sw / np.sqrt(2)  # shelf slope 1
    b = [a * ((a + 1) + (a - 1) * cw + beta), -2 * a * ((a - 1) + (a + 1) * cw), a * ((a + 1) + (a - 1) * cw - beta)]
    aa = [(a + 1) - (a - 1) * cw + beta, 2 * ((a - 1) - (a + 1) * cw), (a + 1) - (a - 1) * cw - beta]
    return np.array(b) / aa[0], np.array(aa) / aa[0]


def deess(x: np.ndarray, sr: int, c: Chain) -> np.ndarray:
    """Cut the sibilant band by up to ``deess_max_cut_db``, only where it is loud (5 ms attack, 60 ms release)."""
    hi = min(c.deess_hi_hz, sr / 2 * 0.95)
    sos = signal.butter(2, [c.deess_lo_hz, hi], btype="bandpass", fs=sr, output="sos")
    band = signal.sosfilt(sos, x)
    env = np.abs(band)
    att, rel = np.exp(-1 / (0.005 * sr)), np.exp(-1 / (0.06 * sr))
    sm = np.empty_like(env)
    prev = 0.0
    for i, v in enumerate(env):  # envelope follower
        prev = v + (att if v > prev else rel) * (prev - v)
        sm[i] = prev
    over_db = 20 * np.log10(sm + 1e-9) - c.deess_threshold_db
    cut_db = np.clip(over_db, 0, c.deess_max_cut_db)
    gain = 10 ** (-cut_db / 20)
    return x - band * (1 - gain)  # attenuate only the band


def room(x: np.ndarray, sr: int, c: Chain, seed: int = 7) -> np.ndarray:
    n = int(c.room_rt60_sec * sr)
    t = np.arange(n) / sr
    ir = np.random.default_rng(seed).standard_normal(n) * np.exp(-6.9 * t / c.room_rt60_sec)
    ir = np.concatenate([np.zeros(int(c.room_predelay_ms / 1000 * sr)), ir])
    ir /= np.sqrt(np.sum(ir ** 2))
    wet = signal.fftconvolve(x, ir)[: len(x)]
    return x + wet * 10 ** (c.room_wet_db / 20)


def apply_chain(x: np.ndarray, sr: int, chain: Chain = CHAINS["natural"]) -> np.ndarray:
    """Apply the chain to a mono float array. Returns the same length."""
    x = x.astype(np.float64)
    x = deess(x, sr, chain)
    b, a = _peaking(chain.presence_hz, chain.presence_db, chain.presence_q, sr)
    x = signal.lfilter(b, a, x)
    b, a = _highshelf(chain.air_hz, chain.air_db, sr)
    x = signal.lfilter(b, a, x)
    x = room(x, sr, chain)
    ceil = 10 ** (chain.peak_ceiling_db / 20)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > ceil:
        x = x * (ceil / peak)
    return x.astype(np.float32)


def describe(chain: Chain = CHAINS["natural"]) -> dict:
    return asdict(chain)
