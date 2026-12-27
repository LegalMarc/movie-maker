"""Arc shaper: gain riding that pulls a rendered cue's loudness contour toward its target arc.

ACE-Step follows structure tags only loosely, so a chosen candidate often has the right character
but a flatter contour than the cue sheet asks for. This is the same move a mixing engineer makes
on a score: ride the fader. The correction is the difference between the target arc (converted to
dB at ``DB_PER_STEP`` per energy step) and the measured 1 s RMS contour, clipped to ``max_db``,
smoothed over at least a bar so it never pumps, and applied only where the audio is audible. The
mean level of the cue is preserved, so cue-to-cue levelling stays with the level plan.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from .cue_sheet import Cue

SR = 48000
DB_PER_STEP = 2.4


def _env(m: np.ndarray, win: float = 1.0, hop: float = 0.25) -> Tuple[np.ndarray, np.ndarray]:
    w, h = int(win * SR), int(hop * SR)
    n = max(1, 1 + (m.size - w) // h)
    c = np.concatenate([[0.0], np.cumsum(m.astype(np.float64) ** 2)])
    starts = np.arange(n) * h
    ms = (c[starts + w] - c[starts]) / w
    return (starts + w / 2) / SR, 10 * np.log10(np.maximum(ms, 1e-12))


def ride_gain_db(x: np.ndarray, cue: Cue, strength: float = 1.0, max_db: float = 3.0, tail_guard_sec: float = 2.0) -> Tuple[np.ndarray, np.ndarray]:
    """(times in seconds from the start of ``x`` (pre-roll included), gain in dB)."""
    lead = cue.lead_sec
    m = x.mean(axis=1) if x.ndim > 1 else x
    t, db = _env(m)
    rel = t - lead
    tgt = np.array(cue.target_curve(np.clip(rel, 0, cue.duration_sec), smooth_sec=0.0)) * DB_PER_STEP
    body = (rel >= 0) & (rel <= cue.duration_sec - tail_guard_sec) & (db > -50)
    if body.sum() < 8:
        return t, np.zeros_like(t)
    off = float(np.median(db[body] - tgt[body]))
    raw = np.clip((tgt + off) - db, -max_db, max_db)
    raw[~(db > -50)] = 0.0
    # near the end of the cue the model's own fade-out is musical: do not fight it
    guard = rel > cue.duration_sec - tail_guard_sec
    raw[guard] = 0.0
    k = max(3, int(round(max(cue.bar_sec * 0.75, 1.5) / 0.25)))
    pad = np.pad(raw, (k, k), mode="edge")
    sm = np.convolve(pad, np.ones(k) / k, mode="same")[k:-k]
    # remove the net shift so the cue keeps its overall level
    sm = sm - float(np.average(sm[body]))
    return t, sm * strength


def ride_to_arc(x: np.ndarray, cue: Cue, strength: float = 1.0, max_db: float = 3.0) -> Tuple[np.ndarray, dict]:
    """Apply the riding gain to ``x`` (n, 2). Returns (audio, stats)."""
    t, g = ride_gain_db(x, cue, strength, max_db)
    n = x.shape[0]
    tt = np.arange(n) / SR
    gain = 10 ** (np.interp(tt, t, g) / 20.0)
    y = (x * gain[:, None]).astype("float32")
    body = (t >= cue.lead_sec) & (t <= cue.lead_sec + cue.duration_sec)
    return y, {"ride_min_db": float(g[body].min()) if body.any() else 0.0, "ride_max_db": float(g[body].max()) if body.any() else 0.0,
               "ride_mean_abs_db": float(np.abs(g[body]).mean()) if body.any() else 0.0}
