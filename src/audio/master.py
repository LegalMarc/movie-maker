"""Broadcast master (plan D10, D19): linear gain to the loudness target, then an oversampled
true-peak limiter, verified with ffmpeg ebur128.

loudnorm's dynamic mode is deliberately not used: it pumps under dialogue. The mix is scaled by
one linear gain to -16 LUFS integrated and a 4x oversampled lookahead limiter catches the few
peaks that would exceed the true-peak ceiling (-1.0 dBTP). Loudness range is reported, not
forced: a memoir with music swells legitimately sits around 8 to 12 LU.
"""

from __future__ import annotations

import logging
import re
import subprocess
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import soundfile as sf
from scipy.ndimage import minimum_filter1d
from scipy.signal import resample_poly

logger = logging.getLogger(__name__)

TARGET_I = -16.0
TARGET_TP = -1.0
TARGET_LRA = 12.0
OVERSAMPLE = 4
LOOKAHEAD_SEC = 0.006


def _run(cmd) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True)


def measure(path: Path) -> Dict[str, float]:
    """Integrated loudness, LRA and true peak of a file via ffmpeg ebur128=peak=true."""
    r = _run(["ffmpeg", "-nostats", "-nostdin", "-i", str(path), "-af", "ebur128=peak=true", "-f", "null", "-"])
    txt = r.stderr
    tail = txt[txt.rfind("Summary:"):] if "Summary:" in txt else txt

    def grab(pattern: str) -> float:
        m = re.search(pattern, tail)
        if not m:
            raise RuntimeError(f"could not parse ebur128 output ({pattern}):\n{tail[-600:]}")
        return float(m.group(1))

    return {
        "I": grab(r"I:\s+(-?[\d.]+|-inf)\s+LUFS"),
        "LRA": grab(r"LRA:\s+(-?[\d.]+)\s+LU"),
        "TP": grab(r"Peak:\s+(-?[\d.]+|-inf)\s+dBFS"),
    }


def true_peak_limit(x: np.ndarray, ceiling_db: float, sr: int = 48000, chunk_sec: float = 10.0) -> np.ndarray:
    """Oversampled (4x) brick-wall lookahead limiter. x is float (n, ch). Chunks whose
    oversampled peak is already under the ceiling are returned bit-exact.

    The gain curve is min-filtered and Hann-smoothed over +-LOOKAHEAD_SEC so it is always at or
    below the required gain at every oversampled point, then applied at the original rate."""
    ceil = 10 ** (ceiling_db / 20)
    out = np.array(x, dtype=np.float32, copy=True)
    n = x.shape[0]
    la4 = max(1, int(round(LOOKAHEAD_SEC * sr * OVERSAMPLE)))
    la1 = la4 // OVERSAMPLE + 1
    chunk, margin = int(chunk_sec * sr), int(0.25 * sr)
    win = np.hanning(2 * la4 + 3)[1:-1]
    win /= win.sum()
    for a in range(0, n, chunk):
        lo, hi = max(0, a - margin), min(n, a + chunk + margin)
        seg = x[lo:hi].astype(np.float64)
        up = resample_poly(seg, OVERSAMPLE, 1, axis=0)
        peak = np.abs(up).max(axis=1)
        if peak.max() <= ceil:
            continue
        g_req = np.minimum(1.0, ceil / np.maximum(peak, 1e-9))
        g = minimum_filter1d(g_req, size=2 * la4 + 1, mode="nearest")
        g = np.convolve(np.pad(g, (la4 + 1, la4 + 1), mode="edge"), win, mode="valid")[: len(g)]
        g = np.minimum(g, 1.0)[::OVERSAMPLE][: len(seg)]
        keep0, keep1 = a - lo, a - lo + min(chunk, n - a)
        out[a : a + (keep1 - keep0)] = (seg[keep0:keep1] * g[keep0:keep1, None]).astype(np.float32)
    return out


def master(
    mix_wav: Path,
    out_wav: Path,
    target_i: float = TARGET_I,
    target_tp: float = TARGET_TP,
    target_lra: float = TARGET_LRA,
) -> dict:
    """Linear gain to ``target_i`` LUFS, then a true-peak limiter to ``target_tp`` dBTP.

    Returns measured I / TP / LRA before and after, the steps taken, and whether the targets
    were met. Verified with ffmpeg ebur128; the limiter ceiling is lowered in small steps if the
    measured true peak is still above the target."""
    mix_wav, out_wav = Path(mix_wav), Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    before = measure(mix_wav)
    x, sr = sf.read(str(mix_wav), dtype="float32", always_2d=True)
    if sr != 48000:
        raise ValueError("master expects a 48 kHz mix")
    steps = []
    gain_db = target_i - before["I"]
    steps.append(f"gain{gain_db:+.2f}dB")
    g = x * np.float32(10 ** (gain_db / 20))
    ceiling = target_tp - 0.45  # AAC encoding adds up to about 0.3 dB of true-peak overshoot
    after = None
    for attempt in range(4):
        y = true_peak_limit(g, ceiling, sr)
        sf.write(str(out_wav), y, sr, subtype="FLOAT")
        after = measure(out_wav)
        steps.append(f"limit{ceiling:+.2f}dB")
        # the limiter shaves a little energy: trim the gain to stay on target, then re-limit
        if abs(after["I"] - target_i) > 0.15 and attempt < 3:
            g = g * np.float32(10 ** ((target_i - after["I"]) / 20))
            continue
        if after["TP"] > target_tp + 0.02 and attempt < 3:
            ceiling -= max(0.1, after["TP"] - target_tp)
            continue
        break
    tol = 0.05
    return {
        "input_I": before["I"], "input_TP": before["TP"], "input_LRA": before["LRA"],
        "output_I": after["I"], "output_TP": after["TP"], "output_LRA": after["LRA"],
        "steps": steps,
        "meets_target": bool(abs(after["I"] - target_i) <= 0.5 and after["TP"] <= target_tp + tol),
        "targets": {"I": target_i, "TP": target_tp, "LRA_report_max": target_lra},
    }
