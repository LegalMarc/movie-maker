"""Camera shake of video clips, read from the highlight analysis cache (``src.curate.highlights``).

The analysis stores, per clip, a per-sample ``shake`` signal: RMS jitter of the global frame translation in
analysis pixels, the same measure the shot selector penalises against ``SHAKE_REF``. This module only reads
that cache (it never analyses a clip) and condenses the series for the review page.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np

MAX_POINTS = 120
SHAKY_FRACTION = 0.6  # a window averaging this share of SHAKE_REF or more is called shaky (the selector's own "not calm" line)


def shake_ref() -> float:
    try:
        from src.curate import highlights
        return float(highlights.SHAKE_REF)
    except Exception:
        return 3.5


def shaky_at() -> float:
    return round(shake_ref() * SHAKY_FRACTION, 3)


def series(path: str) -> Optional[Dict[str, object]]:
    """``{"dt": seconds per point, "v": [px RMS jitter, ...]}`` for a clip, or None when it was never analysed."""
    try:
        from src.curate import highlights
        f = highlights._cache_path(str(path))
        if not Path(f).exists():
            return None
        vi = highlights._load(Path(f))
        if vi is None or vi.error or "shake" not in vi.signals or vi.fps <= 0:
            return None
        sh = np.asarray(vi.signals["shake"], dtype=float)
        if sh.size == 0:
            return None
        dt = 1.0 / vi.fps
        if sh.size > MAX_POINTS:  # pool neighbouring samples so the page stays light
            k = int(np.ceil(sh.size / MAX_POINTS))
            n = sh.size // k * k
            head = sh[:n].reshape(-1, k).mean(axis=1)
            sh = np.concatenate([head, [sh[n:].mean()]]) if n < sh.size else head
            dt *= k
        return {"dt": round(dt, 4), "v": [round(float(x), 2) for x in sh]}
    except Exception:
        return None


def window_mean(ser: Optional[Dict[str, object]], a: float, b: float) -> Optional[float]:
    """Mean shake over [a, b] seconds (None when there is no series or no sample in the window)."""
    if not ser:
        return None
    dt, v = float(ser["dt"]), ser["v"]
    i0, i1 = int(a / dt), max(int(a / dt) + 1, int(np.ceil(b / dt)))
    w = v[i0:i1]
    return round(float(np.mean(w)), 2) if w else None
