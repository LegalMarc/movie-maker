"""Pacing as editorial intent (V7, E5): fast bursts, long holds, rhythm on the beat.

Shot length is not one number. Three things decide it here:

* the section's energy (the music palette's ``energy`` 0..10): a calm chapter breathes with longer shots, an energetic
  one cuts faster (``mean_duration``)
* what a shot has earned: a long calm take, a hero photograph, slow motion, a human five-star may be held for
  several seconds, up to ``hold_max`` (``earned_hold``); ordinary shots keep to the rhythm
* the music's beat: durations are rounded to half-beats of the section's tempo when the tempo is known, so cuts
  already land near beats before ``beatsnap`` fine-tunes them (``quantize``)

``fit_weighted`` distributes a segment's seconds over its shots by weight inside each shot's own [min, max].
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

FRAME = 1.0 / 30.0


def frames(sec: float) -> float:
    return round(sec * 30) / 30.0


def mean_duration(energy: float) -> float:
    """Target mean shot length for a section of the given energy (0..10): 3.1 s calm, 2.0 s energetic."""
    return float(max(1.8, min(3.2, 3.4 - 0.19 * energy)))


def section_energy(palette: Optional[dict], key: str, default: float = 4.5) -> float:
    try:
        return float(((palette or {}).get("sections") or {}).get(key, {}).get("energy", default))
    except Exception:
        return default


def section_bpm(palette: Optional[dict], key: str) -> Optional[float]:
    try:
        sec = ((palette or {}).get("sections") or {}).get(key, {})
        b = sec.get("bpm")
        if b:
            return float(b)
        # sections that give only energy inherit the previous explicit tempo in the manifest; None means unknown
    except Exception:
        pass
    return None


def earned_hold(kind: str, hero_score: float, long_take_score: float, deliberate: bool, star: float, dialogue: bool = False) -> float:
    """0..1: how much a shot has earned a long hold. A long calm take (video), a hero still, a deliberately chosen
    slow motion or time lapse, a five-star pick. Dialogue plays through, it is not held for rhythm."""
    if dialogue:
        return 0.0
    s = 0.0
    if kind == "video":
        s = max(0.0, min(1.0, (long_take_score - 1.2) / 1.0))
    else:
        s = max(0.0, min(1.0, (hero_score - 0.8) / 0.8))
    if deliberate:
        s = max(s, 0.7)
    if star >= 4.8:
        s += 0.15
    return float(min(1.0, s))


def fit_weighted(los: Sequence[float], his: Sequence[float], weights: Sequence[float], target: float) -> List[float]:
    """Durations d_i in [lo_i, hi_i] proportional to weights, summing to ``target`` when that is reachable (otherwise the
    nearest bound is returned)."""
    n = len(los)
    if n == 0:
        return []
    lo, hi = list(los), list(his)
    if target <= sum(lo):
        return lo
    if target >= sum(hi):
        return hi
    free = set(range(n))
    out = [0.0] * n
    remaining = target
    for _ in range(n + 2):
        wsum = sum(weights[i] for i in free) or 1.0
        trial = {i: remaining * weights[i] / wsum for i in free}
        clamped = [i for i in free if trial[i] < lo[i] or trial[i] > hi[i]]
        if not clamped:
            for i in free:
                out[i] = trial[i]
            break
        for i in clamped:
            out[i] = min(max(trial[i], lo[i]), hi[i])
            remaining -= out[i]
            free.discard(i)
        if not free:
            break
    return out


def quantize(durs: Sequence[float], los: Sequence[float], his: Sequence[float], bpm: Optional[float], target: float,
             locked: Sequence[bool] = ()) -> List[float]:
    """Round durations to half-beats of ``bpm`` (inside each shot's range), then push the rounding residual into the shot
    with the most room so the sum stays ``target``. Locked shots (dialogue) keep their length."""
    if not bpm or bpm <= 0:
        return list(durs)
    q = 30.0 / bpm  # half a beat
    out = []
    for i, d in enumerate(durs):
        if locked and locked[i]:
            out.append(d)
            continue
        r = max(q, round(d / q) * q)
        out.append(min(max(r, los[i]), his[i]) if los[i] <= his[i] else d)
    resid = target - sum(out)
    for _ in range(len(out) + 2):   # the residual goes to the shot with the most room, so the others stay on the beat
        if abs(resid) < 1e-3:
            break
        room = [0.0 if (locked and locked[i]) else max(0.0, (his[i] - out[i]) if resid > 0 else (out[i] - los[i])) for i in range(len(out))]
        k = max(range(len(out)), key=lambda i: room[i], default=None)
        if k is None or room[k] <= 1e-9:
            break
        out[k] += math.copysign(min(room[k], abs(resid)), resid)
        resid = target - sum(out)
    return out


def to_frames(durs: Sequence[float], target: float, los: Sequence[float], his: Sequence[float]) -> List[float]:
    """Round to frames and give the rounding error to the shot with the most room."""
    out = [frames(d) for d in durs]
    err = frames(target) - sum(out)
    k = 0
    while abs(err) >= 1e-6 and k < 6 * max(1, len(out)):
        i = max(range(len(out)), key=lambda j: (his[j] - out[j]) if err > 0 else (out[j] - los[j]))
        step = FRAME if err > 0 else -FRAME
        if los[i] - 1e-6 <= out[i] + step <= his[i] + 1e-6:
            out[i] = frames(out[i] + step)
            err = frames(target) - sum(out)
        k += 1
    return out
