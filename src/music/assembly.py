"""
Score assembly for a cue sheet: bar-aligned equal-power crossfades, hit transitions with a
procedural impact, tempo correction, per-cue levelling to the energy plan, trailing-silence trim
and end alignment of the final cadence. Output is 48 kHz stereo float with an exact length.

Timing convention. Each cue's rendered audio starts ``cue.lead_sec`` (pre-roll bars) *before*
the cue's film start: the incoming cue fades in under the last bars of the outgoing cue and its
first downbeat lands exactly on ``cue.start_sec``. Hit entries have no pre-roll: the outgoing
cue stops half a beat early and a synthetic impact marks the boundary.
"""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .cue_sheet import Cue

SR = 48000
SILENCE_DBFS = -50.0
SILENCE_BLOCK_SEC = 0.25
RETIME_MIN, RETIME_MAX = 0.0015, 0.05  # relative tempo change worth correcting / allowed


@dataclass
class CueAudio:
    cue: Cue
    x: np.ndarray  # (n, 2) float32 at SR, index 0 = cue start minus lead_sec
    gain_db: float = 0.0


@dataclass
class AssemblyInfo:
    total_sec: float
    end_shift_sec: float = 0.0  # seconds of arc shift caused by end alignment of the last cue
    end_stretch: float = 1.0
    boundaries: List[float] = field(default_factory=list)
    hit_times: List[Tuple[float, str]] = field(default_factory=list)


# ---------------------------------------------------------------------------------------------
# primitives
# ---------------------------------------------------------------------------------------------


def load_stereo_48k(path: Path) -> np.ndarray:
    import soundfile as sf
    from math import gcd
    from scipy.signal import resample_poly

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    data = data[:, :2]
    if sr != SR:
        g = gcd(sr, SR)
        data = resample_poly(data, SR // g, sr // g, axis=0).astype("float32")
    return data


def trim_trailing_silence(data: np.ndarray, threshold_db: float = SILENCE_DBFS, block_sec: float = SILENCE_BLOCK_SEC) -> np.ndarray:
    """Cut at the end of the last block above ``threshold_db`` (D20: dead tail removed first)."""
    blk = max(1, int(round(block_sec * SR)))
    n = data.shape[0] // blk
    if n == 0:
        return data
    x = data[: n * blk].astype("float64").reshape(n, blk, -1)
    rms_db = 10 * np.log10(np.maximum((x * x).mean(axis=(1, 2)), 1e-12))
    loud = np.nonzero(rms_db > threshold_db)[0]
    if loud.size == 0:
        return data
    return data[: (int(loud[-1]) + 1) * blk]


def retime(x: np.ndarray, factor: float) -> np.ndarray:
    """Tempo change by ``factor`` (>1 = faster/shorter) with ffmpeg atempo (WSOLA, pitch kept)."""
    import soundfile as sf

    if abs(factor - 1.0) < 1e-4:
        return x
    with tempfile.TemporaryDirectory() as td:
        a, b = Path(td) / "a.wav", Path(td) / "b.wav"
        sf.write(str(a), x, SR, subtype="FLOAT")
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(a), "-af", f"atempo={factor:.6f}", "-c:a", "pcm_f32le", str(b)],
            check=True,
        )
        y, _ = sf.read(str(b), dtype="float32", always_2d=True)
    return y


def retime_to_bpm(x: np.ndarray, bpm_eff: float, bpm_target: float) -> Tuple[np.ndarray, float]:
    """Correct a render whose measured tempo drifted from the request, so bar lines land where the
    cue sheet put its tags. Only changes within (0.15 %, 5 %] are applied."""
    f = bpm_target / bpm_eff
    if RETIME_MIN < abs(f - 1.0) <= RETIME_MAX:
        return retime(x, f), f
    return x, 1.0


TIER_DB = {"sparse": -7.0, "mid": -3.5, "full": 0.0, "peak": 1.5}


def level_layers(layers: Dict[str, np.ndarray], lead_sec: float, dur_sec: float, tier_db: Optional[Dict[str, float]] = None, ref_db: float = -20.0) -> Dict[str, np.ndarray]:
    """Give every tier layer the loudness a real arrangement has. ACE peak-normalises each render, so
    a lone cello and a full band arrive equally loud; here each layer is scaled to the same body RMS
    (``ref_db``) and then offset by its tier (sparse quiet, full loud), so denser texture is also
    louder, as the film's score should build."""
    tier_db = {**TIER_DB, **(tier_db or {})}
    a, b = int(lead_sec * SR), int((lead_sec + dur_sec) * SR)
    out = {}
    for t, x in layers.items():
        body = x[a:b] if x.shape[0] > a else x
        rms = float(np.sqrt(np.mean(body.astype("float64") ** 2)) + 1e-9)
        g = 10 ** ((ref_db + tier_db.get(t, 0.0)) / 20.0) / rms
        out[t] = (x * g).astype("float32")
    return out


def splice_layers(
    layers: Dict[str, np.ndarray],
    regions: List[Tuple[float, float, str]],
    lead_sec: float,
    bar_sec: float,
    xf_bars: float = 0.5,
    order: Optional[Dict[str, int]] = None,
) -> np.ndarray:
    """Arrangement splice (D36): take each region of the cue from the layer rendered at that texture
    tier. All layers are time-locked covers of one base render, so the join is a short equal-power
    crossfade on the bar line. A rising join (denser layer arrives) fades in over the ``xf_bars``
    BEFORE the downbeat so the new texture lands on it; a falling join lets the dense layer ring to
    the downbeat and fades out after it, so a breakdown drops out on the bar line.

    ``regions`` are cue-relative [(t0, t1, tier)]; the first starts at 0 and the last extends to the
    end of the longest layer (the crossfade tail past the cue). Returns (n, 2) float32."""
    order = order or {"sparse": 0, "mid": 1, "full": 2, "peak": 3}
    n = min(x.shape[0] for x in layers.values())
    xf = max(1, int(round(xf_bars * bar_sec * SR)))
    lead = int(round(lead_sec * SR))
    bounds = [0] + [min(n, lead + int(round(r[0] * SR))) for r in regions[1:]] + [n]
    curves = {t: np.zeros(n, dtype="float32") for t in layers}
    for i, (_, _, tier) in enumerate(regions):
        curves[tier][bounds[i]:bounds[i + 1]] = 1.0
    ph = np.linspace(0.0, np.pi / 2, xf, endpoint=False)
    f_in, f_out = np.sin(ph).astype("float32"), np.cos(ph).astype("float32")
    for i in range(1, len(regions)):
        bnd = bounds[i]
        prev, nxt = regions[i - 1][2], regions[i][2]
        w0 = bnd - xf if order[nxt] > order[prev] else bnd
        w0 = max(0, min(w0, n - xf))
        curves[prev][w0:w0 + xf] = f_out
        curves[nxt][w0:w0 + xf] = f_in
    out = np.zeros((n, 2), dtype="float32")
    for t, x in layers.items():
        out += x[:n] * curves[t][:, None]
    return out


def fade_curves(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """(fade_in, fade_out) equal-power curves of n samples."""
    t = np.linspace(0.0, np.pi / 2, n, endpoint=False)
    return np.sin(t).astype("float32"), np.cos(t).astype("float32")


def synth_hit(sr: int = SR, seconds: float = 2.6, seed: int = 7) -> np.ndarray:
    """Procedural cinematic impact (sub drop, low thump, noise body), mono, peak 1.0, no assets."""
    from scipy.signal import butter, sosfilt

    n = int(seconds * sr)
    t = np.arange(n) / sr
    rng = np.random.default_rng(seed)
    f = 36.0 + 70.0 * np.exp(-t / 0.10)
    boom = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t / 0.55)
    thump = np.sin(2 * np.pi * 60.0 * t) * np.exp(-t / 0.18)
    noise = rng.standard_normal(n)
    body = sosfilt(butter(2, [150, 2500], btype="band", fs=sr, output="sos"), noise) * np.exp(-t / 0.55)
    click = sosfilt(butter(2, 3000, btype="low", fs=sr, output="sos"), noise) * np.exp(-t / 0.03)
    y = 0.9 * boom + 0.4 * thump + 0.28 * body + 0.35 * click
    y *= np.minimum(1.0, t / 0.004)  # 4 ms attack to avoid a click
    y /= max(np.abs(y).max(), 1e-9)
    return y.astype("float32")


def synth_riser(seconds: float, sr: int = SR, seed: int = 11) -> np.ndarray:
    """Procedural build riser: band-passed noise whose centre sweeps up while it swells, ending
    on its loudest sample so it releases into the downbeat. Mono, peak 1.0."""
    from scipy.signal import butter, sosfilt

    n = max(1, int(seconds * sr))
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n)
    out = np.zeros(n)
    nb = 12
    edges = np.linspace(0, n, nb + 1).astype(int)
    for i in range(nb):
        lo = 300 * (1 + 12 * (i / (nb - 1)) ** 2)
        sos = butter(2, [lo, lo * 1.8], btype="band", fs=sr, output="sos")
        out[edges[i]:edges[i + 1]] = sosfilt(sos, noise[edges[i]:edges[i + 1]])
    env = (np.arange(n) / n) ** 2.2
    y = out * env
    y /= max(np.abs(y).max(), 1e-9)
    return y.astype("float32")


def limit_peaks(x: np.ndarray, ceiling: float = 0.97, lookahead_sec: float = 0.005, release_sec: float = 0.15) -> np.ndarray:
    """Transparent look-ahead peak limiter: gain follows the running peak envelope, attacks over
    the look-ahead window and releases slowly, so a loud cue is shaped instead of the whole score
    being scaled down to its single highest sample."""
    from scipy.ndimage import maximum_filter1d, uniform_filter1d

    peak = np.abs(x).max(axis=1)
    if peak.max() <= ceiling:
        return x
    la = max(1, int(lookahead_sec * SR))
    env = maximum_filter1d(peak, size=2 * la + 1, mode="nearest")
    need = np.minimum(1.0, ceiling / np.maximum(env, 1e-9))
    # release: hold the minimum over the release window, then smooth the attack
    rel = max(1, int(release_sec * SR))
    held = -maximum_filter1d(-need, size=rel, origin=-(rel // 2) if rel > 1 else 0, mode="nearest")
    g = uniform_filter1d(held, size=2 * la + 1, mode="nearest")
    g = np.minimum(g, need)
    return (x * g[:, None]).astype("float32")


def p90_db(x: np.ndarray) -> float:
    m = x.mean(axis=1) if x.ndim > 1 else x
    w = SR
    n = max(1, m.size // w)
    r = np.sqrt((m[: n * w].reshape(n, w).astype("float64") ** 2).mean(axis=1))
    return float(20 * np.log10(max(np.percentile(r, 90), 1e-9)))


def reference_db(body: np.ndarray, cue: Cue) -> float:
    """Level of the cue's peak region: mean RMS (dB) over the time where the arc is within 0.75 of
    its maximum. Levelling by the peak region (not the whole cue) keeps a short swell and a long
    plateau of the same energy at the same loudness."""
    m = body.mean(axis=1) if body.ndim > 1 else body
    w = SR
    n = max(1, m.size // w)
    r = 10 * np.log10(np.maximum((m[: n * w].reshape(n, w).astype("float64") ** 2).mean(axis=1), 1e-12))
    t = np.arange(n) + 0.5
    tgt = np.array(cue.target_curve(np.clip(t, 0, cue.duration_sec)))
    sel = tgt >= tgt.max() - 0.75
    if sel.sum() < 2:
        return p90_db(body)
    return float(10 * np.log10(np.mean(10 ** (r[sel] / 10))))


def target_level_db(peak_energy: float, top_db: float = -13.0, db_per_step: float = 2.2) -> float:
    """p90 RMS level a cue should sit at given its highest arc energy (10 = loudest)."""
    return top_db - (10.0 - peak_energy) * db_per_step


# ---------------------------------------------------------------------------------------------
# end alignment
# ---------------------------------------------------------------------------------------------


def end_align(x: np.ndarray, need: int) -> Tuple[np.ndarray, float, float]:
    """Return exactly ``need`` samples whose last sample is the end of the music's real cadence.

    The dead tail is trimmed first (-50 dBFS RMS blocks). Longer than needed: take the END (the
    arc shifts by the excess). Shorter by up to 6 %: stretch with atempo. Otherwise raise.
    Returns (audio, shift_sec, stretch_factor)."""
    t = trim_trailing_silence(x)
    if t.shape[0] >= need:
        excess = t.shape[0] - need
        return t[-need:], excess / SR, 1.0
    ratio = t.shape[0] / need
    if ratio >= 0.94:
        y = retime(t, ratio)  # slow down to fill
        if y.shape[0] < need:
            y = np.pad(y, ((0, need - y.shape[0]), (0, 0)))
        return y[-need:] if y.shape[0] > need else y, 0.0, ratio
    raise ValueError(f"final cue has only {t.shape[0]/SR:.1f}s of music before its silent tail, need {need/SR:.1f}s")


# ---------------------------------------------------------------------------------------------
# assembly
# ---------------------------------------------------------------------------------------------


def assemble(
    items: List[CueAudio],
    out_path: Path,
    stop_gap_beats: float = 0.5,
    hit_db: float = -7.0,
    soft_hit_db: float = -17.0,
    final_fade_sec: float = 0.0,
    risers: bool = True,
    riser_db: float = -17.0,
    peak_hit_db: float = -13.0,
) -> AssemblyInfo:
    """Mix prepared cue audio into one score of exact length ``cues[-1].end - cues[0].start``."""
    import soundfile as sf

    cues = [it.cue for it in items]
    origin = cues[0].start_sec
    total_n = int(round((cues[-1].end_sec - origin) * SR))
    out = np.zeros((total_n, 2), dtype="float32")
    info = AssemblyInfo(total_sec=total_n / SR)
    hit = synth_hit()
    for i, it in enumerate(items):
        cue = it.cue
        lead = int(round(cue.lead_sec * SR))
        start_n = int(round((cue.start_sec - origin) * SR))
        dur = int(round(cue.duration_sec * SR))
        nxt = cues[i + 1] if i + 1 < len(cues) else None
        seg = it.x[: lead + dur].copy()
        if seg.shape[0] < lead + dur:
            seg = np.pad(seg, ((0, lead + dur - seg.shape[0]), (0, 0)))
        seg *= 10 ** (it.gain_db / 20)
        # fade in
        if lead > 0:
            fi, _ = fade_curves(lead)
            seg[:lead] *= fi[:, None]
        else:
            n = int(0.005 * SR)
            seg[:n] *= np.linspace(0, 1, n, dtype="float32")[:, None]
        # fade out / stop
        if nxt is not None:
            if nxt.transition_in == "hit":
                gap = int(round(stop_gap_beats * 60.0 / cue.bpm * SR))
                cut = lead + dur - gap
                f = int(0.04 * SR)
                seg[cut - f:cut] *= np.linspace(1, 0, f, dtype="float32")[:, None]
                seg[cut:] = 0.0
            else:
                L = int(round(nxt.lead_sec * SR))
                if L > 0:
                    _, fo = fade_curves(L)
                    seg[lead + dur - L:] *= fo[:, None]
        else:
            if cue.ending == "stop":
                f = int(0.06 * SR)
                seg[-f:] *= np.linspace(1, 0, f, dtype="float32")[:, None]
            elif final_fade_sec > 0:
                n = min(int(final_fade_sec * SR), seg.shape[0])
                seg[-n:] *= (np.cos(np.linspace(0, np.pi / 2, n)) ** 2).astype("float32")[:, None]
            else:
                f = int(0.02 * SR)  # declick only; the cadence is the ending
                seg[-f:] *= np.linspace(1, 0, f, dtype="float32")[:, None]
        a = start_n - lead
        b = a + seg.shape[0]
        s0 = max(0, -a)
        out[max(0, a):min(total_n, b)] += seg[s0:s0 + (min(total_n, b) - max(0, a))]
        info.boundaries.append(cue.start_sec)
        # hits
        if i > 0 and cue.transition_in == "hit":
            _add(out, hit * 10 ** (hit_db / 20), start_n)
            info.hit_times.append((cue.start_sec, "entry"))
        for h in cue.hits:
            if h == 0 and i > 0 and cue.transition_in == "hit":
                continue  # the entry impact already marks it
            _add(out, hit * 10 ** (soft_hit_db / 20), start_n + int(round(h * SR)))
            info.hit_times.append((cue.start_sec + h, "card"))
        if risers:
            # a build that releases into a chorus/drop gets a riser into the downbeat and a soft impact on it
            segs = cue.segment_spans()
            for (a0, a1, p0), (b0, b1, p1) in zip(segs, segs[1:]):
                if p0.tag in ("build", "pre-chorus") and p1.tag in ("chorus", "drop") and p1.energy - p0.energy >= 0.5:
                    L = min(a1 - a0, 2 * cue.bar_sec)
                    r = synth_riser(L)
                    _add(out, r * 10 ** (riser_db / 20), start_n + int(round((b0 - L) * SR)))
                    _add(out, hit * 10 ** (peak_hit_db / 20), start_n + int(round(b0 * SR)))
                    info.hit_times.append((cue.start_sec + b0, "peak"))
    out = limit_peaks(out)
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0.98:
        out *= 0.98 / peak
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), out, SR, subtype="FLOAT")
    return info


def _add(out: np.ndarray, mono: np.ndarray, at: int) -> None:
    n = min(mono.shape[0], out.shape[0] - at)
    if n > 0 and at >= 0:
        out[at:at + n] += mono[:n, None]
