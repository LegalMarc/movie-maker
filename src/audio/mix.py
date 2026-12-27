"""Deterministic mix with explicit gain automation (plan D7).

All processing is 48 kHz float, sample-accurate, numpy only. No sidechain compressor:
voice-over timing is known, so the music, ambience and clip-native envelopes are computed
from it directly.

Level plan (before automation)
  VO              -16 LUFS per take (HPF 80 Hz, mild de-ess, ~3:1 slow compression)
  Music           -20 LUFS (whole file)
  Ambience bed    its own bed level (-30 LUFS from ambience.py)
  Clip-native     -27 LUFS per clip; speech-bearing clips an extra -6 dB

Automation (state ramps are linear in time, shaped with a raised cosine, applied in dB)
  Music           -14 dB under VO, 350 ms down / 900 ms up, dip starts 250 ms before speech
  Ambience        -6 dB under VO, same ramps
  Clip-native     -10 dB more under VO (muted under VO when the clip contains speech)
  Breathing       music +3 dB inside each breathing window, 1 s ramps
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, asdict
from math import gcd
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import butter, lfilter, resample_poly, sosfilt

from src.audio.master import true_peak_limit
from src.audio.loudness import SAMPLE_RATE, db_to_gain, gain_to_lufs, highpass, integrated_lufs

logger = logging.getLogger(__name__)

CTRL_HZ = 200  # control rate of envelope computation


@dataclass
class MixParams:
    vo_lufs: float = -19.0
    music_lufs: float = -23.0
    music_gain_db: Optional[float] = None   # a fixed gain on the music file instead of normalising it to music_lufs (a chapter slice keeps the level of the whole score)
    clip_lufs: float = -30.0
    vo_highpass_hz: float = 80.0
    comp_ratio: float = 1.5
    comp_threshold_db: float = -24.0
    comp_attack_ms: float = 15.0
    comp_release_ms: float = 220.0
    deess_amount_db: float = 3.0  # max reduction of the sibilance band
    vo_prep: bool = True
    vo_declick_sec: float = 0.005  # raised-cosine fade into and out of every digital-silence gap of a narration take (0 = off)
    vo_peak_ceiling_db: float = -2.0  # fast limiter on each take so the pre-master mix keeps headroom (D19)
    music_duck_db: float = -14.0
    amb_duck_db: float = -6.0
    clip_duck_db: float = -10.0
    clip_speech_extra_db: float = -6.0
    dialogue_lufs: float = -19.0   # a featured clip voice (V5) sits about 3 dB under the narration, with the music dipped
    down_sec: float = 0.350
    up_sec: float = 0.900
    lookahead_sec: float = 0.250
    hold_sec: float = 0.500  # VO gaps shorter than this do not release the duck
    breath_lift_db: float = 3.0
    breath_ramp_sec: float = 1.0


# --------------------------------------------------------------------------------------------
# audio io
# --------------------------------------------------------------------------------------------


def declick_joins(x: np.ndarray, sr: int, fade_sec: float = 0.005, min_gap_sec: float = 0.01) -> np.ndarray:
    """Fade a narration take into and out of every stretch of digital silence, so no sample jumps from the voice's noise floor to zero.

    The narration is the sentence wavs joined with exact-zero pauses (``synthesizer._synthesize_f5_tts``). Each sentence wav
    stops at its last trimmed sample, which sits on the take's noise floor (up to about -46 dBFS), so the join is a step: 0.005 at
    the end of chapter 6 sentence 4 of v6, lifted +18 dB by the voice normalisation into the tick the film QA found.
    Gaps are found by looking for runs of ``min_gap_sec`` or more with every channel exactly zero, so no sentence times are
    needed and takes already in the cache are repaired as they are mixed. The take's own first and last sample are left alone,
    so the speech detection and the ducking that follow see the same take start and end as before.
    Only the ``fade_sec`` of signal beside a gap is touched, with a raised-cosine ramp that ends at exactly zero; length and
    sample positions do not change. Run it before any resampling, so the zeros are still exact."""
    n = len(x)
    fade = int(round(fade_sec * sr))
    if n == 0 or fade < 2:
        return x
    silent = ~np.any(x != 0, axis=1) if x.ndim == 2 else (x == 0)
    d = np.diff(np.concatenate([[0], silent.astype(np.int8), [0]]))
    run_starts, run_ends = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]   # silent run is x[a:b]
    min_run = int(round(min_gap_sec * sr))
    ramp_in = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade) / fade)                  # 0 at the first sample, then rising
    ramp_out = 0.5 + 0.5 * np.cos(np.pi * (np.arange(fade) + 1) / fade)           # falling, exactly 0 at the last sample
    g = np.ones(n, dtype=np.float64)

    def fade_in(b: int) -> None:     # the voice starts at b
        hi = min(b + fade, n)
        g[b:hi] = np.minimum(g[b:hi], ramp_in[: hi - b])

    def fade_out(a: int) -> None:    # the voice ends before a
        lo = max(a - fade, 0)
        g[lo:a] = np.minimum(g[lo:a], ramp_out[fade - (a - lo):])

    for a, b in zip(run_starts, run_ends):
        if b - a < min_run:
            continue
        if a > 0:
            fade_out(a)
        if b < n:
            fade_in(b)
    return (x * (g[:, None] if x.ndim == 2 else g)).astype(x.dtype)


def load_48k_stereo(path: Path, declick_sec: float = 0.0) -> np.ndarray:
    """Read any WAV as float32 (n, 2) at 48 kHz (exact polyphase resample). ``declick_sec`` > 0 fades the file into and out of
    its digital-silence gaps first (:func:`declick_joins`, a narration take)."""
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if declick_sec > 0:
        x = declick_joins(x, sr, declick_sec)
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    x = x[:, :2]
    if sr != SAMPLE_RATE:
        g = gcd(sr, SAMPLE_RATE)
        x = resample_poly(x, SAMPLE_RATE // g, sr // g, axis=0).astype(np.float32)
    return np.ascontiguousarray(x)


# --------------------------------------------------------------------------------------------
# VO stem prep
# --------------------------------------------------------------------------------------------


def _block_rms_db(x: np.ndarray, block: int) -> np.ndarray:
    n = len(x) // block
    if n == 0:
        return np.array([-120.0])
    b = x[: n * block].astype(np.float64).reshape(n, block)
    return 10 * np.log10(np.maximum((b * b).mean(axis=1), 1e-12))


def _smooth_reduction(target_db: np.ndarray, attack_blocks: float, release_blocks: float) -> np.ndarray:
    """One-pole attack/release smoothing of a (<=0) gain-reduction curve in dB."""
    a_att = np.exp(-1.0 / max(attack_blocks, 1e-6))
    a_rel = np.exp(-1.0 / max(release_blocks, 1e-6))
    out = np.empty_like(target_db)
    r = 0.0
    for i, t in enumerate(target_db):
        a = a_att if t < r else a_rel
        r = a * r + (1 - a) * t
        out[i] = r
    return out


def _apply_block_gain(x: np.ndarray, gain_db_blocks: np.ndarray, block: int) -> np.ndarray:
    n = len(x)
    centers = (np.arange(len(gain_db_blocks)) + 0.5) * block
    g_db = np.interp(np.arange(n), centers, gain_db_blocks)
    return (x * db_to_gain(g_db)[:, None]).astype(np.float32) if x.ndim == 2 else (x * db_to_gain(g_db)).astype(np.float32)


def compress(x: np.ndarray, p: MixParams) -> np.ndarray:
    block = int(0.005 * SAMPLE_RATE)
    mono = x.mean(axis=1) if x.ndim == 2 else x
    lvl = _block_rms_db(mono, block)
    red = np.where(lvl > p.comp_threshold_db, (p.comp_threshold_db - lvl) * (1 - 1 / p.comp_ratio), 0.0)
    sm = _smooth_reduction(red, p.comp_attack_ms / 5.0, p.comp_release_ms / 5.0)
    return _apply_block_gain(x, sm, block)


def deess(x: np.ndarray, p: MixParams) -> np.ndarray:
    """Split-band de-esser: reduce the 5-10 kHz band when it spikes relative to the take."""
    if p.deess_amount_db <= 0:
        return x
    sos = butter(2, [5000, 10000], btype="bandpass", fs=SAMPLE_RATE, output="sos")
    band = sosfilt(sos, x, axis=0)
    block = int(0.005 * SAMPLE_RATE)
    lvl = _block_rms_db(band.mean(axis=1) if band.ndim == 2 else band, block)
    active = lvl[lvl > lvl.max() - 40.0]
    if active.size == 0:
        return x
    thr = float(np.median(active)) + 4.0
    red = np.clip((thr - lvl) * (1 - 1 / 3.0), -p.deess_amount_db, 0.0)
    sm = _smooth_reduction(red, 1.0, 6.0)
    centers = (np.arange(len(sm)) + 0.5) * block
    g = db_to_gain(np.interp(np.arange(len(x)), centers, sm))
    g = g[:, None] if x.ndim == 2 else g
    return (x - band + band * g).astype(np.float32)


def prep_vo(x: np.ndarray, p: MixParams) -> np.ndarray:
    """HPF 80 Hz, mild de-ess, gentle 1.5:1 compression, normalize to the VO level (-19 LUFS), then a -2 dBFS peak ceiling.
    The master brings the sum to -16 LUFS; the settings keep the voice's crest factor (B2 measured 22 dB in, 16 dB with the old 3:1 and -3 dBFS)."""
    x = gain_to_lufs(x.astype(np.float64), p.vo_lufs)
    x = highpass(x, p.vo_highpass_hz)
    x = deess(x, p)
    x = compress(x, p)
    x = gain_to_lufs(x.astype(np.float64), p.vo_lufs).astype(np.float32)
    if p.vo_peak_ceiling_db is not None:
        x = true_peak_limit(x, p.vo_peak_ceiling_db)
    return x


# --------------------------------------------------------------------------------------------
# envelopes
# --------------------------------------------------------------------------------------------


def speech_regions(vo: Sequence[Tuple[float, np.ndarray]], hold_sec: float, total_sec: float) -> List[Tuple[float, float]]:
    """Speech-active (start, end) regions in seconds from prepped VO takes."""
    block = int(0.010 * SAMPLE_RATE)
    regs: List[Tuple[float, float]] = []
    for start, take in vo:
        mono = take.mean(axis=1) if take.ndim == 2 else take
        db = _block_rms_db(mono, block)
        thr = max(np.percentile(db, 95) - 28.0, -55.0)
        act = db > thr
        i = 0
        n = len(act)
        while i < n:
            if act[i]:
                j = i
                while j < n and act[j]:
                    j += 1
                regs.append((start + i * 0.010, start + j * 0.010))
                i = j
            else:
                i += 1
    regs.sort()
    merged: List[Tuple[float, float]] = []
    for s, e in regs:
        if merged and s - merged[-1][1] <= hold_sec:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return [(max(s, 0.0), min(e, total_sec)) for s, e in merged if s < total_sec]


def _mask(regions: Sequence[Tuple[float, float]], n: int) -> np.ndarray:
    m = np.zeros(n, dtype=bool)
    for s, e in regions:
        m[max(int(round(s * CTRL_HZ)), 0) : min(int(round(e * CTRL_HZ)), n)] = True
    return m


def _lookahead(mask: np.ndarray, la: int) -> np.ndarray:
    """tgt[k] = any(mask[k : k+la+1]): rises `la` samples early, falls with the real end."""
    if la <= 0:
        return mask
    c = np.concatenate([[0], np.cumsum(mask.astype(np.int64))])
    n = len(mask)
    hi = np.minimum(np.arange(n) + la + 1, n)
    return (c[hi] - c[np.arange(n)]) > 0


def _rate_limit(target: np.ndarray, down_sec: float, up_sec: float) -> np.ndarray:
    """State in [0, 1]; moves toward 1 in down_sec, toward 0 in up_sec (full swing), raised-cosine shaped."""
    dt = 1.0 / CTRL_HZ
    r_dn, r_up = dt / max(down_sec, dt), dt / max(up_sec, dt)
    s = np.empty(len(target), dtype=np.float64)
    cur = 0.0
    for i, t in enumerate(target):
        if t:
            cur = min(cur + r_dn, 1.0)
        else:
            cur = max(cur - r_up, 0.0)
        s[i] = cur
    return 0.5 - 0.5 * np.cos(np.pi * s)


@dataclass
class Envelopes:
    """Control-rate (200 Hz) automation, in dB."""
    ctrl_hz: int
    duck_state: np.ndarray  # 0..1, VO-driven (raised-cosine shaped)
    lift_state: np.ndarray  # 0..1, breathing-window driven
    music_db: np.ndarray
    ambience_db: np.ndarray
    speech: List[Tuple[float, float]]
    breathing: List[Tuple[float, float]]
    params: MixParams = field(default_factory=MixParams)


def build_envelopes(
    total_sec: float,
    speech: Sequence[Tuple[float, float]],
    breathing: Sequence[Tuple[float, float]],
    p: Optional[MixParams] = None,
) -> Envelopes:
    p = p or MixParams()
    n = int(np.ceil(total_sec * CTRL_HZ)) + 1
    tgt = _lookahead(_mask(speech, n), int(round(p.lookahead_sec * CTRL_HZ)))
    duck = _rate_limit(tgt, p.down_sec, p.up_sec)
    bmask = _mask(breathing, n)
    # symmetric ramp: same time to go up and down
    lift = _rate_limit(bmask, p.breath_ramp_sec, p.breath_ramp_sec)
    music_db = p.music_duck_db * duck + p.breath_lift_db * lift
    amb_db = p.amb_duck_db * duck
    return Envelopes(CTRL_HZ, duck, lift, music_db, amb_db, list(speech), list(breathing), p)


def env_gain(db_ctrl: np.ndarray, n_samples: int, start_sample: int = 0) -> np.ndarray:
    """Sample-rate linear gain for samples [start_sample, start_sample + n_samples)."""
    t = (np.arange(n_samples) + start_sample) / SAMPLE_RATE * CTRL_HZ
    return db_to_gain(np.interp(t, np.arange(len(db_ctrl)), db_ctrl)).astype(np.float32)


def envelope_report(env: Envelopes) -> dict:
    """Times and levels of the automation, for documentation."""
    p = env.params
    t = np.arange(len(env.music_db)) / env.ctrl_hz

    def first_at(level_state: np.ndarray, lo: int, hi: int, thr: float, rising: bool) -> Optional[float]:
        seg = level_state[lo:hi]
        idx = np.nonzero(seg >= thr)[0] if rising else np.nonzero(seg <= thr)[0]
        return float(t[lo + idx[0]]) if idx.size else None

    events = []
    for s, e in env.speech:
        lo = max(int((s - 1.5) * env.ctrl_hz), 0)
        hi = min(int((e + 2.5) * env.ctrl_hz), len(t))
        events.append({
            "speech": [round(s, 2), round(e, 2)],
            "duck_starts": first_at(env.duck_state, lo, hi, 0.02, True),
            "duck_full": first_at(env.duck_state, lo, hi, 0.98, True),
            "released_by": first_at(env.duck_state, int(e * env.ctrl_hz), hi, 0.02, False),
            "music_db_at_speech_start": round(float(np.interp(s * env.ctrl_hz, np.arange(len(env.music_db)), env.music_db)), 2),
        })
    lifts = []
    for s, e in env.breathing:
        mid = int((s + e) / 2 * env.ctrl_hz)
        lifts.append({"window": [round(s, 2), round(e, 2)], "music_db_mid": round(float(env.music_db[min(mid, len(env.music_db) - 1)]), 2)})
    return {
        "music_duck_db": p.music_duck_db, "ambience_duck_db": p.amb_duck_db,
        "down_sec": p.down_sec, "up_sec": p.up_sec, "lookahead_sec": p.lookahead_sec,
        "breath_lift_db": p.breath_lift_db, "breath_ramp_sec": p.breath_ramp_sec,
        "speech_regions": len(env.speech),
        "speech_seconds": round(sum(e - s for s, e in env.speech), 2),
        "music_db_min": round(float(env.music_db.min()), 2),
        "music_db_max": round(float(env.music_db.max()), 2),
        "fraction_ducked": round(float((env.duck_state > 0.5).mean()), 3),
        "events": events, "breathing": lifts,
    }


# --------------------------------------------------------------------------------------------
# render
# --------------------------------------------------------------------------------------------


def _place(bus: np.ndarray, x: np.ndarray, start_sec: float, gain: Optional[np.ndarray] = None) -> None:
    s = int(round(start_sec * SAMPLE_RATE))
    if s >= len(bus) or s + len(x) <= 0:
        return
    a = max(-s, 0)
    b = min(len(x), len(bus) - s)
    seg = x[a:b]
    if gain is not None:
        seg = seg * gain[s + a : s + b][:, None]
    bus[s + a : s + b] += seg


def render_mix(
    total_sec: float,
    vo: Sequence[Tuple[float, Path]],
    music_wav: Optional[Path],
    ambience: Sequence[Tuple[float, float, Path]] = (),
    clip_audio: Sequence[Tuple[float, Path, bool]] = (),
    breathing: Sequence[Tuple[float, float]] = (),
    out_path: Path = Path("mix.wav"),
    params: Optional[MixParams] = None,
    dialogue: Sequence[Tuple[float, float]] = (),
    stems_dir: Optional[Path] = None,
) -> Path:
    """Render the full mix to a 48 kHz stereo float WAV (no limiting; master.py follows).

    ``vo``: (start_sec, wav); ``ambience``: (start_sec, duration_sec, wav);
    ``clip_audio``: (start_sec, wav, has_speech[, extra_db[, feature]]); ``breathing``: (start_sec, end_sec);
    ``dialogue``: (start_sec, end_sec) of featured clip voices: they count as speech, so the music and ambience dip under them,
    and a clip flagged ``feature`` plays at ``dialogue_lufs`` with no ducking.
    The envelope report is written next to the output as ``<out>.envelope.json``.

    ``stems_dir``: also write the mix as separate 24-bit stems there (``audio.stems``). The same code builds the mix: the
    four buses (narration, clip sound, score, ambience) are kept apart and summed at the end, so the stems add up to the
    returned mix.
    """
    p = params or MixParams()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(total_sec * SAMPLE_RATE))

    # VO bus. Without stems every source adds into this one array; with stems each source keeps its own bus.
    split = stems_dir is not None
    vo_bus = np.zeros((n, 2), dtype=np.float32)
    music_bus = np.zeros_like(vo_bus) if split else vo_bus
    amb_bus = np.zeros_like(vo_bus) if split else vo_bus
    clip_bus = np.zeros_like(vo_bus) if split else vo_bus
    music_raw = np.zeros_like(vo_bus) if split else None
    prepped: List[Tuple[float, np.ndarray]] = []
    for start, path in vo:
        take = load_48k_stereo(path, declick_sec=p.vo_declick_sec)
        take = prep_vo(take, p) if p.vo_prep else take
        prepped.append((start, take))
        _place(vo_bus, take, start)
    speech = speech_regions(prepped, p.hold_sec, total_sec)
    if dialogue:   # featured clip dialogue dips the music like narration does
        speech = sorted(speech + [(max(a, 0.0), min(b, total_sec)) for a, b in dialogue])
    env = build_envelopes(total_sec, speech, breathing, p)

    # music
    if music_wav is not None:
        music = load_48k_stereo(Path(music_wav))
        if p.music_gain_db is not None:
            music = (music * np.float32(10 ** (p.music_gain_db / 20))).astype(np.float32)
        else:
            music = gain_to_lufs(music, p.music_lufs).astype(np.float32)
        if len(music) < n:
            logger.warning("music is %.1fs shorter than the film; padding with silence (no looping)", (n - len(music)) / SAMPLE_RATE)
        m = music[:n]
        music_bus[: len(m)] += m * env_gain(env.music_db, len(m))[:, None]
        if split:
            music_raw[: len(m)] = m   # the score at its level with no ducking or breathing lift

    # ambience beds: -6 dB under VO
    amb_gain = env_gain(env.ambience_db, n)
    for start, dur, path in ambience:
        bed = load_48k_stereo(Path(path))[: int(round(dur * SAMPLE_RATE))]
        _place(amb_bus, bed, start, amb_gain)

    # clip-native audio
    duck = env.duck_state
    for item in clip_audio:
        start, path, has_speech = item[:3]
        extra_db = float(item[3]) if len(item) > 3 else 0.0  # per-clip trim, e.g. louder pops in a cold open
        clip = load_48k_stereo(Path(path))
        if not np.isfinite(integrated_lufs(clip)):
            continue
        feature = bool(item[4]) if len(item) > 4 else False
        if feature:   # a featured voice: forward, never ducked (the narration yields around it)
            clip = gain_to_lufs(clip, p.dialogue_lufs, max_gain_db=30.0).astype(np.float32)
            _place(clip_bus, clip, start, None)
            continue
        clip = gain_to_lufs(clip, p.clip_lufs, max_gain_db=30.0).astype(np.float32)
        base = (p.clip_speech_extra_db if has_speech else 0.0) + extra_db
        depth = -60.0 if has_speech else p.clip_duck_db  # speech under narration is muted
        db = base + depth * duck
        _place(clip_bus, clip, start, env_gain(db, n))

    mix = vo_bus
    if split:
        from src.audio import stems as ST

        mix = vo_bus + music_bus
        mix += amb_bus
        mix += clip_bus
        ST.write_stems(Path(stems_dir), {"narration": vo_bus, "dialogue": clip_bus, "music_ducked": music_bus,
                                         "music_raw": music_raw, "ambience": amb_bus})
    sf.write(str(out_path), mix, SAMPLE_RATE, subtype="FLOAT")
    report = envelope_report(env)
    out_path.with_suffix(".envelope.json").write_text(json.dumps(report, indent=1))
    return out_path
