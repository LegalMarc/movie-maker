import numpy as np
import pytest

from src.music import critic
from src.music.cue_sheet import ArcPoint, Cue

SR = 48000


def make_cue(bpm=120, dur=40.0):
    arc = [ArcPoint(0, "intro", 2), ArcPoint(8, "build", 8), ArcPoint(16, "chorus", 9), ArcPoint(28, "breakdown", 3)]
    return Cue("t", 0, dur, "x", bpm, "A minor", 4, 5, arc, transition_in="hit")


def pulse_train(bpm, dur, env=None, seed=0):
    """Kick-like clicks on the beat plus low sustained pad, amplitude shaped by env(t)."""
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    t = np.arange(n) / SR
    x = 0.05 * np.sin(2 * np.pi * 110 * t) + 0.03 * np.sin(2 * np.pi * 440 * t) + 0.01 * rng.standard_normal(n)
    beat = 60.0 / bpm
    for k in range(int(dur / beat)):
        i = int(k * beat * SR)
        m = min(n - i, int(0.12 * SR))
        tt = np.arange(m) / SR
        x[i:i + m] += 0.5 * np.sin(2 * np.pi * (60 + 120 * np.exp(-tt / 0.02)) * tt) * np.exp(-tt / 0.05)
    if env is not None:
        x *= env(t)
    return x.astype("float32")


def arc_env(t):
    """Amplitude that follows the cue's own target curve at about 1.6 dB per energy step."""
    tgt = np.array(make_cue().target_curve(np.clip(t, 0, 40)))
    return 10 ** ((1.6 * tgt - 16) / 20)


def test_envelope_follows_arc_scores_high_and_flat_scores_low():
    cue = make_cue()
    good = critic.analyze_signal(pulse_train(120, 40, arc_env), SR, cue)
    flat = critic.analyze_signal(pulse_train(120, 40, None), SR, cue)
    assert good.metrics["arc_corr"] > 0.85
    assert good.terms["arc"] > flat.terms["arc"] + 0.3
    assert good.terms["peak"] > 0.8
    assert good.score > flat.score


def test_peak_placement_error_when_peak_is_misplaced():
    cue = make_cue()
    wrong = lambda t: np.interp(t, [0, 8, 24, 32, 40], [0.9, 0.3, 0.2, 0.2, 1.0])  # peak at the end, arc wants it at 16-28
    rep = critic.analyze_signal(pulse_train(120, 40, wrong), SR, cue)
    assert rep.metrics["peak_err_sec"] > 8
    assert rep.terms["peak"] < 0.3


def test_tempo_estimate_and_score():
    x = pulse_train(120, 40, arc_env)
    m = critic.to_mono_analysis(x, SR)
    rep = critic.tempo_report(m, 120)
    assert abs(rep["bpm_eff"] - 120) < 1.0
    assert abs(rep["tempo_est"] - 120) < 3.0 or abs(rep["tempo_est"] - 60) < 2.0
    assert critic.tempo_score(rep, 120) > 0.8
    # same audio scored against a wrong request is penalised
    rep2 = critic.tempo_report(m, 100)
    assert critic.tempo_score(rep2, 100) < critic.tempo_score(rep, 120)


def test_beat_phase_is_found():
    bpm, shift = 120, 0.13
    x = pulse_train(bpm, 30, None)
    x = np.concatenate([np.zeros(int(shift * SR), dtype="float32"), x])
    rep = critic.tempo_report(critic.to_mono_analysis(x, SR), bpm)
    beat = 60 / bpm
    ph = rep["beat_phase_sec"]
    assert min(abs(ph - shift), abs(ph - shift - beat), abs(ph - shift + beat)) < 0.04


def test_clipping_is_rejected():
    cue = make_cue()
    x = np.clip(pulse_train(120, 40, arc_env) * 12, -1, 1)
    rep = critic.analyze_signal(x, SR, cue)
    assert rep.rejected and "clipping" in rep.rejected


def test_vocal_flag_rejects():
    cue = make_cue()
    rep = critic.analyze_signal(pulse_train(120, 40, arc_env), SR, cue, vocals={"available": 1.0, "fraction": 0.5, "max": 0.9})
    assert rep.rejected and "vocals" in rep.rejected
    ok = critic.analyze_signal(pulse_train(120, 40, arc_env), SR, cue, vocals={"available": 1.0, "fraction": 0.0, "max": 0.1})
    assert ok.rejected is None


def test_dead_air_detected():
    cue = make_cue()
    x = pulse_train(120, 40, arc_env)
    x[int(20 * SR):int(24 * SR)] = 0.0
    rep = critic.analyze_signal(x, SR, cue)
    assert rep.metrics["longest_quiet_sec"] >= 3.0
    assert rep.terms["dead_air"] < 0.5
    clean = critic.analyze_signal(pulse_train(120, 40, arc_env), SR, cue)
    assert clean.terms["dead_air"] == 1.0


def test_reach_penalises_short_music_with_silent_tail():
    cue = make_cue()
    x = pulse_train(120, 40, arc_env)
    x[int(30 * SR):] = 0.0
    rep = critic.analyze_signal(x, SR, cue, need_sec=40)
    assert rep.metrics["music_sec"] == pytest.approx(30, abs=0.3)
    assert rep.terms["reach"] < 0.7


def test_trailing_silence_cut_threshold():
    x = np.concatenate([0.1 * np.ones(SR * 3), np.zeros(SR * 5)]).astype("float32")
    cut = critic.trailing_silence_cut(x, SR)
    assert cut == pytest.approx(3 * SR, abs=SR // 4)


def test_onset_term_prefers_busier_peaks():
    cue = make_cue()
    sparse = np.arange(0, 40, 1.0)
    dense = np.concatenate([np.arange(0, 16, 1.0), np.arange(16, 28, 0.25), np.arange(28, 40, 1.0)])
    s1, _ = critic.onset_terms(sparse, cue)
    s2, d2 = critic.onset_terms(dense, cue)
    assert s2 > s1 and s2 > 0.8


def test_fullness_penalises_band_limited_signal():
    cue = make_cue()
    t = np.arange(40 * SR) / SR
    thin = (0.3 * np.sin(2 * np.pi * 3000 * t)).astype("float32")
    full = pulse_train(120, 40, arc_env)
    a = critic.analyze_signal(thin, SR, cue)
    b = critic.analyze_signal(full, SR, cue)
    assert b.terms["fullness"] > a.terms["fullness"]


def test_weakest_segment_points_at_flat_build():
    cue = make_cue()
    flat_build = lambda t: np.interp(t, [0, 8, 16, 28, 40], [0.15, 0.15, 1.0, 0.25, 0.1])
    # a build that stays flat at 0.15 until the chorus: arc wants a ramp over 8..16
    rep = critic.analyze_signal(pulse_train(120, 40, flat_build), SR, cue)
    span = critic.weakest_segment(rep, cue, min_sec=6)
    assert span is None or (span[0] < 28 and span[1] > 4)


def test_weights_sum_to_one():
    assert sum(critic.WEIGHTS.values()) == pytest.approx(1.0)


def test_lead_is_sliced_before_analysis():
    arc = [ArcPoint(0, "chorus", 9)]
    cue = Cue("t", 30, 20, "x", 120, "A minor", 4, 9, arc, transition_in="crossfade_bars", crossfade_bars=2)
    lead = cue.lead_sec
    quiet = np.zeros(int(lead * SR), dtype="float32")
    x = np.concatenate([quiet, pulse_train(120, 20, None)])
    rep = critic.analyze_signal(x, SR, cue)
    assert rep.metrics["music_sec"] == pytest.approx(20, abs=0.4)
