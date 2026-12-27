"""Envelope math for the D7 mix automation."""

import numpy as np
import pytest

from src.audio.mix import CTRL_HZ, MixParams, build_envelopes, envelope_report, env_gain


def _at(env_db, t):
    return float(np.interp(t * CTRL_HZ, np.arange(len(env_db)), env_db))


def test_music_ducks_14_db_and_returns_to_unity():
    env = build_envelopes(30.0, speech=[(10.0, 14.0)], breathing=[])
    assert _at(env.music_db, 5.0) == pytest.approx(0.0, abs=1e-6)
    assert _at(env.music_db, 12.0) == pytest.approx(-14.0, abs=1e-6)
    assert _at(env.music_db, 20.0) == pytest.approx(0.0, abs=1e-6)


def test_lookahead_dip_starts_250ms_before_speech():
    env = build_envelopes(30.0, speech=[(10.0, 14.0)], breathing=[])
    # still flat just before the look-ahead point, already moving shortly after it
    assert _at(env.music_db, 9.745) > -0.05
    assert _at(env.music_db, 9.85) < -0.5
    # music is already well down when speech starts (250 ms of a 350 ms ramp)
    assert _at(env.music_db, 10.0) < -8.0


def test_down_ramp_350ms_up_ramp_900ms():
    env = build_envelopes(30.0, speech=[(10.0, 14.0)], breathing=[])
    t_start = 10.0 - 0.25
    assert _at(env.music_db, t_start + 0.35) == pytest.approx(-14.0, abs=0.3)
    # up ramp takes 900 ms from speech end
    assert _at(env.music_db, 14.0 + 0.45) == pytest.approx(-7.0, abs=0.5)  # raised cosine midpoint
    assert _at(env.music_db, 14.0 + 0.95) == pytest.approx(0.0, abs=0.2)
    # and it is genuinely slower than the down ramp
    assert _at(env.music_db, 14.0 + 0.35) < -9.0


def test_ramps_are_monotonic_and_smooth():
    env = build_envelopes(30.0, speech=[(10.0, 14.0)], breathing=[])
    d = np.diff(env.music_db)
    assert d.min() > -14.0 / 0.35 / CTRL_HZ * 1.6  # steepest slope bounded (raised cosine peak is pi/2 x linear)


def test_short_gaps_do_not_release_duck_when_merged():
    # two VO regions 0.3 s apart are merged upstream; the envelope itself must not recover fully in 0.3 s
    env = build_envelopes(30.0, speech=[(10.0, 11.0), (11.3, 13.0)], breathing=[])
    assert _at(env.music_db, 11.15) < -10.0


def test_breathing_lift_plus_3db_with_1s_ramps():
    env = build_envelopes(40.0, speech=[], breathing=[(10.0, 16.0)])
    assert _at(env.music_db, 5.0) == pytest.approx(0.0, abs=1e-6)
    assert _at(env.music_db, 13.0) == pytest.approx(3.0, abs=1e-6)
    assert _at(env.music_db, 10.5) == pytest.approx(1.5, abs=0.2)  # halfway up a 1 s ramp
    assert _at(env.music_db, 18.0) == pytest.approx(0.0, abs=1e-6)


def test_ambience_ducks_6db():
    env = build_envelopes(30.0, speech=[(10.0, 14.0)], breathing=[(20.0, 25.0)])
    assert _at(env.ambience_db, 12.0) == pytest.approx(-6.0, abs=1e-6)
    assert _at(env.ambience_db, 22.0) == pytest.approx(0.0, abs=1e-6)  # no lift on ambience


def test_env_gain_converts_db_to_linear():
    g = env_gain(np.full(10 * CTRL_HZ, -6.0), 48000)
    assert g[0] == pytest.approx(10 ** (-6 / 20), rel=1e-4)


def test_envelope_report_lists_events():
    env = build_envelopes(30.0, speech=[(10.0, 14.0)], breathing=[(20.0, 25.0)])
    rep = envelope_report(env)
    assert rep["speech_regions"] == 1
    ev = rep["events"][0]
    assert ev["duck_starts"] == pytest.approx(9.75, abs=0.05)
    assert ev["duck_full"] == pytest.approx(10.1, abs=0.1)
    assert rep["breathing"][0]["music_db_mid"] == pytest.approx(3.0, abs=0.01)
    assert rep["music_db_min"] == pytest.approx(-14.0, abs=0.01)
