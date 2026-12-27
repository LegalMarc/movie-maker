"""Post chain, reference scoring, punctuation clauses and manifest aliases."""

import numpy as np

from src.voice.polish import Chain, apply_chain
from src.voice.reference import Stretch, score
from src.voice.settings import VoiceSettings
from src.voice.synthesizer import _clauses

SR = 48000


def _band_db(x, lo, hi):
    spec = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    return 10 * np.log10(spec[(f >= lo) & (f <= hi)].sum() + 1e-12)


def test_chain_boosts_presence_and_air_and_keeps_length_and_peak():
    rng = np.random.default_rng(1)
    x = (rng.standard_normal(SR * 2) * 0.05).astype(np.float32)
    y = apply_chain(x, SR, Chain(room_wet_db=-90.0, deess_threshold_db=0.0))
    assert len(y) == len(x)
    assert 1.0 < _band_db(y, 3000, 5000) - _band_db(x, 3000, 5000) < 3.5   # about +2 dB presence
    assert _band_db(y, 10000, 14000) - _band_db(x, 10000, 14000) > 1.0     # air shelf
    assert abs(_band_db(y, 200, 800) - _band_db(x, 200, 800)) < 0.5        # low mids untouched
    assert np.max(np.abs(y)) <= 10 ** (-1.0 / 20) + 1e-6


def test_chain_does_not_compress_dynamics():
    t = np.arange(SR) / SR
    quiet = 0.02 * np.sin(2 * np.pi * 300 * t)
    loud = 0.4 * np.sin(2 * np.pi * 300 * t)
    x = np.concatenate([quiet, loud]).astype(np.float32)
    y = apply_chain(x, SR, Chain(room_wet_db=-90.0))
    ratio_in = np.abs(x[SR:]).max() / np.abs(x[:SR]).max()
    ratio_out = np.abs(y[SR:]).max() / np.abs(y[:SR]).max()
    assert abs(ratio_in - ratio_out) / ratio_in < 0.05


def test_deesser_only_cuts_loud_sibilance():
    t = np.arange(SR) / SR
    hiss = (0.3 * np.sin(2 * np.pi * 7000 * t)).astype(np.float32)
    quiet_hiss = hiss * 0.001
    c = Chain(presence_db=0.0, air_db=0.0, room_wet_db=-90.0, deess_threshold_db=-30.0)
    assert _band_db(apply_chain(hiss, SR, c), 6500, 7500) < _band_db(hiss, 6500, 7500) - 2.0
    assert abs(_band_db(apply_chain(quiet_hiss, SR, c), 6500, 7500) - _band_db(quiet_hiss, 6500, 7500)) < 0.5


def test_reference_score_prefers_clean_fluent_boundaried():
    good = Stretch("a", 0, 12, "t", wpm=155, snr_db=35, noise_floor_db=-65, clip_pct=0, max_gap_sec=0.3, confidence=0.99, hf_pct=4, boundary=1.0)
    noisy = Stretch("a", 0, 12, "t", wpm=155, snr_db=15, noise_floor_db=-40, clip_pct=0, max_gap_sec=0.3, confidence=0.99, hf_pct=4, boundary=1.0)
    clipped = Stretch("a", 0, 12, "t", wpm=155, snr_db=35, noise_floor_db=-65, clip_pct=1.0, max_gap_sec=0.3, confidence=0.99, hf_pct=4, boundary=1.0)
    slow = Stretch("a", 0, 12, "t", wpm=100, snr_db=35, noise_floor_db=-65, clip_pct=0, max_gap_sec=0.3, confidence=0.99, hf_pct=4, boundary=1.0)
    assert score(good) > max(score(noisy), score(clipped), score(slow))


def test_clauses_split_at_punctuation_and_merge_short_ones():
    assert _clauses("Behind the mill, ducks wait for old bread, and the espetada, a skewer of meat, is served.")[0] == "Behind the mill,"
    assert _clauses("Yes, and so on.") == ["Yes, and so on."]


def test_manifest_reference_aliases():
    st = VoiceSettings.from_mapping({"reference": "x.m4a", "ref_start": 15.0, "ref_end": 29.5, "post": "natural"})
    assert (st.ref_file, st.ref_start_sec, st.ref_duration_sec, st.post) == ("x.m4a", 15.0, 14.5, "natural")
    assert VoiceSettings().signature() == ""
