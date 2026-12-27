"""Speech gate: window planning, the energy VAD on synthetic audio, verdict caching and the SoundAnalysis fallback."""

import json

import numpy as np
import pytest

from src.audio import speech_gate as G
from src.core import config


def rows_for(speech_seconds, total=20.0, label="speech", conf=0.8):
    """Classifier rows (1 s windows, 0.5 s hop) with ``label`` at ``conf`` over the given [start, end) spans."""
    out = []
    t = 0.0
    while t + 1.0 <= total + 1e-9:
        on = any(s <= t and t + 1.0 <= e + 1e-9 for s, e in speech_seconds)
        out.append((t, {label: conf} if on else {"wind": 0.9}))
        t += 0.5
    return out


# ------------------------------------------------------------------------ pure window logic

def test_speech_intervals_use_the_planner_labels_and_threshold():
    rows = [(0.0, {"speech": 0.9}), (0.5, {"babble": 0.31}), (1.0, {"chatter": 0.29}), (1.5, {"laughter": 0.99}),
            (2.0, {"wind": 0.9}), (2.5, {"whispering": 0.3})]
    assert G.speech_intervals(rows) == [(0.0, 1.0), (0.5, 1.5), (2.5, 3.5)]      # laughter is not speech for Whisper
    assert G.speech_intervals(rows, labels=("speech",)) == [(0.0, 1.0)]


def test_merge_intervals_joins_overlaps_and_small_gaps():
    assert G.merge_intervals([(5, 6), (0, 1), (1.5, 2)], gap=0.4) == [[0, 1], [1.5, 2], [5, 6]]
    assert G.merge_intervals([(5, 6), (0, 1), (1.5, 2)], gap=1.0) == [[0, 2], [5, 6]]


def test_plan_windows_pads_merges_and_gates():
    iv = G.speech_intervals(rows_for([(4.0, 7.0), (8.0, 10.0)]))
    speech, sp_sec, windows, whole = G.plan_windows(iv, 60.0)
    assert speech and not whole
    assert windows == [[3.5, 10.5]]                     # the 1 s gap merges, then 0.5 s of padding on both ends
    assert sp_sec == pytest.approx(5.0)
    # two far-apart stretches stay two windows
    _, _, windows, _ = G.plan_windows(G.speech_intervals(rows_for([(2.0, 4.0), (30.0, 32.0)], total=60.0)), 60.0)
    assert windows == [[1.5, 4.5], [29.5, 32.5]]


def test_plan_windows_needs_enough_speech_or_enough_of_the_clip():
    assert G.plan_windows([(1.0, 2.0)], 60.0)[0] is False                      # 1 s of 60 s: below both rules
    assert G.plan_windows([(1.0, 2.5)], 60.0)[0] is True                       # 1.5 s reaches the minimum
    assert G.plan_windows([(0.0, 1.0)], 5.0)[0] is True                        # 1 s of 5 s is 20 %, over the planner's 15 %
    assert G.plan_windows([], 10.0) == (False, 0.0, [], False)
    assert G.plan_windows([(0.0, 5.0)], 0.0)[0] is False


def test_windows_covering_most_of_the_clip_become_one_whole_file_window():
    speech, _, windows, whole = G.plan_windows([(0.0, 9.0)], 10.0)
    assert speech and whole and windows == [[0.0, 10.0]]


def test_intervals_are_clipped_to_the_clip():
    _, sp_sec, windows, _ = G.plan_windows([(-1.0, 3.0), (58.0, 62.0)], 60.0)
    assert sp_sec == pytest.approx(5.0) and windows[0][0] == 0.0 and windows[-1][1] == 60.0


# ------------------------------------------------------------------------ energy VAD

def _speechlike(seconds, rate=16000, f0=150.0):
    """A voiced signal: a harmonic stack with formant-like emphasis around 400 to 2500 Hz and a 4 Hz syllable envelope."""
    t = np.arange(int(seconds * rate)) / rate
    x = np.zeros_like(t)
    for k in range(1, 30):
        f = f0 * k
        if f > 3800:
            break
        x += np.exp(-(((f - 900.0) / 900.0) ** 2)) * np.sin(2 * np.pi * f * t)
    env = 0.55 + 0.45 * np.sin(2 * np.pi * 4.0 * t)
    return (0.25 * x / np.abs(x).max() * env).astype(np.float32)


def test_vad_rows_find_the_voiced_stretch():
    rate = 16000
    rng = np.random.default_rng(0)
    noise = lambda s: (0.01 * rng.standard_normal(int(s * rate))).astype(np.float32)
    audio = np.concatenate([noise(3), _speechlike(3) + noise(3), noise(3)])
    rows = G.vad_rows(audio, rate)
    assert rows and rows[0][0] == 0.0
    at = lambda t: min(rows, key=lambda r: abs(r[0] - t))[1]["speech"]
    assert at(1.0) < 0.15                        # noise only
    assert at(4.0) > 0.5                         # the voiced stretch
    assert at(7.5) < 0.15
    iv = G.speech_intervals(rows, labels=("speech",))
    assert iv and min(s for s, _ in iv) >= 2.0 and max(e for _, e in iv) <= 7.0


def test_vad_rows_on_silence_and_noise_find_nothing():
    rate = 16000
    rng = np.random.default_rng(1)
    assert not G.speech_intervals(G.vad_rows(np.zeros(rate * 4, np.float32), rate), labels=("speech",))
    noise = (0.05 * rng.standard_normal(rate * 6)).astype(np.float32)
    assert not G.speech_intervals(G.vad_rows(noise, rate), labels=("speech",))
    assert G.vad_rows(np.zeros(100, np.float32), rate) == []


# ------------------------------------------------------------------------ verdict and cache

@pytest.fixture
def media(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(G, "_probe", lambda p: (True, 20.0))
    f = tmp_path / "clip.mov"
    f.write_bytes(b"x" * 100)
    return f


def test_gate_caches_the_verdict_per_file(media):
    calls = []

    def detector(path):
        calls.append(path)
        return rows_for([(4.0, 8.0)])

    v = G.gate(media, detector=detector)
    assert v.speech and v.windows == [[3.5, 8.5]] and v.method == "custom" and not v.whole_file
    assert G.is_cached(media)                                       # now cached
    again = G.gate(media, detector=detector)
    assert len(calls) == 1 and again == v                           # served from data/cache/speechgate
    assert list((config.CACHE_DIR / "speechgate").glob("*.json"))
    media.write_bytes(b"y" * 101)                                   # the file changed: a new verdict
    assert not G.is_cached(media)
    G.gate(media, detector=detector)
    assert len(calls) == 2


def test_gate_is_cached_never_computes(media):
    assert G.is_cached(media) is False
    assert not (config.CACHE_DIR / "speechgate").exists()


def test_gate_files_without_audio_are_not_run_through_a_detector(media, monkeypatch):
    monkeypatch.setattr(G, "_probe", lambda p: (False, 5.0))
    v = G.gate(media, detector=lambda p: pytest.fail("the detector must not run"))
    assert not v.speech and not v.has_audio and v.method == "none" and v.windows == []


def test_gate_failure_is_a_cached_no_speech_verdict(media):
    calls = []

    def boom(path):
        calls.append(1)
        raise RuntimeError("cannot decode")

    v = G.gate(media, detector=boom)
    assert not v.speech and v.method == "error" and "cannot decode" in v.error
    G.gate(media, detector=boom)
    assert len(calls) == 1                                          # a broken file is not retried on every run


def test_gate_falls_back_to_the_vad_when_soundanalysis_refuses(media, monkeypatch):
    def refuse(path):
        raise RuntimeError("SoundAnalysis cannot open")

    monkeypatch.setattr(G, "_soundanalysis_rows", refuse)
    monkeypatch.setattr(G, "_vad_rows_for", lambda p: rows_for([(2.0, 6.0)], label="speech"))
    v = G.gate(media)
    assert v.method == "vad" and v.speech and v.windows == [[1.5, 6.5]]


def test_gate_uses_soundanalysis_rows_when_available(media, monkeypatch):
    monkeypatch.setattr(G, "_soundanalysis_rows", lambda p: rows_for([(0.0, 20.0)], label="babble"))
    v = G.gate(media)
    assert v.method == "soundanalysis" and v.whole_file and v.windows == [[0.0, 20.0]]


def test_verdict_round_trips_through_json(media):
    v = G.gate(media, detector=lambda p: rows_for([(4.0, 8.0)]))
    assert G.GateVerdict.from_dict(json.loads(json.dumps(v.to_dict()))) == v
    assert v.window_sec == pytest.approx(5.0)
