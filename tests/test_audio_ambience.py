"""Ambience selection logic (synthetic) and a real-archive check (gated)."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.audio import ambience as A
from src.audio.loudness import SAMPLE_RATE, integrated_lufs

SR = SAMPLE_RATE
MEDIA = Path(__file__).resolve().parents[1] / "data" / "inputs" / "media"


def _win(t0, labels, rms=-40.0, crest=12.0, jump=0.0, clip=0.0, src="a.mov"):
    w = A.WindowInfo(src, t0, rms, crest, jump, clip, labels)
    return w


def test_speech_music_vehicle_windows_rejected():
    hint = A.hint_labels("ocean")
    for labels, why in [
        ({"speech": 0.5, "ocean": 0.6}, "speech"),
        ({"laughter": 0.3, "ocean": 0.6}, "speech"),
        ({"music": 0.6, "ocean": 0.4}, "music"),
        ({"engine": 0.5, "ocean": 0.4}, "vehicle"),
        ({"door_slam": 0.6, "ocean": 0.4}, "handling"),
    ]:
        w = _win(0, labels)
        A.score_window(w, hint)
        assert w.reject == why, (labels, w.reject)


def test_acoustic_rejections():
    hint = {}
    base = {"wind": 0.6}
    for kw, why in [({"rms": -70.0}, "near_silence"), ({"clip": 0.01}, "clipping"),
                    ({"crest": 30.0}, "crest"), ({"jump": 20.0}, "lf_thump")]:
        w = _win(0, base, **kw)
        A.score_window(w, hint)
        assert w.reject == why


def test_clean_ambient_window_accepted_and_hint_boosts_score():
    plain, hinted = _win(0, {"ocean": 0.6, "wind": 0.2}), _win(0, {"ocean": 0.6, "wind": 0.2})
    A.score_window(plain, {})
    A.score_window(hinted, A.hint_labels("ocean surf"))
    assert plain.reject is None and hinted.reject is None
    assert hinted.score > plain.score


def test_unlabelled_room_tone_rejected():
    w = _win(0, {"silence": 0.5})
    A.score_window(w, {})
    assert w.reject == "no_ambience_label"


def test_hint_matching_is_word_based():
    assert "bird" not in A.hint_labels("water bubbling steam")  # 'tea' must not match 'steam'
    assert "boiling" in A.hint_labels("water bubbling steam")
    assert "ocean" in A.hint_labels("Coastal waves")
    assert A.hint_labels(None) == {}


def test_find_runs_requires_contiguity_and_min_length():
    wins = [_win(0.5 * i, {"ocean": 0.6}) for i in range(10)]  # 5.5 s contiguous
    for w in wins:
        A.score_window(w, {})
    wins.append(_win(10.0, {"speech": 0.9}))
    wins[-1].reject = "speech"
    wins += [_win(12.0 + 0.5 * i, {"wind": 0.6}) for i in range(3)]  # 2.5 s: too short
    for w in wins[-3:]:
        A.score_window(w, {})
    runs = A.find_runs(wins, min_run_sec=4.5)
    assert len(runs) == 1 and runs[0].t0 == 0.0 and runs[0].t1 == pytest.approx(5.5)


def test_equal_power_join_length_and_gain():
    a = np.ones((SR * 3, 2)); b = np.ones((SR * 3, 2))
    j = A.equal_power_join(a, b, 2 * SR)
    assert len(j) == 4 * SR
    assert j[:SR].max() == pytest.approx(1.0) and j[3 * SR :].max() == pytest.approx(1.0)
    assert j[SR : 3 * SR].max() <= np.sqrt(2) + 1e-6  # equal power: at most +3 dB at the midpoint
    assert j[SR : 3 * SR].min() >= 0.99


def test_fit_to_duration_exact_and_loops_with_crossfade():
    segs = [np.random.default_rng(i).standard_normal((SR * 5, 2)) for i in range(2)]
    out = A.fit_to_duration(segs, 30.0, 2.0)
    assert len(out) == 30 * SR


def test_fade_and_loudness_target(tmp_path):
    x = np.random.default_rng(0).standard_normal((SR * 20, 2)) * 0.1
    y = A._fade(x, 1.5, 1.5)
    assert abs(y[0]).max() < 1e-3 and abs(y[-1]).max() < 1e-3
    assert integrated_lufs(x * 0.1) < integrated_lufs(x)


def test_build_returns_none_without_usable_audio(tmp_path):
    assert A.build_ambience_bed([], 30.0, tmp_path / "bed.wav", "ocean", cache_dir=tmp_path) is None
    assert A.build_ambience_bed([tmp_path / "missing.mov"], 30.0, tmp_path / "bed.wav", None, cache_dir=tmp_path) is None


real = pytest.mark.skipif(
    not (MEDIA / "IMG_1669.MOV").exists() or not A.soundanalysis_available(),
    reason="needs the trip archive and Apple SoundAnalysis",
)


@pytest.mark.slow
@real
def test_real_garden_bed_is_speech_free_and_at_level(tmp_path):
    files = [MEDIA / f"IMG_{n}.MOV" for n in (3612, 3613, 3615, 3669, 3671)]
    out = A.build_ambience_bed(files, 30.0, tmp_path / "bed.wav", "birds garden", cache_dir=tmp_path / "c")
    assert out is not None
    x, sr = sf.read(out, dtype="float64")
    assert sr == SR and len(x) == 30 * SR
    assert integrated_lufs(x) == pytest.approx(-30.0, abs=0.5)
    speech = A._speech_conf(out)
    assert speech < A.SPEECH_REJECT


@pytest.mark.slow
@real
def test_real_clip_audio_extraction(tmp_path):
    info = A.extract_clip_audio_info(MEDIA / "IMG_1669.MOV", 1.0, 4.0, tmp_path / "clip.wav")
    assert info is not None and info.path.exists()
    x, sr = sf.read(info.path)
    assert sr == SR and len(x) == 4 * SR and abs(x[0]).max() < 1e-3
    assert isinstance(info.has_speech, bool)
