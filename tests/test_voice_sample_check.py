"""Guided new project, step 3: voice sample measurements on synthetic WAVs (clean, clipped, noisy, too short, music)."""
import numpy as np
import pytest
import soundfile as sf

from src.voice import sample_check as SC

SR = 24000
RNG = np.random.default_rng(7)


def speechlike(seconds, amp=0.2, f0=120.0, seed=1):
    """Voiced bursts (harmonics of f0, syllable-length) with short gaps and a longer pause after every few syllables, over a faint room."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    y = np.zeros(n)
    pos, k = 0.0, 0
    while pos < seconds:
        syl = 0.16 + 0.1 * rng.random()
        a, b = int(pos * SR), min(int((pos + syl) * SR), n)
        tt = t[a:b]
        f = f0 * (1 + 0.15 * np.sin(2 * np.pi * 0.7 * pos + k))
        burst = sum(np.sin(2 * np.pi * f * h * tt) / h for h in range(1, 9))
        env = np.hanning(b - a) ** 0.7 * (0.55 + 0.45 * rng.random())
        y[a:b] += burst * env
        pos += syl + 0.05 + 0.04 * rng.random()
        k += 1
        if k % 5 == 0:
            pos += 0.35 + 0.2 * rng.random()
    y = y / np.max(np.abs(y)) * amp
    return y + 0.0006 * rng.standard_normal(n)


def chord(seconds, amp=0.2):
    t = np.arange(int(seconds * SR)) / SR
    y = sum(np.sin(2 * np.pi * f * t) for f in (220.0, 277.18, 329.63, 440.0)) * (1 + 0.04 * np.sin(2 * np.pi * 0.3 * t))
    return y / np.max(np.abs(y)) * amp


def write(tmp_path, name, y):
    p = tmp_path / name
    sf.write(str(p), np.clip(y, -1, 1).astype("float32"), SR, subtype="PCM_16")
    return p


def codes(rep, level=None):
    return {f.code for f in rep.flags if level is None or f.level == level}


def test_clean_speechlike_sample_has_no_problems_and_sane_numbers(tmp_path):
    rep = SC.measure_sample(write(tmp_path, "clean.wav", speechlike(11.0)), classifier=False)
    assert rep.error is None and rep.usable
    assert codes(rep) == set(), [f.text for f in rep.flags]
    assert rep.duration_sec == pytest.approx(11.0, abs=0.05)
    assert rep.clip_pct == 0.0
    assert rep.noise_floor_dbfs < -50 and rep.snr_db > 25
    assert -45 < rep.loudness_lufs < -15
    assert 15 < rep.pause_pct < 60 and rep.level_std_db > SC.MUSIC_LEVEL_STD_DB


def test_loudness_follows_bs1770_for_a_reference_tone(tmp_path):
    t = np.arange(int(8 * SR)) / SR
    rep = SC.measure_sample(write(tmp_path, "tone.wav", 0.1 * np.sin(2 * np.pi * 997 * t)), classifier=False)
    assert rep.loudness_lufs == pytest.approx(-23.0, abs=0.3)       # a -20 dBFS peak 997 Hz sine, mono: -23.0 LUFS
    assert rep.peak_dbfs == pytest.approx(-20.0, abs=0.1)


def test_clipped_sample_is_flagged_as_an_error(tmp_path):
    rep = SC.measure_sample(write(tmp_path, "hot.wav", speechlike(11.0) * 6.0), classifier=False)
    assert "clipped" in codes(rep, "error")
    assert rep.clip_pct >= SC.CLIP_ERROR_PCT and rep.clipped_runs > 5
    assert not rep.usable


def test_noisy_sample_is_flagged_as_an_error(tmp_path):
    noisy = speechlike(11.0, amp=0.2) + 0.03 * np.random.default_rng(3).standard_normal(int(11 * SR))   # white noise near -30 dBFS
    rep = SC.measure_sample(write(tmp_path, "noisy.wav", noisy), classifier=False)
    assert "noisy" in codes(rep, "error")
    assert rep.noise_floor_dbfs > SC.NOISE_ERROR_DBFS


def test_slightly_noisy_sample_only_warns(tmp_path):
    y = speechlike(11.0, amp=0.2) + 0.0035 * np.random.default_rng(3).standard_normal(int(11 * SR))
    rep = SC.measure_sample(write(tmp_path, "room.wav", y), classifier=False)
    assert "noisy" in codes(rep, "warn") and "noisy" not in codes(rep, "error")
    assert rep.usable


def test_too_short_sample_is_flagged_and_a_borderline_one_only_warns(tmp_path):
    short = SC.measure_sample(write(tmp_path, "short.wav", speechlike(2.5)), classifier=False)
    assert "too_short" in codes(short, "error") and not short.usable
    borderline = SC.measure_sample(write(tmp_path, "b.wav", speechlike(6.5)), classifier=False)
    assert "short" in codes(borderline, "warn") and borderline.usable
    assert "too_short" not in codes(borderline)


def test_music_is_flagged_and_speech_is_not(tmp_path):
    music = SC.measure_sample(write(tmp_path, "music.wav", chord(11.0)), classifier=False)
    assert "music" in codes(music, "error")
    speech = SC.measure_sample(write(tmp_path, "speech.wav", speechlike(11.0)), classifier=False)
    assert "music" not in codes(speech)


def test_music_under_the_voice_is_caught_as_noise_or_music(tmp_path):
    mixed = speechlike(11.0, amp=0.15) + chord(11.0, amp=0.12)
    rep = SC.measure_sample(write(tmp_path, "mix.wav", mixed), classifier=False)
    assert codes(rep, "error") & {"noisy", "music"}


def test_classifier_alone_only_warns_and_with_the_heuristic_it_is_an_error():
    speech = SC.measure_signal(speechlike(11.0), SR, "x", classifier_share=0.6, windows=False)
    assert [(f.code, f.level) for f in speech.flags if f.code == "music"] == [("music", "warn")]
    assert speech.usable
    music = SC.measure_signal(chord(11.0), SR, "x", classifier_share=0.6, windows=False)
    assert "classifier hears music" in next(f.text for f in music.flags if f.code == "music")


def test_long_recording_with_a_ruined_start_offers_a_clean_window(tmp_path):
    bad = speechlike(14.0, seed=2) * 8.0                      # clipped
    good = speechlike(16.0, seed=3)
    rep = SC.measure_sample(write(tmp_path, "long.wav", np.concatenate([bad, good])), classifier=False)
    assert rep.duration_sec == pytest.approx(30.0, abs=0.1)
    assert rep.windows and rep.windows[0].start == 0.0 and not rep.windows[0].ok
    assert "clipped" in {f.code for f in rep.windows[0].flags}
    best = rep.best_window
    assert best is not None and best.ok and best.start >= 14.0 - 1e-6 and best.end - best.start == pytest.approx(10.0)


def test_short_file_has_no_windows(tmp_path):
    rep = SC.measure_sample(write(tmp_path, "ten.wav", speechlike(10.0)), classifier=False)
    assert rep.windows == [] and rep.best_window is None


def test_unreadable_file_reports_an_error_without_raising(tmp_path):
    p = tmp_path / "broken.m4a"
    p.write_bytes(b"not audio")
    rep = SC.measure_sample(p, classifier=False)
    assert rep.error and not rep.usable and "unreadable" in codes(rep, "error")


def test_check_folder_lists_audio_sorted_and_ignores_other_files(tmp_path):
    write(tmp_path, "b.wav", speechlike(6.0))
    write(tmp_path, "a.wav", speechlike(6.0))
    (tmp_path / "reading_script.txt").write_text("words")
    (tmp_path / ".hidden.wav").write_bytes(b"x")
    reps = SC.check_folder(tmp_path, classifier=False)
    assert [r.name for r in reps] == ["a.wav", "b.wav"]
    d = reps[0].to_dict()
    assert {"duration_sec", "loudness_lufs", "noise_floor_dbfs", "clip_pct", "flags", "usable", "windows"} <= set(d)
    assert SC.check_folder(tmp_path / "missing", classifier=False) == []
