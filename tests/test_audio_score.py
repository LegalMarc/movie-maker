"""Score length math (D9): exact length, no looping, Movement IV taken from its end."""

import numpy as np
import pytest
import soundfile as sf

from src.audio.loudness import SAMPLE_RATE
from src.music.ace_generator import (
    trim_trailing_silence,
    assemble_score_from_movements,
    plan_score_segments,
)

SR = SAMPLE_RATE


def test_plan_lengths_account_for_crossfades():
    durs = [95.0, 95.0, 140.0, 90.0]
    plan = plan_score_segments(durs, 4.0)
    segs = [p[0] for p in plan]
    assert segs == [99.0, 99.0, 144.0, 90.0]
    assert sum(segs) - 3 * 4.0 == pytest.approx(sum(durs))
    assert [p[1] for p in plan] == [0.0, 95.0, 190.0, 330.0]


def test_plan_rejects_movement_shorter_than_crossfade():
    with pytest.raises(ValueError):
        plan_score_segments([95.0, 3.0, 100.0, 90.0], 4.0)


def _ramp_wav(path, sec, value_offset):
    # sample value encodes absolute position so trimming direction is checkable
    n = int(sec * SR)
    x = (np.arange(n) / n * 0.5 + value_offset).astype(np.float32)
    sf.write(path, np.stack([x, x], axis=1), SR, subtype="FLOAT")


def test_assemble_exact_length_end_fade_and_last_from_end(tmp_path):
    wavs = []
    for i in range(4):
        p = tmp_path / f"m{i}.wav"
        _ramp_wav(p, 30.0, 0.0)
        wavs.append(p)
    durs = [12.0, 12.0, 14.0, 10.0]
    out = assemble_score_from_movements(wavs, durs, tmp_path / "score.wav", crossfade_sec=2.0, final_fade_sec=3.0)
    y, sr = sf.read(out, dtype="float32")
    assert sr == SR
    assert len(y) == int(round(sum(durs) * SR))
    assert abs(y[-1, 0]) < 1e-3  # faded to silence
    # last movement is taken from its END: before the fade, the value near the film end is the
    # ramp's top (~0.5), not its start (~0)
    pre_fade = y[int((sum(durs) - 3.5) * SR), 0]
    assert pre_fade > 0.4


def test_assemble_never_loops_short_movement_raises(tmp_path):
    wavs = []
    for i in range(4):
        p = tmp_path / f"m{i}.wav"
        _ramp_wav(p, 8.0, 0.0)
        wavs.append(p)
    with pytest.raises(ValueError):
        assemble_score_from_movements(wavs, [12.0, 12.0, 14.0, 10.0], tmp_path / "s.wav", crossfade_sec=2.0)


def test_crossfade_is_equal_power(tmp_path):
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    for p in (a, b):
        sf.write(p, np.full((20 * SR, 2), 0.5, np.float32), SR, subtype="FLOAT")
    # uncorrelated check is overkill; for identical material the equal-power sum bumps +3 dB at the midpoint
    out = assemble_score_from_movements([a, b], [10.0, 10.0], tmp_path / "s.wav", crossfade_sec=4.0, final_fade_sec=1.0)
    y, _ = sf.read(out, dtype="float32")
    mid = y[int(10.0 * SR) + 2 * SR - 4 * SR // 2 + 0, 0]  # midpoint of overlap (t = 8..12 s)
    assert 0.5 <= mid <= 0.5 * np.sqrt(2) + 1e-3


def test_trailing_silence_is_trimmed_and_cadence_lands_on_the_end(tmp_path):
    # 20 s of tone, then 8 s of silence (like the cached Movement IV take)
    tone = (0.3 * np.sin(2 * np.pi * 220 * np.arange(20 * SR) / SR)).astype(np.float32)
    x = np.concatenate([tone, np.zeros(8 * SR, np.float32)])
    wav = tmp_path / "last.wav"
    sf.write(wav, np.stack([x, x], 1), SR, subtype="FLOAT")
    trimmed = trim_trailing_silence(np.stack([x, x], 1))
    assert 19.5 * SR <= len(trimmed) <= 20.3 * SR
    first = tmp_path / "first.wav"
    sf.write(first, np.stack([tone, tone], 1), SR, subtype="FLOAT")
    out = assemble_score_from_movements([first, wav], [8.0, 10.0], tmp_path / "s.wav", crossfade_sec=2.0, final_fade_sec=1.0)
    y, _ = sf.read(out, dtype="float32")
    # the last 3 s before the 1 s safety fade are still music, not silence
    seg = y[int((18.0 - 3.0) * SR): int(17.0 * SR + 0.5 * SR)]
    assert np.sqrt(np.mean(seg ** 2)) > 0.05


def test_too_short_after_trim_raises(tmp_path):
    tone = (0.3 * np.sin(2 * np.pi * 220 * np.arange(6 * SR) / SR)).astype(np.float32)
    x = np.concatenate([tone, np.zeros(20 * SR, np.float32)])
    wav = tmp_path / "last.wav"
    sf.write(wav, np.stack([x, x], 1), SR, subtype="FLOAT")
    with pytest.raises(ValueError):
        assemble_score_from_movements([wav, wav], [8.0, 10.0], tmp_path / "s.wav", crossfade_sec=2.0)
