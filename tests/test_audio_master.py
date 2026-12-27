"""Master hits the broadcast targets on a synthetic signal."""

import shutil

import numpy as np
import pytest
import soundfile as sf

from src.audio.loudness import SAMPLE_RATE, integrated_lufs
from src.audio.master import master, measure

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required")


def _program(sec=40.0, amp=0.01):
    """Speech-like bursts plus a few sharp peaks, deliberately very quiet."""
    sr = SAMPLE_RATE
    rng = np.random.default_rng(7)
    t = np.arange(int(sec * sr)) / sr
    env = (np.sin(2 * np.pi * 0.4 * t) > -0.2).astype(float)
    x = amp * env * (np.sin(2 * np.pi * 220 * t) + 0.5 * np.sin(2 * np.pi * 1100 * t) + 0.3 * rng.standard_normal(len(t)))
    for k in range(int((sec - 3) // 6)):
        x[int((3 + 6 * k) * sr)] += 8 * amp  # sample-level transients
    return np.stack([x, x * 0.9], axis=1).astype(np.float32)


def test_master_hits_targets(tmp_path):
    src, dst = tmp_path / "in.wav", tmp_path / "out.wav"
    sf.write(src, _program(), SAMPLE_RATE, subtype="FLOAT")
    r = master(src, dst)
    assert r["input_I"] < -35
    assert r["output_I"] == pytest.approx(-16.0, abs=0.5)
    assert r["output_TP"] <= -0.95
    assert r["output_LRA"] <= 12.5
    assert r["meets_target"]
    info = sf.info(dst)
    assert info.samplerate == 48000
    # independent check with our own BS.1770 implementation
    y, _ = sf.read(dst, dtype="float64")
    assert integrated_lufs(y) == pytest.approx(r["output_I"], abs=0.3)


def test_numpy_lufs_matches_ffmpeg(tmp_path):
    p = tmp_path / "t.wav"
    x = _program(20.0, amp=0.05)
    sf.write(p, x, SAMPLE_RATE, subtype="FLOAT")
    assert integrated_lufs(x.astype(np.float64)) == pytest.approx(measure(p)["I"], abs=0.15)


def test_hot_signal_is_brought_down_under_true_peak_target(tmp_path):
    src, dst = tmp_path / "hot.wav", tmp_path / "out.wav"
    x = np.clip(_program(30.0, amp=0.4) * 2.5, -1.0, 1.0)
    sf.write(src, x, SAMPLE_RATE, subtype="FLOAT")
    r = master(src, dst)
    assert r["output_TP"] <= -0.95
    assert r["output_I"] == pytest.approx(-16.0, abs=0.7)
