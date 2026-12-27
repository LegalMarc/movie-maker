import numpy as np
import pytest

from src.music import shaper
from src.music.cue_sheet import ArcPoint, Cue

SR = shaper.SR


def flat_noise(sec, amp=0.1, seed=1):
    rng = np.random.default_rng(seed)
    x = (amp * rng.standard_normal(int(sec * SR))).astype("float32")
    return np.stack([x, x], axis=1)


def rms_db(x, a, b):
    seg = x[int(a * SR):int(b * SR)]
    return 10 * np.log10(np.mean(seg.astype("float64") ** 2) + 1e-12)


def test_rider_gives_a_flat_signal_the_requested_contour():
    cue = Cue("t", 0, 40, "x", 120, "A minor", 4, 5,
              [ArcPoint(0, "verse", 3), ArcPoint(10, "build", 8), ArcPoint(20, "chorus", 9), ArcPoint(30, "breakdown", 3)],
              transition_in="hit")
    x = flat_noise(44)
    y, stats = shaper.ride_to_arc(x, cue)
    assert rms_db(y, 22, 28) - rms_db(y, 2, 8) > 2.5      # capped polish: chorus above the verse by most of the 3 dB cap each way
    assert rms_db(y, 33, 38) < rms_db(y, 22, 28) - 2.5     # breakdown drops back
    assert stats["ride_max_db"] <= 3.0 + 1e-6 and stats["ride_min_db"] >= -3.0 - 1e-6
    # overall level preserved within a couple of dB
    assert abs(rms_db(y, 0, 40) - rms_db(x, 0, 40)) < 2.5


def test_rider_leaves_an_already_correct_signal_alone():
    cue = Cue("t", 0, 40, "x", 120, "A minor", 4, 5, [ArcPoint(0, "verse", 3), ArcPoint(20, "chorus", 9)], transition_in="hit")
    t = np.arange(44 * SR) / SR
    env = 10 ** ((shaper.DB_PER_STEP * np.array(cue.target_curve(np.clip(t, 0, 40))) - 20) / 20)
    x = (flat_noise(44) * env[:, None]).astype("float32")
    y, stats = shaper.ride_to_arc(x, cue)
    assert stats["ride_mean_abs_db"] < 1.2


def test_rider_does_not_boost_silence():
    cue = Cue("t", 0, 20, "x", 120, "A minor", 4, 5, [ArcPoint(0, "chorus", 9), ArcPoint(10, "breakdown", 2)], transition_in="hit")
    x = flat_noise(24)
    x[int(10 * SR):int(16 * SR)] = 0.0
    y, _ = shaper.ride_to_arc(x, cue)
    assert np.abs(y[int(11 * SR):int(15 * SR)]).max() == 0.0
