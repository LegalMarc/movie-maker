"""Beat grid and cut snapping (plan D29). Synthetic signals plus real score movements."""

from pathlib import Path

import numpy as np
import pytest

from src.audio import beats
from src.audio.beats import BeatGrid, TempoSegment, beat_grid_from_samples, snap_cuts

SR = 44100
MUSIC = Path(__file__).resolve().parents[1] / "data" / "inputs" / "music" / "ace_movements_ext"


def click_track(bpm_segments, sr=SR, accent_every=4, seed=0):
    """Decaying-sine clicks. bpm_segments: [(seconds, bpm)]. Every `accent_every`-th click of a
    segment is louder and lower. Returns (samples, beat_times, accent_times)."""
    rng = np.random.default_rng(seed)
    total = sum(s for s, _ in bpm_segments)
    x = rng.normal(0, 0.002, int(total * sr)).astype(np.float32)
    beat_t, acc_t = [], []
    t0 = 0.0
    for dur, bpm in bpm_segments:
        period = 60.0 / bpm
        k = 0
        t = t0 + 0.2
        while t < t0 + dur - 0.1:
            accent = accent_every and k % accent_every == 0
            f = 120.0 if accent else 1800.0
            amp = 0.9 if accent else 0.45
            n = int(0.06 * sr)
            tt = np.arange(n) / sr
            i = int(t * sr)
            x[i:i + n] += (amp * np.sin(2 * np.pi * f * tt) * np.exp(-tt * 70)).astype(np.float32)[: len(x) - i]
            beat_t.append(t)
            if accent:
                acc_t.append(t)
            t += period
            k += 1
        t0 += dur
    return x, np.array(beat_t), np.array(acc_t)


@pytest.mark.parametrize("bpm", [78.0, 100.0, 133.5])
def test_click_track_tempo_within_one_percent(bpm):
    x, bt, _ = click_track([(40.0, bpm)])
    g = beat_grid_from_samples(x, SR)
    assert abs(g.tempo - bpm) / bpm < 0.01, g.tempos


@pytest.mark.parametrize("bpm", [100.0, 133.5])
def test_click_track_beats_land_on_clicks(bpm):
    x, bt, _ = click_track([(40.0, bpm)])
    g = beat_grid_from_samples(x, SR)
    # every detected beat (after the first second) is within 30 ms of a click
    b = g.beats[g.beats > 1.0]
    d = np.array([np.min(np.abs(bt - v)) for v in b])
    assert (d < 0.03).mean() > 0.95
    # and the grid covers the clicks: nearly all clicks have a beat nearby
    cov = np.array([np.min(np.abs(g.beats - v)) for v in bt[2:-2]])
    assert (cov < 0.03).mean() > 0.95


def test_downbeats_follow_accents():
    x, bt, acc = click_track([(48.0, 110.0)], accent_every=4)
    g = beat_grid_from_samples(x, SR)
    d = np.array([np.min(np.abs(acc - v)) for v in g.downbeats[1:-1]])
    assert d.size > 5 and (d < 0.04).mean() > 0.9
    assert dict(g.meters)[g.meters[0][0]] == 4


def test_five_beat_bar_detected():
    x, bt, acc = click_track([(60.0, 105.0)], accent_every=5)
    g = beat_grid_from_samples(x, SR)
    assert g.meters[0][1] == 5


def test_tempo_change_followed_per_section():
    x, bt, _ = click_track([(30.0, 90.0), (30.0, 120.0)])
    g = beat_grid_from_samples(x, SR, sections=[30.0])
    assert len(g.tempos) == 2
    assert abs(g.tempos[0].bpm - 90.0) < 1.0 and abs(g.tempos[1].bpm - 120.0) < 1.2
    late = g.beats[g.beats > 31.0]
    d = np.array([np.min(np.abs(bt - v)) for v in late])
    assert (d < 0.03).mean() > 0.95


def test_tempo_change_followed_without_sections():
    x, bt, _ = click_track([(45.0, 90.0), (45.0, 120.0)])
    g = beat_grid_from_samples(x, SR)
    assert abs(g.tempo_at(10.0) - 90.0) < 2.0
    assert abs(g.tempo_at(80.0) - 120.0) < 2.5


# ---------------------------------------------------------------------------
# snap_cuts
# ---------------------------------------------------------------------------

def make_grid(beat_times, downbeat_every=4, onsets=()):
    b = np.asarray(beat_times, dtype=float)
    on = np.asarray(onsets, dtype=float)
    return BeatGrid(duration=float(b[-1] + 1), frame_rate=43.0, tempos=[TempoSegment(0, float(b[-1]), 120.0)],
                    beats=b, downbeats=b[::downbeat_every], onset_times=on,
                    onset_strengths=np.ones(len(on)))


def test_snap_moves_to_nearby_beat_and_respects_max_shift():
    g = make_grid(np.arange(0, 60, 0.5))
    out = snap_cuts([3.57, 8.9, 14.2], g, max_shift=0.15)
    assert abs(out[0] - 3.5) < 1e-9
    assert abs(out[1] - 9.0) < 1e-9
    assert out[2] == 14.2   # nothing within 0.15 s: left alone
    assert all(abs(o - c) <= 0.15 + 1e-9 for o, c in zip(out, [3.57, 8.9, 14.2]))


def test_snap_prefers_downbeat_over_slightly_closer_beat():
    g = BeatGrid(duration=10, frame_rate=43.0, tempos=[TempoSegment(0, 10, 120.0)],
                 beats=np.array([1.0, 1.9, 2.0, 2.1]), downbeats=np.array([1.0, 2.0]),
                 onset_times=np.zeros(0), onset_strengths=np.zeros(0))
    assert snap_cuts([2.06], g, max_shift=0.15) == [2.0]   # the beat at 2.1 is closer, the downbeat wins
    assert snap_cuts([2.13], g, max_shift=0.15) == [2.1]   # downbeat out of reach (0.13 + 0 vs 0.03 + 0.04)


def test_snap_never_moves_protected_times():
    g = make_grid(np.arange(0, 60, 0.5))
    cuts = [4.04, 10.06, 16.02, 22.1]
    out = snap_cuts(cuts, g, protected=[10.06, 22.1])
    assert out[1] == 10.06 and out[3] == 22.1
    assert out[0] != 4.04 or out[0] == 4.0


def test_snap_keeps_order_and_min_shot():
    g = make_grid(np.arange(0, 60, 0.5))
    rng = np.random.default_rng(3)
    cuts = np.cumsum(rng.uniform(1.4, 3.2, 25)).tolist()
    out = snap_cuts(cuts, g, max_shift=0.15, min_shot=1.4)
    assert out == sorted(out)
    gaps_in = np.diff(cuts)
    gaps_out = np.diff(out)
    assert np.all(gaps_out >= np.minimum(1.4, gaps_in) - 1e-9)
    assert np.all(gaps_out >= 1.4 - 1e-9)   # inputs here are all >= 1.4


def test_snap_does_not_shrink_a_tight_pair_below_min_shot():
    g = make_grid([1.0, 1.1, 2.5, 2.6, 4.0])
    # shots of 1.45 s; snapping 2.45 -> 2.5 and 1.0 stays would give 1.5, fine. Make one that would break:
    out = snap_cuts([1.05, 2.5], g, max_shift=0.15, min_shot=1.4)   # 1.05 -> 1.1 would make 1.4 (ok);
    assert out[1] - out[0] >= 1.4 - 1e-9
    out = snap_cuts([1.1, 2.55], g, max_shift=0.15, min_shot=1.45)  # 2.55 -> 2.5 would make 1.4 < 1.45
    assert out[1] - out[0] >= 1.45 - 1e-9


def test_snap_falls_back_to_strong_onsets():
    g = make_grid([0.0, 10.0], onsets=[5.05])
    out = snap_cuts([5.0, 7.0], g, max_shift=0.15)
    assert abs(out[0] - 5.05) < 1e-9 and out[1] == 7.0


def test_snap_empty_and_no_targets():
    g = make_grid([0.0, 1.0])
    assert snap_cuts([], g) == []


# ---------------------------------------------------------------------------
# Real score movements
# ---------------------------------------------------------------------------

REAL = {
    "arrival": 79.0,
    "peaks": 93.6,
    "milestone_finale": 93.0,
    "villages": 125.3,
}


@pytest.mark.slow
@pytest.mark.skipif(not MUSIC.exists(), reason="score movements not present")
@pytest.mark.parametrize("name,bpm", sorted(REAL.items()))
def test_real_movement_tempo_and_alignment(name, bpm):
    f = next(MUSIC.glob(f"mov_{name}*.wav"))
    g = beats.beat_grid(f)
    assert abs(g.tempo - bpm) / bpm < 0.02
    a = beats.beat_onset_alignment(g)
    # onset energy at the beats is far above the track average and a half-period shifted grid
    assert a["mean_env_at_beats"] > 4 * a["mean_env_overall"]
    shifted = BeatGrid(**{**g.__dict__, "beats": g.beats + np.median(np.diff(g.beats)) / 2})
    assert a["mean_env_at_beats"] > 1.5 * beats.beat_onset_alignment(shifted)["mean_env_at_beats"]
