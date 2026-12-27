"""Interest-based clip trimming (plan D30). Synthetic signals, one synthetic video, real-file checks."""

import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from src.curate import highlights as H
from src.curate.highlights import VideoInterest, best_windows, interest_curve

FPS = 5.0
MEDIA = Path(__file__).resolve().parents[1] / "data" / "inputs" / "media"


def make_vi(dur=16.0, **over):
    """A plain, calm, sharp, well exposed clip with no audio events. Each override is either an
    array or a callable (t) -> array."""
    n = int(dur * FPS)
    t = np.arange(n) / FPS
    z = np.zeros(n)
    sig = {
        "cam_dx": z.copy(), "cam_dy": z.copy(), "cam_conf": np.full(n, 0.5), "cam_speed": z.copy(),
        "shake": z.copy(), "subj_mean": np.full(n, 3.0), "subj_p90": np.full(n, 4.0),
        "subj_fine": np.full(n, 3.0), "sharp": np.full(n, 800.0), "clip_frac": z.copy(),
        "crush_frac": z.copy(), "luma": np.full(n, 120.0), "luma_std": np.full(n, 40.0),
        "faces": z.copy(), "face_area": z.copy(), "sal_cx": np.full(n, 0.5), "sal_cy": np.full(n, 0.5),
        "sal_size": np.full(n, 0.5), "audio_pos": z.copy(), "audio_speech": z.copy(),
        "audio_handle": z.copy(), "audio_event": z.copy(), "audio_db": np.full(n, -40.0),
    }
    for k, v in over.items():
        sig[k] = v(t) if callable(v) else np.asarray(v, dtype=float)
    return VideoInterest(path="synthetic.mov", duration=dur, fps=FPS, signals=sig, has_audio=True)


def burst(center, width=0.8, height=30.0, base=3.0):
    return lambda t: base + height * np.exp(-0.5 * ((t - center) / (width / 2)) ** 2)


def test_picks_injected_motion_peak():
    vi = make_vi(subj_mean=burst(11.0), subj_p90=burst(11.0, base=4.0))
    (a, b, s), = best_windows(vi, 3.0, max_windows=1)
    assert a <= 11.0 <= b and b - a == pytest.approx(3.0, abs=0.02)


def test_picks_injected_audio_peak():
    ev = lambda t: np.exp(-0.5 * ((t - 5.0) / 0.4) ** 2)
    vi = make_vi(audio_event=ev, audio_pos=lambda t: 0.8 * ev(t))
    (a, b, s), = best_windows(vi, 3.0, max_windows=1)
    assert a <= 5.0 <= b


def test_shaky_motion_does_not_count_as_a_moment():
    # big "motion" at 4 s that is camera shake, a clean burst at 12 s
    vi = make_vi(subj_mean=lambda t: burst(4.0)(t) + burst(12.0)(t) - 3.0,
                 subj_p90=lambda t: burst(4.0, base=4.0)(t) + burst(12.0, base=4.0)(t) - 4.0,
                 shake=lambda t: 6.0 * np.exp(-0.5 * ((t - 4.0) / 1.0) ** 2))
    (a, b, s), = best_windows(vi, 3.0, max_windows=1)
    assert a <= 12.0 <= b


def test_avoids_dead_pocket_segment_and_camera_wobble():
    dead = lambda t: np.where((t > 6) & (t < 10), 5.0, 120.0)
    vi = make_vi(luma=dead, luma_std=lambda t: np.where((t > 6) & (t < 10), 2.0, 40.0),
                 shake=lambda t: np.where(t < 1.2, 5.0, 0.0))
    (a, b, s), = best_windows(vi, 3.0, max_windows=1)
    assert b <= 6.05 or a >= 9.95
    assert a >= 0.5   # not inside the start wobble


def test_prefers_calm_start():
    # identical content, but a handheld lurch at 6.0-6.6 s: windows should not begin inside it
    vi = make_vi(shake=lambda t: np.where((t >= 6.0) & (t < 6.6), 6.0, 0.0), subj_mean=burst(8.0),
                 subj_p90=burst(8.0, base=4.0))
    (a, b, s), = best_windows(vi, 3.0, max_windows=1)
    assert not (6.0 <= a < 6.6)


def test_two_windows_only_when_both_strong():
    two = make_vi(dur=20.0, subj_mean=lambda t: burst(4.0)(t) + burst(15.0)(t) - 3.0,
                  subj_p90=lambda t: burst(4.0, base=4.0)(t) + burst(15.0, base=4.0)(t) - 4.0)
    ws = best_windows(two, 3.0, max_windows=2, check_distinct=False)
    assert len(ws) == 2
    (a1, b1, _), (a2, b2, _) = ws
    assert b1 + 1.0 <= a2 or b2 + 1.0 <= a1   # non-overlapping with the minimum gap
    assert {round(w[0]) for w in ws} != {round(ws[0][0])}

    one = make_vi(dur=20.0, subj_mean=burst(4.0), subj_p90=burst(4.0, base=4.0))
    assert len(best_windows(one, 3.0, max_windows=2, check_distinct=False)) == 1


def test_non_distinct_second_window_is_dropped(monkeypatch):
    two = make_vi(dur=20.0, subj_mean=lambda t: burst(4.0)(t) + burst(15.0)(t) - 3.0,
                  subj_p90=lambda t: burst(4.0, base=4.0)(t) + burst(15.0, base=4.0)(t) - 4.0)
    monkeypatch.setattr(H, "windows_distinct", lambda *a, **k: False)
    assert len(best_windows(two, 3.0, max_windows=2)) == 1
    monkeypatch.setattr(H, "windows_distinct", lambda *a, **k: True)
    assert len(best_windows(two, 3.0, max_windows=2)) == 2


def test_short_clip_returned_whole_and_errors_fall_back():
    vi = make_vi(dur=2.5)
    assert best_windows(vi, 3.0)[0][:2] == (0.0, 2.5)
    bad = VideoInterest(path="x.mov", duration=14.0, fps=FPS, error="boom")
    (a, b, s), = best_windows(bad, 3.0)
    assert (a, b) == (5.5, 8.5) and s == 0.0   # centred inside the 0.5 s wobble trim


def test_speech_is_mildly_negative_unless_flagged():
    vi = make_vi(audio_speech=np.full(80, 0.9))
    neg = interest_curve(vi).interest.mean()
    pos = interest_curve(vi, speech_positive=True).interest.mean()
    base = interest_curve(make_vi()).interest.mean()
    assert neg < base < pos


def test_cache_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "HIGHLIGHT_CACHE_DIR", tmp_path)
    vi = make_vi()
    f = tmp_path / "x.npz"
    H._store(vi, f)
    back = H._load(f)
    assert back is not None and back.fps == vi.fps and back.duration == vi.duration
    assert np.allclose(back.signals["subj_mean"], vi.signals["subj_mean"])


# ---------------------------------------------------------------------------
# Real decoding
# ---------------------------------------------------------------------------

@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg missing")
def test_synthetic_video_motion_burst_is_located(tmp_path):
    out = tmp_path / "burst.mp4"
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "smptebars=s=640x360:r=15:d=12",
           "-f", "lavfi", "-i", "color=c=black:s=140x140:r=15:d=12",
           "-filter_complex", "[0][1]overlay=x='60+150*(t-7)':y=110:enable='between(t,7,9)'",
           "-pix_fmt", "yuv420p", str(out)]
    assert subprocess.run(cmd, capture_output=True).returncode == 0
    vi = H.analyze_video(str(out), use_cache=False)
    assert vi.error is None and abs(vi.duration - 12.0) < 0.3
    (a, b, s), = best_windows(vi, 3.0, max_windows=1)
    assert a <= 8.0 <= b, (a, b)
    curve = interest_curve(vi)
    assert curve.moment[(curve.t >= 7.2) & (curve.t <= 9.0)].max() > 0.5
    assert curve.moment[curve.t < 5.0].max() < 0.3


def test_unreadable_file_does_not_raise(tmp_path):
    p = tmp_path / "nope.mov"
    p.write_bytes(b"not a movie")
    vi = H.analyze_video(str(p), use_cache=False)
    assert vi.error
    assert best_windows(vi, 3.0)


@pytest.mark.slow
@pytest.mark.skipif(not (MEDIA / "IMG_2577.MOV").exists(), reason="real footage not present")
def test_real_clip_window_inside_clip_and_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "HIGHLIGHT_CACHE_DIR", tmp_path)
    p = str(MEDIA / "IMG_2577.MOV")
    t0 = time.time()
    vi = H.analyze_video(p)
    first = time.time() - t0
    H._mem.clear()
    t0 = time.time()
    vi2 = H.analyze_video(p)
    cached = time.time() - t0
    assert vi.error is None and 9.0 < vi.duration < 11.0
    assert cached < first / 5
    for a, b, s in best_windows(vi2, 3.0, check_distinct=False):
        assert 0.4 <= a and b <= vi.duration + 1e-6 and b - a == pytest.approx(3.0, abs=0.02)
