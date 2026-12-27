"""Tests for src/render/framing.py (solver, renderer, portrait fill, Vision)."""
import itertools
import random
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from src.core.models import MotionEffect
from src.render import framing
from src.render.framing import FocalInfo, protected_box, solve_ken_burns

ALL_MOTIONS = [m for m in MotionEffect]
OUT = (1920, 1080)


def _check(img_w, img_h, focal, motion, dur=5.0):
    s, e = solve_ken_burns(img_w, img_h, *OUT, motion, focal, dur)
    aspect = OUT[0] / OUT[1]
    P = protected_box(focal, img_w, img_h)
    for r in (s, e):
        assert abs(r.w / r.h - aspect) < 1e-9
        assert r.x >= -1e-6 and r.y >= -1e-6 and r.x1 <= img_w + 1e-6 and r.y1 <= img_h + 1e-6
        if P:
            assert framing._contains(r, P)
    # linear edge interpolation: every intermediate rect contains P too
    if P:
        for u in (0.1, 0.37, 0.5, 0.9):
            x0 = s.x + (e.x - s.x) * u; y0 = s.y + (e.y - s.y) * u
            x1 = s.x1 + (e.x1 - s.x1) * u; y1 = s.y1 + (e.y1 - s.y1) * u
            assert x0 <= P[0] + 1e-6 and y0 <= P[1] + 1e-6 and x1 >= P[2] - 1e-6 and y1 >= P[3] - 1e-6
    return s, e


@pytest.mark.parametrize("motion", ALL_MOTIONS)
@pytest.mark.parametrize("img", [(4032, 3024), (3024, 4032), (3840, 2160), (2160, 3840)])
@pytest.mark.parametrize("faces", [
    [(0.01, 0.05, 0.10, 0.20)],                                  # near left/top edge
    [(0.88, 0.02, 0.99, 0.15)],                                  # near top-right corner
    [(0.40, 0.80, 0.52, 0.97)],                                  # near bottom
    [(0.20, 0.30, 0.30, 0.45), (0.62, 0.33, 0.72, 0.48)],       # two faces apart
    [],                                                          # no faces
])
def test_faces_always_contained(motion, img, faces):
    focal = FocalInfo(faces=faces, salient=(0.3, 0.3, 0.7, 0.7), aspect=img[0] / img[1])
    _check(*img, focal, motion)


def test_randomised_faces():
    rnd = random.Random(7)
    for _ in range(300):
        img = rnd.choice([(4032, 3024), (3024, 4032), (3840, 2160), (2160, 3840)])
        faces = []
        for _ in range(rnd.randint(1, 3)):
            w = rnd.uniform(0.04, 0.14); h = w * rnd.uniform(1.0, 1.4)
            x = rnd.uniform(0, 1 - w); y = rnd.uniform(0, 1 - h)
            faces.append((x, y, x + w, y + h))
        focal = FocalInfo(faces=faces, aspect=img[0] / img[1])
        for m in ALL_MOTIONS:
            P = protected_box(focal, *img)
            w1, h1 = framing._rect_at_zoom(*img, OUT[0] / OUT[1], 1.0)
            if (P[2] - P[0]) <= w1 and (P[3] - P[1]) <= h1:  # guarantee only when it can fit
                _check(*img, focal, m)


def test_unfittable_faces_fall_back_without_error():
    # faces spread across the whole frame of a landscape image cannot fit a 16:9 rect
    faces = [(0.0, 0.0, 0.1, 0.2), (0.9, 0.8, 1.0, 1.0)]
    focal = FocalInfo(faces=faces, aspect=4 / 3)
    for m in ALL_MOTIONS:
        s, e = solve_ken_burns(4032, 3024, *OUT, m, focal, 5)
        assert s.w <= 4032 + 1e-6 and e.w <= 4032 + 1e-6


def test_zoom_range_modest_and_zoom_in_zooms():
    focal = FocalInfo(salient=(0.3, 0.3, 0.7, 0.7), aspect=16 / 9)
    s, e = solve_ken_burns(3840, 2160, *OUT, MotionEffect.KEN_BURNS_ZOOM_IN, focal, 5)
    assert s.w > e.w and e.w >= s.w / 1.2201
    s2, e2 = solve_ken_burns(3840, 2160, *OUT, MotionEffect.KEN_BURNS_ZOOM_OUT, focal, 5)
    assert s2.w < e2.w


def test_pans_move_in_requested_direction():
    focal = FocalInfo(aspect=4 / 3)
    s, e = solve_ken_burns(4032, 3024, *OUT, MotionEffect.KEN_BURNS_PAN_RIGHT, focal, 5)
    assert e.x > s.x
    s, e = solve_ken_burns(4032, 3024, *OUT, MotionEffect.KEN_BURNS_PAN_LEFT, focal, 5)
    assert e.x < s.x


def test_portrait_pan_travels_vertically():
    focal = FocalInfo(aspect=3 / 4)
    s, e = solve_ken_burns(3024, 4032, *OUT, MotionEffect.KEN_BURNS_PAN_RIGHT, focal, 5, pace="deliberate")
    assert abs(e.y - s.y) > 0.05 * 4032 and abs(e.x - s.x) < 1e-6


def test_render_ken_burns_produces_correct_clip(tmp_path):
    img = Image.effect_mandelbrot((600, 400), (-2.2, -1.2, 1.0, 1.2), 30).convert("RGB")
    focal = FocalInfo(aspect=1.5)
    s, e = solve_ken_burns(600, 400, 320, 180, MotionEffect.KEN_BURNS_ZOOM_IN, focal, 1.0)
    out = framing.render_ken_burns(img, s, e, 1.0, 15, 320, 180, tmp_path / "kb.mp4")
    probe = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                            "-show_entries", "stream=width,height,pix_fmt,nb_read_frames,color_space",
                            "-of", "csv=p=0", str(out)], capture_output=True, text=True).stdout.strip()
    assert probe.startswith("320,180,yuv420p") and "15" in probe and "bt709" in probe


def test_portrait_fill_filter_runs(tmp_path):
    out = tmp_path / "pf.mp4"
    fc = "[0:v]format=yuv420p[g];" + framing.portrait_video_fill_filter(640, 360, "g", "v")
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=180x320:d=0.3:r=10",
                        "-filter_complex", fc, "-map", "[v]", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=width,height,pix_fmt",
                            "-of", "csv=p=0", str(out)], capture_output=True, text=True).stdout
    assert probe.strip() == "640,360,yuv420p"
    assert framing.portrait_fit_size(2160, 3840, 1920, 1080) == (606, 1080)


MEDIA = Path(__file__).resolve().parents[1] / "data" / "inputs" / "media"
REAL = ["IMG_1200.HEIC", "IMG_1210.HEIC", "IMG_1239.HEIC"]


@pytest.mark.slow
@pytest.mark.skipif(not all((MEDIA / f).exists() for f in REAL), reason="media not present")
@pytest.mark.parametrize("name", REAL)
def test_vision_analysis_and_solver_on_real_photos(name, tmp_path, monkeypatch):
    monkeypatch.setattr(framing, "CACHE_DIR", tmp_path / "cache")
    info = framing.analyze(MEDIA / name)
    assert info.faces, "Vision should find faces in these couple selfies"
    for b in info.faces:
        assert 0 <= b[0] < b[2] <= 1 and 0 <= b[1] < b[3] <= 1
    again = framing.analyze(MEDIA / name)               # served from the JSON cache
    assert again == info and list((tmp_path / "cache").glob("*.json"))
    w, h = (4032, 3024) if info.aspect > 1 else (3024, 4032)
    for m in ALL_MOTIONS:
        _check(w, h, info, m)


# ------------------------------------------------------------ v6 E8: pace caps, ease, variety

import math


def _peaks(s, e, dur):
    return framing.motion_stats(s, e, dur)


@pytest.mark.parametrize("motion", ALL_MOTIONS)
@pytest.mark.parametrize("img", [(4032, 3024), (3024, 4032), (3840, 2160), (2160, 3840)])
@pytest.mark.parametrize("dur", [1.2, 1.8, 3.0, 6.0])
def test_calm_pace_respects_caps_and_keeps_faces(motion, img, dur):
    faces = [(0.35, 0.25, 0.46, 0.40)]
    focal = FocalInfo(faces=faces, salient=(0.3, 0.2, 0.7, 0.8), aspect=img[0] / img[1])
    s, e = _check(*img, focal, motion, dur)
    m = _peaks(s, e, dur)
    caps = framing.PACE_CAPS["calm"]
    assert m["pan_x_peak"] <= caps["pan_x"] * 1.01
    assert m["pan_y_peak"] <= caps["pan_y"] * 1.01
    assert m["zoom_peak"] <= caps["zoom"] * 1.01


def test_portrait_tilt_regression_nodding():
    # v5 behaviour: a portrait pan swept the whole image height in ~2 s.
    focal = FocalInfo(aspect=3 / 4)
    s0, e0 = solve_ken_burns(3024, 4032, *OUT, MotionEffect.KEN_BURNS_PAN_RIGHT, focal, 1.8, pace="energetic")
    assert _peaks(s0, e0, 1.8)["pan_y_peak"] > 0.5
    s, e = solve_ken_burns(3024, 4032, *OUT, MotionEffect.KEN_BURNS_PAN_RIGHT, focal, 1.8)
    assert _peaks(s, e, 1.8)["pan_y_peak"] <= framing.PACE_CAPS["calm"]["pan_y"] * 1.01
    # the calm portrait "pan" becomes a gentle zoom instead of a dead still
    assert e.w < s.w * 0.97


def test_deliberate_is_faster_than_calm_and_keeps_a_real_tilt():
    focal = FocalInfo(aspect=3 / 4)
    sc, ec = solve_ken_burns(3024, 4032, *OUT, MotionEffect.KEN_BURNS_PAN_RIGHT, focal, 6.0)
    sd, ed = solve_ken_burns(3024, 4032, *OUT, MotionEffect.KEN_BURNS_PAN_RIGHT, focal, 6.0, pace="deliberate")
    assert _peaks(sd, ed, 6.0)["pan_y_peak"] > _peaks(sc, ec, 6.0)["pan_y_peak"]
    assert _peaks(sd, ed, 6.0)["pan_y_peak"] <= framing.PACE_CAPS["deliberate"]["pan_y"] * 1.01
    assert abs(ed.y - sd.y) > 0.05 * 4032 * 0.5


def test_unknown_pace_rejected():
    with pytest.raises(ValueError):
        solve_ken_burns(4032, 3024, *OUT, MotionEffect.KEN_BURNS_ZOOM_IN, FocalInfo(aspect=4 / 3), 5, pace="wild")


def test_static_is_untouched_by_pace():
    s, e = solve_ken_burns(4032, 3024, *OUT, MotionEffect.STATIC, FocalInfo(aspect=4 / 3), 5)
    assert s == e


def test_limit_motion_noop_when_within_caps_and_energetic_uncapped():
    a, b = framing.Rect(0, 0, 1000, 562.5), framing.Rect(10, 0, 1000, 562.5)
    assert framing.limit_motion(a, b, 10.0) == (a, b)
    big = framing.Rect(1000, 0, 1000, 562.5)
    assert framing.limit_motion(a, big, 1.0, "energetic") == (a, big)
    la, lb = framing.limit_motion(a, big, 1.0)
    assert abs(lb.x - la.x) < abs(big.x - a.x)


def test_pan_ease_is_gentle_and_monotone():
    n = 400
    xs = [framing.pan_ease(i / n) for i in range(n + 1)]
    assert xs[0] == 0.0 and abs(xs[-1] - 1.0) < 1e-9
    assert all(b >= a - 1e-12 for a, b in zip(xs, xs[1:]))
    v = [(b - a) * n for a, b in zip(xs, xs[1:])]
    assert v[0] < 0.01 and v[-1] < 0.01               # no abrupt start or stop
    assert max(v) == pytest.approx(framing.PEAK_FACTOR, rel=0.02)
    assert max(v) < 1.6                                # steadier than smootherstep (1.875)
    assert abs(framing.pan_ease(0.3) + framing.pan_ease(0.7) - 1.0) < 1e-9   # symmetric


def test_motion_axis_labels():
    M = MotionEffect
    assert framing.motion_axis(M.KEN_BURNS_PAN_LEFT) == "x"
    assert framing.motion_axis(M.KEN_BURNS_PAN_LEFT, portrait_src=True) == "y"
    assert framing.motion_axis("ken_burns_zoom_out") == "z"
    assert framing.motion_axis(M.STATIC) == "none"


def _axes(ms, port):
    return [framing.motion_axis(m, p) for m, p in zip(ms, port)]


def test_vary_motion_axes_no_consecutive_same_axis_landscape():
    M = MotionEffect
    ms = [M.KEN_BURNS_PAN_RIGHT] * 4 + [M.KEN_BURNS_ZOOM_IN] * 4 + [M.KEN_BURNS_PAN_LEFT, M.KEN_BURNS_PAN_RIGHT]
    port = [False] * len(ms)
    out = framing.vary_motion_axes(ms, port)
    ax = _axes(out, port)
    assert all(a != b for a, b in zip(ax, ax[1:])), ax
    assert all(isinstance(o, MotionEffect) for o in out)
    assert framing.vary_motion_axes(out, port) == out           # idempotent


def test_vary_motion_axes_mixed_orientation_and_direction():
    M = MotionEffect
    ms = [M.KEN_BURNS_PAN_LEFT, M.KEN_BURNS_PAN_RIGHT, M.KEN_BURNS_PAN_LEFT, M.KEN_BURNS_ZOOM_IN, M.KEN_BURNS_ZOOM_IN]
    port = [False, True, False, False, False]
    out = framing.vary_motion_axes(ms, port)
    ax = _axes(out, port)
    # no portrait tilt survives, and the landscape neighbours never repeat an axis
    assert "y" not in ax
    for i in range(1, len(ax)):
        if not (port[i] and port[i - 1]):
            assert ax[i] != ax[i - 1] or ax[i] == "none", (i, ax)
    # an all-portrait run can only zoom, but the direction alternates
    run = framing.vary_motion_axes([M.KEN_BURNS_ZOOM_IN] * 4, [True] * 4)
    assert run == [M.KEN_BURNS_ZOOM_IN, M.KEN_BURNS_ZOOM_OUT, M.KEN_BURNS_ZOOM_IN, M.KEN_BURNS_ZOOM_OUT]


def test_vary_motion_axes_static_resets_and_strings_roundtrip():
    out = framing.vary_motion_axes(["ken_burns_pan_left", "static", "ken_burns_pan_left"], [False] * 3)
    assert out == ["ken_burns_pan_left", "static", "ken_burns_pan_left"]
    with pytest.raises(ValueError):
        framing.vary_motion_axes(["static"], [False, True])


def test_vary_motion_axes_allow_tilt_keeps_portrait_pans():
    M = MotionEffect
    out = framing.vary_motion_axes([M.KEN_BURNS_PAN_LEFT], [True], allow_tilt=True)
    assert out == [M.KEN_BURNS_PAN_LEFT]


def test_random_sequences_never_repeat_axis_for_landscape():
    rnd = random.Random(3)
    for _ in range(100):
        ms = [rnd.choice([m for m in MotionEffect if m != MotionEffect.STATIC]) for _ in range(rnd.randint(2, 12))]
        port = [False] * len(ms)
        ax = _axes(framing.vary_motion_axes(ms, port), port)
        assert all(a != b for a, b in zip(ax, ax[1:]))
