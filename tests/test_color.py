"""Tests for src/render/color.py (LUT generation, tone mapping, grading)."""
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.render import color


@pytest.fixture(scope="module")
def luts(tmp_path_factory):
    d = tmp_path_factory.mktemp("luts")
    # small lattice keeps the test fast; the shipped LUTs are 65^3
    return color.generate_luts(d, n=17)


def _lattice_grey(fn, n=33):
    g = np.linspace(0, 1, n)
    return fn(np.stack([g, g, g], -1))


def test_cube_parses_and_in_range(luts):
    for p in luts.values():
        t = color.read_cube(p)
        assert t.shape == (17, 17, 17, 3)
        assert t.min() >= -1e-6 and t.max() <= 1 + 1e-6
        assert np.isfinite(t).all()


def test_shipped_luts_exist_with_their_sizes():
    paths = color.ensure_luts()
    assert set(paths) == set(color.LUT_KEYS)
    for key, p in paths.items():
        assert f"LUT_3D_SIZE {97 if key == color.GRADE_LUT else 65}" in p.read_text()[:200], key


@pytest.mark.parametrize("fn", [color.hlg_transform, color.srgb_transform])
def test_grey_ramp_monotonic_and_near_neutral(fn):
    out = _lattice_grey(fn)
    luma = out @ np.array([0.2126, 0.7152, 0.0722])
    assert np.all(np.diff(luma) > -1e-9), "luminance must be monotonic"
    mid = out[len(out) // 2]
    assert mid.max() - mid.min() < 0.08, "mid grey stays near neutral (warm tint only)"
    assert mid[0] >= mid[2], "warm: red >= blue in the midtones"
    assert out[0].max() < 0.06, "blacks lifted but not milky"
    assert out[-1].min() > 0.9, "white stays white"


def test_hlg_highlight_shoulder_has_no_hard_clip():
    g = np.linspace(0.75, 1.0, 40)
    out = color.hlg_transform(np.stack([g, g, g], -1))
    luma = out @ np.array([0.2126, 0.7152, 0.0722])
    steps = np.diff(luma)
    assert np.all(steps >= 0), "never decreases"
    assert np.all(np.diff(steps) <= 1e-9), "concave: smooth roll-off, no knee corner"
    assert luma[0] < 0.88 and steps[:20].min() > 1e-4, "highlight detail below 90% signal survives"
    assert luma[-1] <= 1.0


def test_hlg_saturated_2020_colour_does_not_go_nan_or_oog():
    pts = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 0.9, 0.2], [0.05, 0.9, 0.9]], float)
    out = color.hlg_transform(pts)
    assert np.isfinite(out).all() and out.min() >= 0 and out.max() <= 1


def test_skin_hue_protected():
    skin = np.array([[0.80, 0.58, 0.46], [0.65, 0.45, 0.35], [0.90, 0.70, 0.58]])
    out = color.atlantic_look(skin)
    h0, s0, _ = color._rgb_to_hsv(skin)
    h1, s1, _ = color._rgb_to_hsv(out)
    assert np.all(np.abs(h1 - h0) < 4.0)
    assert np.all(np.abs(s1 - s0) < 0.08)


def test_greens_shift_toward_emerald_and_blues_deepen():
    leaf = np.array([[0.40, 0.60, 0.15]])            # yellow-green
    sky = np.array([[0.30, 0.55, 0.90]])
    assert color._rgb_to_hsv(color.atlantic_look(leaf))[0][0] > color._rgb_to_hsv(leaf)[0][0]
    assert color._rgb_to_hsv(color.atlantic_look(sky))[2][0] <= color._rgb_to_hsv(sky)[2][0] + 0.02


def test_grade_image_orientation_size_and_dtype():
    img = Image.new("RGB", (400, 300), (120, 160, 90))
    out = color.grade_image(img, max_side=None)
    assert out.size == (400, 300) and out.mode == "RGB"
    out2 = color.grade_image(img, max_side=200)
    assert max(out2.size) == 200


def test_grade_image_applies_exif_orientation():
    img = Image.new("RGB", (400, 300), (120, 160, 90))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 CW
    img.info["exif"] = exif.tobytes()
    out = color.grade_image(img, max_side=None)
    assert out.size == (300, 400)


def test_video_filter_syntax_and_ffmpeg_accepts_it(tmp_path):
    for hlg in (True, False):
        f = color.video_grade_filter(hlg, (320, 180))
        assert "lut3d" in f and ("bt2020" in f) == hlg and "setparams" in f
        out = tmp_path / f"o{hlg}.mp4"
        r = subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=640x360:d=0.3:r=10",
             "-vf", "format=yuv420p10le," + f, "-c:v", "libx264", str(out)],
            capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                                "stream=width,height,pix_fmt,color_space", "-of", "csv=p=0", str(out)],
                               capture_output=True, text=True).stdout
        assert "320,180,yuv420p,bt709" in probe


def test_finishing_filter_is_valid(tmp_path):
    out = tmp_path / "f.mp4"
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x180:d=0.3:r=10",
                        "-vf", "format=yuv420p," + color.finishing_filter(), str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


MEDIA = Path(__file__).resolve().parents[1] / "data" / "inputs" / "media"


@pytest.mark.slow
@pytest.mark.skipif(not (MEDIA / "IMG_1133.MOV").exists(), reason="media not present")
def test_is_hlg_real_files():
    assert color.is_hlg(MEDIA / "IMG_1133.MOV") is True
    assert color.is_hlg(MEDIA / "IMG_1292.MOV") is False
    assert color.is_hlg(MEDIA / "does_not_exist.mov") is False
