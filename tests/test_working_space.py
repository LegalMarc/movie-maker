"""Tests for the working space (C9): src/render/working.py and its use in src/render/color.py and src/render/correction.py.

Photos and video enter one linear BT.2020 space through input transforms, share one 1D shaper and one lattice, and the video look
is the look it was. The legacy pipeline (two separate LUTs, commit 93d005d) is kept in tests/legacy_colour.py as the reference.
"""
import io
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageCms

import legacy_colour as L
from src.qa import colour as Q
from src.render import color, correction as C, working as W


# ------------------------------------------------------------------ helpers

def lab(rgb01):
    return Q.rgb_to_lab(np.clip(np.asarray(rgb01, dtype=np.float64), 0, 1) * 255.0)


def delta_e(a, b):
    return np.linalg.norm(lab(a) - lab(b), axis=-1)


# 24 patches in linear light on the photo scale (1.0 = full white, 0.18 = the grey card): six greys and eighteen colours.
CHART = np.array([
    [0.90, 0.90, 0.90], [0.59, 0.59, 0.59], [0.36, 0.36, 0.36], [0.19, 0.19, 0.19], [0.09, 0.09, 0.09], [0.03, 0.03, 0.03],
    [0.17, 0.09, 0.06], [0.58, 0.32, 0.24], [0.11, 0.18, 0.33], [0.10, 0.15, 0.06], [0.24, 0.22, 0.45], [0.14, 0.55, 0.45],
    [0.62, 0.25, 0.04], [0.07, 0.10, 0.37], [0.50, 0.10, 0.12], [0.09, 0.04, 0.14], [0.35, 0.55, 0.06], [0.70, 0.45, 0.04],
    [0.04, 0.06, 0.28], [0.10, 0.40, 0.12], [0.55, 0.06, 0.05], [0.80, 0.65, 0.03], [0.55, 0.12, 0.35], [0.03, 0.30, 0.45]])


def srgb_code(lin):
    return np.clip(np.rint(W.srgb_oetf(lin) * 255.0), 0, 255).astype(np.uint8)


def _ffmpeg(*args, stdin=None):
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", *args], input=stdin, capture_output=True)
    assert r.returncode == 0, r.stderr.decode()
    return r.stdout


def video_path_rgb(sig, hlg, corr=None, mood=None):
    """Run an (h, w, 3) float signal image (0..1, HLG BT.2020 coded when ``hlg`` else sRGB/BT.709 coded) through the real video
    grade filter, as a 10-bit limited range 4:4:4 clip, and read the graded frame back as float RGB 0..1."""
    h, w, _ = sig.shape
    raw = (np.clip(sig, 0, 1) * 65535.0 + 0.5).astype("<u2").tobytes()
    matrix = "bt2020" if hlg else "bt709"
    tags = (f"setparams=colorspace={'bt2020nc' if hlg else 'bt709'}:color_primaries={'bt2020' if hlg else 'bt709'}:color_trc="
            f"{'arib-std-b67' if hlg else 'bt709'}:range=tv")
    yuv = _ffmpeg("-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", f"{w}x{h}", "-i", "-", "-vf",
                  f"scale=out_color_matrix={matrix}:out_range=tv:in_range=pc:flags=accurate_rnd+full_chroma_int,format=yuv444p10le,{tags}",
                  "-frames:v", "1", "-f", "rawvideo", "-", stdin=raw)
    graded = _ffmpeg("-f", "rawvideo", "-pix_fmt", "yuv444p10le", "-s", f"{w}x{h}", "-colorspace", "bt2020nc" if hlg else "bt709", "-color_range", "tv", "-i", "-",
                     "-vf", color.video_grade_filter(hlg, None, pix_fmt="yuv444p10le", correction=corr, mood=mood),
                     "-frames:v", "1", "-f", "rawvideo", "-", stdin=yuv)
    rgb = _ffmpeg("-f", "rawvideo", "-pix_fmt", "yuv444p10le", "-s", f"{w}x{h}", "-colorspace", "bt709", "-color_range", "tv", "-i", "-",
                  "-vf", "scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=accurate_rnd+full_chroma_int,format=rgb48le",
                  "-frames:v", "1", "-f", "rawvideo", "-", stdin=graded)
    return np.frombuffer(rgb, dtype="<u2").reshape(h, w, 3).astype(np.float64) / 65535.0


def patch_image(lin_patches, rep=8):
    """Linear patches (n, 3) as a (rep, n * rep, 3) signal image (sRGB coded, float 0..1)."""
    sig = W.srgb_oetf(np.asarray(lin_patches))
    return np.repeat(np.repeat(sig[None, :, :], rep, axis=0), rep, axis=1)


# ------------------------------------------------------------------ the space and its encoding

def test_encoding_is_a_log_with_a_linear_toe_and_round_trips():
    w = np.concatenate([[0.0], np.geomspace(1e-5, W.ENC_WMAX, 400)])
    e = W.encode(w)
    assert e[0] == 0.0 and abs(e[-1] - 1.0) < 1e-12 and (np.diff(e) > 0).all()
    assert np.allclose(W.decode(e), w, rtol=1e-9, atol=1e-12)
    assert W.encode(10 * W.ENC_WMAX) == 1.0 and W.encode(-1.0) == 0.0, "above the range clips, below zero is zero"
    # linear below W0, so a black level near zero is still resolved
    x = np.array([1e-6, 2e-6, 4e-6])
    assert np.allclose(W.encode(x)[1:] / W.encode(x)[:-1], 2.0, rtol=1e-3)
    # logarithmic above it: the same number of encoded units per stop
    per_stop = np.diff(W.encode(np.array([0.1, 0.2, 0.4, 0.8])))
    assert per_stop.max() / per_stop.min() < 1.05
    assert 0.08 < per_stop.mean() < 0.12, "about a tenth of the table per stop, ten stops in all"


def test_the_working_space_holds_every_input_without_clipping():
    # the BT.2020 primaries contain the sRGB primaries and, but for the red corner (0.002 in y outside the red-green edge, a
    # component of -0.1 percent), the P3 ones: nothing real is clipped when it is brought in
    assert (W.M_709_TO_2020 >= -1e-9).all() and (W.M_P3_TO_2020 >= -2e-3).all()
    for m, name in ((W.M_P3_TO_2020, "P3"), (W.M_709_TO_2020, "sRGB")):
        assert np.allclose(m.sum(axis=1), 1.0, atol=1e-4), f"{name} white maps to white"
    for prim in np.eye(3):
        assert (W.p3_to_working(prim) >= -2e-3).all() and (W.srgb_to_working(prim) >= -1e-9).all()
    # HLG peak and the brightest photo value fit under the top of the encoding
    assert W.hlg_to_working(np.ones(3)).max() < W.ENC_WMAX
    assert W.encode(W.hlg_to_working(np.ones(3))).max() < 1.0 and W.encode(W.p3_to_working(np.ones(3))).max() < 1.0
    # and white is white
    for w in (W.hlg_to_working(np.ones(3)), W.p3_to_working(np.ones(3)), W.srgb_to_working(np.ones(3))):
        assert abs(w[0] - w[1]) < 1e-4 and abs(w[2] - w[1]) < 1e-4


def test_matrices_agree_with_the_published_values():
    assert np.allclose(W.M_2020_TO_709, [[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]], atol=2e-4)
    assert np.allclose(W.M_709_TO_2020, [[0.6274, 0.3293, 0.0433], [0.0691, 0.9195, 0.0114], [0.0164, 0.0880, 0.8956]], atol=2e-4)
    assert np.allclose(W.M_P3_TO_2020, [[0.7538, 0.1986, 0.0476], [0.0457, 0.9418, 0.0125], [-0.0012, 0.0176, 0.9836]], atol=2e-4)
    assert np.allclose(W.M_709_TO_2020 @ W.M_2020_TO_709, np.eye(3), atol=1e-9)
    assert np.allclose(W.LUMA_2020, W.M_2020_TO_XYZ[1], atol=2e-4) and np.allclose(W.LUMA_709, W.M_709_TO_XYZ[1], atol=2e-4)


# ------------------------------------------------------------------ input transforms

def test_hlg_input_round_trips_exactly():
    rng = np.random.default_rng(2)
    sig = rng.random((4000, 3))
    back = W.working_to_hlg(W.hlg_to_working(sig))
    assert np.abs(back - sig).max() < 1e-6, "the HLG output transform O2 will use is the exact inverse of the input transform"


# The 12 measured pairs: photo median linear light over the video median with HLG at diffuse white 1.0.
PAIR_RATIOS = np.array([0.30, 0.38, 0.51, 0.26, 0.21, 0.20, 0.48, 0.44, 0.35, 0.24, 0.20, 0.44])


def test_the_exposure_constants_follow_the_pair_measurement():
    """What calibrates the constants is the real pairs, not the round trip below: iPhone HLG video sits 1.66 stops (standard error
    0.15) above the same phone's photos in raw light; RENDER_GAIN closes part of the 0.85 stop v6 left (a factor 1.8) and C1's
    exposure pull does the rest."""
    log2 = np.log2(PAIR_RATIOS)
    stops, se = -log2.mean(), log2.std(ddof=1) / np.sqrt(len(log2))
    assert stops == pytest.approx(1.66, abs=0.02) and se == pytest.approx(0.15, abs=0.01)
    assert 1.3 <= W.RENDER_GAIN <= 1.8, "the plateau of the pair simulation (mean lightness gap after C1), 1.8 being the whole v6 gap"
    assert W.HLG_TO_WORKING * W.RENDER_GAIN == pytest.approx((1000.0 / 203.0) * 0.58), "and the video keeps the v6 exposure"


def test_the_calibrated_hlg_grey_signal_round_trips_to_the_p3_grey_value():
    """The HLG signal ``working_to_hlg`` names for the photo's grey card (this is the inverse of the input transform, so it proves the
    transforms are consistent with each other; the calibration itself is the test above) lands at 0.18, like the P3 grey pixel."""
    grey = 0.18
    # the photo: 18 percent grey in Display P3 (sRGB transfer curve), as the 8-bit code a camera would write
    code = srgb_code(grey)
    p3_pixel = W.p3_to_working(np.full(3, W.srgb_oetf(grey)))
    assert np.allclose(p3_pixel, grey, atol=1e-4), "a neutral P3 pixel keeps its linear value"
    # the same card as an HLG video records it: this is the signal the exposure calibration says that card has
    hlg = W.working_to_hlg(np.full(3, grey))
    assert hlg[0] == pytest.approx(hlg[1]) == pytest.approx(hlg[2]) and 0.55 < hlg[0] < 0.75, hlg
    assert np.allclose(W.hlg_to_working(hlg), grey, atol=1e-6)
    # and through the real still reader, with the P3 profile attached, then the video input table
    from src.ingest import raw  # noqa: F401  (only to get the Display P3 profile on macOS)
    img = Image.new("RGB", (4, 4), (int(code),) * 3)
    still = W.decode(color.still_encoded(img, None))
    assert np.allclose(still, grey, atol=0.004), "8-bit quantisation only"
    table = color.read_cube(color.ensure_luts()[color.IN_HLG_LUT])
    e = color._apply_lut_tetrahedral(np.full((2, 2, 3), hlg[0], dtype=np.float32), table)
    assert np.allclose(W.decode(e), grey, atol=0.003), "the 65-point input table"


def test_the_exposure_calibration_keeps_the_v6_video_exposure():
    assert W.HLG_TO_WORKING * W.RENDER_GAIN == pytest.approx((1000.0 / 203.0) * 0.58)
    # the v6 pipeline put HLG reference white (signal 0.75, 203 nit) at 0.58 of SDR white before the shoulder
    scene = float(W.hlg_inverse_oetf(0.75))
    disp = scene * scene ** (W.HLG_SYSTEM_GAMMA - 1.0)
    assert disp * W.HLG_TO_WORKING * W.RENDER_GAIN == pytest.approx(0.58 * (1000.0 / 203.0) * 0.2033, rel=0.01)


def test_neutral_stays_neutral_in_every_input():
    ramp = np.linspace(0, 1, 33)[:, None] * np.ones(3)
    for fn in (W.hlg_to_working, W.srgb_to_working, W.p3_to_working):
        out = fn(ramp)
        assert np.abs(out - out[:, 1:2]).max() < 1e-4


TEST_PCS = np.array([0.9500, 1.0, 0.8100])      # not D50: a profile whose header says so must be read with its own white, not the CIE constant


def icc_matrix_profile(primaries, pcs=TEST_PCS) -> bytes:
    """A minimal ICC v2 matrix/TRC RGB profile with the sRGB parametric curve and the given xy primaries, adapted to the PCS white
    ``pcs`` that its header states (bytes 68 to 79)."""
    def s15(v):
        return struct.pack(">i", int(round(v * 65536)))

    xyz = W.adaptation(W._xy_to_xyz(W.D65), pcs) @ W.rgb_to_xyz_matrix(primaries)
    tags = {}
    tags[b"desc"] = b"desc" + b"\0" * 4 + struct.pack(">I", 5) + b"test\0" + b"\0" * 78
    tags[b"cprt"] = b"text" + b"\0" * 4 + b"none\0"
    tags[b"wtpt"] = b"XYZ " + b"\0" * 4 + b"".join(s15(v) for v in pcs)
    for name, col in zip((b"rXYZ", b"gXYZ", b"bXYZ"), xyz.T):
        tags[name] = b"XYZ " + b"\0" * 4 + b"".join(s15(v) for v in col)
    para = b"para" + b"\0" * 4 + struct.pack(">HH", 3, 0) + b"".join(s15(v) for v in (2.4, 1 / 1.055, 0.055 / 1.055, 1 / 12.92, 0.04045))
    for name in (b"rTRC", b"gTRC", b"bTRC"):
        tags[name] = para
    body, table, off = b"", b"", 128 + 4 + 12 * len(tags)
    for name, data in tags.items():
        pad = data + b"\0" * (-len(data) % 4)
        table += name + struct.pack(">II", off + len(body), len(data))
        body += pad
    header = bytearray(128)
    size = 128 + 4 + len(table) + len(body)
    header[0:4] = struct.pack(">I", size)
    header[8:12] = struct.pack(">I", 0x02400000)
    header[12:16], header[16:20], header[20:24], header[36:40] = b"mntr", b"RGB ", b"XYZ ", b"acsp"
    header[68:80] = b"".join(s15(v) for v in pcs)
    return bytes(header) + struct.pack(">I", len(tags)) + table + body


P3_ICC = icc_matrix_profile(W.PRIMARIES["p3"])
SRGB_ICC = icc_matrix_profile(W.PRIMARIES["bt709"])


def test_the_icc_reader_gets_the_matrix_and_curves_of_a_profile():
    prof = W.parse_icc(P3_ICC)
    assert prof is not None
    assert np.allclose(prof.matrix(), W.M_P3_TO_2020, atol=2e-4), "the D50 adapted primaries come back to the D65 ones"
    x = np.linspace(0, 1, 11)
    assert np.allclose(prof.curves[0](x), W.srgb_eotf(x), atol=1e-4)
    assert W.parse_icc(b"not a profile") is None and W.parse_icc(P3_ICC[:200]) is None
    assert W.parse_icc(bytearray(P3_ICC[:16]) + b"GRAY" + P3_ICC[20:]) is None, "only RGB profiles"
    # Core Graphics' own Display P3 profile (what an iPhone writes) is read the same way
    try:
        from src.ingest import raw
        real = W.parse_icc(raw.icc_profile())
    except Exception:  # noqa: BLE001  not macOS
        real = None
    if real is not None:
        assert np.allclose(real.matrix(), W.M_P3_TO_2020, atol=1e-3)
        assert np.allclose(real.curves[1](x), W.srgb_eotf(x), atol=2e-3)


def test_a_p3_still_is_decoded_through_its_profile_not_as_srgb():
    rng = np.random.default_rng(5)
    codes = rng.integers(40, 215, (24, 32, 3), dtype=np.uint8)
    img = Image.fromarray(codes)
    img.info["icc_profile"] = P3_ICC
    got = color.still_encoded(img, None)
    want = W.encode(W.p3_to_working(codes / 255.0))
    assert np.abs(got - want).max() < 2e-3
    plain = color.still_encoded(Image.fromarray(codes), None)             # no profile: sRGB
    assert np.abs(plain - W.encode(W.srgb_to_working(codes / 255.0))).max() < 2e-3
    assert np.abs(got - plain).mean() > 0.01, "the profile changes the colours"
    # the colour management library agrees for colours both spaces hold
    inside = Image.fromarray(rng.integers(90, 170, (16, 16, 3), dtype=np.uint8))
    p3_d50 = icc_matrix_profile(W.PRIMARIES["p3"], W.D50_XYZ)             # lcms assumes a real D50 PCS
    inside.info["icc_profile"] = p3_d50
    lcms = ImageCms.profileToProfile(inside, ImageCms.ImageCmsProfile(io.BytesIO(p3_d50)), ImageCms.createProfile("sRGB"), renderingIntent=1, outputMode="RGB")
    ours = W.encode(W.srgb_to_working(np.asarray(lcms, dtype=np.float64) / 255.0))
    assert np.abs(color.still_encoded(inside, None) - ours).max() < 0.004, "within two codes of lcms"


def test_a_p3_colour_outside_srgb_is_kept_and_graded_without_clipping_to_a_flat_patch():
    codes = np.zeros((8, 8, 3), np.uint8)
    codes[..., 1] = 230                                                  # saturated P3 green: outside sRGB
    codes[:, 4:, 1] = 200
    img = Image.fromarray(codes)
    img.info["icc_profile"] = P3_ICC
    w = W.decode(color.still_encoded(img, None))
    assert (w >= -1e-6).all() and w[0, 0, 1] > w[0, 7, 1] > 0.3, "the two greens stay two greens in the working space"
    out = np.asarray(color.grade_image(img, max_side=None), dtype=np.float64)
    assert np.isfinite(out).all() and abs(out[0, 0] - out[0, 7]).max() > 4, "and two different greens in the picture (no gamut clip)"


def test_a_profile_the_reader_does_not_handle_falls_back_to_the_colour_management_library():
    img = Image.new("RGB", (8, 8), (120, 160, 90))
    img.info["icc_profile"] = b"garbage that is not an icc profile"
    out = color.grade_image(img, max_side=None)
    plain = color.grade_image(Image.new("RGB", (8, 8), (120, 160, 90)), max_side=None)
    assert np.abs(np.asarray(out, dtype=float) - np.asarray(plain, dtype=float)).max() <= 2


# ------------------------------------------------------------------ the tables

def test_numpy_tetrahedral_interpolation_matches_ffmpeg_lut3d(tmp_path):
    n = 9
    rng = np.random.default_rng(11)
    table = np.clip(color._lattice(n) + 0.15 * rng.standard_normal((n ** 3, 3)), 0, 1)
    cube = tmp_path / "t.cube"
    color.write_cube(cube, table, "random", n)
    img = rng.random((24, 32, 3)).astype(np.float32)
    out = _ffmpeg("-f", "rawvideo", "-pix_fmt", "gbrpf32le", "-s", "32x24", "-i", "-", "-vf", f"lut3d=file='{cube}':interp=tetrahedral",
                  "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gbrpf32le", "-", stdin=np.ascontiguousarray(img[..., [1, 2, 0]].transpose(2, 0, 1)).tobytes())
    ff = np.frombuffer(out, dtype=np.float32).reshape(3, 24, 32).transpose(1, 2, 0)[..., [2, 0, 1]]
    mine = color._apply_lut_tetrahedral(img, color.read_cube(cube))
    assert np.abs(ff - mine).max() < 2e-5, "same four-corner arithmetic as ffmpeg"


def test_the_input_table_and_the_lattice_reproduce_the_direct_transform():
    paths = color.ensure_luts()
    hlg_in, grade = color.read_cube(paths[color.IN_HLG_LUT]), color.read_cube(paths[color.GRADE_LUT])
    rng = np.random.default_rng(4)
    # natural content: a hue sweep over tones and saturations, in HLG signal values that real footage reaches
    h = np.linspace(0, 1, 90)
    rows = []
    for v in (0.25, 0.45, 0.65, 0.8):
        for s in (0.1, 0.35, 0.6):
            r = v * (1 - s + s * np.clip(np.abs(h * 6 - 3) - 1, 0, 1))
            g = v * (1 - s + s * np.clip(2 - np.abs(h * 6 - 2), 0, 1))
            b = v * (1 - s + s * np.clip(2 - np.abs(h * 6 - 4), 0, 1))
            rows.append(np.stack([r, g, b], -1))
    sig = np.concatenate(rows)[None].astype(np.float32)
    direct = color.hlg_transform(sig.astype(np.float64))
    via = color._apply_lut_tetrahedral(color._apply_lut_tetrahedral(sig, hlg_in), grade)
    err = np.abs(via - direct) * 255
    assert err.mean() < 0.5 and err.max() < 8.0, f"interpolation error {err.mean():.2f} mean, {err.max():.1f} max codes"
    # a smooth patch set with noise: the same through random signals in the natural range
    sig2 = (rng.random((1, 4000, 3)) * 0.8 + 0.05).astype(np.float32)
    e2 = np.abs(color._apply_lut_tetrahedral(color._apply_lut_tetrahedral(sig2, hlg_in), grade) - color.hlg_transform(sig2.astype(np.float64))) * 255
    assert e2.mean() < 1.0 and np.percentile(e2, 99) < 8.0


def test_a_smooth_ramp_stays_monotonic_with_no_large_step_through_the_whole_chain():
    """No banding: a 4096-step neutral ramp through input transform, shaper (gain and a tone slot) and lattice never goes
    down, and no step is larger than a small share of a code (255)."""
    grade = color.read_cube(color.ensure_luts()[color.GRADE_LUT])
    ramp = np.linspace(0.0, 1.0, 4096)
    for name, to_enc in (("hlg", lambda s: color.input_hlg(s[:, None] * np.ones(3))),
                         ("photo", lambda s: W.encode(W.p3_to_working(s[:, None] * np.ones(3))))):
        for corr in (None, C.Correction((1.08, 1.0, 0.93))):
            e = to_enc(ramp).astype(np.float32)[None]
            if corr is not None:
                e = C.apply_shaper(e, C.shaper_table(corr).astype(np.float32))
            out = color._apply_lut_tetrahedral(np.ascontiguousarray(e, dtype=np.float32), grade)[0]
            luma = out @ np.array([0.2126, 0.7152, 0.0722])
            d = np.diff(luma) * 255
            assert d.min() >= -0.02, f"{name} {corr}: a ramp must not go down ({d.min():.3f} codes)"
            assert d.max() < 0.4, f"{name} {corr}: step of {d.max():.2f} codes between neighbouring 1/4096 input steps"


def test_a_ramp_through_the_real_video_filter_stays_monotonic():
    w = 1024
    ramp = np.linspace(0.0, 1.0, w)
    sig = np.repeat(np.repeat(ramp[None, :, None], 3, axis=2), 4, axis=0)
    for hlg in (True, False):
        out = video_path_rgb(sig, hlg)
        luma = (out @ np.array([0.2126, 0.7152, 0.0722])).mean(axis=0) * 255
        d = np.diff(luma)
        assert d.min() > -0.05, f"hlg={hlg}: the 10-bit chain never steps back ({d.min():.3f} codes)"
        assert d.max() < 1.3, f"hlg={hlg}: no step of {d.max():.2f} codes between neighbouring input levels"


# ------------------------------------------------------------------ one look for photos and video

def test_chart_through_the_photo_path_and_the_video_path_agree_and_the_old_pipeline_did_not():
    sig = patch_image(CHART)
    photo = np.asarray(color.grade_image(Image.fromarray((sig * 255 + 0.5).astype(np.uint8)), max_side=None), dtype=np.float64) / 255.0
    photo = photo.reshape(8, 24, 8, 3)[:, :, 4].mean(axis=0)                                   # one colour per patch
    # the same scene as an HLG clip: each patch's working value, through the HLG inverse, 10-bit video, the real filter
    hlg_sig = W.working_to_hlg(CHART @ W.M_709_TO_2020.T)
    hlg_img = np.repeat(np.repeat(hlg_sig[None], 8, axis=0), 8, axis=1)
    video = video_path_rgb(hlg_img, True).reshape(8, 24, 8, 3)[:, :, 4].mean(axis=0)
    sdr_video = video_path_rgb(sig, False).reshape(8, 24, 8, 3)[:, :, 4].mean(axis=0)
    new = delta_e(photo, video)
    assert new.mean() < 1.5 and new.max() < 4.0, f"photo and HLG video: {new.mean():.2f} mean, {new.max():.2f} max CIELAB"
    sdr = delta_e(photo, sdr_video)
    assert sdr.mean() < 1.0 and sdr.max() < 3.0, f"photo and SDR video: {sdr.mean():.2f} mean, {sdr.max():.2f} max"
    # before C9: the same chart through the two legacy LUTs (the sRGB one and the HLG one)
    old_photo = L.srgb_transform(sig[0, ::8])
    old_video = L.hlg_transform(hlg_sig)
    old = delta_e(old_photo, old_video)
    assert old.mean() > 5.0 and old.mean() > 4 * new.mean(), f"the legacy pipeline put them {old.mean():.1f} apart"


def test_the_video_look_is_the_look_it_was():
    """HLG video through the working space against the legacy HLG LUT: natural colours move by well under 1 CIELAB unit."""
    h = np.linspace(0, 1, 90)
    rows = []
    for v in (0.2, 0.35, 0.5, 0.65, 0.8):
        for s in (0.05, 0.2, 0.4, 0.6):
            r = v * (1 - s + s * np.clip(np.abs(h * 6 - 3) - 1, 0, 1))
            g = v * (1 - s + s * np.clip(2 - np.abs(h * 6 - 2), 0, 1))
            b = v * (1 - s + s * np.clip(2 - np.abs(h * 6 - 4), 0, 1))
            rows.append(np.stack([r, g, b], -1))
    sig = np.concatenate(rows)
    grey = np.linspace(0.02, 1.0, 60)[:, None] * np.ones(3)
    for s in (sig, grey):
        d = delta_e(color.hlg_transform(s), L.hlg_transform(s))
        assert d.mean() < 0.6 and np.percentile(d, 99) < 3.0, f"{d.mean():.2f} mean {d.max():.2f} max"
    # the whole signal cube, sampled: nothing is far off
    rng = np.random.default_rng(1)
    cube = rng.random((20000, 3))
    d = delta_e(color.hlg_transform(cube), L.hlg_transform(cube))
    assert d.mean() < 0.5 and np.percentile(d, 99.5) < 5.0


def test_a_photo_enters_at_the_exposure_of_video_not_below_it():
    """The same grey card, photographed and filmed, renders to the same picture: the photo grey card (0.18) and the HLG signal
    of that card give the same output colour."""
    photo = color.srgb_transform(np.full((1, 1, 3), float(W.srgb_oetf(0.18))))
    video = color.hlg_transform(W.working_to_hlg(np.full((1, 1, 3), 0.18)))
    assert delta_e(photo, video).max() < 0.05


def test_the_old_photo_path_and_the_new_one_differ_by_the_exposure_the_pairs_measured():
    """Photos are brought up to the exposure video had (render gain above 1), so a mid-grey photo is brighter than before."""
    sig = np.full((1, 1, 3), float(W.srgb_oetf(0.18)))
    assert lab(color.srgb_transform(sig))[0, 0, 0] > lab(L.srgb_transform(sig))[0, 0, 0] + 3


# ------------------------------------------------------------------ keys

def test_the_look_fingerprint_follows_the_working_space(monkeypatch):
    base = color.look_fingerprint()
    wfp = W.fingerprint()
    assert base == color.look_fingerprint() and wfp == W.fingerprint()
    monkeypatch.setattr(W, "RENDER_GAIN", W.RENDER_GAIN * 1.1)
    W.fingerprint.cache_clear()
    color.look_fingerprint.cache_clear()
    try:
        assert W.fingerprint() != wfp and color.look_fingerprint() != base
        assert color.lut_paths()[color.IN_HLG_LUT].name != f"{color.IN_HLG_LUT}_{wfp}.cube"
    finally:
        monkeypatch.undo()
        W.fingerprint.cache_clear()
        color.look_fingerprint.cache_clear()
    assert color.look_fingerprint() == base and W.fingerprint() == wfp


def test_a_shot_key_follows_the_look_fingerprint(tmp_path):
    from src.core.models import MediaType, MotionEffect, TimelineClip
    from src.render.assembler import VideoAssembler
    src = tmp_path / "a.jpg"
    src.write_bytes(b"1" * 100)
    a = VideoAssembler(tmp_path / "c", tmp_path / "o")
    clip = TimelineClip(clip_id="c1", asset_id="a", source_path=str(src), media_type=MediaType.PHOTO, duration_sec=2.4,
                        motion_effect=MotionEffect.KEN_BURNS_ZOOM_IN)
    assert a._look_fp == color.look_fingerprint()
    k0 = a.clip_key(clip)
    a._look_fp = "a-different-working-space"
    assert a.clip_key(clip) != k0


def test_lut_names_carry_their_fingerprints_and_the_output():
    paths = color.lut_paths()
    assert W.fingerprint() in paths[color.IN_HLG_LUT].name and W.fingerprint() in paths[color.IN_SDR_LUT].name
    g = paths[color.GRADE_LUT].name
    assert color.look_fingerprint() in g and color.DEFAULT_OUTPUT in g and g.startswith("grade_sdr709_atlantic_")


# ------------------------------------------------------------------ the C6 tone-curve slot

def test_the_tone_slot_is_the_identity_and_changes_nothing_by_default():
    plain = C.Correction((1.1, 1.0, 0.9))
    slot = C.Correction((1.1, 1.0, 0.9), 1.0, W.Tone())
    assert plain.signature() == slot.signature() and C.fingerprint(plain) == C.fingerprint(slot)
    assert np.array_equal(C.shaper_table(plain), C.shaper_table(slot))
    assert C.video_filters(plain)[0] == C.video_filters(slot)[0]
    assert W.apply_tone(np.array([0.1, 1.0, 3.0]), W.Tone()).tolist() == [0.1, 1.0, 3.0] and W.Tone().is_identity()
    assert C.Correction().is_identity() and not C.has_table(C.Correction())
    assert C.resolve(C.Auto(), C.CorrectionSpec(), tone=W.Tone()) is None, "an identity tone alone is not a correction"


def test_a_registered_tone_curve_changes_the_tone_table_the_key_and_the_filter(monkeypatch):
    # a curve works on RGB triples; this one only needs the last axis to be the channels
    monkeypatch.setitem(W.TONE_CURVES, "test_shoulder", lambda w, p: np.where(w > p[0], p[0] + (w - p[0]) * p[1], w))
    t = W.Tone("test_shoulder", (0.8, 0.5))
    plain = C.Correction((1.0, 1.0, 1.0))
    toned = C.Correction((1.0, 1.0, 1.0), 1.0, t)
    assert not toned.is_identity() and C.has_tone(toned) and not C.has_table(toned), "a tone curve needs its own table, not a 1D shaper"
    assert C.fingerprint(toned) is not None and C.key_part(toned) == ("corr", C.fingerprint(toned))
    assert C.fingerprint(toned) != C.fingerprint(C.Correction((1.0, 1.0, 1.0), 1.0, W.Tone("test_shoulder", (0.8, 0.4))))
    assert np.array_equal(C.shaper_table(toned), C.shaper_table(plain))
    tab = W.tone_table(t)
    g = np.linspace(0, 1, W.TONE_TABLE_SIZE)
    diag = np.stack([tab[i, i, i, 0] for i in range(len(g))])
    lin = W.decode(g)
    assert np.allclose(diag[lin < 0.7], g[lin < 0.7], atol=1e-6) and (diag[lin > 1.5] < g[lin > 1.5]).all()
    assert (np.diff(diag) >= -1e-12).all()
    pre = C.video_filters(toned, build_files=False)[0]
    assert "lut3d" in pre and "lut1d" not in pre
    res = C.resolve(C.Auto(), C.CorrectionSpec(), tone=t)
    assert res is not None and res.tone == t
    with pytest.raises(ValueError):
        W.apply_tone(np.ones(3), W.Tone("no_such_curve"))


# ------------------------------------------------------------------ outputs

def test_a_second_output_adds_a_lattice_and_leaves_everything_before_it_alone(monkeypatch, tmp_path):
    monkeypatch.setattr(color, "LUT_DIR", tmp_path / "luts")
    monkeypatch.setattr(color, "LUT_SIZE", 5)
    monkeypatch.setitem(W.OUTPUTS, "test_hdr", W.Output("test_hdr", color.sdr_picture, lambda v: np.clip(v * 0.5, 0, 1)))
    sdr, hdr = color.lut_paths(), color.lut_paths(output="test_hdr")
    assert sdr[color.IN_HLG_LUT] == hdr[color.IN_HLG_LUT] and sdr[color.IN_SDR_LUT] == hdr[color.IN_SDR_LUT], "inputs are shared"
    assert sdr[color.GRADE_LUT] != hdr[color.GRADE_LUT] and "test_hdr" in hdr[color.GRADE_LUT].name
    f_sdr = color.video_grade_filter(True, (64, 36), correction=C.Correction((1.1, 1.0, 0.9)))
    f_hdr = color.video_grade_filter(True, (64, 36), correction=C.Correction((1.1, 1.0, 0.9)), output="test_hdr")
    cut = f_sdr.rindex("lut3d")
    assert f_sdr[:cut] == f_hdr[:cut], "input table and shaper are the same text for every output"
    assert f_sdr != f_hdr
    sdr_t = color.read_cube(color.ensure_luts()[color.GRADE_LUT])
    hdr_t = color.read_cube(color.ensure_luts(output="test_hdr")[color.GRADE_LUT])
    assert np.allclose(hdr_t, np.clip(sdr_t * 0.5, 0, 1), atol=1e-5)


# ------------------------------------------------------------------ clean understands the new tables

def test_clean_names_the_same_mezzanine_family_as_the_assembler_and_offers_the_old_pipelines(tmp_path, monkeypatch):
    """`movie-maker clean` works out a video shot's graded-mezzanine family from the same filter text (input table, shaper, lattice
    names) as the assembler. A mezzanine graded by the previous pipeline carries a family nobody names any more, so it is stale."""
    from types import SimpleNamespace
    from src.core import cleanup as CL, config
    from src.core.models import Chapter, MediaType, NarrativeStoryboard, TimelineClip
    from src.render import mezzanine
    from src.render.assembler import VideoAssembler
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.delenv(mezzanine.ENV, raising=False)
    src = tmp_path / "v.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=s=320x180:r=30", "-t", "3", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src))
    proj = tmp_path / "projects" / "demo"
    proj.mkdir(parents=True)
    (proj / "story.yaml").write_text("title: Demo\nproject_id: demo\noutputs: [sdr709]\nchapters: []\ncorrection: {enabled: false}\n")
    clip = TimelineClip(clip_id="k1", asset_id="k1", source_path=str(src), media_type=MediaType.VIDEO, duration_sec=1.0, source_in_sec=0.5)
    sb = NarrativeStoryboard(title="t", theme="t", user_prompt="t", chapters=[Chapter(chapter_id="c1", title="a", location_name="a", clips=[clip])])
    sbp = tmp_path / "demo_v1.storyboard.json"
    sbp.write_text(sb.model_dump_json())
    refs = CL.References()
    CL._add_storyboard_refs(refs, sbp, proj, SimpleNamespace)
    asm = VideoAssembler(tmp_path / "c", tmp_path / "o", width=sb.width, height=sb.height)
    family = asm.mezz_plan(clip)[0]
    assert set(refs.mezz_needs) == {family} and not refs.mezz_unresolved
    old_family = "0123456789abcdef"
    assert old_family not in refs.mezz_needs


def test_the_lattice_is_97_points_and_the_input_tables_65():
    paths = color.ensure_luts()
    for key, n in ((color.GRADE_LUT, 97), (color.IN_HLG_LUT, 65), (color.IN_SDR_LUT, 65)):
        assert f"LUT_3D_SIZE {n}" in paths[key].read_text()[:200], key
    assert color.LUT_SIZE == 97 and color.INPUT_LUT_SIZE == 65


def test_lattice_precision_on_saturated_content_and_on_neutral_shadows():
    """Saturated P3 colours (a hue sweep at four tones and three saturations) and the neutral shadow codes 0 to 40 of an 8-bit photo,
    through the shipped lattice against the direct transform. The old sRGB LUT lost up to 2.2 codes in the neutral shadows."""
    grade = color.read_cube(color.ensure_luts()[color.GRADE_LUT])
    h = np.linspace(0, 1, 360)
    rows = []
    for v in (0.2, 0.4, 0.6, 0.8):
        for s in (0.6, 0.8, 1.0):
            r = v * (1 - s + s * np.clip(np.abs(h * 6 - 3) - 1, 0, 1))
            g = v * (1 - s + s * np.clip(2 - np.abs(h * 6 - 2), 0, 1))
            b = v * (1 - s + s * np.clip(2 - np.abs(h * 6 - 4), 0, 1))
            rows.append(np.stack([r, g, b], -1))
    enc = W.encode(W.p3_to_working(np.concatenate(rows)))[None].astype(np.float32)
    err = np.abs(color._apply_lut_tetrahedral(enc, grade) - color.lattice_transform(enc.astype(np.float64))).max(axis=-1) * 255
    assert err.mean() < 0.3 and np.percentile(err, 99) < 2.5 and err.max() < 6.0, f"saturated: {err.mean():.2f} mean {err.max():.1f} max"
    codes = np.arange(0, 41)
    shadows = W.encode(W.p3_to_working(codes[:, None] / 255.0 * np.ones(3)))[None].astype(np.float32)
    err = np.abs(color._apply_lut_tetrahedral(shadows, grade) - color.lattice_transform(shadows.astype(np.float64))).max(axis=-1) * 255
    assert err.max() < 1.5, f"neutral shadow codes lose {err.max():.2f} codes"


# ------------------------------------------------------------------ profiles the matrix reader cannot handle (M4)

SYSTEM_PROFILES = Path("/System/Library/ColorSync/Profiles")
needs_system_profiles = pytest.mark.skipif(not (SYSTEM_PROFILES / "Generic CMYK Profile.icc").exists(), reason="needs the macOS ColorSync profiles")


@pytest.fixture
def fresh_counts(monkeypatch):
    monkeypatch.setattr(color, "_FALLBACKS", {"lcms": 0, "unconverted": 0, "grey16": 0, "default_cmyk": 0})
    yield color


@needs_system_profiles
def test_a_grey_image_with_a_grey_profile_is_converted_in_its_own_mode(fresh_counts, caplog):
    prof = (SYSTEM_PROFILES / "Generic Gray Gamma 2.2 Profile.icc").read_bytes()
    assert W.parse_icc(prof) is None, "the matrix reader leaves grey profiles to lcms"
    ramp = np.repeat(np.linspace(20, 235, 64).astype(np.uint8)[None, :], 8, axis=0)
    img = Image.fromarray(ramp, "L")
    img.info["icc_profile"] = prof
    with caplog.at_level("WARNING", logger=color.logger.name):
        enc = color.still_encoded(img, None)
    ref = ImageCms.profileToProfile(img, ImageCms.ImageCmsProfile(io.BytesIO(prof)), ImageCms.createProfile("sRGB"), outputMode="RGB")
    want = W.encode(W.srgb_to_working(np.asarray(ref, dtype=np.float64) / 255.0))
    assert np.abs(enc - want).max() < 3e-3, "the same pixels lcms makes of the grey image"
    assert np.abs(enc[..., 0] - enc[..., 1]).max() < 1e-5, "and the result stays grey"
    assert color.icc_fallback_counts()["lcms"] == 1 and color.icc_fallback_counts()["unconverted"] == 0
    assert any("lcms" in r.message for r in caplog.records)


@needs_system_profiles
def test_a_cmyk_image_with_a_lut_profile_is_converted_not_read_as_srgb(fresh_counts):
    prof = (SYSTEM_PROFILES / "Generic CMYK Profile.icc").read_bytes()
    assert W.parse_icc(prof) is None
    cmyk = np.zeros((8, 8, 4), np.uint8)
    cmyk[..., 0] = 200                                                     # a cyan patch: nothing like the same patch read as RGB
    img = Image.fromarray(cmyk, "CMYK")
    img.info["icc_profile"] = prof
    enc = color.still_encoded(img, None)
    ref = ImageCms.profileToProfile(img, ImageCms.ImageCmsProfile(io.BytesIO(prof)), ImageCms.createProfile("sRGB"), outputMode="RGB")
    assert np.abs(enc - W.encode(W.srgb_to_working(np.asarray(ref, dtype=np.float64) / 255.0))).max() < 3e-3
    assert color.icc_fallback_counts()["lcms"] == 1
    out = np.asarray(color.grade_image(img, max_side=None))
    assert out.shape == (8, 8, 3) and out[..., 2].mean() > out[..., 0].mean(), "cyan is bluer than red"


def test_a_profile_that_cannot_be_applied_is_counted_and_logged(fresh_counts, caplog):
    img = Image.new("RGB", (8, 8), (120, 160, 90))
    img.info["icc_profile"] = b"garbage that is not an icc profile"
    with caplog.at_level("WARNING", logger=color.logger.name):
        out = color.still_encoded(img, None)
    assert np.allclose(out, color.still_encoded(Image.new("RGB", (8, 8), (120, 160, 90)), None)), "read as sRGB"
    assert color.icc_fallback_counts() == {"lcms": 0, "unconverted": 1, "grey16": 0, "default_cmyk": 0}
    assert any("could not be applied" in r.message for r in caplog.records)


def test_the_provenance_records_which_stills_were_not_read_exactly_once_per_shot(tmp_path):
    from src.core.models import Chapter, MediaType, NarrativeStoryboard, TimelineClip
    from src.render import provenance as P
    ok = tmp_path / "ok.png"
    Image.new("RGB", (8, 8), (10, 20, 30)).save(ok)
    bad = tmp_path / "bad.jpg"
    Image.new("RGB", (8, 8), (10, 20, 30)).save(bad, icc_profile=b"garbage that is not an icc profile")
    grey = tmp_path / "grey.png"
    Image.fromarray(np.arange(64, dtype=np.uint16).reshape(8, 8) * 1000).save(grey)

    def clip(cid, path, kind=MediaType.PHOTO):
        return TimelineClip(clip_id=cid, asset_id=cid, source_path=str(path), media_type=kind, duration_sec=2.0)
    sb = NarrativeStoryboard(title="t", theme="t", user_prompt="t", chapters=[Chapter(chapter_id="c1", title="a", location_name="a", clips=[
        clip("ok", ok), clip("bad", bad), clip("bad_again", bad), clip("grey", grey), clip("v", bad, MediaType.VIDEO)])])
    assert "icc_fallbacks" not in P._look("atlantic")
    rec = P._look("atlantic", None, sb)["icc_fallbacks"]
    assert rec == {"stills": {"unconverted": 1, "grey16": 1}, "assets": ["bad", "grey"]}, "once per distinct still, never for a video, none for the exact path"
    clean = NarrativeStoryboard(title="t", theme="t", user_prompt="t", chapters=[Chapter(chapter_id="c1", title="a", location_name="a", clips=[clip("ok", ok)])])
    assert "icc_fallbacks" not in P._look("atlantic", None, clean)


def test_the_fallback_kind_is_read_from_the_header(tmp_path):
    assert color.still_fallback_kind(Image.new("RGB", (4, 4))) is None
    rgb = Image.new("RGB", (4, 4))
    rgb.info["icc_profile"] = P3_ICC
    assert color.still_fallback_kind(rgb) is None, "a matrix profile on RGB is the exact path"
    rgb.info["icc_profile"] = b"junk"
    assert color.still_fallback_kind(rgb) == "unconverted", "lcms cannot read it either"
    grey = Image.new("L", (4, 4))
    grey.info["icc_profile"] = P3_ICC
    assert color.still_fallback_kind(grey) in ("lcms", "unconverted"), "an RGB profile on a grey image is not the exact path either"
    assert color.still_fallback_kind(Image.new("CMYK", (4, 4))) == "default_cmyk"
    # modes _pil_encoded converts to RGB first are read exactly when their profile is a matrix profile
    for mode in ("RGBA", "P", "LA", "1"):
        img = Image.new(mode, (4, 4))
        img.info["icc_profile"] = P3_ICC
        assert color.still_fallback_kind(img) is None, mode
        img.info["icc_profile"] = b"junk"
        assert color.still_fallback_kind(img) == "unconverted", mode
    assert color.still_fallback_kind(Image.new("RGBA", (4, 4))) is None and color.still_fallback_kind(Image.new("P", (4, 4))) is None
    assert color.still_fallback_kind(Image.fromarray(np.zeros((4, 4), np.uint16))) == "grey16"


@needs_system_profiles
def test_a_cmyk_image_without_a_profile_is_read_with_the_generic_cmyk_profile_and_counted(fresh_counts):
    cmyk = np.zeros((8, 8, 4), np.uint8)
    cmyk[..., 0] = 200
    img = Image.fromarray(cmyk, "CMYK")
    enc = color.still_encoded(img, None)
    prof = color.DEFAULT_CMYK_PROFILE.read_bytes()
    ref = ImageCms.profileToProfile(img, ImageCms.ImageCmsProfile(io.BytesIO(prof)), ImageCms.createProfile("sRGB"), outputMode="RGB")
    assert np.abs(enc - W.encode(W.srgb_to_working(np.asarray(ref, dtype=np.float64) / 255.0))).max() < 3e-3
    naive = W.encode(W.srgb_to_working(np.asarray(img.convert("RGB"), dtype=np.float64) / 255.0))
    assert np.abs(enc - naive).max() > 0.02, "not the naive CMYK to RGB conversion"
    assert color.icc_fallback_counts()["default_cmyk"] == 1 and color.icc_fallback_counts()["lcms"] == 1


def test_a_cmyk_image_without_any_cmyk_profile_is_counted_as_unconverted(fresh_counts, monkeypatch, tmp_path):
    monkeypatch.setattr(color, "DEFAULT_CMYK_PROFILE", tmp_path / "none.icc")
    color.still_encoded(Image.fromarray(np.zeros((8, 8, 4), np.uint8), "CMYK"), None)
    assert color.icc_fallback_counts()["unconverted"] == 1


def test_an_input_table_name_carries_its_size_and_the_working_space_fingerprint(monkeypatch):
    a = color.lut_paths()[color.IN_HLG_LUT].name
    assert f"_n{color.INPUT_LUT_SIZE}_" in a and W.fingerprint() in a
    monkeypatch.setattr(color, "INPUT_LUT_SIZE", 33)
    assert color.lut_paths()[color.IN_HLG_LUT].name != a


def test_a_16_bit_grey_png_keeps_its_16_bits(fresh_counts, tmp_path):
    ramp = np.repeat((np.linspace(0, 1, 1024) ** 1.0 * 65535).astype(np.uint16)[None, :], 4, axis=0)
    p = tmp_path / "g.png"
    Image.fromarray(ramp).save(p)
    img = Image.open(p)
    assert img.mode.startswith("I"), img.mode
    enc = color.still_encoded(img, None)
    assert enc.shape == (4, 1024, 3)
    levels = np.unique(enc[0, :, 0])
    assert len(levels) >= 1000, f"{len(levels)} levels: clipped to 8 bits"
    assert np.abs(enc[..., 0] - W.encode(W.srgb_eotf(ramp / 65535.0) * np.ones(3)[0])).max() < 1e-4, "an sRGB-coded grey ramp"
    assert abs(float(enc[0, -1, 0]) - float(W.encode(W.srgb_to_working(np.ones(3))[0]))) < 1e-4, "full scale is full scale"
    assert color.icc_fallback_counts()["grey16"] == 1
    out = np.asarray(color.grade_image(img, max_side=None))
    assert out.shape == (4, 1024, 3) and (np.diff(out[0, :, 1].astype(int)) >= -2).all()


# ------------------------------------------------------------------ fingerprints cover everything that shapes a pixel (L2, L3)

def test_the_working_space_fingerprint_covers_the_white_points_and_the_adaptation(monkeypatch):
    base = W.fingerprint()
    for name, value in (("D50_XYZ", np.array([0.9643, 1.0, 0.8250])), ("_BRADFORD", W._BRADFORD * 1.0001), ("D65", (0.3128, 0.3290))):
        monkeypatch.setattr(W, name, value)
        W.fingerprint.cache_clear()
        try:
            assert W.fingerprint() != base, name
        finally:
            monkeypatch.undo()
            W.fingerprint.cache_clear()
    assert W.fingerprint() == base


def test_the_look_fingerprint_covers_the_still_decode_path_and_the_numpy_table_code(monkeypatch):
    base = color.look_fingerprint()
    for name in ("_pil_encoded", "_decode_rows", "_to_encoded", "_array16_encoded", "_icc_to_srgb", "_apply_lut_tetrahedral"):
        real = getattr(color, name)

        def other(*a, **k):                                   # a different function body, same name
            return real(*a, **k)
        monkeypatch.setattr(color, name, other)
        color.look_fingerprint.cache_clear()
        try:
            assert color.look_fingerprint() != base, name
        finally:
            monkeypatch.undo()
            color.look_fingerprint.cache_clear()
    real = C.apply_shaper
    monkeypatch.setattr(C, "apply_shaper", lambda s, t: real(s, t))
    color.look_fingerprint.cache_clear()
    try:
        assert color.look_fingerprint() != base, "apply_shaper"
    finally:
        monkeypatch.undo()
        color.look_fingerprint.cache_clear()
    assert color.look_fingerprint() == base


def test_the_correction_fingerprint_covers_the_code_of_its_tone_curve(monkeypatch):
    t = W.Tone("test_curve", (0.5,))
    monkeypatch.setitem(W.TONE_CURVES, "test_curve", lambda w, p: w * p[0])
    a = C.fingerprint(C.Correction((1.0, 1.0, 1.0), 1.0, t))
    monkeypatch.setitem(W.TONE_CURVES, "test_curve", lambda w, p: w * p[0] * 1.01)
    assert C.fingerprint(C.Correction((1.0, 1.0, 1.0), 1.0, t)) != a


def test_a_table_exists_exactly_when_the_correction_is_not_the_identity_in_gain():
    noise = C.Correction((1.0000004, 1.0, 0.9999996))
    assert noise.is_identity() and not C.has_table(noise) and C.fingerprint(noise) is None
    assert C.video_filters(noise) == ("", "")
    sat_only = C.Correction((1.0, 1.0, 1.0), 1.2)
    assert not sat_only.is_identity() and not C.has_table(sat_only) and C.fingerprint(sat_only) is not None
    assert C.video_filters(sat_only, build_files=False)[0] == ""
    real = C.Correction((1.001, 1.0, 1.0))
    assert C.has_table(real) and C.fingerprint(real) is not None and "None" not in C.shaper_path(real).name
    with pytest.raises(ValueError):
        C.ensure_shaper(noise)


def test_a_cmyk_image_without_a_profile_is_unconverted_when_the_generic_profile_is_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(color, "DEFAULT_CMYK_PROFILE", tmp_path / "none.icc")
    assert color.still_fallback_kind(Image.new("CMYK", (4, 4))) == "unconverted"
    # and it is the kind _pil_encoded then counts
    monkeypatch.setattr(color, "_FALLBACKS", {"lcms": 0, "unconverted": 0, "grey16": 0, "default_cmyk": 0})
    color.still_encoded(Image.new("CMYK", (4, 4)), None)
    assert color.icc_fallback_counts()["unconverted"] == 1


def test_the_header_kind_agrees_with_what_the_reader_does(monkeypatch):
    """still_fallback_kind (the provenance) and _pil_encoded (the pixels) must agree on every mode that has a profile or not."""
    for mode in ("RGB", "RGBA", "P", "L", "LA", "CMYK"):
        for prof in (None, P3_ICC, b"junk"):
            img = Image.new(mode, (4, 4))
            if prof:
                img.info["icc_profile"] = prof
            monkeypatch.setattr(color, "_FALLBACKS", {"lcms": 0, "unconverted": 0, "grey16": 0, "default_cmyk": 0})
            color.still_encoded(img, None)
            counts = {k: v for k, v in color.icc_fallback_counts().items() if v}
            kind = color.still_fallback_kind(img)
            if kind is None:
                assert not counts, (mode, prof is not None, counts)
            else:
                assert kind in counts, (mode, prof is not None, kind, counts)


# The golden fingerprints. Every cache key, input table, lattice, mezzanine family and measurement record is named by these two, so a change
# to anything they hash (a constant or the source text of a transform in working.py, or the render and look code in color.py) moves all of
# them at once and the next render is cold. That is sometimes deliberate (C9 did it, C6 did it once when the tone slot became a curve);
# it must never be an accident (a renamed parameter or an edited docstring in a hashed function moves them too). A deliberate change updates
# these two literals in the same commit and says so, in plain words, in the report of the change.
GOLDEN_WORKING_FINGERPRINT = "36a8b5392f5a"
GOLDEN_LOOK_FINGERPRINT = "1e2efc2018ca"
GOLDEN_TYPOGRAPHY_FINGERPRINT = "619eb24b"        # sha256 of typography.py: names every card, lower-third clip and join group that holds one
GOLDEN_TITLES_FILE_HASH = "0650bbe7"
GOLDEN_SOLVER_FINGERPRINT = "0cb8b59511f6"


def test_the_typography_titles_and_framing_fingerprints_are_pinned():
    """Editing typography.py or titles.py re-keys every card, lower-third and join group of every project, 1080p SDR ones included; a change
    to the framing solver re-keys every still. Pinned so that only a deliberate edit moves them (and says so, with the new literal)."""
    from src.core import codeid
    from src.render import framing, titles, typography

    assert typography.fingerprint() == GOLDEN_TYPOGRAPHY_FINGERPRINT == codeid.file_hash(str(Path(typography.__file__)))
    assert codeid.file_hash(str(Path(titles.__file__))) == GOLDEN_TITLES_FILE_HASH
    assert framing.solver_fingerprint() == GOLDEN_SOLVER_FINGERPRINT


def test_the_working_space_and_look_fingerprints_are_pinned():
    assert W.fingerprint() == GOLDEN_WORKING_FINGERPRINT, (
        f"working.fingerprint() moved to {W.fingerprint()}: every key and table of the film changes. If that is the point of the change, update "
        "GOLDEN_WORKING_FINGERPRINT and say so in the report; if not, a hashed function's source text was edited by accident")
    assert color.look_fingerprint() == GOLDEN_LOOK_FINGERPRINT, (
        f"color.look_fingerprint() moved to {color.look_fingerprint()}: every key and lattice of the film changes. If that is the point of the change, "
        "update GOLDEN_LOOK_FINGERPRINT and say so in the report; if not, a hashed function's source text was edited by accident")
