"""O2 with C6: the per-clip highlight curve is a tone table chosen on the SDR lattice and applies to SDR outputs only. An HDR master shares the
gain shaper and gets no curve, in its filter, its stills and its keys. Helpers are those of tests/test_hdr.py."""
import numpy as np
from PIL import Image

from src.render import color, correction as C, hdr, working as W
from src.render.assembler import VideoAssembler
from test_hdr import _run

KNEE = C.HL_KNEE


def _curved(gain=(1.1, 1.0, 0.9), strength=0.6):
    return C.Correction(gain, 1.0, W.Tone("highlight", (KNEE, strength, 0.0)))


def test_an_hdr_filter_has_no_curve_in_its_shaper_or_tone_step_and_an_sdr_filter_has_one():
    curved, plain = _curved(), C.Correction((1.1, 1.0, 0.9))

    def f(corr, out):
        return color.video_grade_filter(True, (64, 36), pix_fmt="yuv422p10le", correction=corr, build_files=False, output=out)

    assert "tone_" in f(curved, "sdr709") and "tone_" not in f(plain, "sdr709")
    assert "tone_" not in f(curved, "hlg2020"), "no curve, no tone table in an HDR filter"
    assert f(curved, "hlg2020") == f(plain, "hlg2020"), "the gains are the same and shared, nothing else differs"
    assert "work_" in f(curved, "hlg2020")                       # the gain shaper is shared by both outputs
    assert not C.has_tone(curved, "hlg2020") and C.has_tone(curved, "sdr709")
    only_tone = C.Correction((1.0, 1.0, 1.0), 1.0, W.Tone("highlight", (KNEE, 0.6, 0.0)))
    assert f(only_tone, "hlg2020") == f(None, "hlg2020")        # a curve alone is the identity for an HDR master


def _video_mean(corr, out, level=0.80):
    sig = np.full((8, 8, 3), level)
    h, w, _ = sig.shape
    raw = (sig * 65535.0 + 0.5).astype("<u2").tobytes()
    yuv = _run("-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", f"{w}x{h}", "-i", "-", "-vf",
               "scale=out_color_matrix=bt2020:out_range=tv:in_range=pc:flags=accurate_rnd+full_chroma_int,format=yuv444p10le,"
               "setparams=colorspace=bt2020nc:color_primaries=bt2020:color_trc=arib-std-b67:range=tv", "-frames:v", "1", "-f", "rawvideo", "-", stdin=raw)
    o = W.OUTPUTS[out]
    g = _run("-f", "rawvideo", "-pix_fmt", "yuv444p10le", "-s", f"{w}x{h}", "-colorspace", "bt2020nc", "-color_range", "tv", "-i", "-", "-vf",
             color.video_grade_filter(True, None, pix_fmt="yuv444p10le", correction=corr, output=out)
             + f",scale=in_color_matrix={o.tags.matrix}:in_range=tv:out_range=pc:flags=accurate_rnd+full_chroma_int,format=rgb48le",
             "-frames:v", "1", "-f", "rawvideo", "-", stdin=yuv)
    return np.frombuffer(g, dtype="<u2").reshape(h, w, 3).astype(float).mean((0, 1)) / 65535.0


def test_sdr_stills_and_sdr_video_both_carry_the_curve_and_hdr_ones_do_not(small_luts):
    curved, plain = _curved(strength=0.6), C.Correction((1.1, 1.0, 0.9))
    rng = np.random.default_rng(4)
    bright = Image.fromarray(np.clip(rng.normal(215, 25, (90, 160, 3)), 0, 255).astype(np.uint8))      # highlights: above the curve's knee
    a, b = np.asarray(color.grade_image(bright, correction=curved), dtype=float), np.asarray(color.grade_image(bright, correction=plain), dtype=float)
    assert np.abs(a - b).mean() > 1.0 and a.mean() < b.mean(), "an SDR still carries the curve (it would lose it if the tone step left the still path)"
    ha = color.grade_image_hdr(bright, correction=curved, output="hlg2020")
    hb = color.grade_image_hdr(bright, correction=plain, output="hlg2020")
    assert np.array_equal(ha, hb), "an HDR still does not"
    assert abs(_video_mean(curved, "sdr709").mean() - _video_mean(plain, "sdr709").mean()) > 0.01, "an SDR video carries the curve"
    assert np.abs(_video_mean(curved, "hlg2020") - _video_mean(plain, "hlg2020")).max() < 1e-6, "an HDR video does not"


def test_hdr_keys_do_not_carry_the_sdr_tone_and_sdr_keys_do(tmp_path):
    from src.core.models import MediaType, TimelineClip
    still = tmp_path / "s.jpg"
    Image.new("RGB", (64, 48), (200, 210, 220)).save(still)
    clip = TimelineClip(clip_id="s1", asset_id="s1", source_path=str(still), media_type=MediaType.PHOTO, duration_sec=2.0)
    sdr = VideoAssembler(tmp_path / "c", tmp_path / "o", width=640, height=360)
    h = VideoAssembler(tmp_path / "c", tmp_path / "o", width=640, height=360, output="hlg2020")
    keys = {}
    for name, corr in (("plain", C.Correction((1.1, 1.0, 0.9))), ("curved", _curved()), ("curved2", _curved(strength=0.3))):
        sdr._clip_corrections = h._clip_corrections = {"s1": corr}
        keys[name] = (sdr.clip_key(clip), h.clip_key(clip))
    assert len({keys["plain"][0], keys["curved"][0], keys["curved2"][0]}) == 3, "the SDR key moves with the curve"
    assert keys["plain"][1] == keys["curved"][1] == keys["curved2"][1], "the HDR key does not"
    assert keys["plain"][0] != keys["plain"][1]


def test_the_matches_sdr_band_is_below_every_clip_curve(small_luts):
    """`hdr: matches SDR` reads the pixels the SDR master shows between 2 and 40 percent of white: working light below 0.27, where every curve is
    the identity, so a curved clip still agrees there."""
    assert KNEE >= 0.30 and 0.40 / W.RENDER_GAIN < 0.30
    curved = _curved(gain=(1.0, 1.0, 1.0), strength=C.HL_STRENGTH_MAX)
    w = np.exp(np.linspace(np.log(0.01), np.log(0.8), 200))
    rgb = np.stack([w] * 3, -1)
    toned_sdr = color.lattice_transform(W.encode(W.apply_tone(rgb, curved.tone)))
    light_sdr = (toned_sdr ** 2.2) @ W.LUMA_709
    light_hdr = (hdr.hlg_to_display(hdr.lattice(W.encode(rgb))) @ W.LUMA_2020) / hdr.SDR_WHITE_REL
    band = (light_sdr > 0.02) & (light_sdr < 0.40)
    assert band.sum() > 40
    assert np.abs(np.log2(light_hdr[band] / light_sdr[band]) - np.log2(hdr.DIFFUSE_LIFT)).max() < 0.02, "the deliberate exposure offset, nothing else"
    assert (light_sdr[w > 0.6] < light_hdr[w > 0.6]).all(), "above the knee the curve and the shoulder differ, as designed"
