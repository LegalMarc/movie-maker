"""Tests for src/ingest/raw.py (Core Image RAW development, v7 C3) and the places that now call it instead of sips."""
import os
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.core.models import MediaType, MotionEffect, TimelineClip
from src.ingest import raw
from src.render import color

MEDIA = Path(os.getenv("MEDIA_DIR", Path(__file__).resolve().parents[1] / "data" / "inputs" / "media"))
REAL_LANDSCAPE = MEDIA / "IMG_1340.DNG"     # 4032 x 3024, as shot
REAL_PORTRAIT = MEDIA / "IMG_1401.DNG"      # EXIF orientation 6: must come out upright


@pytest.fixture(autouse=True)
def _decoder(monkeypatch):
    monkeypatch.setattr(raw, "_decoder", "test.dng")      # never open a fake file with Core Image just to read the version


def fake_dng(tmp_path, name="a.dng", size=100):
    p = tmp_path / name
    p.write_bytes(b"d" * size)
    return p


def make_assembler(tmp_path):
    from src.render.assembler import VideoAssembler
    return VideoAssembler(tmp_path / "c", tmp_path / "o")


def still(src, **kw):
    base = dict(clip_id="c1", asset_id="a", source_path=str(src), media_type=MediaType.PHOTO, duration_sec=2.4,
                motion_effect=MotionEffect.KEN_BURNS_ZOOM_IN)
    base.update(kw)
    return TimelineClip(**base)


# ------------------------------------------------------------------ keys

def test_fingerprint_tracks_version_and_every_setting(monkeypatch):
    f0 = raw.fingerprint()
    assert raw.fingerprint() == f0
    for name, value in (("RAW_VERSION", raw.RAW_VERSION + 1), ("BOOST_AMOUNT", 0.5), ("BOOST_SHADOW_AMOUNT", 0.5),
                        ("LOCAL_TONE_MAP_AMOUNT", 0.5), ("HIGHLIGHT_RECOVERY", False), ("GAMUT_MAPPING", False),
                        ("CLIP_TARGET_PCT", 1.0), ("HIGHLIGHT_EV_STEPS", (0.0, -1.0))):
        monkeypatch.setattr(raw, name, value)
        assert raw.fingerprint() != f0, name
        monkeypatch.undo()
        monkeypatch.setattr(raw, "_decoder", "test.dng")


def test_cache_signature_tracks_decoder_and_is_empty_for_non_raw(monkeypatch, tmp_path):
    s0 = raw.cache_signature("x.dng")
    monkeypatch.setattr(raw, "_decoder", "9.dng")
    assert raw.cache_signature("x.dng") != s0
    assert raw.raw_cache_signature(tmp_path / "a.jpg") == ""
    assert raw.raw_cache_signature(tmp_path / "a.DNG") != ""


def test_cache_path_tracks_file_size_mtime_and_settings(tmp_path, monkeypatch):
    p = fake_dng(tmp_path)
    base = raw._cache_path(p, 3840, 0.0, True, tmp_path)
    assert base.parent == tmp_path and base.suffix == ".png" and base.name.startswith("a_")
    assert raw._cache_path(p, 3840, 0.0, True, tmp_path) == base
    assert raw._cache_path(p, 2400, 0.0, True, tmp_path) != base
    assert raw._cache_path(p, 3840, 0.3, True, tmp_path) != base
    assert raw._cache_path(p, 3840, 0.0, False, tmp_path) != base
    monkeypatch.setattr(raw, "BOOST_AMOUNT", 0.7)
    assert raw._cache_path(p, 3840, 0.0, True, tmp_path) != base
    monkeypatch.undo()
    monkeypatch.setattr(raw, "_decoder", "test.dng")
    p.write_bytes(b"e" * 101)
    assert raw._cache_path(p, 3840, 0.0, True, tmp_path) != base
    p.write_bytes(b"d" * 100)
    os.utime(p, ns=(1_000_000_000, 1_000_000_000))
    assert raw._cache_path(p, 3840, 0.0, True, tmp_path) != base


def test_cache_default_dir_is_data_cache_raw(tmp_path):
    p = fake_dng(tmp_path)
    assert raw._cache_path(p, None, 0.0, True, None).parent == raw.Path(raw.CACHE_DIR) / "raw"


def test_clip_key_of_a_dng_tracks_the_developer_but_other_stills_do_not(tmp_path, monkeypatch):
    dng, jpg = fake_dng(tmp_path), tmp_path / "a.jpg"
    jpg.write_bytes(b"j" * 100)
    a = make_assembler(tmp_path)
    kd, kj = a.clip_key(still(dng)), a.clip_key(still(jpg))
    monkeypatch.setattr(raw, "BOOST_AMOUNT", 0.5)
    assert a.clip_key(still(dng)) != kd
    assert a.clip_key(still(jpg)) == kj
    monkeypatch.undo()
    monkeypatch.setattr(raw, "_decoder", "test.dng")
    assert a.clip_key(still(dng)) == kd
    monkeypatch.setattr(raw, "RAW_VERSION", raw.RAW_VERSION + 1)
    assert a.clip_key(still(dng)) != kd


def test_framing_cache_key_tracks_the_developer_for_dng_only(tmp_path, monkeypatch):
    from src.render import framing
    dng, jpg = fake_dng(tmp_path), tmp_path / "a.jpg"
    jpg.write_bytes(b"j" * 100)
    kd, kj = framing._cache_key(dng), framing._cache_key(jpg)
    monkeypatch.setattr(raw, "RAW_VERSION", raw.RAW_VERSION + 1)
    assert framing._cache_key(dng) != kd and framing._cache_key(jpg) == kj


def test_export_and_dedupe_keys_track_the_developer_for_dng_only(tmp_path, monkeypatch):
    from src.curate import dedupe
    from src.core.models import MediaAsset
    from src.editorial import export
    dng, jpg = fake_dng(tmp_path), tmp_path / "a.jpg"
    jpg.write_bytes(b"j" * 100)

    def asset(p):
        return MediaAsset(id=p.name, file_path=str(p), media_type=MediaType.PHOTO, width=10, height=10)

    before = (export._stat_sig(str(dng)), export._stat_sig(str(jpg)), dedupe._cache_key(asset(dng)), dedupe._cache_key(asset(jpg)))
    monkeypatch.setattr(raw, "RAW_VERSION", raw.RAW_VERSION + 1)
    after = (export._stat_sig(str(dng)), export._stat_sig(str(jpg)), dedupe._cache_key(asset(dng)), dedupe._cache_key(asset(jpg)))
    assert after[0] != before[0] and after[2] != before[2]
    assert after[1] == before[1] and after[3] == before[3]


# ------------------------------------------------------------------ highlight rule

def test_highlight_ev_steps_down_until_the_clip_target_is_met(monkeypatch, tmp_path):
    p = fake_dng(tmp_path)
    monkeypatch.setattr(raw, "_native_long_side", lambda _p: 8000)
    clipped = {0.0: 2.0, -0.15: 0.5, -0.30: 0.1, -0.45: 0.0}      # percent clipped at each step

    def fake_render(_p, _scale, ev):
        a = np.zeros((1000, 1000, 3), np.uint16)
        a.reshape(-1, 3)[: int(clipped[ev] / 100 * 1_000_000)] = 65535
        return a

    monkeypatch.setattr(raw, "_render", fake_render)
    assert raw.highlight_ev(p) == -0.30
    clipped.update({0.0: 0.1})
    assert raw.highlight_ev(p) == 0.0                              # a normal frame is untouched
    clipped.update({0.0: 9.0, -0.15: 9.0, -0.30: 9.0, -0.45: 9.0})
    assert raw.highlight_ev(p) == raw.HIGHLIGHT_EV_STEPS[-1]       # never goes past the last step


# ------------------------------------------------------------------ cache behaviour with a stand-in decoder

def test_png_cache_roundtrip_is_exact_and_16_bit(tmp_path):
    rng = np.random.default_rng(0)
    a = rng.integers(0, 65536, (37, 53, 3), dtype=np.uint16)
    f = tmp_path / "x.png"
    raw._write_png(a, f)
    assert np.array_equal(raw._read_png(f), a)


def test_develop_caches_and_second_call_does_not_render(tmp_path, monkeypatch):
    p = fake_dng(tmp_path)
    calls = []
    arr = (np.arange(40 * 60 * 3, dtype=np.uint32).reshape(40, 60, 3) * 7 % 65536).astype(np.uint16)

    def fake_render(_p, scale, ev):
        calls.append((scale, ev))
        return arr

    monkeypatch.setattr(raw, "_render", fake_render)
    monkeypatch.setattr(raw, "_native_long_side", lambda _p: 6000)
    monkeypatch.setattr(raw, "highlight_ev", lambda _p: -0.15)
    cd = tmp_path / "cache"
    a = raw.develop_raw_array(p, 3000, cache_dir=cd)
    assert calls == [(0.5, -0.15)]                                  # scale from max_side, EV from the adaptive rule
    assert len(list(cd.glob("*.png"))) == 1
    b = raw.develop_raw_array(p, 3000, cache_dir=cd)
    assert calls == [(0.5, -0.15)] and np.array_equal(a, b)         # second call is served from the cache
    raw.develop_raw_array(p, 3000, exposure_ev=0.5, cache_dir=cd)
    assert calls[-1] == (0.5, 0.35)                                 # exposure_ev adds to the adaptive step
    raw.develop_raw_array(p, 3000, use_cache=False, cache_dir=cd)
    assert len(calls) == 3 and len(list(cd.glob("*.png"))) == 2    # use_cache=False neither reads nor writes


def test_corrupt_cache_file_is_developed_again(tmp_path, monkeypatch):
    p = fake_dng(tmp_path)
    arr = np.full((8, 8, 3), 1234, np.uint16)
    monkeypatch.setattr(raw, "_render", lambda *_: arr)
    monkeypatch.setattr(raw, "_native_long_side", lambda _p: 8)
    monkeypatch.setattr(raw, "highlight_ev", lambda _p: 0.0)
    cd = tmp_path / "cache"
    raw.develop_raw_array(p, cache_dir=cd)
    next(cd.glob("*.png")).write_bytes(b"not a png")
    assert np.array_equal(raw.develop_raw_array(p, cache_dir=cd), arr)


def test_develop_raw_returns_a_display_p3_tagged_8_bit_pil_image(tmp_path, monkeypatch):
    p = fake_dng(tmp_path)
    monkeypatch.setattr(raw, "_render", lambda *_: np.full((10, 20, 3), 32768, np.uint16))
    monkeypatch.setattr(raw, "_native_long_side", lambda _p: 20)
    monkeypatch.setattr(raw, "highlight_ev", lambda _p: 0.0)
    img = raw.develop_raw(p, cache_dir=tmp_path / "c")
    assert img.mode == "RGB" and img.size == (20, 10)
    from PIL import ImageCms
    import io
    prof = ImageCms.ImageCmsProfile(io.BytesIO(img.info["icc_profile"]))
    assert "P3" in ImageCms.getProfileDescription(prof)
    assert abs(int(np.asarray(img).mean()) - 128) <= 1


# ------------------------------------------------------------------ call sites use the developer, not sips

def test_assembler_loads_a_dng_through_the_developer(tmp_path, monkeypatch):
    p = fake_dng(tmp_path)
    seen = {}

    def fake(path, max_side=None, **kw):
        seen["args"] = (Path(path), max_side)
        return np.full((30, 40, 3), 30000, np.uint16)

    monkeypatch.setattr(raw, "develop_raw_array", fake)
    monkeypatch.setattr("subprocess.run", lambda *a, **k: pytest.fail("sips or any subprocess must not run for a DNG"))
    a = make_assembler(tmp_path)
    arr = a._load_still(p)
    assert seen["args"] == (p, 3840) and arr.dtype == np.uint16
    g = color.grade_image(arr, max_side=3840)
    assert g.size == (40, 30) and g.mode == "RGB"


def test_framing_analysis_loads_a_dng_through_the_developer(tmp_path, monkeypatch):
    from src.render import framing
    p = fake_dng(tmp_path)
    seen = {}

    def fake(path, max_side=None, **kw):
        seen["args"] = (Path(path), max_side)
        return Image.new("RGB", (64, 48), (90, 120, 150))

    monkeypatch.setattr(raw, "develop_raw", fake)
    monkeypatch.setattr("subprocess.run", lambda *a, **k: pytest.fail("sips must not run"))
    img = framing._load_for_analysis(p)
    assert seen["args"] == (p, framing.ANALYSIS_MAX_SIDE) and img.size == (64, 48)


def test_thumbnail_makers_use_the_developer_for_dng(tmp_path, monkeypatch):
    from src.curate import dedupe
    from src.editorial import export
    p = fake_dng(tmp_path)
    calls = []
    monkeypatch.setattr(raw, "write_thumbnail", lambda path, out, px, quality=85: calls.append((Path(path), Path(out), px)))
    monkeypatch.setattr("subprocess.run", lambda *a, **k: pytest.fail("sips must not run"))
    export._still_thumb(str(p), tmp_path / "e.jpg", 400)
    dedupe._still_thumbnail(str(p), tmp_path / "d.jpg", 640)
    assert calls == [(p, tmp_path / "e.jpg", 400), (p, tmp_path / "d.jpg", 640)]


def test_write_thumbnail_makes_a_tagged_jpeg(tmp_path, monkeypatch):
    p = fake_dng(tmp_path)
    monkeypatch.setattr(raw, "_render", lambda *_: np.full((30, 40, 3), 20000, np.uint16))
    monkeypatch.setattr(raw, "_native_long_side", lambda _p: 40)
    monkeypatch.setattr(raw, "highlight_ev", lambda _p: 0.0)
    out = tmp_path / "t.jpg"
    raw.write_thumbnail(p, out, 40)
    im = Image.open(out)
    assert im.size == (40, 30) and im.info.get("icc_profile")


def test_grade_image_of_a_16_bit_array_matches_the_8_bit_path_closely():
    rng = np.random.default_rng(3)
    base = rng.integers(0, 256, (24, 32, 3), dtype=np.uint8)
    a16 = (base.astype(np.uint16) * 257)
    g16 = np.asarray(color.grade_image(a16, max_side=None), dtype=np.float32)       # read as Display P3 (raw.OUTPUT_SPACE)
    tagged = Image.fromarray(base)
    tagged.info["icc_profile"] = raw.icc_profile()
    g8 = np.asarray(color.grade_image(tagged, max_side=None), dtype=np.float32)
    assert g16.shape == g8.shape == (24, 32, 3)
    assert np.abs(g16 - g8).mean() < 1.5            # same LUT, different dither
    small = color.grade_image(np.zeros((40, 80, 3), np.uint16), max_side=40)
    assert small.size == (40, 20)


# ------------------------------------------------------------------ real DNGs (slow)

needs_media = pytest.mark.skipif(not (REAL_LANDSCAPE.exists() and REAL_PORTRAIT.exists()), reason="needs the real media folder (set MEDIA_DIR)")


@pytest.mark.slow
@needs_media
def test_real_dng_is_developed_to_16_bit_display_p3_and_cached(tmp_path):
    cd = tmp_path / "cache"
    t0 = time.time()
    a = raw.develop_raw_array(REAL_LANDSCAPE, 2048, cache_dir=cd)
    first = time.time() - t0
    assert a.dtype == np.uint16 and a.shape == (1536, 2048, 3)       # 4:3, long side as asked
    assert int(a.max()) > 55000 and int(a.min()) < 3000               # uses the range
    assert len(np.unique(a[..., 1])) > 2000                           # genuine 16-bit data, not an upscaled 8-bit image
    assert raw.analysis_stats(a)["clipped_pct"] < 1.0
    files = list(cd.glob("*.png"))
    assert len(files) == 1
    import Quartz
    from Foundation import NSURL
    src = Quartz.CGImageSourceCreateWithURL(NSURL.fileURLWithPath_(str(files[0])), None)
    img = Quartz.CGImageSourceCreateImageAtIndex(src, 0, None)
    assert Quartz.CGImageGetBitsPerComponent(img) == 16
    assert Quartz.CGColorSpaceCopyName(Quartz.CGImageGetColorSpace(img)) == Quartz.kCGColorSpaceDisplayP3     # the output colour space is known
    t0 = time.time()
    b = raw.develop_raw_array(REAL_LANDSCAPE, 2048, cache_dir=cd)
    second = time.time() - t0
    assert np.array_equal(a, b) and second < first                    # the cache is hit
    assert len(list(cd.glob("*.png"))) == 1


@pytest.mark.slow
@needs_media
def test_real_portrait_dng_comes_out_upright_and_pil_matches():
    arr = raw.develop_raw_array(REAL_PORTRAIT, 1024, use_cache=False)
    assert arr.shape[0] > arr.shape[1] and max(arr.shape[:2]) == 1024   # EXIF orientation 6 applied
    img = raw.develop_raw(REAL_PORTRAIT, 1024, use_cache=False)
    assert img.size == (arr.shape[1], arr.shape[0]) and img.info["icc_profile"]
