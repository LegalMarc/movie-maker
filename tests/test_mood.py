"""Tests for the per-chapter mood (C4): src/render/mood.py, its LUT baking in color.py and its cache keys."""
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from src.core.manifest import ProjectManifest
from src.core.models import Chapter, MediaType, MotionEffect, NarrativeStoryboard, TimelineClip
from src.render import color, mood as M


def spec(**kw):
    return M.MoodSpec(**kw)


def make_manifest(moods):
    """Two chapters, c1 and c2; ``moods`` maps a chapter id to a mood dict."""
    chapters = [{"id": cid, "name": cid, "center": {"lat": 0, "lon": 0}, "match": {"date": {"days": ["2026-01-01"]}},
                 **({"mood": moods[cid]} if cid in moods else {})} for cid in ("c1", "c2")]
    return ProjectManifest.model_validate({"title": "t", "chapters": chapters})


def photo(src, cid):
    return TimelineClip(clip_id=cid, asset_id=cid, source_path=str(src), media_type=MediaType.PHOTO, duration_sec=2.0,
                        motion_effect=MotionEffect.KEN_BURNS_ZOOM_IN)


def storyboard(src):
    return NarrativeStoryboard(title="t", theme="t", user_prompt="t", chapters=[
        Chapter(chapter_id="c1", title="a", location_name="a", clips=[photo(src, "k1"), photo(src, "k2")]),
        Chapter(chapter_id="c2", title="b", location_name="b", clips=[photo(src, "k3")])])


def assembler(tmp_path, manifest, sb):
    from src.render.assembler import VideoAssembler
    a = VideoAssembler(tmp_path / "c", tmp_path / "o", manifest=manifest)
    a.bind_moods(sb)
    return a


# ------------------------------------------------------------------ the mood itself

def test_library_names_are_documented_and_resolve():
    assert M.resolve(spec(name="neutral")) is None
    for name in M.MOODS:
        if name != "neutral":
            assert M.resolve(spec(name=name)) is not None


def test_intensity_zero_equals_no_mood():
    for name in M.MOODS:
        assert M.resolve(spec(name=name, intensity=0.0)) is None
    assert M.fingerprint(M.resolve(spec(name="golden", intensity=0.0))) is None
    ident = M.scaled(M._full_strength(spec(name="cool_mist")), 0.0)
    assert ident.is_identity()
    x = np.random.default_rng(3).random((50, 3))
    assert np.array_equal(M.mood_transform(x, ident), x)


def test_resolve_scales_toward_identity_and_explicit_values_override_the_name():
    full = M.resolve(spec(name="golden"))
    half = M.resolve(spec(name="golden", intensity=0.5))
    assert half.temperature == pytest.approx(full.temperature * 0.5)
    assert half.saturation == pytest.approx(1 + (full.saturation - 1) * 0.5)
    assert M.resolve(spec(name="golden", temperature=0.2)).temperature == pytest.approx(0.2)
    assert M.resolve(spec(temperature=-0.3)).temperature == pytest.approx(-0.3)   # parameters alone, no name


def test_manifest_values_outside_the_caps_are_rejected():
    for bad in (dict(name="nope"), dict(temperature=1.5), dict(gain=1.2), dict(saturation=2.0), dict(intensity=1.5),
                dict(lift=[0.0, 0.0]), dict(unknown=1)):
        with pytest.raises(ValidationError):
            spec(**bad)


@pytest.mark.parametrize("name", [n for n in M.MOODS if n != "neutral"])
def test_mood_never_clips_or_crushes_and_keeps_order(name):
    p = M.resolve(spec(name=name))
    g = np.linspace(0, 1, 129)[:, None] * np.ones(3)
    out = M.mood_transform(g, p)
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert np.all(np.diff(out @ M.LUMA) >= -1e-12), "a grey ramp stays monotonic"
    assert np.allclose(out[-1], p.gain, atol=0.01), "white stays white; only a gain below 1 tints it"
    assert out[0].max() < 0.07, "blacks may lift for a misty mood but never go milky"
    # white gets no highlight bump even at full softness unless the gain tints it
    assert M.mood_transform(np.ones((1, 3)), M.MoodParams(highlight_softness=1.0))[0] == pytest.approx([1, 1, 1])


@pytest.mark.parametrize("name", ["cool_mist", "golden", "dusk", "lush"])
def test_skin_hue_stays_inside_the_c8_band(name):
    from src.qa import colour as Q
    skin = color.atlantic_look(np.array([[0.80, 0.58, 0.46], [0.65, 0.45, 0.35], [0.90, 0.70, 0.58], [0.55, 0.38, 0.30]]))
    out = M.mood_transform(skin, M.resolve(spec(name=name)))

    def hue(rgb):
        c = Q.ycbcr(rgb * 255.0)
        return np.array([Q.vector_angle_chroma(x[1], x[2]) for x in c])
    (h0, c0), (h1, c1) = hue(skin).T, hue(out).T
    assert np.all(np.abs(h1 - h0) < 8.0), "the mood moves a face by under 8 degrees"
    assert np.all(c1 > Q.SKIN_MIN_CHROMA) and np.all(c1 < Q.SKIN_MAX_CHROMA)
    assert np.all(np.abs((h1 - Q.SKIN_LINE_DEG + 180) % 360 - 180) < Q.SKIN_HUE_TOL)


# ------------------------------------------------------------------ LUTs

def test_mood_lut_generation_is_deterministic_and_named_by_fingerprint(tmp_path):
    p = M.resolve(spec(name="cool_mist", intensity=0.7))
    a = color.generate_luts(tmp_path / "a", n=9, mood=p)
    b = color.generate_luts(tmp_path / "b", n=9, mood=p)
    for stem in a:
        assert a[stem].read_bytes() == b[stem].read_bytes()
    grade = a[color.GRADE_LUT].name
    assert M.fingerprint(p) in grade and color.look_fingerprint() in grade
    for stem in (color.IN_HLG_LUT, color.IN_SDR_LUT):
        assert M.fingerprint(p) not in a[stem].name, "the input tables do not depend on the mood"
    assert M.fingerprint(p) == M.fingerprint(M.resolve(spec(name="cool_mist", intensity=0.7)))
    assert M.fingerprint(p) != M.fingerprint(M.resolve(spec(name="cool_mist", intensity=0.71)))
    assert not list((tmp_path / "a").glob("*.part")), "no temporary file is left behind"


def test_no_mood_leaves_look_luts_and_filter_untouched(tmp_path):
    plain = color.generate_luts(tmp_path / "p", n=9)
    for p in plain.values():
        assert "_m" not in p.stem.split(color.look_fingerprint())[-1]
    assert color._grade_name(color.DEFAULT_LOOK, None) == color._grade_name(color.DEFAULT_LOOK)
    assert color._grade_name(color.DEFAULT_LOOK, M.MoodParams()) == color._grade_name(color.DEFAULT_LOOK)
    assert color.video_grade_filter(False, (320, 180), mood=None) == color.video_grade_filter(False, (320, 180))
    zero = color.generate_luts(tmp_path / "z", n=9, mood=M.resolve(spec(name="golden", intensity=0.0)))
    for stem in plain:
        assert plain[stem].read_bytes() == zero[stem].read_bytes()


def test_mood_lut_is_the_look_followed_by_the_mood(tmp_path):
    p = M.resolve(spec(name="golden"))
    base = color.read_cube(color.generate_luts(tmp_path / "p", n=9)[color.GRADE_LUT])
    withm = color.read_cube(color.generate_luts(tmp_path / "m", n=9, mood=p)[color.GRADE_LUT])
    expect = M.mood_transform(base.reshape(-1, 3).astype(np.float64), p).reshape(base.shape)
    assert np.abs(withm - expect).max() < 2e-6      # .cube text keeps six places


def _patch():
    """Smooth colour patches (a hue sweep over three tones) so the 65-point LUT interpolation error stays small."""
    h = np.linspace(0, 1, 48)
    rows = []
    for v in (0.3, 0.55, 0.8):
        for s in (0.25, 0.6):
            r = v * (1 - s + s * np.clip(np.abs(h * 6 - 3) - 1, 0, 1))
            g = v * (1 - s + s * np.clip(2 - np.abs(h * 6 - 2), 0, 1))
            b = v * (1 - s + s * np.clip(2 - np.abs(h * 6 - 4), 0, 1))
            rows.append(np.stack([r, g, b], -1))
    return (np.clip(np.stack(rows), 0, 1) * 255).round().astype(np.uint8)   # (6, 48, 3)


def _ff(*args):
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", *args], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("name", ["cool_mist", "golden"])
def test_stills_and_video_get_the_same_colour_for_the_same_input(tmp_path, name):
    p = M.resolve(spec(name=name))
    patch = _patch()
    src_png = tmp_path / "src.png"
    Image.fromarray(np.kron(patch, np.ones((8, 1, 1), dtype=np.uint8))).save(src_png)   # (48, 48, 3) blocks of rows
    still = np.asarray(color.grade_image(Image.open(src_png).convert("RGB"), max_side=None, mood=p), dtype=np.float32)
    # the video path: BT.709 limited-range 10-bit source -> the assembler's grade filter -> back to full-range RGB
    to_yuv, graded, back = tmp_path / "s.mkv", tmp_path / "g.mkv", tmp_path / "b.png"
    _ff("-i", str(src_png), "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv444p10le,"
        "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv", "-frames:v", "1", "-c:v", "ffv1", str(to_yuv))
    _ff("-i", str(to_yuv), "-vf", color.video_grade_filter(False, None, mood=p, pix_fmt="yuv444p10le"), "-frames:v", "1", "-c:v", "ffv1", str(graded))
    _ff("-i", str(graded), "-vf", "scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=accurate_rnd+full_chroma_int,format=rgb24",
        "-frames:v", "1", str(back))
    video = np.asarray(Image.open(back).convert("RGB"), dtype=np.float32)
    diff = np.abs(video - still)
    assert diff.mean() < 1.0 and diff.max() < 5.0, f"video and still differ by {diff.mean():.2f} mean, {diff.max():.1f} max (of 255)"
    plain = np.asarray(color.grade_image(Image.open(src_png).convert("RGB"), max_side=None), dtype=np.float32)
    assert np.abs(still - plain).mean() > 3.0, "the mood visibly changes the picture, so the comparison above is not vacuous"


# ------------------------------------------------------------------ cache keys

def test_no_mood_keys_are_unchanged(tmp_path):
    src = tmp_path / "a.jpg"
    src.write_bytes(b"1" * 100)
    sb = storyboard(src)
    from src.render.assembler import VideoAssembler
    bare = VideoAssembler(tmp_path / "c", tmp_path / "o")                           # no manifest: the pre-mood path
    none = assembler(tmp_path, make_manifest({}), sb)
    neutral = assembler(tmp_path, make_manifest({"c1": {"name": "neutral"}, "c2": {"name": "golden", "intensity": 0}}), sb)
    for clip in (c for ch in sb.chapters for c in ch.clips):
        assert bare.clip_key(clip) == none.clip_key(clip) == neutral.clip_key(clip)


def test_only_the_chapter_whose_mood_changed_gets_new_keys(tmp_path):
    src = tmp_path / "a.jpg"
    src.write_bytes(b"1" * 100)
    sb = storyboard(src)
    keys = lambda moods: {c.clip_id: assembler(tmp_path, make_manifest(moods), sb).clip_key(c) for ch in sb.chapters for c in ch.clips}  # noqa: E731
    base = keys({})
    one = keys({"c1": {"name": "golden"}})
    assert one["k1"] != base["k1"] and one["k2"] != base["k2"] and one["k3"] == base["k3"]
    two = keys({"c1": {"name": "golden"}, "c2": {"name": "cool_mist"}})
    assert two["k1"] == one["k1"] and two["k2"] == one["k2"] and two["k3"] != base["k3"]
    changed = keys({"c1": {"name": "golden", "intensity": 0.5}, "c2": {"name": "cool_mist"}})
    assert changed["k1"] != two["k1"] and changed["k3"] == two["k3"]
    assert keys({"c1": {"name": "golden", "intensity": 0.5}}) == {**changed, "k3": base["k3"]}


def test_cold_open_and_reprise_shots_keep_the_plain_look(tmp_path):
    src = tmp_path / "a.jpg"
    src.write_bytes(b"1" * 100)
    sb = storyboard(src)
    sb.cold_open = [photo(src, "k0")]
    m = make_manifest({"c1": {"name": "golden"}})
    assert set(M.clip_moods(sb, m)) == {"k1", "k2"}


def test_a_manifest_without_moods_dumps_and_hashes_as_before():
    m = make_manifest({})
    assert all("mood" not in c for c in m.model_dump(mode="json")["chapters"])
    assert "mood" not in m.dump_yaml()
    from src.render.checkpoint import project_inputs
    plain = project_inputs(m)
    assert "mood" not in plain
    mm = make_manifest({"c1": {"name": "golden"}})
    with_mood = project_inputs(mm)
    assert with_mood["manifest"] == plain["manifest"], "a mood does not re-run the plan"
    assert with_mood["mood"] != project_inputs(make_manifest({"c1": {"name": "cool_mist"}}))["mood"]


def test_provenance_records_moods_only_when_present():
    from src.render import provenance as P
    assert "moods" not in P._look("atlantic", make_manifest({}))
    rec = P._look("atlantic", make_manifest({"c2": {"name": "cool_mist", "intensity": 0.5}}))
    assert rec["moods"]["c2"]["name"] == "cool_mist" and rec["moods"]["c2"]["fingerprint"]
