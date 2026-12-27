"""Tests for the per-shot correction (C1): src/render/correction.py, src/render/correction_measure.py and their wiring."""
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.core.manifest import ProjectManifest
from src.core.models import Chapter, MediaType, MotionEffect, NarrativeStoryboard, TimelineClip
from src.render import color, correction as C, correction_measure as M, working as W


# ------------------------------------------------------------------ synthetic scenes

def _scene(cast=(1.0, 1.0, 1.0), level=1.0, seed=0, size=(96, 128), via_hlg=False):
    """A frame in the encoded working space: a grey card (half the frame, a ramp of mid-tones), coloured patches (sky, foliage,
    brick) and the whole scene multiplied in linear light by ``cast`` and ``level``. ``via_hlg`` sends it through an HLG
    signal and the HLG input transform first (an HLG clip's frame as the measurement sees it)."""
    rng = np.random.default_rng(seed)
    h, w = size
    lin = np.zeros((h, w, 3))
    grey = np.linspace(0.08, 0.5, w // 2)[None, :, None] * np.ones((h, 1, 1))
    lin[:, : w // 2] = grey
    lin[: h // 2, w // 2:] = (0.10, 0.25, 0.60)
    lin[h // 2:, w // 2: 3 * w // 4] = (0.10, 0.30, 0.06)
    lin[h // 2:, 3 * w // 4:] = (0.40, 0.12, 0.08)
    lin = lin * level * np.asarray(cast)[None, None, :]
    lin = lin * (1.0 + 0.01 * rng.standard_normal(lin.shape))
    if via_hlg:
        return color.input_hlg(W.working_to_hlg(lin)).astype(np.float32)
    return W.encode(lin).astype(np.float32)


def _grey_spread(sig, corr):
    """Largest channel ratio error (against green) over the grey card of the frame after the correction, in linear light."""
    x = C.apply_shaper(sig, C.shaper_table(corr).astype(np.float32)) if corr else sig
    lin = W.decode(x[:, : sig.shape[1] // 2].astype(np.float64))[:, 8:]
    m = lin.reshape(-1, 3).mean(axis=0)
    return float(max(abs(m[0] / m[1] - 1), abs(m[2] / m[1] - 1)))


# ------------------------------------------------------------------ the model

def test_identity_everywhere():
    assert C.resolve(None) is None
    assert C.resolve(C.Auto(), C.CorrectionSpec(enabled=True)) is None
    assert C.fingerprint(None) is None and C.key_part(None) == ()
    assert C.video_filters(None) == ("", "")
    tab = C.shaper_table(C.Correction())
    x = np.linspace(0, 1, len(tab))
    assert np.abs(tab - x[:, None]).max() < 1e-6, "gain 1 is the identity curve"
    assert not C.has_table(C.Correction()) and C.has_table(C.Correction((1.1, 1.0, 1.0)))


def test_shaper_is_monotone_bounded_and_keeps_headroom_for_a_gained_highlight():
    for g in ((1.3, 1.0, 0.8), (0.7, 0.9, 0.8), (1.6, 1.6, 1.6)):
        tab = C.shaper_table(C.Correction(g))
        assert (np.diff(tab, axis=0) >= -1e-12).all() and tab.min() >= 0 and tab.max() <= 1
    up = C.shaper_table(C.Correction((1.6, 1.6, 1.6)))
    # photo white (working value 1.0) gained by 1.6 is still inside the working space, so it keeps its own level instead of a clip:
    # the output rises strictly over everything the encoding can hold of the input range below WMAX / 1.6
    top = int(round(float(W.encode(W.ENC_WMAX / 1.6)) * (len(up) - 1)))
    assert (np.diff(up[top - 300:top, 0]) > 0).all()
    assert up[int(round(float(W.encode(1.0)) * (len(up) - 1))), 0] < 1.0, "a gained photo white is not clipped"


def test_gain_in_the_shaper_is_a_linear_light_multiplication():
    c = C.Correction((1.2, 1.0, 0.85))
    tab = C.shaper_table(c)
    x = np.array([0.1, 0.3, 0.45])
    lin = W.decode(x)
    got = W.decode(C.apply_shaper(np.stack([x, x, x], -1), tab.astype(np.float32)))
    assert np.allclose(got, lin[:, None] * np.array(c.gain)[None, :], rtol=2e-3), "decode, multiply, re-encode"


def test_white_balance_bounds_and_luma_normalisation():
    wb = C.bounded_wb((1.6, 1.0, 0.5))
    assert wb[0] / wb[1] <= 1.15 + 1e-9 and wb[2] / wb[1] >= 1 / 1.15 - 1e-9
    assert abs(float(np.dot(C.LUMA_2020, wb)) - 1.0) < 1e-9, "white balance does not change exposure"
    assert C.power_wb(wb, 0.0) == (1.0, 1.0, 1.0)
    half = C.power_wb(wb, 0.5)
    assert 1.0 < half[0] / half[1] < wb[0] / wb[1]


def test_resolve_strength_mood_and_disabled():
    auto = C.Auto(C.bounded_wb((1.1, 1.0, 0.9)), 0.4, 1.0)
    full = C.resolve(auto, C.CorrectionSpec(enabled=True, strength=1.0))
    half = C.resolve(auto, C.CorrectionSpec(enabled=True, strength=0.5))
    moody = C.resolve(auto, C.CorrectionSpec(enabled=True, strength=1.0), mood=True)
    assert full is not None and half is not None and moody is not None
    assert abs(half.ev - 0.2) < 0.03 and abs(full.ev - 0.4) < 0.03
    cast = lambda c: c.gain[0] / c.gain[2]  # noqa: E731
    assert 1.0 < cast(half) < cast(full) and 1.0 < cast(moody) < cast(full), "a mood keeps half the white balance"
    assert abs(moody.ev - full.ev) < 0.03, "and all of the exposure"
    assert C.resolve(auto, C.CorrectionSpec(enabled=False)) is None
    assert C.resolve(auto, C.CorrectionSpec(enabled=True, strength=0.0)) is None


def test_manual_grade_adds_to_auto_and_auto_false_replaces_it():
    auto = C.Auto(C.bounded_wb((1.1, 1.0, 0.9)), 0.3, 1.0)
    spec = C.CorrectionSpec(enabled=True)
    base = C.resolve(auto, spec)
    plus = C.resolve(auto, spec, C.Grade(exposure_ev=0.5))
    assert abs((plus.ev - base.ev) - 0.5) < 0.03
    only = C.resolve(auto, spec, C.Grade(exposure_ev=0.5, auto=False))
    assert abs(only.ev - 0.5) < 0.03 and abs(only.gain[0] - only.gain[2]) < 1e-9, "no automatic white balance left"
    warm = C.resolve(None, C.CorrectionSpec(enabled=False), C.Grade(temperature=0.5))
    assert warm is not None and warm.gain[0] > warm.gain[2], "a manual grade applies even when automatic correction is off"
    assert warm.gain[0] / warm.gain[2] > 1.15 ** 0.5 * 0.99
    assert C.resolve(None, C.CorrectionSpec(enabled=False), C.Grade()) is None
    sat = C.resolve(None, C.CorrectionSpec(enabled=False), C.Grade(saturation=1.2))
    assert sat is not None and sat.saturation == 1.2 and sat.gain == (1.0, 1.0, 1.0)
    # manual values are not bound by the automatic limits
    assert C.resolve(None, spec, C.Grade(exposure_ev=2.0)).ev > C.EV_MAX


def test_grade_values_outside_the_caps_are_rejected():
    for bad in ({"exposure_ev": 2.5}, {"temperature": 1.5}, {"saturation": 0.2}, {"look_strength": 1.2}, {"colour": 1}):
        with pytest.raises(ValueError):
            C.grade_from_dict(bad)
    assert C.grade_from_dict(None) is None and C.grade_from_dict({"exposure_ev": 0.3}).exposure_ev == 0.3


# ------------------------------------------------------------------ the estimators

@pytest.mark.parametrize("via_hlg", [False, True])
def test_a_grey_card_with_a_known_cast_is_neutralised(via_hlg):
    cast = (1.10, 1.0, 0.92)
    sig = _scene(cast, via_hlg=via_hlg)
    st = M.frame_stat(sig)
    raw, conf, why = M.white_balance([st])
    assert conf > 0.8, why
    wb = C.power_wb(C.bounded_wb(raw), conf)
    before = _grey_spread(sig, None)
    after = _grey_spread(sig, C.Correction(wb))
    assert before > 0.08 and after < 0.03, f"grey card off by {before:.3f} before and {after:.3f} after"


def test_a_neutral_scene_is_left_alone():
    st = M.frame_stat(_scene())
    raw, conf, _ = M.white_balance([st])
    wb = C.bounded_wb(raw)
    assert max(abs(wb[0] - 1), abs(wb[2] - 1)) < 0.02


def test_the_cast_is_bounded_to_fifteen_percent():
    sig = _scene((1.35, 1.0, 0.8))
    raw, conf, _ = M.white_balance([M.frame_stat(sig)])
    wb = C.bounded_wb(raw)
    assert wb[0] / wb[1] <= 1.15 + 1e-9 and wb[2] / wb[1] >= 1 / 1.15 - 1e-9


def test_a_scene_that_is_coloured_all_over_gets_no_white_balance():
    """A sunset: everything has the same strong cast, and a 60 percent cast is not a camera error."""
    sig = _scene((1.8, 1.0, 0.5))
    raw, conf, why = M.white_balance([M.frame_stat(sig)])
    assert conf == 0.0 and any("scene's own colour" in w for w in why)
    assert C.power_wb(C.bounded_wb(raw), conf) == (1.0, 1.0, 1.0)


def test_no_neutral_pixels_means_no_white_balance():
    lin = np.zeros((96, 128, 3)) + (0.05, 0.35, 0.04)       # a green meadow, nothing grey in it
    lin = lin * (1 + 0.15 * np.sin(np.linspace(0, 40, 128))[None, :, None])
    st = M.frame_stat(W.encode(lin).astype(np.float32))
    _, conf, why = M.white_balance([st])
    assert conf < 0.2, why


def test_frames_that_disagree_weaken_the_estimate():
    a = M.frame_stat(_scene((1.10, 1.0, 0.92)))
    b = M.frame_stat(_scene((0.92, 1.0, 1.10)))
    _, conf_same, _ = M.white_balance([a, a])
    _, conf_diff, why = M.white_balance([a, b])
    assert conf_diff < conf_same and any("frames disagree" in w for w in why)


def test_exposure_brings_a_known_dark_frame_to_the_target():
    look = color.DEFAULT_LOOK
    sig = _scene(level=0.35)                                   # about 1.5 stops under
    st = M.frame_stat(sig)
    samples = [sig[::3, ::3].reshape(-1, 3)]
    ev, why, info = M.exposure([st], samples, (1.0, 1.0, 1.0), look)
    raw = np.log2(M.TARGET / st.median)
    assert 0.3 < ev <= C.EV_MAX + 1e-9 and abs(ev - np.clip(M.EV_PULL * raw, -C.EV_MAX, C.EV_MAX)) < 0.06
    # the median moves toward the target, not past it
    after = float(np.median(W.decode(sig.astype(np.float64)) @ C.LUMA_2020 * 2.0 ** ev))
    assert abs(np.log2(after / M.TARGET)) < abs(np.log2(st.median / M.TARGET))


def test_exposure_is_bounded_and_ignores_very_dark_shots():
    look = color.DEFAULT_LOOK
    sig = _scene(level=0.02)
    st = M.frame_stat(sig)
    ev, why, _ = M.exposure([st], [sig[::3, ::3].reshape(-1, 3)], (1.0, 1.0, 1.0), look)
    assert ev == 0.0 and why, "a night scene or a dip is not brightened"
    sig = _scene(level=0.12)
    ev, _, _ = M.exposure([M.frame_stat(sig)], [sig[::3, ::3].reshape(-1, 3)], (1.0, 1.0, 1.0), look)
    assert abs(ev) <= C.EV_MAX + 1e-9


def test_brightening_never_pushes_more_pixels_into_clipping():
    look = color.DEFAULT_LOOK
    # a dark-median frame with a small bright patch: brightening to the target would blow the patch out
    lin = np.full((96, 128, 3), 0.025)
    lin[:30, :70] = 0.9
    sig = W.encode(lin).astype(np.float32)
    samples = [sig[::3, ::3].reshape(-1, 3)]
    ev, why, info = M.exposure([M.frame_stat(sig)], samples, (1.0, 1.0, 1.0), look)
    clip0, _ = M._worst_shares(samples, None, look)
    clip1, _ = M._worst_shares(samples, C.Correction((2.0 ** ev,) * 3), look)
    assert clip1 <= max(clip0, M.CLIP_OK) + 0.003


def test_frames_of_one_shot_that_differ_a_lot_halve_the_exposure_change():
    look = color.DEFAULT_LOOK
    a, b = _scene(level=0.2), _scene(level=1.0)
    stats = [M.frame_stat(a), M.frame_stat(b)]
    ev1, _, _ = M.exposure(stats[:1], [a[::3, ::3].reshape(-1, 3)], (1, 1, 1), look)
    ev2, why, _ = M.exposure(stats, [a[::3, ::3].reshape(-1, 3), b[::3, ::3].reshape(-1, 3)], (1, 1, 1), look)
    assert any("halved" in w for w in why) or abs(ev2) < abs(ev1)


def test_analyse_records_reasons_and_is_deterministic():
    frames = [_scene((1.10, 1.0, 0.92), level=0.5, seed=s) for s in (1, 2, 3)]
    a = M.analyse(frames, color.DEFAULT_LOOK, faces=False)
    b = M.analyse(frames, color.DEFAULT_LOOK, faces=False)
    assert a == b
    auto = C.Auto.from_json(a["auto"])
    assert auto.confidence > 0.5 and auto.wb[0] < 1.0 < auto.wb[2] and auto.ev > 0
    assert a["clip_after"] <= 0.02 and json.dumps(a)


def test_skin_backs_the_white_balance_off_when_the_face_would_leave_the_skin_line(monkeypatch):
    sig = _scene((1.10, 1.0, 0.92))
    hues = iter([123.0])

    def fake_hue(rgb8, faces):
        # the corrected frames (the second call on) read a face 40 degrees off the line unless the correction is gone
        try:
            return next(hues)
        except StopIteration:
            return 163.0 if np.abs(rgb8.astype(float) - M.graded(sig, None, color.DEFAULT_LOOK) * 255).mean() > 0.5 else 123.0

    monkeypatch.setattr(M, "detect_faces", lambda rgb8: [object()])
    monkeypatch.setattr(M, "_face_hue", fake_hue)
    wb = C.bounded_wb(M.white_balance([M.frame_stat(sig)])[0])
    k, why, info = M.skin_backoff(sig, wb, 0.0, color.DEFAULT_LOOK)
    assert k == 0.0 and why, "no share of the white balance is allowed when every step moves the face away"


# ------------------------------------------------------------------ video and stills agree

def _ff(*args):
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", *args], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("corr", [C.Correction((1.12, 1.0, 0.9)), C.Correction((1.3, 1.3, 1.3)),
                                  C.Correction((1.0, 1.0, 1.0), 1.25), C.Correction((0.85, 1.05, 1.1), 0.8),
                                  C.Correction((1.2, 1.2, 1.2), 1.0, W.Tone("highlight", (C.HL_KNEE, 0.5, 0.5)))])
def test_stills_and_video_get_the_same_colour_for_the_same_input(tmp_path, corr):
    h = np.linspace(0, 1, 48)
    rows = []
    for v in (0.3, 0.55, 0.8):
        for s in (0.25, 0.6):
            r = v * (1 - s + s * np.clip(np.abs(h * 6 - 3) - 1, 0, 1))
            g = v * (1 - s + s * np.clip(2 - np.abs(h * 6 - 2), 0, 1))
            b = v * (1 - s + s * np.clip(2 - np.abs(h * 6 - 4), 0, 1))
            rows.append(np.stack([r, g, b], -1))
    patch = (np.clip(np.stack(rows), 0, 1) * 255).round().astype(np.uint8)
    src_png = tmp_path / "src.png"
    Image.fromarray(np.kron(patch, np.ones((8, 1, 1), dtype=np.uint8))).save(src_png)
    img = Image.open(src_png).convert("RGB")
    still = np.asarray(color.grade_image(img, max_side=None, correction=corr), dtype=np.float32)
    to_yuv, graded, back = tmp_path / "s.mkv", tmp_path / "g.mkv", tmp_path / "b.png"
    _ff("-i", str(src_png), "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv444p10le,"
        "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv", "-frames:v", "1", "-c:v", "ffv1", str(to_yuv))
    _ff("-i", str(to_yuv), "-vf", color.video_grade_filter(False, None, pix_fmt="yuv444p10le", correction=corr), "-frames:v", "1", "-c:v", "ffv1", str(graded))
    _ff("-i", str(graded), "-vf", "scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=accurate_rnd+full_chroma_int,format=rgb24",
        "-frames:v", "1", str(back))
    video = np.asarray(Image.open(back).convert("RGB"), dtype=np.float32)
    diff = np.abs(video - still)
    assert diff.mean() < 1.0 and diff.max() < 5.0, f"video and still differ by {diff.mean():.2f} mean, {diff.max():.1f} max (of 255)"
    plain = np.asarray(color.grade_image(img, max_side=None), dtype=np.float32)
    assert np.abs(still - plain).mean() > 2.0, "the correction visibly changes the picture, so the comparison is not vacuous"


def test_no_correction_leaves_the_filter_and_the_still_as_they_were():
    assert color.video_grade_filter(True, (320, 180), correction=None) == color.video_grade_filter(True, (320, 180))
    assert "lut1d" not in color.video_grade_filter(False, None, correction=C.Correction())
    img = Image.new("RGB", (64, 48), (120, 160, 90))
    assert np.array_equal(np.asarray(color.grade_image(img, max_side=None)), np.asarray(color.grade_image(img, max_side=None, correction=C.Correction())))


def test_the_filter_orders_input_table_shaper_lattice_and_saturation():
    f = color.video_grade_filter(False, None, correction=C.Correction((1.1, 1.0, 0.9), 1.2))
    assert f.count("lut3d") == 2 and f.count("lut1d") == 1
    first, second = f.index("lut3d"), f.rindex("lut3d")
    assert f.index("format=gbrpf32le") < first < f.index("lut1d") < second < f.index("colorchannelmixer")
    assert "in_sdr_bt709" in f[first:f.index("lut1d")] and "grade_sdr709" in f[second:f.index("colorchannelmixer")]
    assert "in_hlg_bt2020" in color.video_grade_filter(True, None, correction=C.Correction((1.1, 1.0, 0.9)))


# ------------------------------------------------------------------ cache keys

def make_manifest(correction=None, moods=None):
    chapters = [{"id": cid, "name": cid, "center": {"lat": 0, "lon": 0}, "match": {"date": {"days": ["2026-01-01"]}},
                 **({"mood": (moods or {})[cid]} if cid in (moods or {}) else {})} for cid in ("c1", "c2")]
    return ProjectManifest.model_validate({"title": "t", "chapters": chapters, **({"correction": correction} if correction is not None else {})})


def photo(src, cid):
    return TimelineClip(clip_id=cid, asset_id=cid, source_path=str(src), media_type=MediaType.PHOTO, duration_sec=2.0,
                        motion_effect=MotionEffect.KEN_BURNS_ZOOM_IN)


def storyboard(src):
    return NarrativeStoryboard(title="t", theme="t", user_prompt="t", chapters=[
        Chapter(chapter_id="c1", title="a", location_name="a", clips=[photo(src, "k1"), photo(src, "k2")]),
        Chapter(chapter_id="c2", title="b", location_name="b", clips=[photo(src, "k3")])])


AUTOS = {"k1": C.Auto(C.bounded_wb((1.1, 1.0, 0.9)), 0.3, 1.0), "k2": C.Auto(), "k3": C.Auto(C.bounded_wb((0.95, 1.0, 1.05)), -0.2, 1.0)}


@pytest.fixture
def stub_measure(monkeypatch):
    monkeypatch.setattr(M, "measure_clip", lambda clip, look, cache_dir, probe, load_still, measure=True: AUTOS[clip.clip_id])


def keys(tmp_path, manifest, sb, grades=None):
    from src.render.assembler import VideoAssembler
    a = VideoAssembler(tmp_path / "c", tmp_path / "o", manifest=manifest)
    a.bind_moods(sb)
    if grades is not None:
        a.manual_grades = lambda: grades          # type: ignore[method-assign]
    a.bind_corrections(sb)
    return {c.clip_id: a.clip_key(c) for ch in sb.chapters for c in ch.clips}, a


def test_keys_with_correction_off_equal_the_keys_without_the_feature(tmp_path, stub_measure):
    src = tmp_path / "a.jpg"
    src.write_bytes(b"1" * 100)
    sb = storyboard(src)
    from src.render.assembler import VideoAssembler
    bare = VideoAssembler(tmp_path / "c", tmp_path / "o")
    base = {c.clip_id: bare.clip_key(c) for ch in sb.chapters for c in ch.clips}
    off, _ = keys(tmp_path, make_manifest({"enabled": False}), sb)
    zero, _ = keys(tmp_path, make_manifest({"enabled": True, "strength": 0.0}), sb)
    assert off == base == zero


def test_a_shot_key_changes_only_when_its_correction_changes(tmp_path, stub_measure):
    src = tmp_path / "a.jpg"
    src.write_bytes(b"1" * 100)
    sb = storyboard(src)
    base, _ = keys(tmp_path, make_manifest({"enabled": False}), sb)
    on, a = keys(tmp_path, make_manifest({"enabled": True}), sb)
    assert on["k1"] != base["k1"] and on["k3"] != base["k3"]
    assert on["k2"] == base["k2"], "a shot whose automatic correction is the identity keeps today's key"
    assert on == keys(tmp_path, make_manifest({"enabled": True}), sb)[0], "keys are stable"
    weaker, _ = keys(tmp_path, make_manifest({"enabled": True, "strength": 0.5}), sb)
    assert weaker["k1"] != on["k1"] and weaker["k2"] == on["k2"]
    # a manual grade on one shot moves that shot's key and nobody else's
    graded, _ = keys(tmp_path, make_manifest({"enabled": True}), sb, grades={"k2": C.Grade(exposure_ev=0.4)})
    assert graded["k2"] != on["k2"] and graded["k1"] == on["k1"] and graded["k3"] == on["k3"]
    # manual grade with automatic correction off
    only, _ = keys(tmp_path, make_manifest({"enabled": False}), sb, grades={"k1": C.Grade(temperature=0.3)})
    assert only["k1"] != base["k1"] and only["k2"] == base["k2"] and only["k3"] == base["k3"]


def test_a_mood_changes_the_white_balance_share_and_so_the_key(tmp_path, stub_measure):
    src = tmp_path / "a.jpg"
    src.write_bytes(b"1" * 100)
    sb = storyboard(src)
    plain, _ = keys(tmp_path, make_manifest({"enabled": True}), sb)
    mooded, a = keys(tmp_path, make_manifest({"enabled": True}, moods={"c1": {"name": "golden"}}), sb)
    assert mooded["k1"] != plain["k1"] and mooded["k3"] == plain["k3"]
    full = C.resolve(AUTOS["k1"], C.CorrectionSpec(), None, mood=False)
    assert a._clip_corrections["k1"].gain[0] / a._clip_corrections["k1"].gain[2] < full.gain[0] / full.gain[2]


def test_fingerprint_follows_the_values_not_float_noise():
    a = C.Correction((1.1, 1.0, 0.9))
    assert C.fingerprint(a) == C.fingerprint(C.Correction((1.1 + 1e-8, 1.0, 0.9 - 1e-8)))
    assert C.fingerprint(a) != C.fingerprint(C.Correction((1.1, 1.0, 0.89)))
    assert C.fingerprint(a) != C.fingerprint(C.Correction((1.1, 1.0, 0.9), 1.1))


def test_a_manifest_without_correction_dumps_and_hashes_as_before():
    m = make_manifest()
    assert "correction" not in m.model_dump(mode="json") and "correction" not in m.dump_yaml()
    from src.render.checkpoint import project_inputs
    plain = project_inputs(m)
    assert "correction" not in plain
    on = project_inputs(make_manifest({"enabled": True, "strength": 0.5}))
    assert on["manifest"] == plain["manifest"], "the correction setting does not re-run the plan"
    assert on["correction"] != project_inputs(make_manifest({"enabled": True, "strength": 1.0}))["correction"]


# ------------------------------------------------------------------ the cache of measurements

def test_a_measurement_is_cached_per_source_range_and_look(tmp_path, monkeypatch):
    src = tmp_path / "a.jpg"
    Image.new("RGB", (160, 120), (120, 128, 110)).save(src)
    calls = []
    real = M.analyse
    monkeypatch.setattr(M, "analyse", lambda *a, **k: calls.append(1) or real(*a, **k))
    clip = photo(src, "k1")
    load = lambda p: Image.open(p)  # noqa: E731
    cache = tmp_path / "cache"
    a1 = M.measure_clip(clip, "atlantic", cache, None, load)
    a2 = M.measure_clip(clip, "atlantic", cache, None, load)
    assert len(calls) == 1 and a1 == a2
    files = list((cache / "correction").glob("*.json"))
    assert len(files) == 1 and json.loads(files[0].read_text())["source"] == "a.jpg"
    assert M.measure_clip(clip, "atlantic", cache, None, load, measure=False) == a1
    other = tmp_path / "b.jpg"
    Image.new("RGB", (160, 120), (90, 128, 110)).save(other)
    assert M.measure_clip(photo(other, "k9"), "atlantic", cache, None, load, measure=False) is None, "nothing is measured when asked not to"
    k = lambda **kw: M.record_key(src, "video", kw.get("t", 0.0), kw.get("d", 3.0), kw.get("s", 1.0), "atlantic")  # noqa: E731
    assert k() == k() and k() != k(t=1.0) and k() != k(d=4.0) and k() != k(s=0.5)


def test_a_failed_measurement_leaves_the_shot_uncorrected(tmp_path, monkeypatch):
    src = tmp_path / "a.jpg"
    src.write_bytes(b"1" * 100)
    monkeypatch.setattr(M, "measure_clip", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("unreadable")))
    out, missing = M.corrections_for([photo(src, "k1")], C.CorrectionSpec(), {}, set(), "atlantic", tmp_path, None, None)
    assert out == {} and missing == set()


# ------------------------------------------------------------------ decisions: the manual grade field

def test_decisions_carry_a_grade_validate_it_and_do_not_replan(tmp_path):
    from src.editorial import decisions as D
    from src.editorial.overrides import load_overrides

    doc = D.empty_doc("p")
    doc["assets"]["IMG_1.MOV"] = {"grade": {"exposure_ev": 0.4, "temperature": -0.2}, "ts": {"grade": "2026-10-07T10:00:00+00:00"}}
    D.validate_doc(doc)
    for bad in ({"exposure_ev": 9}, {"hue": 1}, "warm"):
        d2 = D.empty_doc("p")
        d2["assets"]["IMG_1.MOV"] = {"grade": bad}
        with pytest.raises(D.DecisionsError):
            D.validate_doc(d2)
    (tmp_path / "review").mkdir()
    (tmp_path / "review" / "decisions.json").write_text(json.dumps(doc))
    ov = load_overrides(tmp_path)
    g = ov.grades()
    assert set(g) == {"IMG_1.MOV"} and g["IMG_1.MOV"]["exposure_ev"] == 0.4 and g["IMG_1.MOV"]["auto"] is True
    assert ov.is_empty(), "a grade alone is not a planning decision"
    empty_fp = load_overrides(tmp_path / "nowhere").fingerprint()
    assert ov.fingerprint() == empty_fp, "and does not change what the plan stage hashes"
    state, changes = D.merge(D.empty_state(), doc)
    assert any(c.field == "grade" for c in changes)


def test_assembler_reads_the_grade_from_the_project_decisions(tmp_path, stub_measure):
    from src.editorial import decisions as D
    src = tmp_path / "a.jpg"
    src.write_bytes(b"1" * 100)
    proj = tmp_path / "proj"
    (proj / "review").mkdir(parents=True)
    doc = D.empty_doc("p")
    doc["assets"]["k2"] = {"grade": {"exposure_ev": 0.5}}
    (proj / "review" / "decisions.json").write_text(json.dumps(doc))
    m = make_manifest({"enabled": False})
    m.root = proj
    sb = storyboard(src)
    ks, a = keys(tmp_path, m, sb)
    assert set(a._clip_corrections) == {"k2"} and abs(a._clip_corrections["k2"].ev - 0.5) < 0.03
    from src.render.checkpoint import project_inputs
    assert "correction" in project_inputs(m), "the picture stage fingerprints the grades"


# ------------------------------------------------------------------ with the graded mezzanines (P6)

def test_a_correction_is_graded_into_its_own_mezzanine_family():
    from src.render import assembler as A
    plain = A._mezz_grade_signature(True, (1920, 1080), color.DEFAULT_LOOK)
    c1 = C.Correction((1.1, 1.0, 0.9))
    sig1 = A._mezz_grade_signature(True, (1920, 1080), color.DEFAULT_LOOK, None, c1)
    assert plain != sig1 and "lut1d" in sig1 and "lut1d" not in plain
    assert sig1 == A._mezz_grade_signature(True, (1920, 1080), color.DEFAULT_LOOK, None, C.Correction((1.1, 1.0, 0.9)))
    assert sig1 != A._mezz_grade_signature(True, (1920, 1080), color.DEFAULT_LOOK, None, C.Correction((1.1, 1.0, 0.8)))
    assert str(C.shaper_dir()) not in sig1, "the shaper folder is not part of the signature"
    # a saturation-only grade needs no shaper but is still a different family
    assert A._mezz_grade_signature(False, (320, 180), color.DEFAULT_LOOK, None, C.Correction((1, 1, 1), 1.2)) != A._mezz_grade_signature(False, (320, 180), color.DEFAULT_LOOK)


def _make_video(path, hlg):
    tags = "setparams=color_trc=arib-std-b67:colorspace=bt2020nc:color_primaries=bt2020," if hlg else ""
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=30", "-t", "3",
                    "-vf", tags + "format=yuv420p", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)


@pytest.mark.parametrize("hlg", [False, True])
def test_a_corrected_shot_through_the_mezzanine_matches_the_direct_path(tmp_path, monkeypatch, hlg):
    from src.render import intermediate as I, mezzanine
    from src.render.assembler import VideoAssembler
    monkeypatch.setenv("MOVIE_MAKER_INTERMEDIATE", "prores_ks")
    monkeypatch.delenv(mezzanine.ENV, raising=False)
    I.select.cache_clear()
    try:
        src = tmp_path / "s.mp4"
        _make_video(src, hlg)
        clip = TimelineClip(clip_id="clip_s", asset_id="s", source_path=str(src), media_type=MediaType.VIDEO, duration_sec=1.0, source_in_sec=0.5)
        corr = C.Correction((1.12, 1.0, 1.17), 1.15)
        a = VideoAssembler(tmp_path / "cache", tmp_path / "out", width=320, height=180, jobs=2)
        a._clip_corrections = {"clip_s": corr}
        plain = VideoAssembler(tmp_path / "cache2", tmp_path / "out", width=320, height=180, jobs=2)
        d, m, p = tmp_path / "direct.mov", tmp_path / "mezz.mov", tmp_path / "plain.mov"
        a._render_video_direct(clip, d)
        a._render_video(clip, m)
        plain._render_video_direct(clip, p)
        assert mezzanine.list_files(a.mezz_dir), "the shot fell back to the direct path"

        def ssim(x, y):
            out = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(x), "-i", str(y), "-lavfi", "ssim", "-f", "null", "-"], capture_output=True, text=True).stderr
            return float(out.split("SSIM Y:")[-1].split()[0])
        assert ssim(d, m) >= 0.99
        out = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(p), "-i", str(m), "-lavfi", "psnr", "-f", "null", "-"], capture_output=True, text=True).stderr
        assert float(out.split("average:")[-1].split()[0]) < 35.0, "the correction visibly changes the picture, so the match above is not vacuous"
    finally:
        I.select.cache_clear()


def test_cleanup_keeps_a_shot_whose_correction_was_never_measured(tmp_path, monkeypatch):
    """`movie-maker clean` reads corrections from the cache only: with none measured a shot's key is unknown, so it is left
    unresolved (its cached files stay), and once measured the key it computes is the assembler's."""
    from types import SimpleNamespace
    from src.core import cleanup as CL, config
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    src = tmp_path / "a.jpg"
    Image.new("RGB", (160, 120), (150, 120, 100)).save(src)
    proj = tmp_path / "projects" / "demo"
    proj.mkdir(parents=True)
    (proj / "story.yaml").write_text("title: Demo\nproject_id: demo\noutputs: [sdr709]\nchapters: []\n")
    sb = NarrativeStoryboard(title="t", theme="t", user_prompt="t", chapters=[Chapter(chapter_id="c1", title="a", location_name="a", clips=[photo(src, "k1")])])
    sbp = tmp_path / "demo_v1.storyboard.json"
    sbp.write_text(sb.model_dump_json())
    refs = CL.References()
    CL._add_storyboard_refs(refs, sbp, proj, SimpleNamespace)
    assert "k1" in refs.clip_ids_unresolved and not refs.clip_files
    M.measure_clip(photo(src, "k1"), "atlantic", tmp_path / "cache", None, lambda p: Image.open(p))
    refs = CL.References()
    CL._add_storyboard_refs(refs, sbp, proj, SimpleNamespace)
    assert "k1" not in refs.clip_ids_unresolved and len(refs.clip_files) == 1


def test_quantising_keeps_exact_steps_in_both_directions_and_never_goes_past_the_value():
    for ev in (-0.7, -0.3, -0.2, 0.2, 0.7, 0.0):
        assert M.quantise((1.0, 1.0, 1.0), ev)[1] == pytest.approx(ev), "an exact step stays"
    assert M.quantise((1.0, 1.0, 1.0), -0.46)[1] == pytest.approx(-0.4) and M.quantise((1.0, 1.0, 1.0), 0.46)[1] == pytest.approx(0.4)
    assert str(M.quantise((1.0, 1.0, 1.0), -0.04)[1]) == "0.0", "no negative zero"


def test_the_shaper_fingerprint_follows_the_working_space_it_is_built_from(monkeypatch):
    base = C.fingerprint(C.Correction((1.1, 1.0, 0.9)))
    real = W.hlg_inverse_oetf

    def shifted(e):
        return real(e) * 1.0
    monkeypatch.setattr(W, "hlg_inverse_oetf", shifted)
    W.fingerprint.cache_clear()
    try:
        assert C.fingerprint(C.Correction((1.1, 1.0, 0.9))) != base
    finally:
        monkeypatch.undo()
        W.fingerprint.cache_clear()
    assert C.fingerprint(C.Correction((1.1, 1.0, 0.9))) == base


def test_a_grade_or_a_correction_edit_does_not_change_what_the_plan_stage_hashes(tmp_path):
    """The raw file hashes of story.yaml and decisions.json feed the plan stage, so edits that only change the picture are
    left out of them; a project without such edits keeps its plain content hashes."""
    from src.render.checkpoint import project_inputs
    proj = tmp_path / "p"
    (proj / "review").mkdir(parents=True)
    base_yaml = "title: T\nproject_id: p\nchapters: []\n"
    (proj / "story.yaml").write_text(base_yaml)
    m = ProjectManifest.load(proj)
    plain = project_inputs(m)
    assert "correction" not in plain
    (proj / "story.yaml").write_text(base_yaml + "correction: {enabled: true, strength: 0.5}\n")
    with_corr = project_inputs(ProjectManifest.load(proj))
    assert with_corr["story.yaml"] == plain["story.yaml"], "the correction section is not part of the plan's inputs"
    (proj / "story.yaml").write_text(base_yaml + "correction: {enabled: true, strength: 0.9}\n")
    other = project_inputs(ProjectManifest.load(proj))
    assert other["story.yaml"] == with_corr["story.yaml"] and other["manifest"] == plain["manifest"]
    assert other["correction"] != with_corr["correction"], "but it is part of the picture's"
    # decisions.json: a grade comes and goes without moving the plan's hash
    from src.editorial import decisions as D
    doc = D.empty_doc("p")
    doc["assets"]["a.MOV"] = {"stars": 4}
    (proj / "review" / "decisions.json").write_text(json.dumps(doc))
    before = project_inputs(ProjectManifest.load(proj))
    doc["assets"]["a.MOV"]["grade"] = {"exposure_ev": 0.3}
    doc["assets"]["a.MOV"]["ts"] = {"grade": "2026-10-07T10:00:00+00:00"}
    (proj / "review" / "decisions.json").write_text(json.dumps(doc))
    after = project_inputs(ProjectManifest.load(proj))
    plan_inputs = lambda d: {k: v for k, v in d.items() if k != "correction"}   # noqa: E731
    assert plan_inputs(after) == plan_inputs(before), "every input of the plan stage is the same with and without the grade"
    assert after["correction"] != before["correction"], "the picture stage sees the grade"


def test_an_asset_record_with_only_a_grade_is_not_a_planning_decision_but_an_empty_record_still_is():
    from src.editorial.overrides import Overrides
    only_grade = Overrides({"assets": {"a": {"grade": {"exposure_ev": 0.1}, "ts": {}, "by": {}}}, "order": None, "comments": {}, "edits": {}})
    assert only_grade.is_empty()
    bare = Overrides({"assets": {"a": {"ts": {}, "by": {}}}, "order": None, "comments": {}, "edits": {}})
    assert not bare.is_empty(), "as before this change"


def test_a_face_that_cannot_be_measured_after_the_correction_is_no_evidence(monkeypatch):
    sig = _scene((1.10, 1.0, 0.92))
    monkeypatch.setattr(M, "detect_faces", lambda rgb8: [object()])
    calls = []
    def fake_hue(rgb8, faces):
        calls.append(1)
        return 123.0 if len(calls) == 1 else None
    monkeypatch.setattr(M, "_face_hue", fake_hue)
    wb = C.bounded_wb(M.white_balance([M.frame_stat(sig)])[0])
    k, why, _ = M.skin_backoff(sig, wb, 0.0, color.DEFAULT_LOOK)
    assert k == 1.0 and not why


def test_the_guard_holds_again_after_the_snap(monkeypatch):
    """analyse() re-checks the clip guard on the quantised values, so the recorded clipped share stays within it."""
    frames = [_scene(level=0.2, seed=s) for s in (1, 2, 3)]
    rec = M.analyse(frames, color.DEFAULT_LOOK, faces=False)
    samples = [f[::3, ::3].reshape(-1, 3) for f in frames]
    clip0, _ = M._worst_shares(samples, None, color.DEFAULT_LOOK)
    assert rec["clip_after"] <= max(clip0, M.CLIP_OK) + 0.003


def test_the_quantised_correction_is_stable_and_never_crosses_the_clip_guard():
    wb, ev = M.quantise((1.0634, 1.0, 0.9381), 0.46)
    assert ev == 0.4 and wb == M.quantise(wb, ev)[0]
    assert M.quantise((1.003, 1.0, 0.997), -0.07) == (M.quantise((1.0, 1.0, 1.0), 0.0)[0], 0.0)
    assert abs(float(np.dot(C.LUMA_2020, M.quantise((1.1, 1.0, 0.9), 0.0)[0])) - 1.0) < 1e-9


def test_a_bright_neutral_sky_is_still_found_when_the_rest_of_the_scene_is_green():
    """The neutral candidates are chosen on a display proxy at the capture exposure: a misty lake (green hills, a pale grey sky at
    0.75 of white) must be white balanced from the sky, not from the greens (the render gain once pushed the sky out of the usable
    code range and the greens won, turning the sky pink)."""
    rng = np.random.default_rng(3)
    lin = np.zeros((96, 128, 3))
    lin[:30] = (0.74, 0.76, 0.76)                         # sky: neutral, a slightly warm cast to be found
    lin[30:] = (0.06, 0.16, 0.07)                         # hills: green
    lin[:30] *= (1.03, 1.0, 0.99)
    lin = lin * (1.0 + 0.01 * rng.standard_normal(lin.shape))
    st = M.frame_stat(W.encode(lin).astype(np.float32))
    assert st.chroma < 4.0, f"the candidates are the sky ({st.chroma:.1f} chroma)"
    raw, conf, _ = M.white_balance([st])
    # the gains that would make the sky grey: against green, red 0.76/0.74/1.03 about 1.0 and blue 1/0.99 about 1.01 (not the greens' 2.7 and 2.3)
    assert abs(raw[0] - 0.997) < 0.02 and abs(raw[2] - 1.01) < 0.02 and conf > 0.8


def test_the_dark_floor_is_per_source_type_as_before_c9():
    """A median between the HLG floor (0.0076 working, 0.010 of HLG scene light) and the photo and SDR floor (0.015) is a night
    scene for a photo or SDR clip and a dim but real scene for HLG video."""
    assert M.DARK_FLOOR["sdr"] == 0.015 and M.DARK_FLOOR["hlg"] == pytest.approx(0.010 ** 1.2 * W.HLG_TO_WORKING, abs=3e-4)
    sig = _scene(level=0.04)                                            # grey ramp median about 0.011 working
    st = M.frame_stat(sig)
    assert M.DARK_FLOOR["hlg"] < st.median < M.DARK_FLOOR["sdr"], st.median
    samples = [sig[::3, ::3].reshape(-1, 3)]
    ev_sdr, why, _ = M.exposure([st], samples, (1.0, 1.0, 1.0), color.DEFAULT_LOOK, hlg=False)
    ev_hlg, _, _ = M.exposure([st], samples, (1.0, 1.0, 1.0), color.DEFAULT_LOOK, hlg=True)
    assert ev_sdr == 0.0 and why, "a photo this dark is a night scene"
    assert ev_hlg > 0.0, "an HLG shot this dim is brightened"
    # the flag reaches the record: the same frames are two different measurements
    assert M.analyse([sig], color.DEFAULT_LOOK, faces=False, hlg=True)["auto"]["ev"] > M.analyse([sig], color.DEFAULT_LOOK, faces=False)["auto"]["ev"]


def _warm_photo(cast, seed=0):
    """The reviewer's scene: a grey ramp and two coloured patches in Rec.709 linear light (a real photo's light), a 709 cast on all of
    it, an sRGB-coded 8-bit image, read through the still reader."""
    rng = np.random.default_rng(seed)
    h, w = 240, 320
    lin = np.zeros((h, w, 3))
    lin[:, : w // 2] = np.linspace(0.05, 0.6, w // 2)[None, :, None]
    lin[: h // 2, w // 2:] = (0.10, 0.25, 0.55)
    lin[h // 2:, w // 2:] = (0.15, 0.30, 0.08)
    lin = lin * np.array(cast) * (1 + 0.01 * rng.standard_normal(lin.shape))
    return Image.fromarray(np.clip(np.rint(W.srgb_oetf(lin) * 255), 0, 255).astype(np.uint8))


# What the pre-C9 pipeline (commit 93d005d, gains in Rec.709 linear light) measured for these scenes (confidence of the white balance,
# and the red and blue gains it applied against green). A warm cast (sunset, golden hour, a lamp) is the scene's own light and must be
# damped the same way now that gains are solved in BT.2020.
PRE_C9_WARM = {(1.10, 1.0, 0.93): (1.00, 0.910, 1.080), (1.20, 1.0, 0.88): (0.79, 0.900, 1.110),
               (1.30, 1.0, 0.82): (0.17, 0.980, 1.020), (1.45, 1.0, 0.75): (0.00, 1.000, 1.000)}


@pytest.mark.parametrize("cast", list(PRE_C9_WARM))
def test_a_warm_photo_is_damped_as_it_was_before_the_working_space(cast):
    conf0, r0, b0 = PRE_C9_WARM[cast]
    img = _warm_photo(cast)
    rec = M.analyse([color.still_encoded(img, 512)], color.DEFAULT_LOOK, faces=False)
    auto = rec["auto"]
    assert abs(auto["confidence"] - conf0) < 0.08, f"confidence {auto['confidence']:.2f}, it was {conf0:.2f}"
    # the gain read in Rec.709 terms (what a photo's gain was before C9): against green, as it was
    r, _, b = M.to_gate_gain(auto["wb"], False)
    assert abs(r - r0) < 0.03 and abs(b - b0) < 0.03, f"709 gains {r:.3f} {b:.3f}, they were {r0:.3f} {b0:.3f}"


def test_the_gates_are_read_in_709_terms_for_photos_and_sdr_and_in_2020_terms_for_hlg():
    """The same neutral colour reads a 1.8 times larger red cast in Rec.709 than in BT.2020 terms, which is the factor the gates
    kept for photos; HLG, calibrated on 2020 gains, keeps the 2020 reading."""
    n = tuple(np.array([1.3, 1.0, 0.82]) @ np.eye(3) * 0.2)                     # a warm neutral, as 2020 linear light
    n2020 = np.array(n)
    lr709 = np.log((W.M_2020_TO_709 @ n2020)[1] / (W.M_2020_TO_709 @ n2020)[0])
    lr2020 = np.log(n2020[1] / n2020[0])
    assert lr709 / lr2020 > 1.4
    stat = M.FrameStat(0.2, 0.9, n, 3.0, 0.02)
    raw_sdr, conf_sdr, _ = M.white_balance([stat], hlg=False)
    raw_hlg, conf_hlg, _ = M.white_balance([stat], hlg=True)
    assert conf_sdr < conf_hlg, "the same colour is a larger cast for a photo (709) than for HLG (2020)"
    assert abs(np.log(raw_sdr[0])) > abs(np.log(raw_hlg[0]))
    # and the conversion back gives the working-space gain that makes the same neutral
    for hlg in (False, True):
        g = M.from_gate_gain(M.to_gate_gain((0.95, 1.0, 1.06), hlg), hlg)
        assert np.allclose(g, C._norm_luma(np.array([0.95, 1.0, 1.06])), atol=1e-9)
        wb = M.from_gate_gain((0.93, 1.0, 1.05), hlg)
        assert np.allclose(M.to_gate_gain(wb, hlg), (0.93, 1.0, 1.05), atol=1e-9)


def test_saving_the_review_page_without_a_decision_does_not_change_what_the_plan_stage_hashes(tmp_path):
    """The page stamps saved_at (and the snapshot, run and author) on every save; a save that changes no decision, or only a grade, must
    not re-plan."""
    from src.editorial import decisions as D
    from src.render.checkpoint import project_inputs
    proj = tmp_path / "p"
    (proj / "review").mkdir(parents=True)
    (proj / "story.yaml").write_text("title: T\nproject_id: p\nchapters: []\n")

    def inputs(**stamps):
        doc = D.empty_doc("p")
        doc["assets"]["a.MOV"] = {"stars": 4, "ts": {"stars": "2026-10-07T10:00:00+00:00"}}
        doc.update(stamps)
        (proj / "review" / "decisions.json").write_text(json.dumps(doc))
        return project_inputs(ProjectManifest.load(proj))

    base = inputs(saved_at="2026-10-07T10:00:00+00:00", snapshot_id="s1", run_id="r1", author="owner")
    later = inputs(saved_at="2026-10-07T11:30:12+00:00", snapshot_id="s2", run_id="r2", author="elin")
    assert base == later, "two documents that differ only in their save stamps hash the same"
    doc = D.empty_doc("p")
    doc["assets"]["a.MOV"] = {"stars": 5, "ts": {"stars": "2026-10-07T10:00:00+00:00"}}
    (proj / "review" / "decisions.json").write_text(json.dumps(doc))
    assert project_inputs(ProjectManifest.load(proj))["decisions.json"] != base["decisions.json"], "a real decision still re-plans"


def test_a_snapped_gain_depends_only_on_the_snapped_step_not_on_measurement_noise():
    """The 1 percent snap exists so that shots of one source share a correction key and a mezzanine family. Converting the snapped
    709 gain with the measured neutral made the 2020 gain move with a 0.2 percent change of the neutral (20 signatures in 20 tries)."""
    rng = np.random.default_rng(7)
    for hlg in (False, True):
        sigs = set()
        for _ in range(20):
            noisy = np.array([0.91, 1.0, 1.08]) * (1.0 + 0.002 * rng.standard_normal(3))     # the measurement wobbles by 0.2 percent
            wb, ev = M.quantise(M.from_gate_gain(tuple(noisy), hlg), 0.3, hlg)
            sigs.add(C.Correction(tuple(g * 2.0 ** ev for g in wb)).signature())
        assert len(sigs) <= 2, f"hlg={hlg}: {len(sigs)} different corrections from one snapped gain"
    # and one snapped gain is exactly one gain, however it is reached
    a = M.quantise(M.from_gate_gain((0.91, 1.0, 1.08), False), 0.3, False)
    b = M.quantise(M.from_gate_gain((0.9104, 1.0, 1.0795), False), 0.3, False)
    assert a == b
    # the grey-based conversion neutralises a 10 percent warm neutral to within a step
    n709 = np.array([0.22, 0.20, 0.18])
    wb = np.array(M.from_gate_gain((n709[1] / n709[0], 1.0, n709[1] / n709[2]), False))
    after = W.M_2020_TO_709 @ (wb * (W.M_709_TO_2020 @ n709))
    assert abs(after[0] / after[1] - 1) < 0.01 and abs(after[2] / after[1] - 1) < 0.01
