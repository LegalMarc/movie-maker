"""Tests for the per-clip highlight curve (C6): the curve family in src/render/working.py, its choice in
src/render/correction_measure.py (``ToneChooser``), its place in the correction (``correction.resolve``, the manual
``highlights`` grade) and its keys."""
import json

import numpy as np
import pytest
from PIL import Image

from src.core.manifest import ProjectManifest
from src.qa import colour as Q
from src.qa.vision import Face
from src.render import color, correction as C, correction_measure as M, working as W

LOOK = color.DEFAULT_LOOK
KNEE = C.HL_KNEE


def curve(w, s, knee=KNEE, lift=0.0):
    """The curve on neutrals (grey triples), as a function of one light value."""
    w = np.asarray(w, dtype=np.float64)
    return W.highlight_curve(np.repeat(w[..., None], 3, axis=-1), (knee, s, lift))[..., 0]


# ------------------------------------------------------------------ the curve family

def test_the_curve_is_registered_and_the_identity_at_strength_zero():
    assert W.TONE_CURVES["highlight"] is W.highlight_curve
    w = np.geomspace(1e-4, 16.0, 400)
    assert np.array_equal(curve(w, 0.0), w)
    tone = W.Tone("highlight", (KNEE, 0.0, 0.0))
    g = np.linspace(0, 1, W.TONE_TABLE_SIZE)
    assert np.abs(W.tone_table(tone)[..., 0] - g[None, None, :]).max() < 1e-6, "strength 0 is the identity table (red follows the red axis)"
    rgb = np.random.default_rng(3).random((50, 3)) * 4
    assert np.array_equal(W.highlight_curve(rgb, (KNEE, 0.0, 0.0)), rgb)


@pytest.mark.parametrize("s,knee,lift", [(0.1, KNEE, 0.0), (0.3, KNEE, 0.0), (0.6, KNEE, 0.0), (1.0, 0.5, 0.0), (0.45, KNEE, 1.0),
                                         (0.0, KNEE, 1.0), (-0.1, KNEE, 0.0), (-0.1, 0.18, 0.5)])
def test_the_curve_is_strictly_monotone_over_the_whole_working_range(s, knee, lift):
    w = np.geomspace(1e-5, 20.0, 5000)       # past the encoding's 4, where a gained highlight can reach
    y = curve(w, s, knee, lift)
    assert (np.diff(y) > 0).all() and np.isfinite(y).all() and y[0] > 0
    assert curve(np.array([0.0]), s, knee, lift)[0] == 0.0, "black stays black"


def test_mid_tones_barely_move_and_the_knee_has_no_corner():
    for s in (0.3, 0.6):
        assert abs(curve(0.18, s, lift=1.0)[()] / 0.18 - 1.0) < 0.001, "mid grey is moved by under 0.1 percent, even with the full shadow lift"
        assert curve(0.25, s)[()] == 0.25, "everything under the knee is exactly untouched"
    h = 1e-5
    slope = (curve(KNEE + h, 0.6)[()] - KNEE) / h
    assert abs(slope - 1.0) < 1e-3, "slope 1 at the knee: no visible edge in a gradient"


def test_roll_off_orders_by_strength_and_keeps_highlights_apart():
    w = np.array([0.4, 0.6, 1.0, 1.5, 2.5, 4.0])
    prev = w
    for s in (0.1, 0.3, 0.6, 1.0):
        y = curve(w, s)
        assert (y < prev).all() and (y <= w).all(), "a stronger curve is lower at every highlight"
        assert (np.diff(y) > 0.005).all(), "and highlights stay distinguishable (a ratio in light stays a distance)"
        prev = y
    ceiling = KNEE * 2.0 ** (1.0 / 0.6)
    assert curve(np.array([20.0]), 0.6)[0] < ceiling, "everything settles under the ceiling 1 / strength stops over the knee"
    assert (curve(w, -0.1) > w).all(), "a small negative strength opens the highlights"


def test_shadow_lift_comes_up_in_the_deep_shadows_and_is_gone_by_mid_grey():
    y = curve(np.array([0.002, 0.01, 0.05, 0.18]), 0.0, lift=1.0)
    ratio = y / np.array([0.002, 0.01, 0.05, 0.18])
    assert ratio[0] > 1.9 and (np.diff(ratio) < 0).all() and ratio[3] < 1.001


def test_the_tone_table_is_monotone_on_the_neutral_axis_and_only_changes_the_highlights():
    corr = C.Correction((1.0, 1.0, 1.0), 1.0, W.Tone("highlight", (KNEE, 0.5, 0.0)))
    assert np.array_equal(C.shaper_table(corr), C.shaper_table(C.Correction())), "the shaper is the gain alone: the curve mixes channels, so it has its own table"
    t = W.tone_table(corr.tone)
    diag = np.stack([t[i, i, i] for i in range(len(t))])
    lin = W.decode(np.linspace(0, 1, len(t)))
    assert (np.diff(diag, axis=0) > 0).all()
    assert np.allclose(diag[lin <= KNEE, 1], np.linspace(0, 1, len(t))[lin <= KNEE], atol=1e-6)
    assert (diag[lin > 1.0, 1] < np.linspace(0, 1, len(t))[lin > 1.0]).all()


def test_the_blend_keeps_monotone_along_every_ray_of_colour_and_gives_neutrals_the_plain_roll_off():
    rng = np.random.default_rng(7)
    ts = np.geomspace(0.01, 20.0, 400)
    for s in (0.25, 0.6, 1.0, -0.1):
        for _ in range(30):
            c0 = rng.random(3) * rng.choice([0.2, 1.0, 3.0])
            ray = W.highlight_curve(ts[:, None] * c0[None, :], (KNEE, s, 0.0))
            assert (np.diff(ray, axis=0) > 0).all(), f"strength {s}, colour {c0}: some channel went down as the colour got brighter"
    for s in (0.3, 0.6):
        grey = np.repeat(np.geomspace(0.05, 4.0, 50)[:, None], 3, axis=1)
        out = W.highlight_curve(grey, (KNEE, s, 0.0))
        assert np.allclose(out[:, 0], out[:, 1]) and np.allclose(out[:, 1], out[:, 2])
        u = np.log2(np.maximum(grey[:, 0], KNEE) / KNEE)
        assert np.allclose(out[:, 0], np.where(grey[:, 0] > KNEE, KNEE * 2 ** (u / (1 + s * u)), grey[:, 0])), "a neutral gets exactly the roll-off"


def _hue_chroma(rgb_enc, tone, blend=None, monkeypatch=None):
    """(hue change in degrees, chroma change) of an encoded colour through the shaper, the tone table and the real lattice."""
    e = np.asarray(rgb_enc, dtype=np.float32)[None, None, :]
    g0, g1 = M.graded(e, None, LOOK), M.graded(e, C.Correction(tone=tone), LOOK)
    lab = lambda g: Q.rgb_to_lab(np.clip(g, 0, 1) * 255.0)[0, 0]   # noqa: E731
    a, b = lab(g0), lab(g1)
    dh = (np.degrees(np.arctan2(b[2], b[1])) - np.degrees(np.arctan2(a[2], a[1])) + 180.0) % 360.0 - 180.0
    return float(dh), float(np.hypot(b[1], b[2]) - np.hypot(a[1], a[2]))


SATURATED = {"sky blue": (0.25, 0.42, 0.60), "backlit green": (0.18, 0.60, 0.10), "skin highlight": (0.60, 0.42, 0.33), "teal": (0.10, 0.50, 0.45)}


def test_bright_saturated_colours_keep_most_of_their_hue_and_chroma(monkeypatch):
    """The brightest channel of each patch sits at working 0.6, over the knee (0.30), through the real shaper, tone table and lattice at the
    strongest automatic strength. Per channel alone turned the sky blue by about 12 degrees; the blend by under 4."""
    tone = W.Tone("highlight", (KNEE, C.HL_STRENGTH_MAX, 0.0))
    blended = {k: _hue_chroma(W.encode(np.array(v)), tone) for k, v in SATURATED.items()}
    for name, (dh, dc) in blended.items():
        assert abs(dh) <= 6.0 and abs(dc) <= 4.5, f"{name}: hue {dh:+.1f} degrees, chroma {dc:+.1f}"
    monkeypatch.setattr(W, "HIGHLIGHT_LUMA_BLEND", 0.0)
    W._TONE_TABLES.clear()
    try:
        per_channel = {k: _hue_chroma(W.encode(np.array(v)), tone) for k, v in SATURATED.items()}
    finally:
        monkeypatch.undo()
        W._TONE_TABLES.clear()
    assert abs(per_channel["sky blue"][0]) > 2.0 * abs(blended["sky blue"][0]) and abs(per_channel["skin highlight"][0]) > 2.0 * abs(blended["skin highlight"][0]), \
        "the luminance-ratio half is what keeps the hue"


def test_the_tone_table_follows_the_curve_to_under_a_code():
    tone = W.Tone("highlight", (KNEE, 0.6, 0.0))
    rng = np.random.default_rng(0)
    e = rng.random((20000, 3)).astype(np.float32)
    direct = W.encode(W.apply_tone(W.decode(e.astype(np.float64)), tone)).astype(np.float32).reshape(1, -1, 3)
    via_table = M.graded(e.reshape(1, -1, 3), C.Correction(tone=tone), LOOK) * 255
    via_curve = M.graded(direct, None, LOOK) * 255
    d = np.abs(via_table - via_curve)
    assert d.mean() < 0.1 and np.percentile(d, 99.9) < 1.0 and d.max() < 1.5, f"mean {d.mean():.3f}, p99.9 {np.percentile(d, 99.9):.2f}, max {d.max():.2f} codes"



# ------------------------------------------------------------------ synthetic clips

def _clip(sky=1.4, share=0.35, ground=0.14, seed=0, noise=0.01, size=(96, 128), frames=3, drift=0.0):
    """Frames in the encoded working space: a sky (the top ``share`` of the frame, a gradient from 70 percent to ``sky`` of its level) over a
    mid-tone ground ramp around ``ground``."""
    rng = np.random.default_rng(seed)
    h, w = size
    out = []
    for f in range(frames):
        lin = np.zeros((h, w, 3))
        top = int(h * share)
        lin[:top] = (np.linspace(0.7, 1.0, top)[:, None, None] * sky * (1.0 + drift * f)) * np.ones((1, w, 3))
        lin[top:] = (ground * np.linspace(0.6, 1.4, w))[None, :, None] * np.ones((h - top, 1, 3))
        lin = lin * (1.0 + noise * rng.standard_normal(lin.shape))
        out.append(W.encode(lin).astype(np.float32))
    return out


def _analyse(frames, **kw):
    rec = M.analyse(frames, LOOK, faces=kw.pop("faces", False), **kw)
    return rec, C.Auto.from_json(rec["auto"])


def _share_clipped(frames, corr):
    return max(M._shares(M.graded(f[::2, ::2], corr, LOOK))[0] for f in frames)


def test_a_clip_with_a_clipped_sky_gets_a_curve_that_brings_the_clipping_down():
    frames = _clip()
    before = _share_clipped(frames, None)
    rec, auto = _analyse(frames)
    assert auto.tone is not None and auto.tone[1] > 0.0 and auto.tone[0] >= KNEE
    corr = C.resolve(auto)
    assert not corr.tone.is_identity()
    assert before > 0.2 and _share_clipped(frames, corr) <= M.TONE_CLIP_OK, "a third of the frame clipped before, under 1 percent now"
    assert rec["highlights"]["clip_without_curve"] > 0.2 and rec["clip_after"] <= M.TONE_CLIP_OK
    assert any("highlights eased" in r for r in auto.reasons)
    assert M.light_of_code(LOOK, M.TONE_TARGET_CODE) > 0.5 and M.clip_light(LOOK) > M.target_light(LOOK)


def test_a_dull_clip_and_a_clip_with_a_few_highlights_get_no_curve():
    dull = _clip(sky=0.35, ground=0.10)
    rec, auto = _analyse(dull)
    assert auto.tone is None and not any("highlights" in r for r in auto.reasons)
    little = _clip(sky=1.4, share=0.01)              # a glint: one percent of the frame, under the at-risk share
    assert _analyse(little)[1].tone is None
    assert C.resolve(auto) is None or C.resolve(auto).tone.is_identity()


def test_the_strength_is_bounded_and_says_so():
    rec, auto = _analyse(_clip(sky=6.0, share=0.5, ground=0.12))
    assert auto.tone is not None and auto.tone[1] <= C.HL_STRENGTH_MAX + 1e-9
    assert rec["clip_after"] < rec["highlights"]["clip_without_curve"]


def test_the_parameters_sit_on_their_grids():
    for sky in (1.1, 1.4, 2.0):
        tone = _analyse(_clip(sky=sky))[1].tone
        assert tone is not None
        n = np.log2(tone[0] / 0.18) / C.HL_KNEE_STEP
        assert abs(n - round(n)) < 1e-4 and abs(tone[1] / C.HL_STRENGTH_STEP - round(tone[1] / C.HL_STRENGTH_STEP)) < 1e-6 and tone[2] == 0.0


def test_the_quantised_curve_does_not_move_with_measurement_noise():
    """The curve is part of cache keys and mezzanine families: noise in the frames, a frame shifted a little by a retrim, a one percent
    change in light must not move it (the way C9's M1 test holds the white balance)."""
    base = _analyse(_clip(seed=0))[1]
    assert base.tone is not None
    seen = set()
    for seed in range(1, 21):
        a = _analyse(_clip(seed=seed, noise=0.02, drift=0.004 * (seed % 3)))[1]
        seen.add((a.tone, round(a.ev, 3)))
    assert len(seen) == 1, f"{len(seen)} different curves in 20 noisy re-measurements of one clip: {seen}"
    assert next(iter(seen)) == (base.tone, round(base.ev, 3))
    a, b = C.resolve(base), C.resolve(_analyse(_clip(seed=33, noise=0.02))[1])
    assert C.fingerprint(a) == C.fingerprint(b)


def test_the_curve_leaves_the_mid_tones_and_a_bright_face_alone(monkeypatch):
    """A bright skin patch (working light 0.45, the lattice shows it at about code 220) sits under the knee the chooser picks."""
    h, w = 96, 128
    frames = _clip(size=(h, w))
    for f in frames:
        lin = W.decode(f.astype(np.float64))
        lin[40:80, 10:50] = 0.45
        f[...] = W.encode(lin)
    box = (10 / w, 1.0 - 80 / h, 40 / w, 40 / h)            # x, y (origin bottom left), w, h
    monkeypatch.setattr(M, "detect_faces", lambda rgb8: [Face(box=(box[0] - 0.2 * box[2], box[1] - 0.2 * box[3], box[2] * 1.4, box[3] * 1.4), roll_deg=None, confidence=0.95)])
    rec, auto = _analyse(frames, faces=True)
    assert auto.tone is not None and auto.tone[0] > KNEE, "the knee went up past the face"
    assert rec["highlights"]["face_light"] is not None and auto.tone[0] >= rec["highlights"]["face_light"] * 1.09
    assert curve(np.array([0.45]), auto.tone[1], auto.tone[0])[()] == 0.45, "the face is under the knee: its light is exactly unchanged"
    corr = C.resolve(auto)
    sample = frames[1][50:70, 20:40]
    g0, g1 = M.graded(sample, C.Correction(corr.gain), LOOK), M.graded(sample, corr, LOOK)
    lab0, lab1 = Q.rgb_to_lab(g0 * 255.0), Q.rgb_to_lab(g1 * 255.0)
    assert np.sqrt(((lab0 - lab1) ** 2).sum(-1)).mean() < 0.5, "the face does not move"


def test_a_face_as_bright_as_the_highlights_leaves_the_clip_alone():
    frames = _clip()
    stats = [M.frame_stat(f, False, LOOK) for f in frames]
    samples = [f[::M.SUBSAMPLE, ::M.SUBSAMPLE].reshape(-1, 3) for f in frames]
    wb = (1.0, 1.0, 1.0)
    assert M.ToneChooser(stats, samples, LOOK, lambda: None).choose(wb, 0.0)[0] is not None, "without a face the sky gets a curve"
    tone, why = M.ToneChooser(stats, samples, LOOK, lambda: 0.6).choose(wb, 0.0)
    assert tone is None and any("a face is as bright" in r for r in why), "a face at 0.6 leaves no room under the target for a knee above it"


def test_the_curve_may_take_over_the_highlights_so_the_exposure_reaches_its_target():
    """C1's guard held a dark ground with a bright sky back (brightening would clip more). With the curve in the loop the exposure goes to
    its target and the curve holds the sky."""
    frames = _clip(sky=0.75, share=0.3, ground=0.06)     # a sky just under the clip level: brightening the ground would push it over
    stats = [M.frame_stat(f) for f in frames]
    samples = [f[::M.SUBSAMPLE, ::M.SUBSAMPLE].reshape(-1, 3) for f in frames]
    wb = (1.0, 1.0, 1.0)
    held, why, _ = M.exposure(stats, samples, wb, LOOK)
    rec, auto = _analyse(frames)
    assert auto.ev > held + 0.15, f"exposure {auto.ev} with the curve against {held} held back without it"
    assert auto.tone is not None and rec["clip_after"] <= M.TONE_CLIP_OK
    target = M.EV_PULL * np.log2(M.TARGET / float(np.median([s.median for s in stats])))
    assert abs(auto.ev - min(target, C.EV_MAX)) <= 0.15, "the exposure is at what C1 wanted (to the quantisation step)"


def test_a_photo_with_a_blown_sky_is_less_clipped_through_the_real_photo_path():
    """C8's clipped share on a synthetic over-bright frame (an 8-bit sRGB photo, a sky from code 170 to 255 over a dark ground, so the
    exposure cannot fix it), before and after, with the sky keeping its gradient and the ground the same picture."""
    h, w = 120, 160
    px = np.zeros((h, w, 3), dtype=np.float64)
    px[:35] = np.linspace(170, 255, 35)[::-1][:, None, None] * np.ones((1, w, 3)) * np.array([0.97, 0.985, 1.0])
    px[35:] = np.array([70, 95, 52]) * np.linspace(0.7, 1.2, w)[None, :, None]
    px = px + np.random.default_rng(1).normal(0, 1.0, px.shape)
    img = Image.fromarray(np.clip(px, 0, 255).astype(np.uint8))
    rec, auto = _analyse([color.still_encoded(img, 512)])
    assert auto.tone is not None
    with_curve, without = C.resolve(auto), C.resolve(C.Auto(auto.wb, auto.ev, auto.confidence))
    a = np.asarray(color.grade_image(img, max_side=None, correction=without))
    b = np.asarray(color.grade_image(img, max_side=None, correction=with_curve))
    clip = lambda x: float((Q.luma(x) >= Q.CLIP_CODE).mean())   # noqa: E731
    assert clip(a) > Q.CLIP_WARN * 3, "a tenth of the frame is blown without the curve (C8 flags it)"
    assert clip(b) < Q.CLIP_WARN / 3, "and none of it with the curve"
    sky_a, sky_b = Q.luma(a[:35]).mean(axis=1), Q.luma(b[:35]).mean(axis=1)
    assert sky_a[:10].min() > 250 and sky_b.max() < 248, "the top of the sky was white and now sits under the clip level"
    assert (np.diff(sky_b) < 0).all() and np.ptp(sky_b) > 0.7 * np.ptp(sky_a), "the sky is still a gradient, top to bottom"
    assert np.abs(a[45:].astype(float) - b[45:].astype(float)).mean() < 0.5, "the ground is the same picture"


# ------------------------------------------------------------------ the record

def test_the_measurement_records_the_highlight_statistics():
    frames = _clip()
    rec = M.analyse(frames, LOOK, faces=False)
    st = rec["frames"][0]
    assert {"p995", "p999", "chan995", "above_clip"} <= set(st) and len(st["chan995"]) == 3
    assert st["p99"] <= st["p995"] <= st["p999"] and st["above_clip"] > 0.2
    assert rec["highlights"]["p995"] > M.target_light(LOOK) and "clip_without_curve" in rec["highlights"]
    assert M.frame_stat(frames[0]).above_clip == 0.0, "without a look there is no clip level to compare with"


def test_the_auto_record_round_trips_the_tone_and_an_old_record_has_none():
    a = C.Auto((1.0, 1.0, 1.0), 0.2, 1.0, ("x",), (KNEE, 0.45, 0.0), 0.1)
    assert C.Auto.from_json(json.loads(json.dumps(a.to_json()))) == a
    old = {"wb": [1.0, 1.0, 1.0], "ev": 0.1, "confidence": 0.5, "reasons": []}
    assert C.Auto.from_json(old).tone is None and C.Auto.from_json(old).ev_plain is None
    assert "tone" not in C.Auto.from_json(old).to_json() and "ev_plain" not in C.Auto.from_json(old).to_json()


# ------------------------------------------------------------------ the manual override

def test_the_highlights_grade_is_validated_like_the_others():
    assert C.Grade(highlights=-1.0).highlights == -1.0 and C.Grade(highlights=1.0).highlights == 1.0
    for bad in (1.01, -1.5, 9):
        with pytest.raises(ValueError):
            C.Grade(highlights=bad)
    assert C.Grade().is_neutral() and not C.Grade(highlights=0.2).is_neutral()
    assert C.grade_from_dict({"highlights": -0.5}).highlights == -0.5
    with pytest.raises(ValueError):
        C.grade_from_dict({"highlights": "more"})
    from src.editorial import decisions as D
    doc = D.empty_doc("p")
    doc["assets"]["a.MOV"] = {"grade": {"highlights": -0.4}, "ts": {"grade": "2026-10-07T10:00:00+00:00"}}
    D.validate_doc(doc)
    doc["assets"]["a.MOV"]["grade"] = {"highlights": 3}
    with pytest.raises(D.DecisionsError):
        D.validate_doc(doc)


def test_a_manual_highlights_value_recovers_or_opens_the_highlights():
    none = C.resolve(None, grade=C.Grade(highlights=0.0))
    assert none is None, "neutral stays the identity"
    rec = C.resolve(None, grade=C.Grade(highlights=-1.0))
    assert rec.tone.name == "highlight" and rec.tone.params == (round(KNEE, 6), C.HL_RANGE, 0.0), "minus one is a full roll-off at the default knee"
    half = C.resolve(None, grade=C.Grade(highlights=-0.5)).tone.params[1]
    assert abs(half - 0.3) < 1e-9 and half < rec.tone.params[1]
    opened = C.resolve(None, grade=C.Grade(highlights=1.0))
    assert opened.tone.params[1] == C.HL_STRENGTH_MIN, "plus one on a clip without a curve opens the highlights as far as the bound"
    w = np.array([0.6, 1.5])
    grey = np.repeat(w[:, None], 3, axis=1)
    assert (W.apply_tone(grey, rec.tone) < grey).all() and (W.apply_tone(grey, opened.tone) > grey).all()
    assert C.resolve(None, grade=C.Grade(highlights=-1.0)).tone.params[1] <= C.HL_STRENGTH_MAX_MANUAL


def test_a_manual_value_adds_to_the_automatic_curve_and_works_with_auto_off():
    auto = C.Auto((1.0, 1.0, 1.0), 0.0, 1.0, (), (0.36, 0.3, 0.0))
    base = C.resolve(auto)
    assert base.tone.params == (0.36, 0.3, 0.0)
    stronger = C.resolve(auto, grade=C.Grade(highlights=-0.5)).tone.params
    assert stronger == (0.36, 0.6, 0.0), "the automatic knee is kept and the strength moves by 0.3"
    assert C.resolve(auto, grade=C.Grade(highlights=0.5)) is None, "plus 0.5 takes the measured 0.3 away: nothing is left"
    assert C.resolve(auto, grade=C.Grade(highlights=1.0)) is None, "plus never takes a measured curve past nothing: it would clip more than C1 did"
    only_manual = C.resolve(auto, grade=C.Grade(highlights=-0.5, auto=False))
    assert only_manual.tone.params == (round(KNEE, 6), 0.3, 0.0), "auto off: the measured curve is not used, the manual one is"
    off = C.resolve(auto, C.CorrectionSpec(enabled=False))
    assert off is None, "the automatic curve follows the project switch"
    still = C.resolve(auto, C.CorrectionSpec(enabled=False), grade=C.Grade(highlights=-1.0))
    assert still.tone.params[1] == C.HL_RANGE, "a manual grade applies even when the automatic correction is off"


def test_the_project_strength_scales_the_automatic_curve_and_a_mood_does_not():
    auto = C.Auto((1.0, 1.0, 1.0), 0.0, 1.0, (), (KNEE, 0.4, 0.0))
    assert C.resolve(auto, C.CorrectionSpec(strength=0.5)).tone.params[1] == 0.2
    assert C.resolve(auto, mood=True).tone.params[1] == 0.4, "the curve is technical: a mood keeps all of it"
    assert C.resolve(auto, C.CorrectionSpec(strength=0.0)) is None


# ------------------------------------------------------------------ keys, filters and families

def test_a_clip_without_a_curve_keys_as_a_gain_only_correction_and_a_clip_with_one_moves_only_its_own():
    """Within one tree: a clip with no curve keys exactly as the same gains with no tone slot, so a curve moves only the clips that have one.
    (Across the C6 commit every key moved once, with the working-space fingerprint: see the golden test in test_working_space.py.)"""
    gain = (1.05, 1.0, 0.95)
    plain = C.resolve(C.Auto(gain, 0.2, 1.0))
    assert plain.tone.is_identity() and C.key_part(plain) == C.key_part(C.Correction(plain.gain)), "no curve, no tone in the key"
    toned = C.resolve(C.Auto(gain, 0.2, 1.0, (), (KNEE, 0.4, 0.0)))
    assert C.key_part(toned) != C.key_part(plain) and C.key_part(toned)
    assert C.fingerprint(toned) != C.fingerprint(C.resolve(C.Auto(gain, 0.2, 1.0, (), (KNEE, 0.45, 0.0))))
    assert C.fingerprint(toned) == C.fingerprint(C.resolve(C.Auto(gain, 0.2, 1.0, (), (KNEE, 0.4, 0.0))))
    only_curve = C.resolve(C.Auto((1.0, 1.0, 1.0), 0.0, 1.0, (), (KNEE, 0.4, 0.0)))
    pre = C.video_filters(only_curve, build_files=False)[0]
    assert only_curve is not None and not C.has_table(only_curve) and C.has_tone(only_curve), "a curve alone needs no 1D shaper, only its tone table"
    assert "lut1d" not in pre and pre.count("lut3d") == 1 and "tone_" in pre and "sdr709" in pre
    both = C.video_filters(toned, build_files=False)[0]
    assert both.index("lut1d") < both.index("lut3d"), "the shaper (gain) comes before the tone table"
    assert C.shaper_path(toned) == C.shaper_path(plain), "two clips with the same gain share one shaper whatever their curves"


def test_the_shot_keys_follow_the_curve(tmp_path, monkeypatch):
    from tests.test_correction import keys, make_manifest, storyboard
    src = tmp_path / "a.jpg"
    src.write_bytes(b"1" * 100)
    sb = storyboard(src)
    autos = {"k1": C.Auto(C.bounded_wb((1.1, 1.0, 0.9)), 0.3, 1.0), "k2": C.Auto(), "k3": C.Auto((1.0, 1.0, 1.0), 0.0, 1.0, (), (KNEE, 0.4, 0.0))}
    monkeypatch.setattr(M, "measure_clip", lambda clip, look, cache_dir, probe, load_still, measure=True: autos[clip.clip_id])
    k_with, _ = keys(tmp_path, make_manifest(), sb)
    autos["k3"] = C.Auto()
    k_without, _ = keys(tmp_path, make_manifest(), sb)
    assert k_with["k1"] == k_without["k1"] and k_with["k2"] == k_without["k2"], "the other shots keep their keys"
    assert k_with["k3"] != k_without["k3"]


def test_a_curve_makes_its_own_mezzanine_family_and_equal_curves_share_one():
    from src.render.assembler import _mezz_grade_signature
    tone = lambda s: C.Correction((1.0, 1.0, 1.0), 1.0, W.Tone("highlight", (KNEE, s, 0.0)))   # noqa: E731
    a = _mezz_grade_signature(True, (1920, 1080), LOOK, None, tone(0.4))
    assert a == _mezz_grade_signature(True, (1920, 1080), LOOK, None, tone(0.4))
    assert a != _mezz_grade_signature(True, (1920, 1080), LOOK, None, tone(0.45))
    assert a != _mezz_grade_signature(True, (1920, 1080), LOOK, None, None)


def test_the_estimator_signature_follows_the_curve_code(monkeypatch):
    sig = M.estimator_signature()
    monkeypatch.setattr(M, "TONE_TARGET_CODE", M.TONE_TARGET_CODE - 0.01)
    assert M.estimator_signature() != sig


def test_a_highlights_grade_moves_the_pictures_fingerprint_and_not_the_plans(tmp_path):
    from src.editorial import decisions as D
    from src.render.checkpoint import project_inputs
    proj = tmp_path / "p"
    (proj / "review").mkdir(parents=True)
    (proj / "story.yaml").write_text("title: T\nproject_id: p\nchapters: []\n")
    doc = D.empty_doc("p")
    doc["assets"]["a.MOV"] = {"stars": 4}
    (proj / "review" / "decisions.json").write_text(json.dumps(doc))
    before = project_inputs(ProjectManifest.load(proj))
    doc["assets"]["a.MOV"]["grade"] = {"highlights": -0.5}
    doc["assets"]["a.MOV"]["ts"] = {"grade": "2026-10-07T10:00:00+00:00"}
    (proj / "review" / "decisions.json").write_text(json.dumps(doc))
    after = project_inputs(ProjectManifest.load(proj))
    assert after["correction"] != before.get("correction")
    assert {k: v for k, v in after.items() if k != "correction"} == {k: v for k, v in before.items() if k != "correction"}


def test_describe_names_the_curve():
    text = C.describe(C.resolve(C.Auto((1.0, 1.0, 1.0), 0.1, 1.0, (), (KNEE, 0.4, 0.0))))
    assert "highlights eased" in text and "0.40" in text


# ------------------------------------------------------------------ the exposure follows the curve (M2)

def _raised_clip():
    """A dark ground under a sky just below the clip level: C1 alone holds the exposure back, the curve lets it reach its target."""
    frames = _clip(sky=0.75, share=0.3, ground=0.06)
    rec, auto = _analyse(frames)
    return frames, auto


def test_the_record_keeps_the_exposure_the_hold_back_chooses_without_the_curve():
    frames, auto = _raised_clip()
    assert auto.tone is not None and auto.ev_plain is not None and auto.ev_plain < auto.ev - 0.15
    stats = [M.frame_stat(f) for f in frames]
    samples = [f[::M.SUBSAMPLE, ::M.SUBSAMPLE].reshape(-1, 3) for f in frames]
    held, _, _ = M.exposure(stats, samples, auto.wb, LOOK)
    assert abs(auto.ev_plain - held) <= 0.1 + 1e-9, "it is what C1 without the curve would have chosen (to the quantisation step)"
    assert _analyse(_clip(sky=0.35, ground=0.10))[1].ev_plain is None, "a clip without a curve has nothing to record"


def test_taking_the_curve_away_takes_the_raised_exposure_with_it():
    """A grade with highlights +1 removes the curve. It used to keep the raised exposure: 30 percent of the frame clipped (C1 alone: none)."""
    frames, auto = _raised_clip()
    clip = lambda corr: _share_clipped(frames, corr)   # noqa: E731
    ev = lambda c: 0.0 if c is None else c.ev   # noqa: E731  (no correction at all is exposure 0)
    plain = C.resolve(C.Auto(auto.wb, auto.ev_plain, auto.confidence))
    full = C.resolve(auto)
    no_curve = C.resolve(auto, grade=C.Grade(highlights=1.0))
    naive = C.Correction(full.gain)                              # the old behaviour: the raised exposure and no curve
    assert clip(naive) > 0.2 and clip(full) <= M.TONE_CLIP_OK, "the scene is the one that went wrong"
    assert (no_curve is None or no_curve.tone.is_identity()) and abs(ev(no_curve) - ev(plain)) < 0.02
    assert clip(no_curve) <= clip(plain) + 0.002, "highlights +1 clips no more than C1 did"
    half = C.resolve(auto, grade=C.Grade(highlights=0.25))
    assert ev(plain) < half.ev < full.ev and not half.tone.is_identity(), "a partly removed curve moves the exposure part of the way"
    stronger = C.resolve(auto, grade=C.Grade(highlights=-1.0))
    assert abs(stronger.ev - full.ev) < 1e-9, "more roll-off keeps the exposure"
    assert abs(C.resolve(auto, C.CorrectionSpec(strength=0.5)).ev - 0.5 * full.ev) < 0.02, "the project strength scales the exposure as before"


def test_an_output_without_a_tone_chooser_keeps_the_exposure_and_only_loses_the_curve():
    """An HDR master's own shoulder holds the highlights: it needs no curve and no lower exposure either (the exposure is the shot's, not the output's)."""
    auto = C.Auto((1.0, 1.0, 1.0), 0.7, 1.0, (), (KNEE, 0.4, 0.0), 0.2)
    sdr, hdr = C.resolve(auto), C.resolve(auto, output="hlg2020")
    assert not sdr.tone.is_identity() and hdr.tone.is_identity()
    assert hdr.gain == sdr.gain and abs(hdr.ev - 0.7) < 1e-9, "same gains: 0.70 EV for both, not the 0.20 of ev_plain"
    _, measured = _raised_clip()
    hdr2, sdr2 = C.resolve(measured, output="hlg2020"), C.resolve(measured)
    assert hdr2.gain == sdr2.gain and hdr2.tone.is_identity()
    grade = C.Grade(highlights=1.0)      # a grade that removes the curve still moves the exposure back, for every output
    gain = lambda c: (1.0, 1.0, 1.0) if c is None else c.gain   # noqa: E731  (no correction at all is the unit gain)
    assert gain(C.resolve(measured, grade=grade, output="hlg2020")) == gain(C.resolve(measured, grade=grade))


# ------------------------------------------------------------------ the tone is per output

def test_the_tone_belongs_to_an_output_and_other_outputs_get_the_identity(monkeypatch):
    from src.render import color as _color
    assert C.DEFAULT_OUTPUT == _color.DEFAULT_OUTPUT and _color.DEFAULT_OUTPUT in W.TONE_OUTPUTS
    corr = C.resolve(C.Auto(C.bounded_wb((1.1, 1.0, 0.9)), 0.2, 1.0, (), (KNEE, 0.4, 0.0)))
    plain = C.Correction(corr.gain)
    assert C.key_part(corr) == C.key_part(corr, "sdr709") and C.key_part(corr) != C.key_part(plain), "SDR: the curve is part of the key as before"
    other = C.for_output(corr, "hdr_test")
    assert other.tone.is_identity() and other.gain == corr.gain and other.saturation == corr.saturation
    assert C.key_part(corr, "hdr_test") == C.key_part(plain) == C.key_part(plain, "hdr_test"), "an output without a chooser keys like the correction without a curve"
    assert C.fingerprint(C.Correction(tone=corr.tone), "hdr_test") is None, "a curve alone is no correction for it"
    sdr_pre, hdr_pre = C.video_filters(corr, False)[0], C.video_filters(corr, False, "hdr_test")[0]
    assert sdr_pre.count("lut3d") == 1 and hdr_pre.count("lut3d") == 0 and hdr_pre == C.video_filters(plain, False)[0]
    assert C.shaper_path(corr) == C.shaper_path(plain), "the gain shaper is shared by every output"
    assert not C.has_tone(corr, "hdr_test") and C.has_tone(corr, "sdr709")
    with pytest.raises(ValueError):
        C.ensure_tone(corr, "hdr_test")
    with pytest.raises(ValueError):
        M.ToneChooser([], [], LOOK, output="hdr_test")
    # once an output has a chooser it has its own table and its own key
    monkeypatch.setattr(W, "TONE_OUTPUTS", {"sdr709", "hdr_test"})
    assert C.tone_path(corr, "hdr_test") != C.tone_path(corr, "sdr709") and "hdr_test" in C.tone_path(corr, "hdr_test").name
    assert C.key_part(corr, "hdr_test") != C.key_part(corr, "sdr709")
    assert "hdr_test" in C.video_filters(corr, False, "hdr_test")[0]


def test_clean_knows_the_tone_tables_by_name():
    from src.core import cleanup
    corr = C.Correction((1.1, 1.0, 0.9), 1.0, W.Tone("highlight", (KNEE, 0.4, 0.0)))
    m = cleanup._LUT_SHAPER.match(C.tone_path(corr).name)
    assert m and m.group("twfp") == W.fingerprint() and m.group("tfp") == C.tone_fingerprint(corr.tone)
    g = cleanup._LUT_SHAPER.match(C.shaper_path(corr).name)
    assert g and g.group("wfp") == W.fingerprint()


# ------------------------------------------------------------------ the camera match does not read the curve (L1)

def test_the_camera_match_reads_its_neutral_statistic_without_the_curve():
    from src.render import camera_match
    sig = _clip(sky=0.9, ground=0.2)[0]
    gain = (1.05, 1.0, 0.95)
    toned = C.Correction(gain, 1.0, W.Tone("highlight", (KNEE, 0.6, 0.0)))
    plain = C.Correction(gain)
    assert np.array_equal(camera_match.output_linear(sig, toned, LOOK), camera_match.output_linear(sig, plain, LOOK))
    assert camera_match.neutral_of(sig, toned, LOOK) == camera_match.neutral_of(sig, plain, LOOK)


def test_the_manual_shadow_lift_goes_through_the_tone_table_to_under_a_code():
    """The lift (a manual or future control) is sharp near black (it fades over 0.025 working light), the one part of the curve a 49-point
    table could miss: through the real lattice, against the curve itself, on random colours and on shadow-weighted ones."""
    rng = np.random.default_rng(5)
    for params in ((KNEE, 0.0, 1.0), (KNEE, 0.4, 1.0), (KNEE, 0.4, 0.5)):
        tone = W.Tone("highlight", params)
        for scale in (1.0, 0.35, 0.12):
            e = (rng.random((20000, 3)) * scale).astype(np.float32).reshape(1, -1, 3)
            direct = W.encode(W.apply_tone(W.decode(e.astype(np.float64)), tone)).astype(np.float32)
            d = np.abs(M.graded(e, C.Correction(tone=tone), LOOK) * 255 - M.graded(direct, None, LOOK) * 255)
            assert d.mean() < 0.1 and np.percentile(d, 99.9) < 1.0 and d.max() < 1.0, f"{params} scale {scale}: mean {d.mean():.3f}, max {d.max():.2f} codes"
