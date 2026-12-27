"""Film QA, picture checks: sideways frames (decision logic with injected Vision results), repeated moments, frozen and
black frames (parsers, excuses and a real ffmpeg scan of a tiny synthetic video), title-safe text."""

import subprocess
from datetime import datetime, timedelta

import numpy as np
import pytest
from PIL import Image, ImageDraw

from qa_fixtures import FFMPEG, face, mk_shot, mk_tl
from src.qa import visual as qv
from src.qa import vision
from src.qa.results import Status
from src.qa.timeline import Span
from src.qa.vision import FrameVision, TextBox


# ======================================================================== sideways (1)

def test_faces_turned_a_quarter_are_sideways():
    fv = FrameVision(faces_up=[face(-92), face(-85)], faces_cw=[face(2), face(-5)], faces_ccw=[face(178), face(-175)])
    kind, why = qv.sideways_verdict(fv)
    assert kind == "fail" and "after a clockwise quarter turn" in why
    fv = FrameVision(faces_up=[face(88)], faces_cw=[face(178)], faces_ccw=[face(-2)])
    kind, why = qv.sideways_verdict(fv)
    assert kind == "fail" and "counter-clockwise" in why


@pytest.mark.parametrize("roll", [0, 10, -16, 45, -51])
def test_tilted_heads_are_not_sideways(roll):
    """The v6 film has people lying down and tilted selfies (roll up to 63 on tiny faces); none turns the frame upright."""
    fv = FrameVision(faces_up=[face(roll), face(roll + 5)], faces_cw=[face(roll - 90), face(roll - 85)], faces_ccw=[face(roll + 90), face(roll + 95)])
    assert qv.sideways_verdict(fv)[0] == "ok"


def test_tiny_or_unsure_faces_do_not_count():
    fv = FrameVision(faces_up=[face(-95, area=0.0004), face(-95, conf=0.3)], faces_cw=[face(0, area=0.0004)])
    assert qv.sideways_verdict(fv)[0] == "no-evidence"
    assert qv.sideways_verdict(FrameVision())[0] == "no-evidence"


def test_faces_found_only_when_the_frame_is_turned_warn():
    kind, why = qv.sideways_verdict(FrameVision(faces_up=[], faces_cw=[face(3, area=0.01)], faces_ccw=[]))
    assert kind == "warn" and "only after" in why


def test_a_horizon_near_ninety_degrees_is_sideways():
    assert qv.sideways_verdict(FrameVision(horizon_deg=-86.0))[0] == "fail"
    assert qv.sideways_verdict(FrameVision(horizon_deg=64.0))[0] == "warn"
    assert qv.sideways_verdict(FrameVision(horizon_deg=7.0))[0] == "no-evidence"


def test_check_sideways_names_the_shot_and_the_time():
    shots = [mk_shot(0, 0, 4), mk_shot(1, 4, 4), mk_shot(2, 8, 4)]
    vis = {0: FrameVision(faces_up=[face(3)]), 1: FrameVision(faces_up=[face(-90)], faces_cw=[face(0)]), 2: FrameVision()}
    res = qv.check_sideways(shots, vis)
    assert res.status is Status.FAIL and "clip_1" in res.detail and res.timestamps == [6.0]
    clean = qv.check_sideways([shots[0], shots[2]], {0: vis[0], 2: vis[2]})
    assert clean.status is Status.PASS and clean.data["with_faces"] == 1


def pillarbox_frame(fit_w=608, w=960, h=540, seed=0, sharp_everywhere=False):
    """A frame with a sharp picture of ``fit_w`` (of 1920) in the middle and a dark, blurred fill beside it."""
    from scipy.ndimage import gaussian_filter
    img = np.random.default_rng(seed).integers(0, 255, (h, w)).astype(np.float32)
    if sharp_everywhere:
        return img
    fit = int(fit_w * w / 1920)
    x0 = (w - fit) // 2
    fill = gaussian_filter(img, 12) * 0.35
    fill[:, x0:x0 + fit] = img[:, x0:x0 + fit]
    return fill


def test_pillarbox_is_recognised_by_its_seams_and_blurred_fill():
    assert qv.has_pillarbox(pillarbox_frame(), 608)
    assert not qv.has_pillarbox(pillarbox_frame(sharp_everywhere=True), 608)


def test_expected_geometry_follows_the_framing_arithmetic():
    from src.render.framing import portrait_fit_size
    g = qv.expected_geometry(1080, 1920)
    assert g.expect_pillar and g.fit_px == portrait_fit_size(1080, 1920, 1920, 1080)[0]
    assert not qv.expected_geometry(3840, 2160).expect_pillar
    assert qv.expected_geometry(1440, 1080).expect_pillar   # 4:3 sits inside a pillarbox too


def test_a_portrait_source_without_a_pillarbox_is_flagged_sideways():
    shots = [mk_shot(0, 0, 4, media="video"), mk_shot(1, 4, 4, media="video")]
    portrait = qv.expected_geometry(1080, 1920)
    full = pillarbox_frame(sharp_everywhere=True)
    res = qv.check_sideways(shots, {}, {0: (portrait, pillarbox_frame()), 1: (portrait, full)})
    assert res.status is Status.FAIL and "clip_1" in res.detail and "clip_0" not in res.detail
    # the other way round: a landscape source drawn with the portrait layout
    land = qv.expected_geometry(3840, 2160)
    res = qv.check_sideways(shots[:1], {}, {0: (land, pillarbox_frame())})
    assert res.status is Status.FAIL and "turned a quarter" in res.detail
    assert qv.check_sideways(shots[:1], {}, {0: (land, full)}).status is Status.PASS


@pytest.mark.skipif(not vision.available(), reason="Apple Vision needs macOS and pyobjc")
def test_vision_runs_on_a_frame_and_returns_a_feature_print(tmp_path):
    """No synthetic face is detectable, so this proves the plumbing: the None options argument (macOS 27 rejects {}),
    the three face passes, the horizon and the feature print."""
    p = tmp_path / "f.jpg"
    Image.fromarray(np.random.default_rng(1).integers(0, 255, (270, 480, 3), dtype=np.uint8)).save(p)
    fv = vision.analyze_frame(p)
    assert fv.vec is not None and fv.vec.shape[0] > 100 and fv.faces_up == []
    assert vision.recognize_text(p, accurate=False) is not None


# ======================================================================== repeats (2)

def vec_pair(distance, seed=0, n=768):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal(n)
    a /= np.linalg.norm(a)
    d = rng.standard_normal(n)
    d -= d.dot(a) * a
    d /= np.linalg.norm(d)
    return a.astype(np.float32), (a + distance * d).astype(np.float32)


def repeats(shots, vecs, times=None):
    return qv.check_repeats(shots, {s.index: v for s, v in zip(shots, vecs)}, times)


T0 = datetime(2025, 5, 24, 12, 0, 0)


def test_near_identical_frames_fail():
    a, b = vec_pair(0.1)
    res = repeats([mk_shot(0, 0, 3), mk_shot(1, 50, 3)], [a, b])
    assert res.status is Status.FAIL and "near-identical" in res.detail and res.timestamps == [1.5, 51.5]


def test_the_same_moment_within_minutes_warns_and_far_apart_does_not():
    a, b = vec_pair(0.4)
    shots = [mk_shot(0, 0, 3), mk_shot(1, 50, 3)]
    close = {shots[0].source_path: T0, shots[1].source_path: T0 + timedelta(seconds=100)}
    far = {shots[0].source_path: T0, shots[1].source_path: T0 + timedelta(hours=3)}
    assert repeats(shots, [a, b], close).status is Status.WARN
    assert repeats(shots, [a, b], far).status is Status.PASS
    assert repeats(shots, [a, b], {}).status is Status.PASS         # no capture times: only the strict rule applies
    a, c = vec_pair(0.5)
    assert repeats(shots, [a, c], close).status is Status.WARN      # looser tier, within five minutes
    far5 = {shots[0].source_path: T0, shots[1].source_path: T0 + timedelta(minutes=10)}
    assert repeats(shots, [a, c], far5).status is Status.PASS


def test_a_reprise_pair_is_intentional_and_not_counted():
    a, b = vec_pair(0.1)
    shots = [mk_shot(0, 0, 3), mk_shot(1, 80, 3, section="reprise")]
    res = repeats(shots, [a, b])
    assert res.status is Status.PASS and "intentional reprise" in res.detail and res.data["reprise_pairs"] == 1


def test_a_cold_open_teaser_can_warn_but_never_fails():
    a, b = vec_pair(0.1)
    res = repeats([mk_shot(0, 0, 3, section="cold_open"), mk_shot(1, 80, 3)], [a, b])
    assert res.status is Status.WARN


def test_two_shots_cutting_the_same_slice_of_one_file_fail():
    shots = [mk_shot(0, 0, 3, media="video", src="/m/a.mov", source_in=2.0), mk_shot(1, 20, 3, media="video", src="/m/a.mov", source_in=4.0)]
    res = repeats(shots, [None, None])
    assert res.status is Status.FAIL and "overlapping slices" in res.detail
    apart = [shots[0], mk_shot(1, 20, 3, media="video", src="/m/a.mov", source_in=5.1)]
    assert repeats(apart, [None, None]).status is Status.PASS


def test_slow_motion_slices_use_the_source_time_they_cover():
    slow = mk_shot(0, 0, 5, media="video", src="/m/a.mov", source_in=10.0, speed=0.4)
    assert qv.source_span(slow) == (10.0, pytest.approx(12.0))
    other = mk_shot(1, 20, 2, media="video", src="/m/a.mov", source_in=12.1)
    assert repeats([slow, other], [None, None]).status is Status.PASS


def test_the_same_photo_twice_fails_unless_it_is_the_reprise():
    twice = [mk_shot(0, 0, 3, src="/m/p.jpg"), mk_shot(1, 30, 3, src="/m/p.jpg")]
    assert repeats(twice, [None, None]).status is Status.FAIL
    reprise = [mk_shot(0, 0, 3, src="/m/p.jpg"), mk_shot(1, 30, 3, src="/m/p.jpg", section="reprise")]
    assert repeats(reprise, [None, None]).status is Status.PASS


# ================================================================= freeze and black (3)

SPANS = [Span("title", 10.0, 14.5), Span("end", 90.0, 96.0), Span("map", 14.5, 18.0), Span("dip", 18.0, 18.4)]


def tl_for_freeze():
    shots = [mk_shot(0, 0, 10, media="video"), mk_shot(1, 18.4, 6, media="photo"), mk_shot(2, 24.4, 20, media="video"), mk_shot(3, 44.4, 5, media="video", breathing=True)]
    return mk_tl(shots=shots, spans=SPANS, total=96.0)


def test_frozen_frames_inside_stills_cards_and_maps_are_expected():
    tl = tl_for_freeze()
    res = qv.check_freeze(tl, [(11.0, 13.5), (15.0, 17.5), (19.0, 23.0), (91.0, 95.5), (44.5, 48.5)])
    assert res.status is Status.PASS


def test_a_frozen_video_shot_fails_when_long_and_warns_when_short():
    tl = tl_for_freeze()
    res = qv.check_freeze(tl, [(30.0, 32.0)])
    assert res.status is Status.FAIL and "clip_2" in res.detail and res.timestamps == [30.0]
    assert qv.check_freeze(tl, [(30.0, 30.9)]).status is Status.WARN
    assert qv.check_freeze(tl, [(2.0, 9.9)]).status is Status.FAIL     # the last frame cloned to fill a short source


def test_black_inside_cards_dips_and_the_final_fade_is_expected():
    tl = tl_for_freeze()
    assert qv.check_black(tl, [(10.0, 14.2), (18.0, 18.2), (93.0, 96.1), (94.0, 96.0)]).status is Status.PASS


def test_black_elsewhere_fails_when_long_and_warns_when_a_blink():
    tl = tl_for_freeze()
    res = qv.check_black(tl, [(30.0, 31.0)])
    assert res.status is Status.FAIL and res.timestamps == [30.0]
    assert qv.check_black(tl, [(30.0, 30.15)]).status is Status.WARN


def test_freezedetect_and_blackdetect_output_is_parsed():
    err = ("[Parsed_freezedetect_1 @ 0x1] lavfi.freezedetect.freeze_start: 18\n[Parsed_freezedetect_1 @ 0x1] lavfi.freezedetect.freeze_duration: 1.866667\n"
           "[Parsed_freezedetect_1 @ 0x1] lavfi.freezedetect.freeze_end: 19.866667\n"
           "[Parsed_blackdetect_2 @ 0x2] black_start:22 black_end:26.2 black_duration:4.2\n"
           "[Parsed_freezedetect_1 @ 0x1] lavfi.freezedetect.freeze_start: 440\n")   # still frozen at the end of the file: no end line
    assert qv.parse_freeze(err) == [(18.0, 19.866667), (440.0, 440.0 + qv.FREEZE_MIN_SEC)]
    assert qv.parse_black(err) == [(22.0, 26.2)]


def test_a_real_scan_finds_the_black_and_the_frozen_stretch(tmp_path):
    out = tmp_path / "t.mp4"
    subprocess.run([FFMPEG, "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=3", "-f", "lavfi", "-i", "color=black:s=320x180:r=30:d=1",
                    "-f", "lavfi", "-i", "color=c=0x3060c0:s=320x180:r=30:d=3", "-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]",
                    "-map", "[v]", "-pix_fmt", "yuv420p", str(out)], check=True)
    freezes, blacks = qv.scan_freeze_black(out, scale_w=320)
    assert len(blacks) == 1 and blacks[0][0] == pytest.approx(3.0, abs=0.1) and blacks[0][1] == pytest.approx(4.0, abs=0.1)
    # a black picture is also a still one; the moving test pattern is not
    assert any(a == pytest.approx(4.0, abs=0.2) and b - a >= qv.FREEZE_MIN_SEC - 0.05 for a, b in freezes)   # the solid colour
    assert not any(a < 2.9 for a, _ in freezes)


# ====================================================================== title safe (7)

def test_safe_area_is_ninety_percent_of_the_frame():
    a = qv.SafeArea()
    assert a.rect == (96.0, 54.0, 1824.0, 1026.0)
    assert a.overflow((100, 60, 1800, 1000)) == {}
    assert a.overflow((40, 60, 1800, 1000)) == {"left": 56.0}
    assert a.overflow((100, 20, 1900, 1040)) == {"top": 34.0, "right": 76.0, "bottom": 14.0}


def overlay(tmp_path, box, name="o.png"):
    """Transparent overlay with a soft dark scrim and shadow around opaque light text pixels in ``box``."""
    im = Image.new("RGBA", (1920, 1080), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    x0, y0, x1, y1 = box
    d.rectangle([x0 - 80, y0 - 40, x1 + 80, y1 + 40], fill=(0, 0, 0, 120))      # scrim: dark, translucent
    d.rectangle([x0 + 3, y0 + 3, x1 + 3, y1 + 3], fill=(0, 0, 0, 255))          # shadow: opaque but dark
    d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(244, 239, 230, 255))            # the text
    p = tmp_path / name
    im.save(p)
    return p


def test_the_text_box_ignores_the_scrim_and_shadow(tmp_path):
    assert qv.text_bbox_png(overlay(tmp_path, (300, 700, 900, 760))) == (300, 700, 900, 760)
    blank = tmp_path / "b.png"
    Image.new("RGBA", (1920, 1080), (0, 0, 0, 0)).save(blank)
    assert qv.text_bbox_png(blank) is None


def test_a_text_box_outside_the_safe_area_fails(tmp_path):
    inside = qv.text_bbox_png(overlay(tmp_path, (110, 800, 700, 860), "in.png"))
    outside = qv.text_bbox_png(overlay(tmp_path, (40, 800, 700, 860), "out.png"))
    res = qv.check_safe_text([("title card", tuple(map(float, inside)), qv.PNG_TOL_PX, 3.0)])
    assert res.status is Status.PASS
    res = qv.check_safe_text([("title card", tuple(map(float, inside)), qv.PNG_TOL_PX, 3.0),
                              ("lower third ch2", tuple(map(float, outside)), qv.PNG_TOL_PX, 120.0)])
    assert res.status is Status.FAIL and "lower third ch2" in res.detail and "56 px left" in res.detail and res.timestamps == [120.0]


def test_ocr_boxes_get_a_little_padding_tolerance():
    tb = TextBox("32.7° N", (0.794, 0.873, 0.158, 0.024), 1.0)          # right edge 0.952: 4 px outside, as measured on v6
    box = qv.text_box_px(tb, 1920, 1080)
    assert box == pytest.approx((1524.5, 1080 * (1 - 0.897), 1827.9, 1080 * (1 - 0.873)), abs=0.5)
    assert qv.check_safe_text([("map", box, qv.OCR_TOL_PX, 5.0)]).status is Status.PASS
    far = qv.text_box_px(TextBox("x", (0.85, 0.5, 0.14, 0.03), 1.0), 1920, 1080)   # right edge 0.99
    assert qv.check_safe_text([("map", far, qv.OCR_TOL_PX, 5.0)]).status is Status.FAIL


def test_expected_map_text_is_matched_to_what_ocr_read():
    read = ["CHAPTER I• BY AIR", "Pico do l'acho", "Porto Moniz Harbour", "Some basemap label", "32.7412° N • 16.6756° W"]
    m = qv.match_expected(read, ["CHAPTER I · BY AIR", "Pico do Facho", "Porto Moniz Harbour", "32.7412° N · 16.6756° W", "Crossing the Atlantic"])
    assert m["CHAPTER I · BY AIR"] == 0 and m["Pico do Facho"] == 1 and m["Porto Moniz Harbour"] == 2 and m["32.7412° N · 16.6756° W"] == 4
    assert m["Crossing the Atlantic"] is None
    res = qv.check_safe_text([], unread=[("Crossing the Atlantic", 30.0)])
    assert res.status is Status.WARN and res.timestamps == [30.0]


def test_the_real_cards_and_lower_thirds_sit_inside_the_safe_area(tmp_path):
    from src.render import titles
    area = qv.SafeArea()
    long_title = "An Extraordinarily Long Chapter Title That Should Shrink To Fit"
    pngs = [titles.render_title_card("A MEMOIR IN NINE CHAPTERS", "Forty", "Madeira, Portugal · May 2025", tmp_path / "t.png", background="black"),
            titles.render_end_card("Thank you for every frame", ["Photographs by Jon & Elin · São Vicente · May 2025"], tmp_path / "e.png",
                                   kicker="FOR ELIN", background="black"),
            titles.render_lower_third("CHAPTER VII", long_title, "Machico · Iron-Rich Waters", tmp_path / "l.png")]
    items = [(p.stem, tuple(map(float, qv.text_bbox_png(p))), qv.PNG_TOL_PX, 0.0) for p in pngs]
    assert qv.check_safe_text(items).status is Status.PASS
