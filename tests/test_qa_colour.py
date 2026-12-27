"""Film QA, colour checks (C8): clipped highlights, crushed blacks, skin tones, white-balance outliers and colour jumps at
hard cuts, each on synthetic frames, plus the decode (BT.709 limited range to full-range RGB) and the cut list of the
timeline."""

import subprocess

import numpy as np
import pytest

from qa_fixtures import FFMPEG, mk_shot
from src.core.models import Chapter, MediaType, NarrativeStoryboard, TimelineClip
from src.director import layout as L
from src.qa import colour as qc
from src.qa import visual as qv
from src.qa.results import Status
from src.qa.timeline import Cut, Span, build_timeline
from src.qa.vision import Face

H, W = 270, 480
SKIN = (222, 170, 140)            # a light skin tone: hue about 117 degrees on the vectorscope
SKIN_BLUE = (150, 170, 225)       # the same face with a strong blue shift


def flat(rgb, h=H, w=W):
    return np.full((h, w, 3), rgb, dtype=np.uint8)


def scene(seed=0):
    """A mid-tone frame with some texture, no clipping, no crushing, no neutral patch and no skin."""
    rng = np.random.default_rng(seed)
    base = np.array([90, 120, 70], dtype=np.float64)
    img = base + rng.normal(0, 12, (H, W, 3))
    return np.clip(img, 20, 200).astype(np.uint8)


def paint(img, x0, y0, x1, y1, rgb):
    out = img.copy()
    out[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)] = rgb
    return out


def neutral_scene(cast=(1.0, 1.0, 1.0), seed=0):
    """A grey wall (a quarter of the frame) against red earth, lit with a colour cast (per-channel gain)."""
    img = np.clip(np.array([160.0, 80.0, 40.0]) + np.random.default_rng(seed).normal(0, 10, (H, W, 3)), 0, 255)
    img[: H // 2, : W // 2] = 150 + np.random.default_rng(seed).normal(0, 3, (H // 2, W // 2, 1))   # a neutral wall, a quarter of the frame
    img = img * np.array(cast)
    return np.clip(img, 0, 250).astype(np.uint8)


def shots(n, t0=0.0, dur=4.0, chapter="ch1"):
    out = []
    for i in range(n):
        s = mk_shot(i, t0 + i * dur, dur)
        s.chapter_id = chapter
        out.append(s)
    return out


def face_at(x=0.4, y=0.3, w=0.2, h=0.36, conf=0.9):
    return Face((x, y, w, h), 0.0, conf)


# ============================================================================== decode and spaces

def test_lab_of_white_black_and_grey():
    lab = qc.rgb_to_lab(np.array([[255, 255, 255], [0, 0, 0], [128, 128, 128]], dtype=np.uint8))
    assert lab[0] == pytest.approx([100.0, 0.0, 0.0], abs=0.1)
    assert lab[1] == pytest.approx([0.0, 0.0, 0.0], abs=0.1)
    assert lab[2][0] == pytest.approx(53.6, abs=0.3) and abs(lab[2][1]) < 0.1 and abs(lab[2][2]) < 0.1
    red = qc.rgb_to_lab(np.array([255, 0, 0]))
    assert red[1] > 70 and red[2] > 50


def test_vectorscope_angle_puts_skin_on_the_skin_line():
    c = qc.ycbcr(np.array(SKIN))
    angle, chroma = qc.vector_angle_chroma(c[1], c[2])
    assert 105 < angle < 130 and 0.06 < chroma < 0.2
    blue = qc.ycbcr(np.array(SKIN_BLUE))
    assert abs(qc.vector_angle_chroma(blue[1], blue[2])[0] - 123) > 60


def test_the_decode_of_a_limited_range_master_gives_full_range_rgb(tmp_path):
    """White at 235 decodes to 255 and black at 16 to 0, so a clipped pixel in the master reads as 255 here. The frame comes
    from one decode that also writes the JPEG Vision reads."""
    src = tmp_path / "bars.mp4"
    subprocess.run([FFMPEG, "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=192x64:r=10:d=1,drawbox=x=64:w=64:h=64:c=white:t=fill,"
                    "drawbox=x=128:w=64:h=64:c=0x808080:t=fill,format=yuv420p", "-c:v", "libx264", "-colorspace", "bt709", "-color_primaries", "bt709",
                    "-color_trc", "bt709", "-color_range", "tv", str(src)], check=True)
    out = qv.grab_frames(src, [0.3], tmp_path / "f", width=192, workers=1, png_too=True)
    assert out[0] is not None and out[0].suffix == ".jpg" and out[0].with_suffix(".png").exists()
    rgb = qc.load_rgb(out[0].with_suffix(".png"))
    assert rgb[32, 32].tolist() == [0, 0, 0] and min(rgb[32, 96]) >= 252
    assert all(abs(int(v) - 128) <= 4 for v in rgb[32, 160])
    m = qc.measure_frame(rgb)
    assert m.clip == pytest.approx(1 / 3, abs=0.02) and m.crush == pytest.approx(1 / 3, abs=0.02)


def test_the_timeline_lists_hard_cuts_between_shots_only():
    def clip(i, **kw):
        return TimelineClip(clip_id=f"c{i}", asset_id=f"a{i}", source_path=f"/nowhere/{i}.jpg", media_type=MediaType.PHOTO, duration_sec=3.0, **kw)

    ch = Chapter(chapter_id="ch1", title="One", location_name="x", clips=[clip(0), clip(1, transition_in="cut"), clip(2, transition_in="dissolve"), clip(3, transition_in="cut")])
    sb = NarrativeStoryboard(title="t", theme="", user_prompt="", chapters=[ch])
    L.apply_layout(sb)
    tl = build_timeline(sb)
    assert [(c.before, c.after) for c in tl.cuts] == [(0, 1), (2, 3)]
    assert tl.cuts[0].t == pytest.approx(tl.shots[1].start)
    assert tl.cuts[1].t == pytest.approx(tl.shots[3].start)


# ================================================================================ clipped highlights

def test_a_clipped_patch_warns_and_names_the_shot():
    ss = shots(3)
    meas = {0: qc.measure_frame(scene(0)), 1: qc.measure_frame(paint(scene(1), 0.0, 0.0, 0.5, 0.5, (255, 255, 255))), 2: qc.measure_frame(scene(2))}
    res = qc.check_clipped(ss, meas)
    assert res.status is Status.WARN and "clip_1" in res.detail and res.timestamps == [ss[1].mid]
    assert res.data["flagged"][0]["clip_id"] == "clip_1" and res.data["flagged"][0]["clip"] == pytest.approx(0.25, abs=0.01)
    assert qc.check_clipped([ss[0], ss[2]], {0: meas[0], 2: meas[2]}).status is Status.PASS


def test_near_white_counts_and_a_small_highlight_does_not():
    near = qc.measure_frame(paint(scene(), 0, 0, 0.5, 0.5, (252, 251, 250)))
    assert near.clip == pytest.approx(0.25, abs=0.01)
    small = qc.measure_frame(paint(scene(), 0, 0, 0.1, 0.1, (255, 255, 255)))     # a sun disc: 1 percent
    assert small.clip < qc.CLIP_WARN
    assert qc.check_clipped(shots(1), {0: small}).status is Status.PASS


def test_a_frame_that_is_nearly_all_white_fails():
    res = qc.check_clipped(shots(1), {0: qc.measure_frame(flat((255, 255, 255)))})
    assert res.status is Status.FAIL


# ==================================================================================== crushed blacks

def test_a_crushed_patch_warns():
    ss = shots(2)
    meas = {0: qc.measure_frame(scene()), 1: qc.measure_frame(paint(scene(), 0.0, 0.5, 1.0, 1.0, (0, 0, 0)))}
    res = qc.check_crushed(ss, meas)
    assert res.status is Status.WARN and "clip_1" in res.detail and res.data["flagged"][0]["crush"] == pytest.approx(0.5, abs=0.02)


def test_black_inside_a_dip_or_card_is_not_crushed():
    ss = shots(1)
    dark = {0: qc.measure_frame(flat((0, 0, 0)))}
    assert qc.check_crushed(ss, dark).status is Status.FAIL                                  # an all-black frame outside any dip
    assert qc.check_crushed(ss, dark, excused=[(ss[0].mid - 1, ss[0].mid + 1)]).status is Status.PASS


def test_the_blur_fill_of_a_pillarboxed_shot_is_not_measured():
    img = flat((90, 120, 70))
    img[:, : int(0.3 * W)] = 0
    img[:, int(0.7 * W):] = 0                         # black fill beside a 40 percent wide picture
    assert qc.measure_frame(img).crush == pytest.approx(0.6, abs=0.01)
    assert qc.measure_frame(img, fit_px=int(0.4 * 1920)).crush < 0.01


def test_the_qa_timeline_excuses_dips_in_the_picture_stage():
    from src.qa.timeline import Timeline

    tl = Timeline(100.0, shots(1), [Span("dip", 1.0, 3.0)], [], [], [], {})
    assert any(a <= 2.0 <= b for a, b in qv.expected_black_spans(tl))


# ======================================================================================= skin tones

def face_frame(rgb, seed=0):
    return paint(scene(seed), 0.4, 0.3, 0.6, 0.66, rgb)      # the rectangle the injected Face points at (origin top left here)


def face_box_for(x0, y0, x1, y1):
    """Vision's normalised box (origin bottom left) of a rectangle given with the origin top left."""
    return Face((x0, 1 - y1, x1 - x0, y1 - y0), 0.0, 0.9)


def test_a_natural_face_passes_and_a_blue_shifted_face_warns():
    box = [face_box_for(0.4, 0.3, 0.6, 0.66)]
    ss = shots(2)
    ok = qc.measure_frame(face_frame(SKIN), box)
    bad = qc.measure_frame(face_frame(SKIN_BLUE), box)
    assert len(ok.faces) == 1 and 100 < ok.faces[0].hue_deg < 135
    res = qc.check_skin(ss, {0: ok, 1: bad})
    assert res.status is Status.WARN and res.data["shots"] == 2
    assert [f["clip_id"] for f in res.data["flagged"]] == ["clip_1"] and "skin hue" in res.detail
    assert qc.check_skin(ss[:1], {0: ok}).status is Status.PASS


def test_a_green_face_and_a_lurid_face_warn_and_a_grey_face_in_a_colour_frame_warns():
    box = [face_box_for(0.4, 0.3, 0.6, 0.66)]
    green = qc.measure_frame(face_frame((150, 200, 130)), box)
    lurid = qc.measure_frame(face_frame((255, 120, 60)), box)
    grey = qc.measure_frame(face_frame((140, 140, 140)), box)
    res = qc.check_skin(shots(3), {0: green, 1: lurid, 2: grey})
    assert res.status is Status.WARN and len(res.data["flagged"]) == 3
    assert "over-saturated" in res.detail and "grey face" in res.detail


def test_a_grey_face_in_a_black_and_white_frame_is_not_flagged():
    box = [face_box_for(0.4, 0.3, 0.6, 0.66)]
    img = np.repeat(scene()[..., :1], 3, axis=2)
    img = paint(img, 0.4, 0.3, 0.6, 0.66, (140, 140, 140))
    assert qc.check_skin(shots(1), {0: qc.measure_frame(img, box)}).status is Status.PASS


def test_tiny_unsure_or_dark_faces_are_not_judged():
    img = face_frame(SKIN_BLUE)
    tiny = Face((0.4, 0.5, 0.03, 0.03), 0.0, 0.9)
    unsure = Face((0.4, 0.04, 0.2, 0.36), 0.0, 0.3)
    assert qc.measure_frame(img, [tiny, unsure]).faces == []
    dark = qc.measure_frame(face_frame((12, 14, 20)), [face_box_for(0.4, 0.3, 0.6, 0.66)])
    assert dark.faces == []
    assert qc.check_skin(shots(1), {0: dark}).status is Status.PASS


def test_one_odd_face_among_people_does_not_flag_the_shot():
    img = paint(face_frame(SKIN), 0.1, 0.3, 0.3, 0.66, SKIN)
    img = paint(img, 0.7, 0.3, 0.9, 0.66, SKIN_BLUE)
    boxes = [face_box_for(0.4, 0.3, 0.6, 0.66), face_box_for(0.1, 0.3, 0.3, 0.66), face_box_for(0.7, 0.3, 0.9, 0.66)]
    m = qc.measure_frame(img, boxes)
    assert len(m.faces) == 3 and qc.check_skin(shots(1), {0: m}).status is Status.PASS


# ================================================================================== white balance

def chapter_of_neutrals(n=7, outlier=None, cast=(1.12, 1.0, 0.86)):
    ss = shots(n)
    meas = {}
    for i, s in enumerate(ss):
        meas[s.index] = qc.measure_frame(neutral_scene(cast if i == outlier else (1.0, 1.0, 1.0), seed=i))
    return ss, meas


def test_the_neutral_of_a_warm_frame_reads_warm():
    flat_m = qc.measure_frame(neutral_scene())
    warm = qc.measure_frame(neutral_scene((1.12, 1.0, 0.86)))
    assert flat_m.neutral is not None and abs(flat_m.neutral[1]) < 3
    assert warm.neutral[1] - flat_m.neutral[1] > 9


def test_a_warm_outlier_in_a_chapter_of_neutrals_is_flagged():
    ss, meas = chapter_of_neutrals(outlier=3)
    res = qc.check_white_balance(ss, meas)
    assert res.status is Status.WARN and [f["clip_id"] for f in res.data["flagged"]] == ["clip_3"]
    assert "warmer" in res.detail and "ch1" in res.detail and res.timestamps == [ss[3].mid]
    assert res.data["flagged"][0]["db"] > 9
    clean, cmeas = chapter_of_neutrals()
    assert qc.check_white_balance(clean, cmeas).status is Status.PASS


def test_a_cool_outlier_reads_cooler_and_a_small_chapter_is_not_judged():
    ss, meas = chapter_of_neutrals(outlier=2, cast=(1.0, 1.0, 1.35))
    res = qc.check_white_balance(ss, meas)
    assert res.status is Status.WARN and "cooler" in res.detail
    small, smeas = chapter_of_neutrals(n=4, outlier=2)
    assert qc.check_white_balance(small, smeas).status is Status.PASS and qc.check_white_balance(small, smeas).data["shots"] == 0


def test_a_chapter_that_is_warm_throughout_has_no_outlier():
    ss, meas = chapter_of_neutrals(n=6)
    warm = {i: qc.measure_frame(neutral_scene((1.12, 1.0, 0.86), seed=i)) for i in range(6)}
    assert qc.check_white_balance(ss, warm).status is Status.PASS


def test_a_frame_with_no_neutral_is_not_judged():
    sea = qc.measure_frame(flat((20, 80, 200)))
    assert sea.neutral is None
    ss, meas = chapter_of_neutrals(n=6)
    meas[2] = sea
    assert qc.check_white_balance(ss, meas).data["shots"] == 5


def test_cold_open_and_reprise_are_judged_as_groups_of_their_own():
    ss = []
    for i in range(6):
        s = mk_shot(i, i * 4.0, 4.0, section="cold_open")
        ss.append(s)
    meas = {s.index: qc.measure_frame(neutral_scene(seed=s.index)) for s in ss}
    meas[4] = qc.measure_frame(neutral_scene((1.12, 1.0, 0.86), seed=4))
    res = qc.check_white_balance(ss, meas)
    assert res.status is Status.WARN and "cold_open" in res.detail


# ===================================================================================== colour jumps

def cut_pair(a, b):
    return qc.measure_frame(a), qc.measure_frame(b)


def test_a_cut_between_two_very_different_colours_in_one_scene_warns():
    ss = shots(2)
    cuts = [Cut(4.0, 0, 1)]
    frames = {0: cut_pair(flat((200, 120, 60)), flat((60, 110, 200)))}
    res = qc.check_cuts(ss, frames, cuts, {0: 0.3})
    assert res.status is Status.WARN and "clip_0 to clip_1" in res.detail and res.timestamps == [4.0]
    assert res.data["flagged"][0]["delta_e"] > 50 and res.data["judged"] == 1
    same = {0: cut_pair(flat((200, 120, 60)), flat((205, 122, 58)))}
    assert qc.check_cuts(ss, same, cuts, {0: 0.3}).status is Status.PASS


def test_a_change_of_scene_is_an_intended_change_and_is_not_judged():
    ss = shots(2)
    cuts = [Cut(4.0, 0, 1)]
    frames = {0: cut_pair(flat((200, 120, 60)), flat((60, 110, 200)))}
    res = qc.check_cuts(ss, frames, cuts, {0: 0.95}, {0: 4000.0})
    assert res.status is Status.PASS and res.data["judged"] == 0
    assert qc.check_cuts(ss, frames, cuts, {0: None}, {0: None}).data["judged"] == 0
    assert qc.check_cuts(ss, frames, cuts, {0: 0.85}, {0: 30.0}).status is Status.WARN       # shot half a minute apart: one scene
    assert qc.check_cuts(ss, frames, cuts, {0: 0.95}, {0: 400.0}).status is Status.PASS
    assert qc.check_cuts(ss, frames, cuts, {0: 1.05}, {0: 30.0}).status is Status.PASS       # close in time but unrelated subjects
    assert qc.check_cuts(ss, frames, cuts, {0: 0.8}, {0: 30.0}).status is Status.WARN


def test_only_the_worst_ten_jumps_are_listed():
    ss = shots(14)
    cuts = [Cut(4.0 * (i + 1), i, i + 1) for i in range(13)]
    frames = {i: cut_pair(flat((100, 100, 100)), flat((100 + 8 * (i + 2), 100, 100 - 5 * (i + 2)))) for i in range(13)}
    res = qc.check_cuts(ss, frames, cuts, {i: 0.2 for i in range(13)})
    assert res.status is Status.WARN and len(res.data["flagged"]) == qc.JUMP_LISTED
    deltas = [f["delta_e"] for f in res.data["flagged"]]
    assert deltas == sorted(deltas, reverse=True) and "not listed" in res.detail and res.data["over_threshold"] > qc.JUMP_LISTED
