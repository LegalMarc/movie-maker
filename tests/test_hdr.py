"""Tests for the HDR output (O2): src/render/hdr.py and its use in the registry, the filters, the assembler, the delivery preset and the QA.

The output is HLG on BT.2020, graded from the same working space as the SDR master. The tests check the transform maths (round trip with
the HLG input, agreement with the SDR render below the shoulder's knee), graphics white, the manifest switch, that every key and file name
separates the outputs while the SDR ones did not move, and the tags of real encodes with ffprobe.
"""
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.core.manifest import ProjectManifest
from src.qa import hdr as qhdr
from src.qa import film_qa
from src.render import color, delivery as D, framing, hdr, intermediate, joins, mezzanine, working as W
from src.render.assembler import VideoAssembler, hdr_master_args


def _run(*args, stdin=None):
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", *args], input=stdin, capture_output=True)
    assert r.returncode == 0, r.stderr.decode()
    return r.stdout


def _probe(path, entries="codec_name,profile,pix_fmt,color_range,color_space,color_transfer,color_primaries,codec_tag_string"):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", f"stream={entries}", "-of", "json", str(path)],
                       capture_output=True, text=True)
    return json.loads(r.stdout)["streams"][0]


HLG_TAGS = {"color_primaries": "bt2020", "color_transfer": "arib-std-b67", "color_space": "bt2020nc"}


# ``small_luts`` (small tables in a temporary folder, caches reset) is a fixture of tests/conftest.py


# ------------------------------------------------------------------ the registry

def test_the_hlg_output_is_registered_next_to_sdr():
    assert list(W.OUTPUTS) == ["sdr709", "hlg2020"]
    sdr, h = W.OUTPUTS["sdr709"], W.OUTPUTS["hlg2020"]
    assert not sdr.hdr and h.hdr
    assert sdr.tags == W.SDR_TAGS and (h.tags.primaries, h.tags.trc, h.tags.colorspace) == ("bt2020", "arib-std-b67", "bt2020nc")
    assert sdr.lattice is None and sdr.fingerprint is None and h.lattice is not None and h.fingerprint is not None


def test_each_output_has_a_lattice_and_the_hdr_one_a_graphics_table():
    sdr, h = color.lut_paths(), color.lut_paths(output="hlg2020")
    assert sdr[color.IN_HLG_LUT] == h[color.IN_HLG_LUT] and sdr[color.IN_SDR_LUT] == h[color.IN_SDR_LUT], "the input tables are shared"
    assert color.GFX_LUT not in sdr and color.GFX_LUT in h
    assert sdr[color.GRADE_LUT] != h[color.GRADE_LUT] and "hlg2020" in h[color.GRADE_LUT].name and "sdr709" in sdr[color.GRADE_LUT].name
    # a mood is one more lattice of each output
    from src.render import mood as M
    m = M.resolve(M.MoodSpec(name="golden"))
    assert color.lut_paths(mood=m, output="hlg2020")[color.GRADE_LUT] != h[color.GRADE_LUT]


def test_the_filter_before_the_second_lut_is_the_same_for_both_outputs_and_the_tail_carries_the_tags():
    f_sdr = color.video_grade_filter(True, (64, 36), pix_fmt="yuv422p10le", build_files=False)
    f_hdr = color.video_grade_filter(True, (64, 36), pix_fmt="yuv422p10le", build_files=False, output="hlg2020")
    assert f_sdr[:f_sdr.rindex("lut3d")] == f_hdr[:f_hdr.rindex("lut3d")], "scale, input table and shaper are the same text for every output"
    assert f_sdr.endswith("out_color_matrix=bt709:out_range=tv,format=yuv422p10le,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv")
    assert f_hdr.endswith("out_color_matrix=bt2020:out_range=tv,format=yuv422p10le,"
                          "setparams=colorspace=bt2020nc:color_primaries=bt2020:color_trc=arib-std-b67:range=tv")


# ------------------------------------------------------------------ the transform

def test_hlg_output_is_the_exact_inverse_of_the_hlg_input_transform():
    rng = np.random.default_rng(3)
    sig = rng.random((20000, 3))
    assert np.abs(hdr.display_to_hlg(hdr.hlg_to_display(sig)) - sig).max() < 1e-6
    # and it is the working-space inverse too: working_to_hlg undoes hlg_to_working with the exposure scale in between
    assert np.abs(W.working_to_hlg(W.hlg_to_working(sig)) - sig).max() < 1e-6
    assert np.allclose(hdr.hlg_to_display(sig) * W.HLG_TO_WORKING, W.hlg_to_working(sig))


def test_a_source_hlg_signal_passes_through_untouched_in_level_with_no_look():
    """Take the grade's exposure away (``PASSTHROUGH_GAIN``) and the look off: the HDR picture state and encode return the camera's own
    signal, up to the shoulder's knee (above it the shoulder rolls highlights off on purpose)."""
    sig = np.linspace(0.04, 0.55, 40)[:, None] * np.ones(3)
    out = hdr.encode(hdr.picture(W.hlg_to_working(sig), gain=hdr.PASSTHROUGH_GAIN, peak=hdr.PEAK_REL))
    assert np.abs(out - sig).max() < 2e-4
    coloured = np.array([[0.30, 0.45, 0.20], [0.5, 0.35, 0.4], [0.2, 0.2, 0.5]])
    assert np.abs(hdr.encode(hdr.picture(W.hlg_to_working(coloured), gain=hdr.PASSTHROUGH_GAIN, peak=hdr.PEAK_REL)) - coloured).max() < 5e-3, "colours inside Rec.709"


def test_hdr_light_equals_sdr_light_below_the_knee_and_goes_beyond_above_it():
    from src.render import color as C
    w = np.array([[v, v, v] for v in (0.01, 0.05, 0.1, 0.18, 0.25)])      # grade gain 1.5 puts these below the knee (0.5)
    sdr_lin = C.sdr_picture(w) ** 2.2
    hdr_lin = hdr.picture(w) ** 2.2
    assert np.abs(sdr_lin - hdr_lin).max() < 1e-9
    bright = np.array([[v, v, v] for v in (0.6, 1.0, 1.9)])
    assert (hdr.picture(bright)[:, 1] ** 2.2 > C.sdr_picture(bright)[:, 1] ** 2.2 + 0.03).all(), "highlights the SDR render folds away keep their range"
    assert (hdr.picture(bright) ** 2.2).max() <= hdr.GRADE_PEAK + 1e-9, "the grade ends where the lifted picture reaches 1000 nits"
    assert abs(hdr.GRADE_PEAK * hdr.DIFFUSE_LIFT - hdr.PEAK_REL) < 1e-12


def test_the_hdr_lattice_grades_the_sdr_range_like_the_sdr_lattice():
    """Inside the SDR range the HDR master carries the SDR master's picture: the same look, mood included, on the same values, lifted in
    exposure by the one deliberate factor (``hdr.DIFFUSE_LIFT``, diffuse white at 203 nits)."""
    from src.render import mood as M
    rng = np.random.default_rng(5)
    w = rng.random((4000, 3)) * 0.30            # below the knee after the render gain
    e = W.encode(w)
    for mood in (None, M.resolve(M.MoodSpec(name="golden"))):
        sdr = color.lattice_transform(e, mood)                                  # gamma 2.2 Rec.709 picture
        sig = hdr.lattice(e, mood)                                              # HLG
        light = (hdr.hlg_to_display(sig) / hdr.SDR_WHITE_REL / hdr.DIFFUSE_LIFT) @ W.M_2020_TO_709.T      # back to Rec.709 light, lift taken off, SDR white = 1
        assert np.abs(np.clip(light, 0, None) ** (1 / 2.2) - sdr).max() < 6e-3


def test_extended_leaves_values_inside_the_sdr_range_alone_and_keeps_highlight_hue():
    f = color.atlantic_look
    v = np.random.default_rng(1).random((500, 3))
    assert np.allclose(hdr.extended(f, v), f(v))
    hi = np.array([[1.8, 1.0, 0.5]])
    out = hdr.extended(f, hi)
    assert np.allclose(out / out.max(), f(hi / 1.8) / f(hi / 1.8).max()) and out.max() > 1.5, "graded for hue at diffuse level, brightness kept"


# ------------------------------------------------------------------ graphics white

def test_graphics_white_is_203_nits_not_the_peak():
    white = hdr.graphics(np.array([1.0, 1.0, 1.0]))
    assert np.allclose(white, 0.75, atol=2e-3), "HLG signal 0.75 is BT.2408's 203 nit reference white"
    nits = hdr.hlg_to_display(white) * hdr.PEAK_NITS
    assert np.allclose(nits, hdr.GRAPHICS_WHITE_NITS, rtol=2e-3)
    assert np.allclose(hdr.graphics(np.zeros(3)), 0.0) and (hdr.graphics(np.linspace(0, 1, 11)[:, None] * np.ones(3)) <= 0.7501).all()
    assert hdr.GRAPHICS_WHITE_NITS < hdr.PEAK_NITS / 4


def test_a_white_png_through_the_graphics_filter_lands_at_graphics_white(small_luts, tmp_path):
    png = tmp_path / "w.png"
    Image.new("RGB", (64, 36), (255, 255, 255)).save(png)
    filt = color.graphics_filter("hlg2020", "yuv422p10le")
    raw = _run("-i", str(png), "-vf", filt, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "yuv422p10le", "-")
    y = np.frombuffer(raw, dtype="<u2")[:64 * 36].mean()
    assert abs((y - 64) / 876 - 0.75) < 0.006, f"limited range Y {y} is HLG signal {(y - 64) / 876:.3f}"


def test_the_assembler_renders_a_card_with_its_text_at_graphics_white(small_luts, tmp_path):
    asm = VideoAssembler(tmp_path / "cache", tmp_path / "out", width=640, height=360, output="hlg2020")
    card = asm.render_card("end", {"title": "THE END", "subtitle": "a film"}, 2.0)
    assert {k: _probe(card)[k] for k in HLG_TAGS} == HLG_TAGS and _probe(card)["pix_fmt"] == "yuv422p10le"
    raw = _run("-i", str(card), "-vf", "select=eq(n\\,45)", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "yuv422p10le", "-")
    y = np.frombuffer(raw, dtype="<u2")[:640 * 360]
    peak = (np.percentile(y, 99.99) - 64) / 876
    assert 0.70 < peak < 0.78, f"card text peaks at signal {peak:.3f}, not near 1.0"


# ------------------------------------------------------------------ manifest

def test_outputs_default_is_an_sdr_master_with_an_hdr_master_beside_it_at_4k():
    m = ProjectManifest(title="t")
    assert m.outputs == ["sdr709", "hlg2020"] and m.hdr_outputs() == ["hlg2020"] and tuple(m.resolution) == (3840, 2160)
    assert "outputs" not in m.model_dump() and "outputs" not in m.model_dump(mode="json"), "the default dumps without the line, as every manifest hash saw it"
    from src.render import render_run as RR
    assert RR.render_stages(m) == RR.HDR_RENDER_STAGES
    sdr_only = ProjectManifest(title="t", outputs=["sdr709"], resolution=[1920, 1080])
    assert sdr_only.hdr_outputs() == [] and sdr_only.model_dump()["outputs"] == ["sdr709"] and tuple(sdr_only.resolution) == (1920, 1080)
    assert RR.render_stages(sdr_only) == RR.RENDER_STAGES and RR.render_stages(None) == RR.RENDER_STAGES


def test_outputs_switch_adds_the_hdr_master_and_stages():
    m = ProjectManifest(title="t", outputs=["hlg2020", "sdr709", "hlg2020"])
    assert m.outputs == ["sdr709", "hlg2020"] and m.hdr_outputs() == ["hlg2020"]
    from src.render import render_run as RR
    stages = RR.render_stages(m)
    assert stages[:7] == RR.RENDER_STAGES[:7] and stages[7:10] == ["picture_hdr", "encode_hdr", "film_qa"] and "film_qa_hdr" in stages
    with pytest.raises(ValueError, match="sdr709"):
        ProjectManifest(title="t", outputs=["hlg2020"])
    with pytest.raises(ValueError, match="unknown output"):
        ProjectManifest(title="t", outputs=["sdr709", "pq9000"])


def test_the_outputs_setting_does_not_re_plan(tmp_path):
    """`outputs:` joins the render's HDR stages as a component of its own when it is not the default, and is left out of the hashes the plan,
    score and audio use."""
    from src.render import checkpoint as CK
    seen = {}
    for name, out in (("sdr", "outputs: [sdr709]\n"), ("hdr", "outputs: [sdr709, hlg2020]\n"), ("default", "")):
        (tmp_path / "story.yaml").write_text("title: T\nproject_id: p\n" + out)
        inputs = CK.project_inputs(ProjectManifest.load(tmp_path))
        seen[name] = ("outputs" in inputs, {k: v for k, v in inputs.items() if k != "outputs"})
    assert seen["sdr"][0] and not seen["hdr"][0] and not seen["default"][0], "only a non-default outputs line is a component of the picture stages"
    assert seen["sdr"][1] == seen["hdr"][1] == seen["default"][1], "and none of them moves the plan's inputs"


# ------------------------------------------------------------------ keys separate per output

def test_sdr_names_and_fingerprints_did_not_move():
    assert color.output_fingerprint("atlantic", "sdr709") == color.look_fingerprint("atlantic")
    assert color.output_fingerprint("atlantic", "hlg2020") != color.look_fingerprint("atlantic")
    assert intermediate.codec_id(1080).count(":") == 2 and intermediate.codec_id(1080, "hlg2020") == intermediate.codec_id(1080) + ":hlg2020"
    assert "hlg2020" not in color.lut_paths()[color.GRADE_LUT].name


def test_the_hdr_fingerprint_follows_the_code_that_makes_the_pixels(monkeypatch):
    before = hdr.fingerprint()
    hdr.fingerprint.cache_clear()
    monkeypatch.setattr(hdr, "KNEE", 0.4)
    assert hdr.fingerprint() != before
    monkeypatch.undo()
    hdr.fingerprint.cache_clear()
    assert hdr.fingerprint() == before


def test_keys_of_every_cached_file_separate_the_outputs(tmp_path):
    from src.core.models import MediaType, TimelineClip
    sdr = VideoAssembler(tmp_path / "c", tmp_path / "o", width=640, height=360)
    h = VideoAssembler(tmp_path / "c", tmp_path / "o", width=640, height=360, output="hlg2020")
    still = tmp_path / "s.jpg"
    Image.new("RGB", (64, 48), (90, 120, 150)).save(still)
    clip = TimelineClip(clip_id="s1", asset_id="s1", source_path=str(still), media_type=MediaType.PHOTO, duration_sec=2.0)
    assert sdr.clip_key(clip) != h.clip_key(clip)
    assert sdr.card_path("end", {"title": "x"}, 2.0) != h.card_path("end", {"title": "x"}, 2.0)
    src = tmp_path / "v.mp4"
    _run("-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=3", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src))
    vclip = TimelineClip(clip_id="v1", asset_id="v1", source_path=str(src), media_type=MediaType.VIDEO, duration_sec=1.0, source_in_sec=0.5)
    assert sdr.clip_key(vclip) != h.clip_key(vclip)
    assert sdr.mezz_plan(vclip)[0] != h.mezz_plan(vclip)[0], "separate mezzanine families"
    # join groups: the same members at the same size are two files, one per output
    from src.render.transitions import Segment, Transition
    seg = [Segment(Path(f"/x/s{i}.mov"), 1.0, "shot", "c1") for i in range(3)]
    g = joins.build_groups(seg, [Transition("cut", 0.0)] * 2)[0]
    a = joins.group_key(g, size=(640, 360), render_version=4, finishing=None, codec_id=intermediate.codec_id(360))
    b = joins.group_key(g, size=(640, 360), render_version=4, finishing=None, codec_id=intermediate.codec_id(360, "hlg2020"))
    assert a != b


def test_cleanup_names_the_hdr_shots_of_a_project_that_asks_for_them(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from src.core import cleanup as CL, config
    from src.core.models import Chapter, MediaType, NarrativeStoryboard, TimelineClip
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    still = tmp_path / "s.jpg"
    Image.new("RGB", (64, 48), (90, 120, 150)).save(still)
    proj = tmp_path / "projects" / "demo"
    proj.mkdir(parents=True)
    (proj / "story.yaml").write_text("title: Demo\nproject_id: demo\nchapters: []\ncorrection: {enabled: false}\noutputs: [sdr709, hlg2020]\n")
    clip = TimelineClip(clip_id="k1", asset_id="k1", source_path=str(still), media_type=MediaType.PHOTO, duration_sec=2.0)
    sb = NarrativeStoryboard(title="t", theme="t", user_prompt="t", chapters=[Chapter(chapter_id="c1", title="a", location_name="a", clips=[clip])])
    sbp = tmp_path / "demo_v1.storyboard.json"
    sbp.write_text(sb.model_dump_json())
    refs = CL.References()
    CL._add_storyboard_refs(refs, sbp, proj, SimpleNamespace)
    sdr = VideoAssembler(tmp_path / "c", tmp_path / "o", width=sb.width, height=sb.height)
    h = VideoAssembler(tmp_path / "c", tmp_path / "o", width=sb.width, height=sb.height, output="hlg2020")
    want = {f"k1_{sdr.clip_key(clip)}.mov", f"k1_{h.clip_key(clip)}.mov"}
    assert want <= refs.clip_files and len(want) == 2


# ------------------------------------------------------------------ real encodes

def _hlg_source(path, seconds=3):
    """A short 10-bit HEVC clip tagged HLG on BT.2020 (a stand-in for an iPhone video)."""
    _run("-f", "lavfi", "-i", f"testsrc2=s=320x180:r=30:d={seconds}", "-vf", "format=yuv420p10le,setparams=colorspace=bt2020nc:color_primaries=bt2020:"
         "color_trc=arib-std-b67:range=tv", "-c:v", "libx265", "-x265-params", "log-level=error", "-pix_fmt", "yuv420p10le", "-tag:v", "hvc1", str(path))


def test_the_assembler_makes_hdr_shots_from_video_stills_and_portrait_video(small_luts, tmp_path):
    from src.core.models import MediaType, TimelineClip
    src = tmp_path / "v.mov"
    _hlg_source(src)
    portrait = tmp_path / "p.mov"
    _run("-f", "lavfi", "-i", "testsrc2=s=108x192:r=30:d=3", "-vf", "format=yuv420p10le,setparams=colorspace=bt2020nc:color_primaries=bt2020:"
         "color_trc=arib-std-b67:range=tv", "-c:v", "libx265", "-x265-params", "log-level=error", "-pix_fmt", "yuv420p10le", str(portrait))
    still = tmp_path / "s.png"
    ramp = np.tile(np.linspace(0, 255, 1600).astype(np.uint8), (900, 1))
    Image.fromarray(np.stack([ramp, ramp, ramp], -1)).save(still)
    asm = VideoAssembler(tmp_path / "cache", tmp_path / "out", width=640, height=360, output="hlg2020")
    clips = [TimelineClip(clip_id="v1", asset_id="v1", source_path=str(src), media_type=MediaType.VIDEO, duration_sec=1.0, source_in_sec=0.5),
             TimelineClip(clip_id="p1", asset_id="p1", source_path=str(portrait), media_type=MediaType.VIDEO, duration_sec=1.0, source_in_sec=0.5),
             TimelineClip(clip_id="s1", asset_id="s1", source_path=str(still), media_type=MediaType.PHOTO, duration_sec=2.0)]
    for c in clips:
        out = asm.render_clip(c)
        p = _probe(out)
        assert out.suffix == ".mov" and p["pix_fmt"] == "yuv422p10le" and p["color_range"] == "tv", c.clip_id
        assert {k: p[k] for k in HLG_TAGS} == HLG_TAGS, c.clip_id


def test_hdr_stills_keep_more_than_256_levels_in_a_smooth_ramp(small_luts, tmp_path):
    """The Ken Burns renderer of an HDR master resamples 16 bit values: a sky gradient is not rounded to 8 bits on the way to the encoder."""
    ramp = np.tile(np.linspace(0.30, 0.45, 1200), (700, 1))
    arr = np.rint(np.stack([ramp] * 3, -1) * 65535).astype(np.uint16)
    out = tmp_path / "k.mov"
    codec = intermediate.select(360, "hlg2020")
    s = framing.Rect(0, 0, 1200, 675)
    framing.render_ken_burns_hdr(arr, s, s, 1.0, 10, 640, 360, out, tags=codec.tags, codec_args=codec.encode_args(), pix_fmt=codec.pix_fmt)
    raw = _run("-i", str(out), "-vf", "select=eq(n\\,3),crop=640:1:0:100", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "yuv422p10le", "-")
    y = np.frombuffer(raw, dtype="<u2")[:640]
    steps = np.unique(y).size
    assert steps > 60, f"{steps} distinct 10-bit levels across the ramp"          # the 0.15 signal span has about 130 10-bit codes
    assert {k: _probe(out)[k] for k in HLG_TAGS} == HLG_TAGS


def test_portrait_fill_10bit_runs_and_stays_10bit():
    g = framing.portrait_video_fill_filter_10bit(640, 360, "g", "pf")
    out = _run("-f", "lavfi", "-i", "testsrc2=s=108x192:r=30:d=0.3", "-filter_complex", f"[0:v]format=yuv420p10le[g];{g}", "-map", "[pf]", "-frames:v", "1",
               "-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-")
    assert len(out) == 640 * 360 * 3        # 10-bit samples are two bytes: w*h*1.5*2


def _sdr_master_with_audio(path, seconds=4):
    _run("-f", "lavfi", "-i", f"testsrc2=s=320x180:r=30:d={seconds}", "-f", "lavfi", "-i", f"sine=f=440:d={seconds}:sample_rate=48000",
         "-vf", "format=yuv420p,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-c:a", "aac", "-shortest", str(path))


def _hdr_master_with_audio(path, seconds=4):
    args = ["-f", "lavfi", "-i", f"testsrc2=s=320x180:r=30:d={seconds}", "-f", "lavfi", "-i", f"sine=f=440:d={seconds}:sample_rate=48000",
            "-vf", "format=yuv420p10le", *hdr_master_args(320, 180, 30), "-c:a", "aac", "-shortest", str(path)]
    _run(*args)


def test_the_hdr_master_encode_is_hevc_main10_tagged_hlg(tmp_path):
    m = tmp_path / "movie.hdr.mp4"
    _hdr_master_with_audio(m)
    p = _probe(m)
    assert (p["codec_name"], p["profile"], p["pix_fmt"], p["codec_tag_string"]) == ("hevc", "Main 10", "yuv420p10le", "hvc1")
    assert {k: p[k] for k in HLG_TAGS} == HLG_TAGS and p["color_range"] == "tv"


def test_appletv_hdr_preset_reads_the_hdr_master_and_keeps_the_tags(tmp_path):
    sdr, h = tmp_path / "movie.mp4", tmp_path / "movie.hdr.mp4"
    _sdr_master_with_audio(sdr)
    _hdr_master_with_audio(h)
    res = D.deliver(sdr, ["appletv-hdr"], say=lambda m: None)[0]
    out = Path(res["output"])
    assert out.name == "movie.appletv-hdr.mp4"
    p = _probe(out)
    assert (p["codec_name"], p["profile"], p["pix_fmt"], p["codec_tag_string"]) == ("hevc", "Main 10", "yuv420p10le", "hvc1")
    assert {k: p[k] for k in HLG_TAGS} == HLG_TAGS
    assert res["transfer"] == "arib-std-b67" and abs(res["loudness_I"] + 16.0) <= D.LOUDNESS_TOLERANCE_LU + 0.2 and res["true_peak"] <= -0.95
    assert (res["width"], res["height"]) == (320, 180), "the HDR master's size is kept"


def test_hdr_and_sdr_presets_never_read_the_wrong_master(tmp_path):
    sdr, h = tmp_path / "movie.mp4", tmp_path / "movie.hdr.mp4"
    _sdr_master_with_audio(sdr)
    with pytest.raises(D.DeliveryError, match="HDR master"):
        D.deliver(sdr, ["appletv-hdr"])                 # no HDR master beside it
    _hdr_master_with_audio(h)
    with pytest.raises(D.DeliveryError, match="SDR preset"):
        D.deliver(h, ["youtube-1080"], force=True)      # an SDR file cut from an HLG master is washed out everywhere
    fake = tmp_path / "other.hdr.mp4"
    _sdr_master_with_audio(fake)
    with pytest.raises(D.DeliveryError, match="needs an HDR master"):
        D.deliver(sdr, ["appletv-hdr"], hdr_master=fake, force=True)
    assert not (tmp_path / "movie.appletv-hdr.mp4").exists()


def test_archival_keeps_the_hdr_master_with_the_sdr_one(tmp_path):
    sdr, h = tmp_path / "movie.mp4", tmp_path / "movie.hdr.mp4"
    _sdr_master_with_audio(sdr)
    _hdr_master_with_audio(h)
    D.deliver(sdr, ["archival"], say=lambda m: None)
    arch = tmp_path / "movie.archival"
    assert (arch / "movie.mp4").is_file() and (arch / "movie.hdr.mp4").is_file()
    assert "movie.hdr.mp4" in (arch / "SHA256SUMS").read_text()


# ------------------------------------------------------------------ the QA

def test_the_qa_holds_each_master_to_its_own_output_tags(tmp_path):
    sdr, h = tmp_path / "movie.mp4", tmp_path / "movie.hdr.mp4"
    _sdr_master_with_audio(sdr)
    _hdr_master_with_audio(h)
    assert qhdr.check_output_tags(sdr, "sdr709").status.value == "PASS"
    assert qhdr.check_output_tags(h, "hlg2020").status.value == "PASS"
    assert qhdr.check_output_tags(h, "sdr709").status.value == "FAIL", "an HDR transfer in an SDR master"
    assert qhdr.check_output_tags(sdr, "hlg2020").status.value == "FAIL", "an SDR master that claims to be HDR"


def test_the_validator_is_output_aware(tmp_path):
    sdr, h = tmp_path / "movie.mp4", tmp_path / "movie.hdr.mp4"
    _sdr_master_with_audio(sdr)
    _hdr_master_with_audio(h)
    rows = {r.name: r for r in film_qa.validator_results(h, None, None, (320, 180), output="hlg2020")}
    for name in ("validator: tag color_transfer", "validator: tag color_primaries", "validator: tag color_space", "validator: pixel format",
                 "validator: video codec"):
        assert rows[name].status.value == "PASS", (name, rows[name].detail)
    assert "validator: hdr leak" not in rows
    leaked = {r.name: r for r in film_qa.validator_results(h, None, None, (320, 180))}      # the HDR master held to the SDR spec
    assert leaked["validator: hdr leak"].status.value == "FAIL" and leaked["validator: tag color_transfer"].status.value == "FAIL"
    wrong = {r.name: r for r in film_qa.validator_results(sdr, None, None, (320, 180), output="hlg2020")}
    assert wrong["validator: tag color_transfer"].status.value == "FAIL"


# ------------------------------------------------------------------ the finishing look

def test_the_hdr_finishing_follows_the_sdr_finishing_it_copies():
    assert color.finishing_filter().startswith("vignette=angle=PI/9"), "hdr.VIGNETTE_ANGLE copies this angle"
    assert hdr.VIGNETTE_ANGLE == pytest.approx(np.pi / 9)


def test_the_hdr_vignette_dims_light_like_the_sdr_one_and_stays_10_bit(small_luts, tmp_path):
    """ffmpeg's vignette works on 8 bits and multiplies the signal, which on an HLG picture would round a sky to 8 bits and dim bright areas
    far more than dark ones. The HDR finishing dims display light by the SDR vignette's factor (cos(angle d / dmax) ** 4) ** 2.2 at every
    level, on 10 bits."""
    from src.render.transitions import Segment, Transition
    w, h = 320, 180
    codec = intermediate.select(h, "hlg2020")
    fin = hdr.finishing(small_luts, tmp_path / "cache", w, h, "vignette=angle=PI/9:eval=init")        # the SDR finishing without its grain
    assert fin.tail == ""
    x, y = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    want = np.cos(np.pi / 9 * np.hypot(x - w / 2, y - h / 2) / np.hypot(w / 2, h / 2)) ** 4 * 1.0
    want = want ** 2.2
    for level in (0.30, 0.55, 0.80):
        flat = tmp_path / f"flat_{level}.mov"
        y10 = int(round(64 + level * 876))
        raw = b"".join(np.full((h, w), v, "<u2").tobytes() for v in (y10, 512, 512)) * 40
        _run("-f", "rawvideo", "-pix_fmt", "yuv444p10le", "-s", f"{w}x{h}", "-r", "30", "-i", "-", "-vf", "format=yuv422p10le," + codec.tags.setparams(),
             "-c:v", "prores_ks", "-profile:v", "hq", "-vendor", "apl0", "-pix_fmt", "yuv422p10le", *codec.tags.encoder_args(), str(flat), stdin=raw)
        segs = [Segment(flat, 1.0, "shot", "c")] * 3
        g = joins.build_groups(segs, [Transition("cut", 0.0)] * 2, min_group=3)[0]
        out = tmp_path / f"g_{level}.mov"
        joins.render_group(g, out, codec, fin)
        p = _probe(out)
        assert p["pix_fmt"] == "yuv422p10le" and {k: p[k] for k in HLG_TAGS} == HLG_TAGS
        frame = _run("-i", str(out), "-vf", "select=eq(n\\,5),scale=out_color_matrix=bt2020:flags=accurate_rnd,format=yuv444p10le", "-frames:v", "1", "-f", "rawvideo",
                     "-pix_fmt", "yuv444p10le", "-")
        yy = (np.frombuffer(frame, dtype="<u2")[:w * h].reshape(h, w).astype(float) - 64) / 876
        ratio = hdr.hlg_to_display(np.stack([yy] * 3, -1))[..., 1] / hdr.hlg_to_display(np.full(3, (y10 - 64) / 876))[1]
        # the float to 10-bit conversion dithers by up to a code, which is 0.9 percent of light at the lowest level here
        assert np.abs(ratio - want).max() < 0.016, (level, np.abs(ratio - want).max())
        assert np.abs(np.median(ratio - want)) < 0.004, (level, np.abs(ratio - want).max())
        assert ratio[h // 2, w // 2] > 0.99 and ratio[0, 0] < 0.62


def test_the_vignette_mask_is_one_gain_per_frame_size_and_follows_the_light_domain():
    w, h = 64, 36
    m = hdr.vignette_factor(w, h).astype(float) / 65535
    d = np.hypot(0.5 - w / 2, 0.5 - h / 2) / np.hypot(w / 2, h / 2)         # the corner pixel's centre
    assert m.max() > 0.999 and m.min() == pytest.approx(np.cos(np.pi / 9 * d) ** (4 * 2.2 / 1.2), abs=1e-4)
    assert m.shape == (h, w) and (m[:, 0] == m[:, -1]).all() and (m[0] == m[-1]).all()


def test_a_lower_third_is_composited_at_graphics_white_in_the_hdr_group(small_luts, tmp_path):
    """The overlay is white at graphics white (HLG signal 0.75, 203 nits) when it is at full opacity, and keeps its alpha fades."""
    from src.render import titles
    from src.render.transitions import Segment, Transition
    asm = VideoAssembler(tmp_path / "cache", tmp_path / "out", width=640, height=360, output="hlg2020")
    png = tmp_path / "lt.png"
    img = Image.new("RGBA", (640, 360), (0, 0, 0, 0))
    img.paste((255, 255, 255, 255), (200, 120, 440, 240))
    img.save(png)
    clip = asm._lower_third_clip(str(png))
    p = _probe(clip)
    assert p["codec_name"] == "prores" and "444" in p["pix_fmt"] and {k: p[k] for k in HLG_TAGS} == HLG_TAGS
    codec = intermediate.select(360, "hlg2020")
    black = tmp_path / "black.mov"
    _run("-f", "lavfi", "-i", "color=c=black:s=640x360:r=30:d=6", "-vf", "format=yuv422p10le," + codec.tags.setparams(), "-c:v", "prores_ks", "-profile:v", "hq",
         "-vendor", "apl0", "-pix_fmt", "yuv422p10le", *codec.tags.encoder_args(), str(black))
    frames = int(round(titles.overlay_total_duration() * 30))
    g = joins.build_groups([Segment(black, 6.0, "shot", "c")], [], [joins.Overlay(clip, 0, frames)], min_group=1)[0]
    out = tmp_path / "g.mov"
    joins.render_group(g, out, codec, "")
    raw = _run("-i", str(out), "-vf", "select=eq(n\\,60)", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "yuv422p10le", "-")
    y = np.frombuffer(raw, dtype="<u2")[:640 * 360].reshape(360, 640)
    assert abs((y[180, 320] - 64) / 876 - 0.75) < 0.01 and y[20, 20] <= 66, "white at 203 nits on black, nothing elsewhere"
    start = _run("-i", str(out), "-vf", "select=eq(n\\,3)", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "yuv422p10le", "-")
    assert np.frombuffer(start, dtype="<u2")[:640 * 360].reshape(360, 640)[180, 320] < y[180, 320] - 100, "fading in"
