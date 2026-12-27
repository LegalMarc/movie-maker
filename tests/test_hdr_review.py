"""O2 review fixes: the slope of the HDR extension, a blocked HDR QA, `clean` across outputs, the 10-bit portrait fill, the HEVC headers, and the
guards that keep the HDR copies of the SDR Ken Burns and portrait fill in step with them. Helpers are those of tests/test_hdr.py."""
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.render import color, delivery as D, framing, hdr, intermediate, working as W
from src.render.assembler import VideoAssembler
from test_hdr import _hdr_master_with_audio, _probe, _run

NOW = 2_000_000_000.0


# ------------------------------------------------------------------ M1: the slope at SDR white

def _neutral_ramp_slopes(step, extend):
    w = np.exp(np.arange(np.log(0.3), np.log(1.8), step))
    e = W.encode(np.stack([w] * 3, -1))
    saved = hdr.extended
    if extend == "plain":       # the first version: the grade at the top of the range, then the plain extension
        def plain(fn, v):
            v = np.maximum(np.asarray(v, dtype=np.float64), 0.0)
            m = np.maximum(v.max(axis=-1, keepdims=True), 1.0)
            return fn(v / m) * m
        hdr.extended = plain
    try:
        sig = hdr.lattice(e)
    finally:
        hdr.extended = saved
    nits = hdr.hlg_to_display(sig)[:, 1] * hdr.PEAK_NITS
    return w, nits, np.diff(np.log(nits)) / np.diff(np.log(w))


def test_the_slope_of_a_neutral_ramp_has_no_corner_at_sdr_white():
    """The grade's S-curve flattens toward 1 and the extension above has slope 1: joined directly they made a corner at 203 nits (log-log slope
    of nits against working light 0.5 to 0.7 just below, 1.0 just above) where highlights suddenly expand. The ramp makes the slope continuous."""
    _, _, fine_new = _neutral_ramp_slopes(0.004, "eased")       # a fine ramp: a corner shows as one or two big steps, a smooth curve as many small ones
    _, _, fine_old = _neutral_ramp_slopes(0.004, "plain")
    big_new, big_old = np.abs(np.diff(fine_new)).max(), np.abs(np.diff(fine_old)).max()
    assert big_new < 0.2 and big_new < 0.7 * big_old, (big_new, big_old)
    w, nits, new = _neutral_ramp_slopes(0.02, "eased")
    _, nits_plain, old = _neutral_ramp_slopes(0.02, "plain")
    assert (np.diff(nits) > 0).all(), "monotone"
    assert new.min() > 0.5 and new.max() < 1.15
    top = w > 1.4      # above about half a stop over SDR white the extension is the plain one: no brightness is lost
    assert np.allclose(nits[top], nits_plain[top], rtol=1e-6)


def test_the_eased_extension_is_the_grade_inside_the_sdr_range_and_continuous_at_its_top():
    f = color.atlantic_look
    v = np.random.default_rng(2).random((400, 3))
    assert np.allclose(hdr.extended(f, v), f(v)), "no change at or below SDR white"
    m = np.linspace(0.995, 1.01, 31)[:, None] * np.array([1.0, 0.9, 0.6])
    out = hdr.extended(f, m)
    assert np.abs(np.diff(out, axis=0)).max() < 0.004, "no step in value across m = 1 for a coloured pixel"
    hi = np.array([[1.8, 1.0, 0.5]])
    out = hdr.extended(f, hi)[0]
    ref = f(hi / 1.8)[0]
    assert np.allclose(out / out.max(), ref / ref.max(), atol=1e-9), "hue and saturation as the grade makes them at diffuse level"


# ------------------------------------------------------------------ M2: a blocked HDR QA

def _failed(blocked=True, **kw):
    return {"status": "FAIL", "failed": [{"name": "hdr: clipped", "detail": "too bright", "timestamps": []}], "blocked": blocked, **kw}


def test_a_blocked_hdr_qa_stops_the_cli_with_the_failed_checks(capsys):
    import typer
    from src import cli
    with pytest.raises(typer.Exit) as e:
        cli._exit_if_qa_blocked({"qa": {"blocked": False}, "qa_hdr": _failed()})
    assert e.value.exit_code == 1
    out = capsys.readouterr().out
    assert "HDR master" in out and "hdr: clipped" in out and "too bright" in out
    with pytest.raises(typer.Exit):
        cli._exit_if_qa_blocked({"qa": _failed(), "qa_hdr": {"blocked": False}})                     # the SDR master as before
    cli._exit_if_qa_blocked({"qa": {"blocked": False}, "qa_hdr": _failed(False, allowed_fail=True)})   # --allow-qa-fail: recorded, exit 0
    cli._exit_if_qa_blocked({"qa": {}})
    from typer.testing import CliRunner
    assert "--allow-qa-fail" in CliRunner().invoke(cli.app, ["iterate", "--help"]).output
    assert "--allow-qa-fail" in CliRunner().invoke(cli.app, ["render", "--help"]).output


def test_the_hdr_delivery_presets_are_skipped_when_the_hdr_master_failed_its_qa(tmp_path):
    from types import SimpleNamespace
    m = SimpleNamespace(delivery=SimpleNamespace(auto=["appletv-hdr"]))
    said = []
    res = D.deliver_auto(m, tmp_path / "movie.mp4", say=said.append, skip=["appletv-hdr"])      # nothing is read: the master need not exist
    assert res == [{"preset": "appletv-hdr", "skipped": "the HDR master failed its film QA"}] and any("skipped" in s for s in said)
    assert D.PRESETS["appletv-hdr"].output != "sdr709"


def test_the_qa_and_delivery_stages_take_the_masters_they_read_as_inputs():
    import inspect
    from src.render import render_run as RR
    src = inspect.getsource(RR.run_render)
    assert '"film_qa_hdr", {"encode_hdr": ckpt.digest("encode_hdr"), "encode": ckpt.digest("encode")' in src, "it reads the SDR master too"
    assert 'deliver_inputs.update({"encode_hdr": ckpt.digest("encode_hdr")' in src and "hdr_blocked" in src


# ------------------------------------------------------------------ M3: clean across outputs

def _put(path, size=10, age_days=30.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    t = NOW - age_days * 86400.0
    os.utime(path, (t, t))
    return path


def test_clean_keeps_the_newest_picture_list_of_each_output_and_the_union_of_their_groups(tmp_path, monkeypatch):
    from src.core import cleanup as CL
    monkeypatch.setattr(color, "LUT_DIR", tmp_path / "no_luts")
    out, cache = tmp_path / "data" / "outputs", tmp_path / "data" / "cache"
    out.mkdir(parents=True)
    g = {k: _put(cache / "groups" / f"group_{k * 16}.mov", 100, 60) for k in "1234"}
    old_sdr = _put(cache / f"picture_{'a' * 16}.concat.txt", 10, 50)
    new_sdr = _put(cache / f"picture_{'b' * 16}.concat.txt", 10, 40)
    old_hdr = _put(cache / f"picture_hlg2020_{'c' * 16}.concat.txt", 10, 45)
    new_hdr = _put(cache / f"picture_hlg2020_{'d' * 16}.concat.txt", 10, 30)     # older than nothing here, but the SDR one is newer than this one's rivals
    for p, k in ((old_sdr, "1"), (new_sdr, "2"), (old_hdr, "3"), (new_hdr, "4")):
        p.write_text(f"file '{g[k]}'\n")
        os.utime(p, (NOW - {"1": 50, "2": 20, "3": 45, "4": 30}[k] * 86400.0,) * 2)
    items = {c.path.name: c.category for c in CL.plan_cleanup(out, cache, CL.References(has_storyboard=True), project_ids=["demo"], now=NOW, older_than_days=14)}
    assert items == {old_sdr.name: "picture_cache", old_hdr.name: "picture_cache", g["1"].name: "group_cache", g["3"].name: "group_cache"}
    assert new_sdr.exists() and new_hdr.exists()
    # the HDR list is the newest of the two files, yet the SDR one's list and groups stay as well
    assert CL._PICTURE_LIST.match(new_hdr.name).group("out") == "hlg2020" and CL._PICTURE_LIST.match(new_sdr.name).group("out") is None


def test_the_assembler_names_the_hdr_picture_list_after_its_output():
    import inspect
    from src.render import assembler
    src = inspect.getsource(assembler.VideoAssembler.render_picture)
    assert 'tag = "" if self.output == color.DEFAULT_OUTPUT else f"{self.output}_"' in src and "picture_{tag}" in src


def test_clean_offers_stale_hdr_helper_files_and_keeps_current_ones(tmp_path, monkeypatch):
    from src.core import cleanup as CL
    monkeypatch.setattr(color, "LUT_DIR", tmp_path / "luts")
    fp = hdr.fingerprint()
    cache = tmp_path / "data" / "cache"
    (tmp_path / "data" / "outputs").mkdir(parents=True)
    stale_mask = _put(cache / "finishing" / "vignette_1920x1080_000000000000.png", 50)
    cur_mask = _put(cache / "finishing" / f"vignette_1920x1080_{fp}.png", 50)
    stale_to = _put(tmp_path / "luts" / "hlg_to_scene_n4096_000000000000.cube", 50)
    cur_to = _put(tmp_path / "luts" / f"hlg_to_scene_n4096_{fp}.cube", 50)
    stale_from = _put(tmp_path / "luts" / "scene_to_hlg_n16384_000000000000.cube", 50)
    used_map = _put(cache / "shots" / "maphdr_map_to_x_aaaa_1111111111111111.mov", 50)
    old_map = _put(cache / "shots" / "maphdr_map_to_y_bbbb_2222222222222222.mov", 50)
    part_map = _put(cache / "shots" / "maphdr_map_to_z_cccc_3333333333333333.part.mov", 50)
    plan = lambda refs: {c.path: c.category for c in CL.plan_cleanup(tmp_path / "data" / "outputs", cache, refs, project_ids=["demo"], now=NOW,
                                                                      lut_dir=tmp_path / "luts")}
    got = plan(CL.References(has_storyboard=True, map_files={used_map.name}))
    assert got == {stale_mask: "lut_cache", stale_to: "lut_cache", stale_from: "lut_cache", old_map: "map_cache", part_map: "partial"}
    assert cur_mask.exists() and cur_to.exists() and used_map.exists()
    assert old_map not in plan(CL.References(has_storyboard=True, maps_unresolved=True)), "a map clip that cannot be named keeps every HDR map clip"


def test_clean_names_the_hdr_map_clips_of_the_newest_storyboard(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from src.core import cleanup as CL, config
    from src.core.models import Chapter, MapSceneSpec, MediaType, NarrativeStoryboard, TimelineClip
    from src.render.assembler import hdr_map_name
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    still = tmp_path / "s.jpg"
    Image.new("RGB", (64, 48), (90, 120, 150)).save(still)
    proj = tmp_path / "projects" / "demo"
    proj.mkdir(parents=True)
    (proj / "story.yaml").write_text("title: Demo\nproject_id: demo\nchapters: []\ncorrection: {enabled: false}\noutputs: [sdr709, hlg2020]\n")
    clip = TimelineClip(clip_id="k1", asset_id="k1", source_path=str(still), media_type=MediaType.PHOTO, duration_sec=2.0)
    spec = MapSceneSpec(scene_id="s1", title="T", pin_label="P", from_lat=0, from_lon=0, to_lat=1, to_lon=1, duration_sec=3.0, output_path=str(tmp_path / "map_s1_abc.mp4"))
    sb = NarrativeStoryboard(title="t", theme="t", user_prompt="t", chapters=[Chapter(chapter_id="c1", title="a", location_name="a", clips=[clip], map_scene=spec)])
    sbp = tmp_path / "demo_v1.storyboard.json"
    sbp.write_text(sb.model_dump_json())
    refs = CL.References()
    CL._add_storyboard_refs(refs, sbp, proj, SimpleNamespace)
    want = hdr_map_name(tmp_path / "map_s1_abc.mp4", sb.width, sb.height, sb.fps, intermediate.select(sb.height, "hlg2020"))
    assert refs.map_files == {want} and not refs.maps_unresolved and want.startswith("maphdr_map_s1_abc_")
    asm = VideoAssembler(tmp_path / "c", tmp_path / "o", width=sb.width, height=sb.height, output="hlg2020")
    assert asm.clip_dir / want == asm.clip_dir / hdr_map_name(tmp_path / "map_s1_abc.mp4", asm.width, asm.height, asm.fps, intermediate.select(asm.height, "hlg2020"))


# ------------------------------------------------------------------ L3, L4, L5 and the alpha parameter

def test_the_portrait_fill_dims_hlg_light_by_the_sdr_fills_factor_at_every_level():
    """The SDR fill multiplies the luma signal by 0.65: a light factor of 0.65 ** 2.2 = 0.39 at every level on a gamma 2.2 picture. On an HLG
    signal that multiplication would dim by 0.24 at 203 nits and 0.36 at signal 0.3; the 10-bit fill goes through the HLG curve instead."""
    w, h = 640, 360
    fill = framing.portrait_video_fill_filter_10bit(w, h, "g", "pf")
    for level in (0.3, 0.5, 0.75):
        y10 = int(round(64 + level * 876))
        raw = b"".join(np.full((192, 108), v, "<u2").tobytes() for v in (y10, 512, 512)) * 3
        out = _run("-f", "rawvideo", "-pix_fmt", "yuv444p10le", "-s", "108x192", "-r", "30", "-i", "-", "-filter_complex",
                   f"[0:v]format=yuv420p10le[g];{fill}", "-map", "[pf]", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-", stdin=raw)
        y = np.frombuffer(out, dtype="<u2")[:w * h].reshape(h, w)
        bg = (float(y[180, 8]) - 64) / 876                     # the blurred fill beside the picture
        ratio = hdr.hlg_to_display(np.full(3, bg))[1] / hdr.hlg_to_display(np.full(3, (y10 - 64) / 876))[1]
        assert abs(ratio - 0.65 ** 2.2) < 0.02, (level, ratio)
    sig = np.array([0.3, 0.75])      # the signal multiplication it replaces dims by a level-dependent factor
    naive = hdr.hlg_to_display(np.stack([sig * 0.65] * 3, -1))[:, 1] / hdr.hlg_to_display(np.stack([sig] * 3, -1))[:, 1]
    assert abs(naive[0] - naive[1]) > 0.1


def test_the_hevc_arguments_keep_parameter_sets_in_the_hvcc_not_in_band(tmp_path):
    args = hdr.hevc_args(19, "medium", 22000, 30)
    params = args[args.index("-x265-params") + 1]
    assert "repeat-headers" not in params and "atc-sei=18" in params and "transfer=arib-std-b67" in params
    assert args[args.index("-tag:v") + 1] == "hvc1" and "main10" in args
    m = tmp_path / "movie.hdr.mp4"
    _hdr_master_with_audio(m)
    p = _probe(m)
    assert (p["codec_tag_string"], p["pix_fmt"], p["color_transfer"], p["color_primaries"], p["color_space"]) == (
        "hvc1", "yuv420p10le", "arib-std-b67", "bt2020", "bt2020nc")
    stream = subprocess.run(["ffmpeg", "-v", "error", "-i", str(m), "-map", "0:v", "-c", "copy", "-f", "hevc", "-"], capture_output=True).stdout
    assert stream[:4] == b"\x00\x00\x00\x01" and b"\x00\x00\x00\x01\x40" in stream[:200], "the raw stream starts with a VPS: the sets come from the hvcC"


def test_the_two_ken_burns_renderers_make_the_same_rect_sequence(tmp_path, monkeypatch):
    """`render_ken_burns_hdr` copies the pan maths of `render_ken_burns` (the SDR one's source is part of the cache keys). They must stay equal:
    the same boxes are cut from the source for the same inputs. Fold them at the next intended SDR re-key."""
    boxes = {"sdr": [], "hdr": []}
    real = Image.Image.resize
    kind = {"now": None}

    def spy(self, size, resample=None, box=None, *a, **k):
        if box is not None:
            boxes[kind["now"]].append(tuple(round(v, 6) for v in box))
        return real(self, size, resample, box, *a, **k)

    monkeypatch.setattr(Image.Image, "resize", spy)
    start, end = framing.Rect(10, 20, 600, 337.5), framing.Rect(120, 60, 480, 270)
    codec, sdr_codec = intermediate.select(36, "hlg2020"), intermediate.select(36)
    kind["now"] = "sdr"
    framing.render_ken_burns(Image.new("RGB", (800, 600), (80, 120, 160)), start, end, 0.5, 12, 64, 36, tmp_path / "a.mov",
                             codec_args=sdr_codec.encode_args(), pix_fmt=sdr_codec.pix_fmt)
    kind["now"] = "hdr"
    framing.render_ken_burns_hdr(np.zeros((600, 800, 3), dtype=np.uint16), start, end, 0.5, 12, 64, 36, tmp_path / "b.mov", tags=codec.tags,
                                 codec_args=codec.encode_args(), pix_fmt=codec.pix_fmt)
    sdr_boxes, hdr_boxes = sorted(set(boxes["sdr"])), sorted(set(boxes["hdr"]))
    assert len(sdr_boxes) == 6 and sdr_boxes == hdr_boxes, (sdr_boxes, hdr_boxes)


def test_the_two_portrait_fills_have_the_same_geometry():
    a = framing.portrait_video_fill_filter(640, 360, "g", "pf")
    b = framing.portrait_video_fill_filter_10bit(640, 360, "g", "pf")

    def geometry(f):
        f = re.sub(r"lutyuv='[^']*'", "lutyuv", f)
        f = re.sub(r":format=yuv420\w*", "", f)         # only the bit depth differs
        return [t for t in re.split(r"[;,]", f) if t.split("=")[0] in ("scale", "crop", "gblur", "setsar", "split") or t.startswith("[fpbg2][fpfg2]overlay=(W-w)/2:(H-h)/2")]

    assert geometry(a) == geometry(b) and len(geometry(a)) >= 6


def test_the_graphics_filter_keeps_alpha_when_asked(small_luts):
    plain = color.graphics_filter("hlg2020", "yuv422p10le")
    alpha = color.graphics_filter("hlg2020", "yuva444p10le", alpha=True)
    assert "format=gbrpf32le" in plain and "gbrapf32le" not in plain
    assert "format=gbrapf32le" in alpha and alpha.endswith("format=yuva444p10le,setparams=colorspace=bt2020nc:color_primaries=bt2020:color_trc=arib-std-b67:range=tv")
