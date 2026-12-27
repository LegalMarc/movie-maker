"""P6 cached graded copies: the range union and extension logic, the keys, a frame-accurate cut from a mezzanine against the
direct path (synthetic sources, 60 fps and variable frame rate), rotation and the HLG transform applied exactly once, and
that a retrim or a slow-motion change never decodes the source again."""
import json
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from src.core.models import MediaType, TimelineClip
from src.render import intermediate as I
from src.render import mezzanine as M

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")

W, H = 320, 180


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    """Software ProRes (any machine), HQ, mezzanines on, default margin."""
    monkeypatch.setenv("MOVIE_MAKER_INTERMEDIATE", "prores_ks")
    monkeypatch.delenv("MOVIE_MAKER_PRORES_PROFILE", raising=False)
    monkeypatch.delenv(M.ENV, raising=False)
    monkeypatch.delenv(M.ENV_PROFILE, raising=False)
    I.select.cache_clear()
    yield
    I.select.cache_clear()


def clip(src, **kw):
    base = dict(clip_id="clip_s", asset_id="a", source_path=str(src), media_type=MediaType.VIDEO, duration_sec=1.0, source_in_sec=1.0)
    base.update(kw)
    return TimelineClip(**base)


def assembler(tmp_path, **kw):
    from src.render.assembler import VideoAssembler
    return VideoAssembler(tmp_path / "cache", tmp_path / "out", width=W, height=H, jobs=2, **kw)


HLG_TAGS = "setparams=color_trc=arib-std-b67:colorspace=bt2020nc:color_primaries=bt2020"


def make_source(path, fps=60, seconds=6, size="320x180", vf="", hlg=False):
    """testsrc2 moves and changes every frame, so a one-frame error is visible. ``vf`` can drop frames (variable frame rate);
    ``hlg`` tags the stream as ARIB STD-B67."""
    chain = ",".join(x for x in (vf, HLG_TAGS if hlg else "") if x)
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc2=s={size}:r={fps}", "-t", str(seconds)]
    if chain:
        cmd += ["-vf", chain, "-fps_mode", "passthrough"]
    cmd += ["-enc_time_base:v", "1/600", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-video_track_timescale", "600", str(path)]
    subprocess.run(cmd, check=True)
    return path


def gray_frames(path, w=160, h=90):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"scale={w}:{h},format=gray", "-f", "rawvideo", "-"],
                       capture_output=True, check=True).stdout
    return np.frombuffer(r, np.uint8).reshape(-1, h, w).astype(float)


def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                        "stream=codec_name,pix_fmt,width,height,color_transfer,nb_read_frames", "-of", "json", str(path)],
                       capture_output=True, text=True, check=True)
    return json.loads(r.stdout)["streams"][0]


@pytest.fixture
def calls(monkeypatch):
    """Every ffmpeg command the assembler runs, in order."""
    from src.render import assembler as A

    seen = []
    real = A._run

    def spy(cmd):
        seen.append([str(c) for c in cmd])
        return real(cmd)

    monkeypatch.setattr(A, "_run", spy)
    return seen


def inputs(cmd):
    return Path(cmd[cmd.index("-i") + 1])


# ------------------------------------------------------------------------------------------------ ranges

def test_a_need_is_the_shot_range_with_the_tail_and_speed_clamped_to_the_file():
    assert M.clip_need(1.0, 2.0, 1.0, 100.0) == (1000, 3200)                 # in .. in + duration + 0.2 s tail
    assert M.clip_need(1.0, 2.0, 0.5, 100.0) == (1000, 2200)                 # slow motion reads half the source
    assert M.clip_need(1.0, 2.0, 4.0, 100.0) == (1000, 9200)                 # a time lapse reads more
    assert M.clip_need(-0.5, 1.0, 1.0, 100.0)[0] == 0                        # never before the file
    assert M.clip_need(9.0, 2.0, 1.0, 10.0) == (9000, 10000)                 # nor past it


def test_pad_merge_pads_clamps_and_merges_close_ranges():
    assert M.pad_merge([(5000, 7000)], 30.0) == [(3000, 9000)]               # 2 s margin each side
    assert M.pad_merge([(500, 1500)], 30.0) == [(0, 3500)]                   # clamped at the start
    assert M.pad_merge([(28000, 29500)], 30.0) == [(26000, 30000)]           # clamped at the end
    # overlapping padded ranges are one file, and so are ranges whose gap is under 2 s
    assert M.pad_merge([(5000, 7000), (8000, 9000)], 60.0) == [(3000, 11000)]
    assert M.pad_merge([(5000, 7000), (12000, 13000)], 60.0) == [(3000, 15000)]      # gap between the padded ranges: 1 s
    assert M.pad_merge([(5000, 7000), (20000, 21000)], 60.0) == [(3000, 9000), (18000, 23000)]   # far apart: two files
    assert M.pad_merge([(20000, 21000), (5000, 7000)], 60.0) == [(3000, 9000), (18000, 23000)]   # order does not matter
    assert M.pad_merge([(5000, 7000)], 30.0, margin=0.5) == [(4500, 7500)]


def test_files_are_named_by_range_and_the_smallest_covering_one_serves_a_need(tmp_path):
    d = tmp_path / "mezz"
    d.mkdir()
    fam = "a" * 16
    for a, b in [(0, 10000), (2000, 6000), (5000, 9000)]:
        (d / M.file_name(fam, a, b)).write_bytes(b"x" * 2000)
    (d / M.file_name("b" * 16, 0, 99999)).write_bytes(b"x" * 2000)           # another source
    (d / (M.file_name(fam, 0, 500)[:-4] + ".part.mov")).write_bytes(b"x" * 2000)   # unfinished: never listed
    (d / M.file_name(fam, 100, 200)).write_bytes(b"x" * 10)                   # a stub: never listed
    files = M.list_files(d, fam)
    assert [(f.a_ms, f.b_ms) for f in files] == [(0, 10000), (2000, 6000), (5000, 9000)]
    assert M.parse_name(files[0].path.name) == (fam, 0, 10000) and M.parse_name("clip_x.mov") is None
    assert M.find_covering(files, (2500, 5500)).span == 4000                  # the smaller of the two that cover it
    assert M.find_covering(files, (5500, 8500)).span == 4000
    assert M.find_covering(files, (1000, 5500)).span == 10000
    assert M.find_covering(files, (9500, 10500)) is None
    assert M.uncovered(files, [(2500, 5500), (9500, 10500)]) == [(9500, 10500)]


def test_extension_adds_a_file_for_the_uncovered_range_and_leaves_the_old_one_alone(tmp_path):
    d = tmp_path / "mezz"
    d.mkdir()
    fam = "c" * 16
    old = d / M.file_name(fam, 3000, 9000)
    old.write_bytes(b"x" * 2000)
    needs = [(4000, 6000), (6500, 8500), (14000, 15000), (16500, 17000)]
    todo = M.uncovered(M.list_files(d, fam), needs)
    assert todo == [(14000, 15000), (16500, 17000)]                           # what the old file already serves costs nothing
    new = M.pad_merge(todo, 60.0)
    assert new == [(12000, 19000)]                                            # the two uncovered needs share one padded file
    (d / M.file_name(fam, *new[0])).write_bytes(b"y" * 2000)
    assert old.read_bytes() == b"x" * 2000 and old.name == M.file_name(fam, 3000, 9000)
    assert M.uncovered(M.list_files(d, fam), needs) == []


# ------------------------------------------------------------------------------------------------ keys

@needs_ffmpeg
def test_the_shot_key_tracks_the_grade_and_the_cut_but_not_the_mezzanine_file(tmp_path, monkeypatch):
    src = make_source(tmp_path / "s.mp4", fps=30, seconds=3)
    a = assembler(tmp_path)
    k0 = a.clip_key(clip(src))
    assert a.clip_key(clip(src)) == k0
    assert a.clip_key(clip(src, source_in_sec=1.5)) != k0 and a.clip_key(clip(src, duration_sec=1.5)) != k0
    assert a.clip_key(clip(src, speed=0.5)) != k0
    a._look_fp = "another-look"
    assert a.clip_key(clip(src)) != k0
    a._look_fp = __import__("src.render.color", fromlist=["x"]).look_fingerprint()
    assert a.clip_key(clip(src)) == k0
    # a mezzanine file appearing, or one for a wider range, does not change the key: extending a range keeps the shots
    (a.mezz_dir).mkdir(parents=True)
    family, size, need, _ = a.mezz_plan(clip(src))
    (a.mezz_dir / M.file_name(family, 0, 3000)).write_bytes(b"x" * 2000)
    assert a.clip_key(clip(src)) == k0
    # the mezzanine's own codec is part of it
    monkeypatch.setenv(M.ENV_PROFILE, "standard")
    assert a.clip_key(clip(src)) != k0
    monkeypatch.delenv(M.ENV_PROFILE)
    # and the direct path keys differently, so old and new shot files never mix
    monkeypatch.setenv(M.ENV, "0")
    k_direct = a.clip_key(clip(src))
    assert k_direct != k0
    monkeypatch.setenv(M.ENV, "1")
    assert a.clip_key(clip(src)) == k0


@needs_ffmpeg
def test_the_mezzanine_family_tracks_the_source_the_rotation_the_size_the_grade_and_the_codec(tmp_path, monkeypatch):
    src = make_source(tmp_path / "s.mp4", fps=30, seconds=3)
    a = assembler(tmp_path)
    f0 = a.mezz_plan(clip(src))[0]
    assert a.mezz_plan(clip(src, source_in_sec=2.0, duration_sec=0.5))[0] == f0   # the range is in the file name, not the family
    a.look = "atlantic"
    a.width = 640
    a.height = 360
    assert a.mezz_plan(clip(src))[0] != f0                                         # another frame size
    a.width, a.height = W, H
    assert a.mezz_plan(clip(src))[0] == f0
    monkeypatch.setenv(M.ENV_PROFILE, "proxy")
    assert a.mezz_plan(clip(src))[0] != f0                                         # another codec profile
    monkeypatch.delenv(M.ENV_PROFILE)
    src.write_bytes(src.read_bytes() + b"\0" * 16)                                 # another file (size)
    assert a.mezz_plan(clip(src))[0] != f0


def test_the_grade_signature_ignores_where_the_lut_lives():
    from src.render import color
    paths = color.ensure_luts()
    f = color.video_grade_filter(True, size=(W, H))
    sig = color.grade_signature(f)
    assert str(paths[color.GRADE_LUT].parent) not in sig and "in_hlg_bt2020" in sig
    for p in (paths[color.IN_HLG_LUT], paths[color.GRADE_LUT]):
        assert p.name in sig, "the file names (which carry the fingerprints) stay in the signature"
    assert color.grade_signature(f) == sig


# ------------------------------------------------------------------------------------------------ frame accuracy

def first_pts(path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True, check=True).stdout.split()
    return float(r[0].rstrip(","))


def shots_match(tmp_path, src, c, name="x"):
    """Render ``c`` straight from the source and through its mezzanine; both lists of frames, aligned by time.

    A mezzanine shot always starts at time 0. On some containers the direct path leaves its first slot empty and starts the file
    one frame late (``first_pts`` is one slot); the frames of the two files are then compared slot for slot, which drops the
    mezzanine's first frame (the slot the direct file does not have) and the direct file's last."""
    a = assembler(tmp_path)
    d, m = tmp_path / f"{name}_direct.mov", tmp_path / f"{name}_mezz.mov"
    a._render_video_direct(c, d)
    a._render_video(c, m)
    assert M.list_files(a.mezz_dir), "the shot fell back to the direct path: no mezzanine was kept"
    fd, fm = gray_frames(d), gray_frames(m)
    assert first_pts(m) == 0.0                                                # the file itself has no empty first slot
    assert len(fd) == len(fm)
    if first_pts(d) > 0.5 / 30:
        fd, fm = fd[:-1], fm[1:]
    return a, fd, fm


def assert_same_frames(fd, fm):
    assert len(fd) == len(fm)
    err = np.abs(fd - fm).mean(axis=(1, 2))
    step = np.abs(np.diff(fd, axis=0)).mean(axis=(1, 2))
    assert err.max() < 2.5, f"per-frame difference up to {err.max():.2f} grey levels"
    assert step.max() > 4 * err.max()      # a one-frame slip would show as a step: this source changes far more between frames
    cost = np.stack([np.abs(fd - f).mean(axis=(1, 2)) for f in fm])      # cost[i, j]: mezz frame i against direct frame j
    for i in range(len(fm)):
        assert cost[i, i] <= cost[i].min() + 0.5, f"frame {i} of the mezzanine shot is another source frame"


@needs_ffmpeg
@pytest.mark.parametrize("fps,source_in,speed", [(60, 1.017, 1.0), (60, 2.0, 1.0), (60, 1.5, 0.5), (60, 0.0, 1.0), (30, 1.133, 1.0), (30, 1.113, 1.0), (60, 1.0295, 1.0)])
def test_a_shot_cut_from_the_mezzanine_shows_the_same_source_frames_as_the_direct_path(tmp_path, fps, source_in, speed):
    """60 fps into 30 fps puts every source frame on a half slot boundary: a stamp that moved by a millisecond would pick the
    other frame of each pair. This is the case the mezzanine's exact time stamps are for."""
    src = make_source(tmp_path / "s.mp4", fps=fps, seconds=6)
    c = clip(src, source_in_sec=source_in, duration_sec=1.0, speed=speed)
    a, fd, fm = shots_match(tmp_path, src, c)
    assert (tmp_path / "cache" / "mezz").is_dir() and len(list((tmp_path / "cache" / "mezz").glob("mezz_*.mov"))) == 1
    assert len(fm) >= 29
    assert_same_frames(fd, fm)


@needs_ffmpeg
def test_a_variable_frame_rate_source_keeps_its_time_stamps_in_the_mezzanine(tmp_path):
    """Frames dropped from a 60 fps source leave irregular gaps (an iPhone's variable frame rate does the same)."""
    src = make_source(tmp_path / "v.mp4", fps=60, seconds=6, vf="select='not(eq(mod(n,7),3))*not(eq(mod(n,11),5))'")
    c = clip(src, source_in_sec=1.231, duration_sec=1.5)
    a, fd, fm = shots_match(tmp_path, src, c)
    assert len(fm) >= 44
    assert_same_frames(fd, fm)
    # the file itself: the first frames are the source's, at the same spacing, and the container starts at the first one
    mezz = M.list_files(a.mezz_dir)[0]
    first = M.source_first_frame(src, mezz.a_ms)
    assert M.aligned(M.packet_times(src, Fraction(mezz.a_ms, 1000), 8), *M.mezzanine_times(mezz.path))
    assert first >= Fraction(mezz.a_ms, 1000)


@needs_ffmpeg
def test_stamps_that_jitter_off_the_frame_grid_survive_the_mezzanine(tmp_path):
    """A phone's variable frame rate stamps frames a few milliseconds off any grid. The default encoder time base would round
    them to the frame rate and move frames across a 30 fps slot boundary; the mezzanine keeps the source's own stamps."""
    src = make_source(tmp_path / "j.mp4", fps=60, seconds=6, vf="settb=1/600,setpts='600*(N/60+0.004*sin(N*1.7))'")
    gaps = np.diff([float(x) for x in subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pts_time", "-of", "csv=p=0", str(src)],
        capture_output=True, text=True, check=True).stdout.replace(",", "").split()])
    assert gaps.std() > 0.001                                                 # the source really is irregular
    c = clip(src, source_in_sec=1.1, duration_sec=1.0)
    a, fd, fm = shots_match(tmp_path, src, c)
    assert_same_frames(fd, fm)
    mezz = M.list_files(a.mezz_dir)[0]
    s_t = M.packet_times(src, Fraction(mezz.a_ms, 1000), 8)
    m_t, start = M.mezzanine_times(mezz.path)
    assert all(abs((m_t[i] - m_t[0]) - (s_t[i] - s_t[0])) < Fraction(1, 5000) for i in range(8)) and start == m_t[0]


@needs_ffmpeg
def test_a_range_misaligned_with_the_source_is_refused_not_kept(tmp_path, monkeypatch):
    src = make_source(tmp_path / "s.mp4", fps=30, seconds=4)
    a = assembler(tmp_path)
    monkeypatch.setattr(M, "aligned", lambda *x, **k: False)
    with pytest.raises(RuntimeError, match="time stamps"):
        a.mezzanine_for(clip(src))
    assert not list((tmp_path / "cache" / "mezz").glob("mezz_*"))            # no half-trusted file is left behind


@needs_ffmpeg
def test_when_no_mezzanine_can_be_made_the_shot_is_rendered_from_the_source(tmp_path, monkeypatch, calls):
    src = make_source(tmp_path / "s.mp4", fps=30, seconds=3)
    a = assembler(tmp_path)
    monkeypatch.setattr(a, "_render_mezzanine", lambda *x, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    out = a.render_clip(clip(src))
    assert out.exists() and probe(out)["nb_read_frames"] == "30"
    assert inputs(calls[-1]) == src                                          # the picture is the same, it just cost the decode


# ------------------------------------------------------------------------------------------------ reuse

@needs_ffmpeg
def test_a_retrim_a_retime_and_a_new_shot_inside_the_range_never_decode_the_source_again(tmp_path, calls):
    src = make_source(tmp_path / "s.mp4", fps=30, seconds=12)
    a = assembler(tmp_path)
    a.render_clip(clip(src, source_in_sec=5.0, duration_sec=1.0))
    mezz = sorted((tmp_path / "cache" / "mezz").glob("mezz_*.mov"))
    assert len(mezz) == 1
    a_ms, b_ms = M.parse_name(mezz[0].name)[1:]
    assert (a_ms, b_ms) == (3000, 8200)                                      # 5.0 .. 6.2 s plus 2 s each side
    assert sum(1 for c in calls if inputs(c) == src) == 1
    n0 = len(calls)
    shots = [a.render_clip(clip(src, source_in_sec=5.5, duration_sec=1.0)),                    # retrim by half a second
             a.render_clip(clip(src, source_in_sec=5.0, duration_sec=1.0, speed=0.5)),         # slow motion
             a.render_clip(clip(src, clip_id="clip_t", source_in_sec=3.5, duration_sec=2.0))]  # another shot of the source
    assert len({s.name for s in shots}) == 3 and all(s.exists() for s in shots)
    assert sum(1 for c in calls if inputs(c) == src) == 1                    # still only the one decode of the source
    assert [inputs(c) for c in calls[n0:]] == [mezz[0]] * 3                  # the three shots were cut from the mezzanine
    assert sorted((tmp_path / "cache" / "mezz").glob("mezz_*.mov")) == mezz  # and no new mezzanine


@needs_ffmpeg
def test_a_shot_outside_the_range_gets_a_new_file_and_the_old_shots_and_file_stay(tmp_path, calls):
    src = make_source(tmp_path / "s.mp4", fps=30, seconds=20)
    a = assembler(tmp_path)
    first = a.render_clip(clip(src, source_in_sec=4.0, duration_sec=1.0))
    old = sorted((tmp_path / "cache" / "mezz").glob("mezz_*.mov"))
    key0 = a.clip_key(clip(src, source_in_sec=4.0, duration_sec=1.0))
    far = a.render_clip(clip(src, source_in_sec=14.0, duration_sec=1.0))
    files = sorted((tmp_path / "cache" / "mezz").glob("mezz_*.mov"))
    assert len(files) == 2 and old[0] in files
    assert sorted(M.parse_name(f.name)[1:] for f in files) == [(2000, 7200), (12000, 17200)]
    assert first.exists() and far.exists() and a.clip_key(clip(src, source_in_sec=4.0, duration_sec=1.0)) == key0
    assert a.render_clip(clip(src, source_in_sec=4.0, duration_sec=1.0)) == first      # a cache hit, no command


@needs_ffmpeg
def test_neighbouring_shots_of_one_source_share_one_mezzanine_and_cached_shots_cost_none(tmp_path, calls):
    src = make_source(tmp_path / "s.mp4", fps=30, seconds=30)
    a = assembler(tmp_path)
    cs = [clip(src, clip_id=f"clip_{i}", source_in_sec=t, duration_sec=1.5) for i, t in enumerate([4.0, 7.0, 20.0])]
    made = a.ensure_mezzanines(cs)
    assert [M.parse_name(p.name)[1:] for p in made] == [(2000, 10700), (18000, 23700)]    # 4 s and 7 s merge, 20 s is its own file
    assert len(calls) == 2
    assert a.ensure_mezzanines(cs) == [] and len(calls) == 2                 # covered: nothing to do


@needs_ffmpeg
def test_render_segments_makes_the_mezzanines_first_and_skips_cached_shots(tmp_path, calls, monkeypatch):
    from src.director import layout as L
    from src.core.models import Chapter, NarrativeStoryboard

    src = make_source(tmp_path / "s.mp4", fps=30, seconds=20)
    cs = [clip(src, clip_id=f"clip_{i}", source_in_sec=t, duration_sec=1.0, transition_in="cut") for i, t in enumerate([2.0, 12.0])]
    sb = NarrativeStoryboard(title="t", theme="x", user_prompt="", width=W, height=H,
                             chapters=[Chapter(chapter_id="c", title="c", location_name="l", clips=cs)])
    a = assembler(tmp_path)
    segs, _ = L.build(sb, a.policy)
    out = a.render_segments(sb, [s for s in segs if s.path.startswith("clip:")])
    assert len(out) == 2 and all(Path(s.path).exists() for s in out)
    kinds = ["mezz" if "mezz" in Path(c[-1]).name else "shot" for c in calls]
    assert kinds == ["mezz", "mezz", "shot", "shot"]                          # both mezzanines first, then the shots
    n = len(calls)
    a.render_segments(sb, [s for s in segs if s.path.startswith("clip:")])
    assert len(calls) == n                                                    # everything cached


# ------------------------------------------------------------------------------------------------ rotation and HLG once

def sky_clip(path, rotation, w=640, h=360):
    """Coded landscape with the sky on the left half; a -90 matrix turns that into sky on top (see tests/test_orientation.py)."""
    base = path.with_suffix(".base.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"color=c=0x308030:s={w}x{h}:d=2:r=30", "-vf",
                    f"drawbox=x=0:w={w // 2}:h={h}:color=0x3080ff:t=fill", "-pix_fmt", "yuv420p", str(base)], check=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-display_rotation", str(rotation), "-i", str(base), "-c", "copy", str(path)], check=True)
    return path


@needs_ffmpeg
def test_rotation_is_applied_once_in_the_mezzanine_and_the_portrait_fill_is_built_from_the_fit_inside_frame(tmp_path, calls):
    src = sky_clip(tmp_path / "r.mp4", -90)
    a = assembler(tmp_path)
    out = a.render_clip(clip(src, source_in_sec=0.0, duration_sec=0.5))
    mezz_cmd, shot_cmd = calls[0], calls[1]
    assert inputs(mezz_cmd) == src and "transpose" in mezz_cmd[mezz_cmd.index("-vf") + 1]
    assert "transpose" not in " ".join(shot_cmd) and "hflip" not in " ".join(shot_cmd)
    assert shot_cmd.count("-noautorotate") == 1 and mezz_cmd.count("-noautorotate") == 1     # a stray display matrix is never honoured twice
    mezz = M.list_files(a.mezz_dir)[0]
    s = probe(mezz.path)
    from src.render import framing
    assert (s["width"], s["height"]) == framing.portrait_fit_size(360, 640, W, H) == (100, 180)   # the fit-inside frame, not the 320x180 canvas
    px = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-frames:v", "1", "-vf", "scale=48:27,format=rgb24", "-f", "rawvideo", "-"],
                        capture_output=True, check=True).stdout
    img = np.frombuffer(px, np.uint8).reshape(27, 48, 3).astype(float)
    centre = img[:, 18:30]                                                    # the fitted portrait picture sits in the middle
    assert centre[:5, :, 2].mean() > centre[-5:, :, 2].mean() + 20            # blue sky on top, green ground below


@needs_ffmpeg
def test_hlg_is_transformed_exactly_once_and_the_shot_does_not_grade_again(tmp_path, calls):
    src = make_source(tmp_path / "hlg.mp4", fps=30, seconds=8, hlg=True)
    a = assembler(tmp_path)
    shots = [a.render_clip(clip(src, clip_id=f"clip_{i}", source_in_sec=t, duration_sec=1.0)) for i, t in enumerate([2.0, 2.5, 3.0])]
    assert all(s.exists() for s in shots)
    mezz_cmds = [c for c in calls if inputs(c) == src]
    shot_cmds = [c for c in calls if inputs(c) != src]
    assert len(mezz_cmds) == 1 and len(shot_cmds) == 3
    assert mezz_cmds[0][mezz_cmds[0].index("-vf") + 1].count("in_hlg_bt2020") == 1
    assert not any("lut3d" in " ".join(c) or ".cube" in " ".join(c) for c in shot_cmds)
    s = probe(M.list_files(a.mezz_dir)[0].path)
    assert s["color_transfer"] == "bt709"                                     # the mezzanine is display referred, not HLG


@needs_ffmpeg
def test_an_hlg_source_without_the_transform_is_refused(tmp_path, monkeypatch):
    from src.render import color

    src = make_source(tmp_path / "hlg.mp4", fps=30, seconds=3, hlg=True)
    a = assembler(tmp_path)
    monkeypatch.setattr(color, "video_grade_filter", lambda *x, **k: "scale=320:180,format=yuv422p10le")
    with pytest.raises(AssertionError, match="HLG"):
        a.mezzanine_for(clip(src))


@needs_ffmpeg
def test_hlg_shot_via_the_mezzanine_matches_the_direct_path(tmp_path):
    src = make_source(tmp_path / "hlg.mp4", fps=30, seconds=5, hlg=True)
    a, fd, fm = shots_match(tmp_path, src, clip(src, source_in_sec=1.0, duration_sec=1.0))
    assert len(fd) == len(fm) >= 29
    out = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(tmp_path / "x_direct.mov"), "-i", str(tmp_path / "x_mezz.mov"),
                          "-lavfi", "ssim", "-f", "null", "-"], capture_output=True, text=True).stderr
    y = float(out.split("SSIM Y:")[-1].split()[0])
    assert y >= 0.99


# ------------------------------------------------------------------------------------------------ switches

@needs_ffmpeg
def test_mezzanines_can_be_switched_off(tmp_path, monkeypatch, calls):
    monkeypatch.setenv(M.ENV, "off")
    src = make_source(tmp_path / "s.mp4", fps=30, seconds=3)
    a = assembler(tmp_path)
    out = a.render_clip(clip(src))
    assert out.exists() and not (tmp_path / "cache" / "mezz").exists() and inputs(calls[-1]) == src
    assert not M.enabled()


def test_the_mezzanine_profile_is_validated(monkeypatch):
    monkeypatch.setenv(M.ENV_PROFILE, "4444")
    with pytest.raises(ValueError):
        M.codec()
    monkeypatch.setenv(M.ENV_PROFILE, "standard")
    assert M.codec_id() == "prores_ks:standard:yuv422p10le"


def test_a_chapter_mood_is_graded_into_its_own_mezzanine_family(monkeypatch, tmp_path):
    """C4 and P6 together: a mooded shot's mezzanine carries the mood's LUT, so it never shares a file with a plain shot."""
    from src.render import assembler as A, color, mood as M
    monkeypatch.setattr(color, "LUT_DIR", tmp_path / "luts")
    golden = M.resolve(M.MoodSpec(name="golden"))
    plain = A._mezz_grade_signature(True, (1920, 1080), color.DEFAULT_LOOK)
    mooded = A._mezz_grade_signature(True, (1920, 1080), color.DEFAULT_LOOK, golden)
    assert plain != mooded and "_m" in mooded and "_m" not in plain.split("lut3d")[-1].split(":")[0]
