"""VideoAssembler.render_picture on a synthetic storyboard (lavfi colour shots standing in for the cached shot renders): a one-shot
swap re-renders one group, and the delivery encode of the grouped picture has the frame count of the layout."""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.core.models import Chapter, MediaType, NarrativeStoryboard, TimelineClip
from src.render import intermediate as I
from src.render import joins as J
from src.render.assembler import VideoAssembler
from src.render import color
from src.render.transitions import _render_chain, compute_layout, probe_frames

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
SIZE = (320, 180)
COLOURS = ["red", "green", "blue", "yellow", "cyan", "magenta", "orange", "white", "purple"]
ENTRY = ["cut", "dissolve", "dissolve", "cut", "dissolve", "dissolve", "cut", "dissolve", "dissolve"]   # three runs of three


@pytest.fixture(autouse=True)
def software_proxy_codec(monkeypatch):
    monkeypatch.setenv("MOVIE_MAKER_INTERMEDIATE", "prores_ks")
    monkeypatch.setenv("MOVIE_MAKER_PRORES_PROFILE", "proxy")
    I.select.cache_clear()
    yield
    I.select.cache_clear()


def make_source(path: Path, colour: str, seconds: float) -> Path:
    c = I.select()
    r = subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                        f"color=c={colour}:s={SIZE[0]}x{SIZE[1]}:r=30,{c.format_filter()}", "-t", str(seconds), *c.encode_args(), str(path)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return path


def storyboard(durations=None, **chapter):
    durations = durations or [2.0] * 9
    clips = [TimelineClip(clip_id=f"c{i}", asset_id=f"a{i}", source_path=f"/nope/{i}.mov", media_type=MediaType.VIDEO,
                          duration_sec=d, transition_in=ENTRY[i]) for i, d in enumerate(durations)]
    return NarrativeStoryboard(title="t", theme="x", user_prompt="", width=SIZE[0], height=SIZE[1],
                               chapters=[Chapter(chapter_id="ch1", title="One", location_name="x", clips=clips, **chapter)])


@pytest.fixture
def rig(tmp_path, monkeypatch):
    """An assembler whose shot renders are the pre-made colour files in ``files`` (clip id -> path), and an ffmpeg-run counter."""
    asm = VideoAssembler(tmp_path / "cache", tmp_path / "out", width=SIZE[0], height=SIZE[1], jobs=2)
    files = {f"c{i}": make_source(tmp_path / f"shot{i}.mov", c, 2.0) for i, c in enumerate(COLOURS)}
    monkeypatch.setattr(asm, "render_clip", lambda clip: files[clip.clip_id])
    calls = []
    real = J.run_ffmpeg
    monkeypatch.setattr(J, "run_ffmpeg", lambda cmd: (calls.append(list(cmd)), real(cmd))[1])
    return asm, files, calls


def silent_wav(path: Path, seconds: float) -> Path:
    sf.write(str(path), np.zeros((int(seconds * 48000) + 4800, 2), dtype="float32"), 48000, subtype="FLOAT")
    return path


@needs_ffmpeg
def test_a_one_shot_swap_re_renders_one_group(rig, tmp_path):
    asm, files, calls = rig
    sb = storyboard()
    picture, starts, total = asm.render_picture(sb)
    assert len(calls) == 3 and picture.suffix == ".txt"                       # three groups: the cuts at shots 3 and 6
    assert starts["clip:c3"] == pytest.approx(starts["clip:c2"] + 2.0)        # a cut: no overlap
    assert starts["clip:c1"] == pytest.approx(1.6)                            # a 0.4 s dissolve overlaps
    listed = [ln for ln in picture.read_text().splitlines() if ln.startswith("file ")]
    assert len(listed) == 3

    calls.clear()
    again, _, _ = asm.render_picture(sb)
    assert again == picture and calls == []                                   # nothing changed, nothing renders

    files["c4"] = make_source(tmp_path / "shot4_swapped.mov", "black", 2.0)   # the swap
    swapped, starts2, total2 = asm.render_picture(sb)
    assert len(calls) == 1 and swapped != picture and total2 == total and starts2 == starts
    before, after = [[ln for ln in p.read_text().splitlines() if ln.startswith("file ")] for p in (picture, swapped)]
    assert [a == b for a, b in zip(before, after)] == [True, False, True]


@needs_ffmpeg
def test_a_longer_shot_moves_later_groups_without_re_rendering_them(rig, tmp_path):
    asm, files, calls = rig
    asm.render_picture(storyboard())
    calls.clear()
    # c0 gets 1 s longer: only its own group is re-rendered; the later two moved on the timeline and still hit the cache
    files["c0"] = make_source(tmp_path / "shot0_long.mov", "red", 3.0)
    _, starts, total = asm.render_picture(storyboard([3.0] + [2.0] * 8))
    assert len(calls) == 1 and starts["clip:c3"] == pytest.approx(3 + 2 + 2 - 0.8)


@needs_ffmpeg
def test_the_delivery_encode_has_the_frame_count_of_the_layout(rig, tmp_path):
    asm, _, _ = rig
    sb = storyboard()
    picture, starts, total = asm.render_picture(sb)
    out = asm.final_encode(picture, silent_wav(tmp_path / "a.wav", total), sb, starts, total, tmp_path / "out" / "film.mp4")
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                        "stream=codec_name,pix_fmt,color_space,nb_read_frames", "-of", "csv=p=0", str(out)], capture_output=True, text=True, check=True)
    codec, pix, matrix, frames = r.stdout.strip().split(",")
    assert (codec, pix, matrix) == ("h264", "yuv420p", "bt709") and int(frames) == round(total * 30)


# ------------------------------------------------------------------------------------------------ finishing and lower-thirds in the groups

def frames_rgb(list_or_file: Path, wanted, size=SIZE):
    """RGB frames n in ``wanted`` of a concat list or a file."""
    inp = J.concat_input_args(list_or_file)
    expr = "+".join(f"eq(n\\,{n})" for n in wanted)
    r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", *inp, "-vf", f"select={expr},format=rgb24",
                        "-vsync", "0", "-f", "rawvideo", "-"], capture_output=True)
    arr = np.frombuffer(r.stdout, dtype=np.uint8).reshape(-1, size[1], size[0], 3).astype(float)
    return dict(zip(sorted(wanted), arr))


@pytest.fixture
def small_lower_third(monkeypatch):
    """The real lower-third is a 1920x1080 PNG; here it is a small opaque black box lower left, so the test is fast and exact."""
    from PIL import Image, ImageDraw
    from src.render import titles

    def fake(kicker, title, subtitle, out_path, **kw):
        img = Image.new("RGBA", SIZE, (0, 0, 0, 0))
        ImageDraw.Draw(img).rectangle((10, 120, 150, 170), fill=(0, 0, 0, 255))
        img.save(out_path)
        return Path(out_path)

    monkeypatch.setattr(titles, "render_lower_third", fake)


@needs_ffmpeg
def test_a_lower_third_is_drawn_in_its_group_on_the_snapped_frame(rig, small_lower_third):
    asm, files, calls = rig
    card = dict(card_kicker="CHAPTER I", card_title="Porto Moniz", card_subtitle="Sao Vicente")
    with_lt, without = storyboard(**card), storyboard()
    pic, starts, total = asm.render_picture(with_lt, hit_times=(0.9, 7.0))
    assert len(calls) == 2                                      # the cut into shot 3 (5.2 s) lies inside the 0.9 to 6.0 s lower-third: no boundary there
    ref, _, _ = asm.render_picture(without)
    assert J.read_header(pic) != J.read_header(ref)
    at = 27                                                     # 0.6 s + 0.3 s is within half a second of the hit at 0.9 s
    wanted = [at - 1, at + 45, at + 100, at + 153 + 5]
    a, b = frames_rgb(pic, wanted), frames_rgb(ref, wanted)
    box = (slice(125, 165), slice(15, 145))
    diff = {n: float(np.abs(a[n][box] - b[n][box]).mean()) for n in wanted}
    assert diff[at - 1] < 4 and diff[at + 153 + 5] < 4          # only grain differs outside the lower-third's life
    assert diff[at + 45] > 15 and diff[at + 100] > 15           # the black box is there, faded in, over a coloured shot
    pic2, _, _ = asm.render_picture(with_lt, hit_times=(5.0,))  # a hit more than half a second away moves nothing
    assert J.read_header(pic2) == J.read_header(render_without_hits(asm, with_lt))


def render_without_hits(asm, sb):
    return asm.render_picture(sb)[0]


@needs_ffmpeg
def test_final_encode_refuses_a_picture_rendered_with_other_hit_times(rig, tmp_path, small_lower_third):
    asm, _, _ = rig
    sb = storyboard(card_kicker="K", card_title="Title")
    pic, starts, total = asm.render_picture(sb, hit_times=(0.9,))
    wav = silent_wav(tmp_path / "a.wav", total)
    with pytest.raises(ValueError, match="hit_times"):
        asm.final_encode(pic, wav, sb, starts, total, tmp_path / "out" / "film.mp4")
    out = asm.final_encode(pic, wav, sb, starts, total, tmp_path / "out" / "film.mp4", hit_times=(0.9,))
    assert out.exists()


@needs_ffmpeg
def test_new_path_matches_the_old_one_in_frames_and_looks(rig, tmp_path):
    """Old: one xfade chain to a picture file, then a full-length finishing pass and the delivery encode. New: finished groups."""
    asm, files, _ = rig
    sb = storyboard()
    pic, starts, total = asm.render_picture(sb)
    new = asm.final_encode(pic, silent_wav(tmp_path / "a.wav", total), sb, starts, total, tmp_path / "out" / "new.mp4")

    from src.director import layout as L
    segs, trans = L.build(sb, asm.policy)
    real = asm.render_segments(sb, segs)
    c = I.select()
    picture = tmp_path / "old_picture.mov"
    _render_chain(real, trans, picture, 0.0, 2.0, c.encode_args(), c.pix_fmt, I.TAG_FILTER)
    old = tmp_path / "out" / "old.mp4"
    r = subprocess.run(["ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(picture), "-vf",
                        f"{color.finishing_filter()},format=yuv420p", "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
                        "-r", "30", "-an", "-t", f"{total:.3f}", str(old)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert probe_frames(new) == probe_frames(old) == round(total * 30)
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-i", str(new), "-i", str(old), "-lavfi", "ssim", "-f", "null", "-"],
                       capture_output=True, text=True)
    ssim = float([ln for ln in r.stderr.splitlines() if "SSIM Y" in ln][-1].split("All:")[1].split()[0])
    assert ssim > 0.98, ssim
