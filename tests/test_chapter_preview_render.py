"""Q3: the picture and encode side of the chapter preview on synthetic media (lavfi colour shots standing in for cached shot renders):
the assembler at a size other than 1080p draws its cards and lower-thirds at that size and scales the animated map, the chapter's picture
can end on a hard cut, and the preview file has the layout's length with picture and sound."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from PIL import Image

from src.core.models import Chapter, MediaType, NarrativeStoryboard, TimelineClip
from src.director import layout as L
from src.render import intermediate as I
from src.render import preview as PV
from src.render.assembler import VideoAssembler

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
SIZE = (320, 180)


@pytest.fixture(autouse=True)
def software_proxy_codec(monkeypatch):
    monkeypatch.setenv("MOVIE_MAKER_INTERMEDIATE", "prores_ks")
    monkeypatch.setenv("MOVIE_MAKER_PRORES_PROFILE", "proxy")
    I.select.cache_clear()
    yield
    I.select.cache_clear()


def probe(path: Path) -> dict:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,codec_type,width,height,nb_frames:format=duration", "-of", "json", str(path)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    return {"streams": {s["codec_type"]: s for s in d["streams"]}, "duration": float(d["format"]["duration"])}


def colour_clip(path: Path, colour: str, seconds: float, size=SIZE) -> Path:
    c = I.select()
    r = subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", f"color=c={colour}:s={size[0]}x{size[1]}:r=30,{c.format_filter()}",
                        "-t", str(seconds), *c.encode_args(), str(path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return path


def last_frame_luma(video: Path, tmp: Path) -> float:
    png = tmp / "last.png"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-sseof", "-0.1", "-i", str(video), "-frames:v", "1", str(png)], check=True)
    return float(np.asarray(Image.open(png).convert("L")).mean())


def chapter_sb(n=4, dur=2.0):
    clips = [TimelineClip(clip_id=f"c{i}", asset_id=f"a{i}", source_path=f"/nope/{i}.mov", media_type=MediaType.VIDEO, duration_sec=dur,
                          transition_in="cut" if i % 2 == 0 else "dissolve") for i in range(n)]
    sb = NarrativeStoryboard(title="t", theme="x", user_prompt="", width=SIZE[0], height=SIZE[1],
                             chapters=[Chapter(chapter_id="ch1", title="One", location_name="x", clips=clips)])
    L.apply_layout(sb)
    return sb


@pytest.fixture
def asm(tmp_path, monkeypatch):
    a = VideoAssembler(tmp_path / "cache", tmp_path / "out", width=SIZE[0], height=SIZE[1], jobs=2)
    files = {f"c{i}": colour_clip(tmp_path / f"shot{i}.mov", "white", 2.0) for i in range(4)}
    monkeypatch.setattr(a, "render_clip", lambda clip: files[clip.clip_id])
    return a


def test_artwork_drawn_at_1080p_is_scaled_when_the_render_is_another_size(tmp_path):
    full = VideoAssembler(tmp_path / "c1", tmp_path / "o1", width=1920, height=1080)
    small = VideoAssembler(tmp_path / "c2", tmp_path / "o2", width=SIZE[0], height=SIZE[1])
    assert full._scale_artwork() == "" and small._scale_artwork() == "scale=320:180:flags=lanczos,"
    png = tmp_path / "lt.png"
    Image.new("RGBA", (1920, 1080), (255, 255, 255, 120)).save(png)
    clip = small._lower_third_clip(str(png))
    assert (probe(clip)["streams"]["video"]["width"], probe(clip)["streams"]["video"]["height"]) == SIZE     # not cropped at the corner by a 1080p overlay


def test_an_animated_map_is_drawn_at_the_reference_size_and_scaled_down(tmp_path):
    asm = VideoAssembler(tmp_path / "c", tmp_path / "o", width=SIZE[0], height=SIZE[1], map_reference=(1920, 1080))
    assert (asm.map_animator.width, asm.map_animator.height) == (1920, 1080) and asm.map_reference == (1920, 1080)
    src = tmp_path / "map_to_x_abc123.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=s=1920x1080:r=30", "-t", "0.5", "-pix_fmt", "yuv420p", str(src)], check=True)
    scaled = asm._scaled_map(src)
    v = probe(scaled)["streams"]["video"]
    assert (v["width"], v["height"]) == SIZE and scaled.name.startswith("mapscaled_map_to_x_abc123_")
    mtime = scaled.stat().st_mtime_ns
    assert asm._scaled_map(src) == scaled and scaled.stat().st_mtime_ns == mtime                  # cached by the source's name and the size
    same = VideoAssembler(tmp_path / "c3", tmp_path / "o3", width=1920, height=1080, map_reference=(1920, 1080))
    assert same.map_reference is None                                                              # no scaling when the sizes already match


def test_the_chapter_picture_ends_on_a_hard_cut_and_the_film_picture_fades_out(asm, tmp_path):
    sb = chapter_sb()
    sound = tmp_path / "s.wav"
    sf.write(str(sound), np.zeros((int(7.5 * 48000), 2), dtype="float32"), 48000, subtype="FLOAT")
    pic, _starts, total = asm.render_picture(sb, fade_out=0.0)
    hard = PV.encode_preview(pic, sound, tmp_path / "hard.mp4", total)
    pic2, _s2, total2 = asm.render_picture(sb)                                                      # the film's own default: a two second fade to black
    faded = PV.encode_preview(pic2, sound, tmp_path / "faded.mp4", total2)
    assert last_frame_luma(hard, tmp_path) > 200 and last_frame_luma(faded, tmp_path) < 40
    assert pic != pic2                                                                             # the group files are cached apart


def test_the_preview_file_has_the_layouts_length_with_h264_picture_and_aac_sound(asm, tmp_path):
    sb = chapter_sb(n=4)
    sound = tmp_path / "s.wav"
    sf.write(str(sound), (0.1 * np.random.RandomState(1).randn(int(8 * 48000), 2)).astype("float32"), 48000, subtype="FLOAT")
    pic, _starts, total = asm.render_picture(sb, fade_out=0.0)
    assert total == pytest.approx(sb.actual_duration_sec, abs=1 / 30)
    out = PV.encode_preview(pic, sound, tmp_path / "p.mp4", total)
    info = probe(out)
    assert info["streams"]["video"]["codec_name"] == "h264" and info["streams"]["audio"]["codec_name"] == "aac"
    assert (info["streams"]["video"]["width"], info["streams"]["video"]["height"]) == SIZE
    assert info["duration"] == pytest.approx(total, abs=0.1) and int(info["streams"]["video"]["nb_frames"]) == pytest.approx(total * 30, abs=2)
    assert not list(tmp_path.glob("*.part.mp4"))                                                    # written to a part file and renamed


def test_cut_audio_takes_the_window_and_fades_the_edges(tmp_path):
    n = 4 * 48000
    wav = tmp_path / "m.wav"
    sf.write(str(wav), np.full((n, 2), 0.5, dtype="float32"), 48000, subtype="FLOAT")
    out = PV.cut_audio(wav, tmp_path / "w.wav", 1.0, 2.0)
    x, sr = sf.read(str(out), dtype="float32")
    assert sr == 48000 and x.shape == (2 * 48000, 2) and abs(x[0, 0]) < 0.01 and abs(x[-1, 0]) < 0.01 and x[48000, 0] == pytest.approx(0.5)
    past = PV.cut_audio(wav, tmp_path / "p.wav", 3.5, 2.0)                                           # a window past the end is padded with silence
    y, _ = sf.read(str(past), dtype="float32")
    assert y.shape[0] == 2 * 48000 and np.abs(y[int(0.6 * 48000):]).max() == 0.0
