"""ProRes render intermediates: the codec choice, its place in every cache key, and what a real encode keeps (10-bit
4:2:2, BT.709 tags, exact frame count)."""
import json
import shutil
import subprocess

import pytest

from src.core.models import MediaType, TimelineClip
from src.render import intermediate as I

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


@pytest.fixture(autouse=True)
def fresh_choice(monkeypatch):
    """Each test decides the codec itself; the cached process-wide choice is restored afterwards."""
    monkeypatch.delenv("MOVIE_MAKER_INTERMEDIATE", raising=False)
    monkeypatch.delenv("MOVIE_MAKER_PRORES_PROFILE", raising=False)
    I.select.cache_clear()
    yield
    I.select.cache_clear()


def clip(src, **kw):
    base = dict(clip_id="c1", asset_id="a", source_path=str(src), media_type=MediaType.VIDEO, duration_sec=2.0, source_in_sec=1.0)
    base.update(kw)
    return TimelineClip(**base)


def test_codec_id_names_encoder_profile_and_pixel_format(monkeypatch):
    monkeypatch.setenv("MOVIE_MAKER_INTERMEDIATE", "prores_ks")
    monkeypatch.setenv("MOVIE_MAKER_PRORES_PROFILE", "standard")
    assert I.codec_id() == "prores_ks:standard:yuv422p10le"
    c = I.select()
    assert c.suffix == ".mov" and c.pix_fmt == "yuv422p10le"
    args = c.encode_args()
    assert args[:2] == ["-c:v", "prores_ks"] and args[args.index("-profile:v") + 1] == "standard"
    assert "yuv422p10le" in c.format_filter() and "color_trc=bt709" in c.format_filter()


def test_forced_values_are_validated(monkeypatch):
    monkeypatch.setenv("MOVIE_MAKER_INTERMEDIATE", "libx264")
    with pytest.raises(ValueError):
        I.select()
    I.select.cache_clear()
    monkeypatch.setenv("MOVIE_MAKER_INTERMEDIATE", "prores_ks")
    monkeypatch.setenv("MOVIE_MAKER_PRORES_PROFILE", "4444")
    with pytest.raises(ValueError):
        I.select()


def test_hardware_encoder_is_preferred_and_software_is_the_fallback(monkeypatch):
    tried = []

    def works(encoder, profile):
        tried.append(encoder)
        return encoder == "prores_ks"

    monkeypatch.setattr(I, "_works", works)
    assert I.select().encoder == "prores_ks" and tried == ["prores_videotoolbox", "prores_ks"]
    I.select.cache_clear()
    monkeypatch.setattr(I, "_works", lambda e, p: e == "prores_videotoolbox")
    assert I.select().encoder == "prores_videotoolbox"
    I.select.cache_clear()
    monkeypatch.setattr(I, "_works", lambda e, p: False)
    with pytest.raises(RuntimeError):
        I.select()


def test_the_choice_is_made_once_per_process(monkeypatch):
    calls = []
    monkeypatch.setattr(I, "_works", lambda e, p: calls.append(e) or True)
    I.select()
    I.select()
    I.codec_id()
    assert calls == ["prores_videotoolbox"]


def test_clip_key_carries_the_codec_so_h264_and_prores_caches_never_mix(tmp_path, monkeypatch):
    from src.render.assembler import VideoAssembler

    src = tmp_path / "v.mov"
    src.write_bytes(b"v" * 50)
    a = VideoAssembler(tmp_path / "c", tmp_path / "o")
    monkeypatch.setenv("MOVIE_MAKER_INTERMEDIATE", "prores_ks")
    k_ks = a.clip_key(clip(src))
    I.select.cache_clear()
    monkeypatch.setenv("MOVIE_MAKER_INTERMEDIATE", "prores_videotoolbox")
    k_vt = a.clip_key(clip(src))
    I.select.cache_clear()
    monkeypatch.setenv("MOVIE_MAKER_PRORES_PROFILE", "standard")
    k_std = a.clip_key(clip(src))
    assert len({k_ks, k_vt, k_std}) == 3
    # the shot file name is {clip_id}_{key}.mov: nothing of the H.264 era (.mp4) can be mistaken for it
    out = a.clip_dir / f"{clip(src).clip_id}_{k_std}{I.select().suffix}"
    assert out.suffix == ".mov"


@needs_ffmpeg
@pytest.mark.parametrize("encoder", ["prores_ks", "prores_videotoolbox"])
def test_a_real_intermediate_is_10_bit_422_tagged_bt709_and_frame_exact(tmp_path, monkeypatch, encoder):
    monkeypatch.setenv("MOVIE_MAKER_INTERMEDIATE", encoder)
    c = I.select()
    if not I._works(encoder, c.profile):
        pytest.skip(f"{encoder} does not work on this machine")
    out = tmp_path / "x.mov"
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=30",
           "-vf", f"format=yuv420p,{c.format_filter()}", "-frames:v", "37", *c.encode_args(), str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                            "stream=codec_name,pix_fmt,color_range,color_space,color_transfer,color_primaries,nb_read_frames",
                            "-of", "json", str(out)], capture_output=True, text=True, check=True)
    s = json.loads(probe.stdout)["streams"][0]
    assert s["codec_name"] == "prores" and s["pix_fmt"] == "yuv422p10le"
    assert (s["color_range"], s["color_space"], s["color_transfer"], s["color_primaries"]) == ("tv", "bt709", "bt709", "bt709")
    assert int(s["nb_read_frames"]) == 37


def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                        "stream=codec_name,pix_fmt,width,height,color_space,color_transfer,color_primaries,nb_read_frames", "-of", "json",
                        str(path)], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)["streams"][0]


@needs_ffmpeg
@pytest.mark.parametrize("size,name", [("1280x720", "landscape"), ("360x640", "portrait")])
def test_assembler_shots_are_prores_tagged_and_frame_exact(tmp_path, monkeypatch, size, name):
    """The 16:9 grade runs in 10 bits; a portrait source goes through the 8-bit blurred-fill graph and is widened at the end."""
    from src.render.assembler import VideoAssembler

    monkeypatch.setenv("MOVIE_MAKER_INTERMEDIATE", "prores_ks")
    monkeypatch.setenv("MOVIE_MAKER_PRORES_PROFILE", "proxy")
    src = tmp_path / f"{name}.mp4"
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc2=s={size}:r=30", "-t", "2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src)], check=True)
    a = VideoAssembler(tmp_path / "c", tmp_path / "o", width=640, height=360)
    c = clip(src, duration_sec=1.0, source_in_sec=0.0)
    out = a.render_clip(c)
    assert out.suffix == ".mov" and not out.with_suffix(".part.mov").exists()
    s = probe(out)
    assert (s["codec_name"], s["pix_fmt"], s["width"], s["height"]) == ("prores", "yuv422p10le", 640, 360)
    assert (s["color_space"], s["color_transfer"], s["color_primaries"]) == ("bt709", "bt709", "bt709")
    assert int(s["nb_read_frames"]) == 30
    assert a.render_clip(c) == out                                               # second call is a cache hit


@needs_ffmpeg
def test_ken_burns_stills_take_the_intermediate_codec(tmp_path, monkeypatch):
    from PIL import Image
    from src.render import framing

    monkeypatch.setenv("MOVIE_MAKER_INTERMEDIATE", "prores_ks")
    monkeypatch.setenv("MOVIE_MAKER_PRORES_PROFILE", "proxy")
    c = I.select()
    img = Image.new("RGB", (1600, 900), (40, 90, 160))
    out = framing.render_ken_burns(img, framing.Rect(0, 0, 1600, 900), framing.Rect(100, 50, 1400, 787.5), 0.5, 30, 640, 360,
                                   tmp_path / "kb.mov", codec_args=c.encode_args(), pix_fmt=c.pix_fmt)
    s = probe(out)
    assert (s["codec_name"], s["pix_fmt"], s["color_transfer"]) == ("prores", "yuv422p10le", "bt709") and int(s["nb_read_frames"]) == 15


@needs_ffmpeg
def test_assembler_card_is_a_prores_intermediate(tmp_path, monkeypatch):
    from src.render.assembler import VideoAssembler

    monkeypatch.setenv("MOVIE_MAKER_INTERMEDIATE", "prores_ks")
    monkeypatch.setenv("MOVIE_MAKER_PRORES_PROFILE", "proxy")
    a = VideoAssembler(tmp_path / "c", tmp_path / "o", width=640, height=360)
    out = a.render_card("end", {"title": "Fim", "subtitle": "x"}, 1.0)
    s = probe(out)
    assert out.suffix == ".mov" and s["pix_fmt"] == "yuv422p10le" and int(s["nb_read_frames"]) == 30
