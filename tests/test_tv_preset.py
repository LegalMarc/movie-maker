"""The TV delivery preset: `tv-4k-hdr` and `appletv-hdr` at 3840x2160 on a tiny synthetic HLG master.

The master is one second of a generated 4K picture in the HDR master's own encode (HEVC Main10, HLG tags), so the presets run the real
x265 and loudness path at 4K. The checks are the file's tags, size, codec tag, rate ceiling and loudness, and the refusals.
"""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from src.audio.master import measure
from src.core.manifest import ProjectManifest
from src.render import delivery as D
from src.render.assembler import hdr_master_args

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
HLG = {"color_primaries": "bt2020", "color_transfer": "arib-std-b67", "color_space": "bt2020nc"}


def _ff(*args):
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-nostdin", *args], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def _probe(path, entries="codec_name,profile,pix_fmt,width,height,color_range,color_space,color_transfer,color_primaries,codec_tag_string,bit_rate"):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", f"stream={entries}", "-of", "json", str(path)],
                       capture_output=True, text=True)
    return json.loads(r.stdout)["streams"][0]


def _masters(tmp_path, size="3840x2160", seconds=1):
    w, h = (int(x) for x in size.split("x"))
    sdr, hdr_m = tmp_path / "film.mp4", tmp_path / "film.hdr.mp4"
    _ff("-f", "lavfi", "-i", f"testsrc2=s={size}:r=30:d={seconds}", "-f", "lavfi", "-i", f"sine=f=440:d={seconds}:sample_rate=48000",
        "-vf", "format=yuv420p,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv", "-c:v", "libx264", "-preset", "ultrafast",
        "-pix_fmt", "yuv420p", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-c:a", "aac", "-shortest", str(sdr))
    _ff("-f", "lavfi", "-i", f"testsrc2=s={size}:r=30:d={seconds}", "-f", "lavfi", "-i", f"sine=f=440:d={seconds}:sample_rate=48000",
        "-vf", "format=yuv420p10le", *hdr_master_args(w, h, 30), "-c:a", "aac", "-shortest", str(hdr_m))
    return sdr, hdr_m


@pytest.fixture(scope="module")
def masters4k(tmp_path_factory):
    return _masters(tmp_path_factory.mktemp("tv4k"))


def test_tv_4k_hdr_is_in_the_table_and_is_hdr_hevc_main10_at_streaming_rates():
    p = D.get_preset("tv-4k-hdr")
    assert "tv-4k-hdr" in D.IMPLEMENTED and p.kind == "transcode" and p.output == "hlg2020"
    assert (p.video_codec, p.tag, p.short_side, p.min_short_side, p.audio_kbps, p.loudness_i, p.true_peak) == ("libx265", "hvc1", 2160, 2160, 384, -16.0, -1.0)
    assert 25000 <= p.maxrate_kbps <= 40000 and not p.scale_maxrate, "an absolute ceiling in the 25 to 40 Mbps band, not scaled by the pixel count"
    youtube = D.get_preset("youtube-4k")
    assert youtube.output == "sdr709" and youtube.video_codec == "libx264", "youtube-4k stays the SDR file"
    assert "youtube-4k" in D.IMPLEMENTED and "appletv-hdr" in D.IMPLEMENTED


def test_the_hdr_arguments_fix_the_ceiling_for_tv_4k_and_scale_it_for_appletv():
    src4k = D.SourceInfo(10.0, 3840, 2160, 30.0, True, "hevc", "arib-std-b67")
    tv = D.hdr_video_args(D.get_preset("tv-4k-hdr"), src4k)
    tv_params = tv[tv.index("-x265-params") + 1]
    assert "vbv-maxrate=40000" in tv_params and "vbv-bufsize=80000" in tv_params and tv[tv.index("-preset") + 1] == "medium"
    atv = D.hdr_video_args(D.get_preset("appletv-hdr"), src4k)
    assert "vbv-maxrate=100000" in atv[atv.index("-x265-params") + 1] and atv[atv.index("-preset") + 1] == "slow", "appletv-hdr is unchanged: 25 Mbps at 1080p, by the pixel count"
    for args in (tv, atv):
        assert args[args.index("-profile:v") + 1] == "main10" and args[args.index("-tag:v") + 1] == "hvc1" and "atc-sei=18" in args[args.index("-x265-params") + 1]


@needs_ffmpeg
def test_tv_4k_hdr_keeps_3840x2160_hlg_main10_hvc1_and_the_tv_loudness(masters4k, tmp_path):
    sdr, h = masters4k
    for f in (sdr, h):
        shutil.copy2(f, tmp_path / f.name)
    res = D.deliver(tmp_path / sdr.name, ["tv-4k-hdr"], say=lambda m: None)[0]
    out = Path(res["output"])
    assert out.name == "film.tv-4k-hdr.mp4"
    p = _probe(out)
    assert (p["codec_name"], p["profile"], p["pix_fmt"], p["codec_tag_string"]) == ("hevc", "Main 10", "yuv420p10le", "hvc1")
    assert (p["width"], p["height"]) == (3840, 2160) and {k: p[k] for k in HLG} == HLG and p["color_range"] == "tv"
    assert res["transfer"] == "arib-std-b67" and res["bitrate_kbps"] <= 40000 * 1.1
    after = measure(out)
    assert abs(after["I"] + 16.0) <= D.LOUDNESS_TOLERANCE_LU + 0.2 and after["TP"] <= -0.95, after


@needs_ffmpeg
def test_appletv_hdr_works_at_4k_too(masters4k, tmp_path):
    sdr, h = masters4k
    for f in (sdr, h):
        shutil.copy2(f, tmp_path / f.name)
    res = D.deliver(tmp_path / sdr.name, ["appletv-hdr"], say=lambda m: None)[0]
    p = _probe(res["output"])
    assert (p["codec_name"], p["profile"], p["pix_fmt"], p["codec_tag_string"]) == ("hevc", "Main 10", "yuv420p10le", "hvc1")
    assert (p["width"], p["height"]) == (3840, 2160) and {k: p[k] for k in HLG} == HLG


@needs_ffmpeg
def test_tv_4k_hdr_refuses_a_1080p_hdr_master_and_a_missing_one(tmp_path):
    sdr, h = _masters(tmp_path, "1920x1080", 1)
    with pytest.raises(D.DeliveryError, match="never upscaled"):
        D.deliver(sdr, ["tv-4k-hdr"])
    h.unlink()
    with pytest.raises(D.DeliveryError, match="HDR master"):
        D.deliver(sdr, ["tv-4k-hdr"])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["film.mp4"], "nothing written"


def test_the_manifest_accepts_the_tv_preset_in_delivery_auto():
    m = ProjectManifest(title="t", delivery={"auto": ["family-preview", "tv-4k-hdr"]})
    assert m.delivery.auto == ["family-preview", "tv-4k-hdr"]
    with pytest.raises(ValueError, match="unknown delivery preset"):
        ProjectManifest(title="t", delivery={"auto": ["tv-8k"]})
