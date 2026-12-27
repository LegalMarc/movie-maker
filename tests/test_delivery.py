"""Delivery presets (O1) and the phone preview (Q7): table, size math, real encodes of a synthetic 10 s master.

The master is built with ffmpeg lavfi sources (no media archive, no model): 720p H.264 and AAC with chapters, a title tag
and a provenance tag, plus periodic loud clicks so the true-peak limiter has work to do. Each implemented preset is
encoded from it and the output is probed.
"""
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from src.audio.master import measure
from src.render import delivery as D

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="ffmpeg not installed")

DURATION = 10
META = """;FFMETADATA1
title=Delivery Test Film
provenance={"stage":"test","n":1}
[CHAPTER]
TIMEBASE=1/1000
START=0
END=3000
title=Opening
[CHAPTER]
TIMEBASE=1/1000
START=3000
END=7000
title=Middle
[CHAPTER]
TIMEBASE=1/1000
START=7000
END=10000
title=End
"""
CLICKS = "if(lt(mod(t,2),0.002),0.8,0)"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _probe(path: Path) -> dict:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-show_chapters", "-of", "json", str(path)],
                       capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def _stream(info: dict, kind: str) -> dict:
    return next(s for s in info["streams"] if s["codec_type"] == kind)


@pytest.fixture(scope="module")
def built_master(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("deliver")
    meta = d / "meta.txt"
    meta.write_text(META)
    out = d / "film.mp4"
    audio = f"aevalsrc='0.08*sin(2*PI*440*t)+{CLICKS}|0.08*sin(2*PI*660*t)+{CLICKS}':s=48000:d={DURATION}"
    subprocess.run(["ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", f"testsrc2=size=1280x720:rate=25:duration={DURATION}", "-f", "lavfi", "-i", audio, "-i", str(meta),
                    "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "320k",
                    "-map_metadata", "2", "-map_chapters", "2", "-movflags", "+faststart+use_metadata_tags", str(out)], check=True)
    for suffix, text in ((".render.json", "{}"), (".storyboard.json", "{}"), (".srt", "1\n00:00:00,000 --> 00:00:02,000\nHello\n")):
        (d / f"film{suffix}").write_text(text)
    return out


@pytest.fixture
def master(built_master, tmp_path) -> Path:
    """A private copy beside its sidecars, so tests (which may run in parallel) never share outputs."""
    for p in built_master.parent.glob("film*"):
        shutil.copy2(p, tmp_path / p.name)
    return tmp_path / "film.mp4"


@pytest.fixture
def master_hash(master) -> str:
    return _sha(master)


# ---------------------------------------------------------------- the table

def test_preset_table_is_valid():
    assert len(set(PRESET_NAMES := list(D.PRESETS))) == len(PRESET_NAMES)
    for name, p in D.PRESETS.items():
        assert p.name == name and p.summary and p.kind in ("transcode", "archive", "planned")
        if p.kind == "planned":
            assert p.waits_for, f"{name} must say which item it waits for"
        if p.kind == "transcode":
            assert p.video_codec and p.audio_kbps > 0 and p.loudness_i < 0 and p.true_peak <= -1.0
    assert set(D.IMPLEMENTED) == {"youtube-1080", "youtube-4k", "family-preview", "archival", "appletv-hdr", "tv-4k-hdr"}
    yt, fam = D.PRESETS["youtube-1080"], D.PRESETS["family-preview"]
    assert (yt.loudness_i, yt.true_peak, yt.video_codec, yt.audio_kbps, yt.short_side) == (-14.0, -1.0, "libx264", 320, 1080)
    assert yt.crf == 18 and 12000 <= yt.maxrate_kbps <= 16000
    assert (fam.loudness_i, fam.tag, fam.max_bytes, fam.video_codec) == (-16.0, "hvc1", 30_000_000, "libx265")


@pytest.mark.parametrize("name,item", [("social-9x16", "O4"), ("social-4x5", "O4")])
def test_placeholders_fail_with_the_item_they_wait_for(name, item, tmp_path):
    with pytest.raises(D.PresetNotImplemented, match=item):
        D.get_preset(name)
    with pytest.raises(D.PresetNotImplemented):
        D.deliver(tmp_path / "missing.mp4", [name])   # presets are checked before the master
    # with a real file: refused too, and nothing is written
    master = tmp_path / "m.mp4"
    master.write_bytes(b"x")
    with pytest.raises(D.PresetNotImplemented, match=item):
        D.deliver(master, [name])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["m.mp4"]


def test_unknown_preset_lists_the_choices():
    with pytest.raises(D.DeliveryError, match="youtube-1080"):
        D.get_preset("vhs")


def test_output_names():
    m = Path("/x/film.mp4")
    assert D.output_path(m, "youtube-1080") == Path("/x/film.youtube-1080.mp4")
    assert D.output_path(m, "family-preview") == Path("/x/film.family-preview.mp4")
    assert D.output_path(m, "archival") == Path("/x/film.archival")


# ---------------------------------------------------------------- size math

@pytest.mark.parametrize("duration", [10, 30, 60, 120, 180, 300, 450, 600, 900])
def test_plan_fits_the_cap_with_the_margin(duration):
    p = D.plan_family_preview(duration)
    planned_bytes = (p.video_kbps + p.audio_kbps) * 1000 / 8 * duration
    assert planned_bytes <= D.MAX_FAMILY_BYTES * D.FAMILY_SAFETY * 1.001
    assert p.video_kbps <= D.FAMILY_MAX_VIDEO_KBPS and p.audio_kbps in (D.FAMILY_AUDIO_KBPS, D.FAMILY_AUDIO_KBPS_LOW)
    assert p.short_side in D.FAMILY_LADDER


def test_longer_films_get_smaller_pictures_and_lower_rates():
    plans = [D.plan_family_preview(d) for d in (10, 120, 180, 450, 900)]
    assert [p.short_side for p in plans] == sorted((p.short_side for p in plans), reverse=True)
    assert [p.video_kbps for p in plans] == sorted((p.video_kbps for p in plans), reverse=True)
    assert plans[0].short_side == 720
    assert plans[3].short_side == 540 and 300 <= plans[3].video_kbps <= 450   # the 450 s v6 film


def test_plan_never_upscales_and_scales_the_cap():
    p = D.plan_family_preview(10, 640, 360)
    assert p.short_side == 360
    small = D.plan_family_preview(10, max_bytes=667_000)
    assert (small.video_kbps + small.audio_kbps) * 1000 / 8 * 10 <= 667_000
    assert small.video_kbps < D.plan_family_preview(10).video_kbps


def test_a_film_too_long_for_the_cap_is_refused():
    with pytest.raises(D.DeliveryError, match="shorter"):
        D.plan_family_preview(3600)
    with pytest.raises(ValueError):
        D.total_kbps_for(0)


def test_output_size_is_even_and_never_larger():
    assert D.output_size(1920, 1080, 432) == (768, 432)
    assert D.output_size(1080, 1920, 540) == (540, 960)          # portrait: the short side is the width
    assert D.output_size(640, 360, 1080) == (640, 360)
    assert D.output_size(1001, 563, 360) == (640, 360)
    for w, h in D.output_size(1281, 721, 540), D.output_size(333, 777, 270):
        assert w % 2 == 0 and h % 2 == 0


def test_retry_bitrate_comes_down_in_proportion():
    # 36 MB came out of a 600 kbps encode with 1.2 MB of audio; the cap is 30 MB
    k = D.retry_video_kbps(600, 36_000_000, 1_200_000, 30_000_000)
    assert k < 600 * (30_000_000 * D.FAMILY_RETRY_SAFETY - 1_200_000) / (36_000_000 - 1_200_000) + 1
    assert 400 < k < 520
    # already under the cap: the result is not lower than the plan by more than the 2 percent headroom
    assert D.retry_video_kbps(600, 20_000_000, 1_200_000, 30_000_000) > 600


# ---------------------------------------------------------------- encodes

def test_youtube_1080(master, master_hash):
    out = D.deliver(master, ["youtube-1080"], say=lambda m: None)[0]
    path = Path(out["output"])
    assert path == master.with_name("film.youtube-1080.mp4") and path.exists()
    info = _probe(path)
    v, a = _stream(info, "video"), _stream(info, "audio")
    assert v["codec_name"] == "h264" and v["profile"] == "High" and v["pix_fmt"] == "yuv420p"
    assert (v["width"], v["height"]) == (1280, 720)               # a 720p master is not upscaled to 1080p
    assert a["codec_name"] == "aac" and a["sample_rate"] == "48000" and a["channels"] == 2
    assert 200_000 <= int(a["bit_rate"]) <= 330_000
    m = measure(path)
    assert abs(m["I"] - (-14.0)) <= 0.5, m
    assert m["TP"] <= -1.0 + 0.05, m
    assert abs(float(info["format"]["duration"]) - DURATION) < 0.3
    assert _sha(master) == master_hash                            # the master was only read


def test_youtube_1080_keeps_chapters_tags_and_provenance(master):
    path = Path(D.deliver(master, ["youtube-1080"], say=lambda m: None)[0]["output"])
    info = _probe(path)
    assert [c["tags"]["title"] for c in info["chapters"]] == ["Opening", "Middle", "End"]
    tags = info["format"]["tags"]
    assert tags["title"] == "Delivery Test Film"
    assert json.loads(tags["provenance"]) == {"stage": "test", "n": 1}


def test_youtube_1080_downscales_a_bigger_master(tmp_path):
    big = tmp_path / "big.mp4"
    subprocess.run(["ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=2560x1440:rate=10:duration=2",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", str(big)], check=True)
    out = D.deliver(big, ["youtube-1080"], say=lambda m: None)[0]
    v = _stream(_probe(Path(out["output"])), "video")
    assert (v["width"], v["height"]) == (1920, 1080)


def test_family_preview_with_the_cap_scaled_to_the_duration(master, master_hash):
    cap = int(D.MAX_FAMILY_BYTES * DURATION / 450)               # the same bytes per second as 30 MB for the 450 s film
    out = D.deliver(master, ["family-preview"], force=True, max_bytes=cap, say=lambda m: None)[0]
    path = Path(out["output"])
    assert path == master.with_name("film.family-preview.mp4")
    assert path.stat().st_size <= cap, (path.stat().st_size, cap, out["attempts"])
    assert path.stat().st_size <= D.MAX_FAMILY_BYTES
    info = _probe(path)
    v, a = _stream(info, "video"), _stream(info, "audio")
    assert v["codec_name"] == "hevc" and v["codec_tag_string"] == "hvc1" and v["pix_fmt"] == "yuv420p"
    assert min(v["width"], v["height"]) <= 720
    assert a["codec_name"] == "aac" and a["sample_rate"] == "48000" and int(a["bit_rate"]) <= 110_000
    m = measure(path)
    assert abs(m["I"] - (-16.0)) <= 0.5, m
    assert m["TP"] <= -1.0 + 0.05, m
    assert [c["tags"]["title"] for c in info["chapters"]] == ["Opening", "Middle", "End"]
    assert json.loads(info["format"]["tags"]["provenance"]) == {"stage": "test", "n": 1}
    assert _sha(master) == master_hash


def test_family_preview_re_encodes_lower_when_the_first_try_is_over(master, monkeypatch):
    """Force a first attempt far over the cap: the loop must come back down under it."""
    real = D.plan_family_preview

    def greedy(*a, **kw):
        p = real(*a, **kw)
        return D.FamilyPlan(p.short_side, 2400, p.audio_kbps, p.target_bytes, p.max_bytes)

    monkeypatch.setattr(D, "plan_family_preview", greedy)
    cap = 400_000
    out = D.deliver(master, ["family-preview"], force=True, max_bytes=cap, say=lambda m: None)[0]
    assert len(out["attempts"]) >= 2
    assert out["attempts"][0]["bytes"] > cap >= out["attempts"][-1]["bytes"]
    assert Path(out["output"]).stat().st_size <= cap


def test_family_preview_that_cannot_fit_leaves_no_file(master):
    out = master.with_name("film.family-preview.mp4")
    with pytest.raises(D.DeliveryError):
        D.deliver(master, ["family-preview"], max_bytes=20_000, say=lambda m: None)
    assert not out.exists() and not list(master.parent.glob("*.part*")) and not list(master.parent.glob(".deliver_*"))


def test_archival_keeps_the_streams_and_sidecars(master, master_hash):
    out = D.deliver(master, ["archival"], say=lambda m: None)[0]
    folder = Path(out["output"])
    assert folder == master.with_name("film.archival") and folder.is_dir()
    assert _sha(folder / "film.mp4") == master_hash                # byte for byte: nothing re-encoded
    assert {"film.mp4", "film.render.json", "film.storyboard.json", "film.srt"} <= set(out["files"])
    sums = dict(line.split("  ")[::-1] for line in (folder / "SHA256SUMS").read_text().splitlines())
    assert all(_sha(folder / n) == s for n, s in sums.items()) and set(sums) == set(out["files"])
    assert out["master_sha256"] == master_hash
    assert json.loads((folder / "ARCHIVE.json").read_text())["master"] == "film.mp4"


def test_existing_output_needs_force_and_the_master_is_never_the_output(master, master_hash):
    D.deliver(master, ["youtube-1080"], force=True, say=lambda m: None)
    with pytest.raises(D.DeliveryError, match="exists"):
        D.deliver(master, ["youtube-1080"], say=lambda m: None)
    for name in D.IMPLEMENTED:
        assert D.output_path(master, name).resolve() != master.resolve()
    assert _sha(master) == master_hash


def test_a_master_without_audio_is_refused(tmp_path):
    silent = tmp_path / "silent.mp4"
    subprocess.run(["ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=10:duration=1",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(silent)], check=True)
    with pytest.raises(D.DeliveryError, match="no audio"):
        D.deliver(silent, ["youtube-1080"], say=lambda m: None)


# ---------------------------------------------------------------- manifest, render hook, CLI

def test_manifest_delivery_defaults_to_nothing_and_validates_names():
    from src.core.manifest import ProjectManifest
    assert ProjectManifest(title="T").delivery.auto == []
    assert ProjectManifest(title="T", delivery={"auto": ["family-preview"]}).delivery.auto == ["family-preview"]
    with pytest.raises(ValueError, match="unknown delivery preset"):
        ProjectManifest(title="T", delivery={"auto": ["vhs"]})


def test_deliver_auto_is_empty_by_default_and_never_raises(tmp_path, monkeypatch):
    from src.core.manifest import ProjectManifest
    assert D.deliver_auto(ProjectManifest(title="T"), tmp_path / "x.mp4") == []
    m = ProjectManifest(title="T", delivery={"auto": ["family-preview"]})
    said = []
    res = D.deliver_auto(m, tmp_path / "missing.mp4", say=said.append)
    assert res and "error" in res[0] and "master not found" in res[0]["error"] and any("WARNING" in s for s in said)


def test_deliver_auto_produces_the_preview(master):
    from src.core.manifest import ProjectManifest
    m = ProjectManifest(title="T", delivery={"auto": ["family-preview"]})
    said = []
    res = D.deliver_auto(m, master, say=said.append)
    assert res[0]["preset"] == "family-preview" and res[0]["bytes"] <= D.MAX_FAMILY_BYTES
    assert any("family-preview" in s and "MB" in s for s in said)


def test_notify_is_a_no_op():
    assert D.notify_render_finished({"output": "x"}) is None


def test_cli_lists_deliver_and_refuses_a_placeholder(tmp_path):
    from src import cli
    assert "deliver" in CliRunner().invoke(cli.app, ["--help"]).output
    proj = tmp_path / "story.yaml"
    proj.write_text("title: T\n")
    master = tmp_path / "m.mp4"
    master.write_bytes(b"x")
    r = CliRunner().invoke(cli.app, ["deliver", "--project", str(proj), "--master", str(master), "--preset", "social-9x16"])
    assert r.exit_code == 1 and "O4" in r.output
