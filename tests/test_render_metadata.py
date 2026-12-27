"""Chapters, container tags and the YouTube description (src/render/metadata.py)."""
import json
import math
import subprocess
from datetime import datetime
from pathlib import Path

import pytest

from src.core.manifest import ProjectManifest
from src.core.models import Chapter, MapSceneSpec, MediaAsset, MediaType, NarrativeStoryboard, TimelineClip
from src.director import layout as L
from src.render import metadata as M
from src.render.metadata import ChapterMark


def _clip(cid, dur, section="chapter", asset=None):
    return TimelineClip(clip_id=cid, asset_id=asset or f"{cid}.jpg", source_path=f"/x/{cid}.jpg", media_type=MediaType.PHOTO,
                        duration_sec=dur, section=section, transition_in="cut")


def _chapter(i, title, clip_dur, n_clips, map_sec):
    return Chapter(chapter_id=f"c{i}", title=f"Long name of {title}", location_name=title, card_title=title,
                   card_kicker=f"CHAPTER {i}", card_subtitle="sub",
                   map_scene=MapSceneSpec(scene_id=f"m{i}", title=title, from_lat=0, from_lon=0, to_lat=1, to_lon=1,
                                          duration_sec=map_sec, pin_label=title),
                   clips=[_clip(f"c{i}_{j}", clip_dur, asset=f"c{i}_{j}.jpg") for j in range(n_clips)])


def make_storyboard(clip_dur=1.5, map_sec=1.5, n_clips=2, cold=True, reprise=True, end=True, cold_dur=1.5) -> NarrativeStoryboard:
    sb = NarrativeStoryboard(
        title="Forty", theme="t", user_prompt="p",
        cold_open=[_clip("cold0", cold_dur, "cold_open"), _clip("cold1", cold_dur, "cold_open")] if cold else [],
        opening_card={"title": "Forty", "kicker": "K", "subtitle": "S"}, opening_card_sec=1.5,
        chapters=[_chapter(1, "Porto Moniz", clip_dur, n_clips, map_sec), _chapter(2, "Sete Verdades", clip_dur, n_clips, map_sec),
                  _chapter(3, "Machico", clip_dur, n_clips, map_sec)],
        reprise=[_clip("rep0", 2.0, "reprise")] if reprise else [],
        end_card={"title": "Thank you", "kicker": "K", "subtitle": "S"} if end else None, end_card_sec=2.0)
    L.apply_layout(sb)
    return sb


def test_chapter_marks_follow_the_layout():
    sb = make_storyboard()
    marks = M.chapter_marks(sb)
    assert [m.title for m in marks] == ["Opening", "Porto Moniz", "Sete Verdades", "Machico", "Reprise", "Thank you"]
    assert marks[0].start_sec == 0.0
    st = L.segment_starts(sb)
    assert marks[1].start_sec == pytest.approx(st["map:c1"])   # a chapter starts at its map
    assert marks[4].start_sec == pytest.approx(st["clip:rep0"])
    assert marks[5].start_sec == pytest.approx(st["end"])
    assert marks[-1].end_sec == pytest.approx(sb.actual_duration_sec)
    for a, b in zip(marks, marks[1:]):
        assert a.end_sec == b.start_sec   # contiguous, no overlaps


def test_chapter_marks_without_cold_open_title_or_end():
    sb = make_storyboard(cold=False, reprise=False, end=False)
    sb.opening_card = None
    L.apply_layout(sb)
    marks = M.chapter_marks(sb)
    assert [m.title for m in marks] == ["Porto Moniz", "Sete Verdades", "Machico"]
    assert marks[0].start_sec == 0.0


def _marks(*spec):
    out, t = [], 0.0
    for title, d in spec:
        out.append(ChapterMark(title, t, t + d))
        t += d
    return out


def test_youtube_description_format():
    marks = _marks(("Opening", 30), ("Porto Moniz", 70), ("Sete Verdades", 3720), ("Reprise", 40))
    text, warnings = M.youtube_description("Forty", "A film.\nAbout a trip.", marks)
    assert warnings == []
    assert text == ("Forty\n\nA film. About a trip.\n\n0:00 Opening\n0:30 Porto Moniz\n1:40 Sete Verdades\n1:03:40 Reprise\n")


def test_youtube_description_without_summary():
    text, _ = M.youtube_description("Forty", None, _marks(("A", 20), ("B", 20), ("C", 20)))
    assert text == "Forty\n\n0:00 A\n0:20 B\n0:40 C\n"


def test_youtube_chapters_first_at_zero_and_each_at_least_ten_seconds():
    marks = _marks(("Opening", 4), ("One", 60), ("Two", 60), ("Three", 60), ("End", 6))
    yt, warnings = M.youtube_chapters(marks)
    assert yt[0].start_sec == 0.0
    assert [m.title for m in yt] == ["Opening", "Two", "Three"]   # "One" went into the 4 s opening, "End" into "Three"
    assert all(m.duration_sec >= 10 for m in yt)
    assert len(warnings) == 2


def test_youtube_short_first_chapter_absorbs_the_next_marker():
    yt, _ = M.youtube_chapters(_marks(("Opening", 4), ("One", 60), ("Two", 60), ("Three", 60)))
    assert [(m.title, m.start_sec) for m in yt] == [("Opening", 0.0), ("Two", 64.0), ("Three", 124.0)]


def test_youtube_short_last_chapter_is_merged_into_the_previous():
    yt, w = M.youtube_chapters(_marks(("A", 60), ("B", 60), ("C", 60), ("End", 6)))
    assert [m.title for m in yt] == ["A", "B", "C"]
    assert yt[-1].end_sec == 186.0 and "End" in w[0]


def test_youtube_needs_three_chapters_else_no_timestamps():
    text, warnings = M.youtube_description("Forty", "S", _marks(("A", 60), ("B", 60)))
    assert "0:00" not in text and text == "Forty\n\nS\n"
    assert any("no timestamps" in w for w in warnings)


def test_youtube_durations_are_judged_on_the_whole_seconds_shown():
    # 9.9 s of real time between the shown times 0:00 and 0:09 floors to 9 s: too short
    marks = [ChapterMark("A", 0.0, 9.9), ChapterMark("B", 9.9, 70.0), ChapterMark("C", 70.0, 130.0), ChapterMark("D", 130.0, 190.0)]
    yt, _ = M.youtube_chapters(marks)
    assert [m.title for m in yt] == ["A", "C", "D"]


def test_iso6709_matches_the_iphone_form():
    assert M.iso6709(32.7412, -16.6756) == "+32.7412-016.6756/"
    assert M.iso6709(-33.8688, 151.2093) == "-33.8688+151.2093/"


def _asset(i, lat, lon, when, inferred=False):
    return MediaAsset(id=f"c1_{i}.jpg", file_path=f"/x/{i}.jpg", media_type=MediaType.PHOTO, created_at=when, gps_lat=lat, gps_lon=lon,
                      gps_inferred=inferred)


def test_capture_info_uses_median_of_real_fixes_and_earliest_time():
    a = [_asset(0, 32.0, -16.0, datetime(2025, 5, 24, 9)), _asset(1, 32.2, -16.4, datetime(2025, 5, 23, 18)),
         _asset(2, 32.4, -16.2, datetime(2025, 5, 25, 7)), _asset(3, 10.0, 10.0, datetime(2025, 5, 26), inferred=True)]
    info = M.capture_info(a)
    assert info["first_capture"] == datetime(2025, 5, 23, 18)
    assert (info["lat"], info["lon"]) == (32.2, -16.2)
    assert M.capture_info([MediaAsset(id="n", file_path="n", media_type=MediaType.PHOTO)]) == {"first_capture": None, "lat": None, "lon": None}


def test_ffmetadata_escapes_special_characters_and_lists_chapters():
    txt = M.ffmetadata_text({"title": "A=B;C#D\\E", "provenance": '{"a":"x"}'}, [ChapterMark("One; two", 0.0, 1.5)])
    lines = txt.splitlines()
    assert lines[0] == ";FFMETADATA1"
    assert "title=A\\=B\\;C\\#D\\\\E" in lines
    assert "START=0" in lines and "END=1500" in lines and "title=One\\; two" in lines


def test_container_tags_prefer_the_manifest_date_and_skip_what_is_unknown():
    sb = make_storyboard()
    m = ProjectManifest(title="Forty", date="2025-05-20", description="  One  paragraph.\n")
    tags = M.container_tags(m, sb, [], "{}")
    assert tags["title"] == "Forty" and tags["date"] == "2025-05-20" and tags["creation_time"] == "2025-05-20T12:00:00Z"
    assert tags["description"] == "One paragraph." and tags["provenance"] == "{}"
    assert "location" not in tags
    tags = M.container_tags(ProjectManifest(title="Forty"), sb, [_asset(0, 32.0, -16.0, datetime(2025, 5, 24, 9))], None)
    assert tags["date"] == "2025-05-24" and tags["location"] == "+32.0000-016.0000/"
    assert "description" not in tags and "provenance" not in tags


# ---------------------------------------------------------------- a real remux, read back with ffprobe

def _synthetic_mp4(path: Path, seconds: float) -> Path:
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc=size=160x90:rate=30:duration={seconds}",
                    "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    "-shortest", str(path)], check=True)
    return path


def _ffprobe(path: Path) -> dict:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_format", "-show_chapters", "-show_streams", "-of", "json", str(path)],
                       capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


@pytest.fixture
def project(tmp_path):
    d = tmp_path / "proj"
    d.mkdir()
    (d / "story.yaml").write_text("title: Forty\n")
    m = ProjectManifest(title="Forty", description="Nine chapters across the island.", root=d)
    return m, d


def test_apply_to_master_writes_chapters_tags_and_provenance(tmp_path, project):
    manifest, pdir = project
    sb = make_storyboard()
    outdir = tmp_path / "outputs"
    outdir.mkdir()
    master = _synthetic_mp4(outdir / "film.mp4", math.ceil(sb.actual_duration_sec))
    (outdir / "film.storyboard.json").write_text(sb.model_dump_json())
    cache = tmp_path / "cache"
    cache.mkdir()
    assets = [_asset(0, 32.7, -16.6, datetime(2025, 5, 24, 9)).model_copy(update={"id": "c1_0.jpg"}),
              _asset(1, 32.9, -16.4, datetime(2025, 5, 23, 18)).model_copy(update={"id": "c2_0.jpg"})]
    (cache / "scan_manifest.json").write_text(json.dumps([a.model_dump(mode="json") for a in assets]))
    before = master.read_bytes()

    r = M.apply_to_master(manifest, master, cache_dir=cache)

    out = Path(r["output"])
    assert out == outdir / "film.meta.mp4" and master.read_bytes() == before   # new file, master untouched
    probe = _ffprobe(out)
    assert [c["tags"]["title"] for c in probe["chapters"]] == ["Opening", "Porto Moniz", "Sete Verdades", "Machico", "Reprise", "Thank you"]
    assert float(probe["chapters"][0]["start_time"]) == 0.0
    tags = probe["format"]["tags"]
    assert tags["title"] == "Forty"
    assert tags["date"] == "2025-05-23" and tags["creation_time"] == "2025-05-23T12:00:00Z"
    assert tags["location"] == "+32.8000-016.5000/"
    assert tags["description"] == "Nine chapters across the island."
    prov = json.loads(tags["provenance"])                  # the compact JSON survives the container intact
    assert prov["schema"] == 1 and "reconstructed" in prov and prov["options"]["command"] == "metadata"
    assert len(tags["provenance"].encode()) < 6000
    kinds = [s["codec_type"] for s in probe["streams"] if s["codec_type"] in ("video", "audio")]
    assert kinds == ["video", "audio"]
    assert [s["codec_name"] for s in probe["streams"] if s["codec_type"] in ("video", "audio")] == ["h264", "aac"]   # stream copy
    yt = Path(r["youtube_file"]).read_text()
    assert yt == "Forty\n\nNine chapters across the island.\n"   # a 6 s film has no chapter of 10 s: no timestamps, and a warning
    assert any("no timestamps" in w for w in r["warnings"])
    assert probe["chapters"] and M.probe_metadata(out)["chapters"][1]["title"] == "Porto Moniz"


def test_apply_to_master_reuses_the_render_provenance_when_present(tmp_path, project):
    manifest, _ = project
    sb = make_storyboard()
    master = _synthetic_mp4(tmp_path / "film.mp4", math.ceil(sb.actual_duration_sec))
    (tmp_path / "film.storyboard.json").write_text(sb.model_dump_json())
    (tmp_path / "film.render.json").write_text(json.dumps({"provenance": {"schema": 1, "code": {"commit": "abc123"}}}))
    r = M.apply_to_master(manifest, master, out=tmp_path / "new.mp4", cache_dir=tmp_path / "nocache")
    prov = json.loads(_ffprobe(Path(r["output"]))["format"]["tags"]["provenance"])
    assert prov["code"]["commit"] == "abc123" and "remuxed" in prov and "reconstructed" not in prov
    assert any("scan cache" in w for w in r["warnings"])


def test_apply_to_master_never_overwrites(tmp_path, project):
    manifest, _ = project
    sb = make_storyboard()
    master = _synthetic_mp4(tmp_path / "film.mp4", math.ceil(sb.actual_duration_sec))
    (tmp_path / "film.storyboard.json").write_text(sb.model_dump_json())
    with pytest.raises(ValueError):
        M.apply_to_master(manifest, master, out=master)
    M.apply_to_master(manifest, master, cache_dir=tmp_path)
    with pytest.raises(FileExistsError):
        M.apply_to_master(manifest, master, cache_dir=tmp_path)
    M.apply_to_master(manifest, master, cache_dir=tmp_path, force=True)
    with pytest.raises(FileNotFoundError):
        M.apply_to_master(manifest, tmp_path / "missing.mp4")


def test_planner_description_uses_the_same_marks():
    from src.director.planner import StoryPlanner
    sb = make_storyboard(clip_dur=6.0, map_sec=4.0, n_clips=3, cold_dur=6.0)
    text = StoryPlanner._youtube_description(sb)
    assert text.splitlines()[0] == "Forty" and "0:00 Opening" in text and "Porto Moniz" in text


def test_final_encode_muxes_chapters_and_tags_with_the_master(tmp_path, project):
    """The render path: final_encode takes the FFMETADATA file and the finished mp4 carries chapters and tags."""
    import numpy as np
    import soundfile as sf
    from src.render.assembler import VideoAssembler

    manifest, _ = project
    sb = make_storyboard()
    sb.width, sb.height = 160, 90
    segs, _, st, tot = L.layout(sb)
    starts = {s.path: t for s, t in zip(segs, st)}
    picture = _synthetic_mp4(tmp_path / "picture.mp4", tot + 0.5)
    wav = tmp_path / "mix.wav"
    tone = (0.1 * np.sin(2 * np.pi * 440 * np.arange(int(48000 * tot)) / 48000)).astype("float32")
    sf.write(str(wav), np.stack([tone, tone], axis=1), 48000)
    asm = VideoAssembler(tmp_path / "cache", tmp_path / "out", manifest=manifest, width=160, height=90, fps=30)
    meta, marks = M.prepare_metadata(manifest, sb, [], {"schema": 1, "code": {"commit": "abc"}}, tmp_path, "film", tot, starts)
    out = asm.final_encode(picture, wav, sb, starts, tot, tmp_path / "out" / "film.mp4", metadata=meta)
    probe = M.probe_metadata(out)
    assert [c["title"] for c in probe["chapters"]][:2] == ["Opening", "Porto Moniz"]
    assert probe["chapters"][-1]["end"] == pytest.approx(tot, abs=0.1)
    assert json.loads(probe["tags"]["provenance"])["code"]["commit"] == "abc" and probe["tags"]["title"] == "Forty"
