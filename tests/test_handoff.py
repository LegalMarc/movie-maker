"""Hand-off to an editing program (O6): FCPXML and OTIO timelines of the cut and audio stems of the mix."""

import json
import shutil
import subprocess
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from PIL import Image

from src.audio import stems as ST
from src.audio.loudness import SAMPLE_RATE
from src.audio.mix import MixParams, render_mix
from src.core.models import (Chapter, MapSceneSpec, MediaType, MotionEffect, NarrativeStoryboard, TimelineClip,
                             VoiceoverSegment)
from src.director import layout as L
from src.handoff import fcpxml, otio
from src.handoff import timeline as TLM
from src.handoff.run import HandoffError, StoredNarration, build_handoff, find_score
from src.render import transitions as TR

FPS = TR.FPS
DTD = Path("/Applications/iMovie.app/Contents/Frameworks/Interchange.framework/Versions/A/Resources/FCPXMLv1_10.dtd")
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


# ----------------------------------------------------------------------------- fixtures

def _video(path: Path, seconds: float = 8.0) -> Path:
    r = subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc=size=320x180:rate=30:duration={seconds}",
                        "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={seconds}", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-shortest", str(path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return path


def _still(path: Path, size=(400, 300)) -> Path:
    Image.new("RGB", size, (40, 90, 160)).save(path)
    return path


def _clip(cid, path, mtype, dur, **kw) -> TimelineClip:
    return TimelineClip(clip_id=cid, asset_id=Path(path).name, source_path=str(path), media_type=mtype, duration_sec=dur,
                        source_out_sec=kw.get("source_in_sec", 0.0) + dur, **kw)


@pytest.fixture
def film(tmp_path):
    """A small storyboard: title card, a map, two videos (one slow motion), two stills, an end card."""
    media = tmp_path / "media"
    media.mkdir()
    v1, v2 = _video(media / "a.mp4"), _video(media / "b.mp4")
    s1, s2 = _still(media / "c.jpg"), _still(media / "d.jpg", (300, 400))
    chap = Chapter(
        chapter_id="ch1", title="Harbour", location_name="Harbour", card_kicker="CHAPTER I", card_title="Harbour", card_subtitle="Morning",
        map_scene=MapSceneSpec(scene_id="map_to_ch1", title="Harbour", from_lat=0, from_lon=0, to_lat=1, to_lon=1, duration_sec=3.0, pin_label="Harbour"),
        voiceover=VoiceoverSegment(segment_id="vo_ch1", chapter_id="ch1", timeline_start_sec=0, duration_sec=3.0, script_text="Hello there."),
        clips=[
            _clip("c_a", v1, MediaType.VIDEO, 3.0, source_in_sec=1.25, transition_in="cut"),
            _clip("c_b", s1, MediaType.PHOTO, 3.0, motion_effect=MotionEffect.KEN_BURNS_ZOOM_IN, transition_in="cut"),
            _clip("c_c", v2, MediaType.VIDEO, 3.0, source_in_sec=2.0, speed=0.5, speed_kind="slow_motion", transition_in="dissolve", is_breathing=True),
            _clip("c_d", s2, MediaType.PHOTO, 3.0, motion_effect=MotionEffect.KEN_BURNS_PAN_LEFT, transition_in="dissolve"),
        ])
    sb = NarrativeStoryboard(title="Test film", theme="t", user_prompt="t", chapters=[chap],
                             opening_card={"kicker": "A MEMOIR", "title": "Test film", "subtitle": "somewhere"},
                             end_card={"title": "Thanks", "subtitle": "for watching"})
    L.apply_layout(sb)
    cards = tmp_path / "cache"
    cards.mkdir()
    files = {"title": _video(cards / "title.mp4", 5), "end": _video(cards / "end.mp4", 7), "map": _video(cards / "map.mp4", 4)}
    return sb, files, media


def _build(film, **kw) -> TLM.Timeline:
    sb, files, _ = film
    return TLM.build_timeline(sb, card_path=lambda kind, card, sec: files[kind], map_path=lambda scene: files["map"], **kw)


# ----------------------------------------------------------------------------- timeline model

@needs_ffmpeg
def test_the_storyline_is_contiguous_and_as_long_as_the_render(film):
    sb, _, _ = film
    tl = _build(film)
    segs, trans = L.build(sb)
    _, total = TR.layout_frames(segs, trans)
    assert tl.total_f == total == int(round(sb.actual_duration_sec * FPS))
    cursor = 0
    for it in tl.items:
        assert it.spine_start_f == cursor and it.spine_dur_f >= 1
        cursor = it.spine_end_f
    assert cursor == tl.total_f


@needs_ffmpeg
def test_a_transition_is_centred_on_the_cut_and_trims_each_side_by_half_the_overlap(film):
    tl = _build(film)
    dissolves = [j for j in tl.joins if j.kind == "dissolve"]
    assert len(dissolves) == 2 and all(j.overlap_f == 12 for j in dissolves)   # 0.4 s
    for j in dissolves:
        a, b = tl.items[j.after], tl.items[j.after + 1]
        assert a.spine_end_f == b.spine_start_f == j.cut_f
        assert j.in_f == 6 and j.out_f == 6 and j.start_f == b.start_f
        assert a.tail_f == 6 and b.lead_f == 6
    dips = [j for j in tl.joins if j.kind == "dip_black"]
    assert sorted(j.overlap_f for j in dips) == [12, 24, 30]   # map dip 0.4, title dip 0.8, end dip 1.0


@needs_ffmpeg
def test_source_in_points_and_speed(film):
    tl = _build(film)
    by = {it.clip.clip_id: it for it in tl.items if it.clip}
    a, c = by["c_a"], by["c_c"]
    assert a.source_in == Fraction(1250, 1000) + Fraction(a.lead_f, FPS)
    assert c.speed == Fraction(1, 2) and c.retimed
    assert c.source_span == Fraction(c.spine_dur_f, FPS) / 2
    assert by["c_b"].still and by["c_b"].source.duration is None


@needs_ffmpeg
def test_a_missing_card_becomes_a_gap_with_a_marker_and_a_warning(film):
    sb, files, _ = film
    tl = TLM.build_timeline(sb, card_path=lambda kind, card, sec: Path("/nowhere/card.mp4"), map_path=lambda scene: files["map"])
    gaps = [it for it in tl.items if it.is_gap]
    assert [g.kind for g in gaps] == ["title", "end"]
    assert any("not in the cache" in w for w in tl.warnings)
    assert any("missing" in m.note for m in tl.markers if m.name in ("Title card", "End card"))
    root = ET.fromstring(fcpxml.to_string(tl).split("\n", 2)[2])
    assert len(root.findall(".//spine/gap")) == 2


@needs_ffmpeg
def test_chapter_and_note_markers(film):
    tl = _build(film)
    chap = [m for m in tl.markers if m.kind == "chapter"]
    assert [m.name for m in chap] == ["CHAPTER I · Harbour"]
    assert chap[0].frame == tl.items[1].start_f   # the map starts the chapter
    names = [m.name for m in tl.markers]
    assert any(n.startswith("Dip to black") for n in names) and any(n.startswith("Fade to black") for n in names)


# ----------------------------------------------------------------------------- FCPXML

def _fcpxml(tl):
    text = fcpxml.to_string(tl)
    assert text.startswith('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n')
    return text, ET.fromstring(text.split("\n", 2)[2])


@needs_ffmpeg
def test_fcpxml_structure(film):
    sb, files, media = film
    tl = _build(film)
    text, root = _fcpxml(tl)
    assert root.tag == "fcpxml" and root.get("version") == "1.10"
    seq = root.find("./library/event/project/sequence")
    assert seq.get("duration") == f"{tl.total_f}/{FPS}s"
    fmt = root.find(f"./resources/format[@id='{seq.get('format')}']")
    assert (fmt.get("width"), fmt.get("height"), fmt.get("frameDuration")) == ("1920", "1080", "1/30s")
    # one asset per original media file plus the three rendered clips, each with a file URL
    assets = root.findall("./resources/asset")
    assert len(assets) == 4 + 3
    srcs = {a.find("media-rep").get("src") for a in assets}
    for name in ("a.mp4", "b.mp4", "c.jpg", "d.jpg"):
        assert (media / name).absolute().as_uri() in srcs
    assert all(s.startswith("file:///") for s in srcs)
    spine = seq.find("spine")
    clips = [e for e in spine if e.tag in ("asset-clip", "video", "gap")]
    assert len(clips) == len(tl.items) == 7
    # offsets are contiguous and sum to the sequence length in frames
    def frames(t: str) -> int:
        n, d = (t[:-1].split("/") + ["1"])[:2]
        return int(Fraction(int(n), int(d)) * FPS)
    cursor = 0
    for e in clips:
        assert frames(e.get("offset")) == cursor
        cursor += frames(e.get("duration"))
    assert cursor == tl.total_f
    assert sum(1 for e in clips if e.tag == "video") == 2   # the stills


@needs_ffmpeg
def test_fcpxml_retime_on_the_slow_motion_clip_and_none_elsewhere(film):
    tl = _build(film)
    _, root = _fcpxml(tl)
    spine = root.find("./library/event/project/sequence/spine")
    timemaps = spine.findall(".//timeMap")
    assert len(timemaps) == 1
    clip = [e for e in spine if e.find("timeMap") is not None][0]
    assert clip.get("name") == "b.mp4"
    p0, p1 = clip.find("timeMap").findall("timept")
    t0, t1 = (Fraction(p.get("time")[:-1]) for p in (p0, p1))
    v0, v1 = (Fraction(p.get("value")[:-1]) for p in (p0, p1))
    assert (t1 - t0) == Fraction(frames_of(clip.get("duration")), FPS)
    assert (v1 - v0) == (t1 - t0) / 2   # half speed: half a source second per timeline second
    assert p0.get("interp") == "linear"
    assert clip.get("srcEnable") == "video"   # the sound is in the stems


def frames_of(t: str) -> int:
    parts = t[:-1].split("/")
    return int(Fraction(int(parts[0]), int(parts[1]) if len(parts) > 1 else 1) * FPS)


@needs_ffmpeg
def test_fcpxml_has_a_cross_dissolve_where_the_layout_has_one(film):
    tl = _build(film)
    _, root = _fcpxml(tl)
    spine = root.find("./library/event/project/sequence/spine")
    trans = spine.findall("transition")
    assert len(trans) == sum(1 for j in tl.joins if j.kind != "cut") == 5
    eff = root.find("./resources/effect")
    assert eff.get("name") == "Cross Dissolve"
    for t in trans:
        assert t.find("filter-video").get("ref") == eff.get("id")
    # a dissolve sits between the two clips it joins, offset by the start of the overlap
    kids = list(spine)
    for i, e in enumerate(kids):
        if e.tag == "transition":
            before, after = kids[i - 1], kids[i + 1]
            assert frames_of(before.get("offset")) + frames_of(before.get("duration")) == frames_of(after.get("offset"))
            assert frames_of(e.get("offset")) < frames_of(after.get("offset")) < frames_of(e.get("offset")) + frames_of(e.get("duration"))


@needs_ffmpeg
def test_ken_burns_is_a_pan_rect_pair_and_stills_have_a_duration(film):
    tl = _build(film, kb=lambda clip, path, w, h: {"effect": clip.motion_effect.value, "pace": "calm", "aspect": 4 / 3,
                                                   "start": [0.0, 0.0, 1.0, 0.75], "end": [0.1, 0.05, 0.8, 0.6]})
    _, root = _fcpxml(tl)
    stills = root.findall("./library/event/project/sequence/spine/video")
    assert len(stills) == 2
    for v in stills:
        assert v.get("duration").endswith("/30s") and v.get("start") == "3600s"
        crop = v.find("adjust-crop")
        assert crop.get("mode") == "pan"
        r0, r1 = crop.findall("pan-rect")
        assert float(r0.get("left")) == 0 and float(r1.get("left")) > 0
        assert v.find("adjust-conform").get("type") == "fill"
        assert "Ken Burns" in v.find("note").text


def test_pan_rects_are_insets_in_percent_of_height():
    r0, r1 = fcpxml.pan_rects({"start": [0.0, 0.0, 1.0, 1.0], "end": [0.25, 0.1, 0.5, 0.8]}, 16 / 9)
    assert r0 == {"left": "0", "top": "0", "right": "0", "bottom": "0"}
    assert float(r1["left"]) == pytest.approx(0.25 * 16 / 9 * 100, abs=1e-3)
    assert float(r1["right"]) == pytest.approx(0.25 * 16 / 9 * 100, abs=1e-3)
    assert float(r1["top"]) == pytest.approx(10.0) and float(r1["bottom"]) == pytest.approx(10.0)


@needs_ffmpeg
def test_stems_are_connected_audio_on_lanes_of_the_first_clip(film, tmp_path):
    tl = _build(film)
    names = ["narration", "dialogue", "music_ducked", "music_raw", "ambience"]
    tl.stems = [TLM.StemRef(n, str(tmp_path / "stems" / f"{n}.wav"), n, enabled=n != "music_raw", role=f"x.{n}") for n in names]
    _, root = _fcpxml(tl)
    first = root.find("./library/event/project/sequence/spine")[0]
    audio = first.findall("audio")
    assert [a.get("lane") for a in audio] == ["-1", "-2", "-3", "-4", "-5"]
    assert [a.get("enabled") for a in audio] == ["1", "1", "1", "0", "1"]
    assert all(a.get("duration") == f"{tl.total_f}/30s" for a in audio)
    assert len(root.findall("./resources/asset")) == 7 + 5
    # the stems start at the first frame of the clip they hang from
    assert all(a.get("offset") == first.get("start") for a in audio)


@needs_ffmpeg
@pytest.mark.skipif(not DTD.exists() or shutil.which("xmllint") is None, reason="Apple's FCPXML DTD or xmllint not available")
def test_fcpxml_validates_against_apples_dtd(film, tmp_path):
    tl = _build(film, kb=lambda clip, path, w, h: {"effect": "x", "pace": "calm", "aspect": 1.3, "start": [0, 0, 1, 1], "end": [0.1, 0.1, 0.8, 0.8]})
    tl.stems = [TLM.StemRef(n, str(tmp_path / f"{n}.wav"), n, enabled=n != "music_raw") for n in ST.STEM_NAMES]
    path = fcpxml.write(tl, tmp_path / "t.fcpxml")
    r = subprocess.run(["xmllint", "--noout", "--dtdvalid", str(DTD), str(path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


# ----------------------------------------------------------------------------- OTIO

@needs_ffmpeg
def test_otio_structure(film, tmp_path):
    tl = _build(film)
    tl.stems = [TLM.StemRef(n, str(tmp_path / f"{n}.wav"), n, enabled=n != "music_raw") for n in ST.STEM_NAMES]
    d = json.loads(json.dumps(otio.to_dict(tl)))
    assert d["OTIO_SCHEMA"] == "Timeline.1" and d["tracks"]["OTIO_SCHEMA"] == "Stack.1"
    video, *audio = d["tracks"]["children"]
    assert video["OTIO_SCHEMA"] == "Track.1" and video["kind"] == "Video"
    assert [t["kind"] for t in audio] == ["Audio"] * 5 and [t["name"] for t in audio] == list(ST.STEM_NAMES)
    kinds = [c["OTIO_SCHEMA"] for c in video["children"]]
    assert kinds.count("Clip.2") == 7 and kinds.count("Transition.1") == 5 and "Gap.1" not in kinds
    # the storyline is as long as the film and every transition sits between two clips
    dur = sum(c["source_range"]["duration"]["value"] for c in video["children"] if c["OTIO_SCHEMA"] in ("Clip.2", "Gap.1"))
    assert dur == tl.total_f
    for i, c in enumerate(video["children"]):
        if c["OTIO_SCHEMA"] == "Transition.1":
            assert video["children"][i - 1]["OTIO_SCHEMA"] == "Clip.2" and video["children"][i + 1]["OTIO_SCHEMA"] == "Clip.2"
            assert c["in_offset"]["value"] + c["out_offset"]["value"] in (12, 24, 30)
            assert c["transition_type"] in ("SMPTE_Dissolve", "Custom_Transition")
    warps = [e for c in video["children"] if c["OTIO_SCHEMA"] == "Clip.2" for e in c["effects"]]
    assert [(w["OTIO_SCHEMA"], w["time_scalar"]) for w in warps] == [("LinearTimeWarp.1", 0.5)]
    for c in video["children"]:
        if c["OTIO_SCHEMA"] == "Clip.2":
            ref = c["media_references"]["DEFAULT_MEDIA"]
            assert ref["OTIO_SCHEMA"] == "ExternalReference.1" and ref["target_url"].startswith("file:///")
    assert audio[3]["children"][0]["enabled"] is False
    assert audio[0]["children"][0]["source_range"]["duration"] == {"OTIO_SCHEMA": "RationalTime.1", "rate": 48000.0, "value": float(tl.total_f * 1600)}
    assert [m["name"] for m in d["tracks"]["markers"]][0] in ("Cold open", "Title card") or d["tracks"]["markers"]
    assert all(m["OTIO_SCHEMA"] == "Marker.2" for m in d["tracks"]["markers"])


@needs_ffmpeg
def test_otio_loads_with_the_real_package_when_it_is_installed(film, tmp_path):
    o = pytest.importorskip("opentimelineio")
    tl = _build(film)
    path = otio.write(tl, tmp_path / "t.otio")
    loaded = o.core.deserialize_json_from_file(str(path))
    video = [t for t in loaded.tracks if t.kind == o.schema.TrackKind.Video][0]
    assert round(video.duration().value) == tl.total_f


# ----------------------------------------------------------------------------- end to end, originals never copied

@needs_ffmpeg
def test_build_handoff_references_the_originals_and_copies_nothing(film, tmp_path):
    sb, files, media = film
    master = tmp_path / "outputs" / "film.mp4"
    master.parent.mkdir()
    master.with_suffix(".storyboard.json").write_text(sb.model_dump_json())
    cache = tmp_path / "cache2"
    before = sorted(p.name for p in media.iterdir())
    from src.render.assembler import VideoAssembler
    res = build_handoff(None, master, tmp_path / "out", fmt="both", stems=False, cache_dir=cache, music_dir=tmp_path,
                        say=lambda m: None)
    assert res.out_dir.name == "film.handoff"
    produced = sorted(p.name for p in res.out_dir.rglob("*") if p.is_file())
    assert produced == ["README.txt", "film.fcpxml", "film.otio", "handoff.json"]   # no media of any kind was written
    assert sorted(p.name for p in media.iterdir()) == before
    text = (res.out_dir / "film.fcpxml").read_text()
    for name in ("a.mp4", "b.mp4", "c.jpg", "d.jpg"):
        assert (media / name).absolute().as_uri() in text
    readme = (res.out_dir / "README.txt").read_text()
    assert str(media) in readme and "ORIGINAL" in readme and "Things to redo" in readme
    assert res.summary["total_frames"] == int(round(sb.actual_duration_sec * FPS))
    assert any("not in the cache" in w for w in res.warnings)   # this cache has no rendered cards, so gaps stand in


def test_a_missing_storyboard_is_a_clear_error(tmp_path):
    with pytest.raises(HandoffError, match="storyboard"):
        build_handoff(None, tmp_path / "nope.mp4", tmp_path, stems=False)


def test_find_score_order(tmp_path):
    (tmp_path / "score_cues_p.wav").write_bytes(b"x")
    (tmp_path / "named.wav").write_bytes(b"x")
    assert find_score(None, "p", tmp_path, 10)[0] == tmp_path / "score_cues_p.wav"
    assert find_score({"provenance": {"score": {"file": "named.wav"}}}, "p", tmp_path, 10)[0] == tmp_path / "named.wav"
    assert find_score(None, "q", tmp_path, 10)[0] is None
    given = tmp_path / "g.wav"
    given.write_bytes(b"x")
    assert find_score(None, "p", tmp_path, 10, given)[0] == given
    with pytest.raises(HandoffError):
        find_score(None, "p", tmp_path, 10, tmp_path / "missing.wav")


# ----------------------------------------------------------------------------- stems

def _tone(sec, hz=300.0, amp=0.2, sr=SAMPLE_RATE):
    t = np.arange(int(sec * sr)) / sr
    return (amp * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def _wav(path, x, sr=SAMPLE_RATE):
    sf.write(path, x, sr)
    return path


def _stem_mix(tmp_path, stems=True, total=12.0):
    vo = _wav(tmp_path / "vo.wav", _tone(3.0, 220))
    music = _wav(tmp_path / "music.wav", _tone(total, 110, 0.3))
    bed = _wav(tmp_path / "bed.wav", np.random.default_rng(1).standard_normal(int(4 * SAMPLE_RATE)).astype(np.float32) * 0.05)
    clip = _wav(tmp_path / "clip.wav", _tone(2.0, 500, 0.2))
    feat = _wav(tmp_path / "feat.wav", _tone(2.0, 700, 0.2))
    kw = dict(ambience=[(0.0, 4.0, bed)], clip_audio=[(8.0, clip, False), (9.5, feat, False, 0.0, True)], breathing=[(5.0, 7.0)], dialogue=[(9.5, 11.5)],
              params=MixParams())
    out = render_mix(total, [(1.0, vo)], music, out_path=tmp_path / "mix.wav", stems_dir=(tmp_path / "stems") if stems else None, **kw)
    return out


def test_stems_are_full_length_24_bit_and_aligned(tmp_path):
    mix = _stem_mix(tmp_path)
    n = 12 * SAMPLE_RATE
    info = ST.read_stems(tmp_path / "stems")
    assert set(info["stems"]) == set(ST.STEM_NAMES) and info["sample_rate"] == SAMPLE_RATE and info["subtype"] == "PCM_24"
    for name in ST.STEM_NAMES:
        f = sf.info(tmp_path / "stems" / f"{name}.wav")
        assert (f.samplerate, f.channels, f.frames, f.subtype) == (SAMPLE_RATE, 2, n, "PCM_24")
    # alignment: narration is silent until its start and begins at 1.0 s, the clip sound at 8.0 s, the ambience bed ends at 4.0 s
    nar, _ = sf.read(tmp_path / "stems" / "narration.wav", dtype="float32")
    assert np.abs(nar[: int(0.99 * SAMPLE_RATE)]).max() < 1e-4 and np.abs(nar[int(1.05 * SAMPLE_RATE): int(1.5 * SAMPLE_RATE)]).max() > 0.01
    dlg, _ = sf.read(tmp_path / "stems" / "dialogue.wav", dtype="float32")
    assert np.abs(dlg[: int(7.99 * SAMPLE_RATE)]).max() < 1e-4 and np.abs(dlg[int(8.05 * SAMPLE_RATE): int(8.5 * SAMPLE_RATE)]).max() > 1e-3
    amb, _ = sf.read(tmp_path / "stems" / "ambience.wav", dtype="float32")
    assert np.abs(amb[int(4.05 * SAMPLE_RATE):]).max() < 1e-4 and np.abs(amb[: SAMPLE_RATE]).max() > 1e-3
    assert Path(mix).exists()


def test_the_stems_sum_to_the_pre_master_mix(tmp_path):
    mix = _stem_mix(tmp_path)
    r = ST.sum_residual(tmp_path / "stems", mix)
    assert r["residual_rms_dbfs"] < -110 and r["residual_peak_dbfs"] < -100    # 24-bit rounding only
    assert r["samples"] == r["mix_samples"] == 12 * SAMPLE_RATE
    assert all(v == 12 * SAMPLE_RATE for v in r["stem_samples"].values())


def test_emitting_stems_does_not_change_the_mix(tmp_path):
    with_stems = _stem_mix(tmp_path / "a" if (tmp_path / "a").mkdir() is None else None, stems=True)
    plain = _stem_mix(tmp_path / "b" if (tmp_path / "b").mkdir() is None else None, stems=False)
    a, _ = sf.read(with_stems, dtype="float64")
    b, _ = sf.read(plain, dtype="float64")
    assert a.shape == b.shape and np.abs(a - b).max() < 1e-6   # float32 summation order only


def test_music_ducked_and_raw_differ_only_by_the_automation(tmp_path):
    _stem_mix(tmp_path)
    duck, _ = sf.read(tmp_path / "stems" / "music_ducked.wav", dtype="float64")
    raw, _ = sf.read(tmp_path / "stems" / "music_raw.wav", dtype="float64")
    s = SAMPLE_RATE
    rms = lambda x: float(np.sqrt((x ** 2).mean()))
    assert rms(duck[int(1.5 * s): int(3.5 * s)]) < 0.5 * rms(raw[int(1.5 * s): int(3.5 * s)])     # ducked under the narration
    assert rms(duck[int(8.2 * s): int(9.0 * s)]) == pytest.approx(rms(raw[int(8.2 * s): int(9.0 * s)]), rel=0.05)   # clear of speech and lift
    assert rms(raw[: s]) == pytest.approx(rms(raw[-s:]), rel=0.05)   # raw has no automation at all


def test_stems_that_would_clip_share_one_gain(tmp_path):
    loud = {"a": np.full((100, 2), 1.5, np.float32), "b": np.full((100, 2), 0.5, np.float32)}
    info = ST.write_stems(tmp_path, loud)
    assert info["gain_db"] < 0
    a, _ = sf.read(tmp_path / "a.wav", dtype="float64")
    b, _ = sf.read(tmp_path / "b.wav", dtype="float64")
    assert a.max() <= 10 ** (ST.CEILING_DBFS / 20) + 1e-6
    assert (b / a).mean() == pytest.approx(0.5 / 1.5, rel=1e-3)   # the balance between stems is kept


def test_no_gain_when_nothing_clips(tmp_path):
    assert ST.write_stems(tmp_path, {"a": np.full((10, 2), 0.2, np.float32)})["gain_db"] == 0.0


@needs_ffmpeg
def test_build_audio_emits_stems_from_the_same_mixer(film, tmp_path, monkeypatch):
    from src.audio import ambience as amb
    from src.audio.build import build_audio

    sb, _, _ = film
    monkeypatch.setattr(amb, "soundanalysis_available", lambda: False)
    monkeypatch.setattr(amb, "build_ambience_bed_with_report", lambda *a, **k: (None, {}))
    vo = _wav(tmp_path / "vo.wav", _tone(2.0, 220))
    sb.chapters[0].voiceover.audio_file_path = str(vo)
    segs, trans, starts_list, total = L.layout(sb)
    starts = {s.path: t for s, t in zip(segs, starts_list)}
    score = _wav(tmp_path / "score.wav", _tone(total + 1, 110, 0.3))
    out, report = build_audio(sb, starts, total, StoredNarration(), None, tmp_path / "work", score, tmp_path / "cache",
                              stems_dir=tmp_path / "stems", with_master=False)
    assert out == tmp_path / "work" / "mix.wav" and report["master"] is None and report["stems"]["frames"] == int(round(total * SAMPLE_RATE))
    r = ST.sum_residual(tmp_path / "stems", out)
    assert r["residual_rms_dbfs"] < -110
    dlg, _ = sf.read(tmp_path / "stems" / "dialogue.wav", dtype="float32")
    t0 = int(starts["clip:c_a"] * SAMPLE_RATE)
    assert np.abs(dlg[t0 + 2000: t0 + 20000]).max() > 1e-3          # the first shot's own sound is in the dialogue stem
    nar, _ = sf.read(tmp_path / "stems" / "narration.wav", dtype="float32")
    start = int(L.vo_start(sb.chapters[0], starts) * SAMPLE_RATE)
    assert np.abs(nar[: start - 100]).max() < 1e-4 and np.abs(nar[start + 3000: start + 20000]).max() > 0.01


def test_stored_narration_names_the_chapter_when_the_wav_is_gone():
    seg = VoiceoverSegment(segment_id="v", chapter_id="ch9", timeline_start_sec=0, duration_sec=1, script_text="x", audio_file_path="/gone.wav")
    with pytest.raises(HandoffError, match="ch9"):
        StoredNarration().synthesize(seg)


@needs_ffmpeg
def test_build_audio_without_stems_is_unchanged(film, tmp_path, monkeypatch):
    from src.audio import ambience as amb
    from src.audio.build import build_audio

    sb, _, _ = film
    monkeypatch.setattr(amb, "soundanalysis_available", lambda: False)
    monkeypatch.setattr(amb, "build_ambience_bed_with_report", lambda *a, **k: (None, {}))
    sb.chapters[0].voiceover.audio_file_path = str(_wav(tmp_path / "vo.wav", _tone(2.0, 220)))
    segs, trans, starts_list, total = L.layout(sb)
    starts = {s.path: t for s, t in zip(segs, starts_list)}
    out, report = build_audio(sb, starts, total, StoredNarration(), None, tmp_path / "work", None, tmp_path / "cache")
    assert out.name == "master.wav" and report["master"]["output_I"] is not None and "stems" not in report
    assert not (tmp_path / "work" / "stems").exists()


# ----------------------------------------------------------------------------- command

def test_the_command_is_registered_and_documented():
    from typer.testing import CliRunner
    from src import cli

    assert "handoff" in {c.callback.__name__ for c in cli.app.registered_commands}
    out = CliRunner().invoke(cli.app, ["handoff", "--help"]).output
    for opt in ("--project", "--master", "--out", "--format", "--stems", "--no-stems"):
        assert opt in out
