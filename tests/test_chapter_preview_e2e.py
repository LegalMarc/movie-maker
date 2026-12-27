"""Q3: one chapter preview and one shot preview from the plan to the file, on synthetic media. The plan is handed in (planning needs the media
archive and is covered by the decisions test in test_chapter_preview.py); everything after it runs for real: the last render's storyboard
and score, the beat snap, the picture groups, the mixer, the master, the encode, the checkpoint run and the status file."""
import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

from src.core.manifest import ProjectManifest
from src.core.models import Chapter, MediaType, NarrativeStoryboard, SentenceSpan, TimelineClip, VoiceoverSegment
from src.director import layout as L
from src.render import intermediate as I
from src.render import preview as PV
from src.render.assembler import VideoAssembler
from src.voice.cached import CachedVoice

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
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,codec_type,width,height:format=duration", "-of", "json", str(path)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    return {"streams": {s["codec_type"]: s for s in d["streams"]}, "duration": float(d["format"]["duration"])}


def colour_clip(path: Path, colour: str, seconds: float) -> Path:
    c = I.select()
    r = subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", f"color=c={colour}:s={SIZE[0]}x{SIZE[1]}:r=30,{c.format_filter()}",
                        "-t", str(seconds), *c.encode_args(), str(path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return path


def film(c2_clip_sec=2.0):
    """A three-chapter film of colour shots (no map: nothing here needs the network). Chapter c2 has narration."""
    sb = NarrativeStoryboard(title="t", theme="x", user_prompt="", width=1920, height=1080, opening_card={"title": "T"}, end_card={"title": "E"})

    def ch(cid, n, dur):
        clips = [TimelineClip(clip_id=f"{cid}_{i}", asset_id=f"{cid}_{i}.jpg", source_path=f"/nope/{cid}_{i}.jpg", media_type=MediaType.PHOTO, duration_sec=dur,
                              transition_in="cut" if i % 2 == 0 else "dissolve") for i in range(n)]
        return Chapter(chapter_id=cid, title=cid, location_name=cid, clips=clips)

    sb.chapters = [ch("c1", 4, 2.0), ch("c2", 6, c2_clip_sec), ch("c3", 4, 2.0)]
    sb.chapters[1].voiceover = VoiceoverSegment(segment_id="vo_c2", chapter_id="c2", timeline_start_sec=0, duration_sec=4.0, script_text="We arrived. It was calm.",
                                                sentences=[SentenceSpan(index=0, text="We arrived.", start_sec=0.0, end_sec=1.5)])
    L.apply_layout(sb)
    return sb


@pytest.fixture
def rig(tmp_path, monkeypatch):
    proj = tmp_path / "demo"
    (proj / "review").mkdir(parents=True)
    (proj / "story.yaml").write_text(yaml.safe_dump({"title": "Demo", "project_id": "demo", "output_filename": "demo_v7.mp4",
                                                    "chapters": [{"id": "c2", "name": "Two", "center": {"lat": 1.0, "lon": 2.0}, "script": "We arrived. It was calm.",
                                                                  "match": {"anything": True}}]}, sort_keys=False))
    cache, out, music = tmp_path / "cache", tmp_path / "out", tmp_path / "music"
    out.mkdir(), music.mkdir()
    # the last full render: its chapter c2 is a little shorter than the plan's (so the score slice has to stretch), and its score is on disk
    old = film(c2_clip_sec=1.98)
    (out / "demo_v6.storyboard.json").write_text(old.model_dump_json())
    (out / "demo_v6.render.json").write_text(json.dumps({"audio": {"master": {"input_I": -19.7}}}))
    (out / "demo_v6.mp4").write_bytes(b"x")
    t = np.arange(int((old.actual_duration_sec + 5) * 48000)) / 48000
    sf.write(str(music / "score_cues_demo.wav"), np.stack([0.1 * np.sin(2 * np.pi * 110 * t), 0.1 * np.sin(2 * np.pi * 165 * t)], axis=1).astype("float32"), 48000, subtype="FLOAT")
    # the plan the preview makes, and the narration take the voice cache holds for it
    sb = film(c2_clip_sec=2.0)
    voice = CachedVoice(cache, project_dir=proj)
    take = cache / "voiceover" / f"vo_c2_{voice.script_hash(voice.spoken_text(sb.chapters[1].voiceover.script_text))}.wav"
    take.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(take), (0.2 * np.sin(2 * np.pi * 220 * np.arange(4 * 48000) / 48000)).astype("float32"), 48000)
    sb.chapters[1].voiceover.audio_file_path = str(take)
    entry = PV._PlanEntry("k", sb, {}, ProjectManifest.load(proj), voice, ["a plan note"])
    shots = {c.clip_id: colour_clip(tmp_path / f"{c.clip_id}.mov", "white" if i % 2 else "blue", 3.0) for i, c in enumerate(c for ch in sb.chapters for c in ch.clips)}
    monkeypatch.setattr(VideoAssembler, "render_clip", lambda self, clip: shots[clip.clip_id])
    monkeypatch.setattr(PV.PreviewSession, "plan", lambda self: (entry, "planned"))
    sess = PV.PreviewSession(proj, media_dir=tmp_path / "media", cache_dir=cache, output_dir=out, runs_base=tmp_path / "runs", music_dir=music)
    return sess, sb, proj


def test_a_chapter_preview_from_the_plan_to_the_file_and_the_status(rig, tmp_path):
    sess, sb, proj = rig
    res = PV.run_preview(sess, PV.parse_request({"chapter": "c2", "height": 180, "requested_at": "T"}))
    assert res.output == proj / "review" / "media" / "previews" / "c2.mp4" and res.output.is_file()
    info = probe(res.output)
    assert (info["streams"]["video"]["width"], info["streams"]["video"]["height"]) == SIZE and info["streams"]["audio"]["codec_name"] == "aac"
    assert res.duration_sec == pytest.approx(PV.chapter_storyboard(sb, "c2").actual_duration_sec, abs=1 / 30) and info["duration"] == pytest.approx(res.duration_sec, abs=0.1)
    notes = " | ".join(res.notes)
    assert "a plan note" in notes and "score and loudness from demo_v6" in notes and "chapter length changed" in notes and "time-stretched" in notes
    assert set(res.stage_seconds) == {"plan", "score", "picture", "audio", "encode"} and res.plan["plan_from"] == "planned" and res.plan["shots_rendered"] == 6
    from src.core.status import read_status
    st = read_status(proj / "review")
    assert st["command"] == "preview" and st["state"] == "done" and st["preview"]["path"] == "media/previews/c2.mp4"
    assert [s["name"] for s in st["stages"]] == PV.PREVIEW_STAGES and all(s["status"] == "done" for s in st["stages"])
    runs = list((tmp_path / "runs").glob("*/state.json"))
    assert len(runs) == 1 and json.loads(runs[0].read_text())["command"] == "preview"
    assert not list(proj.rglob("*.part.mp4"))
    assert not (proj / "edit.sqlite").exists()                                                      # a preview creates no database and no story edit


def test_a_shot_preview_is_the_shot_and_its_neighbours_with_the_chapters_sound(rig):
    sess, sb, proj = rig
    res = PV.run_preview(sess, PV.parse_request({"chapter": "c2", "shot": 3, "asset": "c2_2.jpg", "height": 180, "id": "c2_s3"}))
    win = PV.shot_window(PV.chapter_storyboard(sb, "c2"), shot=3)
    assert res.output.name == "c2_s3.mp4" and res.plan["shots_rendered"] == 3
    assert res.plan["window"] == [round(win.start_sec, 2), round(win.end_sec, 2)]
    assert res.duration_sec == pytest.approx(win.end_sec - win.start_sec, abs=1 / 30) and probe(res.output)["duration"] == pytest.approx(res.duration_sec, abs=0.1)
    assert res.duration_sec < PV.chapter_storyboard(sb, "c2").actual_duration_sec / 1.5


def test_an_unknown_chapter_fails_with_the_chapters_the_plan_has_and_the_status_says_so(rig):
    sess, sb, proj = rig
    with pytest.raises(PV.PreviewError, match="no chapter 'zz'"):
        PV.run_preview(sess, PV.parse_request({"chapter": "zz", "height": 180}))
    from src.core.status import read_status
    st = read_status(proj / "review")
    assert st["state"] == "failed" and "no chapter 'zz'" in st["error"]["message"]
    assert not list((proj / "review" / "media").rglob("*.mp4")) if (proj / "review" / "media").exists() else True


def test_a_preview_leaves_a_running_renders_status_alone(rig, tmp_path):
    sess, sb, proj = rig
    render_status = {"schema": 1, "command": "render", "state": "running", "pid": 1, "run_id": "r1",
                     "updated_at": datetime.now().astimezone().isoformat(timespec="seconds")}
    (proj / "review" / "status.json").write_text(json.dumps(render_status))
    res = PV.run_preview(sess, PV.parse_request({"chapter": "c2", "height": 180}))
    assert res.output.is_file()
    assert json.loads((proj / "review" / "status.json").read_text()) == render_status               # the render's panel keeps its own file
    assert PV._foreign_run_active(proj / "review") and not PV._foreign_run_active(tmp_path)
