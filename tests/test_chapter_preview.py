"""Q3 chapter preview: request parsing, chapter and shot cuts of a storyboard, the score slice (stretch, trim, extend, level),
finding the last render, the decisions-in-memory path and the cache-only voice. No model, no real media."""
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

from src.core.models import (Chapter, MapSceneSpec, MediaType, NarrativeStoryboard, SentenceSpan, TimelineClip, VoiceoverSegment)
from src.director import layout as L
from src.render import preview as PV

SR = 48000


# ------------------------------------------------------------------------------------------------ fixtures

def clip(cid, dur, tin="dissolve", asset=None):
    return TimelineClip(clip_id=cid, asset_id=asset or f"{cid}.jpg", source_path=f"/media/{cid}.jpg", media_type=MediaType.PHOTO,
                        duration_sec=dur, transition_in=tin)


def chapter(cid, n=5, dur=4.0, vo=True):
    clips = [clip(f"{cid}_{i}", dur, "cut" if i % 2 == 0 else "dissolve") for i in range(n)]
    ch = Chapter(chapter_id=cid, title=cid, location_name=cid, clips=clips, card_title=cid.upper(),
                 map_scene=MapSceneSpec(scene_id=f"map_to_{cid}", title=cid, from_lat=0, from_lon=0, to_lat=0.1, to_lon=0.1, duration_sec=4.0, pin_label=cid))
    if vo:
        ch.voiceover = VoiceoverSegment(segment_id=f"vo_{cid}", chapter_id=cid, timeline_start_sec=0.0, duration_sec=10.0, script_text="One. Two.",
                                        audio_file_path=f"/cache/vo_{cid}.wav",
                                        sentences=[SentenceSpan(index=0, text="One.", start_sec=0.0, end_sec=3.0)])
    return ch


@pytest.fixture
def film():
    sb = NarrativeStoryboard(title="t", theme="", user_prompt="", opening_card={"title": "T"}, end_card={"title": "E"})
    sb.cold_open = [clip("co_0", 2.0, "cut"), clip("co_1", 2.0, "cut")]
    sb.chapters = [chapter("c1", 5), chapter("c2", 6), chapter("c3", 4)]
    sb.reprise = [clip("rp_0", 3.0, "cut")]
    L.apply_layout(sb)
    return sb


# ------------------------------------------------------------------------------------------------ the request

def test_request_parses_the_page_document():
    r = PV.parse_request({"id": "c1_s3", "chapter": "c1", "shot": 3, "asset": "IMG_1.MOV", "height": 540, "requested_at": "2026-10-07T10:00:00Z"})
    assert (r.id, r.chapter, r.shot, r.asset, r.height, r.requested_at) == ("c1_s3", "c1", 3, "IMG_1.MOV", 540, "2026-10-07T10:00:00Z")
    c = PV.parse_request({"chapter": "cluster_3"})
    assert (c.id, c.shot, c.asset, c.height) == ("cluster_3", None, None, 540)
    assert PV.parse_request({"chapter": "c1", "shot": 2}).id == "c1_s2"
    assert PV.parse_request({"chapter": "c1"}, fallback_id="from_file").id == "from_file"


@pytest.mark.parametrize("doc", [None, [], {}, {"chapter": ""}, {"chapter": "../x"}, {"chapter": "a/b"}, {"chapter": ".hidden"},
                                 {"chapter": "c1", "shot": 0}, {"chapter": "c1", "shot": "2"}, {"chapter": "c1", "shot": True},
                                 {"chapter": "c1", "height": 50}, {"chapter": "c1", "height": "540"}, {"chapter": "c1", "id": "../../etc"},
                                 {"chapter": "c1", "asset": ""}])
def test_bad_requests_are_refused_before_any_file_name_is_built(doc):
    with pytest.raises(PV.PreviewError):
        PV.parse_request(doc)


# ------------------------------------------------------------------------------------------------ chapter and shot cuts

def test_chapter_storyboard_is_one_chapter_laid_out_from_its_map(film):
    sub = PV.chapter_storyboard(film, "c2")
    assert [c.chapter_id for c in sub.chapters] == ["c2"] and not sub.cold_open and not sub.reprise and not sub.opening_card and not sub.end_card
    spans = {cid: (a, b) for cid, a, b in L.chapter_spans(film)}
    a, b = spans["c2"]
    assert sub.actual_duration_sec == pytest.approx(b - a, abs=1e-6)       # the chapter is as long as it is in the film
    assert L.segment_starts(sub)["map:c2"] == 0.0
    st_f, st_s = L.segment_starts(film), L.segment_starts(sub)
    for c in film.chapters[1].clips:                                      # every shot sits where it sits in the film, minus the chapter start
        assert st_s[f"clip:{c.clip_id}"] == pytest.approx(st_f[f"clip:{c.clip_id}"] - a, abs=1e-6)
    assert [c.chapter_id for c in film.chapters] == ["c1", "c2", "c3"]    # the plan itself is untouched


def test_unknown_chapter_lists_the_known_ones(film):
    with pytest.raises(PV.PreviewError, match="c1, c2, c3"):
        PV.chapter_storyboard(film, "nope")


def test_shot_window_holds_the_shot_and_its_neighbours_with_their_transitions(film):
    sub = PV.chapter_storyboard(film, "c2")
    w = PV.shot_window(sub, shot=3)
    assert (w.first, w.last, w.index) == (1, 3, 2)
    wsb = PV.window_storyboard(sub, w)
    ids = [c.clip_id for c in wsb.chapters[0].clips]
    assert ids == ["c2_1", "c2_2", "c2_3"] and wsb.chapters[0].map_scene is None and wsb.chapters[0].voiceover is None
    assert wsb.chapters[0].card_title is None                              # the map carries the card in the film, so no lower-third on the window
    L.apply_layout(wsb)
    assert wsb.actual_duration_sec == pytest.approx(w.end_sec - w.start_sec, abs=1e-6)   # the same length as the chapter's own stretch
    st_c, st_w = L.segment_starts(sub), L.segment_starts(wsb)
    for c in ids:
        assert st_w[f"clip:{c}"] == pytest.approx(st_c[f"clip:{c}"] - w.start_sec, abs=1e-6)


def test_shot_window_at_the_edges_and_by_asset(film):
    sub = PV.chapter_storyboard(film, "c2")
    first, last = PV.shot_window(sub, shot=1), PV.shot_window(sub, shot=6)
    assert (first.first, first.last) == (0, 1) and (last.first, last.last) == (4, 5)
    assert PV.shot_window(sub, asset="c2_4.jpg").index == 4                 # the asset wins over the place
    assert PV.shot_window(sub, shot=2, asset="c2_4.jpg").index == 4
    moved = PV.shot_window(sub, shot=2, asset="gone.jpg")
    assert moved.index == 1 and "gone.jpg" in moved.note                    # a swapped-out asset falls back to the place and says so
    with pytest.raises(PV.PreviewError, match="no shot 9"):
        PV.shot_window(sub, shot=9)
    with pytest.raises(PV.PreviewError, match="not in chapter"):
        PV.shot_window(sub, asset="gone.jpg")


def test_preview_size_keeps_the_aspect_and_is_even():
    sb = NarrativeStoryboard(title="t", theme="", user_prompt="", width=1920, height=1080)
    assert PV.preview_size(sb, 540) == (960, 540) and PV.preview_size(sb, 360) == (640, 360) and PV.preview_size(sb, 541) == (960, 540)


# ------------------------------------------------------------------------------------------------ the score

def ramp_score(path: Path, seconds=60.0, level=0.1):
    """A stereo wav whose left channel counts up with time (so a slice's position is readable) and whose right is a quiet tone."""
    n = int(seconds * SR)
    t = np.arange(n) / SR
    x = np.stack([(t / seconds).astype("float32") * level, (0.05 * np.sin(2 * math.pi * 220 * t)).astype("float32")], axis=1)
    sf.write(str(path), x, SR, subtype="FLOAT")
    return path


def test_slice_with_the_same_length_is_the_film_audio_cut_out(tmp_path):
    score = ramp_score(tmp_path / "s.wav")
    x, how = PV.fit_score(score, 10.0, 8.0, 8.0)
    assert how == "same length" and x.shape == (8 * SR, 2)
    mid = x[SR * 2:SR * 6, 0]                                              # away from the fades: the ramp of seconds 12 to 16
    assert mid[0] == pytest.approx(12.0 / 60.0 * 0.1, abs=1e-4) and mid[-1] == pytest.approx(16.0 / 60.0 * 0.1, abs=1e-3)
    assert abs(x[0, 0]) < 1e-3 and abs(x[-1, 0]) < 1e-3                    # faded in and out: no click


def test_a_small_length_change_stretches_the_slice_to_the_new_length(tmp_path):
    score = ramp_score(tmp_path / "s.wav")
    x, how = PV.fit_score(score, 10.0, 20.0, 20.4)                         # +2 percent, inside the 3 percent window
    assert how.startswith("time-stretched x1.0200") and x.shape[0] == int(round(20.4 * SR))
    body = x[SR * 4:-SR * 4, 0]                                            # the ramp still climbs from about 14/60 to about 26/60 of its level
    assert body[0] < body[-1] and body[0] == pytest.approx(14.0 / 60 * 0.1, abs=0.004)
    assert PV.fit_score(score, 10.0, 20.0, 19.5)[1].startswith("time-stretched x0.9750")


def test_a_larger_change_trims_or_extends_with_the_music_that_follows(tmp_path):
    score = ramp_score(tmp_path / "s.wav")
    t, how_t = PV.fit_score(score, 10.0, 20.0, 15.0)
    assert how_t.startswith("trimmed") and t.shape[0] == 15 * SR
    e, how_e = PV.fit_score(score, 10.0, 20.0, 26.0)
    assert how_e.startswith("extended") and e.shape[0] == 26 * SR
    assert e[SR * 24, 0] == pytest.approx((10 + 24) / 60 * 0.1, abs=1e-3)      # it plays on into what follows the chapter in the film


def test_a_slice_past_the_end_of_the_file_is_padded_with_silence(tmp_path):
    score = ramp_score(tmp_path / "s.wav", seconds=30.0)
    x = PV.read_span(score, 25.0, 10.0)
    assert x.shape[0] == 10 * SR and np.abs(x[6 * SR:]).max() == 0.0


def last_render(tmp_path, film, score=None, gain=None):
    return PV.LastRender(film, "sample_v6", "test", score, gain)


def test_score_slice_is_cut_at_the_chapters_span_in_the_last_render_and_cached(tmp_path, film):
    a, b = {cid: (a, b) for cid, a, b in L.chapter_spans(film)}["c2"]
    score = ramp_score(tmp_path / "s.wav", seconds=film.actual_duration_sec + 5)
    notes = []
    sl = PV.make_score_slice(last_render(tmp_path, film, score), "c2", b - a, tmp_path / "work", notes=notes)
    assert sl.path is not None and sl.fit == "same length" and sl.old_span == pytest.approx((a, b)) and not notes
    x, sr = sf.read(str(sl.path), dtype="float32")
    assert sr == SR and x.shape[0] == int(round((b - a) * SR))
    again = PV.make_score_slice(last_render(tmp_path, film, score), "c2", b - a, tmp_path / "work")
    assert again.path == sl.path and again.fit == sl.fit                   # same inputs, same file, nothing recomputed
    changed = PV.make_score_slice(last_render(tmp_path, film, score), "c2", b - a + 0.5, tmp_path / "work", notes=notes)
    assert changed.fit.startswith("time-stretched") and any("chapter length changed" in n for n in notes)


def test_score_slice_without_a_score_says_why(tmp_path, film):
    notes = []
    assert PV.make_score_slice(None, "c2", 20.0, tmp_path, notes=notes).path is None and "no earlier full render" in notes[0]
    notes.clear()
    score = ramp_score(tmp_path / "s.wav")
    assert PV.make_score_slice(last_render(tmp_path, film, score), "ghost", 20.0, tmp_path, notes=notes).path is None and "not in the last render" in notes[0]
    assert PV.make_score_slice(last_render(tmp_path, film, score), "c2", 20.0, tmp_path, no_music=True).path is None


def test_score_gain_is_the_gain_the_mixer_gives_the_whole_file(tmp_path):
    from src.audio.loudness import integrated_lufs
    from src.audio.mix import load_48k_stereo
    quiet = ramp_score(tmp_path / "q.wav", seconds=20.0, level=0.02)
    want = -23.0 - integrated_lufs(load_48k_stereo(quiet))
    g = PV.score_gain_db(quiet, cache_dir=tmp_path / "c")
    assert g == pytest.approx(want, abs=1e-6) and g > 0
    quiet.write_bytes(quiet.read_bytes())                                   # same bytes, same size: identity (path, size, mtime) is what the cache keys on
    assert PV.score_gain_db(quiet, cache_dir=tmp_path / "c") == g
    assert list((tmp_path / "c" / "preview").glob("score_gain_*.json"))


def test_mix_params_take_a_fixed_music_gain_instead_of_normalising():
    from src.audio.mix import MixParams, render_mix
    p = MixParams(music_gain_db=-6.0)
    assert p.music_gain_db == -6.0 and MixParams().music_gain_db is None


def test_render_mix_applies_the_fixed_music_gain(tmp_path):
    from src.audio.mix import MixParams, render_mix
    music = ramp_score(tmp_path / "m.wav", seconds=6.0, level=0.5)
    a = sf.read(str(render_mix(5.0, [], music, out_path=tmp_path / "a.wav", params=MixParams(music_gain_db=0.0))), dtype="float32")[0]
    b = sf.read(str(render_mix(5.0, [], music, out_path=tmp_path / "b.wav", params=MixParams(music_gain_db=-6.0206))), dtype="float32")[0]
    mid = slice(SR * 2, SR * 3)
    assert np.abs(b[mid]).mean() == pytest.approx(np.abs(a[mid]).mean() * 0.5, rel=0.02)


def test_preview_master_keeps_the_film_gain_and_limits_peaks(tmp_path):
    x = np.zeros((SR, 2), dtype="float32")
    x[:, 0] = 0.4
    sf.write(str(tmp_path / "mix.wav"), x, SR, subtype="FLOAT")
    info = PV.preview_master(tmp_path / "mix.wav", tmp_path / "out.wav", 6.0)
    y = sf.read(str(tmp_path / "out.wav"), dtype="float32")[0]
    assert info["mode"] == "film gain" and np.abs(y).max() <= 10 ** (-1.4 / 20) + 1e-4     # 0.4 + 6 dB would be 0.8: the limiter holds it under -1.4 dBFS
    assert np.abs(y).max() < 0.8


# ------------------------------------------------------------------------------------------------ finding the last render

def write_render(out: Path, stem, sb, mtime, input_i=-19.7, mp4=True, render_json=True):
    (out / f"{stem}.storyboard.json").write_text(sb.model_dump_json())
    if render_json:
        (out / f"{stem}.render.json").write_text(json.dumps({"audio": {"master": {"input_I": input_i}}}))
    if mp4:
        (out / f"{stem}.mp4").write_bytes(b"x")
    for suffix in (".storyboard.json", ".render.json", ".mp4"):
        f = out / f"{stem}{suffix}"
        if f.exists():
            import os
            os.utime(f, (mtime, mtime))


class FakeManifest:
    project_id = "demo"


def test_the_newest_real_render_in_the_output_folder_wins_and_plans_are_ignored(tmp_path, film):
    out, music = tmp_path / "out", tmp_path / "music"
    out.mkdir(), music.mkdir()
    write_render(out, "demo_v5", film, 1000)
    write_render(out, "demo_v6", film, 2000, input_i=-19.7)
    write_render(out, "demo_plan_r9", film, 3000, mp4=False, render_json=False)          # a dry-run plan has neither file: it is not a render
    ramp_score(music / "score_cues_demo.wav", seconds=5.0)
    last = PV.find_last_render(FakeManifest(), out, music, runs_base=tmp_path / "runs")
    assert last.stem == "demo_v6" and last.master_gain_db == pytest.approx(3.7) and last.score == music / "score_cues_demo.wav"
    assert PV.find_last_render(FakeManifest(), out, music, runs_base=tmp_path / "runs", stem="demo_v5").stem == "demo_v5"
    with pytest.raises(PV.PreviewError):
        PV.find_last_render(FakeManifest(), out, music, runs_base=tmp_path / "runs", stem="missing")
    override = ramp_score(tmp_path / "mine.wav", seconds=5.0)
    assert PV.find_last_render(FakeManifest(), out, music, runs_base=tmp_path / "runs", score_override=override).score == override


def test_a_finished_render_run_names_the_master_and_its_score(tmp_path, film):
    out, music, runs = tmp_path / "out", tmp_path / "music", tmp_path / "runs"
    out.mkdir(), music.mkdir()
    write_render(out, "demo_v7", film, 5000)
    write_render(out, "demo_v6", film, 9000)             # newer on disk, but the run history says v7 was the last render
    score = ramp_score(tmp_path / "run_score.wav", seconds=5.0)
    run = runs / "20261007T100000-aaaa"
    run.mkdir(parents=True)
    stages = [{"name": "score", "status": "done", "outputs": {"data": {"score": str(score)}}},
              {"name": "encode", "status": "done", "outputs": {"data": {"output": str(out / "demo_v7.mp4")}}}]
    (run / "state.json").write_text(json.dumps({"schema": 1, "run_id": "20261007T100000-aaaa", "command": "render", "created_at": "2026-10-07T10:00:00", "stages": stages}))
    unfinished = runs / "20261007T110000-bbbb"
    unfinished.mkdir()
    (unfinished / "state.json").write_text(json.dumps({"schema": 1, "run_id": "x", "command": "render", "created_at": "2026-10-07T11:00:00",
                                                         "stages": [{"name": "encode", "status": "running", "outputs": None}]}))
    preview_run = runs / "20261007T120000-cccc"
    preview_run.mkdir()
    (preview_run / "state.json").write_text(json.dumps({"schema": 1, "run_id": "y", "command": "preview", "created_at": "2026-10-07T12:00:00", "stages": []}))
    last = PV.find_last_render(FakeManifest(), out, music, runs_base=runs)
    assert last.stem == "demo_v7" and last.score == score and "20261007T100000-aaaa" in last.source


def test_no_render_at_all_is_none(tmp_path):
    (tmp_path / "out").mkdir()
    assert PV.find_last_render(FakeManifest(), tmp_path / "out", tmp_path / "music", runs_base=tmp_path / "runs") is None


# ------------------------------------------------------------------------------------------------ decisions in memory

STORY = {"title": "Demo", "project_id": "demo", "output_filename": "demo.mp4",
         "chapters": [{"id": "ch1", "name": "One", "center": {"lat": 1.0, "lon": 2.0}, "card": {"kicker": "I", "title": "First"},
                       "script": "We arrived early. It was calm.", "match": {"anything": True}}]}


def decisions_doc(**over):
    from src.editorial import decisions as D
    doc = D.empty_doc("demo")
    ts = "2999-01-01T00:00:00+00:00"                      # newer than any story.yaml
    doc["assets"] = {"v.mov": {"slice": [2.0, 3.5], "ts": {"slice": ts}}, "n.jpg": {"never": True, "ts": {"never": ts}}}
    doc["edits"] = {"chapters/ch1/card/title": {"value": "Landing", "ts": ts}}
    doc["saved_at"] = "2026-10-07T09:30:00+00:00"
    doc.update(over)
    return doc


@pytest.fixture
def project(tmp_path):
    p = tmp_path / "demo"
    (p / "review").mkdir(parents=True)
    (p / "story.yaml").write_text(yaml.safe_dump(STORY, sort_keys=False), encoding="utf-8")
    (p / "review" / "decisions.json").write_text(json.dumps(decisions_doc()), encoding="utf-8")
    return p


def tree_hash(p: Path):
    """Every file of the project by content. SQLite's own -wal and -shm side files are left out: opening a WAL database, even read
    only, creates them, and they hold no data of the database that was not in edit.sqlite itself."""
    return {str(f.relative_to(p)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(p.rglob("*"))
            if f.is_file() and not f.name.endswith(("-wal", "-shm"))}


def test_story_edits_of_an_unsaved_or_unapplied_decisions_file_apply_in_memory_only(project):
    before = tree_hash(project)
    manifest, notes = PV.load_preview_manifest(project)
    assert manifest.chapter("ch1").card.title == "Landing"                           # the page's edit shows in the preview
    assert any("story edits applied in memory" in n and "chapters/ch1/card/title" in n for n in notes)
    assert tree_hash(project) == before                                              # story.yaml, decisions.json and everything else untouched
    assert yaml.safe_load((project / "story.yaml").read_text())["chapters"][0]["card"]["title"] == "First"


def test_an_invalid_edit_set_is_ignored_with_a_note_and_the_story_is_used_as_it_is(project):
    doc = decisions_doc()
    doc["edits"] = {"chapters/ch1/script": {"value": "   ", "ts": "2999-01-01T00:00:00+00:00"}}
    (project / "review" / "decisions.json").write_text(json.dumps(doc))
    manifest, notes = PV.load_preview_manifest(project)
    assert manifest.chapter("ch1").script.startswith("We arrived") and any("story edits ignored" in n for n in notes)


def test_decisions_summary_names_the_file_and_when_it_was_saved(project):
    d = PV.decisions_summary(project)
    assert d["file"] == hashlib.sha256((project / "review" / "decisions.json").read_bytes()).hexdigest()[:8]
    assert d["saved_at"] == "2026-10-07T09:30:00+00:00" and d["assets"] == 2 and d["edits"] == 1
    (project / "review" / "decisions.json").unlink()
    assert PV.decisions_summary(project)["file"] is None


class FakePlanner:
    """Stands in for the planner's selection: like the real one it reads the human decisions from the manifest's project folder
    (``H.load(manifest.root)``, ``director.planner`` line ``self.human = ...``) and gives a pinned slice its length."""
    seen = []

    def __init__(self, target, policy=None):
        pass

    notes = {}

    def plan_storyboard(self, title, clusters, assets, manifest=None, synthesizer=None, voice_sample_path=None, human=None, lineage=(), **kw):
        from src.director import human as H
        h = human if human is not None else H.load(manifest.root)
        FakePlanner.seen.append((manifest.chapter("ch1").card.title, tuple(lineage), type(synthesizer).__name__))
        pin = h.pinned_for("v.mov")
        sb = NarrativeStoryboard(title=title, theme="", user_prompt="")
        sb.chapters = [chapter("ch1", 2)]
        sb.chapters[0].clips[0].duration_sec = (pin.end - pin.start) if pin else 4.0
        sb.chapters[0].clips[0].decision.pinned = bool(pin)
        sb.chapters[0].clips[0].asset_id = "v.mov"
        L.apply_layout(sb)
        return sb


def test_a_trim_in_decisions_json_changes_the_preview_plan_but_not_the_project(project, monkeypatch, tmp_path):
    import src.director.dry_run as DR
    monkeypatch.setattr(DR, "StoryPlanner", FakePlanner)
    monkeypatch.setattr(DR, "prepare_assets", lambda media, manifest: ([], None))
    monkeypatch.setattr(DR, "GeoClusterer", lambda: type("G", (), {"cluster": staticmethod(lambda a, m: [])})())
    monkeypatch.setattr("src.director.pipeline.resolve_media_dir", lambda m, d: tmp_path / "media")
    from src.editorial import db as DB
    conn = DB.connect(DB.db_path(project))              # a real edit database that holds no decisions yet
    conn.close()
    before = tree_hash(project)

    sess = PV.PreviewSession(project, media_dir=tmp_path / "media", cache_dir=tmp_path / "cache", output_dir=tmp_path / "out")
    entry, src = sess.plan()
    assert src == "planned" and entry.storyboard.chapters[0].clips[0].duration_sec == pytest.approx(1.5)     # the trim [2.0, 3.5] is the shot's length
    assert entry.storyboard.chapters[0].clips[0].decision.pinned
    assert FakePlanner.seen[-1] == ("Landing", ("demo", "demo_plan"), "CachedVoice")                  # in-memory story edit, the render's lineage, the cache-only voice
    assert tree_hash(project) == before and not (project / "review" / "preview_requests").exists()   # nothing written: database, decisions and story as they were

    again, src = sess.plan()
    assert src == "memory" and again is entry                # the same inputs: no second plan
    n = len(FakePlanner.seen)
    other = PV.PreviewSession(project, media_dir=tmp_path / "media", cache_dir=tmp_path / "cache", output_dir=tmp_path / "out")
    from_disk, src = other.plan()                            # another process, the same inputs: the plan comes from its cache file
    assert src == "disk" and len(FakePlanner.seen) == n and from_disk.storyboard.model_dump() == entry.storyboard.model_dump()
    assert tree_hash(project) == before

    doc = decisions_doc()
    doc["assets"]["v.mov"]["slice"] = [1.0, 4.0]           # Jon trims again in the page
    (project / "review" / "decisions.json").write_text(json.dumps(doc))
    entry2, src = sess.plan()
    assert src == "planned" and entry2.storyboard.chapters[0].clips[0].duration_sec == pytest.approx(3.0)  # the next preview sees it without any ingest


def test_only_the_newest_plans_are_kept_on_disk(tmp_path):
    pdir = tmp_path / "p"
    import os
    for i in range(PV.PLAN_KEEP + 3):
        PV.PreviewSession._save_plan(pdir, f"k{i}", NarrativeStoryboard(title="t", theme="", user_prompt=""), {}, [])
        os.utime(pdir / f"plan_k{i}.json", (1000 + i, 1000 + i))
    PV.PreviewSession._save_plan(pdir, "last", NarrativeStoryboard(title="t", theme="", user_prompt=""), {}, [])
    kept = sorted(f.name for f in pdir.glob("plan_*.json"))
    assert len(kept) == PV.PLAN_KEEP and "plan_last.json" in kept and "plan_k0.json" not in kept


# ------------------------------------------------------------------------------------------------ the cache-only voice

def test_cached_voice_never_synthesizes(tmp_path):
    from src.voice.cached import CachedVoice, NarrationNotCached
    v = CachedVoice(tmp_path)
    assert v.allow_asr is False
    seg = VoiceoverSegment(segment_id="vo_c1", chapter_id="c1", timeline_start_sec=0, duration_sec=0, script_text="We arrived early. It was calm.")
    assert v.synthesize(seg) is None and v.missing == ["vo_c1"] and seg.audio_file_path is None and seg.duration_sec > 0   # no take: a length estimate, no audio
    exact = tmp_path / "voiceover" / f"vo_c1_{v.script_hash(v.spoken_text(seg.script_text))}.wav"
    sf.write(str(exact), np.zeros((SR, 1), dtype="float32"), SR)
    assert v.synthesize(seg) == exact and seg.audio_file_path == str(exact) and seg.duration_sec == pytest.approx(1.0, abs=0.01) and not v.stale
    seg2 = VoiceoverSegment(segment_id="vo_c1", chapter_id="c1", timeline_start_sec=0, duration_sec=0, script_text="We arrived late.")
    older = tmp_path / "voiceover" / "vo_c1_deadbeef.wav"
    sf.write(str(older), np.zeros((2 * SR, 1), dtype="float32"), SR)
    (tmp_path / "voiceover" / "vo_c1_deadbeef_say.wav").write_bytes(b"x" * 5000)          # a `say` fallback file is never an F5 take
    import os
    os.utime(older, (2e9, 2e9))
    got = v.synthesize(seg2)
    assert got in (older, exact) and v.stale["vo_c1"] == got.name                           # the script changed: the newest earlier take stands in, and it is reported
    with pytest.raises(NarrationNotCached):
        v.synthesize_sentences("A sentence that was never voiced.")
    assert not list((tmp_path / "voiceover" / "sentences").glob("*.wav"))


def test_without_asr_a_stale_take_gets_estimated_sentence_timing(tmp_path, monkeypatch):
    from src.director import sentences as SE
    from src.voice.cached import CachedVoice
    called = []
    monkeypatch.setattr(SE, "_transcribe_stamps", lambda wav: called.append(wav) or None)
    wav = tmp_path / "t.wav"
    sf.write(str(wav), np.zeros((SR * 4, 1), dtype="float32"), SR)
    spans = SE.time_sentences("One short line. Another line.", 4.0, str(wav), CachedVoice(tmp_path), 0.25, None, "c1")
    assert not called and [s.timing_source for s in spans] == ["estimate", "estimate"]
    SE.time_sentences("One short line. Another line.", 4.0, str(wav), None, 0.25, None, "c1")
    assert called                                                                          # any other synthesizer still falls back to Whisper as before


def test_asr_cache_only_env_returns_an_empty_transcript_and_caches_nothing(tmp_path, monkeypatch):
    from src.audio import transcribe as T
    monkeypatch.setattr(T, "CACHE_DIR", tmp_path / "cache")
    wav = tmp_path / "a.wav"
    sf.write(str(wav), (0.3 * np.random.RandomState(0).randn(SR, 1)).astype("float32"), SR)
    monkeypatch.setenv(T.CACHE_ONLY_ENV, "1")
    monkeypatch.setattr(T, "_run_model", lambda *a, **k: pytest.fail("the model must not run"))
    tr = T.transcribe(wav)
    assert tr.segments == [] and not tr.audible and not list((tmp_path / "cache" / "transcripts").glob("*.json"))


def test_the_plan_runs_with_whisper_off_and_the_setting_is_put_back(monkeypatch):
    import os
    from src.audio.transcribe import CACHE_ONLY_ENV
    monkeypatch.delenv(CACHE_ONLY_ENV, raising=False)
    with PV.asr_cache_only():
        assert os.environ[CACHE_ONLY_ENV] == "1"
    assert CACHE_ONLY_ENV not in os.environ
    monkeypatch.setenv(CACHE_ONLY_ENV, "0")
    with PV.asr_cache_only():
        assert os.environ[CACHE_ONLY_ENV] == "1"
    assert os.environ[CACHE_ONLY_ENV] == "0"
